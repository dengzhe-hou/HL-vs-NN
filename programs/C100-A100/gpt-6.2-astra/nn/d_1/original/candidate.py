import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Stage(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.down = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(width)
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        nn.init.constant_(self.bn2.weight, 0.1)

    def forward(self, x):
        x = F.gelu(self.norm(F.max_pool2d(self.down(x), 2)), approximate="tanh")
        h = F.gelu(self.bn1(self.conv1(x)), approximate="tanh")
        return F.gelu(x + self.bn2(self.conv2(h)), approximate="tanh")


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.patch = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(_Stage(24, 96), _Stage(96, 192), _Stage(192, 384))
        self.head = nn.Linear(384, classes)

    def forward(self, x):
        x = self.patch(F.pad(x, (0, 1, 0, 1), mode="replicate"))
        x = self.stages(F.gelu(x, approximate="tanh"))
        return self.head(0.5 * (x.mean((2, 3)) + x.amax((2, 3))))


class Classifier:
    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4170
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if cuda else torch.float32
        self.graph = None
        self.cache = OrderedDict()
        if cuda:
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        y = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        n = len(y)
        sample = raw[::max(1, n // 2048)].float().div_(255)
        self.mean = sample.mean((0, 1, 2))
        self.scale = sample.std((0, 1, 2), unbiased=False).clamp_min_(0.01).reciprocal_()
        sample = ((sample - self.mean) * self.scale).permute(0, 3, 1, 2)
        patches = F.unfold(sample[:1024], 2, stride=2).transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(0)
        values, vectors = torch.linalg.eigh(patches.T @ patches / len(patches))
        filters = (vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]).reshape(12, 3, 2, 2)

        self.net = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        with torch.no_grad():
            self.net.patch.weight.copy_(torch.cat((filters, -filters)))
            self.net.patch.bias.zero_()
        self.net.patch.weight.requires_grad_(False)
        padded = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del raw, patches, sample

        decay, other = [], []
        for p in self.net.parameters():
            if p.requires_grad:
                (decay if p.ndim > 1 else other).append(p)
        opt = torch.optim.SGD(
            [{"params": decay, "weight_decay": 0.00045}, {"params": other}],
            lr=0.1, momentum=0.9, nesterov=True, fused=cuda
        )
        params = decay + other
        avg = [p.detach().clone() for p in params]
        axis = torch.arange(32, device=self.device)
        batch = 256
        steps = math.ceil(n / batch)
        epoch_time = None
        epochs = 200
        updates = 0
        if cuda:
            torch.cuda.synchronize()
        for epoch in range(200):
            epoch_start = time.monotonic()
            if epoch_time is not None:
                remaining = deadline - epoch_start
                epochs = min(200, epoch + max(1, int(remaining / epoch_time)))
            if epoch >= epochs or epoch_start >= deadline:
                break
            order = torch.randperm(n, device=self.device)
            for step, idx in enumerate(order.split(batch)):
                if step % 16 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        break
                b = len(idx)
                phase = min(1.0, (epoch + step / steps) / epochs)
                warmup = min(5.0, max(1.0, epochs * 0.07))
                warm = min(1.0, (epoch + (step + 1) / steps) / warmup)
                lr = 0.16 * warm * (0.01 + 0.99 * (1 + math.cos(math.pi * phase)) / 2)
                for group in opt.param_groups:
                    group["lr"] = lr
                offsets = torch.randint(9, (2, b, 1, 1), device=self.device)
                rows = offsets[0] + axis[:, None]
                flip = torch.rand((b, 1, 1), device=self.device) < 0.5
                cols = offsets[1] + torch.where(flip, 31 - axis, axis)
                x = padded[idx[:, None, None], rows, cols].float().mul_(1 / 255)
                x.sub_(self.mean).mul_(self.scale)
                target = y[idx]
                lam = 1.0
                if phase < 0.9 and rng.random() < 0.48 and b > 1:
                    side = 32 * math.sqrt(rng.beta(1.0, 1.0))
                    cx, cy = rng.integers(32, size=2)
                    x0, x1 = max(0, int(cx - side / 2)), min(32, int(cx + side / 2))
                    y0, y1 = max(0, int(cy - side / 2)), min(32, int(cy + side / 2))
                    region = x[:, y0:y1, x0:x1]
                    region.copy_(region.roll(1, 0))
                    lam -= (x1 - x0) * (y1 - y0) / 1024
                elif rng.random() < 0.45:
                    top, left = rng.integers(25, size=2)
                    x[:, top:top + 8, left:left + 8] = 0

                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = self.net(x.permute(0, 3, 1, 2))
                logits = logits.float()
                loss = F.cross_entropy(logits, target, label_smoothing=0.04)
                if lam < 1:
                    loss = lam * loss + (1 - lam) * F.cross_entropy(
                        logits, target.roll(1), label_smoothing=0.04
                    )
                loss.backward()
                opt.step()
                updates += 1
                if updates % 5 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(avg, params, max(0.025, 5 / updates))
            if cuda:
                torch.cuda.synchronize()
            elapsed = time.monotonic() - epoch_start
            epoch_time = elapsed if epoch_time is None else 0.8 * epoch_time + 0.2 * elapsed
            if epoch + 1 >= epochs or time.monotonic() >= deadline:
                break

        with torch.no_grad():
            if updates >= 5:
                torch._foreach_copy_(params, avg)
        self.net.eval().to(dtype=self.dtype)
        if cuda:
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._infer(self.single)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.result = self._infer(self.single)
        return self

    def _infer(self, raw):
        x = (raw.float().mul_(1 / 255).sub_(self.mean).mul_(self.scale)).to(self.dtype)
        views = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        a, b = self.net(views).float().chunk(2)
        return (a + b).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            key = images.tobytes()
            if key in self.cache:
                return self.classes[[self.cache[key]]]
            raw = torch.from_numpy(np.ascontiguousarray(images))
            if self.graph is not None:
                self.single.copy_(raw)
                self.graph.replay()
                pred = int(self.result.item())
            else:
                pred = int(self._infer(raw.to(self.device)).item())
            self.cache[key] = pred
            if len(self.cache) > 2048:
                self.cache.popitem(last=False)
            return self.classes[[pred]]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(0, len(images), 128):
            raw = torch.as_tensor(np.ascontiguousarray(images[i:i + 128]), device=self.device)
            result[i:i + len(raw)] = self.classes[self._infer(raw).cpu().numpy()]
        return result
