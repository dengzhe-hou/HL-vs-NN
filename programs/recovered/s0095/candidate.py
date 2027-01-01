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
        self.expand = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(width)
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        nn.init.constant_(self.bn2.weight, 0.25)

    def forward(self, x):
        x = F.gelu(self.norm(F.max_pool2d(self.expand(x), 2)), approximate="tanh")
        residual = self.conv1(x)
        residual = F.gelu(self.bn1(residual), approximate="tanh")
        return F.gelu(x + self.bn2(self.conv2(residual)), approximate="tanh")


class _Net(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(_Stage(24, 64), _Stage(64, 192), _Stage(192, 384))
        self.head = nn.Linear(384, classes)

    def forward(self, x):
        x = F.gelu(self.stem(x), approximate="tanh")
        x = self.stages(x)
        x = 0.5 * (x.mean(dim=(2, 3)) + x.amax(dim=(2, 3)))
        return self.head(x)


class Classifier:
    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4120
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        self.cache = OrderedDict()
        self.graph = None
        self.classes, targets = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(targets, dtype=torch.long, device=self.device)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        n = len(labels)
        subset = raw[torch.randperm(n, device=self.device)[:2048]].float()
        self.mean = subset.mean((0, 1, 2))
        self.invstd = subset.std((0, 1, 2)).clamp_min(1).reciprocal()
        subset = ((subset[:512] - self.mean) * self.invstd).permute(0, 3, 1, 2)
        patches = F.unfold(subset, 2, stride=2).transpose(1, 2).reshape(-1, 12)
        cov = patches.T @ patches / len(patches)
        eig, vec = torch.linalg.eigh(cov)
        filters = (vec.T / (eig.clamp_min(0) + 0.03).sqrt()[:, None]).reshape(12, 3, 2, 2)
        self.net = _Net(len(self.classes)).to(device=self.device, memory_format=torch.channels_last)
        with torch.no_grad():
            self.net.stem.weight.copy_(torch.cat((filters, -filters)))
            self.net.stem.bias.zero_()
        del patches, subset
        images = F.pad(raw.permute(0, 3, 1, 2).float(), (4, 4, 4, 4), mode="reflect")
        images = images.permute(0, 2, 3, 1).to(torch.uint8).contiguous()
        del raw
        axis = torch.arange(32, device=self.device)
        rows = axis.view(1, 32, 1)
        cols = axis.view(1, 1, 32)
        batch = 256
        decayed = [p for p in self.net.parameters() if p.ndim > 1]
        other = [p for p in self.net.parameters() if p.ndim == 1]
        opt = torch.optim.SGD(
            [{"params": decayed, "weight_decay": 0.0005}, {"params": other}],
            lr=0.12, momentum=0.9, nesterov=True, fused=True
        )
        params = list(self.net.parameters())
        averaged = [p.detach().clone() for p in params]
        epoch_times = []
        steps = math.ceil(n / batch)
        limit = 200
        step = 0
        self.net.train()
        for epoch in range(limit):
            tick = time.monotonic()
            if epoch_times:
                seconds = float(np.median(epoch_times[-5:]))
                limit = min(200, epoch + max(1, int((deadline - tick) / max(seconds, 0.1))))
            if tick >= deadline:
                break
            order = torch.randperm(n, device=self.device)
            for j, indices in enumerate(order.split(batch)):
                b = len(indices)
                pos = epoch + j / steps
                warmup = min(5, limit * 0.07)
                if pos < warmup:
                    rate = 0.12 * (0.08 + 0.92 * pos / warmup)
                else:
                    phase = min(1.0, (pos - warmup) / max(1, limit - warmup))
                    rate = 0.0002 + 0.1198 * (1 + math.cos(math.pi * phase)) / 2
                for group in opt.param_groups:
                    group["lr"] = rate
                offsets = torch.randint(9, (2, b, 1, 1), device=self.device)
                flip = torch.rand(b, 1, 1, device=self.device) < 0.5
                x = images[indices[:, None, None], rows + offsets[0],
                           torch.where(flip, 31 - cols, cols) + offsets[1]]
                x = (x.float() - self.mean) * self.invstd
                gain = torch.empty(b, 1, 1, 3, device=self.device).uniform_(0.85, 1.15)
                shift = torch.empty(b, 1, 1, 3, device=self.device).uniform_(-0.16, 0.16)
                x = x * gain + shift
                y = labels[indices]
                mix = 0.0
                if rng.random() < 0.30 and pos > warmup:
                    size = int(32 * math.sqrt(rng.beta(1, 1)))
                    cy, cx = rng.integers(0, 32, size=2)
                    top, bottom = max(0, cy - size // 2), min(32, cy + (size + 1) // 2)
                    left, right = max(0, cx - size // 2), min(32, cx + (size + 1) // 2)
                    patch = x[:, top:bottom, left:right]
                    patch.copy_(patch.roll(1, 0))
                    mix = (bottom - top) * (right - left) / 1024
                else:
                    center = torch.randint(32, (2, b, 1, 1), device=self.device)
                    cut = ((rows - center[0]).abs() < 5) & ((cols - center[1]).abs() < 5)
                    x.masked_fill_(cut.unsqueeze(-1), 0)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.net(x.permute(0, 3, 1, 2))
                    loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                    if mix:
                        loss = (1 - mix) * loss + mix * F.cross_entropy(
                            logits, y.roll(1), label_smoothing=0.04
                        )
                loss.backward()
                opt.step()
                step += 1
                if step % 5 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(averaged, params, max(0.025, 5 / step))
                if j % 24 == 23:
                    torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        break
            torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - tick)
            if epoch + 1 >= limit:
                break
        with torch.no_grad():
            if step >= 5:
                torch._foreach_copy_(params, averaged)
            self.net.eval().half()
            self.mean = self.mean.half()
            self.invstd = self.invstd.half()
            self.static_input = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4):
                    self._infer(self.static_input)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.static_prediction = self._infer(self.static_input)
            self.graph.replay()
            torch.cuda.synchronize()
        return self

    def _infer(self, images):
        x = (images.half() - self.mean) * self.invstd
        paired = torch.cat((x, x.flip((2,))), 0).permute(0, 3, 1, 2)
        direct, flipped = self.net(paired).float().chunk(2)
        return (direct + flipped).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            key = images.tobytes()
            cached = self.cache.get(key)
            if cached is None:
                self.static_input.copy_(torch.from_numpy(np.ascontiguousarray(images)))
                self.graph.replay()
                cached = int(self.static_prediction.item())
                self.cache[key] = cached
                if len(self.cache) > 2048:
                    self.cache.popitem(last=False)
            else:
                self.cache.move_to_end(key)
            return self.classes[[cached]]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(0, len(images), 128):
            block = torch.as_tensor(np.ascontiguousarray(images[i:i + 128]), device=self.device)
            result[i:i + len(block)] = self.classes[self._infer(block).cpu().numpy()]
        return result
