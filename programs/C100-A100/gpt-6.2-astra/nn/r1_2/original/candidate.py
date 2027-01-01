import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ConvBN(nn.Sequential):
    def __init__(self, inputs, outputs, kernel=3):
        super().__init__(
            nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(outputs),
        )


class _Stage(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.expand = _ConvBN(inputs, width)
        self.first = _ConvBN(width, width)
        self.second = _ConvBN(width, width)
        nn.init.constant_(self.second[1].weight, 0.15)

    def forward(self, x):
        x = F.gelu(F.max_pool2d(self.expand(x), 2), approximate="tanh")
        residual = self.second(F.gelu(self.first(x), approximate="tanh"))
        return F.gelu(x + residual, approximate="tanh")


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = _ConvBN(3, 48)
        self.stages = nn.Sequential(
            _Stage(48, 80),
            _Stage(80, 160),
            _Stage(160, 320),
        )
        self.head = nn.Linear(320, classes)

    def forward(self, x):
        x = self.stages(F.gelu(self.stem(x), approximate="tanh"))
        x = x.mean((2, 3)) + 0.35 * x.amax((2, 3))
        return self.head(x)


class Classifier:
    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4150
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        if gpu:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        n = len(labels)
        batch = min(256, n)
        self.net = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        ).train()
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        pixels = raw.float().mul_(1.0 / 255)
        std, mean = torch.std_mean(pixels, dim=(0, 1, 2), unbiased=False)
        self.scale = std.clamp_min(0.01).reciprocal()
        self.mean = mean
        pixels.sub_(mean).mul_(self.scale)
        data = F.pad(
            pixels.permute(0, 3, 1, 2).to(torch.float16 if gpu else torch.float32),
            (4, 4, 4, 4), mode="reflect"
        ).permute(0, 2, 3, 1).contiguous()
        del pixels, raw
        params = list(self.net.parameters())
        decay = [p for p in params if p.ndim > 1]
        other = [p for p in params if p.ndim <= 1]
        opt = torch.optim.SGD(
            [{"params": decay, "weight_decay": 0.00045}, {"params": other}],
            lr=0.1, momentum=0.9, nesterov=True, fused=gpu
        )
        moving = [p.detach().clone() for p in params]
        axis = torch.arange(32, device=self.device)
        batches = math.ceil(n / batch)
        horizon = 180.0
        epoch = 0
        duration = None
        while epoch < math.ceil(horizon) and time.monotonic() < deadline:
            tick = time.monotonic()
            order = torch.randperm(n, device=self.device)
            for j, ids in enumerate(order.split(batch)):
                b = len(ids)
                position = epoch + j / batches
                progress = min(1.0, position / horizon)
                warm = min(1.0, (position + 0.1) / min(4.0, horizon * 0.08))
                lr = 0.14 * (batch / 256.0) ** 0.5 * warm * (
                    0.008 + 0.992 * (1 + math.cos(math.pi * progress)) / 2
                )
                for group in opt.param_groups:
                    group["lr"] = lr
                offsets = torch.randint(9, (2, b, 1, 1), device=self.device)
                flip = torch.rand((b, 1, 1), device=self.device) < 0.5
                rows = offsets[0] + axis[:, None]
                cols = offsets[1] + torch.where(flip, 31 - axis, axis)
                x = data[ids[:, None, None], rows, cols]
                gain = torch.rand((b, 1, 1, 3), device=self.device, dtype=x.dtype)
                x = x * (0.8 + 0.4 * gain)
                shift = torch.rand((b, 1, 1, 1), device=self.device, dtype=x.dtype)
                x = x + (shift - 0.5) * 0.55
                y = targets[ids]
                mix = 0.0
                choice = rng.random()
                if choice < 0.48 and b > 1:
                    side = int(32 * math.sqrt(rng.beta(1.0, 1.0)))
                    cy, cx = rng.integers(32, size=2)
                    y0, y1 = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
                    x0, x1 = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
                    region = x[:, y0:y1, x0:x1]
                    region.copy_(region.roll(1, dims=0))
                    mix = (y1 - y0) * (x1 - x0) / 1024
                elif choice < 0.60 and b > 1:
                    mix = float(rng.beta(0.25, 0.25))
                    x.lerp_(x.roll(1, dims=0), mix)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = self.net(x.permute(0, 3, 1, 2))
                    loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                    if mix:
                        loss = (1 - mix) * loss + mix * F.cross_entropy(
                            logits, y.roll(1), label_smoothing=0.04
                        )
                loss.backward()
                opt.step()
                if j % 5 == 0 or j + 1 == batches:
                    with torch.no_grad():
                        torch._foreach_lerp_(moving, params, 1.0 if position < 1 else 0.035)
                if j % 20 == 19:
                    if gpu:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        break
            if gpu:
                torch.cuda.synchronize()
            elapsed = time.monotonic() - tick
            epoch += 1
            duration = elapsed if duration is None else 0.65 * duration + 0.35 * elapsed
            remaining = max(0.0, deadline - time.monotonic())
            horizon = min(180.0, epoch + math.floor(remaining / max(duration, 0.001)))
        with torch.no_grad():
            torch._foreach_copy_(params, moving)
        self.net.eval()
        self.dtype = torch.float16 if gpu else torch.float32
        self.net.to(dtype=self.dtype)
        self.cache = {}
        self.graph = None
        if gpu:
            with torch.inference_mode():
                self.input = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._infer(self.input)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.output = self._infer(self.input)
        return self

    def _infer(self, images):
        x = ((images.float() * (1.0 / 255) - self.mean) * self.scale).to(self.dtype)
        x = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        a, b = self.net(x).float().chunk(2)
        return (a + b).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i, img in enumerate(images):
            key = img.tobytes()
            value = self.cache.get(key)
            if value is None:
                tensor = torch.from_numpy(np.ascontiguousarray(img)).unsqueeze(0)
                if self.graph is None:
                    index = self._infer(tensor.to(self.device)).item()
                else:
                    self.input.copy_(tensor)
                    self.graph.replay()
                    index = self.output.item()
                value = self.classes[index]
                self.cache[key] = value
            result[i] = value
        return result
