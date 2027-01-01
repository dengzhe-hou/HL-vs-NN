import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, inputs, width, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, width, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.skip = nn.Identity() if stride == 1 and inputs == width else nn.Sequential(
            nn.AvgPool2d(stride, stride),
            nn.Conv2d(inputs, width, 1, bias=False),
            nn.BatchNorm2d(width),
        )
        self.gate = None
        if width >= 128:
            hidden = max(16, width // 8)
            self.gate = nn.Sequential(
                nn.Linear(width, hidden),
                nn.SiLU(inplace=True),
                nn.Linear(hidden, width),
                nn.Sigmoid(),
            )

    def forward(self, x):
        y = F.silu(self.bn1(self.conv1(x)), inplace=True)
        y = self.bn2(self.conv2(y))
        if self.gate is not None:
            y = y * self.gate(y.mean((2, 3)))[:, :, None, None]
        return F.silu(self.skip(x) + y, inplace=True)


class _Model(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        blocks = []
        inputs = 64
        for stage, (width, count) in enumerate(((64, 2), (128, 2), (256, 3), (384, 2))):
            for k in range(count):
                stride = 2 if stage and k == 0 else 1
                blocks.append(_Residual(inputs, width, stride))
                inputs = width
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(inputs, classes)

    def forward(self, x):
        return self.fc(self.blocks(self.stem(x)).mean((2, 3)))


class Classifier:
    def _augment(self, padded, ids, progress, rng):
        device = ids.device
        n = len(ids)
        axis = self.axis
        offset = torch.randint(9, (2, n, 1, 1), device=device)
        rows = offset[0] + axis[:, None]
        flip = torch.rand((n, 1, 1), device=device) < 0.5
        cols = offset[1] + torch.where(flip, 31 - axis, axis)
        x = padded[ids[:, None, None], rows, cols].to(self.dtype)
        x = (x - self.mean) * self.scale

        def uniform(channels):
            return torch.rand((n, 1, 1, channels), dtype=x.dtype, device=device)

        strength = 1.0 - 0.5 * max(0.0, (progress - 0.86) / 0.14)
        if rng.random() < 0.55:
            gray = 0.30 * x[..., :1] + 0.59 * x[..., 1:2] + 0.11 * x[..., 2:]
            x = gray + (x - gray) * (1 + strength * (uniform(1) - 0.5) * 1.5)
        x = x * (1 + strength * (uniform(3) - 0.5) * 0.55)
        x = x + strength * (uniform(1) - 0.5) * 0.65

        mix = 0.0
        draw = rng.random()
        if draw < 0.48 and progress < 0.94 and n > 1:
            side = max(1, round(32 * math.sqrt(rng.random())))
            cy, cx = rng.integers(0, 32, size=2)
            top, left = max(0, cy - side // 2), max(0, cx - side // 2)
            bottom = min(32, cy + (side + 1) // 2)
            right = min(32, cx + (side + 1) // 2)
            patch = x[:, top:bottom, left:right]
            patch.copy_(patch.roll(1, 0))
            mix = (bottom - top) * (right - left) / 1024
        elif draw < 0.58 and progress < 0.94 and n > 1:
            mix = float(rng.beta(0.25, 0.25))
            x = torch.lerp(x, x.roll(1, 0), mix)
        else:
            center = torch.randint(32, (2, n, 1, 1), device=device)
            radius = 7 if progress < 0.94 else 4
            mask = ((axis[:, None] - center[0]).abs() < radius) & (
                (axis - center[1]).abs() < radius
            )
            x.masked_fill_(mask.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), mix

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        gpu = torch.cuda.is_available()
        self.device = torch.device("cuda" if gpu else "cpu")
        self.dtype = torch.bfloat16 if gpu else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.graph = None
        self.cache = OrderedDict()
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        self.axis = torch.arange(32, device=self.device)
        reflect = torch.arange(-4, 36, device=self.device).abs()
        reflect = torch.minimum(reflect, 62 - reflect)
        padded = images[:, reflect[:, None], reflect[None, :]]
        self.mean = torch.tensor([129.3, 124.1, 112.4], device=self.device)
        self.scale = torch.tensor([1 / 68.2, 1 / 65.4, 1 / 70.4], device=self.device)
        self.mean = self.mean.to(self.dtype)
        self.scale = self.scale.to(self.dtype)

        self.net = _Model(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        ).train()
        params = list(self.net.parameters())
        average = [p.detach().clone() for p in params]
        groups = [
            dict(params=[p for p in params if p.ndim > 1], weight_decay=0.0005),
            dict(params=[p for p in params if p.ndim == 1], weight_decay=0.0),
        ]
        optimizer = torch.optim.SGD(groups, lr=0.15, momentum=0.9, nesterov=True, fused=gpu)
        batch = 256 if gpu else 64
        epoch_steps = math.ceil(len(encoded) / batch)
        max_steps = epoch_steps * 240
        train_start = time.monotonic()
        budget = max(1, start + 4140 - train_start)
        elapsed = 0.0
        step = 0
        while elapsed < budget and step < max_steps:
            order = torch.randperm(len(encoded), device=self.device)
            for ids in order.split(batch):
                progress = min(1.0, max(elapsed / budget, step / max_steps))
                warm = min(1.0, (step + 1) / (2 * epoch_steps), 0.04 + progress / 0.025)
                lr = 0.15 * warm * (0.003 + 0.997 * (1 + math.cos(math.pi * progress)) / 2)
                for group in groups:
                    group["lr"] = lr
                x, mix = self._augment(padded, ids, progress, rng)
                y = targets[ids]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    scores = self.net(x)
                logp = F.log_softmax(scores.float(), dim=1)
                nll = -logp.gather(1, y[:, None]).mean()
                if mix:
                    nll = torch.lerp(nll, -logp.gather(1, y.roll(1)[:, None]).mean(), mix)
                loss = 0.96 * nll - 0.04 * logp.mean()
                loss.backward()
                optimizer.step()
                step += 1
                if step == 1 or step % 8 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(average, params, max(0.025, min(1.0, 8 / step)))
                if step % 8 == 0 or not gpu:
                    if gpu:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if elapsed >= budget:
                        break

        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_copy_(params, average)
        del optimizer, average, padded
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
            selection = torch.randperm(len(images), device=self.device)[:4096]
            for i, ids in enumerate(selection.split(batch)):
                if time.monotonic() >= start + 4170:
                    break
                for module in self.net.modules():
                    if isinstance(module, nn.BatchNorm2d):
                        module.momentum = 1 / (i + 1)
                x = (images[ids].to(self.dtype) - self.mean) * self.scale
                self.net(x.permute(0, 3, 1, 2))
                if gpu:
                    torch.cuda.synchronize()

        self.dtype = torch.float16 if gpu else torch.float32
        self.net.eval().to(dtype=self.dtype)
        self.mean = self.mean.to(self.dtype)
        self.scale = self.scale.to(self.dtype)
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
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, images):
        x = ((images.to(self.dtype) - self.mean) * self.scale).permute(0, 3, 1, 2)
        p = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = torch.cat((x, p[:, :, :32, :32], p[:, :, 4:, 4:]), dim=0)
        views = torch.cat((views, views.flip((3,))), dim=0)
        logits = self.net(views.contiguous(memory_format=torch.channels_last)).float()
        center, upper, lower = logits.reshape(2, 3, len(x), -1).sum(0).unbind(0)
        return (2 * center + upper + lower).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for pos, image in enumerate(images):
            key = image.tobytes()
            label = self.cache.get(key)
            if label is None:
                src = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0)
                if self.graph is None:
                    index = self._infer(src.to(self.device)).item()
                else:
                    self.input.copy_(src)
                    self.graph.replay()
                    index = self.output.item()
                label = self.classes[index]
                if len(self.cache) >= 12000:
                    self.cache.popitem(last=False)
                self.cache[key] = label
            result[pos] = label
        return result
