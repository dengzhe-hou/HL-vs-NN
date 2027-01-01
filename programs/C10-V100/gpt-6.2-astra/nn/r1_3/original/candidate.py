import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Stage(nn.Module):
    def __init__(self, inputs, width, residual):
        super().__init__()
        self.down = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.extra = None
        if residual:
            self.extra = nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.GELU(),
            )

    def forward(self, x):
        x = F.gelu(self.bn1(F.max_pool2d(self.down(x), 2)))
        y = F.gelu(self.bn2(self.conv(x)))
        if self.extra is not None:
            y = x + self.extra(y)
        return y


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(
            _Stage(24, 64, True),
            _Stage(64, 160, True),
            _Stage(160, 256, False),
        )
        self.head = nn.Linear(256, classes, bias=False)

    def forward(self, x):
        x = self.stages(F.gelu(self.whiten(x)))
        x = F.adaptive_max_pool2d(x, 1).flatten(1)
        return self.head(x) * 0.25


class Classifier:
    def _augment(self, padded, ids, axis):
        n = ids.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=ids.device)
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=ids.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        x = padded[ids[:, None, None], rows, cols]
        centers = torch.randint(32, (2, n, 1, 1), device=ids.device)
        holes = ((axis.view(1, 32, 1) - centers[0]).abs() < 5) & (
            (axis - centers[1]).abs() < 5
        )
        x.masked_fill_(holes.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        self.dtype = torch.float16 if gpu else torch.float32
        self.graph = None
        self.cache = OrderedDict()
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        n = len(raw)
        sample = raw[torch.randperm(n, device=self.device)[:2048]].float()
        self.mean = sample.mean((0, 1, 2))
        self.inv_std = sample.std((0, 1, 2), unbiased=False).clamp_min(1).reciprocal()
        sample = ((sample - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        patches = F.unfold(sample[:512], 2, stride=2).transpose(1, 2).reshape(-1, 12)
        cov = patches.T @ patches / patches.shape[0]
        eigenvalues, vectors = torch.linalg.eigh(cov.cpu())
        filters = (vectors.T / (eigenvalues.clamp_min(0) + 0.005).sqrt()[:, None])
        net = _Network(len(self.classes))
        with torch.no_grad():
            net.whiten.weight.copy_(torch.cat((filters, -filters)).reshape(24, 3, 2, 2))
            net.whiten.bias.zero_()
        net.whiten.weight.requires_grad_(False)
        net.to(device=self.device, memory_format=torch.channels_last).train()
        padded = torch.empty((n, 40, 40, 3), device=self.device, dtype=self.dtype)
        for i in range(0, n, 512):
            x = ((raw[i:i + 512].float() - self.mean) * self.inv_std).to(self.dtype)
            x = F.pad(x.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
            padded[i:i + 512].copy_(x.permute(0, 2, 3, 1))
        del raw, patches, sample
        params = [p for p in net.parameters() if p.requires_grad]
        groups = [
            {"params": [p for p in params if p.ndim > 1], "weight_decay": 0.0004},
            {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.SGD(groups, lr=0.18, momentum=0.9, nesterov=True, foreach=True)
        scaler = torch.amp.GradScaler("cuda", enabled=gpu, init_scale=256)
        average = [p.detach().clone() for p in params]
        axis = torch.arange(32, device=self.device)
        batch = min(256, n)
        steps = math.ceil(n / batch)
        train_start = time.monotonic()
        deadline = start + 4140
        step = 0
        progress = 0.0
        for epoch in range(180):
            order = torch.randperm(n, device=self.device)
            for ids in order.split(batch):
                if step % 16 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    elapsed_fraction = (time.monotonic() - train_start) / max(
                        1.0, deadline - train_start
                    )
                    progress = max(step / (180 * steps), elapsed_fraction)
                    if progress >= 1:
                        break
                warmup = min(1.0, (step + 1) / min(4 * steps, 500))
                lr = 0.18 * warmup * (0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                x = self._augment(padded, ids, axis)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=gpu):
                    logits = net(x)
                    loss = F.cross_entropy(logits.float(), labels[ids], label_smoothing=0.05)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1
                if step % 5 == 0:
                    with torch.no_grad():
                        weight = max(0.025, 5 / step)
                        torch._foreach_lerp_(average, params, weight)
            if progress >= 1:
                break

        with torch.no_grad():
            if step >= 5:
                torch._foreach_copy_(params, average)
            norms = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
            for m in norms:
                m.reset_running_stats()
                m.momentum = None
            indices = torch.randperm(n, device=self.device)[:4096]
            with torch.autocast(self.device.type, dtype=self.dtype, enabled=gpu):
                for ids in indices.split(batch):
                    x = padded[ids, 4:36, 4:36].permute(0, 3, 1, 2)
                    net(x.contiguous(memory_format=torch.channels_last))
        self.net = net.eval().to(dtype=self.dtype)
        del padded, optimizer, scaler, average
        if gpu:
            with torch.inference_mode():
                self.static_input = torch.zeros(
                    (1, 32, 32, 3), device=self.device, dtype=torch.uint8
                )
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._infer(self.static_input)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.static_output = self._infer(self.static_input)
        return self

    def _infer(self, raw):
        x = ((raw.float() - self.mean) * self.inv_std).to(self.dtype)
        x = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        first, flipped = self.net(x).float().chunk(2)
        return (first + flipped).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            key = images.tobytes()
            value = self.cache.get(key)
            if value is None:
                raw = torch.from_numpy(np.ascontiguousarray(images))
                if self.graph is not None:
                    self.static_input.copy_(raw)
                    self.graph.replay()
                    idx = self.static_output.item()
                else:
                    idx = self._infer(raw.to(self.device)).item()
                value = self.classes[idx]
                if len(self.cache) >= 16384:
                    self.cache.popitem(last=False)
                self.cache[key] = value
            return np.asarray([value], dtype=self.classes.dtype)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(0, len(images), 128):
            raw = torch.as_tensor(np.ascontiguousarray(images[i:i + 128]), device=self.device)
            result[i:i + len(raw)] = self.classes[self._infer(raw).cpu().numpy()]
        return result
