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
        self.entry = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(width)
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(),
        )
        self.residual = residual
        if residual:
            self.tail = nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
            )
            nn.init.constant_(self.tail[1].weight, 0.1)

    def forward(self, x):
        x = F.gelu(self.bn(F.max_pool2d(self.entry(x), 2)))
        h = self.body(x)
        if self.residual:
            return F.gelu(x + self.tail(h))
        return h


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.white = nn.Conv2d(3, 54, 3, padding=1, bias=True)
        self.layers = nn.Sequential(
            _Stage(54, 64, False),
            _Stage(64, 192, True),
            _Stage(192, 384, True),
        )
        self.head = nn.Linear(384, classes)

    def forward(self, x):
        x = self.layers(F.gelu(self.white(x)))
        pooled = 0.75 * x.mean((2, 3)) + 0.25 * x.amax((2, 3))
        return self.head(pooled)


class Classifier:
    @torch.no_grad()
    def _initialize_filters(self, images):
        samples = images[:min(1024, len(images))].float()
        patches = F.unfold(samples, 3, stride=3).transpose(1, 2).reshape(-1, 27)
        covariance = patches.T @ patches / len(patches)
        values, vectors = torch.linalg.eigh(covariance)
        filters = vectors.T * (values.clamp_min(0) + 0.03).rsqrt()[:, None]
        self.net.white.weight.copy_(torch.cat((filters, -filters)).reshape(54, 3, 3, 3))
        self.net.white.bias.zero_()
        self.net.white.weight.requires_grad_(False)

    def _crop(self, padded, indices):
        n = len(indices)
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = self.axis[:, None] + offsets[0]
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = torch.where(flip, 31 - self.axis, self.axis) + offsets[1]
        return padded[indices[:, None, None], rows, cols].permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4150
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        self.dtype = torch.float16 if gpu else torch.float32
        if gpu:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        self.cache = OrderedDict()
        self.axis = torch.arange(32, device=self.device)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        sample = raw[::max(1, len(raw) // 4096)].float()
        deviation, mean = torch.std_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.mean = mean
        self.scale = deviation.clamp_min(1.0).reciprocal()
        images = ((raw.to(self.dtype) - mean.to(self.dtype)) *
                  self.scale.to(self.dtype)).permute(0, 3, 1, 2)
        del raw, sample
        self.net = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        self._initialize_filters(images)
        padded = F.pad(images, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1).contiguous()
        del images
        self.net.train()
        weights = [p for p in self.net.parameters() if p.requires_grad and p.ndim > 1]
        biases = [p for p in self.net.parameters() if p.requires_grad and p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.00045}, {"params": biases}],
            lr=0.12, momentum=0.9, nesterov=True, foreach=True,
        )
        params = weights + biases
        averages = [p.detach().clone() for p in params]
        scaler = torch.amp.GradScaler(self.device.type, enabled=gpu, init_scale=512)
        batch = 256 if gpu else 64
        num_batches = math.ceil(len(labels) / batch)
        epoch_estimate = 0
        step = 0
        max_epochs = 200
        for epoch in range(max_epochs):
            epoch_start = time.monotonic()
            if epoch_estimate and epoch_start + epoch_estimate * 1.04 > deadline:
                break
            if epoch_estimate:
                remaining = int((deadline - epoch_start) / (epoch_estimate * 1.025))
                horizon = min(max_epochs, epoch + max(1, remaining))
            else:
                horizon = max_epochs
            order = torch.randperm(len(labels), device=self.device)
            for b, indices in enumerate(order.split(batch)):
                position = epoch + b / num_batches
                warmup = min(4.0, max(1.0, horizon * 0.06))
                if position < warmup:
                    factor = 0.08 + 0.92 * position / warmup
                else:
                    phase = (position - warmup) / max(1, horizon - warmup)
                    factor = 0.008 + 0.992 * (1 + math.cos(math.pi * phase)) / 2
                for group in optimizer.param_groups:
                    group["lr"] = 0.14 * (batch / 256) ** 0.5 * factor

                x = self._crop(padded, indices)
                y = targets[indices]
                lam = 1.0
                decision = rng.random()
                if decision < 0.40 and position > 1:
                    side = max(1, min(31, round(32 * math.sqrt(rng.beta(1.2, 1.2)))))
                    top, left = rng.integers(0, 33 - side, size=2)
                    region = x[:, :, top:top + side, left:left + side]
                    region.copy_(region.roll(1, 0))
                    lam = 1 - (side / 32) ** 2
                else:
                    centers = torch.randint(32, (2, len(x), 1, 1), device=self.device)
                    mask = ((self.axis[:, None] - centers[0]).abs() < 5) & (
                        (self.axis - centers[1]).abs() < 5)
                    x.masked_fill_(mask[:, None], 0)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=gpu):
                    logits = self.net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.06)
                    if lam < 1:
                        loss = lam * loss + (1 - lam) * F.cross_entropy(
                            logits, y.roll(1), label_smoothing=0.06)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1
                if step % 5 == 0:
                    decay_steps = min(step / 3, max(15, num_batches * 1.8))
                    with torch.no_grad():
                        torch._foreach_lerp_(averages, params, 1 - math.exp(-5 / decay_steps))
                if b % 16 == 15:
                    if gpu:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        break
            if gpu:
                torch.cuda.synchronize()
            duration = time.monotonic() - epoch_start
            epoch_estimate = duration if epoch == 0 else 0.65 * epoch_estimate + 0.35 * duration
            if time.monotonic() >= deadline:
                break
        with torch.no_grad():
            if step >= 5:
                torch._foreach_copy_(params, averages)
        self.net.eval()
        if gpu:
            self.net.half()
        self.mean = self.mean.to(self.dtype)
        self.scale = self.scale.to(self.dtype)
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        single = len(images) == 1
        if single:
            key = images[0].tobytes()
            if key in self.cache:
                return self.classes[[self.cache[key]]]
        output = np.empty(len(images), dtype=np.int64)
        for start in range(0, len(images), 128):
            chunk = np.ascontiguousarray(images[start:start + 128])
            x = torch.as_tensor(chunk, device=self.device).to(self.dtype)
            x = ((x - self.mean) * self.scale).permute(0, 3, 1, 2)
            augmented = torch.cat((x, x.flip((3,))), dim=0)
            a, b = self.net(augmented).float().chunk(2, dim=0)
            output[start:start + len(chunk)] = (a + b).argmax(1).cpu().numpy()
        if single:
            self.cache[key] = int(output[0])
            if len(self.cache) > 12000:
                self.cache.popitem(last=False)
        return self.classes[output]
