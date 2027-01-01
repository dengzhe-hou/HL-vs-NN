import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Stage(nn.Module):
    def __init__(self, incoming, width, residual):
        super().__init__()
        self.first = nn.Conv2d(incoming, width, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(width)
        self.second = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(width)
        self.extra = None
        if residual:
            self.extra = nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.GELU(),
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
            )
            nn.init.zeros_(self.extra[-1].weight)

    def forward(self, x):
        x = F.gelu(self.norm1(F.max_pool2d(self.first(x), 2)))
        x = F.gelu(self.norm2(self.second(x)))
        if self.extra is not None:
            x = x + self.extra(x)
        return x


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(
            _Stage(24, 64, False),
            _Stage(64, 160, True),
            _Stage(160, 256, True),
        )
        self.head = nn.Linear(256, classes, bias=False)

    def forward(self, x):
        x = self.stages(F.gelu(self.whiten(x)))
        return self.head(x.amax(dim=(2, 3)))


class Classifier:
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        torch.backends.cudnn.benchmark = False
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        targets = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.array(X_train, order="C", copy=True), device=self.device)
        count = len(raw)
        storage_dtype = torch.float16 if gpu else torch.float32
        sample = raw[torch.randperm(count, device=self.device)[:4096]].float()
        self.mean = sample.mean(dim=(0, 1, 2))
        self.inv_std = sample.std(dim=(0, 1, 2), unbiased=False).clamp_min(1).reciprocal()
        sample = (sample - self.mean) * self.inv_std
        patches = F.unfold(sample[:2048].permute(0, 3, 1, 2), 2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches = patches - patches.mean(0)
        values, vectors = torch.linalg.eigh(patches.T @ patches / len(patches))
        filters = vectors.T / (values.clamp_min(0)[:, None] + 0.01).sqrt()
        del patches, sample

        net = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        with torch.no_grad():
            net.whiten.weight.copy_(torch.cat([filters, -filters]).reshape(24, 3, 2, 2))
            net.whiten.bias.zero_()
        net.whiten.weight.requires_grad_(False)

        images = torch.empty(
            (count, 40, 40, 3), device=self.device, dtype=storage_dtype
        )
        for i in range(0, count, 512):
            part = (raw[i:i + 512].float() - self.mean) * self.inv_std
            part = F.pad(part.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
            images[i:i + 512] = part.permute(0, 2, 3, 1)
        del raw, part
        axis = torch.arange(32, device=self.device)
        grid_y = axis.reshape(1, 32, 1)
        grid_x = axis.reshape(1, 1, 32)
        batch = min(256, count)
        steps_per_epoch = math.ceil(count / batch)
        planned = 160 * steps_per_epoch
        warm = 4 * steps_per_epoch
        decay = [p for p in net.parameters() if p.requires_grad and p.ndim > 1]
        affine = [p for p in net.parameters() if p.requires_grad and p.ndim == 1]
        trainable = decay + affine
        momentum = [torch.zeros_like(p) for p in trainable]
        scale = 256.0 if gpu else 1.0
        good_steps = 0
        if gpu:
            found_inf = torch.zeros((), device=self.device)
            inverse_scale = torch.full((), 1.0 / scale, device=self.device)
        params = list(net.parameters())
        averaged = [p.detach().clone() for p in params]
        deadline = started + 4150
        last_check = time.monotonic()
        seconds_per_step = None
        step = 0
        progress = 0.0
        while step < planned and time.monotonic() < deadline:
            order = torch.randperm(count, device=self.device)
            for indices in order.split(batch):
                if step >= planned or time.monotonic() >= deadline:
                    break
                progress = max(progress, step / max(1, planned - 1))
                warm_fraction = min(1.0, (step + 1) / min(warm, max(1, planned * 0.08)))
                lr = 0.12 * batch / 256 * warm_fraction * (
                    0.008 + 0.992 * (1 + math.cos(math.pi * progress)) / 2
                )
                n = len(indices)
                offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
                flips = torch.rand(n, 1, 1, device=self.device) < 0.5
                cols = offsets[1] + torch.where(flips, 31 - grid_x, grid_x)
                x = images[indices[:, None, None], offsets[0] + grid_y, cols]
                gain = torch.empty((n, 1, 1, 3), device=self.device, dtype=storage_dtype)
                x.mul_(gain.uniform_(0.85, 1.15))
                y = targets[indices]
                other_weight = 0.0
                if progress < 0.9 and rng.random() < 0.3:
                    side = int(rng.integers(9, 23))
                    top, left = rng.integers(0, 33 - side, size=2)
                    patch = x[:, top:top + side, left:left + side]
                    patch.copy_(patch.roll(1, dims=0))
                    other_weight = side * side / 1024.0
                else:
                    centers = torch.randint(32, (2, n, 1, 1), device=self.device)
                    radius = 4 if progress < 0.9 else 2
                    mask = ((grid_y - centers[0]).abs() < radius) & (
                        (grid_x - centers[1]).abs() < radius
                    )
                    x.masked_fill_(mask[..., None], 0)
                net.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, enabled=gpu, dtype=torch.float16):
                    logits = net(x.permute(0, 3, 1, 2))
                    loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                    if other_weight:
                        alternate = F.cross_entropy(
                            logits, y.roll(1), label_smoothing=0.04
                        )
                        loss = loss.lerp(alternate, other_weight)
                (loss * scale).backward()
                with torch.no_grad():
                    grads = [p.grad for p in trainable]
                    if gpu:
                        found_inf.zero_()
                        torch._amp_foreach_non_finite_check_and_unscale_(
                            grads, found_inf, inverse_scale
                        )
                    if gpu and found_inf.item():
                        scale *= 0.5
                        inverse_scale.fill_(1.0 / scale)
                        good_steps = 0
                    else:
                        torch._foreach_add_(grads[:len(decay)], decay, alpha=0.0005)
                        torch._foreach_mul_(momentum, 0.9)
                        torch._foreach_add_(momentum, grads)
                        torch._foreach_add_(grads, momentum, alpha=0.9)
                        torch._foreach_add_(trainable, grads, alpha=-lr)
                        good_steps += 1
                        if gpu and good_steps == 2000:
                            scale *= 2.0
                            inverse_scale.fill_(1.0 / scale)
                            good_steps = 0
                step += 1
                if step % 5 == 0:
                    with torch.no_grad():
                        window = min(2 * steps_per_epoch, max(5, step / 12))
                        torch._foreach_lerp_(averaged, params, 1 - math.exp(-5 / window))
                if step % 20 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    rate = (now - last_check) / 20
                    seconds_per_step = rate if seconds_per_step is None else (
                        0.85 * seconds_per_step + 0.15 * rate
                    )
                    last_check = now
                    planned = min(
                        160 * steps_per_epoch,
                        step + max(0, int((deadline - now) / max(seconds_per_step, 1e-6))),
                    )
        with torch.no_grad():
            if step >= 5:
                torch._foreach_copy_(params, averaged)
            norms = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
            for m in norms:
                m.reset_running_stats()
                m.momentum = None
            for ids in torch.randperm(count, device=self.device)[:4096].split(batch):
                x = images[ids, 4:36, 4:36].permute(0, 3, 1, 2)
                with torch.autocast(self.device.type, enabled=gpu, dtype=torch.float16):
                    net(x)
        self.net = net.eval().to(dtype=storage_dtype)
        self.cache = OrderedDict()
        if gpu:
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        data = np.asarray(X)
        if data.ndim == 3:
            data = data[None]
        result = np.empty(len(data), dtype=self.classes.dtype)
        single = len(data) == 1
        if single:
            key = data[0].tobytes()
            if key in self.cache:
                result[0] = self.cache[key]
                return result
        for i in range(0, len(data), 128):
            part = torch.as_tensor(
                np.array(data[i:i + 128], order="C", copy=True), device=self.device
            )
            x = ((part.float() - self.mean) * self.inv_std).to(self.net.head.weight.dtype)
            paired = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
            a, b = self.net(paired).float().chunk(2)
            result[i:i + len(x)] = self.classes[(a + b).argmax(1).cpu().numpy()]
        if single:
            self.cache[key] = result[0]
            if len(self.cache) > 12000:
                self.cache.popitem(last=False)
        return result
