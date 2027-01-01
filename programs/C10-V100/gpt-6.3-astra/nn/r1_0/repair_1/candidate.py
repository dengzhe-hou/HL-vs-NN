import math
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ConvBN(nn.Sequential):
    def __init__(self, cin, cout, kernel=3, stride=1):
        super().__init__(
            nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False),
            nn.BatchNorm2d(cout),
        )


class _Residual(nn.Module):
    def __init__(self, channels, drop=0.0):
        super().__init__()
        self.conv1 = _ConvBN(channels, channels)
        self.conv2 = _ConvBN(channels, channels)
        self.drop = drop

    def forward(self, x):
        z = F.gelu(self.conv1(x))
        z = self.conv2(z)
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.empty(
                (len(x), 1, 1, 1), device=x.device, dtype=x.dtype
            ).bernoulli_(keep)
            z = z * (mask / keep)
        return F.gelu(x + z)


class _Stage(nn.Sequential):
    def __init__(self, cin, cout, depth, drop):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(cout),
            nn.GELU(),
            *[_Residual(cout, drop * (i + 1) / depth) for i in range(depth)]
        )


class _WhitenNet(nn.Module):
    def __init__(self, classes, widths, depths, drop):
        super().__init__()
        self.whiten = nn.Conv2d(3, 24, 2, padding=1, bias=True)
        self.whiten.weight.requires_grad_(False)
        self.features = nn.Sequential(
            nn.GELU(),
            _Stage(24, widths[0], depths[0], drop * 0.3),
            _Stage(widths[0], widths[1], depths[1], drop * 0.65),
            _Stage(widths[1], widths[2], depths[2], drop),
        )
        self.head = nn.Linear(widths[-1], classes)
        nn.init.zeros_(self.whiten.bias)

    def forward(self, x):
        x = self.features(self.whiten(x))
        return self.head(x.mean((2, 3)))


class _BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.conv1 = _ConvBN(cin, cout, stride=stride)
        self.conv2 = _ConvBN(cout, cout)
        self.shortcut = (
            nn.Identity() if cin == cout and stride == 1 else
            nn.Sequential(
                nn.AvgPool2d(stride, stride),
                _ConvBN(cin, cout, kernel=1),
            )
        )
        self.drop = drop

    def forward(self, x):
        z = F.silu(self.conv1(x))
        z = self.conv2(z)
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.empty(
                (len(x), 1, 1, 1), device=x.device, dtype=x.dtype
            ).bernoulli_(keep)
            z = z * (mask / keep)
        return F.silu(self.shortcut(x) + z)


class _CifarResNet(nn.Module):
    def __init__(self, classes, widths, depths, drop):
        super().__init__()
        layers = [_ConvBN(3, widths[0]), nn.SiLU()]
        cin = widths[0]
        number = 0
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for i in range(depth):
                number += 1
                stride = 2 if stage and i == 0 else 1
                layers.append(
                    _BasicBlock(cin, cout, stride, drop * number / sum(depths))
                )
                cin = cout
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(cin, classes)
        for module in self.modules():
            if isinstance(module, _BasicBlock):
                nn.init.constant_(module.conv2[1].weight, 0.5)

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


class Classifier:
    def __init__(self):
        self.device = torch.device(
            os.getenv("HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch = 256
        self.models = []

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _make_model(self, variant):
        k = len(self.classes)
        if variant == 0:
            model = _WhitenNet(k, (64, 192, 384), (1, 1, 1), 0.04)
        elif variant == 1:
            model = _CifarResNet(k, (64, 128, 256, 512), (2, 2, 2, 2), 0.08)
        elif variant == 2:
            model = _WhitenNet(k, (64, 224, 384), (1, 2, 1), 0.08)
        elif variant == 3:
            model = _CifarResNet(k, (64, 160, 320), (3, 3, 3), 0.10)
        else:
            model = _WhitenNet(k, (80, 224, 448), (1, 1, 2), 0.08)
        return model.to(device=self.device, memory_format=torch.channels_last)

    @torch.no_grad()
    def _whitening(self, images):
        sample = images[:2048].float()
        patches = (
            sample.unfold(2, 2, 2)
            .unfold(3, 2, 2)
            .permute(0, 2, 3, 1, 4, 5)
            .reshape(-1, 12)
        )
        cov = patches.T @ patches / len(patches)
        values, vectors = torch.linalg.eigh(cov)
        filters = vectors.T / (values.clamp_min(0)[:, None] + 0.04).sqrt()
        filters = filters.reshape(12, 3, 2, 2)
        return torch.cat((filters, -filters), dim=0)

    def _prepare_coordinates(self):
        axis = torch.arange(32, device=self.device, dtype=torch.float32)
        self._axis = axis
        self._px = axis.view(1, 1, 32)
        self._py = axis.view(1, 32, 1)
        self._gx = (self._px - 15.5) / 16.0
        self._gy = (self._py - 15.5) / 16.0
        self._rows = torch.arange(self.batch, device=self.device)[:, None, None]

    @torch.no_grad()
    def _augment(self, images, indices, strength, operation, geometric):
        n = len(indices)
        dev = self.device
        r = torch.rand((10, n, 1, 1), device=dev)
        dx = (r[0] * 9).floor() - 4
        dy = (r[1] * 9).floor() - 4
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)

        if geometric:
            active = (r[3] < 0.55).float() * strength
            angle = (r[4] - 0.5) * 0.52 * active
            shear = (r[5] - 0.5) * 0.30 * active
            scale = 1.0 + (r[6] - 0.5) * 0.16 * active
            c = angle.cos() * scale
            s = angle.sin() * scale
            xx = self._gx * flip
            gx = c * xx + (shear - s) * self._gy + dx / 16.0
            gy = s * xx + c * self._gy + dy / 16.0
            grid = torch.stack((gx, gy), dim=-1)
            x = F.grid_sample(
                images[indices].float(),
                grid,
                mode="bilinear",
                padding_mode="reflection",
                align_corners=False,
            )
        else:
            rows = (self._py + dy).long()
            cols = (
                torch.where(flip < 0, 31.0 - self._px, self._px) + dx
            ).long()
            rows = torch.minimum(rows.abs(), 62 - rows)
            cols = torch.minimum(cols.abs(), 62 - cols)
            x = images.permute(0, 2, 3, 1)[
                indices[:, None, None], rows, cols
            ].permute(0, 3, 1, 2).float()

        amount = ((r[7] - 0.5) * 2.0 * strength).unsqueeze(1)
        apply = (r[8] < 0.65).unsqueeze(1)
        if operation == 0:
            z = x + amount * 0.72
        elif operation == 1:
            m = x.mean((2, 3), keepdim=True)
            z = m + (x - m) * (1.0 + amount * 0.65)
        elif operation == 2:
            rgb = x * self._std + self._mean
            gray = (
                rgb[:, 0:1] * 0.299
                + rgb[:, 1:2] * 0.587
                + rgb[:, 2:3] * 0.114
            )
            z = (gray + (rgb - gray) * (1.0 + amount * 0.85) - self._mean) / self._std
        elif operation == 3:
            blurred = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
            z = x + amount * (x - blurred) * 1.25
        elif operation == 4:
            rgb = x * self._std + self._mean
            threshold = 1.0 - 0.35 * strength * r[9].unsqueeze(1)
            z = (torch.where(rgb > threshold, 1.0 - rgb, rgb) - self._mean) / self._std
            apply = (r[8] < 0.35).unsqueeze(1)
        elif operation == 5:
            low = x.amin((2, 3), keepdim=True)
            high = x.amax((2, 3), keepdim=True)
            rgb = (x - low) / (high - low).clamp_min(0.15)
            z = x.lerp((rgb - self._mean) / self._std, 0.65 * strength)
        elif operation == 6:
            rgb = x * self._std + self._mean
            levels = torch.where(r[9] < 0.5, 15.0, 31.0).unsqueeze(1)
            z = ((rgb * levels).round() / levels - self._mean) / self._std
        else:
            z = x

        x = torch.where(apply, z, x)
        x = torch.maximum(torch.minimum(x, self._upper), self._lower)
        return x.contiguous(memory_format=torch.channels_last)

    @torch.no_grad()
    def _mix(self, x, y, mode, strength, rng):
        n = len(x)
        dev = x.device
        if mode == 1:
            lam = float(rng.beta(1.0, 1.0))
            side = max(1, int(32 * math.sqrt(1.0 - lam)))
            cx = int(rng.integers(32))
            cy = int(rng.integers(32))
            x0 = max(0, cx - side // 2)
            x1 = min(32, cx + (side + 1) // 2)
            y0 = max(0, cy - side // 2)
            y1 = min(32, cy + (side + 1) // 2)
            perm = torch.randperm(n, device=dev)
            x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
            fraction = (x1 - x0) * (y1 - y0) / 1024.0
            y = y.lerp(y[perm], fraction)
        elif mode == 2:
            lam = float(rng.beta(0.25, 0.25))
            lam = min(lam, 1.0 - lam)
            perm = torch.randperm(n, device=dev)
            x = x.lerp(x[perm], lam)
            y = y.lerp(y[perm], lam)
        else:
            r = torch.rand((4, n, 1, 1), device=dev)
            side = (8 + 9 * r[2]).floor() * strength
            mask = (
                ((self._px - (r[0] * 32).floor()).abs() < side * 0.5)
                & ((self._py - (r[1] * 32).floor()).abs() < side * 0.5)
                & (r[3] < 0.80)
            )
            x.masked_fill_(mask[:, None], 0.0)
        return x, y

    @staticmethod
    @torch.no_grad()
    def _update_average(average, net, decay):
        torch._foreach_lerp_(
            list(average.parameters()), list(net.parameters()), 1.0 - decay
        )
        avg_buffers = [v for v in average.buffers() if v.is_floating_point()]
        net_buffers = [v for v in net.buffers() if v.is_floating_point()]
        if avg_buffers:
            torch._foreach_lerp_(avg_buffers, net_buffers, 1.0 - decay)

    def _train_one(self, images, targets, variant, rng, seconds, deadline):
        started = time.monotonic()
        stop_at = min(deadline, started + seconds)
        net = self._make_model(variant)
        if isinstance(net, _WhitenNet):
            with torch.no_grad():
                net.whiten.weight.copy_(self._filters)
        average = self._make_model(variant)
        average.load_state_dict(net.state_dict())
        average.requires_grad_(False).eval()
        net.train()

        decay_params = []
        other_params = []
        for p in net.parameters():
            if p.requires_grad:
                (decay_params if p.ndim > 1 else other_params).append(p)

        peak_lr = 0.20 if isinstance(net, _WhitenNet) else 0.18
        weight_decay = 0.0005 if variant != 2 else 0.0004
        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": weight_decay},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=peak_lr * 0.05,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler(
            "cuda", enabled=use_amp, init_scale=1024.0, growth_interval=1000
        )
        n = len(images)
        steps = (n + self.batch - 1) // self.batch
        max_epochs = (190, 200, 210, 200, 210)[variant]
        target_epochs = max_epochs
        epoch_times = []
        epoch = 0
        step = 0
        avg_initialized = False
        finished = False
        progress_floor = 0.0

        while epoch < target_epochs and not finished:
            epoch_start = time.monotonic()
            if epoch_start >= stop_at - 4.0:
                break
            if epoch_times:
                estimate = float(np.median(epoch_times[-6:]))
                remaining = max(0.0, stop_at - epoch_start - 5.0)
                possible = int(remaining / max(estimate * 1.025, 0.001))
                if epoch <= 4:
                    target_epochs = min(max_epochs, epoch + max(1, possible))
                else:
                    target_epochs = min(target_epochs, epoch + max(1, possible))

            order = torch.randperm(n, device=self.device)
            for batch_id, indices in enumerate(order.split(self.batch)):
                if batch_id % 32 == 0:
                    self._sync()
                    if time.monotonic() >= stop_at - 3.0:
                        finished = True
                        break

                position = epoch + batch_id / steps
                progress = min(1.0, position / max(1, target_epochs))
                progress = max(progress_floor, progress)
                progress_floor = progress
                warmup = min(5.0, max(1.0, target_epochs * 0.07))
                if position < warmup:
                    factor = 0.05 + 0.95 * position / warmup
                else:
                    phase = (position - warmup) / max(1.0, target_epochs - warmup)
                    factor = 0.002 + 0.998 * 0.5 * (
                        1.0 + math.cos(math.pi * min(1.0, phase))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = peak_lr * factor

                tail = min(1.0, max(0.0, (1.0 - progress) / 0.14))
                strength = 0.55 + 0.45 * tail
                geometric = rng.random() < (0.43 if variant % 2 else 0.35) * tail
                operation = int(rng.integers(0, 9))
                x = self._augment(images, indices, strength, operation, geometric)
                y = targets[indices]
                choice = rng.random()
                cut_prob = (0.32 if variant in (1, 2, 4) else 0.24) * tail
                mix_prob = (0.08 if variant in (0, 3) else 0.05) * tail
                mode = 1 if choice < cut_prob else (
                    2 if choice < cut_prob + mix_prob else 0
                )
                x, y = self._mix(x, y, mode, strength, rng)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=use_amp,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 5 == 0:
                    if not avg_initialized:
                        average.load_state_dict(net.state_dict())
                        avg_initialized = True
                    else:
                        window = min(220.0, max(10.0, step * 0.12))
                        decay = math.exp(-5.0 / window)
                        self._update_average(average, net, decay)

            self._sync()
            epoch_times.append(time.monotonic() - epoch_start)
            epoch += 1

        if not avg_initialized:
            average.load_state_dict(net.state_dict())
        elif step % 5:
            self._update_average(average, net, 0.97)

        del optimizer, scaler, net
        average.eval()
        if use_amp:
            average.half()
        return average, epoch, time.monotonic() - started

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        deadline = started + 4140.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        if self.device.type == "cuda":
            if self.device.index is not None:
                torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True

        self.models = []
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self._prepare_coordinates()
        raw = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        ).permute(0, 3, 1, 2)
        images = raw.float().mul_(1.0 / 255.0)
        del raw
        std, mean = torch.std_mean(images, dim=(0, 2, 3), correction=0)
        self._mean = mean.view(1, 3, 1, 1)
        self._std = std.clamp_min(1e-4).view(1, 3, 1, 1)
        self._lower = -self._mean / self._std
        self._upper = (1.0 - self._mean) / self._std
        images.sub_(self._mean).div_(self._std)
        images = images.contiguous(memory_format=torch.channels_last)
        self._filters = self._whitening(images)
        if self.device.type == "cuda":
            images = images.half()

        labels = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        targets = F.one_hot(labels, num_classes=len(self.classes)).float()
        targets.mul_(0.92).add_(0.08 / len(self.classes))
        self._sync()

        durations = []
        for variant in range(5):
            remaining = deadline - time.monotonic()
            if variant == 0:
                allocation = min(remaining, 1930.0)
            elif variant == 1:
                allocation = min(remaining, max(1550.0, remaining * 0.57))
            elif variant == 2:
                if remaining < max(350.0, durations[0] * 0.50):
                    break
                allocation = min(remaining, max(1200.0, remaining * 0.65))
            elif variant == 3:
                if remaining < max(500.0, durations[1] * 0.60):
                    break
                allocation = remaining
            else:
                if remaining < max(450.0, durations[0] * 0.75):
                    break
                allocation = remaining
            if remaining < 60.0:
                break

            model, epochs, duration = self._train_one(
                images, targets, variant, rng, allocation, deadline
            )
            durations.append(duration)
            if epochs >= 20 or not self.models:
                self.models.append(model)
            else:
                del model
                break

        del images, targets, labels, self._filters
        self._inference_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self._view_weights = torch.tensor(
            [0.28, 0.28, 0.055, 0.055, 0.055, 0.055,
             0.055, 0.055, 0.055, 0.055],
            dtype=torch.float32,
            device=self.device,
        )
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = False
        with torch.inference_mode():
            self._predict_chunk(np.ascontiguousarray(X_train[:1]))
        self._sync()
        return self

    @torch.inference_mode()
    def _predict_chunk(self, x):
        images = torch.as_tensor(
            np.ascontiguousarray(x), device=self.device
        ).permute(0, 3, 1, 2).float()
        images.mul_(1.0 / 255.0).sub_(self._mean).div_(self._std)
        padded = F.pad(images, (1, 1, 1, 1), mode="reflect")
        views = [
            images,
            padded[:, :, :32, 1:33],
            padded[:, :, 2:34, 1:33],
            padded[:, :, 1:33, :32],
            padded[:, :, 1:33, 2:34],
        ]
        stacked = torch.stack(views, dim=1)
        stacked = torch.stack((stacked, stacked.flip(-1)), dim=2)
        batch = stacked.reshape(-1, 3, 32, 32).to(
            dtype=self._inference_dtype, memory_format=torch.channels_last
        )
        scores = None
        for model in self.models:
            logits = model(batch).float().reshape(len(images), 10, -1)
            logits = (logits * self._view_weights[None, :, None]).sum(1)
            scores = logits if scores is None else scores + logits
        return scores.argmax(1).cpu().numpy()

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(X) <= 32:
            return self.classes[self._predict_chunk(X)]
        predictions = [
            self._predict_chunk(X[i:i + 32]) for i in range(0, len(X), 32)
        ]
        return self.classes[np.concatenate(predictions)]
