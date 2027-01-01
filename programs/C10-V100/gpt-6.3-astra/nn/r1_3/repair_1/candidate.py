import math
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 8)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        s = self.expand(F.silu(self.reduce(s)))
        return x * torch.sigmoid(s)


class _Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, use_se):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride, 1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, 1, 1, bias=False
        )
        self.se = _SE(out_channels) if use_se else nn.Identity()
        self.projection = (
            nn.Conv2d(in_channels, out_channels, 1, stride, bias=False)
            if stride != 1 or in_channels != out_channels
            else None
        )

    def forward(self, x):
        h = F.silu(self.bn1(x))
        skip = x if self.projection is None else self.projection(h)
        h = self.conv1(h)
        h = self.conv2(F.silu(self.bn2(h)))
        return skip + self.se(h)


class _WideResNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        channels = 32
        for stage, width in enumerate((96, 192, 384)):
            for block in range(4):
                stride = 2 if stage > 0 and block == 0 else 1
                layers.append(_Block(channels, width, stride, stage > 0))
                channels = width
        self.blocks = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(channels)
        self.fc = nn.Linear(channels, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, _SE):
                nn.init.normal_(module.expand.weight, std=0.01)
                nn.init.constant_(module.expand.bias, 1.0)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = F.silu(self.bn(x))
        return self.fc(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, mean, inv_std, rng):
        self.device = device
        self.mean = mean
        self.inv_std = inv_std
        self.rng = rng

        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.x = (axis - 15.5).view(1, 1, 32)
        self.y = (axis - 15.5).view(1, 32, 1)
        self.ix = axis.view(1, 1, 1, 32)
        self.iy = axis.view(1, 1, 32, 1)
        self.gray = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 3, 1, 1)

    def _equalize(self, x):
        n = x.shape[0]
        values = x.round().clamp_(0, 255).long().reshape(n * 3, -1)
        hist = torch.zeros(
            (n * 3, 256), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(
            1, values, torch.ones_like(values, dtype=torch.float32)
        )
        cdf = hist.cumsum(1)
        first = torch.where(
            hist > 0, cdf, torch.full_like(cdf, 1025.0)
        ).amin(1, keepdim=True)
        lut = ((cdf - first) * (255.0 / (1024.0 - first).clamp_min(1)))
        lut = lut.clamp_(0, 255)
        result = lut.gather(1, values).reshape_as(x)
        return torch.where(first.view(n, 3, 1, 1) < 1024, result, x)

    def _photometric(self, x, op, magnitude, active):
        n = x.shape[0]
        m = magnitude.view(n, 1, 1, 1)
        mask = active.view(n, 1, 1, 1)
        if op == 5:
            out = x * (1.0 + 0.85 * m)
        elif op == 6:
            gray = (x * self.gray).sum(1, keepdim=True)
            out = x + (x - gray) * (0.9 * m)
        elif op == 7:
            gray = (x * self.gray).sum(1, keepdim=True)
            center = gray.mean((2, 3), keepdim=True)
            out = x + (x - center) * (0.9 * m)
        elif op == 8:
            smooth = F.avg_pool2d(
                x, 3, stride=1, padding=1, count_include_pad=False
            )
            out = x + (x - smooth) * (1.4 * m)
        elif op == 9:
            threshold = 256.0 - 170.0 * m.abs()
            out = torch.where(x >= threshold, 255.0 - x, x)
        elif op == 10:
            levels = torch.pow(2.0, (1.0 + 3.0 * m.abs()).round())
            out = torch.floor(x / levels) * levels
        elif op == 11:
            lo = x.amin((2, 3), keepdim=True)
            hi = x.amax((2, 3), keepdim=True)
            out = torch.where(
                hi > lo,
                (x - lo) * (255.0 / (hi - lo).clamp_min(1.0)),
                x,
            )
        elif op == 12:
            out = self._equalize(x)
        else:
            return x
        return torch.where(mask, out.clamp_(0, 255), x)

    def __call__(self, images, targets, strength, mix_probability):
        n = images.shape[0]
        device = self.device

        x = images.permute(0, 3, 1, 2).float()
        randoms = torch.rand((10, n, 1, 1), device=device)
        dx = torch.floor(randoms[0] * 9.0) - 4.0
        dy = torch.floor(randoms[1] * 9.0) - 4.0
        flip = torch.where(randoms[2] < 0.5, -1.0, 1.0)

        gx = self.x * flip
        gy = self.y.expand(n, 32, 1)
        photo = []

        ops = self.rng.integers(0, 14, size=2)
        for k, op_value in enumerate(ops):
            op = int(op_value)
            magnitude = (
                0.15 + 0.58 * randoms[3 + k * 3]
            ) * strength
            magnitude = torch.where(
                randoms[4 + k * 3] < 0.5, -magnitude, magnitude
            )
            active = randoms[5 + k * 3] < 0.82
            m = magnitude * active

            if op == 0:
                angle = m * (math.pi / 6.0)
                c, s = torch.cos(angle), torch.sin(angle)
                gx, gy = c * gx - s * gy, s * gx + c * gy
            elif op == 1:
                gx = gx + 0.30 * m * gy
            elif op == 2:
                gy = gy + 0.30 * m * gx
            elif op == 3:
                dx = dx + 7.0 * m
            elif op == 4:
                dy = dy + 7.0 * m
            elif op < 13:
                photo.append((op, magnitude, active))

        gx = ((gx + dx) / 16.0).expand(n, 32, 32)
        gy = ((gy + dy) / 16.0).expand(n, 32, 32)
        grid = torch.stack((gx, gy), dim=-1)
        x = F.grid_sample(
            x,
            grid,
            mode="nearest",
            padding_mode="reflection",
            align_corners=False,
        )

        for op, magnitude, active in photo:
            x = self._photometric(x, op, magnitude, active)

        x = (x - self.mean) * self.inv_std
        draw = self.rng.random()

        if draw < 0.75 * mix_probability and n > 1:
            perm = torch.randperm(n, device=device)
            lam = float(self.rng.beta(1.0, 1.0))
            width = int(round(32.0 * math.sqrt(1.0 - lam)))
            cx, cy = self.rng.integers(0, 32, size=2)
            x0 = max(0, int(cx) - width // 2)
            x1 = min(32, int(cx) + (width + 1) // 2)
            y0 = max(0, int(cy) - width // 2)
            y1 = min(32, int(cy) + (width + 1) // 2)
            x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
            lam = 1.0 - ((x1 - x0) * (y1 - y0)) / 1024.0
            targets = targets * lam + targets[perm] * (1.0 - lam)
        elif draw < mix_probability and n > 1:
            perm = torch.randperm(n, device=device)
            lam = float(self.rng.beta(0.2, 0.2))
            lam = max(lam, 1.0 - lam)
            x = torch.lerp(x, x[perm], 1.0 - lam)
            targets = torch.lerp(targets, targets[perm], 1.0 - lam)
        else:
            centers = torch.randint(
                0, 32, (2, n, 1, 1, 1), device=device
            )
            half = max(4, int(round(8 * strength)))
            mask = (
                (self.ix >= centers[0] - half)
                & (self.ix < centers[0] + half)
                & (self.iy >= centers[1] - half)
                & (self.iy < centers[1] + half)
            )
            x.masked_fill_(mask, 0.0)

        return x.contiguous(memory_format=torch.channels_last), targets


class Classifier:
    def __init__(self):
        default_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(os.getenv("HL_DEVICE", default_device))
        self.epochs = int(os.getenv("HL_EPOCHS", "360"))
        self.batch = int(os.getenv("HL_BATCH", "256"))
        self.lr = float(os.getenv("HL_LR", "0.18"))

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4140.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            total_memory = torch.cuda.get_device_properties(
                self.device
            ).total_memory
            fraction = min(
                0.74, (total_memory - 4.25 * 1024**3) / total_memory
            )
            if fraction > 0:
                torch.cuda.set_per_process_memory_fraction(
                    fraction,
                    self.device.index
                    if self.device.index is not None
                    else torch.cuda.current_device(),
                )

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        classes = len(self.classes)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device,
        )
        labels = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )

        channel_sum = torch.zeros(
            3, device=self.device, dtype=torch.float64
        )
        channel_square = torch.zeros_like(channel_sum)
        for chunk in images.split(1024):
            values = chunk.float()
            channel_sum += values.sum((0, 1, 2), dtype=torch.float64)
            channel_square += values.square().sum(
                (0, 1, 2), dtype=torch.float64
            )
        mean = channel_sum / (n * 1024)
        variance = channel_square / (n * 1024) - mean.square()
        self.mean = mean.float().view(1, 3, 1, 1)
        self.inv_std = variance.clamp_min(1.0).rsqrt().float().view(
            1, 3, 1, 1
        )
        del values, channel_sum, channel_square

        targets = F.one_hot(labels, classes).float()
        targets.mul_(0.96).add_(0.04 / classes)
        augment = _Augment(self.device, self.mean, self.inv_std, rng)

        net = _WideResNet(classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _WideResNet(classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        decay = []
        no_decay = []
        for p in net.parameters():
            if p.ndim > 1:
                decay.append(p)
            else:
                no_decay.append(p)

        batch = min(self.batch, n)
        peak_lr = self.lr * (batch / 256.0) ** 0.75
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=peak_lr,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )
        scaler = torch.amp.GradScaler(
            "cuda", enabled=cuda, init_scale=4096.0, growth_interval=1000
        )

        source = list(net.parameters()) + [
            b for b in net.buffers() if b.is_floating_point()
        ]
        averaged = list(ema.parameters()) + [
            b for b in ema.buffers() if b.is_floating_point()
        ]

        steps_per_epoch = max(1, n // batch)
        ema_interval = 5
        global_step = 0
        progress = 0.0
        estimated_epoch_time = None
        stop = False
        last_ema_step = 0

        for epoch in range(self.epochs):
            epoch_start = time.monotonic()
            remaining_time = deadline - epoch_start
            if remaining_time <= 0:
                break

            if estimated_epoch_time is None:
                remaining_epochs = float(self.epochs - epoch)
            else:
                time_epochs = remaining_time / (
                    1.025 * estimated_epoch_time
                )
                remaining_epochs = min(
                    float(self.epochs - epoch), max(1.0, time_epochs)
                )

            progress_step = (1.0 - progress) / (
                remaining_epochs * steps_per_epoch
            )
            order = torch.randperm(n, device=self.device)
            order = order[:steps_per_epoch * batch].view(
                steps_per_epoch, batch
            )

            for step in range(steps_per_epoch):
                p = min(1.0, progress)
                warmup = min(1.0, (global_step + 1) / (
                    5.0 * steps_per_epoch
                ))
                cosine = 0.5 * (1.0 + math.cos(math.pi * p))
                lr = peak_lr * (0.015 + 0.985 * cosine)
                lr *= 0.08 + 0.92 * warmup
                for group in optimizer.param_groups:
                    group["lr"] = lr

                tail = min(1.0, max(0.0, (1.0 - p) / 0.17))
                strength = 0.65 + 0.35 * tail
                mix_probability = 0.42 * tail
                idx = order[step]
                x, y = augment(
                    images[idx], targets[idx], strength, mix_probability
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                global_step += 1
                progress = min(1.0, progress + progress_step)

                if (
                    global_step % ema_interval == 0
                    or step + 1 == steps_per_epoch
                ):
                    elapsed_steps = global_step - last_ema_step
                    horizon = steps_per_epoch * (1.5 + 1.5 * tail)
                    alpha = 1.0 - math.exp(-elapsed_steps / horizon)
                    alpha = max(alpha, elapsed_steps / global_step)
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            averaged, source, min(1.0, alpha)
                        )
                    last_ema_step = global_step

                if step % 32 == 31:
                    if cuda:
                        torch.cuda.synchronize(self.device)
                    if time.monotonic() >= deadline:
                        stop = True
                        break

            if cuda:
                torch.cuda.synchronize(self.device)
            epoch_time = time.monotonic() - epoch_start

            if epoch == 0 or epoch == 1:
                estimated_epoch_time = epoch_time
            else:
                estimated_epoch_time = (
                    0.80 * estimated_epoch_time + 0.20 * epoch_time
                )

            if stop or progress >= 0.999999:
                break
            if deadline - time.monotonic() < 0.85 * estimated_epoch_time:
                break

        self.net = ema.eval()
        del optimizer, net, source, averaged, decay, no_decay
        del images, targets, labels, augment, scaler

        if cuda:
            self.net.half()
            for module in self.net.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.float()
            self.inference_dtype = torch.float16
        else:
            self.inference_dtype = torch.float32

        axis = torch.arange(32, device=self.device)
        offsets = torch.tensor(
            [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]],
            device=self.device,
        )
        rows = axis.view(1, 32, 1) + offsets[:, 0, None, None]
        cols = axis.view(1, 1, 32) + offsets[:, 1, None, None]
        rows = torch.where(rows < 0, -rows, rows)
        rows = torch.where(rows > 31, 62 - rows, rows)
        cols = torch.where(cols < 0, -cols, cols)
        cols = torch.where(cols > 31, 62 - cols, cols)
        indices = rows * 32 + cols
        self.view_indices = torch.cat(
            (indices, indices.flip(2)), dim=0
        ).reshape(-1)
        self.view_weights = torch.tensor(
            [0.25, 0.0625, 0.0625, 0.0625, 0.0625] * 2,
            dtype=torch.float32,
            device=self.device,
        ).view(10, 1)
        self.inference_mean = self.mean.reshape(1, 1, 1, 3)
        self.inference_scale = self.inv_std.reshape(1, 1, 1, 3)

        with torch.inference_mode():
            example = torch.zeros(
                (32, 32, 3), dtype=torch.uint8, device=self.device
            )
            for _ in range(3):
                self._predict_one(example)
            if cuda:
                torch.cuda.synchronize(self.device)

        return self

    def _predict_one(self, image):
        views = image.reshape(1024, 3).index_select(
            0, self.view_indices
        ).reshape(10, 32, 32, 3)
        views = (
            (views.float() - self.inference_mean) * self.inference_scale
        )
        views = views.to(self.inference_dtype).permute(0, 3, 1, 2)
        logits = self.net(views).float()
        scores = (logits * self.view_weights).sum(0)
        return scores.argmax()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        images = torch.as_tensor(
            np.ascontiguousarray(X),
            dtype=torch.uint8,
            device=self.device,
        )
        if len(images) == 1:
            index = self._predict_one(images[0]).item()
            return self.classes[index:index + 1].copy()

        outputs = []
        for chunk in images.split(128):
            predictions = torch.stack(
                [self._predict_one(image) for image in chunk]
            )
            outputs.append(predictions.cpu().numpy())
        return self.classes[np.concatenate(outputs)]
