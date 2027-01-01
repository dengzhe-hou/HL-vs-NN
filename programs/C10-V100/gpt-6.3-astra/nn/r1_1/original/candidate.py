import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )

    def forward(self, x):
        z = F.silu(self.bn1(x), inplace=True)
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z), inplace=True))
        return z + residual


class _WideResNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        blocks = []
        cin = 16
        for width, count, stride in ((96, 4, 1), (192, 4, 2), (384, 4, 2)):
            for j in range(count):
                blocks.append(_WideBlock(cin, width, stride if j == 0 else 1))
                cin = width
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = F.silu(self.bn(x), inplace=True)
        return self.fc(x.mean((2, 3)))


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch = 256
        self.max_epochs = 240
        self.fit_seconds = 4120.0

    def _setup_augmentation(self, images):
        device = self.device
        self._mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=device
        ).view(1, 1, 1, 3)
        self._std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=device
        ).view(1, 1, 1, 3)
        self._invstd = self._std.reciprocal()
        self._gray = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 1, 1, 3)
        axis = torch.arange(32, device=device)
        self._row = axis.view(1, 32, 1)
        self._col = axis.view(1, 1, 32)
        self._batch_idx = torch.arange(self.batch, device=device).view(-1, 1, 1)
        self._xx = (self._col.float() - 15.5) / 16.0
        self._yy = (self._row.float() - 15.5) / 16.0
        self._lut_axis = torch.arange(256, device=device).view(1, 1, 256)
        self._padded = F.pad(
            images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect"
        ).permute(0, 2, 3, 1).contiguous()

    def _crop(self, indices):
        n = indices.shape[0]
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = self._row + offsets[0]
        cols = torch.where(flip, 31 - self._col, self._col) + offsets[1]
        return self._padded[indices[:, None, None], rows, cols].float().mul_(1.0 / 255.0)

    def _equalize(self, x):
        n = x.shape[0]
        values = (x * 255.0).round().long().permute(0, 3, 1, 2).reshape(n, 3, -1)
        hist = torch.zeros((n, 3, 256), dtype=torch.int32, device=self.device)
        hist.scatter_add_(2, values, torch.ones_like(values, dtype=torch.int32))
        last = torch.where(hist > 0, self._lut_axis, 0).amax(2, keepdim=True)
        step = (1024 - hist.gather(2, last)) // 255
        cumulative = hist.cumsum(2, dtype=torch.int32) - hist
        lut = ((cumulative + step // 2) // step.clamp_min(1)).clamp_(0, 255)
        lut = torch.where(step > 0, lut, self._lut_axis)
        return (
            lut.gather(2, values).reshape(n, 3, 32, 32)
            .permute(0, 2, 3, 1).float().mul_(1.0 / 255.0)
        )

    def _transform(self, x, op, magnitude):
        n = x.shape[0]
        device = self.device
        sign = torch.randint(2, (n, 1, 1), device=device).float().mul_(2).sub_(1)
        amount = sign * magnitude
        if op < 5:
            xx, yy = self._xx, self._yy
            if op == 0:
                theta = amount * (math.pi / 6.0)
                c, s = theta.cos(), theta.sin()
                gx = c * xx - s * yy
                gy = s * xx + c * yy
            elif op == 1:
                gx = xx + 0.3 * amount * yy
                gy = yy.expand(n, 32, 32)
            elif op == 2:
                gx = xx.expand(n, 32, 32)
                gy = yy + 0.3 * amount * xx
            elif op == 3:
                gx = (xx + 0.70 * amount).expand(n, 32, 32)
                gy = yy.expand(n, 32, 32)
            else:
                gx = xx.expand(n, 32, 32)
                gy = (yy + 0.70 * amount).expand(n, 32, 32)
            grid = torch.stack((gx, gy), dim=-1)
            return F.grid_sample(
                x.permute(0, 3, 1, 2), grid, mode="bilinear",
                padding_mode="reflection", align_corners=False
            ).permute(0, 2, 3, 1)

        factor = 1.0 + 0.9 * amount.unsqueeze(-1)
        if op == 5:
            return (x * factor).clamp_(0, 1)
        if op == 6:
            gray = (x * self._gray).sum(-1, keepdim=True)
            return (gray + factor * (x - gray)).clamp_(0, 1)
        if op == 7:
            mean = (x * self._gray).sum(-1, keepdim=True).mean((1, 2), keepdim=True)
            return (mean + factor * (x - mean)).clamp_(0, 1)
        if op == 8:
            smooth = F.avg_pool2d(
                x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False
            ).permute(0, 2, 3, 1)
            return (smooth + factor * (x - smooth)).clamp_(0, 1)
        if op == 9:
            lo = x.amin((1, 2), keepdim=True)
            hi = x.amax((1, 2), keepdim=True)
            span = hi - lo
            return torch.where(span > 1e-5, (x - lo) / span.clamp_min(1e-5), x)
        if op == 10:
            return self._equalize(x)
        if op == 11:
            threshold = 1.0 - magnitude
            return torch.where(x >= threshold, 1.0 - x, x)
        if op == 12:
            bits = max(4, 8 - int(round(4.0 * magnitude)))
            scale = float(1 << (8 - bits))
            return (x * (255.0 / scale)).floor_().mul_(scale / 255.0)
        return x

    def _augment(self, indices, targets, progress):
        x = self._crop(indices)
        y = targets[indices]
        n = x.shape[0]
        rng = self._rng

        strength = min(1.0, 0.5 + 5.0 * progress)
        if progress > 0.92:
            strength *= max(0.25, (1.0 - progress) / 0.08)

        for _ in range(2):
            if rng.random() < 0.85 * strength:
                op = int(rng.integers(14))
                magnitude = float(rng.uniform(0.22, 0.52))
                x = self._transform(x, op, magnitude)

        x = (x - self._mean) * self._invstd
        mix_probability = 0.38 * min(1.0, max(0.0, (0.90 - progress) / 0.15))
        if rng.random() < mix_probability:
            perm = torch.randperm(n, device=self.device)
            ratio = math.sqrt(float(rng.uniform(0.15, 0.95)))
            size = max(1, int(round(32 * ratio)))
            cx, cy = rng.integers(0, 32, size=2)
            x0 = max(0, int(cx) - size // 2)
            x1 = min(32, int(cx) + (size + 1) // 2)
            y0 = max(0, int(cy) - size // 2)
            y1 = min(32, int(cy) + (size + 1) // 2)
            x[:, y0:y1, x0:x1, :] = x[perm, y0:y1, x0:x1, :]
            fraction = ((x1 - x0) * (y1 - y0)) / 1024.0
            y = y.lerp(y[perm], fraction)
        elif rng.random() < 0.92 * min(1.0, max(0.0, (1.0 - progress) / 0.045)):
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            size = int(rng.integers(12, 19))
            top = centers[0] - size // 2
            left = centers[1] - size // 2
            mask = (
                (self._row >= top) & (self._row < top + size)
                & (self._col >= left) & (self._col < left + size)
            )
            x.masked_fill_(mask.unsqueeze(-1), 0.0)

        return x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last), y

    @staticmethod
    @torch.no_grad()
    def _update_ema(ema_params, params, ema_buffers, buffers, decay):
        torch._foreach_lerp_(ema_params, params, 1.0 - decay)
        torch._foreach_lerp_(ema_buffers, buffers, 1.0 - decay)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + self.fit_seconds
        torch.set_num_threads(1)
        seed = int(seed)
        torch.manual_seed(seed)
        self._rng = np.random.default_rng(seed)
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        num_classes = len(self.classes)
        self.batch = min(256, n)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        label_ids = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        targets = F.one_hot(label_ids, num_classes).float()
        targets.mul_(0.94).add_(0.06 / num_classes)
        self._setup_augmentation(images)
        del images

        net = _WideResNet(num_classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _WideResNet(num_classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        params = list(net.parameters())
        ema_params = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        ema_buffers = [b for b in ema.buffers() if b.is_floating_point()]
        decay_params = [p for p in params if p.ndim > 1]
        other_params = [p for p in params if p.ndim == 1]

        base_lr = 0.16 * self.batch / 256.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 5e-4},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )
        scaler = torch.amp.GradScaler(
            "cuda", enabled=cuda, init_scale=4096.0, growth_interval=1000
        )

        steps_per_epoch = max(1, n // self.batch)
        max_steps = self.max_epochs * steps_per_epoch
        warmup_steps = 5 * steps_per_epoch
        step = 0
        progress = 0.0
        check_interval = 32
        block_start = time.monotonic()
        block_step = 0
        seconds_per_step = None
        planned_steps = float(max_steps)
        stop = False

        for epoch in range(self.max_epochs):
            order = torch.randperm(n, device=self.device)
            for j in range(steps_per_epoch):
                if step >= planned_steps or progress >= 1.0:
                    stop = True
                    break

                progress = max(progress, step / max(1.0, planned_steps))
                if step < warmup_steps and progress < 0.1:
                    lr = base_lr * (0.05 + 0.95 * (step + 1) / warmup_steps)
                else:
                    warm_fraction = min(0.1, warmup_steps / max(1.0, planned_steps))
                    phase = min(
                        1.0, max(0.0, (progress - warm_fraction) / (1.0 - warm_fraction))
                    )
                    lr = base_lr * (0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * phase)))

                for group in optimizer.param_groups:
                    group["lr"] = lr

                indices = order[j * self.batch:(j + 1) * self.batch]
                x, y = self._augment(indices, targets, progress)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=cuda):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 5 == 0 or step == 1:
                    decay = min(0.98, (1.0 + step / 5.0) / (10.0 + step / 5.0))
                    if progress > 0.95:
                        decay = min(decay, 0.95)
                    self._update_ema(ema_params, params, ema_buffers, buffers, decay)

                if step - block_step >= check_interval or step == 1:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    count = step - block_step
                    measured = (now - block_start) / count
                    if count >= 8:
                        if seconds_per_step is None:
                            seconds_per_step = measured
                        else:
                            seconds_per_step = 0.85 * seconds_per_step + 0.15 * measured
                    remaining = deadline - now
                    if remaining <= 12.0:
                        stop = True
                        break
                    if seconds_per_step is not None:
                        estimate = max(seconds_per_step, 0.85 * measured)
                        available = max(0.0, remaining - 12.0) / (estimate * 1.015)
                        candidate = min(float(max_steps), step + available)
                        if step < 2 * steps_per_epoch:
                            planned_steps = candidate
                        else:
                            planned_steps = min(
                                float(max_steps),
                                0.80 * planned_steps + 0.20 * candidate,
                            )
                        if remaining < 120.0:
                            planned_steps = min(planned_steps, candidate)
                        check_interval = max(1, min(32, int(remaining / (8.0 * estimate))))
                    block_start = now
                    block_step = step
            if stop:
                break

        if cuda:
            torch.cuda.synchronize()
        if step < 5:
            ema.load_state_dict(net.state_dict())

        self.net = ema.eval()
        del self._padded
        del optimizer, scaler, net, params, buffers, decay_params, other_params
        del ema_params, ema_buffers, targets, label_ids
        if cuda:
            self.net.half()
            torch.cuda.empty_cache()

        self._prepare_inference()
        with torch.inference_mode():
            dummy = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
            self._infer(dummy)
            if cuda:
                torch.cuda.synchronize()
        return self

    def _prepare_inference(self):
        device = self.device
        axis = torch.arange(32, device=device)
        rows = []
        cols = []
        weights = []
        for dy, dx, weight in (
            (0, 0, 0.50),
            (-2, 0, 0.125),
            (2, 0, 0.125),
            (0, -2, 0.125),
            (0, 2, 0.125),
        ):
            for flip in (False, True):
                r = axis + dy
                c = (31 - axis if flip else axis) + dx
                r = torch.where(r < 0, -r, torch.where(r > 31, 62 - r, r))
                c = torch.where(c < 0, -c, torch.where(c > 31, 62 - c, c))
                rows.append(r[:, None].expand(32, 32))
                cols.append(c[None, :].expand(32, 32))
                weights.append(weight * 0.5)
        self._view_index = (torch.stack(rows) * 32 + torch.stack(cols)).reshape(-1)
        self._view_weights = torch.tensor(
            weights, dtype=torch.float32, device=device
        ).view(1, -1, 1)
        self._num_views = len(weights)
        self._infer_dtype = torch.float16 if device.type == "cuda" else torch.float32
        self._infer_scale = self._invstd / 255.0
        self._infer_bias = -self._mean * self._invstd

    def _infer(self, images):
        n = images.shape[0]
        x = images.reshape(n, 1024, 3).index_select(1, self._view_index)
        x = x.reshape(n * self._num_views, 32, 32, 3).float()
        x = x.mul_(self._infer_scale).add_(self._infer_bias)
        x = x.to(self._infer_dtype).permute(0, 3, 1, 2)
        logits = self.net(x).float().reshape(n, self._num_views, -1)
        return (logits * self._view_weights).sum(1).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        outputs = []
        for i in range(0, len(X), 32):
            images = torch.as_tensor(
                np.ascontiguousarray(X[i:i + 32]),
                dtype=torch.uint8,
                device=self.device,
            )
            outputs.append(self._infer(images))
        indices = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        return self.classes[indices.cpu().numpy()]
