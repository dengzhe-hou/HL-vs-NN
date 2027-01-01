import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(32, channels // 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.fc2(F.silu(self.fc1(s)))
        return x * (2.0 * s.sigmoid())[:, :, None, None]


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride, drop, se):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SE(cout) if se else nn.Identity()
        self.drop = drop
        self.project = None
        if stride != 1 or cin != cout:
            self.project = nn.Sequential(
                nn.AvgPool2d(2, 2) if stride == 2 else nn.Identity(),
                nn.Conv2d(cin, cout, 1, bias=False),
            )

    def forward(self, x):
        z = F.silu(self.bn1(x))
        shortcut = x if self.project is None else self.project(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop:
            keep = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) >= self.drop
            z = z * keep.to(z.dtype) * (1.0 / (1.0 - self.drop))
        return shortcut + z


class _ResNet(nn.Module):
    def __init__(self, classes, widths, depths, drop, se_start):
        super().__init__()
        stem_width = widths[0]
        self.stem = nn.Conv2d(3, stem_width, 3, 1, 1, bias=False)
        layers = []
        cin = stem_width
        count = sum(depths)
        k = 0
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                rate = drop * k / max(1, count - 1)
                layers.append(
                    _Residual(cin, cout, stride, rate, stage >= se_start)
                )
                cin = cout
                k += 1
        self.body = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, _Residual):
                nn.init.constant_(module.bn2.weight, 0.8)
            elif isinstance(module, _SE):
                nn.init.zeros_(module.fc2.bias)

    def forward(self, x):
        x = self.body(self.stem(x))
        x = F.silu(self.bn(x)).mean((2, 3))
        return self.fc(x)


class _Augment:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.invstd = std.reciprocal()
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.x = axis.reshape(1, 1, 32)
        self.y = axis.reshape(1, 32, 1)
        self.gx = (self.x - 15.5) / 16.0
        self.gy = (self.y - 15.5) / 16.0
        self.gray = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).reshape(1, 1, 1, 3)

    def _normalize(self, x):
        return ((x - self.mean) * self.invstd).permute(
            0, 3, 1, 2
        ).contiguous(memory_format=torch.channels_last)

    def weak(self, x):
        n = len(x)
        r = torch.rand((3, n, 1, 1), device=self.device)
        dx = (r[0] * 9).floor() - 4
        dy = (r[1] * 9).floor() - 4
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        gx = (self.gx * flip + dx / 16.0).expand(-1, 32, -1)
        gy = (self.gy + dy / 16.0).expand(-1, -1, 32)
        grid = torch.stack((gx, gy), -1)
        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid, mode="nearest",
            padding_mode="reflection", align_corners=False
        )
        return self._normalize(x.permute(0, 2, 3, 1))

    def __call__(self, x, target, control):
        n = x.shape[0]
        r = torch.rand((27, n, 1, 1), device=self.device)
        strength = control[0]

        dx = (r[0] * 9).floor() - 4
        dy = (r[1] * 9).floor() - 4
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = (r[3] * 12).floor()
        mag = (r[4] * 2.0 - 1.0) * strength
        angle = mag * 0.46 * (op < 2)
        sx = mag * 0.27 * (op == 2)
        sy = mag * 0.27 * (op == 3)
        dx = dx + mag * 6.0 * (op == 4)
        dy = dy + mag * 6.0 * (op == 5)
        scale = 1.0 + mag * 0.18 * (op == 6)
        a = angle.cos() * scale
        b = angle.sin() * scale
        gx = (a * self.gx + (sx - b) * self.gy) * flip + dx / 16.0
        gy = (b + sy) * self.gx + a * self.gy + dy / 16.0
        grid = torch.stack((gx, gy), dim=-1)
        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid, mode="bilinear",
            padding_mode="reflection", align_corners=False
        ).permute(0, 2, 3, 1)

        photo = (r[5] * 14).floor().unsqueeze(-1)
        v = ((r[6] * 2.0 - 1.0) * strength).unsqueeze(-1)
        gray = (x * self.gray).sum(-1, keepdim=True)
        center = gray.mean((1, 2), keepdim=True)

        bright = 1.0 + 0.72 * v * (photo == 0)
        contrast = 1.0 + 0.78 * v * (photo == 1)
        saturation = 1.0 + 0.90 * v * (photo == 2)
        x = (x - gray) * saturation + gray
        x = ((x - center) * contrast + center) * bright

        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.06)
        x = torch.where(photo == 3, x + strength * (auto - x), x)

        threshold = 0.88 - 0.47 * r[7].unsqueeze(-1) * strength
        x = torch.where((photo == 4) & (x > threshold), 1.0 - x, x)
        levels = torch.where(r[8].unsqueeze(-1) < 0.5, 15.0, 31.0)
        x = torch.where(photo == 5, (x * levels).round() / levels, x)
        x = torch.where(
            (photo == 6) & (r[9].unsqueeze(-1) < 0.28 * strength),
            1.0 - x, x
        )
        x = torch.where(
            (photo == 7) & (r[10].unsqueeze(-1) < 0.48 * strength),
            gray, x
        )

        smooth = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False
        ).permute(0, 2, 3, 1)
        sharp = x + 0.85 * v * (x - smooth)
        x = torch.where(photo == 8, sharp, x)

        color = (r[11:14].permute(1, 2, 3, 0) - 0.5) * 0.16 * strength
        x = torch.where(photo == 9, x + color, x)
        x = x.clamp_(0.0, 1.0)

        extra = (r[14] < 0.42 * strength).unsqueeze(-1)
        extra_mag = ((r[15] - 0.5) * 0.58 * strength).unsqueeze(-1)
        extra_op = r[16].unsqueeze(-1)
        extra_center = torch.where(extra_op < 0.5, 0.0, 0.5)
        x = torch.where(
            extra, (x - extra_center) * (1.0 + extra_mag) + extra_center, x
        )
        x = (x.clamp_(0.0, 1.0) - self.mean) * self.invstd

        erase_size = (10.0 + 9.0 * r[17]).floor()
        ex = (r[18] * 32).floor()
        ey = (r[19] * 32).floor()
        erase = (
            ((self.x - ex).abs() < erase_size * 0.5)
            & ((self.y - ey).abs() < erase_size * 0.5)
            & (r[20] < control[1])
        )
        x = x.masked_fill(erase.unsqueeze(-1), 0.0)

        cut = control[2]
        mix = control[3]
        ratio = control[4]
        side = 32.0 * torch.sqrt(1.0 - ratio)
        aspect = 0.80 + 0.45 * r[21]
        w = side * aspect
        h = side / aspect
        cx = (r[22] * 32).floor()
        cy = (r[23] * 32).floor()
        box = (
            ((self.x - cx).abs() < w * 0.5)
            & ((self.y - cy).abs() < h * 0.5)
        )
        mask = box.float() * cut + (1.0 - ratio) * mix
        fraction = mask.mean((1, 2)).unsqueeze(1)
        x = torch.lerp(x, x.flip(0), mask.unsqueeze(-1))
        target = torch.lerp(target, target.flip(0), fraction)
        target = target * (1.0 - control[5]) + control[5] / target.shape[1]

        return x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ), target


class Classifier:
    def __init__(self):
        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _spec(self, variant):
        if variant % 3 == 0:
            return dict(
                widths=(64, 160, 320, 640),
                depths=(2, 3, 5, 2),
                drop=0.105,
                se_start=1,
            )
        if variant % 3 == 1:
            return dict(
                widths=(80, 160, 320),
                depths=(3, 4, 5),
                drop=0.085,
                se_start=1,
            )
        return dict(
            widths=(64, 160, 320, 512),
            depths=(3, 4, 5, 2),
            drop=0.12,
            se_start=2,
        )

    def _make_model(self, variant):
        return _ResNet(
            len(self.classes), **self._spec(variant)
        ).to(device=self.device, memory_format=torch.channels_last)

    def _controls(self, rng, steps, progress, variant):
        taper = min(1.0, max(0.0, (1.0 - progress) / 0.19))
        taper = 0.5 - 0.5 * math.cos(math.pi * taper)
        ramp = min(1.0, 0.55 + progress * 9.0)
        policies = (
            (0.98, 0.49, 0.13, 0.52, 0.035),
            (0.93, 0.38, 0.20, 0.58, 0.045),
            (1.04, 0.51, 0.10, 0.50, 0.025),
        )
        magnitude, cp, mp, erase, smoothing = policies[variant % 3]
        strength = magnitude * (0.45 + 0.55 * taper) * ramp
        cp *= taper * ramp
        mp *= taper * ramp
        p = rng.random(steps)
        cut = p < cp
        mix = (p >= cp) & (p < cp + mp)
        lam = rng.beta(1.0, 1.0, steps)
        mix_lam = rng.beta(0.4, 0.4, steps)
        lam[mix] = np.maximum(mix_lam[mix], 1.0 - mix_lam[mix])

        controls = np.empty((steps, 6), dtype=np.float32)
        controls[:, 0] = strength
        controls[:, 1] = np.where(cut | mix, 0.14, erase) * (
            0.45 + 0.55 * taper
        )
        controls[:, 2] = cut
        controls[:, 3] = mix
        controls[:, 4] = lam
        controls[:, 5] = np.where(
            cut | mix, smoothing * 0.65, smoothing
        ) * (0.50 + 0.50 * taper)
        return torch.as_tensor(controls, device=self.device)

    @torch.no_grad()
    def _calibrate(self, model, images, augment):
        model.train()
        for layer in model.modules():
            if isinstance(layer, _Residual):
                layer.drop = 0.0
            elif isinstance(layer, nn.BatchNorm2d):
                layer.reset_running_stats()
                layer.momentum = None

        count = min(len(images), self.batch * 64)
        order = torch.randperm(len(images), device=self.device)[:count]
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.cuda,
        ):
            for j, idx in enumerate(order.split(self.batch)):
                if idx.numel() < 2:
                    continue
                batch = images.index_select(0, idx)
                if j % 3 == 0:
                    batch = augment._normalize(batch)
                else:
                    batch = augment.weak(batch)
                model(batch)
        model.eval()

    def _train_one(self, images, targets, seed, variant, deadline):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = self._make_model(variant).train()
        ema = self._make_model(variant).eval()
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)

        params = list(model.parameters())
        ema_params = list(ema.parameters())
        decay = [p for p in params if p.ndim >= 2]
        no_decay = [p for p in params if p.ndim < 2]
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=0.01, momentum=0.9, nesterov=True, fused=self.cuda
        )

        n = len(images)
        batch = self.batch
        steps = (n + batch - 1) // batch
        augment = _Augment(self.device, self.mean, self.std)
        static_idx = torch.empty(batch, dtype=torch.long, device=self.device)
        static_ctrl = torch.empty(6, dtype=torch.float32, device=self.device)
        graph = None

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x = images.index_select(0, static_idx)
            y = targets.index_select(0, static_idx)
            x, y = augment(x, y, static_ctrl)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.cuda,
            ):
                logits = model(x)
                loss = -(F.log_softmax(logits.float(), dim=1) * y).sum(1).mean()
            loss.backward()

        epoch = 0
        total_steps = 0
        epoch_times = []
        target_epochs = 350
        warmup = 6.0
        base_lr = (0.18 if variant % 3 != 1 else 0.165) * batch / 256.0
        ema_interval = 4
        ema_started = False
        last_ema_update = 0
        planned_models = 1
        local_deadline = deadline
        last_progress = 0.0

        while epoch < target_epochs:
            now = time.monotonic()
            if now >= local_deadline - 5.0:
                break
            if epoch_times:
                expected = float(np.median(epoch_times[-6:]))
                if now + expected * 1.12 + 5.0 >= local_deadline:
                    break

            if epoch >= 4 and epoch_times:
                recent = float(np.median(epoch_times[-7:]))
                recent = max(recent, 1e-3)
                if epoch == 4:
                    available = max(0.0, deadline - now - 15.0)
                    capacity = epoch + available / (recent * 1.045)
                    if variant == 0 and self.cuda:
                        if capacity >= 1030:
                            planned_models = 4
                        elif capacity >= 710:
                            planned_models = 3
                        elif capacity >= 430:
                            planned_models = 2
                        else:
                            planned_models = 1
                        local_deadline = now + (
                            deadline - now
                        ) / planned_models
                    possible = epoch + int(
                        max(0.0, local_deadline - now - 8.0) /
                        (recent * 1.035)
                    )
                    target_epochs = min(390, max(epoch + 1, possible))
                elif epoch % 4 == 0:
                    possible = epoch + int(
                        max(0.0, local_deadline - now - 7.0) /
                        (recent * 1.025)
                    )
                    target_epochs = min(
                        target_epochs, max(epoch + 1, possible)
                    )

            epoch_start = time.monotonic()
            progress = max(
                last_progress,
                min(1.0, epoch / max(1, target_epochs - 1)),
            )
            last_progress = progress
            controls = self._controls(rng, steps, progress, variant)
            order = torch.randperm(n, device=self.device)
            needed = steps * batch - n
            if needed:
                order = torch.cat(
                    (order, torch.randint(n, (needed,), device=self.device))
                )
            order = order.reshape(steps, batch)
            interrupted = False
            effective_warmup = min(warmup, max(1.0, target_epochs * 0.08))

            for j in range(steps):
                fractional_epoch = epoch + j / steps
                if fractional_epoch < effective_warmup:
                    lr = base_lr * (
                        0.05 + 0.95 * fractional_epoch / effective_warmup
                    )
                else:
                    phase = min(
                        1.0,
                        (fractional_epoch - effective_warmup) /
                        max(1.0, target_epochs - effective_warmup),
                    )
                    lr = base_lr * (
                        0.001 + 0.999 * 0.5 *
                        (1.0 + math.cos(math.pi * phase))
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                static_idx.copy_(order[j])
                static_ctrl.copy_(controls[j])

                if self.cuda and total_steps >= 6:
                    if graph is None:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(
                            graph, stream=torch.cuda.current_stream()
                        ):
                            forward_backward()
                    graph.replay()
                else:
                    forward_backward()

                optimizer.step()
                total_steps += 1

                if total_steps % ema_interval == 0:
                    with torch.no_grad():
                        if not ema_started:
                            torch._foreach_copy_(ema_params, params)
                            ema_started = True
                        else:
                            window = min(
                                steps * (3.5 if progress < 0.90 else 2.5),
                                max(ema_interval, total_steps * 0.15),
                            )
                            alpha = 1.0 - math.exp(-ema_interval / window)
                            torch._foreach_lerp_(ema_params, params, alpha)
                        last_ema_update = total_steps

                if j % 64 == 63 and time.monotonic() >= local_deadline - 6.0:
                    if self.cuda:
                        torch.cuda.synchronize()
                    interrupted = True
                    break

            if self.cuda:
                torch.cuda.synchronize()
            elapsed = time.monotonic() - epoch_start
            if epoch > 0 or not self.cuda:
                epoch_times.append(elapsed)
            epoch += 1
            if interrupted or time.monotonic() >= local_deadline - 5.0:
                break

        if not ema_started:
            ema.load_state_dict(model.state_dict())
        elif last_ema_update < total_steps:
            with torch.no_grad():
                alpha = 1.0 - math.exp(
                    -(total_steps - last_ema_update) /
                    max(1.0, 2.5 * steps)
                )
                torch._foreach_lerp_(ema_params, params, alpha)

        del graph, optimizer, model, params, decay, no_decay, ema_params
        self._calibrate(ema, images, augment)
        if self.cuda:
            ema.half()
            torch.cuda.synchronize()
        return ema, planned_models

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4100.0
        torch.set_num_threads(1)
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")
        self.batch = 256 if self.cuda else 64
        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

        seed = int(seed)
        torch.manual_seed(seed)
        if self.cuda:
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        ).float().mul_(1.0 / 255.0)
        self.mean = images.mean((0, 1, 2), keepdim=True)
        self.std = images.std((0, 1, 2), keepdim=True).clamp_min_(1e-4)
        self.invstd = self.std.reciprocal()
        ids = torch.as_tensor(
            labels.reshape(-1), dtype=torch.long, device=self.device
        )
        targets = F.one_hot(ids, len(self.classes)).float()

        if self.cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                first, count = self._train_one(
                    images, targets, seed, 0, deadline
                )
                self.models.append(first)
                for variant in range(1, count):
                    now = time.monotonic()
                    remaining = deadline - now
                    if remaining < 100.0:
                        break
                    portion = remaining / (count - variant)
                    model, _ = self._train_one(
                        images, targets,
                        seed + 104729 * variant,
                        variant,
                        now + portion,
                    )
                    self.models.append(model)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        else:
            model, _ = self._train_one(images, targets, seed, 0, deadline)
            self.models.append(model)

        del images, targets, ids
        self._prepare_inference()
        return self

    def _views(self, x):
        x = (x.float() * (1.0 / 255.0) - self.mean) * self.invstd
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = torch.cat(
            (
                x,
                padded[:, :, 0:32, 2:34],
                padded[:, :, 4:36, 2:34],
                padded[:, :, 2:34, 0:32],
                padded[:, :, 2:34, 4:36],
                padded[:, :, 1:33, 1:33],
                padded[:, :, 1:33, 3:35],
                padded[:, :, 3:35, 1:33],
                padded[:, :, 3:35, 3:35],
            ),
            dim=0,
        )
        views = torch.cat((views, views.flip(3)), dim=0)
        if self.cuda:
            views = views.half()
        return views.contiguous(memory_format=torch.channels_last)

    def _infer_one(self, x):
        views = self._views(x)
        scores = None
        for model in self.models:
            logits = model(views).float()
            logits = (logits[:9] + logits[9:]) * 0.5
            combined = (
                logits[0] * 0.54
                + logits[1:5].mean(0) * 0.24
                + logits[5:9].mean(0) * 0.22
            )
            scores = combined if scores is None else scores + combined
        return scores.argmax().reshape(1)

    @torch.inference_mode()
    def _prepare_inference(self):
        if not self.cuda:
            return
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                self._infer_one(self._graph_input)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self._graph_output = self._infer_one(self._graph_input)
            self._graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X, dtype=np.uint8)
        if x.ndim == 3:
            x = x[None]
        n = len(x)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        x = torch.as_tensor(np.ascontiguousarray(x), device=self.device)
        if self.cuda:
            if n == 1:
                self._graph_input.copy_(x)
                self._graph.replay()
                return self.classes[self._graph_output.cpu().numpy()]
            indices = torch.empty(n, device=self.device, dtype=torch.long)
            for i in range(n):
                self._graph_input.copy_(x[i:i + 1])
                self._graph.replay()
                indices[i:i + 1].copy_(self._graph_output)
            return self.classes[indices.cpu().numpy()]
        indices = torch.cat(
            [self._infer_one(x[i:i + 1]) for i in range(n)]
        )
        return self.classes[indices.numpy()]
