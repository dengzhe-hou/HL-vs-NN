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
    def __init__(self, cin, cout, stride, drop, use_se, gelu):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.act = nn.GELU(approximate="tanh") if gelu else nn.SiLU()
        self.se = _SE(cout) if use_se else nn.Identity()
        self.drop = drop

        if stride == 2:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        elif cin != cout:
            self.shortcut = nn.Conv2d(cin, cout, 1, bias=False)
        else:
            self.shortcut = None

    def forward(self, x):
        z = self.act(self.bn1(x))
        skip = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(self.act(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) < keep
            z = z * mask.to(z.dtype) * (1.0 / keep)
        return skip + z


class _Network(nn.Module):
    def __init__(self, classes, widths, depths, drop, se, gelu):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        layers = []
        cin = 64
        total = sum(depths)
        block = 0

        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                block += 1
                layers.append(
                    _Residual(
                        cin,
                        width,
                        stride,
                        drop * block / total,
                        se and stage >= 1,
                        gelu,
                    )
                )
                cin = width

        self.body = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.act = nn.GELU(approximate="tanh") if gelu else nn.SiLU()
        self.head = nn.Linear(cin, classes)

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
            if isinstance(module, _SE):
                nn.init.zeros_(module.fc2.weight)
                nn.init.zeros_(module.fc2.bias)

    def forward(self, x):
        x = self.body(self.stem(x))
        x = self.act(self.bn(x))
        return self.head(x.mean((2, 3)))


class _Augmentation:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.inv_std = std.reciprocal()
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.x = axis.view(1, 1, 32)
        self.y = axis.view(1, 32, 1)
        self.gx = (self.x - 15.5) / 16.0
        self.gy = (self.y - 15.5) / 16.0
        self.gray = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 1, 1, 3)

    def weak(self, images):
        n = images.shape[0]
        r = torch.rand((4, n, 1, 1), device=self.device)
        crop = (r[3] < 0.65).float()
        dx = ((r[0] * 9).floor() - 4) * crop
        dy = ((r[1] * 9).floor() - 4) * crop
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        gx = self.gx * flip + dx / 16.0 + self.gy * 0.0
        gy = self.gy + dy / 16.0 + self.gx * 0.0
        grid = torch.stack((gx, gy), dim=-1)
        x = F.grid_sample(
            images.permute(0, 3, 1, 2),
            grid,
            mode="nearest",
            padding_mode="reflection",
            align_corners=False,
        )
        x = (x.permute(0, 2, 3, 1) - self.mean) * self.inv_std
        return x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

    def __call__(self, images, equalized, targets, control):
        n = images.shape[0]
        r = torch.rand((25, n, 1, 1), device=self.device)
        strength = control[:, 0].view(n, 1, 1)
        photo = (r[5] * 14).floor()
        use_equal = (photo == 8) & (r[23] < strength)
        images = torch.where(use_equal.unsqueeze(-1), equalized, images)

        dx = (r[0] * 9).floor() - 4.0
        dy = (r[1] * 9).floor() - 4.0
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = (r[3] * 12).floor()
        mag = (r[4] * 2.0 - 1.0) * strength

        angle = mag * 0.43 * (op < 2)
        shear_x = mag * 0.27 * (op == 2)
        shear_y = mag * 0.27 * (op == 3)
        dx = dx + mag * 5.0 * (op == 4)
        dy = dy + mag * 5.0 * (op == 5)
        scale = 1.0 + mag * 0.17 * (op == 6)

        a = angle.cos() * scale
        b = angle.sin() * scale
        gx = (a * self.gx + (shear_x - b) * self.gy) * flip + dx / 16.0
        gy = (b + shear_y) * self.gx + a * self.gy + dy / 16.0
        grid = torch.stack((gx, gy), dim=-1)

        x = F.grid_sample(
            images.permute(0, 3, 1, 2),
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        ).permute(0, 2, 3, 1)

        photo = photo.unsqueeze(-1)
        s = strength.unsqueeze(-1)
        v = ((r[6] * 2.0 - 1.0) * strength).unsqueeze(-1)
        gray = (x * self.gray).sum(-1, keepdim=True)
        center = gray.mean((1, 2), keepdim=True)

        saturation = 1.0 + 0.90 * v * (photo == 2)
        contrast = 1.0 + 0.82 * v * (photo == 1)
        brightness = 1.0 + 0.72 * v * (photo == 0)
        x = (x - gray) * saturation + gray
        x = ((x - center) * contrast + center) * brightness

        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.06)
        x = torch.where(photo == 3, x + s * (auto - x), x)

        threshold = 0.92 - 0.52 * r[7].unsqueeze(-1) * s
        x = torch.where((photo == 4) & (x > threshold), 1.0 - x, x)

        levels = torch.where(
            r[8].unsqueeze(-1) < 0.5, 15.0, 31.0
        )
        x = torch.where(
            (photo == 5) & (r[9].unsqueeze(-1) < s),
            (x * levels).round() / levels,
            x,
        )
        x = torch.where(
            (photo == 6) & (r[10].unsqueeze(-1) < 0.25 * s),
            1.0 - x,
            x,
        )
        x = torch.where(
            (photo == 7) & (r[11].unsqueeze(-1) < 0.55 * s),
            gray,
            x,
        )

        extra = (r[12] < 0.36 * strength).unsqueeze(-1)
        extra_mag = ((r[13] - 0.5) * 0.62 * strength).unsqueeze(-1)
        extra_op = r[14].unsqueeze(-1)
        x = torch.where(
            extra & (extra_op < 0.5), x * (1.0 + extra_mag), x
        )
        x = torch.where(
            extra & (extra_op >= 0.5),
            (x - 0.5) * (1.0 + extra_mag) + 0.5,
            x,
        )
        x = (x.clamp_(0.0, 1.0) - self.mean) * self.inv_std

        side = (10.0 + r[15] * 9.0).floor()
        ex = (r[16] * 32).floor()
        ey = (r[17] * 32).floor()
        erase = (
            ((self.x - ex).abs() < side * 0.5)
            & ((self.y - ey).abs() < side * 0.5)
            & (r[18] < control[:, 1].view(n, 1, 1))
        )
        x = x.masked_fill(erase.unsqueeze(-1), 0.0)

        cut = control[:, 2].view(n, 1, 1)
        mix = control[:, 3].view(n, 1, 1)
        ratio = control[:, 4].view(n, 1, 1)
        side = 32.0 * (1.0 - ratio).sqrt()
        cx = (r[19] * 32.0).floor()
        cy = (r[20] * 32.0).floor()

        box = (
            ((self.x - cx).abs() < side * 0.5)
            & ((self.y - cy).abs() < side * 0.5)
        )
        mask = box.float() * cut + (1.0 - ratio) * mix
        fraction = mask.mean((1, 2)).unsqueeze(1)
        x = torch.lerp(x, x.flip(0), mask.unsqueeze(-1))
        targets = torch.lerp(targets, targets.flip(0), fraction)

        return (
            x.permute(0, 3, 1, 2).contiguous(
                memory_format=torch.channels_last
            ),
            targets,
        )


class Classifier:
    def __init__(self):
        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _spec(self, variant):
        configurations = (
            dict(
                widths=(96, 192, 384),
                depths=(3, 4, 4),
                drop=0.085,
                se=True,
                gelu=False,
            ),
            dict(
                widths=(64, 160, 320, 512),
                depths=(2, 3, 4, 2),
                drop=0.10,
                se=True,
                gelu=False,
            ),
            dict(
                widths=(112, 224, 448),
                depths=(3, 4, 3),
                drop=0.065,
                se=False,
                gelu=True,
            ),
            dict(
                widths=(96, 192, 384),
                depths=(4, 4, 4),
                drop=0.105,
                se=True,
                gelu=True,
            ),
        )
        return configurations[variant % len(configurations)]

    def _make_model(self, variant):
        return _Network(
            len(self.classes), **self._spec(variant)
        ).to(device=self.device, memory_format=torch.channels_last)

    @torch.no_grad()
    def _equalize(self, raw):
        output = torch.empty_like(raw)
        for start in range(0, len(raw), 512):
            batch = raw[start:start + 512]
            pixels = batch.permute(0, 3, 1, 2).reshape(-1, 1024).long()
            hist = torch.zeros(
                (pixels.shape[0], 256),
                device=self.device,
                dtype=torch.int32,
            )
            hist.scatter_add_(
                1, pixels, torch.ones_like(pixels, dtype=torch.int32)
            )
            cdf = hist.cumsum(1, dtype=torch.int32)
            first = hist.gather(1, pixels.amin(1, keepdim=True))
            denom = (1024 - first).clamp_min(1)
            table = (
                (cdf - first).float() * (255.0 / denom.float())
            ).round().clamp_(0, 255)
            values = table.gather(1, pixels)
            values = torch.where(first == 1024, pixels.float(), values)
            output[start:start + len(batch)].copy_(
                values.view(-1, 3, 32, 32).permute(0, 2, 3, 1).byte()
            )
        return output

    def _controls(self, rng, steps, progress, variant):
        taper = min(1.0, max(0.0, (1.0 - progress) / 0.16))
        taper = taper * taper * (3.0 - 2.0 * taper)
        strengths = (1.0, 0.94, 1.0, 0.97)
        cut_probs = (0.46, 0.39, 0.50, 0.42)
        mix_probs = (0.13, 0.20, 0.11, 0.17)
        variant = variant % 4
        strength = strengths[variant] * (0.42 + 0.58 * taper)
        cut_prob = cut_probs[variant] * taper
        mix_prob = mix_probs[variant] * taper

        count = steps * self.batch
        control = np.empty((count, 5), dtype=np.float32)
        p = rng.random(count, dtype=np.float32)
        cut = p < cut_prob
        mix = (p >= cut_prob) & (p < cut_prob + mix_prob)
        lam = rng.random(count, dtype=np.float32)
        nmix = int(mix.sum())
        if nmix:
            mix_lam = rng.beta(0.35, 0.35, nmix)
            lam[mix] = np.maximum(mix_lam, 1.0 - mix_lam)

        control[:, 0] = strength
        control[:, 1] = np.where(cut | mix, 0.15, 0.52) * (
            0.52 + 0.48 * taper
        )
        control[:, 2] = cut
        control[:, 3] = mix
        control[:, 4] = lam
        return torch.as_tensor(
            control.reshape(steps, self.batch, 5), device=self.device
        )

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
            for idx in order.split(self.batch):
                if idx.numel() > 1:
                    model(augment.weak(images.index_select(0, idx)))
        model.eval()

    def _train_one(
        self, images, equalized, targets, seed, variant, deadline, remaining
    ):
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
            lr=0.01,
            momentum=0.9,
            nesterov=True,
            fused=self.cuda,
        )

        n = len(images)
        batch = self.batch
        steps = (n + batch - 1) // batch
        augment = _Augmentation(self.device, self.mean, self.std)
        static_idx = torch.empty(batch, dtype=torch.long, device=self.device)
        static_ctrl = torch.empty((batch, 5), device=self.device)
        graph = None

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x = images.index_select(0, static_idx)
            eq = equalized.index_select(0, static_idx).float().mul_(1.0 / 255.0)
            y = targets.index_select(0, static_idx)
            x, y = augment(x, eq, y, static_ctrl)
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
        target_epochs = 340 if self.cuda else 200
        warmup = 6
        base_lr = (0.175 if variant % 4 != 2 else 0.155) * batch / 256.0
        ema_interval = 5
        ema_started = False
        ema_last = 0
        planned_models = remaining
        local_deadline = deadline
        last_progress = 0.0
        last_phase = 0.0
        start = time.monotonic()

        if remaining > 1:
            local_deadline = start + (deadline - start) / remaining

        while epoch < target_epochs:
            now = time.monotonic()
            if epoch_times:
                recent = float(np.median(epoch_times[-7:]))
                if now + recent * 1.12 + 5.0 >= local_deadline:
                    break
            elif now >= local_deadline - 5.0:
                break

            if epoch >= 4 and epoch_times:
                recent = float(np.median(epoch_times[-7:]))
                if epoch == 4:
                    if variant == 0 and self.cuda:
                        capacity = epoch + max(
                            0.0, deadline - now - 35.0
                        ) / max(recent * 1.045, 1e-3)
                        if capacity >= 1030:
                            planned_models = 4
                        elif capacity >= 705:
                            planned_models = 3
                        elif capacity >= 410:
                            planned_models = 2
                        else:
                            planned_models = 1

                        local_deadline = start + (
                            deadline - start
                        ) / planned_models

                    possible = epoch + int(
                        max(0.0, local_deadline - now - 9.0)
                        / max(recent * 1.025, 1e-3)
                    )
                    target_epochs = min(
                        390 if self.cuda else 200, max(epoch + 1, possible)
                    )
                    warmup = min(6, max(2, target_epochs // 20))
                elif epoch % 4 == 0:
                    possible = epoch + int(
                        max(0.0, local_deadline - now - 7.0)
                        / max(recent * 1.018, 1e-3)
                    )
                    target_epochs = min(
                        target_epochs, max(epoch + 1, possible)
                    )

            epoch_start = time.monotonic()
            progress = max(last_progress, epoch / max(1, target_epochs - 1))
            last_progress = progress
            controls = self._controls(rng, steps, progress, variant)

            order = torch.randperm(n, device=self.device)
            needed = steps * batch - n
            if needed:
                order = torch.cat(
                    (order, torch.randint(n, (needed,), device=self.device))
                )
            order = order.view(steps, batch)
            interrupted = False

            for j in range(steps):
                fractional_epoch = epoch + j / steps
                if fractional_epoch < warmup:
                    lr = base_lr * (0.055 + 0.945 * fractional_epoch / warmup)
                else:
                    phase = min(
                        1.0,
                        (fractional_epoch - warmup)
                        / max(1.0, target_epochs - warmup),
                    )
                    phase = max(phase, last_phase)
                    last_phase = phase
                    lr = base_lr * (
                        0.0015 + 0.9985 * 0.5 * (1.0 + math.cos(math.pi * phase))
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
                                (3.5 + 1.5 * progress) * steps,
                                max(ema_interval, total_steps * 0.15),
                            )
                            alpha = 1.0 - math.exp(-ema_interval / window)
                            torch._foreach_lerp_(ema_params, params, alpha)
                        ema_last = total_steps

                if j % 64 == 63:
                    if self.cuda:
                        torch.cuda.current_stream().synchronize()
                    if time.monotonic() >= local_deadline - 5.0:
                        interrupted = True
                        break

            if self.cuda:
                torch.cuda.current_stream().synchronize()
            elapsed = time.monotonic() - epoch_start
            if epoch > 0 or not self.cuda:
                epoch_times.append(elapsed)
            epoch += 1

            if interrupted or time.monotonic() >= local_deadline - 5.0:
                break

        if not ema_started:
            ema.load_state_dict(model.state_dict())
        elif ema_last < total_steps:
            with torch.no_grad():
                alpha = 1.0 - math.exp(
                    -(total_steps - ema_last) / max(1.0, 5.0 * steps)
                )
                torch._foreach_lerp_(ema_params, params, alpha)

        del graph, optimizer, model, params, decay, no_decay, ema_params
        self._calibrate(ema, images, augment)
        if self.cuda:
            ema.half()
            torch.cuda.current_stream().synchronize()
        return ema, planned_models

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4125.0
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

        raw = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.uint8), device=self.device
        )
        images = raw.float().mul_(1.0 / 255.0)
        self.mean = images.mean((0, 1, 2), keepdim=True)
        self.std = images.std((0, 1, 2), keepdim=True).clamp_min_(1e-4)
        equalized = self._equalize(raw)
        del raw

        ids = torch.as_tensor(
            labels.reshape(-1), dtype=torch.long, device=self.device
        )
        targets = F.one_hot(ids, len(self.classes)).float()
        targets.mul_(0.96).add_(0.04 / len(self.classes))

        if self.cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                first, count = self._train_one(
                    images, equalized, targets, seed, 0, deadline, 1
                )
                self.models.append(first)

                for variant in range(1, count):
                    if deadline - time.monotonic() < 90.0:
                        break
                    net, _ = self._train_one(
                        images,
                        equalized,
                        targets,
                        seed + 104729 * variant,
                        variant,
                        deadline,
                        count - variant,
                    )
                    self.models.append(net)

            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        else:
            net, _ = self._train_one(
                images, equalized, targets, seed, 0, deadline, 1
            )
            self.models.append(net)

        del images, equalized, targets, ids

        if self.cuda:
            torch.backends.cudnn.benchmark = False
        self._prepare_inference()
        return self

    def _views(self, x):
        x = (x.float() * (1.0 / 255.0) - self.mean) / self.std
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = torch.cat(
            (
                x,
                padded[:, :, 0:32, 2:34],
                padded[:, :, 4:36, 2:34],
                padded[:, :, 2:34, 0:32],
                padded[:, :, 2:34, 4:36],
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
            logits = (logits[:5] + logits[5:]) * 0.5
            combined = logits[0] * 0.62 + logits[1:].mean(0) * 0.38
            combined = combined - combined.mean()
            combined = combined * (
                combined.square().mean() + 1e-6
            ).rsqrt()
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

        x = torch.from_numpy(np.ascontiguousarray(x))

        if self.cuda:
            if n == 1:
                self._graph_input.copy_(x, non_blocking=True)
                self._graph.replay()
                return self.classes[self._graph_output.cpu().numpy()]

            x = x.to(self.device)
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
