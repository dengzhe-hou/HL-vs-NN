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
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * (2.0 * torch.sigmoid(s))[:, :, None, None]


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride, drop, se, avg_skip, act):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.drop = drop
        self.act = act
        self.se = _SE(cout) if se else nn.Identity()
        if cin == cout and stride == 1:
            self.shortcut = None
        elif avg_skip and stride == 2:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        else:
            self.shortcut = nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        z = self.act(self.bn1(x))
        skip = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(self.act(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop > 0:
            keep = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) >= self.drop
            z = z * (keep.to(z.dtype) * (1.0 / (1.0 - self.drop)))
        return skip + z


class _Network(nn.Module):
    def __init__(
        self, classes, widths, depths, drop, se, avg_skip, activation
    ):
        super().__init__()
        self.act = F.silu if activation == "silu" else F.gelu
        self.stem = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        cin = 64
        body = []
        total = sum(depths)
        k = 0
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                k += 1
                stride = 2 if stage > 0 and j == 0 else 1
                body.append(
                    _Residual(
                        cin, cout, stride, drop * k / total,
                        se and stage > 0, avg_skip, self.act
                    )
                )
                cin = cout
        self.body = nn.Sequential(*body)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

        for m in self.modules():
            if isinstance(m, _SE):
                nn.init.zeros_(m.expand.weight)
                nn.init.zeros_(m.expand.bias)

    def forward(self, x):
        x = self.body(self.stem(x))
        x = self.act(self.bn(x)).mean((2, 3))
        return self.fc(x)


class _Augmentation:
    def __init__(self, device, mean, std, variant):
        self.device = device
        self.mean = mean
        self.inv_std = std.reciprocal()
        self.variant = variant
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.x = axis.view(1, 1, 32)
        self.y = axis.view(1, 32, 1)
        self.gx = (self.x - 15.5) / 16.0
        self.gy = (self.y - 15.5) / 16.0
        self.gray = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 1, 1, 3)

    def weak(self, x, clean=False):
        n = x.shape[0]
        r = torch.rand((3, n, 1, 1), device=self.device)
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        radius = 0 if clean else 2
        dx = (r[1] * (2 * radius + 1)).floor() - radius
        dy = (r[2] * (2 * radius + 1)).floor() - radius
        gx = self.gx * flip + dx / 16.0 + self.gy * 0.0
        gy = self.gy + dy / 16.0 + self.gx * 0.0
        grid = torch.stack((gx, gy), dim=-1)
        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid, mode="nearest",
            padding_mode="reflection", align_corners=False
        ).permute(0, 2, 3, 1)
        return ((x - self.mean) * self.inv_std).permute(
            0, 3, 1, 2
        ).contiguous(memory_format=torch.channels_last)

    def __call__(self, x, target, control):
        n = x.shape[0]
        r = torch.rand((32, n, 1, 1), device=self.device)
        strength = control[0]

        dx = (r[0] * 9).floor() - 4
        dy = (r[1] * 9).floor() - 4
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = (r[3] * 12).floor()
        mag = (r[4] * 2.0 - 1.0) * strength

        angle = mag * 0.43 * (op < 2)
        shear_x = mag * 0.28 * (op == 2)
        shear_y = mag * 0.28 * (op == 3)
        dx = dx + mag * 6.0 * (op == 4)
        dy = dy + mag * 6.0 * (op == 5)
        scale = 1.0 + mag * 0.18 * ((op == 6) | (op == 7))

        a = angle.cos() * scale
        b = angle.sin() * scale
        gx = (a * self.gx + (shear_x - b) * self.gy) * flip + dx / 16.0
        gy = (b + shear_y) * self.gx + a * self.gy + dy / 16.0
        grid = torch.stack((gx, gy), dim=-1)

        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid, mode="bilinear",
            padding_mode="reflection", align_corners=False
        ).permute(0, 2, 3, 1)

        photo = (r[5] * 14).floor().unsqueeze(-1)
        v = ((r[6] * 2.0 - 1.0) * strength).unsqueeze(-1)
        gray = (x * self.gray).sum(-1, keepdim=True)
        center = gray.mean((1, 2), keepdim=True)

        bright = 1.0 + 0.68 * v * (photo == 0)
        contrast = 1.0 + 0.78 * v * (photo == 1)
        saturation = 1.0 + 0.95 * v * (photo == 2)

        x = (x - gray) * saturation + gray
        x = ((x - center) * contrast + center) * bright

        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.06)
        x = torch.where(photo == 3, x + strength * (auto - x), x)

        threshold = 0.90 - 0.48 * r[7].unsqueeze(-1) * strength
        x = torch.where((photo == 4) & (x > threshold), 1.0 - x, x)

        levels = torch.where(
            r[8].unsqueeze(-1) < 0.5, 15.0, 31.0
        )
        x = torch.where(
            photo == 5, (x * levels).round() / levels, x
        )
        x = torch.where(
            (photo == 6) & (r[9].unsqueeze(-1) < 0.30 * strength),
            1.0 - x, x
        )
        x = torch.where(
            (photo == 7) & (r[10].unsqueeze(-1) < 0.55 * strength),
            gray, x
        )

        smooth = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False
        ).permute(0, 2, 3, 1)
        x = torch.where(
            photo == 8, x + 0.95 * v * (x - smooth), x
        )

        if self.variant % 3 != 0:
            gamma = torch.exp(0.48 * v)
            x = torch.where(
                photo == 9, x.clamp(0.0, 1.0).pow(gamma), x
            )

        extra = (r[11] < 0.42 * strength).unsqueeze(-1)
        extra_mag = ((r[12] - 0.5) * 0.56 * strength).unsqueeze(-1)
        extra_op = r[13].unsqueeze(-1)
        x = torch.where(
            extra & (extra_op < 0.38), x * (1.0 + extra_mag), x
        )
        x = torch.where(
            extra & (extra_op >= 0.38) & (extra_op < 0.76),
            (x - 0.5) * (1.0 + extra_mag) + 0.5, x
        )
        x = torch.where(
            extra & (extra_op >= 0.76),
            (x - gray) * (1.0 + extra_mag * 1.5) + gray, x
        )

        x = (x.clamp_(0.0, 1.0) - self.mean) * self.inv_std

        erase_size = (9.0 + 10.0 * r[14]).floor()
        ex = (r[15] * 32).floor()
        ey = (r[16] * 32).floor()
        erase = (
            ((self.x - ex).abs() < erase_size * 0.5)
            & ((self.y - ey).abs() < erase_size * 0.5)
            & (r[17] < control[1])
        )
        x = x.masked_fill(erase.unsqueeze(-1), 0.0)

        cut = control[2]
        mix = control[3]
        ratio = control[4]
        side = 32.0 * torch.sqrt(1.0 - ratio)
        aspect = torch.exp((r[18] - 0.5) * 0.65)
        width = side * aspect
        height = side / aspect
        cx = (r[19] * 32).floor()
        cy = (r[20] * 32).floor()

        box = (
            ((self.x - cx).abs() < width * 0.5)
            & ((self.y - cy).abs() < height * 0.5)
        )
        mask = box.float() * cut + (1.0 - ratio) * mix
        fraction = mask.mean((1, 2)).unsqueeze(1)

        x = torch.lerp(x, x.flip(0), mask.unsqueeze(-1))
        target = torch.lerp(target, target.flip(0), fraction)
        smoothing = control[5]
        target = target * (1.0 - smoothing) + smoothing / target.shape[1]

        return x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ), target


class Classifier:
    def __init__(self):
        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _specification(self, variant):
        specs = (
            ((128, 256, 512), (4, 4, 4), 0.085, True, False, "silu"),
            ((128, 256, 512), (4, 4, 4), 0.065, False, True, "silu"),
            ((112, 224, 448), (5, 5, 5), 0.105, True, True, "silu"),
            ((128, 256, 512), (4, 4, 4), 0.075, True, True, "gelu"),
            ((128, 256, 512), (4, 5, 4), 0.095, True, False, "silu"),
            ((128, 256, 512), (4, 4, 4), 0.070, False, False, "silu"),
        )
        return specs[variant % len(specs)]

    def _make_model(self, variant):
        return _Network(
            len(self.classes), *self._specification(variant)
        ).to(device=self.device, memory_format=torch.channels_last)

    def _controls(self, rng, steps, progress, variant):
        policies = (
            (0.98, 0.49, 0.13, 0.50, 0.045),
            (1.04, 0.38, 0.21, 0.54, 0.035),
            (0.94, 0.54, 0.09, 0.47, 0.050),
            (1.00, 0.43, 0.17, 0.52, 0.040),
            (1.05, 0.46, 0.14, 0.55, 0.035),
            (0.96, 0.40, 0.18, 0.50, 0.050),
        )
        strength, cut_prob, mix_prob, erase, smooth = policies[
            variant % len(policies)
        ]
        taper = min(1.0, max(0.0, (1.0 - progress) / 0.16))
        taper = taper * taper * (3.0 - 2.0 * taper)
        strength *= 0.50 + 0.50 * taper
        cut_prob *= taper
        mix_prob *= taper

        p = rng.random(steps)
        cut = p < cut_prob
        mix = (p >= cut_prob) & (p < cut_prob + mix_prob)
        lam = rng.beta(1.0, 1.0, steps)
        mix_lam = rng.beta(0.35, 0.35, steps)
        lam[mix] = np.maximum(mix_lam[mix], 1.0 - mix_lam[mix])

        controls = np.empty((steps, 6), dtype=np.float32)
        controls[:, 0] = strength
        controls[:, 1] = np.where(cut | mix, 0.15, erase) * (
            0.60 + 0.40 * taper
        )
        controls[:, 2] = cut
        controls[:, 3] = mix
        controls[:, 4] = lam
        controls[:, 5] = np.where(cut | mix, smooth * 0.50, smooth)
        return torch.as_tensor(controls, device=self.device)

    @torch.no_grad()
    def _calibrate(self, model, images, augment):
        model.train()
        bn_layers = []
        for layer in model.modules():
            if isinstance(layer, _Residual):
                layer.drop = 0.0
            elif isinstance(layer, nn.BatchNorm2d):
                layer.reset_running_stats()
                bn_layers.append(layer)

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
                momentum = 1.0 / (j + 1)
                for layer in bn_layers:
                    layer.momentum = momentum
                x = images.index_select(0, idx)
                model(augment.weak(x, clean=(j % 3 == 0)))

        model.eval()

    def _train_one(self, images, targets, seed, variant, deadline, remaining):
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
            lr=0.01, momentum=0.9, nesterov=True, fused=self.cuda,
        )

        n = len(images)
        batch = self.batch
        steps = (n + batch - 1) // batch
        augment = _Augmentation(
            self.device, self.mean, self.std, variant
        )
        static_idx = torch.empty(batch, dtype=torch.long, device=self.device)
        static_ctrl = torch.empty(6, device=self.device)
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
        target_epochs = 340
        warmup = 6
        base_lr = (0.165 if variant % 3 != 2 else 0.155) * batch / 256.0
        ema_interval = 4
        ema_started = False
        last_ema_update = 0
        last_progress = 0.0
        planned = max(1, remaining)
        now = time.monotonic()
        local_deadline = now + (deadline - now) / planned

        while epoch < target_epochs:
            now = time.monotonic()
            if epoch_times:
                recent = float(np.median(epoch_times[-7:]))
                if now + recent * 1.10 + 5.0 >= local_deadline:
                    break
            elif now >= local_deadline - 5.0:
                break

            if epoch >= 3 and epoch_times:
                recent = float(np.median(epoch_times[-7:]))
                if epoch == 3:
                    if variant == 0:
                        capacity = epoch + max(
                            0.0, deadline - now - 15.0
                        ) / max(recent * 1.045, 0.001)
                        if capacity >= 1550:
                            planned = 6
                        elif capacity >= 1260:
                            planned = 5
                        elif capacity >= 965:
                            planned = 4
                        elif capacity >= 690:
                            planned = 3
                        elif capacity >= 425:
                            planned = 2
                        else:
                            planned = 1
                        local_deadline = now + (deadline - now) / planned

                    capacity = epoch + max(
                        0.0, local_deadline - now - 7.0
                    ) / max(recent * 1.025, 0.001)
                    target_epochs = min(
                        420, max(epoch + 1, int(capacity))
                    )

                elif epoch % 5 == 0:
                    possible = epoch + int(
                        max(0.0, local_deadline - now - 7.0)
                        / max(recent * 1.025, 0.001)
                    )
                    if possible < target_epochs:
                        target_epochs = max(epoch + 1, possible)
                    elif epoch < 0.55 * target_epochs:
                        target_epochs = min(
                            420, target_epochs + 3, possible
                        )

            epoch_start = time.monotonic()
            progress = max(last_progress, epoch / max(1, target_epochs - 1))
            last_progress = progress
            controls = self._controls(rng, steps, progress, variant)

            order = torch.randperm(n, device=self.device)
            needed = steps * batch - n
            if needed:
                extra = torch.randint(n, (needed,), device=self.device)
                order = torch.cat((order, extra))
            order = order.view(steps, batch)
            interrupted = False

            for j in range(steps):
                fractional_epoch = epoch + j / steps
                if fractional_epoch < warmup:
                    lr = base_lr * (0.06 + 0.94 * fractional_epoch / warmup)
                else:
                    phase = min(
                        1.0,
                        (fractional_epoch - warmup)
                        / max(1.0, target_epochs - warmup),
                    )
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
                                4.0 * steps,
                                max(ema_interval, total_steps * 0.15),
                            )
                            alpha = 1.0 - math.exp(-ema_interval / window)
                            torch._foreach_lerp_(ema_params, params, alpha)
                        last_ema_update = total_steps

                if j % 64 == 63 and time.monotonic() >= local_deadline - 5.0:
                    if self.cuda:
                        torch.cuda.synchronize()
                    interrupted = True
                    break

                if not self.cuda and time.monotonic() >= local_deadline - 5.0:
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
                    -(total_steps - last_ema_update) / max(1.0, 4.0 * steps)
                )
                torch._foreach_lerp_(ema_params, params, alpha)

        del graph, optimizer, model, params, decay, no_decay, ema_params
        self._calibrate(ema, images, augment)

        if self.cuda:
            ema.half()
            torch.cuda.synchronize()

        return ema, planned, epoch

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
        self._model_weights = []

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
        ids = torch.as_tensor(
            labels.reshape(-1), dtype=torch.long, device=self.device
        )
        targets = F.one_hot(ids, len(self.classes)).float()

        if self.cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())

            with torch.cuda.stream(stream):
                first, count, epochs = self._train_one(
                    images, targets, seed, 0, deadline, 1
                )
                self.models.append(first)
                self._model_weights.append(1.0)
                reference_epochs = max(1, epochs)

                for variant in range(1, count):
                    now = time.monotonic()
                    if deadline - now < 90.0:
                        break

                    model, _, trained = self._train_one(
                        images, targets, seed + 104729 * variant,
                        variant, deadline, count - variant
                    )
                    if trained >= min(100, reference_epochs * 0.50):
                        self.models.append(model)
                        weight = min(
                            1.0, trained / max(1.0, reference_epochs * 0.78)
                        )
                        self._model_weights.append(weight)

            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        else:
            model, _, _ = self._train_one(
                images, targets, seed, 0, deadline, 1
            )
            self.models.append(model)
            self._model_weights.append(1.0)

        del images, targets, ids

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
                padded[:, :, 1:33, 1:33],
                padded[:, :, 3:35, 3:35],
                padded[:, :, 1:33, 3:35],
                padded[:, :, 3:35, 1:33],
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

        for model, weight in zip(self.models, self._model_weights):
            logits = model(views).float()
            logits = 0.5 * (logits[:9] + logits[9:])
            combined = (
                0.56 * logits[0]
                + 0.28 * logits[1:5].mean(0)
                + 0.16 * logits[5:9].mean(0)
            )
            combined = combined - combined.mean()
            combined = combined * torch.rsqrt(
                combined.square().mean() + 1e-6
            )
            combined = combined * weight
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
                self._graph_input.copy_(x)
                self._graph.replay()
                return self.classes[self._graph_output.cpu().numpy()]

            x = x.to(self.device)
            indices = torch.empty(n, dtype=torch.long, device=self.device)
            for i in range(n):
                self._graph_input.copy_(x[i:i + 1])
                self._graph.replay()
                indices[i:i + 1].copy_(self._graph_output)

            return self.classes[indices.cpu().numpy()]

        indices = torch.cat(
            [self._infer_one(x[i:i + 1]) for i in range(n)]
        )
        return self.classes[indices.numpy()]
