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
        return x * (2.0 * s.sigmoid())[:, :, None, None]


class _ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, se, gelu, avg_down):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(cin)
        self.norm2 = nn.BatchNorm2d(cout)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.act = nn.GELU(approximate="tanh") if gelu else nn.SiLU()
        self.se = _SE(cout) if se else nn.Identity()
        self.drop = drop

        if stride == 2 and avg_down:
            self.proj = nn.Sequential(
                nn.AvgPool2d(2, 2),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        elif cin != cout or stride != 1:
            self.proj = nn.Conv2d(cin, cout, 1, stride, bias=False)
        else:
            self.proj = None

    def forward(self, x):
        z = self.act(self.norm1(x))
        skip = x if self.proj is None else self.proj(z)
        z = self.conv1(z)
        z = self.conv2(self.act(self.norm2(z)))
        z = self.se(z)
        if self.training and self.drop:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) < keep
            z = z * (mask.to(z.dtype) / keep)
        return skip + z


class _Network(nn.Module):
    def __init__(
        self, classes, widths, depths, drop, se_start,
        gelu=False, avg_down=True, stem=64
    ):
        super().__init__()
        self.stem = nn.Conv2d(3, stem, 3, 1, 1, bias=False)
        layers = []
        cin = stem
        total = sum(depths)
        k = 0
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                rate = drop * k / max(1, total - 1)
                layers.append(
                    _ResidualBlock(
                        cin, cout, stride, rate,
                        stage >= se_start, gelu, avg_down
                    )
                )
                cin = cout
                k += 1
        self.blocks = nn.Sequential(*layers)
        self.norm = nn.BatchNorm2d(cin)
        self.act = nn.GELU(approximate="tanh") if gelu else nn.SiLU()
        self.head = nn.Linear(cin, classes)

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

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = self.act(self.norm(x))
        return self.head(x.mean((2, 3)))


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

    def _normalize(self, x):
        return (x - self.mean) * self.inv_std

    def weak(self, x):
        n = len(x)
        r = torch.rand((4, n, 1, 1), device=self.device)
        shift = r[3] < 0.42
        dx = ((r[0] * 5).floor() - 2) * shift
        dy = ((r[1] * 5).floor() - 2) * shift
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        gx = self.gx * flip + dx / 16.0 + self.gy * 0.0
        gy = self.gy + dy / 16.0 + self.gx * 0.0
        grid = torch.stack((gx, gy), dim=-1)
        x = F.grid_sample(
            x.permute(0, 3, 1, 2),
            grid,
            mode="nearest",
            padding_mode="reflection",
            align_corners=False,
        ).permute(0, 2, 3, 1)
        return self._normalize(x).permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

    def _equalize(self, x):
        n = x.shape[0]
        bins = (x * 255.0).round().long().reshape(n, 1024, 3)
        hist = torch.zeros(
            (n, 256, 3), dtype=torch.float32, device=self.device
        )
        hist.scatter_add_(1, bins, torch.ones_like(bins, dtype=torch.float32))
        cdf = hist.cumsum(1)
        first = torch.where(
            hist > 0, cdf, 1025.0
        ).amin(1, keepdim=True)
        lut = (cdf - first) / (1024.0 - first).clamp_min(1.0)
        result = lut.gather(1, bins).reshape_as(x)
        return torch.where(
            (first < 1024.0).unsqueeze(1), result, x
        )

    def __call__(self, x, labels, control):
        n = x.shape[0]
        r = torch.rand((32, n, 1, 1), device=self.device)
        strength = control[0]
        erase_prob = control[1]
        cut_prob = control[2]
        mix_prob = control[3]
        mix_lambda = control[4]
        crop_strength = control[5]

        dx = (r[0] * 9.0).floor() - 4.0
        dy = (r[1] * 9.0).floor() - 4.0
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = (r[3] * 12.0).floor()
        sign = torch.where(r[4] < 0.5, -1.0, 1.0)
        mag = (0.18 + 0.82 * r[5]) * sign * strength

        angle = mag * 0.40 * (op < 2)
        shear_x = mag * 0.28 * (op == 2)
        shear_y = mag * 0.28 * (op == 3)
        dx = dx + 6.0 * mag * (op == 4)
        dy = dy + 6.0 * mag * (op == 5)

        zoom = ((op == 6) | (op == 7))
        scale = 1.0 - (0.06 + 0.20 * r[6]) * crop_strength * zoom
        scale = scale + 0.13 * mag * (op == 8)
        aspect = 1.0 + 0.12 * mag * (op == 7)
        a = angle.cos() * scale
        b = angle.sin() * scale

        gx = (
            a * aspect * self.gx
            + (shear_x - b) * self.gy
        ) * flip + dx / 16.0
        gy = (
            (b + shear_y) * self.gx
            + a / aspect * self.gy
            + dy / 16.0
        )
        grid = torch.stack((gx, gy), dim=-1)

        x = F.grid_sample(
            x.permute(0, 3, 1, 2),
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        ).permute(0, 2, 3, 1)

        photo = (r[7] * 15.0).floor().unsqueeze(-1)
        v = ((2.0 * r[8] - 1.0) * strength).unsqueeze(-1)
        gray = (x * self.gray).sum(-1, keepdim=True)
        center = gray.mean((1, 2), keepdim=True)

        bright = 1.0 + 0.72 * v * (photo == 0)
        contrast = 1.0 + 0.82 * v * (photo == 1)
        saturation = 1.0 + 0.95 * v * (photo == 2)
        x = (x - gray) * saturation + gray
        x = ((x - center) * contrast + center) * bright
        x = x.clamp_(0.0, 1.0)

        low = x.amin((1, 2), keepdim=True)
        high = x.amax((1, 2), keepdim=True)
        auto = (x - low) / (high - low).clamp_min(0.06)
        x = torch.where(
            photo == 3, torch.lerp(x, auto, strength), x
        )

        threshold = (0.88 - 0.48 * r[9] * strength).unsqueeze(-1)
        x = torch.where(
            (photo == 4) & (x > threshold), 1.0 - x, x
        )
        levels = torch.where(
            r[10].unsqueeze(-1) < 0.5, 15.0, 31.0
        )
        x = torch.where(
            photo == 5, (x * levels).round() / levels, x
        )
        x = torch.where(
            (photo == 6) & (r[11].unsqueeze(-1) < 0.32 * strength),
            1.0 - x, x
        )
        x = torch.where(
            (photo == 7) & (r[12].unsqueeze(-1) < 0.55 * strength),
            gray, x
        )

        if self.variant != 1:
            eq = self._equalize(x)
            x = torch.where(
                photo == 8, torch.lerp(x, eq, 0.85 * strength), x
            )

        blurred = F.avg_pool2d(
            x.permute(0, 3, 1, 2),
            3, stride=1, padding=1, count_include_pad=False
        ).permute(0, 2, 3, 1)
        x = torch.where(
            photo == 9, x + 1.25 * v * (x - blurred), x
        )

        jitter = (r[13] < 0.45 * strength).unsqueeze(-1)
        brightness = ((r[14] - 0.5) * 0.38 * strength).unsqueeze(-1)
        contrast = ((r[15] - 0.5) * 0.44 * strength).unsqueeze(-1)
        color = ((r[16] - 0.5) * 0.44 * strength).unsqueeze(-1)
        jittered = (x - gray) * (1.0 + color) + gray
        jittered = (jittered - 0.5) * (1.0 + contrast) + 0.5
        jittered = jittered * (1.0 + brightness)
        x = torch.where(jitter, jittered, x)
        x = self._normalize(x.clamp_(0.0, 1.0))

        choice = r[17]
        cut = choice < cut_prob
        mix = (choice >= cut_prob) & (choice < cut_prob + mix_prob)

        erase_size = (9.0 + 10.0 * r[18]).floor()
        ex = (r[19] * 32.0).floor()
        ey = (r[20] * 32.0).floor()
        erase_rate = torch.where(
            cut | mix, erase_prob * 0.32, erase_prob
        )
        erase = (
            ((self.x - ex).abs() < erase_size * 0.5)
            & ((self.y - ey).abs() < erase_size * 0.5)
            & (r[21] < erase_rate)
        )
        x = x.masked_fill(erase.unsqueeze(-1), 0.0)

        side = 32.0 * torch.sqrt(1.0 - r[22])
        cx = (r[23] * 32.0).floor()
        cy = (r[24] * 32.0).floor()
        box = (
            ((self.x - cx).abs() < side * 0.5)
            & ((self.y - cy).abs() < side * 0.5)
        )
        weight = (box & cut).float() + mix.float() * (1.0 - mix_lambda)
        fraction = weight.mean((1, 2)).unsqueeze(1)
        x = torch.lerp(x, x.flip(0), weight.unsqueeze(-1))
        labels = torch.lerp(labels, labels.flip(0), fraction)

        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )
        return x, labels


class Classifier:
    def __init__(self):
        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self._host_input = None
        self._host_output = None

    def _specification(self, variant):
        if not self.cuda:
            return dict(
                widths=(32, 64, 128), depths=(2, 2, 2),
                drop=0.04, se_start=2, stem=32
            )
        if variant == 0:
            return dict(
                widths=(64, 160, 320, 640),
                depths=(2, 4, 6, 2),
                drop=0.105,
                se_start=1,
                gelu=False,
                avg_down=True,
            )
        if variant == 1:
            return dict(
                widths=(96, 192, 384),
                depths=(3, 4, 5),
                drop=0.065,
                se_start=2,
                gelu=False,
                avg_down=False,
            )
        return dict(
            widths=(64, 160, 320, 640),
            depths=(2, 4, 5, 2),
            drop=0.085,
            se_start=2,
            gelu=True,
            avg_down=True,
        )

    def _model(self, variant):
        net = _Network(
            len(self.classes), **self._specification(variant)
        )
        return net.to(
            device=self.device, memory_format=torch.channels_last
        )

    def _controls(self, rng, steps, progress, variant):
        t = min(1.0, max(0.0, (1.0 - progress) / 0.16))
        taper = 0.5 - 0.5 * math.cos(math.pi * t)
        ramp = min(1.0, 0.65 + progress * 7.0)
        strength = (0.52 + 0.48 * taper) * ramp

        if variant == 0:
            cut, mix, erase = 0.46, 0.14, 0.57
        elif variant == 1:
            cut, mix, erase = 0.36, 0.19, 0.63
            strength *= 0.94
        else:
            cut, mix, erase = 0.52, 0.10, 0.52
            strength *= 1.03

        controls = np.empty((steps, 6), dtype=np.float32)
        controls[:, 0] = strength
        controls[:, 1] = erase * (0.46 + 0.54 * taper)
        controls[:, 2] = cut * taper * ramp
        controls[:, 3] = mix * taper * ramp
        lam = rng.beta(0.35, 0.35, size=steps)
        controls[:, 4] = np.maximum(lam, 1.0 - lam)
        controls[:, 5] = 0.55 + 0.45 * taper
        return torch.as_tensor(controls, device=self.device)

    @torch.no_grad()
    def _calibrate(self, model, images, augment):
        model.train()
        norms = []
        for module in model.modules():
            if isinstance(module, _ResidualBlock):
                module.drop = 0.0
            elif isinstance(module, nn.BatchNorm2d):
                module.reset_running_stats()
                norms.append(module)

        count = min(len(images), self.batch * (64 if self.cuda else 12))
        order = torch.randperm(
            len(images), device=self.device
        )[:count]

        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.cuda,
        ):
            for j, idx in enumerate(order.split(self.batch)):
                if idx.numel() < 2:
                    continue
                momentum = 1.0 / (j + 1)
                for norm in norms:
                    norm.momentum = momentum
                model(augment.weak(images.index_select(0, idx)))
        model.eval()

    def _train_one(self, images, targets, seed, variant, deadline):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = self._model(variant).train()
        ema = self._model(variant).eval()
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)

        params = list(model.parameters())
        ema_params = list(ema.parameters())
        decay = [p for p in params if p.ndim >= 2]
        no_decay = [p for p in params if p.ndim < 2]

        weight_decay = 0.00045 if variant != 1 else 0.0005
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": weight_decay},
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
        augment = _Augmentation(
            self.device, self.mean, self.std, variant
        )
        static_idx = torch.empty(
            batch, dtype=torch.long, device=self.device
        )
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
                loss = -(
                    F.log_softmax(logits.float(), dim=1) * y
                ).sum(1).mean()
            loss.backward()

        epoch = 0
        total_steps = 0
        ema_interval = 4
        ema_started = False
        last_ema_update = 0
        epoch_times = []
        planned_models = 1
        local_deadline = deadline
        target_epochs = 360 if self.cuda else 80
        warmup = 6 if self.cuda else 4
        base_lr = (0.18 if variant != 1 else 0.17) * batch / 256.0
        last_progress = 0.0
        last_phase = 0.0
        estimated_epoch = None

        while epoch < target_epochs:
            now = time.monotonic()
            if epoch_times:
                recent = float(np.median(epoch_times[-7:]))
                if estimated_epoch is None:
                    estimated_epoch = recent
                else:
                    estimated_epoch = 0.7 * estimated_epoch + 0.3 * recent
                if now + estimated_epoch * 1.1 + 5.0 >= local_deadline:
                    break
            elif now >= local_deadline - 5.0:
                break

            if epoch == 4 and self.cuda:
                speed = max(0.001, float(np.median(epoch_times[-3:])))
                capacity = max(0.0, deadline - now - 12.0) / (speed * 1.04)

                if variant == 0:
                    if capacity >= 855:
                        planned_models = 3
                    elif capacity >= 515:
                        planned_models = 2
                    else:
                        planned_models = 1

                    if planned_models == 3:
                        share = 1.0 / 3.08
                    elif planned_models == 2:
                        share = 1.0 / 2.08
                    else:
                        share = 1.0

                    local_deadline = now + (deadline - now) * share

                available_epochs = int(
                    max(0.0, local_deadline - now - 8.0) / (speed * 1.035)
                )
                limit = 470 if planned_models == 1 else 410
                if variant:
                    limit = 440
                target_epochs = min(
                    limit, max(epoch + 1, epoch + available_epochs)
                )

            elif epoch >= 8 and epoch % 5 == 0 and epoch_times:
                recent = float(np.median(epoch_times[-7:]))
                remaining = max(
                    0.0, local_deadline - time.monotonic() - 7.0
                )
                possible = epoch + int(
                    remaining / max(0.001, recent * 1.025)
                )
                target_epochs = min(
                    target_epochs, max(epoch + 1, possible)
                )

            progress = max(
                last_progress,
                min(1.0, epoch / max(1, target_epochs - 1))
            )
            last_progress = progress
            controls = self._controls(rng, steps, progress, variant)
            order = torch.randperm(n, device=self.device)
            needed = steps * batch - n
            if needed:
                extra = torch.randint(
                    n, (needed,), device=self.device
                )
                order = torch.cat((order, extra))
            order = order.view(steps, batch)

            epoch_start = time.monotonic()
            interrupted = False

            for j in range(steps):
                fractional_epoch = epoch + j / steps
                if fractional_epoch < warmup:
                    lr = base_lr * (
                        0.055 + 0.945 * fractional_epoch / warmup
                    )
                else:
                    phase = max(
                        last_phase,
                        min(
                            1.0,
                            (fractional_epoch - warmup)
                            / max(1.0, target_epochs - warmup)
                        )
                    )
                    last_phase = phase
                    lr = base_lr * (
                        0.0015
                        + 0.9985 * 0.5 * (1.0 + math.cos(math.pi * phase))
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

                if j % 32 == 31:
                    if time.monotonic() >= local_deadline - 5.0:
                        interrupted = True
                        break

            if self.cuda:
                torch.cuda.synchronize()

            elapsed = time.monotonic() - epoch_start
            if not interrupted and (epoch > 0 or not self.cuda):
                epoch_times.append(elapsed)

            epoch += 1
            if interrupted or time.monotonic() >= local_deadline - 5.0:
                break

        with torch.no_grad():
            if not ema_started:
                ema.load_state_dict(model.state_dict())
            elif last_ema_update < total_steps:
                alpha = 1.0 - math.exp(
                    -(total_steps - last_ema_update)
                    / max(1.0, 4.0 * steps)
                )
                torch._foreach_lerp_(ema_params, params, alpha)

        del graph, optimizer, model, params, ema_params, decay, no_decay
        self._calibrate(ema, images, augment)

        if self.cuda:
            ema.half()
            torch.cuda.synchronize()

        return ema, planned_models

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4090.0

        torch.set_num_threads(1)
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")
        self.batch = 256 if self.cuda else 64
        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self._host_input = None
        self._host_output = None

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
            np.ascontiguousarray(X_train, dtype=np.uint8),
            device=self.device,
        ).float().mul_(1.0 / 255.0)

        self.mean = images.mean((0, 1, 2), keepdim=True)
        self.std = images.std(
            (0, 1, 2), keepdim=True
        ).clamp_min_(1e-4)
        self.inv_std = self.std.reciprocal()

        ids = torch.as_tensor(
            labels.reshape(-1), dtype=torch.long, device=self.device
        )
        targets = F.one_hot(ids, len(self.classes)).float()
        targets.mul_(0.965).add_(0.035 / len(self.classes))

        if self.cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                net, count = self._train_one(
                    images, targets, seed, 0, deadline
                )
                self.models.append(net)

                for variant in range(1, count):
                    now = time.monotonic()
                    remaining = deadline - now
                    if remaining < 100.0:
                        break
                    if count == 3 and variant == 1:
                        portion = remaining * 0.535
                    else:
                        portion = remaining / (count - variant)

                    net, _ = self._train_one(
                        images,
                        targets,
                        seed + 104729 * variant,
                        variant,
                        now + portion,
                    )
                    self.models.append(net)

            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        else:
            net, _ = self._train_one(
                images, targets, seed, 0, deadline
            )
            self.models.append(net)

        del images, targets, ids
        self._prepare_inference()
        return self

    def _views(self, x):
        x = (x.float() * (1.0 / 255.0) - self.mean) * self.inv_std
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
            paired = (logits[:9] + logits[9:]) * 0.5
            combined = (
                paired[0] * 0.50
                + paired[1:5].mean(0) * 0.22
                + paired[5:9].mean(0) * 0.28
            )

            probs = F.softmax(logits * 0.8, dim=1)
            probs = (probs[:9] + probs[9:]) * 0.5
            pooled = (
                probs[0] * 0.50
                + probs[1:5].mean(0) * 0.22
                + probs[5:9].mean(0) * 0.28
            )
            combined = (
                combined * 0.80
                + pooled.clamp_min(1e-12).log() * 0.25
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
        self._host_input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self._host_output = torch.empty(
            1, dtype=torch.long, pin_memory=True
        )
        self._input_array = self._host_input.numpy()
        self._output_array = self._host_output.numpy()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(stream):
            for _ in range(5):
                self._infer_one(self._graph_input)

            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self._graph_output = self._infer_one(self._graph_input)
            self._graph.replay()
            self._host_output.copy_(
                self._graph_output, non_blocking=True
            )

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

        if self.cuda:
            if n == 1:
                np.copyto(self._input_array, x)
                self._graph_input.copy_(
                    self._host_input, non_blocking=True
                )
                self._graph.replay()
                self._host_output.copy_(
                    self._graph_output, non_blocking=True
                )
                torch.cuda.current_stream().synchronize()
                return self.classes[self._output_array]

            inputs = torch.as_tensor(
                np.ascontiguousarray(x), device=self.device
            )
            indices = torch.empty(
                n, dtype=torch.long, device=self.device
            )
            for i in range(n):
                self._graph_input.copy_(inputs[i:i + 1])
                self._graph.replay()
                indices[i:i + 1].copy_(self._graph_output)
            return self.classes[indices.cpu().numpy()]

        inputs = torch.as_tensor(
            np.ascontiguousarray(x), device=self.device
        )
        indices = torch.cat(
            [self._infer_one(inputs[i:i + 1]) for i in range(n)]
        )
        return self.classes[indices.numpy()]
