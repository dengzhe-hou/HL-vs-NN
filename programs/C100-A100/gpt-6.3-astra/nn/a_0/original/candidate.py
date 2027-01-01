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


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride, drop, se, gelu):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.proj = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.se = _SE(cout) if se else nn.Identity()
        self.drop = drop
        self.gelu = gelu

    def activate(self, x):
        if self.gelu:
            return F.gelu(x, approximate="tanh")
        return F.silu(x)

    def forward(self, x):
        z = self.activate(self.bn1(x))
        skip = x if self.proj is None else self.proj(z)
        z = self.conv1(z)
        z = self.conv2(self.activate(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop > 0.0:
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) >= self.drop
            z = z * mask.to(z.dtype) * (1.0 / (1.0 - self.drop))
        return skip + z


class _Network(nn.Module):
    def __init__(self, classes, widths, depths, drop, se_from, gelu=False):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        cin = 64
        body = []
        total = sum(depths)
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                rate = drop * len(body) / max(1, total - 1)
                body.append(
                    _Residual(
                        cin, cout, stride, rate,
                        stage >= se_from, gelu
                    )
                )
                cin = cout
        self.body = nn.Sequential(*body)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)
        self.gelu = gelu

        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(
                    layer.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)

        for layer in self.modules():
            if isinstance(layer, _SE):
                nn.init.zeros_(layer.expand.weight)

    def forward(self, x):
        x = self.body(self.stem(x))
        x = self.bn(x)
        if self.gelu:
            x = F.gelu(x, approximate="tanh")
        else:
            x = F.silu(x)
        return self.fc(x.mean((2, 3)))


class _Augmentation:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.std = std
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.x = axis.view(1, 1, 32)
        self.y = axis.view(1, 32, 1)
        self.gx = (self.x - 15.5) / 16.0
        self.gy = (self.y - 15.5) / 16.0
        self.gray = torch.tensor(
            [0.299, 0.587, 0.114],
            dtype=torch.float32, device=device
        ).view(1, 1, 1, 3)

    def weak(self, x):
        n = x.shape[0]
        r = torch.rand((4, n, 1, 1), device=self.device)
        translate = r[3] < 0.55
        dx = ((r[0] * 5).floor() - 2) * translate
        dy = ((r[1] * 5).floor() - 2) * translate
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        gx = self.gx * flip + dx / 16.0 + self.gy * 0.0
        gy = self.gy + dy / 16.0 + self.gx * 0.0
        grid = torch.stack((gx, gy), dim=-1)
        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid,
            mode="nearest", padding_mode="reflection",
            align_corners=False
        ).permute(0, 2, 3, 1)
        return ((x - self.mean) / self.std).permute(
            0, 3, 1, 2
        ).contiguous(memory_format=torch.channels_last)

    def __call__(self, x, target, control):
        n = x.shape[0]
        r = torch.rand((26, n, 1, 1), device=self.device)
        strength = control[0]
        erase_prob = control[1]
        cut_prob = control[2]
        mix_prob = control[3]

        dx = (r[0] * 9).floor() - 4
        dy = (r[1] * 9).floor() - 4
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = (r[3] * 12).floor()
        mag = (r[4] * 2.0 - 1.0) * strength
        angle = mag * 0.42 * (op < 2)
        shear_x = mag * 0.28 * (op == 2)
        shear_y = mag * 0.28 * (op == 3)
        dx = dx + mag * 6.0 * (op == 4)
        dy = dy + mag * 6.0 * (op == 5)
        scale = 1.0 + mag * 0.18 * (op == 6)
        a = angle.cos() * scale
        b = angle.sin() * scale
        gx = (a * self.gx + (shear_x - b) * self.gy) * flip + dx / 16.0
        gy = (b + shear_y) * self.gx + a * self.gy + dy / 16.0
        grid = torch.stack((gx, gy), dim=-1)
        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid,
            mode="bilinear", padding_mode="reflection",
            align_corners=False
        ).permute(0, 2, 3, 1)

        photo = (r[5] * 13).floor().unsqueeze(-1)
        v = ((r[6] * 2.0 - 1.0) * strength).unsqueeze(-1)
        gray = (x * self.gray).sum(-1, keepdim=True)
        center = gray.mean((1, 2), keepdim=True)

        saturation = 1.0 + 0.90 * v * (photo == 2)
        contrast = 1.0 + 0.78 * v * (photo == 1)
        brightness = 1.0 + 0.65 * v * (photo == 0)
        x = (x - gray) * saturation + gray
        x = ((x - center) * contrast + center) * brightness

        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.08)
        x = torch.where(photo == 3, x + strength * (auto - x), x)

        threshold = 0.86 - 0.44 * r[7].unsqueeze(-1) * strength
        x = torch.where(
            (photo == 4) & (x > threshold), 1.0 - x, x
        )
        levels = torch.where(
            r[8].unsqueeze(-1) < 0.5, 15.0, 31.0
        )
        x = torch.where(
            photo == 5, (x * levels).round() / levels, x
        )
        x = torch.where(
            (photo == 6) & (r[9].unsqueeze(-1) < 0.22 * strength),
            1.0 - x, x
        )
        x = torch.where(
            (photo == 7) & (r[10].unsqueeze(-1) < 0.55 * strength),
            gray, x
        )

        tint = (r[11:14].permute(1, 2, 3, 0) - 0.5) * (
            0.20 * strength
        )
        x = torch.where(photo == 8, x + tint, x)

        extra = (r[14] < 0.38 * strength).unsqueeze(-1)
        extra_mag = (
            (r[15] - 0.5) * 0.56 * strength
        ).unsqueeze(-1)
        extra_center = torch.where(
            r[16].unsqueeze(-1) < 0.5, 0.0, 0.5
        )
        x = torch.where(
            extra,
            (x - extra_center) * (1.0 + extra_mag) + extra_center,
            x
        )
        x = (x.clamp_(0.0, 1.0) - self.mean) / self.std

        cut = r[17] < cut_prob
        mix = (r[17] >= cut_prob) & (r[17] < cut_prob + mix_prob)
        mixed = cut | mix

        size = (10.0 + 9.0 * r[18]).floor()
        ex = (32.0 * r[19]).floor()
        ey = (32.0 * r[20]).floor()
        erase = (
            ((self.x - ex).abs() < size * 0.5)
            & ((self.y - ey).abs() < size * 0.5)
            & (r[21] < erase_prob * torch.where(mixed, 0.32, 1.0))
        )
        x = x.masked_fill(erase.unsqueeze(-1), 0.0)

        side = 32.0 * r[22].sqrt()
        cx = (32.0 * r[23]).floor()
        cy = (32.0 * r[24]).floor()
        box = (
            ((self.x - cx).abs() < side * 0.5)
            & ((self.y - cy).abs() < side * 0.5)
        )
        mix_amount = 0.5 * r[25].square()
        mask = (box & cut).float() + mix_amount * mix
        fraction = mask.mean((1, 2)).unsqueeze(1)
        x = torch.lerp(x, x.flip(0), mask.unsqueeze(-1))
        target = torch.lerp(target, target.flip(0), fraction)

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
        if variant == 0:
            return dict(
                widths=(64, 160, 320, 640),
                depths=(2, 3, 5, 2),
                drop=0.105,
                se_from=1,
                gelu=False
            )
        if variant == 1:
            return dict(
                widths=(96, 192, 384),
                depths=(3, 4, 4),
                drop=0.075,
                se_from=1,
                gelu=False
            )
        if variant == 2:
            return dict(
                widths=(64, 160, 320, 640),
                depths=(2, 3, 4, 3),
                drop=0.09,
                se_from=2,
                gelu=True
            )
        return dict(
            widths=(64, 128, 320, 640),
            depths=(2, 4, 5, 2),
            drop=0.10,
            se_from=1,
            gelu=False
        )

    def _make_model(self, variant):
        return _Network(
            len(self.classes), **self._spec(variant)
        ).to(device=self.device, memory_format=torch.channels_last)

    def _controls(self, progress, variant):
        taper = min(1.0, max(0.0, (1.0 - progress) / 0.18))
        taper = 0.5 - 0.5 * math.cos(math.pi * taper)
        rise = min(1.0, 0.65 + 7.0 * progress)

        strengths = (0.98, 0.94, 1.05, 0.96)
        cuts = (0.46, 0.52, 0.37, 0.45)
        mixes = (0.16, 0.10, 0.22, 0.15)
        erases = (0.55, 0.52, 0.58, 0.54)

        strength = strengths[variant] * (0.48 + 0.52 * taper) * rise
        erase = erases[variant] * (0.54 + 0.46 * taper)
        cut = cuts[variant] * taper * rise
        mix = mixes[variant] * taper * rise
        return torch.tensor(
            [strength, erase, cut, mix],
            device=self.device, dtype=torch.float32
        )

    @torch.no_grad()
    def _calibrate(self, model, images, augment):
        model.train()
        for layer in model.modules():
            if isinstance(layer, _Residual):
                layer.drop = 0.0
            elif isinstance(layer, nn.BatchNorm2d):
                layer.reset_running_stats()
                layer.momentum = 0.1

        count = min(len(images), self.batch * 64)
        order = torch.randperm(len(images), device=self.device)[:count]
        bns = [
            layer for layer in model.modules()
            if isinstance(layer, nn.BatchNorm2d)
        ]
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16, enabled=self.cuda
        ):
            for j, idx in enumerate(order.split(self.batch)):
                if idx.numel() < 2:
                    continue
                momentum = 1.0 / (j + 1)
                for layer in bns:
                    layer.momentum = momentum
                model(augment.weak(images.index_select(0, idx)))
        model.eval()

    def _train_one(self, images, targets, seed, variant, deadline):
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
                {"params": no_decay, "weight_decay": 0.0}
            ],
            lr=0.01, momentum=0.9, nesterov=True,
            fused=self.cuda
        )

        n = len(images)
        batch = self.batch
        steps = (n + batch - 1) // batch
        needed = steps * batch - n
        augment = _Augmentation(self.device, self.mean, self.std)

        static_idx = torch.empty(
            batch, dtype=torch.long, device=self.device
        )
        static_ctrl = torch.empty(
            4, dtype=torch.float32, device=self.device
        )
        graph = None

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x = images.index_select(0, static_idx)
            y = targets.index_select(0, static_idx)
            x, y = augment(x, y, static_ctrl)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16, enabled=self.cuda,
                cache_enabled=False
            ):
                logits = model(x)
                loss = -(F.log_softmax(
                    logits.float(), dim=1
                ) * y).sum(1).mean()
            loss.backward()

        epoch = 0
        total_steps = 0
        epoch_times = []
        planned_models = 1
        local_deadline = deadline
        target_epochs = 340 if self.cuda else 200
        max_epochs = (385, 370, 370, 350)[variant]
        warmup = 6
        base_lr = (0.18, 0.17, 0.165, 0.18)[variant] * batch / 256.0
        ema_interval = 4
        ema_started = False
        last_ema_update = 0
        previous_progress = 0.0
        previous_phase = 0.0

        while epoch < target_epochs:
            now = time.monotonic()
            if epoch_times:
                recent = float(np.median(epoch_times[-7:]))
                if now + recent * 1.10 + 5.0 >= local_deadline:
                    break
            elif now >= local_deadline - 5.0:
                break

            if epoch >= 4 and epoch_times:
                recent = float(np.median(epoch_times[-6:]))
                if epoch == 4:
                    if variant == 0 and self.cuda:
                        capacity = (
                            (deadline - now - 25.0)
                            / max(1e-3, recent * 1.045)
                        ) + epoch
                        if capacity >= 1090:
                            planned_models = 4
                        elif capacity >= 760:
                            planned_models = 3
                        elif capacity >= 455:
                            planned_models = 2
                        else:
                            planned_models = 1

                        if planned_models == 1:
                            fraction = 1.0
                        elif planned_models == 2:
                            fraction = 0.455
                        elif planned_models == 3:
                            fraction = 0.305
                        else:
                            fraction = 0.232

                        local_deadline = now + (
                            deadline - now
                        ) * fraction
                    capacity = (
                        (local_deadline - now - 8.0)
                        / max(1e-3, recent * 1.035)
                    )
                    target_epochs = min(
                        max_epochs, max(epoch + 1, epoch + int(capacity))
                    )
                elif epoch % 5 == 0:
                    remaining = max(0.0, local_deadline - now - 8.0)
                    possible = epoch + int(
                        remaining / max(1e-3, recent * 1.025)
                    )
                    if possible < target_epochs:
                        target_epochs = max(epoch + 1, possible)
                    elif epoch < 0.55 * target_epochs:
                        target_epochs = min(
                            max_epochs, possible, target_epochs + 3
                        )

            epoch_start = time.monotonic()
            progress = max(
                previous_progress,
                epoch / max(1, target_epochs - 1)
            )
            progress = min(1.0, progress)
            previous_progress = progress

            static_ctrl.copy_(self._controls(progress, variant))
            order = torch.randperm(n, device=self.device)
            if needed:
                extra = torch.randint(n, (needed,), device=self.device)
                order = torch.cat((order, extra))
            order = order.view(steps, batch)
            interrupted = False

            for j in range(steps):
                fractional_epoch = epoch + j / steps
                if fractional_epoch < warmup:
                    lr = base_lr * (
                        0.05 + 0.95 * fractional_epoch / warmup
                    )
                else:
                    phase = (
                        (fractional_epoch - warmup)
                        / max(1.0, target_epochs - warmup)
                    )
                    phase = min(1.0, max(previous_phase, phase))
                    previous_phase = phase
                    lr = base_lr * (
                        0.0015 + 0.9985 * 0.5
                        * (1.0 + math.cos(math.pi * phase))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                static_idx.copy_(order[j])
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
                                max(ema_interval, total_steps * 0.15)
                            )
                            alpha = 1.0 - math.exp(
                                -ema_interval / window
                            )
                            torch._foreach_lerp_(
                                ema_params, params, alpha
                            )
                        last_ema_update = total_steps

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
        elif last_ema_update < total_steps:
            with torch.no_grad():
                alpha = 1.0 - math.exp(
                    -(total_steps - last_ema_update)
                    / max(1.0, 4.0 * steps)
                )
                torch._foreach_lerp_(ema_params, params, alpha)

        del graph, optimizer, model, params, decay, no_decay, ema_params
        self._calibrate(ema, images, augment)
        if self.cuda:
            ema.half()
            torch.cuda.current_stream().synchronize()
        return ema, planned_models, epoch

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
        self.std = images.std(
            (0, 1, 2), keepdim=True
        ).clamp_min_(1e-4)
        ids = torch.as_tensor(
            labels.reshape(-1), dtype=torch.long, device=self.device
        )
        onehot = F.one_hot(ids, len(self.classes)).float()

        def make_targets(smoothing):
            return onehot * (1.0 - smoothing) + (
                smoothing / len(self.classes)
            )

        if self.cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                first, count, first_epochs = self._train_one(
                    images, make_targets(0.035), seed, 0, deadline
                )
                self.models.append(first)
                first_duration = time.monotonic() - start
                first_epoch_time = first_duration / max(1, first_epochs)

                for variant in range(1, count):
                    now = time.monotonic()
                    remaining = deadline - now
                    relative_costs = (1.0, 1.22, 1.0, 1.0)
                    current_cost = relative_costs[variant]
                    remaining_cost = sum(relative_costs[variant:count])
                    portion = remaining * current_cost / remaining_cost

                    if portion < max(
                        75.0, 105.0 * first_epoch_time * current_cost
                    ):
                        if remaining < max(
                            75.0, 105.0 * first_epoch_time * current_cost
                        ):
                            break
                        portion = remaining

                    smoothing = (0.035, 0.025, 0.045, 0.03)[variant]
                    net, _, trained_epochs = self._train_one(
                        images, make_targets(smoothing),
                        seed + variant * 104729,
                        variant, now + portion
                    )
                    if trained_epochs >= 90:
                        self.models.append(net)
                    if portion >= remaining - 1.0:
                        break

            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        else:
            net, _, _ = self._train_one(
                images, make_targets(0.035), seed, 0, deadline
            )
            self.models.append(net)

        del images, onehot, ids
        self._prepare_inference()
        return self

    def _views(self, x):
        x = (x.float() * (1.0 / 255.0) - self.mean) / self.std
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        zoom = F.interpolate(
            x[:, :, 1:31, 1:31],
            size=(32, 32), mode="bilinear",
            align_corners=False
        )
        views = torch.cat(
            (
                x,
                padded[:, :, 0:32, 2:34],
                padded[:, :, 4:36, 2:34],
                padded[:, :, 2:34, 0:32],
                padded[:, :, 2:34, 4:36],
                zoom
            ), dim=0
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
            logits = (logits[:6] + logits[6:]) * 0.5
            combined = (
                logits[0] * 0.54
                + logits[1:5].mean(0) * 0.38
                + logits[5] * 0.08
            )
            combined = combined - combined.mean()
            combined = combined / combined.square().mean().clamp_min(
                1e-6
            ).sqrt()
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
            indices = torch.empty(
                n, device=self.device, dtype=torch.long
            )
            for i in range(n):
                self._graph_input.copy_(x[i:i + 1])
                self._graph.replay()
                indices[i:i + 1].copy_(self._graph_output)
            return self.classes[indices.cpu().numpy()]

        indices = torch.cat(
            [self._infer_one(x[i:i + 1]) for i in range(n)]
        )
        return self.classes[indices.numpy()]
