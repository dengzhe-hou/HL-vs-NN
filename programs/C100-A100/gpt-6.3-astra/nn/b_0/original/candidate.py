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
    def __init__(self, cin, cout, stride, drop, se, avg_down):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SE(cout) if se else nn.Identity()
        self.drop = drop

        if cin == cout and stride == 1:
            self.shortcut = None
        elif stride == 2 and avg_down:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        else:
            self.shortcut = nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        z = F.silu(self.bn1(x))
        skip = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) < keep
            z = z * mask.to(z.dtype) * (1.0 / keep)
        return skip + z


class _WideResNet(nn.Module):
    def __init__(self, classes, widths, depths, drop, se, avg_down):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        layers = []
        cin = 64
        total = sum(depths)
        index = 0
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                index += 1
                layers.append(
                    _Residual(
                        cin, cout, stride,
                        drop * index / total,
                        se and stage >= 1,
                        avg_down,
                    )
                )
                cin = cout

        self.body = nn.Sequential(*layers)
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

    def forward(self, x):
        x = self.body(self.stem(x))
        x = F.silu(self.bn(x)).mean((2, 3))
        return self.fc(x)


class _Augment:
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

    def weak(self, x):
        n = x.shape[0]
        r = torch.rand((4, n, 1, 1), device=self.device)
        shift = (r[3] < 0.65).float()
        dx = ((r[0] * 7).floor() - 3) * shift
        dy = ((r[1] * 7).floor() - 3) * shift
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        gx = (self.gx * flip + dx / 16.0).expand(-1, 32, -1)
        gy = (self.gy + dy / 16.0).expand(-1, -1, 32)
        grid = torch.stack((gx, gy), -1)
        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid,
            mode="nearest", padding_mode="reflection",
            align_corners=False,
        ).permute(0, 2, 3, 1)
        x = (x - self.mean) * self.inv_std
        return x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

    def __call__(self, x, target, control):
        n = x.shape[0]
        r = torch.rand((29, n, 1, 1), device=self.device)
        strength = control[0]

        dx = (r[0] * 9).floor() - 4
        dy = (r[1] * 9).floor() - 4
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = (r[3] * 12).floor()
        mag = (r[4] * 2.0 - 1.0) * strength
        angle = mag * 0.42 * (op < 2)
        shear_x = mag * 0.27 * (op == 2)
        shear_y = mag * 0.27 * (op == 3)
        dx = dx + mag * 6.0 * (op == 4)
        dy = dy + mag * 6.0 * (op == 5)
        scale = 1.0 + mag * 0.17 * ((op == 6) | (op == 7))
        a = angle.cos() * scale
        b = angle.sin() * scale
        gx = (a * self.gx + (shear_x - b) * self.gy) * flip + dx / 16.0
        gy = (b + shear_y) * self.gx + a * self.gy + dy / 16.0
        grid = torch.stack((gx, gy), dim=-1)

        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid,
            mode="bilinear", padding_mode="reflection",
            align_corners=False,
        ).permute(0, 2, 3, 1)

        photo = (r[5] * 13).floor().unsqueeze(-1)
        v = ((r[6] * 2.0 - 1.0) * strength).unsqueeze(-1)
        gray = (x * self.gray).sum(-1, keepdim=True)
        center = gray.mean((1, 2), keepdim=True)
        brightness = 1.0 + 0.68 * v * (photo == 0)
        contrast = 1.0 + 0.78 * v * (photo == 1)
        saturation = 1.0 + 0.95 * v * (photo == 2)
        x = (x - gray) * saturation + gray
        x = ((x - center) * contrast + center) * brightness

        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.08)
        x = torch.where(photo == 3, x + strength * (auto - x), x)

        threshold = 0.86 - 0.42 * r[7].unsqueeze(-1) * strength
        x = torch.where((photo == 4) & (x > threshold), 1.0 - x, x)
        levels = torch.where(r[8].unsqueeze(-1) < 0.5, 15.0, 31.0)
        x = torch.where(
            photo == 5, (x * levels).round() / levels, x
        )
        x = torch.where(
            (photo == 6) & (r[9].unsqueeze(-1) < 0.26 * strength),
            1.0 - x, x,
        )
        x = torch.where(
            (photo == 7) & (r[10].unsqueeze(-1) < 0.50 * strength),
            gray, x,
        )

        blurred = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, 1, 1,
            count_include_pad=False,
        ).permute(0, 2, 3, 1)
        sharp = (0.15 + 0.95 * r[11]).unsqueeze(-1) * strength
        x = torch.where(photo == 8, x + sharp * (x - blurred), x)

        extra = (r[12] < 0.42 * strength).unsqueeze(-1)
        extra_mag = ((r[13] - 0.5) * 0.60 * strength).unsqueeze(-1)
        extra_op = r[14].unsqueeze(-1)
        x = torch.where(
            extra & (extra_op < 0.5),
            x * (1.0 + extra_mag), x,
        )
        x = torch.where(
            extra & (extra_op >= 0.5),
            (x - 0.5) * (1.0 + extra_mag) + 0.5, x,
        )
        x = (x.clamp_(0.0, 1.0) - self.mean) * self.inv_std

        choice = r[15]
        cut = choice < control[2]
        mix = (choice >= control[2]) & (
            choice < control[2] + control[3]
        )
        mixed = cut | mix

        erase_size = (10.0 + 8.0 * r[16]).floor()
        ex = (r[17] * 32).floor()
        ey = (r[18] * 32).floor()
        erase_prob = control[1] * torch.where(mixed, 0.32, 1.0)
        erase = (
            ((self.x - ex).abs() < erase_size * 0.5)
            & ((self.y - ey).abs() < erase_size * 0.5)
            & (r[19] < erase_prob)
        )
        x = x.masked_fill(erase.unsqueeze(-1), 0.0)

        side = 32.0 * r[20].sqrt()
        cx = (r[21] * 32).floor()
        cy = (r[22] * 32).floor()
        box = (
            ((self.x - cx).abs() < side * 0.5)
            & ((self.y - cy).abs() < side * 0.5)
        )
        mix_fraction = 0.5 * r[23].pow(2.4)
        mask = (box & cut).float() + mix.float() * mix_fraction
        fraction = mask.mean((1, 2)).unsqueeze(1)
        x = torch.lerp(x, x.flip(0), mask.unsqueeze(-1))
        target = torch.lerp(target, target.flip(0), fraction)

        smoothing = control[4]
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

    def _spec(self, variant):
        if variant == 0:
            return dict(
                widths=(96, 224, 512),
                depths=(3, 4, 5),
                drop=0.085,
                se=True,
                avg_down=True,
            )
        if variant == 1:
            return dict(
                widths=(128, 256, 512),
                depths=(4, 4, 4),
                drop=0.070,
                se=False,
                avg_down=False,
            )
        return dict(
            widths=(112, 224, 448),
            depths=(4, 4, 5),
            drop=0.10,
            se=True,
            avg_down=False,
        )

    def _make_model(self, variant):
        return _WideResNet(
            len(self.classes), **self._spec(variant)
        ).to(device=self.device, memory_format=torch.channels_last)

    def _controls(self, progress, variant):
        taper = min(1.0, max(0.0, (0.965 - progress) / 0.155))
        taper = taper * taper * (3.0 - 2.0 * taper)
        fade = min(1.0, max(0.0, (1.0 - progress) / 0.12))
        if variant == 0:
            strength = 0.98
            cut = 0.47
            mix = 0.13
            erase = 0.54
        elif variant == 1:
            strength = 1.02
            cut = 0.39
            mix = 0.20
            erase = 0.55
        else:
            strength = 0.94
            cut = 0.51
            mix = 0.10
            erase = 0.49

        return torch.tensor(
            [
                strength * (0.47 + 0.53 * fade),
                erase * (0.58 + 0.42 * fade),
                cut * taper,
                mix * taper,
                0.035 + 0.015 * taper,
            ],
            dtype=torch.float32,
            device=self.device,
        )

    @torch.no_grad()
    def _calibrate(self, model, images, augment, deadline):
        model.train()
        for module in model.modules():
            if isinstance(module, _Residual):
                module.drop = 0.0
            elif isinstance(module, nn.BatchNorm2d):
                module.reset_running_stats()
                module.momentum = None

        count = min(len(images), self.batch * 64)
        order = torch.randperm(
            len(images), device=self.device
        )[:count]

        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.cuda,
        ):
            for k, idx in enumerate(order.split(self.batch)):
                if idx.numel() > 1:
                    x = augment.weak(images.index_select(0, idx))
                    model(x)
                if k >= 15 and k % 8 == 7:
                    if self.cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        break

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
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=0.01, momentum=0.9,
            nesterov=True, fused=self.cuda,
        )

        n = len(images)
        batch = self.batch
        steps = (n + batch - 1) // batch
        augment = _Augment(self.device, self.mean, self.std)
        static_idx = torch.empty(
            batch, dtype=torch.long, device=self.device
        )
        static_ctrl = torch.empty(5, device=self.device)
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
                loss = -(F.log_softmax(logits.float(), 1) * y).sum(1).mean()
            loss.backward()

        epoch = 0
        total_steps = 0
        times = []
        target_epochs = 340
        planned_models = 1
        local_deadline = deadline
        warmup = 6
        base_lr = (0.17 if variant != 1 else 0.16) * batch / 256.0
        ema_interval = 4
        ema_started = False
        last_progress = 0.0
        last_phase = 0.0
        last_update = 0

        while epoch < target_epochs:
            now = time.monotonic()
            if times:
                expected = float(np.median(times[-7:]))
                if now + 1.08 * expected + 6.0 >= local_deadline:
                    break
            elif now >= local_deadline - 6.0:
                break

            if epoch >= 4 and times:
                recent = float(np.median(times[-7:]))
                if epoch == 4:
                    available = max(0.0, deadline - now - 12.0)
                    capacity = epoch + available / max(1.035 * recent, 1e-3)

                    if variant == 0:
                        if capacity >= 790:
                            planned_models = 3
                        elif capacity >= 425:
                            planned_models = 2
                        else:
                            planned_models = 1

                        if planned_models == 2:
                            local_deadline = now + available * 0.485
                        elif planned_models == 3:
                            local_deadline = now + available * 0.325

                    remaining = max(0.0, local_deadline - now - 8.0)
                    target_epochs = min(
                        410,
                        max(
                            epoch + 1,
                            epoch + int(remaining / max(1.035 * recent, 1e-3)),
                        ),
                    )

                elif epoch % 5 == 0:
                    remaining = max(0.0, local_deadline - now - 7.0)
                    possible = epoch + int(
                        remaining / max(1.025 * recent, 1e-3)
                    )
                    if possible < target_epochs:
                        target_epochs = max(epoch + 1, possible)
                    elif epoch < target_epochs * 0.65:
                        target_epochs = min(
                            410, target_epochs + 3, possible
                        )

            epoch_start = time.monotonic()
            progress = max(
                last_progress,
                min(1.0, epoch / max(1, target_epochs - 1)),
            )
            last_progress = progress
            static_ctrl.copy_(self._controls(progress, variant))

            order = torch.randperm(n, device=self.device)
            needed = steps * batch - n
            if needed:
                order = torch.cat(
                    (
                        order,
                        torch.randint(n, (needed,), device=self.device),
                    )
                )
            order = order.view(steps, batch)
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
                            / max(1.0, target_epochs - warmup),
                        ),
                    )
                    last_phase = phase
                    lr = base_lr * (
                        0.002
                        + 0.998 * 0.5 * (1.0 + math.cos(math.pi * phase))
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
                                (3.8 if progress < 0.88 else 2.5) * steps,
                                max(ema_interval, total_steps * 0.15),
                            )
                            alpha = 1.0 - math.exp(-ema_interval / window)
                            torch._foreach_lerp_(ema_params, params, alpha)
                        last_update = total_steps

                if j % 48 == 47:
                    if time.monotonic() >= local_deadline - 8.0:
                        if self.cuda:
                            torch.cuda.synchronize()
                        interrupted = True
                        break

            if self.cuda:
                torch.cuda.synchronize()
            elapsed = time.monotonic() - epoch_start

            if epoch > 0 or not self.cuda:
                times.append(elapsed)
            epoch += 1

            if interrupted or time.monotonic() >= local_deadline - 6.0:
                break

        if not ema_started:
            ema.load_state_dict(model.state_dict())
        elif last_update < total_steps:
            with torch.no_grad():
                alpha = 1.0 - math.exp(
                    -(total_steps - last_update) / max(1.0, 2.5 * steps)
                )
                torch._foreach_lerp_(ema_params, params, alpha)

        del graph, optimizer, model, params, decay, no_decay, ema_params
        self._calibrate(ema, images, augment, local_deadline + 6.0)

        if self.cuda:
            ema.half()
            torch.cuda.synchronize()
        return ema, planned_models, epoch

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4110.0

        torch.set_num_threads(1)
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")
        self.batch = 256 if self.cuda else 64

        self.models = []
        self.model_weights = []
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

        ids = torch.as_tensor(
            labels.reshape(-1), dtype=torch.long, device=self.device
        )
        targets = F.one_hot(ids, len(self.classes)).float()

        if self.cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                first, count, epochs = self._train_one(
                    images, targets, seed, 0, deadline
                )
                self.models.append(first)
                self.model_weights.append(1.0)

                for variant in range(1, count):
                    now = time.monotonic()
                    if deadline - now < 150.0:
                        break
                    portion = (deadline - now) / (count - variant)
                    net, _, trained = self._train_one(
                        images, targets, seed + variant * 104729,
                        variant, now + portion,
                    )
                    if trained >= max(25, int(0.42 * epochs)):
                        self.models.append(net)
                        self.model_weights.append(
                            min(1.0, (trained / max(1, epochs)) ** 0.45)
                        )

            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        else:
            net, _, _ = self._train_one(
                images, targets, seed, 0, deadline
            )
            self.models.append(net)
            self.model_weights.append(1.0)

        del images, targets, ids

        total_weight = sum(self.model_weights)
        self.model_weights = [w / total_weight for w in self.model_weights]
        self._prepare_inference()
        return self

    def _views(self, x):
        x = (x.float() * (1.0 / 255.0) - self.mean) / self.std
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")

        views = torch.cat(
            (
                x,
                padded[:, :, 1:33, 2:34],
                padded[:, :, 3:35, 2:34],
                padded[:, :, 2:34, 1:33],
                padded[:, :, 2:34, 3:35],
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

        for model, weight in zip(self.models, self.model_weights):
            logits = model(views).float()
            logits = (logits[:13] + logits[13:]) * 0.5

            combined = (
                0.48 * logits[0]
                + 0.20 * logits[1:5].mean(0)
                + 0.20 * logits[5:9].mean(0)
                + 0.12 * logits[9:13].mean(0)
            )

            probabilities = F.softmax(logits / 1.15, dim=1)
            pooled = (
                0.48 * probabilities[0]
                + 0.20 * probabilities[1:5].mean(0)
                + 0.20 * probabilities[5:9].mean(0)
                + 0.12 * probabilities[9:13].mean(0)
            )
            combined = (
                0.82 * combined
                + 0.18 * 1.15 * pooled.clamp_min(1e-12).log()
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
            for _ in range(4):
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

        x = np.ascontiguousarray(x)

        if self.cuda:
            if n == 1:
                self._graph_input.copy_(torch.from_numpy(x))
                self._graph.replay()
                return self.classes[self._graph_output.cpu().numpy()]

            inputs = torch.as_tensor(x, device=self.device)
            indices = torch.empty(n, device=self.device, dtype=torch.long)

            for i in range(n):
                self._graph_input.copy_(inputs[i:i + 1])
                self._graph.replay()
                indices[i:i + 1].copy_(self._graph_output)

            return self.classes[indices.cpu().numpy()]

        inputs = torch.from_numpy(x)
        indices = torch.cat(
            [self._infer_one(inputs[i:i + 1]) for i in range(n)]
        )
        return self.classes[indices.numpy()]
