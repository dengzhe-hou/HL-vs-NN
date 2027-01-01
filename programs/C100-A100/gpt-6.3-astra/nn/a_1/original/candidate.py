import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(32, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.fc2(F.silu(self.fc1(s)))
        return x * (2.0 * s.sigmoid())[:, :, None, None]


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride, drop, se, avg_down, activation):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.act = nn.SiLU() if activation == 0 else nn.GELU(approximate="tanh")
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
        z = self.act(self.bn1(x))
        skip = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(self.act(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand((z.shape[0], 1, 1, 1), device=z.device)
            z = z * (mask < keep).to(z.dtype) * (1.0 / keep)
        return skip + z


class _Network(nn.Module):
    def __init__(
        self, classes, widths, depths, stem, drop, se_start,
        avg_down=False, activation=0
    ):
        super().__init__()
        self.stem = nn.Conv2d(3, stem, 3, 1, 1, bias=False)
        blocks = []
        cin = stem
        total = sum(depths)
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                rate = drop * (len(blocks) + 1) / total
                blocks.append(
                    _Residual(
                        cin, cout, stride, rate, stage >= se_start,
                        avg_down, activation
                    )
                )
                cin = cout
        self.body = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
        self.act = nn.SiLU() if activation == 0 else nn.GELU(approximate="tanh")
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
        x = self.act(self.bn(x))
        return self.fc(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.inv_std = std.reciprocal()
        axis = torch.arange(32, dtype=torch.float32, device=device)
        self.x = axis.view(1, 1, 32)
        self.y = axis.view(1, 32, 1)
        self.gx = (self.x - 15.5) / 16.0
        self.gy = (self.y - 15.5) / 16.0
        self.gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 1, 1, 3)

    def weak(self, x):
        n = x.shape[0]
        r = torch.rand((4, n, 1, 1), device=self.device)
        radius = torch.where(r[3] < 0.35, 0.0, 3.0)
        dx = (r[0] * (2.0 * radius + 1.0)).floor() - radius
        dy = (r[1] * (2.0 * radius + 1.0)).floor() - radius
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        gx = self.gx * flip + dx / 16.0 + self.gy * 0.0
        gy = self.gy + dy / 16.0 + self.gx * 0.0
        grid = torch.stack((gx, gy), dim=-1)
        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid, mode="nearest",
            padding_mode="reflection", align_corners=False
        ).permute(0, 2, 3, 1)
        x = (x - self.mean) * self.inv_std
        return x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

    def __call__(self, x, targets, control):
        n = x.shape[0]
        r = torch.rand((28, n, 1, 1), device=self.device)
        strength = control[0]

        dx = (r[0] * 9.0).floor() - 4.0
        dy = (r[1] * 9.0).floor() - 4.0
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = (r[3] * 12.0).floor()
        mag = (r[4] * 2.0 - 1.0) * strength

        angle = mag * 0.43 * (op < 2)
        shear_x = mag * 0.28 * (op == 2)
        shear_y = mag * 0.28 * (op == 3)
        dx = dx + (mag * 6.0).round() * (op == 4)
        dy = dy + (mag * 6.0).round() * (op == 5)
        scale = 1.0 + mag * 0.18 * ((op == 6) | (op == 7))

        a = angle.cos() * scale
        b = angle.sin() * scale
        gx = (a * self.gx + (shear_x - b) * self.gy) * flip + dx / 16.0
        gy = (b + shear_y) * self.gx + a * self.gy + dy / 16.0
        grid = torch.stack((gx, gy), dim=-1)

        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid, mode="bilinear",
            padding_mode="reflection", align_corners=False
        ).permute(0, 2, 3, 1).contiguous()

        photo = (r[5] * 13.0).floor().unsqueeze(-1)
        v = ((r[6] * 2.0 - 1.0) * strength).unsqueeze(-1)
        gray = (x * self.gray_weights).sum(-1, keepdim=True)
        center = gray.mean((1, 2), keepdim=True)

        bright = 1.0 + 0.69 * v * (photo == 0)
        contrast = 1.0 + 0.79 * v * (photo == 1)
        saturation = 1.0 + 0.94 * v * (photo == 2)
        x = (x - gray) * saturation + gray
        x = ((x - center) * contrast + center) * bright

        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.08)
        x = torch.where(photo == 3, x + strength * (auto - x), x)

        threshold = 0.86 - 0.43 * r[7].unsqueeze(-1) * strength
        x = torch.where((photo == 4) & (x > threshold), 1.0 - x, x)

        levels = torch.where(r[8].unsqueeze(-1) < 0.5, 15.0, 31.0)
        x = torch.where(photo == 5, (x * levels).round() / levels, x)
        x = torch.where(
            (photo == 6) & (r[9].unsqueeze(-1) < 0.30 * strength),
            1.0 - x, x
        )
        x = torch.where(
            (photo == 7) & (r[10].unsqueeze(-1) < 0.56 * strength),
            gray, x
        )

        smooth = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False
        ).permute(0, 2, 3, 1)
        x = torch.where(
            photo == 8, x + (x - smooth) * (1.15 * v), x
        )

        channel_gain = (
            torch.stack((r[11], r[12], r[13]), dim=-1) - 0.5
        ) * (0.38 * strength)
        x = torch.where(photo == 9, x * (1.0 + channel_gain), x)

        extra = (r[14] < 0.40 * strength).unsqueeze(-1)
        extra_mag = ((r[15] - 0.5) * 0.56 * strength).unsqueeze(-1)
        extra_op = r[16].unsqueeze(-1)
        x = torch.where(
            extra & (extra_op < 0.5), x * (1.0 + extra_mag), x
        )
        x = torch.where(
            extra & (extra_op >= 0.5),
            (x - 0.5) * (1.0 + extra_mag) + 0.5, x
        )
        x = (x.clamp_(0.0, 1.0) - self.mean) * self.inv_std

        erase_size = (10.0 + 9.0 * r[17]).floor()
        ex = (r[18] * 32.0).floor()
        ey = (r[19] * 32.0).floor()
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
        aspect = 0.80 + 0.40 * r[21]
        width = (side * aspect).round().clamp_(1.0, 32.0)
        height = (side / aspect).round().clamp_(1.0, 32.0)
        cx = (r[22] * 32.0).floor()
        cy = (r[23] * 32.0).floor()
        left = cx - (width * 0.5).floor()
        top = cy - (height * 0.5).floor()
        box = (
            (self.x >= left) & (self.x < left + width)
            & (self.y >= top) & (self.y < top + height)
        )
        mask = box.float() * cut + (1.0 - ratio) * mix
        fraction = mask.mean((1, 2)).unsqueeze(1)
        x = torch.lerp(x, x.flip(0), mask.unsqueeze(-1))
        targets = torch.lerp(targets, targets.flip(0), fraction)

        return x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ), targets


class Classifier:
    def __init__(self):
        self.models = []
        self.model_weights = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _spec(self, variant):
        if variant == 0:
            return dict(
                widths=(128, 256, 512),
                depths=(4, 4, 4),
                stem=64, drop=0.08, se_start=1,
                avg_down=False, activation=0
            )
        if variant == 1:
            return dict(
                widths=(64, 128, 256, 512),
                depths=(3, 4, 5, 3),
                stem=64, drop=0.10, se_start=2,
                avg_down=True, activation=0
            )
        if variant == 2:
            return dict(
                widths=(96, 192, 384),
                depths=(5, 5, 5),
                stem=64, drop=0.09, se_start=1,
                avg_down=True, activation=0
            )
        if variant == 3:
            return dict(
                widths=(128, 256, 512),
                depths=(3, 4, 4),
                stem=64, drop=0.06, se_start=3,
                avg_down=False, activation=0
            )
        return dict(
            widths=(64, 128, 256, 512),
            depths=(3, 4, 6, 3),
            stem=64, drop=0.10, se_start=1,
            avg_down=False, activation=1
        )

    def _make_model(self, variant):
        return _Network(
            len(self.classes), **self._spec(variant)
        ).to(device=self.device, memory_format=torch.channels_last)

    def _controls(self, rng, steps, progress, variant):
        strength_base = (0.97, 1.02, 0.96, 1.03, 0.99)[variant]
        cut_base = (0.49, 0.40, 0.53, 0.35, 0.46)[variant]
        mix_base = (0.12, 0.20, 0.08, 0.23, 0.15)[variant]
        erase_base = (0.50, 0.48, 0.54, 0.46, 0.50)[variant]

        taper = min(1.0, max(0.0, (1.0 - progress) / 0.17))
        mixing = min(1.0, max(0.0, (0.965 - progress) / 0.135))
        strength = strength_base * (0.57 + 0.43 * taper)

        p = rng.random(steps)
        cut = p < cut_base * mixing
        mix = (p >= cut_base * mixing) & (
            p < (cut_base + mix_base) * mixing
        )
        lam = rng.beta(1.0, 1.0, steps)
        mix_lam = rng.beta(0.35, 0.35, steps)
        lam[mix] = np.maximum(mix_lam[mix], 1.0 - mix_lam[mix])

        controls = np.empty((steps, 5), dtype=np.float32)
        controls[:, 0] = strength
        controls[:, 1] = np.where(
            cut, 0.14, np.where(mix, 0.21, erase_base)
        ) * (0.57 + 0.43 * taper)
        controls[:, 2] = cut
        controls[:, 3] = mix
        controls[:, 4] = lam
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
            device_type=self.device.type, dtype=torch.bfloat16,
            enabled=self.cuda
        ):
            for idx in order.split(self.batch):
                if idx.numel() > 1:
                    model(augment.weak(images.index_select(0, idx)))
        model.eval()

    def _plan(self, capacity):
        if capacity >= 1010:
            return [0, 1, 2, 3, 4]
        if capacity >= 770:
            return [0, 1, 2, 3]
        if capacity >= 500:
            return [0, 1, 2]
        if capacity >= 315:
            return [0, 1]
        return [0]

    def _train_one(
        self, images, raw_targets, seed, variant, deadline,
        remaining_variants, first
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
            lr=0.01, momentum=0.9, nesterov=True, fused=self.cuda
        )

        smoothing = (0.045, 0.035, 0.055, 0.025, 0.045)[variant]
        targets = raw_targets * (1.0 - smoothing) + smoothing / len(self.classes)

        n = len(images)
        batch = self.batch
        steps = (n + batch - 1) // batch
        augment = _Augment(self.device, self.mean, self.std)
        static_idx = torch.empty(batch, dtype=torch.long, device=self.device)
        static_ctrl = torch.empty(5, dtype=torch.float32, device=self.device)
        graph = None

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x = images.index_select(0, static_idx)
            y = targets.index_select(0, static_idx)
            x, y = augment(x, y, static_ctrl)
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16,
                enabled=self.cuda
            ):
                logits = model(x)
                loss = -(F.log_softmax(logits.float(), dim=1) * y).sum(1).mean()
            loss.backward()

        epoch = 0
        total_steps = 0
        epoch_times = []
        target_epochs = 320
        warmup = 5
        base_lr = (0.17, 0.18, 0.17, 0.17, 0.16)[variant] * batch / 256.0
        ema_interval = 4
        ema_started = False
        last_ema_update = 0
        last_progress = 0.0
        cost = (1.0, 0.61, 0.79, 0.88, 0.69)
        plan = list(remaining_variants)
        local_deadline = deadline
        planned = False
        training_start = time.monotonic()

        while epoch < target_epochs:
            now = time.monotonic()
            if now >= local_deadline - 8.0:
                break

            if epoch_times:
                recent = float(np.median(epoch_times[-7:]))
                if now + recent * 1.12 + 7.0 >= local_deadline:
                    break

            if epoch >= 4 and epoch_times:
                recent = float(np.median(epoch_times[-6:]))
                if not planned:
                    if first:
                        capacity = epoch + max(
                            0.0, deadline - now - 28.0
                        ) / max(recent * 1.055, 1e-4)
                        plan = self._plan(capacity) if self.cuda else [0]

                    remaining_cost = sum(cost[v] for v in plan)
                    share = cost[variant] / remaining_cost
                    available = max(0.0, deadline - now - 8.0 * len(plan))
                    local_deadline = min(
                        deadline, now + available * share + 6.0
                    )
                    possible = epoch + int(
                        max(0.0, local_deadline - now - 8.0)
                        / max(recent * 1.035, 1e-4)
                    )
                    target_epochs = max(epoch + 1, min(380, possible))
                    planned = True
                elif epoch % 5 == 0:
                    remaining = max(0.0, local_deadline - now - 8.0)
                    possible = epoch + int(
                        remaining / max(recent * 1.025, 1e-4)
                    )
                    if possible < target_epochs:
                        target_epochs = max(epoch + 1, possible)
                    elif epoch < 0.62 * target_epochs:
                        target_epochs = min(
                            380, possible, target_epochs + 3
                        )

            progress = max(
                last_progress, epoch / max(1, target_epochs - 1)
            )
            last_progress = progress
            controls = self._controls(rng, steps, progress, variant)
            order = torch.randperm(n, device=self.device)
            needed = steps * batch - n
            if needed:
                extra = torch.randint(n, (needed,), device=self.device)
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
                    phase = min(
                        1.0,
                        (fractional_epoch - warmup)
                        / max(1.0, target_epochs - warmup)
                    )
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
                                (3.4 if progress < 0.90 else 2.5) * steps,
                                max(ema_interval, total_steps * 0.16)
                            )
                            alpha = 1.0 - math.exp(-ema_interval / window)
                            torch._foreach_lerp_(ema_params, params, alpha)
                        last_ema_update = total_steps

                if j % 64 == 63 and time.monotonic() >= local_deadline - 7.0:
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

            if interrupted or time.monotonic() >= local_deadline - 7.0:
                break

        if not ema_started:
            ema.load_state_dict(model.state_dict())
        elif last_ema_update < total_steps:
            with torch.no_grad():
                alpha = 1.0 - math.exp(
                    -(total_steps - last_ema_update) / max(1.0, 2.5 * steps)
                )
                torch._foreach_lerp_(ema_params, params, alpha)

        del graph, optimizer, model, params, decay, no_decay, ema_params
        del targets, static_idx, static_ctrl

        self._calibrate(ema, images, augment)
        if self.cuda:
            ema.half()
            torch.cuda.synchronize()

        duration = time.monotonic() - training_start
        average_epoch = (
            float(np.median(epoch_times[-8:]))
            if epoch_times else duration / max(epoch, 1)
        )
        return ema, plan, epoch, average_epoch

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
        self.inv_std = self.std.reciprocal()

        ids = torch.as_tensor(
            labels.reshape(-1), dtype=torch.long, device=self.device
        )
        targets = F.one_hot(ids, len(self.classes)).float()

        def train_models():
            first_model, plan, epochs, first_time = self._train_one(
                images, targets, seed, 0, deadline, [0], True
            )
            self.models.append(first_model)
            self.model_weights.append(1.0)

            costs = (1.0, 0.61, 0.79, 0.88, 0.69)
            weights = (1.0, 0.98, 0.98, 0.94, 0.96)

            for index in range(1, len(plan)):
                now = time.monotonic()
                variant = plan[index]
                available = deadline - now
                expected_epoch = max(0.01, first_time * costs[variant])
                if available < max(45.0, expected_epoch * 100.0 + 12.0):
                    break

                remaining = plan[index:]
                while len(remaining) > 1:
                    expected = sum(costs[v] for v in remaining) * first_time
                    if available >= expected * 142.0 + 12.0 * len(remaining):
                        break
                    remaining = remaining[:-1]

                net, _, trained_epochs, measured = self._train_one(
                    images, targets, seed + variant * 104729,
                    variant, deadline, remaining, False
                )
                if trained_epochs >= 60:
                    quality = min(1.0, trained_epochs / 175.0)
                    self.models.append(net)
                    self.model_weights.append(
                        weights[variant] * (0.55 + 0.45 * quality)
                    )
                else:
                    del net
                    break

                if len(remaining) == 1:
                    break

        if self.cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                train_models()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        else:
            train_models()

        del images, targets, ids
        self._prepare_inference()
        return self

    def _views(self, x):
        x = (x.float() * (1.0 / 255.0) - self.mean) * self.inv_std
        x = x.permute(0, 3, 1, 2)
        p = F.pad(x, (2, 2, 2, 2), mode="reflect")

        views = torch.cat(
            (
                x,
                p[:, :, 0:32, 2:34],
                p[:, :, 4:36, 2:34],
                p[:, :, 2:34, 0:32],
                p[:, :, 2:34, 4:36],
                p[:, :, 1:33, 1:33],
                p[:, :, 1:33, 3:35],
                p[:, :, 3:35, 1:33],
                p[:, :, 3:35, 3:35],
            ),
            dim=0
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
            logits = (logits[:9] + logits[9:]) * 0.5
            combined = (
                logits[0] * 0.50
                + logits[1:5].mean(0) * 0.26
                + logits[5:9].mean(0) * 0.24
            )
            combined = combined - combined.mean()
            scale = combined.square().mean().sqrt().clamp_min(0.2)
            combined = combined / scale
            weighted = combined * weight
            scores = weighted if scores is None else scores + weighted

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

            x = x.to(self.device, non_blocking=True)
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
