import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(32, ((channels // 8 + 15) // 16) * 16)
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
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.proj = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.se = _SE(cout) if se else nn.Identity()
        self.act = nn.GELU(approximate="tanh") if gelu else nn.SiLU()
        self.drop = drop

    def forward(self, x):
        z = self.act(self.bn1(x))
        skip = x if self.proj is None else self.proj(z)
        z = self.conv1(z)
        z = self.conv2(self.act(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop:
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
        blocks = []
        cin = 64
        total = sum(depths)
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                rate = drop * len(blocks) / max(1, total - 1)
                if j == 0:
                    rate = 0.0
                blocks.append(
                    _Residual(
                        cin, cout, stride, rate,
                        se and stage >= 1, gelu
                    )
                )
                cin = cout
        self.body = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
        self.act = nn.GELU(approximate="tanh") if gelu else nn.SiLU()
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

    def forward(self, x):
        x = self.body(self.stem(x))
        x = self.act(self.bn(x)).mean((2, 3))
        return self.fc(x)


class _Augment:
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
        if clean:
            x = torch.where(
                torch.rand((n, 1, 1, 1), device=self.device) < 0.5,
                x.flip(2), x
            )
        else:
            r = torch.rand((3, n, 1, 1), device=self.device)
            dx = (r[0] * 7).floor() - 3
            dy = (r[1] * 7).floor() - 3
            flip = torch.where(r[2] < 0.5, -1.0, 1.0)
            gx = self.gx * flip + dx / 16.0 + self.gy * 0.0
            gy = self.gy + dy / 16.0 + self.gx * 0.0
            grid = torch.stack((gx, gy), dim=-1)
            x = F.grid_sample(
                x.permute(0, 3, 1, 2), grid,
                mode="nearest", padding_mode="reflection",
                align_corners=False
            ).permute(0, 2, 3, 1)
        x = (x - self.mean) * self.inv_std
        return x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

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
        dx = dx + (mag * 6.0).round() * (op == 4)
        dy = dy + (mag * 6.0).round() * (op == 5)
        scale = 1.0 + mag * 0.17 * ((op == 6) | (op == 7))
        a = angle.cos() * scale
        b = angle.sin() * scale
        gx = (a * self.gx + (shear_x - b) * self.gy) * flip + dx / 16.0
        gy = (b + shear_y) * self.gx + a * self.gy + dy / 16.0
        grid = torch.stack((gx, gy), dim=-1)
        if self.variant % 3 == 1:
            mode = "nearest"
        else:
            mode = "bilinear"
        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid, mode=mode,
            padding_mode="reflection", align_corners=False
        ).permute(0, 2, 3, 1).contiguous()

        photo = (r[5] * 13).floor().unsqueeze(-1)
        v = ((r[6] * 2.0 - 1.0) * strength).unsqueeze(-1)
        gray = (x * self.gray).sum(-1, keepdim=True)
        center = gray.mean((1, 2), keepdim=True)

        saturation = 1.0 + 0.85 * v * (photo == 0)
        contrast = 1.0 + 0.72 * v * (photo == 1)
        brightness = 1.0 + 0.62 * v * (photo == 2)
        x = gray + saturation * (x - gray)
        x = (center + contrast * (x - center)) * brightness

        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.08)
        x = torch.where(photo == 3, x + strength * (auto - x), x)

        threshold = 0.90 - 0.46 * r[7].unsqueeze(-1) * strength
        x = torch.where((photo == 4) & (x > threshold), 1.0 - x, x)
        levels = torch.where(r[8].unsqueeze(-1) < 0.5, 15.0, 31.0)
        poster = (x * levels).round() / levels
        x = torch.where(photo == 5, poster, x)
        x = torch.where(
            (photo == 6) & (r[9].unsqueeze(-1) < 0.30 * strength),
            1.0 - x, x
        )
        x = torch.where(
            (photo == 7) & (r[10].unsqueeze(-1) < 0.55 * strength),
            gray, x
        )

        sharp = (photo == 8) & (r[11].unsqueeze(-1) < 0.8 * strength)
        blurred = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False
        ).permute(0, 2, 3, 1)
        x = torch.where(sharp, x + v * 0.90 * (x - blurred), x)

        color = torch.stack((r[12], r[13], r[14]), dim=-1)
        color = (color - 0.5) * 0.24 * strength
        x = torch.where(photo == 9, x + color, x)

        extra = (r[15] < 0.42 * strength).unsqueeze(-1)
        extra_mag = ((r[16] - 0.5) * 0.54 * strength).unsqueeze(-1)
        extra_op = r[17].unsqueeze(-1)
        x = torch.where(
            extra & (extra_op < 0.5),
            x * (1.0 + extra_mag), x
        )
        x = torch.where(
            extra & (extra_op >= 0.5),
            (x - 0.5) * (1.0 + extra_mag) + 0.5, x
        )
        x = (x.clamp_(0.0, 1.0) - self.mean) * self.inv_std

        cut = control[2]
        mix = control[3]
        ratio = control[4]
        side = 32.0 * torch.sqrt((1.0 - ratio).clamp_min(0.0))
        cx = (r[18] * 32).floor()
        cy = (r[19] * 32).floor()
        aspect = torch.exp((r[20] - 0.5) * 0.55)
        box = (
            ((self.x - cx).abs() < side * aspect * 0.5)
            & ((self.y - cy).abs() < side / aspect * 0.5)
        )
        mask = box.float() * cut + (1.0 - ratio) * mix
        fraction = mask.mean((1, 2)).unsqueeze(1)
        x = torch.lerp(x, x.flip(0), mask.unsqueeze(-1))
        target = torch.lerp(target, target.flip(0), fraction)

        erase_size = (9.0 + 9.0 * r[21]).floor()
        ex = (r[22] * 32).floor()
        ey = (r[23] * 32).floor()
        erase_aspect = torch.exp((r[24] - 0.5) * 0.60)
        erase = (
            ((self.x - ex).abs() < erase_size * erase_aspect * 0.5)
            & ((self.y - ey).abs() < erase_size / erase_aspect * 0.5)
            & (r[25] < control[1])
        )
        x = x.masked_fill(erase.unsqueeze(-1), 0.0)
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
        specs = (
            dict(
                widths=(96, 224, 448), depths=(4, 5, 4),
                drop=0.085, se=True, gelu=False
            ),
            dict(
                widths=(128, 256, 512), depths=(3, 4, 4),
                drop=0.075, se=False, gelu=True
            ),
            dict(
                widths=(96, 192, 448), depths=(4, 6, 4),
                drop=0.105, se=True, gelu=True
            ),
            dict(
                widths=(128, 256, 512), depths=(4, 4, 3),
                drop=0.080, se=True, gelu=False
            ),
        )
        return specs[variant % len(specs)]

    def _make_model(self, spec):
        return _Network(
            len(self.classes), **spec
        ).to(device=self.device, memory_format=torch.channels_last)

    def _controls(self, rng, steps, progress, variant):
        t = min(1.0, max(0.0, (1.0 - progress) / 0.20))
        taper = t * t * (3.0 - 2.0 * t)
        kind = variant % 4
        strength = (1.0, 0.96, 0.94, 1.02)[kind]
        strength *= 0.43 + 0.57 * taper
        cut_prob = (0.48, 0.40, 0.53, 0.44)[kind] * taper
        mix_prob = (0.14, 0.22, 0.11, 0.17)[kind] * taper
        p = rng.random(steps)
        cut = p < cut_prob
        mix = (p >= cut_prob) & (p < cut_prob + mix_prob)
        lam = rng.random(steps)
        alpha = (0.35, 0.45, 0.30, 0.40)[kind]
        mix_lam = rng.beta(alpha, alpha, steps)
        lam[mix] = np.maximum(mix_lam[mix], 1.0 - mix_lam[mix])

        controls = np.empty((steps, 5), dtype=np.float32)
        controls[:, 0] = strength
        controls[:, 1] = np.where(cut | mix, 0.13, 0.57) * (
            0.40 + 0.60 * taper
        )
        controls[:, 2] = cut
        controls[:, 3] = mix
        controls[:, 4] = lam
        return torch.as_tensor(controls, device=self.device)

    @torch.no_grad()
    def _calibrate(self, model, images, augment, deadline):
        model.train()
        bns = []
        for module in model.modules():
            if isinstance(module, _Residual):
                module.drop = 0.0
            elif isinstance(module, nn.BatchNorm2d):
                module.reset_running_stats()
                bns.append(module)

        count = min(len(images), self.batch * 64)
        order = torch.randperm(len(images), device=self.device)[:count]
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.cuda
        ):
            for j, idx in enumerate(order.split(self.batch)):
                if idx.numel() < 2:
                    continue
                momentum = 1.0 / (j + 1.0)
                for bn in bns:
                    bn.momentum = momentum
                x = images.index_select(0, idx)
                model(augment.weak(x, clean=(j % 3 != 0)))
                if j % 16 == 15:
                    if self.cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() > deadline - 3.0:
                        break
        model.eval()

    def _train_one(self, images, raw_targets, seed, variant, deadline):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        spec = self._spec(variant)
        model = self._make_model(spec).train()
        ema = self._make_model(spec).eval()
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)

        params = list(model.parameters())
        ema_params = list(ema.parameters())
        decay = [p for p in params if p.ndim >= 2]
        no_decay = [p for p in params if p.ndim < 2]
        weight_decay = (5e-4, 5e-4, 4.5e-4, 5e-4)[variant % 4]
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=0.01, momentum=0.9, nesterov=True, fused=self.cuda
        )

        smoothing = (0.035, 0.025, 0.045, 0.035)[variant % 4]
        targets = raw_targets * (1.0 - smoothing)
        targets.add_(smoothing / len(self.classes))

        n = len(images)
        batch = self.batch
        steps = (n + batch - 1) // batch
        augment = _Augment(self.device, self.mean, self.std, variant)
        static_idx = torch.empty(batch, dtype=torch.long, device=self.device)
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
                cache_enabled=False
            ):
                logits = model(x)
                loss = -(F.log_softmax(logits.float(), 1) * y).sum(1).mean()
            loss.backward()

        epoch = 0
        total_steps = 0
        epoch_times = []
        target_epochs = 360
        warmup = 6
        base_lr = (0.17, 0.16, 0.16, 0.17)[variant % 4]
        base_lr *= batch / 256.0
        ema_interval = 4
        ema_started = False
        planned_models = 1
        local_deadline = deadline
        last_progress = 0.0
        last_ema_update = 0
        previous_phase = 0.0

        while epoch < target_epochs:
            now = time.monotonic()
            if epoch_times:
                recent = float(np.median(epoch_times[-7:]))
                if now + recent * 1.10 + 6.0 >= local_deadline:
                    break
            elif now >= local_deadline - 6.0:
                break

            if epoch == 4 and epoch_times:
                recent = float(np.median(epoch_times[-3:]))
                available = max(0.0, deadline - now - 15.0)
                capacity = available / max(1.045 * recent, 1e-3)
                if variant == 0 and self.cuda:
                    if capacity >= 1120:
                        planned_models = 4
                    elif capacity >= 735:
                        planned_models = 3
                    elif capacity >= 432:
                        planned_models = 2
                    else:
                        planned_models = 1
                    local_deadline = now + (
                        deadline - now
                    ) / planned_models
                available = max(0.0, local_deadline - now - 9.0)
                target_epochs = min(
                    420,
                    max(epoch + 1, epoch + int(
                        available / max(1.035 * recent, 1e-3)
                    ))
                )
            elif epoch > 4 and epoch % 5 == 0:
                recent = float(np.median(epoch_times[-7:]))
                available = max(0.0, local_deadline - now - 8.0)
                possible = epoch + int(
                    available / max(1.025 * recent, 1e-3)
                )
                if possible < target_epochs:
                    target_epochs = max(epoch + 1, possible)
                elif epoch < 0.65 * target_epochs:
                    target_epochs = min(420, target_epochs + 3, possible)

            epoch_start = time.monotonic()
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
                    phase = max(phase, previous_phase)
                    previous_phase = phase
                    lr = base_lr * (
                        0.002 + 0.998 * 0.5 *
                        (1.0 + math.cos(math.pi * phase))
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                static_idx.copy_(order[j])
                static_ctrl.copy_(controls[j])
                if self.cuda and total_steps >= 7:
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
                                4.5 * steps,
                                max(ema_interval, total_steps * 0.12)
                            )
                            alpha = 1.0 - math.exp(-ema_interval / window)
                            torch._foreach_lerp_(ema_params, params, alpha)
                        last_ema_update = total_steps

                if j % 48 == 47:
                    near_limit = time.monotonic() >= local_deadline - 20.0
                    if near_limit and self.cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= local_deadline - 6.0:
                        interrupted = True
                        break

            if self.cuda:
                torch.cuda.synchronize()
            elapsed = time.monotonic() - epoch_start
            if epoch > 0 or not self.cuda:
                epoch_times.append(elapsed)
            epoch += 1
            if interrupted or time.monotonic() >= local_deadline - 6.0:
                break

        if not ema_started:
            ema.load_state_dict(model.state_dict())
        elif last_ema_update < total_steps:
            with torch.no_grad():
                alpha = 1.0 - math.exp(
                    -(total_steps - last_ema_update) / max(1.0, 4.5 * steps)
                )
                torch._foreach_lerp_(ema_params, params, alpha)

        del graph, optimizer, model, params, decay, no_decay, ema_params
        del targets, static_idx, static_ctrl
        self._calibrate(ema, images, augment, local_deadline)
        if self.cuda:
            ema.half()
            torch.cuda.synchronize()
        return ema, planned_models, epoch

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4140.0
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
        self.inv_std = self.std.reciprocal()
        ids = torch.as_tensor(
            labels.reshape(-1), dtype=torch.long, device=self.device
        )
        targets = F.one_hot(ids, len(self.classes)).float()

        if self.cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                first, count, first_epochs = self._train_one(
                    images, targets, seed, 0, deadline
                )
                self.models.append(first)
                for variant in range(1, count):
                    now = time.monotonic()
                    remaining = deadline - now
                    if remaining < 90.0:
                        break
                    portion = remaining / (count - variant)
                    net, _, epochs = self._train_one(
                        images, targets, seed + 104729 * variant,
                        variant, now + portion
                    )
                    if epochs >= min(100, max(1, first_epochs // 2)):
                        self.models.append(net)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        else:
            net, _, _ = self._train_one(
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
            dim=0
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
                0.52 * logits[0]
                + 0.28 * logits[1:5].mean(0)
                + 0.20 * logits[5:9].mean(0)
            )
            combined = combined - combined.mean()
            combined = combined * torch.rsqrt(
                combined.square().mean() + 1e-5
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
        x = np.ascontiguousarray(x)
        if self.cuda:
            if n == 1:
                self._graph_input.copy_(torch.from_numpy(x))
                self._graph.replay()
                return self.classes[self._graph_output.cpu().numpy()]
            data = torch.as_tensor(x, device=self.device)
            indices = torch.empty(n, dtype=torch.long, device=self.device)
            for i in range(n):
                self._graph_input.copy_(data[i:i + 1])
                self._graph.replay()
                indices[i:i + 1].copy_(self._graph_output)
            return self.classes[indices.cpu().numpy()]
        data = torch.from_numpy(x)
        indices = torch.cat(
            [self._infer_one(data[i:i + 1]) for i in range(n)]
        )
        return self.classes[indices.numpy()]
