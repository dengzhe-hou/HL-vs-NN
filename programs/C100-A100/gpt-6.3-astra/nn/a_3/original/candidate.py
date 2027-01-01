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
        h = x.mean((2, 3))
        h = self.fc2(F.silu(self.fc1(h)))
        return x * (2.0 * h.sigmoid())[:, :, None, None]


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride, drop, se, avg_skip):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.drop = drop
        self.se = _SE(cout) if se else nn.Identity()
        if stride == 2 and avg_skip:
            self.skip = nn.Sequential(
                nn.AvgPool2d(2, 2),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        elif stride != 1 or cin != cout:
            self.skip = nn.Conv2d(cin, cout, 1, stride, bias=False)
        else:
            self.skip = None

    def forward(self, x):
        h = F.silu(self.norm1(x))
        residual = x if self.skip is None else self.skip(h)
        h = self.conv1(h)
        h = self.conv2(F.silu(self.norm2(h)))
        h = self.se(h)
        if self.training and self.drop:
            mask = torch.rand(
                (h.shape[0], 1, 1, 1), device=h.device
            ) >= self.drop
            h = h * mask.to(h.dtype) * (1.0 / (1.0 - self.drop))
        return residual + h


class _Network(nn.Module):
    def __init__(self, classes, widths, depths, drop, se, avg_skip, stem):
        super().__init__()
        self.stem = nn.Conv2d(3, stem, 3, 1, 1, bias=False)
        blocks = []
        cin = stem
        count = sum(depths)
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                rate = drop * (len(blocks) + 1) / count
                blocks.append(
                    _Residual(
                        cin, cout, stride, rate,
                        se and stage > 0, avg_skip
                    )
                )
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.BatchNorm2d(cin)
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
        x = F.silu(self.norm(x)).mean((2, 3))
        return self.head(x)


class _Augmentation:
    def __init__(self, device, mean, std, variant):
        self.device = device
        self.mean = mean
        self.invstd = std.reciprocal()
        self.variant = variant
        axis = torch.arange(32, dtype=torch.float32, device=device)
        self.x = axis.view(1, 1, 32)
        self.y = axis.view(1, 32, 1)
        self.gx = (self.x - 15.5) / 16.0
        self.gy = (self.y - 15.5) / 16.0
        self.gray = torch.tensor(
            (0.299, 0.587, 0.114), device=device
        ).view(1, 1, 1, 3)

    def weak(self, images):
        n = images.shape[0]
        r = torch.rand((4, n, 1, 1), device=self.device)
        shift = (r[3] < 0.45).float()
        dx = ((r[0] * 5).floor() - 2) * shift
        dy = ((r[1] * 5).floor() - 2) * shift
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        gx = self.gx * flip + dx / 16.0 + self.gy * 0.0
        gy = self.gy + dy / 16.0 + self.gx * 0.0
        grid = torch.stack((gx, gy), -1)
        x = F.grid_sample(
            images.permute(0, 3, 1, 2), grid,
            mode="nearest", padding_mode="reflection",
            align_corners=False
        ).permute(0, 2, 3, 1)
        x = (x - self.mean) * self.invstd
        return x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

    def __call__(self, images, target, control):
        n = images.shape[0]
        r = torch.rand((30, n, 1, 1), device=self.device)
        strength = control[0]

        dx = (r[0] * 9).floor() - 4
        dy = (r[1] * 9).floor() - 4
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = (r[3] * 11).floor()
        mag = (2.0 * r[4] - 1.0) * strength

        angle = mag * 0.42 * (op < 2)
        sx = mag * 0.27 * (op == 2)
        sy = mag * 0.27 * (op == 3)
        dx = dx + mag * 6.0 * (op == 4)
        dy = dy + mag * 6.0 * (op == 5)
        scale = 1.0 + mag * 0.18 * (op == 6)

        a = angle.cos() * scale
        b = angle.sin() * scale
        gx = (a * self.gx + (sx - b) * self.gy) * flip + dx / 16.0
        gy = (sy + b) * self.gx + a * self.gy + dy / 16.0
        grid = torch.stack((gx, gy), dim=-1)
        x = F.grid_sample(
            images.permute(0, 3, 1, 2), grid,
            mode="bilinear", padding_mode="reflection",
            align_corners=False
        ).permute(0, 2, 3, 1)

        photo = (r[5] * 13).floor().unsqueeze(-1)
        v = ((r[6] * 2.0 - 1.0) * strength).unsqueeze(-1)
        gray = (x * self.gray).sum(-1, keepdim=True)
        center = gray.mean((1, 2), keepdim=True)

        saturation = 1.0 + 0.90 * v * (photo == 2)
        brightness = 1.0 + 0.65 * v * (photo == 0)
        contrast = 1.0 + 0.80 * v * (photo == 1)
        x = (x - gray) * saturation + gray
        x = ((x - center) * contrast + center) * brightness

        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.07)
        x = torch.where(photo == 3, x + strength * (auto - x), x)

        threshold = 0.88 - 0.46 * r[7].unsqueeze(-1) * strength
        x = torch.where((photo == 4) & (x > threshold), 1.0 - x, x)
        levels = torch.where(r[8].unsqueeze(-1) < 0.5, 15.0, 31.0)
        x = torch.where(photo == 5, (x * levels).round() / levels, x)
        x = torch.where(
            (photo == 6) & (r[9].unsqueeze(-1) < 0.24 * strength),
            1.0 - x, x
        )
        x = torch.where(
            (photo == 7) & (r[10].unsqueeze(-1) < 0.55 * strength),
            gray, x
        )

        if self.variant % 2 == 1:
            blurred = F.avg_pool2d(
                x.permute(0, 3, 1, 2), 3, 1, 1,
                count_include_pad=False
            ).permute(0, 2, 3, 1)
            x = torch.where(
                photo == 8,
                x + (x - blurred) * (1.25 * v),
                x
            )

        extra = (r[11] < 0.36 * strength).unsqueeze(-1)
        jitter = ((r[12] - 0.5) * 0.55 * strength).unsqueeze(-1)
        pivot = torch.where(r[13] < 0.5, 0.0, 0.5).unsqueeze(-1)
        x = torch.where(extra, (x - pivot) * (1.0 + jitter) + pivot, x)
        x = (x.clamp_(0.0, 1.0) - self.mean) * self.invstd

        size = (10.0 + 8.0 * r[14]).floor()
        ex = (32.0 * r[15]).floor()
        ey = (32.0 * r[16]).floor()
        erase = (
            ((self.x - ex).abs() < 0.5 * size)
            & ((self.y - ey).abs() < 0.5 * size)
            & (r[17] < control[1])
        )
        x = x.masked_fill(erase.unsqueeze(-1), 0.0)

        cut = control[2]
        mix = control[3]
        lam = control[4]
        if self.variant % 2 == 0:
            area = 1.0 - lam
        else:
            area = 0.65 * (1.0 - lam) + 0.35 * r[20]

        side = 32.0 * torch.sqrt(area)
        cx = (32.0 * r[18]).floor()
        cy = (32.0 * r[19]).floor()
        box = (
            ((self.x - cx).abs() < side * 0.5)
            & ((self.y - cy).abs() < side * 0.5)
        )
        mask = box.float() * cut + (1.0 - lam) * mix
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
                widths=(128, 256, 512),
                depths=(4, 4, 4),
                drop=0.075,
                se=True,
                avg_skip=False,
                stem=64,
            )
        if variant == 1:
            return dict(
                widths=(96, 192, 384, 640),
                depths=(2, 3, 4, 2),
                drop=0.085,
                se=True,
                avg_skip=True,
                stem=64,
            )
        if variant == 2:
            return dict(
                widths=(112, 224, 448),
                depths=(4, 5, 4),
                drop=0.065,
                se=False,
                avg_skip=True,
                stem=64,
            )
        return dict(
            widths=(96, 192, 384, 640),
            depths=(3, 3, 4, 2),
            drop=0.10,
            se=True,
            avg_skip=False,
            stem=64,
        )

    def _model(self, variant):
        return _Network(
            len(self.classes), **self._spec(variant)
        ).to(device=self.device, memory_format=torch.channels_last)

    def _controls(self, rng, steps, progress, variant):
        taper = min(1.0, max(0.0, (1.0 - progress) / 0.16))
        taper = 0.5 - 0.5 * math.cos(math.pi * taper)
        ramp = min(1.0, 0.65 + 5.0 * progress)

        if variant == 0:
            strength, cut_prob, mix_prob = 0.96, 0.49, 0.12
        elif variant == 1:
            strength, cut_prob, mix_prob = 1.00, 0.40, 0.19
        elif variant == 2:
            strength, cut_prob, mix_prob = 0.92, 0.53, 0.10
        else:
            strength, cut_prob, mix_prob = 1.03, 0.44, 0.17

        cut_prob *= taper * ramp
        mix_prob *= taper * ramp
        p = rng.random(steps)
        cut = p < cut_prob
        mix = (p >= cut_prob) & (p < cut_prob + mix_prob)

        lam = rng.random(steps)
        mix_lam = rng.beta(0.35, 0.35, steps)
        lam[mix] = np.maximum(mix_lam[mix], 1.0 - mix_lam[mix])

        controls = np.empty((steps, 5), dtype=np.float32)
        controls[:, 0] = strength * (0.50 + 0.50 * taper) * ramp
        controls[:, 1] = np.where(cut | mix, 0.16, 0.50) * (
            0.60 + 0.40 * taper
        )
        controls[:, 2] = cut
        controls[:, 3] = mix
        controls[:, 4] = lam
        return torch.as_tensor(controls, device=self.device)

    @torch.no_grad()
    def _calibrate(self, model, images, aug):
        model.train()
        norms = []
        for m in model.modules():
            if isinstance(m, _Residual):
                m.drop = 0.0
            elif isinstance(m, nn.BatchNorm2d):
                m.reset_running_stats()
                norms.append(m)

        count = min(len(images), self.batch * 64)
        idx = torch.randperm(len(images), device=self.device)[:count]
        with torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16,
            enabled=self.cuda
        ):
            for k, i in enumerate(idx.split(self.batch)):
                if i.numel() < 2:
                    continue
                momentum = 1.0 / (k + 1)
                for m in norms:
                    m.momentum = momentum
                model(aug.weak(images.index_select(0, i)))
        model.eval()

    def _train_one(self, images, labels, seed, variant, deadline, count):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = self._model(variant).train()
        ema = self._model(variant).eval()
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)

        params = list(model.parameters())
        averages = list(ema.parameters())
        decay = [p for p in params if p.ndim >= 2]
        no_decay = [p for p in params if p.ndim < 2]
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=0.01, momentum=0.9, nesterov=True, fused=self.cuda
        )

        smoothing = (0.035, 0.045, 0.025, 0.04)[variant]
        targets = labels * (1.0 - smoothing) + smoothing / len(self.classes)
        batch = self.batch
        n = len(images)
        steps = (n + batch - 1) // batch
        aug = _Augmentation(self.device, self.mean, self.std, variant)
        static_idx = torch.empty(batch, device=self.device, dtype=torch.long)
        static_ctrl = torch.empty(5, device=self.device)
        graph = None

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x = images.index_select(0, static_idx)
            y = targets.index_select(0, static_idx)
            x, y = aug(x, y, static_ctrl)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16, enabled=self.cuda
            ):
                logits = model(x)
                loss = -(F.log_softmax(logits.float(), 1) * y).sum(1).mean()
            loss.backward()

        epoch = 0
        total_steps = 0
        epoch_times = []
        warmup = 5
        base_lr = (0.165 if variant % 2 == 0 else 0.155) * batch / 256.0
        target_epochs = 340
        local_deadline = deadline
        last_progress = 0.0
        ema_started = False
        ema_interval = 4
        last_ema = 0

        while epoch < target_epochs:
            now = time.monotonic()
            if epoch_times:
                recent = float(np.median(epoch_times[-7:]))
                if now + recent * 1.12 + 5.0 >= local_deadline:
                    break
            elif now >= local_deadline - 5.0:
                break

            if epoch == 4 and epoch_times:
                recent = float(np.median(epoch_times[-3:]))
                available = max(0.0, deadline - now - 12.0)
                if variant == 0 and self.cuda:
                    capacity = available / max(1e-3, recent * 1.045) + epoch
                    if capacity >= 790:
                        count = 4
                    elif capacity >= 535:
                        count = 3
                    elif capacity >= 325:
                        count = 2
                    else:
                        count = 1

                    relative_cost = (1.0, 0.76, 0.86, 0.82)
                    allocation = relative_cost[0] / sum(relative_cost[:count])
                    local_deadline = now + (deadline - now) * allocation
                available = max(0.0, local_deadline - now - 8.0)
                target_epochs = min(
                    400, max(epoch + 1, epoch + int(
                        available / max(1e-3, recent * 1.035)
                    ))
                )
            elif epoch >= 8 and epoch % 4 == 0:
                recent = float(np.median(epoch_times[-7:]))
                remaining = max(0.0, local_deadline - now - 8.0)
                possible = epoch + int(
                    remaining / max(1e-3, recent * 1.025)
                )
                target_epochs = min(target_epochs, max(epoch + 1, possible))

            epoch_start = time.monotonic()
            progress = max(
                last_progress, min(1.0, epoch / max(1, target_epochs - 1))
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
                fractional = epoch + j / steps
                if fractional < warmup:
                    lr = base_lr * (0.06 + 0.94 * fractional / warmup)
                else:
                    phase = min(
                        1.0, (fractional - warmup)
                        / max(1.0, target_epochs - warmup)
                    )
                    lr = base_lr * (
                        0.002 + 0.499 * (1.0 + math.cos(math.pi * phase))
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
                            torch._foreach_copy_(averages, params)
                            ema_started = True
                        else:
                            window = min(
                                (3.5 if variant == 0 else 3.0) * steps,
                                max(ema_interval, total_steps * 0.16)
                            )
                            alpha = 1.0 - math.exp(-ema_interval / window)
                            torch._foreach_lerp_(averages, params, alpha)
                        last_ema = total_steps

                if j % 48 == 47:
                    if time.monotonic() >= local_deadline - 12.0:
                        if self.cuda:
                            torch.cuda.synchronize()
                        if time.monotonic() >= local_deadline - 7.0:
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

        with torch.no_grad():
            if not ema_started:
                ema.load_state_dict(model.state_dict())
            elif last_ema < total_steps:
                alpha = 1.0 - math.exp(
                    -(total_steps - last_ema) / max(1.0, 3.0 * steps)
                )
                torch._foreach_lerp_(averages, params, alpha)

        del graph, optimizer, model, params, decay, no_decay, averages
        self._calibrate(ema, images, aug)
        if self.cuda:
            ema.half()
            torch.cuda.synchronize()
        return ema, count, epoch

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4080.0
        torch.set_num_threads(1)
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")
        self.batch = 256 if self.cuda else 64
        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self._weights = []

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
            labels.reshape(-1), device=self.device, dtype=torch.long
        )
        targets = F.one_hot(ids, len(self.classes)).float()

        if self.cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                model, count, epochs = self._train_one(
                    images, targets, seed, 0, deadline, 1
                )
                self.models.append(model)
                self._weights.append(1.0)
                costs = (1.0, 0.76, 0.86, 0.82)
                for variant in range(1, count):
                    now = time.monotonic()
                    if deadline - now < 100.0:
                        break
                    fraction = costs[variant] / sum(costs[variant:count])
                    end = now + fraction * (deadline - now)
                    model, _, trained = self._train_one(
                        images, targets, seed + variant * 104729,
                        variant, end, count
                    )
                    self.models.append(model)
                    weight = (1.0, 0.98, 0.97, 0.98)[variant]
                    weight *= min(1.0, math.sqrt(
                        trained / max(1.0, 0.85 * epochs)
                    ))
                    self._weights.append(weight)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        else:
            model, _, _ = self._train_one(
                images, targets, seed, 0, deadline, 1
            )
            self.models.append(model)
            self._weights.append(1.0)

        del images, targets, ids
        total = sum(self._weights)
        self._weights = [w / total for w in self._weights]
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
        probabilities = None
        for model, weight in zip(self.models, self._weights):
            logits = model(views).float()
            logits = (logits[:9] + logits[9:]) * 0.5
            combined = (
                0.54 * logits[0]
                + 0.26 * logits[1:5].mean(0)
                + 0.20 * logits[5:9].mean(0)
            )
            centered = combined - combined.mean()
            normalized = centered * torch.rsqrt(
                centered.square().mean() + 1e-6
            )
            prob = F.softmax(combined * 0.8, dim=0)
            if scores is None:
                scores = normalized * weight
                probabilities = prob * weight
            else:
                scores = scores + normalized * weight
                probabilities = probabilities + prob * weight

        if len(self.models) > 1:
            scores = scores + 0.22 * probabilities.clamp_min(1e-9).log()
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
