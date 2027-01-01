import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(32, ((channels // 8 + 7) // 8) * 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.fc2(F.silu(self.fc1(s)))
        return x * (2.0 * s.sigmoid())[:, :, None, None]


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride, drop, se, avg_shortcut):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SE(cout) if se else nn.Identity()
        self.drop = drop
        self.shortcut = None
        if cin != cout or stride != 1:
            if stride == 2 and avg_shortcut:
                self.shortcut = nn.Sequential(
                    nn.AvgPool2d(2, 2),
                    nn.Conv2d(cin, cout, 1, bias=False),
                )
            else:
                self.shortcut = nn.Conv2d(
                    cin, cout, 1, stride, bias=False
                )

    def forward(self, x):
        z = F.silu(self.bn1(x))
        skip = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop:
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) >= self.drop
            z = z * mask.to(z.dtype) * (1.0 / (1.0 - self.drop))
        return skip + z


class _WideNet(nn.Module):
    def __init__(
        self, classes, widths, depths, drop, se_start, avg_shortcut
    ):
        super().__init__()
        self.stem = nn.Conv2d(3, widths[0], 3, 1, 1, bias=False)
        layers = []
        cin = widths[0]
        depth = sum(depths)
        k = 0
        for stage, (cout, count) in enumerate(zip(widths, depths)):
            for j in range(count):
                k += 1
                stride = 2 if stage and j == 0 else 1
                rate = drop * k / depth
                layers.append(
                    _Residual(
                        cin, cout, stride, rate,
                        stage >= se_start, avg_shortcut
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
        return self.fc(F.silu(self.bn(x)).mean((2, 3)))


class _Augment:
    def __init__(self, device, mean, std, variant):
        self.device = device
        self.mean = mean
        self.invstd = std.reciprocal()
        self.variant = variant
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.x = axis.view(1, 1, 32)
        self.y = axis.view(1, 32, 1)
        self.gx = (self.x - 15.5) / 16.0
        self.gy = (self.y - 15.5) / 16.0
        self.gray = torch.tensor(
            [0.299, 0.587, 0.114],
            device=device, dtype=torch.float32
        ).view(1, 1, 1, 3)

    def normalize(self, x):
        return ((x - self.mean) * self.invstd).permute(
            0, 3, 1, 2
        ).contiguous(memory_format=torch.channels_last)

    def weak(self, x):
        n = x.shape[0]
        r = torch.rand((4, n, 1, 1), device=self.device)
        radius = (r[3] < 0.65).float()
        dx = ((r[0] * 7).floor() - 3) * radius
        dy = ((r[1] * 7).floor() - 3) * radius
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        gx = self.gx * flip + dx / 16.0 + 0.0 * self.gy
        gy = self.gy + dy / 16.0 + 0.0 * self.gx
        grid = torch.stack((gx, gy), dim=-1)
        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid,
            mode="nearest", padding_mode="reflection",
            align_corners=False
        )
        return self.normalize(x.permute(0, 2, 3, 1))

    def __call__(self, x, target, control):
        n = x.shape[0]
        r = torch.rand((32, n, 1, 1), device=self.device)
        strength = control[0]
        dx = (r[0] * 9).floor() - 4
        dy = (r[1] * 9).floor() - 4
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)

        op = (r[3] * 12).floor()
        mag = (2.0 * r[4] - 1.0) * strength
        angle = mag * 0.43 * (op < 2)
        shear_x = mag * 0.27 * (op == 2)
        shear_y = mag * 0.27 * (op == 3)
        dx = dx + mag * 6.0 * (op == 4)
        dy = dy + mag * 6.0 * (op == 5)
        scale = 1.0 + mag * 0.16 * ((op == 6) | (op == 7))
        a = angle.cos() * scale
        b = angle.sin() * scale
        gx = (a * self.gx + (shear_x - b) * self.gy) * flip + dx / 16.0
        gy = (b + shear_y) * self.gx + a * self.gy + dy / 16.0

        if self.variant % 2 == 1:
            nearest = r[25] < 0.55
            gx = torch.where(
                nearest, ((gx * 16.0 + 15.5).round() - 15.5) / 16.0, gx
            )
            gy = torch.where(
                nearest, ((gy * 16.0 + 15.5).round() - 15.5) / 16.0, gy
            )

        grid = torch.stack((gx, gy), dim=-1)
        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid,
            mode="bilinear", padding_mode="reflection",
            align_corners=False
        ).permute(0, 2, 3, 1).contiguous()

        photo = (r[5] * 13).floor().unsqueeze(-1)
        v = ((r[6] * 2.0 - 1.0) * strength).unsqueeze(-1)
        gray = (x * self.gray).sum(-1, keepdim=True)
        center = gray.mean((1, 2), keepdim=True)
        brightness = 1.0 + 0.66 * v * (photo == 0)
        contrast = 1.0 + 0.78 * v * (photo == 1)
        saturation = 1.0 + 0.90 * v * (photo == 2)
        x = (x - gray) * saturation + gray
        x = ((x - center) * contrast + center) * brightness

        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.08)
        x = torch.where(photo == 3, x + strength * (auto - x), x)

        threshold = 0.86 - 0.43 * r[7].unsqueeze(-1) * strength
        x = torch.where((photo == 4) & (x > threshold), 1.0 - x, x)
        levels = torch.where(r[8].unsqueeze(-1) < 0.5, 15.0, 31.0)
        x = torch.where(photo == 5, (x * levels).round() / levels, x)
        x = torch.where(
            (photo == 6) & (r[9].unsqueeze(-1) < 0.28 * strength),
            1.0 - x, x
        )
        x = torch.where(
            (photo == 7) & (r[10].unsqueeze(-1) < 0.5 * strength),
            gray, x
        )

        blurred = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, 1, 1,
            count_include_pad=False
        ).permute(0, 2, 3, 1)
        sharp = 1.15 * v
        x = torch.where(photo == 8, x + sharp * (x - blurred), x)

        extra = (r[11] < 0.42 * strength).unsqueeze(-1)
        extra_mag = ((r[12] - 0.5) * 0.58 * strength).unsqueeze(-1)
        extra_op = r[13].unsqueeze(-1)
        x = torch.where(
            extra & (extra_op < 0.5), x * (1.0 + extra_mag), x
        )
        x = torch.where(
            extra & (extra_op >= 0.5),
            (x - 0.5) * (1.0 + extra_mag) + 0.5, x
        )
        x = (x.clamp_(0.0, 1.0) - self.mean) * self.invstd

        erase_size = (9.0 + 9.0 * r[14]).floor()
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
        cx = (r[18] * 32).floor()
        cy = (r[19] * 32).floor()
        box = (
            ((self.x - cx).abs() < side * 0.5)
            & ((self.y - cy).abs() < side * 0.5)
        )
        mask = box.float() * cut + (1.0 - ratio) * mix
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
        choices = (
            dict(
                widths=(64, 192, 448),
                depths=(3, 4, 5),
                drop=0.085,
                se_start=1,
                avg_shortcut=True,
            ),
            dict(
                widths=(64, 160, 320, 640),
                depths=(3, 3, 4, 2),
                drop=0.075,
                se_start=2,
                avg_shortcut=False,
            ),
            dict(
                widths=(96, 192, 384),
                depths=(4, 4, 5),
                drop=0.09,
                se_start=1,
                avg_shortcut=False,
            ),
            dict(
                widths=(64, 192, 384, 640),
                depths=(3, 3, 4, 2),
                drop=0.08,
                se_start=2,
                avg_shortcut=True,
            ),
        )
        return choices[variant % len(choices)]

    def _make_model(self, variant):
        return _WideNet(
            len(self.classes), **self._spec(variant)
        ).to(device=self.device, memory_format=torch.channels_last)

    def _controls(self, rng, steps, progress, variant):
        taper = min(1.0, max(0.0, (1.0 - progress) / 0.17))
        if variant % 3 == 0:
            strength = 0.96
            cut_prob, mix_prob = 0.48, 0.12
            erase_prob = 0.53
            mix_alpha = 0.35
        elif variant % 3 == 1:
            strength = 1.04
            cut_prob, mix_prob = 0.39, 0.20
            erase_prob = 0.48
            mix_alpha = 0.40
        else:
            strength = 0.91
            cut_prob, mix_prob = 0.51, 0.09
            erase_prob = 0.56
            mix_alpha = 0.30

        strength *= 0.48 + 0.52 * taper
        cut_prob *= taper
        mix_prob *= taper
        p = rng.random(steps)
        cut = p < cut_prob
        mix = (p >= cut_prob) & (p < cut_prob + mix_prob)
        lam = rng.random(steps)
        mix_lam = rng.beta(mix_alpha, mix_alpha, steps)
        lam[mix] = np.maximum(mix_lam[mix], 1.0 - mix_lam[mix])

        controls = np.empty((steps, 5), dtype=np.float32)
        controls[:, 0] = strength
        controls[:, 1] = np.where(cut | mix, 0.16, erase_prob) * (
            0.48 + 0.52 * taper
        )
        controls[:, 2] = cut
        controls[:, 3] = mix
        controls[:, 4] = lam
        return torch.as_tensor(controls, device=self.device)

    @torch.no_grad()
    def _calibrate(self, model, images, augment):
        model.train()
        bns = []
        for layer in model.modules():
            if isinstance(layer, _Residual):
                layer.drop = 0.0
            elif isinstance(layer, nn.BatchNorm2d):
                layer.reset_running_stats()
                bns.append(layer)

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
                momentum = 1.0 / (j + 1)
                for bn in bns:
                    bn.momentum = momentum
                model(augment.weak(images.index_select(0, idx)))
        model.eval()

    def _train_one(
        self, images, labels, seed, variant, deadline, choose_count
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
        weight_decay = 5e-4 if variant % 2 == 0 else 4.5e-4
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=0.01, momentum=0.9, nesterov=True, fused=self.cuda
        )

        smoothing = (0.035, 0.045, 0.025, 0.04)[variant % 4]
        targets = F.one_hot(labels, len(self.classes)).float()
        targets.mul_(1.0 - smoothing).add_(smoothing / len(self.classes))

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
                loss = -(F.log_softmax(logits.float(), dim=1) * y).sum(1).mean()
            loss.backward()

        epoch = 0
        total_steps = 0
        epoch_times = []
        target_epochs = 340
        warmup = 5
        base_lr = (0.17 if variant % 2 == 0 else 0.155) * batch / 256.0
        ema_interval = 4
        ema_started = False
        planned_models = 1
        local_deadline = deadline
        last_progress = 0.0
        last_ema_update = 0
        ema_window = 3.5 * steps

        while epoch < target_epochs:
            now = time.monotonic()
            if epoch_times:
                expected = float(np.median(epoch_times[-7:]))
                if now + expected * 1.12 + 5.0 >= local_deadline:
                    break
            elif now >= local_deadline:
                break

            if epoch >= 4 and epoch_times:
                recent = float(np.median(epoch_times[-7:]))
                if epoch == 4:
                    available = max(0.0, deadline - now - 12.0)
                    capacity = epoch + available / max(recent * 1.045, 1e-3)
                    if choose_count:
                        if capacity >= 1000:
                            planned_models = 4
                        elif capacity >= 675:
                            planned_models = 3
                        elif capacity >= 380:
                            planned_models = 2
                        else:
                            planned_models = 1
                        local_deadline = now + (
                            deadline - now
                        ) / planned_models

                    available = max(0.0, local_deadline - now - 8.0)
                    target_epochs = min(
                        395,
                        max(
                            epoch + 1,
                            epoch + int(available / max(recent * 1.035, 1e-3))
                        )
                    )
                elif epoch % 5 == 0:
                    remaining = max(0.0, local_deadline - now - 7.0)
                    possible = epoch + int(
                        remaining / max(recent * 1.025, 1e-3)
                    )
                    target_epochs = min(
                        target_epochs, max(epoch + 1, possible)
                    )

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
                    lr = base_lr * (
                        0.0015 + 0.9985 * 0.5 *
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
                                ema_window,
                                max(ema_interval, total_steps * 0.15)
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
                    -(total_steps - last_ema_update) / max(1.0, ema_window)
                )
                torch._foreach_lerp_(ema_params, params, alpha)

        del graph, optimizer, model, params, decay, no_decay, ema_params
        del targets, static_idx, static_ctrl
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

        if self.cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                first, count = self._train_one(
                    images, ids, seed, 0, deadline, True
                )
                self.models.append(first)
                for variant in range(1, count):
                    now = time.monotonic()
                    if deadline - now < 100.0:
                        break
                    portion = (deadline - now) / (count - variant)
                    net, _ = self._train_one(
                        images, ids, seed + variant * 104729,
                        variant, now + portion, False
                    )
                    self.models.append(net)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        else:
            net, _ = self._train_one(
                images, ids, seed, 0, deadline, False
            )
            self.models.append(net)

        del images, ids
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
            paired = (logits[:5] + logits[5:]) * 0.5
            combined = paired[0] * 0.56 + paired[1:].mean(0) * 0.44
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
