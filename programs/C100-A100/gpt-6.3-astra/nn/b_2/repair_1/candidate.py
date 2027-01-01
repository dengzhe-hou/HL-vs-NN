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
    def __init__(self, cin, cout, down, se, pool):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.bn2 = nn.BatchNorm2d(cout)
        self.down = down
        self.pool = down and pool
        self.conv1 = nn.Conv2d(
            cin, cout, 3, 1 if self.pool or not down else 2,
            1, bias=False
        )
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.proj = (
            nn.Conv2d(cin, cout, 1, bias=False)
            if cin != cout or down else None
        )
        self.se = _SE(cout) if se else nn.Identity()

    def forward(self, x, mask=None):
        z = F.silu(self.bn1(x))
        if self.proj is None:
            skip = x
        else:
            skip = self.proj(F.avg_pool2d(z, 2) if self.down else z)
        z = self.conv1(z)
        if self.pool:
            z = F.max_pool2d(z, 2)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)
        if mask is not None:
            z = z * mask.to(z.dtype)
        return skip + z


class _Network(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()
        if variant == 0:
            widths = (96, 192, 384)
            depths = (3, 4, 5)
            drop = 0.085
        elif variant == 1:
            widths = (64, 192, 384, 512)
            depths = (3, 4, 5, 2)
            drop = 0.095
        else:
            widths = (64, 160, 320, 640)
            depths = (3, 5, 5, 3)
            drop = 0.11

        self.stem = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.blocks = nn.ModuleList()
        cin = 64
        rates = []
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                down = stage > 0 and j == 0
                se = stage > 0 and (
                    variant != 1 or stage >= 2 or j % 2 == 1
                )
                pool = (
                    (variant == 1 and stage == 1)
                    or (variant == 2 and stage == 2)
                )
                self.blocks.append(_Residual(cin, cout, down, se, pool))
                rates.append(drop * len(self.blocks) / sum(depths))
                cin = cout

        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)
        self.register_buffer(
            "survival",
            1.0 - torch.tensor(rates),
            persistent=False
        )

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

    def masks(self, batch):
        r = torch.rand(
            (len(self.blocks), batch, 1, 1, 1),
            device=self.survival.device
        )
        survival = self.survival.view(-1, 1, 1, 1, 1)
        return (r < survival).float() / survival

    def forward(self, x, masks=None):
        x = self.stem(x)
        for i, block in enumerate(self.blocks):
            x = block(x, None if masks is None else masks[i])
        return self.fc(F.silu(self.bn(x)).mean((2, 3)))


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

    def weak(self, x):
        n = x.shape[0]
        r = torch.rand((4, n, 1, 1), device=self.device)
        translate = r[3] < 0.45
        dx = ((r[0] * 5).floor() - 2) * translate
        dy = ((r[1] * 5).floor() - 2) * translate
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        gx = self.gx * flip + dx / 16.0 + self.gy * 0.0
        gy = self.gy + dy / 16.0 + self.gx * 0.0
        grid = torch.stack((gx, gy), dim=-1)
        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid, mode="nearest",
            padding_mode="reflection", align_corners=False
        )
        x = (x.permute(0, 2, 3, 1) - self.mean) * self.inv_std
        return x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

    def __call__(self, x, target, control):
        n = x.shape[0]
        r = torch.rand((28, n, 1, 1), device=self.device)
        strength = control[0]
        dx = (r[0] * 9).floor() - 4
        dy = (r[1] * 9).floor() - 4
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = (r[3] * 11).floor()
        mag = (r[4] * 2.0 - 1.0) * strength
        angle = mag * 0.43 * (op < 2)
        shear_x = mag * 0.27 * (op == 2)
        shear_y = mag * 0.27 * (op == 3)
        dx = dx + mag * 6.0 * (op == 4)
        dy = dy + mag * 6.0 * (op == 5)
        scale = 1.0 + mag * 0.17 * (op == 6)
        a = angle.cos() * scale
        b = angle.sin() * scale
        gx = (a * self.gx + (shear_x - b) * self.gy) * flip + dx / 16.0
        gy = (b + shear_y) * self.gx + a * self.gy + dy / 16.0
        grid = torch.stack((gx, gy), dim=-1)
        x = F.grid_sample(
            x.permute(0, 3, 1, 2), grid, mode="bilinear",
            padding_mode="reflection", align_corners=False
        ).permute(0, 2, 3, 1)

        photo = (r[5] * 13).floor().unsqueeze(-1)
        v = ((r[6] * 2.0 - 1.0) * strength).unsqueeze(-1)
        gray = (x * self.gray).sum(-1, keepdim=True)
        center = gray.mean((1, 2), keepdim=True)

        saturation = 1.0 + 0.90 * v * (photo == 0)
        contrast = 1.0 + 0.75 * v * (photo == 1)
        brightness = 1.0 + 0.65 * v * (photo == 2)
        x = (x - gray) * saturation + gray
        x = ((x - center) * contrast + center) * brightness

        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.08)
        x = torch.where(photo == 3, x + strength * (auto - x), x)

        threshold = 0.88 - 0.43 * r[7].unsqueeze(-1) * strength
        x = torch.where((photo == 4) & (x > threshold), 1.0 - x, x)
        levels = torch.where(r[8] < 0.5, 15.0, 31.0).unsqueeze(-1)
        x = torch.where(photo == 5, (x * levels).round() / levels, x)
        x = torch.where(
            (photo == 6) & (r[9].unsqueeze(-1) < 0.27 * strength),
            1.0 - x, x
        )
        x = torch.where(
            (photo == 7) & (r[10].unsqueeze(-1) < 0.52 * strength),
            gray, x
        )

        smooth = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False
        ).permute(0, 2, 3, 1)
        x = torch.where(
            photo == 8, x + 0.85 * v * (x - smooth), x
        )

        extra = (r[11] < 0.40 * strength).unsqueeze(-1)
        extra_mag = ((r[12] - 0.5) * 0.55 * strength).unsqueeze(-1)
        extra_center = (r[13] < 0.5).float().unsqueeze(-1) * 0.5
        x = torch.where(
            extra, (x - extra_center) * (1.0 + extra_mag) + extra_center, x
        )
        x = (x.clamp_(0.0, 1.0) - self.mean) * self.inv_std

        size = (10.0 + 8.0 * r[14]).floor()
        ex = (r[15] * 32).floor()
        ey = (r[16] * 32).floor()
        erase = (
            ((self.x - ex).abs() < size * 0.5)
            & ((self.y - ey).abs() < size * 0.5)
            & (r[17] < control[1])
        )
        x = x.masked_fill(erase.unsqueeze(-1), 0.0)

        cut = control[2]
        mix = control[3]
        ratio = control[4]
        side = 32.0 * torch.sqrt(1.0 - ratio)
        cx = (r[18] * 32).floor()
        cy = (r[19] * 32).floor()

        if self.variant == 1:
            aspect = torch.exp((r[20] - 0.5) * 0.9)
            width = (side * aspect).clamp_max(32.0)
            height = (side / aspect).clamp_max(32.0)
            box = (
                ((self.x - cx).abs() < width * 0.5)
                & ((self.y - cy).abs() < height * 0.5)
            )
        else:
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
        self._host_input = None

    def _make_model(self, variant):
        return _Network(
            len(self.classes), variant
        ).to(device=self.device, memory_format=torch.channels_last)

    def _controls(self, rng, steps, progress, variant):
        taper = min(1.0, max(0.0, (1.0 - progress) / 0.16))
        strength = (0.94, 1.0, 0.98)[variant] * (0.48 + 0.52 * taper)
        cut_prob = (0.49, 0.41, 0.53)[variant] * taper
        mix_prob = (0.13, 0.20, 0.10)[variant] * taper
        p = rng.random(steps)
        cut = p < cut_prob
        mix = (p >= cut_prob) & (p < cut_prob + mix_prob)
        lam = rng.random(steps)
        mix_lam = rng.beta(0.35, 0.35, steps)
        lam[mix] = np.maximum(mix_lam[mix], 1.0 - mix_lam[mix])
        controls = np.empty((steps, 5), dtype=np.float32)
        controls[:, 0] = strength
        controls[:, 1] = np.where(cut | mix, 0.15, 0.49) * (
            0.55 + 0.45 * taper
        )
        controls[:, 2] = cut
        controls[:, 3] = mix
        controls[:, 4] = lam
        return torch.as_tensor(controls, device=self.device)

    @torch.no_grad()
    def _calibrate(self, model, images, augment):
        model.train()
        layers = [
            m for m in model.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        for layer in layers:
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

    @torch.no_grad()
    def _perturb(self, params, backup, radius):
        grads = [p.grad for p in params]
        torch._foreach_copy_(backup, params)
        norms = torch.stack(torch._foreach_norm(grads, 2))
        scale = radius / (torch.linalg.vector_norm(norms) + 1e-12)
        torch._foreach_mul_(grads, scale)
        torch._foreach_add_(params, grads)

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
        augment = _Augment(self.device, self.mean, self.std, variant)
        static_idx = torch.empty(batch, dtype=torch.long, device=self.device)
        static_ctrl = torch.empty(5, device=self.device)
        static_x = torch.empty(
            (batch, 3, 32, 32), device=self.device,
            memory_format=torch.channels_last
        )
        static_y = torch.empty(
            (batch, len(self.classes)), device=self.device
        )
        static_masks = torch.empty(
            (len(model.blocks), batch, 1, 1, 1), device=self.device
        )

        def prepare_batch():
            x = images.index_select(0, static_idx)
            y = targets.index_select(0, static_idx)
            x, y = augment(x, y, static_ctrl)
            static_x.copy_(x)
            static_y.copy_(y)
            static_masks.copy_(model.masks(batch))

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16,
                enabled=self.cuda
            ):
                logits = model(static_x, static_masks)
                loss = -(
                    F.log_softmax(logits.float(), dim=1) * static_y
                ).sum(1).mean()
            loss.backward()

        aug_graph = None
        train_graph = None
        backup = None
        epoch = 0
        total_steps = 0
        epoch_times = []
        target_epochs = 320
        warmup = 5
        base_lr = (0.165, 0.17, 0.16)[variant] * batch / 256.0
        ema_interval = 4
        ema_started = False
        planned_models = 1
        local_deadline = deadline
        last_progress = 0.0
        last_ema_update = 0
        sam_share = 0.0
        sam_accumulator = 0.0
        sam_radius = (0.085, 0.09, 0.08)[variant]
        start_time = time.monotonic()

        while epoch < target_epochs:
            now = time.monotonic()
            if epoch_times:
                recent = float(np.median(epoch_times[-7:]))
                if now + recent * 1.12 + 5.0 >= local_deadline:
                    break
            elif now >= local_deadline:
                break

            if epoch == 4 and epoch_times:
                recent = float(np.median(epoch_times[-3:]))
                if variant == 0 and self.cuda:
                    capacity = (
                        max(0.0, deadline - now - 15.0)
                        / max(recent * 1.055, 1e-3) + epoch
                    )
                    if capacity >= 790:
                        planned_models = 3
                    elif capacity >= 440:
                        planned_models = 2
                    local_deadline = start_time + (
                        deadline - start_time
                    ) / planned_models

                capacity = epoch + max(
                    0.0, local_deadline - now - 10.0
                ) / max(recent * 1.045, 1e-3)

                if self.cuda:
                    sam_share = min(
                        0.65, max(0.0, (capacity / 245.0 - 1.0) / 0.85)
                    )
                    if sam_share < 0.08:
                        sam_share = 0.0

                target_epochs = min(
                    360, max(
                        epoch + 1,
                        int(capacity / (1.0 + 0.85 * sam_share))
                    )
                )
                if sam_share > 0.0:
                    backup = [torch.empty_like(p) for p in params]

            elif epoch >= 8 and epoch % 4 == 0 and epoch_times:
                recent = float(np.median(epoch_times[-6:]))
                remaining = max(0.0, local_deadline - now - 8.0)
                expected_extra = 0.0
                if sam_share > 0 and last_progress < 0.90:
                    expected_extra = sam_share * min(
                        1.0,
                        max(0.0, 0.90 - last_progress)
                        / max(0.001, 1.0 - last_progress)
                    )
                possible = epoch + int(
                    remaining / max(
                        recent * (1.0 + 1.04 * expected_extra) * 1.035,
                        1e-3
                    )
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
                order = torch.cat((
                    order,
                    torch.randint(n, (needed,), device=self.device)
                ))
            order = order.view(steps, batch)
            interrupted = False
            sam_steps = 0
            completed = 0
            active_sam = (
                sam_share if epoch >= warmup and progress < 0.90 else 0.0
            )

            for j in range(steps):
                fractional_epoch = epoch + j / steps
                if fractional_epoch < warmup:
                    lr = base_lr * (
                        0.06 + 0.94 * fractional_epoch / warmup
                    )
                else:
                    phase = min(
                        1.0,
                        (fractional_epoch - warmup)
                        / max(1.0, target_epochs - warmup)
                    )
                    lr = base_lr * (
                        0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                static_idx.copy_(order[j])
                static_ctrl.copy_(controls[j])

                if self.cuda and total_steps >= 6:
                    if aug_graph is None:
                        stream = torch.cuda.current_stream()
                        aug_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(aug_graph, stream=stream):
                            prepare_batch()
                        aug_graph.replay()
                        train_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(train_graph, stream=stream):
                            forward_backward()
                    else:
                        aug_graph.replay()
                    train_graph.replay()
                else:
                    prepare_batch()
                    forward_backward()

                sam_accumulator += active_sam
                if sam_accumulator >= 1.0 and train_graph is not None:
                    sam_accumulator -= 1.0
                    self._perturb(params, backup, sam_radius)
                    train_graph.replay()
                    with torch.no_grad():
                        torch._foreach_copy_(params, backup)
                    sam_steps += 1

                optimizer.step()
                total_steps += 1
                completed += 1

                if total_steps % ema_interval == 0:
                    with torch.no_grad():
                        if not ema_started:
                            torch._foreach_copy_(ema_params, params)
                            ema_started = True
                        else:
                            max_window = steps * (
                                3.0 + 2.0 * min(
                                    1.0, max(0.0, (1.0 - progress) / 0.25)
                                )
                            )
                            window = min(
                                max_window,
                                max(ema_interval, total_steps * 0.16)
                            )
                            alpha = 1.0 - math.exp(-ema_interval / window)
                            torch._foreach_lerp_(ema_params, params, alpha)
                        last_ema_update = total_steps

                if j % 48 == 47:
                    if self.cuda:
                        torch.cuda.current_stream().synchronize()
                    if time.monotonic() >= local_deadline - 7.0:
                        interrupted = True
                        break

            if self.cuda:
                torch.cuda.current_stream().synchronize()

            elapsed = time.monotonic() - epoch_start
            if completed and not interrupted and (epoch > 0 or not self.cuda):
                epoch_times.append(
                    elapsed / (1.0 + 1.04 * sam_steps / completed)
                )
            epoch += 1
            if interrupted or time.monotonic() >= local_deadline - 7.0:
                break

        if not ema_started:
            ema.load_state_dict(model.state_dict())
        elif last_ema_update < total_steps:
            with torch.no_grad():
                alpha = 1.0 - math.exp(
                    -(total_steps - last_ema_update) / max(1.0, 3.0 * steps)
                )
                torch._foreach_lerp_(ema_params, params, alpha)

        del train_graph, aug_graph, backup
        del forward_backward, prepare_batch
        del optimizer, model, params, decay, no_decay, ema_params
        del static_x, static_y, static_masks, static_idx, static_ctrl

        self._calibrate(ema, images, augment)
        if self.cuda:
            ema.half()
            torch.cuda.current_stream().synchronize()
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

        seed = int(seed)
        torch.manual_seed(seed)
        if self.cuda:
            free, total = torch.cuda.mem_get_info()
            reserve = max(4 * 1024 ** 3, int(0.10 * total))
            available = free - reserve
            if available <= 0:
                raise RuntimeError("Insufficient free GPU memory")
            torch.cuda.set_per_process_memory_fraction(
                min(0.84, available / total)
            )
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
        targets.mul_(0.965).add_(0.035 / len(self.classes))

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
                    if deadline - now < 75.0:
                        break
                    portion = (deadline - now) / (count - variant)
                    net, _ = self._train_one(
                        images, targets, seed + variant * 104729,
                        variant, now + portion
                    )
                    self.models.append(net)

            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
        else:
            net, _ = self._train_one(images, targets, seed, 0, deadline)
            self.models.append(net)

        del images, targets, ids
        if self.cuda:
            torch.cuda.empty_cache()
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
        for model in self.models:
            logits = model(views).float()
            logits = (logits[:9] + logits[9:]) * 0.5
            combined = (
                0.52 * logits[0]
                + 0.26 * logits[1:5].mean(0)
                + 0.22 * logits[5:9].mean(0)
            )
            if len(self.models) > 1:
                centered = combined - combined.mean()
                combined = centered * torch.rsqrt(
                    centered.square().mean() + 1e-6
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
        self._host_array = self._host_input.numpy()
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

        if self.cuda:
            if n == 1:
                np.copyto(self._host_array, x)
                self._graph_input.copy_(self._host_input, non_blocking=True)
                self._graph.replay()
                return self.classes[self._graph_output.cpu().numpy()]

            x = torch.as_tensor(
                np.ascontiguousarray(x), device=self.device
            )
            indices = torch.empty(
                n, device=self.device, dtype=torch.long
            )
            for i in range(n):
                self._graph_input.copy_(x[i:i + 1])
                self._graph.replay()
                indices[i:i + 1].copy_(self._graph_output)
            return self.classes[indices.cpu().numpy()]

        x = torch.as_tensor(np.ascontiguousarray(x))
        indices = torch.cat([
            self._infer_one(x[i:i + 1]) for i in range(n)
        ])
        return self.classes[indices.numpy()]
