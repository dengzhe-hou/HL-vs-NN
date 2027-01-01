import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 8)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * (2.0 * torch.sigmoid(s))[:, :, None, None]


class _ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, se, pooled):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SqueezeExcite(cout) if se else nn.Identity()
        self.drop = drop

        if cin == cout and stride == 1:
            self.shortcut = None
        elif pooled and stride == 2:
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
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop > 0:
            keep = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) >= self.drop
            z = z * keep.to(z.dtype) * (1.0 / (1.0 - self.drop))
        return residual + z


class _WideNet(nn.Module):
    def __init__(
        self, classes, widths, depths, drop, se, pooled, stem_width=32
    ):
        super().__init__()
        self.stem = nn.Conv2d(
            3, stem_width, 3, 1, 1, bias=False
        )
        layers = []
        cin = stem_width
        total = sum(depths)
        index = 0

        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                layers.append(
                    _ResidualBlock(
                        cin,
                        width,
                        stride,
                        drop * index / max(1, total - 1),
                        se and stage > 0,
                        pooled,
                    )
                )
                cin = width
                index += 1

        self.blocks = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = F.silu(self.bn(x))
        return self.head(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, mean, std, variant):
        self.device = device
        self.mean = mean
        self.inv_std = std.reciprocal()
        self.variant = variant

        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.x = (axis - 15.5).view(1, 1, 32)
        self.y = (axis - 15.5).view(1, 32, 1)
        self.ix = axis.view(1, 1, 32)
        self.iy = axis.view(1, 32, 1)
        self.gray = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 3, 1, 1)

        self.cutmix_probability = (0.36, 0.44, 0.32, 0.40)[variant % 4]
        self.mixup_probability = (0.08, 0.08, 0.12, 0.07)[variant % 4]
        self.spatial_probability = (0.52, 0.58, 0.47, 0.55)[variant % 4]
        self.color_probability = (0.90, 0.94, 0.88, 0.92)[variant % 4]

    def spatial(self, images, strength):
        n = images.shape[0]
        r = torch.rand((9, n, 1, 1), device=self.device)

        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (r[1] * 9.0).floor() - 4.0
        dy = (r[2] * 9.0).floor() - 4.0

        use = r[3] < self.spatial_probability * strength
        kind = (r[4] * 6.0).long()
        mag = (0.20 + 0.80 * r[5]) * strength
        mag = mag * torch.where(r[6] < 0.5, -1.0, 1.0) * use

        angle = mag * (kind == 0) * (math.pi * 28.0 / 180.0)
        shear_x = mag * (kind == 1) * 0.31
        shear_y = mag * (kind == 2) * 0.31
        scale = 1.0 + mag * (kind == 3) * 0.17
        extra = mag * (kind == 4) * 5.0
        aspect = mag * (kind == 5) * 0.13

        dx = dx + extra * (r[7] < 0.5)
        dy = dy + extra * (r[7] >= 0.5)

        c = angle.cos() * scale
        s = angle.sin() * scale
        x = self.x * flip
        y = self.y

        gx = ((c + aspect) * x + (shear_x - s) * y + dx) / 16.0
        gy = ((s + shear_y) * x + (c - aspect) * y + dy) / 16.0

        grid = torch.stack((gx, gy), dim=-1)
        return F.grid_sample(
            images,
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        )

    def color(self, x, strength):
        n = x.shape[0]
        r = torch.rand((7, n, 1, 1, 1), device=self.device)

        op = (r[0] * 14.0).long()
        op = torch.where(
            r[1] < self.color_probability * strength, op, 14
        )
        mag = (0.20 + 0.80 * r[2]) * strength
        signed = mag * torch.where(r[3] < 0.5, -1.0, 1.0)

        gray = (x * self.gray).sum(1, keepdim=True)
        avg = gray.mean((2, 3), keepdim=True)
        blurred = F.avg_pool2d(
            x, 3, stride=1, padding=1, count_include_pad=False
        )

        result = torch.where(
            op == 0, x * (1.0 + 0.78 * signed), x
        )
        result = torch.where(
            op == 1, avg + (x - avg) * (1.0 + 0.88 * signed), result
        )
        result = torch.where(
            op == 2, gray + (x - gray) * (1.0 + 0.95 * signed), result
        )
        result = torch.where(
            op == 3, x + (x - blurred) * (1.6 * signed), result
        )

        low = x.amin((2, 3), keepdim=True)
        high = x.amax((2, 3), keepdim=True)
        contrast = (x - low) / (high - low).clamp_min(1.0 / 255.0)
        result = torch.where(
            op == 4, x + mag * (contrast - x), result
        )

        solar = torch.where(x >= 1.0 - mag * 0.67, 1.0 - x, x)
        result = torch.where(op == 5, solar, result)

        levels = torch.pow(2.0, 8.0 - (mag * 4.0).round())
        poster = (x * (255.0 / 256.0) * levels).floor() / levels
        result = torch.where(op == 6, poster, result)

        result = torch.where(
            op == 7, x + 0.26 * signed, result
        )
        result = torch.where(
            op == 8, x + mag * (gray - x), result
        )
        result = torch.where(
            op == 9, x + (x - blurred) * (1.9 * mag), result
        )
        result = torch.where(
            op == 10, x * (1.0 + 0.48 * signed), result
        )
        result = torch.where(
            op == 11, gray + (x - gray) * (1.0 + 0.72 * signed), result
        )

        gamma = torch.exp(0.60 * signed)
        result = torch.where(
            op == 12, x.clamp_min(1.0 / 1024.0).pow(gamma), result
        )

        channel_shift = torch.rand(
            (n, 3, 1, 1), device=self.device
        ) - 0.5
        result = torch.where(
            op == 13, x + channel_shift * (0.30 * mag), result
        )

        brightness = (r[4] - 0.5) * 0.10 * strength
        saturation = (r[5] - 0.5) * 0.24 * strength
        mild = result + brightness + saturation * (result - gray)
        result = torch.where(r[6] < 0.35 * strength, mild, result)

        return result.clamp_(0.0, 1.0)

    def mix(self, x, targets, strength, mix_scale):
        n = x.shape[0]
        r = torch.rand((10, n, 1, 1), device=self.device)

        cutmix = r[0] < self.cutmix_probability * mix_scale
        mixup = (
            (r[0] >= self.cutmix_probability * mix_scale)
            & (
                r[0]
                < (self.cutmix_probability + self.mixup_probability)
                * mix_scale
            )
        )

        cx = (32.0 * r[1]).floor()
        cy = (32.0 * r[2]).floor()
        side = (32.0 * r[3].sqrt()).round()

        left = cx - (side * 0.5).floor()
        top = cy - (side * 0.5).floor()

        patch = (
            (self.ix >= left)
            & (self.ix < left + side)
            & (self.iy >= top)
            & (self.iy < top + side)
            & cutmix
        )

        area = patch.float().mean((1, 2))
        mix_fraction = 0.5 * r[4].pow(2.7) * mixup

        paired_x = x.roll(1, dims=0)
        paired_y = targets.roll(1, dims=0)

        mixed = torch.lerp(x, paired_x, mix_fraction.unsqueeze(1))
        mixed = torch.where(patch.unsqueeze(1), paired_x, mixed)

        fraction = area + mix_fraction.reshape(n)
        targets = torch.lerp(
            targets, paired_y, fraction[:, None]
        )

        box_cx = (32.0 * r[5]).floor()
        box_cy = (32.0 * r[6]).floor()
        box_side = (strength * (12.0 + 8.0 * r[7])).round()
        box_left = box_cx - (box_side * 0.5).floor()
        box_top = box_cy - (box_side * 0.5).floor()

        erase = (
            (self.ix >= box_left)
            & (self.ix < box_left + box_side)
            & (self.iy >= box_top)
            & (self.iy < box_top + box_side)
            & (r[8] < 0.88)
            & (~cutmix)
            & (~mixup)
        )
        mixed = mixed.masked_fill_(erase.unsqueeze(1), 0.0)
        return mixed, targets

    def __call__(self, images, targets, controls):
        strength = controls[0]
        mix_scale = controls[1]

        x = self.spatial(images, strength)
        x = self.color(x, strength)
        x = (x - self.mean) * self.inv_std
        x, targets = self.mix(x, targets, strength, mix_scale)

        return x.contiguous(memory_format=torch.channels_last), targets


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _make_model(self, variant):
        classes = len(self.classes)
        variant = variant % 4

        if variant == 0:
            return _WideNet(
                classes,
                (96, 192, 384),
                (4, 4, 4),
                0.08,
                True,
                False,
            )
        if variant == 1:
            return _WideNet(
                classes,
                (64, 160, 320, 512),
                (3, 4, 5, 2),
                0.10,
                True,
                True,
            )
        if variant == 2:
            return _WideNet(
                classes,
                (96, 192, 384),
                (4, 4, 4),
                0.06,
                False,
                True,
            )
        return _WideNet(
            classes,
            (80, 192, 384),
            (4, 5, 5),
            0.09,
            True,
            False,
        )

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def _schedule(self, progress, epoch, step, steps, epochs, base_lr):
        warmup = min(5.0, max(1.0, epochs * 0.04))
        elapsed = epoch + step / steps

        if elapsed < warmup:
            lr = base_lr * (0.05 + 0.95 * elapsed / warmup)
        else:
            warm_fraction = warmup / max(epochs, 1)
            t = (progress - warm_fraction) / max(1e-6, 1.0 - warm_fraction)
            t = min(1.0, max(0.0, t))
            lr = base_lr * (
                0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * t))
            )

        if progress < 0.78:
            strength = 1.0
        else:
            t = min(1.0, (progress - 0.78) / 0.22)
            strength = 0.23 + 0.77 * 0.5 * (1.0 + math.cos(math.pi * t))

        mix_scale = min(1.0, max(0.0, (0.94 - progress) / 0.16))
        smoothing = 0.012 + 0.025 * mix_scale

        return lr, strength, mix_scale, smoothing

    @torch.no_grad()
    def _update_ema(
        self, ema_params, params, ema_buffers, buffers, update, progress
    ):
        cap = 0.987 if progress < 0.88 else 0.976
        decay = min(cap, (1.0 + update) / (25.0 + update))
        torch._foreach_lerp_(ema_params, params, 1.0 - decay)
        torch._foreach_lerp_(ema_buffers, buffers, 1.0 - decay)

    def _plan_epochs(self, variant, available):
        if variant == 0:
            if available >= 850:
                return min(365, int(available * 0.375))
            if available >= 500:
                return min(350, int(available * 0.55))
            if available >= 440:
                return int(available * 0.565)
            return min(410, available)

        if variant == 1:
            if available >= 500:
                return min(335, int(available * 0.54))
            return min(385, available)

        if variant == 2:
            if available >= 510:
                return min(330, int(available * 0.54))
            return min(375, available)

        return min(360, available)

    def _train_network(self, images, labels, seed, variant, deadline, estimate):
        torch.manual_seed(seed)
        n = images.shape[0]
        batch = min(self.batch, n)
        steps = (n + batch - 1) // batch

        net = self._make_model(variant).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = self._make_model(variant).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        params = list(net.parameters())
        ema_params = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        ema_buffers = [b for b in ema.buffers() if b.is_floating_point()]

        decay_params = [p for p in params if p.ndim >= 2]
        other_params = [p for p in params if p.ndim < 2]

        base_lr = (0.18 if variant != 1 else 0.165) * batch / 256.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 0.0005},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            fused=self.cuda,
        )

        aug = _Augment(self.device, self.mean, self.std, variant)
        static_idx = torch.arange(batch, device=self.device)
        controls = torch.tensor(
            [1.0, 1.0, 0.037], device=self.device, dtype=torch.float32
        )

        def forward_backward():
            x, y = aug(images[static_idx], labels[static_idx], controls)
            y = y * (1.0 - controls[2]) + controls[2] / len(self.classes)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.cuda,
                cache_enabled=False,
            ):
                logits = net(x)
                loss = F.cross_entropy(logits, y)
            loss.backward()

        graph = None
        stream = torch.cuda.Stream(device=self.device) if self.cuda else None

        target_epochs = 340
        if estimate is not None:
            available = max(
                1, int((deadline - time.monotonic()) / max(estimate, 0.001) * 0.96)
            )
            target_epochs = self._plan_epochs(variant, available)

        epoch = 0
        update = 0
        planned = False
        progress = 0.0
        epoch_estimate = estimate
        durations = []

        self._sync()

        while epoch < target_epochs:
            epoch_start = time.monotonic()
            remaining = deadline - epoch_start

            if remaining < max(2.0, (epoch_estimate or 0.0) * 1.10):
                break

            if len(durations) >= 3:
                epoch_estimate = float(np.median(durations[-10:]))
                recent_mean = float(np.mean(durations[-5:]))
                safe_time = max(epoch_estimate, recent_mean) * 1.025
                available = epoch + max(
                    1, int((remaining - 2.0) / max(safe_time, 0.001))
                )

                if not planned:
                    target_epochs = max(
                        epoch + 1, self._plan_epochs(variant, available)
                    )
                    planned = True
                elif available < target_epochs - 1:
                    target_epochs = max(epoch + 1, available)

            remaining_epochs = max(1, target_epochs - epoch)
            progress_step = (1.0 - progress) / remaining_epochs

            order = torch.randperm(n, device=self.device)
            extra = steps * batch - n
            if extra:
                order = torch.cat((order, order[:extra]))
            order = order.view(steps, batch)

            schedule = np.empty((steps, 4), dtype=np.float32)
            for step in range(steps):
                p = progress + progress_step * step / steps
                schedule[step] = self._schedule(
                    p, epoch, step, steps, target_epochs, base_lr
                )

            device_controls = torch.as_tensor(
                np.ascontiguousarray(schedule[:, 1:]),
                device=self.device,
            )

            for step in range(steps):
                p = progress + progress_step * step / steps
                lr = float(schedule[step, 0])
                for group in optimizer.param_groups:
                    group["lr"] = lr

                static_idx.copy_(order[step])
                controls.copy_(device_controls[step])

                if self.cuda and graph is None and update >= 6:
                    self._sync()
                    stream.wait_stream(torch.cuda.current_stream(self.device))
                    optimizer.zero_grad(set_to_none=True)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        forward_backward()
                    graph.replay()
                elif graph is not None:
                    graph.replay()
                else:
                    optimizer.zero_grad(set_to_none=True)
                    if self.cuda:
                        stream.wait_stream(torch.cuda.current_stream(self.device))
                        with torch.cuda.stream(stream):
                            forward_backward()
                        torch.cuda.current_stream(self.device).wait_stream(stream)
                    else:
                        forward_backward()

                optimizer.step()
                update += 1

                if update % 4 == 0:
                    self._update_ema(
                        ema_params,
                        params,
                        ema_buffers,
                        buffers,
                        update,
                        p,
                    )

                if step % 32 == 31:
                    if deadline - time.monotonic() < 15.0:
                        self._sync()
                        if time.monotonic() >= deadline - 1.0:
                            result = ema if update >= 4 else net.eval()
                            return result, epoch, epoch_estimate, progress

            self._sync()
            elapsed = time.monotonic() - epoch_start

            if epoch > 0:
                durations.append(elapsed)
                epoch_estimate = float(np.median(durations[-10:]))
            elif epoch_estimate is None:
                epoch_estimate = elapsed

            epoch += 1
            progress = min(1.0, progress + progress_step)

        if update < 4:
            return net.eval(), epoch, epoch_estimate, progress

        return ema.eval(), epoch, epoch_estimate, progress

    @torch.no_grad()
    def _refresh_bn(self, model, images, deadline):
        bns = [
            module
            for module in model.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        model.eval()

        for module in bns:
            module.reset_running_stats()
            module.momentum = None
            module.train()

        count = min(12288, len(images))
        order = torch.randperm(len(images), device=self.device)[:count]

        for index, idx in enumerate(order.split(self.batch)):
            if idx.numel() < 2:
                continue

            x = images[idx]
            flip = torch.rand(
                (len(idx), 1, 1, 1), device=self.device
            ) < 0.5
            x = torch.where(flip, x.flip(3), x)
            x = ((x - self.mean) / self.std).contiguous(
                memory_format=torch.channels_last
            )

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.cuda,
                cache_enabled=False,
            ):
                model(x)

            if index % 8 == 7 and time.monotonic() >= deadline:
                break

        for module in bns:
            module.momentum = 0.1

        model.eval()
        self._sync()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4125.0

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.cuda = self.device.type == "cuda"
        self.batch = 256 if self.cuda else 64

        self.models = []
        self.weights = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))

        if self.cuda:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)

        if len(self.classes) == 1:
            return self

        raw = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device,
        )
        images = raw.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        images = images.contiguous(memory_format=torch.channels_last)
        del raw

        self.mean = images.mean((0, 2, 3), keepdim=True)
        self.std = images.std((0, 2, 3), keepdim=True).clamp_min_(1e-4)

        labels = F.one_hot(
            torch.as_tensor(inverse, device=self.device, dtype=torch.long),
            num_classes=len(self.classes),
        ).float()

        estimate = None

        for variant in range(4):
            remaining = deadline - time.monotonic()

            if variant > 0:
                if estimate is None or remaining < 155 * estimate + 12.0:
                    break

            model, epochs, measured, progress = self._train_network(
                images,
                labels,
                int(seed) + 104729 * variant,
                variant,
                deadline,
                estimate,
            )

            if measured is not None:
                estimate = measured

            if variant > 0 and (epochs < 90 or progress < 0.82):
                del model
                break

            self._sync()

            if time.monotonic() < start + 4150.0:
                self._refresh_bn(model, images, start + 4165.0)

            model.requires_grad_(False)
            model.eval()

            if self.cuda:
                model.half()

            self.models.append(model)

            quality = min(1.0, max(0.35, epochs / 240.0))
            quality *= min(1.0, max(0.5, progress / 0.96))
            self.weights.append(quality)

            self._sync()

            if time.monotonic() >= deadline:
                break

        total_weight = sum(self.weights)
        self.weights = [weight / total_weight for weight in self.weights]

        self.infer_dtype = torch.float16 if self.cuda else torch.float32
        self.infer_mean = self.mean.to(self.infer_dtype)
        self.infer_inv_std = self.std.reciprocal().to(self.infer_dtype)

        del images, labels

        if self.cuda:
            self._prepare_graph()

        return self

    def _inference(self, raw):
        x = raw.permute(0, 3, 1, 2).to(self.infer_dtype)
        x = (x * (1.0 / 255.0) - self.infer_mean) * self.infer_inv_std
        n = x.shape[0]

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
            ),
            dim=0,
        )
        views = torch.cat((views, views.flip(3)), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)

        combined = None

        for model, weight in zip(self.models, self.weights):
            z = model(views).float().reshape(2, 9, n, -1)
            z = z.mean(dim=0)

            center = z[0]
            near = z[1:5].mean(dim=0)
            far = z[5:9].mean(dim=0)

            score = 0.54 * center + 0.34 * near + 0.12 * far
            score = score * weight
            combined = score if combined is None else combined + score

        return combined.argmax(dim=1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self._graph_input = torch.zeros(
            (1, 32, 32, 3),
            dtype=torch.uint8,
            device=self.device,
        )

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))

        with torch.cuda.stream(stream):
            for _ in range(5):
                self._inference(self._graph_input)

        torch.cuda.current_stream(self.device).wait_stream(stream)
        self._sync()

        graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(graph, stream=stream):
            self._graph_output = self._inference(self._graph_input)

        self._graph = graph

        for _ in range(3):
            self._graph.replay()

        self._sync()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)

        if X.ndim == 3:
            X = X[None]

        n = len(X)

        if n == 0:
            return np.empty(0, dtype=np.int64)

        if len(self.classes) == 1:
            return np.full(n, self.classes[0], dtype=np.int64)

        if self._graph is not None:
            if n == 1:
                raw = torch.from_numpy(np.ascontiguousarray(X))
                self._graph_input.copy_(raw, non_blocking=True)
                self._graph.replay()
                return self.classes[self._graph_output.cpu().numpy()]

            raw = torch.as_tensor(
                np.ascontiguousarray(X),
                dtype=torch.uint8,
                device=self.device,
            )
            results = torch.empty(n, dtype=torch.long, device=self.device)

            for i in range(n):
                self._graph_input.copy_(raw[i:i + 1])
                self._graph.replay()
                results[i:i + 1].copy_(self._graph_output)

            return self.classes[results.cpu().numpy()]

        results = np.empty(n, dtype=np.int64)

        for i in range(n):
            raw = torch.as_tensor(
                np.ascontiguousarray(X[i:i + 1]),
                device=self.device,
                dtype=torch.uint8,
            )
            results[i] = self._inference(raw).item()

        return self.classes[results]
