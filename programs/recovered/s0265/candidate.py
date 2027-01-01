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
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        z = x.mean((2, 3))
        z = self.expand(F.silu(self.reduce(z)))
        return x * (2.0 * z.sigmoid()).view(x.shape[0], -1, 1, 1)


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, se):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.se = _SE(cout) if se else nn.Identity()
        self.drop = drop

    def forward(self, x):
        z = F.silu(self.bn1(x), inplace=True)
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z), inplace=True))
        z = self.se(z)
        if self.training and self.drop:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ).lt(keep).to(z.dtype)
            z = z * (mask / keep)
        return residual + z


class _WideResNet(nn.Module):
    def __init__(self, classes, widths, depths, drop, se_mode):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        cin = 32
        total = sum(depths)
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                probability = drop * len(layers) / max(1, total - 1)
                use_se = (
                    (se_mode == 1 and stage >= 1 and j % 2 == 1)
                    or (se_mode == 2 and stage >= 2)
                )
                layers.append(
                    _WideBlock(cin, cout, stride, probability, use_se)
                )
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        x = self.layers(self.stem(x))
        x = F.silu(self.bn(x), inplace=True)
        return self.head(x.mean((2, 3)))


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self.weights = []
        self._graph = None

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _initialize_augmentation(self):
        d = self.device
        axis = torch.arange(32, device=d, dtype=torch.float32)
        self._xx = axis.view(1, 1, 32) - 15.5
        self._yy = axis.view(1, 32, 1) - 15.5
        self._col = axis.view(1, 1, 32)
        self._row = axis.view(1, 32, 1)
        self._gray = torch.tensor(
            [0.299, 0.587, 0.114], device=d
        ).view(1, 3, 1, 1)

    def _geometry(self, x, strength, variant):
        n = x.shape[0]
        r = torch.rand((11, n, 1, 1), device=self.device)
        dx = torch.floor(r[0] * 9) - 4
        dy = torch.floor(r[1] * 9) - 4
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        choice = r[3]
        angle = (
            (r[4] * 2 - 1) * ((0.47 if variant == 1 else 0.42) * strength)
            * (choice < 0.18)
        )
        shear_x = (
            (r[5] * 2 - 1) * (0.29 * strength)
            * ((choice >= 0.18) & (choice < 0.27))
        )
        shear_y = (
            (r[6] * 2 - 1) * (0.29 * strength)
            * ((choice >= 0.27) & (choice < 0.36))
        )
        scale = 1.0 + (
            (r[7] * 2 - 1) * (0.15 * strength)
            * ((choice >= 0.36) & (choice < 0.48))
        )
        extra = (choice >= 0.48) & (choice < 0.55)
        dx = dx + torch.round((r[8] * 2 - 1) * 5 * strength) * extra
        dy = dy + torch.round((r[9] * 2 - 1) * 5 * strength) * extra

        aspect = 1.0 + (
            (r[10] * 2 - 1) * (0.10 * strength)
            * ((choice >= 0.36) & (choice < 0.48))
        )
        c = angle.cos() * scale
        s = angle.sin() * scale
        gx = (
            c * aspect * self._xx + (shear_x - s) * self._yy
        ) * flip + dx
        gy = (s + shear_y) * self._xx + c / aspect * self._yy + dy
        grid = torch.stack((gx, gy), dim=-1).mul_(1.0 / 15.5)
        return F.grid_sample(
            x, grid, mode="bilinear", padding_mode="reflection",
            align_corners=True
        )

    def _equalize(self, x):
        n = x.shape[0]
        values = (x.clamp(0, 1) * 255.0).round().long().reshape(n * 3, -1)
        hist = torch.zeros(
            (n * 3, 256), dtype=torch.int32, device=x.device
        )
        hist.scatter_add_(
            1, values, torch.ones_like(values, dtype=torch.int32)
        )
        cdf = hist.cumsum(1, dtype=torch.int32)
        first = torch.where(hist > 0, cdf, 1025).amin(1, keepdim=True)
        span = 1024 - first
        table = (cdf - first).float() / span.clamp_min(1).float()
        result = table.gather(1, values).reshape_as(x)
        return torch.where(
            (span > 0).reshape(n, 3, 1, 1), result, x
        )

    def _photometric(self, x, strength, variant):
        n = x.shape[0]
        r = torch.rand((10, n, 1, 1, 1), device=self.device)
        op = r[0]
        magnitude = (0.25 + 0.75 * r[1]) * strength
        sign = torch.where(r[2] < 0.5, -1.0, 1.0)
        delta = magnitude * sign
        gray = (x * self._gray).sum(1, keepdim=True)
        avg = gray.mean((2, 3), keepdim=True)

        x = torch.where(op < 0.14, x * (1.0 + 0.68 * delta), x)
        x = torch.where(
            (op >= 0.14) & (op < 0.28),
            avg + (x - avg) * (1.0 + 0.78 * delta),
            x
        )
        x = torch.where(
            (op >= 0.28) & (op < 0.43),
            gray + (x - gray) * (1.0 + 0.92 * delta),
            x
        )

        lo = x.amin((2, 3), keepdim=True)
        hi = x.amax((2, 3), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.04)
        x = torch.where(
            (op >= 0.43) & (op < 0.53),
            torch.lerp(x, auto, magnitude),
            x
        )

        threshold = 1.0 - 0.68 * magnitude
        solar = torch.where(x >= threshold, 1.0 - x, x)
        x = torch.where(
            (op >= 0.53) & (op < 0.60), solar, x
        )
        levels = torch.where(
            r[3] < 0.33, 7.0, torch.where(r[3] < 0.66, 15.0, 31.0)
        )
        poster = torch.round(x * levels) / levels
        x = torch.where(
            (op >= 0.60) & (op < 0.66), poster, x
        )

        blur = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        x = torch.where(
            (op >= 0.66) & (op < 0.76),
            x + (x - blur) * (1.35 * delta),
            x
        )
        x = torch.where(
            (op >= 0.76) & (op < 0.795), gray, x
        )
        x = torch.where(
            (op >= 0.795) & (op < 0.81), 1.0 - x, x
        )

        if variant != 0:
            equalized = self._equalize(x)
            x = torch.where(
                (op >= 0.81) & (op < 0.91),
                torch.lerp(x, equalized, magnitude),
                x
            )

        brightness = (r[4] - 0.5) * (0.18 * strength)
        contrast = 1.0 + (r[5] - 0.5) * (0.30 * strength)
        x = torch.where(
            r[6] < 0.52,
            (x - 0.5) * contrast + 0.5 + brightness,
            x
        )
        color = (r[7] - 0.5) * (0.46 * strength)
        x = torch.where(
            r[8] < 0.24, x + (x - gray) * color, x
        )
        if variant == 2:
            channel_shift = torch.rand(
                (n, 3, 1, 1), device=x.device
            ).sub_(0.5).mul_(0.10 * strength)
            x = torch.where(r[9] < 0.30, x + channel_shift, x)

        return x.clamp_(0.0, 1.0)

    def _augment(self, images, labels, progress, variant):
        strength = min(1.0, 0.60 + progress * 4.5)
        taper = min(1.0, max(0.0, (progress - 0.88) / 0.12))
        strength *= 1.0 - 0.36 * taper

        x = self._geometry(images, strength, variant)
        x = self._photometric(x, strength, variant)
        x = (x - self.mean) * self.invstd

        n = x.shape[0]
        d = x.device
        mixing = min(1.0, max(0.0, (0.94 - progress) / 0.14))
        mixing *= min(1.0, 0.55 + 5.0 * progress)
        cutmix_prob = (0.39, 0.29, 0.36)[variant] * mixing
        mixup_prob = (0.08, 0.15, 0.10)[variant] * mixing

        r = torch.rand((9, n, 1, 1), device=d)
        choice = r[0]
        cutmix = choice < cutmix_prob
        mixup = (choice >= cutmix_prob) & (
            choice < cutmix_prob + mixup_prob
        )
        plain = choice >= cutmix_prob + mixup_prob

        side = (32.0 * r[1].sqrt()).round().clamp_min_(1)
        cx = (32.0 * r[2]).floor()
        cy = (32.0 * r[3]).floor()
        x0 = cx - (side * 0.5).floor()
        y0 = cy - (side * 0.5).floor()
        patch = (
            (self._col >= x0) & (self._col < x0 + side)
            & (self._row >= y0) & (self._row < y0 + side)
            & cutmix
        )

        alpha = (0.28, 0.35, 0.25)[variant]
        a = r[4].clamp_min(1e-6).pow(1.0 / alpha)
        b = r[5].clamp_min(1e-6).pow(1.0 / alpha)
        fraction = a / (a + b)
        fraction = torch.minimum(fraction, 1.0 - fraction)
        fraction = fraction * mixup

        partner = x.flip(0)
        x = torch.lerp(x, partner, fraction.unsqueeze(1))
        x = torch.where(patch.unsqueeze(1), partner, x)
        amount = patch.float().mean((1, 2)) + fraction.flatten()
        y = torch.lerp(labels, labels.flip(0), amount[:, None])

        size = (16, 14, 16)[variant]
        size = (size - 2 + (r[6] * 5).floor()).clamp_min(1)
        erase_x = (32.0 * r[7]).floor() - (size * 0.5).floor()
        erase_y = (32.0 * r[8]).floor() - (size * 0.5).floor()
        erase_prob = 0.92 * (1.0 - 0.52 * taper)
        enabled = plain & (
            torch.rand((n, 1, 1), device=d) < erase_prob
        )
        erase = (
            (self._col >= erase_x) & (self._col < erase_x + size)
            & (self._row >= erase_y) & (self._row < erase_y + size)
            & enabled
        )
        x.masked_fill_(erase.unsqueeze(1), 0.0)
        return x.contiguous(memory_format=torch.channels_last), y

    @staticmethod
    def _ema_tensors(net):
        return [
            t.detach() for t in net.state_dict().values()
            if t.is_floating_point()
        ]

    @staticmethod
    def _architecture(variant, compact):
        if variant == 0:
            if compact:
                return (80, 192, 384), (4, 4, 4), 0.065, 1
            return (96, 224, 448), (4, 4, 4), 0.075, 1
        if variant == 1:
            if compact:
                return (64, 144, 288, 448), (2, 3, 4, 2), 0.065, 2
            return (64, 160, 320, 512), (2, 4, 4, 2), 0.085, 2
        if compact:
            return (80, 160, 320), (4, 4, 4), 0.055, 0
        return (112, 224, 448), (4, 4, 4), 0.070, 0

    def _train_model(
        self, images, targets, seed, variant, compact,
        desired_epochs, deadline, estimated_epoch=None
    ):
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"
        n = len(images)
        batch_size = min(256 if cuda else 128, n)
        steps = (n + batch_size - 1) // batch_size

        if cuda:
            widths, depths, drop, se_mode = self._architecture(
                variant, compact
            )
        else:
            widths, depths, drop, se_mode = (
                (32, 64, 128), (2, 2, 2), 0.03, 0
            )

        net = _WideResNet(
            len(self.classes), widths, depths, drop, se_mode
        ).to(self.device, memory_format=torch.channels_last)

        ema = _WideResNet(
            len(self.classes), widths, depths, 0.0, se_mode
        ).to(self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        source = self._ema_tensors(net)
        shadow = self._ema_tensors(ema)

        decay = []
        no_decay = []
        for p in net.parameters():
            (decay if p.ndim > 1 else no_decay).append(p)

        max_lr = (0.17 if variant != 1 else 0.16) * batch_size / 256.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=max_lr, momentum=0.9, nesterov=True,
            fused=True if cuda else None
        )

        train_graph = None
        static_x = None
        static_y = None
        graph_stream = None
        if cuda:
            static_x = torch.empty(
                (batch_size, 3, 32, 32),
                device=self.device,
                dtype=torch.float32,
                memory_format=torch.channels_last
            )
            static_y = torch.empty(
                (batch_size, len(self.classes)),
                device=self.device,
                dtype=torch.float32
            )
            graph_stream = torch.cuda.Stream(device=self.device)

        def forward_backward(x, y):
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=cuda,
                cache_enabled=False
            ):
                logits = net(x)
                loss = F.cross_entropy(logits.float(), y)
            loss.backward()

        epoch = 0
        update = 0
        ema_updates = 0
        epoch_times = []
        planned_epochs = desired_epochs
        if estimated_epoch is not None:
            planned_epochs = min(
                desired_epochs,
                max(1, int(
                    (deadline - time.monotonic()) / (estimated_epoch * 1.04)
                ))
            )

        progress_floor = 0.0
        self._sync()

        while epoch < planned_epochs:
            epoch_start = time.monotonic()
            if epoch_start >= deadline - 3.0:
                break

            if epoch_times:
                recent = float(np.median(epoch_times[-8:]))
                remaining = deadline - epoch_start
                if remaining < recent * 1.04 + 2.0:
                    break
                if epoch >= 2:
                    available = max(
                        1, int((remaining - 2.0) / (recent * 1.025))
                    )
                    planned_epochs = min(desired_epochs, epoch + available)

            order = torch.randperm(n, device=self.device)
            extra = steps * batch_size - n
            if extra:
                order = torch.cat((order, order[:extra]))

            epoch_progress = max(
                progress_floor, epoch / max(1, planned_epochs)
            )
            end_progress = min(
                1.0,
                max(epoch_progress, (epoch + 1) / max(1, planned_epochs))
            )
            interrupted = False

            for step, idx in enumerate(order.split(batch_size)):
                if step and step % 32 == 0:
                    self._sync()
                    if time.monotonic() >= deadline - 3.0:
                        interrupted = True
                        break

                progress = epoch_progress + (
                    end_progress - epoch_progress
                ) * step / steps
                warmup_epochs = min(
                    5.0, max(1.0, planned_epochs * 0.055)
                )
                position = epoch + step / steps
                if position < warmup_epochs:
                    lr = max_lr * (
                        0.08 + 0.92 * position / warmup_epochs
                    )
                else:
                    warm_fraction = warmup_epochs / max(1, planned_epochs)
                    phase = (progress - warm_fraction) / max(
                        1e-8, 1.0 - warm_fraction
                    )
                    phase = min(1.0, max(0.0, phase))
                    lr = max_lr * (
                        0.002 + 0.998 * 0.5
                        * (1.0 + math.cos(math.pi * phase))
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                x, y = self._augment(
                    images[idx], targets[idx], progress, variant
                )

                if cuda and update >= 6:
                    static_x.copy_(x)
                    static_y.copy_(y)
                    if train_graph is None:
                        optimizer.zero_grad(set_to_none=True)
                        self._sync()
                        train_graph = torch.cuda.CUDAGraph()
                        graph_stream.wait_stream(
                            torch.cuda.current_stream(self.device)
                        )
                        with torch.cuda.graph(
                            train_graph, stream=graph_stream
                        ):
                            forward_backward(static_x, static_y)
                        torch.cuda.current_stream(self.device).wait_stream(
                            graph_stream
                        )
                    train_graph.replay()
                else:
                    optimizer.zero_grad(set_to_none=True)
                    forward_backward(x, y)

                optimizer.step()
                update += 1

                if update % 4 == 0:
                    ema_updates += 1
                    ema_decay = min(
                        0.984,
                        (1.0 + ema_updates) / (10.0 + ema_updates)
                    )
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            shadow, source, 1.0 - ema_decay
                        )

            self._sync()
            duration = time.monotonic() - epoch_start
            if interrupted:
                break
            epoch_times.append(duration)
            progress_floor = end_progress
            epoch += 1

        if ema_updates == 0:
            ema.load_state_dict(net.state_dict())

        self._sync()
        optimizer.zero_grad(set_to_none=True)
        del train_graph, static_x, static_y, graph_stream
        del optimizer, source, shadow, net

        ema.eval()
        if cuda:
            ema.to(dtype=torch.float16)
        self._sync()
        typical = (
            float(np.median(epoch_times[-8:])) if epoch_times else 0.0
        )
        return ema, epoch, typical

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4120.0
        seed = int(seed)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.models = []
        self.weights = []
        self._graph = None
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        images = images.contiguous(memory_format=torch.channels_last)
        self.mean = images.mean((0, 2, 3), keepdim=True)
        self.invstd = images.std(
            (0, 2, 3), correction=0, keepdim=True
        ).clamp_min_(1e-4).reciprocal_()
        self._initialize_augmentation()

        labels = torch.as_tensor(
            labels.reshape(-1), device=self.device, dtype=torch.long
        )
        one_hot = F.one_hot(labels, len(self.classes)).float()
        targets = one_hot * 0.965 + 0.035 / len(self.classes)

        desired = 285 if cuda else 100
        model, epochs, epoch_time = self._train_model(
            images, targets, seed, 0, False, desired, deadline
        )
        self.models.append(model)
        self.weights.append(1.0)

        if cuda and epoch_time > 0 and epochs >= 100:
            base_time = epoch_time
            for variant in (1, 2):
                remaining = deadline - time.monotonic()
                if remaining < 85.0 * base_time * 0.48:
                    break

                if variant == 1:
                    compact = remaining < 150.0 * base_time * 0.76
                    estimate = base_time * (0.57 if compact else 0.77)
                    target_epochs = 260
                    smoothing = 0.025
                else:
                    compact = remaining < 155.0 * base_time
                    estimate = base_time * (0.61 if compact else 1.03)
                    target_epochs = 240
                    smoothing = 0.04

                possible = int(remaining / (estimate * 1.04))
                if possible < 85:
                    break
                desired = min(target_epochs, possible)
                targets = (
                    one_hot * (1.0 - smoothing)
                    + smoothing / len(self.classes)
                )
                next_model, trained, actual_time = self._train_model(
                    images, targets, seed + 1009 * variant,
                    variant, compact, desired, deadline, estimate
                )
                if trained < 75:
                    del next_model
                    break

                self.models.append(next_model)
                weight = min(1.0, 0.62 + trained / 600.0)
                if compact:
                    weight *= 0.93
                self.weights.append(weight)

                if actual_time > 0 and variant == 1:
                    ratio = 0.57 if compact else 0.77
                    base_time = 0.6 * base_time + 0.4 * actual_time / ratio

        del images, targets, labels, one_hot
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]
        self._prepare_inference()
        return self

    def _forward_one(self, image):
        x = image.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) * self.invstd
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
        views = views.to(
            dtype=self._infer_dtype, memory_format=torch.channels_last
        )

        result = None
        for model, weight in zip(self.models, self.weights):
            logits = model(views).float()
            logits = (logits[:9] + logits[9:]) * 0.5
            logits = (
                logits[0] * 0.48
                + logits[1:5].sum(0) * 0.08
                + logits[5:9].sum(0) * 0.05
            )
            logits = logits * weight
            result = logits if result is None else result + logits
        return result.argmax(dim=0)

    @torch.no_grad()
    def _prepare_inference(self):
        cuda = self.device.type == "cuda"
        self._infer_dtype = torch.float16 if cuda else torch.float32
        self._input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self._graph = None
        if cuda:
            torch.backends.cudnn.benchmark = False
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(5):
                    self._output = self._forward_one(self._input)
            stream.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self._output = self._forward_one(self._input)
            self._graph.replay()
            self._sync()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if n == 1:
            image = torch.from_numpy(np.ascontiguousarray(X))
            self._input.copy_(image)
            if self._graph is not None:
                self._graph.replay()
                index = self._output.item()
            else:
                index = self._forward_one(self._input).item()
            return self.classes[np.array([index], dtype=np.int64)]

        indices = np.empty(n, dtype=np.int64)
        for start in range(0, n, 256):
            end = min(n, start + 256)
            images = torch.as_tensor(
                np.ascontiguousarray(X[start:end]), device=self.device
            )
            out = torch.empty(
                end - start, dtype=torch.long, device=self.device
            )
            for j in range(end - start):
                if self._graph is not None:
                    self._input.copy_(images[j:j + 1])
                    self._graph.replay()
                    out[j].copy_(self._output)
                else:
                    out[j] = self._forward_one(images[j:j + 1])
            indices[start:end] = out.cpu().numpy()
        return self.classes[indices]
