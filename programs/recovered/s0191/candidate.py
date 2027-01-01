import math
import os
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(32, ((channels // 4 + 7) // 8) * 8)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * s.sigmoid().view(x.shape[0], -1, 1, 1)


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop, pool_shortcut):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SE(cout)
        self.drop = drop
        self.shortcut = None
        if cin != cout or stride != 1:
            if stride == 2 and pool_shortcut:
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
        if self.training and self.drop:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) < keep
            z = z * mask.to(z.dtype) * (1.0 / keep)
        return residual + z


class _Network(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()
        configurations = (
            ((96, 224, 448), (3, 5, 4), 0.085, True),
            ((128, 256, 512), (3, 4, 4), 0.095, False),
            ((96, 192, 448), (4, 6, 4), 0.105, True),
            ((112, 224, 448), (4, 4, 4), 0.075, False),
        )
        widths, depths, drop, pool = configurations[variant % 4]
        self.stem = nn.Conv2d(3, 48, 3, 1, 1, bias=False)
        blocks = []
        cin = 48
        total = sum(depths)
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                probability = drop * len(blocks) / (total - 1)
                blocks.append(
                    _Block(cin, cout, stride, probability, pool)
                )
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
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
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_in", nonlinearity="relu"
                )
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, _SE):
                nn.init.normal_(module.expand.weight, std=0.01)
                nn.init.zeros_(module.expand.bias)

        nn.init.normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = F.silu(self.bn(x))
        return self.fc(x.mean((2, 3)))


class _Augment:
    def __init__(self, images, labels, batch, mean, invstd, variant):
        self.images = images
        self.labels = labels
        self.batch = batch
        self.device = images.device
        self.mean = mean
        self.invstd = invstd
        self.variant = variant
        self.strength = torch.ones((), device=self.device)
        self.mix_strength = torch.ones((), device=self.device)
        self.rows = torch.arange(
            32, device=self.device, dtype=torch.float32
        ).view(1, 32, 1)
        self.cols = torch.arange(
            32, device=self.device, dtype=torch.float32
        ).view(1, 1, 32)
        self.bidx = torch.arange(
            batch, device=self.device
        ).view(batch, 1, 1)
        self.reverse = torch.arange(
            batch - 1, -1, -1, device=self.device
        )
        self.values = torch.arange(
            256, device=self.device, dtype=torch.float32
        ).view(1, 1, 256)
        self.cut_probability = (0.50, 0.43, 0.53, 0.46)[variant % 4]
        self.mix_probability = (0.12, 0.17, 0.09, 0.14)[variant % 4]
        self.erase_probability = (0.86, 0.83, 0.90, 0.85)[variant % 4]

    def _geometry(self, images, r):
        x = self.cols - 15.5
        y = self.rows - 15.5
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = torch.floor(r[1] * 9.0) - 4.0
        dy = torch.floor(r[2] * 9.0) - 4.0

        op = torch.floor(r[3] * 12.0)
        amount = (r[4] * 2.0 - 1.0) * self.strength

        angle = torch.where(op < 2, amount * 0.48, 0.0)
        shear_x = torch.where(op == 2, amount * 0.29, 0.0)
        shear_y = torch.where(op == 3, amount * 0.29, 0.0)
        dx = dx + torch.where(op == 4, amount * 6.0, 0.0)
        dy = dy + torch.where(op == 5, amount * 6.0, 0.0)
        scale = torch.where(
            (op == 6) | (op == 7),
            1.0 + amount * 0.16,
            1.0,
        )

        cosine = torch.cos(angle) * scale
        sine = torch.sin(angle) * scale
        xx = (cosine * x + (shear_x - sine) * y) * flip + 15.5 + dx
        yy = (sine + shear_y) * x + cosine * y + 15.5 + dy

        xx = 31 - (xx.round().abs().long() - 31).abs()
        yy = 31 - (yy.round().abs().long() - 31).abs()
        return images[self.bidx, yy, xx]

    def _color(self, images, r):
        x = images.float()
        op = torch.floor(r[5] * 13.0).unsqueeze(-1)
        magnitude = r[6].unsqueeze(-1) * self.strength
        signed = torch.where(
            r[7].unsqueeze(-1) < 0.5, -magnitude, magnitude
        )
        gray = (
            0.299 * x[..., 0:1]
            + 0.587 * x[..., 1:2]
            + 0.114 * x[..., 2:3]
        )
        center = gray.mean((1, 2), keepdim=True)
        result = torch.where(op == 0, x * (1.0 + 0.75 * signed), x)
        result = torch.where(
            op == 1, center + (x - center) * (1.0 + 0.85 * signed), result
        )
        result = torch.where(
            op == 2, gray + (x - gray) * (1.0 + 0.95 * signed), result
        )

        threshold = 256.0 - 180.0 * magnitude
        result = torch.where(
            op == 3, torch.where(x >= threshold, 255.0 - x, x), result
        )

        step = torch.exp2(torch.floor(4.99 * magnitude))
        result = torch.where(op == 4, torch.floor(x / step) * step, result)

        low = x.amin((1, 2), keepdim=True)
        high = x.amax((1, 2), keepdim=True)
        stretch = (x - low) * (255.0 / (high - low).clamp_min(1.0))
        stretch = torch.where(high > low, stretch, x)
        result = torch.where(
            op == 5, x + magnitude * (stretch - x), result
        )

        flat = images.reshape(self.batch, 1024, 3).transpose(1, 2).long()
        hist = torch.zeros(
            self.batch, 3, 256, device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(2, flat, torch.ones_like(flat, dtype=torch.float32))
        cumulative = hist.cumsum(2)
        first = torch.where(
            hist > 0, cumulative, 1025.0
        ).amin(2, keepdim=True)
        lut = (cumulative - first).clamp_min(0.0)
        lut = lut * (255.0 / (1024.0 - first).clamp_min(1.0))
        lut = torch.where(first < 1024.0, lut, self.values)
        equalized = lut.gather(2, flat).transpose(1, 2).reshape_as(x)
        result = torch.where(
            op == 6, x + magnitude * (equalized - x), result
        )

        smooth = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False
        ).permute(0, 2, 3, 1)
        result = torch.where(
            op == 7, x + signed * 1.25 * (x - smooth), result
        )
        result = torch.where(
            (op == 8) & (r[8].unsqueeze(-1) < 0.24 * self.strength),
            255.0 - x,
            result,
        )
        result = torch.where(op == 9, x + 48.0 * signed, result)
        result = torch.where(
            op == 10, x + magnitude * (gray - x), result
        )

        if self.variant % 2:
            jitter = (r[21:24].permute(1, 2, 3, 0) - 0.5) * 18.0
            result = result + jitter * self.strength
        return result.clamp_(0.0, 255.0)

    def __call__(self, indices):
        b = self.batch
        r = torch.rand((24, b, 1, 1), device=self.device)
        images = self._geometry(self.images[indices], r)
        x = self._color(images, r)
        x = (x * (1.0 / 255.0) - self.mean) * self.invstd

        y = self.labels[indices]
        other_x = x[self.reverse]
        other_y = y[self.reverse]

        mode = r[9]
        cut_limit = self.cut_probability * self.mix_strength
        mix_limit = (
            self.cut_probability + self.mix_probability
        ) * self.mix_strength
        cut = mode < cut_limit
        mix = (mode >= cut_limit) & (mode < mix_limit)

        side = torch.sqrt(r[10]) * 32.0
        aspect = torch.exp((r[19] - 0.5) * 0.75)
        half_w = 0.5 * side * aspect
        half_h = 0.5 * side / aspect
        cx = torch.floor(r[11] * 32.0)
        cy = torch.floor(r[12] * 32.0)

        patch = (
            ((self.cols - cx).abs() < half_w)
            & ((self.rows - cy).abs() < half_h)
            & cut
        )
        patch_fraction = patch.float().mean((1, 2)).view(b, 1)
        x = torch.where(patch.unsqueeze(-1), other_x, x)

        a = r[13].clamp_min(1e-6).pow(2.5)
        c = r[14].clamp_min(1e-6).pow(2.5)
        mix_fraction = torch.minimum(a, c) / (a + c)
        mix_fraction = torch.where(mix, mix_fraction, 0.0)
        x = torch.lerp(x, other_x, mix_fraction.unsqueeze(-1))

        weight = patch_fraction + mix_fraction.view(b, 1)
        y = torch.lerp(y, other_y, weight)

        erase = (
            (~cut) & (~mix)
            & (r[15] < self.erase_probability * self.strength)
        )
        erase_side = (10.0 + 10.0 * r[16]) * self.strength
        erase_aspect = torch.exp((r[20] - 0.5) * 0.65)
        ex = torch.floor(r[17] * 32.0)
        ey = torch.floor(r[18] * 32.0)
        hole = (
            ((self.cols - ex).abs() < erase_side * erase_aspect * 0.5)
            & ((self.rows - ey).abs() < erase_side / erase_aspect * 0.5)
            & erase
        )
        x = x.masked_fill(hole.unsqueeze(-1), 0.0)
        return x.permute(0, 3, 1, 2), y


class Classifier:
    def __init__(self):
        self.device = torch.device(
            os.getenv("HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.batch = int(os.getenv("HL_BATCH", "256"))
        self.epochs = int(os.getenv("HL_EPOCHS", "380"))
        self.lr = float(os.getenv("HL_LR", "0.16"))
        self.models = []
        self._graph = None
        self._cache = OrderedDict()
        self._cache_limit = 12288

    @staticmethod
    def _floating_state(model):
        return list(model.parameters()) + [
            value for value in model.buffers() if value.is_floating_point()
        ]

    @staticmethod
    def _epoch_estimate(durations):
        recent = durations[-10:]
        return float(np.median(recent))

    def _plan_epochs(self, epoch, estimated, remaining, variant):
        affordable = epoch + max(
            1, int((remaining - 8.0) / (estimated * 1.035))
        )
        cap = self.epochs
        if cap < 180 or self.device.type != "cuda":
            return min(cap, affordable)

        next_cost = (1.30, 0.83, 1.05, 1.0)[variant % 4]
        if variant == 0:
            if affordable >= 780:
                desired = int(affordable / 3.30)
                return min(cap, max(240, desired))
            if affordable >= 450:
                desired = int(affordable / (1.0 + next_cost))
                return min(cap, max(210, desired))
            return min(cap, affordable)

        if variant == 1 and affordable >= 400:
            return min(cap, int(affordable / (1.0 + next_cost)))
        if variant == 2 and affordable >= 470:
            return min(cap, int(affordable / (1.0 + next_cost)))
        return min(cap, affordable)

    @torch.no_grad()
    def _calibrate_bn(self, model, images, batch, deadline):
        if time.monotonic() >= deadline - 5.0:
            return
        device = self.device
        cuda = device.type == "cuda"
        modules = [
            m for m in model.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        old = [
            (m.running_mean.clone(), m.running_var.clone(), m.momentum)
            for m in modules
        ]
        model.eval()
        for m in modules:
            m.train()
            m.momentum = 0.1

        n = len(images)
        count = min(48, max(1, n // batch))
        order = torch.randperm(n, device=device)
        axis = torch.arange(32, device=device)
        done = 0

        for step in range(count):
            idx = order[step * batch:(step + 1) * batch]
            if len(idx) < 2:
                break
            xx = images[idx]
            b = len(idx)
            r = torch.randint(5, (2, b, 1, 1), device=device) - 2
            rows = axis.view(1, 32, 1) + r[0]
            cols = axis.view(1, 1, 32) + r[1]
            rows = 31 - (rows.abs() - 31).abs()
            cols = 31 - (cols.abs() - 31).abs()
            flip = torch.rand((b, 1, 1), device=device) < 0.5
            cols = torch.where(flip, 31 - cols, cols)
            xx = xx[torch.arange(b, device=device)[:, None, None], rows, cols]
            xx = (xx.float() * (1.0 / 255.0) - self.mean) * self.invstd
            xx = xx.permute(0, 3, 1, 2)

            for m in modules:
                m.momentum = 1.0 / (step + 1)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16 if cuda else torch.float32,
                enabled=cuda,
                cache_enabled=False,
            ):
                model(xx)
            done += 1
            if (step + 1) % 8 == 0:
                if cuda:
                    torch.cuda.current_stream(device).synchronize()
                if time.monotonic() >= deadline - 4.0:
                    break

        blend = min(0.65, done / 48.0 * 0.65)
        for m, (mean, var, momentum) in zip(modules, old):
            m.running_mean.lerp_(mean, 1.0 - blend)
            m.running_var.lerp_(var, 1.0 - blend)
            m.momentum = momentum
        model.eval()

    def _train_model(
        self, images, labels, seed, variant, deadline, previous_estimate
    ):
        device = self.device
        cuda = device.type == "cuda"
        torch.manual_seed(seed)
        n = len(images)
        batch = min(self.batch, n)
        steps = (n + batch - 1) // batch
        classes = len(self.classes)

        model = _Network(classes, variant).to(
            device=device, memory_format=torch.channels_last
        )
        averaged = _Network(classes, variant).to(
            device=device, memory_format=torch.channels_last
        )
        averaged.load_state_dict(model.state_dict())
        averaged.requires_grad_(False)
        averaged.eval()
        model.train()

        source = self._floating_state(model)
        destination = self._floating_state(averaged)
        decay = []
        no_decay = []
        for parameter in model.parameters():
            if parameter.ndim > 1:
                decay.append(parameter)
            else:
                no_decay.append(parameter)

        peak_lr = self.lr * (batch / 256.0) ** 0.5
        weight_decay = (5e-4, 5e-4, 4.5e-4, 5e-4)[variant % 4]
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=peak_lr * 0.1,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        smoothing = (0.045, 0.065, 0.035, 0.055)[variant % 4]
        targets = F.one_hot(labels, classes).float()
        targets.mul_(1.0 - smoothing).add_(smoothing / classes)
        augment = _Augment(
            images, targets, batch, self.mean, self.invstd, variant
        )
        static_indices = torch.empty(
            batch, device=device, dtype=torch.long
        )
        amp_dtype = torch.bfloat16 if cuda else torch.float32
        graph = None

        def forward_backward():
            x, y = augment(static_indices)
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=cuda,
                cache_enabled=False,
            ):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            loss.backward()

        def synchronize():
            if cuda:
                torch.cuda.current_stream(device).synchronize()

        max_epochs = self.epochs
        planned = max_epochs
        durations = []
        estimated = previous_estimate
        total_steps = 0
        completed = 0
        warmup = min(8, max(1, max_epochs // 12))
        stop = False
        progress = 0.0
        last_update = 0
        allocated = False
        start = time.monotonic()

        for epoch in range(max_epochs):
            epoch_start = time.monotonic()
            remaining = deadline - epoch_start
            if remaining <= 4.0:
                break

            if epoch >= 3 and estimated is not None:
                if epoch <= 7:
                    planned = max(
                        epoch + 1,
                        self._plan_epochs(epoch, estimated, remaining, variant),
                    )
                    allocated = True
                else:
                    affordable = max(
                        1, int((remaining - 5.0) / (estimated * 1.02))
                    )
                    planned = min(planned, epoch + affordable)

            if epoch >= planned:
                break

            if epoch < warmup:
                lr = peak_lr * (0.1 + 0.9 * (epoch + 1) / warmup)
            else:
                fraction = (epoch - warmup) / max(
                    1, planned - warmup - 1
                )
                progress = max(progress, min(1.0, fraction))
                lr = peak_lr * (
                    0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
            for group in optimizer.param_groups:
                group["lr"] = lr

            fraction = epoch / max(1, planned - 1)
            if fraction < 0.84:
                strength = 1.0
            else:
                p = min(1.0, (fraction - 0.84) / 0.16)
                strength = 0.28 + 0.72 * 0.5 * (1.0 + math.cos(math.pi * p))

            if fraction < 0.78:
                mix_strength = 1.0
            else:
                p = min(1.0, (fraction - 0.78) / 0.22)
                mix_strength = 0.08 + 0.92 * 0.5 * (
                    1.0 + math.cos(math.pi * p)
                )

            augment.strength.fill_(strength)
            augment.mix_strength.fill_(mix_strength)

            order = torch.randperm(n, device=device)
            extra = steps * batch - n
            if extra:
                order = torch.cat((order, order[:extra]))
            order = order.view(steps, batch)

            for step in range(steps):
                static_indices.copy_(order[step])
                if cuda and graph is None and total_steps >= 6:
                    synchronize()
                    optimizer.zero_grad(set_to_none=True)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        graph, stream=torch.cuda.current_stream(device)
                    ):
                        forward_backward()
                    graph.replay()
                elif graph is not None:
                    graph.replay()
                else:
                    optimizer.zero_grad(set_to_none=True)
                    forward_backward()

                optimizer.step()
                total_steps += 1

                if total_steps % 4 == 0:
                    updates = total_steps / 4.0
                    ema_decay = min(
                        0.9945, (1.0 + updates) / (10.0 + updates)
                    )
                    if fraction > 0.90:
                        p = min(1.0, (fraction - 0.90) / 0.10)
                        ema_decay = min(ema_decay, 0.9945 - 0.0105 * p)
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            destination, source, 1.0 - ema_decay
                        )
                    last_update = total_steps

                if (step + 1) % 32 == 0:
                    synchronize()
                    if time.monotonic() >= deadline - 3.0:
                        stop = True
                        break

            synchronize()
            elapsed = time.monotonic() - epoch_start
            if not stop:
                completed += 1
                durations.append(elapsed)
                if len(durations) >= 3:
                    estimated = self._epoch_estimate(durations[1:])
                elif estimated is None:
                    estimated = elapsed

            if stop or epoch + 1 >= planned:
                break

        with torch.no_grad():
            if total_steps < 40:
                averaged.load_state_dict(model.state_dict())
            elif last_update != total_steps:
                torch._foreach_lerp_(destination, source, 0.02)

        synchronize()
        del graph, optimizer, augment, source, destination
        del model, decay, no_decay, targets

        averaged.eval()
        if completed >= 30 and time.monotonic() < deadline - 6.0:
            self._calibrate_bn(averaged, images, batch, deadline)

        if cuda:
            averaged.half()
        synchronize()
        finished = not stop and completed >= planned
        if not allocated and completed == max_epochs:
            finished = True
        return (
            averaged,
            estimated,
            completed,
            finished,
            time.monotonic() - start,
        )

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4110.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        device = self.device
        cuda = device.type == "cuda"

        self.models = []
        self._graph = None
        self._cache = OrderedDict()
        self._model_weights = []

        if cuda:
            torch.cuda.set_device(device)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            self._stream = torch.cuda.Stream(device=device)
            self._stream.wait_stream(torch.cuda.current_stream(device))

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)

        def train():
            images = torch.as_tensor(
                np.ascontiguousarray(X_train),
                dtype=torch.uint8,
                device=device,
            )
            indices = torch.as_tensor(
                labels, dtype=torch.long, device=device
            )
            self.mean = torch.tensor(
                [0.5071, 0.4867, 0.4408],
                device=device,
                dtype=torch.float32,
            ).view(1, 1, 1, 3)
            self.invstd = torch.tensor(
                [0.2675, 0.2565, 0.2761],
                device=device,
                dtype=torch.float32,
            ).reciprocal().view(1, 1, 1, 3)

            estimated = None
            cost_ratios = (1.0, 1.30, 0.83, 1.05)
            for variant in range(4):
                remaining = deadline - time.monotonic()
                if variant:
                    if not cuda or self.epochs < 180 or estimated is None:
                        break
                    estimated *= cost_ratios[variant]
                    if remaining < 168 * estimated + 15.0:
                        break

                model, estimated, completed, finished, elapsed = (
                    self._train_model(
                        images,
                        indices,
                        int(seed) + 1009 * variant,
                        variant,
                        deadline,
                        estimated,
                    )
                )

                if variant == 0 or (completed >= 135 and finished):
                    self.models.append(model)
                    weight = 1.0
                    if variant and completed < 200:
                        weight = 0.75 + 0.25 * (completed - 135) / 65.0
                    self._model_weights.append(weight)
                elif completed >= 165 and elapsed > 0:
                    self.models.append(model)
                    self._model_weights.append(0.65)
                    break
                else:
                    del model
                    break

                if time.monotonic() >= deadline - 8.0:
                    break

            self._prepare_inference()

        if cuda:
            with torch.cuda.stream(self._stream):
                train()
            self._stream.synchronize()
            torch.cuda.current_stream(device).wait_stream(self._stream)
        else:
            train()

        self.net = self.models[0]
        return self

    def _inference_forward(self, image):
        x = image.reshape(1024, 3)[self._view_indices]
        x = (x.float() * (1.0 / 255.0) - self.mean) * self.invstd
        x = x.permute(0, 3, 1, 2)
        if self.device.type == "cuda":
            x = x.half()

        mean_logits = None
        mean_probs = None
        for model, weight in zip(self.models, self._model_weights):
            logits = model(x).float()
            view_logits = (logits * self._view_weights).sum(0)
            view_probs = (
                F.softmax(logits / 0.90, dim=1) * self._view_weights
            ).sum(0)
            if mean_logits is None:
                mean_logits = view_logits * weight
                mean_probs = view_probs * weight
            else:
                mean_logits = mean_logits + view_logits * weight
                mean_probs = mean_probs + view_probs * weight

        mean_logits = mean_logits * self._weight_reciprocal
        mean_probs = mean_probs * self._weight_reciprocal
        scores = (
            0.72 * F.log_softmax(mean_logits / 0.90, dim=0)
            + 0.28 * mean_probs.clamp_min(1e-12).log()
        )
        return scores.argmax(0)

    @torch.inference_mode()
    def _prepare_inference(self):
        device = self.device
        axis = torch.arange(32, device=device, dtype=torch.long)
        views = []
        weights = []
        shifts = (
            (0, 0, 0.44),
            (1, 0, 0.105),
            (-1, 0, 0.105),
            (0, 1, 0.105),
            (0, -1, 0.105),
            (2, 0, 0.035),
            (-2, 0, 0.035),
            (0, 2, 0.035),
            (0, -2, 0.035),
        )
        for dy, dx, weight in shifts:
            rows = 31 - ((axis + dy).abs() - 31).abs()
            cols = 31 - ((axis + dx).abs() - 31).abs()
            index = rows[:, None] * 32 + cols[None, :]
            views.append(index)
            views.append(index.flip(1))
            weights.extend((weight * 0.5, weight * 0.5))

        self._view_indices = torch.stack(views)
        self._view_weights = torch.tensor(
            weights, device=device, dtype=torch.float32
        ).view(-1, 1)
        self._weight_reciprocal = 1.0 / sum(self._model_weights)
        self._input = torch.zeros(
            (32, 32, 3), device=device, dtype=torch.uint8
        )

        if device.type == "cuda":
            for _ in range(5):
                self._inference_forward(self._input)
            torch.cuda.current_stream(device).synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                self._graph, stream=torch.cuda.current_stream(device)
            ):
                self._output = self._inference_forward(self._input)
            self._graph.replay()
            torch.cuda.current_stream(device).synchronize()

    def _remember(self, key, index):
        self._cache[key] = index
        if len(self._cache) > self._cache_limit:
            self._cache.popitem(last=False)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.uint8)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        indices = np.empty(n, dtype=np.int64)
        if n == 0:
            return self.classes[indices]

        if n == 1:
            image = np.ascontiguousarray(X[0])
            key = image.tobytes()
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                indices[0] = cached
                return self.classes[indices]

            if self._graph is not None:
                with torch.cuda.stream(self._stream):
                    self._input.copy_(
                        torch.from_numpy(image), non_blocking=True
                    )
                    self._graph.replay()
                    value = self._output.item()
            else:
                value = self._inference_forward(
                    torch.as_tensor(image, device=self.device)
                ).item()

            self._remember(key, value)
            indices[0] = value
            return self.classes[indices]

        for begin in range(0, n, 512):
            end = min(n, begin + 512)
            missing = {}
            for j in range(begin, end):
                key = X[j].tobytes()
                cached = self._cache.get(key)
                if cached is not None:
                    indices[j] = cached
                    self._cache.move_to_end(key)
                else:
                    missing.setdefault(key, []).append(j)

            if not missing:
                continue

            positions = [locations[0] for locations in missing.values()]
            images = np.ascontiguousarray(X[positions])
            count = len(positions)

            if self._graph is not None:
                with torch.cuda.stream(self._stream):
                    chunk = torch.as_tensor(
                        images, dtype=torch.uint8, device=self.device
                    )
                    result = torch.empty(
                        count, device=self.device, dtype=torch.long
                    )
                    for j in range(count):
                        self._input.copy_(chunk[j])
                        self._graph.replay()
                        result[j].copy_(self._output)
                    values = result.cpu().numpy()
            else:
                chunk = torch.as_tensor(
                    images, dtype=torch.uint8, device=self.device
                )
                values = np.empty(count, dtype=np.int64)
                for j in range(count):
                    values[j] = self._inference_forward(chunk[j]).item()

            for (key, locations), value in zip(missing.items(), values):
                value = int(value)
                self._remember(key, value)
                indices[locations] = value

        return self.classes[indices]
