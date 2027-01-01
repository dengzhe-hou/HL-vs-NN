import math
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SqueezeExcitation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(32, channels // 4)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        s = self.expand(F.silu(self.reduce(s)))
        return x * torch.sigmoid(s)


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, variant):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SqueezeExcitation(cout)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.drop = drop
        self.variant = variant

    def forward(self, x):
        z = F.silu(self.bn1(x))
        shortcut = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) < keep
            z = z * mask.to(z.dtype) * (1.0 / keep)
        return shortcut + z


class _WideResNet(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()
        if variant == 0:
            widths = (128, 256, 512)
            depths = (4, 4, 4)
            drop = 0.085
        elif variant == 1:
            widths = (96, 224, 448)
            depths = (4, 4, 5)
            drop = 0.105
        else:
            widths = (128, 256, 512)
            depths = (3, 4, 4)
            drop = 0.095

        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        blocks = []
        cin = 32
        count = sum(depths)
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                probability = drop * len(blocks) / (count - 1)
                blocks.append(
                    _WideBlock(cin, cout, stride, probability, variant)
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
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, _SqueezeExcitation):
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
    def __init__(self, images, labels, batch, mean, std, variant):
        self.images = images
        self.labels = labels
        self.batch = batch
        self.device = images.device
        self.mean = mean
        self.invstd = std.reciprocal()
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

        if variant == 0:
            self.cut_probability = 0.47
            self.mix_probability = 0.13
            self.erase_probability = 0.87
            self.angle = 0.48
        elif variant == 1:
            self.cut_probability = 0.55
            self.mix_probability = 0.09
            self.erase_probability = 0.90
            self.angle = 0.43
        else:
            self.cut_probability = 0.40
            self.mix_probability = 0.19
            self.erase_probability = 0.85
            self.angle = 0.50

    def _geometry(self, images, r):
        x = self.cols - 15.5
        y = self.rows - 15.5
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = torch.floor(r[1] * 9.0) - 4.0
        dy = torch.floor(r[2] * 9.0) - 4.0

        op = torch.floor(r[3] * 11.0)
        amount = (2.0 * r[4] - 1.0) * self.strength
        angle = torch.where(op < 2, amount * self.angle, 0.0)
        shear_x = torch.where(op == 2, amount * 0.29, 0.0)
        shear_y = torch.where(op == 3, amount * 0.29, 0.0)
        dx = dx + torch.where(op == 4, amount * 6.0, 0.0)
        dy = dy + torch.where(op == 5, amount * 6.0, 0.0)
        scale = torch.where(
            (op == 6) | (op == 7), 1.0 + amount * 0.17, 1.0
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
        op = torch.floor(r[5] * 12.0).unsqueeze(-1)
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

        threshold = 256.0 - 175.0 * magnitude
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
            op == 7, x + signed * 1.2 * (x - smooth), result
        )
        result = torch.where(
            (op == 8) & (r[8].unsqueeze(-1) < 0.22 * self.strength),
            255.0 - x,
            result,
        )
        result = torch.where(op == 9, x + 48.0 * signed, result)

        if self.variant == 1:
            delta = torch.cat(
                (r[19], r[20], r[21]), dim=2
            ).unsqueeze(1)
            delta = (delta - 0.5) * (28.0 * self.strength)
            result = torch.where(op == 10, x + delta, result)

        return result.clamp_(0.0, 255.0)

    def __call__(self, indices):
        b = self.batch
        r = torch.rand((23, b, 1, 1), device=self.device)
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
        cx = torch.floor(r[11] * 32.0)
        cy = torch.floor(r[12] * 32.0)

        if self.variant == 1:
            aspect = torch.exp((r[22] - 0.5) * 0.75)
            half_width = side * aspect * 0.5
            half_height = side / aspect * 0.5
        else:
            half_width = side * 0.5
            half_height = half_width

        patch = (
            ((self.cols - cx).abs() < half_width)
            & ((self.rows - cy).abs() < half_height)
            & cut
        )
        patch_fraction = patch.float().mean((1, 2)).view(b, 1)
        x = torch.where(patch.unsqueeze(-1), other_x, x)

        a = r[13].clamp_min(1e-6).pow(2.5)
        c = r[14].clamp_min(1e-6).pow(2.5)
        mix_fraction = torch.minimum(a, c) / (a + c)
        mix_fraction = torch.where(mix, mix_fraction, 0.0)
        x = torch.lerp(x, other_x, mix_fraction.unsqueeze(-1))
        y = torch.lerp(
            y, other_y, patch_fraction + mix_fraction.view(b, 1)
        )

        erase = (
            (~cut)
            & (~mix)
            & (r[15] < self.erase_probability * self.strength)
        )
        erase_side = (10.0 + 10.0 * r[16]) * self.strength
        ex = torch.floor(r[17] * 32.0)
        ey = torch.floor(r[18] * 32.0)
        hole = (
            ((self.cols - ex).abs() < erase_side * 0.5)
            & ((self.rows - ey).abs() < erase_side * 0.5)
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
        self.epochs = int(os.getenv("HL_EPOCHS", "360"))
        self.lr = float(os.getenv("HL_LR", "0.16"))
        self.models = []
        self.model_weights = []
        self._graph = None

    @staticmethod
    def _floating_state(model):
        return list(model.parameters()) + [
            value for value in model.buffers() if value.is_floating_point()
        ]

    @torch.no_grad()
    def _refresh_batchnorm(self, model, images, deadline, variant):
        device = self.device
        cuda = device.type == "cuda"
        if not cuda or time.monotonic() >= deadline - 8.0:
            return

        layers = [
            m for m in model.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        original = [
            (m.running_mean.clone(), m.running_var.clone(), m.momentum)
            for m in layers
        ]
        model.eval()
        for m in layers:
            m.reset_running_stats()
            m.train()
            m.momentum = None

        batch = min(256, len(images))
        count = min(48, len(images) // batch)
        order = torch.randperm(len(images), device=device)
        completed = 0

        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, cache_enabled=True
        ):
            for j in range(count):
                ids = order[j * batch:(j + 1) * batch]
                x = images[ids].float()
                if j % 2:
                    x = x.flip(2)
                x = (x * (1.0 / 255.0) - self.mean) / self.std
                model(x.permute(0, 3, 1, 2))
                completed += 1
                if completed % 8 == 0:
                    torch.cuda.current_stream(device).synchronize()
                    if time.monotonic() >= deadline - 5.0:
                        break

        blend = 0.72 if variant == 0 else 0.65
        if completed < 8:
            blend = 0.0

        for m, (old_mean, old_var, momentum) in zip(layers, original):
            m.running_mean.lerp_(old_mean, 1.0 - blend)
            m.running_var.lerp_(old_var, 1.0 - blend)
            m.momentum = momentum
            m.eval()
        model.eval()

    def _train_model(
        self, images, targets, seed, variant, deadline, previous_epoch_time
    ):
        device = self.device
        cuda = device.type == "cuda"
        torch.manual_seed(seed)
        n = len(images)
        batch = min(self.batch, n)
        steps = (n + batch - 1) // batch
        classes = len(self.classes)

        model = _WideResNet(classes, variant).to(
            device=device, memory_format=torch.channels_last
        )
        model.train()
        averaged = _WideResNet(classes, variant).to(
            device=device, memory_format=torch.channels_last
        )
        averaged.load_state_dict(model.state_dict())
        averaged.requires_grad_(False)
        averaged.eval()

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
        if variant == 1:
            peak_lr *= 0.95
        weight_decay = 5e-4 if variant != 1 else 4.5e-4

        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=peak_lr / 10.0,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        smoothing = (0.045, 0.035, 0.055)[variant]
        soft_targets = targets * (1.0 - smoothing) + smoothing / classes
        augment = _Augment(
            images, soft_targets, batch, self.mean, self.std, variant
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
        planned_epochs = max_epochs
        epoch_times = []
        estimated = previous_epoch_time
        total_steps = 0
        progress = 0.0
        completed = 0
        warmup_epochs = min(8, max(1, max_epochs // 12))
        last_update = 0
        stop = False
        model_start = time.monotonic()
        training_deadline = deadline - 10.0

        for epoch in range(max_epochs):
            epoch_start = time.monotonic()
            remaining = training_deadline - epoch_start
            if remaining <= 2.0:
                break

            if estimated is not None and epoch >= 3:
                affordable = max(
                    1, int((remaining - 2.0) / (estimated * 1.025))
                )
                total_affordable = epoch + affordable

                if variant == 0 and max_epochs >= 180 and cuda:
                    if total_affordable >= 720:
                        desired = min(
                            max_epochs, round(total_affordable * 0.36)
                        )
                    elif total_affordable >= 395:
                        desired = min(
                            max_epochs, round(total_affordable * 0.54)
                        )
                    else:
                        desired = min(max_epochs, total_affordable)
                elif variant == 1 and max_epochs >= 180 and cuda:
                    if total_affordable >= 485:
                        desired = min(
                            max_epochs, round(total_affordable * 0.49)
                        )
                    else:
                        desired = min(max_epochs, total_affordable)
                else:
                    desired = min(max_epochs, total_affordable)

                if epoch <= 7:
                    planned_epochs = max(epoch + 1, desired)
                else:
                    planned_epochs = min(
                        planned_epochs, max(epoch + 1, total_affordable)
                    )

            if epoch >= planned_epochs:
                break

            if epoch < warmup_epochs:
                lr = peak_lr * (0.1 + 0.9 * (epoch + 1) / warmup_epochs)
            else:
                fraction = (
                    (epoch - warmup_epochs)
                    / max(1, planned_epochs - warmup_epochs - 1)
                )
                progress = max(progress, min(1.0, fraction))
                lr = peak_lr * (
                    0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )

            for group in optimizer.param_groups:
                group["lr"] = lr

            training_fraction = epoch / max(1, planned_epochs - 1)

            if training_fraction < 0.86:
                strength = 1.0
            else:
                t = min(1.0, (training_fraction - 0.86) / 0.14)
                strength = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * t))

            if training_fraction < 0.84:
                mix_strength = 1.0
            else:
                t = min(1.0, (training_fraction - 0.84) / 0.16)
                mix_strength = 0.06 + 0.94 * 0.5 * (
                    1.0 + math.cos(math.pi * t)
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

                if cuda and graph is None and total_steps >= 5:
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
                    with torch.no_grad():
                        updates = total_steps / 4.0
                        smoothing_factor = min(
                            0.9945, (1.0 + updates) / (10.0 + updates)
                        )
                        if training_fraction > 0.95:
                            smoothing_factor = min(smoothing_factor, 0.989)
                        if training_fraction > 0.985:
                            smoothing_factor = min(smoothing_factor, 0.978)
                        torch._foreach_lerp_(
                            destination, source, 1.0 - smoothing_factor
                        )
                    last_update = total_steps

                if (step + 1) % 32 == 0:
                    synchronize()
                    if time.monotonic() >= training_deadline - 2.0:
                        stop = True
                        break

            synchronize()
            duration = time.monotonic() - epoch_start

            if not stop:
                completed += 1
                epoch_times.append(duration)
                if len(epoch_times) >= 3:
                    recent = epoch_times[-10:]
                    if len(epoch_times) <= 10:
                        recent = recent[1:]
                    estimated = float(np.median(recent))
                elif estimated is None:
                    estimated = duration

            if stop or epoch + 1 >= planned_epochs:
                break

        with torch.no_grad():
            if total_steps < 40:
                averaged.load_state_dict(model.state_dict())
            elif last_update != total_steps:
                torch._foreach_lerp_(destination, source, 0.025)

        synchronize()
        del graph, optimizer, augment, source, destination, model
        averaged.eval()

        if cuda:
            if completed >= 80:
                self._refresh_batchnorm(averaged, images, deadline, variant)
            averaged.half()
            synchronize()

        return (
            averaged,
            estimated,
            completed,
            time.monotonic() - model_start,
            progress,
        )

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4110.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        device = self.device
        cuda = device.type == "cuda"
        self.models = []
        self.model_weights = []
        self._graph = None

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
        labels = labels.astype(np.int64, copy=False)
        num_classes = len(self.classes)

        def train():
            images = torch.as_tensor(
                np.ascontiguousarray(X_train), device=device, dtype=torch.uint8
            )
            indices = torch.as_tensor(labels, dtype=torch.long, device=device)
            targets = F.one_hot(indices, num_classes).float()

            self.mean = torch.tensor(
                [0.5071, 0.4867, 0.4408],
                device=device,
                dtype=torch.float32,
            ).view(1, 1, 1, 3)
            self.std = torch.tensor(
                [0.2675, 0.2565, 0.2761],
                device=device,
                dtype=torch.float32,
            ).view(1, 1, 1, 3)

            estimated = None
            first_epoch_time = None

            for variant in range(3):
                remaining = deadline - time.monotonic()
                if variant > 0:
                    if not cuda or self.epochs < 180 or estimated is None:
                        break
                    if variant == 1:
                        expected_time = first_epoch_time * 0.88
                    else:
                        expected_time = first_epoch_time * 0.94
                    if remaining < 165 * expected_time + 25.0:
                        break
                    estimated = expected_time

                averaged, estimated, completed, elapsed, progress = (
                    self._train_model(
                        images,
                        targets,
                        int(seed) + 1009 * variant,
                        variant,
                        deadline,
                        estimated,
                    )
                )

                if variant == 0:
                    first_epoch_time = estimated

                if variant == 0 or (completed >= 125 and progress >= 0.85):
                    self.models.append(averaged)
                    if variant == 0:
                        weight = 1.0
                    else:
                        weight = min(1.0, (completed / 235.0) ** 0.45)
                        if variant == 1:
                            weight *= 0.96
                    self.model_weights.append(weight)
                else:
                    del averaged
                    break

                if time.monotonic() >= deadline - 15.0:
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
        x = (x.float() * (1.0 / 255.0) - self.mean) / self.std
        x = x.permute(0, 3, 1, 2)
        if self.device.type == "cuda":
            x = x.half()

        combined = None
        for model, weight in zip(self.models, self.model_weights):
            logits = model(x).float()
            mean_logits = (logits * self._view_weights).sum(0)
            probabilities = F.softmax(logits * 0.85, dim=1)
            mean_probabilities = (
                probabilities * self._view_weights
            ).sum(0)
            score = (
                0.72 * mean_logits
                + (0.28 / 0.85) * mean_probabilities.clamp_min(1e-12).log()
            )
            score = score * weight
            combined = score if combined is None else combined + score

        return combined.argmax(0)

    @torch.inference_mode()
    def _prepare_inference(self):
        device = self.device
        axis = torch.arange(32, device=device, dtype=torch.long)
        views = []
        weights = []

        shifts = [
            (0, 0, 0.46),
            (1, 0, 0.105),
            (-1, 0, 0.105),
            (0, 1, 0.105),
            (0, -1, 0.105),
            (2, 0, 0.03),
            (-2, 0, 0.03),
            (0, 2, 0.03),
            (0, -2, 0.03),
        ]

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
            self._host_input = torch.empty(
                (32, 32, 3), dtype=torch.uint8, pin_memory=True
            )
            self._host_array = self._host_input.numpy()
            self._host_output = torch.empty(
                (), dtype=torch.long, pin_memory=True
            )

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if self._graph is not None:
            with torch.cuda.stream(self._stream):
                if n == 1:
                    np.copyto(self._host_array, X[0])
                    self._input.copy_(self._host_input, non_blocking=True)
                    self._graph.replay()
                    self._host_output.copy_(self._output, non_blocking=True)
                    self._stream.synchronize()
                    index = self._host_output.item()
                    return self.classes[np.array([index], dtype=np.int64)]

                result = torch.empty(
                    n, device=self.device, dtype=torch.long
                )
                for begin in range(0, n, 512):
                    chunk = torch.as_tensor(
                        np.ascontiguousarray(X[begin:begin + 512]),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    for j in range(len(chunk)):
                        self._input.copy_(chunk[j])
                        self._graph.replay()
                        result[begin + j].copy_(self._output)
                indices = result.cpu().numpy()
            return self.classes[indices]

        indices = np.empty(n, dtype=np.int64)
        for i in range(n):
            image = torch.as_tensor(
                np.ascontiguousarray(X[i]),
                dtype=torch.uint8,
                device=self.device,
            )
            indices[i] = self._inference_forward(image).item()
        return self.classes[indices]
