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
    def __init__(self, cin, cout, stride, drop, avg_shortcut):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SqueezeExcitation(cout)
        self.drop = drop

        if stride == 2 and avg_shortcut:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        elif cin != cout or stride != 1:
            self.shortcut = nn.Conv2d(cin, cout, 1, stride, bias=False)
        else:
            self.shortcut = None

    def forward(self, x):
        z = F.silu(self.bn1(x))
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)

        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) < keep
            z = z * mask.to(z.dtype) * (1.0 / keep)

        return residual + z


class _WideResNet(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()

        if variant == 0:
            widths = (128, 256, 512)
            depths = (4, 4, 4)
            drop = 0.08
            stem_width = 32
        elif variant == 1:
            widths = (96, 192, 384)
            depths = (4, 5, 5)
            drop = 0.10
            stem_width = 48
        else:
            widths = (128, 256, 512)
            depths = (3, 5, 4)
            drop = 0.10
            stem_width = 48

        self.stem = nn.Conv2d(3, stem_width, 3, 1, 1, bias=False)
        blocks = []
        cin = stem_width
        total = sum(depths)

        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                probability = drop * len(blocks) / (total - 1)
                blocks.append(
                    _WideBlock(
                        cin, cout, stride, probability,
                        avg_shortcut=variant != 0,
                    )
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
    def __init__(self, images, targets, batch, mean, std, variant):
        self.images = images
        self.targets = targets
        self.batch = batch
        self.device = images.device
        self.variant = variant
        self.mean = mean
        self.invstd = std.reciprocal()

        self.strength = torch.ones((), device=self.device)
        self.mix_strength = torch.ones((), device=self.device)

        self.rows = torch.arange(
            32, device=self.device, dtype=torch.float32
        ).view(1, 32, 1)
        self.cols = torch.arange(
            32, device=self.device, dtype=torch.float32
        ).view(1, 1, 32)
        self.xaxis = self.cols - 15.5
        self.yaxis = self.rows - 15.5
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
            self.cut_probability = 0.49
            self.mix_probability = 0.12
            self.erase_probability = 0.85
        elif variant == 1:
            self.cut_probability = 0.38
            self.mix_probability = 0.18
            self.erase_probability = 0.90
        else:
            self.cut_probability = 0.56
            self.mix_probability = 0.08
            self.erase_probability = 0.85

    def _geometry(self, images, r):
        x = self.xaxis
        y = self.yaxis
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = torch.floor(r[1] * 9.0) - 4.0
        dy = torch.floor(r[2] * 9.0) - 4.0

        op = torch.floor(r[3] * 11.0)
        amount = (2.0 * r[4] - 1.0) * self.strength

        angle = torch.where(op < 2, amount * 0.48, 0.0)
        shear_x = torch.where(op == 2, amount * 0.29, 0.0)
        shear_y = torch.where(op == 3, amount * 0.29, 0.0)
        dx = dx + torch.where(op == 4, amount * 6.0, 0.0)
        dy = dy + torch.where(op == 5, amount * 6.0, 0.0)
        scale = torch.where(op == 6, 1.0 + amount * 0.17, 1.0)

        if self.variant == 1:
            scale = scale * torch.where(
                r[20] < 0.24,
                1.0 + (r[21] - 0.60) * 0.23 * self.strength,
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
            (op == 8) & (r[8].unsqueeze(-1) < 0.20 * self.strength),
            255.0 - x,
            result,
        )
        result = torch.where(op == 9, x + 48.0 * signed, result)

        if self.variant == 1:
            result = torch.where(
                (op == 10) & (r[22].unsqueeze(-1) < 0.5),
                x + self.strength * (gray - x),
                result,
            )
            gain = 1.0 + 0.16 * (r[23].unsqueeze(-1) - 0.5) * self.strength
            result = result * gain

        return result.clamp_(0.0, 255.0)

    def __call__(self, indices):
        b = self.batch
        r = torch.rand((24, b, 1, 1), device=self.device)

        images = self._geometry(self.images[indices], r)
        x = self._color(images, r)
        x = (x * (1.0 / 255.0) - self.mean) * self.invstd
        y = self.targets[indices]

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
        if self.variant == 1:
            aspect = torch.exp((r[19] - 0.5) * 0.85)
            width = side * aspect
            height = side / aspect
        else:
            width = side
            height = side

        cx = torch.floor(r[11] * 32.0)
        cy = torch.floor(r[12] * 32.0)
        patch = (
            ((self.cols - cx).abs() < width * 0.5)
            & ((self.rows - cy).abs() < height * 0.5)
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
            os.getenv(
                "HL_DEVICE",
                "cuda" if torch.cuda.is_available() else "cpu",
            )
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

    def _train_model(
        self, images, one_hot, seed, variant, deadline, previous_epoch_time
    ):
        device = self.device
        cuda = device.type == "cuda"
        torch.manual_seed(seed)

        n = len(images)
        batch = min(self.batch, n)
        steps = (n + batch - 1) // batch
        classes = len(self.classes)

        smoothing = (0.055, 0.040, 0.065)[variant]
        targets = one_hot * (1.0 - smoothing) + smoothing / classes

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
            peak_lr *= 1.0625

        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=peak_lr * 0.1,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        augment = _Augment(
            images, targets, batch, self.mean, self.std, variant
        )
        static_indices = torch.empty(batch, device=device, dtype=torch.long)

        graph = None
        amp_dtype = torch.bfloat16 if cuda else torch.float32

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

        max_epochs = max(1, self.epochs)
        planned_epochs = max_epochs
        warmup_epochs = min(8, max(1, max_epochs // 12))
        epoch_times = []
        estimated = previous_epoch_time
        total_steps = 0
        completed = 0
        last_update = 0
        progress = 0.0
        stop = False
        model_start = time.monotonic()

        for epoch in range(max_epochs):
            epoch_start = time.monotonic()
            remaining = deadline - epoch_start

            if remaining <= 3.0:
                break

            if estimated is not None and epoch >= 3:
                affordable = max(
                    1, int((remaining - 4.0) / (estimated * 1.035))
                )
                available_total = epoch + affordable
                desired = min(max_epochs, available_total)

                if cuda and max_epochs >= 180:
                    if variant == 0:
                        if available_total >= 640:
                            desired = min(
                                max_epochs, int(available_total / 2.72)
                            )
                        elif available_total >= 395:
                            desired = min(
                                max_epochs, int(available_total / 1.79)
                            )
                    elif variant == 1 and available_total >= 515:
                        desired = min(
                            max_epochs, int(available_total / 2.15)
                        )

                if epoch <= 7:
                    planned_epochs = max(epoch + 1, desired)
                else:
                    planned_epochs = min(
                        planned_epochs, max(epoch + 1, available_total)
                    )

            if epoch >= planned_epochs:
                break

            if epoch < warmup_epochs:
                lr = peak_lr * (
                    0.1 + 0.9 * (epoch + 1) / warmup_epochs
                )
            else:
                fraction = (
                    (epoch - warmup_epochs)
                    / max(1, planned_epochs - warmup_epochs - 1)
                )
                progress = max(progress, min(1.0, fraction))
                lr = peak_lr * (
                    0.003
                    + 0.997 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )

            for group in optimizer.param_groups:
                group["lr"] = lr

            fraction = epoch / max(1, planned_epochs - 1)

            mix_fade = min(1.0, max(0.0, (fraction - 0.80) / 0.17))
            aug_fade = min(1.0, max(0.0, (fraction - 0.86) / 0.14))
            mix_fade = 0.5 - 0.5 * math.cos(math.pi * mix_fade)
            aug_fade = 0.5 - 0.5 * math.cos(math.pi * aug_fade)

            augment.mix_strength.fill_(1.0 - 0.96 * mix_fade)
            augment.strength.fill_(1.0 - 0.76 * aug_fade)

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
                        smoothing_ema = min(
                            0.994, (1.0 + updates) / (10.0 + updates)
                        )
                        if fraction > 0.95:
                            smoothing_ema = min(
                                smoothing_ema,
                                0.994 - 0.010 * (fraction - 0.95) / 0.05,
                            )
                        torch._foreach_lerp_(
                            destination, source, 1.0 - smoothing_ema
                        )
                    last_update = total_steps

                if (step + 1) % 32 == 0:
                    synchronize()
                    if time.monotonic() >= deadline - 3.0:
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
                torch._foreach_lerp_(destination, source, 0.02)

        synchronize()
        del graph, optimizer, augment, source, destination, model
        averaged.eval()
        if cuda:
            averaged.half()

        return (
            averaged,
            estimated,
            completed,
            time.monotonic() - model_start,
            planned_epochs,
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
        self.net = None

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
                np.ascontiguousarray(X_train),
                device=device,
                dtype=torch.uint8,
            )
            indices = torch.as_tensor(
                labels, device=device, dtype=torch.long
            )
            one_hot = F.one_hot(indices, num_classes).float()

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
            primary_time = None

            for variant in range(3):
                remaining = deadline - time.monotonic()

                if variant > 0:
                    if not cuda or self.epochs < 180 or primary_time is None:
                        break

                    expected = primary_time * (
                        0.81 if variant == 1 else 1.0
                    )
                    minimum_epochs = 170 if variant == 1 else 180

                    if remaining < minimum_epochs * expected + 15.0:
                        break
                    estimated = expected

                averaged, estimated, completed, elapsed, planned = (
                    self._train_model(
                        images,
                        one_hot,
                        int(seed) + 1009 * variant,
                        variant,
                        deadline,
                        estimated,
                    )
                )

                if variant == 0:
                    primary_time = estimated

                if variant == 0 or (
                    completed >= 125 and completed >= 0.88 * planned
                ):
                    self.models.append(averaged)
                    if variant == 0:
                        weight = 1.0
                    else:
                        weight = (0.90 if variant == 1 else 1.0)
                        weight *= min(1.0, (completed / 230.0) ** 0.5)
                    self.model_weights.append(weight)
                else:
                    del averaged
                    break

                if time.monotonic() >= deadline - 5.0:
                    break

            total_weight = sum(self.model_weights)
            self.model_weights = [
                weight / total_weight for weight in self.model_weights
            ]

            del images, indices, one_hot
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
            logits = logits - logits.mean(1, keepdim=True)

            mean_logits = (logits * self._view_weights).sum(0)
            probabilities = (
                F.softmax(logits * 1.25, dim=1) * self._view_weights
            ).sum(0)

            score = (
                0.65 * mean_logits
                + 0.28 * probabilities.clamp_min(1e-12).log()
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
            (0, 0, 0.44),
            (1, 0, 0.105),
            (-1, 0, 0.105),
            (0, 1, 0.105),
            (0, -1, 0.105),
            (1, 1, 0.035),
            (1, -1, 0.035),
            (-1, 1, 0.035),
            (-1, -1, 0.035),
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
                    self._input.copy_(
                        torch.from_numpy(np.ascontiguousarray(X[0])),
                        non_blocking=True,
                    )
                    self._graph.replay()
                    index = self._output.item()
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
