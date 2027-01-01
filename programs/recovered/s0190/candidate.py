import math
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(32, channels // 4)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * torch.sigmoid(s).view(x.shape[0], -1, 1, 1)


class _ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, average_shortcut=False):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SE(cout)
        self.drop = drop

        if cin == cout and stride == 1:
            self.shortcut = None
        elif average_shortcut and stride == 2:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        else:
            self.shortcut = nn.Conv2d(cin, cout, 1, stride, bias=False)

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
            z = z * (mask.to(z.dtype) * (1.0 / keep))

        return shortcut + z


class _Network(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()

        if variant == 0:
            widths = (128, 256, 512)
            depths = (4, 4, 4)
            stem_width = 32
            drop = 0.09
            average_shortcut = False
        elif variant == 1:
            widths = (96, 192, 384, 640)
            depths = (3, 4, 5, 2)
            stem_width = 48
            drop = 0.12
            average_shortcut = True
        elif variant == 2:
            widths = (96, 224, 448)
            depths = (4, 5, 5)
            stem_width = 32
            drop = 0.11
            average_shortcut = True
        else:
            widths = (96, 192, 384)
            depths = (4, 4, 4)
            stem_width = 48
            drop = 0.08
            average_shortcut = False

        self.stem = nn.Conv2d(3, stem_width, 3, 1, 1, bias=False)
        blocks = []
        cin = stem_width
        total = sum(depths)

        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                probability = drop * len(blocks) / (total - 1)
                blocks.append(
                    _ResidualBlock(
                        cin, cout, stride, probability, average_shortcut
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
        self.mixing = torch.ones((), device=self.device)

        axis = torch.arange(32, device=self.device, dtype=torch.float32)
        self.rows = axis.view(1, 32, 1)
        self.cols = axis.view(1, 1, 32)
        self.xcoord = self.cols - 15.5
        self.ycoord = self.rows - 15.5

        self.bidx = torch.arange(
            batch, device=self.device
        ).view(batch, 1, 1)

        self.reverse = torch.arange(
            batch - 1, -1, -1, device=self.device
        )

        self.values = torch.arange(
            256, dtype=torch.float32, device=self.device
        ).view(1, 1, 256)

        if variant == 0:
            self.cut_probability = 0.48
            self.mix_probability = 0.12
            self.erase_probability = 0.86
            self.color_strength = 1.0
        elif variant == 1:
            self.cut_probability = 0.54
            self.mix_probability = 0.11
            self.erase_probability = 0.85
            self.color_strength = 1.08
        elif variant == 2:
            self.cut_probability = 0.43
            self.mix_probability = 0.18
            self.erase_probability = 0.90
            self.color_strength = 1.05
        else:
            self.cut_probability = 0.50
            self.mix_probability = 0.10
            self.erase_probability = 0.85
            self.color_strength = 0.95

    def _geometry(self, images, r):
        x = self.xcoord
        y = self.ycoord
        strength = self.strength

        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = torch.floor(r[1] * 9.0) - 4.0
        dy = torch.floor(r[2] * 9.0) - 4.0

        op = torch.floor(r[3] * 12.0)
        amount = (2.0 * r[4] - 1.0) * strength
        angle = torch.where(op < 2, amount * 0.48, 0.0)
        shear_x = torch.where(op == 2, amount * 0.29, 0.0)
        shear_y = torch.where(op == 3, amount * 0.29, 0.0)

        dx = dx + torch.where(op == 4, amount * 6.0, 0.0)
        dy = dy + torch.where(op == 5, amount * 6.0, 0.0)

        scale = torch.where(
            (op == 6) | (op == 7),
            1.0 + amount * 0.19,
            1.0,
        )
        aspect = torch.where(op == 8, 1.0 + amount * 0.15, 1.0)

        cosine = torch.cos(angle) * scale
        sine = torch.sin(angle) * scale

        xx = (
            (cosine * aspect * x + (shear_x - sine) * y) * flip
            + 15.5 + dx
        )
        yy = (sine + shear_y) * x + cosine / aspect * y + 15.5 + dy

        xx = 31 - (xx.round().abs().long() - 31).abs()
        yy = 31 - (yy.round().abs().long() - 31).abs()

        return images[self.bidx, yy, xx]

    def _color(self, images, r):
        x = images.float()
        strength = self.strength
        op = torch.floor(r[5] * 13.0).unsqueeze(-1)
        magnitude = (
            r[6].unsqueeze(-1) * strength * self.color_strength
        ).clamp_max(1.0)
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
            op == 1,
            center + (x - center) * (1.0 + 0.85 * signed),
            result,
        )
        result = torch.where(
            op == 2,
            gray + (x - gray) * (1.0 + 0.95 * signed),
            result,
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
        histogram = torch.zeros(
            self.batch, 3, 256, device=self.device, dtype=torch.float32
        )
        histogram.scatter_add_(
            2, flat, torch.ones_like(flat, dtype=torch.float32)
        )
        cumulative = histogram.cumsum(2)
        first = torch.where(
            histogram > 0, cumulative, 1025.0
        ).amin(2, keepdim=True)

        lut = (cumulative - first).clamp_min(0.0)
        lut = lut * (255.0 / (1024.0 - first).clamp_min(1.0))
        lut = torch.where(first < 1024.0, lut, self.values)

        equalized = lut.gather(2, flat).transpose(1, 2).reshape_as(x)
        result = torch.where(
            op == 6, x + magnitude * (equalized - x), result
        )

        smooth = F.avg_pool2d(
            x.permute(0, 3, 1, 2),
            3,
            1,
            1,
            count_include_pad=False,
        ).permute(0, 2, 3, 1)

        result = torch.where(
            op == 7, x + signed * 1.2 * (x - smooth), result
        )
        result = torch.where(
            (op == 8) & (r[8].unsqueeze(-1) < 0.22 * strength),
            255.0 - x,
            result,
        )
        result = torch.where(op == 9, x + 48.0 * signed, result)

        channel_shift = (
            r[20:23].permute(1, 2, 3, 0) - 0.5
        ) * 47.0 * strength
        result = torch.where(op == 10, x + channel_shift, result)

        if self.variant in (1, 2):
            saturation = (
                1.0 + (r[23].unsqueeze(-1) - 0.5) * 0.42 * strength
            )
            gray_result = (
                0.299 * result[..., 0:1]
                + 0.587 * result[..., 1:2]
                + 0.114 * result[..., 2:3]
            )
            result = gray_result + (result - gray_result) * saturation

        return result.clamp_(0.0, 255.0)

    def __call__(self, indices):
        b = self.batch
        r = torch.rand((25, b, 1, 1), device=self.device)
        images = self._geometry(self.images[indices], r)
        x = self._color(images, r)
        x = (x * (1.0 / 255.0) - self.mean) * self.invstd

        y = self.labels[indices]
        other_x = x[self.reverse]
        other_y = y[self.reverse]

        mode = r[9]
        cut_threshold = self.cut_probability * self.mixing
        mix_threshold = (
            self.cut_probability + self.mix_probability
        ) * self.mixing

        cut = mode < cut_threshold
        mix = (mode >= cut_threshold) & (mode < mix_threshold)

        side = torch.sqrt(r[10]) * 32.0
        cx = torch.floor(r[11] * 32.0)
        cy = torch.floor(r[12] * 32.0)

        patch = (
            ((self.cols - cx).abs() < side * 0.5)
            & ((self.rows - cy).abs() < side * 0.5)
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
            (~cut)
            & (~mix)
            & (r[15] < self.erase_probability * self.strength)
        )
        erase_side = (10.0 + 10.0 * r[16]) * self.strength
        ex = torch.floor(r[17] * 32.0)
        ey = torch.floor(r[18] * 32.0)

        if self.variant in (1, 2):
            ratio = torch.exp((r[19] - 0.5) * 0.85)
            width = erase_side * ratio
            height = erase_side / ratio
        else:
            width = erase_side
            height = erase_side

        hole = (
            ((self.cols - ex).abs() < width * 0.5)
            & ((self.rows - ey).abs() < height * 0.5)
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
            value for value in model.buffers()
            if value.is_floating_point()
        ]

    @staticmethod
    def _planned_epochs(variant, available, maximum):
        if maximum < 180:
            return maximum

        if variant == 0:
            if available >= 860:
                desired = min(maximum, int(available * 0.38))
            elif available >= 650:
                desired = min(maximum, int(available * 0.45))
            elif available >= 410:
                desired = min(maximum, int(available * 0.56))
            else:
                desired = min(maximum, available)
        elif variant == 1:
            if available >= 630:
                desired = min(maximum, int(available * 0.48))
            elif available >= 455:
                desired = min(maximum, int(available * 0.53))
            else:
                desired = min(maximum, available)
        elif variant == 2:
            if available >= 480:
                desired = min(maximum, int(available * 0.55))
            else:
                desired = min(maximum, available)
        else:
            desired = min(maximum, available)

        return max(1, desired)

    def _train_model(
        self,
        images,
        hard_targets,
        seed,
        variant,
        deadline,
        previous_epoch_time,
    ):
        torch.manual_seed(seed)
        device = self.device
        cuda = device.type == "cuda"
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
        if variant == 1:
            peak_lr *= 0.94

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

        smoothing = (0.055, 0.04, 0.065, 0.05)[variant]
        targets = hard_targets * (1.0 - smoothing) + smoothing / classes

        augment = _Augment(
            images,
            targets,
            batch,
            self.mean,
            self.invstd,
            variant,
        )

        static_indices = torch.empty(
            batch, device=device, dtype=torch.long
        )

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

        maximum = self.epochs
        planned = maximum
        estimated = previous_epoch_time
        durations = []
        completed = 0
        total_steps = 0
        last_update = 0
        progress = 0.0
        stopped = False
        warmup = min(8, max(1, maximum // 12))
        extra = steps * batch - n

        for epoch in range(maximum):
            epoch_start = time.monotonic()
            remaining = deadline - epoch_start

            if remaining <= 3.0 or epoch >= planned:
                break

            if estimated is not None and epoch >= 3:
                affordable = max(
                    1,
                    int((remaining - 4.0) / (estimated * 1.025)),
                )
                available = epoch + affordable

                if epoch <= 7:
                    desired = self._planned_epochs(
                        variant, available, maximum
                    )
                    planned = max(
                        epoch + 1,
                        min(desired, available),
                    )
                else:
                    planned = min(
                        planned,
                        max(epoch + 1, available),
                    )

            if epoch < warmup:
                lr = peak_lr * (0.1 + 0.9 * (epoch + 1) / warmup)
            else:
                fraction = (
                    (epoch - warmup) / max(1, planned - warmup - 1)
                )
                progress = max(progress, min(1.0, fraction))
                lr = peak_lr * (
                    0.002
                    + 0.998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )

            for group in optimizer.param_groups:
                group["lr"] = lr

            fraction = epoch / max(1, planned - 1)
            if fraction <= 0.84:
                strength = 1.0
            else:
                tail = min(1.0, (fraction - 0.84) / 0.16)
                strength = 0.28 + 0.72 * (
                    0.5 + 0.5 * math.cos(math.pi * tail)
                )

            if fraction <= 0.80:
                mixing = 1.0
            else:
                tail = min(1.0, (fraction - 0.80) / 0.20)
                mixing = 0.10 + 0.90 * (
                    0.5 + 0.5 * math.cos(math.pi * tail)
                )

            augment.strength.fill_(strength)
            augment.mixing.fill_(mixing)

            order = torch.randperm(n, device=device)
            if extra:
                order = torch.cat((order, order[:extra]))
            order = order.view(steps, batch)

            if fraction < 0.80:
                ema_decay = 0.994
            elif fraction < 0.94:
                ema_decay = 0.992
            else:
                ema_decay = 0.985

            for step in range(steps):
                static_indices.copy_(order[step])

                if cuda and graph is None and total_steps >= 6:
                    synchronize()
                    optimizer.zero_grad(set_to_none=True)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        graph,
                        stream=torch.cuda.current_stream(device),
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
                    coefficient = min(
                        ema_decay,
                        (1.0 + updates) / (10.0 + updates),
                    )
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            destination, source, 1.0 - coefficient
                        )
                    last_update = total_steps

                if (step + 1) % 32 == 0:
                    synchronize()
                    if time.monotonic() >= deadline - 3.0:
                        stopped = True
                        break

            synchronize()
            duration = time.monotonic() - epoch_start

            if not stopped:
                completed += 1
                durations.append(duration)

                if len(durations) >= 3:
                    recent = durations[-10:]
                    if len(durations) <= 10:
                        recent = recent[1:]
                    estimated = float(np.median(recent))
                elif estimated is None:
                    estimated = duration

            if stopped or epoch + 1 >= planned:
                break

        with torch.no_grad():
            if total_steps < 40:
                averaged.load_state_dict(model.state_dict())
            elif last_update != total_steps:
                torch._foreach_lerp_(destination, source, 0.015)

        synchronize()
        del graph
        del optimizer
        del augment
        del source
        del destination
        del model

        averaged.eval()
        if cuda:
            averaged.half()
        return averaged, estimated, completed, planned

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4100.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))

        device = self.device
        cuda = device.type == "cuda"

        self._graph = None
        self.models = []
        self.model_weights = []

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
        classes = len(self.classes)

        def train():
            images = torch.as_tensor(
                np.ascontiguousarray(X_train),
                device=device,
                dtype=torch.uint8,
            )
            indices = torch.as_tensor(
                labels, device=device, dtype=torch.long
            )
            hard_targets = F.one_hot(indices, classes).float()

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
            first_epoch_time = None

            for variant in range(4):
                remaining = deadline - time.monotonic()

                if variant > 0:
                    if (
                        not cuda
                        or self.epochs < 180
                        or estimated is None
                        or first_epoch_time is None
                    ):
                        break

                    relative_cost = (1.0, 0.82, 0.92, 0.67)[variant]
                    expected_time = first_epoch_time * relative_cost

                    if variant == 2:
                        expected_time = max(
                            expected_time, estimated * 1.03
                        )
                    elif variant == 3:
                        expected_time = max(
                            expected_time, estimated * 0.70
                        )

                    if remaining < 175 * expected_time + 12.0:
                        break

                    current_estimate = expected_time
                else:
                    current_estimate = None

                averaged, estimated, completed, planned = self._train_model(
                    images,
                    hard_targets,
                    int(seed) + 1009 * variant,
                    variant,
                    deadline,
                    current_estimate,
                )

                if variant == 0:
                    first_epoch_time = estimated

                if variant == 0 or (
                    completed >= 120 and completed >= 0.82 * planned
                ):
                    self.models.append(averaged)
                    weight = (1.0, 1.0, 1.0, 0.91)[variant]
                    if variant > 0:
                        weight *= min(
                            1.0, (completed / 240.0) ** 0.35
                        )
                    self.model_weights.append(weight)
                else:
                    del averaged
                    break

                if time.monotonic() >= deadline - 5.0:
                    break

            del images
            del hard_targets
            del indices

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

        aggregate_logits = None
        aggregate_probs = None

        for model, weight in zip(self.models, self.model_weights):
            logits = model(x).float()
            logits = logits - logits.mean(1, keepdim=True)

            view_logits = (logits * self._view_weights).sum(0)
            view_probs = (
                F.softmax(logits * 1.15, dim=1) * self._view_weights
            ).sum(0)

            if aggregate_logits is None:
                aggregate_logits = view_logits * weight
                aggregate_probs = view_probs * weight
            else:
                aggregate_logits = aggregate_logits + view_logits * weight
                aggregate_probs = aggregate_probs + view_probs * weight

        aggregate_logits = aggregate_logits * self._inverse_weight
        aggregate_probs = aggregate_probs * self._inverse_weight

        score = (
            0.74 * aggregate_logits
            + (0.26 / 1.15) * aggregate_probs.clamp_min(1e-12).log()
        )
        return score.argmax(0)

    @torch.inference_mode()
    def _prepare_inference(self):
        device = self.device
        axis = torch.arange(32, device=device, dtype=torch.long)

        views = []
        weights = []

        shifts = [
            (0, 0, 0.44),
            (1, 0, 0.085),
            (-1, 0, 0.085),
            (0, 1, 0.085),
            (0, -1, 0.085),
            (2, 0, 0.055),
            (-2, 0, 0.055),
            (0, 2, 0.055),
            (0, -2, 0.055),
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

        self._inverse_weight = 1.0 / sum(self.model_weights)

        self._input = torch.zeros(
            (32, 32, 3), device=device, dtype=torch.uint8
        )

        if device.type == "cuda":
            for _ in range(5):
                self._inference_forward(self._input)

            torch.cuda.current_stream(device).synchronize()

            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                self._graph,
                stream=torch.cuda.current_stream(device),
            ):
                self._output = self._inference_forward(self._input)

            for _ in range(3):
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
