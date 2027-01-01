import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _WideBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, drop_rate=0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, padding=1, bias=False
        )
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)
            if in_channels != out_channels or stride != 1
            else None
        )
        self.drop_rate = drop_rate

    def forward(self, x):
        z = F.silu(self.bn1(x), inplace=True)
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = F.silu(self.bn2(z), inplace=True)
        if self.drop_rate and self.training:
            z = F.dropout(z, p=self.drop_rate, training=True)
        return residual + self.conv2(z)


class _WideResNet(nn.Module):
    def __init__(self, num_classes, widen=8, depth=4, drop_rate=0.0):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        layers = []
        channels = 16
        for stage, stride in enumerate((1, 2, 2)):
            width = (16 << stage) * widen
            for j in range(depth):
                layers.append(
                    _WideBlock(
                        channels,
                        width,
                        stride if j == 0 else 1,
                        drop_rate if stage > 0 else 0.0,
                    )
                )
                channels = width

        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(channels)
        self.head = nn.Linear(channels, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = F.silu(self.bn(x), inplace=True)
        return self.head(x.mean(dim=(2, 3)))


class Classifier:
    def __init__(self):
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.batch = 256
        self.models = []
        self.model_weights = []
        self.net = None

    def _prepare_coordinates(self):
        device = self.device
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self._row = axis.view(1, 32, 1)
        self._col = axis.view(1, 1, 32)
        self._x = self._col - 15.5
        self._y = self._row - 15.5
        self._gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 3, 1, 1)

    def _geometric(self, x, strength, variant):
        n = x.shape[0]
        r = torch.rand((8, n, 1, 1), device=x.device)
        dx = torch.floor(r[0] * 9.0) - 4.0
        dy = torch.floor(r[1] * 9.0) - 4.0
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = r[3]
        magnitude = (2.0 * r[4] - 1.0) * strength

        rotation = math.pi / 8.0 if variant == 0 else math.pi / 7.5
        angle = magnitude * rotation * (op < 0.16)
        shear_x = magnitude * 0.25 * ((op >= 0.16) & (op < 0.26))
        shear_y = magnitude * 0.25 * ((op >= 0.26) & (op < 0.36))
        scale = 1.0 + magnitude * 0.16 * ((op >= 0.36) & (op < 0.49))
        dx = dx + magnitude * 4.0 * ((op >= 0.49) & (op < 0.55))
        dy = dy + magnitude * 4.0 * ((op >= 0.55) & (op < 0.61))

        if variant:
            zoom = ((op >= 0.61) & (op < 0.69)).float()
            scale = scale - zoom * (0.04 + 0.15 * r[5]) * strength

        cosine = torch.cos(angle) * scale
        sine = torch.sin(angle) * scale
        gx = (cosine * self._x + (shear_x - sine) * self._y) * flip + dx
        gy = (sine + shear_y) * self._x + cosine * self._y + dy
        grid = torch.stack((gx, gy), dim=-1).mul_(1.0 / 16.0)

        return F.grid_sample(
            x,
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        )

    def _photometric(self, x, strength, variant):
        n = x.shape[0]
        r = torch.rand((5, n, 1, 1, 1), device=x.device)
        op = r[0]
        amount = (r[1] * 2.0 - 1.0) * strength
        gray = (x * self._gray_weights).sum(dim=1, keepdim=True)
        center = gray.mean(dim=(2, 3), keepdim=True)

        brightness = 1.0 + 0.65 * amount * (op < 0.15)
        contrast = 1.0 + 0.75 * amount * ((op >= 0.15) & (op < 0.30))
        saturation = 1.0 + 0.85 * amount * ((op >= 0.30) & (op < 0.45))

        x = gray + (x - gray) * saturation
        x = center + (x - center) * contrast
        x = (x * brightness).clamp_(0.0, 1.0)

        solar = (op >= 0.45) & (op < 0.515)
        threshold = 1.0 - strength * (0.15 + 0.55 * r[2])
        x = torch.where(solar & (x >= threshold), 1.0 - x, x)

        poster = (op >= 0.515) & (op < 0.58)
        levels = torch.where(r[2] < 0.5, 15.0, 31.0)
        quantized = torch.floor(x * levels + 0.5) / levels
        x = torch.where(poster, x + strength * (quantized - x), x)

        auto = (op >= 0.58) & (op < 0.67)
        low = x.amin(dim=(2, 3), keepdim=True)
        high = x.amax(dim=(2, 3), keepdim=True)
        adjusted = (x - low) / (high - low).clamp_min_(0.08)
        x = torch.where(auto, x + strength * (adjusted - x), x)

        color_shift = (op >= 0.67) & (op < 0.75)
        shift = torch.rand((n, 3, 1, 1), device=x.device) - 0.5
        x = x + color_shift * shift * (0.24 * strength)

        grayscale = (op >= 0.75) & (op < 0.79)
        x = torch.where(grayscale, x + strength * (gray - x), x)

        sharp = (op >= 0.79) & (op < (0.90 if variant else 0.87))
        blurred = F.avg_pool2d(
            x, kernel_size=3, stride=1, padding=1, count_include_pad=False
        )
        detail = (r[3] * 1.65 - 0.65) * strength
        x = torch.where(sharp, x + detail * (x - blurred), x)

        if variant:
            invert = (op >= 0.90) & (op < 0.925)
            x = torch.where(invert, x + strength * (1.0 - 2.0 * x), x)

        return x.clamp_(0.0, 1.0)

    def _augment(self, images, targets, strength, mode, rng, variant):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = self._geometric(x, strength, variant)
        x = self._photometric(x, strength, variant)
        x = (x - self.mean) * self.inv_std
        n = x.shape[0]

        if mode == 1:
            ratio = math.sqrt(float(rng.random()))
            width = max(1, int(32 * ratio))
            height = width
            cx = int(rng.integers(0, 32))
            cy = int(rng.integers(0, 32))
            x0 = max(0, cx - width // 2)
            x1 = min(32, cx + (width + 1) // 2)
            y0 = max(0, cy - height // 2)
            y1 = min(32, cy + (height + 1) // 2)
            permutation = torch.randperm(n, device=x.device)
            x[:, :, y0:y1, x0:x1] = x[permutation, :, y0:y1, x0:x1]
            fraction = ((x1 - x0) * (y1 - y0)) / 1024.0
            targets = targets.lerp(targets[permutation], fraction)

        elif mode == 2:
            fraction = float(rng.beta(0.3, 0.3))
            fraction = min(fraction, 1.0 - fraction)
            permutation = torch.randperm(n, device=x.device)
            x.lerp_(x[permutation], fraction)
            targets = targets.lerp(targets[permutation], fraction)

        else:
            centers = torch.randint(0, 32, (2, n, 1, 1), device=x.device)
            size = int(round(7.0 + 9.0 * strength))
            mask = (
                (self._row >= centers[0] - size // 2)
                & (self._row < centers[0] + (size + 1) // 2)
                & (self._col >= centers[1] - size // 2)
                & (self._col < centers[1] + (size + 1) // 2)
            )
            x.masked_fill_(mask.unsqueeze(1), 0.0)

        return x.contiguous(memory_format=torch.channels_last), targets

    @staticmethod
    @torch.no_grad()
    def _update_ema(averaged, current, decay):
        torch._foreach_lerp_(averaged, current, 1.0 - decay)

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _train_model(
        self,
        images,
        hard_targets,
        seed,
        variant,
        deadline,
        widen,
        depth,
        allow_ensemble,
    ):
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        cuda = self.device.type == "cuda"
        n = len(images)
        num_classes = len(self.classes)
        batch = min(self.batch, n)
        steps_per_epoch = max(1, n // batch)

        smoothing = 0.055 if variant == 0 else 0.035
        targets = hard_targets * (1.0 - smoothing) + smoothing / num_classes

        net = _WideResNet(
            num_classes, widen=widen, depth=depth, drop_rate=0.0
        ).to(device=self.device, memory_format=torch.channels_last)
        net.train()

        ema = _WideResNet(
            num_classes, widen=widen, depth=depth, drop_rate=0.0
        ).to(device=self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        current = [v for v in net.state_dict().values() if v.is_floating_point()]
        averaged = [v for v in ema.state_dict().values() if v.is_floating_point()]

        decay_params = []
        other_params = []
        for parameter in net.parameters():
            if parameter.ndim > 1:
                decay_params.append(parameter)
            else:
                other_params.append(parameter)

        peak_lr = (0.1 if variant == 0 else 0.095) * batch / 128.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 5e-4},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=peak_lr * 0.05,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
            foreach=False if cuda else True,
        )
        scaler = torch.amp.GradScaler(
            "cuda", enabled=cuda, init_scale=4096.0, growth_interval=1500
        )

        training_start = time.monotonic()
        model_deadline = deadline
        maximum_epochs = 360 if variant == 0 else 300
        maximum_steps = maximum_epochs * steps_per_epoch
        planned_steps = maximum_steps
        warmup_steps = 5 * steps_per_epoch
        step = 0
        progress = 0.0
        seconds_per_step = None
        last_time = training_start
        last_step = 0
        ensemble_decided = not allow_ensemble
        train_second = False
        stop = False

        while step < planned_steps and not stop:
            order = torch.randperm(n, device=self.device)
            for index in order[:steps_per_epoch * batch].split(batch):
                if step >= planned_steps:
                    break

                if step % 32 == 0 or step == 8:
                    self._synchronize()
                    now = time.monotonic()
                    if now >= model_deadline - 3.0:
                        stop = True
                        break

                    if step > last_step:
                        measured = (now - last_time) / (step - last_step)
                        if step >= 32:
                            if seconds_per_step is None:
                                seconds_per_step = measured
                            else:
                                seconds_per_step = (
                                    0.88 * seconds_per_step + 0.12 * measured
                                )

                            if not ensemble_decided and step >= 128:
                                achievable = (
                                    step
                                    + (deadline - now - 20.0)
                                    / max(1e-6, seconds_per_step * 1.025)
                                ) / steps_per_epoch
                                if achievable >= 375.0:
                                    train_second = True
                                    fraction = 0.565 if achievable < 485.0 else 0.535
                                    model_deadline = (
                                        training_start
                                        + fraction * (deadline - training_start)
                                    )
                                    maximum_steps = 300 * steps_per_epoch
                                ensemble_decided = True

                            remaining = model_deadline - now
                            available = int(
                                max(0.0, remaining - 8.0)
                                / max(1e-6, seconds_per_step * 1.018)
                            )
                            estimated_total = min(
                                maximum_steps, step + available
                            )
                            if step < 2 * steps_per_epoch:
                                planned_steps = max(step + 1, estimated_total)
                            else:
                                planned_steps = max(
                                    step + 1,
                                    min(
                                        maximum_steps,
                                        int(
                                            0.82 * planned_steps
                                            + 0.18 * estimated_total
                                        ),
                                    ),
                                )
                            if remaining < 90.0:
                                planned_steps = min(
                                    planned_steps, step + max(1, available)
                                )
                        last_time = now
                        last_step = step

                if seconds_per_step is not None and step % 8 == 0:
                    if (
                        time.monotonic() + 12.0 * seconds_per_step
                        >= model_deadline
                    ):
                        stop = True
                        break

                progress = max(
                    progress, min(1.0, step / max(1, planned_steps))
                )
                warmup = min(warmup_steps, max(1, planned_steps // 10))
                if step < warmup:
                    lr = peak_lr * (0.05 + 0.95 * (step + 1) / warmup)
                else:
                    phase = min(
                        1.0,
                        max(
                            0.0,
                            (step - warmup) / max(1, planned_steps - warmup),
                        ),
                    )
                    lr = peak_lr * (
                        0.001
                        + 0.999 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                strength = min(1.0, 0.55 + 4.5 * progress)
                strength *= 1.0 - 0.78 * min(
                    1.0, max(0.0, (progress - 0.89) / 0.11)
                )

                mix_scale = min(1.0, max(0.0, (0.91 - progress) / 0.16))
                cutmix_probability = (0.40 if variant == 0 else 0.34) * mix_scale
                mixup_probability = (0.025 if variant == 0 else 0.105) * mix_scale
                choice = rng.random()

                if choice < cutmix_probability:
                    mode = 1
                elif choice < cutmix_probability + mixup_probability:
                    mode = 2
                else:
                    mode = 0

                x, y = self._augment(
                    images[index], targets[index], strength, mode, rng, variant
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 4 == 0:
                    ema_window = min(
                        0.985,
                        0.965 + 0.020 * min(1.0, progress / 0.65),
                    )
                    ema_decay = min(
                        ema_window, (step + 4.0) / (step + 40.0)
                    )
                    self._update_ema(averaged, current, ema_decay)

            if time.monotonic() >= model_deadline:
                break

        if step < 4:
            ema.load_state_dict(net.state_dict())

        self._synchronize()
        ema.eval()
        del optimizer, scaler, net, averaged, current, targets
        del decay_params, other_params

        if cuda:
            ema.half()
            for module in ema.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.float()
            self._synchronize()

        return ema, train_second, seconds_per_step, step / steps_per_epoch

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4115.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"

        self.models = []
        self.model_weights = []
        self.net = None

        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            properties = torch.cuda.get_device_properties(self.device)
            total_memory = properties.total_memory
            reserve = 4 * 1024**3
            fraction = min(0.735, (total_memory - reserve - 256 * 1024**2) / total_memory)
            if fraction > 0.0:
                torch.cuda.set_per_process_memory_fraction(
                    fraction, device=self.device
                )
            torch.backends.cudnn.benchmark = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        labels = labels.astype(np.int64, copy=False)
        n = len(labels)
        num_classes = len(self.classes)
        if num_classes == 1:
            return self

        self._prepare_coordinates()
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            device=self.device,
            dtype=torch.uint8,
        )
        label_tensor = torch.as_tensor(
            labels, device=self.device, dtype=torch.long
        )
        hard_targets = F.one_hot(label_tensor, num_classes=num_classes).float()

        sample_sum = torch.zeros(3, dtype=torch.float64, device=self.device)
        sample_square = torch.zeros_like(sample_sum)
        for chunk in images.split(1024):
            pixels = chunk.float().mul_(1.0 / 255.0)
            sample_sum += pixels.sum(dim=(0, 1, 2), dtype=torch.float64)
            sample_square += pixels.square().sum(
                dim=(0, 1, 2), dtype=torch.float64
            )

        mean = sample_sum / (n * 1024)
        variance = sample_square / (n * 1024) - mean.square()
        self.mean = mean.float().view(1, 3, 1, 1)
        self.inv_std = variance.clamp_min(1e-6).rsqrt().float().view(1, 3, 1, 1)
        del pixels, sample_sum, sample_square, label_tensor

        primary, train_second, step_time, primary_epochs = self._train_model(
            images,
            hard_targets,
            int(seed),
            variant=0,
            deadline=deadline,
            widen=8,
            depth=4,
            allow_ensemble=True,
        )
        self.models.append(primary)
        self.model_weights.append(1.0)
        self.net = primary

        remaining = deadline - time.monotonic()
        steps_per_epoch = max(1, n // min(n, self.batch))

        if step_time is not None:
            projected_epochs = remaining / max(
                1e-6, step_time * steps_per_epoch
            )
            if projected_epochs >= 155.0:
                train_second = True

            if train_second and projected_epochs >= 105.0:
                second_width = 8 if projected_epochs >= 205.0 else 6
                secondary, _, _, secondary_epochs = self._train_model(
                    images,
                    hard_targets,
                    int(seed) + 104729,
                    variant=1,
                    deadline=deadline,
                    widen=second_width,
                    depth=4,
                    allow_ensemble=False,
                )

                if secondary_epochs >= 95.0:
                    weight = 0.95 if second_width == 8 else 0.78
                    weight *= min(
                        1.0,
                        math.sqrt(
                            secondary_epochs / max(1.0, 0.85 * primary_epochs)
                        ),
                    )
                    self.models.append(secondary)
                    self.model_weights.append(weight)
                else:
                    del secondary

        del images, hard_targets

        total_weight = sum(self.model_weights)
        self.model_weights = [
            weight / total_weight for weight in self.model_weights
        ]

        if cuda:
            self._synchronize()
            torch.backends.cudnn.benchmark = False
            torch.cuda.empty_cache()

        self._prepare_inference()

        with torch.inference_mode():
            dummy = torch.zeros(
                (1, 32, 32, 3), device=self.device, dtype=torch.uint8
            )
            self._infer(dummy)
            self._infer(dummy)
            self._synchronize()

        return self

    def _prepare_inference(self):
        device = self.device
        axis = torch.arange(32, device=device)
        indices = []
        weights = []

        for dy, dx, weight in (
            (0, 0, 0.44),
            (-2, 0, 0.085),
            (2, 0, 0.085),
            (0, -2, 0.085),
            (0, 2, 0.085),
            (-1, -1, 0.055),
            (-1, 1, 0.055),
            (1, -1, 0.055),
            (1, 1, 0.055),
        ):
            rows = axis + dy
            cols = axis + dx
            rows = torch.where(rows < 0, -rows, rows)
            rows = torch.where(rows > 31, 62 - rows, rows)
            cols = torch.where(cols < 0, -cols, cols)
            cols = torch.where(cols > 31, 62 - cols, cols)
            base = rows[:, None] * 32 + cols[None, :]
            indices.extend((base, base.flip(1)))
            weights.extend((weight * 0.5, weight * 0.5))

        self._view_indices = torch.stack(indices).reshape(-1)
        self._view_weights = torch.tensor(
            weights, dtype=torch.float32, device=device
        ).view(1, -1, 1)
        self._view_count = len(weights)
        self._infer_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )

        self._infer_mean = self.mean.permute(0, 2, 3, 1)
        self._infer_scale = self.inv_std.permute(0, 2, 3, 1)

        levels = torch.arange(
            256, dtype=torch.float32, device=device
        ).view(256, 1)
        self._pixel_lut = (
            (levels / 255.0 - self._infer_mean.reshape(1, 3))
            * self._infer_scale.reshape(1, 3)
        ).to(dtype=self._infer_dtype)
        self._channel_indices = torch.arange(3, device=device).view(1, 1, 3)

    @torch.inference_mode()
    def _infer(self, images):
        n = images.shape[0]
        x = images.reshape(n, 1024, 3)
        x = self._pixel_lut[x.long(), self._channel_indices]
        x = x.index_select(1, self._view_indices)
        x = x.reshape(n * self._view_count, 32, 32, 3).permute(0, 3, 1, 2)

        scores = None
        for model, weight in zip(self.models, self.model_weights):
            logits = model(x).float().reshape(n, self._view_count, -1)
            logits = logits - logits.mean(dim=-1, keepdim=True)
            mean_logits = (logits * self._view_weights).sum(dim=1)
            mean_probs = (
                F.softmax(logits / 0.85, dim=-1) * self._view_weights
            ).sum(dim=1)
            model_scores = (
                0.80 * mean_logits
                + 0.17 * mean_probs.clamp_min(1e-12).log()
            )

            if scores is None:
                scores = model_scores * weight
            else:
                scores.add_(model_scores, alpha=weight)

        return scores.argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None, ...]
        n = len(X)

        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(self.classes) == 1:
            return np.full(n, self.classes[0], dtype=self.classes.dtype)

        if n == 1:
            images = torch.as_tensor(
                np.ascontiguousarray(X),
                device=self.device,
                dtype=torch.uint8,
            )
            indices = self._infer(images).cpu().numpy()
            return self.classes[indices]

        predictions = []
        for begin in range(0, n, 16):
            images = torch.as_tensor(
                np.ascontiguousarray(X[begin:begin + 16]),
                device=self.device,
                dtype=torch.uint8,
            )
            predictions.append(self._infer(images))

        indices = torch.cat(predictions).cpu().numpy()
        return self.classes[indices]
