import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _WideBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, drop_rate):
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
        z = self.conv2(F.silu(self.bn2(z), inplace=True))
        if self.training and self.drop_rate > 0.0:
            keep = 1.0 - self.drop_rate
            mask = torch.empty(
                (z.shape[0], 1, 1, 1), device=z.device, dtype=z.dtype
            ).bernoulli_(keep).div_(keep)
            z = z * mask
        return residual + z


class _WideResNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        layers = []
        channels = 16
        for width, stride in ((128, 1), (256, 2), (512, 2)):
            for j in range(4):
                drop = 0.0 if j == 0 else 0.055 * len(layers) / 11.0
                layers.append(
                    _WideBlock(
                        channels, width, stride if j == 0 else 1, drop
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
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch = 256
        self.net = None
        self._graph = None
        self._static_input = None
        self._static_output = None

    def _prepare_coordinates(self):
        axis = torch.arange(32, device=self.device, dtype=torch.float32)
        self._row = axis.view(1, 32, 1)
        self._col = axis.view(1, 1, 32)
        self._x = self._col - 15.5
        self._y = self._row - 15.5
        self._gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=self.device
        ).view(1, 3, 1, 1)

    def _geometric(self, x, strength):
        n = x.shape[0]
        r = torch.rand((7, n, 1, 1), device=x.device)
        dx = torch.floor(r[0] * 9.0) - 4.0
        dy = torch.floor(r[1] * 9.0) - 4.0
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = r[3]
        magnitude = (2.0 * r[4] - 1.0) * strength

        angle = magnitude * (math.pi / 8.0) * (op < 0.15)
        shear_x = magnitude * 0.25 * ((op >= 0.15) & (op < 0.24))
        shear_y = magnitude * 0.25 * ((op >= 0.24) & (op < 0.33))
        zoom = (op >= 0.33) & (op < 0.49)
        scale = 1.0 + (0.17 * magnitude - 0.035 * strength) * zoom
        dx = dx + magnitude * 4.0 * ((op >= 0.49) & (op < 0.55))
        dy = dy + magnitude * 4.0 * ((op >= 0.55) & (op < 0.61))

        cosine = torch.cos(angle) * scale
        sine = torch.sin(angle) * scale
        gx = (cosine * self._x + (shear_x - sine) * self._y) * flip + dx
        gy = (sine + shear_y) * self._x + cosine * self._y + dy
        grid = torch.stack((gx, gy), dim=-1).mul_(1.0 / 16.0)

        return F.grid_sample(
            x, grid, mode="bilinear", padding_mode="reflection",
            align_corners=False
        )

    def _photometric(self, x, strength):
        n = x.shape[0]
        r = torch.rand((5, n, 1, 1, 1), device=x.device)
        op = r[0]
        amount = (r[1] * 2.0 - 1.0) * strength
        gray = (x * self._gray_weights).sum(dim=1, keepdim=True)
        center = gray.mean(dim=(2, 3), keepdim=True)

        brightness = 1.0 + 0.62 * amount * (op < 0.15)
        contrast = 1.0 + 0.75 * amount * ((op >= 0.15) & (op < 0.30))
        saturation = 1.0 + 0.90 * amount * ((op >= 0.30) & (op < 0.46))

        x = gray + (x - gray) * saturation
        x = center + (x - center) * contrast
        x = (x * brightness).clamp_(0.0, 1.0)

        solar = (op >= 0.46) & (op < 0.53)
        threshold = 1.0 - strength * (0.15 + 0.55 * r[2])
        x = torch.where(solar & (x >= threshold), 1.0 - x, x)

        poster = (op >= 0.53) & (op < 0.60)
        levels = torch.where(r[2] < 0.5, 16.0, 32.0)
        quantized = torch.floor(x * (levels - 1.0) + 0.5) / (levels - 1.0)
        x = torch.where(poster, x + strength * (quantized - x), x)

        auto = (op >= 0.60) & (op < 0.69)
        low = x.amin(dim=(2, 3), keepdim=True)
        high = x.amax(dim=(2, 3), keepdim=True)
        adjusted = (x - low) / (high - low).clamp_min_(0.08)
        x = torch.where(auto, x + strength * (adjusted - x), x)

        color_shift = (op >= 0.69) & (op < 0.78)
        shift = torch.rand((n, 3, 1, 1), device=x.device) - 0.5
        x = x + color_shift * shift * (0.24 * strength)

        grayscale = (op >= 0.78) & (op < 0.82)
        x = torch.where(grayscale, x + strength * (gray - x), x)

        sharp = (op >= 0.82) & (op < 0.89)
        blurred = F.avg_pool2d(
            x, kernel_size=3, stride=1, padding=1, count_include_pad=False
        )
        sharp_amount = (r[3] * 1.65 - 0.55) * strength
        x = torch.where(sharp, x + sharp_amount * (x - blurred), x)
        return x.clamp_(0.0, 1.0)

    def _augment(self, images, targets, strength, mode, rng):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = self._geometric(x, strength)
        x = self._photometric(x, strength)
        x = (x - self.mean) * self.inv_std
        n = x.shape[0]

        if mode == 1:
            r = torch.rand((3, n, 1, 1), device=x.device)
            width = (r[0].sqrt() * 32.0).floor().clamp_min_(1.0)
            cx = (r[1] * 32.0).floor()
            cy = (r[2] * 32.0).floor()
            half = (width * 0.5).floor()
            left = (cx - half).clamp_min_(0.0)
            right = (cx - half + width).clamp_max_(32.0)
            top = (cy - half).clamp_min_(0.0)
            bottom = (cy - half + width).clamp_max_(32.0)

            mask = (
                (self._row >= top)
                & (self._row < bottom)
                & (self._col >= left)
                & (self._col < right)
            )
            permutation = torch.randperm(n, device=x.device)
            x = torch.where(mask.unsqueeze(1), x[permutation], x)
            fraction = ((right - left) * (bottom - top)).reshape(n, 1)
            fraction = fraction * (1.0 / 1024.0)
            targets = torch.lerp(targets, targets[permutation], fraction)

        elif mode == 2:
            fraction = float(rng.beta(0.2, 0.2))
            fraction = min(fraction, 1.0 - fraction)
            permutation = torch.randperm(n, device=x.device)
            x = torch.lerp(x, x[permutation], fraction)
            targets = torch.lerp(targets, targets[permutation], fraction)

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

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4120.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        cuda = self.device.type == "cuda"

        self._graph = None
        self._static_input = None
        self._static_output = None
        self.net = None

        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False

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
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        label_tensor = torch.as_tensor(
            labels, device=self.device, dtype=torch.long
        )
        targets = F.one_hot(label_tensor, num_classes=num_classes).float()
        targets.mul_(0.95).add_(0.05 / num_classes)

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
        del pixels, sample_sum, sample_square, chunk

        net = _WideResNet(num_classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        net.train()
        ema = _WideResNet(num_classes).to(
            device=self.device, memory_format=torch.channels_last
        )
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

        batch = min(self.batch, n)
        peak_lr = 0.1 * batch / 128.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 5e-4},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=peak_lr * 0.1,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )
        scaler = torch.amp.GradScaler(
            "cuda", enabled=cuda, init_scale=4096.0, growth_interval=1500
        )

        steps_per_epoch = max(1, n // batch)
        maximum_steps = 320 * steps_per_epoch
        planned_steps = maximum_steps
        warmup_steps = 5 * steps_per_epoch
        step = 0
        progress = 0.0
        seconds_per_step = None
        last_time = time.monotonic()
        last_step = 0
        stop = False

        while step < planned_steps and not stop:
            order = torch.randperm(n, device=self.device)
            for index in order[:steps_per_epoch * batch].split(batch):
                if step >= planned_steps:
                    break

                if step % 32 == 0 or step == 8:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    remaining = deadline - now
                    if remaining <= 3.0:
                        stop = True
                        break

                    if step > last_step:
                        measured = (now - last_time) / (step - last_step)
                        if step >= 32:
                            if seconds_per_step is None:
                                seconds_per_step = measured
                            else:
                                seconds_per_step = (
                                    0.85 * seconds_per_step + 0.15 * measured
                                )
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
                                    int(
                                        0.8 * planned_steps
                                        + 0.2 * estimated_total
                                    ),
                                )
                            if remaining < 90.0:
                                planned_steps = min(
                                    planned_steps, step + max(1, available)
                                )
                        last_time = now
                        last_step = step

                if seconds_per_step is not None and step % 8 == 0:
                    if time.monotonic() + 10.0 * seconds_per_step >= deadline:
                        stop = True
                        break

                progress = max(progress, min(1.0, step / max(1, planned_steps)))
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
                        0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                strength = min(1.0, 0.55 + 4.5 * progress)
                strength *= 1.0 - 0.80 * max(
                    0.0, (progress - 0.87) / 0.13
                )
                mixing = min(1.0, max(0.0, (0.91 - progress) / 0.17))
                choice = rng.random()
                if choice < 0.38 * mixing:
                    mode = 1
                elif choice < 0.45 * mixing:
                    mode = 2
                else:
                    mode = 0

                x, y = self._augment(
                    images[index], targets[index], strength, mode, rng
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type, dtype=torch.float16, enabled=cuda
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 4 == 0:
                    ema_decay = min(0.975, (step + 4.0) / (step + 40.0))
                    self._update_ema(averaged, current, ema_decay)

            if time.monotonic() >= deadline:
                break

        if step < 4:
            ema.load_state_dict(net.state_dict())

        self.net = ema.eval()
        del optimizer, scaler, net, averaged, current, images, targets, label_tensor
        del decay_params, other_params, parameter

        if cuda:
            self.net.half()
            for module in self.net.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.float()
            torch.cuda.synchronize()

        self._prepare_inference()
        with torch.inference_mode():
            self._static_input = torch.zeros(
                (1, 32, 32, 3), device=self.device, dtype=torch.uint8
            )
            if cuda:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(4):
                        self._infer(self._static_input)
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph, stream=stream):
                    self._static_output = self._infer(self._static_input)
                self._graph.replay()
                torch.cuda.synchronize()
            else:
                self._infer(self._static_input)
        return self

    def _prepare_inference(self):
        device = self.device
        axis = torch.arange(32, device=device)
        indices = []
        weights = []

        for dy, dx, weight in (
            (0, 0, 0.44),
            (-2, 0, 0.095),
            (2, 0, 0.095),
            (0, -2, 0.095),
            (0, 2, 0.095),
            (-1, -1, 0.045),
            (-1, 1, 0.045),
            (1, -1, 0.045),
            (1, 1, 0.045),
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

    @torch.inference_mode()
    def _infer(self, images):
        n = images.shape[0]
        x = images.float().mul_(1.0 / 255.0)
        x.sub_(self._infer_mean).mul_(self._infer_scale)
        x = x.to(dtype=self._infer_dtype)
        x = x.reshape(n, 1024, 3).index_select(1, self._view_indices)
        x = x.reshape(n * self._view_count, 32, 32, 3).permute(0, 3, 1, 2)
        logits = self.net(x).float().reshape(n, self._view_count, -1)
        scores = (logits * self._view_weights).sum(dim=1)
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

        if n == 1 and self._graph is not None:
            self._static_input.copy_(torch.from_numpy(np.ascontiguousarray(X)))
            self._graph.replay()
            return self.classes[self._static_output.cpu().numpy()]

        predictions = []
        for begin in range(0, n, 16):
            images = torch.as_tensor(
                np.ascontiguousarray(X[begin:begin + 16]),
                device=self.device,
                dtype=torch.uint8,
            )
            predictions.append(self._infer(images))

        indices = predictions[0] if len(predictions) == 1 else torch.cat(predictions)
        return self.classes[indices.cpu().numpy()]
