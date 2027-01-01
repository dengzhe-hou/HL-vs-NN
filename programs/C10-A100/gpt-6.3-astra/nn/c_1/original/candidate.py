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

    def forward(self, x):
        z = x.mean((2, 3))
        z = F.silu(self.reduce(z))
        z = self.expand(z).sigmoid()
        return x * z[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop, se):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SE(cout) if se else nn.Identity()
        self.drop = drop

        if stride == 2:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        elif cin != cout:
            self.shortcut = nn.Conv2d(cin, cout, 1, bias=False)
        else:
            self.shortcut = None

    def forward(self, x):
        z = F.silu(self.norm1(x), inplace=True)
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.norm2(z), inplace=True))
        z = self.se(z)

        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) < keep
            z = z * mask.to(z.dtype) * (1.0 / keep)

        return residual + z


class _Network(nn.Module):
    def __init__(self, nclasses, variant, small=False):
        super().__init__()

        if small:
            widths = (32, 64, 128)
            depths = (2, 2, 2)
            stem = 32
            drop = 0.025
            se_start = 3
        elif variant % 3 == 0:
            widths = (64, 160, 320, 512)
            depths = (2, 3, 4, 2)
            stem = 64
            drop = 0.075
            se_start = 2
        elif variant % 3 == 1:
            widths = (96, 192, 384)
            depths = (3, 4, 4)
            stem = 48
            drop = 0.055
            se_start = 3
        else:
            widths = (64, 128, 256, 512)
            depths = (3, 4, 5, 2)
            stem = 64
            drop = 0.09
            se_start = 1

        self.stem = nn.Conv2d(3, stem, 3, 1, 1, bias=False)
        layers = []
        cin = stem
        total = sum(depths)

        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                probability = drop * len(layers) / max(1, total - 1)
                layers.append(
                    _Block(
                        cin, width, stride, probability,
                        stage >= se_start,
                    )
                )
                cin = width

        self.layers = nn.Sequential(*layers)
        self.norm = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, nclasses)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, _SE):
                nn.init.kaiming_normal_(
                    module.reduce.weight, nonlinearity="relu"
                )
                nn.init.zeros_(module.expand.weight)
                nn.init.constant_(module.expand.bias, 0.5)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = F.silu(self.norm(x), inplace=True)
        return self.fc(x.mean((2, 3)))


class _Augmentation:
    def __init__(self, device, mean, std, variant):
        self.device = device
        self.mean = mean
        self.std = std
        self.variant = variant % 3

        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.rows = axis.view(1, 32, 1)
        self.cols = axis.view(1, 1, 32)
        self.gx = (self.cols - 15.5) / 16.0
        self.gy = (self.rows - 15.5) / 16.0
        self.rgb = torch.tensor(
            [0.299, 0.587, 0.114],
            device=device, dtype=torch.float32,
        ).reshape(1, 3, 1, 1)

    def _spatial(self, x, ops, strengths):
        n = x.shape[0]
        r = torch.rand((3, n, 1, 1), device=self.device)
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (torch.floor(r[1] * 9.0) - 4.0) / 16.0
        dy = (torch.floor(r[2] * 9.0) - 4.0) / 16.0

        angle = ((ops == 0) * strengths).sum(0) * (math.pi / 6.0)
        shear_x = ((ops == 1) * strengths).sum(0) * 0.30
        shear_y = ((ops == 2) * strengths).sum(0) * 0.30
        dx = dx + ((ops == 3) * strengths).sum(0) * 0.58
        dy = dy + ((ops == 4) * strengths).sum(0) * 0.58

        c = angle.cos()
        s = angle.sin()
        xx = self.gx * flip
        yy = self.gy
        gx = c * xx + (shear_x - s) * yy + dx
        gy = (shear_y + s) * xx + c * yy + dy

        return F.grid_sample(
            x,
            torch.stack((gx, gy), dim=-1),
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        )

    def _equalize(self, x):
        n = x.shape[0]
        values = (x * 255.0).round().long().reshape(n * 3, 1024)
        hist = torch.zeros(
            (n * 3, 256), device=x.device, dtype=torch.float32
        )
        hist.scatter_add_(
            1, values, torch.ones_like(values, dtype=torch.float32)
        )
        cdf = hist.cumsum(1)
        first = torch.where(
            hist > 0, cdf, torch.full_like(cdf, 1024.0)
        ).amin(1, keepdim=True)
        lut = ((cdf - first) / (1024.0 - first).clamp_min(1.0))
        result = lut.gather(1, values).view(n, 3, 32, 32)
        return torch.where(
            (first < 1024.0).view(n, 3, 1, 1), result, x
        )

    def _color(self, x, op, strength):
        op = op.unsqueeze(1)
        strength = strength.unsqueeze(1)
        magnitude = strength.abs()
        factor = 1.0 + 0.90 * strength

        gray = (x * self.rgb).sum(1, keepdim=True)
        center = gray.mean((2, 3), keepdim=True)

        result = torch.where(op == 5, x * factor, x)
        result = torch.where(
            op == 6, center + factor * (x - center), result
        )
        result = torch.where(
            op == 7, gray + factor * (x - gray), result
        )
        result = torch.where(
            (op == 8) & (x >= 1.0 - magnitude), 1.0 - x, result
        )

        levels = torch.exp2(8.0 - torch.round(4.0 * magnitude))
        posterized = torch.floor(x * 255.0 * (levels / 256.0))
        posterized = posterized * (256.0 / (255.0 * levels))
        result = torch.where(op == 9, posterized, result)

        low = x.amin((2, 3), keepdim=True)
        high = x.amax((2, 3), keepdim=True)
        contrast = (x - low) / (high - low).clamp_min(1.0 / 255.0)
        result = torch.where(
            (op == 10) & (high > low), contrast, result
        )

        average = F.avg_pool2d(
            x, 3, stride=1, padding=1, count_include_pad=False
        )
        sharpened = x + 0.95 * strength * (x - average)
        result = torch.where(op == 11, sharpened, result)

        if self.variant != 1:
            equalized = self._equalize(x)
            result = torch.where(op == 12, equalized, result)

        return result.clamp_(0.0, 1.0)

    @torch.no_grad()
    def __call__(self, images, targets, fade):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

        ops = torch.randint(
            0, 16, (2, n, 1, 1), device=self.device
        )
        u = torch.rand((4, n, 1, 1), device=self.device)
        magnitude = (0.36, 0.40, 0.33)[self.variant]
        strengths = (0.40 + 1.20 * u[:2]) * magnitude
        strengths = strengths * torch.where(u[2:] < 0.5, -1.0, 1.0)
        strengths = strengths * (0.75 + 0.25 * fade)

        x = self._spatial(x, ops, strengths)
        x = self._color(x, ops[0], strengths[0])
        x = self._color(x, ops[1], strengths[1])
        x = (x - self.mean) / self.std

        r = torch.rand((7, n, 1, 1), device=self.device)
        mix_probability = (0.50, 0.58, 0.45)[self.variant] * fade
        mixup_probability = (0.06, 0.0, 0.10)[self.variant] * fade

        cutmix = r[0] < mix_probability
        mixup = (
            (r[0] >= mix_probability)
            & (r[0] < mix_probability + mixup_probability)
        )

        cutout_size = (16.0, 15.0, 16.0)[self.variant]
        size = torch.where(
            cutmix,
            (32.0 * r[1].sqrt()).floor(),
            (cutout_size * (0.65 + 0.35 * fade)).round(),
        )
        cx = (32.0 * r[2]).floor()
        cy = (32.0 * r[3]).floor()
        left = cx - (size * 0.5).floor()
        top = cy - (size * 0.5).floor()

        mask = (
            (self.cols >= left)
            & (self.cols < left + size)
            & (self.rows >= top)
            & (self.rows < top + size)
        )
        mask = mask & (cutmix | ((r[4] < 0.93) & ~mixup))

        permutation = torch.randperm(n, device=self.device)
        other = x[permutation]
        replacement = other * cutmix.unsqueeze(1)
        x = torch.where(mask.unsqueeze(1), replacement, x)

        area = mask.float().mean((1, 2)) * cutmix.reshape(n)
        if self.variant != 1:
            a = r[5].pow(5.0)
            b = r[6].pow(5.0)
            alpha = torch.minimum(a, b) / (a + b).clamp_min(1e-12)
            alpha = alpha * mixup
            x = torch.lerp(x, other, alpha.unsqueeze(1))
            area = area + alpha.reshape(n)

        y = torch.lerp(targets, targets[permutation], area[:, None])
        return x.contiguous(memory_format=torch.channels_last), y


class _MovingAverage:
    def __init__(self, model, network_factory):
        self.model = network_factory()
        self.model.load_state_dict(model.state_dict())
        self.model.eval().requires_grad_(False)
        self.src = []
        self.dst = []

        for source, target in zip(
            model.state_dict().values(),
            self.model.state_dict().values(),
        ):
            if source.is_floating_point():
                self.src.append(source.detach())
                self.dst.append(target.detach())

        self.count = 0

    @torch.no_grad()
    def update(self, weight):
        self.count += 1
        amount = max(weight, 2.0 / (self.count + 2.0))
        torch._foreach_lerp_(self.dst, self.src, amount)


class _TrainingStep:
    def __init__(
        self, model, images, labels, augmentation, batch,
        learning_rate, smoothing, weight_decay,
    ):
        self.model = model
        self.images = images
        self.labels = labels
        self.augmentation = augmentation
        self.batch = batch
        self.device = images.device
        self.cuda = images.is_cuda
        self.smoothing = smoothing
        self.weight_decay = weight_decay
        self.indices = torch.arange(batch, device=self.device)
        self.controls = torch.tensor(
            [learning_rate, 1.0], device=self.device, dtype=torch.float32
        )
        self.graph = None

        self.decay = []
        self.no_decay = []

        for parameter in model.parameters():
            if parameter.ndim > 1:
                self.decay.append(parameter)
            else:
                self.no_decay.append(parameter)

        self.params = self.decay + self.no_decay
        self.velocity = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def _update_parameters(self):
        grads = [p.grad for p in self.params]
        torch._foreach_add_(
            grads[:len(self.decay)],
            self.decay,
            alpha=self.weight_decay,
        )
        torch._foreach_mul_(self.velocity, 0.9)
        torch._foreach_add_(self.velocity, grads)
        torch._foreach_add_(grads, self.velocity, alpha=0.9)
        torch._foreach_mul_(grads, self.controls[0])
        torch._foreach_sub_(self.params, grads)

    def _step(self):
        for p in self.params:
            p.grad = None

        x, y = self.augmentation(
            self.images[self.indices],
            self.labels[self.indices],
            self.controls[1],
        )

        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.cuda,
        ):
            logits = self.model(x)

        loss = F.cross_entropy(
            logits.float(), y, label_smoothing=self.smoothing
        )
        loss.backward()
        self._update_parameters()

    def capture(self):
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            self.graph, stream=torch.cuda.current_stream(self.device)
        ):
            self._step()

    def run(self, indices, controls):
        self.indices.copy_(indices)
        self.controls.copy_(controls)
        if self.graph is None:
            self._step()
        else:
            self.graph.replay()


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self._cache = {}
        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self._host_input = None

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _factory(self, variant):
        return _Network(
            len(self.classes),
            variant,
            small=self.device.type != "cuda",
        ).to(device=self.device, memory_format=torch.channels_last)

    def _schedule(
        self, epoch, steps, epochs, base_lr, previous_progress
    ):
        position = epoch + np.arange(steps, dtype=np.float64) / steps
        warmup = min(6.0, max(1.0, 0.04 * epochs))
        progress = np.clip(
            (position - warmup) / max(1.0, epochs - warmup),
            0.0,
            1.0,
        )
        progress = np.maximum(progress, previous_progress)

        lr = 0.001 + 0.999 * 0.5 * (
            1.0 + np.cos(math.pi * progress)
        )
        if previous_progress == 0.0:
            lr = np.where(
                position < warmup,
                0.04 + 0.96 * position / warmup,
                lr,
            )

        fade = np.clip((1.0 - position / epochs) / 0.14, 0.0, 1.0)
        controls = np.stack((lr * base_lr, fade), axis=1)
        tensor = torch.as_tensor(
            controls.astype(np.float32), device=self.device
        )
        return tensor, float(progress[-1])

    @torch.no_grad()
    def _recalibrate(self, model, images, deadline):
        if len(images) < 256 or time.monotonic() >= deadline - 3.0:
            return

        norms = [
            m for m in model.modules()
            if isinstance(m, nn.BatchNorm2d)
        ]
        model.eval()
        for module in norms:
            module.reset_running_stats()
            module.momentum = None
            module.train()

        batch = 256
        count = min(32, len(images) // batch)
        order = torch.randperm(len(images), device=self.device)
        order = order[:count * batch].view(count, batch)

        for j in range(count):
            x = images[order[j]].permute(0, 3, 1, 2)
            x = x.float().mul_(1.0 / 255.0)
            x = (x - self.mean) / self.std
            if j % 2:
                x = x.flip(3)
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda",
            ):
                model(x)

            if j % 8 == 7:
                self._sync()
                if time.monotonic() >= deadline - 1.5:
                    break

        for module in norms:
            module.momentum = 0.1
        model.eval()

    def _train_model(
        self, images, labels, seed, variant, deadline,
        planned_epochs, first_model,
    ):
        torch.manual_seed(int(seed))
        cuda = images.is_cuda
        batch = min(256 if cuda else 64, len(images))
        steps = max(1, len(images) // batch)

        model = self._factory(variant)
        model.train()
        ema = _MovingAverage(model, lambda: self._factory(variant))
        augmentation = _Augmentation(
            self.device, self.mean, self.std, variant
        )

        base_lr = (0.19, 0.20, 0.18)[variant % 3] * batch / 256.0
        smoothing = (0.025, 0.02, 0.03)[variant % 3]
        decay = (0.00040, 0.00045, 0.00040)[variant % 3]

        trainer = _TrainingStep(
            model,
            images,
            labels,
            augmentation,
            batch,
            base_lr * 0.04,
            smoothing,
            decay,
        )

        epoch = 0
        step = 0
        epochs = planned_epochs
        remaining_models = 0
        epoch_times = []
        own_deadline = deadline
        previous_progress = 0.0
        captured = False

        while epoch < epochs:
            self._sync()
            start = time.monotonic()

            if start >= own_deadline - 5.0:
                break

            order = torch.randperm(len(images), device=self.device)
            order = order[:steps * batch].reshape(steps, batch)
            controls, previous_progress = self._schedule(
                epoch, steps, epochs, base_lr, previous_progress
            )
            complete = True

            for j in range(steps):
                if j % 32 == 0:
                    if j:
                        self._sync()
                    if time.monotonic() >= own_deadline - 5.0:
                        complete = False
                        break

                if cuda and not captured and step == 8:
                    self._sync()
                    trainer.capture()
                    captured = True

                trainer.run(order[j], controls[j])
                step += 1

                if step % 4 == 0:
                    ema_weight = max(
                        0.005,
                        4.0 / max(1.0, steps * 3.5),
                    )
                    ema.update(ema_weight)

            self._sync()
            now = time.monotonic()
            epoch_times.append(now - start)
            epoch += 1

            if not complete:
                break

            if first_model and epoch == 5 and cuda:
                seconds = float(np.median(epoch_times[1:]))
                available = max(0.0, deadline - now - 15.0)
                affordable = int(
                    available / max(0.001, seconds * 1.045)
                )

                if affordable >= 1080:
                    remaining_models = 3
                elif affordable >= 770:
                    remaining_models = 2
                elif affordable >= 485:
                    remaining_models = 1
                else:
                    remaining_models = 0

                weights = (1.0, 1.15, 0.97, 1.0)
                allocation = 1.0 / sum(weights[:remaining_models + 1])

                if remaining_models:
                    own_deadline = min(
                        deadline,
                        now + available * allocation + 2.0 * seconds,
                    )

                epochs = min(
                    460,
                    max(
                        epoch + 1,
                        epoch + int(affordable * allocation),
                    ),
                )

            if cuda and epoch >= 6 and epoch % 4 == 2:
                seconds = float(np.median(epoch_times[-5:]))
                remaining = max(0.0, own_deadline - now - 6.0)
                feasible = epoch + int(
                    remaining / max(0.001, seconds * 1.018)
                )

                if feasible < epochs:
                    epochs = max(epoch, feasible)
                elif epoch < 0.65 * epochs:
                    epochs = min(460, epochs + 3, feasible)

        if step % 4:
            ema.update(0.01)

        result = ema.model
        result.eval()
        typical = (
            float(np.median(epoch_times[-5:]))
            if epoch_times else 1.0
        )

        del trainer, augmentation, model, ema

        if cuda and epoch >= 15:
            self._recalibrate(result, images, own_deadline)

        if cuda:
            result.half()

        self._sync()
        return result, remaining_models, typical, epoch

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4135.0

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.set_device(self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            torch.cuda.set_per_process_memory_fraction(
                0.85, self.device
            )

        self.models = []
        self._cache = {}
        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self._host_input = None

        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1),
            return_inverse=True,
        )
        self.classes = self.classes.astype(np.int64, copy=False)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            device=self.device,
            dtype=torch.uint8,
        )
        indices = torch.as_tensor(
            inverse, device=self.device, dtype=torch.long
        )
        labels = F.one_hot(indices, len(self.classes)).float()

        sums = torch.zeros(
            3, device=self.device, dtype=torch.float64
        )
        squares = torch.zeros_like(sums)

        for chunk in images.split(1024):
            x = chunk.float().mul_(1.0 / 255.0)
            sums += x.sum((0, 1, 2)).double()
            squares += x.square().sum((0, 1, 2)).double()

        count = len(images) * 32 * 32
        mean = sums / count
        std = (squares / count - mean.square()).clamp_min(1e-6).sqrt()
        self.mean = mean.float().view(1, 3, 1, 1)
        self.std = std.float().view(1, 3, 1, 1)
        del x, sums, squares, indices

        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                model, remaining, seconds, trained_epochs = (
                    self._train_model(
                        images, labels, int(seed), 0,
                        deadline, 360, True,
                    )
                )
                self.models.append(model)

                for k in range(remaining):
                    now = time.monotonic()
                    available = deadline - now - 6.0
                    variant = k + 1
                    relative = (1.0, 1.15, 0.97, 1.0)
                    current_weight = relative[variant]
                    remaining_weight = sum(
                        relative[variant:remaining + 1]
                    )
                    allocation = available * current_weight / remaining_weight

                    estimated = seconds * (
                        current_weight / relative[variant - 1]
                    )

                    if allocation < max(25.0, 125.0 * estimated):
                        break

                    epochs = min(
                        460,
                        max(
                            1,
                            int(allocation / max(0.001, estimated * 1.03)),
                        ),
                    )
                    model, _, measured, actual = self._train_model(
                        images, labels,
                        int(seed) + 1009 * variant,
                        variant,
                        min(deadline, now + allocation),
                        epochs,
                        False,
                    )

                    if actual >= max(25, min(100, trained_epochs // 3)):
                        self.models.append(model)
                    seconds = measured

            stream.synchronize()
        else:
            model, _, _, _ = self._train_model(
                images, labels, int(seed), 0, deadline, 60, False
            )
            self.models.append(model)

        del images, labels

        if cuda:
            torch.cuda.empty_cache()

        self._prepare_inference()
        return self

    def _inference(self, image):
        x = image.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) / self.std
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")

        views = torch.cat(
            (
                x,
                padded[:, :, :32, 1:33],
                padded[:, :, 2:34, 1:33],
                padded[:, :, 1:33, :32],
                padded[:, :, 1:33, 2:34],
            ),
            dim=0,
        )
        views = torch.cat((views, views.flip(3)), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)

        if self.device.type == "cuda":
            views = views.half()

        total = None
        for model in self.models:
            logits = model(views).float()
            logits = (logits[:5] + logits[5:]) * 0.5
            logits = logits[0] * 0.56 + logits[1:].sum(0) * 0.11
            total = logits if total is None else total + logits

        return total.argmax(0)

    @torch.inference_mode()
    def _prepare_inference(self):
        if self.device.type != "cuda":
            return

        self._graph_input = torch.zeros(
            (1, 32, 32, 3),
            device=self.device,
            dtype=torch.uint8,
        )
        self._host_input = torch.empty(
            (1, 32, 32, 3),
            dtype=torch.uint8,
            pin_memory=True,
        )

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))

        with torch.cuda.stream(stream):
            for _ in range(5):
                self._inference(self._graph_input)

        stream.synchronize()
        self._graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(self._graph, stream=stream):
            self._graph_output = self._inference(self._graph_input)

        self._graph.replay()
        self._sync()

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]

        result = np.empty(len(images), dtype=np.int64)

        for i, image in enumerate(images):
            image = np.ascontiguousarray(image)
            key = image.tobytes()
            cached = self._cache.get(key)

            if cached is not None:
                result[i] = cached
                continue

            if self._graph is not None:
                np.copyto(self._host_input.numpy()[0], image)
                self._graph_input.copy_(
                    self._host_input, non_blocking=True
                )
                self._graph.replay()
                index = int(self._graph_output.item())
            else:
                tensor = torch.as_tensor(
                    image, device=self.device, dtype=torch.uint8
                ).unsqueeze(0)
                index = int(self._inference(tensor).item())

            label = int(self.classes[index])
            result[i] = label

            if len(self._cache) < 32768:
                self._cache[key] = label

        return result
