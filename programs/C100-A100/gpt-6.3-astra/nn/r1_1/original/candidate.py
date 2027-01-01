import os
import time
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(32, channels // 8)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * (2.0 * torch.sigmoid(s))[:, :, None, None]


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin, momentum=0.1)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout, momentum=0.1)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SqueezeExcite(cout)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.drop = drop

    def forward(self, x):
        a = F.silu(self.bn1(x))
        shortcut = x if self.shortcut is None else self.shortcut(a)
        a = self.conv1(a)
        a = self.conv2(F.silu(self.bn2(a)))
        a = self.se(a)
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.empty(
                (a.shape[0], 1, 1, 1), device=a.device, dtype=a.dtype
            ).bernoulli_(keep)
            a = a * mask * (1.0 / keep)
        return shortcut + a


class _WideResNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        blocks = []
        cin = 64
        for stage, cout in enumerate((128, 256, 512)):
            for j in range(4):
                stride = 2 if stage > 0 and j == 0 else 1
                drop = 0.10 * len(blocks) / 11.0
                blocks.append(_WideBlock(cin, cout, stride, drop))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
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
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, _SqueezeExcite):
                nn.init.kaiming_normal_(m.reduce.weight, nonlinearity="relu")
                nn.init.zeros_(m.expand.weight)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = F.silu(self.bn(x))
        return self.head(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, batch, mean, std):
        self.device = device
        self.batch = batch
        self.mean = mean
        self.invstd = std.reciprocal()
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.x = axis.view(1, 1, 32)
        self.y = axis.view(1, 32, 1)
        self.cx = self.x - 15.5
        self.cy = self.y - 15.5
        self.base = (
            torch.arange(batch, device=device, dtype=torch.long)
            .view(batch, 1, 1) * 1024
        )
        self.bins = torch.arange(
            256, device=device, dtype=torch.float32
        ).view(1, 1, 256)

    @staticmethod
    def _reflect(a):
        a = a.remainder(62)
        return torch.minimum(a, 62 - a)

    def _geometry(self, images, strength):
        n = images.shape[0]
        r = torch.rand((9, n, 1, 1), device=self.device)
        op = (r[0] * 5).long()
        active = r[1] < (0.52 * strength)
        magnitude = (r[2] * 2.0 - 1.0) * (0.45 + 0.55 * r[3])
        magnitude = magnitude * active
        angle = magnitude * (op == 0) * (math.pi / 6.0)
        cosine = angle.cos()
        sine = angle.sin()
        sx = magnitude * (op == 1) * 0.30
        sy = magnitude * (op == 2) * 0.30
        tx = magnitude * (op == 3) * 8.0
        ty = magnitude * (op == 4) * 8.0
        dx = (r[4] * 9).floor() - 4.0
        dy = (r[5] * 9).floor() - 4.0
        flip = torch.where(r[6] < 0.5, -1.0, 1.0)
        x = self.cx * flip
        y = self.cy
        xx = (cosine * x + (sine + sx) * y + tx + dx + 15.5)
        yy = ((sy - sine) * x + cosine * y + ty + dy + 15.5)
        xx = self._reflect(xx.round().long())
        yy = self._reflect(yy.round().long())
        indices = self.base[:n] + yy * 32 + xx
        return images.reshape(-1, 3)[indices]

    def _photometric(self, raw, strength):
        n = raw.shape[0]
        r = torch.rand((7, n, 1, 1, 1), device=self.device)
        op = (r[0] * 9).long()
        op = torch.where(r[1] < 0.78 * strength, op, -1)
        mag = (0.2 + 0.8 * r[2])
        sign = torch.where(r[3] < 0.5, -1.0, 1.0)
        factor = 1.0 + 0.85 * mag * sign
        x = raw.float()
        gray = (
            x[..., 0:1] * 0.299 +
            x[..., 1:2] * 0.587 +
            x[..., 2:3] * 0.114
        )
        center = gray.mean((1, 2), keepdim=True)
        result = torch.where(op == 0, x * factor, x)
        result = torch.where(op == 1, gray + factor * (x - gray), result)
        result = torch.where(op == 2, center + factor * (x - center), result)

        blurred = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False
        ).permute(0, 2, 3, 1)
        result = torch.where(
            op == 3, x + (factor - 1.0) * (x - blurred), result
        )
        threshold = 256.0 - 192.0 * mag
        result = torch.where((op == 4) & (x >= threshold), 255.0 - x, result)
        levels = torch.exp2((mag * 4.0).round())
        result = torch.where(op == 5, (x / levels).floor() * levels, result)

        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        auto = (x - lo) * (255.0 / (hi - lo).clamp_min(1.0))
        auto = torch.where(hi > lo, auto, x)
        result = torch.where(op == 6, auto, result)

        values = raw.reshape(n, 1024, 3).transpose(1, 2).long()
        hist = torch.zeros((n, 3, 256), device=self.device, dtype=torch.float32)
        hist.scatter_add_(2, values, torch.ones_like(values, dtype=torch.float32))
        cdf = hist.cumsum(2)
        first = torch.where(cdf > 0, cdf, 1024.0).amin(2, keepdim=True)
        lut = ((cdf - first) * (255.0 / (1024.0 - first).clamp_min(1.0)))
        lut = torch.where(first < 1024.0, lut.clamp(0, 255), self.bins)
        equal = lut.gather(2, values).transpose(1, 2).reshape(n, 32, 32, 3)
        result = torch.where(op == 7, equal, result)
        result = torch.where(op == 8, 255.0 - x, result)

        jitter = 1.0 + (r[4] - 0.5) * 0.18 * strength
        offset = (r[5] - 0.5) * 12.0 * strength
        result = (result * jitter + offset).clamp_(0.0, 255.0)
        return (result - self.mean) * self.invstd

    def _box(self, n, width):
        center = torch.randint(
            0, 32, (2, n, 1, 1), device=self.device
        )
        x0 = center[0] - width // 2
        y0 = center[1] - width // 2
        return (
            (self.x >= x0) & (self.x < x0 + width) &
            (self.y >= y0) & (self.y < y0 + width)
        )

    def __call__(self, images, labels, strength, mix_strength, rng):
        n = images.shape[0]
        raw = self._geometry(images, strength)
        x = self._photometric(raw, strength)
        choice = rng.random()
        if choice < 0.48 * mix_strength:
            width = (
                torch.rand((n, 1, 1), device=self.device).sqrt() * 32
            ).round().long()
            mask = self._box(n, width)
            fraction = mask.float().mean((1, 2)).unsqueeze(1)
            x = torch.where(mask.unsqueeze(3), x.flip(0), x)
            labels = labels.lerp(labels.flip(0), fraction)
        elif choice < 0.62 * mix_strength:
            lam = float(rng.beta(0.2, 0.2))
            lam = min(lam, 1.0 - lam)
            x = x.lerp(x.flip(0), lam)
            labels = labels.lerp(labels.flip(0), lam)
        else:
            width = max(6, int(round(16 * strength)))
            mask = self._box(n, width)
            active = (
                torch.rand((n, 1, 1), device=self.device) < 0.88 * strength
            )
            x.masked_fill_((mask & active).unsqueeze(3), 0.0)
        return x.permute(0, 3, 1, 2), labels


class Classifier:
    def __init__(self):
        default_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(os.getenv("HL_DEVICE", default_device))
        self.batch = 256
        self._graph = None

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4110.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.set_device(self.device if self.device.index is not None else 0)
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        num_classes = len(self.classes)
        n = len(encoded)
        self.batch = min(256, n)
        b = self.batch
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )
        targets = F.one_hot(targets, num_classes).float()

        mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 1, 1, 3) * 255.0
        std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 1, 1, 3) * 255.0
        self._mean = mean
        self._invstd = std.reciprocal()
        augment = _Augment(self.device, b, mean, std)

        net = _WideResNet(num_classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _WideResNet(num_classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        decay = []
        no_decay = []
        for parameter in net.parameters():
            if parameter.ndim > 1:
                decay.append(parameter)
            else:
                no_decay.append(parameter)

        peak_lr = 0.18 * (b / 256.0)
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=peak_lr,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        source_tensors = [
            t.detach() for t in itertools_chain(net.parameters(), net.buffers())
            if t.is_floating_point()
        ]
        ema_tensors = [
            t.detach() for t in itertools_chain(ema.parameters(), ema.buffers())
            if t.is_floating_point()
        ]

        steps_per_epoch = max(1, n // b)
        max_epochs = 480
        max_steps = max_epochs * steps_per_epoch
        warmup_steps = 5 * steps_per_epoch
        completed = 0
        ema_updates = 0
        training_start = time.monotonic()
        train_budget = max(1.0, deadline - training_start)
        step_seconds = 0.0
        progress = 0.0
        stop = False
        amp_dtype = torch.bfloat16

        for epoch in range(max_epochs):
            order = torch.randperm(n, device=self.device)
            epoch_start = time.monotonic()
            last_check = epoch_start
            last_checked_step = completed
            clock_progress = (epoch_start - training_start) / train_budget
            progress = max(progress, clock_progress, completed / max_steps)
            if progress >= 1.0 or epoch_start >= deadline:
                break

            if progress < 0.84:
                strength = 1.0
            else:
                strength = 1.0 - 0.60 * min(1.0, (progress - 0.84) / 0.16)
            mix_strength = min(1.0, max(0.0, (0.94 - progress) / 0.16))
            smoothing = 0.055 if progress < 0.90 else 0.035

            for j in range(steps_per_epoch):
                idx = order[j * b:(j + 1) * b]
                sample = images.index_select(0, idx)
                labels = targets.index_select(0, idx)
                x, labels = augment(
                    sample, labels, strength, mix_strength, rng
                )
                labels = labels * (1.0 - smoothing) + smoothing / num_classes

                estimated_time = (
                    last_check - training_start +
                    (completed - last_checked_step) * step_seconds
                )
                p = min(
                    1.0,
                    max(progress, completed / max_steps, estimated_time / train_budget),
                )
                if completed < warmup_steps and p < 0.08:
                    lr = peak_lr * (0.05 + 0.95 * (completed + 1) / warmup_steps)
                else:
                    warm_fraction = min(
                        0.08,
                        max(
                            warmup_steps / max_steps,
                            warmup_steps * step_seconds / train_budget,
                        ),
                    )
                    phase = max(0.0, (p - warm_fraction) / (1.0 - warm_fraction))
                    lr = peak_lr * (
                        0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type, dtype=amp_dtype, enabled=cuda
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits.float(), labels)
                loss.backward()
                optimizer.step()
                completed += 1

                if completed % 4 == 0 or completed == 1:
                    ema_updates += 1
                    ema_decay = min(0.987, (1.0 + ema_updates) / (10.0 + ema_updates))
                    torch._foreach_lerp_(
                        ema_tensors, source_tensors, 1.0 - ema_decay
                    )

                interval = 8 if p > 0.97 else 48
                if completed - last_checked_step >= interval or j + 1 == steps_per_epoch:
                    if cuda:
                        torch.cuda.synchronize(self.device)
                    now = time.monotonic()
                    elapsed_steps = completed - last_checked_step
                    measured = (now - last_check) / elapsed_steps
                    if step_seconds == 0.0:
                        step_seconds = measured
                    else:
                        step_seconds = 0.8 * step_seconds + 0.2 * measured
                    last_check = now
                    last_checked_step = completed
                    if now + max(1.0, 2.0 * step_seconds) >= deadline:
                        stop = True
                        break

            if stop:
                break

        if completed < 4:
            ema.load_state_dict(net.state_dict())

        self.net = ema.eval()
        del optimizer, net, source_tensors, ema_tensors, decay, no_decay
        del images, targets, augment
        if cuda:
            torch.cuda.synchronize(self.device)
            self.net.to(dtype=torch.float16)
            torch.backends.cudnn.benchmark = False

        self._initialize_inference()
        return self

    @torch.inference_mode()
    def _initialize_inference(self):
        device = self.device
        axis = torch.arange(32, device=device, dtype=torch.long)
        views = []
        weights = []
        for dy, dx, weight in (
            (0, 0, 0.56),
            (-2, 0, 0.11),
            (2, 0, 0.11),
            (0, -2, 0.11),
            (0, 2, 0.11),
        ):
            rows = (axis + dy).remainder(62)
            rows = torch.minimum(rows, 62 - rows)
            cols = (axis + dx).remainder(62)
            cols = torch.minimum(cols, 62 - cols)
            grid = rows[:, None] * 32 + cols[None, :]
            views.append(grid)
            views.append(grid.flip(1))
            weights.extend((weight * 0.5, weight * 0.5))
        self._view_indices = torch.stack(views, dim=0)
        self._weights = torch.tensor(
            weights, device=device, dtype=torch.float32
        ).view(-1, 1)
        self._input = torch.zeros((32, 32, 3), device=device, dtype=torch.uint8)
        self._graph = None
        if device.type == "cuda":
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(5):
                    self._infer_one(self._input)
            torch.cuda.current_stream(device).wait_stream(stream)
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._output = self._infer_one(self._input)
            self._graph = graph
            self._graph.replay()
            torch.cuda.synchronize(device)

    def _infer_one(self, image):
        views = image.reshape(1024, 3)[self._view_indices]
        x = (views.float() - self._mean) * self._invstd
        if self.device.type == "cuda":
            x = x.half()
        x = x.permute(0, 3, 1, 2)
        logits = self.net(x).float()
        return (logits * self._weights).sum(0).argmax()

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        n = len(images)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if n == 1:
            image = torch.from_numpy(np.ascontiguousarray(images[0]))
            if self._graph is not None:
                self._input.copy_(image)
                self._graph.replay()
                index = int(self._output.item())
            else:
                index = int(self._infer_one(image.to(self.device)).item())
            return self.classes[np.asarray([index], dtype=np.int64)]

        results = np.empty(n, dtype=np.int64)
        for start in range(0, n, 128):
            end = min(start + 128, n)
            chunk = torch.as_tensor(
                np.ascontiguousarray(images[start:end]),
                device=self.device,
                dtype=torch.uint8,
            )
            indices = torch.empty(
                end - start, device=self.device, dtype=torch.long
            )
            for i in range(end - start):
                if self._graph is not None:
                    self._input.copy_(chunk[i])
                    self._graph.replay()
                    indices[i].copy_(self._output)
                else:
                    indices[i] = self._infer_one(chunk[i])
            results[start:end] = indices.cpu().numpy()
        return self.classes[results]


def itertools_chain(*iterables):
    for iterable in iterables:
        yield from iterable
