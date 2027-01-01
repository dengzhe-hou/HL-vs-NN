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
        hidden = max(32, channels // 8)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * (2.0 * torch.sigmoid(s))[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop, se, pool_first):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv1 = nn.Conv2d(
            cin, cout, 3, stride=stride, padding=1, bias=False
        )
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.se = _SE(cout) if se else nn.Identity()
        self.drop = drop
        self.shortcut = None
        if cin != cout or stride != 1:
            if stride == 2 and pool_first:
                self.shortcut = nn.Sequential(
                    nn.AvgPool2d(2, 2),
                    nn.Conv2d(cin, cout, 1, bias=False),
                )
            else:
                self.shortcut = nn.Conv2d(
                    cin, cout, 1, stride=stride, bias=False
                )

    def forward(self, x):
        z = F.silu(self.bn1(x))
        skip = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) < keep
            z = z * mask.to(z.dtype) * (1.0 / keep)
        return skip + z


class _Network(nn.Module):
    def __init__(self, classes, widths, depths, drop, se, pool_first=True):
        super().__init__()
        stem_width = min(64, widths[0])
        self.stem = nn.Conv2d(3, stem_width, 3, padding=1, bias=False)
        cin = stem_width
        blocks = []
        total = sum(depths)
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                blocks.append(
                    _Block(
                        cin,
                        cout,
                        stride,
                        drop * len(blocks) / max(1, total - 1),
                        se and (stage > 0 or len(widths) == 3),
                        pool_first,
                    )
                )
                cin = cout
        self.body = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        x = self.body(self.stem(x))
        x = F.silu(self.bn(x))
        return self.fc(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, batch, mean, std, variant):
        self.device = device
        self.batch = batch
        self.mean = mean
        self.inv_std = std.reciprocal()
        self.variant = variant
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.xx = axis.view(1, 1, 32)
        self.yy = axis.view(1, 32, 1)
        self.idx = torch.arange(batch, device=device)
        self.strength = torch.ones((), device=device)
        self.mixing = torch.ones((), device=device)
        self.erasing = torch.ones((), device=device)

        if variant % 3 == 0:
            self.cut_prob = 0.50
            self.mix_prob = 0.12
            self.scale = 0.105
        elif variant % 3 == 1:
            self.cut_prob = 0.40
            self.mix_prob = 0.20
            self.scale = 0.065
        else:
            self.cut_prob = 0.54
            self.mix_prob = 0.08
            self.scale = 0.135

    def _color(self, x, op, mag, sign):
        op = op[:, None, None, None]
        mag = mag[:, None, None, None]
        sign = sign[:, None, None, None]
        amount = mag * sign

        gray = (
            0.299 * x[..., 0:1]
            + 0.587 * x[..., 1:2]
            + 0.114 * x[..., 2:3]
        )
        center = gray.mean((1, 2), keepdim=True)
        x = torch.where(op == 5, x + 0.72 * amount * (x - center), x)
        x = torch.where(op == 6, x * (1.0 + 0.62 * amount), x)
        x = torch.where(op == 7, x + 0.88 * amount * (x - gray), x)
        x = torch.where(
            (op == 8) & (x > 1.0 - 0.56 * mag), 1.0 - x, x
        )

        levels = torch.exp2(8.0 - torch.round(4.0 * mag))
        poster = torch.floor(x * (255.0 / 256.0) * levels)
        poster = poster * (256.0 / 255.0) / levels
        x = torch.where(op == 9, poster, x)

        low = x.amin((1, 2), keepdim=True)
        high = x.amax((1, 2), keepdim=True)
        stretched = (x - low) / (high - low).clamp_min(1.0 / 255.0)
        stretched = torch.where(high > low, stretched, x)
        x = torch.where(op == 10, x + mag * (stretched - x), x)

        blurred = F.avg_pool2d(
            x.permute(0, 3, 1, 2),
            3,
            stride=1,
            padding=1,
            count_include_pad=False,
        ).permute(0, 2, 3, 1)
        x = torch.where(op == 11, x + amount * (x - blurred), x)
        x = torch.where(op == 12, x + mag * (gray - x), x)
        x = torch.where(op == 13, x + 0.22 * amount, x)
        return x.clamp_(0.0, 1.0)

    def __call__(self, images, labels):
        b = self.batch
        device = self.device
        r = torch.rand((25, b), device=device)
        ops = torch.randint(0, 16, (2, b), device=device)
        mags = (0.32 + 0.68 * r[:2]) * self.strength
        signs = torch.where(r[2:4] < 0.5, -1.0, 1.0)
        ops = torch.where(r[4:6] < 0.88, ops, -1)

        flip = torch.where(r[6] < 0.5, -1.0, 1.0)
        scale = 1.0 + (
            (2.0 * r[18] - 1.08)
            * self.scale
            * self.strength
            * (r[19] < 0.50)
        )
        aspect = 1.0 + (
            (r[20] - 0.5) * 0.10 * self.strength * (r[21] < 0.30)
        )
        x = (self.xx - 15.5) * (flip * scale * aspect)[:, None, None]
        y = (self.yy - 15.5) * (scale / aspect)[:, None, None]

        for k in range(2):
            op = ops[k, :, None, None]
            a = (mags[k] * signs[k])[:, None, None]
            angle = torch.where(op == 0, a * 0.43, 0.0)
            c = torch.cos(angle)
            s = torch.sin(angle)
            sx = torch.where(op == 1, a * 0.26, 0.0)
            sy = torch.where(op == 2, a * 0.26, 0.0)
            tx = torch.where(op == 3, a * 6.5, 0.0)
            ty = torch.where(op == 4, a * 6.5, 0.0)
            x, y = (
                c * x + (sx - s) * y + tx,
                (sy + s) * x + c * y + ty,
            )

        x = x + (torch.floor(r[7] * 9.0) - 4.0)[:, None, None]
        y = y + (torch.floor(r[8] * 9.0) - 4.0)[:, None, None]
        grid = torch.stack((x, y), dim=-1) * (1.0 / 16.0)
        x = F.grid_sample(
            images.permute(0, 3, 1, 2).float() * (1.0 / 255.0),
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        ).permute(0, 2, 3, 1)

        for k in range(2):
            x = self._color(x, ops[k], mags[k], signs[k])

        x = (x - self.mean) * self.inv_std

        offset = torch.randint(1, b, (), device=device)
        partner = (self.idx + offset) % b
        other = x.index_select(0, partner)
        other_labels = labels.index_select(0, partner)

        cut = r[9] < self.cut_prob * self.mixing
        mix = (
            (r[9] >= self.cut_prob * self.mixing)
            & (r[9] < (self.cut_prob + self.mix_prob) * self.mixing)
        )

        size = 32.0 * torch.sqrt(r[10])
        ratio = torch.exp((r[22] - 0.5) * 0.55)
        width = torch.round(size * ratio).clamp(1.0, 32.0)
        height = torch.round(size / ratio).clamp(1.0, 32.0)
        cx = torch.floor(32.0 * r[11])
        cy = torch.floor(32.0 * r[12])
        left = (cx - torch.floor(width * 0.5)).clamp(0, 32)
        right = (cx + torch.ceil(width * 0.5)).clamp(0, 32)
        top = (cy - torch.floor(height * 0.5)).clamp(0, 32)
        bottom = (cy + torch.ceil(height * 0.5)).clamp(0, 32)

        mask = (
            (self.xx >= left[:, None, None])
            & (self.xx < right[:, None, None])
            & (self.yy >= top[:, None, None])
            & (self.yy < bottom[:, None, None])
            & cut[:, None, None]
        )
        x = torch.where(mask[..., None], other, x)
        area = (right - left) * (bottom - top) * (1.0 / 1024.0)
        lam = torch.where(cut, area, 0.0)

        u = r[13]
        mix_lam = torch.sin(u * (math.pi * 0.5)).square()
        mix_lam = torch.minimum(mix_lam, 1.0 - mix_lam)
        mix_lam = torch.where(mix, mix_lam, 0.0)
        x = torch.lerp(x, other, mix_lam[:, None, None, None])
        labels = torch.lerp(labels, other_labels, (lam + mix_lam)[:, None])

        erase = (~cut) & (~mix) & (r[14] < 0.88 * self.erasing)
        erase_size = (
            (10.0 + 8.0 * r[15]) * (0.50 + 0.50 * self.strength)
        )
        erase_ratio = torch.exp((r[23] - 0.5) * 0.65)
        ew = torch.round(erase_size * erase_ratio)
        eh = torch.round(erase_size / erase_ratio)
        ex = torch.floor(r[16] * 32.0)
        ey = torch.floor(r[17] * 32.0)
        erase_mask = (
            ((self.xx - ex[:, None, None]).abs() < ew[:, None, None] * 0.5)
            & ((self.yy - ey[:, None, None]).abs() < eh[:, None, None] * 0.5)
            & erase[:, None, None]
        )
        x = x.masked_fill_(erase_mask[..., None], 0.0)
        return x.permute(0, 3, 1, 2), labels


class _Trainer:
    def __init__(self, model, images, labels, mean, std, batch, variant, device):
        self.model = model
        self.images = images
        self.labels = labels
        self.device = device
        self.batch = batch
        self.cuda = device.type == "cuda"
        self.augment = _Augment(device, batch, mean, std, variant)
        self.indices = torch.arange(batch, device=device)
        self.params = list(model.parameters())
        self.decay = [i for i, p in enumerate(self.params) if p.ndim >= 2]
        self.decay_params = [self.params[i] for i in self.decay]
        self.velocity = [torch.zeros_like(p) for p in self.params]
        self.lr = torch.tensor(-0.001, device=device)
        self.graph = None
        self.steps = 0
        self.ema = None
        self.averaged = [
            t for t in model.state_dict().values() if t.is_floating_point()
        ]
        self.weight_decay = (0.0005, 0.0005, 0.00045)[variant % 3]
        self.momentum = 0.9

    def _step(self):
        for p in self.params:
            p.grad = None
        images = self.images.index_select(0, self.indices)
        labels = self.labels.index_select(0, self.indices)
        images, labels = self.augment(images, labels)
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.cuda,
            cache_enabled=False,
        ):
            logits = self.model(images)
        loss = -(labels * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
        loss.backward()
        with torch.no_grad():
            grads = [p.grad for p in self.params]
            torch._foreach_add_(
                [grads[i] for i in self.decay],
                self.decay_params,
                alpha=self.weight_decay,
            )
            torch._foreach_mul_(self.velocity, self.momentum)
            torch._foreach_add_(self.velocity, grads)
            torch._foreach_add_(grads, self.velocity, alpha=self.momentum)
            torch._foreach_mul_(grads, self.lr)
            torch._foreach_add_(self.params, grads)

    def prepare(self):
        if not self.cuda:
            return
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(5):
                self.indices.copy_(
                    torch.randperm(len(self.images), device=self.device)[:self.batch]
                )
                self._step()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self._step()
        torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def _update_ema(self, rate):
        if self.ema is None:
            self.ema = [t.detach().clone() for t in self.averaged]
        else:
            torch._foreach_lerp_(self.ema, self.averaged, rate)

    def epoch(self, lr, strength, mixing, erasing, ema_rate, deadline):
        self.lr.fill_(-lr)
        self.augment.strength.fill_(strength)
        self.augment.mixing.fill_(mixing)
        self.augment.erasing.fill_(erasing)
        n = len(self.images)
        order = torch.randperm(n, device=self.device)
        extra = (-n) % self.batch
        if extra:
            order = torch.cat((order, order[:extra]))
        batches = order.view(-1, self.batch)
        for j, ids in enumerate(batches):
            self.indices.copy_(ids)
            if self.graph is None:
                self._step()
            else:
                self.graph.replay()
            self.steps += 1
            if self.steps % 5 == 0:
                self._update_ema(ema_rate)
            if (j + 1) % 48 == 0:
                if self.cuda:
                    torch.cuda.synchronize(self.device)
                if time.monotonic() >= deadline:
                    return False
        if self.cuda:
            torch.cuda.synchronize(self.device)
        return True

    @torch.no_grad()
    def finish(self):
        if self.ema is not None:
            torch._foreach_copy_(self.averaged, self.ema)
        for p in self.params:
            p.grad = None
        self.model.eval()
        return self.model


class Classifier:
    def __init__(self):
        default = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(os.getenv("HL_DEVICE", default))
        self.models = []
        self.weights = []
        self._graph = None
        self._input = None
        self._output = None

    def _make_model(self, variant):
        if self.device.type != "cuda":
            config = ((32, 64, 128), (3, 3, 3), 0.08, False, True)
        else:
            configs = (
                ((128, 256, 512), (4, 4, 4), 0.12, True, True),
                ((64, 160, 320, 640), (2, 3, 4, 2), 0.13, True, True),
                ((96, 192, 384, 640), (2, 3, 4, 2), 0.14, False, True),
                ((96, 224, 448), (5, 5, 5), 0.14, True, False),
            )
            config = configs[variant % len(configs)]
        model = _Network(len(self.classes), *config)
        return model.to(
            device=self.device, memory_format=torch.channels_last
        ).train()

    @torch.no_grad()
    def _refresh_bn(self, model, images, batch, deadline):
        bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        model.eval()
        for bn in bns:
            bn.reset_running_stats()
            bn.momentum = None
            bn.train()

        count = max(1, min(len(images) // batch, 96))
        ids = torch.randperm(len(images), device=self.device)[:count * batch]
        for j, idx in enumerate(ids.split(batch)):
            x = images.index_select(0, idx).float() * (1.0 / 255.0)
            flip = torch.rand(
                (len(idx), 1, 1, 1), device=self.device
            ) < 0.5
            x = torch.where(flip, x.flip(2), x)
            x = ((x - self.mean) * self.inv_std).permute(0, 3, 1, 2)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda",
                cache_enabled=False,
            ):
                model(x)
            if (j + 1) % 16 == 0:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                if time.monotonic() >= deadline:
                    break
        for bn in bns:
            bn.momentum = 0.1
        model.eval()

    def _statistics(self, images):
        total = torch.zeros(3, device=self.device, dtype=torch.float64)
        squares = torch.zeros_like(total)
        for chunk in images.split(2048):
            x = chunk.float() * (1.0 / 255.0)
            total += x.sum((0, 1, 2), dtype=torch.float64)
            squares += x.square().sum((0, 1, 2), dtype=torch.float64)
        pixels = len(images) * 1024
        mean = total / pixels
        std = (squares / pixels - mean.square()).clamp_min(1e-6).sqrt()
        self.mean = mean.float().view(1, 1, 1, 3)
        self.std = std.float().view(1, 1, 1, 3)
        self.inv_std = self.std.reciprocal()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4125.0
        torch.set_num_threads(1)
        seed = int(seed)
        torch.manual_seed(seed)
        np.random.seed(seed % (2 ** 32))
        cuda = self.device.type == "cuda"
        if cuda:
            if self.device.index is not None:
                torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.models = []
        self.weights = []
        self._graph = None
        self._input = None
        self._output = None
        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        if len(self.classes) == 1:
            return self

        n = len(inverse)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(
            inverse, dtype=torch.long, device=self.device
        )
        self._statistics(images)
        classes = len(self.classes)
        base_targets = F.one_hot(targets, num_classes=classes).float()
        batch = min(256 if cuda else 128, n)

        planned_models = 1
        previous_time = None
        variant = 0

        while variant < planned_models:
            remaining = deadline - time.monotonic()
            if variant and remaining < max(90.0, 95.0 * previous_time):
                break

            torch.manual_seed(seed + 1009 * variant)
            model = self._make_model(variant)
            smoothing = (0.035, 0.045, 0.025, 0.04)[variant % 4]
            labels = base_targets * (1.0 - smoothing) + smoothing / classes
            trainer = _Trainer(
                model, images, labels, self.mean, self.std,
                batch, variant, self.device,
            )
            trainer.prepare()

            peak_lr = (0.20, 0.185, 0.19, 0.18)[variant % 4] * batch / 256.0
            warmup = 6
            durations = []
            estimated = None
            epoch = 0
            max_epochs = 440 if cuda else 200
            target_epochs = min(320, max_epochs)
            progress = 0.0
            model_deadline = deadline - 8.0
            if variant:
                model_deadline = time.monotonic() + (
                    max(0.0, deadline - time.monotonic() - 12.0)
                    / (planned_models - variant)
                )

            while epoch < max_epochs:
                now = time.monotonic()
                if now >= model_deadline - 2.0:
                    break
                if estimated is not None and now + 1.16 * estimated + 2.0 >= model_deadline:
                    break

                if epoch < warmup:
                    lr = peak_lr * (0.12 + 0.88 * (epoch + 1) / warmup)
                else:
                    lr = peak_lr * (
                        0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                    )

                strength = min(1.0, 0.62 + 0.38 * epoch / 8.0)
                if progress > 0.80:
                    t = min(1.0, (progress - 0.80) / 0.20)
                    strength *= 1.0 - 0.67 * t

                mixing = min(1.0, (epoch + 1) / 5.0)
                if progress > 0.76:
                    t = min(1.0, (progress - 0.76) / 0.18)
                    mixing *= 0.5 * (1.0 + math.cos(math.pi * t))

                erasing = 1.0
                if progress > 0.90:
                    erasing = 1.0 - 0.65 * min(1.0, (progress - 0.90) / 0.10)

                if epoch < 5:
                    ema_rate = 0.15
                elif progress < 0.65:
                    ema_rate = 0.045
                elif progress < 0.90:
                    ema_rate = 0.020
                else:
                    ema_rate = 0.028

                t0 = time.monotonic()
                complete = trainer.epoch(
                    lr, strength, mixing, erasing, ema_rate, model_deadline
                )
                elapsed = time.monotonic() - t0
                if not complete:
                    break
                epoch += 1
                durations.append(elapsed)
                if len(durations) > 12:
                    durations.pop(0)

                measured = float(np.median(
                    durations[1:] if 1 < epoch <= 12 else durations
                ))
                if estimated is None or epoch == 2:
                    estimated = measured
                else:
                    estimated = 0.75 * estimated + 0.25 * measured

                if epoch == 5:
                    now = time.monotonic()
                    remaining = max(0.0, deadline - now - 15.0)
                    capacity = remaining / max(estimated * 1.035, 1e-3)

                    if variant == 0 and cuda:
                        if capacity >= 1020:
                            planned_models = 4
                        elif capacity >= 700:
                            planned_models = 3
                        elif capacity >= 430:
                            planned_models = 2

                    left = planned_models - variant
                    if variant == 0 and left > 1:
                        relative_costs = (1.0, 0.79, 0.90, 1.00)
                        fraction = relative_costs[0] / sum(relative_costs[:left])
                    else:
                        fraction = 1.0 / left
                    model_deadline = now + remaining * fraction
                    target_epochs = min(
                        max_epochs,
                        max(epoch + 1, epoch + int(capacity * fraction)),
                    )

                if epoch >= warmup:
                    if epoch % 4 == 0:
                        affordable = int(
                            max(0.0, model_deadline - time.monotonic() - 3.0)
                            / max(estimated * 1.025, 1e-3)
                        )
                        proposed = min(max_epochs, epoch + affordable)
                        if proposed < target_epochs:
                            target_epochs = max(epoch + 1, proposed)
                        elif progress < 0.80:
                            target_epochs = min(proposed, target_epochs + 3)
                    steps_left = max(1, target_epochs - epoch)
                    progress = min(
                        1.0, progress + (1.0 - progress) / steps_left
                    )
                if epoch >= target_epochs:
                    break

            previous_time = max(0.001, float(estimated or 1.0))
            model = trainer.finish()
            del trainer, labels
            if cuda:
                torch.cuda.synchronize(self.device)

            if time.monotonic() + 1.35 * previous_time + 4.0 < deadline:
                self._refresh_bn(model, images, batch, deadline - 3.0)

            model.requires_grad_(False)
            if cuda:
                model.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
            self.models.append(model)
            weight = min(1.0, max(0.1, epoch / 185.0))
            if variant == 0:
                weight *= 1.05
            self.weights.append(weight)
            variant += 1
            if cuda:
                torch.cuda.synchronize(self.device)

        del images, targets, base_targets
        normalization = sum(self.weights)
        self.weights = [w / normalization for w in self.weights]
        if cuda:
            torch.backends.cudnn.benchmark = False
            self._prepare_inference()
        return self

    def _views(self, images):
        x = images.float() * (1.0 / 255.0)
        x = ((x - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = [
            x,
            padded[:, :, 0:32, 0:32],
            padded[:, :, 0:32, 4:36],
            padded[:, :, 4:36, 0:32],
            padded[:, :, 4:36, 4:36],
            padded[:, :, 1:33, 2:34],
            padded[:, :, 3:35, 2:34],
            padded[:, :, 2:34, 1:33],
            padded[:, :, 2:34, 3:35],
            F.interpolate(
                x[:, :, 1:31, 1:31],
                size=(32, 32),
                mode="bilinear",
                align_corners=False,
            ),
        ]
        x = torch.cat(views, dim=0)
        x = torch.cat((x, x.flip(3)), dim=0)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        return x.to(dtype=dtype, memory_format=torch.channels_last)

    def _infer(self, images):
        n = images.shape[0]
        views = self._views(images)
        scores = None
        for model, weight in zip(self.models, self.weights):
            logits = model(views).float().reshape(2, 10, n, -1)
            logits = logits.mean(0)
            clean = logits[0]
            corners = logits[1:5].mean(0)
            axial = logits[5:9].mean(0)
            zoom = logits[9]
            combined = (
                0.48 * clean
                + 0.23 * corners
                + 0.21 * axial
                + 0.08 * zoom
            )
            combined = combined - combined.mean(dim=-1, keepdim=True)
            if scores is None:
                scores = weight * combined
            else:
                scores = scores + weight * combined
        return scores.argmax(1)

    @torch.inference_mode()
    def _prepare_inference(self):
        self._input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._output = self._infer(self._input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._output = self._infer(self._input)
        self._graph.replay()
        torch.cuda.synchronize(self.device)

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

        source = torch.as_tensor(
            np.ascontiguousarray(X), dtype=torch.uint8, device=self.device
        )
        if self._graph is not None:
            if n == 1:
                self._input.copy_(source)
                self._graph.replay()
                return self.classes[self._output.cpu().numpy()]

            result = torch.empty(n, dtype=torch.long, device=self.device)
            for i in range(n):
                self._input.copy_(source[i:i + 1])
                self._graph.replay()
                result[i:i + 1].copy_(self._output)
            return self.classes[result.cpu().numpy()]

        results = [
            self._infer(source[i:i + 1]) for i in range(n)
        ]
        return self.classes[torch.cat(results).cpu().numpy()]
