import os
import time
import math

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
        s = self.expand(F.silu(self.reduce(x.mean((2, 3)))))
        return x * (2.0 * torch.sigmoid(s))[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop, se, activation):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv1 = nn.Conv2d(
            cin, cout, 3, stride=stride, padding=1, bias=False
        )
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.se = _SE(cout) if se else nn.Identity()
        self.drop = drop
        self.activation = activation
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2) if stride == 2 else nn.Identity(),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        else:
            self.shortcut = None

    def forward(self, x):
        z = self.activation(self.bn1(x))
        skip = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(self.activation(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand((z.shape[0], 1, 1, 1), device=z.device)
            z = z * ((mask < keep).to(z.dtype) * (1.0 / keep))
        return skip + z


class _Network(nn.Module):
    def __init__(self, classes, variant, cuda):
        super().__init__()
        if not cuda:
            widths = (32, 64, 128)
            depths = (3, 3, 3)
            drop = 0.06
            se_stages = (False, False, False)
        elif variant == 0:
            widths = (128, 256, 512)
            depths = (4, 4, 4)
            drop = 0.12
            se_stages = (True, True, True)
        elif variant == 1:
            widths = (96, 192, 384)
            depths = (4, 5, 5)
            drop = 0.11
            se_stages = (False, True, True)
        else:
            widths = (128, 256, 512)
            depths = (3, 4, 4)
            drop = 0.10
            se_stages = (False, False, True)

        self.activation = F.silu if variant != 1 else F.gelu
        cin = 64 if cuda else 32
        self.stem = nn.Conv2d(3, cin, 3, padding=1, bias=False)
        blocks = []
        total = sum(depths)
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                blocks.append(
                    _Block(
                        cin, cout, stride,
                        drop * len(blocks) / (total - 1),
                        se_stages[stage], self.activation,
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
        x = self.activation(self.bn(x))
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
        self.mix_strength = torch.ones((), device=device)
        self.erase_strength = torch.ones((), device=device)
        self.cut_prob = (0.49, 0.39, 0.53)[variant % 3]
        self.mix_prob = (0.13, 0.23, 0.09)[variant % 3]

    def _color(self, x, op, mag, sign):
        op = op[:, None, None, None]
        mag = mag[:, None, None, None]
        amount = mag * sign[:, None, None, None]
        gray = (
            x[..., 0:1] * 0.299
            + x[..., 1:2] * 0.587
            + x[..., 2:3] * 0.114
        )
        center = gray.mean((1, 2), keepdim=True)
        x = torch.where(op == 5, x + (x - center) * (0.78 * amount), x)
        x = torch.where(op == 6, x * (1.0 + 0.68 * amount), x)
        x = torch.where(op == 7, x + (x - gray) * (0.90 * amount), x)

        threshold = 1.0 - 0.56 * mag
        x = torch.where((op == 8) & (x > threshold), 1.0 - x, x)

        levels = torch.exp2(8.0 - torch.round(4.0 * mag))
        poster = torch.floor(x * (255.0 / 256.0) * levels)
        poster = poster * (256.0 / 255.0) / levels
        x = torch.where(op == 9, poster, x)

        low = x.amin((1, 2), keepdim=True)
        high = x.amax((1, 2), keepdim=True)
        stretched = (x - low) / (high - low).clamp_min(1.0 / 255.0)
        stretched = torch.where(high > low, stretched, x)
        x = torch.where(op == 10, torch.lerp(x, stretched, mag), x)

        blur = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, stride=1, padding=1,
            count_include_pad=False,
        ).permute(0, 2, 3, 1)
        x = torch.where(op == 11, x + (x - blur) * (1.25 * amount), x)
        x = torch.where(op == 12, x + (gray - x) * mag, x)

        solar_add = (x + 0.32 * mag).clamp_max(1.0)
        solar_add = torch.where(x < 0.5, solar_add, x)
        x = torch.where(op == 13, solar_add, x)
        return x.clamp_(0.0, 1.0)

    def __call__(self, images, labels):
        b = self.batch
        device = self.device
        r = torch.rand((24, b), device=device)
        ops = torch.randint(0, 16, (2, b), device=device)
        mags = (0.30 + 0.70 * r[:2]) * self.strength
        signs = torch.where(r[2:4] < 0.5, -1.0, 1.0)
        ops = torch.where(r[4:6] < 0.88, ops, -1)

        flip = torch.where(r[6] < 0.5, -1.0, 1.0)[:, None, None]
        x = (self.xx - 15.5) * flip
        y = (self.yy - 15.5).expand(b, 32, 1)

        for k in range(2):
            op = ops[k, :, None, None]
            a = (mags[k] * signs[k])[:, None, None]
            angle = torch.where(op == 0, a * 0.45, 0.0)
            c = torch.cos(angle)
            s = torch.sin(angle)
            sx = torch.where(op == 1, a * 0.27, 0.0)
            sy = torch.where(op == 2, a * 0.27, 0.0)
            tx = torch.where(op == 3, a * 7.0, 0.0)
            ty = torch.where(op == 4, a * 7.0, 0.0)
            scale = torch.where(op == 14, 1.0 + 0.16 * a, 1.0)
            x, y = (
                (c * x + (sx - s) * y) * scale + tx,
                ((sy + s) * x + c * y) * scale + ty,
            )

        x = x + (torch.floor(9.0 * r[7]) - 4.0)[:, None, None]
        y = y + (torch.floor(9.0 * r[8]) - 4.0)[:, None, None]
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

        cut = r[9] < self.cut_prob * self.mix_strength
        mix = (~cut) & (
            r[9] < (self.cut_prob + self.mix_prob) * self.mix_strength
        )

        size = torch.round(32.0 * torch.sqrt(r[10]))
        cx = torch.floor(32.0 * r[11])
        cy = torch.floor(32.0 * r[12])
        left = (cx - torch.floor(size * 0.5)).clamp(0, 32)
        right = (cx + torch.ceil(size * 0.5)).clamp(0, 32)
        top = (cy - torch.floor(size * 0.5)).clamp(0, 32)
        bottom = (cy + torch.ceil(size * 0.5)).clamp(0, 32)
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

        u = torch.sin(r[13] * (math.pi * 0.5)).square()
        mix_lam = torch.where(mix, torch.minimum(u, 1.0 - u), 0.0)
        x = torch.lerp(x, other, mix_lam[:, None, None, None])
        labels = torch.lerp(labels, other_labels, (lam + mix_lam)[:, None])

        erase = (~cut) & (~mix) & (r[14] < 0.88 * self.erase_strength)
        erase_size = torch.round(
            (10.0 + 8.0 * r[15]) * (0.5 + 0.5 * self.strength)
        )
        ex = torch.floor(r[16] * 32.0)
        ey = torch.floor(r[17] * 32.0)
        erase_mask = (
            ((self.xx - ex[:, None, None]).abs() < erase_size[:, None, None] * 0.5)
            & ((self.yy - ey[:, None, None]).abs() < erase_size[:, None, None] * 0.5)
            & erase[:, None, None]
        )
        x.masked_fill_(erase_mask[..., None], 0.0)
        return x.permute(0, 3, 1, 2), labels


class _Trainer:
    def __init__(self, model, images, labels, mean, std, batch, variant):
        self.model = model
        self.images = images
        self.labels = labels
        self.device = images.device
        self.cuda = images.is_cuda
        self.batch = batch
        self.augment = _Augment(self.device, batch, mean, std, variant)
        self.indices = torch.arange(batch, device=self.device)
        self.params = list(model.parameters())
        self.decay_ids = [i for i, p in enumerate(self.params) if p.ndim >= 2]
        self.decay_params = [self.params[i] for i in self.decay_ids]
        self.velocity = [torch.zeros_like(p) for p in self.params]
        self.lr = torch.tensor(-0.001, device=self.device)
        self.graph = None
        self.ema = None
        self.steps = 0
        self.decay = (0.0005, 0.00045, 0.0005)[variant % 3]
        self.smoothing = torch.tensor(0.04, device=self.device)
        self.classes = labels.shape[1]

    def _step(self):
        for p in self.params:
            p.grad = None

        images = self.images.index_select(0, self.indices)
        labels = self.labels.index_select(0, self.indices)
        images, labels = self.augment(images, labels)
        labels = labels * (1.0 - self.smoothing) + self.smoothing / self.classes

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
                [grads[i] for i in self.decay_ids],
                self.decay_params,
                alpha=self.decay,
            )
            torch._foreach_mul_(self.velocity, 0.9)
            torch._foreach_add_(self.velocity, grads)
            torch._foreach_add_(grads, self.velocity, alpha=0.9)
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
                    torch.randperm(
                        len(self.images), device=self.device
                    )[:self.batch]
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
            self.ema = [p.detach().clone() for p in self.params]
        else:
            torch._foreach_lerp_(self.ema, self.params, rate)

    def epoch(self, lr, strength, mix_strength, erase_strength, smooth,
              ema_rate, deadline):
        self.lr.fill_(-lr)
        self.augment.strength.fill_(strength)
        self.augment.mix_strength.fill_(mix_strength)
        self.augment.erase_strength.fill_(erase_strength)
        self.smoothing.fill_(smooth)

        n = len(self.images)
        order = torch.randperm(n, device=self.device)
        extra = (-n) % self.batch
        if extra:
            order = torch.cat((order, order[:extra]))

        for j, ids in enumerate(order.view(-1, self.batch)):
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
            torch._foreach_copy_(self.params, self.ema)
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

    @torch.no_grad()
    def _refresh_bn(self, model, images, batch, deadline):
        bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        model.eval()
        count = min(96, max(1, len(images) // batch))
        order = torch.randperm(
            len(images), device=self.device
        )[:count * batch]

        for bn in bns:
            bn.reset_running_stats()
            bn.train()

        for j, ids in enumerate(order.split(batch)):
            momentum = 1.0 / (j + 1)
            for bn in bns:
                bn.momentum = momentum

            x = images.index_select(0, ids).float() * (1.0 / 255.0)
            flip = torch.rand(
                (len(ids), 1, 1, 1), device=self.device
            ) < 0.5
            x = torch.where(flip, x.flip(2), x)
            x = ((x - self.mean) * self.inv_std).permute(0, 3, 1, 2)

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=images.is_cuda,
                cache_enabled=False,
            ):
                model(x)

            if (j + 1) % 16 == 0:
                if images.is_cuda:
                    torch.cuda.synchronize(self.device)
                if time.monotonic() >= deadline:
                    break

        for bn in bns:
            bn.momentum = 0.1
        model.eval()
        if images.is_cuda:
            torch.cuda.synchronize(self.device)

    def _statistics(self, images):
        s = torch.zeros(3, device=self.device, dtype=torch.float64)
        q = torch.zeros_like(s)
        for chunk in images.split(2048):
            x = chunk.float() * (1.0 / 255.0)
            s += x.sum((0, 1, 2), dtype=torch.float64)
            q += x.square().sum((0, 1, 2), dtype=torch.float64)
        mean = s / (len(images) * 1024)
        std = (
            q / (len(images) * 1024) - mean.square()
        ).clamp_min(1e-6).sqrt()
        self.mean = mean.float().view(1, 1, 1, 3)
        self.std = std.float().view(1, 1, 1, 3)
        self.inv_std = self.std.reciprocal()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        train_deadline = start + 4100.0
        finish_deadline = start + 4150.0
        torch.set_num_threads(1)
        seed = int(seed)
        torch.manual_seed(seed)
        cuda = self.device.type == "cuda"

        if cuda:
            if self.device.index is not None:
                torch.cuda.set_device(self.device)
            self.device = torch.device("cuda", torch.cuda.current_device())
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

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device,
        )
        targets = torch.as_tensor(
            inverse, dtype=torch.long, device=self.device
        )
        labels = F.one_hot(targets, num_classes=len(self.classes)).float()
        self._statistics(images)

        batch = min(256 if cuda else 128, len(images))
        planned = 1
        variant = 0
        first_duration = None
        relative_cost = (1.0, 0.73, 0.87)

        while variant < planned:
            now = time.monotonic()
            remaining = train_deadline - now
            if variant and remaining < max(
                90.0, 118.0 * first_duration * relative_cost[variant]
            ):
                break

            torch.manual_seed(seed + 1009 * variant)
            model = _Network(len(self.classes), variant, cuda).to(
                device=self.device, memory_format=torch.channels_last
            ).train()

            trainer = _Trainer(
                model, images, labels, self.mean, self.std, batch, variant
            )
            trainer.prepare()

            peak_lr = (0.1, 0.09, 0.105)[variant] * batch / 128.0
            base_smooth = (0.035, 0.045, 0.035)[variant]
            warmup = 6
            max_epochs = 480 if cuda else 200
            target_epochs = min(340, max_epochs)
            epoch = 0
            progress = 0.0
            estimate = None
            durations = []
            model_deadline = train_deadline

            while epoch < target_epochs:
                now = time.monotonic()
                if now >= model_deadline - 3.0:
                    break
                if estimate is not None and now + estimate * 1.12 + 3.0 > model_deadline:
                    break

                if epoch < warmup:
                    lr = peak_lr * (0.12 + 0.88 * (epoch + 1) / warmup)
                else:
                    lr = peak_lr * (
                        0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                    )

                strength = 0.65 + 0.35 * min(1.0, epoch / 8.0)
                mix_strength = min(1.0, (epoch + 1) / 6.0)
                erase_strength = 1.0

                if progress > 0.80:
                    tail = min(1.0, (progress - 0.80) / 0.20)
                    strength *= 1.0 - 0.70 * tail
                    erase_strength = 1.0 - 0.60 * tail

                if progress > 0.76:
                    mix_strength *= max(0.0, 1.0 - (progress - 0.76) / 0.19)

                smooth = base_smooth * (
                    1.0 - 0.60 * max(0.0, (progress - 0.82) / 0.18)
                )

                if epoch < 5:
                    ema_rate = 0.16
                elif progress < 0.55:
                    ema_rate = 0.052
                elif progress < 0.85:
                    ema_rate = 0.026
                else:
                    ema_rate = 0.018

                t0 = time.monotonic()
                complete = trainer.epoch(
                    lr, strength, mix_strength, erase_strength,
                    smooth, ema_rate, model_deadline,
                )
                elapsed = time.monotonic() - t0
                if not complete:
                    break

                epoch += 1
                durations.append(elapsed)
                if len(durations) > 14:
                    durations.pop(0)

                if epoch == 1:
                    estimate = elapsed
                else:
                    measured = float(np.median(
                        durations[1:] if epoch <= 14 else durations
                    ))
                    if epoch <= 4:
                        estimate = measured
                    else:
                        estimate = 0.72 * estimate + 0.28 * measured

                if epoch == 5:
                    now = time.monotonic()
                    remaining = max(0.0, train_deadline - now - 12.0)
                    capacity = remaining / max(estimate * 1.025, 0.001)

                    if variant == 0:
                        first_duration = estimate
                        if cuda and capacity >= 660:
                            planned = 3
                        elif cuda and capacity >= 385:
                            planned = 2

                    if variant + 1 < planned:
                        current_cost = estimate
                        future_cost = sum(
                            first_duration * relative_cost[k]
                            for k in range(variant + 1, planned)
                        )
                        share = current_cost / (current_cost + future_cost)
                        if variant == 0:
                            share = min(0.72, share * 1.035)
                        model_deadline = now + remaining * share
                    else:
                        model_deadline = train_deadline

                    affordable = int(
                        max(0.0, model_deadline - now - 5.0)
                        / max(estimate * 1.025, 0.001)
                    )
                    target_epochs = min(
                        max_epochs, max(epoch + 1, epoch + affordable)
                    )

                if epoch >= warmup:
                    if epoch % 4 == 0:
                        affordable = int(
                            max(0.0, model_deadline - time.monotonic() - 4.0)
                            / max(estimate * 1.015, 0.001)
                        )
                        proposed = min(max_epochs, epoch + affordable)
                        if proposed < target_epochs:
                            target_epochs = max(epoch + 1, proposed)
                        elif progress < 0.85:
                            target_epochs = min(proposed, target_epochs + 4)

                    steps_left = max(1, target_epochs - epoch)
                    progress = min(
                        1.0, progress + (1.0 - progress) / steps_left
                    )

            model = trainer.finish()
            if first_duration is None:
                first_duration = max(0.001, float(estimate or 1.0))
            del trainer

            if cuda:
                torch.cuda.synchronize(self.device)

            if time.monotonic() < finish_deadline - 5.0:
                self._refresh_bn(
                    model, images, batch, finish_deadline - 4.0
                )

            model.requires_grad_(False)
            model.eval()
            if cuda:
                model.to(
                    dtype=torch.bfloat16,
                    memory_format=torch.channels_last,
                )

            if not self.models or epoch >= 65:
                self.models.append(model)
                quality = min(1.0, max(0.1, epoch / 190.0))
                quality *= (1.0, 0.94, 0.97)[variant]
                self.weights.append(quality)

            variant += 1
            if cuda:
                torch.cuda.synchronize(self.device)

        del images, targets, labels
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]

        if cuda:
            torch.backends.cudnn.benchmark = False

        self._prepare_views()
        if cuda:
            self._prepare_inference()
        return self

    def _prepare_views(self):
        offsets = (
            (0, 0),
            (-2, 0), (2, 0), (0, -2), (0, 2),
            (-2, -2), (-2, 2), (2, -2), (2, 2),
        )
        axis = torch.arange(32, device=self.device)
        indices = []
        for dy, dx in offsets:
            y = axis + dy
            x = axis + dx
            y = torch.where(y < 0, -y, y)
            x = torch.where(x < 0, -x, x)
            y = torch.where(y >= 32, 62 - y, y)
            x = torch.where(x >= 32, 62 - x, x)
            indices.append((y[:, None] * 32 + x[None, :]).reshape(-1))
        self._view_indices = torch.cat(indices)
        self._view_weights = torch.tensor(
            [0.52, 0.075, 0.075, 0.075, 0.075,
             0.045, 0.045, 0.045, 0.045],
            dtype=torch.float32,
            device=self.device,
        ).view(9, 1, 1)

    def _views(self, images):
        n = images.shape[0]
        x = images.float() * (1.0 / 255.0)
        x = (x - self.mean) * self.inv_std
        x = x.reshape(n, 1024, 3).index_select(1, self._view_indices)
        x = x.reshape(n, 9, 32, 32, 3).transpose(0, 1)
        x = x.reshape(9 * n, 32, 32, 3)
        x = torch.cat((x, x.flip(2)), dim=0).permute(0, 3, 1, 2)
        if self.device.type == "cuda":
            return x.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
        return x.contiguous(memory_format=torch.channels_last)

    def _infer(self, images):
        n = images.shape[0]
        views = self._views(images)
        scores = None
        for model, weight in zip(self.models, self.weights):
            logits = model(views).float().reshape(2, 9, n, -1)
            paired = logits.mean(0)
            combined = (paired * self._view_weights).sum(0)
            centered = combined - combined.mean(1, keepdim=True)
            scale = centered.square().mean(1, keepdim=True).clamp_min(1e-6).rsqrt()
            normalized = centered * scale
            if scores is None:
                scores = normalized * weight
            else:
                scores = scores + normalized * weight
        return scores.argmax(1)

    @torch.inference_mode()
    def _prepare_inference(self):
        self._input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(5):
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
            X = X[None]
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

        result = torch.cat([
            self._infer(source[i:i + 1]) for i in range(n)
        ])
        return self.classes[result.cpu().numpy()]
