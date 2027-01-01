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
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * (2.0 * torch.sigmoid(s))[:, :, None, None]


class _ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, use_se):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(
            cin, cout, 3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.se = _SE(cout) if use_se else nn.Identity()
        self.drop = drop
        if cin != cout or stride != 1:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2) if stride == 2 else nn.Identity(),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        else:
            self.shortcut = None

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
    def __init__(self, classes, width=8, blocks=4, drop=0.12, use_se=True):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        layers = []
        cin = 64
        total = 3 * blocks
        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(blocks):
                stride = 2 if stage > 0 and j == 0 else 1
                layers.append(
                    _ResidualBlock(
                        cin, cout, stride,
                        drop * len(layers) / max(1, total - 1),
                        use_se,
                    )
                )
                cin = cout
        self.body = nn.Sequential(*layers)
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
        x = self.stem(x)
        x = self.body(x)
        x = F.silu(self.bn(x))
        return self.fc(x.mean((2, 3)))


class _Augmentation:
    def __init__(self, device, batch, mean, std, variant):
        self.device = device
        self.batch = batch
        self.mean = mean
        self.std = std
        self.variant = variant
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.xx = axis.view(1, 1, 32)
        self.yy = axis.view(1, 32, 1)
        self.idx = torch.arange(batch, device=device)
        self.strength = torch.ones((), device=device)
        self.mix_strength = torch.ones((), device=device)

    def _color(self, x, op, mag, sign):
        op = op[:, None, None, None]
        mag = mag[:, None, None, None]
        sign = sign[:, None, None, None]
        amount = mag * sign
        gray = (
            x[..., 0:1] * 0.299
            + x[..., 1:2] * 0.587
            + x[..., 2:3] * 0.114
        )
        center = gray.mean((1, 2), keepdim=True)
        contrast = 1.0 + 0.72 * amount
        x = torch.where(op == 5, center + (x - center) * contrast, x)
        x = torch.where(op == 6, x * (1.0 + 0.65 * amount), x)
        x = torch.where(op == 7, gray + (x - gray) * (1.0 + 0.85 * amount), x)

        threshold = 1.0 - 0.56 * mag
        x = torch.where((op == 8) & (x > threshold), 1.0 - x, x)

        levels = torch.exp2(8.0 - torch.round(4.0 * mag))
        poster = torch.floor(x * 255.0 * (levels / 256.0))
        poster = poster * (256.0 / 255.0) / levels
        x = torch.where(op == 9, poster, x)

        low = x.amin((1, 2), keepdim=True)
        high = x.amax((1, 2), keepdim=True)
        stretched = (x - low) / (high - low).clamp_min(1.0 / 255.0)
        stretched = torch.where(high > low, stretched, x)
        x = torch.where(op == 10, x + mag * (stretched - x), x)

        blurred = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, stride=1, padding=1,
            count_include_pad=False,
        ).permute(0, 2, 3, 1)
        x = torch.where(op == 11, x + amount * (x - blurred), x)
        x = torch.where(op == 12, x + mag * (gray - x), x)
        return x.clamp_(0.0, 1.0)

    def __call__(self, images, labels):
        b = self.batch
        device = self.device
        r = torch.rand((26, b), device=device)
        ops = torch.randint(0, 15, (2, b), device=device)
        mags = (0.35 + 0.65 * r[0:2]) * self.strength
        signs = torch.where(r[2:4] < 0.5, -1.0, 1.0)
        use = r[4:6] < 0.85
        ops = torch.where(use, ops, -1)

        x = self.xx - 15.5
        y = self.yy - 15.5
        flip = torch.where(r[6] < 0.5, -1.0, 1.0)[:, None, None]
        x = x * flip
        y = y.expand(b, 32, 1)
        for k in range(2):
            op = ops[k, :, None, None]
            a = (mags[k] * signs[k])[:, None, None]
            angle = torch.where(op == 0, a * 0.43, 0.0)
            c = torch.cos(angle)
            s = torch.sin(angle)
            sx = torch.where(op == 1, a * 0.26, 0.0)
            sy = torch.where(op == 2, a * 0.26, 0.0)
            tx = torch.where(op == 3, a * 7.0, 0.0)
            ty = torch.where(op == 4, a * 7.0, 0.0)
            x, y = c * x + (sx - s) * y + tx, (sy + s) * x + c * y + ty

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

        x = (x - self.mean) / self.std

        offset = torch.randint(1, b, (), device=device)
        partner = (self.idx + offset) % b
        other = x.index_select(0, partner)
        other_labels = labels.index_select(0, partner)

        if self.variant % 2 == 0:
            cut_prob = 0.48
            mix_prob = 0.12
        else:
            cut_prob = 0.38
            mix_prob = 0.22

        cut = r[9] < cut_prob * self.mix_strength
        mix = (
            (r[9] >= cut_prob * self.mix_strength)
            & (r[9] < (cut_prob + mix_prob) * self.mix_strength)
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

        u = r[13].clamp(1e-5, 1.0 - 1e-5)
        mix_lam = torch.sin(u * (math.pi * 0.5)).square()
        mix_lam = torch.minimum(mix_lam, 1.0 - mix_lam)
        mix_lam = torch.where(mix, mix_lam, 0.0)
        x = torch.lerp(x, other, mix_lam[:, None, None, None])
        lam = lam + mix_lam
        labels = torch.lerp(labels, other_labels, lam[:, None])

        erase = (~cut) & (~mix) & (r[14] < 0.86)
        erase_size = torch.round(
            (10.0 + 8.0 * r[15]) * (0.45 + 0.55 * self.strength)
        )
        ex = torch.floor(r[16] * 32.0)
        ey = torch.floor(r[17] * 32.0)
        erase_mask = (
            ((self.xx - ex[:, None, None]).abs() < erase_size[:, None, None] * 0.5)
            & ((self.yy - ey[:, None, None]).abs() < erase_size[:, None, None] * 0.5)
            & erase[:, None, None]
        )
        x = x.masked_fill_(erase_mask[..., None], 0.0)
        return x.permute(0, 3, 1, 2), labels


class _Trainer:
    def __init__(self, model, images, labels, mean, std, batch, variant,
                 device, use_graph):
        self.model = model
        self.images = images
        self.labels = labels
        self.device = device
        self.batch = batch
        self.cuda = device.type == "cuda"
        self.use_graph = use_graph
        self.augment = _Augmentation(device, batch, mean, std, variant)
        self.indices = torch.arange(batch, device=device) % len(images)
        self.params = list(model.parameters())
        self.decay = [i for i, p in enumerate(self.params) if p.ndim >= 2]
        self.velocity = [torch.zeros_like(p) for p in self.params]
        self.lr = torch.tensor(-0.001, device=device)
        self.graph = None
        self.steps = 0
        self.ema = None
        self.averaged = [
            t for t in model.state_dict().values() if t.is_floating_point()
        ]
        self.weight_decay = 0.0005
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
                [self.params[i] for i in self.decay],
                alpha=self.weight_decay,
            )
            torch._foreach_mul_(self.velocity, self.momentum)
            torch._foreach_add_(self.velocity, grads)
            torch._foreach_add_(grads, self.velocity, alpha=self.momentum)
            torch._foreach_mul_(grads, self.lr)
            torch._foreach_add_(self.params, grads)

    def prepare(self):
        if not self.use_graph:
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

    def epoch(self, lr, strength, mix_strength, ema_rate):
        self.lr.fill_(-lr)
        self.augment.strength.fill_(strength)
        self.augment.mix_strength.fill_(mix_strength)
        n = len(self.images)
        order = torch.randperm(n, device=self.device)
        extra = (-n) % self.batch
        if extra:
            order = torch.cat((order, order[:extra]))
        for ids in order.view(-1, self.batch):
            self.indices.copy_(ids)
            if self.graph is None:
                self._step()
            else:
                self.graph.replay()
            self.steps += 1
            if self.steps % 5 == 0:
                self._update_ema(ema_rate)
        if self.cuda:
            torch.cuda.synchronize(self.device)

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
        default_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(os.getenv("HL_DEVICE", default_device))
        self.models = []
        self.weights = []
        self._inference_graph = None
        self._inference_input = None
        self._inference_output = None

    def _make_model(self, variant):
        if self.device.type == "cuda":
            width = 8
            blocks = 4
            drop = (0.12, 0.10, 0.15)[variant % 3]
            use_se = variant % 3 != 1
        else:
            width = 2
            blocks = 3
            drop = 0.08
            use_se = False
        model = _WideResNet(
            len(self.classes), width=width, blocks=blocks,
            drop=drop, use_se=use_se,
        )
        return model.to(
            device=self.device, memory_format=torch.channels_last
        ).train()

    @torch.no_grad()
    def _refresh_bn(self, model, images, batch):
        bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        model.eval()
        for bn in bns:
            bn.reset_running_stats()
            bn.momentum = None
            bn.train()
        count = min(len(images) // batch, 64)
        if count == 0:
            count = 1
        ids = torch.randperm(len(images), device=self.device)[:count * batch]
        for idx in ids.split(batch):
            x = images.index_select(0, idx).float() * (1.0 / 255.0)
            flip = torch.rand(
                (len(idx), 1, 1, 1), device=self.device
            ) < 0.5
            x = torch.where(flip, x.flip(2), x)
            x = ((x - self.mean) / self.std).permute(0, 3, 1, 2)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda",
                cache_enabled=False,
            ):
                model(x)
        for bn in bns:
            bn.momentum = 0.1
        model.eval()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4100.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2 ** 32))
        cuda = self.device.type == "cuda"
        if cuda:
            if self.device.index is not None:
                torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.models = []
        self.weights = []
        self._inference_graph = None
        self._inference_input = None
        self._inference_output = None

        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(inverse)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(
            inverse, dtype=torch.long, device=self.device
        )
        classes = len(self.classes)
        if classes == 1:
            return self

        batch = min(256 if cuda else 128, n)
        sample_sum = torch.zeros(3, device=self.device, dtype=torch.float64)
        sample_sq = torch.zeros_like(sample_sum)
        for chunk in images.split(2048):
            values = chunk.float() * (1.0 / 255.0)
            sample_sum += values.sum((0, 1, 2), dtype=torch.float64)
            sample_sq += values.square().sum((0, 1, 2), dtype=torch.float64)
        mean = sample_sum / (n * 1024)
        std = (sample_sq / (n * 1024) - mean.square()).clamp_min(1e-6).sqrt()
        self.mean = mean.float().view(1, 1, 1, 3)
        self.std = std.float().view(1, 1, 1, 3)
        del values, sample_sum, sample_sq

        base_targets = F.one_hot(targets, num_classes=classes).float()
        planned_models = 1
        variant = 0
        previous_epoch_time = None
        while variant < planned_models:
            remaining = deadline - time.monotonic()
            if variant and (
                remaining < 100.0
                or remaining < 110.0 * previous_epoch_time
            ):
                break

            torch.manual_seed(int(seed) + 1009 * variant)
            model = self._make_model(variant)
            smooth = 0.04 if variant % 2 == 0 else 0.06
            labels = base_targets * (1.0 - smooth) + smooth / classes
            trainer = _Trainer(
                model, images, labels, self.mean, self.std,
                batch, variant, self.device, cuda,
            )
            trainer.prepare()

            peak_lr = 0.1 * batch / 128.0
            if variant % 2 == 1:
                peak_lr *= 0.9
            warmup = 6
            durations = []
            epoch = 0
            target_epochs = 320
            max_epochs = 420 if cuda else 200
            progress = 0.0
            model_deadline = deadline
            estimated_time = previous_epoch_time

            while epoch < max_epochs:
                now = time.monotonic()
                if estimated_time is not None and epoch > 0:
                    if now + estimated_time * 1.25 + 5.0 >= model_deadline:
                        break
                if now >= deadline - 5.0:
                    break

                if epoch < warmup:
                    lr = peak_lr * (0.15 + 0.85 * (epoch + 1) / warmup)
                else:
                    lr = peak_lr * (
                        0.003 + 0.997 * 0.5 * (1.0 + math.cos(math.pi * progress))
                    )

                strength = 1.0
                if epoch < 8:
                    strength = 0.65 + 0.35 * epoch / 8.0
                if progress > 0.82:
                    strength = 1.0 - 0.65 * min(
                        1.0, (progress - 0.82) / 0.18
                    )
                mix_strength = min(1.0, (epoch + 1) / 5.0)
                if progress > 0.78:
                    mix_strength *= max(
                        0.0, 1.0 - (progress - 0.78) / 0.17
                    )
                ema_rate = 0.055 if progress < 0.7 else 0.025
                if epoch < 5:
                    ema_rate = 0.15

                t0 = time.monotonic()
                trainer.epoch(lr, strength, mix_strength, ema_rate)
                elapsed = time.monotonic() - t0
                epoch += 1
                durations.append(elapsed)
                if len(durations) > 12:
                    durations.pop(0)
                if epoch >= 2:
                    measured = float(np.median(
                        durations[1:] if epoch <= 12 else durations
                    ))
                    if estimated_time is None:
                        estimated_time = measured
                    else:
                        estimated_time = 0.75 * estimated_time + 0.25 * measured
                else:
                    estimated_time = elapsed

                if epoch == 5:
                    remaining = max(0.0, deadline - time.monotonic() - 15.0)
                    capacity = remaining / max(estimated_time * 1.035, 1e-3)
                    if variant == 0 and cuda:
                        if capacity >= 765:
                            planned_models = 3
                        elif capacity >= 465:
                            planned_models = 2
                    left = planned_models - variant
                    model_deadline = time.monotonic() + remaining / left
                    target_epochs = min(
                        max_epochs,
                        max(epoch + 1, epoch + int(capacity / left)),
                    )
                if epoch >= warmup:
                    if epoch % 4 == 0 and estimated_time is not None:
                        affordable = int(
                            max(0.0, model_deadline - time.monotonic() - 4.0)
                            / (estimated_time * 1.025)
                        )
                        proposed = min(max_epochs, epoch + affordable)
                        if proposed < target_epochs:
                            target_epochs = max(epoch + 1, proposed)
                        elif progress < 0.80:
                            target_epochs = min(proposed, target_epochs + 3)
                    steps_left = max(1, target_epochs - epoch)
                    progress += (1.0 - progress) / steps_left
                    progress = min(1.0, progress)
                if epoch >= target_epochs:
                    break

            model = trainer.finish()
            previous_epoch_time = max(0.001, float(estimated_time or 1.0))
            del trainer, labels
            if cuda:
                torch.cuda.synchronize(self.device)
            if time.monotonic() + 2.0 * previous_epoch_time + 4.0 < deadline:
                self._refresh_bn(model, images, batch)
            model.requires_grad_(False)
            if cuda:
                model.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
            self.models.append(model)
            self.weights.append(min(1.0, max(0.1, epoch / 180.0)))
            variant += 1
            if cuda:
                torch.cuda.synchronize(self.device)

        del images, targets, base_targets
        weight_sum = sum(self.weights)
        self.weights = [w / weight_sum for w in self.weights]
        if cuda:
            self._prepare_inference()
        return self

    def _views(self, images):
        x = images.float() * (1.0 / 255.0)
        x = ((x - self.mean) / self.std).permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = [
            x,
            padded[:, :, 0:32, 0:32],
            padded[:, :, 0:32, 4:36],
            padded[:, :, 4:36, 0:32],
            padded[:, :, 4:36, 4:36],
        ]
        x = torch.cat(views, dim=0)
        x = torch.cat((x, x.flip(3)), dim=0)
        if self.device.type == "cuda":
            x = x.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
        else:
            x = x.contiguous(memory_format=torch.channels_last)
        return x

    def _infer(self, images):
        n = images.shape[0]
        views = self._views(images)
        scores = None
        for model, weight in zip(self.models, self.weights):
            logits = model(views).float().reshape(2, 5, n, -1)
            logits = logits.mean(0)
            clean = logits[0]
            shifted = logits[1:].mean(0)
            combined = 0.65 * clean + 0.35 * shifted
            if scores is None:
                scores = combined * weight
            else:
                scores = scores + combined * weight
        return scores.argmax(1)

    @torch.inference_mode()
    def _prepare_inference(self):
        self._inference_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._inference_output = self._infer(self._inference_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._inference_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._inference_graph, stream=stream):
            self._inference_output = self._infer(self._inference_input)
        self._inference_graph.replay()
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
        if self._inference_graph is not None:
            source = torch.as_tensor(
                np.ascontiguousarray(X), dtype=torch.uint8, device=self.device
            )
            if n == 1:
                self._inference_input.copy_(source)
                self._inference_graph.replay()
                index = self._inference_output.cpu().numpy()
                return self.classes[index]
            result = torch.empty(n, dtype=torch.long, device=self.device)
            for i in range(n):
                self._inference_input.copy_(source[i:i + 1])
                self._inference_graph.replay()
                result[i:i + 1].copy_(self._inference_output)
            return self.classes[result.cpu().numpy()]
        result = []
        for i in range(n):
            tensor = torch.as_tensor(
                np.ascontiguousarray(X[i:i + 1]),
                dtype=torch.uint8,
                device=self.device,
            )
            result.append(self._infer(tensor).item())
        return self.classes[np.asarray(result, dtype=np.int64)]
