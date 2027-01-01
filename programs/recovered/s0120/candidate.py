import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.fc2(F.silu(self.fc1(s)))
        return x * (2.0 * s.sigmoid()).view(x.shape[0], -1, 1, 1)


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, se):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.se = _SqueezeExcite(cout) if se else nn.Identity()
        self.drop = drop

    def forward(self, x):
        z = F.silu(self.bn1(x))
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop > 0:
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) >= self.drop
            z = z * mask.to(z.dtype) / (1.0 - self.drop)
        return residual + z


class _WideNet(nn.Module):
    def __init__(self, classes, widths, depths, drop, se):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        cin = 32
        total = sum(depths)
        index = 0
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                layers.append(
                    _WideBlock(
                        cin,
                        width,
                        stride,
                        drop * index / max(total - 1, 1),
                        se and stage > 0,
                    )
                )
                cin = width
                index += 1
        self.blocks = nn.Sequential(*layers)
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
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = F.silu(self.bn(x))
        return self.head(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.std = std
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.x = (axis - 15.5).view(1, 1, 32)
        self.y = (axis - 15.5).view(1, 32, 1)
        self.ix = axis.view(1, 1, 32)
        self.iy = axis.view(1, 32, 1)
        self.gray = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 3, 1, 1)

    def spatial(self, images, strength):
        n = images.shape[0]
        d = self.device
        r = torch.rand((9, n, 1, 1), device=d)
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (r[1] * 9).floor() - 4.0
        dy = (r[2] * 9).floor() - 4.0

        use = r[3] < (0.52 * strength)
        kind = (r[4] * 5).long()
        mag = (0.25 + 0.75 * r[5]) * strength
        mag = mag * torch.where(r[6] < 0.5, -1.0, 1.0)
        mag = mag * use

        angle = mag * (kind == 0) * (math.pi * 26.0 / 180.0)
        shear_x = mag * (kind == 1) * 0.30
        shear_y = mag * (kind == 2) * 0.30
        scale = 1.0 + mag * (kind == 3) * 0.15
        shift = mag * (kind == 4) * 5.0
        dx = dx + shift * (r[7] < 0.5)
        dy = dy + shift * (r[7] >= 0.5)

        c = angle.cos() * scale
        s = angle.sin() * scale
        x = self.x * flip
        y = self.y
        gx = (c * x + (shear_x - s) * y + dx) / 16.0
        gy = ((s + shear_y) * x + c * y + dy) / 16.0
        grid = torch.stack((gx, gy), dim=-1)
        return F.grid_sample(
            images,
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        )

    def color(self, x, strength):
        n = x.shape[0]
        d = self.device
        r = torch.rand((5, n, 1, 1, 1), device=d)
        op = (r[0] * 12).long()
        op = torch.where(r[1] < 0.88 * strength, op, 12)
        mag = (0.25 + 0.75 * r[2]) * strength
        signed = mag * torch.where(r[3] < 0.5, -1.0, 1.0)
        gray = (x * self.gray).sum(1, keepdim=True)
        avg = gray.mean((2, 3), keepdim=True)

        result = torch.where(op == 0, x * (1.0 + 0.75 * signed), x)
        result = torch.where(
            op == 1, avg + (x - avg) * (1.0 + 0.85 * signed), result
        )
        result = torch.where(
            op == 2, gray + (x - gray) * (1.0 + 0.90 * signed), result
        )

        blurred = F.avg_pool2d(
            x, 3, stride=1, padding=1, count_include_pad=False
        )
        result = torch.where(
            op == 3, x + (x - blurred) * (1.5 * signed), result
        )
        low = x.amin((2, 3), keepdim=True)
        high = x.amax((2, 3), keepdim=True)
        contrast = (x - low) / (high - low).clamp_min(1.0 / 255.0)
        result = torch.where(
            op == 4, x + mag * (contrast - x), result
        )
        solar = torch.where(x >= 1.0 - mag * 0.65, 1.0 - x, x)
        result = torch.where(op == 5, solar, result)
        levels = torch.pow(2.0, 8.0 - (mag * 4.0).round())
        poster = (x * 255.0 / 256.0 * levels).floor() / levels
        result = torch.where(op == 6, poster, result)
        result = torch.where(
            op == 7, x + 0.25 * signed, result
        )
        result = torch.where(
            op == 8, x + mag * (gray - x), result
        )
        result = torch.where(
            op == 9, x + (x - blurred) * (1.8 * mag), result
        )
        result = torch.where(
            op == 10, x * (1.0 + 0.45 * signed), result
        )
        result = torch.where(
            op == 11, gray + (x - gray) * (1.0 + 0.65 * signed), result
        )
        return result.clamp_(0.0, 1.0)

    def cutout(self, x, strength, probability):
        n = x.shape[0]
        r = torch.rand((4, n, 1, 1), device=self.device)
        cx = (32 * r[0]).floor()
        cy = (32 * r[1]).floor()
        side = (strength * (12.0 + 8.0 * r[2])).round()
        mask = (
            ((self.ix - cx).abs() < side * 0.5)
            & ((self.iy - cy).abs() < side * 0.5)
            & (r[3] < probability)
        )
        return x.masked_fill_(mask.unsqueeze(1), 0.0)

    def cutmix(self, x, targets, rng):
        n = x.shape[0]
        order = torch.randperm(n, device=self.device)
        ratio = math.sqrt(1.0 - float(rng.beta(1.0, 1.0)))
        w = int(32 * ratio)
        h = int(32 * ratio)
        cx = int(rng.integers(0, 32))
        cy = int(rng.integers(0, 32))
        x0 = max(cx - w // 2, 0)
        x1 = min(cx + (w + 1) // 2, 32)
        y0 = max(cy - h // 2, 0)
        y1 = min(cy + (h + 1) // 2, 32)
        x[:, :, y0:y1, x0:x1] = x[order, :, y0:y1, x0:x1]
        fraction = ((x1 - x0) * (y1 - y0)) / 1024.0
        targets = torch.lerp(targets, targets[order], fraction)
        return x, targets

    def __call__(self, images, targets, rng, progress, variant):
        if progress < 0.80:
            strength = 1.0
        else:
            strength = 1.0 - 0.75 * min(1.0, (progress - 0.80) / 0.20)

        x = self.spatial(images, strength)
        x = self.color(x, strength)
        x = (x - self.mean) / self.std

        mix_scale = min(1.0, max(0.0, (0.94 - progress) / 0.16))
        cutmix_prob = (0.34 if variant == 0 else 0.42) * mix_scale
        mixup_prob = (0.07 if variant == 0 else 0.10) * mix_scale
        choice = float(rng.random())

        if choice < cutmix_prob:
            x, targets = self.cutmix(x, targets, rng)
        elif choice < cutmix_prob + mixup_prob:
            lam = float(rng.beta(0.3, 0.3))
            lam = max(lam, 1.0 - lam)
            order = torch.randperm(x.shape[0], device=self.device)
            x = torch.lerp(x, x[order], 1.0 - lam)
            targets = torch.lerp(targets, targets[order], 1.0 - lam)
        else:
            x = self.cutout(x, strength, 0.85)

        return x.contiguous(memory_format=torch.channels_last), targets


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _make_model(self, variant):
        if variant == 0:
            return _WideNet(
                len(self.classes), (96, 192, 384), (4, 4, 4), 0.08, True
            )
        if variant == 1:
            return _WideNet(
                len(self.classes), (96, 192, 384), (4, 4, 4), 0.06, False
            )
        return _WideNet(
            len(self.classes), (80, 160, 320), (5, 5, 5), 0.08, True
        )

    def _update_ema(self, ema_params, params, ema_buffers, buffers, decay):
        torch._foreach_lerp_(ema_params, params, 1.0 - decay)
        torch._foreach_lerp_(ema_buffers, buffers, 1.0 - decay)

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def _train_network(self, images, labels, seed, variant, deadline, estimate):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        n = images.shape[0]
        batch = self.batch
        steps = (n + batch - 1) // batch

        net = self._make_model(variant).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = self._make_model(variant).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        decay_params = []
        other_params = []
        for p in net.parameters():
            if p.ndim >= 2:
                decay_params.append(p)
            else:
                other_params.append(p)

        base_lr = 0.18 * batch / 256.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 0.0005},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            fused=self.cuda,
        )

        params = list(net.parameters())
        ema_params = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        ema_buffers = [b for b in ema.buffers() if b.is_floating_point()]

        aug = _Augment(self.device, self.mean, self.std)
        target_epochs = 340 if variant == 0 else 300
        if estimate is not None:
            target_epochs = min(
                target_epochs,
                max(1, int((deadline - time.monotonic()) / estimate * 0.955)),
            )

        durations = []
        epoch = 0
        update = 0
        progress = 0.0
        planned = False
        epoch_estimate = estimate
        self._sync()

        while epoch < target_epochs:
            epoch_start = time.monotonic()
            remaining = deadline - epoch_start
            if remaining < max(2.0, (epoch_estimate or 0.0) * 1.12):
                break

            if epoch >= 3:
                recent = durations[-8:]
                epoch_estimate = float(np.median(recent))
                safe_epochs = max(
                    1, int(remaining / max(epoch_estimate * 1.035, 0.001))
                )
                if not planned:
                    available = epoch + safe_epochs
                    if variant == 0:
                        if available >= 540:
                            target_epochs = min(350, int(available * 0.55))
                        elif available >= 450:
                            target_epochs = 300
                        else:
                            target_epochs = min(400, available)
                    else:
                        target_epochs = min(320, available)
                    planned = True
                elif epoch + safe_epochs < target_epochs - 2:
                    target_epochs = epoch + safe_epochs

            remaining_epochs = max(1, target_epochs - epoch)
            progress_step = (1.0 - progress) / remaining_epochs
            order = torch.randperm(n, device=self.device)

            for step, idx in enumerate(order.split(batch)):
                if idx.numel() < 2:
                    continue
                p = progress + progress_step * step / steps
                warmup = min(5.0, max(1.0, target_epochs * 0.05))
                fractional_epoch = epoch + step / steps
                if fractional_epoch < warmup:
                    lr = base_lr * (0.05 + 0.95 * fractional_epoch / warmup)
                else:
                    warm_fraction = warmup / max(target_epochs, 1)
                    t = max(0.0, (p - warm_fraction) / max(1e-5, 1 - warm_fraction))
                    lr = base_lr * (
                        0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * t))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x, y = aug(images[idx], labels[idx], rng, p, variant)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.04)

                loss.backward()
                optimizer.step()
                update += 1

                if update % 4 == 0:
                    with torch.no_grad():
                        decay = min(0.982, (1.0 + update) / (25.0 + update))
                        self._update_ema(
                            ema_params, params, ema_buffers, buffers, decay
                        )

                if step % 32 == 31 and time.monotonic() >= deadline - 1.0:
                    self._sync()
                    return ema if update >= 4 else net.eval(), epoch, epoch_estimate

            self._sync()
            elapsed = time.monotonic() - epoch_start
            if epoch > 0:
                durations.append(elapsed)
            epoch += 1
            progress = min(1.0, progress + progress_step)
            if durations:
                epoch_estimate = float(np.median(durations[-8:]))

        if update < 4:
            return net.eval(), epoch, epoch_estimate
        return ema.eval(), epoch, epoch_estimate

    @torch.no_grad()
    def _refresh_bn(self, model, images):
        bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        count = min(len(images), 8192)
        order = torch.randperm(len(images), device=self.device)[:count]
        for idx in order.split(self.batch):
            if idx.numel() < 2:
                continue
            x = images[idx]
            x = torch.where(
                torch.rand((len(idx), 1, 1, 1), device=self.device) < 0.5,
                x.flip(3),
                x,
            )
            x = ((x - self.mean) / self.std).contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.cuda,
            ):
                model(x)
        for m in bns:
            m.momentum = 0.1
        model.eval()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4120.0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        self.batch = 256 if self.cuda else 64
        self.models = []
        self.weights = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        if self.cuda:
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)
        if len(self.classes) == 1:
            return self

        raw = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        )
        images = raw.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        images = images.contiguous(memory_format=torch.channels_last)
        del raw

        self.mean = images.mean((0, 2, 3), keepdim=True)
        self.std = images.std((0, 2, 3), keepdim=True).clamp_min_(1e-4)
        labels = F.one_hot(
            torch.as_tensor(inverse, device=self.device, dtype=torch.long),
            num_classes=len(self.classes),
        ).float()

        estimate = None
        for variant in range(3):
            remaining = deadline - time.monotonic()
            if variant > 0:
                if estimate is None or remaining < 145 * estimate + 10.0:
                    break

            model, epochs, estimate = self._train_network(
                images,
                labels,
                int(seed) + 104729 * variant,
                variant,
                deadline,
                estimate,
            )

            if variant > 0 and epochs < 75:
                del model
                break

            self._sync()
            if time.monotonic() < start + 4160.0:
                self._refresh_bn(model, images)

            model.requires_grad_(False)
            model.eval()
            if self.cuda:
                model.half()
            self.models.append(model)
            self.weights.append(min(1.0, max(0.35, epochs / 230.0)))

            self._sync()
            if time.monotonic() >= deadline:
                break

        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]
        self.infer_dtype = torch.float16 if self.cuda else torch.float32
        self.infer_mean = self.mean.to(self.infer_dtype)
        self.infer_std = self.std.to(self.infer_dtype)

        del images, labels
        if self.cuda:
            torch.backends.cudnn.benchmark = False
            self._prepare_graph()
        return self

    def _inference(self, raw):
        x = raw.permute(0, 3, 1, 2).to(self.infer_dtype)
        x = (x * (1.0 / 255.0) - self.infer_mean) / self.infer_std
        n = x.shape[0]
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        views = torch.cat(
            (
                x,
                padded[:, :, 0:32, 1:33],
                padded[:, :, 2:34, 1:33],
                padded[:, :, 1:33, 0:32],
                padded[:, :, 1:33, 2:34],
            ),
            dim=0,
        )
        views = torch.cat((views, views.flip(3)), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)
        combined = None
        for model, weight in zip(self.models, self.weights):
            z = model(views).float().reshape(2, 5, n, -1)
            z = z.mean(dim=0)
            z = 0.6 * z[0] + 0.1 * z[1:].sum(dim=0)
            z = z * weight
            combined = z if combined is None else combined + z
        return combined.argmax(dim=1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._inference(self._graph_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self._sync()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._graph_output = self._inference(self._graph_input)
        self._graph = graph
        self._graph.replay()
        self._sync()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.classes) == 1:
            return np.full(n, self.classes[0], dtype=np.int64)

        if self._graph is not None:
            raw = torch.as_tensor(
                np.ascontiguousarray(X), dtype=torch.uint8, device=self.device
            )
            if n == 1:
                self._graph_input.copy_(raw)
                self._graph.replay()
                return self.classes[self._graph_output.cpu().numpy()]
            results = torch.empty(n, dtype=torch.long, device=self.device)
            for i in range(n):
                self._graph_input.copy_(raw[i:i + 1])
                self._graph.replay()
                results[i:i + 1].copy_(self._graph_output)
            return self.classes[results.cpu().numpy()]

        outputs = []
        for i in range(n):
            raw = torch.as_tensor(
                np.ascontiguousarray(X[i:i + 1]),
                device=self.device,
                dtype=torch.uint8,
            )
            outputs.append(self._inference(raw).cpu().numpy())
        return self.classes[np.concatenate(outputs)]
