import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 8)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * (2.0 * s.sigmoid()).view(x.shape[0], -1, 1, 1)


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop, se, activation):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.se = _SE(cout) if se else nn.Identity()
        self.drop = drop
        self.activation = activation

    def forward(self, x):
        h = self.activation(self.bn1(x))
        shortcut = x if self.shortcut is None else self.shortcut(h)
        h = self.conv1(h)
        h = self.conv2(self.activation(self.bn2(h)))
        h = self.se(h)
        if self.training and self.drop:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (h.shape[0], 1, 1, 1), device=h.device
            ).lt(keep)
            h = h * mask.to(h.dtype) * (1.0 / keep)
        return shortcut + h


class _WideNet(nn.Module):
    def __init__(self, classes, widths, depths, drop, se, gelu=False):
        super().__init__()
        self.activation = F.gelu if gelu else F.silu
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        cin = 32
        total = sum(depths)
        index = 0
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                layers.append(
                    _Block(
                        cin,
                        width,
                        stride,
                        drop * index / max(1, total - 1),
                        se and stage > 0,
                        self.activation,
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
        x = self.activation(self.bn(x))
        return self.head(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, mean, std, variant):
        self.device = device
        self.mean = mean
        self.inv_std = std.reciprocal()
        self.variant = variant
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.ix = axis.view(1, 1, 32)
        self.iy = axis.view(1, 32, 1)
        self.x = self.ix - 15.5
        self.y = self.iy - 15.5
        self.gray = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 3, 1, 1)
        self.spatial_prob = (0.56, 0.48, 0.62, 0.52)[variant % 4]
        self.cutmix_prob = (0.39, 0.46, 0.33, 0.42)[variant % 4]
        self.mixup_prob = (0.09, 0.08, 0.14, 0.10)[variant % 4]

    def spatial(self, images, strength):
        n = images.shape[0]
        r = torch.rand((10, n, 1, 1), device=self.device)
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (r[1] * 9).floor() - 4.0
        dy = (r[2] * 9).floor() - 4.0
        use = r[3] < self.spatial_prob * strength
        kind = (r[4] * 6).long()
        mag = (0.20 + 0.80 * r[5]) * strength
        mag = mag * torch.where(r[6] < 0.5, -1.0, 1.0) * use
        angle = mag * (kind == 0) * (math.pi * 27.0 / 180.0)
        sx = mag * (kind == 1) * 0.30
        sy = mag * (kind == 2) * 0.30
        zoom = mag * (kind == 3) * 0.17
        shift = mag * (kind == 4) * 5.0
        aspect = mag * (kind == 5) * 0.14
        dx = dx + shift * (r[7] < 0.5)
        dy = dy + shift * (r[7] >= 0.5)
        c = angle.cos()
        s = angle.sin()
        x = self.x * flip
        gx = (
            c * (1.0 + zoom + aspect) * x
            + (sx - s) * self.y
            + dx
        ) * 0.0625
        gy = (
            (s + sy) * x
            + c * (1.0 + zoom - aspect) * self.y
            + dy
        ) * 0.0625
        grid = torch.stack((gx, gy), dim=-1)
        return F.grid_sample(
            images,
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        )

    def equalize(self, x):
        n = x.shape[0]
        idx = (x * 255.0).round().long().flatten(2)
        hist = torch.zeros(
            (n, 3, 256), dtype=torch.float32, device=x.device
        )
        hist.scatter_add_(2, idx, torch.ones_like(idx, dtype=torch.float32))
        cumulative = hist.cumsum(2)
        first = torch.where(
            hist > 0, cumulative, 1024.0
        ).amin(2, keepdim=True)
        lut = (cumulative - first) / (1024.0 - first).clamp_min(1.0)
        eq = lut.gather(2, idx).view_as(x)
        return torch.where((first < 1024).unsqueeze(-1), eq, x)

    def color(self, x, strength):
        n = x.shape[0]
        r = torch.rand((8, n, 1, 1, 1), device=self.device)
        op = (r[0] * 14).long()
        op = torch.where(r[1] < 0.90 * strength, op, 14)
        mag = (0.20 + 0.80 * r[2]) * strength
        signed = mag * torch.where(r[3] < 0.5, -1.0, 1.0)
        gray = (x * self.gray).sum(1, keepdim=True)
        avg = gray.mean((2, 3), keepdim=True)
        blurred = F.avg_pool2d(
            x, 3, stride=1, padding=1, count_include_pad=False
        )
        low = x.amin((2, 3), keepdim=True)
        high = x.amax((2, 3), keepdim=True)
        auto = (x - low) / (high - low).clamp_min(1.0 / 255.0)
        solar = torch.where(x >= 1.0 - mag * 0.68, 1.0 - x, x)
        levels = torch.exp2(8.0 - (mag * 4.0).round())
        poster = (x * (255.0 / 256.0) * levels).floor() / levels

        z = torch.where(op == 0, x * (1.0 + 0.75 * signed), x)
        z = torch.where(op == 1, x + (x - avg) * (0.85 * signed), z)
        z = torch.where(op == 2, x + (x - gray) * (0.90 * signed), z)
        z = torch.where(op == 3, x + (x - blurred) * (1.45 * signed), z)
        z = torch.where(op == 4, x + mag * (auto - x), z)
        z = torch.where(op == 5, solar, z)
        z = torch.where(op == 6, poster, z)
        z = torch.where(op == 7, x + 0.24 * signed, z)
        z = torch.where(op == 8, x + mag * (gray - x), z)
        z = torch.where(op == 9, x + (x - blurred) * (1.9 * mag), z)
        z = torch.where(op == 10, x * (1.0 + 0.45 * signed), z)
        z = torch.where(op == 11, x + (x - gray) * (0.65 * signed), z)

        if self.variant % 2 == 0:
            eq = self.equalize(x)
            z = torch.where(op == 12, x + mag * (eq - x), z)
        else:
            z = torch.where(op == 12, x + (x - avg) * (0.6 * signed), z)

        channel_shift = torch.rand(
            (n, 3, 1, 1), device=self.device
        ).sub_(0.5)
        z = torch.where(op == 13, x + channel_shift * (0.30 * mag), z)
        small = (r[4] < 0.25 * strength).float() * strength
        z = z * (1.0 + (r[5] - 0.5) * 0.24 * small)
        z = z + (r[6] - 0.5) * 0.11 * small
        return z.clamp_(0.0, 1.0)

    def __call__(self, images, targets, controls):
        strength = controls[0]
        mixing = controls[1]
        erase = controls[2]
        smoothing = controls[3]
        n = images.shape[0]

        x = self.spatial(images, strength)
        x = self.color(x, strength)
        x = (x - self.mean) * self.inv_std

        r = torch.rand((10, n, 1, 1), device=self.device)
        mix = r[0] < self.cutmix_prob * mixing
        interpolate = (
            (r[0] >= self.cutmix_prob * mixing)
            & (r[0] < (self.cutmix_prob + self.mixup_prob) * mixing)
        )
        cut = (~mix) & (~interpolate) & (r[1] < 0.88 * erase)
        cx = (32.0 * r[2]).floor()
        cy = (32.0 * r[3]).floor()
        side = (32.0 * r[4].sqrt()).round()
        ex = (32.0 * r[5]).floor()
        ey = (32.0 * r[6]).floor()
        size = ((12.0 + 8.0 * r[7]) * erase).round()

        patch = (
            ((self.ix - cx).abs() < 0.5 * side)
            & ((self.iy - cy).abs() < 0.5 * side)
            & mix
        )
        hole = (
            ((self.ix - ex).abs() < 0.5 * size)
            & ((self.iy - ey).abs() < 0.5 * size)
            & cut
        )
        partner = x.roll(n // 2, dims=0)
        target_partner = targets.roll(n // 2, dims=0)
        x = torch.where(patch.unsqueeze(1), partner, x)
        x.masked_fill_(hole.unsqueeze(1), 0.0)

        fraction = patch.float().mean((1, 2)).unsqueeze(1)
        lam = 0.5 * r[8].pow(2.2) * interpolate
        x = torch.lerp(x, partner, lam.unsqueeze(1))
        fraction = fraction + lam.view(n, 1)
        targets = torch.lerp(targets, target_partner, fraction)
        targets = targets * (1.0 - smoothing) + smoothing / targets.shape[1]
        return x.contiguous(memory_format=torch.channels_last), targets


class _TrainingStep:
    def __init__(self, net, images, labels, augment, batch, cuda):
        self.net = net
        self.images = images
        self.labels = labels
        self.augment = augment
        self.cuda = cuda
        self.device = images.device
        self.indices = torch.arange(batch, device=self.device) % len(images)
        self.controls = torch.tensor(
            [1.0, 1.0, 1.0, 0.025],
            dtype=torch.float32,
            device=self.device,
        )
        self.graph = None

    def run(self):
        x, target = self.augment(
            self.images.index_select(0, self.indices),
            self.labels.index_select(0, self.indices),
            self.controls,
        )
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.cuda,
        ):
            logits = self.net(x)
            loss = F.cross_entropy(logits, target)
        loss.backward()
        return loss.detach()

    def capture(self):
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.net.zero_grad(set_to_none=True)
                self.run()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self.net.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.loss = self.run()
        self.graph = graph
        for m in self.net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.reset_running_stats()

    def __call__(self, indices):
        self.indices.copy_(indices)
        if self.graph is not None:
            self.graph.replay()
            return self.loss
        self.net.zero_grad(set_to_none=True)
        return self.run()


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _make_model(self, variant):
        configs = (
            ((96, 192, 384), (4, 4, 4), 0.085, True, False),
            ((96, 192, 384), (4, 4, 4), 0.065, False, False),
            ((80, 160, 320), (5, 5, 5), 0.10, True, False),
            ((96, 192, 384), (4, 4, 4), 0.08, True, True),
        )
        widths, depths, drop, se, gelu = configs[variant % len(configs)]
        return _WideNet(
            len(self.classes), widths, depths, drop, se, gelu
        )

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    @staticmethod
    def _controls(progress, variant):
        fade = min(1.0, max(0.0, (progress - 0.79) / 0.21))
        fade = 0.5 - 0.5 * math.cos(math.pi * fade)
        strength = 1.0 - 0.76 * fade
        mixing = min(1.0, max(0.0, (0.945 - progress) / 0.17))
        erase = 1.0 - 0.53 * fade
        smooth = (0.025, 0.035, 0.025, 0.03)[variant % 4]
        smooth = smooth * (1.0 - 0.55 * fade)
        return [strength, mixing, erase, smooth]

    @staticmethod
    def _plan(available, variant):
        if variant == 0:
            if available >= 1020:
                return min(385, int(available * 0.32))
            if available >= 770:
                return min(375, int(available * 0.365))
            if available >= 510:
                return min(365, int(available * 0.535))
            if available >= 450:
                return int(available * 0.555)
            return min(400, available)
        if variant == 1:
            if available >= 760:
                return min(360, int(available * 0.36))
            if available >= 460:
                return min(350, int(available * 0.535))
            return min(380, available)
        if variant == 2 and available >= 470:
            return min(350, int(available * 0.535))
        return min(380, available)

    def _train_network(self, images, labels, seed, variant, deadline, estimate):
        torch.manual_seed(seed)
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

        decay = []
        no_decay = []
        for p in net.parameters():
            if p.ndim >= 2:
                decay.append(p)
            else:
                no_decay.append(p)

        base_lr = (0.18, 0.19, 0.17, 0.16)[variant % 4] * batch / 256.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 0.0005},
                {"params": no_decay, "weight_decay": 0.0},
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
        augment = _Augment(self.device, self.mean, self.std, variant)
        runner = _TrainingStep(net, images, labels, augment, batch, self.cuda)

        if self.cuda:
            runner.capture()

        self._sync()
        target_epochs = 340
        if estimate is not None:
            available = int(
                max(1.0, deadline - time.monotonic()) / (estimate * 1.045)
            )
            target_epochs = max(1, self._plan(available, variant))
        if not self.cuda:
            target_epochs = 100

        durations = []
        epoch = 0
        updates = 0
        progress = 0.0
        planned = False
        epoch_estimate = estimate
        stop = False

        while epoch < target_epochs and not stop:
            epoch_start = time.monotonic()
            remaining = deadline - epoch_start
            if remaining < max(2.0, (epoch_estimate or 0.0) * 1.10):
                break

            if len(durations) >= 3:
                epoch_estimate = float(np.median(durations[-9:]))
                safe_epochs = max(
                    1, int(remaining / max(epoch_estimate * 1.035, 0.001))
                )
                available = epoch + safe_epochs
                if not planned:
                    target_epochs = max(epoch + 1, self._plan(available, variant))
                    planned = True
                elif available < target_epochs - 1:
                    target_epochs = max(epoch + 1, available)

            progress_step = (1.0 - progress) / max(1, target_epochs - epoch)
            controls = self._controls(progress + 0.5 * progress_step, variant)
            runner.controls.copy_(
                torch.tensor(controls, dtype=torch.float32, device=self.device)
            )
            order = torch.randperm(n, device=self.device)
            pad = steps * batch - n
            if pad:
                extra = torch.randint(n, (pad,), device=self.device)
                order = torch.cat((order, extra))
            order = order.view(steps, batch)

            warmup = min(6.0, max(1.0, target_epochs * 0.045))
            warm_fraction = warmup / max(1, target_epochs)
            for step, idx in enumerate(order.unbind(0)):
                fractional_epoch = epoch + step / steps
                p = progress + progress_step * (step / steps)
                if fractional_epoch < warmup:
                    lr = base_lr * (0.04 + 0.96 * fractional_epoch / warmup)
                else:
                    t = min(
                        1.0,
                        max(0.0, (p - warm_fraction) / max(1e-5, 1.0 - warm_fraction)),
                    )
                    lr = base_lr * (
                        0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * t))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                runner(idx)
                optimizer.step()
                updates += 1

                if updates % 4 == 0:
                    with torch.no_grad():
                        ema_decay = min(
                            0.984,
                            (1.0 + updates) / (28.0 + updates),
                        )
                        torch._foreach_lerp_(
                            ema_params, params, 1.0 - ema_decay
                        )
                        torch._foreach_lerp_(
                            ema_buffers, buffers, 1.0 - ema_decay
                        )

                if step % 40 == 39:
                    if time.monotonic() >= deadline - 1.5:
                        self._sync()
                        stop = True
                        break

            self._sync()
            elapsed = time.monotonic() - epoch_start
            if not stop:
                if epoch > 0:
                    durations.append(elapsed)
                epoch += 1
                progress = min(1.0, progress + progress_step)
                if durations:
                    epoch_estimate = float(np.median(durations[-9:]))

        if updates < 4:
            return net.eval(), epoch, epoch_estimate, progress

        if updates % 4:
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, params, 0.016)
                torch._foreach_lerp_(ema_buffers, buffers, 0.016)

        return ema.eval(), epoch, epoch_estimate, progress

    @torch.no_grad()
    def _refresh_bn(self, model, images):
        model.eval()
        bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
            m.train()

        count = min(len(images), 12288)
        order = torch.randperm(len(images), device=self.device)[:count]
        for idx in order.split(self.batch):
            if idx.numel() < 2:
                continue
            x = images.index_select(0, idx)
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
        deadline = start + 4135.0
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
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device,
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
        for variant in range(4):
            remaining = deadline - time.monotonic()
            if variant > 0:
                if estimate is None or remaining < 155.0 * estimate + 12.0:
                    break

            model, epochs, estimate, progress = self._train_network(
                images,
                labels,
                int(seed) + 104729 * variant,
                variant,
                deadline,
                estimate,
            )

            if variant > 0 and (epochs < 85 or progress < 0.80):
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
            self.weights.append(
                min(1.0, max(0.35, epochs / 235.0))
                * min(1.0, max(0.4, progress))
            )

            self._sync()
            if time.monotonic() >= deadline:
                break

        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]
        self.infer_dtype = torch.float16 if self.cuda else torch.float32
        self.infer_mean = self.mean.to(self.infer_dtype)
        self.infer_inv_std = self.std.reciprocal().to(self.infer_dtype)

        del images, labels
        if self.cuda:
            torch.backends.cudnn.benchmark = False
            self._prepare_graph()
        return self

    def _inference(self, raw):
        x = raw.permute(0, 3, 1, 2).to(self.infer_dtype)
        x = (x * (1.0 / 255.0) - self.infer_mean) * self.infer_inv_std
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
            logits = model(views).float().reshape(2, 5, n, -1)
            logits = logits.mean(dim=0)
            z = 0.60 * logits[0] + 0.10 * logits[1:].sum(dim=0)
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
            for _ in range(5):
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
            if n == 1:
                self._graph_input.copy_(
                    torch.from_numpy(np.ascontiguousarray(X))
                )
                self._graph.replay()
                return self.classes[self._graph_output.cpu().numpy()]

            raw = torch.as_tensor(
                np.ascontiguousarray(X), dtype=torch.uint8, device=self.device
            )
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
