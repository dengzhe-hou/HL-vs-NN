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
    def __init__(self, cin, cout, stride, drop, se, pooled):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SE(cout) if se else nn.Identity()
        self.pooled = pooled and stride == 2

        if cin != cout or stride != 1:
            self.shortcut = nn.Conv2d(
                cin, cout, 1, 1 if self.pooled else stride, bias=False
            )
        else:
            self.shortcut = None

        self.drop = drop if self.shortcut is None else 0.0

    def forward(self, x):
        z = F.silu(self.bn1(x))
        if self.shortcut is None:
            residual = x
        elif self.pooled:
            residual = self.shortcut(F.avg_pool2d(z, 2, 2))
        else:
            residual = self.shortcut(z)

        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)

        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) < keep
            z = z * mask.to(z.dtype) * (1.0 / keep)

        return residual + z


class _Network(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()

        if variant == 0:
            widths = (96, 192, 384)
            depths = (4, 4, 4)
            stem = 32
            drop = 0.09
            se_stages = (1, 2)
            pooled = False
        elif variant == 1:
            widths = (64, 160, 320, 512)
            depths = (3, 4, 4, 2)
            stem = 32
            drop = 0.10
            se_stages = (2, 3)
            pooled = True
        elif variant == 2:
            widths = (96, 192, 384)
            depths = (4, 4, 4)
            stem = 48
            drop = 0.07
            se_stages = ()
            pooled = True
        else:
            widths = (80, 160, 320)
            depths = (5, 5, 5)
            stem = 32
            drop = 0.10
            se_stages = (1, 2)
            pooled = False

        self.stem = nn.Conv2d(3, stem, 3, 1, 1, bias=False)
        cin = stem
        blocks = []
        index = 0
        total = sum(depths)

        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                blocks.append(
                    _Block(
                        cin,
                        width,
                        stride,
                        drop * index / (total - 1),
                        stage in se_stages,
                        pooled,
                    )
                )
                cin = width
                index += 1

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

        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = F.silu(self.bn(x))
        return self.head(x.mean((2, 3)))


class _Augmentation:
    def __init__(self, device, mean, std, variant):
        self.device = device
        self.mean = mean
        self.inv_std = std.reciprocal()
        self.variant = variant

        a = torch.arange(32, device=device, dtype=torch.float32)
        self.x = (a - 15.5).view(1, 1, 32)
        self.y = (a - 15.5).view(1, 32, 1)
        self.ix = a.view(1, 1, 32)
        self.iy = a.view(1, 32, 1)

        self.gray = torch.tensor(
            (0.299, 0.587, 0.114), device=device
        ).view(1, 3, 1, 1)

        if variant == 0:
            self.spatial_prob = 0.52
            self.color_prob = 0.88
            self.cutmix_prob = 0.36
            self.mixup_prob = 0.08
            self.cutout_prob = 0.87
        elif variant == 1:
            self.spatial_prob = 0.58
            self.color_prob = 0.93
            self.cutmix_prob = 0.43
            self.mixup_prob = 0.10
            self.cutout_prob = 0.88
        elif variant == 2:
            self.spatial_prob = 0.46
            self.color_prob = 0.85
            self.cutmix_prob = 0.31
            self.mixup_prob = 0.13
            self.cutout_prob = 0.90
        else:
            self.spatial_prob = 0.56
            self.color_prob = 0.90
            self.cutmix_prob = 0.39
            self.mixup_prob = 0.08
            self.cutout_prob = 0.88

    def spatial(self, images, strength):
        n = images.shape[0]
        r = torch.rand((9, n, 1, 1), device=self.device)

        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (r[1] * 9.0).floor() - 4.0
        dy = (r[2] * 9.0).floor() - 4.0

        kind = (r[3] * 6.0).long()
        mag = (0.22 + 0.78 * r[4]) * strength
        mag = mag * torch.where(r[5] < 0.5, -1.0, 1.0)
        mag = mag * (r[6] < self.spatial_prob * strength)

        angle = mag * (kind == 0) * (math.pi * 26.0 / 180.0)
        shear_x = mag * (kind == 1) * 0.30
        shear_y = mag * (kind == 2) * 0.30
        scale = 1.0 + mag * (kind == 3) * 0.15
        shift = mag * (kind == 4) * 5.0
        dx = dx + shift * (r[7] < 0.5)
        dy = dy + shift * (r[7] >= 0.5)

        aspect = mag * (kind == 5) * 0.13
        c = angle.cos() * scale
        s = angle.sin() * scale
        x = self.x * flip
        y = self.y

        gx = ((c + aspect) * x + (shear_x - s) * y + dx) / 16.0
        gy = ((s + shear_y) * x + (c - aspect) * y + dy) / 16.0

        return F.grid_sample(
            images,
            torch.stack((gx, gy), dim=-1),
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        )

    def color(self, x, strength):
        n = x.shape[0]
        r = torch.rand((6, n, 1, 1, 1), device=self.device)
        op = (r[0] * 13.0).long()
        op = torch.where(r[1] < self.color_prob * strength, op, 13)
        mag = (0.22 + 0.78 * r[2]) * strength
        signed = mag * torch.where(r[3] < 0.5, -1.0, 1.0)

        gray = (x * self.gray).sum(1, keepdim=True)
        avg = gray.mean((2, 3), keepdim=True)

        out = torch.where(op == 0, x * (1.0 + 0.75 * signed), x)
        out = torch.where(
            op == 1, avg + (x - avg) * (1.0 + 0.85 * signed), out
        )
        out = torch.where(
            op == 2, gray + (x - gray) * (1.0 + 0.90 * signed), out
        )

        blurred = F.avg_pool2d(
            x, 3, stride=1, padding=1, count_include_pad=False
        )
        out = torch.where(
            op == 3, x + (x - blurred) * (1.35 * signed), out
        )

        low = x.amin((2, 3), keepdim=True)
        high = x.amax((2, 3), keepdim=True)
        contrast = (x - low) / (high - low).clamp_min(1.0 / 255.0)

        out = torch.where(op == 4, x + mag * (contrast - x), out)

        solar = torch.where(x >= 1.0 - 0.62 * mag, 1.0 - x, x)
        out = torch.where(op == 5, solar, out)

        levels = torch.exp2(8.0 - (4.0 * mag).round())
        poster = (x * (255.0 / 256.0) * levels).floor() / levels
        out = torch.where(op == 6, poster, out)
        out = torch.where(op == 7, x + 0.25 * signed, out)
        out = torch.where(op == 8, x + mag * (gray - x), out)
        out = torch.where(
            op == 9, x + (x - blurred) * (1.8 * mag), out
        )
        out = torch.where(op == 10, x * (1.0 + 0.45 * signed), out)
        out = torch.where(
            op == 11, gray + (x - gray) * (1.0 + 0.65 * signed), out
        )

        channel_gain = torch.rand((n, 3, 1, 1), device=self.device)
        channel_gain = 1.0 + (channel_gain - 0.5) * 0.42 * mag
        out = torch.where(op == 12, x * channel_gain, out)

        if self.variant == 1 or self.variant == 3:
            jitter = (r[4] - 0.5) * 0.16 * strength
            gain = 1.0 + (r[5] - 0.5) * 0.18 * strength
            out = out * gain + jitter

        return out.clamp_(0.0, 1.0)

    def mix(self, x, targets, strength, mix_scale):
        n = x.shape[0]
        r = torch.rand((12, n, 1, 1), device=self.device)
        choice = r[0]

        do_cutmix = choice < self.cutmix_prob * mix_scale
        do_mixup = (
            (choice >= self.cutmix_prob * mix_scale)
            & (choice < (self.cutmix_prob + self.mixup_prob) * mix_scale)
        )
        do_cutout = (
            ~(do_cutmix | do_mixup)
            & (r[1] < self.cutout_prob)
        )

        cx = (r[2] * 32.0).floor()
        cy = (r[3] * 32.0).floor()
        side = (32.0 * r[4].sqrt()).floor()

        x0 = (cx - (side * 0.5).floor()).clamp_min(0.0)
        y0 = (cy - (side * 0.5).floor()).clamp_min(0.0)
        x1 = (cx + (side * 0.5).ceil()).clamp_max(32.0)
        y1 = (cy + (side * 0.5).ceil()).clamp_max(32.0)

        patch = (
            (self.ix >= x0)
            & (self.ix < x1)
            & (self.iy >= y0)
            & (self.iy < y1)
            & do_cutmix
        )

        fraction = (x1 - x0) * (y1 - y0) * (1.0 / 1024.0)
        fraction = fraction * do_cutmix

        a = r[5].clamp_min(1e-6).pow(3.0)
        b = r[6].clamp_min(1e-6).pow(3.0)
        lam = torch.minimum(a, b) / (a + b).clamp_min(1e-15)
        lam = lam * do_mixup

        partner_x = x.roll(n // 2, dims=0)
        partner_y = targets.roll(n // 2, dims=0)

        mix_weight = torch.where(patch, 1.0, lam).unsqueeze(1)
        x = torch.lerp(x, partner_x, mix_weight)
        targets = torch.lerp(
            targets, partner_y, (fraction + lam).reshape(n, 1)
        )

        cut_x = (32.0 * r[7]).floor()
        cut_y = (32.0 * r[8]).floor()
        cut_side = (
            (0.35 + 0.65 * strength) * (12.0 + 8.0 * r[9])
        ).round()

        erased = (
            ((self.ix - cut_x).abs() < 0.5 * cut_side)
            & ((self.iy - cut_y).abs() < 0.5 * cut_side)
            & do_cutout
        )

        x = x.masked_fill_(erased.unsqueeze(1), 0.0)
        return x, targets

    def __call__(self, images, targets, controls):
        strength = controls[0]
        mix_scale = controls[1]

        x = self.spatial(images, strength)
        x = self.color(x, strength)
        x = (x - self.mean) * self.inv_std
        x, targets = self.mix(x, targets, strength, mix_scale)

        smoothing = controls[2]
        targets = targets * (1.0 - smoothing) + smoothing / targets.shape[1]
        return x.contiguous(memory_format=torch.channels_last), targets


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def _make_model(self, variant):
        return _Network(len(self.classes), variant).to(
            device=self.device, memory_format=torch.channels_last
        )

    @staticmethod
    def _controls(progress, variant):
        fade = min(1.0, max(0.0, (progress - 0.78) / 0.22))
        strength = 1.0 - 0.76 * fade
        mix_scale = min(1.0, max(0.0, (0.94 - progress) / 0.17))
        smoothing = (0.035 if variant != 2 else 0.025) * (1.0 - 0.65 * fade)
        return strength, mix_scale, smoothing

    @staticmethod
    def _learning_rate(progress, epoch, target_epochs, base_lr):
        warmup = min(5.0, max(1.0, target_epochs * 0.045))
        if epoch < warmup:
            return base_lr * (0.06 + 0.94 * epoch / warmup)

        warm_fraction = warmup / max(1, target_epochs)
        t = (progress - warm_fraction) / max(1e-6, 1.0 - warm_fraction)
        t = min(1.0, max(0.0, t))
        return base_lr * (0.002 + 0.499 * (1.0 + math.cos(math.pi * t)))

    @staticmethod
    def _initial_plan(available, variant):
        if variant == 0:
            if available >= 590:
                return min(370, int(available * 0.54))
            if available >= 410:
                return min(320, int(available * 0.60))
            if available >= 340:
                return int(available * 0.64)
            return min(380, available)

        if variant == 1:
            if available >= 520:
                return min(345, int(available * 0.55))
            return min(350, available)

        if variant == 2:
            if available >= 520:
                return min(330, int(available * 0.55))
            return min(345, available)

        return min(340, available)

    def _train_network(self, images, labels, seed, variant, deadline):
        torch.manual_seed(seed)

        n = len(images)
        batch = self.batch
        steps = (n + batch - 1) // batch
        padded_size = steps * batch

        net = self._make_model(variant)
        ema = self._make_model(variant)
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

        base_lr = (0.18 if variant != 1 else 0.19) * batch / 256.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 0.0005},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=base_lr * 0.06,
            momentum=0.9,
            nesterov=True,
            fused=self.cuda,
        )

        params = list(net.parameters())
        avg_params = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        avg_buffers = [b for b in ema.buffers() if b.is_floating_point()]

        augmentation = _Augmentation(
            self.device, self.mean, self.std, variant
        )

        controls = torch.tensor(
            self._controls(0.0, variant),
            device=self.device,
            dtype=torch.float32,
        )
        static_idx = torch.arange(batch, device=self.device) % n

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x, y = augmentation(
                images[static_idx], labels[static_idx], controls
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.cuda,
            ):
                logits = net(x)
                loss = F.cross_entropy(logits, y)
            loss.backward()

        graph = None
        update = 0

        if self.cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(5):
                    static_idx.copy_(
                        torch.randint(n, (batch,), device=self.device)
                    )
                    forward_backward()
                    optimizer.step()
                    update += 1

            torch.cuda.current_stream(self.device).wait_stream(stream)
            self._sync()

            ema.load_state_dict(net.state_dict())
            optimizer.zero_grad(set_to_none=True)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                forward_backward()

            self._sync()

        target_epochs = 350 if variant == 0 else 320
        epoch = 0
        progress = 0.0
        planned = False
        durations = []
        estimate = None

        while epoch < target_epochs:
            now = time.monotonic()
            remaining = deadline - now

            if remaining < max(3.0, (estimate or 0.0) * 1.1):
                break

            if epoch >= 3:
                recent = durations[-10:]
                estimate = float(np.median(recent))
                safe_epochs = max(
                    1, int(remaining / max(0.001, estimate * 1.035))
                )
                available = epoch + safe_epochs

                if not planned:
                    target_epochs = max(
                        epoch + 1, self._initial_plan(available, variant)
                    )
                    planned = True
                elif available < target_epochs - 2:
                    target_epochs = available

            epoch_start = time.monotonic()
            progress_step = (1.0 - progress) / max(1, target_epochs - epoch)

            strength, mix_scale, smoothing = self._controls(
                progress, variant
            )
            controls[0].fill_(strength)
            controls[1].fill_(mix_scale)
            controls[2].fill_(smoothing)

            order = torch.randperm(n, device=self.device)
            if padded_size > n:
                extra = padded_size - n
                if extra <= n:
                    order = torch.cat((order, order[:extra]))
                else:
                    order = order.repeat((padded_size + n - 1) // n)
                    order = order[:padded_size]

            order = order.view(steps, batch)

            for step in range(steps):
                p = progress + progress_step * step / steps
                lr = self._learning_rate(
                    p, epoch + step / steps, target_epochs, base_lr
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                static_idx.copy_(order[step])

                if graph is None:
                    forward_backward()
                else:
                    graph.replay()

                optimizer.step()
                update += 1

                if update % 4 == 0:
                    decay = min(0.984, (1.0 + update) / (25.0 + update))
                    with torch.no_grad():
                        torch._foreach_lerp_(avg_params, params, 1.0 - decay)
                        torch._foreach_lerp_(
                            avg_buffers, buffers, 1.0 - decay
                        )

                if step % 32 == 31:
                    if time.monotonic() >= deadline - 2.0:
                        self._sync()
                        return ema.eval(), epoch, estimate

            self._sync()
            elapsed = time.monotonic() - epoch_start

            if epoch > 0:
                durations.append(elapsed)

            epoch += 1
            progress = min(1.0, progress + progress_step)

            if durations:
                estimate = float(np.median(durations[-10:]))

        self._sync()

        if update < 4:
            return net.eval(), epoch, estimate

        return ema.eval(), epoch, estimate

    @torch.no_grad()
    def _refresh_bn(self, model, images):
        model.eval()
        bns = [
            m for m in model.modules() if isinstance(m, nn.BatchNorm2d)
        ]

        for m in bns:
            m.reset_running_stats()
            m.train()

        count = min(len(images), 12288)
        order = torch.randperm(len(images), device=self.device)[:count]

        for step, idx in enumerate(order.split(self.batch)):
            if idx.numel() < 2:
                continue

            momentum = 1.0 / (step + 1)
            for m in bns:
                m.momentum = momentum

            x = images[idx]
            x = torch.where(
                torch.rand(
                    (len(idx), 1, 1, 1), device=self.device
                ) < 0.5,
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
        deadline = start + 4115.0

        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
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
            torch.cuda.set_per_process_memory_fraction(0.86, self.device)
            torch.backends.cudnn.benchmark = False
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
            torch.as_tensor(
                inverse, device=self.device, dtype=torch.long
            ),
            num_classes=len(self.classes),
        ).float()

        estimates = []

        for variant in range(4):
            remaining = deadline - time.monotonic()

            if variant > 0:
                if not estimates:
                    break

                if variant == 1:
                    expected = estimates[0] * 0.82
                elif variant == 2:
                    expected = estimates[0] * 0.95
                else:
                    expected = estimates[0] * 1.02

                if remaining < 145.0 * expected + 12.0:
                    break

            model, epochs, estimate = self._train_network(
                images,
                labels,
                int(seed) + 104729 * variant,
                variant,
                deadline,
            )

            if estimate is not None:
                estimates.append(estimate)

            if variant > 0 and epochs < 95:
                del model
                break

            self._sync()

            if time.monotonic() < start + 4150.0:
                self._refresh_bn(model, images)

            model.requires_grad_(False)
            model.eval()

            if self.cuda:
                model.half()

            self.models.append(model)

            quality = min(1.0, max(0.30, epochs / 240.0))
            if variant == 0:
                quality *= 1.06
            elif variant == 1:
                quality *= 1.02
            self.weights.append(quality)

            self._sync()

            if time.monotonic() >= deadline:
                break

        weight_sum = sum(self.weights)
        self.weights = [w / weight_sum for w in self.weights]

        self.infer_dtype = torch.float16 if self.cuda else torch.float32
        self.infer_mean = self.mean.to(self.infer_dtype)
        self.infer_inv_std = self.std.reciprocal().to(self.infer_dtype)

        del images, labels

        if self.cuda:
            torch.cuda.empty_cache()
            self._prepare_graph()

        return self

    def _inference(self, raw):
        x = raw.permute(0, 3, 1, 2).to(self.infer_dtype)
        x = (x * (1.0 / 255.0) - self.infer_mean) * self.infer_inv_std

        n = x.shape[0]
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")

        views = torch.cat(
            (
                x,
                padded[:, :, 1:33, 2:34],
                padded[:, :, 3:35, 2:34],
                padded[:, :, 2:34, 1:33],
                padded[:, :, 2:34, 3:35],
                padded[:, :, 0:32, 2:34],
                padded[:, :, 4:36, 2:34],
                padded[:, :, 2:34, 0:32],
                padded[:, :, 2:34, 4:36],
            ),
            dim=0,
        )

        views = torch.cat((views, views.flip(3)), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)

        combined = None

        for model, weight in zip(self.models, self.weights):
            logits = model(views).float().reshape(2, 9, n, -1)
            z = logits.mean(dim=0)

            center = z[0]
            near = z[1:5].mean(dim=0)
            far = z[5:9].mean(dim=0)

            score = 0.54 * center + 0.34 * near + 0.12 * far
            score = score - score.mean(dim=1, keepdim=True)

            probabilities = F.softmax(logits * 0.65, dim=-1).mean(dim=0)
            probabilities = (
                0.54 * probabilities[0]
                + 0.34 * probabilities[1:5].mean(dim=0)
                + 0.12 * probabilities[5:9].mean(dim=0)
            )

            score = score + 0.55 * probabilities
            score = score * weight

            if combined is None:
                combined = score
            else:
                combined = combined + score

        return combined.argmax(dim=1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self._graph_input = torch.zeros(
            (1, 32, 32, 3),
            dtype=torch.uint8,
            device=self.device,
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

        raw = torch.as_tensor(
            np.ascontiguousarray(X),
            dtype=torch.uint8,
            device=self.device,
        )

        if self._graph is not None:
            if n == 1:
                self._graph_input.copy_(raw)
                self._graph.replay()
                return self.classes[self._graph_output.cpu().numpy()]

            results = torch.empty(
                n, dtype=torch.long, device=self.device
            )

            for i in range(n):
                self._graph_input.copy_(raw[i:i + 1])
                self._graph.replay()
                results[i:i + 1].copy_(self._graph_output)

            return self.classes[results.cpu().numpy()]

        outputs = [
            self._inference(raw[i:i + 1]).cpu().numpy()
            for i in range(n)
        ]
        return self.classes[np.concatenate(outputs)]
