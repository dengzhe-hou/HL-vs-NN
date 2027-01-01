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
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.fc2(F.silu(self.fc1(s)))
        return x * (2.0 * torch.sigmoid(s))[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop, se, avg_down):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.drop = drop
        self.se = _SE(cout) if se else nn.Identity()

        if cin == cout and stride == 1:
            self.shortcut = None
        elif avg_down and stride == 2:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        else:
            self.shortcut = nn.Conv2d(
                cin, cout, 1, stride, bias=False
            )

    def forward(self, x):
        z = F.silu(self.bn1(x))
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop > 0.0:
            keep = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) >= self.drop
            z = z * keep.to(z.dtype) * (1.0 / (1.0 - self.drop))
        return residual + z


class _WideNet(nn.Module):
    def __init__(self, classes, widths, depths, drop, se, avg_down):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        blocks = []
        cin = 32
        total = sum(depths)
        index = 0
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                blocks.append(
                    _Block(
                        cin,
                        width,
                        stride,
                        drop * index / max(1, total - 1),
                        se and stage > 0,
                        avg_down,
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


class _Augment:
    def __init__(self, device, mean, std, variant):
        self.device = device
        self.mean = mean
        self.inv_std = std.reciprocal()
        self.variant = variant

        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.x = (axis - 15.5).view(1, 1, 32)
        self.y = (axis - 15.5).view(1, 32, 1)
        self.ix = axis.view(1, 1, 32)
        self.iy = axis.view(1, 32, 1)
        self.gray = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 3, 1, 1)

        self.cutmix_prob = (0.36, 0.43, 0.32, 0.39)[variant % 4]
        self.mixup_prob = (0.075, 0.10, 0.055, 0.08)[variant % 4]
        self.spatial_prob = (0.53, 0.47, 0.60, 0.50)[variant % 4]
        self.cutout_size = (16.0, 15.0, 17.0, 16.0)[variant % 4]

    def spatial(self, images, strength):
        n = images.shape[0]
        r = torch.rand((10, n, 1, 1), device=self.device)

        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (r[1] * 9.0).floor() - 4.0
        dy = (r[2] * 9.0).floor() - 4.0

        use = r[3] < self.spatial_prob * strength
        kind = (r[4] * 6.0).long()
        mag = (0.25 + 0.75 * r[5]) * strength
        mag = mag * torch.where(r[6] < 0.5, -1.0, 1.0)
        mag = mag * use

        angle = mag * (kind == 0) * (math.pi * 26.0 / 180.0)
        shear_x = mag * (kind == 1) * 0.30
        shear_y = mag * (kind == 2) * 0.30
        scale = 1.0 + mag * (kind == 3) * 0.16
        shift = mag * (kind == 4) * 5.0
        aspect = mag * (kind == 5) * 0.13

        dx = dx + shift * (r[7] < 0.5)
        dy = dy + shift * (r[7] >= 0.5)

        c = angle.cos() * scale
        s = angle.sin() * scale
        x = self.x * flip
        y = self.y

        gx = ((c + aspect) * x + (shear_x - s) * y + dx) / 16.0
        gy = ((s + shear_y) * x + (c - aspect) * y + dy) / 16.0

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
        r = torch.rand((7, n, 1, 1, 1), device=self.device)
        op = (r[0] * 14.0).long()
        op = torch.where(r[1] < 0.91 * strength, op, 14)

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

        levels = torch.exp2(8.0 - (mag * 4.0).round())
        poster = (x * (255.0 / 256.0) * levels).floor() / levels
        result = torch.where(op == 6, poster, result)

        result = torch.where(op == 7, x + 0.24 * signed, result)
        result = torch.where(op == 8, x + mag * (gray - x), result)
        result = torch.where(
            op == 9, x + (x - blurred) * (1.8 * mag), result
        )
        result = torch.where(
            op == 10, x * (1.0 + 0.45 * signed), result
        )
        result = torch.where(
            op == 11, gray + (x - gray) * (1.0 + 0.65 * signed), result
        )

        channel_shift = torch.rand(
            (n, 3, 1, 1), device=self.device
        ) - 0.5
        result = torch.where(
            op == 12, x + 0.24 * mag * channel_shift, result
        )

        gamma = torch.exp(0.55 * signed)
        result = torch.where(
            op == 13, x.clamp_min(1e-5).pow(gamma), result
        )

        mild = (r[4] < 0.30 * strength).float()
        result = result * (1.0 + mild * (r[5] - 0.5) * 0.20)
        result = result + mild * (r[6] - 0.5) * 0.075
        return result.clamp_(0.0, 1.0)

    def mix(self, x, targets, strength, mix_scale):
        n = x.shape[0]
        r = torch.rand((12, n, 1, 1), device=self.device)
        order = torch.randperm(n, device=self.device)
        partner = x[order]
        other_targets = targets[order]

        cut_threshold = self.cutmix_prob * mix_scale
        mix_threshold = (self.cutmix_prob + self.mixup_prob) * mix_scale
        use_cut = r[0] < cut_threshold
        use_mix = (r[0] >= cut_threshold) & (r[0] < mix_threshold)
        use_out = (r[0] >= mix_threshold) & (r[1] < 0.87)

        cx = (32.0 * r[2]).floor()
        cy = (32.0 * r[3]).floor()
        side = (32.0 * r[4].sqrt()).floor()
        left = (side * 0.5).floor()
        right = side - left

        cut_mask = (
            (self.ix >= cx - left)
            & (self.ix < cx + right)
            & (self.iy >= cy - left)
            & (self.iy < cy + right)
            & use_cut
        )

        fraction = cut_mask.float().mean((1, 2)).unsqueeze(1)
        x = torch.where(cut_mask.unsqueeze(1), partner, x)

        a = r[5].clamp_min(1e-6).pow(3.0)
        b = r[6].clamp_min(1e-6).pow(3.0)
        mix_fraction = torch.minimum(a, b) / (a + b).clamp_min(1e-12)
        mix_fraction = mix_fraction * use_mix
        x = torch.lerp(x, partner, mix_fraction.unsqueeze(1))

        fraction = fraction + mix_fraction.reshape(n, 1)
        targets = torch.lerp(targets, other_targets, fraction)

        ox = (32.0 * r[7]).floor()
        oy = (32.0 * r[8]).floor()
        out_side = (
            strength * (self.cutout_size - 4.0 + 8.0 * r[9])
        ).round()

        out_mask = (
            ((self.ix - ox).abs() < out_side * 0.5)
            & ((self.iy - oy).abs() < out_side * 0.5)
            & use_out
        )
        x = x.masked_fill_(out_mask.unsqueeze(1), 0.0)
        return x, targets

    def __call__(self, images, targets, controls):
        strength = controls[0]
        mix_scale = controls[1]
        x = self.spatial(images, strength)
        x = self.color(x, strength)
        x = (x - self.mean) * self.inv_std
        x, targets = self.mix(x, targets, strength, mix_scale)
        return x.contiguous(memory_format=torch.channels_last), targets


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self._host_input = None
        self._host_output = None

    def _make_model(self, variant):
        configurations = (
            ((96, 192, 384), (4, 4, 4), 0.085, True, False),
            ((112, 224, 448), (4, 4, 4), 0.075, False, True),
            ((80, 160, 320), (5, 5, 5), 0.10, True, True),
            ((96, 192, 384), (4, 5, 4), 0.09, False, False),
        )
        widths, depths, drop, se, avg_down = configurations[variant % 4]
        return _WideNet(
            len(self.classes), widths, depths, drop, se, avg_down
        )

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def _controls(self, progress):
        fade = min(1.0, max(0.0, (progress - 0.79) / 0.21))
        strength = 1.0 - 0.72 * fade
        mix_scale = min(1.0, max(0.0, (0.935 - progress) / 0.155))
        return strength, mix_scale

    def _learning_rate(self, base_lr, progress, epoch_position, epochs):
        warmup = min(6.0, max(1.0, epochs * 0.035))
        if epoch_position < warmup:
            return base_lr * (0.05 + 0.95 * epoch_position / warmup)

        warm_fraction = warmup / max(epochs, 1)
        t = (progress - warm_fraction) / max(1e-6, 1.0 - warm_fraction)
        t = min(1.0, max(0.0, t))
        return base_lr * (
            0.0015 + 0.9985 * 0.5 * (1.0 + math.cos(math.pi * t))
        )

    def _plan_epochs(self, variant, available):
        if variant == 0:
            if available >= 1030:
                return min(400, int(available * 0.355))
            if available >= 770:
                return min(365, int(available * 0.40))
            if available >= 525:
                return min(370, int(available * 0.535))
            if available >= 430:
                return min(310, int(available * 0.60))
            return min(410, available)

        if variant == 1:
            if available >= 715:
                return min(375, int(available * 0.47))
            if available >= 470:
                return min(345, int(available * 0.55))
            return min(390, available)

        if variant == 2 and available >= 510:
            return min(345, int(available * 0.55))

        return min(380, available)

    def _train_network(self, images, labels, seed, variant, deadline, estimate):
        torch.manual_seed(seed)
        n = images.shape[0]
        batch = min(self.batch, n)
        steps = max(1, n // batch)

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

        params = list(net.parameters())
        ema_params = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        ema_buffers = [b for b in ema.buffers() if b.is_floating_point()]

        decay_params = [p for p in params if p.ndim >= 2]
        other_params = [p for p in params if p.ndim < 2]
        base_lr = (0.19, 0.18, 0.19, 0.18)[variant % 4] * batch / 256.0
        weight_decay = (0.0005, 0.0005, 0.00045, 0.0005)[variant % 4]
        smoothing = (0.035, 0.025, 0.04, 0.03)[variant % 4]

        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": weight_decay},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=base_lr * 0.05,
            momentum=0.9,
            nesterov=True,
            fused=self.cuda,
        )

        aug = _Augment(self.device, self.mean, self.std, variant)
        static_idx = torch.arange(batch, device=self.device)
        controls = torch.ones(2, device=self.device, dtype=torch.float32)
        train_graph = None

        def forward_backward():
            x, y = aug(images[static_idx], labels[static_idx], controls)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.cuda,
                cache_enabled=False,
            ):
                logits = net(x)
                loss = F.cross_entropy(
                    logits, y, label_smoothing=smoothing
                )
            loss.backward()

        if self.cuda:
            warm_stream = torch.cuda.Stream(device=self.device)
            warm_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(warm_stream):
                for _ in range(4):
                    static_idx.copy_(
                        torch.randperm(n, device=self.device)[:batch]
                    )
                    optimizer.zero_grad(set_to_none=True)
                    forward_backward()
                    optimizer.step()

            torch.cuda.current_stream(self.device).wait_stream(warm_stream)
            self._sync()
            optimizer.zero_grad(set_to_none=True)
            train_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(train_graph, stream=warm_stream):
                forward_backward()
            self._sync()

        target_epochs = 360 if variant == 0 else 335
        if not self.cuda:
            target_epochs = 200
        if estimate is not None:
            available = max(
                1, int((deadline - time.monotonic()) / (estimate * 1.05))
            )
            target_epochs = self._plan_epochs(variant, available)

        epoch = 0
        update = 0
        progress = 0.0
        durations = []
        epoch_estimate = estimate
        planned = False
        next_monitor = 32
        self._sync()

        while epoch < target_epochs:
            epoch_start = time.monotonic()
            remaining = deadline - epoch_start
            if remaining < max(2.0, 1.10 * (epoch_estimate or 0.0)):
                break

            if len(durations) >= 3:
                recent = durations[-8:]
                epoch_estimate = float(np.median(recent))
                safe_epochs = max(
                    1, int(remaining / max(0.001, epoch_estimate * 1.035))
                )
                available = epoch + safe_epochs

                if not planned:
                    target_epochs = max(
                        epoch + 1, self._plan_epochs(variant, available)
                    )
                    planned = True
                elif available < target_epochs - 1:
                    target_epochs = max(epoch + 1, available)

            progress_step = (1.0 - progress) / max(1, target_epochs - epoch)
            order = torch.randperm(n, device=self.device)[:steps * batch]
            order = order.view(steps, batch)

            strength, mix_scale = self._controls(
                progress + 0.5 * progress_step
            )
            controls[0].fill_(strength)
            controls[1].fill_(mix_scale)

            for step in range(steps):
                p = progress + progress_step * step / steps
                lr = self._learning_rate(
                    base_lr, p, epoch + step / steps, target_epochs
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                static_idx.copy_(order[step])
                if train_graph is not None:
                    train_graph.replay()
                else:
                    optimizer.zero_grad(set_to_none=True)
                    forward_backward()

                optimizer.step()
                update += 1

                if update % 4 == 0:
                    with torch.no_grad():
                        decay = min(
                            0.986, (1.0 + update) / (30.0 + update)
                        )
                        torch._foreach_lerp_(
                            ema_params, params, 1.0 - decay
                        )
                        torch._foreach_lerp_(
                            ema_buffers, buffers, 1.0 - decay
                        )

                if update >= next_monitor:
                    next_monitor = update + 32
                    if time.monotonic() >= deadline - 2.0:
                        self._sync()
                        model = ema if update >= 4 else net.eval()
                        return model, epoch, epoch_estimate

            self._sync()
            elapsed = time.monotonic() - epoch_start
            if epoch > 0:
                durations.append(elapsed)
                epoch_estimate = float(np.median(durations[-8:]))

            epoch += 1
            progress = min(1.0, progress + progress_step)

        self._sync()
        if update < 4:
            return net.eval(), epoch, epoch_estimate
        return ema.eval(), epoch, epoch_estimate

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
            x = images[idx]
            flip = torch.rand(
                (len(idx), 1, 1, 1), device=self.device
            ) < 0.5
            x = torch.where(flip, x.flip(3), x)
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
        deadline = start + 4100.0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        self.batch = 256 if self.cuda else 64

        self.models = []
        self.weights = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self._host_input = None
        self._host_output = None

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))

        if self.cuda:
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
            np.ascontiguousarray(X_train), device=self.device
        )
        images = raw.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        images = images.contiguous(memory_format=torch.channels_last)
        del raw

        self.mean = images.mean((0, 2, 3), keepdim=True)
        self.std = images.std((0, 2, 3), keepdim=True).clamp_min_(1e-4)

        labels = F.one_hot(
            torch.as_tensor(
                inverse.reshape(-1), device=self.device, dtype=torch.long
            ),
            num_classes=len(self.classes),
        ).float()

        estimate = None
        cost_ratios = (1.0, 1.08, 0.96, 0.98)
        previous_ratio = 1.0

        for variant in range(4 if self.cuda else 1):
            remaining = deadline - time.monotonic()
            if variant > 0:
                if estimate is None:
                    break
                estimate *= cost_ratios[variant] / previous_ratio
                if remaining < 155.0 * estimate + 12.0:
                    break

            model, epochs, estimate = self._train_network(
                images,
                labels,
                int(seed) + 104729 * variant,
                variant,
                deadline,
                estimate,
            )
            previous_ratio = cost_ratios[variant]

            if variant > 0 and epochs < 95:
                del model
                break

            self._sync()
            if time.monotonic() < start + 4140.0:
                self._refresh_bn(model, images)
                self._sync()

            model.requires_grad_(False)
            model.eval()
            if self.cuda:
                model.half()

            self.models.append(model)
            weight = min(1.0, max(0.35, epochs / 245.0))
            self.weights.append(weight)
            self._sync()

            if time.monotonic() >= deadline:
                break

        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]
        self.infer_dtype = torch.float16 if self.cuda else torch.float32
        self.infer_mean = self.mean.float()
        self.infer_inv_std = self.std.float().reciprocal()

        self._view_weights = torch.tensor(
            [0.52, 0.085, 0.085, 0.085, 0.085,
             0.025, 0.025, 0.025, 0.025, 0.04],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 10, 1, 1)

        del images, labels

        if self.cuda:
            self._prepare_graph()

        return self

    def _inference(self, raw):
        n = raw.shape[0]
        x = raw.permute(0, 3, 1, 2).float()
        x = (x * (1.0 / 255.0) - self.infer_mean) * self.infer_inv_std
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")

        zoom = F.interpolate(
            x[:, :, 1:31, 1:31],
            size=(32, 32),
            mode="bilinear",
            align_corners=False,
        )

        views = torch.cat(
            (
                x,
                padded[:, :, 0:32, 1:33],
                padded[:, :, 2:34, 1:33],
                padded[:, :, 1:33, 0:32],
                padded[:, :, 1:33, 2:34],
                padded[:, :, 0:32, 0:32],
                padded[:, :, 0:32, 2:34],
                padded[:, :, 2:34, 0:32],
                padded[:, :, 2:34, 2:34],
                zoom,
            ),
            dim=0,
        )
        views = torch.cat((views, views.flip(3)), dim=0)
        views = views.to(dtype=self.infer_dtype).contiguous(
            memory_format=torch.channels_last
        )

        combined = None
        for model, weight in zip(self.models, self.weights):
            logits = model(views).float().reshape(2, 10, n, -1)
            logits = logits - logits.mean(dim=-1, keepdim=True)
            averaged = (
                logits * self._view_weights
            ).sum(dim=1).mean(dim=0)

            probabilities = (
                F.softmax(logits / 1.25, dim=-1) * self._view_weights
            ).sum(dim=1).mean(dim=0)

            score = 0.78 * averaged + 0.22 * 1.25 * (
                probabilities.clamp_min(1e-8).log()
            )
            score = score * weight
            combined = score if combined is None else combined + score

        return combined.argmax(dim=1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self._graph_input = torch.zeros(
            (1, 32, 32, 3),
            dtype=torch.uint8,
            device=self.device,
        )
        self._host_input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self._host_output = torch.empty(
            (1,), dtype=torch.long, pin_memory=True
        )
        self._host_array = self._host_input.numpy()
        self._result_array = self._host_output.numpy()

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
            if n == 1:
                np.copyto(self._host_array, X, casting="unsafe")
                self._graph_input.copy_(self._host_input, non_blocking=True)
                self._graph.replay()
                self._host_output.copy_(
                    self._graph_output, non_blocking=True
                )
                torch.cuda.current_stream(self.device).synchronize()
                return self.classes[self._result_array]

            raw = torch.as_tensor(
                np.ascontiguousarray(X),
                device=self.device,
                dtype=torch.uint8,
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
