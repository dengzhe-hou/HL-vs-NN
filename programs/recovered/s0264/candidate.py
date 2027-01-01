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
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        s = F.silu(self.reduce(s), inplace=True)
        return x * (2.0 * self.expand(s).sigmoid())


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop, se):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if stride != 1 or cin != cout else None
        )
        self.se = _SE(cout) if se else nn.Identity()
        self.drop = drop

    def forward(self, x):
        z = F.silu(self.bn1(x), inplace=True)
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z), inplace=True))
        z = self.se(z)
        if self.training and self.drop:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ).lt(keep).to(z.dtype)
            z = z * (mask / keep)
        return residual + z


class _WideResNet(nn.Module):
    def __init__(self, classes, widths, depths, drop, se):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        cin = 32
        total = sum(depths)
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                probability = drop * len(layers) / max(1, total - 1)
                layers.append(
                    _Block(
                        cin, cout, stride, probability,
                        se and stage >= 1 and j > 0
                    )
                )
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

        for m in self.modules():
            if isinstance(m, _SE):
                nn.init.zeros_(m.expand.weight)
                nn.init.zeros_(m.expand.bias)

    def forward(self, x):
        x = self.layers(self.stem(x))
        x = F.silu(self.bn(x), inplace=True)
        return self.head(x.mean((2, 3)))


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self.weights = []
        self._graph = None

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _initialize_augmentation(self):
        d = self.device
        axis = torch.arange(32, device=d, dtype=torch.float32)
        self._xx = axis.view(1, 1, 32) - 15.5
        self._yy = axis.view(1, 32, 1) - 15.5
        self._row = axis.view(1, 32, 1)
        self._col = axis.view(1, 1, 32)
        self._gray = torch.tensor(
            [0.299, 0.587, 0.114], device=d
        ).view(1, 3, 1, 1)

    def _geometry(self, x, strength, variant):
        n = x.shape[0]
        r = torch.rand((12, n, 1, 1), device=x.device)
        dx = (r[0] * 9).floor() - 4
        dy = (r[1] * 9).floor() - 4
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = r[3]
        angle = (
            (r[4] * 2.0 - 1.0)
            * (0.47 if variant == 1 else 0.42)
            * strength * (op < 0.16)
        )
        shear_x = (
            (r[5] * 2.0 - 1.0) * 0.29 * strength
            * ((op >= 0.16) & (op < 0.25))
        )
        shear_y = (
            (r[6] * 2.0 - 1.0) * 0.29 * strength
            * ((op >= 0.25) & (op < 0.34))
        )
        scale = 1.0 + (
            (r[7] * 2.0 - 1.0) * 0.16 * strength
            * ((op >= 0.34) & (op < 0.46))
        )
        extra = (op >= 0.46) & (op < 0.53)
        dx = dx + ((r[8] * 2.0 - 1.0) * 5 * strength).round() * extra
        dy = dy + ((r[9] * 2.0 - 1.0) * 5 * strength).round() * extra
        aspect = 1.0 + (
            (r[10] * 2.0 - 1.0) * 0.105 * strength
            * ((op >= 0.53) & (op < 0.59))
        )
        c = angle.cos() * scale
        s = angle.sin() * scale
        gx = (c * aspect * self._xx + (shear_x - s) * self._yy) * flip + dx
        gy = (s + shear_y) * self._xx + (c / aspect) * self._yy + dy
        grid = torch.stack((gx, gy), dim=-1).mul_(1.0 / 15.5)
        return F.grid_sample(
            x, grid, mode="bilinear",
            padding_mode="reflection", align_corners=True
        )

    def _equalize(self, x):
        n = x.shape[0]
        q = x.mul(255.0).round_().clamp_(0, 255).long().reshape(n * 3, -1)
        hist = torch.zeros(
            (n * 3, 256), device=x.device, dtype=torch.float32
        )
        hist.scatter_add_(1, q, torch.ones_like(q, dtype=torch.float32))
        cdf = hist.cumsum(1)
        first = torch.where(
            hist > 0, cdf, torch.full_like(cdf, 1025.0)
        ).amin(1, keepdim=True)
        span = 1024.0 - first
        lut = ((cdf - first) / span.clamp_min(1.0)).clamp_(0.0, 1.0)
        out = lut.gather(1, q).reshape_as(x)
        return torch.where(span.reshape(n, 3, 1, 1) > 0, out, x)

    def _photometric(self, x, strength, variant, equalize):
        n = x.shape[0]
        r = torch.rand((12, n, 1, 1, 1), device=x.device)
        op = r[0]
        magnitude = (0.25 + 0.75 * r[1]) * strength
        delta = magnitude * torch.where(r[2] < 0.5, -1.0, 1.0)
        gray = (x * self._gray).sum(1, keepdim=True)
        avg = gray.mean((2, 3), keepdim=True)

        if equalize:
            eq = self._equalize(x)
            x = torch.where(
                op < 0.18,
                torch.lerp(x, eq, 0.45 + 0.5 * magnitude),
                x
            )
        else:
            x = torch.where(
                op < 0.18, x * (1.0 + 0.68 * delta), x
            )

        x = torch.where(
            (op >= 0.18) & (op < 0.34),
            avg + (x - avg) * (1.0 + 0.78 * delta), x
        )
        x = torch.where(
            (op >= 0.34) & (op < 0.50),
            gray + (x - gray) * (1.0 + 0.90 * delta), x
        )

        lo = x.amin((2, 3), keepdim=True)
        hi = x.amax((2, 3), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.04)
        x = torch.where(
            (op >= 0.50) & (op < 0.61),
            torch.lerp(x, auto, magnitude), x
        )

        threshold = 1.0 - 0.65 * magnitude
        solar = torch.where(x >= threshold, 1.0 - x, x)
        x = torch.where(
            (op >= 0.61) & (op < 0.675), solar, x
        )

        levels = torch.where(
            r[3] < 0.25, 7.0,
            torch.where(r[3] < 0.65, 15.0, 31.0)
        )
        poster = (x * levels).round() / levels
        x = torch.where(
            (op >= 0.675) & (op < 0.735), poster, x
        )
        blur = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        x = torch.where(
            (op >= 0.735) & (op < 0.835),
            x + (x - blur) * (1.5 * delta), x
        )
        x = torch.where(
            (op >= 0.835) & (op < 0.869), gray, x
        )
        x = torch.where(
            (op >= 0.869) & (op < 0.882), 1.0 - x, x
        )

        brightness = (r[4] - 0.5) * (0.19 * strength)
        contrast = 1.0 + (r[5] - 0.5) * (0.32 * strength)
        x = torch.where(
            r[6] < 0.55,
            (x - 0.5) * contrast + 0.5 + brightness, x
        )
        color = (r[7] - 0.5) * (0.5 * strength)
        x = torch.where(
            r[8] < 0.25, x + (x - gray) * color, x
        )

        if variant == 1:
            shift = (torch.rand(
                (n, 3, 1, 1), device=x.device
            ) - 0.5) * (0.095 * strength)
            x = torch.where(r[9] < 0.22, x + shift, x)

        return x.clamp_(0.0, 1.0)

    def _cutout(self, x, size, probability):
        n = x.shape[0]
        centers = torch.randint(
            0, 32, (2, n, 1, 1), device=x.device
        )
        enabled = torch.rand(
            (n, 1, 1), device=x.device
        ) < probability
        mask = (
            (self._row >= centers[0] - size // 2)
            & (self._row < centers[0] + (size + 1) // 2)
            & (self._col >= centers[1] - size // 2)
            & (self._col < centers[1] + (size + 1) // 2)
            & enabled
        )
        return x.masked_fill_(mask.unsqueeze(1), 0.0)

    def _augment(self, images, labels, progress, rng, variant):
        strength = min(1.0, 0.60 + progress * 5.0)
        if progress > 0.88:
            strength *= 1.0 - 0.42 * (progress - 0.88) / 0.12

        x = self._geometry(images, strength, variant)
        x = self._photometric(
            x, strength, variant,
            rng.random() < (0.38 if variant == 1 else 0.28)
        )
        x = (x - self.mean) * self.invstd

        mixing = min(1.0, max(0.0, (0.925 - progress) / 0.155))
        mixing *= min(1.0, 0.5 + progress * 6.0)
        cutmix_p = (0.36, 0.29, 0.40)[variant] * mixing
        mixup_p = (0.075, 0.13, 0.05)[variant] * mixing
        choice = rng.random()
        y = labels

        if choice < cutmix_p:
            perm = torch.randperm(len(x), device=x.device)
            lam = float(rng.beta(1.0, 1.0))
            side = max(1, int(round(32 * math.sqrt(1.0 - lam))))
            cx = int(rng.integers(32))
            cy = int(rng.integers(32))
            x1 = max(0, cx - side // 2)
            x2 = min(32, cx + (side + 1) // 2)
            y1 = max(0, cy - side // 2)
            y2 = min(32, cy + (side + 1) // 2)
            x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
            fraction = (x2 - x1) * (y2 - y1) / 1024.0
            y = torch.lerp(labels, labels[perm], fraction)

        elif choice < cutmix_p + mixup_p:
            perm = torch.randperm(len(x), device=x.device)
            lam = float(rng.beta(0.25, 0.25))
            x = torch.lerp(x, x[perm], lam)
            y = torch.lerp(labels, labels[perm], lam)

        else:
            size = (16, 14, 16)[variant]
            probability = 0.93
            if progress > 0.92:
                probability *= 1.0 - 0.68 * (progress - 0.92) / 0.08
            x = self._cutout(x, size, probability)

        return x.contiguous(memory_format=torch.channels_last), y

    @staticmethod
    def _ema_tensors(net):
        return [
            value.detach() for value in net.state_dict().values()
            if value.is_floating_point()
        ]

    @torch.no_grad()
    def _calibrate(self, model, images, batch_size, deadline):
        if time.monotonic() >= deadline - 5.0:
            return

        norms = [
            m for m in model.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        old = [
            (m.running_mean.clone(), m.running_var.clone(), m.momentum)
            for m in norms
        ]
        model.eval()
        for m in norms:
            m.train()
            m.reset_running_stats()
            m.momentum = None

        cuda = self.device.type == "cuda"
        count = min(36, len(images) // batch_size)
        order = torch.randperm(len(images), device=self.device)
        completed = 0

        for j in range(count):
            if j % 8 == 0:
                self._sync()
                if time.monotonic() >= deadline - 3.0:
                    break

            idx = order[j * batch_size:(j + 1) * batch_size]
            x = images[idx]
            if j % 2:
                x = x.flip(3)
            if j % 3 == 2:
                x = F.pad(x, (2, 2, 2, 2), mode="reflect")
                a = (j * 3) % 5
                b = (j * 7) % 5
                x = x[:, :, a:a + 32, b:b + 32]
            x = ((x - self.mean) * self.invstd).contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16, enabled=cuda
            ):
                model(x)
            completed += 1

        blend = 0.70 if completed >= 12 else 0.0
        for m, (mean, var, momentum) in zip(norms, old):
            m.running_mean.lerp_(mean, 1.0 - blend)
            m.running_var.lerp_(var, 1.0 - blend)
            m.momentum = momentum
        model.eval()
        self._sync()

    def _train_model(
        self, images, targets, seed, widths, depths, variant,
        desired_epochs, deadline, estimate=None, first=False
    ):
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        cuda = self.device.type == "cuda"
        n = len(images)
        batch_size = min(256 if cuda else 128, n)
        steps = (n + batch_size - 1) // batch_size

        drop = (0.075, 0.055, 0.085)[variant]
        use_se = variant == 1
        net = _WideResNet(
            len(self.classes), widths, depths, drop, use_se
        ).to(self.device, memory_format=torch.channels_last)
        ema = _WideResNet(
            len(self.classes), widths, depths, 0.0, use_se
        ).to(self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        source = self._ema_tensors(net)
        shadow = self._ema_tensors(ema)
        decay = []
        no_decay = []
        for p in net.parameters():
            (decay if p.ndim > 1 else no_decay).append(p)

        max_lr = (0.16 if variant != 1 else 0.15) * batch_size / 256.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=max_lr, momentum=0.9, nesterov=True,
            fused=True if cuda else None
        )

        static_x = torch.empty(
            (batch_size, 3, 32, 32), device=self.device,
            dtype=torch.float32, memory_format=torch.channels_last
        )
        static_y = torch.empty(
            (batch_size, len(self.classes)),
            device=self.device, dtype=torch.float32
        )

        def forward_backward():
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16, enabled=cuda,
                cache_enabled=False
            ):
                logits = net(static_x)
                loss = F.cross_entropy(logits.float(), static_y)
            loss.backward()

        graph = None
        train_stream = torch.cuda.current_stream(self.device) if cuda else None
        epoch = 0
        update = 0
        ema_updates = 0
        epoch_times = []
        model_deadline = deadline
        planned_epochs = desired_epochs
        if estimate is not None and estimate > 0:
            planned_epochs = min(
                desired_epochs,
                max(1, int((deadline - time.monotonic() - 6.0) /
                           (estimate * 1.035)))
            )
        progress_floor = 0.0
        allocation_fixed = not first
        self._sync()

        while epoch < planned_epochs:
            epoch_start = time.monotonic()
            if epoch_start >= model_deadline - 5.0:
                break

            if epoch_times:
                recent = float(np.median(epoch_times[-8:]))
                if len(epoch_times) >= 3:
                    recent = float(np.median(epoch_times[max(1, epoch - 8):]))
                remaining = model_deadline - epoch_start - 5.0
                if remaining < recent * 1.025:
                    break

                if epoch >= 3 and not allocation_fixed:
                    total_remaining = deadline - epoch_start - 12.0
                    capacity = total_remaining / max(recent, 1e-6)
                    if capacity >= 410:
                        allotted = min(275, int(capacity * 0.54))
                    elif capacity >= 310:
                        allotted = int(capacity * 0.575)
                    elif capacity >= 245:
                        allotted = int(capacity * 0.62)
                    else:
                        allotted = desired_epochs
                    if allotted < desired_epochs:
                        model_deadline = min(
                            deadline, epoch_start + allotted * recent * 1.035 + 6.0
                        )
                    allocation_fixed = True
                    remaining = model_deadline - epoch_start - 5.0

                if epoch >= 2:
                    available = max(1, int(remaining / (recent * 1.025)))
                    planned_epochs = min(desired_epochs, epoch + available)

            order = torch.randperm(n, device=self.device)
            extra = steps * batch_size - n
            if extra:
                order = torch.cat((order, order[:extra]))
            order = order.view(steps, batch_size)

            p0 = max(progress_floor, epoch / max(1, planned_epochs))
            p1 = min(
                1.0, max(p0, (epoch + 1) / max(1, planned_epochs))
            )
            interrupted = False
            warmup = min(5.0, max(1.0, planned_epochs * 0.055))

            for step, idx in enumerate(order.unbind(0)):
                if step and step % 32 == 0:
                    if time.monotonic() >= model_deadline - 5.0:
                        self._sync()
                        interrupted = True
                        break

                progress = p0 + (p1 - p0) * step / steps
                position = epoch + step / steps

                if position < warmup:
                    lr = max_lr * (0.08 + 0.92 * position / warmup)
                else:
                    warm_fraction = warmup / max(1, planned_epochs)
                    phase = (progress - warm_fraction) / max(
                        1e-8, 1.0 - warm_fraction
                    )
                    phase = min(1.0, max(0.0, phase))
                    lr = max_lr * (
                        0.001 + 0.999 * 0.5 *
                        (1.0 + math.cos(math.pi * phase))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x, y = self._augment(
                    images[idx], targets[idx], progress, rng, variant
                )
                static_x.copy_(x)
                static_y.copy_(y)

                if cuda and update >= 6:
                    if graph is None:
                        optimizer.zero_grad(set_to_none=True)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=train_stream):
                            forward_backward()
                    graph.replay()
                else:
                    optimizer.zero_grad(set_to_none=True)
                    forward_backward()

                optimizer.step()
                update += 1

                if update % 4 == 0:
                    ema_updates += 1
                    ema_decay = min(
                        0.984, (1.0 + ema_updates) / (10.0 + ema_updates)
                    )
                    if progress > 0.94:
                        ema_decay = min(ema_decay, 0.975)
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            shadow, source, 1.0 - ema_decay
                        )

            self._sync()
            duration = time.monotonic() - epoch_start
            if interrupted:
                break
            epoch_times.append(duration)
            progress_floor = p1
            epoch += 1

        if ema_updates == 0:
            ema.load_state_dict(net.state_dict())

        optimizer.zero_grad(set_to_none=True)
        del graph, optimizer, source, shadow, static_x, static_y
        del decay, no_decay, forward_backward, net
        ema.eval()
        self._sync()

        if epoch >= 25:
            self._calibrate(
                ema, images, batch_size,
                min(deadline, model_deadline + 10.0)
            )

        if cuda:
            ema.to(dtype=torch.float16)
        self._sync()

        if len(epoch_times) > 1:
            typical = float(np.median(epoch_times[max(1, epoch - 8):]))
        elif epoch_times:
            typical = epoch_times[0]
        else:
            typical = 0.0
        return ema, epoch, typical, progress_floor

    def _fit_models(self, images, labels, seed, deadline):
        cuda = self.device.type == "cuda"
        num_classes = len(self.classes)
        hard = F.one_hot(labels, num_classes).float()

        if cuda:
            widths = (112, 224, 448)
            depths = (4, 4, 4)
            desired = 300
        else:
            widths = (32, 64, 128)
            depths = (2, 2, 2)
            desired = 100

        targets = hard * 0.97 + 0.03 / num_classes
        model, epochs, epoch_time, progress = self._train_model(
            images, targets, seed, widths, depths, 0,
            desired, deadline, first=cuda
        )
        self.models.append(model)
        self.weights.append(1.0)

        if not cuda or epoch_time <= 0 or epochs < 75:
            return

        reference_time = epoch_time
        for variant in (1, 2, 0):
            remaining = deadline - time.monotonic() - 10.0
            if remaining < reference_time * 55:
                break

            capacity = remaining / reference_time
            if capacity >= 185:
                widths = (112, 224, 448)
                depths = (4, 4, 4)
                ratio = 1.05 if variant == 1 else 1.0
            elif capacity >= 115:
                widths = (96, 192, 384)
                depths = (4, 4, 4)
                ratio = 0.83 if variant == 1 else 0.79
            else:
                widths = (80, 160, 320)
                depths = (3, 4, 4)
                ratio = 0.64 if variant == 1 else 0.61

            estimate = reference_time * ratio
            possible = int(remaining / (estimate * 1.035))
            if possible < 90:
                break
            desired = min(270, possible)
            smoothing = (0.025, 0.02, 0.035)[variant]
            targets = hard * (1.0 - smoothing) + smoothing / num_classes
            next_model, trained, actual_time, progress = self._train_model(
                images, targets, seed + 1009 * len(self.models),
                widths, depths, variant, desired, deadline,
                estimate=estimate
            )
            if trained < 70 or progress < 0.83:
                del next_model
                break

            weight = min(1.0, 0.60 + trained / 550.0)
            if widths[0] == 96:
                weight *= 0.95
            elif widths[0] == 80:
                weight *= 0.86
            self.models.append(next_model)
            self.weights.append(weight)

            if actual_time > 0:
                reference_time = (
                    0.55 * reference_time + 0.45 * actual_time / ratio
                )

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        deadline = started + 4110.0
        seed = int(seed)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.benchmark_limit = 12
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.models = []
        self.weights = []
        self._graph = None
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        images = images.contiguous(memory_format=torch.channels_last)
        self.mean = images.mean((0, 2, 3), keepdim=True)
        self.invstd = images.std(
            (0, 2, 3), keepdim=True, correction=0
        ).clamp_min_(1e-4).reciprocal_()
        self._initialize_augmentation()
        labels = torch.as_tensor(
            labels.reshape(-1), device=self.device, dtype=torch.long
        )

        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                self._fit_models(images, labels, seed, deadline)
            stream.synchronize()
            torch.cuda.current_stream(self.device).wait_stream(stream)
        else:
            self._fit_models(images, labels, seed, deadline)

        del images, labels
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]
        self._prepare_inference()
        return self

    def _forward_one(self, image):
        x = image.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) * self.invstd
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = torch.cat(
            (
                x,
                padded[:, :, 0:32, 2:34],
                padded[:, :, 4:36, 2:34],
                padded[:, :, 2:34, 0:32],
                padded[:, :, 2:34, 4:36],
                padded[:, :, 1:33, 1:33],
                padded[:, :, 1:33, 3:35],
                padded[:, :, 3:35, 1:33],
                padded[:, :, 3:35, 3:35],
            ),
            dim=0
        )
        views = torch.cat((views, views.flip(3)), dim=0)
        views = views.to(
            dtype=self._infer_dtype, memory_format=torch.channels_last
        )
        result = None
        for model, weight in zip(self.models, self.weights):
            logits = model(views).float()
            logits = (logits[:9] + logits[9:]) * 0.5
            averaged = (
                logits[0] * 0.46
                + logits[1:5].sum(0) * 0.090
                + logits[5:9].sum(0) * 0.045
            )
            centered = averaged - averaged.mean()
            score = centered * weight
            result = score if result is None else result + score
        return result.argmax(dim=0)

    @torch.no_grad()
    def _prepare_inference(self):
        cuda = self.device.type == "cuda"
        self._infer_dtype = torch.float16 if cuda else torch.float32
        self._input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self._graph = None
        for model in self.models:
            model.eval()

        if cuda:
            torch.backends.cudnn.benchmark = False
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(5):
                    self._output = self._forward_one(self._input)
            stream.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self._output = self._forward_one(self._input)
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

        if n == 1:
            image = torch.from_numpy(np.ascontiguousarray(X))
            self._input.copy_(image)
            if self._graph is not None:
                self._graph.replay()
                index = self._output.item()
            else:
                index = self._forward_one(self._input).item()
            return self.classes[np.array([index], dtype=np.int64)]

        indices = np.empty(n, dtype=np.int64)
        for start in range(0, n, 256):
            end = min(n, start + 256)
            images = torch.as_tensor(
                np.ascontiguousarray(X[start:end]), device=self.device
            )
            out = torch.empty(
                end - start, dtype=torch.long, device=self.device
            )
            for j in range(end - start):
                if self._graph is not None:
                    self._input.copy_(images[j:j + 1])
                    self._graph.replay()
                    out[j].copy_(self._output)
                else:
                    out[j] = self._forward_one(images[j:j + 1])
            indices[start:end] = out.cpu().numpy()
        return self.classes[indices]
