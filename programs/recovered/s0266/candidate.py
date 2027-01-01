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
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        s = self.expand(F.silu(self.reduce(s), inplace=True))
        return x * (2.0 * torch.sigmoid(s))


class _ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, se):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SqueezeExcite(cout) if se else nn.Identity()
        self.skip = None
        if cin != cout or stride != 1:
            self.skip = nn.Conv2d(cin, cout, 1, stride, bias=False)
        self.drop = drop if self.skip is None else 0.0

    def forward(self, x):
        z = F.silu(self.bn1(x), inplace=True)
        shortcut = x if self.skip is None else self.skip(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z), inplace=True))
        z = self.se(z)
        if self.training and self.drop:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ).lt(keep).to(z.dtype)
            z = z * (mask * (1.0 / keep))
        return shortcut + z


class _Network(nn.Module):
    def __init__(self, classes, widths, depths, drop, use_se):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        cin = 32
        total = sum(depths)
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                p = drop * len(layers) / max(1, total - 1)
                se = use_se and stage >= 1 and j > 0
                layers.append(_ResidualBlock(cin, cout, stride, p, se))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, _SqueezeExcite):
                nn.init.normal_(module.expand.weight, std=0.01)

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

    def _init_augmentation(self):
        axis = torch.arange(32, device=self.device, dtype=torch.float32)
        self._xx = axis.view(1, 1, 32) - 15.5
        self._yy = axis.view(1, 32, 1) - 15.5
        self._row = axis.view(1, 32, 1)
        self._col = axis.view(1, 1, 32)
        self._gray = torch.tensor(
            [0.299, 0.587, 0.114], device=self.device
        ).view(1, 3, 1, 1)

    def _geometry(self, x, strength, variant):
        n = x.shape[0]
        r = torch.rand((12, n, 1, 1), device=x.device)
        dx = torch.floor(r[0] * 9.0) - 4.0
        dy = torch.floor(r[1] * 9.0) - 4.0
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = r[3]

        angle = (r[4] * 2.0 - 1.0) * (
            0.43 if variant != 1 else 0.36
        ) * strength * (op < 0.17)
        shear_x = (
            (r[5] * 2.0 - 1.0) * 0.28 * strength
            * ((op >= 0.17) & (op < 0.26))
        )
        shear_y = (
            (r[6] * 2.0 - 1.0) * 0.28 * strength
            * ((op >= 0.26) & (op < 0.35))
        )
        scale = 1.0 + (
            (r[7] * 2.0 - 1.0) * 0.16 * strength
            * ((op >= 0.35) & (op < 0.47))
        )
        extra = (op >= 0.47) & (op < 0.54)
        dx = dx + torch.round((r[8] * 2.0 - 1.0) * 5.0 * strength) * extra
        dy = dy + torch.round((r[9] * 2.0 - 1.0) * 5.0 * strength) * extra

        stretch = (
            (r[10] * 2.0 - 1.0) * 0.12 * strength
            * ((op >= 0.54) & (op < 0.60))
        )
        c = angle.cos() * scale
        s = angle.sin() * scale
        gx = (
            (c + stretch) * self._xx + (shear_x - s) * self._yy
        ) * flip + dx
        gy = (s + shear_y) * self._xx + (c - stretch) * self._yy + dy
        grid = torch.stack((gx, gy), dim=-1).mul_(1.0 / 15.5)
        return F.grid_sample(
            x, grid, mode="bilinear", padding_mode="reflection",
            align_corners=True
        )

    def _photometric(self, x, strength, variant):
        n = x.shape[0]
        r = torch.rand((12, n, 1, 1, 1), device=x.device)
        op = r[0]
        magnitude = (0.32 + 0.68 * r[1]) * strength
        delta = magnitude * torch.where(r[2] < 0.5, -1.0, 1.0)
        gray = (x * self._gray).sum(1, keepdim=True)
        avg = gray.mean((2, 3), keepdim=True)

        out = torch.where(op < 0.15, x * (1.0 + 0.65 * delta), x)
        out = torch.where(
            (op >= 0.15) & (op < 0.30),
            avg + (x - avg) * (1.0 + 0.75 * delta),
            out
        )
        out = torch.where(
            (op >= 0.30) & (op < 0.46),
            gray + (x - gray) * (1.0 + 0.90 * delta),
            out
        )

        lo = x.amin((2, 3), keepdim=True)
        hi = x.amax((2, 3), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.04)
        out = torch.where(
            (op >= 0.46) & (op < 0.57),
            torch.lerp(x, auto, magnitude),
            out
        )

        threshold = 1.0 - 0.65 * magnitude
        solar = torch.where(x >= threshold, 1.0 - x, x)
        out = torch.where(
            (op >= 0.57) & (op < 0.635), solar, out
        )
        levels = torch.where(r[3] < 0.5, 15.0, 31.0)
        poster = torch.round(x * levels) / levels
        out = torch.where(
            (op >= 0.635) & (op < 0.70), poster, out
        )

        blur = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        out = torch.where(
            (op >= 0.70) & (op < 0.81),
            x + (x - blur) * (1.45 * delta),
            out
        )
        out = torch.where((op >= 0.81) & (op < 0.85), gray, out)
        out = torch.where(
            (op >= 0.85) & (op < 0.865), 1.0 - x, out
        )

        if variant == 1:
            channel_gain = torch.rand(
                (n, 3, 1, 1), device=x.device
            ).sub_(0.5).mul_(0.32)
            out = torch.where(
                (op >= 0.865) & (op < 0.94),
                x * (1.0 + channel_gain * strength),
                out
            )

        brightness = (r[4] - 0.5) * (0.20 * strength)
        contrast = 1.0 + (r[5] - 0.5) * (0.32 * strength)
        out = torch.where(
            r[6] < 0.55,
            (out - 0.5) * contrast + 0.5 + brightness,
            out
        )
        color = (r[7] - 0.5) * (0.48 * strength)
        out = torch.where(
            r[8] < 0.25, out + (out - gray) * color, out
        )
        return torch.where(r[9] < 0.08, x, out).clamp_(0.0, 1.0)

    def _augment(self, images, labels, progress, variant):
        n = images.shape[0]
        early = (0.55 + progress * 4.5).clamp(max=1.0)
        late = ((progress - 0.87) / 0.13).clamp(0.0, 1.0)
        strength = early * (1.0 - 0.38 * late)
        x = self._geometry(images, strength, variant)
        x = self._photometric(x, strength, variant)
        x = (x - self.mean) * self.invstd

        mixing = ((0.93 - progress) / 0.16).clamp(0.0, 1.0)
        mixing = mixing * (0.55 + progress * 6.0).clamp(max=1.0)
        if variant == 0:
            cut_prob, mix_prob, cut_size = 0.38, 0.08, 16
        elif variant == 1:
            cut_prob, mix_prob, cut_size = 0.28, 0.15, 14
        else:
            cut_prob, mix_prob, cut_size = 0.42, 0.06, 15

        r = torch.rand((9, n, 1, 1), device=x.device)
        cut = r[0] < cut_prob * mixing
        mix = (
            (r[0] >= cut_prob * mixing)
            & (r[0] < (cut_prob + mix_prob) * mixing)
        )
        erase = (
            (~cut) & (~mix)
            & (r[1] < 0.91 * (1.0 - 0.58 * late))
        )

        side = torch.round(32.0 * r[2].sqrt()).clamp_min_(1.0)
        erase_side = torch.floor(
            cut_size * (0.8 + 0.4 * r[3]) + 0.5
        )
        side = torch.where(cut, side, erase_side)
        cx = torch.floor(r[4] * 32.0)
        cy = torch.floor(r[5] * 32.0)
        left = (cx - torch.floor(side * 0.5)).clamp_min(0.0)
        top = (cy - torch.floor(side * 0.5)).clamp_min(0.0)
        right = (cx + torch.ceil(side * 0.5)).clamp_max(32.0)
        bottom = (cy + torch.ceil(side * 0.5)).clamp_max(32.0)
        inside = (
            (self._row >= top) & (self._row < bottom)
            & (self._col >= left) & (self._col < right)
        )

        partner = x.roll(n // 2, dims=0)
        partner_y = labels.roll(n // 2, dims=0)
        a = r[6].clamp_min(1e-7).pow(4.0)
        b = r[7].clamp_min(1e-7).pow(4.0)
        lam = a / (a + b)
        lam = torch.minimum(lam, 1.0 - lam)
        lam = torch.where(mix, lam, 0.0)

        alpha = torch.where(cut & inside, 1.0, lam)
        x = torch.lerp(x, partner, alpha.unsqueeze(1))
        x = x.masked_fill_((erase & inside).unsqueeze(1), 0.0)
        fraction = (right - left) * (bottom - top) * (1.0 / 1024.0)
        fraction = torch.where(cut, fraction, lam).view(n, 1)
        y = torch.lerp(labels, partner_y, fraction)
        return x.contiguous(memory_format=torch.channels_last), y

    @staticmethod
    def _floating_state(net):
        return [
            t.detach() for t in net.state_dict().values()
            if t.is_floating_point()
        ]

    @torch.no_grad()
    def _calibrate(self, net, images, deadline):
        cuda = images.is_cuda
        batch = min(256, len(images))
        count = min(48 if cuda else 12, len(images) // batch)
        if count < 2 or time.monotonic() + 5.0 >= deadline:
            return

        net.eval()
        layers = [
            m for m in net.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        old = [
            (m.running_mean.clone(), m.running_var.clone(), m.momentum)
            for m in layers
        ]
        for m in layers:
            m.train()
            m.reset_running_stats()

        order = torch.randperm(len(images), device=images.device)
        completed = 0
        for j in range(count):
            if j % 8 == 0:
                self._sync()
                if time.monotonic() + 3.0 >= deadline:
                    break
            for m in layers:
                m.momentum = 1.0 / (j + 1)
            ids = order[j * batch:(j + 1) * batch]
            x = images[ids]
            if j % 3 == 2:
                x = self._geometry(x, 0.0, 0)
            elif j % 3 == 1:
                x = x.flip(3)
            x = ((x - self.mean) * self.invstd).contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16, enabled=cuda
            ):
                net(x)
            completed += 1

        blend = 0.28 if completed >= 8 else 1.0
        for m, (mean, var, momentum) in zip(layers, old):
            m.running_mean.lerp_(mean, blend)
            m.running_var.lerp_(var, blend)
            m.momentum = momentum
        net.eval()
        self._sync()

    def _train_model(self, images, targets, seed, spec, variant,
                     desired_epochs, deadline, reserve_second=False,
                     estimate=None):
        torch.manual_seed(int(seed))
        cuda = images.is_cuda
        n = len(images)
        batch = min(256 if cuda else 128, n)
        steps = (n + batch - 1) // batch
        widths, depths, drop, use_se = spec
        classes = len(self.classes)

        net = _Network(
            classes, widths, depths, drop, use_se
        ).to(self.device, memory_format=torch.channels_last)
        ema = _Network(
            classes, widths, depths, 0.0, use_se
        ).to(self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()
        source = self._floating_state(net)
        shadow = self._floating_state(ema)

        decay = []
        no_decay = []
        for param in net.parameters():
            (decay if param.ndim > 1 else no_decay).append(param)

        peak_lr = (0.17 if variant != 1 else 0.16) * batch / 256.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=peak_lr * 0.08, momentum=0.9, nesterov=True,
            fused=True if cuda else None
        )

        static_idx = torch.arange(batch, device=self.device)
        static_progress = torch.zeros((), device=self.device)
        graph = None

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x, y = self._augment(
                images[static_idx], targets[static_idx],
                static_progress, variant
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16, enabled=cuda,
                cache_enabled=False
            ):
                logits = net(x)
                loss = F.cross_entropy(logits.float(), y)
            loss.backward()

        update = 0
        ema_updates = 0
        epoch = 0
        times = []
        progress_floor = 0.0
        planned = desired_epochs
        local_deadline = deadline
        allocation_set = not reserve_second

        if estimate is not None and estimate > 0:
            planned = min(
                planned, max(1, int(
                    (deadline - time.monotonic()) / (estimate * 1.035)
                ))
            )

        if cuda:
            self._sync()
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for k in range(4):
                    static_idx.copy_(
                        torch.randperm(n, device=self.device)[:batch]
                    )
                    forward_backward()
                    optimizer.step()
                    update += 1
                optimizer.zero_grad(set_to_none=True)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                forward_backward()
            self._sync()
            ema.load_state_dict(net.state_dict())

        self._sync()
        while epoch < planned:
            start = time.monotonic()
            if start >= local_deadline - 3.0:
                break

            if len(times) >= 2:
                typical = float(np.median(times[-8:]))
                remaining = local_deadline - start

                if not allocation_set and epoch >= 4:
                    total_available = (deadline - start) / max(
                        0.001, typical * 1.035
                    )
                    if total_available >= 315:
                        first_epochs = min(
                            desired_epochs,
                            max(190, int(0.605 * total_available))
                        )
                        local_deadline = min(
                            deadline,
                            start + max(1, first_epochs - epoch)
                            * typical * 1.045 + 5.0
                        )
                    allocation_set = True
                    remaining = local_deadline - start

                if remaining < typical * 1.015 + 2.0:
                    break
                available = max(
                    1, int((remaining - 2.0) / (typical * 1.018))
                )
                planned = min(desired_epochs, epoch + available)

            order = torch.randperm(n, device=self.device)
            missing = steps * batch - n
            if missing:
                order = torch.cat((order, order[:missing]))
            order = order.view(steps, batch)

            start_progress = max(
                progress_floor, epoch / max(1, planned)
            )
            end_progress = min(
                1.0, max(start_progress, (epoch + 1) / max(1, planned))
            )
            warm = min(5.0, max(1.0, planned * 0.05))
            interrupted = False

            for step in range(steps):
                if step and step % 32 == 0:
                    if time.monotonic() >= local_deadline - 4.0:
                        self._sync()
                        interrupted = True
                        break

                fraction = step / steps
                progress = start_progress + (
                    end_progress - start_progress
                ) * fraction
                position = epoch + fraction
                if position < warm:
                    lr = peak_lr * (0.08 + 0.92 * position / warm)
                else:
                    wp = warm / max(1, planned)
                    phase = (progress - wp) / max(1e-8, 1.0 - wp)
                    phase = min(1.0, max(0.0, phase))
                    lr = peak_lr * (
                        0.002 + 0.499 * (1.0 + math.cos(math.pi * phase))
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr
                static_idx.copy_(order[step])
                static_progress.fill_(progress)

                if graph is not None:
                    graph.replay()
                else:
                    forward_backward()
                optimizer.step()
                update += 1

                if update % 4 == 0:
                    ema_updates += 1
                    max_decay = 0.985 if progress < 0.90 else 0.975
                    ema_decay = min(
                        max_decay,
                        (1.0 + ema_updates) / (10.0 + ema_updates)
                    )
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            shadow, source, 1.0 - ema_decay
                        )

            self._sync()
            if interrupted:
                break
            duration = time.monotonic() - start
            times.append(duration)
            epoch += 1
            progress_floor = end_progress

        if ema_updates == 0:
            ema.load_state_dict(net.state_dict())

        self._sync()
        optimizer.zero_grad(set_to_none=True)
        del graph, optimizer, source, shadow, net, decay, no_decay
        ema.eval()

        if epoch >= 20 and time.monotonic() < deadline - 7.0:
            self._calibrate(ema, images, deadline)

        if cuda:
            ema.to(dtype=torch.bfloat16)
        self._sync()
        typical = float(np.median(times[-8:])) if times else 0.0
        return ema, epoch, typical

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        deadline = started + 4115.0
        seed = int(seed)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = True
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
        self._init_augmentation()

        labels = torch.as_tensor(
            labels.reshape(-1), device=self.device, dtype=torch.long
        )
        hard_targets = F.one_hot(labels, len(self.classes)).float()
        targets = hard_targets * 0.97 + 0.03 / len(self.classes)

        if cuda:
            first_spec = ((96, 224, 512), (4, 4, 4), 0.085, False)
            desired = 290
        else:
            first_spec = ((32, 64, 128), (2, 2, 2), 0.04, False)
            desired = 100

        model, epochs, epoch_time = self._train_model(
            images, targets, seed, first_spec, 0, desired,
            deadline, reserve_second=cuda
        )
        self.models.append(model)
        self.weights.append(1.0)

        if cuda and epoch_time > 0.0 and epochs >= 100:
            remaining = deadline - time.monotonic()
            if remaining >= 78.0 * epoch_time:
                if remaining >= 145.0 * epoch_time:
                    spec = ((64, 160, 320, 640), (2, 4, 4, 2), 0.08, True)
                    estimate = epoch_time * 0.79
                else:
                    spec = ((64, 128, 256, 512), (2, 4, 4, 2), 0.065, True)
                    estimate = epoch_time * 0.59

                possible = int(remaining / (estimate * 1.035))
                if possible >= 105:
                    targets = hard_targets * 0.98 + 0.02 / len(self.classes)
                    model, trained, actual = self._train_model(
                        images, targets, seed + 1009, spec, 1,
                        min(270, possible), deadline, estimate=estimate
                    )
                    if trained >= 75:
                        self.models.append(model)
                        self.weights.append(
                            min(1.0, 0.60 + trained / 530.0)
                        )
                    else:
                        del model

                    remaining = deadline - time.monotonic()
                    if (
                        trained >= 160 and actual > 0.0
                        and remaining >= 125.0 * actual
                    ):
                        spec = ((96, 192, 384), (4, 4, 4), 0.07, False)
                        estimate = epoch_time * 0.72
                        possible = int(remaining / (estimate * 1.035))
                        if possible >= 110:
                            targets = (
                                hard_targets * 0.965
                                + 0.035 / len(self.classes)
                            )
                            model, trained, _ = self._train_model(
                                images, targets, seed + 2017, spec, 2,
                                min(250, possible), deadline,
                                estimate=estimate
                            )
                            if trained >= 85:
                                self.models.append(model)
                                self.weights.append(
                                    min(0.95, 0.55 + trained / 550.0)
                                )
                            else:
                                del model

        del images, targets, hard_targets, labels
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
            logits = (
                logits[0] * 0.48
                + logits[1:5].sum(0) * 0.075
                + logits[5:9].sum(0) * 0.055
            )
            logits = logits * weight
            result = logits if result is None else result + logits
        return result.argmax(dim=0)

    @torch.no_grad()
    def _prepare_inference(self):
        cuda = self.device.type == "cuda"
        self._infer_dtype = torch.bfloat16 if cuda else torch.float32
        self._input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self._graph = None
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
            self._sync()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if n == 1:
            self._input.copy_(torch.from_numpy(np.ascontiguousarray(X)))
            if self._graph is not None:
                self._graph.replay()
                index = self._output.item()
            else:
                index = self._forward_one(self._input).item()
            return self.classes[np.array([index], dtype=np.int64)]

        indices = np.empty(n, dtype=np.int64)
        for start in range(0, n, 256):
            end = min(start + 256, n)
            images = torch.as_tensor(
                np.ascontiguousarray(X[start:end]), device=self.device
            )
            out = torch.empty(
                end - start, dtype=torch.long, device=self.device
            )
            if self._graph is not None:
                for j in range(end - start):
                    self._input.copy_(images[j:j + 1])
                    self._graph.replay()
                    out[j].copy_(self._output)
            else:
                for j in range(end - start):
                    out[j] = self._forward_one(images[j:j + 1])
            indices[start:end] = out.cpu().numpy()
        return self.classes[indices]
