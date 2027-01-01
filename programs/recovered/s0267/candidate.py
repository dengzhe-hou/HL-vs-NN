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
        h = x.mean((2, 3), keepdim=True)
        h = F.silu(self.reduce(h), inplace=True)
        return x * (2.0 * self.expand(h).sigmoid())


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop, se, gelu):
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
        self.gelu = gelu

    def activate(self, x):
        if self.gelu:
            return F.gelu(x, approximate="tanh")
        return F.silu(x, inplace=True)

    def forward(self, x):
        z = self.activate(self.bn1(x))
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(self.activate(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ).lt(keep).to(z.dtype)
            z = z * (mask / keep)
        return residual + z


class _WideResNet(nn.Module):
    def __init__(self, classes, width, blocks, drop, se=False, gelu=False):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        cin = 32
        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(blocks):
                stride = 2 if stage > 0 and j == 0 else 1
                probability = drop * len(layers) / max(1, 3 * blocks - 1)
                use_se = se and stage > 0 and j > 0
                layers.append(
                    _WideBlock(
                        cin, cout, stride, probability, use_se, gelu
                    )
                )
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, classes)
        self.gelu = gelu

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
                nn.init.zeros_(module.expand.bias)

    def forward(self, x):
        x = self.layers(self.stem(x))
        x = self.bn(x)
        if self.gelu:
            x = F.gelu(x, approximate="tanh")
        else:
            x = F.silu(x, inplace=True)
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
        axis = torch.arange(32, dtype=torch.float32, device=d)
        self._xx = axis.view(1, 1, 32) - 15.5
        self._yy = axis.view(1, 32, 1) - 15.5
        self._col = axis.view(1, 1, 32)
        self._row = axis.view(1, 32, 1)
        self._gray = torch.tensor(
            [0.299, 0.587, 0.114], device=d
        ).view(1, 3, 1, 1)

    def _geometry(self, x, strength, variant):
        n = x.shape[0]
        r = torch.rand((12, n, 1, 1), device=self.device)
        dx = torch.floor(r[0] * 9.0) - 4.0
        dy = torch.floor(r[1] * 9.0) - 4.0
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        choice = r[3]
        angle = (
            (r[4] * 2.0 - 1.0)
            * (0.42 if variant != 1 else 0.48)
            * strength * (choice < 0.16)
        )
        shear_x = (
            (r[5] * 2.0 - 1.0) * 0.28 * strength
            * ((choice >= 0.16) & (choice < 0.25))
        )
        shear_y = (
            (r[6] * 2.0 - 1.0) * 0.28 * strength
            * ((choice >= 0.25) & (choice < 0.34))
        )
        scale = 1.0 + (
            (r[7] * 2.0 - 1.0) * 0.15 * strength
            * ((choice >= 0.34) & (choice < 0.46))
        )
        extra = (choice >= 0.46) & (choice < 0.52)
        dx = dx + torch.round((r[8] * 2.0 - 1.0) * 5.0 * strength) * extra
        dy = dy + torch.round((r[9] * 2.0 - 1.0) * 5.0 * strength) * extra

        if variant == 1:
            anisotropic = (choice >= 0.52) & (choice < 0.59)
            sx = scale + (r[10] - 0.5) * 0.32 * strength * anisotropic
            sy = scale + (r[11] - 0.5) * 0.32 * strength * anisotropic
        else:
            sx = scale
            sy = scale

        cosine = angle.cos()
        sine = angle.sin()
        gx = (
            cosine * sx * self._xx
            + (shear_x - sine * sy) * self._yy
        ) * flip + dx
        gy = (
            (sine * sx + shear_y) * self._xx
            + cosine * sy * self._yy + dy
        )
        grid = torch.stack((gx, gy), dim=-1).mul_(1.0 / 15.5)
        return F.grid_sample(
            x, grid, mode="bilinear", padding_mode="reflection",
            align_corners=True
        )

    def _photometric(self, x, strength, variant):
        n = x.shape[0]
        r = torch.rand((12, n, 1, 1, 1), device=self.device)
        op = r[0]
        magnitude = (0.30 + 0.70 * r[1]) * strength
        sign = torch.where(r[2] < 0.5, -1.0, 1.0)
        delta = magnitude * sign

        gray = (x * self._gray).sum(1, keepdim=True)
        avg = gray.mean((2, 3), keepdim=True)
        lo = x.amin((2, 3), keepdim=True)
        hi = x.amax((2, 3), keepdim=True)

        offset = torch.where(
            op < 0.16,
            torch.zeros_like(avg),
            torch.where(op < 0.32, avg, gray)
        )
        factor = torch.where(
            op < 0.16, 0.65,
            torch.where(op < 0.32, 0.78, 0.90)
        )
        x = torch.where(
            op < 0.49,
            x + (x - offset) * (factor * delta),
            x
        )

        auto = (x - lo) / (hi - lo).clamp_min(0.04)
        x = torch.where(
            (op >= 0.49) & (op < 0.60),
            torch.lerp(x, auto, magnitude),
            x
        )

        threshold = 1.0 - 0.68 * magnitude
        solar = torch.where(x >= threshold, 1.0 - x, x)
        x = torch.where(
            (op >= 0.60) & (op < 0.665), solar, x
        )

        levels = torch.where(r[3] < 0.45, 15.0, 31.0)
        poster = torch.round(x * levels) / levels
        x = torch.where(
            (op >= 0.665) & (op < 0.72), poster, x
        )

        blur = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        x = torch.where(
            (op >= 0.72) & (op < 0.83),
            x + (x - blur) * (1.45 * delta),
            x
        )
        x = torch.where(
            (op >= 0.83) & (op < 0.865), gray, x
        )
        x = torch.where(
            (op >= 0.865) & (op < 0.88), 1.0 - x, x
        )

        brightness = (r[4] - 0.5) * (0.19 * strength)
        contrast = 1.0 + (r[5] - 0.5) * (0.32 * strength)
        x = torch.where(
            r[6] < 0.55,
            (x - 0.5) * contrast + 0.5 + brightness,
            x
        )
        color = (r[7] - 0.5) * (0.50 * strength)
        x = torch.where(
            r[8] < 0.25,
            x + (x - gray) * color,
            x
        )

        if variant != 0:
            channel_shift = torch.cat(
                (r[9], r[10], r[11]), dim=1
            )
            channel_shift = (
                channel_shift - channel_shift.mean(1, keepdim=True)
            )
            x = x + channel_shift * (0.15 * strength) * (op > 0.90)

        return x.clamp_(0.0, 1.0)

    def _augment(self, images, labels, control, variant):
        strength, mixing, erase_prob, erase_scale = control.unbind()
        n = images.shape[0]
        x = self._geometry(images, strength, variant)
        x = self._photometric(x, strength, variant)
        x = (x - self.mean) * self.invstd

        r = torch.rand((11, n, 1, 1), device=self.device)
        if variant == 0:
            cutmix_rate = 0.39
            mixup_rate = 0.075
            erase_size = 16.0
        elif variant == 1:
            cutmix_rate = 0.31
            mixup_rate = 0.13
            erase_size = 15.0
        else:
            cutmix_rate = 0.44
            mixup_rate = 0.055
            erase_size = 17.0

        cutmix = r[0] < cutmix_rate * mixing
        mixup = (
            (r[0] >= cutmix_rate * mixing)
            & (r[0] < (cutmix_rate + mixup_rate) * mixing)
        )

        side = torch.round(32.0 * torch.sqrt(r[1])).clamp_min_(1.0)
        cx = torch.floor(r[2] * 32.0)
        cy = torch.floor(r[3] * 32.0)
        left = (cx - torch.floor(side * 0.5)).clamp_min(0.0)
        top = (cy - torch.floor(side * 0.5)).clamp_min(0.0)
        right = (cx + torch.ceil(side * 0.5)).clamp_max(32.0)
        bottom = (cy + torch.ceil(side * 0.5)).clamp_max(32.0)

        patch = (
            (self._col >= left) & (self._col < right)
            & (self._row >= top) & (self._row < bottom)
            & cutmix
        )
        fraction = (right - left) * (bottom - top) / 1024.0

        u = r[4].clamp_min(1e-5).pow(4.0)
        v = r[5].clamp_min(1e-5).pow(4.0)
        alpha = u / (u + v)
        alpha = torch.minimum(alpha, 1.0 - alpha)
        alpha = alpha * mixup

        partner_x = x.roll(n // 2, dims=0)
        partner_y = labels.roll(n // 2, dims=0)
        blend = torch.where(patch, 1.0, alpha)
        x = torch.lerp(x, partner_x, blend.unsqueeze(1))
        target_fraction = torch.where(cutmix, fraction, alpha)
        y = torch.lerp(labels, partner_y, target_fraction.view(n, 1))

        size = torch.round(
            erase_size * erase_scale * (0.82 + 0.36 * r[6])
        )
        ex = torch.floor(r[7] * 32.0)
        ey = torch.floor(r[8] * 32.0)
        enabled = (
            (r[9] < erase_prob)
            & (~cutmix)
            & (~mixup)
        )
        inside = (
            (self._col >= ex - torch.floor(size * 0.5))
            & (self._col < ex + torch.ceil(size * 0.5))
            & (self._row >= ey - torch.floor(size * 0.5))
            & (self._row < ey + torch.ceil(size * 0.5))
            & enabled
        )
        x = x.masked_fill_(inside.unsqueeze(1), 0.0)
        return x.contiguous(memory_format=torch.channels_last), y

    @staticmethod
    def _ema_tensors(net):
        return [
            t.detach() for t in net.state_dict().values()
            if t.is_floating_point()
        ]

    @staticmethod
    def _schedule(progress, epoch_position, planned, max_lr):
        warmup = min(6.0, max(1.0, planned * 0.055))
        if epoch_position < warmup:
            return max_lr * (0.075 + 0.925 * epoch_position / warmup)
        warm_fraction = warmup / max(1, planned)
        phase = (progress - warm_fraction) / max(
            1e-8, 1.0 - warm_fraction
        )
        phase = min(1.0, max(0.0, phase))
        return max_lr * (
            0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * phase))
        )

    @staticmethod
    def _augmentation_schedule(progress, variant):
        strength = min(1.0, 0.58 + progress * 4.2)
        fade = min(1.0, max(0.0, (progress - 0.875) / 0.125))
        strength *= 1.0 - 0.36 * fade

        mixing = min(1.0, max(0.0, (0.935 - progress) / 0.155))
        mixing *= min(1.0, 0.55 + progress * 5.0)

        erase_prob = 0.92 if variant != 1 else 0.88
        late = min(1.0, max(0.0, (progress - 0.915) / 0.085))
        erase_prob *= 1.0 - 0.55 * late
        erase_scale = 1.0 - 0.24 * late
        return strength, mixing, erase_prob, erase_scale

    @torch.no_grad()
    def _calibrate(self, model, images, deadline):
        if time.monotonic() + 5.0 >= deadline:
            return
        cuda = self.device.type == "cuda"
        n = len(images)
        size = min(n, 256)
        batches = min(40, max(1, n // size))
        bns = [
            module for module in model.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        model.eval()
        for bn in bns:
            bn.train()
            bn.momentum = 0.018

        order = torch.randperm(n, device=self.device)
        for step in range(batches):
            if step % 8 == 0:
                self._sync()
                if time.monotonic() + 3.0 >= deadline:
                    break
            idx = order[step * size:(step + 1) * size]
            x = images[idx]
            if step % 2:
                x = x.flip(3)
            if step % 3:
                pad = F.pad(x, (1, 1, 1, 1), mode="reflect")
                dy = (step // 3) % 3
                dx = (step * 2) % 3
                x = pad[:, :, dy:dy + 32, dx:dx + 32]
            x = ((x - self.mean) * self.invstd).contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=cuda
            ):
                model(x)
        model.eval()

    def _train_model(
        self, images, targets, seed, width, blocks, desired_epochs,
        deadline, variant, estimated_epoch=None, first=False
    ):
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"
        n = len(images)
        batch_size = min(n, 256 if cuda else 128)
        steps = (n + batch_size - 1) // batch_size
        padded_n = steps * batch_size

        use_se = variant == 1
        use_gelu = variant == 2
        drop = (0.075, 0.055, 0.085)[variant]
        net = _WideResNet(
            len(self.classes), width, blocks, drop, use_se, use_gelu
        ).to(self.device, memory_format=torch.channels_last)
        ema = _WideResNet(
            len(self.classes), width, blocks, 0.0, use_se, use_gelu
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

        max_lr = (0.175 if variant != 1 else 0.16) * batch_size / 256.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=max_lr * 0.075, momentum=0.9, nesterov=True,
            fused=True if cuda else None
        )

        smoothing = (0.025, 0.035, 0.015)[variant]
        model_targets = targets * (1.0 - smoothing)
        model_targets.add_(smoothing / len(self.classes))

        static_idx = torch.arange(
            batch_size, device=self.device, dtype=torch.long
        )
        control = torch.tensor(
            self._augmentation_schedule(0.0, variant),
            dtype=torch.float32, device=self.device
        )

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x, y = self._augment(
                images[static_idx], model_targets[static_idx],
                control, variant
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=cuda
            ):
                logits = net(x)
                loss = F.cross_entropy(logits.float(), y)
            loss.backward()

        epoch = 0
        update = 0
        ema_updates = 0
        epoch_times = []
        planned = desired_epochs
        model_deadline = deadline
        budget_fixed = not first or not cuda
        if estimated_epoch is not None:
            planned = min(
                desired_epochs,
                max(1, int((deadline - time.monotonic()) /
                           (estimated_epoch * 1.035)))
            )
        progress_floor = 0.0
        train_graph = None
        self._sync()

        while epoch < planned:
            epoch_start = time.monotonic()
            if epoch_start >= model_deadline - 2.0:
                break

            if len(epoch_times) >= 3:
                recent = float(np.median(epoch_times[-7:]))
                if not budget_fixed:
                    available = (deadline - epoch_start) / recent
                    total_capacity = epoch + available
                    if total_capacity >= 530:
                        desired_epochs = 275
                    elif total_capacity >= 400:
                        desired_epochs = min(
                            265, max(225, int(total_capacity * 0.56))
                        )
                    elif total_capacity >= 330:
                        desired_epochs = max(
                            205, int(total_capacity * 0.61)
                        )
                    elif total_capacity >= 280:
                        desired_epochs = max(
                            195, int(total_capacity * 0.67)
                        )
                    else:
                        desired_epochs = min(
                            300, max(1, int(total_capacity * 0.985))
                        )
                    planned = desired_epochs
                    budget_fixed = True

                remaining = model_deadline - epoch_start
                if remaining < recent * 1.025:
                    break
                available = max(1, int(remaining / (recent * 1.018)))
                planned = min(desired_epochs, epoch + available)

            order = torch.randperm(n, device=self.device)
            if padded_n > n:
                order = torch.cat((order, order[:padded_n - n]))
            order = order.view(steps, batch_size)

            epoch_progress = max(
                progress_floor, epoch / max(1, planned)
            )
            end_progress = min(
                1.0, max(epoch_progress, (epoch + 1) / max(1, planned))
            )
            mid_progress = 0.5 * (epoch_progress + end_progress)
            control.copy_(
                torch.tensor(
                    self._augmentation_schedule(mid_progress, variant),
                    device=self.device, dtype=torch.float32
                )
            )
            interrupted = False

            for step in range(steps):
                if step > 0 and step % 40 == 0:
                    if time.monotonic() >= model_deadline - 3.0:
                        self._sync()
                        interrupted = True
                        break

                progress = epoch_progress + (
                    end_progress - epoch_progress
                ) * step / steps
                lr = self._schedule(
                    progress, epoch + step / steps, planned, max_lr
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                static_idx.copy_(order[step])
                if cuda and update == 6:
                    optimizer.zero_grad(set_to_none=True)
                    train_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        train_graph,
                        stream=torch.cuda.current_stream(self.device)
                    ):
                        forward_backward()
                    train_graph.replay()
                elif train_graph is not None:
                    train_graph.replay()
                else:
                    forward_backward()

                optimizer.step()
                update += 1

                if update % 4 == 0:
                    ema_updates += 1
                    ema_decay = min(
                        0.984,
                        (1.0 + ema_updates) / (10.0 + ema_updates)
                    )
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            shadow, source, 1.0 - ema_decay
                        )

            self._sync()
            duration = time.monotonic() - epoch_start
            if interrupted:
                break
            epoch_times.append(duration)
            progress_floor = end_progress
            epoch += 1

        self._sync()
        if ema_updates == 0:
            ema.load_state_dict(net.state_dict())

        del train_graph
        optimizer.zero_grad(set_to_none=True)
        del optimizer, source, shadow, decay, no_decay
        del forward_backward, net, model_targets, static_idx, control

        ema.eval()
        if epoch >= 60:
            self._calibrate(ema, images, deadline)
        if cuda:
            ema.to(dtype=torch.float16)
        self._sync()

        typical = (
            float(np.median(epoch_times[-8:])) if epoch_times else 0.0
        )
        return ema, epoch, typical

    def _fit_models(self, images, targets, seed, deadline):
        cuda = self.device.type == "cuda"
        width = 8 if cuda else 2
        blocks = 4 if cuda else 2
        desired = 275 if cuda else 100

        model, epochs, epoch_time = self._train_model(
            images, targets, seed, width, blocks, desired,
            deadline, 0, first=True
        )
        self.models.append(model)
        self.weights.append(1.0)

        if not cuda or epoch_time <= 0.0 or epochs < 90:
            return

        base_time = epoch_time
        for variant in (1, 2, 0):
            remaining = deadline - time.monotonic()
            equivalent = remaining / base_time
            if equivalent < 65.0:
                break

            overhead = 1.12 if variant == 1 else 1.0
            if equivalent >= 175.0 * overhead:
                next_width = 8
                next_blocks = 4
                ratio = 1.0
            elif equivalent >= 125.0 * overhead:
                next_width = 7
                next_blocks = 4
                ratio = 0.85
            elif equivalent >= 86.0 * overhead:
                next_width = 6
                next_blocks = 4
                ratio = 0.71
            else:
                next_width = 6
                next_blocks = 3
                ratio = 0.56

            estimate = base_time * ratio * overhead
            possible = int(remaining / (estimate * 1.04))
            if possible < 100:
                break

            if possible >= 405 and len(self.models) == 1:
                desired = min(245, int(possible * 0.54))
            else:
                desired = min(265, possible)

            next_model, trained, actual_time = self._train_model(
                images, targets, seed + 1009 * len(self.models),
                next_width, next_blocks, desired, deadline,
                variant, estimate
            )
            if trained < 80:
                del next_model
                break

            weight = min(1.0, 0.56 + trained / 500.0)
            weight *= (next_width / 8.0) ** 0.35
            if next_blocks < 4:
                weight *= 0.88

            self.models.append(next_model)
            self.weights.append(weight)
            if actual_time > 0:
                measured = actual_time / (ratio * overhead)
                base_time = 0.6 * base_time + 0.4 * measured

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        deadline = started + 4110.0
        seed = int(seed)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        cuda = self.device.type == "cuda"

        self._graph = None
        self.models = []
        self.weights = []

        if cuda:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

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
        targets = F.one_hot(labels, len(self.classes)).float()

        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                self._fit_models(images, targets, seed, deadline)
            stream.synchronize()
        else:
            self._fit_models(images, targets, seed, deadline)

        del images, targets, labels
        total = sum(self.weights)
        self.weights = [weight / total for weight in self.weights]
        self._prepare_inference()
        return self

    def _forward_one(self, image):
        x = image.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) * self.invstd
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        zoom = F.interpolate(
            x[:, :, 1:31, 1:31],
            size=(32, 32), mode="bilinear", align_corners=False
        )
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
                zoom,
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
            logits = (logits[:10] + logits[10:]) * 0.5
            logits = (logits * self._view_weights).sum(0)
            logits = logits * weight
            result = logits if result is None else result + logits
        return result.argmax(dim=0)

    @torch.no_grad()
    def _prepare_inference(self):
        cuda = self.device.type == "cuda"
        self._infer_dtype = torch.float16 if cuda else torch.float32
        self._view_weights = torch.tensor(
            [
                0.42,
                0.085, 0.085, 0.085, 0.085,
                0.04, 0.04, 0.04, 0.04,
                0.08,
            ],
            dtype=torch.float32, device=self.device
        ).view(10, 1)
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
