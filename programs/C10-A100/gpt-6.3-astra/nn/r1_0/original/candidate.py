import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 16)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * torch.sigmoid(s)[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, se, drop):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.proj = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.se = _SE(cout) if se else nn.Identity()
        self.drop = drop

    def forward(self, x):
        z = F.silu(self.bn1(x))
        shortcut = x if self.proj is None else self.proj(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.empty(
                (z.shape[0], 1, 1, 1), device=z.device, dtype=z.dtype
            ).bernoulli_(keep)
            z = z * (mask / keep)
        return shortcut + z


class _WideResNet(nn.Module):
    def __init__(self, classes, width=8, blocks=4, se=True, drop=0.08):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        layers = []
        cin = 16
        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(blocks):
                stride = 2 if stage > 0 and j == 0 else 1
                p = drop * len(layers) / (3 * blocks - 1)
                layers.append(
                    _Block(cin, cout, stride, se and stage > 0, p)
                )
                cin = cout
        self.body = nn.Sequential(*layers)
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
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.body(self.stem(x))
        x = F.silu(self.bn(x)).mean((2, 3))
        return self.head(x)


class _Augment:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.std = std
        self.axis = torch.arange(32, device=device)
        self.xy = torch.arange(32, device=device, dtype=torch.float32) - 15.5
        self.gray = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 1, 1, 3)
        self.values = torch.arange(
            256, device=device, dtype=torch.float32
        ).view(1, 1, 256)
        self.policies = torch.tensor([
            [1, .1, 0, 2, .2, 6],
            [3, .7, 2, 4, .3, 9],
            [5, .8, 1, 5, .9, 3],
            [6, .5, 8, 7, .7, 9],
            [8, .5, 0, 9, .9, 0],
            [6, .2, 7, 10, .3, 7],
            [11, .4, 3, 12, .6, 7],
            [5, .3, 9, 12, .7, 9],
            [9, .6, 0, 9, .5, 0],
            [2, .6, 7, 5, .6, 5],
            [11, .7, 7, 4, .5, 8],
            [9, .3, 0, 8, .4, 0],
            [7, .4, 3, 5, .2, 6],
            [12, .9, 6, 11, .2, 8],
            [13, .5, 2, 1, .0, 0],
            [9, .2, 0, 8, .6, 0],
            [9, .2, 0, 9, .6, 0],
            [11, .9, 9, 9, .6, 0],
            [8, .8, 0, 13, .2, 8],
            [12, .1, 3, 11, .7, 0],
            [13, .4, 5, 8, .9, 0],
            [7, .9, 9, 7, .7, 9],
            [8, .9, 0, 9, .8, 0],
            [5, .9, 6, 9, .9, 0],
            [9, .8, 0, 9, .6, 0],
        ], device=device, dtype=torch.float32)

    def _equalize(self, x):
        n = x.shape[0]
        idx = x.round().long().reshape(n, 1024, 3).transpose(1, 2)
        hist = torch.zeros(
            (n, 3, 256), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(2, idx, torch.ones_like(idx, dtype=torch.float32))
        cdf = hist.cumsum(2)
        last = torch.where(hist > 0, self.values, 0.0).amax(
            2, keepdim=True
        ).long()
        step = ((1024.0 - hist.gather(2, last)) / 255.0).floor()
        lut = (
            (cdf - hist + (step * 0.5).floor()) / step.clamp_min(1)
        ).floor().clamp_(0, 255)
        lut = torch.where(step > 0, lut, self.values)
        return lut.gather(2, idx).transpose(1, 2).reshape(n, 32, 32, 3)

    def _policy(self, x, spec, strength):
        n = x.shape[0]
        rand = torch.rand((n, 2), device=self.device)
        op = torch.where(
            rand[:, 0] < spec[:, 1] * strength, spec[:, 0], 0.0
        ).view(n, 1, 1, 1)
        mag = spec[:, 2].view(n, 1, 1, 1)
        sign = torch.where(rand[:, 1] < .5, -1.0, 1.0).view(n, 1, 1, 1)
        signed = sign * mag

        angle = ((op == 3) * signed * (math.pi / 54)).view(n, 1, 1)
        shear = ((op == 6) * signed * (0.3 / 9)).view(n, 1, 1)
        dx = ((op == 4) * signed * (11.0 / 9)).view(n, 1, 1)
        dy = ((op == 7) * signed * (11.0 / 9)).view(n, 1, 1)
        c = angle.cos()
        s = angle.sin()
        xx = self.xy.view(1, 1, 32)
        yy = self.xy.view(1, 32, 1)
        gx = c * xx - s * yy + dx
        gy = (s + shear) * xx + c * yy + dy
        grid = torch.stack((gx, gy), dim=-1) * (1.0 / 16.0)
        z = F.grid_sample(
            (x - 128.0).permute(0, 3, 1, 2),
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        ).permute(0, 2, 3, 1) + 128.0

        gray = (x * self.gray).sum(3, keepdim=True)
        contrast_mean = gray.mean((1, 2), keepdim=True)
        factor = signed * 0.1
        z = torch.where(op == 1, 255.0 - x, z)
        z = torch.where(op == 2, x + factor * (x - contrast_mean), z)
        z = torch.where(op == 11, x + factor * (x - gray), z)
        z = torch.where(op == 12, x * (1.0 + factor), z)

        smooth = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False
        ).permute(0, 2, 3, 1)
        z = torch.where(
            op == 5, x + factor * (9.0 / 13.0) * (x - smooth), z
        )

        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        stretched = (x - lo) * (255.0 / (hi - lo).clamp_min(1))
        z = torch.where((op == 8) & (hi > lo), stretched, z)

        equalized = self._equalize(x)
        z = torch.where(op == 9, equalized, z)
        level = torch.exp2((mag * (4.0 / 9.0)).round())
        z = torch.where(op == 10, (x / level).floor() * level, z)
        threshold = 255.0 * (1.0 - mag / 9.0)
        z = torch.where((op == 13) & (x >= threshold), 255.0 - x, z)
        return z.clamp_(0, 255).round_()

    def __call__(self, padded, targets, strength, mix_prob, cutout):
        n = padded.shape[0]
        offset = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = offset[0] + self.axis[:, None]
        cols = offset[1] + torch.where(flip, 31 - self.axis, self.axis)
        batch_idx = torch.arange(n, device=self.device)[:, None, None]
        x = padded[batch_idx, rows, cols].float()

        policy = self.policies[
            torch.randint(len(self.policies), (n,), device=self.device)
        ]
        x = self._policy(x, policy[:, :3], strength)
        x = self._policy(x, policy[:, 3:], strength)
        x = (x - self.mean) / self.std

        rnd = torch.rand((n, 4), device=self.device)
        mixing = rnd[:, 0] < mix_prob
        side = torch.where(
            mixing,
            (32.0 * rnd[:, 1].sqrt()).round(),
            torch.full_like(rnd[:, 1], float(cutout)),
        ).long()
        cx = (rnd[:, 2] * 32).long()
        cy = (rnd[:, 3] * 32).long()
        left = (cx - side // 2).clamp_min(0)
        top = (cy - side // 2).clamp_min(0)
        right = (cx + (side + 1) // 2).clamp_max(32)
        bottom = (cy + (side + 1) // 2).clamp_max(32)
        mask_x = (self.axis >= left[:, None]) & (self.axis < right[:, None])
        mask_y = (self.axis >= top[:, None]) & (self.axis < bottom[:, None])
        mask = (mask_y[:, :, None] & mask_x[:, None, :]).unsqueeze(-1)
        perm = torch.randperm(n, device=self.device)
        patch = x[perm] * mixing[:, None, None, None]
        x = torch.where(mask, patch, x)
        area = ((right - left) * (bottom - top)).float() / 1024.0
        weight = (area * mixing.float())[:, None]
        targets = targets + weight * (targets[perm] - targets)
        return x.permute(0, 3, 1, 2), targets


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = []
        self.weights = []
        self.graph = None

    def _make_model(self, config):
        width, blocks, se, drop = config
        return _WideResNet(
            len(self.classes), width, blocks, se, drop
        ).to(device=self.device, memory_format=torch.channels_last)

    @staticmethod
    @torch.no_grad()
    def _update_ema(ema, net, decay):
        dst = list(ema.parameters())
        src = list(net.parameters())
        torch._foreach_lerp_(dst, src, 1.0 - decay)
        dst_buf = [b for b in ema.buffers() if b.is_floating_point()]
        src_buf = [b for b in net.buffers() if b.is_floating_point()]
        torch._foreach_lerp_(dst_buf, src_buf, 1.0 - decay)

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _train_one(self, padded, targets, config, index, deadline,
                   epoch_cap, first):
        net = self._make_model(config).train()
        ema = self._make_model(config).eval()
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)

        decay_params = []
        other_params = []
        for p in net.parameters():
            if p.ndim >= 2:
                decay_params.append(p)
            else:
                other_params.append(p)

        batch = 256 if self.device.type == "cuda" else 64
        base_lr = 0.1 * batch / 128
        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 5e-4},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            fused=self.device.type == "cuda",
        )
        n = len(targets)
        steps = (n + batch - 1) // batch
        use_cuda = self.device.type == "cuda"
        start = time.monotonic()
        epoch_times = []
        progress = 0.0
        epochs_done = 0
        updates = 0
        allocated_deadline = deadline
        planned_epochs = epoch_cap
        last_check = start
        mix_base = (0.48, 0.35, 0.55)[index % 3]
        smoothing = (0.045, 0.06, 0.035)[index % 3]

        for epoch in range(epoch_cap):
            now = time.monotonic()
            if now >= allocated_deadline - 2.0:
                break
            if epoch_times:
                recent = float(np.median(epoch_times[-6:]))
                if now + recent * 1.04 >= allocated_deadline:
                    break
            else:
                recent = 0.0

            if epoch == 3 and first:
                measured = float(np.median(epoch_times[1:]))
                available = deadline - now
                capacity = available / max(measured, 0.01)
                if capacity >= 650:
                    planned_epochs = min(375, int(capacity * 0.51))
                elif capacity >= 465:
                    planned_epochs = int(capacity * 0.54)
                elif capacity >= 390:
                    planned_epochs = int(capacity * 0.67)
                else:
                    planned_epochs = min(epoch_cap, int(capacity * 0.975) + epoch)
                planned_epochs = max(epoch + 1, planned_epochs)
                allocated_deadline = min(
                    deadline, now + measured * (planned_epochs - epoch) * 1.09
                )

            if epoch >= planned_epochs or progress >= 1.0:
                break

            remaining = planned_epochs - epoch
            if epoch >= 2:
                time_epochs = max(
                    1.0, (allocated_deadline - now - 2.0) / max(recent, 0.01)
                )
                remaining = min(remaining, time_epochs * 0.985)

            increment = min(1.0 - progress, (1.0 - progress) / remaining)
            order = torch.randperm(n, device=self.device)
            epoch_start = time.monotonic()
            interrupted = False

            for step, inds in enumerate(order.split(batch)):
                p = min(1.0, progress + increment * step / steps)
                warm = min(5.0, max(1.0, planned_epochs * 0.035))
                elapsed_epochs = epoch + step / steps
                if elapsed_epochs < warm:
                    lr = base_lr * (0.08 + 0.92 * elapsed_epochs / warm)
                else:
                    warm_fraction = min(0.12, warm / max(planned_epochs, 1))
                    phase = max(0.0, (p - warm_fraction) / (1.0 - warm_fraction))
                    lr = base_lr * (
                        0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                fade = min(1.0, max(0.0, (1.0 - p) / 0.12))
                strength = (0.85 + 0.15 * fade) if index % 2 == 0 else (
                    0.7 + 0.25 * fade
                )
                mix_prob = mix_base * (0.20 + 0.80 * fade)
                cutout = 16 if p < 0.94 else 12
                x, y = self.augment(
                    padded[inds], targets[inds], strength, mix_prob, cutout
                )
                y = y * (1.0 - smoothing) + smoothing / len(self.classes)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits.float(), y)
                loss.backward()
                optimizer.step()

                if step % 4 == 3 or step == steps - 1:
                    updates += 1
                    ema_decay = min(0.985, (1.0 + updates) / (10.0 + updates))
                    if p > 0.90:
                        ema_decay = min(ema_decay, 0.965)
                    self._update_ema(ema, net, ema_decay)

                if step % 32 == 31:
                    check = time.monotonic()
                    if check - last_check > 2.0:
                        self._synchronize()
                        last_check = time.monotonic()
                        if last_check > allocated_deadline - 3.0:
                            interrupted = True
                            break

            self._synchronize()
            epoch_times.append(time.monotonic() - epoch_start)
            if interrupted:
                break
            progress = min(1.0, progress + increment)
            epochs_done += 1

        self._synchronize()
        if updates == 0:
            ema.load_state_dict(net.state_dict())
        duration = time.monotonic() - start
        if epoch_times:
            estimate = float(np.median(epoch_times[-6:]))
        else:
            estimate = duration
        return ema.eval(), epochs_done, estimate, progress

    @torch.no_grad()
    def _recalibrate(self, model, images, deadline):
        if time.monotonic() + 4.0 >= deadline:
            return
        bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        saved = [
            (m.running_mean.clone(), m.running_var.clone(), m.momentum)
            for m in bns
        ]
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        order = torch.randperm(len(images), device=self.device)
        count = 0
        for inds in order[:8192].split(256):
            x = images[inds].float()
            flip = torch.rand(
                (len(inds), 1, 1, 1), device=self.device
            ) < 0.5
            x = torch.where(flip, x.flip(2), x)
            x = ((x - self.mean) / self.std).permute(0, 3, 1, 2)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda",
            ):
                model(x)
            count += 1
            if count % 8 == 0:
                self._synchronize()
                if time.monotonic() + 3.0 >= deadline:
                    break
        for m, (old_mean, old_var, momentum) in zip(bns, saved):
            m.momentum = momentum
            if count >= 8:
                m.running_mean.lerp_(old_mean, 0.25)
                m.running_var.lerp_(old_var, 0.25)
            else:
                m.running_mean.copy_(old_mean)
                m.running_var.copy_(old_var)
        model.eval()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4100.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2 ** 32))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.models = []
        self.weights = []
        self.graph = None
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        labels = torch.as_tensor(
            labels, device=self.device, dtype=torch.long
        )
        targets = F.one_hot(labels, num_classes=len(self.classes)).float()

        sums = torch.zeros(3, device=self.device, dtype=torch.float64)
        squares = torch.zeros_like(sums)
        for part in images.split(2048):
            v = part.float()
            sums += v.sum((0, 1, 2), dtype=torch.float64)
            squares += v.square().sum((0, 1, 2), dtype=torch.float64)
        size = len(images) * 1024
        mean = sums / size
        std = (squares / size - mean.square()).sqrt().clamp_min(1.0)
        self.mean = mean.float().view(1, 1, 1, 3)
        self.std = std.float().view(1, 1, 1, 3)
        self.augment = _Augment(self.device, self.mean, self.std)

        pad_idx = torch.cat((
            torch.arange(4, 0, -1, device=self.device),
            torch.arange(32, device=self.device),
            torch.arange(30, 26, -1, device=self.device),
        ))
        padded = images.index_select(1, pad_idx).index_select(2, pad_idx)
        self._synchronize()

        config = (8, 4, True, 0.08)
        epoch_cap = 400
        previous_time = None
        previous_width = 8
        for index in range(3):
            now = time.monotonic()
            remaining = deadline - now
            if index > 0:
                if remaining < 60 or previous_time is None:
                    break
                width8_time = previous_time * (8.0 / previous_width) ** 1.65
                capacity = remaining / max(width8_time, 0.01)
                if capacity >= 180:
                    width = 8
                elif capacity >= 100:
                    width = 6
                elif capacity >= 65:
                    width = 5
                else:
                    break
                estimate = width8_time * (width / 8.0) ** 1.65
                epoch_cap = min(360, int(remaining * 0.965 / estimate))
                if epoch_cap < 115:
                    break
                config = (width, 4, index % 2 == 0, 0.055 if index == 1 else 0.09)
                torch.manual_seed(int(seed) + 1009 * index)

            model, epochs, epoch_time, progress = self._train_one(
                padded, targets, config, index, deadline, epoch_cap, index == 0
            )
            if index == 0 or (epochs >= 80 and progress > 0.75):
                self._recalibrate(model, images, deadline)
                if self.device.type == "cuda":
                    model.half()
                self.models.append(model)
                quality = min(1.0, epochs / 245.0) ** 0.55
                quality *= (config[0] / 8.0) ** 0.45
                self.weights.append(max(quality, 0.20))
            previous_time = epoch_time
            previous_width = config[0]
            if time.monotonic() >= deadline - 20:
                break

        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]
        del padded, images, targets, labels
        self.augment = None
        self._prepare_inference()
        return self

    def _infer(self, images):
        n = images.shape[0]
        x = ((images.float() - self.mean) / self.std).permute(0, 3, 1, 2)
        p = F.pad(x, (1, 1, 1, 1), mode="reflect")
        views = torch.stack((
            x,
            p[:, :, 1:33, 0:32],
            p[:, :, 1:33, 2:34],
            p[:, :, 0:32, 1:33],
            p[:, :, 2:34, 1:33],
        ), dim=0)
        views = torch.cat((views, views.flip(-1)), dim=0)
        views = views.reshape(10 * n, 3, 32, 32)
        views = views.to(
            dtype=self.infer_dtype, memory_format=torch.channels_last
        )
        combined = None
        for model, weight in zip(self.models, self.weights):
            logits = model(views).float().reshape(10, n, -1)
            logits = (logits[:5] + logits[5:]) * 0.5
            logits = logits[0] * 0.60 + logits[1:].mean(0) * 0.40
            if combined is None:
                combined = logits * weight
            else:
                combined = combined + logits * weight
        return combined.argmax(dim=1)

    @torch.inference_mode()
    def _prepare_inference(self):
        self.infer_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self.graph = None
        if self.device.type != "cuda":
            return

        torch.backends.cudnn.benchmark = False
        self.static_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._infer(self.static_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self._synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.static_output = self._infer(self.static_input)
        self.graph = graph
        self.graph.replay()
        self._synchronize()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        images = torch.as_tensor(
            np.ascontiguousarray(X), device=self.device, dtype=torch.uint8
        )
        if self.graph is not None:
            if n == 1:
                self.static_input.copy_(images)
                self.graph.replay()
                return self.classes[self.static_output.cpu().numpy()]
            out = torch.empty(n, device=self.device, dtype=torch.long)
            for i in range(n):
                self.static_input.copy_(images[i:i + 1])
                self.graph.replay()
                out[i:i + 1].copy_(self.static_output)
            return self.classes[out.cpu().numpy()]
        outputs = [self._infer(image) for image in images.split(1)]
        return self.classes[torch.cat(outputs).cpu().numpy()]
