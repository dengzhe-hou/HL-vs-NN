import math
import os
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
        s = F.silu(self.reduce(s))
        return x * torch.sigmoid(self.expand(s))


class _ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SqueezeExcite(cout)
        self.proj = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1
            else None
        )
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
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        blocks = []
        cin = 64
        for stage, cout in enumerate((96, 192, 384)):
            for j in range(4):
                stride = 2 if stage > 0 and j == 0 else 1
                drop = 0.12 * len(blocks) / 11
                blocks.append(_ResidualBlock(cin, cout, stride, drop))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

        for m in self.modules():
            if isinstance(m, _SqueezeExcite):
                nn.init.zeros_(m.expand.weight)
                nn.init.zeros_(m.expand.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = F.silu(self.bn(x))
        return self.fc(x.mean((2, 3)))


class Classifier:
    def __init__(self):
        default_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(os.getenv("HL_DEVICE", default_device))
        self.batch = 256
        self.max_epochs = 320
        self.fit_budget = 4080.0

    def _geometry(self, x, strength):
        n = x.shape[0]
        device = x.device
        r = torch.rand((10, n), device=device)
        op = (r[0] * 6).long()
        signed = (2.0 * r[1] - 1.0) * strength
        angle = signed * (math.pi / 7.5) * (op == 0)
        shear_x = signed * 0.28 * (op == 1)
        shear_y = signed * 0.28 * (op == 2)
        scale = 1.0 + signed * 0.16 * (op == 3)
        cosine = torch.cos(angle) * scale
        sine = torch.sin(angle) * scale
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        tx = (torch.floor(r[3] * 9.0) - 4.0) / 16.0
        ty = (torch.floor(r[4] * 9.0) - 4.0) / 16.0
        tx = tx + signed * 0.30 * (op == 4)
        ty = ty + signed * 0.30 * (op == 5)

        basic = r[5] < 0.40
        cosine = torch.where(basic, 1.0, cosine)
        sine = torch.where(basic, 0.0, sine)
        shear_x = torch.where(basic, 0.0, shear_x)
        shear_y = torch.where(basic, 0.0, shear_y)
        tx = torch.where(basic, (torch.floor(r[3] * 9.0) - 4.0) / 16.0, tx)
        ty = torch.where(basic, (torch.floor(r[4] * 9.0) - 4.0) / 16.0, ty)

        a = (cosine * flip)[:, None, None]
        b = (-sine + shear_x)[:, None, None]
        c = ((sine + shear_y) * flip)[:, None, None]
        d = cosine[:, None, None]
        gx = a * self._gx + b * self._gy + tx[:, None, None]
        gy = c * self._gx + d * self._gy + ty[:, None, None]
        grid = torch.stack((gx, gy), dim=-1)
        return F.grid_sample(
            x, grid, mode="bilinear", padding_mode="reflection", align_corners=False
        )

    def _color(self, x, strength):
        n = x.shape[0]
        device = x.device
        r = torch.rand((6, n, 1, 1, 1), device=device)
        op = (r[0] * 12).long()
        amount = (2.0 * r[1] - 1.0) * strength
        gray = (
            x[:, 0:1] * 0.299
            + x[:, 1:2] * 0.587
            + x[:, 2:3] * 0.114
        )
        mean = gray.mean((2, 3), keepdim=True)

        z = torch.where(op == 0, x * (1.0 + 0.65 * amount), x)
        z = torch.where(op == 1, x + (x - mean) * (0.75 * amount), z)
        z = torch.where(op == 2, x + (x - gray) * (0.85 * amount), z)
        z = torch.where(op == 3, x + 0.23 * amount, z)

        threshold = 1.0 - strength * (0.20 + 0.55 * r[2])
        z = torch.where((op == 4) & (x >= threshold), 1.0 - x, z)

        levels = torch.pow(2.0, 4.0 + torch.floor(r[2] * 3.0))
        poster = torch.floor(x * (levels - 1.0) + 0.5) / (levels - 1.0)
        z = torch.where(op == 5, poster, z)

        lo = x.amin((2, 3), keepdim=True)
        hi = x.amax((2, 3), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.08)
        z = torch.where(op == 6, x + strength * (auto - x), z)
        z = torch.where((op == 7) & (r[3] < 0.35), 1.0 - x, z)
        z = torch.where((op == 8) & (r[3] < 0.55), gray, z)

        blur = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        z = torch.where(op == 9, x + (x - blur) * (1.8 * amount), z)

        brightness = 1.0 + (r[4] - 0.5) * (0.22 * strength)
        contrast = 1.0 + (r[5] - 0.5) * (0.22 * strength)
        return ((z - mean) * contrast + mean).mul_(brightness).clamp_(0.0, 1.0)

    def _augment(self, x, y, progress, rng):
        n = x.shape[0]
        strength = min(1.0, 0.55 + 3.0 * progress)
        if progress > 0.91:
            strength *= 1.0 - 0.55 * (progress - 0.91) / 0.09

        x = self._geometry(x, strength)
        x = self._color(x, strength)
        x = (x - self._mean) * self._invstd

        mix_scale = min(1.0, max(0.0, (0.94 - progress) / 0.15))
        choice = rng.random()
        if choice < 0.48 * mix_scale:
            lam = float(rng.beta(1.0, 1.0))
            side = max(1, int(round(32.0 * math.sqrt(1.0 - lam))))
            cx = int(rng.integers(0, 32))
            cy = int(rng.integers(0, 32))
            x0 = max(0, cx - side // 2)
            x1 = min(32, cx + (side + 1) // 2)
            y0 = max(0, cy - side // 2)
            y1 = min(32, cy + (side + 1) // 2)
            perm = torch.randperm(n, device=x.device)
            x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
            ratio = (x1 - x0) * (y1 - y0) / 1024.0
            y = y * (1.0 - ratio) + y[perm] * ratio
        elif choice < 0.60 * mix_scale:
            lam = float(rng.beta(0.3, 0.3))
            lam = max(lam, 1.0 - lam)
            perm = torch.randperm(n, device=x.device)
            x = torch.lerp(x[perm], x, lam)
            y = torch.lerp(y[perm], y, lam)
        else:
            side = 16 if progress < 0.90 else 12
            centers = torch.randint(0, 32, (2, n, 1, 1), device=x.device)
            mask = (
                (self._row >= centers[0] - side // 2)
                & (self._row < centers[0] + side // 2)
                & (self._col >= centers[1] - side // 2)
                & (self._col < centers[1] + side // 2)
            )
            use = torch.rand((n, 1, 1), device=x.device) < 0.85
            x.masked_fill_((mask & use)[:, None], 0.0)

        return x.contiguous(memory_format=torch.channels_last), y

    @staticmethod
    @torch.no_grad()
    def _update_ema(dst, src, decay):
        torch._foreach_lerp_(dst, src, 1.0 - decay)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        seed = int(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        rng = np.random.default_rng(seed)
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = classes
        k = len(classes)
        n = len(labels)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        images = images.contiguous(memory_format=torch.channels_last)
        labels = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        targets = F.one_hot(labels, k).float()
        targets.mul_(0.95).add_(0.05 / k)

        self._mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self._invstd = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).reciprocal_().view(1, 3, 1, 1)

        axis = torch.arange(32, device=self.device)
        self._row = axis.view(1, 32, 1)
        self._col = axis.view(1, 1, 32)
        normalized = (axis.float() + 0.5) / 16.0 - 1.0
        self._gx = normalized.view(1, 1, 32)
        self._gy = normalized.view(1, 32, 1)

        net = _WideResNet(k).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _WideResNet(k).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        decay_params = []
        nodecay_params = []
        for p in net.parameters():
            if p.ndim > 1:
                decay_params.append(p)
            else:
                nodecay_params.append(p)

        peak_lr = 0.18
        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 5e-4},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=peak_lr,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        ema_params = list(ema.parameters())
        net_params = [p.detach() for p in net.parameters()]
        ema_buffers = [b for b in ema.buffers() if b.is_floating_point()]
        net_buffers = [b for b in net.buffers() if b.is_floating_point()]

        batch = min(self.batch, n)
        steps_per_epoch = max(1, n // batch)
        planned_epochs = self.max_epochs
        if not cuda:
            planned_epochs = min(planned_epochs, 15)

        step = 0
        previous_progress = 0.0
        epoch_times = []
        stop = False
        use_amp = cuda
        deadline = start + self.fit_budget

        for epoch in range(self.max_epochs):
            if epoch >= planned_epochs or stop:
                break
            epoch_start = time.monotonic()
            order = torch.randperm(n, device=self.device)
            for j in range(steps_per_epoch):
                if j % 32 == 0:
                    if cuda:
                        torch.cuda.synchronize(self.device)
                    now = time.monotonic()
                    if now >= deadline:
                        stop = True
                        break

                fraction = epoch + j / steps_per_epoch
                progress = max(
                    previous_progress,
                    min(1.0, fraction / max(1, planned_epochs)),
                )
                previous_progress = progress

                warmup = min(5.0, planned_epochs * 0.08)
                if fraction < warmup:
                    lr = peak_lr * (0.10 + 0.90 * fraction / max(warmup, 1e-6))
                else:
                    phase = (fraction - warmup) / max(1.0, planned_epochs - warmup)
                    phase = min(1.0, max(0.0, phase))
                    lr = peak_lr * (
                        0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                idx = order[j * batch:(j + 1) * batch]
                x, y = self._augment(images[idx], targets[idx], progress, rng)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_amp,
                ):
                    logits = net(x)
                loss = -(y * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
                loss.backward()
                optimizer.step()
                step += 1

                if step % 4 == 0:
                    ema_decay = min(0.995, (step + 1.0) / (step + 50.0))
                    if progress > 0.96:
                        ema_decay = min(ema_decay, 0.985)
                    self._update_ema(ema_params, net_params, ema_decay)
                    self._update_ema(ema_buffers, net_buffers, min(ema_decay, 0.95))

            if cuda:
                torch.cuda.synchronize(self.device)
            now = time.monotonic()
            duration = now - epoch_start
            if stop:
                break
            epoch_times.append(duration)

            if epoch >= 2:
                recent = epoch_times[max(1, len(epoch_times) - 10):]
                estimate = float(np.median(recent))
                remaining = max(0.0, deadline - now)
                affordable = int(remaining / max(0.001, estimate * 1.025))
                proposed = min(self.max_epochs, epoch + 1 + affordable)
                if not cuda:
                    proposed = min(proposed, 15)
                if epoch < 10:
                    planned_epochs = proposed
                elif proposed < planned_epochs:
                    planned_epochs = proposed
                elif epoch < planned_epochs * 0.65:
                    planned_epochs = min(proposed, planned_epochs + 1)

            if now >= deadline:
                break

        if step < 4:
            ema.load_state_dict(net.state_dict())

        del optimizer, net_params, net_buffers, ema_params, ema_buffers
        del decay_params, nodecay_params, net, images, targets, labels
        self.net = ema.eval()
        self._infer_dtype = torch.float16 if cuda else torch.float32
        if cuda:
            self.net.half()
            torch.backends.cudnn.benchmark = False

        self._test_mean = self._mean.to(dtype=self._infer_dtype)
        self._test_invstd = self._invstd.to(dtype=self._infer_dtype)

        offsets = [(2, 2), (0, 2), (4, 2), (2, 0), (2, 4)]
        self._test_offsets = offsets
        self._test_weights = torch.tensor(
            [0.50, 0.125, 0.125, 0.125, 0.125],
            device=self.device,
            dtype=torch.float32,
        ).view(5, 1, 1)

        if cuda:
            with torch.inference_mode():
                dummy = torch.zeros(
                    (1, 32, 32, 3), dtype=torch.uint8, device=self.device
                )
                self._predict_tensor(dummy)
                torch.cuda.synchronize(self.device)

        return self

    @torch.inference_mode()
    def _predict_tensor(self, images):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).to(dtype=self._infer_dtype)
        x = (x * (1.0 / 255.0) - self._test_mean) * self._test_invstd
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        crops = torch.cat(
            [
                padded[:, :, dy:dy + 32, dx:dx + 32]
                for dy, dx in self._test_offsets
            ],
            dim=0,
        )
        views = torch.cat((crops, crops.flip(3)), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)
        logits = self.net(views).float().reshape(2, 5, n, -1)
        logits = logits.mean(0)
        scores = (logits * self._test_weights).sum(0)
        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        outputs = []
        for i in range(0, len(X), 64):
            images = torch.as_tensor(
                np.ascontiguousarray(X[i:i + 64]), device=self.device
            )
            outputs.append(self._predict_tensor(images))
        indices = torch.cat(outputs).cpu().numpy()
        return self.classes[indices]
