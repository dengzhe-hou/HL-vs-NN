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

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * torch.sigmoid(s)[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SE(cout)
        self.drop = drop
        if stride != 1:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        elif cin != cout:
            self.shortcut = nn.Conv2d(cin, cout, 1, bias=False)
        else:
            self.shortcut = None

    def forward(self, x):
        h = F.silu(self.bn1(x))
        residual = x if self.shortcut is None else self.shortcut(h)
        h = self.conv1(h)
        h = self.conv2(F.silu(self.bn2(h)))
        h = self.se(h)
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.empty(
                (h.shape[0], 1, 1, 1), device=h.device, dtype=h.dtype
            ).bernoulli_(keep)
            h = h * (mask / keep)
        return residual + h


class _Network(nn.Module):
    def __init__(self, classes, variant=0):
        super().__init__()
        if variant % 3 == 0:
            widths = (64, 160, 320, 512)
            depths = (2, 4, 5, 2)
            drop = 0.12
        elif variant % 3 == 1:
            widths = (80, 160, 320, 512)
            depths = (3, 3, 5, 2)
            drop = 0.10
        else:
            widths = (64, 128, 320, 512)
            depths = (3, 4, 6, 2)
            drop = 0.14

        self.stem = nn.Conv2d(3, widths[0], 3, 1, 1, bias=False)
        blocks = []
        cin = widths[0]
        total = sum(depths)
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                blocks.append(
                    _Block(cin, width, stride, drop * len(blocks) / (total - 1))
                )
                cin = width
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = F.silu(self.bn(x))
        return self.head(x.mean((2, 3)))


class _Augmentation:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.std = std
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.x = (axis - 15.5).reshape(1, 1, 32)
        self.y = (axis - 15.5).reshape(1, 32, 1)
        self.ix = axis.reshape(1, 1, 1, 32)
        self.iy = axis.reshape(1, 1, 32, 1)
        self.gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).reshape(1, 3, 1, 1)
        self.bins = torch.arange(
            256, device=device, dtype=torch.float32
        ).reshape(1, 1, 256)

    def geometry(self, images, strength):
        n = images.shape[0]
        r = torch.rand((9, n, 1, 1), device=self.device)
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = torch.floor(r[1] * 9.0) - 4.0
        dy = torch.floor(r[2] * 9.0) - 4.0
        op = r[3]
        angle = (r[4] * 2.0 - 1.0) * (0.35 * strength)
        angle = torch.where(op < 0.20, angle, 0.0)
        shearx = torch.where(
            (op >= 0.20) & (op < 0.30),
            (r[5] * 2.0 - 1.0) * (0.24 * strength),
            0.0,
        )
        sheary = torch.where(
            (op >= 0.30) & (op < 0.40),
            (r[5] * 2.0 - 1.0) * (0.24 * strength),
            0.0,
        )
        scale = torch.where(
            (op >= 0.40) & (op < 0.52),
            1.0 + (r[6] * 2.0 - 1.0) * (0.15 * strength),
            1.0,
        )
        dx = dx + torch.where(
            (op >= 0.52) & (op < 0.58),
            (r[7] * 2.0 - 1.0) * (5.0 * strength),
            0.0,
        )
        dy = dy + torch.where(
            (op >= 0.58) & (op < 0.64),
            (r[8] * 2.0 - 1.0) * (5.0 * strength),
            0.0,
        )
        c = torch.cos(angle) * scale
        s = torch.sin(angle) * scale
        gx = (c * flip * self.x + (shearx - s) * self.y + dx) / 16.0
        gy = ((s + sheary) * flip * self.x + c * self.y + dy) / 16.0
        grid = torch.stack((gx, gy), dim=-1)
        return F.grid_sample(
            images,
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        )

    def color(self, x, strength, rng):
        n = len(x)
        r = torch.rand((8, n, 1, 1, 1), device=self.device)
        gray = (x * self.gray_weights).sum(1, keepdim=True)
        gray_mean = gray.mean((2, 3), keepdim=True)

        sat = torch.where(
            r[0] < 0.34, 1.0 + (r[1] * 2.0 - 1.0) * 0.85 * strength, 1.0
        )
        contrast = torch.where(
            r[2] < 0.32, 1.0 + (r[3] * 2.0 - 1.0) * 0.60 * strength, 1.0
        )
        brightness = torch.where(
            r[4] < 0.30, 1.0 + (r[5] * 2.0 - 1.0) * 0.48 * strength, 1.0
        )
        x = (x - gray) * sat + gray
        x = ((x - gray_mean) * contrast + gray_mean) * brightness
        x.clamp_(0.0, 1.0)

        choice = rng.random()
        if choice < 0.25:
            smooth = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
            amount = torch.where(
                r[6] < 0.64, (r[7] * 2.0 - 1.0) * 0.95 * strength, 0.0
            )
            x = x + amount * (x - smooth)
        elif choice < 0.45:
            lo = x.amin((2, 3), keepdim=True)
            hi = x.amax((2, 3), keepdim=True)
            stretched = (x - lo) / (hi - lo).clamp_min(0.05)
            x = torch.where(r[6] < 0.68 * strength, stretched, x)
        elif choice < 0.57:
            threshold = 0.45 + 0.45 * r[7]
            x = torch.where(
                (r[6] < 0.55 * strength) & (x >= threshold), 1.0 - x, x
            )
        elif choice < 0.67:
            levels = torch.where(r[7] < 0.5, 16.0, 32.0)
            poster = torch.floor(x * 255.0 * (levels / 256.0))
            poster = poster * (256.0 / 255.0) / levels
            x = torch.where(r[6] < 0.60 * strength, poster, x)
        elif choice < 0.72:
            x = torch.where(r[6] < 0.42 * strength, 1.0 - x, x)
        elif choice < 0.86:
            pixels = (x.flatten(2) * 255.0).round().long()
            hist = torch.zeros((n, 3, 256), device=self.device)
            hist.scatter_add_(2, pixels, torch.ones_like(pixels, dtype=torch.float32))
            cdf = hist.cumsum(2)
            first = torch.where(hist > 0, cdf, 1024.0).amin(2, keepdim=True)
            lut = ((cdf - first) / (1024.0 - first).clamp_min(1.0)).clamp_(0, 1)
            lut = torch.where(first < 1024, lut, self.bins / 255.0)
            equalized = lut.gather(2, pixels).reshape_as(x)
            x = torch.where(r[6] < 0.67 * strength, equalized, x)

        return x.clamp_(0.0, 1.0)

    def __call__(self, images, targets, rng, strength, mix_strength, variant):
        n = images.shape[0]
        x = self.geometry(images, strength)
        if rng.random() < 0.88 * strength:
            x = self.color(x, strength, rng)
        x = (x - self.mean) / self.std

        mode = rng.random()
        cutmix_p = (0.38 if variant % 2 == 0 else 0.32) * mix_strength
        mixup_p = (0.08 if variant % 2 == 0 else 0.12) * mix_strength

        if mode < cutmix_p:
            perm = torch.randperm(n, device=self.device)
            lam = float(rng.beta(1.0, 1.0))
            side = max(1, int(round(32.0 * math.sqrt(1.0 - lam))))
            cx = int(rng.integers(32))
            cy = int(rng.integers(32))
            x1 = max(cx - side // 2, 0)
            y1 = max(cy - side // 2, 0)
            x2 = min(cx + (side + 1) // 2, 32)
            y2 = min(cy + (side + 1) // 2, 32)
            x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
            lam = 1.0 - ((x2 - x1) * (y2 - y1)) / 1024.0
            targets = targets * lam + targets[perm] * (1.0 - lam)
        elif mode < cutmix_p + mixup_p:
            perm = torch.randperm(n, device=self.device)
            lam = float(rng.beta(0.25, 0.25))
            lam = max(lam, 1.0 - lam)
            x = x * lam + x[perm] * (1.0 - lam)
            targets = targets * lam + targets[perm] * (1.0 - lam)
        else:
            centers = torch.randint(0, 32, (2, n, 1, 1, 1), device=self.device)
            half = max(4, int(round(8.0 * strength)))
            erase = (
                (self.ix >= centers[0] - half)
                & (self.ix < centers[0] + half)
                & (self.iy >= centers[1] - half)
                & (self.iy < centers[1] + half)
            )
            x.masked_fill_(erase, 0.0)

        return x.contiguous(memory_format=torch.channels_last), targets


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = []
        self._graph = None
        self._static_input = None
        self._static_output = None

    @staticmethod
    @torch.no_grad()
    def _update_ema(ema_params, params, ema_buffers, buffers, decay):
        torch._foreach_lerp_(ema_params, params, 1.0 - decay)
        torch._foreach_lerp_(ema_buffers, buffers, 1.0 - decay)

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
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.models = []
        self._graph = None
        self._static_input = None
        self._static_output = None

        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        nclasses = len(self.classes)
        labels = torch.as_tensor(
            inverse.reshape(-1), device=self.device, dtype=torch.long
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        ).permute(0, 3, 1, 2)
        images = images.float().mul_(1.0 / 255.0)
        self.mean = images.mean((0, 2, 3), keepdim=True)
        self.std = images.std((0, 2, 3), keepdim=True).clamp_min_(1e-4)
        augment = _Augmentation(self.device, self.mean, self.std)
        targets = F.one_hot(labels, nclasses).float()
        n = len(labels)
        batch = min(256, n)
        steps = max(1, n // batch)
        amp_dtype = torch.bfloat16 if cuda else torch.float32
        estimated_epoch = None
        variant = 0

        while variant < 3:
            now = time.monotonic()
            remaining = deadline - now
            if variant and (
                remaining < 240.0
                or estimated_epoch is None
                or remaining < estimated_epoch * 145.0
            ):
                break

            model_seed = seed + variant * 100003
            torch.manual_seed(model_seed)
            rng = np.random.default_rng(model_seed)
            model = _Network(nclasses, variant).to(
                device=self.device, memory_format=torch.channels_last
            )
            ema = _Network(nclasses, variant).to(
                device=self.device, memory_format=torch.channels_last
            )
            ema.load_state_dict(model.state_dict())
            ema.requires_grad_(False)
            ema.eval()
            model.train()

            params = list(model.parameters())
            ema_params = list(ema.parameters())
            buffers = [b for b in model.buffers() if b.is_floating_point()]
            ema_buffers = [b for b in ema.buffers() if b.is_floating_point()]
            decay_params = [p for p in params if p.ndim > 1]
            other_params = [p for p in params if p.ndim <= 1]
            base_lr = 0.20 * batch / 256.0
            optimizer = torch.optim.SGD(
                [
                    {"params": decay_params, "weight_decay": 5e-4},
                    {"params": other_params, "weight_decay": 0.0},
                ],
                lr=base_lr,
                momentum=0.9,
                nesterov=True,
                fused=cuda,
            )

            if estimated_epoch is None:
                epochs = 320
            else:
                affordable = int(remaining / (estimated_epoch * 1.07))
                slots = min(3 - variant, max(1, affordable // 245))
                epochs = min(390, max(1, affordable // slots))

            epoch_times = []
            ema_updates = 0
            completed = 0
            hard_stop = False
            epoch = 0
            progress = 0.0
            warmup = 5
            if cuda:
                torch.cuda.synchronize()

            while epoch < epochs:
                epoch_start = time.monotonic()
                if epoch_start >= deadline - 8.0:
                    break

                order = torch.randperm(n, device=self.device)
                fraction = epoch / max(epochs, 1)
                if fraction < 0.85:
                    strength = 1.0
                    mix_strength = 1.0
                else:
                    tail = min(1.0, (fraction - 0.85) / 0.15)
                    strength = 1.0 - 0.60 * tail
                    mix_strength = max(0.0, 1.0 - 1.35 * tail)

                if epoch < 3:
                    mix_strength *= 0.5 + epoch / 6.0

                next_progress = progress + (1.0 - progress) / max(1, epochs - epoch)
                for step in range(steps):
                    if step % 32 == 0 and time.monotonic() >= deadline - 7.0:
                        hard_stop = True
                        break

                    idx = order[step * batch:(step + 1) * batch]
                    x, y = augment(
                        images[idx], targets[idx], rng, strength, mix_strength, variant
                    )
                    t = epoch + step / steps
                    if t < warmup:
                        lr = base_lr * (0.05 + 0.95 * t / warmup)
                    else:
                        p = progress + (next_progress - progress) * step / steps
                        p = max(0.0, (p - warmup / epochs) / (1.0 - warmup / epochs)) if epochs > warmup else p
                        lr = base_lr * (0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * p)))
                    for group in optimizer.param_groups:
                        group["lr"] = lr

                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(
                        device_type=self.device.type, dtype=amp_dtype, enabled=cuda
                    ):
                        logits = model(x)
                        loss = F.cross_entropy(
                            logits.float(), y, label_smoothing=0.04
                        )
                    loss.backward()
                    optimizer.step()

                    if step % 5 == 0 or step == steps - 1:
                        ema_updates += 1
                        decay = min(0.982, (1.0 + ema_updates) / (10.0 + ema_updates))
                        self._update_ema(
                            ema_params, params, ema_buffers, buffers, decay
                        )

                if cuda:
                    torch.cuda.synchronize()
                elapsed = time.monotonic() - epoch_start
                if hard_stop:
                    break
                epoch_times.append(elapsed)
                epoch += 1
                completed = epoch
                progress = next_progress

                if epoch >= 3:
                    recent = epoch_times[max(1, len(epoch_times) - 12):]
                    estimate = float(np.median(recent))
                    estimated_epoch = estimate
                    remaining = deadline - time.monotonic()
                    if epoch == 3:
                        affordable = max(1, int(remaining / (estimate * 1.045)))
                        slots = min(3 - variant, max(1, (affordable + epoch) // 245))
                        epochs = max(
                            epoch + 1,
                            min(390, (affordable + epoch) // slots),
                        )
                        progress = epoch / epochs
                    elif epoch % 8 == 0:
                        safe_left = max(1, int((remaining - 5.0) / (estimate * 1.025)))
                        epochs = min(epochs, epoch + safe_left)

                if time.monotonic() >= deadline - 8.0:
                    break

            if completed > 0 or not self.models:
                chosen = ema if ema_updates > 0 else model
                chosen.eval()
                chosen.requires_grad_(False)
                if cuda:
                    chosen.half()
                self.models.append(chosen)

            del optimizer, params, ema_params, buffers, ema_buffers
            del decay_params, other_params, model, ema
            if completed > 0:
                del x, y, logits, loss
            variant += 1
            if hard_stop or not cuda:
                break

        del images, targets, labels, augment
        if cuda:
            torch.cuda.synchronize()
        self._prepare_inference()
        return self

    def _views(self, x):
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
        return torch.cat((views, views.flip(3)), dim=0)

    def _infer(self, raw):
        n = raw.shape[0]
        x = raw.permute(0, 3, 1, 2).float() * (1.0 / 255.0)
        x = (x - self.mean) / self.std
        x = self._views(x)
        if self.device.type == "cuda":
            x = x.half()
        x = x.contiguous(memory_format=torch.channels_last)
        result = None
        for model in self.models:
            logits = model(x).float().reshape(2, 5, n, -1).mean(0)
            scores = logits[0] * 0.50 + logits[1:].sum(0) * 0.125
            result = scores if result is None else result + scores
        return result.argmax(1)

    @torch.inference_mode()
    def _prepare_inference(self):
        if self.device.type != "cuda":
            return
        self._static_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._infer(self._static_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._static_output = self._infer(self._static_input)
        self._graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self._graph is not None:
            raw = torch.as_tensor(
                np.ascontiguousarray(X), dtype=torch.uint8, device=self.device
            )
            if len(X) == 1:
                self._static_input.copy_(raw)
                self._graph.replay()
                return self.classes[self._static_output.cpu().numpy()]
            indices = torch.empty(len(X), dtype=torch.long, device=self.device)
            for i in range(len(X)):
                self._static_input.copy_(raw[i:i + 1])
                self._graph.replay()
                indices[i:i + 1].copy_(self._static_output)
            return self.classes[indices.cpu().numpy()]
        outputs = []
        for i in range(0, len(X), 32):
            raw = torch.as_tensor(
                np.ascontiguousarray(X[i:i + 32]),
                dtype=torch.uint8,
                device=self.device,
            )
            outputs.append(self._infer(raw).cpu().numpy())
        return self.classes[np.concatenate(outputs)]
