import time
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(32, channels // 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.fc2(F.silu(self.fc1(s)))
        return x * (2.0 * torch.sigmoid(s))[:, :, None, None]


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm22d(cout) if False else nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SqueezeExcite(cout)
        self.proj = None
        if stride != 1 or cin != cout:
            self.proj = nn.Conv2d(cin, cout, 1, stride, bias=False)
        self.drop = drop

    def forward(self, x):
        z = F.silu(self.bn1(x))
        shortcut = x if self.proj is None else self.proj(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ).lt(keep).to(z.dtype)
            z = z * mask * (1.0 / keep)
        return shortcut + z


class _WideResNet(nn.Module):
    def __init__(self, classes, width=8, blocks=4, drop=0.1):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        layers = []
        cin = 64
        count = 3 * blocks
        for stage in range(3):
            cout = (16 << stage) * width
            for j in range(blocks):
                stride = 2 if stage > 0 and j == 0 else 1
                rate = drop * len(layers) / max(1, count - 1)
                layers.append(_WideBlock(cin, cout, stride, rate))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = F.silu(self.bn(x))
        return self.fc(x.mean((2, 3)))


class _Augment:
    def __init__(self, images, labels, classes, batch, mean, std, variant):
        self.device = images.device
        self.batch = batch
        self.variant = variant
        self.mean = mean.view(1, 1, 1, 3)
        self.invstd = std.reciprocal().view(1, 1, 1, 3)
        self.images = F.pad(
            images.permute(0, 3, 1, 2),
            (4, 4, 4, 4),
            mode="reflect",
        ).permute(0, 2, 3, 1).contiguous()
        self.targets = F.one_hot(labels, classes).float()
        axis = torch.arange(32, device=self.device)
        self.row = axis.view(1, 32, 1)
        self.col = axis.view(1, 1, 32)
        self.gx = ((self.col.float() + 0.5) / 16.0 - 1.0).expand(
            1, 32, 32
        )
        self.gy = ((self.row.float() + 0.5) / 16.0 - 1.0).expand(
            1, 32, 32
        )
        self.reverse = torch.arange(
            batch - 1, -1, -1, device=self.device
        )
        self.gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=self.device
        ).view(1, 1, 1, 3)

    def __call__(self, indices, strength):
        b = self.batch
        device = self.device
        r = torch.rand((20, b, 1, 1), device=device)
        offsets = torch.randint(9, (2, b, 1, 1), device=device)
        rows = offsets[0] + self.row
        cols = offsets[1] + torch.where(
            r[0] < 0.5, self.col, 31 - self.col
        )
        x = self.images[indices[:, None, None], rows, cols]
        x = x.float().mul_(1.0 / 255.0)
        y = self.targets[indices]

        magnitude = (0.22 + 0.34 * r[1]) * (0.65 + 0.35 * strength)
        sign = torch.where(r[2] < 0.5, -1.0, 1.0)
        amount = magnitude * sign
        op = (r[3] * 8).long()
        angle = torch.where(op == 0, amount * 0.524, 0.0)
        ca = angle.cos()
        sa = angle.sin()
        sx = torch.where(op == 1, amount * 0.32, 0.0)
        sy = torch.where(op == 2, amount * 0.32, 0.0)
        tx = torch.where(op == 3, amount * 0.65, 0.0)
        ty = torch.where(op == 4, amount * 0.65, 0.0)
        gx = ca * self.gx + (sx - sa) * self.gy + tx
        gy = (sy + sa) * self.gx + ca * self.gy + ty
        grid = torch.stack((gx, gy), dim=-1)
        x = F.grid_sample(
            x.permute(0, 3, 1, 2),
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        ).permute(0, 2, 3, 1)

        photo = (r[4] * 10).long().unsqueeze(-1)
        mag = ((0.2 + 0.4 * r[5]) * (0.65 + 0.35 * strength)).unsqueeze(-1)
        signed = mag * torch.where(
            r[6].unsqueeze(-1) < 0.5, -1.0, 1.0
        )
        gray = (x * self.gray_weights).sum(-1, keepdim=True)
        avg = gray.mean((1, 2), keepdim=True)
        x = torch.where(photo == 0, x * (1.0 + 0.9 * signed), x)
        x = torch.where(photo == 1, x + 0.9 * signed * (x - avg), x)
        x = torch.where(photo == 2, x + 1.1 * signed * (x - gray), x)
        x = torch.where(
            (photo == 3) & (x >= 1.0 - mag), 1.0 - x, x
        )
        levels = torch.pow(2.0, (8.0 - 4.0 * mag).round())
        x = torch.where(
            photo == 4,
            (x * (levels - 1.0)).round() / (levels - 1.0),
            x,
        )
        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        x = torch.where(
            photo == 5, (x - lo) / (hi - lo).clamp_min(0.04), x
        )
        blurred = F.avg_pool2d(
            x.permute(0, 3, 1, 2),
            3,
            stride=1,
            padding=1,
            count_include_pad=False,
        ).permute(0, 2, 3, 1)
        x = torch.where(photo == 6, x + signed * (x - blurred), x)
        x = torch.where(photo == 7, x + signed * 0.20, x)
        x = x.clamp_(0.0, 1.0)
        x = (x - self.mean) * self.invstd

        mix_random = torch.rand((7,), device=device)
        cut_probability = 0.48 if self.variant == 0 else 0.42
        mix_probability = 0.12 if self.variant == 0 else 0.18
        use_cut = mix_random[0] < cut_probability * strength
        use_mix = (
            (mix_random[0] >= cut_probability * strength)
            & (mix_random[0] < (cut_probability + mix_probability) * strength)
        )
        half_size = (16.0 * mix_random[1].sqrt()).round().long()
        cx = (mix_random[2] * 32).long()
        cy = (mix_random[3] * 32).long()
        left = (cx - half_size).clamp(0, 32)
        right = (cx + half_size).clamp(0, 32)
        top = (cy - half_size).clamp(0, 32)
        bottom = (cy + half_size).clamp(0, 32)
        patch = (
            (self.col >= left)
            & (self.col < right)
            & (self.row >= top)
            & (self.row < bottom)
        )
        area = ((right - left) * (bottom - top)).float() / 1024.0
        a = mix_random[4].pow(4.0)
        c = mix_random[5].pow(4.0)
        mix_alpha = a / (a + c).clamp_min(1e-12)
        partner = x[self.reverse]
        x = torch.where((patch & use_cut).unsqueeze(-1), partner, x)
        x = torch.where(use_mix, x.lerp(partner, mix_alpha), x)
        weight = torch.where(
            use_cut, area, torch.where(use_mix, mix_alpha, 0.0)
        )
        y = y.lerp(y[self.reverse], weight)

        erase_x = (r[7] * 32).long()
        erase_y = (r[8] * 32).long()
        erase_half = (5 + (r[9] * 5).long())
        erase = (
            (self.col >= erase_x - erase_half)
            & (self.col < erase_x + erase_half)
            & (self.row >= erase_y - erase_half)
            & (self.row < erase_y + erase_half)
        )
        erase_probability = torch.where(
            use_cut | use_mix,
            0.08 * strength,
            0.55 + 0.35 * strength,
        )
        x = x.masked_fill(
            (erase & (r[10] < erase_probability)).unsqueeze(-1), 0.0
        )
        return x.permute(0, 3, 1, 2), y


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self._graph = None

    def _train_model(
        self,
        images,
        labels,
        width,
        blocks,
        variant,
        deadline,
        max_epochs,
        first_model,
    ):
        device = self.device
        cuda = device.type == "cuda"
        n = len(images)
        batch = min(320 if cuda else 64, n)
        steps = (n + batch - 1) // batch
        classes = len(self.classes)
        net = _WideResNet(
            classes,
            width=width,
            blocks=blocks,
            drop=0.10 if variant == 0 else 0.08,
        ).to(device=device, memory_format=torch.channels_last)
        net.train()
        aug = _Augment(
            images, labels, classes, batch, self.mean, self.std, variant
        )
        decay = []
        no_decay = []
        for p in net.parameters():
            if p.ndim > 1:
                decay.append(p)
            else:
                no_decay.append(p)
        peak_lr = 0.2 * batch / 320.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=peak_lr / 10.0,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )
        trainable = list(net.parameters())
        running = [
            buf
            for buf in net.buffers()
            if buf.is_floating_point()
        ]
        tracked = trainable + running
        ema = None
        static_indices = torch.empty(
            batch, dtype=torch.long, device=device
        )
        strength = torch.ones((), device=device)
        smoothing = 0.04 if variant == 0 else 0.025
        graph = None
        amp_dtype = torch.bfloat16
        stream = torch.cuda.current_stream(device) if cuda else None

        def forward_backward():
            x, y = aug(static_indices, strength)
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=cuda,
                cache_enabled=False,
            ):
                logits = net(x)
                loss = F.cross_entropy(
                    logits, y, label_smoothing=smoothing
                )
            loss.backward()
            return loss

        epoch = 0
        global_step = 0
        estimate = None
        target_epochs = max_epochs
        model_deadline = deadline
        progress = 0.0
        allocated = False
        last_epoch_time = 0.0
        capture_loss = None
        while epoch < target_epochs:
            now = time.monotonic()
            if epoch > 0 and now + max(2.0, last_epoch_time * 1.12) >= model_deadline:
                break
            epoch_start = now
            order = torch.randperm(n, device=device)
            extra = steps * batch - n
            if extra:
                order = torch.cat((order, order[:extra]))
            order = order.view(steps, batch)
            if epoch >= 3 and estimate is not None:
                remaining = max(0.0, model_deadline - now - 4.0)
                possible = max(1, int(remaining / (estimate * 1.025)))
                if epoch + possible < target_epochs:
                    target_epochs = epoch + possible
            remaining_epochs = max(1, target_epochs - epoch)
            next_progress = progress + (1.0 - progress) / remaining_epochs
            if progress <= 0.88:
                aug_strength = 1.0
            else:
                aug_strength = max(0.0, (1.0 - progress) / 0.12)
            strength.fill_(aug_strength)
            for j in range(steps):
                frac = progress + (
                    next_progress - progress
                ) * (j + 0.5) / steps
                warmup = min(5.0, max(1.0, target_epochs * 0.06))
                elapsed_epochs = epoch + (j + 1) / steps
                if elapsed_epochs < warmup:
                    lr = peak_lr * (0.08 + 0.92 * elapsed_epochs / warmup)
                else:
                    warm_fraction = min(0.2, warmup / target_epochs)
                    t = max(
                        0.0,
                        min(1.0, (frac - warm_fraction) / (1.0 - warm_fraction)),
                    )
                    lr = peak_lr * (
                        0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * t))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                static_indices.copy_(order[j])
                if cuda and global_step >= 5:
                    if graph is None:
                        optimizer.zero_grad(set_to_none=True)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=stream):
                            capture_loss = forward_backward()
                    graph.replay()
                else:
                    optimizer.zero_grad(set_to_none=True)
                    capture_loss = forward_backward()
                optimizer.step()
                global_step += 1
                if global_step % 5 == 0:
                    with torch.no_grad():
                        if ema is None:
                            ema = [v.detach().clone() for v in tracked]
                        else:
                            tau = min(
                                0.994,
                                (global_step + 5.0) / (global_step + 55.0),
                            )
                            torch._foreach_lerp_(ema, tracked, 1.0 - tau ** 5)
                if j % 32 == 31 and time.monotonic() > model_deadline - 2.0:
                    break
            if cuda:
                torch.cuda.synchronize(device)
            epoch_end = time.monotonic()
            last_epoch_time = epoch_end - epoch_start
            epoch += 1
            progress = next_progress
            if epoch == 2:
                estimate = last_epoch_time
            elif epoch > 2:
                estimate = 0.8 * estimate + 0.2 * last_epoch_time
            if epoch >= 3 and not allocated:
                allocated = True
                available = max(0.0, deadline - epoch_end - 8.0)
                capacity = available / max(estimate, 0.001)
                if first_model and cuda and capacity >= 425:
                    first_epochs = min(
                        max_epochs,
                        max(255, int(capacity * 0.59))
                    )
                    model_deadline = min(
                        deadline,
                        epoch_end + first_epochs * estimate * 1.04 + 4.0,
                    )
                    target_epochs = min(max_epochs, epoch + first_epochs)
                else:
                    target_epochs = min(
                        max_epochs,
                        epoch + max(1, int(capacity / 1.035)),
                    )
            if epoch_end >= model_deadline - 2.0:
                break
        if ema is not None and epoch >= 3:
            with torch.no_grad():
                torch._foreach_copy_(tracked, ema)
        optimizer.zero_grad(set_to_none=True)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        del graph, capture_loss, optimizer, ema, aug
        return net, epoch, estimate

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4090.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2 ** 32))
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device,
        )
        labels = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )
        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408],
            device=self.device,
            dtype=torch.float32,
        )
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761],
            device=self.device,
            dtype=torch.float32,
        )
        self.models = []
        self._graph = None
        self._weights = []
        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                model, epochs, speed = self._train_model(
                    images, labels, 8, 4, 0, deadline, 390, True
                )
                self.models.append(model)
                self._weights.append(1.0)
            stream.synchronize()
            torch.cuda.empty_cache()
            remaining = deadline - time.monotonic()
            if speed is not None and remaining > max(150.0, speed * 75.0):
                if remaining / speed > 220:
                    width, blocks = 8, 4
                else:
                    width, blocks = 6, 4
                with torch.cuda.stream(stream):
                    model2, epochs2, speed2 = self._train_model(
                        images, labels, width, blocks, 1, deadline, 370, False
                    )
                    if epochs2 >= 65:
                        self.models.append(model2)
                        self._weights.append(
                            min(1.0, 0.35 + 0.65 * epochs2 / max(1, epochs))
                        )
                stream.synchronize()
                torch.cuda.empty_cache()
            del images, labels
            self._prepare_inference()
        else:
            model, _, _ = self._train_model(
                images, labels, 2, 2, 0, deadline, 160, False
            )
            self.models.append(model)
            self._weights.append(1.0)
            self._prepare_inference()
        return self

    @torch.inference_mode()
    def _prepare_inference(self):
        device = self.device
        axis = torch.arange(32, device=device)
        views = []
        weights = []
        for dy, dx, weight in (
            (0, 0, 0.50),
            (-1, 0, 0.125),
            (1, 0, 0.125),
            (0, -1, 0.125),
            (0, 1, 0.125),
        ):
            row = 31 - (31 - (axis + dy).abs()).abs()
            col = 31 - (31 - (axis + dx).abs()).abs()
            for flip in (False, True):
                cx = col.flip(0) if flip else col
                views.append(row[:, None] * 32 + cx[None, :])
                weights.append(weight * 0.5)
        self._views = torch.stack(views)
        self._view_weights = torch.tensor(
            weights, device=device, dtype=torch.float32
        ).view(-1, 1)
        self._input = torch.zeros(
            (32, 32, 3), dtype=torch.uint8, device=device
        )
        self._norm_mean = (self.mean * 255.0).view(1, 1, 1, 3)
        self._norm_scale = (self.std * 255.0).reciprocal().view(1, 1, 1, 3)
        if device.type == "cuda":
            for model in self.models:
                model.to(dtype=torch.bfloat16)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(5):
                    self._output = self._single_forward()
            stream.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self._output = self._single_forward()
            self._graph.replay()
            torch.cuda.synchronize(device)
        else:
            self._output = self._single_forward()

    def _single_forward(self):
        x = self._input.view(1024, 3)[self._views].float()
        x = (x - self._norm_mean) * self._norm_scale
        x = x.permute(0, 3, 1, 2)
        if self.device.type == "cuda":
            x = x.to(torch.bfloat16)
        total = None
        for model, weight in zip(self.models, self._weights):
            logits = model(x).float()
            scores = (logits * self._view_weights).sum(0) * weight
            total = scores if total is None else total + scores
        return total.argmax()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None, ...]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        results = np.empty(n, dtype=np.int64)
        for start in range(0, n, 256):
            chunk = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 256]),
                device=self.device,
                dtype=torch.uint8,
            )
            out = torch.empty(
                len(chunk), dtype=torch.long, device=self.device
            )
            for j in range(len(chunk)):
                self._input.copy_(chunk[j])
                if self._graph is not None:
                    self._graph.replay()
                    out[j].copy_(self._output)
                else:
                    out[j].copy_(self._single_forward())
            results[start:start + len(chunk)] = out.cpu().numpy()
        return self.classes[results]
