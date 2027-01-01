import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 4)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean((2, 3))
        s = F.silu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(
            cin, cout, 3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.se = _SE(cout)
        self.drop = drop

        if cin != cout or stride != 1:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(2, 2) if stride == 2 else nn.Identity(),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        else:
            self.shortcut = None

    def forward(self, x):
        z = F.silu(self.bn1(x))
        shortcut = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)

        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.empty(
                (z.shape[0], 1, 1, 1), device=z.device, dtype=z.dtype
            ).bernoulli_(keep)
            z = z * mask / keep

        return shortcut + z


class _WideResNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 48, 3, padding=1, bias=False)

        layers = []
        cin = 48
        widths = (96, 224, 448)
        depths = (4, 4, 4)
        total = sum(depths)
        index = 0

        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                drop = 0.09 * index / (total - 1)
                layers.append(_Block(cin, width, stride, drop))
                cin = width
                index += 1

        self.blocks = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, _SE):
                nn.init.zeros_(module.fc2.weight)
                nn.init.zeros_(module.fc2.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = F.silu(self.bn(x))
        x = x.mean((2, 3))
        return self.fc(x)


class _Augmentation:
    def __init__(self, images, device, rng, mean, std):
        self.device = device
        self.rng = rng
        self.mean = mean
        self.std = std
        self.images = F.pad(
            images.permute(0, 3, 1, 2),
            (4, 4, 4, 4),
            mode="reflect",
        ).permute(0, 2, 3, 1).contiguous()

        self.axis = torch.arange(32, device=device)
        self.row = self.axis.view(1, 32, 1)
        self.col = self.axis.view(1, 1, 32)
        self.gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 1, 1, 3)

        coords = (self.axis.float() + 0.5) / 16.0 - 1.0
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.gx = gx.unsqueeze(0)
        self.gy = gy.unsqueeze(0)

    def _random(self, n):
        return torch.rand((n, 1, 1, 1), device=self.device)

    def _signed(self, n):
        return self._random(n) * 2.0 - 1.0

    def _geometric(self, x, op, strength):
        n = x.shape[0]
        a = self._signed(n).squeeze(-1) * strength

        if op == 0:
            angle = a * 0.38
            c = torch.cos(angle)
            s = torch.sin(angle)
            gx = c * self.gx - s * self.gy
            gy = s * self.gx + c * self.gy
        elif op == 1:
            gx = self.gx + a * 0.24 * self.gy
            gy = self.gy.expand(n, -1, -1)
        elif op == 2:
            gx = self.gx.expand(n, -1, -1)
            gy = self.gy + a * 0.24 * self.gx
        elif op == 3:
            gx = self.gx + a * 0.30
            gy = self.gy.expand(n, -1, -1)
        else:
            gx = self.gx.expand(n, -1, -1)
            gy = self.gy + a * 0.30

        grid = torch.stack((gx, gy), dim=-1)
        return F.grid_sample(
            x.permute(0, 3, 1, 2),
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        ).permute(0, 2, 3, 1)

    def _color(self, x, op, strength):
        n = x.shape[0]

        if op == 0:
            x = x * (1.0 + 0.65 * strength * self._signed(n))
        elif op == 1:
            gray = (x * self.gray_weights).sum(-1, keepdim=True)
            x = x + (x - gray) * (0.85 * strength * self._signed(n))
        elif op == 2:
            center = x.mean((1, 2, 3), keepdim=True)
            x = x + (x - center) * (0.70 * strength * self._signed(n))
        elif op == 3:
            smooth = F.avg_pool2d(
                x.permute(0, 3, 1, 2),
                3,
                stride=1,
                padding=1,
                count_include_pad=False,
            ).permute(0, 2, 3, 1)
            x = x + (x - smooth) * (0.85 * strength * self._signed(n))
        elif op == 4:
            threshold = 1.0 - 0.65 * strength * self._random(n)
            x = torch.where(x >= threshold, 1.0 - x, x)
        elif op == 5:
            bits = (self._random(n) * (3.99 * strength)).floor()
            step = torch.pow(2.0, bits)
            x = torch.floor(x * 255.0 / step) * (step / 255.0)
        elif op == 6:
            lo = x.amin((1, 2), keepdim=True)
            hi = x.amax((1, 2), keepdim=True)
            corrected = (x - lo) / (hi - lo).clamp_min(1.0 / 255.0)
            x = x.lerp(corrected, self._random(n) * strength)
        elif op == 7:
            gray = (x * self.gray_weights).sum(-1, keepdim=True)
            x = x.lerp(gray, self._random(n) * (0.9 * strength))

        return x.clamp_(0.0, 1.0)

    def __call__(self, indices, targets, progress):
        n = indices.shape[0]
        offsets = torch.randint(
            0, 9, (2, n, 1, 1), device=self.device
        )
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = self.row + offsets[0]
        cols = torch.where(flip, 31 - self.col, self.col) + offsets[1]

        x = self.images[indices[:, None, None], rows, cols]
        x = x.float().mul_(1.0 / 255.0)
        y = targets[indices]

        strength = min(1.0, 0.55 + 4.5 * progress)
        if progress > 0.92:
            strength *= 1.0 - 0.65 * ((progress - 0.92) / 0.08)

        if self.rng.random() < 0.48:
            x = self._geometric(x, int(self.rng.integers(5)), strength)

        if self.rng.random() < 0.85:
            x = self._color(x, int(self.rng.integers(8)), strength)

        if self.rng.random() < 0.23:
            x = self._color(x, int(self.rng.integers(4)), strength)

        x = (x - self.mean) / self.std

        mix_probability = 1.0
        if progress > 0.85:
            mix_probability = max(0.0, (0.98 - progress) / 0.13)

        choice = self.rng.random()
        if choice < 0.52 * mix_probability:
            permutation = torch.randperm(n, device=self.device)
            lam = float(self.rng.beta(1.0, 1.0))
            length = max(1, int(round(32.0 * math.sqrt(1.0 - lam))))

            cx = torch.randint(32, (n, 1, 1), device=self.device)
            cy = torch.randint(32, (n, 1, 1), device=self.device)
            left = (cx - length // 2).clamp(0, 32)
            right = (cx + (length + 1) // 2).clamp(0, 32)
            top = (cy - length // 2).clamp(0, 32)
            bottom = (cy + (length + 1) // 2).clamp(0, 32)

            mask = (
                (self.col >= left)
                & (self.col < right)
                & (self.row >= top)
                & (self.row < bottom)
            )
            x = torch.where(mask.unsqueeze(-1), x[permutation], x)
            area = ((right - left) * (bottom - top)).reshape(n, 1)
            ratio = area.float() / 1024.0
            y = y.lerp(y[permutation], ratio)

        elif choice < 0.67 * mix_probability:
            permutation = torch.randperm(n, device=self.device)
            lam = float(self.rng.beta(0.25, 0.25))
            lam = max(lam, 1.0 - lam)
            x = x.lerp(x[permutation], 1.0 - lam)
            y = y.lerp(y[permutation], 1.0 - lam)

        elif self.rng.random() < 0.90:
            length = int(self.rng.integers(10, 19))
            cx = torch.randint(32, (n, 1, 1), device=self.device)
            cy = torch.randint(32, (n, 1, 1), device=self.device)
            mask = (
                ((self.col - cx).abs() < length // 2)
                & ((self.row - cy).abs() < length // 2)
            )
            x.masked_fill_(mask.unsqueeze(-1), 0.0)

        return x.permute(0, 3, 1, 2), y


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.batch = 256
        self.max_epochs = 340
        self.fit_seconds = 4200.0

    @staticmethod
    @torch.no_grad()
    def _update_ema(ema, model, decay):
        source = list(model.parameters())
        destination = list(ema.parameters())
        torch._foreach_lerp_(destination, source, 1.0 - decay)

        source_buffers = []
        destination_buffers = []
        for a, b in zip(ema.buffers(), model.buffers()):
            if a.is_floating_point():
                destination_buffers.append(a)
                source_buffers.append(b)
            else:
                a.copy_(b)

        if destination_buffers:
            torch._foreach_lerp_(
                destination_buffers, source_buffers, 1.0 - decay
            )

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + self.fit_seconds - 35.0

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        num_classes = len(self.classes)
        n = len(labels)

        if num_classes == 1:
            self.net = None
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device,
        )
        labels = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )

        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 1, 1, 3)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 1, 1, 3)

        targets = F.one_hot(labels, num_classes).float()
        targets.mul_(0.95).add_(0.05 / num_classes)

        augment = _Augmentation(
            images, self.device, rng, self.mean, self.std
        )
        del images

        model = _WideResNet(num_classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _WideResNet(num_classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        model.train()

        decay_params = []
        norm_params = []
        for parameter in model.parameters():
            if parameter.ndim > 1:
                decay_params.append(parameter)
            else:
                norm_params.append(parameter)

        batch = min(self.batch, n)
        base_lr = 0.20 * batch / 256.0

        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 5.0e-4},
                {"params": norm_params, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        steps_per_epoch = (n + batch - 1) // batch
        warmup_steps = max(1, 5 * steps_per_epoch)
        total_steps = self.max_epochs * steps_per_epoch
        step = 0
        ema_updates = 0
        epoch_times = []
        progress = 0.0
        stop = False
        use_amp = cuda
        amp_dtype = torch.bfloat16

        self._sync()
        training_start = time.monotonic()
        last_check = training_start
        last_check_step = 0
        seconds_per_step = None

        for epoch in range(self.max_epochs):
            epoch_start = time.monotonic()
            order = torch.randperm(n, device=self.device)

            for indices in order.split(batch):
                if len(indices) == 1 and n > 1:
                    indices = torch.cat((indices, order[:1]))

                if step > 0 and step % 32 == 0:
                    self._sync()
                    now = time.monotonic()
                    observed = (now - last_check) / (step - last_check_step)

                    if seconds_per_step is None:
                        seconds_per_step = observed
                    else:
                        seconds_per_step = (
                            0.80 * seconds_per_step + 0.20 * observed
                        )

                    last_check = now
                    last_check_step = step

                    if now + max(4.0, 36.0 * seconds_per_step) >= deadline:
                        stop = True
                        break

                    if step >= 3 * steps_per_epoch:
                        available = max(0.0, deadline - now - 6.0)
                        estimated_remaining = int(
                            available / max(seconds_per_step * 1.025, 1e-6)
                        )
                        desired = min(
                            self.max_epochs * steps_per_epoch,
                            step + estimated_remaining,
                        )
                        if step < 5 * steps_per_epoch:
                            total_steps = max(step + 1, desired)
                        else:
                            total_steps = max(
                                step + 1,
                                int(0.90 * total_steps + 0.10 * desired),
                            )

                if step >= total_steps:
                    stop = True
                    break

                if step < warmup_steps:
                    lr = base_lr * (
                        0.05 + 0.95 * (step + 1) / warmup_steps
                    )
                else:
                    remaining = max(1, total_steps - warmup_steps)
                    cosine_progress = min(
                        1.0, (step - warmup_steps) / remaining
                    )
                    lr = base_lr * (
                        0.001
                        + 0.999
                        * 0.5
                        * (1.0 + math.cos(math.pi * cosine_progress))
                    )

                progress = max(
                    progress, min(1.0, step / max(1, total_steps))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x, y = augment(indices, targets, progress)
                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=use_amp,
                ):
                    logits = model(x)
                    loss = F.cross_entropy(logits.float(), y)

                loss.backward()
                optimizer.step()
                step += 1

                if step % 4 == 0 or step == 1:
                    ema_updates += 1
                    ema_decay = min(
                        0.975,
                        (1.0 + ema_updates) / (10.0 + ema_updates),
                    )
                    self._update_ema(ema, model, ema_decay)

            self._sync()
            now = time.monotonic()
            duration = now - epoch_start

            if not stop:
                epoch_times.append(duration)
                if len(epoch_times) >= 3:
                    recent = epoch_times[-8:]
                    estimate = float(np.median(recent))
                    budget = max(0.0, deadline - now - 6.0)
                    affordable = int(
                        budget * steps_per_epoch / max(estimate * 1.02, 1e-6)
                    )
                    desired = min(
                        self.max_epochs * steps_per_epoch,
                        step + affordable,
                    )
                    total_steps = max(
                        step + 1,
                        int(0.75 * total_steps + 0.25 * desired),
                    )

            if stop or now >= deadline or step >= total_steps:
                break

        if step < 4:
            ema.load_state_dict(model.state_dict())

        self.net = ema.eval()
        self.net.requires_grad_(False)

        del optimizer, model, augment, targets, labels
        del decay_params, norm_params

        self._prepare_inference()
        return self

    def _prepare_inference(self):
        device = self.device
        axis = torch.arange(32, device=device)
        shifts = torch.tensor(
            [
                [0, 0],
                [-2, 0],
                [2, 0],
                [0, -2],
                [0, 2],
            ],
            device=device,
            dtype=torch.long,
        )

        def reflect(coords):
            coords = torch.where(coords < 0, -coords, coords)
            return torch.where(coords > 31, 62 - coords, coords)

        rows = reflect(axis[None, :, None] + shifts[:, 0, None, None])
        cols = reflect(axis[None, None, :] + shifts[:, 1, None, None])
        normal = rows * 32 + cols
        flipped = rows * 32 + (31 - cols)

        self._tta_indices = torch.stack(
            (normal, flipped), dim=1
        ).reshape(-1)
        self._tta_weights = torch.tensor(
            [0.30, 0.30, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
            device=device,
            dtype=torch.float32,
        ).view(1, 10, 1)

        self._graph = None

        if device.type == "cuda":
            self.net.to(dtype=torch.bfloat16)
            self._single_input = torch.zeros(
                (1, 32, 32, 3), dtype=torch.uint8, device=device
            )

            with torch.inference_mode():
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    for _ in range(4):
                        self._forward_images(self._single_input)
                torch.cuda.current_stream(device).wait_stream(stream)
                self._sync()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self._single_output = self._forward_images(
                        self._single_input
                    )
                self._graph = graph
                self._graph.replay()
                self._sync()

    def _forward_images(self, images):
        x = images.float().mul_(1.0 / 255.0)
        x = (x - self.mean) / self.std
        x = x.reshape(1, 1024, 3).index_select(1, self._tta_indices)
        x = x.reshape(10, 32, 32, 3).permute(0, 3, 1, 2)

        if self.device.type == "cuda":
            x = x.to(torch.bfloat16)

        logits = self.net(x).float().reshape(1, 10, -1)
        logits = (logits * self._tta_weights).sum(dim=1)
        return logits.argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]

        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.net is None:
            return np.full(n, self.classes[0], dtype=self.classes.dtype)

        X = np.ascontiguousarray(X, dtype=np.uint8)

        if n == 1 and self._graph is not None:
            self._single_input.copy_(torch.from_numpy(X))
            self._graph.replay()
            index = int(self._single_output.item())
            return self.classes[index:index + 1].copy()

        images = torch.as_tensor(
            X, dtype=torch.uint8, device=self.device
        )
        indices = torch.empty(n, dtype=torch.long, device=self.device)

        # Every image uses the same fixed-shape, ten-view inference path.
        # Copy each graph result before the next replay overwrites it.
        if self._graph is not None:
            for i in range(n):
                self._single_input.copy_(images[i:i + 1])
                self._graph.replay()
                indices[i:i + 1].copy_(self._single_output)
        else:
            for i in range(n):
                indices[i:i + 1].copy_(
                    self._forward_images(images[i:i + 1])
                )

        return self.classes[indices.cpu().numpy()]
