import math
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.drop = drop

    def forward(self, x):
        z = F.silu(self.bn1(x))
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) < keep
            z = z * mask.to(z.dtype) / keep
        return residual + z


class _WideResNet(nn.Module):
    def __init__(self, classes, width=8, depth=4, drop=0.08):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        blocks = []
        cin = 16
        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                rate = drop * len(blocks) / max(1, 3 * depth - 1)
                blocks.append(_WideBlock(cin, cout, stride, rate))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = F.silu(self.bn(x))
        x = x.mean(dim=(2, 3))
        return self.fc(x)


class _Augmentation:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.std = std
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.x = axis.view(1, 1, 32)
        self.y = axis.view(1, 32, 1)
        self.cx = self.x - 15.5
        self.cy = self.y - 15.5
        self.gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 3, 1, 1)

    def geometry(self, x, strength):
        n = x.shape[0]
        r = torch.rand((8, n, 1, 1), device=self.device)
        dx = torch.floor(r[0] * 9.0) - 4.0
        dy = torch.floor(r[1] * 9.0) - 4.0
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = r[3]
        magnitude = (0.55 + 0.9 * r[4]) * strength
        sign = torch.where(r[5] < 0.5, -1.0, 1.0)
        magnitude = magnitude * sign

        angle = torch.where(
            op < 0.17, magnitude * (math.pi / 17.0), 0.0
        )
        shear_x = torch.where(
            (op >= 0.17) & (op < 0.28), magnitude * 0.15, 0.0
        )
        shear_y = torch.where(
            (op >= 0.28) & (op < 0.39), magnitude * 0.15, 0.0
        )
        dx = dx + torch.where(
            (op >= 0.39) & (op < 0.48),
            torch.round(magnitude * 4.0), 0.0
        )
        dy = dy + torch.where(
            (op >= 0.48) & (op < 0.57),
            torch.round(magnitude * 4.0), 0.0
        )
        cosine = torch.cos(angle)
        sine = torch.sin(angle)
        gx = (
            cosine * self.cx * flip
            + (shear_x - sine) * self.cy
            + dx
        )
        gy = (
            (sine + shear_y) * self.cx * flip
            + cosine * self.cy
            + dy
        )
        grid = torch.stack((gx, gy), dim=-1) * (1.0 / 15.5)
        return F.grid_sample(
            x, grid, mode="bilinear", padding_mode="reflection",
            align_corners=True
        )

    def color(self, x, strength):
        n = x.shape[0]
        r = torch.rand((5, n, 1, 1, 1), device=self.device)
        op = r[0]
        sign = torch.where(r[1] < 0.5, -1.0, 1.0)
        amount = (0.18 + 0.24 * r[2]) * sign * strength
        gray = (x * self.gray_weights).sum(1, keepdim=True)
        center = gray.mean((2, 3), keepdim=True)

        brightness = torch.where(op < 0.14, amount, 0.0)
        contrast = torch.where(
            (op >= 0.14) & (op < 0.29), amount, 0.0
        )
        saturation = torch.where(
            (op >= 0.29) & (op < 0.45), amount * 1.4, 0.0
        )

        z = x * (1.0 + brightness)
        z = z + contrast * (x - center)
        z = z + saturation * (x - gray)

        low = x.amin((2, 3), keepdim=True)
        high = x.amax((2, 3), keepdim=True)
        stretched = (x - low) / (high - low).clamp_min(0.08)
        z = torch.where(
            (op >= 0.45) & (op < 0.55),
            x + strength * (stretched - x), z
        )

        threshold = 0.58 + 0.25 * r[3]
        solar = torch.where(x >= threshold, 1.0 - x, x)
        z = torch.where(
            (op >= 0.55) & (op < 0.61), solar, z
        )

        levels = torch.where(r[4] < 0.5, 31.0, 15.0)
        poster = torch.round(x * levels) / levels
        z = torch.where(
            (op >= 0.61) & (op < 0.68), poster, z
        )

        blur = F.avg_pool2d(
            x, kernel_size=3, stride=1, padding=1,
            count_include_pad=False
        )
        sharp = x + 2.0 * amount * (x - blur)
        z = torch.where(
            (op >= 0.68) & (op < 0.79), sharp, z
        )

        z = torch.where(
            (op >= 0.79) & (op < 0.82),
            x + 0.85 * strength * (gray - x), z
        )
        return z.clamp_(0.0, 1.0)

    def cutout(self, x, size, probability):
        n = x.shape[0]
        r = torch.rand((3, n, 1, 1), device=self.device)
        cx = torch.floor(r[0] * 32.0)
        cy = torch.floor(r[1] * 32.0)
        mask = (
            ((self.x - cx).abs() < size * 0.5)
            & ((self.y - cy).abs() < size * 0.5)
            & (r[2] < probability)
        )
        return x.masked_fill_(mask.unsqueeze(1), 0.0)

    def __call__(self, images, targets, rng, progress):
        strength = min(1.0, 0.65 + 3.5 * progress)
        tail = min(1.0, max(0.0, (1.0 - progress) / 0.12))
        strength *= 0.75 + 0.25 * tail

        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = self.geometry(x, strength)
        x = self.color(x, strength)
        x = (x - self.mean) / self.std

        choice = rng.random()
        if choice < 0.46 * tail:
            lam = rng.beta(1.0, 1.0)
            side = 32.0 * math.sqrt(1.0 - lam)
            n = x.shape[0]
            centers = torch.randint(
                0, 32, (2, n, 1, 1), device=self.device
            )
            mask = (
                ((self.x - centers[0]).abs() < side * 0.5)
                & ((self.y - centers[1]).abs() < side * 0.5)
            )
            ratio = mask.float().mean((1, 2)).unsqueeze(1)
            x = torch.where(mask.unsqueeze(1), x.flip(0), x)
            targets = torch.lerp(targets, targets.flip(0), ratio)
        elif choice < 0.60 * tail:
            lam = rng.beta(0.25, 0.25)
            lam = min(lam, 1.0 - lam)
            x = torch.lerp(x, x.flip(0), lam)
            targets = torch.lerp(targets, targets.flip(0), lam)
            if rng.random() < 0.4:
                x = self.cutout(x, 9, 0.6)
        else:
            x = self.cutout(x, 13, 0.85)

        return x.contiguous(memory_format=torch.channels_last), targets


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _new_model(self, width, depth, drop):
        return _WideResNet(
            len(self.classes), width=width, depth=depth, drop=drop
        ).to(device=self.device, memory_format=torch.channels_last)

    def _train_model(
        self, images, targets, augment, seed, start, deadline,
        width, depth, drop, first
    ):
        device = self.device
        cuda = device.type == "cuda"
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        batch = 256 if cuda else 64
        count = len(images)
        steps = (count + batch - 1) // batch

        net = self._new_model(width, depth, drop)
        net.train()
        ema = self._new_model(width, depth, drop)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        source = [
            t.detach() for t in net.state_dict().values()
            if t.is_floating_point()
        ]
        averaged = [
            t.detach() for t in ema.state_dict().values()
            if t.is_floating_point()
        ]

        max_lr = 0.16 * batch / 256.0
        optimizer = torch.optim.SGD(
            net.parameters(), lr=max_lr, momentum=0.9,
            weight_decay=5e-4, nesterov=True, fused=cuda
        )

        static_x = torch.empty(
            (batch, 3, 32, 32), device=device,
            memory_format=torch.channels_last
        )
        static_y = torch.empty(
            (batch, len(self.classes)), device=device
        )
        train_graph = None

        def forward_backward():
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16,
                enabled=cuda, cache_enabled=False
            ):
                logits = net(static_x)
                loss = F.cross_entropy(logits.float(), static_y)
            loss.backward()

        model_start = time.monotonic()
        model_deadline = deadline
        planned_epochs = 380 if first else 300
        split_budget = False
        progress = 0.0
        completed = 0
        epoch_times = []
        epoch = 0

        while progress < 1.0:
            epoch_start = time.monotonic()
            if epoch_start >= model_deadline:
                break

            order = torch.randperm(count, device=device)
            missing = steps * batch - count
            if missing:
                extra = torch.randint(count, (missing,), device=device)
                order = torch.cat((order, extra))
            order = order.view(steps, batch)

            if epoch_times:
                epoch_estimate = float(np.median(epoch_times[-6:]))
            else:
                epoch_estimate = 0.0

            remaining = max(0.01, model_deadline - epoch_start)
            increment = max(
                1.0 / planned_epochs,
                (1.0 - progress) * epoch_estimate / remaining
            )
            increment = min(increment, 1.0 - progress)

            for j in range(steps):
                p = min(1.0, progress + increment * j / steps)
                warmup = min(1.0, (completed + 1) / (5.0 * steps))
                cosine_p = max(
                    0.0, (p - 5.0 / planned_epochs)
                    / (1.0 - 5.0 / planned_epochs)
                )
                lr = max_lr * (
                    0.002 + 0.998 * 0.5
                    * (1.0 + math.cos(math.pi * cosine_p))
                )
                optimizer.param_groups[0]["lr"] = lr * (
                    0.08 + 0.92 * warmup
                )

                idx = order[j]
                x, y = augment(images[idx], targets[idx], rng, p)
                static_x.copy_(x)
                static_y.copy_(y)

                if cuda and completed >= 5:
                    if train_graph is None:
                        optimizer.zero_grad(set_to_none=True)
                        train_graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(
                            train_graph, stream=torch.cuda.current_stream()
                        ):
                            forward_backward()
                    train_graph.replay()
                else:
                    optimizer.zero_grad(set_to_none=True)
                    forward_backward()

                optimizer.step()
                completed += 1

                if completed % 4 == 0:
                    decay = min(
                        0.995, (1.0 + completed) / (10.0 + completed)
                    )
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            averaged, source, 1.0 - decay ** 4
                        )

                if j % 32 == 31:
                    if time.monotonic() >= model_deadline - 2.0:
                        self._sync()
                        if time.monotonic() >= model_deadline - 2.0:
                            break

            self._sync()
            now = time.monotonic()
            epoch_times.append(now - epoch_start)
            epoch += 1
            progress = min(1.0, progress + increment)

            if first and epoch == 5:
                typical = float(np.median(epoch_times[1:]))
                capacity = (deadline - now) / max(typical, 0.001)
                if capacity >= 555:
                    split_budget = True
                    model_deadline = now + 0.50 * (deadline - now)
                    planned_epochs = min(
                        360, max(260, int(capacity * 0.48))
                    )
                else:
                    planned_epochs = min(
                        440, max(100, int(capacity * 0.98) + epoch)
                    )
            elif not first and epoch == 4:
                typical = float(np.median(epoch_times[1:]))
                capacity = (deadline - now) / max(typical, 0.001)
                planned_epochs = min(
                    400, max(90, int(capacity * 0.98) + epoch)
                )

            if now >= model_deadline - 2.0:
                break
            if progress >= 1.0 - 1e-8:
                break

        if completed < 100:
            ema.load_state_dict(net.state_dict())

        ema.eval()
        del train_graph, optimizer, net, source, averaged
        del static_x, static_y

        average_time = (
            float(np.median(epoch_times[-5:])) if epoch_times else 1e9
        )
        return ema, split_budget, average_time

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4070.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8,
            device=self.device
        )
        labels = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )
        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

        if len(self.classes) == 1:
            return self

        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408],
            device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761],
            device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)

        targets = F.one_hot(
            labels, num_classes=len(self.classes)
        ).float()
        smoothing = 0.075
        targets.mul_(1.0 - smoothing).add_(
            smoothing / len(self.classes)
        )
        augment = _Augmentation(self.device, self.mean, self.std)

        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            context = torch.cuda.stream(stream)
        else:
            context = torch.enable_grad()

        with context:
            model, split, typical = self._train_model(
                images, targets, augment, int(seed), start, deadline,
                width=8 if cuda else 2, depth=4, drop=0.08, first=True
            )
            self.models.append(model)

            remaining = deadline - time.monotonic()
            if cuda and (
                (split and remaining > typical * 100)
                or remaining > typical * 210
            ):
                second, _, _ = self._train_model(
                    images, targets, augment, int(seed) + 104729,
                    start, deadline, width=8, depth=4,
                    drop=0.11, first=False
                )
                self.models.append(second)

            for model in self.models:
                model.eval()
                model.requires_grad_(False)
                if cuda:
                    model.to(dtype=torch.bfloat16)

            self._prepare_inference()

        self._sync()
        return self

    def _views(self, x):
        x = x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) / self.std
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        crops = torch.cat(
            (
                x,
                padded[:, :, 0:32, 2:34],
                padded[:, :, 4:36, 2:34],
                padded[:, :, 2:34, 0:32],
                padded[:, :, 2:34, 4:36],
            ),
            dim=0
        )
        views = torch.cat((crops, crops.flip(3)), dim=0)
        if self.device.type == "cuda":
            views = views.to(dtype=torch.bfloat16)
        return views.contiguous(memory_format=torch.channels_last)

    def _infer(self, x):
        n = x.shape[0]
        views = self._views(x)
        total = None
        for model in self.models:
            logits = model(views).float().reshape(2, 5, n, -1)
            logits = logits.mean(dim=0)
            scores = 0.50 * logits[0] + 0.125 * logits[1:].sum(dim=0)
            total = scores if total is None else total + scores
        return total.argmax(dim=1)

    @torch.no_grad()
    def _prepare_inference(self):
        if self.device.type != "cuda":
            return
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        for _ in range(5):
            self._infer(self._graph_input)
        self._sync()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            self._graph, stream=torch.cuda.current_stream()
        ):
            self._graph_output = self._infer(self._graph_input)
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
        if len(self.classes) == 1:
            return np.full(n, self.classes[0], dtype=self.classes.dtype)

        if self._graph is not None:
            if n == 1:
                self._graph_input.copy_(
                    torch.from_numpy(np.ascontiguousarray(X)),
                    non_blocking=True
                )
                self._graph.replay()
                return self.classes[self._graph_output.cpu().numpy()]

            outputs = []
            for begin in range(0, n, 256):
                chunk = torch.as_tensor(
                    np.ascontiguousarray(X[begin:begin + 256]),
                    dtype=torch.uint8, device=self.device
                )
                result = torch.empty(
                    len(chunk), dtype=torch.long, device=self.device
                )
                for i in range(len(chunk)):
                    self._graph_input.copy_(chunk[i:i + 1])
                    self._graph.replay()
                    result[i:i + 1].copy_(self._graph_output)
                outputs.append(result.cpu().numpy())
            return self.classes[np.concatenate(outputs)]

        outputs = []
        for i in range(0, n, 32):
            chunk = torch.as_tensor(
                np.ascontiguousarray(X[i:i + 32]),
                dtype=torch.uint8, device=self.device
            )
            outputs.append(self._infer(chunk).cpu().numpy())
        return self.classes[np.concatenate(outputs)]
