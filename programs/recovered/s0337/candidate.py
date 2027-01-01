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
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        s = x.mean(dim=(2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * (2.0 * torch.sigmoid(s))[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop, use_se):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(
            cin, cout, 3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.se = _SE(cout) if use_se else nn.Identity()
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride=stride, bias=False)
            if stride != 1 or cin != cout
            else None
        )
        self.drop = drop

    def forward(self, x):
        h = F.silu(self.bn1(x))
        shortcut = x if self.shortcut is None else self.shortcut(h)
        h = self.conv1(h)
        h = self.conv2(F.silu(self.bn2(h)))
        h = self.se(h)
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (h.shape[0], 1, 1, 1), device=h.device
            ).lt(keep)
            h = h * mask.to(h.dtype) / keep
        return shortcut + h


class _WideResNet(nn.Module):
    def __init__(self, classes, width=6, blocks=4):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        layers = []
        cin = 32
        total = 3 * blocks
        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(blocks):
                stride = 2 if stage > 0 and j == 0 else 1
                drop = 0.08 * len(layers) / (total - 1)
                layers.append(
                    _Block(cin, cout, stride, drop, stage > 0)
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
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = F.silu(self.bn(x))
        return self.head(x.mean(dim=(2, 3)))


class _Augment:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.invstd = std.reciprocal()
        axis = torch.arange(32, dtype=torch.float32, device=device)
        self.row = axis.view(1, 32, 1)
        self.col = axis.view(1, 1, 32)
        self.x = self.col - 15.5
        self.y = self.row - 15.5
        self.gray_w = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 3, 1, 1)

    def spatial(self, x, strength):
        n = x.shape[0]
        device = self.device
        r = torch.rand((9, n, 1, 1), device=device)
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (r[1] * 9.0).floor() - 4.0
        dy = (r[2] * 9.0).floor() - 4.0
        op = (r[3] * 8.0).long()
        magnitude = (0.35 + 0.65 * r[4]) * strength
        sign = torch.where(r[5] < 0.5, -1.0, 1.0)
        magnitude = magnitude * sign

        angle = (op == 0) * magnitude * (math.pi / 9.0)
        shear_x = (op == 1) * magnitude * 0.24
        shear_y = (op == 2) * magnitude * 0.24
        dx = dx + (op == 3) * magnitude * 4.0
        dy = dy + (op == 4) * magnitude * 4.0
        scale = 1.0 + (op == 5) * magnitude * 0.13
        c = angle.cos() * scale
        s = angle.sin() * scale

        xx = self.x * flip
        yy = self.y
        gx = (c * xx + (shear_x - s) * yy + dx) / 16.0
        gy = ((s + shear_y) * xx + c * yy + dy) / 16.0
        grid = torch.stack((gx, gy), dim=-1)
        return F.grid_sample(
            x,
            grid,
            mode="nearest",
            padding_mode="reflection",
            align_corners=False,
        )

    def color(self, x, strength):
        n = x.shape[0]
        device = self.device
        r = torch.rand((5, n, 1, 1, 1), device=device)
        op = (r[0] * 12).long()
        mag = (0.25 + 0.75 * r[1]) * strength
        signed = mag * torch.where(r[2] < 0.5, -1.0, 1.0)
        gray = (x * self.gray_w).sum(dim=1, keepdim=True)
        avg = gray.mean(dim=(2, 3), keepdim=True)

        brightness = 1.0 + (op == 0) * signed * 0.65
        contrast = 1.0 + (op == 1) * signed * 0.75
        saturation = 1.0 + (op == 2) * signed * 0.9
        x = gray + (x - gray) * saturation
        x = avg + (x - avg) * contrast
        x = x * brightness

        lo = x.amin(dim=(2, 3), keepdim=True)
        hi = x.amax(dim=(2, 3), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(1.0 / 255.0)
        x = torch.where(
            (op == 3) & (hi > lo), x + mag * (auto - x), x
        )

        threshold = 1.0 - 0.52 * mag
        x = torch.where((op == 4) & (x > threshold), 1.0 - x, x)

        levels = torch.exp2(8.0 - (mag * 4.0).round())
        poster = (x * 255.0 / (256.0 / levels)).floor() * (
            256.0 / levels / 255.0
        )
        x = torch.where(op == 5, poster, x)

        smooth = F.avg_pool2d(
            x, kernel_size=3, stride=1, padding=1, count_include_pad=False
        )
        x = torch.where(
            op == 6, x + signed * 0.9 * (x - smooth), x
        )
        x = torch.where(op == 7, x + mag * (gray - x), x)
        x = torch.where(
            op == 8, x + signed * 0.15, x
        )
        return x.clamp_(0.0, 1.0)

    def rectangle(self, n, side):
        centers = torch.randint(
            0, 32, (2, n, 1, 1), device=self.device
        )
        y0 = centers[0] - side // 2
        x0 = centers[1] - side // 2
        return (
            (self.row >= y0)
            & (self.row < y0 + side)
            & (self.col >= x0)
            & (self.col < x0 + side)
        )

    def __call__(self, images, targets, rng, strength, mix_probability):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = self.spatial(x, strength)
        x = self.color(x, strength)
        x = (x - self.mean) * self.invstd

        choice = rng.random()
        if choice < mix_probability * 0.82:
            perm = torch.randperm(n, device=self.device)
            side = int(32.0 * math.sqrt(rng.random()) + 0.5)
            mask = self.rectangle(n, side)
            lam = mask.float().mean(dim=(1, 2)).unsqueeze(1)
            x = torch.where(mask.unsqueeze(1), x[perm], x)
            targets = targets + lam * (targets[perm] - targets)
        elif choice < mix_probability:
            perm = torch.randperm(n, device=self.device)
            lam = float(rng.beta(0.2, 0.2))
            x = x.lerp(x[perm], lam)
            targets = targets.lerp(targets[perm], lam)
        else:
            side = int(8 + 8 * strength + 0.5)
            mask = self.rectangle(n, side)
            active = torch.rand(
                (n, 1, 1), device=self.device
            ) < (0.55 + 0.35 * strength)
            x = x.masked_fill((mask & active).unsqueeze(1), 0.0)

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

    def _make_model(self):
        return _WideResNet(self.nclasses).to(
            device=self.device, memory_format=torch.channels_last
        )

    @staticmethod
    def _ema_values(model):
        return [
            v.detach()
            for v in model.state_dict().values()
            if v.is_floating_point()
        ]

    def _train_model(
        self, images, targets, rng, deadline, first, start
    ):
        device = self.device
        cuda = device.type == "cuda"
        batch = 256 if cuda else min(64, len(images))
        batch = min(batch, len(images))
        n = len(images)
        steps = (n + batch - 1) // batch
        model = self._make_model().train()
        ema = self._make_model().eval()
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        source_values = self._ema_values(model)
        ema_values = self._ema_values(ema)

        decay, no_decay = [], []
        for p in model.parameters():
            if p.ndim > 1:
                decay.append(p)
            else:
                no_decay.append(p)

        peak_lr = 0.1 * batch / 128.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=peak_lr,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )
        aug = _Augment(device, self.mean, self.std)
        epoch = 0
        update = 0
        max_epochs = 400 if cuda else 200
        planned = 300.0 if cuda else 200.0
        model_start = time.monotonic()
        previous = model_start
        epoch_seconds = None
        progress = 0.0
        split_budget = False
        model_deadline = deadline
        warmup_epochs = 5.0
        last_ema_update = 0

        while epoch < max_epochs and progress < 1.0:
            now = time.monotonic()
            if now >= model_deadline:
                break
            order = torch.randperm(n, device=device)
            if n % batch:
                order = torch.cat(
                    (order, order[: batch - n % batch])
                )

            if epoch_seconds is not None and epoch >= 3:
                remaining = max(0.0, model_deadline - now)
                available = remaining / max(epoch_seconds, 1e-5)
                planned = min(float(max_epochs), epoch + available * 0.985)
                planned = max(epoch + 1.0, planned)

            delta = (1.0 - progress) / max(1.0, planned - epoch)
            epoch_fraction = min(1.0, progress + 0.5 * delta)
            tail = min(1.0, max(0.0, (epoch_fraction - 0.80) / 0.18))
            strength = 1.0 - 0.60 * tail
            mix_probability = 0.56 * (1.0 - tail)
            smooth = 0.08 - 0.04 * tail
            finished = True

            for j, indices in enumerate(order.split(batch)):
                if j % 16 == 0:
                    if cuda and j > 0:
                        torch.cuda.current_stream().synchronize()
                    if time.monotonic() >= model_deadline:
                        finished = False
                        break

                fraction = min(1.0, progress + delta * j / steps)
                warm = min(
                    1.0, (epoch + (j + 1.0) / steps) / warmup_epochs
                )
                warm_fraction = min(0.10, warmup_epochs / max(planned, 1.0))
                cosine_t = min(
                    1.0,
                    max(
                        0.0,
                        (fraction - warm_fraction) / (1.0 - warm_fraction),
                    ),
                )
                lr = peak_lr * (0.04 + 0.96 * warm) * (
                    0.001 + 0.999 * (0.5 + 0.5 * math.cos(math.pi * cosine_t))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x, y = aug(
                    images[indices],
                    targets[indices],
                    rng,
                    strength,
                    mix_probability,
                )
                y = y * (1.0 - smooth) + smooth / self.nclasses
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=cuda,
                ):
                    scores = model(x)
                    loss = F.cross_entropy(scores, y)
                loss.backward()
                optimizer.step()
                update += 1

                if update % 4 == 0:
                    span = min(
                        2.5 * steps,
                        max(1.0, update * 0.12),
                    )
                    alpha = 1.0 - math.exp(
                        -(update - last_ema_update) / span
                    )
                    torch._foreach_lerp_(ema_values, source_values, alpha)
                    last_ema_update = update

            if cuda:
                torch.cuda.synchronize()
            now = time.monotonic()
            if not finished:
                break
            duration = now - previous
            previous = now
            epoch += 1
            progress = min(1.0, progress + delta)

            if epoch == 1:
                epoch_seconds = duration
            elif epoch == 2:
                epoch_seconds = duration
            else:
                epoch_seconds = 0.82 * epoch_seconds + 0.18 * duration

            if epoch == 4 and first and cuda:
                available_epochs = (deadline - now) / max(
                    epoch_seconds, 1e-5
                )
                if available_epochs >= 490.0:
                    split_budget = True
                    model_deadline = now + 0.505 * (deadline - now)
                    max_epochs = 360

            if planned - epoch < 0.5:
                break
            if epoch_seconds is not None:
                if model_deadline - now < 0.55 * epoch_seconds:
                    break

        if update > last_ema_update:
            alpha = 1.0 - math.exp(
                -(update - last_ema_update)
                / max(1.0, min(2.5 * steps, update * 0.12))
            )
            torch._foreach_lerp_(ema_values, source_values, alpha)

        if update < 8:
            ema.load_state_dict(model.state_dict())

        ema.eval()
        return ema, split_budget, epoch_seconds

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4120.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.nclasses = len(self.classes)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device,
        )
        labels = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )
        targets = F.one_hot(labels, self.nclasses).float()

        sums = torch.zeros(3, dtype=torch.float64, device=self.device)
        sums2 = torch.zeros_like(sums)
        for part in images.split(2048):
            values = part.float().mul_(1.0 / 255.0)
            sums += values.sum(dim=(0, 1, 2), dtype=torch.float64)
            sums2 += values.square().sum(
                dim=(0, 1, 2), dtype=torch.float64
            )
        count = len(images) * 32 * 32
        mean = sums / count
        std = (sums2 / count - mean.square()).clamp_min(1e-8).sqrt()
        self.mean = mean.float().view(1, 3, 1, 1)
        self.std = std.float().view(1, 3, 1, 1)

        model, split_budget, epoch_seconds = self._train_model(
            images, targets, rng, deadline, True, start
        )
        self.models.append(model)

        if (
            split_budget
            and epoch_seconds is not None
            and deadline - time.monotonic() > 140.0 * epoch_seconds
        ):
            second, _, _ = self._train_model(
                images, targets, rng, deadline, False, start
            )
            self.models.append(second)

        del images, labels, targets
        if self.device.type == "cuda":
            for model in self.models:
                model.to(dtype=torch.bfloat16)
            torch.cuda.synchronize()
            self._prepare_graph()
        return self

    def _infer(self, images):
        x = images.permute(0, 3, 1, 2).float().mul(1.0 / 255.0)
        x = (x - self.mean) / self.std
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        crops = torch.cat(
            (
                x,
                padded[:, :, :32, 2:34],
                padded[:, :, 4:36, 2:34],
                padded[:, :, 2:34, :32],
                padded[:, :, 2:34, 4:36],
            ),
            dim=0,
        )
        views = torch.cat((crops, crops.flip(3)), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)
        if self.device.type == "cuda":
            views = views.to(torch.bfloat16)
        result = None
        n = images.shape[0]
        for model in self.models:
            logits = model(views).float().reshape(2, 5, n, self.nclasses)
            logits = logits.mean(dim=0)
            combined = logits[0] * 0.60 + logits[1:].sum(dim=0) * 0.10
            result = combined if result is None else result + combined
        return result.argmax(dim=1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._infer(self._graph_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._graph_output = self._infer(self._graph_input)
        self._graph = graph
        self._graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if self._graph is not None:
            if n == 1:
                self._graph_input.copy_(
                    torch.from_numpy(np.ascontiguousarray(X))
                )
                self._graph.replay()
                return self.classes[self._graph_output.cpu().numpy()]

            outputs = torch.empty(n, dtype=torch.long, device=self.device)
            for offset in range(0, n, 256):
                part = torch.as_tensor(
                    np.ascontiguousarray(X[offset:offset + 256]),
                    dtype=torch.uint8,
                    device=self.device,
                )
                for j in range(len(part)):
                    self._graph_input.copy_(part[j:j + 1])
                    self._graph.replay()
                    outputs[offset + j:offset + j + 1].copy_(
                        self._graph_output
                    )
            return self.classes[outputs.cpu().numpy()]

        outputs = []
        for i in range(n):
            image = torch.as_tensor(
                np.ascontiguousarray(X[i:i + 1]),
                dtype=torch.uint8,
                device=self.device,
            )
            outputs.append(self._infer(image))
        return self.classes[torch.cat(outputs).cpu().numpy()]
