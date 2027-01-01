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
        return x * (2.0 * torch.sigmoid(s))[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.se = _SE(cout)
        self.drop = drop

        if stride != 1 or cin != cout:
            layers = []
            if stride != 1:
                layers.append(nn.AvgPool2d(2, 2))
            layers.append(nn.Conv2d(cin, cout, 1, bias=False))
            self.shortcut = nn.Sequential(*layers)
        else:
            self.shortcut = None

    def forward(self, x):
        z = F.silu(self.bn1(x))
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        z = self.se(z)
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ).lt(keep)
            z = z * mask.to(z.dtype) / keep
        return residual + z


class _Network(nn.Module):
    def __init__(self, nclasses, variant):
        super().__init__()

        if variant == 0:
            widths = (64, 160, 320, 640)
            depths = (2, 3, 5, 2)
            drop = 0.10
        elif variant == 1:
            widths = (64, 160, 320, 640)
            depths = (2, 4, 4, 2)
            drop = 0.12
        else:
            widths = (64, 128, 320, 640)
            depths = (3, 4, 5, 2)
            drop = 0.10

        self.stem = nn.Conv2d(3, widths[0], 3, 1, 1, bias=False)
        blocks = []
        cin = widths[0]
        total = sum(depths)
        index = 0

        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                blocks.append(
                    _Block(cin, width, stride, drop * index / (total - 1))
                )
                cin = width
                index += 1

        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, nclasses)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

        for m in self.modules():
            if isinstance(m, _SE):
                nn.init.kaiming_uniform_(m.reduce.weight, a=math.sqrt(5))

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = F.silu(self.bn(x))
        x = x.mean((2, 3))
        return self.fc(x)


class _Augment:
    def __init__(self, device, batch, mean, std, variant):
        self.device = device
        self.batch = batch
        self.mean = mean
        self.std = std
        self.variant = variant

        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.xx = axis.view(1, 1, 32)
        self.yy = axis.view(1, 32, 1)
        self.x = self.xx - 15.5
        self.y = self.yy - 15.5
        self.index = torch.arange(batch, device=device)[:, None, None]
        self.gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 1, 1, 3)

    def random(self, count):
        return torch.rand(
            (count, self.batch, 1, 1), device=self.device
        )

    def __call__(self, images, labels, strength):
        n = self.batch
        r = self.random(32)

        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = torch.floor(r[1] * 9.0) - 4.0
        dy = torch.floor(r[2] * 9.0) - 4.0

        geometric = r[3] < (0.48 * strength)
        operation = torch.floor(r[4] * 5.0)
        intensity = (0.35 + 0.65 * r[5]) * strength
        sign = torch.where(r[6] < 0.5, -1.0, 1.0)
        magnitude = intensity * sign

        angle = torch.where(
            geometric & (operation == 0),
            magnitude * 0.40,
            0.0,
        )
        shear_x = torch.where(
            geometric & (operation == 1),
            magnitude * 0.27,
            0.0,
        )
        shear_y = torch.where(
            geometric & (operation == 2),
            magnitude * 0.27,
            0.0,
        )
        dx = dx + torch.where(
            geometric & (operation == 3), magnitude * 7.0, 0.0
        )
        dy = dy + torch.where(
            geometric & (operation == 4), magnitude * 7.0, 0.0
        )

        cosine = torch.cos(angle)
        sine = torch.sin(angle)
        px = self.x * flip
        py = self.y

        col = torch.round(
            cosine * px + (shear_x - sine) * py + 15.5 + dx
        )
        row = torch.round(
            (shear_y + sine) * px + cosine * py + 15.5 + dy
        )

        col = 31.0 - torch.abs(torch.remainder(col, 62.0) - 31.0)
        row = 31.0 - torch.abs(torch.remainder(row, 62.0) - 31.0)

        x = images[self.index, row.long(), col.long()].float()
        x = x * (1.0 / 255.0)

        op = torch.floor(r[7] * 10.0).unsqueeze(-1)
        active = (r[8] < (0.85 * strength)).unsqueeze(-1)
        mag = ((0.25 + 0.75 * r[9]) * strength).unsqueeze(-1)
        signed = torch.where(r[10] < 0.5, -1.0, 1.0).unsqueeze(-1) * mag

        gray = (x * self.gray_weights).sum(-1, keepdim=True)
        average = gray.mean((1, 2), keepdim=True)

        x = torch.where(
            active & (op == 0), x * (1.0 + 0.65 * signed), x
        )
        x = torch.where(
            active & (op == 1),
            average + (x - average) * (1.0 + 0.75 * signed),
            x,
        )
        x = torch.where(
            active & (op == 2),
            gray + (x - gray) * (1.0 + 0.85 * signed),
            x,
        )

        low = x.amin((1, 2), keepdim=True)
        high = x.amax((1, 2), keepdim=True)
        contrast = (x - low) / (high - low).clamp_min(0.02)
        x = torch.where(active & (op == 3), contrast, x)

        threshold = 1.0 - 0.65 * mag
        solar = torch.where(x >= threshold, 1.0 - x, x)
        x = torch.where(active & (op == 4), solar, x)

        levels = torch.where(mag > 0.65, 16.0, 32.0)
        poster = torch.floor(x * levels) / levels
        x = torch.where(active & (op == 5), poster, x)

        blurred = F.avg_pool2d(
            x.permute(0, 3, 1, 2),
            kernel_size=3,
            stride=1,
            padding=1,
            count_include_pad=False,
        ).permute(0, 2, 3, 1)

        x = torch.where(
            active & (op == 6),
            x + signed * 1.25 * (x - blurred),
            x,
        )
        x = torch.where(
            active & (op == 7),
            x + 0.22 * signed,
            x,
        )
        x = torch.where(
            active & (op == 8),
            x + mag * 0.75 * (gray - x),
            x,
        )
        x = x.clamp_(0.0, 1.0)

        brightness = (r[11] - 0.5).unsqueeze(-1)
        saturation = (r[12] - 0.5).unsqueeze(-1)
        x = x * (1.0 + 0.15 * strength * brightness)
        x = x + (x - gray) * (0.20 * strength * saturation)
        x = (x - self.mean) / self.std

        mix_probability = 0.52 if self.variant != 1 else 0.60
        is_cutmix = r[13] < mix_probability * strength
        is_mixup = (
            (r[13] >= mix_probability * strength)
            & (r[13] < (mix_probability + 0.12) * strength)
        )

        side = torch.sqrt(r[14]) * 32.0
        cx = torch.floor(r[15] * 32.0)
        cy = torch.floor(r[16] * 32.0)
        region = (
            (torch.abs(self.xx - cx) < side * 0.5)
            & (torch.abs(self.yy - cy) < side * 0.5)
            & is_cutmix
        )
        area = region.float().mean((1, 2))

        other = x.flip(0)
        x = torch.where(region.unsqueeze(-1), other, x)

        a = r[17].clamp_min(1e-6).pow(4.0)
        b = r[18].clamp_min(1e-6).pow(4.0)
        mix_weight = torch.minimum(a, b) / (a + b).clamp_min(1e-20)
        mix_weight = mix_weight * is_mixup
        x = torch.lerp(x, other, mix_weight.unsqueeze(-1))

        weight = (area + mix_weight.reshape(n)).unsqueeze(1)
        targets = torch.lerp(labels, labels.flip(0), weight)

        erase = (
            (r[19] < 0.78 * strength)
            & ~is_cutmix
            & ~is_mixup
        )
        erase_side = 10.0 + r[20] * 10.0
        ex = torch.floor(r[21] * 32.0)
        ey = torch.floor(r[22] * 32.0)
        erased = (
            (torch.abs(self.xx - ex) < erase_side * 0.5)
            & (torch.abs(self.yy - ey) < erase_side * 0.5)
            & erase
        )
        x = x.masked_fill(erased.unsqueeze(-1), 0.0)

        return x.permute(0, 3, 1, 2), targets


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self._prediction_graph = None

    def _new_model(self, variant):
        return _Network(len(self.classes), variant).to(
            device=self.device, memory_format=torch.channels_last
        )

    @staticmethod
    def _optimizer(model, lr):
        decay = []
        no_decay = []
        for p in model.parameters():
            if p.ndim > 1:
                decay.append(p)
            else:
                no_decay.append(p)

        return torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr,
            momentum=0.9,
            nesterov=True,
            fused=next(model.parameters()).is_cuda,
        )

    def _train_model(
        self, images, labels, variant, seed, deadline, requested_epochs
    ):
        torch.manual_seed(seed)
        cuda = self.device.type == "cuda"
        n = len(images)
        batch = min(256, n)
        steps = max(1, n // batch)

        model = self._new_model(variant)
        model.train()

        ema = self._new_model(variant)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        live_tensors = list(model.parameters()) + [
            b for b in model.buffers() if b.is_floating_point()
        ]
        ema_tensors = list(ema.parameters()) + [
            b for b in ema.buffers() if b.is_floating_point()
        ]

        lr_max = 0.16 * batch / 256.0
        optimizer = self._optimizer(model, lr_max * 0.1)
        augment = _Augment(
            self.device, batch, self.mean, self.std, variant
        )

        static_indices = torch.arange(batch, device=self.device)
        strength = torch.ones((), device=self.device)
        smoothing = 0.08 if variant != 1 else 0.06

        def forward_backward():
            xb, yb = augment(
                images.index_select(0, static_indices),
                labels.index_select(0, static_indices),
                strength,
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=cuda,
                cache_enabled=False,
            ):
                logits = model(xb)
                loss = F.cross_entropy(
                    logits, yb, label_smoothing=smoothing
                )
            loss.backward()

        graph = None
        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4):
                    static_indices.copy_(
                        torch.randperm(n, device=self.device)[:batch]
                    )
                    optimizer.zero_grad(set_to_none=True)
                    forward_backward()
                    optimizer.step()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            optimizer.zero_grad(set_to_none=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                forward_backward()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

        with torch.no_grad():
            torch._foreach_copy_(ema_tensors, live_tensors)

        epoch_duration = None
        epoch_history = []
        completed = 0
        total_epochs = requested_epochs
        progress = 0.0
        global_step = 0
        warmup_epochs = 7
        start = time.monotonic()

        for epoch in range(requested_epochs):
            now = time.monotonic()
            remaining = deadline - now

            if epoch_duration is not None:
                if remaining < epoch_duration * 1.15 + 2.0:
                    break

                affordable = max(
                    1,
                    int((remaining - 2.0) / (epoch_duration * 1.025)),
                )
                total_epochs = min(
                    requested_epochs, epoch + affordable
                )
                total_epochs = max(epoch + 1, total_epochs)

            if remaining <= 2.0:
                break

            epoch_start = now
            order = torch.randperm(n, device=self.device)
            order = order[:steps * batch].view(steps, batch)

            if epoch < warmup_epochs:
                lr = lr_max * (0.08 + 0.92 * (epoch + 1) / warmup_epochs)
            else:
                proposed = (epoch - warmup_epochs) / max(
                    1, total_epochs - warmup_epochs - 1
                )
                progress = max(progress, min(1.0, proposed))
                lr = lr_max * (
                    0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )

            for group in optimizer.param_groups:
                group["lr"] = lr

            fraction = epoch / max(1, total_epochs - 1)
            if fraction < 0.84:
                aug_strength = 1.0
            else:
                aug_strength = max(
                    0.20, 1.0 - 0.80 * (fraction - 0.84) / 0.16
                )
            strength.fill_(aug_strength)

            for i in range(steps):
                static_indices.copy_(order[i])

                if graph is not None:
                    graph.replay()
                else:
                    optimizer.zero_grad(set_to_none=True)
                    forward_backward()

                optimizer.step()
                global_step += 1

                if global_step % 4 == 0:
                    ema_rate = max(
                        0.018, 4.0 / (global_step + 4.0)
                    )
                    if fraction > 0.94:
                        ema_rate = max(ema_rate, 0.035)
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_tensors, live_tensors, ema_rate
                        )

            if cuda:
                torch.cuda.synchronize()

            completed += 1
            duration = time.monotonic() - epoch_start
            epoch_history.append(duration)

            if len(epoch_history) <= 3:
                epoch_duration = sum(epoch_history) / len(epoch_history)
            else:
                recent = sorted(epoch_history[-10:])
                median = recent[len(recent) // 2]
                epoch_duration = 0.65 * median + 0.35 * (
                    sum(recent) / len(recent)
                )

            if epoch + 1 >= total_epochs:
                break

        if completed < 3:
            ema.load_state_dict(model.state_dict())

        ema.eval()
        elapsed = time.monotonic() - start
        return ema, completed, elapsed / max(1, completed)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))

        self.models = []
        self._prediction_graph = None
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)

        cuda = self.device.type == "cuda"
        if cuda:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device,
        )
        encoded = torch.as_tensor(
            encoded.reshape(-1), dtype=torch.long, device=self.device
        )
        labels = F.one_hot(
            encoded, num_classes=len(self.classes)
        ).float()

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

        deadline = start + 4090.0

        if cuda:
            model, completed, seconds_per_epoch = self._train_model(
                images,
                labels,
                0,
                int(seed),
                deadline,
                340,
            )
            self.models.append(model)

            for variant in (1, 2):
                remaining = deadline - time.monotonic()
                minimum_epochs = 190 if variant == 1 else 210
                if completed < 300:
                    break
                if remaining < seconds_per_epoch * minimum_epochs * 1.08 + 20:
                    break

                epochs = min(
                    340,
                    int((remaining - 15.0) / (seconds_per_epoch * 1.04)),
                )
                model, completed, seconds_per_epoch = self._train_model(
                    images,
                    labels,
                    variant,
                    int(seed) + 1009 * variant,
                    deadline,
                    epochs,
                )
                if completed >= 100:
                    self.models.append(model)
        else:
            model, _, _ = self._train_model(
                images, labels, 0, int(seed), deadline, 200
            )
            self.models.append(model)

        del images, labels, encoded

        for model in self.models:
            model.eval()
            model.requires_grad_(False)

        self._prepare_prediction()
        return self

    def _views(self, images):
        x = (images.float() * (1.0 / 255.0) - self.mean) / self.std
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = [
            x,
            padded[:, :, 0:32, 2:34],
            padded[:, :, 4:36, 2:34],
            padded[:, :, 2:34, 0:32],
            padded[:, :, 2:34, 4:36],
        ]
        x = torch.cat(views, dim=0)
        return torch.cat((x, x.flip(3)), dim=0).contiguous(
            memory_format=torch.channels_last
        )

    def _infer(self, images):
        n = images.shape[0]
        views = self._views(images)
        result = None

        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
            cache_enabled=False,
        ):
            for model in self.models:
                logits = model(views).float()
                logits = logits.reshape(2, 5, n, -1).mean(0)
                logits = (
                    logits[0] * 0.60
                    + logits[1:].sum(0) * 0.10
                )
                result = logits if result is None else result + logits

        return result.argmax(1)

    @torch.inference_mode()
    def _prepare_prediction(self):
        self._prediction_graph = None
        if self.device.type != "cuda":
            return

        self._prediction_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(stream):
            for _ in range(4):
                self._infer(self._prediction_input)

        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._prediction_output = self._infer(self._prediction_input)

        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self._prediction_graph = graph
        self._prediction_graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]

        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        images = torch.as_tensor(
            np.ascontiguousarray(X),
            dtype=torch.uint8,
            device=self.device,
        )

        if self._prediction_graph is not None:
            if n == 1:
                self._prediction_input.copy_(images)
                self._prediction_graph.replay()
                indices = self._prediction_output.cpu().numpy()
            else:
                indices_gpu = torch.empty(
                    n, dtype=torch.long, device=self.device
                )
                for i in range(n):
                    self._prediction_input.copy_(images[i:i + 1])
                    self._prediction_graph.replay()
                    indices_gpu[i:i + 1].copy_(self._prediction_output)
                indices = indices_gpu.cpu().numpy()
        else:
            indices = torch.cat(
                [self._infer(images[i:i + 1]) for i in range(n)]
            ).cpu().numpy()

        return self.classes[indices]
