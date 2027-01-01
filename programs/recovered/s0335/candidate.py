import math
import time
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SqueezeExcite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 8)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        s = x.mean((2, 3))
        s = self.expand(F.silu(self.reduce(s)))
        return x * (2.0 * torch.sigmoid(s))[:, :, None, None]


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(cin, momentum=0.1)
        self.conv1 = nn.Conv2d(
            cin, cout, 3, stride=stride, padding=1, bias=False
        )
        self.norm2 = nn.BatchNorm2d(cout, momentum=0.1)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride=stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.se = _SqueezeExcite(cout)
        self.drop = drop

    def forward(self, x):
        z = F.silu(self.norm1(x))
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.norm2(z)))
        z = self.se(z)
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) < keep
            z = z * mask.to(z.dtype) / keep
        return residual + z


class _WideResNet(nn.Module):
    def __init__(self, classes, width=8, blocks=4, drop=0.10):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        layers = []
        cin = 64
        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for i in range(blocks):
                stride = 2 if stage > 0 and i == 0 else 1
                p = drop * len(layers) / (3 * blocks - 1)
                layers.append(_WideBlock(cin, cout, stride, p))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.norm = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        x = self.layers(self.stem(x))
        x = F.silu(self.norm(x))
        return self.head(x.mean((2, 3)))


class _Augmentation:
    def __init__(self, images, targets, mean, std, batch):
        self.images = images
        self.targets = targets
        self.mean = mean
        self.std = std
        self.batch = batch
        self.device = images.device

        axis = torch.arange(32, device=self.device, dtype=torch.float32)
        self.xaxis = axis.view(1, 1, 32)
        self.yaxis = axis.view(1, 32, 1)
        self.xcenter = self.xaxis - 15.5
        self.ycenter = self.yaxis - 15.5
        self.color_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=self.device
        ).view(1, 3, 1, 1)

    def __call__(self, indices, strength):
        n = self.batch
        device = self.device
        x = self.images.index_select(0, indices)
        y = self.targets.index_select(0, indices)
        r = torch.rand((32, n, 1, 1), device=device)

        dx = torch.floor(r[0] * 9.0) - 4.0
        dy = torch.floor(r[1] * 9.0) - 4.0
        flip = torch.where(r[2] < 0.5, -1.0, 1.0)
        op = torch.floor(r[3] * 5.0)
        active = (r[4] < 0.55 * strength).float()
        mag = (r[5] * 2.0 - 1.0) * active

        angle = (op == 0).float() * mag * 0.36
        shear_x = (op == 1).float() * mag * 0.25
        shear_y = (op == 2).float() * mag * 0.25
        scale = 1.0 + (op == 3).float() * mag * 0.16
        dx = dx + (op == 4).float() * mag * 4.0
        dy = dy + (op == 4).float() * (r[6] * 2.0 - 1.0) * active * 4.0

        c = torch.cos(angle) * scale
        s = torch.sin(angle) * scale
        gx = (
            (c * self.xcenter + (shear_x - s) * self.ycenter)
            * flip + dx
        ) / 15.5
        gy = (
            (s + shear_y) * self.xcenter + c * self.ycenter + dy
        ) / 15.5
        grid = torch.stack((gx, gy), dim=-1)

        x = F.grid_sample(
            x, grid, mode="bilinear", padding_mode="reflection",
            align_corners=True
        )

        def scalar(k):
            return r[k].unsqueeze(1)

        gray = (x * self.color_weights).sum(1, keepdim=True)
        brightness = (scalar(7) - 0.5) * 0.20 * strength
        saturation = 1.0 + (scalar(8) - 0.5) * 0.65 * strength
        contrast = 1.0 + (scalar(9) - 0.5) * 0.50 * strength
        x = gray + saturation * (x - gray)
        x = (x - 0.5) * contrast + 0.5 + brightness
        x = x.clamp_(0.0, 1.0)

        photo = torch.floor(scalar(10) * 8.0)
        enabled = scalar(11) < (0.65 * strength)
        amount = scalar(12) * 2.0 - 1.0

        gray = (x * self.color_weights).sum(1, keepdim=True)
        x = torch.where(
            enabled & (photo == 0),
            gray + (x - gray) * (1.0 + 0.85 * amount),
            x
        )
        x = torch.where(
            enabled & (photo == 1),
            (x - 0.5) * (1.0 + 0.65 * amount) + 0.5,
            x
        )
        x = torch.where(
            enabled & (photo == 2),
            x * (1.0 + 0.55 * amount),
            x
        )
        threshold = 0.55 + scalar(13) * 0.40
        x = torch.where(
            enabled & (photo == 3) & (x > threshold),
            1.0 - x,
            x
        )
        levels = torch.where(scalar(14) < 0.5, 15.0, 31.0)
        x = torch.where(
            enabled & (photo == 4),
            torch.round(x * levels) / levels,
            x
        )
        low = x.amin((2, 3), keepdim=True)
        high = x.amax((2, 3), keepdim=True)
        autocontrast = (x - low) / (high - low).clamp_min(0.12)
        x = torch.where(enabled & (photo == 5), autocontrast, x)

        blurred = F.avg_pool2d(
            x, 3, stride=1, padding=1, count_include_pad=False
        )
        x = torch.where(
            enabled & (photo == 6),
            x + (x - blurred) * amount * 1.25,
            x
        )
        x = torch.where(
            enabled & (photo == 7) & (scalar(15) < 0.25),
            1.0 - x,
            x
        )
        x = (x.clamp_(0.0, 1.0) - self.mean) / self.std

        mix_choice = scalar(16)
        use_cutmix = mix_choice < 0.45 * strength
        use_mixup = (
            (mix_choice >= 0.45 * strength)
            & (mix_choice < 0.57 * strength)
        )

        other_x = torch.roll(x, shifts=1, dims=0)
        other_y = torch.roll(y, shifts=1, dims=0)

        half = torch.sqrt(r[17]) * 16.0
        cx = torch.floor(r[18] * 32.0)
        cy = torch.floor(r[19] * 32.0)
        cut = (
            ((self.xaxis - cx).abs() < half)
            & ((self.yaxis - cy).abs() < half)
        ).unsqueeze(1)
        cut = cut & use_cutmix
        x = torch.where(cut, other_x, x)
        area = cut.float().mean((2, 3))

        a = scalar(20).clamp_min(1e-6).pow(4.0)
        b = scalar(21).clamp_min(1e-6).pow(4.0)
        mix = torch.minimum(a, b) / (a + b).clamp_min(1e-20)
        mix = mix * use_mixup.float()
        x = torch.lerp(x, other_x, mix)
        fraction = area + mix.view(n, 1)
        y = torch.lerp(y, other_y, fraction)

        erase = (
            (scalar(22) < 0.80 * strength)
            & (~use_cutmix)
            & (~use_mixup)
        )
        ex = torch.floor(r[23] * 32.0)
        ey = torch.floor(r[24] * 32.0)
        ew = 5.0 + r[25] * 3.5
        eh = 5.0 + r[26] * 3.5
        erased = (
            ((self.xaxis - ex).abs() < ew)
            & ((self.yaxis - ey).abs() < eh)
        ).unsqueeze(1)
        x = x.masked_fill(erased & erase, 0.0)

        return x.contiguous(memory_format=torch.channels_last), y


class Classifier:
    def __init__(self):
        self.device = torch.device(
            os.getenv("HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.models = []
        self._infer_graph = None
        self._infer_input = None
        self._infer_output = None

    def _make_model(self, width, blocks, drop):
        return _WideResNet(
            len(self.classes), width=width, blocks=blocks, drop=drop
        ).to(device=self.device, memory_format=torch.channels_last)

    def _train_model(
        self, images, targets, width, blocks, drop, max_epochs,
        deadline, batch, seed
    ):
        device = self.device
        cuda = device.type == "cuda"
        torch.manual_seed(seed)
        if cuda:
            torch.cuda.manual_seed_all(seed)

        model = self._make_model(width, blocks, drop)
        ema = self._make_model(width, blocks, drop)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        model.train()

        decay = []
        no_decay = []
        for p in model.parameters():
            if p.ndim >= 2:
                decay.append(p)
            else:
                no_decay.append(p)

        base_lr = 0.1 * batch / 128.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=base_lr * 0.05,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        source_params = [p.detach() for p in model.parameters()]
        ema_params = list(ema.parameters())
        source_buffers = [
            b for b in model.buffers() if b.is_floating_point()
        ]
        ema_buffers = [
            b for b in ema.buffers() if b.is_floating_point()
        ]

        augment = _Augmentation(
            images, targets, self.mean, self.std, batch
        )
        steps = len(images) // batch
        static_ids = torch.empty(batch, dtype=torch.long, device=device)
        strength = torch.ones((), device=device)
        graph = None
        graph_enabled = cuda
        graph_stream = torch.cuda.current_stream(device) if cuda else None

        def forward_backward():
            x, y = augment(static_ids, strength)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=cuda,
                cache_enabled=False,
            ):
                logits = model(x)
            log_probs = F.log_softmax(logits.float(), dim=1)
            loss = -(
                0.97 * (y * log_probs).sum(1)
                + 0.03 * log_probs.mean(1)
            ).mean()
            loss.backward()

        start = time.monotonic()
        epoch_times = []
        planned = max_epochs
        warmup = min(6, max(1, max_epochs // 12))
        global_step = 0
        ema_updates = 0
        finished = 0
        stop = False

        for epoch in range(max_epochs):
            now = time.monotonic()
            if now >= deadline:
                break

            if len(epoch_times) >= 2:
                recent = epoch_times[-8:]
                rate = sum(recent) / len(recent)
                if len(epoch_times) <= 3:
                    rate = epoch_times[-1]
                affordable = max(
                    1, int((deadline - now - 3.0) / max(rate * 1.025, 0.001))
                )
                target = min(max_epochs, epoch + affordable)
                if epoch < 8:
                    planned = target
                elif target < planned:
                    planned = target
                elif epoch < planned * 0.70:
                    planned = min(target, planned + 2)

            if epoch >= planned:
                break

            epoch_start = time.monotonic()
            order = torch.randperm(len(images), device=device)
            order = order[:steps * batch].view(steps, batch)

            remaining_fraction = (planned - epoch) / max(planned, 1)
            aug_strength = min(1.0, 0.25 + 7.5 * remaining_fraction)
            strength.fill_(aug_strength)

            for j in range(steps):
                progress = epoch + j / steps
                if progress < warmup:
                    lr = base_lr * (0.05 + 0.95 * progress / warmup)
                else:
                    phase = (progress - warmup) / max(1, planned - warmup)
                    phase = min(1.0, max(0.0, phase))
                    lr = base_lr * (
                        0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                static_ids.copy_(order[j])

                if graph_enabled and global_step == 8:
                    optimizer.zero_grad(set_to_none=True)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=graph_stream):
                        forward_backward()
                    graph.replay()
                elif graph is not None:
                    graph.replay()
                else:
                    optimizer.zero_grad(set_to_none=True)
                    forward_backward()

                optimizer.step()
                global_step += 1

                if global_step % 5 == 0:
                    ema_updates += 1
                    update = max(0.015, 1.0 / ema_updates)
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_params, source_params, update
                        )
                        torch._foreach_lerp_(
                            ema_buffers, source_buffers, update
                        )

                if j % 32 == 31:
                    if cuda:
                        torch.cuda.synchronize(device)
                    if time.monotonic() >= deadline:
                        stop = True
                        break

            if cuda:
                torch.cuda.synchronize(device)
            elapsed = time.monotonic() - epoch_start
            epoch_times.append(elapsed)
            finished = epoch + 1

            if stop or finished >= planned:
                break

        if ema_updates == 0:
            ema.load_state_dict(model.state_dict())

        if cuda:
            torch.cuda.synchronize(device)

        del graph, optimizer, model, source_params, source_buffers

        if finished >= 3 and time.monotonic() + 5.0 < deadline:
            self._refresh_bn(ema, images, batch, deadline)

        ema.eval()
        duration = time.monotonic() - start
        rate = (
            sum(epoch_times[-5:]) / len(epoch_times[-5:])
            if epoch_times else duration
        )
        return ema, finished, rate

    @torch.no_grad()
    def _refresh_bn(self, model, images, batch, deadline):
        cuda = self.device.type == "cuda"
        norms = [
            m for m in model.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        model.eval()
        for m in norms:
            m.train()
            m.reset_running_stats()
            m.momentum = 1.0

        count = min(64, len(images) // batch)
        order = torch.randperm(len(images), device=self.device)
        for j in range(count):
            for m in norms:
                m.momentum = 1.0 / (j + 1)
            idx = order[j * batch:(j + 1) * batch]
            x = images.index_select(0, idx)
            if j % 2:
                x = x.flip(3)
            x = ((x - self.mean) / self.std).contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=cuda,
                cache_enabled=False,
            ):
                model(x)
            if j % 8 == 7:
                if cuda:
                    torch.cuda.synchronize(self.device)
                if time.monotonic() >= deadline:
                    break

        for m in norms:
            m.momentum = 0.1
        model.eval()

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        deadline = started + 4140.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2 ** 32))

        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.models = []
        self._infer_graph = None
        self._infer_input = None
        self._infer_output = None
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        ).permute(0, 3, 1, 2).contiguous().float()
        images.mul_(1.0 / 255.0)
        labels = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )
        targets = F.one_hot(
            labels, num_classes=len(self.classes)
        ).float()

        self.mean = images.mean((0, 2, 3), keepdim=True)
        self.std = images.std(
            (0, 2, 3), unbiased=False, keepdim=True
        ).clamp_min_(1e-4)

        batch = min(256 if cuda else 64, len(images))

        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                first, completed, epoch_time = self._train_model(
                    images, targets, 8, 4, 0.10, 320,
                    deadline, batch, int(seed)
                )
                self.models.append(first)
                torch.cuda.synchronize(self.device)

                remaining = deadline - time.monotonic()
                if completed >= 300 and remaining > 155 * epoch_time + 20:
                    second_epochs = min(
                        300, int((remaining - 15) / (epoch_time * 1.03))
                    )
                    second, second_completed, _ = self._train_model(
                        images, targets, 8, 4, 0.13, second_epochs,
                        deadline, batch, int(seed) + 104729
                    )
                    if second_completed >= 100:
                        self.models.append(second)

            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
        else:
            first, _, _ = self._train_model(
                images, targets, 2, 3, 0.05, 150,
                deadline, batch, int(seed)
            )
            self.models.append(first)

        del images, targets, labels
        for model in self.models:
            model.eval()
            model.requires_grad_(False)
            if cuda:
                model.half()

        if cuda:
            torch.cuda.empty_cache()
            self._prepare_inference()

        return self

    def _views(self, images):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) / self.std
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        crops = torch.stack(
            (
                x,
                padded[:, :, 0:32, 2:34],
                padded[:, :, 4:36, 2:34],
                padded[:, :, 2:34, 0:32],
                padded[:, :, 2:34, 4:36],
            ),
            dim=1,
        )
        views = torch.cat((crops, crops.flip(-1)), dim=1)
        views = views.flatten(0, 1)
        if self.device.type == "cuda":
            views = views.half()
        return views.contiguous(memory_format=torch.channels_last)

    def _inference(self, images):
        n = images.shape[0]
        x = self._views(images)
        result = None
        for model in self.models:
            logits = model(x).float().view(n, 2, 5, -1)
            logits = logits.mean(dim=1)
            combined = (
                0.50 * logits[:, 0]
                + 0.125 * logits[:, 1:].sum(dim=1)
            )
            if result is None:
                result = combined
            else:
                result = result + combined
        return result.argmax(dim=1)

    @torch.inference_mode()
    def _prepare_inference(self):
        self._infer_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(5):
                self._inference(self._infer_input)
        stream.synchronize()

        self._infer_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._infer_graph, stream=stream):
            self._infer_output = self._inference(self._infer_input)
        self._infer_graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.uint8)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        X = np.ascontiguousarray(X)
        if self._infer_graph is not None:
            if n == 1:
                self._infer_input.copy_(torch.from_numpy(X))
                self._infer_graph.replay()
                index = self._infer_output.item()
                return self.classes[index:index + 1].copy()

            outputs = np.empty(n, dtype=np.int64)
            for start in range(0, n, 128):
                stop = min(n, start + 128)
                chunk = torch.as_tensor(
                    X[start:stop], device=self.device
                )
                indices = torch.empty(
                    stop - start, dtype=torch.long, device=self.device
                )
                for j in range(stop - start):
                    self._infer_input.copy_(chunk[j:j + 1])
                    self._infer_graph.replay()
                    indices[j:j + 1].copy_(self._infer_output)
                outputs[start:stop] = indices.cpu().numpy()
            return self.classes[outputs]

        outputs = []
        for i in range(n):
            image = torch.as_tensor(
                X[i:i + 1], device=self.device
            )
            outputs.append(self._inference(image).item())
        return self.classes[np.asarray(outputs, dtype=np.int64)]
