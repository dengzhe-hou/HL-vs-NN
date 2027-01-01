import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.proj = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1
            else None
        )

    def forward(self, x):
        z = F.silu(self.bn1(x))
        shortcut = x if self.proj is None else self.proj(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        return shortcut + z


class _WideResNet(nn.Module):
    def __init__(self, classes, width=8):
        super().__init__()
        channels = [16, 16 * width, 32 * width, 64 * width]
        self.stem = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        blocks = []
        for stage in range(3):
            for i in range(4):
                blocks.append(
                    _Block(
                        channels[stage] if i == 0 else channels[stage + 1],
                        channels[stage + 1],
                        2 if stage > 0 and i == 0 else 1,
                    )
                )
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(channels[-1])
        self.head = nn.Linear(channels[-1], classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = F.silu(self.bn(x))
        return self.head(x.mean((2, 3)))


class _Augmentation:
    def __init__(self, device, batch, classes):
        self.device = device
        self.batch = batch
        self.classes = classes

        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=device
        ).view(1, 1, 1, 3) * 255.0
        self.invstd = (
            torch.tensor([0.2470, 0.2435, 0.2616], device=device)
            .view(1, 1, 1, 3)
            .mul(255.0)
            .reciprocal()
        )
        self.axis = torch.arange(32, device=device)
        self.row = self.axis.view(1, 32, 1)
        self.col = self.axis.view(1, 1, 32)
        self.idx = torch.arange(batch, device=device).view(batch, 1, 1)
        self.levels = torch.arange(256, device=device).view(1, 1, 256)
        self.gray_weights = torch.tensor(
            [0.2989, 0.5870, 0.1140], device=device
        ).view(1, 1, 1, 3)
        self.grid_x = (self.col.float() - 15.5) / 16.0
        self.grid_y = (self.row.float() - 15.5) / 16.0

        policies = [
            ((1, 0.1, 0), (2, 0.2, 6)),
            ((3, 0.7, 2), (4, 0.3, 9)),
            ((5, 0.8, 1), (5, 0.9, 3)),
            ((6, 0.5, 8), (7, 0.7, 9)),
            ((8, 0.5, 0), (9, 0.9, 0)),
            ((6, 0.2, 7), (10, 0.3, 7)),
            ((11, 0.4, 3), (12, 0.6, 7)),
            ((5, 0.3, 9), (12, 0.7, 9)),
            ((9, 0.6, 0), (9, 0.5, 0)),
            ((2, 0.6, 7), (5, 0.6, 5)),
            ((11, 0.7, 7), (4, 0.5, 8)),
            ((9, 0.3, 0), (8, 0.4, 0)),
            ((7, 0.4, 3), (5, 0.2, 6)),
            ((12, 0.9, 6), (11, 0.2, 8)),
            ((13, 0.5, 2), (1, 0.0, 0)),
            ((9, 0.2, 0), (8, 0.6, 0)),
            ((9, 0.2, 0), (9, 0.6, 0)),
            ((11, 0.9, 9), (9, 0.6, 0)),
            ((8, 0.8, 0), (13, 0.2, 8)),
            ((12, 0.1, 3), (11, 0.7, 0)),
            ((13, 0.4, 5), (8, 0.9, 0)),
            ((7, 0.9, 9), (7, 0.7, 9)),
            ((8, 0.9, 0), (13, 0.8, 3)),
            ((9, 0.8, 0), (1, 0.1, 0)),
            ((7, 0.7, 9), (8, 0.9, 0)),
        ]
        self.policies = torch.tensor(
            policies, dtype=torch.float32, device=device
        )
        self.mix_probability = torch.tensor(0.4, device=device)
        self.erase_size = torch.tensor(16.0, device=device)

    def _equalize(self, x):
        b = self.batch
        pixels = x.round().long().permute(0, 3, 1, 2).reshape(b, 3, 1024)
        hist = torch.zeros(
            (b, 3, 256), device=self.device, dtype=torch.int32
        )
        hist.scatter_add_(
            2, pixels, torch.ones_like(pixels, dtype=torch.int32)
        )
        last = torch.where(hist > 0, self.levels, 0).amax(2, keepdim=True)
        last_count = hist.gather(2, last)
        step = (1024 - last_count) // 255
        cumulative = hist.cumsum(2, dtype=torch.int32) - hist
        lut = ((cumulative + step // 2) // step.clamp_min(1)).clamp(0, 255)
        lut = torch.where(step > 0, lut, self.levels)
        return (
            lut.gather(2, pixels)
            .reshape(b, 3, 32, 32)
            .permute(0, 2, 3, 1)
            .float()
        )

    def _apply(self, x, policy, random_values):
        b = self.batch
        op = torch.where(
            random_values[:, 0] < policy[:, 1],
            policy[:, 0],
            0.0,
        ).view(b, 1, 1, 1)
        mag = policy[:, 2].view(b, 1, 1, 1) / 9.0
        sign = torch.where(
            random_values[:, 1] < 0.5, -1.0, 1.0
        ).view(b, 1, 1, 1)
        signed = sign * mag

        angle = (signed * (math.pi / 6.0) * (op == 3)).squeeze(-1)
        cs = angle.cos()
        sn = angle.sin()
        tx = (signed * (op == 4) * (300.0 / 331.0)).squeeze(-1)
        ty = (signed * (op == 7) * (300.0 / 331.0)).squeeze(-1)
        shear = (signed * (op == 6) * 0.3).squeeze(-1)
        gx = cs * self.grid_x + sn * self.grid_y - tx
        gy = (shear - sn) * self.grid_x + cs * self.grid_y - ty
        grid = torch.stack((gx, gy), dim=-1)
        transformed = F.grid_sample(
            (x - 128.0).permute(0, 3, 1, 2),
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        ).permute(0, 2, 3, 1) + 128.0

        gray = (x * self.gray_weights).sum(-1, keepdim=True)
        contrast_base = gray.mean((1, 2), keepdim=True)
        delta = 0.9 * signed

        lo = x.amin((1, 2), keepdim=True)
        hi = x.amax((1, 2), keepdim=True)
        auto = torch.where(
            hi > lo,
            (x - lo) * (255.0 / (hi - lo).clamp_min(1.0)),
            x,
        )

        blurred = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False
        ).permute(0, 2, 3, 1)
        blurred = (9.0 * blurred + 4.0 * x) / 13.0
        equalized = self._equalize(x)
        poster_step = torch.exp2((4.0 * mag).round())
        poster = (x / poster_step).floor() * poster_step
        solarized = torch.where(x >= 255.0 * (1.0 - mag), 255.0 - x, x)

        y = transformed
        y = torch.where(op == 1, 255.0 - x, y)
        y = torch.where(op == 2, x + delta * (x - contrast_base), y)
        y = torch.where(op == 5, x + delta * (x - blurred), y)
        y = torch.where(op == 8, auto, y)
        y = torch.where(op == 9, equalized, y)
        y = torch.where(op == 10, poster, y)
        y = torch.where(op == 11, x + delta * (x - gray), y)
        y = torch.where(op == 12, x * (1.0 + delta), y)
        y = torch.where(op == 13, solarized, y)
        return y.clamp_(0.0, 255.0).round_()

    def __call__(self, images, targets):
        b = self.batch
        d = self.device
        offsets = torch.randint(9, (2, b, 1, 1), device=d)
        flip = torch.rand((b, 1, 1), device=d) < 0.5
        rows = self.row + offsets[0]
        cols = torch.where(flip, 31 - self.col, self.col) + offsets[1]
        x = images[self.idx, rows, cols].float()

        selection = torch.randint(len(self.policies), (b,), device=d)
        policy = self.policies[selection]
        random_values = torch.rand((b, 2, 2), device=d)
        x = self._apply(x, policy[:, 0], random_values[:, 0])
        x = self._apply(x, policy[:, 1], random_values[:, 1])
        x = (x - self.mean) * self.invstd

        mix = torch.rand((), device=d) < self.mix_probability
        center = torch.randint(32, (2, b, 1, 1), device=d)
        side = 32.0 * torch.rand((b, 1, 1), device=d).sqrt()
        side = torch.where(mix, side, self.erase_size).round().long()
        top = center[0] - side // 2
        left = center[1] - side // 2
        mask = (
            (self.row >= top)
            & (self.row < top + side)
            & (self.col >= left)
            & (self.col < left + side)
        )
        replacement = torch.where(mix, x.roll(1, 0), 0.0)
        x = torch.where(mask.unsqueeze(-1), replacement, x)

        fraction = mask.float().mean((1, 2)).unsqueeze(1) * mix.float()
        y = targets + fraction * (targets.roll(1, 0) - targets)
        y = y * 0.98 + 0.02 / self.classes

        return x.permute(0, 3, 1, 2), y


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch = 256
        self._graph = None
        self._input = None
        self._output = None

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        device = self.device
        cuda = device.type == "cuda"
        torch.manual_seed(int(seed))
        torch.set_num_threads(1)

        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        k = len(self.classes)
        batch = min(self.batch, n)
        steps = max(1, n // batch)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=device, dtype=torch.uint8
        )
        images = (
            F.pad(
                images.permute(0, 3, 1, 2).float(),
                (4, 4, 4, 4),
                mode="reflect",
            )
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        labels = torch.as_tensor(labels, device=device, dtype=torch.long)
        targets = F.one_hot(labels, num_classes=k).float()

        width = 8 if cuda else 2
        model = _WideResNet(k, width).to(
            device=device, memory_format=torch.channels_last
        )
        model.train()
        ema = _WideResNet(k, width).to(
            device=device, memory_format=torch.channels_last
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        decay = []
        no_decay = []
        for parameter in model.parameters():
            if parameter.ndim >= 2:
                decay.append(parameter)
            else:
                no_decay.append(parameter)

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
        augmentation = _Augmentation(device, batch, k)

        ema_values = [
            v for v in ema.state_dict().values() if v.is_floating_point()
        ]
        model_values = [
            v for v in model.state_dict().values() if v.is_floating_point()
        ]
        static_indices = torch.arange(batch, device=device)
        train_graph = None
        train_stream = torch.cuda.Stream() if cuda else None

        def forward_backward():
            x, y = augmentation(
                images.index_select(0, static_indices),
                targets.index_select(0, static_indices),
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=cuda,
                cache_enabled=False,
            ):
                logits = model(x)
            loss = -(y * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
            loss.backward()

        def update_ema(decay_rate):
            with torch.no_grad():
                torch._foreach_lerp_(ema_values, model_values, 1.0 - decay_rate)

        def train():
            nonlocal train_graph
            epoch = 0
            global_step = 0
            progress = 0.0
            epoch_duration = None
            max_epochs = 400 if cuda else 100
            deadline = started + 4080.0
            warmup_steps = 5 * steps
            last_ema_step = 0

            while progress < 1.0 and epoch < max_epochs:
                if cuda:
                    torch.cuda.current_stream().synchronize()
                epoch_start = time.monotonic()
                remaining = deadline - epoch_start
                if remaining <= 0.0:
                    break

                if epoch_duration is None or epoch < 3:
                    increment = 1.0 / max_epochs
                else:
                    available_epochs = max(
                        1.0, (remaining - 5.0) / (epoch_duration * 1.025)
                    )
                    increment = max(
                        1.0 / max_epochs,
                        (1.0 - progress) / available_epochs,
                    )
                increment = min(1.0 - progress, increment)

                tail = min(1.0, max(0.0, (progress - 0.85) / 0.15))
                augmentation.mix_probability.fill_(0.4 - 0.3 * tail)
                augmentation.erase_size.fill_(16.0 - 6.0 * tail)

                order = torch.randperm(n, device=device)
                completed = 0
                for step in range(steps):
                    if step % 32 == 0 and time.monotonic() >= deadline:
                        break

                    p = progress + increment * (step / steps)
                    if global_step < warmup_steps:
                        lr = base_lr * (
                            0.05 + 0.95 * (global_step + 1) / warmup_steps
                        )
                    else:
                        lr = base_lr * (
                            0.0005 + 0.9995 * (1.0 + math.cos(math.pi * p)) * 0.5
                        )
                    for group in optimizer.param_groups:
                        group["lr"] = lr

                    static_indices.copy_(order[step * batch:(step + 1) * batch])

                    if cuda and global_step >= 5:
                        if train_graph is None:
                            optimizer.zero_grad(set_to_none=True)
                            train_graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(
                                train_graph, stream=train_stream
                            ):
                                forward_backward()
                        train_graph.replay()
                    else:
                        optimizer.zero_grad(set_to_none=True)
                        forward_backward()

                    optimizer.step()
                    global_step += 1
                    completed += 1

                    if global_step % 5 == 0:
                        ema_decay = min(
                            0.99,
                            (global_step + 5.0) / (global_step + 50.0),
                        )
                        update_ema(ema_decay)
                        last_ema_step = global_step

                    if cuda and step % 32 == 31:
                        torch.cuda.current_stream().synchronize()

                if cuda:
                    torch.cuda.current_stream().synchronize()
                duration = time.monotonic() - epoch_start
                if completed != steps:
                    break

                if epoch == 1 or epoch_duration is None:
                    epoch_duration = duration
                elif epoch >= 2:
                    epoch_duration = 0.8 * epoch_duration + 0.2 * duration

                progress = min(1.0, progress + increment)
                epoch += 1

                if progress >= 1.0 - 1e-8:
                    break
                if epoch_duration is not None:
                    if time.monotonic() + epoch_duration * 0.8 >= deadline:
                        break

            if last_ema_step == 0:
                ema.load_state_dict(model.state_dict())
            elif last_ema_step != global_step:
                update_ema(0.99 ** ((global_step - last_ema_step) / 5.0))

        if cuda:
            train_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(train_stream):
                train()
            torch.cuda.current_stream().wait_stream(train_stream)
            torch.cuda.synchronize()
        else:
            train()

        self.net = ema.eval()
        self._mean = augmentation.mean
        self._invstd = augmentation.invstd

        del train_graph, optimizer, model, images, targets, augmentation
        del model_values, ema_values, decay, no_decay

        if cuda:
            self.net.half()
            torch.cuda.empty_cache()

        self._prepare_inference()
        return self

    def _infer(self, images):
        x = (images.float() - self._mean) * self._invstd
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = torch.cat(
            (
                x,
                padded[:, :, 1:33, 2:34],
                padded[:, :, 3:35, 2:34],
                padded[:, :, 2:34, 1:33],
                padded[:, :, 2:34, 3:35],
            ),
            dim=0,
        )
        views = torch.cat((views, views.flip(3)), dim=0)
        if self.device.type == "cuda":
            views = views.half()
        views = views.contiguous(memory_format=torch.channels_last)
        logits = self.net(views).float().reshape(2, 5, len(images), -1)
        logits = logits.mean(0)
        scores = logits[0] * 0.5 + logits[1:].mean(0) * 0.5
        return scores.argmax(1)

    @torch.inference_mode()
    def _prepare_inference(self):
        self._graph = None
        if self.device.type != "cuda":
            return

        self._input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._output = self._infer(self._input)
            stream.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self._output = self._infer(self._input)
            self._graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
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
                self._input.copy_(
                    torch.from_numpy(np.ascontiguousarray(X)),
                    non_blocking=True,
                )
                self._graph.replay()
                return self.classes[self._output.cpu().numpy()]

            results = []
            for start in range(0, n, 512):
                images = torch.as_tensor(
                    np.ascontiguousarray(X[start:start + 512]),
                    device=self.device,
                    dtype=torch.uint8,
                )
                labels = torch.empty(
                    len(images), device=self.device, dtype=torch.long
                )
                for i in range(len(images)):
                    self._input.copy_(images[i:i + 1])
                    self._graph.replay()
                    labels[i:i + 1].copy_(self._output)
                results.append(labels.cpu().numpy())
            return self.classes[np.concatenate(results)]

        results = []
        for start in range(0, n, 32):
            images = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 32]),
                device=self.device,
                dtype=torch.uint8,
            )
            results.append(self._infer(images).cpu().numpy())
        return self.classes[np.concatenate(results)]
