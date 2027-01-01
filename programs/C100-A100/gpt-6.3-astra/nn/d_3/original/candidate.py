import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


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
            z = z * mask.to(z.dtype) * (1.0 / keep)
        return residual + z


class _WideResNet(nn.Module):
    def __init__(self, classes, width=8):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        blocks = []
        cin = 16
        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(4):
                stride = 2 if stage > 0 and j == 0 else 1
                drop = 0.10 * len(blocks) / 11
                blocks.append(_WideBlock(cin, cout, stride, drop))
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
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = F.silu(self.bn(x))
        x = x.mean((2, 3))
        return self.fc(x)


class _Augment:
    def __init__(self, images, targets, mean, std, batch):
        self.images = images
        self.targets = targets
        self.mean = mean
        self.std = std
        self.device = images.device
        self.batch = batch
        axis = torch.arange(32, device=self.device, dtype=torch.float32)
        self.row = axis.view(1, 32, 1)
        self.col = axis.view(1, 1, 32)
        self.idx = torch.arange(batch, device=self.device).view(-1, 1, 1)
        self.luma = torch.tensor(
            [0.299, 0.587, 0.114], device=self.device
        ).view(1, 1, 1, 3)

    def random(self, *shape):
        return torch.rand(shape, device=self.device)

    def spatial(self, indices, strength):
        n = self.batch
        r = self.random(n, 9, 1, 1)
        x = self.col - 15.5
        y = self.row - 15.5
        x = torch.where(r[:, 0] < 0.5, -x, x)
        dx = (r[:, 1] * 9).floor() - 4
        dy = (r[:, 2] * 9).floor() - 4
        op = r[:, 3]
        magnitude = (0.5 + 0.5 * r[:, 4]) * strength
        sign = torch.where(r[:, 5] < 0.5, -1.0, 1.0)
        value = sign * magnitude
        angle = torch.where(op < 0.15, value * 0.35, 0.0)
        shear_x = torch.where(
            (op >= 0.15) & (op < 0.255), value * 0.26, 0.0
        )
        shear_y = torch.where(
            (op >= 0.255) & (op < 0.36), value * 0.26, 0.0
        )
        dx = dx + torch.where(
            (op >= 0.36) & (op < 0.425), value * 4.0, 0.0
        )
        dy = dy + torch.where(
            (op >= 0.425) & (op < 0.49), value * 4.0, 0.0
        )
        scale = torch.where(
            (op >= 0.49) & (op < 0.57),
            1.0 + value * 0.14,
            1.0,
        )
        c = angle.cos() * scale
        s = angle.sin() * scale
        u = (c * x + (shear_x - s) * y + 15.5 + dx).round()
        v = (c * y + (shear_y + s) * x + 15.5 + dy).round()
        u = 31 - (u.abs() - 31).abs()
        v = 31 - (v.abs() - 31).abs()
        return self.images[
            indices[:, None, None], v.long(), u.long()
        ].float() * (1.0 / 255.0)

    def photometric(self, x, strength):
        n = self.batch
        r = self.random(n, 5, 1, 1, 1)
        op = r[:, 0]
        mag = (0.45 + 0.55 * r[:, 1]) * strength
        signed = torch.where(r[:, 2] < 0.5, -mag, mag)
        gray = (x * self.luma).sum(dim=3, keepdim=True)
        mean = gray.mean((1, 2), keepdim=True)
        low = x.amin((1, 2), keepdim=True)
        high = x.amax((1, 2), keepdim=True)
        auto = (x - low) / (high - low).clamp_min(0.03)
        result = torch.where(op < 0.125, x * (1.0 + 0.68 * signed), x)
        result = torch.where(
            (op >= 0.125) & (op < 0.25),
            mean + (x - mean) * (1.0 + 0.75 * signed),
            result,
        )
        result = torch.where(
            (op >= 0.25) & (op < 0.375),
            gray + (x - gray) * (1.0 + 0.90 * signed),
            result,
        )
        result = torch.where(
            (op >= 0.375) & (op < 0.475),
            x + mag * (auto - x),
            result,
        )
        solar = torch.where(x > 1.0 - 0.55 * mag, 1.0 - x, x)
        result = torch.where(
            (op >= 0.475) & (op < 0.555), solar, result
        )
        levels = torch.where(r[:, 3] < 0.5, 16.0, 32.0)
        poster = (x * 255.0 / levels).floor() * (levels / 255.0)
        result = torch.where(
            (op >= 0.555) & (op < 0.625),
            x + mag * (poster - x),
            result,
        )
        blurred = F.avg_pool2d(
            x.permute(0, 3, 1, 2),
            3, 1, 1, count_include_pad=False
        ).permute(0, 2, 3, 1)
        result = torch.where(
            (op >= 0.625) & (op < 0.745),
            x + signed * 1.15 * (x - blurred),
            result,
        )
        result = torch.where(
            (op >= 0.745) & (op < 0.775),
            x + mag * (gray - x),
            result,
        )
        result = torch.where(
            (op >= 0.775) & (op < 0.795) & (strength > 0.65),
            1.0 - x,
            result,
        )
        return result.clamp_(0.0, 1.0)

    def __call__(self, indices, controls):
        strength = controls[0]
        mix_strength = controls[1]
        n = self.batch
        x = self.spatial(indices, strength)
        x = self.photometric(x, strength)
        x = (x - self.mean) / self.std
        y = self.targets[indices]

        random_values = self.random(n, 8, 1, 1)
        choice = random_values[:, 0]
        cutmix = choice < 0.48 * mix_strength
        mixup = (choice >= 0.48 * mix_strength) & (
            choice < 0.60 * mix_strength
        )
        erase = (~cutmix) & (~mixup) & (
            random_values[:, 1] < 0.90 * strength
        )
        half_size = torch.where(
            cutmix,
            16.0 * random_values[:, 2].sqrt(),
            8.0 * (0.75 + 0.5 * random_values[:, 3]),
        )
        cx = (32 * random_values[:, 4]).floor()
        cy = (32 * random_values[:, 5]).floor()
        mask = (
            ((self.col - cx).abs() < half_size)
            & ((self.row - cy).abs() < half_size)
        )
        perm = torch.randperm(n, device=self.device)
        other = x[perm]
        other_y = y[perm]
        mix_weight = 0.5 * random_values[:, 6].square()
        weight = torch.where(
            cutmix,
            mask.float(),
            torch.where(mixup, mix_weight, 0.0),
        )
        x = torch.lerp(x, other, weight.unsqueeze(-1))
        x = x.masked_fill((mask & erase).unsqueeze(-1), 0.0)
        fraction = weight.mean((1, 2)).unsqueeze(1)
        y = torch.lerp(y, other_y, fraction)
        return x.permute(0, 3, 1, 2), y


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.net = None
        self._predict_graph = None

    def _train(self, images, labels, start):
        cuda = self.device.type == "cuda"
        n = len(labels)
        classes = len(self.classes)
        batch = min(256 if cuda else 64, n)
        steps = max(1, n // batch)
        max_epochs = 360 if cuda else 100
        max_steps = max_epochs * steps
        budget = 4030.0
        warm_steps = max(1, 5 * steps)
        peak_lr = 0.10 * batch / 128.0
        target = F.one_hot(labels, classes).float()
        target.mul_(0.95).add_(0.05 / classes)

        net = _WideResNet(classes)
        net = net.to(device=self.device, memory_format=torch.channels_last)
        net.train()
        ema = _WideResNet(classes)
        ema = ema.to(device=self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        decay_params = []
        nodecay_params = []
        for param in net.parameters():
            if param.ndim > 1:
                decay_params.append(param)
            else:
                nodecay_params.append(param)
        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 5e-4},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=peak_lr / warm_steps,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )
        source_params = [p.detach() for p in net.parameters()]
        ema_params = list(ema.parameters())
        source_buffers = [
            b for b in net.buffers() if b.is_floating_point()
        ]
        ema_buffers = [
            b for b in ema.buffers() if b.is_floating_point()
        ]

        augment = _Augment(
            images, target, self.mean, self.std, batch
        )
        static_indices = torch.arange(
            batch, device=self.device, dtype=torch.long
        )
        controls = torch.ones(2, device=self.device)
        graph = None
        step = 0
        progress = 0.0
        train_start = time.monotonic()
        last_time = train_start
        measured_rate = None

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            inputs, targets = augment(static_indices, controls)
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=cuda,
                cache_enabled=False,
            ):
                logits = net(inputs)
            loss = -(targets * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
            loss.backward()

        @torch.no_grad()
        def update_ema(rate):
            torch._foreach_lerp_(ema_params, source_params, rate)
            torch._foreach_lerp_(ema_buffers, source_buffers, rate)

        stop = False
        for epoch in range(max_epochs):
            order = torch.randperm(n, device=self.device)
            for j in range(steps):
                if step % 32 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    elapsed = now - start
                    if step > 0:
                        rate = (now - last_time) / 32
                        if measured_rate is None:
                            measured_rate = rate
                        else:
                            measured_rate = 0.85 * measured_rate + 0.15 * rate
                    last_time = now
                    if elapsed >= budget:
                        stop = True
                        break

                    timed_progress = max(
                        0.0,
                        (now - train_start) / max(
                            1.0, budget - (train_start - start)
                        ),
                    )
                    progress = min(
                        1.0,
                        max(progress, timed_progress, step / max_steps),
                    )
                    if progress < 0.80:
                        strength = 1.0
                    else:
                        strength = 1.0 - 0.55 * (progress - 0.80) / 0.20
                    mix_strength = min(
                        1.0, max(0.0, (0.95 - progress) / 0.15)
                    )
                    controls[0].fill_(strength)
                    controls[1].fill_(mix_strength)

                if step < warm_steps:
                    lr = peak_lr * (step + 1) / warm_steps
                else:
                    warm_fraction = min(
                        0.15,
                        max(
                            warm_steps / max_steps,
                            warm_steps * (measured_rate or 0.0) / budget,
                        ),
                    )
                    phase = min(
                        1.0,
                        max(
                            0.0,
                            (progress - warm_fraction) / (1.0 - warm_fraction),
                        ),
                    )
                    lr = peak_lr * (
                        0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * phase))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                static_indices.copy_(order[j * batch:(j + 1) * batch])
                if cuda and step == 5:
                    optimizer.zero_grad(set_to_none=True)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        graph, stream=torch.cuda.current_stream()
                    ):
                        forward_backward()
                    graph.replay()
                elif graph is not None:
                    graph.replay()
                else:
                    forward_backward()

                optimizer.step()
                step += 1
                if step % 4 == 0:
                    decay = min(0.996, (1.0 + step) / (20.0 + step))
                    update_ema(1.0 - decay ** 4)

            if stop:
                break

        if cuda:
            torch.cuda.synchronize()
        if step < 4:
            ema.load_state_dict(net.state_dict())
        ema.eval()
        return ema

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self._predict_graph = None
        self.net = None
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device,
        )
        labels = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )
        pixel_sum = torch.zeros(3, device=self.device, dtype=torch.float64)
        square_sum = torch.zeros_like(pixel_sum)
        for part in images.split(2048):
            values = part.float().mul_(1.0 / 255.0)
            pixel_sum.add_(values.sum((0, 1, 2), dtype=torch.float64))
            square_sum.add_(
                values.square().sum((0, 1, 2), dtype=torch.float64)
            )
        count = images.shape[0] * 32 * 32
        mean = pixel_sum / count
        std = (square_sum / count - mean.square()).clamp_min(1e-6).sqrt()
        self.mean = mean.float().view(1, 1, 1, 3)
        self.std = std.float().view(1, 1, 1, 3)

        if cuda:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.net = self._train(images, labels, start)
            torch.cuda.current_stream().wait_stream(stream)
        else:
            self.net = self._train(images, labels, start)

        del images, labels
        self.net.eval()
        self.net.requires_grad_(False)
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self.net.half()
        self._prepare_inference()
        return self

    @torch.inference_mode()
    def _views(self, images):
        x = (images.float() * (1.0 / 255.0) - self.mean) / self.std
        x = x.permute(0, 3, 1, 2)
        p = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = torch.stack(
            (
                x,
                p[:, :, 0:32, 2:34],
                p[:, :, 4:36, 2:34],
                p[:, :, 2:34, 0:32],
                p[:, :, 2:34, 4:36],
            ),
            dim=1,
        )
        views = torch.cat((views, views.flip(-1)), dim=1)
        views = views.reshape(-1, 3, 32, 32)
        if self.device.type == "cuda":
            views = views.to(
                dtype=torch.float16, memory_format=torch.channels_last
            )
        else:
            views = views.contiguous(memory_format=torch.channels_last)
        logits = self.net(views).float().reshape(images.shape[0], 10, -1)
        pair = logits[:, :5] + logits[:, 5:]
        scores = pair[:, 0] * 4.0 + pair[:, 1:].sum(dim=1)
        return scores.argmax(dim=1)

    @torch.inference_mode()
    def _prepare_inference(self):
        self._predict_graph = None
        if self.device.type != "cuda":
            return
        self._input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._views(self._input)
        stream.synchronize()
        self._predict_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._predict_graph, stream=stream):
            self._output = self._views(self._input)
        torch.cuda.current_stream().wait_stream(stream)
        self._predict_graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        images = torch.as_tensor(
            np.ascontiguousarray(X), dtype=torch.uint8, device=self.device
        )
        if self._predict_graph is not None:
            if n == 1:
                self._input.copy_(images)
                self._predict_graph.replay()
                return self.classes[self._output.cpu().numpy()]
            result = torch.empty(n, dtype=torch.long, device=self.device)
            for i in range(n):
                self._input.copy_(images[i:i + 1])
                self._predict_graph.replay()
                result[i:i + 1].copy_(self._output)
            return self.classes[result.cpu().numpy()]
        result = torch.cat(
            [self._views(part) for part in images.split(16)]
        )
        return self.classes[result.cpu().numpy()]
