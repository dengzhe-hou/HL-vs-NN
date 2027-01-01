import math
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _WideBlock(nn.Module):
    def __init__(self, channels_in, channels_out, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(channels_in)
        self.conv1 = nn.Conv2d(
            channels_in, channels_out, 3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(channels_out)
        self.conv2 = nn.Conv2d(
            channels_out, channels_out, 3, padding=1, bias=False
        )
        self.shortcut = (
            nn.Conv2d(channels_in, channels_out, 1, stride=stride, bias=False)
            if channels_in != channels_out or stride != 1
            else None
        )

    def forward(self, x):
        z = F.silu(self.bn1(x))
        shortcut = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z)))
        return shortcut + z


class _WideResNet(nn.Module):
    def __init__(self, classes, width=10, blocks=4):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        layers = []
        channels = 16
        for stage, out_channels in enumerate((16 * width, 32 * width, 64 * width)):
            for block in range(blocks):
                stride = 2 if stage > 0 and block == 0 else 1
                layers.append(_WideBlock(channels, out_channels, stride))
                channels = out_channels
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(channels)
        self.fc = nn.Linear(channels, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = F.silu(self.bn(x))
        return self.fc(x.mean(dim=(2, 3)))


class _Augmentation:
    def __init__(self, images, targets, batch, mean, std):
        self.device = images.device
        self.batch = batch
        self.targets = targets
        self.mean = mean
        self.std = std

        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        self.images = (
            F.pad(x, (4, 4, 4, 4), mode="reflect")
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        axis = torch.arange(32, device=self.device)
        self.rows = axis.view(1, 32, 1)
        self.cols = axis.view(1, 1, 32)
        self.grid_x = ((self.cols.float() + 0.5) / 16.0 - 1.0)
        self.grid_y = ((self.rows.float() + 0.5) / 16.0 - 1.0)
        self.gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=self.device
        ).view(1, 3, 1, 1)

    def _crop(self, indices):
        n = indices.shape[0]
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = self.rows + offsets[0]
        cols = torch.where(flip, 31 - self.cols, self.cols) + offsets[1]
        return self.images[indices[:, None, None], rows, cols].permute(0, 3, 1, 2)

    def _geometry(self, x, strength):
        n = x.shape[0]
        d = self.device
        op = torch.randint(9, (n, 1, 1), device=d)
        magnitude = (0.3 + 0.7 * torch.rand((n, 1, 1), device=d)) * strength
        sign = torch.where(torch.rand((n, 1, 1), device=d) < 0.5, -1.0, 1.0)
        amount = magnitude * sign

        angle = (op == 0) * amount * (math.pi / 7.5)
        sine = torch.sin(angle)
        cosine = torch.cos(angle)
        shear_x = (op == 1) * amount * 0.30
        shear_y = (op == 2) * amount * 0.30
        shift_x = (op == 3) * amount * 0.48
        shift_y = (op == 4) * amount * 0.48

        gx = cosine * self.grid_x + (shear_x - sine) * self.grid_y + shift_x
        gy = (sine + shear_y) * self.grid_x + cosine * self.grid_y + shift_y
        grid = torch.stack((gx, gy), dim=-1)

        return F.grid_sample(
            x - self.mean,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).add_(self.mean)

    def _color(self, x, strength):
        n = x.shape[0]
        d = self.device
        shape = (n, 1, 1, 1)
        op = torch.randint(12, shape, device=d)
        magnitude = (0.25 + 0.75 * torch.rand(shape, device=d)) * strength
        direction = torch.where(torch.rand(shape, device=d) < 0.5, -1.0, 1.0)
        delta = direction * magnitude

        gray = (x * self.gray_weights).sum(dim=1, keepdim=True)
        center = gray.mean(dim=(2, 3), keepdim=True)

        y = torch.where(op == 0, x * (1.0 + 0.75 * delta), x)
        y = torch.where(op == 1, x + (x - center) * (0.85 * delta), y)
        y = torch.where(op == 2, x + (x - gray) * (0.90 * delta), y)

        low = x.amin(dim=(2, 3), keepdim=True)
        high = x.amax(dim=(2, 3), keepdim=True)
        contrast = (x - low) / (high - low).clamp_min(1.0 / 255.0)
        contrast = torch.where(high > low, contrast, x)
        y = torch.where(op == 3, contrast, y)

        threshold = 1.0 - 0.72 * magnitude
        solar = torch.where(x >= threshold, 1.0 - x, x)
        y = torch.where(op == 4, solar, y)

        levels = torch.exp2((8.0 - 4.0 * magnitude).round())
        poster = (x * (255.0 / 256.0) * levels).floor() / levels
        y = torch.where(op == 5, poster, y)

        blur = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
        y = torch.where(op == 6, x + (x - blur) * (1.5 * delta), y)

        y = torch.where(op == 7, x + 0.18 * delta, y)

        channel_delta = (
            torch.rand((n, 3, 1, 1), device=d) - 0.5
        ) * (0.24 * magnitude)
        y = torch.where(op == 8, x + channel_delta, y)

        return y.clamp_(0.0, 1.0)

    def __call__(self, indices, strength, cutmix_probability, cutout_size):
        x = self._crop(indices)
        x = self._geometry(x, strength)
        x = self._color(x, strength)
        x = (x - self.mean) / self.std
        labels = self.targets[indices]

        n = indices.shape[0]
        d = self.device
        shape = (n, 1, 1)
        use_mix = torch.rand(shape, device=d) < cutmix_probability
        partner = torch.randperm(n, device=d)

        mix_size = (32.0 * torch.sqrt(torch.rand(shape, device=d))).round().long()
        size = torch.where(use_mix, mix_size, cutout_size)
        cy = torch.randint(32, shape, device=d)
        cx = torch.randint(32, shape, device=d)
        y0 = (cy - size // 2).clamp_min(0)
        y1 = (cy + (size + 1) // 2).clamp_max(32)
        x0 = (cx - size // 2).clamp_min(0)
        x1 = (cx + (size + 1) // 2).clamp_max(32)

        mask = (
            (self.rows >= y0)
            & (self.rows < y1)
            & (self.cols >= x0)
            & (self.cols < x1)
        )
        replacement = x[partner] * use_mix[:, None]
        x = torch.where(mask[:, None], replacement, x)
        fraction = (
            ((y1 - y0) * (x1 - x0)).float() * use_mix * (1.0 / 1024.0)
        ).view(n, 1)
        labels = torch.lerp(labels, labels[partner], fraction)

        return x.contiguous(memory_format=torch.channels_last), labels


class Classifier:
    def __init__(self):
        default_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(os.getenv("HL_DEVICE", default_device))
        self.batch = 256
        self._graph = None
        self._static_input = None
        self._static_output = None

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self._graph = None
        self._static_input = None
        self._static_output = None
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)
        classes = len(self.classes)
        n = len(labels)
        d = self.device
        cuda = d.type == "cuda"
        batch = min(self.batch, n)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=d
        )
        label_tensor = torch.as_tensor(labels, dtype=torch.long, device=d)
        targets = F.one_hot(label_tensor, num_classes=classes).float()
        targets.mul_(0.95).add_(0.05 / classes)

        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=d
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=d
        ).view(1, 3, 1, 1)

        augment = _Augmentation(images, targets, batch, self.mean, self.std)
        del images

        net = _WideResNet(classes).to(
            device=d, memory_format=torch.channels_last
        )
        ema = _WideResNet(classes).to(
            device=d, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        source_values = [
            v for v in net.state_dict().values() if v.is_floating_point()
        ]
        averaged_values = [
            v for v in ema.state_dict().values() if v.is_floating_point()
        ]

        max_lr = 0.16 * batch / 256.0
        optimizer = torch.optim.SGD(
            net.parameters(),
            lr=max_lr / 20.0,
            momentum=0.9,
            nesterov=True,
            weight_decay=5.0e-4,
            fused=cuda,
        )

        steps_per_epoch = max(1, n // batch)
        max_epochs = 400
        warmup_steps = 5 * steps_per_epoch
        update_interval = 5
        step = 0
        epoch = 0
        progress = 0.0
        training_budget = 4040.0
        deadline = start + 4130.0
        ema_updates = 0
        epoch_duration = None
        stopped = False

        while epoch < max_epochs:
            epoch_start = time.monotonic()
            elapsed = epoch_start - start
            if elapsed >= training_budget and epoch > 0:
                break

            if epoch_duration is not None:
                remaining_epochs = max(
                    1.0, (training_budget - elapsed) / epoch_duration
                )
                remaining_epochs = min(
                    float(max_epochs - epoch), remaining_epochs
                )
                progress_step = (1.0 - progress) / remaining_epochs
            else:
                progress_step = 1.0 / max_epochs

            order = torch.randperm(n, device=d)
            fade = min(1.0, max(0.0, (progress - 0.85) / 0.15))
            strength = 0.90 - 0.42 * fade
            cutmix_probability = 0.48 * (1.0 - fade)
            cutout_size = int(round(16.0 - 6.0 * fade))

            for j in range(steps_per_epoch):
                current_progress = min(
                    1.0, progress + progress_step * j / steps_per_epoch
                )
                if step < warmup_steps:
                    lr = max_lr * (0.05 + 0.95 * (step + 1) / warmup_steps)
                else:
                    lr = max_lr * (
                        0.001
                        + 0.999 * 0.5 * (1.0 + math.cos(math.pi * current_progress))
                    )
                optimizer.param_groups[0]["lr"] = lr

                indices = order[j * batch:(j + 1) * batch]
                x, y = augment(
                    indices, strength, cutmix_probability, cutout_size
                )
                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type=d.type, dtype=torch.bfloat16, enabled=cuda
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits.float(), y)

                loss.backward()
                optimizer.step()
                step += 1

                if step % update_interval == 0:
                    ema_updates += 1
                    decay = min(
                        0.995 ** update_interval,
                        (1.0 + ema_updates) / (10.0 + ema_updates),
                    )
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            averaged_values, source_values, 1.0 - decay
                        )

                if step % 50 == 0:
                    if cuda:
                        torch.cuda.synchronize(d)
                    if time.monotonic() >= deadline:
                        stopped = True
                        break

            if cuda:
                torch.cuda.synchronize(d)

            duration = time.monotonic() - epoch_start
            if epoch_duration is None or epoch == 1:
                epoch_duration = duration
            else:
                epoch_duration = 0.80 * epoch_duration + 0.20 * duration

            epoch += 1
            progress = min(1.0, progress + progress_step)
            if stopped or progress >= 1.0:
                break

        if ema_updates == 0:
            ema.load_state_dict(net.state_dict())

        optimizer.zero_grad(set_to_none=True)
        del optimizer, net, source_values, averaged_values
        del augment, targets, label_tensor, order, x, y, logits, loss

        self.net = ema.eval()
        if cuda:
            self.net.half()
            self.mean = self.mean.half()
            self.std = self.std.half()
            torch.cuda.empty_cache()
            self._prepare_inference()

        return self

    def _inference_logits(self, images):
        dtype = self.mean.dtype
        x = images.permute(0, 3, 1, 2).to(dtype=dtype)
        x = (x * (1.0 / 255.0) - self.mean) / self.std
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        views = torch.cat(
            (
                x,
                padded[:, :, :32, 1:33],
                padded[:, :, 2:34, 1:33],
                padded[:, :, 1:33, :32],
                padded[:, :, 1:33, 2:34],
            ),
            dim=0,
        )
        views = torch.cat((views, views.flip(3)), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)
        logits = self.net(views).float()
        logits = logits.reshape(2, 5, images.shape[0], -1).mean(dim=0)
        return 0.60 * logits[0] + 0.10 * logits[1:].sum(dim=0)

    @torch.no_grad()
    def _prepare_inference(self):
        d = self.device
        self._static_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=d
        )
        with torch.cuda.device(d):
            stream = torch.cuda.Stream(device=d)
            stream.wait_stream(torch.cuda.current_stream(d))
            with torch.cuda.stream(stream):
                for _ in range(4):
                    self._inference_logits(self._static_input)
            torch.cuda.current_stream(d).wait_stream(stream)
            torch.cuda.synchronize(d)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self._inference_logits(self._static_input).argmax(dim=1)
            self._graph = graph
            self._static_output = output
            self._graph.replay()
            torch.cuda.synchronize(d)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        n = len(images)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        images = np.ascontiguousarray(images, dtype=np.uint8)
        if self._graph is not None:
            if n == 1:
                self._static_input.copy_(torch.from_numpy(images))
                self._graph.replay()
                index = self._static_output.item()
                return self.classes[index:index + 1].copy()

            inputs = torch.as_tensor(images, device=self.device)
            outputs = torch.empty(n, device=self.device, dtype=torch.long)
            for i in range(n):
                self._static_input.copy_(inputs[i:i + 1])
                self._graph.replay()
                outputs[i:i + 1].copy_(self._static_output)
            return self.classes[outputs.cpu().numpy()]

        outputs = []
        for i in range(n):
            x = torch.as_tensor(images[i:i + 1], device=self.device)
            outputs.append(self._inference_logits(x).argmax(dim=1))
        return self.classes[torch.cat(outputs).cpu().numpy()]
