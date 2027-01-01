import math
import os
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride, 1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, 1, 1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, 1, stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
            if stride != 1 or in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):
        residual = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


class _ResNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(64)
        blocks = []
        channels = 64
        for width, stride in ((64, 1), (128, 2), (256, 2), (512, 2)):
            blocks.append(_Block(channels, width, stride))
            blocks.append(_Block(width, width))
            channels = width
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(512, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, _Block):
                nn.init.zeros_(module.bn2.weight)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)), inplace=True)
        x = self.blocks(x)
        return self.fc(x.mean(dim=(2, 3)))

    def fuse(self):
        self.eval()
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.conv = fuse(self.conv, self.bn)
        self.bn = nn.Identity()
        for block in self.blocks:
            block.conv1 = fuse(block.conv1, block.bn1)
            block.bn1 = nn.Identity()
            block.conv2 = fuse(block.conv2, block.bn2)
            block.bn2 = nn.Identity()
            if isinstance(block.shortcut, nn.Sequential):
                block.shortcut = fuse(
                    block.shortcut[0], block.shortcut[1]
                )
        return self


class Classifier:
    def __init__(self):
        self.cache = OrderedDict()
        self.cache_limit = 16000

    def _augment(self, padded, indices):
        n = indices.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis.view(1, 32, 1)
        flips = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flips,
            31 - self.axis.view(1, 1, 32),
            self.axis.view(1, 1, 32),
        )
        x = padded[indices[:, None, None], rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ).float()
        return (x.mul_(1.0 / 255.0) - self.mean) / self.std

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        training_deadline = started + 4050.0
        torch.set_num_threads(1)
        requested_device = os.getenv("HL_DEVICE")
        self.device = torch.device(
            requested_device
            if requested_device
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.set_per_process_memory_fraction(0.75, self.device)
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        labels_array = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels_array, return_inverse=True)
        self.cache.clear()
        if len(encoded) == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(X_train) != len(encoded):
            raise ValueError("Images and labels must have equal lengths.")
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        source = np.ascontiguousarray(X_train, dtype=np.uint8)
        padded_array = np.pad(
            source, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="reflect"
        )
        padded = torch.as_tensor(padded_array, device=self.device)
        targets = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )
        del padded_array

        net = _ResNet(len(self.classes)).to(self.device)
        ema = _ResNet(len(self.classes)).to(self.device)
        if self.cuda:
            net = net.to(memory_format=torch.channels_last)
            ema = ema.to(memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.eval()
        ema.requires_grad_(False)
        net.train()

        decay_parameters = []
        other_parameters = []
        for parameter in net.parameters():
            (decay_parameters if parameter.ndim > 1 else other_parameters).append(
                parameter
            )
        optimizer = torch.optim.SGD(
            [
                {"params": decay_parameters, "weight_decay": 5e-4},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=self.cuda)
        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        buffers = list(net.buffers())
        ema_buffers = list(ema.buffers())

        batch_size = 256 if self.cuda else 128
        base_lr = 0.1 * batch_size / 128.0
        steps_per_epoch = math.ceil(len(encoded) / batch_size)
        planned_epochs = 240
        epoch_times = []
        progress = 0.0
        step = 0
        ema_updates = 0
        stop = False

        for epoch in range(planned_epochs):
            epoch_started = time.monotonic()
            if epoch_started >= training_deadline:
                break

            if epoch_times:
                typical_epoch = float(np.median(epoch_times[-5:]))
                remaining = training_deadline - epoch_started
                affordable = max(
                    1, int(remaining / max(typical_epoch * 1.04, 0.01))
                )
                planned_epochs = min(planned_epochs, epoch + affordable)

            order = torch.randperm(len(encoded), device=self.device)
            for batch_number, indices in enumerate(order.split(batch_size)):
                now = time.monotonic()
                if now >= training_deadline:
                    stop = True
                    break

                fraction = (epoch + batch_number / steps_per_epoch) / max(
                    planned_epochs, 1
                )
                progress = max(progress, min(1.0, fraction))
                warmup = min(1.0, (step + 1) / (5 * steps_per_epoch))
                lr = base_lr * warmup * (
                    0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(padded, indices)
                y = targets[indices]
                y_other = y
                mixing = 1.0
                choice = rng.random()
                strength = min(1.0, max(0.0, (0.97 - progress) / 0.12))

                if choice < 0.5 * strength:
                    permutation = torch.randperm(len(indices), device=self.device)
                    lam = float(rng.beta(1.0, 1.0))
                    side = int(32 * math.sqrt(1.0 - lam))
                    cx, cy = rng.integers(0, 32, size=2)
                    x1 = max(0, int(cx) - side // 2)
                    x2 = min(32, int(cx) + (side + 1) // 2)
                    y1 = max(0, int(cy) - side // 2)
                    y2 = min(32, int(cy) + (side + 1) // 2)
                    x[:, :, y1:y2, x1:x2] = x[
                        permutation, :, y1:y2, x1:x2
                    ]
                    mixing = 1.0 - ((x2 - x1) * (y2 - y1) / 1024.0)
                    y_other = y[permutation]
                elif choice < 0.7 * strength:
                    permutation = torch.randperm(len(indices), device=self.device)
                    mixing = float(rng.beta(0.2, 0.2))
                    x = x.mul(mixing).add_(
                        x[permutation], alpha=1.0 - mixing
                    )
                    y_other = y[permutation]
                elif rng.random() < 0.25 * strength:
                    cx, cy = rng.integers(0, 32, size=2)
                    x[
                        :,
                        :,
                        max(0, int(cy) - 8):min(32, int(cy) + 8),
                        max(0, int(cx) - 8):min(32, int(cx) + 8),
                    ] = 0

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self.cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                    if mixing != 1.0:
                        loss = mixing * loss + (1.0 - mixing) * F.cross_entropy(
                            logits, y_other, label_smoothing=0.05
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 5 == 0:
                    ema_updates += 1
                    ema_decay = min(0.98, (1.0 + ema_updates) / (10.0 + ema_updates))
                    with torch.no_grad():
                        torch._foreach_mul_(ema_parameters, ema_decay)
                        torch._foreach_add_(
                            ema_parameters, parameters, alpha=1.0 - ema_decay
                        )
                        for destination, current in zip(ema_buffers, buffers):
                            destination.copy_(current)

            if self.cuda:
                torch.cuda.synchronize(self.device)
            epoch_times.append(time.monotonic() - epoch_started)
            if stop or epoch + 1 >= planned_epochs:
                break

        if ema_updates == 0:
            ema.load_state_dict(net.state_dict())
        else:
            with torch.no_grad():
                for destination, current in zip(ema_buffers, buffers):
                    destination.copy_(current)

        self.net = ema.fuse()
        if self.cuda:
            self.net = self.net.half().to(memory_format=torch.channels_last)
        self.net.eval()
        self.inference_dtype = torch.float16 if self.cuda else torch.float32

        del optimizer, scaler, net, padded, targets
        del parameters, ema_parameters, buffers, ema_buffers
        if self.cuda:
            with torch.inference_mode():
                warm = torch.zeros(
                    (1, 3, 32, 32),
                    device=self.device,
                    dtype=self.inference_dtype,
                ).contiguous(memory_format=torch.channels_last)
                self.net(warm)
                self.net(warm)
            torch.cuda.synchronize(self.device)
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        n = len(images)
        result = np.empty(n, dtype=self.classes.dtype)
        if n == 0:
            return result
        if self.constant:
            result.fill(self.classes[0])
            return result

        missing = []
        positions = {}
        for i in range(n):
            key = images[i].tobytes()
            cached = self.cache.get(key)
            if cached is not None:
                result[i] = cached
                self.cache.move_to_end(key)
            elif key in positions:
                positions[key].append(i)
            else:
                positions[key] = [i]
                missing.append((key, i))

        for start in range(0, len(missing), 128):
            entries = missing[start:start + 128]
            indices = [entry[1] for entry in entries]
            batch = np.ascontiguousarray(images[indices])
            x = torch.as_tensor(batch, device=self.device)
            x = x.permute(0, 3, 1, 2).contiguous(
                memory_format=torch.channels_last
            ).float()
            x = ((x.mul_(1.0 / 255.0) - self.mean) / self.std).to(
                dtype=self.inference_dtype
            )
            predictions = self.net(x).argmax(dim=1).cpu().numpy()
            labels = self.classes[predictions]
            for (key, _), label in zip(entries, labels):
                for position in positions[key]:
                    result[position] = label
                self.cache[key] = label
                if len(self.cache) > self.cache_limit:
                    self.cache.popitem(last=False)
        return result
