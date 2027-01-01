import os
import time
import math
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    expansion = 1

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
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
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


class _ResNet18(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._stage(64, 64, 1)
        self.layer2 = self._stage(64, 128, 2)
        self.layer3 = self._stage(128, 256, 2)
        self.layer4 = self._stage(256, 512, 2)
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

    @staticmethod
    def _stage(in_channels, out_channels, stride):
        return nn.Sequential(
            _Block(in_channels, out_channels, stride),
            _Block(out_channels, out_channels),
        )

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(x.mean(dim=(2, 3)))

    def fuse(self):
        self.eval()
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.conv1 = fuse(self.conv1, self.bn1)
        self.bn1 = nn.Identity()
        for module in self.modules():
            if isinstance(module, _Block):
                module.conv1 = fuse(module.conv1, module.bn1)
                module.bn1 = nn.Identity()
                module.conv2 = fuse(module.conv2, module.bn2)
                module.bn2 = nn.Identity()
                if isinstance(module.shortcut, nn.Sequential):
                    module.shortcut = nn.Sequential(
                        fuse(module.shortcut[0], module.shortcut[1])
                    )
        return self


class Classifier:
    def __init__(self):
        self.cache = OrderedDict()
        self.cache_capacity = 16384

    def _crop_flip(self, images):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        n = x.shape[0]
        offsets = torch.randint(0, 9, (2, n, 1, 1), device=self.device)
        axis = self.axis
        rows = offsets[0] + axis.view(1, 32, 1)
        flipped = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flipped, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        batch = torch.arange(n, device=self.device).view(n, 1, 1)
        return x.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 3, 1, 2)

    def _augment(self, images, strength):
        x = self._crop_flip(images)
        n = x.shape[0]
        for _ in range(2):
            operation = torch.randint(0, 8, (n, 1, 1, 1), device=self.device)
            amount = (
                torch.rand(n, 1, 1, 1, device=self.device) * 2.0 - 1.0
            ) * (0.45 * strength)
            factor = 1.0 + amount
            gray = (
                x[:, 0:1] * 0.299
                + x[:, 1:2] * 0.587
                + x[:, 2:3] * 0.114
            )
            center = gray.mean(dim=(2, 3), keepdim=True)

            x = torch.where(operation == 0, x * factor, x)
            x = torch.where(operation == 1, (x - center) * factor + center, x)
            x = torch.where(operation == 2, (x - gray) * factor + gray, x)

            threshold = 0.85 - 0.15 * strength
            solarized = torch.where(x >= threshold, 1.0 - x, x)
            x = torch.where(operation == 3, solarized, x)

            posterized = torch.floor(x.clamp(0, 1) * 255.0 / 8.0) * (
                8.0 / 255.0
            )
            x = torch.where(operation == 4, posterized, x)

            lo = x.amin(dim=(2, 3), keepdim=True)
            hi = x.amax(dim=(2, 3), keepdim=True)
            autocontrast = (x - lo) / (hi - lo).clamp_min(1.0 / 255.0)
            x = torch.where(operation == 5, autocontrast, x)

            smooth = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
            sharpened = x + amount * (x - smooth)
            x = torch.where(operation == 6, sharpened, x)
            x = x.clamp_(0, 1)

        return (x - self.mean) / self.std

    @torch.no_grad()
    def _update_ema(self, network, averaged, decay):
        torch._foreach_mul_(self.ema_parameters, decay)
        torch._foreach_add_(
            self.ema_parameters, self.train_parameters, alpha=1.0 - decay
        )
        for destination, source in zip(averaged.buffers(), network.buffers()):
            destination.copy_(source)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4090.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        rng = np.random.default_rng(int(seed))

        requested_device = os.getenv("HL_DEVICE")
        self.device = torch.device(
            requested_device
            if requested_device
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        use_cuda = self.device.type == "cuda"
        if use_cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            total_memory = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(total_memory * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                (total_memory - reserve) / total_memory, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        images_numpy = np.asarray(X_train, dtype=np.uint8)
        if images_numpy.ndim != 4 or images_numpy.shape[1:] != (32, 32, 3):
            raise ValueError("Expected uint8 NHWC images of shape (N, 32, 32, 3).")
        if len(labels) != len(images_numpy) or len(labels) == 0:
            raise ValueError("Training images and labels must have equal nonzero length.")

        self.cache.clear()
        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)
        images = torch.as_tensor(
            np.ascontiguousarray(images_numpy), device=self.device
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)

        network = _ResNet18(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        averaged = _ResNet18(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        averaged.load_state_dict(network.state_dict())
        averaged.requires_grad_(False)
        averaged.eval()
        self.train_parameters = list(network.parameters())
        self.ema_parameters = list(averaged.parameters())

        decay_parameters = []
        other_parameters = []
        for parameter in network.parameters():
            (decay_parameters if parameter.ndim > 1 else other_parameters).append(
                parameter
            )
        batch_size = min(256 if use_cuda else 128, len(labels))
        base_lr = 0.15 * batch_size / 128.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay_parameters, "weight_decay": 5e-4},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
        steps_per_epoch = math.ceil(len(labels) / batch_size)
        max_epochs = 260
        planned_epochs = max_epochs
        global_step = 0
        epoch_times = []
        training_start = time.monotonic()
        finished = False
        network.train()

        for epoch in range(max_epochs):
            epoch_start = time.monotonic()
            if epoch >= planned_epochs or epoch_start >= deadline:
                break
            if epoch == 5:
                seconds_per_epoch = sum(epoch_times[-3:]) / 3.0
                remaining_epochs = int(
                    0.94 * (deadline - epoch_start) / max(seconds_per_epoch, 0.01)
                )
                planned_epochs = min(max_epochs, max(epoch + 1, epoch + remaining_epochs))

            order = torch.randperm(len(labels), device=self.device)
            for batch_number, indices in enumerate(order.split(batch_size)):
                now = time.monotonic()
                if now >= deadline:
                    finished = True
                    break

                epoch_position = epoch + batch_number / steps_per_epoch
                epoch_progress = epoch_position / max(planned_epochs, 1)
                time_progress = (now - training_start) / max(
                    deadline - training_start, 1.0
                )
                progress = min(1.0, max(epoch_progress, time_progress))
                warmup = min(1.0, (global_step + 1) / (5 * steps_per_epoch))
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                learning_rate = base_lr * warmup * (0.002 + 0.998 * cosine)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                x = self._augment(images[indices], min(1.0, 0.5 + epoch / 20.0))
                y = targets[indices]
                n = len(indices)
                mix_probability = 0.8 if progress < 0.9 else 0.4
                mixed = n > 1 and rng.random() < mix_probability
                lam = 1.0
                second_targets = y
                if mixed:
                    permutation = torch.randperm(n, device=self.device)
                    second_targets = y[permutation]
                    if rng.random() < 0.65:
                        lam = float(rng.beta(1.0, 1.0))
                        cut_ratio = math.sqrt(1.0 - lam)
                        cut_w = int(32 * cut_ratio)
                        cut_h = int(32 * cut_ratio)
                        center_x = int(rng.integers(0, 32))
                        center_y = int(rng.integers(0, 32))
                        left = max(center_x - cut_w // 2, 0)
                        right = min(center_x + (cut_w + 1) // 2, 32)
                        top = max(center_y - cut_h // 2, 0)
                        bottom = min(center_y + (cut_h + 1) // 2, 32)
                        x[:, :, top:bottom, left:right] = x[
                            permutation, :, top:bottom, left:right
                        ]
                        lam = 1.0 - (right - left) * (bottom - top) / 1024.0
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x * lam + x[permutation] * (1.0 - lam)

                x = x.contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=use_cuda,
                ):
                    logits = network(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.1)
                    if mixed:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, second_targets, label_smoothing=0.1
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                global_step += 1

                if global_step % 5 == 0:
                    ema_decay = min(0.99, (1.0 + global_step) / (10.0 + global_step))
                    self._update_ema(network, averaged, ema_decay)

            if use_cuda:
                torch.cuda.synchronize(self.device)
            epoch_times.append(time.monotonic() - epoch_start)
            if finished:
                break

        if global_step < 5:
            averaged.load_state_dict(network.state_dict())
        self.net = averaged
        del optimizer, scaler, network
        self.train_parameters = []
        self.ema_parameters = []

        self.net.train()
        batch_norms = [
            module
            for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        old_momenta = [module.momentum for module in batch_norms]
        for module in batch_norms:
            module.reset_running_stats()
            module.momentum = None

        calibration_order = torch.randperm(len(labels), device=self.device)
        with torch.no_grad():
            for indices in calibration_order[: min(len(labels), 16384)].split(256):
                x = images[indices].permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
                x = ((x - self.mean) / self.std).contiguous(
                    memory_format=torch.channels_last
                )
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=use_cuda,
                ):
                    self.net(x)
                if time.monotonic() > start + 4160.0:
                    break
        for module, momentum in zip(batch_norms, old_momenta):
            module.momentum = momentum

        self.net.eval().fuse()
        self.inference_dtype = torch.float16 if use_cuda else torch.float32
        self.net.to(dtype=self.inference_dtype, memory_format=torch.channels_last)
        self.inference_mean = self.mean.to(dtype=self.inference_dtype)
        self.inference_std = self.std.to(dtype=self.inference_dtype)
        del images, targets

        if use_cuda:
            torch.backends.cudnn.benchmark = False
        with torch.inference_mode():
            warmup_image = torch.zeros(
                (1, 3, 32, 32),
                device=self.device,
                dtype=self.inference_dtype,
            ).contiguous(memory_format=torch.channels_last)
            for _ in range(3):
                self.net(warmup_image)
        if use_cuda:
            torch.cuda.synchronize(self.device)
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected uint8 NHWC images of shape (N, 32, 32, 3).")
        result = np.empty(len(images), dtype=self.classes.dtype)
        for index, image in enumerate(images):
            key = image.tobytes()
            if key in self.cache:
                result[index] = self.cache[key]
                self.cache.move_to_end(key)
                continue

            x = torch.as_tensor(
                np.ascontiguousarray(image), device=self.device
            ).permute(2, 0, 1).unsqueeze(0)
            x = x.to(dtype=self.inference_dtype).mul_(1.0 / 255.0)
            x = ((x - self.inference_mean) / self.inference_std).contiguous(
                memory_format=torch.channels_last
            )
            class_index = int(self.net(x).argmax(dim=1).item())
            label = self.classes[class_index]
            result[index] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_capacity:
                self.cache.popitem(last=False)
        return result
