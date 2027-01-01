import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, incoming, outgoing, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            incoming, outgoing, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outgoing)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outgoing),
            )
            if incoming != outgoing or stride != 1
            else nn.Identity()
        )

    def forward(self, x):
        residual = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        widths = (80, 160, 320, 640)
        self.conv = nn.Conv2d(3, widths[0], 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(widths[0])
        blocks = []
        incoming = widths[0]
        for stage, outgoing in enumerate(widths):
            blocks.append(_Block(incoming, outgoing, 1 if stage == 0 else 2))
            blocks.append(_Block(outgoing, outgoing))
            incoming = outgoing
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(widths[-1], classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for block in self.blocks:
            nn.init.zeros_(block.bn2.weight)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)), inplace=True)
        x = self.blocks(x)
        return self.fc(x.mean(dim=(2, 3)))


class Classifier:
    def __init__(self):
        self.net = None
        self.cache = OrderedDict()
        self.cache_size = 16384
        self.graph = None
        self.constant = False

    def _normalize(self, x):
        return (x - self.mean) * self.inv_std

    def _augment(self, images):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        x = padded.permute(0, 2, 3, 1)[
            self.sample_indices[:n], rows, cols
        ].permute(0, 3, 1, 2)

        active = (
            torch.rand(n, 1, 1, 1, device=self.device) < 0.8
        ).float()
        brightness = 1.0 + active * (
            torch.rand(n, 1, 1, 1, device=self.device) * 0.4 - 0.2
        )
        contrast = 1.0 + active * (
            torch.rand(n, 1, 1, 1, device=self.device) * 0.4 - 0.2
        )
        saturation = 1.0 + active * (
            torch.rand(n, 1, 1, 1, device=self.device) * 0.4 - 0.2
        )
        x = x * brightness
        center = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - center) * contrast + center
        gray = (
            0.299 * x[:, 0:1]
            + 0.587 * x[:, 1:2]
            + 0.114 * x[:, 2:3]
        )
        x = gray + saturation * (x - gray)
        x = x.clamp_(0.0, 1.0)
        return self._normalize(x).contiguous(
            memory_format=torch.channels_last
        )

    @torch.no_grad()
    def _update_ema(self, decay):
        torch._foreach_mul_(self.ema_parameters, decay)
        torch._foreach_add_(
            self.ema_parameters, self.train_parameters, alpha=1.0 - decay
        )
        torch._foreach_lerp_(
            self.ema_float_buffers, self.train_float_buffers, 1.0 - decay
        )
        for destination, source in zip(
            self.ema_integer_buffers, self.train_integer_buffers
        ):
            destination.copy_(source)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        training_deadline = start + 3970.0
        calibration_deadline = start + 4100.0

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.cache.clear()
        self.graph = None
        self.net = None
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.cuda = self.device.type == "cuda"

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded)
        if n == 0:
            raise ValueError("Training data must not be empty.")
        if np.shape(X_train) != (n, 32, 32, 3):
            raise ValueError("Expected training images of shape (N, 32, 32, 3).")
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(math.ceil(total * 0.10)))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device,
        )
        targets = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )
        batch_size = 256 if self.cuda else 128
        steps_per_epoch = math.ceil(n / batch_size)

        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.inv_std = torch.tensor(
            [1.0 / 0.2675, 1.0 / 0.2565, 1.0 / 0.2761],
            device=self.device,
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)
        self.sample_indices = torch.arange(
            batch_size, device=self.device
        )[:, None, None]

        self.net = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.ema = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.ema.load_state_dict(self.net.state_dict())
        self.ema.requires_grad_(False).eval()

        self.train_parameters = list(self.net.parameters())
        self.ema_parameters = list(self.ema.parameters())
        self.train_float_buffers = [
            b for b in self.net.buffers() if b.is_floating_point()
        ]
        self.ema_float_buffers = [
            b for b in self.ema.buffers() if b.is_floating_point()
        ]
        self.train_integer_buffers = [
            b for b in self.net.buffers() if not b.is_floating_point()
        ]
        self.ema_integer_buffers = [
            b for b in self.ema.buffers() if not b.is_floating_point()
        ]

        optimizer = torch.optim.SGD(
            [
                {
                    "params": [
                        p for p in self.net.parameters() if p.ndim > 1
                    ],
                    "weight_decay": 5e-4,
                },
                {
                    "params": [
                        p for p in self.net.parameters() if p.ndim <= 1
                    ],
                    "weight_decay": 0.0,
                },
            ],
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )

        maximum_epochs = 300
        target_epochs = maximum_epochs
        epoch_times = []
        global_step = 0
        finished = False
        schedule_start = time.monotonic()
        warmup_end = None
        self.net.train()

        for epoch in range(maximum_epochs):
            epoch_start = time.monotonic()
            if epoch_start >= training_deadline or epoch >= target_epochs:
                break

            if epoch == 3:
                epoch_seconds = sum(epoch_times[1:]) / len(epoch_times[1:])
                remaining = training_deadline - epoch_start
                target_epochs = min(
                    maximum_epochs,
                    max(
                        epoch + 2,
                        epoch + int(remaining / (epoch_seconds * 1.06)),
                    ),
                )

            order = torch.randperm(n, device=self.device)
            for step, indices in enumerate(order.split(batch_size)):
                now = time.monotonic()
                if step % 8 == 0 and now >= training_deadline:
                    finished = True
                    break

                position = epoch + step / steps_per_epoch
                warmup = min(5.0, max(1.0, target_epochs * 0.05))
                if position < warmup:
                    lr = 0.2 * (0.1 + 0.9 * position / warmup)
                    progress = 0.0
                else:
                    if warmup_end is None:
                        warmup_end = now
                    epoch_progress = (position - warmup) / max(
                        1.0, target_epochs - warmup
                    )
                    wall_progress = (now - warmup_end) / max(
                        1.0, training_deadline - warmup_end
                    )
                    progress = min(
                        1.0, max(0.0, epoch_progress, wall_progress)
                    )
                    lr = 0.0002 + 0.5 * (0.2 - 0.0002) * (
                        1.0 + math.cos(math.pi * progress)
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[indices])
                y = targets[indices]
                count = len(indices)
                permutation = torch.randperm(count, device=self.device)
                choice = self.rng.random()
                strength = 1.0 - 0.75 * min(
                    1.0, max(0.0, (progress - 0.85) / 0.15)
                )
                lam = 1.0

                if choice < 0.55 * strength:
                    sampled = float(self.rng.beta(1.0, 1.0))
                    side = int(32 * math.sqrt(1.0 - sampled))
                    cx = int(self.rng.integers(0, 32))
                    cy = int(self.rng.integers(0, 32))
                    x1 = max(0, cx - side // 2)
                    x2 = min(32, cx + (side + 1) // 2)
                    y1 = max(0, cy - side // 2)
                    y2 = min(32, cy + (side + 1) // 2)
                    x[:, :, y1:y2, x1:x2] = x[
                        permutation, :, y1:y2, x1:x2
                    ]
                    lam = 1.0 - (x2 - x1) * (y2 - y1) / 1024.0
                elif choice < 0.80 * strength:
                    lam = float(self.rng.beta(0.2, 0.2))
                    x = x * lam + x[permutation] * (1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda,
                ):
                    logits = self.net(x)
                    loss = F.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, y[permutation], label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()
                global_step += 1

                if global_step % 8 == 0:
                    updates = global_step // 8
                    decay = min(
                        math.exp(-8.0 / (steps_per_epoch * 2.0)),
                        (1.0 + updates) / (10.0 + updates),
                    )
                    self._update_ema(decay)

            if self.cuda:
                torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - epoch_start)
            if finished:
                break

        if global_step < 8:
            self.ema.load_state_dict(self.net.state_dict())
        elif global_step % 8:
            self._update_ema(0.99)

        del optimizer
        del self.train_parameters
        del self.ema_parameters
        del self.train_float_buffers
        del self.ema_float_buffers
        del self.train_integer_buffers
        del self.ema_integer_buffers
        self.net = self.ema
        del self.ema
        self.net.eval()

        batch_norms = [
            module
            for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        old_momenta = [module.momentum for module in batch_norms]
        for module in batch_norms:
            module.reset_running_stats()
            module.momentum = None
            module.train()

        with torch.no_grad():
            calibration_order = torch.randperm(n, device=self.device)
            for number, indices in enumerate(
                calibration_order[:min(n, 16384)].split(batch_size)
            ):
                if number > 0 and time.monotonic() >= calibration_deadline:
                    break
                x = images[indices].permute(0, 3, 1, 2).float()
                x = self._normalize(x.mul_(1.0 / 255.0)).contiguous(
                    memory_format=torch.channels_last
                )
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda,
                ):
                    self.net(x)
                if self.cuda and number % 8 == 7:
                    torch.cuda.synchronize()

        for module, momentum in zip(batch_norms, old_momenta):
            module.momentum = momentum
            module.eval()

        del images
        del targets
        self.net.eval()
        self._fuse()
        if self.cuda:
            self.net.half()
        self.net.requires_grad_(False)
        self._prepare_inference()
        self.fit_seconds = time.monotonic() - start
        self.trained_epochs = len(epoch_times)
        self.training_seconds = time.monotonic() - schedule_start
        return self

    def _fuse(self):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.net.conv = fuse(self.net.conv, self.net.bn)
        self.net.bn = nn.Identity()
        for block in self.net.blocks:
            block.conv1 = fuse(block.conv1, block.bn1)
            block.bn1 = nn.Identity()
            block.conv2 = fuse(block.conv2, block.bn2)
            block.bn2 = nn.Identity()
            if isinstance(block.shortcut, nn.Sequential):
                block.shortcut[0] = fuse(
                    block.shortcut[0], block.shortcut[1]
                )
                block.shortcut[1] = nn.Identity()

    def _inference_forward(self, image):
        x = image.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = self._normalize(x)
        x = torch.cat((x, x.flip(-1)), dim=0)
        if self.cuda:
            x = x.half()
        x = x.contiguous(memory_format=torch.channels_last)
        logits = self.net(x).float()
        return logits.mean(dim=0).argmax()

    @torch.no_grad()
    def _prepare_inference(self):
        self.graph = None
        if not self.cuda:
            return

        self.static_image = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.host_image = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.host_array = self.host_image.numpy()

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(5):
                self._inference_forward(self.static_image)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_prediction = self._inference_forward(
                self.static_image
            )
        for _ in range(3):
            self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or tuple(images.shape[1:]) != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")

        if self.constant:
            return np.full(
                len(images), self.classes[0], dtype=self.classes.dtype
            )
        if self.net is None:
            raise RuntimeError("Call fit before predict.")

        result = np.empty(len(images), dtype=self.classes.dtype)
        for index, image in enumerate(images):
            key = image.tobytes()
            if key in self.cache:
                result[index] = self.cache[key]
                self.cache.move_to_end(key)
                continue

            if self.cuda:
                np.copyto(self.host_array[0], image)
                self.static_image.copy_(self.host_image, non_blocking=True)
                self.graph.replay()
                predicted_index = int(self.static_prediction.item())
            else:
                tensor = torch.from_numpy(
                    np.ascontiguousarray(image)
                ).unsqueeze(0)
                predicted_index = int(self._inference_forward(tensor).item())

            label = self.classes[predicted_index]
            result[index] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)

        return result
