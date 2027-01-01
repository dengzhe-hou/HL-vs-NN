import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.resnet import BasicBlock, ResNet


class _SEBlock(BasicBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        channels = self.conv2.out_channels
        hidden = max(16, channels // 16)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out * self.se(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class Classifier:
    def __init__(self):
        self.net = None
        self.cache = OrderedDict()
        self.cache_size = 16384
        self.graph = None

    def _make_net(self, classes):
        net = ResNet(
            _SEBlock, [2, 2, 2, 2],
            num_classes=classes, zero_init_residual=True
        )
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        return net

    def _normalize(self, x):
        return (x - self.mean) * self.inv_std

    def _augment(self, images, strength):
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

        active = (torch.rand(n, 1, 1, 1, device=self.device) < 0.8)
        magnitude = 0.3 * strength
        factors = 1.0 + active * (
            torch.rand(3, n, 1, 1, 1, device=self.device) * 2.0 - 1.0
        ) * magnitude
        x = x * factors[0]
        center = x.mean((1, 2, 3), keepdim=True)
        x = center + (x - center) * factors[1]
        gray = (
            0.299 * x[:, 0:1]
            + 0.587 * x[:, 1:2]
            + 0.114 * x[:, 2:3]
        )
        x = gray + (x - gray) * factors[2]
        grayscale = torch.rand(n, 1, 1, 1, device=self.device) < 0.025
        x = torch.where(grayscale, gray, x).clamp_(0.0, 1.0)
        return self._normalize(x).contiguous(memory_format=torch.channels_last)

    @torch.no_grad()
    def _update_ema(self, decay):
        torch._foreach_mul_(self.ema_parameters, decay)
        torch._foreach_add_(
            self.ema_parameters, self.train_parameters, alpha=1.0 - decay
        )
        for destination, source in zip(self.ema.buffers(), self.net.buffers()):
            if destination.is_floating_point():
                destination.lerp_(source, 1.0 - decay)
            else:
                destination.copy_(source)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.graph = None
        self.cache.clear()
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.cuda = self.device.type == "cuda"

        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(total * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        array = np.asarray(X_train)
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        if (
            array.ndim != 4
            or tuple(array.shape[1:]) != (32, 32, 3)
            or len(array) != len(encoded)
            or len(encoded) == 0
        ):
            raise ValueError("Expected nonempty NHWC 32x32 RGB images and labels.")

        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(array), dtype=torch.uint8, device=self.device
        )
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        n = len(encoded)
        batch_size = 256 if self.cuda else 128
        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).reshape(1, 3, 1, 1)
        self.inv_std = torch.tensor(
            [1.0 / 0.2675, 1.0 / 0.2565, 1.0 / 0.2761],
            device=self.device
        ).reshape(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)
        self.sample_indices = torch.arange(
            batch_size, device=self.device
        )[:, None, None]

        self.net = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.ema = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.ema.load_state_dict(self.net.state_dict())
        self.ema.requires_grad_(False).eval()
        self.train_parameters = list(self.net.parameters())
        self.ema_parameters = list(self.ema.parameters())

        decay_parameters = [
            p for p in self.train_parameters if p.ndim > 1
        ]
        other_parameters = [
            p for p in self.train_parameters if p.ndim <= 1
        ]
        peak_lr = 0.2 * batch_size / 256.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay_parameters, "weight_decay": 5e-4},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=peak_lr,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )

        maximum_epochs = 320
        target_epochs = maximum_epochs
        training_deadline = start + 4020.0
        steps_per_epoch = math.ceil(n / batch_size)
        epoch_times = []
        global_step = 0
        progress = 0.0
        stopped = False
        schedule_start = None
        self.net.train()

        for epoch in range(maximum_epochs):
            epoch_start = time.monotonic()
            if epoch_start >= training_deadline or epoch >= target_epochs:
                break

            if epoch == 3:
                average_epoch = sum(epoch_times[1:]) / 2.0
                remaining = training_deadline - epoch_start
                target_epochs = min(
                    maximum_epochs,
                    max(
                        epoch + 1,
                        epoch + int(remaining / (average_epoch * 1.06))
                    ),
                )
                schedule_start = epoch_start

            order = torch.randperm(n, device=self.device)
            for step, indices in enumerate(order.split(batch_size)):
                if step % 8 == 0:
                    if self.cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= training_deadline:
                        stopped = True
                        break

                position = epoch + step / steps_per_epoch
                if position < 3.0:
                    lr = peak_lr * (0.1 + 0.9 * position / 3.0)
                else:
                    epoch_progress = (position - 3.0) / max(
                        1.0, target_epochs - 3.0
                    )
                    time_progress = (
                        (time.monotonic() - schedule_start)
                        / max(1.0, training_deadline - schedule_start)
                    )
                    progress = min(
                        1.0, max(progress, epoch_progress, time_progress)
                    )
                    lr = peak_lr * (
                        0.001 + 0.4995 * (1.0 + math.cos(math.pi * progress))
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                tail = min(1.0, max(0.0, (progress - 0.88) / 0.12))
                x = self._augment(images[indices], 1.0 - 0.4 * tail)
                y = labels[indices]
                permutation = torch.randperm(len(indices), device=self.device)
                choice = float(self.rng.random())
                mix_probability = 0.9 - 0.5 * tail
                lam = 1.0

                if choice < mix_probability * 0.65:
                    side = math.sqrt(1.0 - float(self.rng.beta(1.0, 1.0)))
                    width = int(32 * side)
                    height = int(32 * side)
                    cx, cy = self.rng.integers(0, 32, size=2)
                    x1 = max(0, int(cx) - width // 2)
                    x2 = min(32, int(cx) + (width + 1) // 2)
                    y1 = max(0, int(cy) - height // 2)
                    y2 = min(32, int(cy) + (height + 1) // 2)
                    x[:, :, y1:y2, x1:x2] = x[
                        permutation, :, y1:y2, x1:x2
                    ]
                    lam = 1.0 - (x2 - x1) * (y2 - y1) / 1024.0
                elif choice < mix_probability:
                    lam = float(self.rng.beta(0.2, 0.2))
                    x = x * lam + x[permutation] * (1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda,
                ):
                    logits = self.net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, y[permutation], label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()
                global_step += 1

                if global_step % 5 == 0:
                    updates = global_step // 5
                    decay = min(0.99, (1.0 + updates) / (10.0 + updates))
                    self._update_ema(decay)

            if self.cuda:
                torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - epoch_start)
            if stopped:
                break

        if global_step < 5:
            self.ema.load_state_dict(self.net.state_dict())

        optimizer.zero_grad(set_to_none=True)
        del optimizer, decay_parameters, other_parameters
        del self.train_parameters, self.ema_parameters
        self.net = self.ema
        del self.ema
        self.net.eval()

        batch_norms = [
            module for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        old_momenta = [module.momentum for module in batch_norms]
        for module in batch_norms:
            module.reset_running_stats()
            module.momentum = None
            module.train()

        with torch.no_grad():
            calibration_order = torch.randperm(n, device=self.device)
            for indices in calibration_order[:min(n, 12288)].split(batch_size):
                x = images[indices].permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
                x = self._normalize(x).contiguous(
                    memory_format=torch.channels_last
                )
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda,
                ):
                    self.net(x)
                if self.cuda:
                    torch.cuda.synchronize()
                if time.monotonic() >= start + 4110.0:
                    break

        for module, momentum in zip(batch_norms, old_momenta):
            module.momentum = momentum
            module.eval()

        del images, labels
        self.net.eval()
        self._fuse()
        self.net.requires_grad_(False)
        if self.cuda:
            self.net.half()
        self._prepare_inference()
        return self

    def _fuse(self):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.net.conv1 = fuse(self.net.conv1, self.net.bn1)
        self.net.bn1 = nn.Identity()
        for layer in (
            self.net.layer1, self.net.layer2,
            self.net.layer3, self.net.layer4
        ):
            for block in layer:
                block.conv1 = fuse(block.conv1, block.bn1)
                block.bn1 = nn.Identity()
                block.conv2 = fuse(block.conv2, block.bn2)
                block.bn2 = nn.Identity()
                if block.downsample is not None:
                    block.downsample[0] = fuse(
                        block.downsample[0], block.downsample[1]
                    )
                    block.downsample[1] = nn.Identity()

    def _inference_forward(self, images):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = self._normalize(x)
        x = torch.cat((x, x.flip(-1)), dim=0)
        if self.cuda:
            x = x.half()
        x = x.contiguous(memory_format=torch.channels_last)
        logits = self.net(x).float()
        return (logits[:1] + logits[1:2]).argmax(dim=1)

    @torch.no_grad()
    def _prepare_inference(self):
        self.graph = None
        if not self.cuda:
            self._inference_forward(torch.zeros(
                (1, 32, 32, 3), dtype=torch.uint8, device=self.device
            ))
            return

        self.static_image = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.host_image = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.host_array = self.host_image.numpy()
        self.host_prediction = torch.empty(
            (1,), dtype=torch.long, pin_memory=True
        )
        self.prediction_array = self.host_prediction.numpy()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(6):
                self._inference_forward(self.static_image)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_prediction = self._inference_forward(self.static_image)
        self.graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or tuple(images.shape[1:]) != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if self.constant:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        for index, image in enumerate(images):
            image = np.ascontiguousarray(image)
            key = image.tobytes()
            cached = self.cache.get(key)
            if cached is not None:
                self.cache.move_to_end(key)
                result[index] = cached
                continue

            if self.cuda:
                np.copyto(self.host_array[0], image)
                self.static_image.copy_(self.host_image, non_blocking=True)
                self.graph.replay()
                self.host_prediction.copy_(
                    self.static_prediction, non_blocking=True
                )
                torch.cuda.current_stream().synchronize()
                predicted_index = int(self.prediction_array[0])
            else:
                tensor = torch.from_numpy(image).unsqueeze(0)
                predicted_index = int(self._inference_forward(tensor).item())

            label = self.classes[predicted_index]
            result[index] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return result
