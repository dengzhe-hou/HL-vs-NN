import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.net = None
        self.cache = OrderedDict()
        self.cache_size = 16384
        self.graph = None
        self.constant = False

    def _make_net(self, classes):
        net = resnet18(
            weights=None, num_classes=classes, zero_init_residual=True
        )
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        return net

    def _normalize(self, x):
        return (x - self.mean) / self.std

    def _augment(self, images):
        n = len(images)
        padded = F.pad(
            images.permute(0, 3, 1, 2).float().div_(255.0),
            (4, 4, 4, 4),
            mode="reflect",
        )
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flipped = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flipped, 31 - self.axis, self.axis)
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
        center = x.mean((1, 2, 3), keepdim=True)
        x = (x - center) * contrast + center
        gray = (
            0.299 * x[:, 0:1]
            + 0.587 * x[:, 1:2]
            + 0.114 * x[:, 2:3]
        )
        x = gray + saturation * (x - gray)
        grayscale = torch.rand(n, 1, 1, 1, device=self.device) < 0.02
        x = torch.where(grayscale, gray, x).clamp_(0, 1)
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
        self.cache.clear()
        self.graph = None
        self.net = None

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

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        source = np.asarray(X_train)
        if (
            source.ndim != 4
            or tuple(source.shape[1:]) != (32, 32, 3)
            or len(source) != len(encoded)
            or len(encoded) == 0
        ):
            raise ValueError("Expected nonempty NHWC training images and labels.")

        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(source), dtype=torch.uint8, device=self.device
        )
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        n = len(encoded)
        batch_size = 256 if self.cuda else 128
        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).reshape(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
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

        optimizer = torch.optim.SGD(
            [
                {
                    "params": [
                        p for p in self.train_parameters if p.ndim > 1
                    ],
                    "weight_decay": 5e-4,
                },
                {
                    "params": [
                        p for p in self.train_parameters if p.ndim <= 1
                    ],
                    "weight_decay": 0.0,
                },
            ],
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )

        maximum_epochs = 350
        target_epochs = maximum_epochs
        training_start = time.monotonic()
        training_deadline = start + 4000.0
        steps_per_epoch = math.ceil(n / batch_size)
        epoch_times = []
        global_step = 0
        stopped = False
        base_lr = 0.2 * batch_size / 256
        self.net.train()

        for epoch in range(maximum_epochs):
            epoch_start = time.monotonic()
            if epoch_start >= training_deadline or epoch >= target_epochs:
                break

            if epoch == 3:
                average_epoch = sum(epoch_times[1:]) / len(epoch_times[1:])
                remaining = training_deadline - epoch_start
                target_epochs = min(
                    maximum_epochs,
                    max(
                        epoch + 2,
                        epoch + int(remaining / (average_epoch * 1.06)),
                    ),
                )

            order = torch.randperm(n, device=self.device)
            for step, indices in enumerate(order.split(batch_size)):
                if step % 8 == 0:
                    if self.cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= training_deadline:
                        stopped = True
                        break

                position = epoch + step / steps_per_epoch
                warmup = min(5.0, max(1.0, target_epochs * 0.05))
                epoch_progress = max(
                    0.0,
                    (position - warmup) / max(1.0, target_epochs - warmup),
                )
                time_progress = max(
                    0.0,
                    (time.monotonic() - training_start)
                    / max(1.0, training_deadline - training_start),
                )
                time_progress = max(0.0, (time_progress - 0.04) / 0.96)
                progress = min(1.0, max(epoch_progress, time_progress))

                if position < warmup:
                    lr = base_lr * (0.1 + 0.9 * position / warmup)
                else:
                    lr = base_lr * (
                        0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[indices])
                y = labels[indices]
                count = len(indices)
                permutation = torch.randperm(count, device=self.device)
                choice = self.rng.random()
                mix_probability = 0.9
                if progress > 0.90:
                    mix_probability = 0.9 - 0.5 * (progress - 0.90) / 0.10
                lam = 1.0

                if choice < mix_probability * 0.65:
                    sampled = float(self.rng.beta(1.0, 1.0))
                    side = int(32 * math.sqrt(1.0 - sampled))
                    cx, cy = self.rng.integers(0, 32, size=2)
                    x1 = max(0, int(cx) - side // 2)
                    x2 = min(32, int(cx) + (side + 1) // 2)
                    y1 = max(0, int(cy) - side // 2)
                    y2 = min(32, int(cy) + (side + 1) // 2)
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
                    log_probabilities = F.log_softmax(logits.float(), dim=1)
                    primary = log_probabilities.gather(1, y[:, None]).squeeze(1)
                    secondary = log_probabilities.gather(
                        1, y[permutation, None]
                    ).squeeze(1)
                    loss = -(
                        0.95 * (lam * primary + (1.0 - lam) * secondary)
                        + 0.05 * log_probabilities.mean(dim=1)
                    ).mean()

                loss.backward()
                optimizer.step()
                global_step += 1

                if global_step % 5 == 0:
                    updates = global_step // 5
                    decay = min(0.995, (1.0 + updates) / (10.0 + updates))
                    self._update_ema(decay)

            if self.cuda:
                torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - epoch_start)
            if stopped:
                break

        if global_step < 5:
            self.ema.load_state_dict(self.net.state_dict())

        del optimizer
        del self.train_parameters
        del self.ema_parameters
        self.net = self.ema
        del self.ema
        self.net.eval()

        batch_norms = [
            module
            for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        old_momenta = [module.momentum for module in batch_norms]

        if time.monotonic() < start + 4070.0:
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()

            with torch.no_grad():
                calibration_order = torch.randperm(n, device=self.device)
                for indices in calibration_order[:min(n, 16384)].split(batch_size):
                    x = images[indices].permute(0, 3, 1, 2).float().div_(255.0)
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
                    if time.monotonic() >= start + 4120.0:
                        break

            for module, momentum in zip(batch_norms, old_momenta):
                module.momentum = momentum
                module.eval()

        del images
        del labels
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
            self.net.layer1,
            self.net.layer2,
            self.net.layer3,
            self.net.layer4,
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
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = self._normalize(x)
        x = torch.cat((x, x.flip(-1)), dim=0)
        if self.cuda:
            x = x.half()
        x = x.contiguous(memory_format=torch.channels_last)
        logits = self.net(x).float()
        probabilities = logits.softmax(dim=1)
        n = images.shape[0]
        return (probabilities[:n] + probabilities[n:]).argmax(dim=1)

    @torch.no_grad()
    def _prepare_inference(self):
        self.graph = None
        if not self.cuda:
            dummy = torch.zeros((1, 32, 32, 3), dtype=torch.uint8)
            self._inference_forward(dummy)
            return

        self.static_image = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.host_image = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.host_prediction = torch.empty(
            (1,), dtype=torch.long, pin_memory=True
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(6):
                self._inference_forward(self.static_image)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_prediction = self._inference_forward(self.static_image)

        self.graph.replay()
        torch.cuda.synchronize(self.device)
        self.host_image_numpy = self.host_image.numpy()
        self.host_prediction_numpy = self.host_prediction.numpy()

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
            key = image.tobytes()
            if key in self.cache:
                result[index] = self.cache[key]
                self.cache.move_to_end(key)
                continue

            if self.cuda:
                np.copyto(self.host_image_numpy[0], image)
                self.static_image.copy_(self.host_image, non_blocking=True)
                self.graph.replay()
                self.host_prediction.copy_(
                    self.static_prediction, non_blocking=True
                )
                torch.cuda.current_stream(self.device).synchronize()
                predicted_index = int(self.host_prediction_numpy[0])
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
