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

    def _augment(self, images, strength):
        count = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, count, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flipped = torch.rand(count, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flipped, 31 - self.axis, self.axis)
        x = padded.permute(0, 2, 3, 1)[
            self.sample_indices[:count], rows, cols
        ].permute(0, 3, 1, 2)

        for operation in self.rng.choice(8, size=2, replace=False):
            active = torch.rand(count, 1, 1, 1, device=self.device) < 0.7
            signed = (
                torch.rand(count, 1, 1, 1, device=self.device) * 2.0 - 1.0
            ) * strength

            if operation == 0:
                changed = x * (1.0 + 0.65 * signed)
            elif operation == 1:
                center = x.mean(dim=(1, 2, 3), keepdim=True)
                changed = center + (x - center) * (1.0 + 0.65 * signed)
            elif operation == 2:
                gray = (
                    0.299 * x[:, :1]
                    + 0.587 * x[:, 1:2]
                    + 0.114 * x[:, 2:3]
                )
                changed = gray + (x - gray) * (1.0 + 0.65 * signed)
            elif operation == 3:
                minimum = x.amin(dim=(2, 3), keepdim=True)
                maximum = x.amax(dim=(2, 3), keepdim=True)
                changed = (x - minimum) / (maximum - minimum).clamp_min(1e-5)
            elif operation == 4:
                threshold = 0.75 + 0.15 * signed
                changed = torch.where(x >= threshold, 1.0 - x, x)
            elif operation == 5:
                smooth = F.avg_pool2d(
                    F.pad(x, (1, 1, 1, 1), mode="reflect"), 3, stride=1
                )
                changed = x + 0.65 * signed * (x - smooth)
            else:
                theta = torch.zeros(count, 2, 3, device=self.device)
                theta[:, 0, 0] = 1.0
                theta[:, 1, 1] = 1.0
                values = signed.reshape(count)
                if operation == 6:
                    angle = values * (math.pi / 12.0)
                    cosine = angle.cos()
                    sine = angle.sin()
                    theta[:, 0, 0] = cosine
                    theta[:, 0, 1] = -sine
                    theta[:, 1, 0] = sine
                    theta[:, 1, 1] = cosine
                else:
                    theta[:, 0, 1] = values * 0.22
                    theta[:, 1, 2] = (
                        torch.rand(count, device=self.device) * 2.0 - 1.0
                    ) * (0.12 * strength)
                grid = F.affine_grid(theta, x.shape, align_corners=False)
                changed = F.grid_sample(
                    x,
                    grid,
                    mode="bilinear",
                    padding_mode="reflection",
                    align_corners=False,
                )
            x = torch.where(active, changed, x).clamp_(0.0, 1.0)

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
        if not len(encoded):
            raise ValueError("Training data must not be empty.")
        if len(X_train) != len(encoded):
            raise ValueError("Images and labels must have equal lengths.")
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        if images.ndim != 4 or tuple(images.shape[1:]) != (32, 32, 3):
            raise ValueError("Expected NHWC images of shape (N, 32, 32, 3).")
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        count = len(encoded)
        batch_size = 256 if self.cuda else 128
        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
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

        maximum_epochs = 320
        target_epochs = maximum_epochs
        deadline = start + 3970.0
        steps_per_epoch = math.ceil(count / batch_size)
        epoch_times = []
        global_step = 0
        finished = False
        self.net.train()

        for epoch in range(maximum_epochs):
            epoch_start = time.monotonic()
            if epoch_start >= deadline:
                break
            if epoch == 3:
                average = sum(epoch_times[1:]) / max(1, len(epoch_times) - 1)
                target_epochs = min(
                    maximum_epochs,
                    max(
                        epoch + 2,
                        epoch + int((deadline - epoch_start) / (average * 1.06)),
                    ),
                )
            if epoch >= target_epochs:
                break

            order = torch.randperm(count, device=self.device)
            for step, indices in enumerate(order.split(batch_size)):
                now = time.monotonic()
                if step % 8 == 0 and now >= deadline:
                    finished = True
                    break

                position = epoch + step / steps_per_epoch
                epoch_progress = position / max(1, target_epochs)
                time_progress = (now - start) / max(1.0, deadline - start)
                progress = min(1.0, max(epoch_progress, time_progress))
                warmup = min(5.0, max(1.0, target_epochs * 0.05))
                if position < warmup:
                    learning_rate = 0.2 * (0.1 + 0.9 * position / warmup)
                else:
                    cosine_progress = max(
                        0.0,
                        min(
                            1.0,
                            (progress - warmup / target_epochs)
                            / max(0.01, 1.0 - warmup / target_epochs),
                        ),
                    )
                    learning_rate = 0.0002 + 0.0999 * (
                        1.0 + math.cos(math.pi * cosine_progress)
                    )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                finishing = max(0.0, min(1.0, (progress - 0.88) / 0.12))
                strength = 1.0 - 0.45 * finishing
                x = self._augment(images[indices], strength)
                y = labels[indices]
                size = len(indices)
                permutation = torch.randperm(size, device=self.device)
                choice = self.rng.random()
                cutmix_probability = 0.60 - 0.25 * finishing
                mixup_probability = 0.20 * (1.0 - finishing)
                lam = 1.0

                if choice < cutmix_probability:
                    ratio = math.sqrt(1.0 - float(self.rng.beta(1.0, 1.0)))
                    width = int(32 * ratio)
                    height = int(32 * ratio)
                    cx, cy = self.rng.integers(0, 32, size=2)
                    left = max(0, int(cx) - width // 2)
                    right = min(32, int(cx) + (width + 1) // 2)
                    top = max(0, int(cy) - height // 2)
                    bottom = min(32, int(cy) + (height + 1) // 2)
                    x[:, :, top:bottom, left:right] = x[
                        permutation, :, top:bottom, left:right
                    ]
                    lam = 1.0 - (right - left) * (bottom - top) / 1024.0
                elif choice < cutmix_probability + mixup_probability:
                    lam = float(self.rng.beta(0.2, 0.2))
                    x = x * lam + x[permutation] * (1.0 - lam)
                elif self.rng.random() < 0.35 * (1.0 - finishing):
                    centers = torch.randint(
                        32, (size, 2, 1, 1), device=self.device
                    )
                    side = int(self.rng.integers(6, 13))
                    erase = (
                        (self.axis[None, :, None] - centers[:, 0]).abs()
                        < side / 2
                    ) & (
                        (self.axis[None, None, :] - centers[:, 1]).abs()
                        < side / 2
                    )
                    x.masked_fill_(erase[:, None], 0.0)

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
            if finished:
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
        for module in batch_norms:
            module.reset_running_stats()
            module.momentum = None
            module.train()

        with torch.no_grad():
            calibration_order = torch.randperm(count, device=self.device)
            for indices in calibration_order[:min(count, 16384)].split(batch_size):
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
                if time.monotonic() >= start + 4110.0:
                    break

        for module, momentum in zip(batch_norms, old_momenta):
            module.momentum = momentum
            module.eval()

        del images
        del labels
        self.net.eval()
        self._fuse()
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
        if self.cuda:
            x = x.half()
        x = x.contiguous(memory_format=torch.channels_last)
        return self.net(x).argmax(dim=1)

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
            self.static_prediction = self._inference_forward(self.static_image)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or tuple(images.shape[1:]) != (32, 32, 3):
            raise ValueError("Expected NHWC images of shape (N, 32, 32, 3).")
        if self.constant:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        missing = OrderedDict()
        for index, image in enumerate(images):
            key = image.tobytes()
            if key in self.cache:
                result[index] = self.cache[key]
                self.cache.move_to_end(key)
            elif key in missing:
                missing[key].append(index)
            else:
                missing[key] = [index]

        for key, indices in missing.items():
            image = images[indices[0]]
            if self.cuda:
                np.copyto(self.host_array[0], image)
                self.static_image.copy_(self.host_image, non_blocking=True)
                self.graph.replay()
                prediction = int(self.static_prediction.item())
            else:
                tensor = torch.from_numpy(
                    np.array(image, dtype=np.uint8, order="C", copy=True)
                ).unsqueeze(0)
                prediction = int(self._inference_forward(tensor).item())

            label = self.classes[prediction]
            result[indices] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return result
