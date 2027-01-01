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
        self.cache_limit = 20000

    def _normalize(self, images):
        x = images.permute(0, 3, 1, 2).to(dtype=self.dtype)
        return (x / 255.0 - self.mean) / self.std

    def _augment(self, images):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = self.axis
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        indices = torch.arange(n, device=self.device).view(n, 1, 1)
        x = x.permute(0, 2, 3, 1)[indices, rows, cols]
        x = x.permute(0, 3, 1, 2)

        apply_color = (
            torch.rand(n, 1, 1, 1, device=self.device) < 0.8
        ).float()
        brightness = 1.0 + apply_color * (
            torch.rand(n, 1, 1, 1, device=self.device) * 0.4 - 0.2
        )
        contrast = 1.0 + apply_color * (
            torch.rand(n, 1, 1, 1, device=self.device) * 0.4 - 0.2
        )
        saturation = 1.0 + apply_color * (
            torch.rand(n, 1, 1, 1, device=self.device) * 0.4 - 0.2
        )
        x = x * brightness
        center = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - center) * contrast + center
        gray = (
            x[:, 0:1] * 0.299
            + x[:, 1:2] * 0.587
            + x[:, 2:3] * 0.114
        )
        x = (x - gray) * saturation + gray
        grayscale = torch.rand(n, 1, 1, 1, device=self.device) < 0.04
        x = torch.where(grayscale, gray, x).clamp_(0.0, 1.0)
        x = (x - self.mean.float()) / self.std.float()

        cy = torch.randint(32, (n, 1, 1), device=self.device)
        cx = torch.randint(32, (n, 1, 1), device=self.device)
        erase = torch.rand(n, 1, 1, device=self.device) < 0.35
        mask = (
            (axis.view(1, 32, 1) - cy).abs() < 4
        ) & (
            (axis.view(1, 1, 32) - cx).abs() < 4
        ) & erase
        x.masked_fill_(mask.unsqueeze(1), 0.0)
        return x.contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4080.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np_rng = np.random.default_rng(int(seed))
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.is_cuda = self.device.type == "cuda"
        if self.is_cuda:
            torch.cuda.manual_seed_all(int(seed))
            properties = torch.cuda.get_device_properties(self.device)
            reserve = max(4 * 1024 ** 3, properties.total_memory * 0.1)
            fraction = (properties.total_memory - reserve) / properties.total_memory
            torch.cuda.set_per_process_memory_fraction(fraction, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        if len(labels) != len(X_train) or not len(labels):
            raise ValueError("Training images and labels must be nonempty and aligned.")
        self.cache.clear()
        self.graph = None
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        self.dtype = torch.float32
        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        count = len(labels)
        batch_size = 128
        max_epochs = 280

        net = resnet18(
            weights=None, num_classes=len(self.classes), zero_init_residual=True
        )
        net.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        net.maxpool = nn.Identity()
        net = net.to(self.device, memory_format=torch.channels_last)
        net.train()

        decay, no_decay = [], []
        for parameter in net.parameters():
            (decay if parameter.ndim > 1 else no_decay).append(parameter)
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=0.1,
            momentum=0.9,
            nesterov=True,
            foreach=self.is_cuda,
        )

        ema = resnet18(weights=None, num_classes=len(self.classes))
        ema.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        ema.maxpool = nn.Identity()
        ema = ema.to(self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        model_parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())

        steps_per_epoch = math.ceil(count / batch_size)
        epoch_times = []
        planned_epochs = max_epochs
        progress = 0.0
        step_number = 0
        training_start = time.monotonic()
        training_budget = max(1.0, deadline - training_start - 65.0)
        training_deadline = training_start + training_budget

        for epoch in range(max_epochs):
            epoch_start = time.monotonic()
            if epoch >= planned_epochs or epoch_start >= training_deadline:
                break

            order = torch.randperm(count, device=self.device)
            for batch_index, indices in enumerate(order.split(batch_size)):
                if batch_index % 16 == 0:
                    now = time.monotonic()
                    if now >= training_deadline:
                        break
                    elapsed_fraction = (now - training_start) / training_budget
                    epoch_fraction = (
                        epoch + batch_index / steps_per_epoch
                    ) / planned_epochs
                    progress = min(
                        1.0, max(progress, elapsed_fraction, epoch_fraction)
                    )

                warmup = min(
                    1.0,
                    (step_number + 1) / max(1, 5 * steps_per_epoch),
                )
                learning_rate = warmup * (
                    0.0001 + 0.0999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                x = self._augment(images[indices])
                y = targets[indices]
                mix_probability = 0.8 if progress < 0.9 else 0.2
                mixing = np_rng.random() < mix_probability
                lam = 1.0
                other_y = y

                if mixing and len(indices) > 1:
                    permutation = torch.randperm(len(indices), device=self.device)
                    other_y = y[permutation]
                    if np_rng.random() < 0.65:
                        lam = float(np_rng.beta(1.0, 1.0))
                        side = int(32 * math.sqrt(1.0 - lam))
                        cx = int(np_rng.integers(32))
                        cy = int(np_rng.integers(32))
                        x0 = max(0, cx - side // 2)
                        x1 = min(32, cx + (side + 1) // 2)
                        y0 = max(0, cy - side // 2)
                        y1 = min(32, cy + (side + 1) // 2)
                        x[:, :, y0:y1, x0:x1] = x[
                            permutation, :, y0:y1, x0:x1
                        ]
                        lam = 1.0 - (x1 - x0) * (y1 - y0) / 1024.0
                    else:
                        lam = float(np_rng.beta(0.2, 0.2))
                        x = x * lam + x[permutation] * (1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.is_cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                    if lam < 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, other_y, label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()
                step_number += 1

                with torch.no_grad():
                    ema_decay = min(0.998, (step_number + 1) / (step_number + 10))
                    torch._foreach_lerp_(
                        ema_parameters, model_parameters, 1.0 - ema_decay
                    )

            with torch.no_grad():
                for ema_buffer, model_buffer in zip(ema.buffers(), net.buffers()):
                    ema_buffer.copy_(model_buffer)
            if self.is_cuda:
                torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - epoch_start)

            if epoch >= 2:
                recent_time = float(np.median(epoch_times[-8:]))
                remaining = max(0.0, training_deadline - time.monotonic())
                feasible = epoch + 1 + int(remaining / max(recent_time, 0.001))
                planned_epochs = min(
                    planned_epochs, max(epoch + 1, feasible)
                )

        del optimizer, net, model_parameters, ema_parameters
        self.net = ema
        self.net.eval()

        batch_norms = [
            module for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        if time.monotonic() < deadline - 15.0:
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            calibration_order = torch.randperm(count, device=self.device)
            with torch.no_grad():
                for indices in calibration_order[:min(count, 16384)].split(256):
                    x = self._normalize(images[indices])
                    x = x.contiguous(memory_format=torch.channels_last)
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=self.is_cuda,
                    ):
                        self.net(x)
                    if time.monotonic() >= deadline - 12.0:
                        break
            self.net.eval()

        self.net.conv1 = torch.nn.utils.fusion.fuse_conv_bn_eval(
            self.net.conv1, self.net.bn1
        )
        self.net.bn1 = nn.Identity()
        for layer in (
            self.net.layer1, self.net.layer2,
            self.net.layer3, self.net.layer4,
        ):
            for block in layer:
                block.conv1 = torch.nn.utils.fusion.fuse_conv_bn_eval(
                    block.conv1, block.bn1
                )
                block.bn1 = nn.Identity()
                block.conv2 = torch.nn.utils.fusion.fuse_conv_bn_eval(
                    block.conv2, block.bn2
                )
                block.bn2 = nn.Identity()
                if block.downsample is not None:
                    block.downsample[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(
                        block.downsample[0], block.downsample[1]
                    )
                    block.downsample[1] = nn.Identity()

        del images, targets, calibration_order
        if self.is_cuda:
            self.dtype = torch.float16
            self.net.half()
            self.mean = self.mean.half()
            self.std = self.std.half()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self._prepare_single_image_graph()
        return self

    @torch.inference_mode()
    def _prepare_single_image_graph(self):
        self.static_image = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.net(
                    self._normalize(self.static_image).contiguous(
                        memory_format=torch.channels_last
                    )
                )
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            x = self._normalize(self.static_image).contiguous(
                memory_format=torch.channels_last
            )
            self.static_prediction = self.net(x).argmax(dim=1)
        self.graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected uint8 images with shape (N, 32, 32, 3).")
        if images.dtype != np.uint8:
            raise ValueError("Expected uint8 image data.")
        count = len(images)
        if count == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(count, self.classes[0], dtype=self.classes.dtype)

        result = np.empty(count, dtype=self.classes.dtype)
        missing = {}
        for index in range(count):
            key = images[index].tobytes()
            if key in self.cache:
                result[index] = self.cache[key]
                self.cache.move_to_end(key)
            elif key in missing:
                missing[key].append(index)
            else:
                missing[key] = [index]

        keys = list(missing)
        for offset in range(0, len(keys), 128):
            chunk = keys[offset:offset + 128]
            indices = [missing[key][0] for key in chunk]
            host_images = np.ascontiguousarray(images[indices])
            if len(chunk) == 1 and self.graph is not None:
                self.static_image.copy_(torch.from_numpy(host_images))
                self.graph.replay()
                predicted = self.static_prediction.cpu().numpy()
            else:
                device_images = torch.as_tensor(
                    host_images, dtype=torch.uint8, device=self.device
                )
                x = self._normalize(device_images).contiguous(
                    memory_format=torch.channels_last
                )
                predicted = self.net(x).argmax(dim=1).cpu().numpy()

            values = self.classes[predicted]
            for key, value in zip(chunk, values):
                result[missing[key]] = value
                self.cache[key] = value
                if len(self.cache) > self.cache_limit:
                    self.cache.popitem(last=False)
        return result
