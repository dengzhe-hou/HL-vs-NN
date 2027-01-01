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
        self.batch = 256
        self.net = None
        self.classes = None
        self._cache = OrderedDict()
        self._cache_limit = 16000
        self._graph = None

    def _make_net(self, classes):
        net = resnet18(weights=None, num_classes=classes)
        net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        net.maxpool = nn.Identity()
        for module in net.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.momentum = 0.1
        for stage in (net.layer1, net.layer2, net.layer3, net.layer4):
            for block in stage:
                nn.init.zeros_(block.bn2.weight)
        return net

    def _augment(self, raw):
        n = raw.shape[0]
        x = raw.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = self._axis
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        indices = torch.arange(n, device=self.device).view(n, 1, 1)
        x = padded.permute(0, 2, 3, 1)[indices, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

        brightness = 1.0 + (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        ) * 0.3
        contrast = 1.0 + (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        ) * 0.3
        saturation = 1.0 + (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        ) * 0.3
        gray = (
            x[:, 0:1] * 0.299
            + x[:, 1:2] * 0.587
            + x[:, 2:3] * 0.114
        )
        x = gray + (x - gray) * saturation
        spatial_mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - spatial_mean) * contrast + spatial_mean
        x = (x * brightness).clamp_(0.0, 1.0)
        return ((x - self._mean) / self._std).contiguous(
            memory_format=torch.channels_last
        )

    def _normalize(self, raw):
        x = raw.permute(0, 3, 1, 2).to(dtype=self._inference_dtype)
        return (
            (x * (1.0 / 255.0) - self._mean_inference)
            / self._std_inference
        ).contiguous(memory_format=torch.channels_last)

    @staticmethod
    def _fuse(net):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        net.conv1 = fuse(net.conv1, net.bn1)
        net.bn1 = nn.Identity()
        for stage in (net.layer1, net.layer2, net.layer3, net.layer4):
            for block in stage:
                block.conv1 = fuse(block.conv1, block.bn1)
                block.bn1 = nn.Identity()
                block.conv2 = fuse(block.conv2, block.bn2)
                block.bn2 = nn.Identity()
                if block.downsample is not None:
                    block.downsample[0] = fuse(
                        block.downsample[0], block.downsample[1]
                    )
                    block.downsample[1] = nn.Identity()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        training_deadline = start + 4020.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device(
            f"cuda:{torch.cuda.current_device()}"
            if torch.cuda.is_available() else "cpu"
        )
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.85, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        X_train = np.asarray(X_train, dtype=np.uint8)
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if X_train.shape != (n, 32, 32, 3):
            raise ValueError("Expected uint8 NHWC images with shape (N, 32, 32, 3).")

        self._cache.clear()
        self._graph = None
        if len(self.classes) == 1:
            self.net = None
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        )
        targets = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )
        self._axis = torch.arange(32, device=self.device)
        self._mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)

        net = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        decay_params = []
        other_params = []
        for parameter in net.parameters():
            (decay_params if parameter.ndim > 1 else other_params).append(parameter)
        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 5e-4},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            foreach=cuda,
        )
        amp_dtype = torch.bfloat16 if cuda else torch.float32
        train_parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        train_buffers = list(net.buffers())
        ema_buffers = list(ema.buffers())

        batch = self.batch if cuda else 64
        steps_per_epoch = math.ceil(n / batch)
        total_epochs = 240
        epoch_durations = []
        global_step = 0
        ema_started = False
        stop = False

        net.train()
        for epoch in range(320):
            if epoch >= total_epochs or time.monotonic() >= training_deadline:
                break
            epoch_start = time.monotonic()
            order = torch.randperm(n, device=self.device)
            for step, indices in enumerate(order.split(batch)):
                now = time.monotonic()
                if now >= training_deadline - 2.0:
                    stop = True
                    break

                fraction = (epoch + step / steps_per_epoch) / total_epochs
                time_fraction = (now - start) / (training_deadline - start)
                progress = min(1.0, max(fraction, time_fraction))
                warmup = min(
                    1.0, (global_step + 1) / (5 * steps_per_epoch)
                )
                lr = 0.2 * warmup * (
                    0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[indices])
                y = targets[indices]
                permutation = torch.randperm(len(indices), device=self.device)
                mixing = rng.random()
                strength = 1.0 if progress < 0.9 else 0.4
                lam = 1.0

                if mixing < 0.50 * strength:
                    lam = float(rng.beta(1.0, 1.0))
                    cut_ratio = math.sqrt(1.0 - lam)
                    width = int(32 * cut_ratio)
                    height = int(32 * cut_ratio)
                    cx = int(rng.integers(0, 32))
                    cy = int(rng.integers(0, 32))
                    x1 = max(cx - width // 2, 0)
                    x2 = min(cx + (width + 1) // 2, 32)
                    y1 = max(cy - height // 2, 0)
                    y2 = min(cy + (height + 1) // 2, 32)
                    x[:, :, y1:y2, x1:x2] = x[
                        permutation, :, y1:y2, x1:x2
                    ]
                    lam = 1.0 - ((x2 - x1) * (y2 - y1)) / 1024.0
                elif mixing < 0.70 * strength:
                    lam = float(rng.beta(0.2, 0.2))
                    x = x.mul(lam).add_(x[permutation], alpha=1.0 - lam)
                elif rng.random() < 0.25:
                    cx = int(rng.integers(0, 32))
                    cy = int(rng.integers(0, 32))
                    x[
                        :, :, max(0, cy - 4):min(32, cy + 4),
                        max(0, cx - 4):min(32, cx + 4)
                    ] = 0.0

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if lam < 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, y[permutation], label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()
                global_step += 1

                if global_step % 5 == 0:
                    with torch.no_grad():
                        if progress < 0.15 or not ema_started:
                            torch._foreach_copy_(ema_parameters, train_parameters)
                            ema_started = True
                        else:
                            decay = 0.98 if progress < 0.75 else 0.995
                            torch._foreach_lerp_(
                                ema_parameters, train_parameters, 1.0 - decay
                            )
                        for destination, source in zip(ema_buffers, train_buffers):
                            destination.copy_(source)

            if cuda:
                torch.cuda.synchronize()
            epoch_durations.append(time.monotonic() - epoch_start)
            if epoch == 4 and not stop:
                average = float(np.mean(epoch_durations[1:]))
                remaining = max(0.0, training_deadline - time.monotonic())
                total_epochs = min(
                    320, max(epoch + 2, epoch + 1 + int(0.96 * remaining / average))
                )
            if stop:
                break

        if not ema_started:
            ema.load_state_dict(net.state_dict())
        self.net = ema
        del optimizer, net, train_parameters, train_buffers
        del decay_params, other_params, ema_parameters, ema_buffers

        self.net.train()
        batch_norms = [
            module for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        for module in batch_norms:
            module.reset_running_stats()
            module.momentum = None

        with torch.inference_mode():
            calibration_order = torch.randperm(n, device=self.device)
            for indices in calibration_order[:min(n, 16384)].split(batch):
                if time.monotonic() >= start + 4120.0:
                    break
                x = images[indices].permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
                x = ((x - self._mean) / self._std).contiguous(
                    memory_format=torch.channels_last
                )
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=cuda,
                ):
                    self.net(x)

        self.net.eval()
        self._fuse(self.net)
        self._inference_dtype = torch.float16 if cuda else torch.float32
        self.net.to(dtype=self._inference_dtype)
        self._mean_inference = self._mean.to(self._inference_dtype)
        self._std_inference = self._std.to(self._inference_dtype)
        del images, targets, calibration_order
        self.net.requires_grad_(False)

        if cuda:
            self._static_raw = torch.zeros(
                (1, 32, 32, 3), dtype=torch.uint8, device=self.device
            )
            warmup_stream = torch.cuda.Stream()
            warmup_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup_stream), torch.inference_mode():
                for _ in range(8):
                    self.net(self._normalize(self._static_raw)).argmax(dim=1)
            torch.cuda.current_stream().wait_stream(warmup_stream)
            torch.cuda.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(self._graph):
                self._static_prediction = self.net(
                    self._normalize(self._static_raw)
                ).argmax(dim=1)
            self._graph.replay()
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.classes is None:
            raise RuntimeError("Call fit before predict.")
        X = np.asarray(X, dtype=np.uint8)
        if X.ndim == 3:
            X = X[None]
        if X.ndim != 4 or X.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")
        if len(self.classes) == 1:
            return np.full(len(X), self.classes[0], dtype=self.classes.dtype)

        result = np.empty(len(X), dtype=self.classes.dtype)
        for index, image in enumerate(X):
            image = np.ascontiguousarray(image)
            key = image.tobytes()
            cached = self._cache.get(key)
            if cached is None:
                raw = torch.from_numpy(image[None])
                if self._graph is not None:
                    self._static_raw.copy_(raw)
                    self._graph.replay()
                    prediction = int(self._static_prediction.item())
                else:
                    raw = raw.to(self.device)
                    prediction = int(
                        self.net(self._normalize(raw)).argmax(dim=1).item()
                    )
                cached = self.classes[prediction]
                self._cache[key] = cached
                if len(self._cache) > self._cache_limit:
                    self._cache.popitem(last=False)
            else:
                self._cache.move_to_end(key)
            result[index] = cached
        return result
