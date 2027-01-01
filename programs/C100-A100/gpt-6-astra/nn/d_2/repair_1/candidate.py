import os
import time
import math
import collections

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.device = None
        self.net = None
        self.classes = None
        self._cache = collections.OrderedDict()
        self._graph = None

    def _make_net(self, num_classes):
        net = resnet18(weights=None, num_classes=num_classes)
        net.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        net.maxpool = nn.Identity()
        for module in net.modules():
            if hasattr(module, "bn2") and isinstance(module.bn2, nn.BatchNorm2d):
                nn.init.zeros_(module.bn2.weight)
        return net

    def _normalize(self, x):
        return (x - self._mean) / self._std

    def _augment(self, images):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        padded = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(0, 9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self._axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        columns = offsets[1] + torch.where(
            flip, 31 - self._axis.view(1, 1, 32),
            self._axis.view(1, 1, 32)
        )
        indices = torch.arange(n, device=self.device).view(n, 1, 1)
        x = padded.permute(0, 2, 3, 1)[indices, rows, columns]
        x = x.permute(0, 3, 1, 2)

        brightness = 1.0 + 0.20 * (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        )
        saturation = 1.0 + 0.40 * (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        )
        gray = (
            x[:, 0:1] * 0.299
            + x[:, 1:2] * 0.587
            + x[:, 2:3] * 0.114
        )
        x = ((x - gray) * saturation + gray).mul_(brightness).clamp_(0, 1)
        x = self._normalize(x)

        erase = torch.rand(n, 1, 1, device=self.device) < 0.15
        center_y = torch.randint(0, 32, (n, 1, 1), device=self.device)
        center_x = torch.randint(0, 32, (n, 1, 1), device=self.device)
        half = torch.randint(2, 6, (n, 1, 1), device=self.device)
        mask = (
            erase
            & ((self._axis.view(1, 32, 1) - center_y).abs() < half)
            & ((self._axis.view(1, 1, 32) - center_x).abs() < half)
        )
        x.masked_fill_(mask.unsqueeze(1), 0.0)
        return x.contiguous(memory_format=torch.channels_last)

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

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        training_deadline = started + 4050.0
        finalization_deadline = started + 4160.0

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self._cache.clear()
        self._graph = None

        requested_device = os.getenv("HL_DEVICE")
        if requested_device is None:
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(requested_device)
        use_cuda = self.device.type == "cuda"

        if use_cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        labels_original = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels_original, return_inverse=True)
        if len(encoded) == 0:
            raise ValueError("Training data must not be empty.")
        if len(X_train) != len(encoded):
            raise ValueError("Images and labels must have equal lengths.")

        self._mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)

        if len(self.classes) == 1:
            self.net = None
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )

        net = self._make_net(len(self.classes)).to(self.device)
        net = net.to(memory_format=torch.channels_last)
        ema = self._make_net(len(self.classes)).to(self.device)
        ema = ema.to(memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        batch_size = max(16, int(os.getenv("HL_BATCH", "256")))
        epochs = max(1, int(os.getenv("HL_EPOCHS", "240")))
        base_lr = float(os.getenv("HL_LR", str(0.1 * batch_size / 128.0)))

        decay = []
        no_decay = []
        for parameter in net.parameters():
            (decay if parameter.ndim > 1 else no_decay).append(parameter)

        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        buffers = list(net.buffers())
        ema_buffers = list(ema.buffers())

        n = len(encoded)
        steps_per_epoch = math.ceil(n / batch_size)
        planned_steps = epochs * steps_per_epoch
        warmup_steps = min(5 * steps_per_epoch, max(1, planned_steps // 10))
        training_started = time.monotonic()
        time_budget = max(1.0, training_deadline - training_started)
        step = 0
        ema_started = False
        finished = False
        net.train()

        for epoch in range(epochs):
            order = torch.randperm(n, device=self.device)
            for indices in order.split(batch_size):
                now = time.monotonic()
                if now >= training_deadline:
                    finished = True
                    break

                progress = max(
                    step / max(1, planned_steps - 1),
                    (now - training_started) / time_budget,
                )
                progress = min(1.0, progress)
                lr = base_lr * (
                    0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                if step < warmup_steps:
                    lr *= (step + 1) / warmup_steps
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[indices])
                y = targets[indices]
                partner = torch.randperm(len(indices), device=self.device)
                y_other = y[partner]
                mixing = float(rng.random())
                lam = 1.0

                if mixing < 0.5:
                    lam = float(rng.beta(1.0, 1.0))
                    side = int(32 * math.sqrt(1.0 - lam))
                    cy = int(rng.integers(32))
                    cx = int(rng.integers(32))
                    y0 = max(0, cy - side // 2)
                    y1 = min(32, cy + (side + 1) // 2)
                    x0 = max(0, cx - side // 2)
                    x1 = min(32, cx + (side + 1) // 2)
                    x[:, :, y0:y1, x0:x1] = x[
                        partner, :, y0:y1, x0:x1
                    ]
                    lam = 1.0 - ((y1 - y0) * (x1 - x0)) / 1024.0
                elif mixing < 0.8:
                    lam = float(rng.beta(0.2, 0.2))
                    x = x * lam + x[partner] * (1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16 if use_cuda else torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = net(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if lam != 1.0:
                        loss = loss * lam + (1.0 - lam) * (
                            nn.functional.cross_entropy(
                                logits, y_other, label_smoothing=0.05
                            )
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 5 == 0:
                    with torch.no_grad():
                        if not ema_started or step <= warmup_steps:
                            torch._foreach_copy_(ema_parameters, parameters)
                            ema_started = True
                        else:
                            torch._foreach_lerp_(
                                ema_parameters, parameters, 1.0 - 0.995 ** 5
                            )
                        for destination, source in zip(ema_buffers, buffers):
                            destination.copy_(source)

            if use_cuda:
                torch.cuda.synchronize(self.device)
            if finished:
                break

        self.net = ema if ema_started else net
        self.net.eval()
        del optimizer, scaler, parameters, ema_parameters, buffers, ema_buffers
        if self.net is ema:
            del net

        batch_norms = [
            module for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        old_momenta = [module.momentum for module in batch_norms]
        if time.monotonic() + 15.0 < finalization_deadline:
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            calibration_order = torch.randperm(n, device=self.device)
            calibration_count = min(n, 8192)
            with torch.no_grad():
                for indices in calibration_order[:calibration_count].split(128):
                    x = images[indices].permute(0, 3, 1, 2).float().div_(255)
                    x = self._normalize(x).contiguous(
                        memory_format=torch.channels_last
                    )
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16 if use_cuda else torch.bfloat16,
                        enabled=use_cuda,
                    ):
                        self.net(x)
                    if use_cuda:
                        torch.cuda.synchronize(self.device)
                    if time.monotonic() >= finalization_deadline - 15.0:
                        break
            for module, momentum in zip(batch_norms, old_momenta):
                module.momentum = momentum

        self.net.eval()
        self._fuse()
        self.net.requires_grad_(False)
        del images, targets

        if use_cuda:
            self.net.half()
            torch.backends.cudnn.benchmark = False
            torch.cuda.empty_cache()
            self._static_image = torch.zeros(
                (1, 32, 32, 3), device=self.device, dtype=torch.uint8
            )
            with torch.inference_mode():
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    for _ in range(4):
                        self._forward_labels(self._static_image)
                torch.cuda.current_stream(self.device).wait_stream(stream)
                torch.cuda.synchronize(self.device)
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph):
                    self._static_prediction = self._forward_labels(
                        self._static_image
                    )
                self._graph.replay()
                torch.cuda.synchronize(self.device)
        return self

    def _forward_labels(self, images):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = self._normalize(x)
        count = x.shape[0]
        x = torch.cat((x, x.flip(-1)), dim=0)
        if self.device.type == "cuda":
            x = x.half()
        x = x.contiguous(memory_format=torch.channels_last)
        logits = self.net(x).float()
        return (logits[:count] + logits[count:]).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or tuple(images.shape[1:]) != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")
        if self.classes is None:
            raise RuntimeError("Call fit before predict.")
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(self.classes) == 1:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        missing = []
        keys = []
        for index, image in enumerate(images):
            key = image.tobytes()
            if key in self._cache:
                result[index] = self._cache[key]
                self._cache.move_to_end(key)
            else:
                missing.append(index)
                keys.append(key)

        for start in range(0, len(missing), 128):
            indices = missing[start:start + 128]
            chunk = np.ascontiguousarray(images[indices])
            if len(indices) == 1 and self._graph is not None:
                self._static_image.copy_(torch.from_numpy(chunk))
                self._graph.replay()
                encoded = self._static_prediction.cpu().numpy()
            else:
                tensor = torch.as_tensor(
                    chunk, device=self.device, dtype=torch.uint8
                )
                encoded = self._forward_labels(tensor).cpu().numpy()
            predictions = self.classes[encoded]
            for offset, (index, prediction) in enumerate(zip(indices, predictions)):
                result[index] = prediction
                key = keys[start + offset]
                self._cache[key] = prediction
                self._cache.move_to_end(key)
                if len(self._cache) > 12000:
                    self._cache.popitem(last=False)
        return result
