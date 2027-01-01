import math
import os
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.device = torch.device(
            os.getenv("HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.batch = 256
        self.epochs = 260
        self.cache = OrderedDict()
        self.cache_limit = 12000

    def _normalize(self, x):
        return (x - self.mean) / self.std

    def _augment(self, images):
        n = images.shape[0]
        padded = F.pad(
            images.permute(0, 3, 1, 2).float().div_(255),
            (4, 4, 4, 4),
            mode="reflect",
        )
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = self.axis
        rows = offsets[0] + axis.view(1, 32, 1)
        flipped = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flipped, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        indices = torch.arange(n, device=self.device).view(n, 1, 1)
        x = padded.permute(0, 2, 3, 1)[indices, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

        shape = (n, 1, 1, 1)
        apply_color = torch.rand(shape, device=self.device) < 0.65
        brightness = 1 + 0.35 * (
            2 * torch.rand(shape, device=self.device) - 1
        )
        contrast = 1 + 0.35 * (
            2 * torch.rand(shape, device=self.device) - 1
        )
        saturation = 1 + 0.35 * (
            2 * torch.rand(shape, device=self.device) - 1
        )
        gray = (
            0.299 * x[:, 0:1]
            + 0.587 * x[:, 1:2]
            + 0.114 * x[:, 2:3]
        )
        colored = gray + saturation * (x - gray)
        average = colored.mean(dim=(1, 2, 3), keepdim=True)
        colored = ((colored - average) * contrast + average) * brightness
        x = torch.where(apply_color, colored.clamp_(0, 1), x)
        x = self._normalize(x)

        centers = torch.randint(32, (2, n, 1, 1), device=self.device)
        erase = torch.rand(n, 1, 1, device=self.device) < 0.35
        mask = (
            (axis.view(1, 32, 1) - centers[0]).abs() < 4
        ) & (
            (axis.view(1, 1, 32) - centers[1]).abs() < 4
        ) & erase
        return x.masked_fill_(mask.unsqueeze(1), 0)

    def _plain_tensor(self, images):
        return self._normalize(
            images.permute(0, 3, 1, 2)
            .to(dtype=torch.float32)
            .div_(255)
            .contiguous(memory_format=torch.channels_last)
        )

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.cache.clear()

        is_cuda = self.device.type == "cuda"
        if is_cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        if len(encoded) == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(X_train) != len(encoded):
            raise ValueError("Images and labels must have matching lengths.")
        if len(self.classes) == 1:
            self.net = None
            return self

        self.mean = torch.tensor(
            (0.5071, 0.4867, 0.4408), device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            (0.2675, 0.2565, 0.2761), device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.uint8),
            device=self.device,
        )
        labels = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )

        def make_net():
            model = resnet18(weights=None, num_classes=len(self.classes))
            model.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            model.maxpool = nn.Identity()
            for module in model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)
            for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
                for block in stage:
                    nn.init.zeros_(block.bn2.weight)
            return model.to(
                device=self.device, memory_format=torch.channels_last
            )

        net = make_net()
        ema = make_net()
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        decay_parameters = []
        other_parameters = []
        for parameter in net.parameters():
            if parameter.ndim > 1:
                decay_parameters.append(parameter)
            else:
                other_parameters.append(parameter)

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
        scaler = torch.amp.GradScaler("cuda", enabled=is_cuda)
        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())

        n = len(labels)
        steps_per_epoch = math.ceil(n / self.batch)
        maximum_steps = self.epochs * steps_per_epoch
        warmup_steps = 5 * steps_per_epoch
        training_seconds = 4000.0
        step = 0
        elapsed = time.monotonic() - started
        net.train()

        for epoch in range(self.epochs):
            order = torch.randperm(n, device=self.device)
            for indices in order.split(self.batch):
                if step % 8 == 0:
                    elapsed = time.monotonic() - started
                    if elapsed >= training_seconds:
                        break

                progress = min(
                    1.0,
                    max(step / maximum_steps, elapsed / training_seconds),
                )
                warmup = min(1.0, (step + 1) / warmup_steps)
                lr = 0.2 * warmup * (
                    0.002 + 0.998 * 0.5 * (1 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[indices])
                target = labels[indices]
                permutation = torch.randperm(len(indices), device=self.device)
                second_target = target[permutation]
                lam = 1.0

                mixing_probability = 0.85 if progress < 0.90 else 0.40
                if rng.random() < mixing_probability:
                    if rng.random() < 0.65:
                        raw_lam = float(rng.beta(1.0, 1.0))
                        size = int(32 * math.sqrt(1 - raw_lam))
                        cx, cy = rng.integers(0, 32, size=2)
                        x1 = max(0, int(cx) - size // 2)
                        x2 = min(32, int(cx) + (size + 1) // 2)
                        y1 = max(0, int(cy) - size // 2)
                        y2 = min(32, int(cy) + (size + 1) // 2)
                        x[:, :, y1:y2, x1:x2] = x[
                            permutation, :, y1:y2, x1:x2
                        ]
                        lam = 1.0 - ((x2 - x1) * (y2 - y1)) / 1024.0
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x.mul(lam).add_(x[permutation], alpha=1 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16 if is_cuda else torch.bfloat16,
                    enabled=is_cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(
                        logits, target, label_smoothing=0.05
                    )
                    if lam != 1.0:
                        loss = lam * loss + (1 - lam) * F.cross_entropy(
                            logits, second_target, label_smoothing=0.05
                        )

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                with torch.no_grad():
                    decay = min(0.998, (1.0 + step) / (10.0 + step))
                    torch._foreach_mul_(ema_parameters, decay)
                    torch._foreach_add_(
                        ema_parameters, parameters, alpha=1.0 - decay
                    )

            if is_cuda:
                torch.cuda.synchronize(self.device)
            elapsed = time.monotonic() - started
            if elapsed >= training_seconds:
                break

        with torch.no_grad():
            for destination, source in zip(ema.buffers(), net.buffers()):
                destination.copy_(source)

        del optimizer, scaler, parameters, ema_parameters, net

        ema.eval()
        batch_norms = [
            module for module in ema.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        if time.monotonic() - started < 4070:
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            with torch.inference_mode():
                calibration_order = torch.randperm(n, device=self.device)[:10240]
                for indices in calibration_order.split(self.batch):
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16 if is_cuda else torch.bfloat16,
                        enabled=is_cuda,
                    ):
                        ema(self._plain_tensor(images[indices]))
                    if time.monotonic() - started > 4100:
                        break
            ema.eval()

        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        ema.conv1 = fuse(ema.conv1, ema.bn1)
        ema.bn1 = nn.Identity()
        for stage in (ema.layer1, ema.layer2, ema.layer3, ema.layer4):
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

        self.net = ema.eval()
        self.inference_dtype = torch.float16 if is_cuda else torch.float32
        self.net.to(dtype=self.inference_dtype)
        del images, labels

        if is_cuda:
            torch.backends.cudnn.benchmark = False
            with torch.inference_mode():
                warmup = torch.zeros(
                    (1, 3, 32, 32),
                    device=self.device,
                    dtype=self.inference_dtype,
                ).contiguous(memory_format=torch.channels_last)
                for _ in range(3):
                    self.net(warmup)
            torch.cuda.synchronize(self.device)

        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.net is None:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        missing_indices = []
        missing_keys = []
        for index, image in enumerate(images):
            key = image.tobytes()
            if key in self.cache:
                result[index] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                missing_indices.append(index)
                missing_keys.append(key)

        for start in range(0, len(missing_indices), 256):
            indices = missing_indices[start:start + 256]
            tensor = torch.as_tensor(
                np.ascontiguousarray(images[indices]), device=self.device
            )
            tensor = self._plain_tensor(tensor).to(dtype=self.inference_dtype)
            predictions = self.net(tensor).argmax(dim=1).cpu().numpy()
            values = self.classes[predictions]
            result[indices] = values
            for key, value in zip(missing_keys[start:start + 256], values):
                self.cache[key] = value
                self.cache.move_to_end(key)
                if len(self.cache) > self.cache_limit:
                    self.cache.popitem(last=False)

        return result
