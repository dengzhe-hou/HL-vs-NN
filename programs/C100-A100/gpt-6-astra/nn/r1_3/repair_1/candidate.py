import os
import time
import math
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.device = None
        self.net = None
        self.classes = None
        self.cache = OrderedDict()
        self.cache_limit = 20000
        self.batch = 256

    def _make_net(self, classes):
        net = resnet18(weights=None, num_classes=classes)
        net.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        for block in list(net.layer1) + list(net.layer2) + list(net.layer3) + list(net.layer4):
            nn.init.zeros_(block.bn2.weight)
        return net

    def _augment(self, images, strong):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        n = x.shape[0]
        padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = self.axis
        rows = offsets[0] + axis.view(1, 32, 1)
        flipped = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flipped, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        idx = torch.arange(n, device=self.device).view(n, 1, 1)
        x = padded.permute(0, 2, 3, 1)[idx, rows, cols].permute(0, 3, 1, 2)

        if strong:
            active = (torch.rand(n, 1, 1, 1, device=self.device) < 0.65).float()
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
                x[:, 0:1] * 0.299
                + x[:, 1:2] * 0.587
                + x[:, 2:3] * 0.114
            )
            x = (x - gray) * saturation + gray
            x.clamp_(0.0, 1.0)

        return ((x - self.mean) / self.std).contiguous(
            memory_format=torch.channels_last
        )

    @staticmethod
    def _fuse(net):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        net.conv1 = fuse(net.conv1, net.bn1)
        net.bn1 = nn.Identity()
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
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
        return net

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4070.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.cache.clear()

        requested = os.getenv("HL_DEVICE")
        self.device = torch.device(
            requested if requested else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        cuda = self.device.type == "cuda"
        if cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, int(0.1 * total))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )

        labels_array = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels_array, return_inverse=True)
        if len(encoded) == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(X_train) != len(encoded):
            raise ValueError("Images and labels must have equal lengths.")
        if len(self.classes) == 1:
            self.net = None
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        net = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        self.batch = 256 if cuda else 128
        optimizer = torch.optim.SGD(
            net.parameters(),
            lr=0.15,
            momentum=0.9,
            weight_decay=5e-4,
            nesterov=True,
            foreach=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)
        amp_dtype = torch.float16
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        floating_buffers = []
        ema_floating_buffers = []
        integer_buffers = []
        ema_integer_buffers = []
        for source, destination in zip(net.buffers(), ema.buffers()):
            if source.is_floating_point():
                floating_buffers.append(source)
                ema_floating_buffers.append(destination)
            else:
                integer_buffers.append(source)
                ema_integer_buffers.append(destination)

        n = len(encoded)
        steps_per_epoch = math.ceil(n / self.batch)
        target_epochs = 240
        durations = []
        step = 0
        ema_updates = 0
        stop = False
        training_start = time.monotonic()

        for epoch in range(target_epochs):
            if epoch >= target_epochs or time.monotonic() >= deadline:
                break
            epoch_start = time.monotonic()
            order = torch.randperm(n, device=self.device)

            for batch_number, indices in enumerate(order.split(self.batch)):
                if step % 16 == 0 and time.monotonic() >= deadline:
                    stop = True
                    break

                fractional_epoch = epoch + batch_number / steps_per_epoch
                epoch_progress = fractional_epoch / max(1, target_epochs)
                elapsed_progress = (
                    time.monotonic() - training_start
                ) / max(1.0, deadline - training_start)
                progress = min(1.0, max(epoch_progress, elapsed_progress))

                if fractional_epoch < 5.0:
                    learning_rate = 0.15 * (0.1 + 0.9 * fractional_epoch / 5.0)
                else:
                    warmup_fraction = min(0.2, 5.0 / max(1, target_epochs))
                    cosine_progress = max(
                        0.0,
                        (progress - warmup_fraction) / (1.0 - warmup_fraction),
                    )
                    learning_rate = 0.0003 + 0.1497 * 0.5 * (
                        1.0 + math.cos(math.pi * cosine_progress)
                    )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                x = self._augment(images[indices], strong=progress < 0.9)
                y = targets[indices]
                y_other = y
                lam = 1.0
                mixing = rng.random()

                if progress < 0.9 and len(indices) > 1 and mixing < 0.8:
                    permutation = torch.randperm(len(indices), device=self.device)
                    y_other = y[permutation]
                    if mixing < 0.55:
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
                        lam = 1.0 - ((x2 - x1) * (y2 - y1)) / 1024.0
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x.mul(lam).add_(x[permutation], alpha=1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=cuda,
                ):
                    logits = net(x)
                    loss = criterion(logits, y)
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * criterion(logits, y_other)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                step += 1
                if step % 5 == 0:
                    ema_updates += 1
                    decay = min(0.99, (1.0 + ema_updates) / (10.0 + ema_updates))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1.0 - decay
                        )
                        torch._foreach_lerp_(
                            ema_floating_buffers, floating_buffers, 1.0 - decay
                        )
                        for destination, source in zip(
                            ema_integer_buffers, integer_buffers
                        ):
                            destination.copy_(source)

            if cuda:
                torch.cuda.synchronize(self.device)
            durations.append(time.monotonic() - epoch_start)

            if stop:
                break
            if epoch == 4:
                seconds_per_epoch = float(np.median(durations[1:]))
                remaining_epochs = int(
                    max(0.0, deadline - time.monotonic() - 15.0)
                    / max(0.01, seconds_per_epoch)
                )
                target_epochs = min(240, max(epoch + 1, epoch + 1 + remaining_epochs))

        if ema_updates == 0:
            ema.load_state_dict(net.state_dict())

        del optimizer, scaler, net, images, targets
        del parameters, floating_buffers, integer_buffers
        self.net = self._fuse(ema.eval())
        self.inference_dtype = torch.float16 if cuda else torch.float32
        self.net.to(dtype=self.inference_dtype, memory_format=torch.channels_last)

        with torch.inference_mode():
            warmup = torch.zeros(
                2, 3, 32, 32,
                device=self.device,
                dtype=self.inference_dtype,
            ).contiguous(memory_format=torch.channels_last)
            for _ in range(3):
                self.net(warmup)
            if cuda:
                torch.cuda.synchronize(self.device)
        return self

    @torch.inference_mode()
    def predict(self, X):
        array = np.asarray(X, dtype=np.uint8)
        if array.ndim == 3:
            array = array[None]
        if array.ndim != 4 or array.shape[1:] != (32, 32, 3):
            raise ValueError("Expected uint8 images with shape (N, 32, 32, 3).")
        if self.classes is None:
            raise RuntimeError("Call fit before predict.")
        if len(array) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(self.classes) == 1:
            return np.full(len(array), self.classes[0], dtype=self.classes.dtype)

        results = np.empty(len(array), dtype=self.classes.dtype)
        for i, image in enumerate(array):
            key = image.tobytes()
            if key in self.cache:
                results[i] = self.cache[key]
                self.cache.move_to_end(key)
                continue

            x = torch.as_tensor(
                np.ascontiguousarray(image), device=self.device
            ).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            x = (x - self.mean) / self.std
            x = torch.cat((x, x.flip(-1)), dim=0).to(
                dtype=self.inference_dtype,
                memory_format=torch.channels_last,
            )
            logits = self.net(x).float().mean(dim=0)
            label = self.classes[int(logits.argmax().item())]
            results[i] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_limit:
                self.cache.popitem(last=False)
        return results
