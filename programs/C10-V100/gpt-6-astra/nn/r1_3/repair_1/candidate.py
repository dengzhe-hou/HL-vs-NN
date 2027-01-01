import os
import time
import math
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.device = None
        self.net = None
        self.cache = OrderedDict()
        self.cache_limit = 20000

    def _make_net(self, classes):
        net = resnet18(weights=None, num_classes=classes)
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        for module in net.modules():
            if hasattr(module, "bn2") and isinstance(module.bn2, nn.BatchNorm2d):
                nn.init.zeros_(module.bn2.weight)
        return net

    def _augment(self, padded, indices):
        n = indices.numel()
        offsets = torch.randint(0, 9, (2, n, 1, 1), device=self.device)
        flips = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = offsets[0] + self.axis.view(1, 32, 1)
        columns = offsets[1] + torch.where(
            flips, 31 - self.axis.view(1, 1, 32),
            self.axis.view(1, 1, 32)
        )
        x = padded[indices[:, None, None], rows, columns]
        return x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.RandomState(int(seed))
        requested = os.getenv("HL_DEVICE")
        self.device = torch.device(
            requested if requested else
            ("cuda" if torch.cuda.is_available() else "cpu")
        )
        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(
                0.74,
                self.device.index
                if self.device.index is not None
                else torch.cuda.current_device(),
            )
            torch.backends.cudnn.benchmark = True

        self.cache.clear()
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.net = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(self.net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        self.mean = torch.tensor(
            (0.4914, 0.4822, 0.4465), device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            (0.2470, 0.2435, 0.2616), device=self.device
        ).view(1, 3, 1, 1)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        ).permute(0, 3, 1, 2).float().div_(255.0)
        images.sub_(self.mean).div_(self.std)
        padded = nn.functional.pad(images, (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        if use_cuda:
            padded = padded.half()
        del images
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        self.axis = torch.arange(32, device=self.device)

        batch = 256 if use_cuda else 128
        base_lr = 0.2 if use_cuda else 0.1
        decay, no_decay = [], []
        for parameter in self.net.parameters():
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
        live_state = self.net.state_dict()
        ema_state = ema.state_dict()
        live_float = [
            value for value in live_state.values() if value.is_floating_point()
        ]
        ema_float = [
            value for value in ema_state.values() if value.is_floating_point()
        ]
        integer_pairs = [
            (ema_state[key], value)
            for key, value in live_state.items()
            if not value.is_floating_point()
        ]

        n = len(labels)
        steps_per_epoch = (n + batch - 1) // batch
        desired_epochs = 240
        target_epochs = desired_epochs
        train_budget = 4020.0
        epoch_times = []
        updates = 0
        step = 0
        stop = False
        self.net.train()

        for epoch in range(desired_epochs):
            epoch_start = time.monotonic()
            elapsed = epoch_start - started
            if epoch >= target_epochs or elapsed >= train_budget:
                break
            order = torch.randperm(n, device=self.device)

            for offset in range(0, n, batch):
                elapsed = time.monotonic() - started
                if elapsed >= train_budget:
                    stop = True
                    break
                fractional_epoch = epoch + offset / n
                progress = min(
                    1.0,
                    max(
                        fractional_epoch / max(1, target_epochs),
                        elapsed / train_budget,
                    ),
                )
                warmup = min(1.0, (step + 1) / (5 * steps_per_epoch))
                lr = base_lr * warmup * (
                    0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                indices = order[offset:offset + batch]
                x = self._augment(padded, indices)
                y = targets[indices]
                other_y = y
                lam = 1.0
                choice = rng.rand()
                mixing = progress < 0.87
                if mixing and choice < 0.45:
                    permutation = torch.randperm(len(indices), device=self.device)
                    other_y = y[permutation]
                    ratio = math.sqrt(1.0 - rng.beta(1.0, 1.0))
                    width = int(32 * ratio)
                    center_x = rng.randint(32)
                    center_y = rng.randint(32)
                    left = max(0, center_x - width // 2)
                    right = min(32, center_x + (width + 1) // 2)
                    top = max(0, center_y - width // 2)
                    bottom = min(32, center_y + (width + 1) // 2)
                    x[:, :, top:bottom, left:right] = (
                        x[permutation, :, top:bottom, left:right]
                    )
                    lam = 1.0 - ((right - left) * (bottom - top) / 1024.0)
                elif mixing and choice < 0.60:
                    permutation = torch.randperm(len(indices), device=self.device)
                    other_y = y[permutation]
                    lam = float(rng.beta(0.2, 0.2))
                    x = x.mul(lam).add_(x[permutation], alpha=1.0 - lam)
                elif rng.rand() < 0.5:
                    centers = torch.randint(
                        0, 32, (2, len(indices), 1, 1), device=self.device
                    )
                    erase = (
                        (self.axis.view(1, 32, 1) - centers[0]).abs() < 4
                    ) & (
                        (self.axis.view(1, 1, 32) - centers[1]).abs() < 4
                    )
                    x.masked_fill_(erase[:, None], 0.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=use_cuda,
                ):
                    logits = self.net(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * (
                            nn.functional.cross_entropy(
                                logits, other_y, label_smoothing=0.05
                            )
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 4 == 0:
                    updates += 1
                    ema_decay = min(0.98, (1.0 + updates) / (10.0 + updates))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_float, live_float, 1.0 - ema_decay
                        )
                        for destination, source in integer_pairs:
                            destination.copy_(source)

            if use_cuda:
                torch.cuda.synchronize(self.device)
            epoch_times.append(time.monotonic() - epoch_start)
            if epoch == 2:
                seconds_per_epoch = float(np.mean(epoch_times[-2:]))
                remaining = max(0.0, train_budget - (time.monotonic() - started))
                target_epochs = min(
                    desired_epochs,
                    max(4, epoch + 1 + int(remaining / (seconds_per_epoch * 1.04))),
                )
            if stop:
                break

        if updates:
            self.net = ema
        self.net.eval()
        del optimizer, scaler, padded, targets, ema
        del live_state, ema_state, live_float, ema_float, integer_pairs
        del decay, no_decay

        self._fuse()
        if use_cuda:
            self.net.half()
            self.mean = self.mean.half()
            self.std = self.std.half()
            torch.cuda.empty_cache()
        self._graph = None
        if use_cuda:
            self._prepare_single_graph()
        return self

    def _fuse(self):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.net.conv1 = fuse(self.net.conv1, self.net.bn1)
        self.net.bn1 = nn.Identity()
        for layer in (
            self.net.layer1, self.net.layer2,
            self.net.layer3, self.net.layer4,
        ):
            for block in layer:
                block.conv1 = fuse(block.conv1, block.bn1)
                block.bn1 = nn.Identity()
                block.conv2 = fuse(block.conv2, block.bn2)
                block.bn2 = nn.Identity()
                if block.downsample is not None:
                    block.downsample = nn.Sequential(
                        fuse(block.downsample[0], block.downsample[1])
                    )

    def _normalize(self, raw):
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        x = raw.permute(0, 3, 1, 2).to(dtype=dtype)
        x = x.contiguous(memory_format=torch.channels_last)
        return x.div_(255.0).sub_(self.mean).div_(self.std)

    @torch.inference_mode()
    def _prepare_single_graph(self):
        self._single_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(5):
                self.net(self._normalize(self._single_input)).argmax(dim=1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._single_output = self.net(
                self._normalize(self._single_input)
            ).argmax(dim=1)
        self._graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        pending = {}
        unique_images = []
        unique_keys = []
        for i, image in enumerate(images):
            key = image.tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
            elif key in pending:
                pending[key].append(i)
            else:
                pending[key] = [i]
                unique_keys.append(key)
                unique_images.append(image)

        for start in range(0, len(unique_images), 128):
            part = np.ascontiguousarray(
                np.stack(unique_images[start:start + 128], axis=0)
            )
            if len(part) == 1 and self._graph is not None:
                self._single_input.copy_(torch.from_numpy(part))
                self._graph.replay()
                predictions = self._single_output.cpu().numpy()
            else:
                raw = torch.as_tensor(part, device=self.device)
                predictions = self.net(self._normalize(raw)).argmax(1).cpu().numpy()
            for j, prediction in enumerate(predictions):
                key = unique_keys[start + j]
                label = self.classes[int(prediction)]
                result[pending[key]] = label
                self.cache[key] = label
                if len(self.cache) > self.cache_limit:
                    self.cache.popitem(last=False)
        return result
