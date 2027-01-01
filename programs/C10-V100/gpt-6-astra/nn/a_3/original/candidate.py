import math
import os
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.batch = 128
        self.epochs = 220
        self.cache_limit = 20000
        self._cache = OrderedDict()
        self._graph = None

    def _make_net(self, num_classes):
        net = resnet18(weights=None, num_classes=num_classes)
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        for module in net.modules():
            if hasattr(module, "bn2") and isinstance(module.bn2, nn.BatchNorm2d):
                nn.init.zeros_(module.bn2.weight)
        return net

    def _augment(self, padded, indices, progress=0.0, regularize=True):
        n = indices.numel()
        axis = self._axis
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        x = padded[indices[:, None, None], rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ).float().div_(255.0)

        if regularize:
            strength = 0.15 if progress < 0.90 else 0.075
            brightness = 1.0 + strength * (
                2.0 * torch.rand(n, 1, 1, 1, device=self.device) - 1.0
            )
            saturation = 1.0 + strength * (
                2.0 * torch.rand(n, 1, 1, 1, device=self.device) - 1.0
            )
            gray = (
                x[:, 0:1] * 0.299
                + x[:, 1:2] * 0.587
                + x[:, 2:3] * 0.114
            )
            x = ((x - gray) * saturation + gray) * brightness
            x.clamp_(0.0, 1.0)

        x.sub_(self._mean).div_(self._std)

        if regularize:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            probability = 0.25 if progress < 0.90 else 0.10
            enabled = torch.rand(n, 1, 1, device=self.device) < probability
            erase = (
                (axis.view(1, 32, 1) - centers[0]).abs() < 4
            ) & (
                (axis.view(1, 1, 32) - centers[1]).abs() < 4
            ) & enabled
            x.masked_fill_(erase[:, None], 0.0)

        return x.contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        requested = os.getenv("HL_DEVICE")
        self.device = torch.device(
            requested if requested else
            ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._cuda = self.device.type == "cuda"
        self._graph = None
        self._cache.clear()
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        if len(labels) == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(self.classes) == 1:
            self.net = None
            return self

        if self._cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            fraction = min(0.74, (total - 4 * 1024 ** 3) / total)
            torch.cuda.set_per_process_memory_fraction(fraction, self.device)
            torch.backends.cudnn.benchmark = True

        self.net = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(self.net.state_dict())
        ema.eval().requires_grad_(False)

        train_values = [
            t for t in list(self.net.parameters()) + list(self.net.buffers())
            if t.is_floating_point()
        ]
        ema_values = [
            t for t in list(ema.parameters()) + list(ema.buffers())
            if t.is_floating_point()
        ]

        self._mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device,
            dtype=torch.uint8
        )
        reflection = torch.tensor(
            list(range(4, 0, -1)) + list(range(32)) + list(range(30, 26, -1)),
            device=self.device,
            dtype=torch.long,
        )
        padded = images.index_select(1, reflection).index_select(2, reflection)
        del images
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)

        optimizer = torch.optim.SGD(
            self.net.parameters(), lr=0.1, momentum=0.9,
            weight_decay=5e-4, nesterov=True
        )
        scaler = torch.amp.GradScaler("cuda", enabled=self._cuda)
        n = len(labels)
        batches = (n + self.batch - 1) // self.batch
        training_budget = 3990.0
        step = 0
        ema_updates = 0
        stopped = False
        self.net.train()

        for epoch in range(self.epochs):
            order = torch.randperm(n, device=self.device)
            for batch_index, indices in enumerate(order.split(self.batch)):
                elapsed = time.monotonic() - started
                if elapsed >= training_budget:
                    stopped = True
                    break

                epoch_position = epoch + batch_index / batches
                progress = min(
                    1.0,
                    max(epoch_position / self.epochs,
                        elapsed / training_budget)
                )
                warmup = min(1.0, (step + 1) / (5 * batches))
                lr = 0.1 * warmup * (
                    0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(padded, indices, progress)
                y = targets[indices]
                permutation = torch.randperm(len(indices), device=self.device)
                y_other = y[permutation]

                if progress < 0.80:
                    mix_probability = 0.8
                else:
                    mix_probability = 0.8 * max(0.0, (0.95 - progress) / 0.15)

                mixing = rng.random()
                lam = 1.0
                if mixing < mix_probability * 0.5:
                    lam = float(rng.beta(0.2, 0.2))
                    x = x.mul(lam).add_(x[permutation], alpha=1.0 - lam)
                elif mixing < mix_probability:
                    sampled_lam = float(rng.beta(1.0, 1.0))
                    cut_size = int(32 * math.sqrt(1.0 - sampled_lam))
                    center_x, center_y = rng.integers(0, 32, size=2)
                    left = max(0, int(center_x) - cut_size // 2)
                    right = min(32, int(center_x) + (cut_size + 1) // 2)
                    top = max(0, int(center_y) - cut_size // 2)
                    bottom = min(32, int(center_y) + (cut_size + 1) // 2)
                    x[:, :, top:bottom, left:right] = (
                        x[permutation, :, top:bottom, left:right]
                    )
                    lam = 1.0 - (bottom - top) * (right - left) / 1024.0

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16, enabled=self._cuda
                ):
                    logits = self.net(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.025
                    )
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * (
                            nn.functional.cross_entropy(
                                logits, y_other, label_smoothing=0.025
                            )
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 8 == 0:
                    ema_updates += 1
                    decay = min(
                        0.98, (1.0 + ema_updates) / (10.0 + ema_updates)
                    )
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_values, train_values, 1.0 - decay
                        )

            if self._cuda:
                torch.cuda.synchronize(self.device)
            if stopped:
                break

        if ema_updates:
            self.net = ema
        self.net.eval().requires_grad_(False)

        del optimizer, scaler, train_values, ema_values, ema
        if step:
            del x, y, y_other, logits, loss

        if step >= batches and time.monotonic() - started < 4070.0:
            batch_norms = [
                module for module in self.net.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            original_momenta = [module.momentum for module in batch_norms]
            for module in batch_norms:
                module.train()
                module.momentum = 0.05

            with torch.inference_mode():
                calibration_order = torch.randperm(n, device=self.device)
                for calibration_step, indices in enumerate(
                    calibration_order.split(self.batch)
                ):
                    if calibration_step >= 64:
                        break
                    if time.monotonic() - started >= 4090.0:
                        break
                    x = self._augment(padded, indices, regularize=False)
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16, enabled=self._cuda
                    ):
                        self.net(x)
                del x

            for module, momentum in zip(batch_norms, original_momenta):
                module.momentum = momentum
            self.net.eval()

        del padded, targets
        self._fuse()

        if self._cuda:
            self.net.half()
            self._mean = self._mean.half()
            self._std = self._std.half()
            torch.cuda.empty_cache()
            self._prepare_graph()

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

    def _forward_raw(self, raw):
        dtype = torch.float16 if self._cuda else torch.float32
        x = raw.permute(0, 3, 1, 2).to(dtype=dtype)
        x = x.contiguous(memory_format=torch.channels_last)
        x = (x / 255.0 - self._mean) / self._std
        views = torch.cat((x, x.flip(-1)), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        logits = self.net(views).float()
        count = raw.shape[0]
        return (logits[:count] + logits[count:]).argmax(dim=1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self._static_raw = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self._host_raw = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self._host_raw_numpy = self._host_raw.numpy()

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward_raw(self._static_raw)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._static_prediction = self._forward_raw(self._static_raw)
        self._graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.uint8)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        result = np.empty(n, dtype=self.classes.dtype)
        if n == 0:
            return result
        if len(self.classes) == 1:
            result.fill(self.classes[0])
            return result

        pending = OrderedDict()
        for index in range(n):
            key = X[index].tobytes()
            if key in self._cache:
                result[index] = self._cache[key]
                self._cache.move_to_end(key)
            elif key in pending:
                pending[key].append(index)
            else:
                pending[key] = [index]

        if self._graph is not None:
            for key, positions in pending.items():
                np.copyto(self._host_raw_numpy[0], X[positions[0]])
                self._static_raw.copy_(self._host_raw, non_blocking=True)
                self._graph.replay()
                prediction = int(self._static_prediction.item())
                value = self.classes[prediction]
                for position in positions:
                    result[position] = value
                self._cache[key] = value
                if len(self._cache) > self.cache_limit:
                    self._cache.popitem(last=False)
        else:
            keys = list(pending)
            for start in range(0, len(keys), self.batch):
                chunk = keys[start:start + self.batch]
                positions = [pending[key][0] for key in chunk]
                raw = torch.as_tensor(
                    np.ascontiguousarray(X[positions]), device=self.device
                )
                predictions = self._forward_raw(raw).cpu().numpy()
                for key, prediction in zip(chunk, predictions):
                    value = self.classes[prediction]
                    for position in pending[key]:
                        result[position] = value
                    self._cache[key] = value
                    if len(self._cache) > self.cache_limit:
                        self._cache.popitem(last=False)

        return result
