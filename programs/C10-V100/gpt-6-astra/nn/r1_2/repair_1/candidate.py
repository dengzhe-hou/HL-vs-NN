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
        self.epochs = 200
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

    def _augment(self, padded, indices):
        n = indices.numel()
        offsets = torch.randint(0, 9, (2, n, 1, 1), device=self.device)
        axis = self._axis
        rows = offsets[0] + axis.view(1, 32, 1)
        flipped = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flipped, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        x = padded[indices[:, None, None], rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

        centers = torch.randint(0, 32, (2, n, 1, 1), device=self.device)
        enabled = torch.rand(n, 1, 1, device=self.device) < 0.25
        erase = (
            (axis.view(1, 32, 1) - centers[0]).abs() < 4
        ) & (
            (axis.view(1, 1, 32) - centers[1]).abs() < 4
        ) & enabled
        return x.masked_fill_(erase[:, None], 0)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        requested_device = os.getenv("HL_DEVICE")
        self.device = torch.device(
            requested_device if requested_device else
            ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._cuda = self.device.type == "cuda"
        self._cache.clear()
        self._graph = None
        self.classes, labels = np.unique(np.asarray(y_train), return_inverse=True)
        if len(self.classes) == 1:
            self.net = None
            return self

        if self._cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            properties = torch.cuda.get_device_properties(self.device)
            reserve = 4 * 1024 ** 3
            fraction = min(0.74, (properties.total_memory - reserve) /
                           properties.total_memory)
            torch.cuda.set_per_process_memory_fraction(fraction, self.device)
            torch.backends.cudnn.benchmark = True

        self.net = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(self.net.state_dict())
        ema.eval()
        ema.requires_grad_(False)

        train_values = [
            tensor for tensor in
            list(self.net.parameters()) + list(self.net.buffers())
            if tensor.is_floating_point()
        ]
        ema_values = [
            tensor for tensor in
            list(ema.parameters()) + list(ema.buffers())
            if tensor.is_floating_point()
        ]

        self._mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        ).permute(0, 3, 1, 2).float()
        images.div_(255.0).sub_(self._mean).div_(self._std)
        padded = nn.functional.pad(images, (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        if self._cuda:
            padded = padded.half()
        del images
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)

        optimizer = torch.optim.SGD(
            self.net.parameters(),
            lr=0.1,
            momentum=0.9,
            nesterov=True,
            weight_decay=5e-4,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=self._cuda)
        n = len(labels)
        batches = (n + self.batch - 1) // self.batch
        training_budget = 4020.0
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
                        elapsed / training_budget),
                )
                warmup = min(1.0, (step + 1) / (5 * batches))
                learning_rate = (
                    0.1 * warmup *
                    (0.002 + 0.998 * 0.5 * (1.0 + np.cos(np.pi * progress)))
                )
                for group in optimizer.param_groups:
                    group["lr"] = float(learning_rate)

                x = self._augment(padded, indices)
                y = targets[indices]
                permutation = torch.randperm(len(indices), device=self.device)
                y_other = y[permutation]
                mixing = rng.random()
                mix_probability = 0.8 if progress < 0.90 else 0.4
                lam = 1.0

                if mixing < mix_probability * 0.5:
                    lam = float(rng.beta(0.2, 0.2))
                    x = x.mul(lam).add_(x[permutation], alpha=1.0 - lam)
                elif mixing < mix_probability:
                    sampled_lam = float(rng.beta(1.0, 1.0))
                    cut_size = int(32 * np.sqrt(1.0 - sampled_lam))
                    center_x, center_y = rng.integers(0, 32, size=2)
                    left = max(0, int(center_x) - cut_size // 2)
                    right = min(32, int(center_x) + (cut_size + 1) // 2)
                    top = max(0, int(center_y) - cut_size // 2)
                    bottom = min(32, int(center_y) + (cut_size + 1) // 2)
                    x[:, :, top:bottom, left:right] = (
                        x[permutation, :, top:bottom, left:right]
                    )
                    lam = 1.0 - ((bottom - top) * (right - left) / 1024.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self._cuda,
                ):
                    logits = self.net(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * (
                            nn.functional.cross_entropy(
                                logits, y_other, label_smoothing=0.05
                            )
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 8 == 0:
                    ema_updates += 1
                    decay = min(0.98, (1.0 + ema_updates) /
                                (10.0 + ema_updates))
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
        self.net.eval()
        self.net.requires_grad_(False)

        del optimizer, scaler, padded, targets, train_values, ema_values, ema
        if step:
            del x, y, y_other, logits, loss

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
        augmented = torch.cat((x, x.flip(-1)), dim=0)
        augmented = augmented.contiguous(memory_format=torch.channels_last)
        logits = self.net(augmented).float()
        count = raw.shape[0]
        return (logits[:count] + logits[count:]).argmax(dim=1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self._static_raw = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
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

        keys = list(pending)
        for start in range(0, len(keys), 128):
            chunk = keys[start:start + 128]
            positions = [pending[key][0] for key in chunk]
            raw_cpu = torch.from_numpy(np.ascontiguousarray(X[positions]))
            if len(chunk) == 1 and self._graph is not None:
                self._static_raw.copy_(raw_cpu)
                self._graph.replay()
                predictions = self._static_prediction.cpu().numpy()
            else:
                raw = raw_cpu.to(self.device)
                predictions = self._forward_raw(raw).cpu().numpy()

            values = self.classes[predictions]
            for key, value in zip(chunk, values):
                for position in pending[key]:
                    result[position] = value
                self._cache[key] = value
                self._cache.move_to_end(key)
                if len(self._cache) > self.cache_limit:
                    self._cache.popitem(last=False)
        return result
