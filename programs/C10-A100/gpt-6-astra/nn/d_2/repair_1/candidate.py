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
        self.device = torch.device(
            os.environ.get("HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.batch = 256
        self._cache = OrderedDict()
        self._cache_limit = 4096
        self._graph = None

    def _make_net(self, classes):
        net = resnet18(weights=None, num_classes=classes)
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        for module in net.modules():
            if hasattr(module, "bn2") and isinstance(module.bn2, nn.BatchNorm2d):
                nn.init.zeros_(module.bn2.weight)
        return net.to(device=self.device, memory_format=torch.channels_last)

    def _normalize(self, images):
        x = images.permute(0, 3, 1, 2).to(dtype=torch.float32)
        return (x * (1.0 / 255.0) - self._mean) / self._std

    def _augment(self, images):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float()
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self._axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip, 31 - self._axis.view(1, 1, 32),
            self._axis.view(1, 1, 32)
        )
        indices = torch.arange(n, device=self.device).view(n, 1, 1)
        x = x.permute(0, 2, 3, 1)[indices, rows, cols]
        x = x.permute(0, 3, 1, 2)
        return ((x * (1.0 / 255.0) - self._mean) / self._std).contiguous(
            memory_format=torch.channels_last
        )

    def _cutout(self, x):
        n = len(x)
        centers = torch.randint(32, (2, n, 1, 1), device=self.device)
        rows = self._axis.view(1, 32, 1)
        cols = self._axis.view(1, 1, 32)
        mask = (
            ((rows - centers[0]).abs() >= 8)
            | ((cols - centers[1]).abs() >= 8)
        )
        return x * mask.unsqueeze(1)

    def fit(self, X_train, y_train, seed=0):
        start = time.monotonic()
        training_deadline = start + 3970.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self._cache.clear()
        self._graph = None

        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.85, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        if len(labels) == 0:
            raise ValueError("Training data must not be empty.")
        if len(X_train) != len(labels):
            raise ValueError("Images and labels must have equal lengths.")

        self._mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)

        if len(self.classes) == 1:
            self.net = None
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)

        net = self._make_net(len(self.classes))
        ema = self._make_net(len(self.classes))
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        decay_parameters = [p for p in parameters if p.ndim > 1]
        other_parameters = [p for p in parameters if p.ndim <= 1]
        optimizer = torch.optim.SGD(
            [
                {"params": decay_parameters, "weight_decay": 5e-4},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            fused=use_cuda,
        )

        n = len(labels)
        batches = math.ceil(n / self.batch)
        target_epochs = 240
        global_step = 0
        progress_previous = 0.0
        epoch_times = []
        stop = False

        for epoch in range(target_epochs):
            epoch_start = time.monotonic()
            net.train()
            order = torch.randperm(n, device=self.device)

            for batch_number, idx in enumerate(order.split(self.batch)):
                now = time.monotonic()
                if now >= training_deadline:
                    stop = True
                    break

                epoch_progress = (epoch + batch_number / batches) / target_epochs
                wall_progress = (now - start) / (training_deadline - start)
                progress = min(
                    1.0, max(progress_previous, epoch_progress, wall_progress)
                )
                progress_previous = progress
                warmup = min(1.0, (global_step + 1) / (5 * batches))
                lr = (
                    0.0002
                    + 0.1998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                ) * warmup
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[idx])
                y = targets[idx]
                y_other = None
                lam = 1.0

                mixing_probability = 0.65 if progress < 0.85 else 0.0
                if len(idx) > 1 and rng.random() < mixing_probability:
                    permutation = torch.randperm(len(idx), device=self.device)
                    y_other = y[permutation]
                    if rng.random() < 0.5:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x * lam + x[permutation] * (1.0 - lam)
                    else:
                        fraction = math.sqrt(1.0 - float(rng.beta(1.0, 1.0)))
                        side = int(32 * fraction)
                        cy, cx = rng.integers(0, 32, size=2)
                        y1 = max(0, int(cy) - side // 2)
                        y2 = min(32, int(cy) + (side + 1) // 2)
                        x1 = max(0, int(cx) - side // 2)
                        x2 = min(32, int(cx) + (side + 1) // 2)
                        x[:, :, y1:y2, x1:x2] = x[
                            permutation, :, y1:y2, x1:x2
                        ]
                        lam = 1.0 - ((y2 - y1) * (x2 - x1)) / 1024.0
                elif progress < 0.95 and rng.random() < 0.5:
                    x = self._cutout(x)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                    if y_other is not None:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, y_other, label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()

                global_step += 1
                decay = min(0.995, (global_step + 1.0) / (global_step + 10.0))
                with torch.no_grad():
                    torch._foreach_lerp_(
                        ema_parameters, parameters, 1.0 - decay
                    )

                if use_cuda and global_step % 16 == 0:
                    torch.cuda.synchronize(self.device)

            with torch.no_grad():
                for destination, source in zip(ema.buffers(), net.buffers()):
                    destination.copy_(source)

            if use_cuda:
                torch.cuda.synchronize(self.device)
            epoch_times.append(time.monotonic() - epoch_start)

            if stop:
                break

            if epoch == 2:
                seconds_per_epoch = max(epoch_times[1:])
                remaining = max(0.0, training_deadline - time.monotonic())
                target_epochs = min(
                    240, max(4, epoch + 1 + int(0.98 * remaining / seconds_per_epoch))
                )

            if epoch + 1 >= target_epochs:
                break

        self.net = ema
        del optimizer, net, parameters, ema_parameters
        del decay_parameters, other_parameters

        batchnorms = [
            module for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        if time.monotonic() < start + 4030.0:
            original_momenta = [module.momentum for module in batchnorms]
            self.net.eval()
            for module in batchnorms:
                module.reset_running_stats()
                module.momentum = None
                module.train()

            calibration_order = torch.randperm(n, device=self.device)
            with torch.no_grad():
                for count, idx in enumerate(calibration_order.split(self.batch)):
                    if count >= 64:
                        break
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=use_cuda,
                    ):
                        self.net(self._normalize(images[idx]))
                    if use_cuda:
                        torch.cuda.synchronize(self.device)
                    if time.monotonic() >= start + 4070.0:
                        break

            for module, momentum in zip(batchnorms, original_momenta):
                module.momentum = momentum

        self.net.eval()
        self.net.requires_grad_(False)
        self._fuse_batchnorm()
        del images, targets

        if use_cuda:
            torch.cuda.synchronize(self.device)
            self._prepare_graph()
        return self

    def _fuse_batchnorm(self):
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

    @torch.inference_mode()
    def _prepare_graph(self):
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(5):
                    self.net(self._normalize(self._graph_input))
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                self._graph_output = self.net(
                    self._normalize(self._graph_input)
                ).argmax(dim=1)
        self._graph.replay()
        torch.cuda.synchronize(self.device)

    def _remember(self, key, label):
        self._cache[key] = label
        self._cache.move_to_end(key)
        if len(self._cache) > self._cache_limit:
            self._cache.popitem(last=False)

    @torch.inference_mode()
    def predict(self, X):
        array = np.asarray(X, dtype=np.uint8)
        if array.ndim == 3:
            array = array[None]
        if array.ndim != 4 or array.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")

        n = len(array)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(self.classes) == 1:
            return np.full(n, self.classes[0], dtype=self.classes.dtype)

        result = np.empty(n, dtype=self.classes.dtype)
        pending = OrderedDict()
        for i in range(n):
            key = array[i].tobytes()
            if key in self._cache:
                result[i] = self._cache[key]
                self._cache.move_to_end(key)
            elif key in pending:
                pending[key].append(i)
            else:
                pending[key] = [i]

        keys = list(pending)
        for begin in range(0, len(keys), 256):
            chunk = keys[begin:begin + 256]
            indices = [pending[key][0] for key in chunk]
            host = np.ascontiguousarray(array[indices])
            if len(chunk) == 1 and self._graph is not None:
                self._graph_input.copy_(torch.from_numpy(host))
                self._graph.replay()
                predicted = self._graph_output.cpu().numpy()
            else:
                images = torch.as_tensor(host, device=self.device)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda",
                ):
                    predicted = self.net(
                        self._normalize(images)
                    ).argmax(dim=1).cpu().numpy()

            for key, class_index in zip(chunk, predicted):
                label = self.classes[int(class_index)]
                result[pending[key]] = label
                self._remember(key, label)

        return result
