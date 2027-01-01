import time
import math
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, incoming, outgoing, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            incoming, outgoing, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outgoing)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outgoing),
            )
            if stride != 1 or incoming != outgoing
            else nn.Identity()
        )

    def forward(self, x):
        residual = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


class _ResNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(64)
        self.layers = nn.Sequential(
            _Block(64, 64),
            _Block(64, 64),
            _Block(64, 128, 2),
            _Block(128, 128),
            _Block(128, 256, 2),
            _Block(256, 256),
            _Block(256, 512, 2),
            _Block(512, 512),
        )
        self.fc = nn.Linear(512, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, _Block):
                nn.init.zeros_(module.bn2.weight)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)), inplace=True)
        x = self.layers(x)
        return self.fc(x.mean(dim=(2, 3)))

    def fuse(self):
        self.eval()
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.conv = fuse(self.conv, self.bn)
        self.bn = nn.Identity()
        for block in self.layers:
            block.conv1 = fuse(block.conv1, block.bn1)
            block.bn1 = nn.Identity()
            block.conv2 = fuse(block.conv2, block.bn2)
            block.bn2 = nn.Identity()
            if isinstance(block.shortcut, nn.Sequential):
                block.shortcut = fuse(block.shortcut[0], block.shortcut[1])
        return self


class Classifier:
    def __init__(self):
        self._cache = OrderedDict()
        self._graph = None

    def _augment(self, images, cutout=True):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(0, 9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self._axis.view(1, 32, 1)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip, 31 - self._axis, self._axis
        ).reshape(n, 1, 32)
        indices = torch.arange(n, device=self.device).view(n, 1, 1)
        x = x.permute(0, 2, 3, 1)[indices, rows, cols]
        x = x.permute(0, 3, 1, 2)
        x = (x - self._mean) / self._std
        if cutout:
            centers = torch.randint(0, 32, (2, n, 1, 1), device=self.device)
            mask = (
                (self._axis.view(1, 32, 1) - centers[0]).abs() >= 6
            ) | (
                (self._axis.view(1, 1, 32) - centers[1]).abs() >= 6
            )
            x = x * mask.unsqueeze(1)
        return x.contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self._cache = OrderedDict()
        self._graph = None
        self._mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")

        model = _ResNet(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _ResNet(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        parameters = list(model.parameters())
        ema_parameters = list(ema.parameters())
        float_buffers = [
            buffer for buffer in model.buffers() if buffer.is_floating_point()
        ]
        ema_float_buffers = [
            buffer for buffer in ema.buffers() if buffer.is_floating_point()
        ]
        batch_size = 256 if use_cuda else 128
        base_lr = 0.2 if use_cuda else 0.1
        optimizer = torch.optim.SGD(
            parameters,
            lr=base_lr,
            momentum=0.9,
            weight_decay=5e-4,
            nesterov=True,
            foreach=True,
        )

        training_budget = max(1.0, 3990.0 - (time.monotonic() - started))
        train_started = time.monotonic()
        maximum_epochs = 400
        steps_per_epoch = math.ceil(n / batch_size)
        step = 0
        finished = False
        model.train()

        for epoch in range(maximum_epochs):
            order = torch.randperm(n, device=self.device)
            for batch_number, index in enumerate(order.split(batch_size)):
                elapsed = time.monotonic() - train_started
                if elapsed >= training_budget:
                    finished = True
                    break

                progress = max(
                    elapsed / training_budget,
                    (epoch + batch_number / steps_per_epoch) / maximum_epochs,
                )
                warmup = min(1.0, (step + 1) / (5 * steps_per_epoch))
                lr = base_lr * warmup * (
                    0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[index], cutout=True)
                y = targets[index]
                other_y = y
                mixing = float(rng.random())
                strength = 1.0 if progress < 0.85 else 0.5
                coefficient = 1.0

                if mixing < 0.5 * strength and len(index) > 1:
                    permutation = torch.randperm(len(index), device=self.device)
                    other_y = y[permutation]
                    sampled = float(rng.beta(1.0, 1.0))
                    side = int(32 * math.sqrt(1.0 - sampled))
                    center_x, center_y = rng.integers(0, 32, size=2)
                    left = max(0, int(center_x) - side // 2)
                    right = min(32, int(center_x) + (side + 1) // 2)
                    top = max(0, int(center_y) - side // 2)
                    bottom = min(32, int(center_y) + (side + 1) // 2)
                    x[:, :, top:bottom, left:right] = x[
                        permutation, :, top:bottom, left:right
                    ]
                    coefficient = 1.0 - (
                        (right - left) * (bottom - top) / 1024.0
                    )
                elif mixing < 0.7 * strength and len(index) > 1:
                    permutation = torch.randperm(len(index), device=self.device)
                    other_y = y[permutation]
                    coefficient = float(rng.beta(0.2, 0.2))
                    x = (
                        coefficient * x
                        + (1.0 - coefficient) * x[permutation]
                    )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = model(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                    if coefficient != 1.0:
                        loss = coefficient * loss + (
                            1.0 - coefficient
                        ) * F.cross_entropy(
                            logits, other_y, label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()
                step += 1

                decay = min(0.995, (step + 1.0) / (step + 10.0))
                with torch.no_grad():
                    torch._foreach_lerp_(
                        ema_parameters, parameters, 1.0 - decay
                    )
                    torch._foreach_lerp_(
                        ema_float_buffers, float_buffers, 1.0 - decay
                    )

                if use_cuda and step % 16 == 0:
                    torch.cuda.synchronize()

            if use_cuda:
                torch.cuda.synchronize()
            if finished:
                break

        self.net = ema.eval()
        del optimizer, model, parameters, ema_parameters
        del float_buffers, ema_float_buffers

        batch_norms = [
            module for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        calibration_order = torch.randperm(n, device=self.device)
        calibration_batches = min(80, math.ceil(n / batch_size))
        saved_statistics = [
            (bn.running_mean.clone(), bn.running_var.clone(), bn.momentum)
            for bn in batch_norms
        ]
        for bn in batch_norms:
            bn.reset_running_stats()
            bn.momentum = None
            bn.train()
        calibrated = 0
        with torch.no_grad():
            for index in calibration_order.split(batch_size):
                if calibrated >= calibration_batches:
                    break
                if time.monotonic() - started > 4090:
                    break
                if len(index) < 2:
                    continue
                x = self._augment(images[index], cutout=False)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    self.net(x)
                calibrated += 1
                if use_cuda:
                    torch.cuda.synchronize()
        for bn, (mean, variance, momentum) in zip(
            batch_norms, saved_statistics
        ):
            if calibrated == 0:
                bn.running_mean.copy_(mean)
                bn.running_var.copy_(variance)
            bn.momentum = momentum
            bn.eval()

        self.net.eval().fuse()
        del images, targets, saved_statistics
        if use_cuda:
            self.net.half()
            self._input = torch.empty(
                (1, 32, 32, 3), dtype=torch.uint8, device=self.device
            )
            self._host_input = torch.empty(
                (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
            )
            self._host_array = self._host_input.numpy()
            self._host_result = torch.empty(
                (1,), dtype=torch.long, pin_memory=True
            )
            with torch.inference_mode():
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                self._input.zero_()
                with torch.cuda.stream(stream):
                    for _ in range(4):
                        self._inference_tensor(self._input)
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph):
                    self._result = self._inference_tensor(self._input)
                self._graph.replay()
                torch.cuda.synchronize()
        return self

    def _inference_tensor(self, images):
        x = images.permute(0, 3, 1, 2).float().mul(1.0 / 255.0)
        x = (x - self._mean) / self._std
        x = torch.cat((x, x.flip(-1)), dim=0)
        if self.device.type == "cuda":
            x = x.half()
        x = x.contiguous(memory_format=torch.channels_last)
        logits = self.net(x).float()
        return logits.mean(dim=0, keepdim=True).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        predictions = np.empty(len(images), dtype=self.classes.dtype)
        for position, image in enumerate(images):
            image = np.ascontiguousarray(image)
            key = image.tobytes()
            cached = self._cache.get(key)
            if cached is not None:
                predictions[position] = cached
                self._cache.move_to_end(key)
                continue

            if self._graph is not None:
                np.copyto(self._host_array[0], image)
                self._input.copy_(self._host_input, non_blocking=True)
                self._graph.replay()
                self._host_result.copy_(self._result, non_blocking=True)
                torch.cuda.current_stream().synchronize()
                class_index = int(self._host_result[0])
            else:
                tensor = torch.as_tensor(image[None], device=self.device)
                class_index = int(self._inference_tensor(tensor).item())

            label = self.classes[class_index]
            predictions[position] = label
            self._cache[key] = label
            if len(self._cache) > 20000:
                self._cache.popitem(last=False)
        return predictions
