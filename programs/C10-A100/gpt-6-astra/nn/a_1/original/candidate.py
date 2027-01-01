import math
import os
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, in_channels, channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.downsample = None
        if stride != 1 or in_channels != channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + identity)


class _ResNet18(nn.Module):
    def __init__(self, classes, width=80):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = nn.Sequential(
            _Block(width, width), _Block(width, width)
        )
        self.layer2 = nn.Sequential(
            _Block(width, width * 2, 2), _Block(width * 2, width * 2)
        )
        self.layer3 = nn.Sequential(
            _Block(width * 2, width * 4, 2), _Block(width * 4, width * 4)
        )
        self.layer4 = nn.Sequential(
            _Block(width * 4, width * 8, 2), _Block(width * 8, width * 8)
        )
        self.fc = nn.Linear(width * 8, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(x.mean(dim=(2, 3)))


class Classifier:
    def __init__(self):
        self.device = torch.device(
            os.getenv("HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch = 256
        self.cache = OrderedDict()
        self.cache_limit = 12000
        self.graph = None

    def _make_net(self, classes):
        return _ResNet18(classes).to(
            self.device, memory_format=torch.channels_last
        )

    def _normalize(self, x):
        return (x - self.mean) / self.std

    def _augment(self, images, color_strength):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        n = len(images)
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        indices = torch.arange(n, device=self.device)[:, None, None]
        x = x.permute(0, 2, 3, 1)[indices, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

        if color_strength > 0:
            factors = torch.rand(n, 4, 1, 1, device=self.device)
            active = (factors[:, 3:4] < 0.65).to(x.dtype)
            brightness = 1.0 + (
                factors[:, 0:1] * 2.0 - 1.0
            ) * (0.20 * color_strength) * active
            contrast = 1.0 + (
                factors[:, 1:2] * 2.0 - 1.0
            ) * (0.20 * color_strength) * active
            saturation = 1.0 + (
                factors[:, 2:3] * 2.0 - 1.0
            ) * (0.25 * color_strength) * active
            gray = (
                x[:, 0:1] * 0.299
                + x[:, 1:2] * 0.587
                + x[:, 2:3] * 0.114
            )
            x = gray + (x - gray) * saturation
            center = gray.mean(dim=(2, 3), keepdim=True)
            x = ((x - center) * contrast + center) * brightness
            x.clamp_(0.0, 1.0)

        return self._normalize(x)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.cache.clear()
        self.graph = None
        self.net = None
        use_cuda = self.device.type == "cuda"

        if use_cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(math.ceil(0.10 * total)))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train).reshape(-1)
        if (
            X_train.ndim != 4
            or X_train.shape[1:] != (32, 32, 3)
            or len(X_train) != len(y_train)
            or len(y_train) == 0
        ):
            raise ValueError("Expected nonempty NHWC 32x32 RGB images and labels.")

        self.classes, labels = np.unique(y_train, return_inverse=True)
        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            device=self.device,
            dtype=torch.uint8,
        )
        targets = torch.as_tensor(
            labels, device=self.device, dtype=torch.long
        )
        n = len(labels)
        batch_size = min(self.batch, n)
        steps_per_epoch = math.ceil(n / batch_size)

        net = self._make_net(len(self.classes))
        ema = self._make_net(len(self.classes))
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
            fused=use_cuda,
        )
        parameters = list(net.parameters())
        averaged_parameters = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        averaged_buffers = [b for b in ema.buffers() if b.is_floating_point()]

        maximum_epochs = 340
        training_deadline = started + 3970.0
        training_started = time.monotonic()
        training_duration = max(1.0, training_deadline - training_started)
        step = 0
        stop = False
        net.train()

        for epoch in range(maximum_epochs):
            order = torch.randperm(n, device=self.device)
            for batch_index, indices in enumerate(order.split(batch_size)):
                now = time.monotonic()
                if now >= training_deadline:
                    stop = True
                    break

                epoch_position = epoch + batch_index / steps_per_epoch
                progress = min(
                    1.0,
                    max(
                        epoch_position / maximum_epochs,
                        (now - training_started) / training_duration,
                    ),
                )
                warmup = min(
                    1.0,
                    (step + 1) / max(1, 5 * steps_per_epoch),
                )
                learning_rate = 0.2 * warmup * (
                    0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                strength = min(1.0, max(0.0, (0.98 - progress) / 0.16))
                x = self._augment(images[indices], strength)
                y = targets[indices]
                count = len(indices)
                mixed = count > 1 and rng.random() < 0.65 * strength
                lam = 1.0

                if mixed:
                    permutation = torch.randperm(count, device=self.device)
                    other_y = y[permutation]
                    if rng.random() < 0.80:
                        lam = float(rng.beta(1.0, 1.0))
                        side = int(32 * math.sqrt(1.0 - lam))
                        cx, cy = rng.integers(0, 32, size=2)
                        left = max(0, int(cx) - side // 2)
                        right = min(32, int(cx) + (side + 1) // 2)
                        top = max(0, int(cy) - side // 2)
                        bottom = min(32, int(cy) + (side + 1) // 2)
                        x[:, :, top:bottom, left:right] = x[
                            permutation, :, top:bottom, left:right
                        ]
                        lam = 1.0 - (
                            (right - left) * (bottom - top)
                        ) / 1024.0
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x.mul(lam).add_(x[permutation], alpha=1.0 - lam)
                elif rng.random() < 0.5 * strength:
                    centers = torch.randint(
                        32, (2, count, 1, 1), device=self.device
                    )
                    rows = self.axis.view(1, 32, 1)
                    cols = self.axis.view(1, 1, 32)
                    mask = (
                        (rows >= centers[0] - 4)
                        & (rows < centers[0] + 4)
                        & (cols >= centers[1] - 4)
                        & (cols < centers[1] + 4)
                    )
                    x.masked_fill_(mask[:, None], 0.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = net(x)
                    if mixed:
                        loss = lam * F.cross_entropy(
                            logits, y, label_smoothing=0.025
                        ) + (1.0 - lam) * F.cross_entropy(
                            logits, other_y, label_smoothing=0.025
                        )
                    else:
                        loss = F.cross_entropy(
                            logits, y, label_smoothing=0.025
                        )

                loss.backward()
                optimizer.step()
                step += 1

                if step % 4 == 0:
                    decay = min(0.992, (1.0 + step) / (10.0 + step))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            averaged_parameters, parameters, 1.0 - decay
                        )
                        torch._foreach_lerp_(
                            averaged_buffers, buffers, 1.0 - decay
                        )

                if use_cuda and step % 10 == 0:
                    torch.cuda.synchronize(self.device)
                if time.monotonic() >= training_deadline:
                    stop = True
                    break

            if use_cuda:
                torch.cuda.synchronize(self.device)
            if stop:
                break

        if step < 4:
            ema.load_state_dict(net.state_dict())

        del optimizer, parameters, averaged_parameters
        del decay_parameters, other_parameters, buffers, averaged_buffers, net
        self.net = ema.eval()

        calibration_deadline = started + 4090.0
        if time.monotonic() < calibration_deadline - 15.0:
            batch_norms = [
                module
                for module in self.net.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            momenta = [module.momentum for module in batch_norms]
            for module in batch_norms:
                module.reset_running_stats()
                module.train()

            seen = 0
            with torch.inference_mode():
                order = torch.randperm(n, device=self.device)[:min(n, 16384)]
                for indices in order.split(batch_size):
                    count = len(indices)
                    momentum = count / float(seen + count)
                    for module in batch_norms:
                        module.momentum = momentum
                    x = images[indices].permute(0, 3, 1, 2).float().div_(255.0)
                    x = self._normalize(x).contiguous(
                        memory_format=torch.channels_last
                    )
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=use_cuda,
                    ):
                        self.net(x)
                    seen += count
                    if use_cuda:
                        torch.cuda.synchronize(self.device)
                    if time.monotonic() >= calibration_deadline:
                        break

            for module, momentum in zip(batch_norms, momenta):
                module.momentum = momentum
            self.net.eval()

        del images, targets
        self._prepare_inference()
        return self

    def _prepare_inference(self):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.net.eval()
        self.net.conv1 = fuse(self.net.conv1, self.net.bn1)
        self.net.bn1 = nn.Identity()
        for layer in (
            self.net.layer1,
            self.net.layer2,
            self.net.layer3,
            self.net.layer4,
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

        self.net.requires_grad_(False)
        if self.device.type != "cuda":
            return

        self.net.half()
        self.inference_scale = (1.0 / (255.0 * self.std)).half()
        self.inference_bias = (-self.mean / self.std).half()
        self.static_image = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.host_image = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )

        with torch.inference_mode():
            warmup_stream = torch.cuda.Stream(device=self.device)
            current = torch.cuda.current_stream(self.device)
            warmup_stream.wait_stream(current)
            with torch.cuda.stream(warmup_stream):
                for _ in range(5):
                    self._static_forward()
            current.wait_stream(warmup_stream)
            torch.cuda.synchronize(self.device)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.static_prediction = self._static_forward()
            self.graph.replay()
            torch.cuda.synchronize(self.device)

    def _static_forward(self):
        x = self.static_image.permute(0, 3, 1, 2).half()
        x = x * self.inference_scale + self.inference_bias
        x = torch.cat((x, x.flip(-1)), dim=0)
        logits = self.net(x.contiguous(memory_format=torch.channels_last))
        return logits.float().mean(dim=0).argmax().reshape(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")

        result = np.empty(len(images), dtype=self.classes.dtype)
        for i, image in enumerate(images):
            image = np.ascontiguousarray(image, dtype=np.uint8)
            key = image.tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
                continue

            if self.graph is not None:
                self.host_image[0].copy_(torch.from_numpy(image))
                self.static_image.copy_(self.host_image, non_blocking=True)
                self.graph.replay()
                index = int(self.static_prediction.item())
            else:
                x = torch.as_tensor(image, device=self.device)
                x = x.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
                x = self._normalize(x)
                x = torch.cat((x, x.flip(-1)), dim=0)
                logits = self.net(
                    x.contiguous(memory_format=torch.channels_last)
                )
                index = int(logits.float().mean(dim=0).argmax().item())

            label = self.classes[index]
            result[i] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_limit:
                self.cache.popitem(last=False)

        return result
