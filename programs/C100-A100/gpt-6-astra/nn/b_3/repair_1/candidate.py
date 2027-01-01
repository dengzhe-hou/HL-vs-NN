import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.resnet import ResNet, BasicBlock


class _SEBlock(BasicBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        channels = self.conv2.out_channels
        hidden = max(16, channels // 16)
        self.se_reduce = nn.Conv2d(channels, hidden, 1)
        self.se_expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        gate = out.mean((2, 3), keepdim=True)
        gate = F.relu(self.se_reduce(gate), inplace=True)
        out = out * torch.sigmoid(self.se_expand(gate))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class Classifier:
    def __init__(self):
        self.net = None
        self.cache = OrderedDict()
        self.cache_size = 16384

    def _make_net(self, classes):
        net = ResNet(
            _SEBlock, [2, 2, 2, 2],
            num_classes=classes, zero_init_residual=True
        )
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        nn.init.kaiming_normal_(
            net.conv1.weight, mode="fan_out", nonlinearity="relu"
        )
        return net

    def _normalize(self, x):
        return (x - self.mean) * self.inv_std

    def _crop(self, images):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        return padded.permute(0, 2, 3, 1)[
            self.sample_indices[:n], rows, cols
        ].permute(0, 3, 1, 2)

    def _augment(self, images, strength):
        x = self._crop(images)
        n = len(images)

        active = (
            torch.rand(n, 1, 1, 1, device=self.device) < 0.8
        ).float()
        magnitude = 0.3 * strength
        factors = 1.0 + active * (
            torch.rand(3, n, 1, 1, 1, device=self.device) * 2.0 - 1.0
        ) * magnitude
        x = x * factors[0]
        center = x.mean((1, 2, 3), keepdim=True)
        x = (x - center) * factors[1] + center
        gray = (
            0.299 * x[:, :1] +
            0.587 * x[:, 1:2] +
            0.114 * x[:, 2:3]
        )
        x = gray + factors[2] * (x - gray)
        x = x.clamp_(0.0, 1.0)

        if strength > 0.5:
            operation = int(self.rng.integers(0, 5))
            if operation < 2:
                theta = torch.zeros(n, 2, 3, device=self.device)
                if operation == 0:
                    angle = (
                        torch.rand(n, device=self.device) * 2.0 - 1.0
                    ) * (math.pi / 12.0)
                    cosine, sine = angle.cos(), angle.sin()
                    theta[:, 0, 0] = cosine
                    theta[:, 0, 1] = -sine
                    theta[:, 1, 0] = sine
                    theta[:, 1, 1] = cosine
                else:
                    theta[:, 0, 0] = 1.0
                    theta[:, 1, 1] = 1.0
                    theta[:, 0, 1] = (
                        torch.rand(n, device=self.device) * 2.0 - 1.0
                    ) * 0.2
                grid = F.affine_grid(theta, x.size(), align_corners=False)
                x = F.grid_sample(
                    x, grid, mode="bilinear",
                    padding_mode="reflection", align_corners=False
                )
            elif operation == 2:
                apply = torch.rand(n, 1, 1, 1, device=self.device) < 0.25
                threshold = (
                    0.65 + 0.25 *
                    torch.rand(n, 1, 1, 1, device=self.device)
                )
                x = torch.where(apply & (x > threshold), 1.0 - x, x)

        return self._normalize(x).contiguous(
            memory_format=torch.channels_last
        )

    @torch.no_grad()
    def _update_ema(self, decay):
        torch._foreach_mul_(self.ema_parameters, decay)
        torch._foreach_add_(
            self.ema_parameters, self.train_parameters, alpha=1.0 - decay
        )
        for destination, source in zip(self.ema.buffers(), self.net.buffers()):
            destination.copy_(source)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        training_deadline = start + 3950.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.cache.clear()
        self.graph = None
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() else torch.device("cpu")
        )
        self.cuda = self.device.type == "cuda"

        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(total * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        array = np.asarray(X_train)
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded)
        if n == 0:
            raise ValueError("Training data must not be empty.")
        if array.shape != (n, 32, 32, 3):
            raise ValueError("Expected NHWC training images of shape (N,32,32,3).")

        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(array), dtype=torch.uint8, device=self.device
        )
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        batch_size = 256 if self.cuda else 128

        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).reshape(1, 3, 1, 1)
        self.inv_std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).reciprocal().reshape(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)
        self.sample_indices = torch.arange(
            batch_size, device=self.device
        )[:, None, None]

        self.net = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.ema = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        self.ema.load_state_dict(self.net.state_dict())
        self.ema.requires_grad_(False).eval()
        self.train_parameters = list(self.net.parameters())
        self.ema_parameters = list(self.ema.parameters())

        decay_parameters = [
            p for p in self.train_parameters if p.ndim > 1
        ]
        other_parameters = [
            p for p in self.train_parameters if p.ndim <= 1
        ]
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

        maximum_epochs = 320
        target_epochs = maximum_epochs
        steps_per_epoch = math.ceil(n / batch_size)
        epoch_times = []
        global_step = 0
        warmup = 5.0
        warmup_end_time = None
        progress_floor = 0.0
        stopped = False
        self.net.train()

        for epoch in range(maximum_epochs):
            epoch_start = time.monotonic()
            if epoch_start >= training_deadline or epoch >= target_epochs:
                break

            if epoch == 3:
                seconds_per_epoch = sum(epoch_times[1:]) / len(epoch_times[1:])
                target_epochs = min(
                    maximum_epochs,
                    max(
                        epoch + 2,
                        epoch + int(
                            (training_deadline - epoch_start) /
                            (seconds_per_epoch * 1.06)
                        ),
                    ),
                )

            order = torch.randperm(n, device=self.device)
            for step, indices in enumerate(order.split(batch_size)):
                if step % 8 == 0 and time.monotonic() >= training_deadline:
                    stopped = True
                    break

                position = epoch + step / steps_per_epoch
                if position < warmup:
                    progress = 0.0
                    lr = 0.2 * (0.1 + 0.9 * position / warmup)
                else:
                    if warmup_end_time is None:
                        warmup_end_time = time.monotonic()
                    epoch_progress = (
                        (position - warmup) /
                        max(1.0, target_epochs - warmup)
                    )
                    time_progress = (
                        (time.monotonic() - warmup_end_time) /
                        max(1.0, training_deadline - warmup_end_time)
                    )
                    progress = min(
                        1.0, max(progress_floor, epoch_progress, time_progress)
                    )
                    progress_floor = progress
                    lr = 0.0002 + 0.0999 * (
                        1.0 + math.cos(math.pi * progress)
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                strength = 1.0 if progress < 0.9 else 0.45
                x = self._augment(images[indices], strength)
                y = labels[indices]
                count = len(indices)
                permutation = torch.randperm(count, device=self.device)
                choice = self.rng.random()
                mix_probability = 0.9 if progress < 0.9 else 0.35
                lam = 1.0

                if choice < mix_probability * 0.65:
                    sampled = float(self.rng.beta(1.0, 1.0))
                    side = int(32 * math.sqrt(1.0 - sampled))
                    cx, cy = self.rng.integers(0, 32, size=2)
                    x1 = max(0, int(cx) - side // 2)
                    x2 = min(32, int(cx) + (side + 1) // 2)
                    y1 = max(0, int(cy) - side // 2)
                    y2 = min(32, int(cy) + (side + 1) // 2)
                    x[:, :, y1:y2, x1:x2] = x[
                        permutation, :, y1:y2, x1:x2
                    ]
                    lam = 1.0 - (x2 - x1) * (y2 - y1) / 1024.0
                elif choice < mix_probability:
                    lam = float(self.rng.beta(0.2, 0.2))
                    x = x * lam + x[permutation] * (1.0 - lam)
                elif progress < 0.9 and self.rng.random() < 0.25:
                    side = int(self.rng.integers(6, 13))
                    cx, cy = self.rng.integers(0, 32, size=2)
                    x1, x2 = max(0, int(cx) - side // 2), min(
                        32, int(cx) + (side + 1) // 2
                    )
                    y1, y2 = max(0, int(cy) - side // 2), min(
                        32, int(cy) + (side + 1) // 2
                    )
                    x[:, :, y1:y2, x1:x2] = 0.0

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda,
                ):
                    logits = self.net(x)
                    loss = F.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, y[permutation], label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()
                global_step += 1

                if global_step % 5 == 0:
                    updates = global_step // 5
                    decay = min(0.995, (1.0 + updates) / (10.0 + updates))
                    self._update_ema(decay)

            if self.cuda:
                torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - epoch_start)
            if stopped:
                break

        if global_step < 5:
            self.ema.load_state_dict(self.net.state_dict())

        del optimizer
        del self.train_parameters
        del self.ema_parameters
        self.net = self.ema
        del self.ema
        self.net.eval()

        batch_norms = [
            module for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        momenta = [module.momentum for module in batch_norms]
        for module in batch_norms:
            module.reset_running_stats()
            module.momentum = None
            module.train()

        with torch.no_grad():
            calibration_order = torch.randperm(n, device=self.device)
            for indices in calibration_order[:min(n, 16384)].split(batch_size):
                x = images[indices].permute(0, 3, 1, 2).float().div_(255.0)
                x = self._normalize(x).contiguous(
                    memory_format=torch.channels_last
                )
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda,
                ):
                    self.net(x)
                if self.cuda:
                    torch.cuda.synchronize()
                if time.monotonic() > start + 4080.0:
                    break

        for module, momentum in zip(batch_norms, momenta):
            module.momentum = momentum
            module.eval()

        del images, labels
        self.net.eval()
        self._fuse()
        if self.cuda:
            self.net.half()
        self._prepare_inference()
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
                    block.downsample[0] = fuse(
                        block.downsample[0], block.downsample[1]
                    )
                    block.downsample[1] = nn.Identity()

    def _inference_forward(self, images):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = self._normalize(x)
        x = torch.cat((x, x.flip(3)), dim=0)
        if self.cuda:
            x = x.half()
        x = x.contiguous(memory_format=torch.channels_last)
        logits = self.net(x).float()
        count = images.shape[0]
        return (logits[:count] + logits[count:]).argmax(1)

    @torch.no_grad()
    def _prepare_inference(self):
        self.graph = None
        if not self.cuda:
            return

        self.static_image = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.host_image = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(5):
                self._inference_forward(self.static_image)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_prediction = self._inference_forward(self.static_image)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or tuple(images.shape[1:]) != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N,32,32,3).")
        if self.constant:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        for index, image in enumerate(images):
            image = np.ascontiguousarray(image)
            key = image.tobytes()
            cached = self.cache.get(key)
            if cached is not None:
                self.cache.move_to_end(key)
                result[index] = cached
                continue

            if self.cuda:
                self.host_image[0].copy_(torch.from_numpy(image))
                self.static_image.copy_(self.host_image, non_blocking=True)
                self.graph.replay()
                predicted_index = int(self.static_prediction.item())
            else:
                tensor = torch.from_numpy(image).unsqueeze(0)
                predicted_index = int(self._inference_forward(tensor).item())

            label = self.classes[predicted_index]
            result[index] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)

        return result
