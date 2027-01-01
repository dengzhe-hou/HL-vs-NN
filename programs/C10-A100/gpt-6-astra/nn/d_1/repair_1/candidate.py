import os
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.device = torch.device(
            os.getenv("HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.batch = 256
        self.max_epochs = 260
        self.cache = OrderedDict()
        self.cache_limit = 20000
        self.graph = None

    def _make_net(self, classes):
        net = resnet18(weights=None, num_classes=classes)
        net.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        net.maxpool = nn.Identity()
        return net.to(self.device, memory_format=torch.channels_last)

    def _augment(self, padded, indices, generator, strength):
        n = indices.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis.view(1, 32, 1)
        flips = torch.rand(n, 1, 1, device=self.device) < 0.5
        columns = offsets[1] + torch.where(
            flips, 31 - self.axis.view(1, 1, 32), self.axis.view(1, 1, 32)
        )
        x = padded[indices[:, None, None], rows, columns]
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        x = x.contiguous(memory_format=torch.channels_last)

        if strength > 0:
            brightness = (
                torch.rand(n, 1, 1, 1, device=self.device) - 0.5
            ) * (0.25 * strength)
            contrast = 1.0 + (
                torch.rand(n, 1, 1, 1, device=self.device) - 0.5
            ) * (0.4 * strength)
            saturation = 1.0 + (
                torch.rand(n, 1, 1, 1, device=self.device) - 0.5
            ) * (0.4 * strength)
            gray = x.mean(dim=1, keepdim=True)
            x = (x - gray) * saturation + gray
            center = x.mean(dim=(1, 2, 3), keepdim=True)
            x = ((x - center) * contrast + center + brightness).clamp_(0, 1)

        return (x - self.mean) / self.std

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        training_deadline = start + 4050.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        generator = np.random.default_rng(int(seed))
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            properties = torch.cuda.get_device_properties(self.device)
            reserve = max(4 * 1024**3, int(properties.total_memory * 0.1))
            torch.cuda.set_per_process_memory_fraction(
                (properties.total_memory - reserve) / properties.total_memory,
                self.device,
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        images_np = np.asarray(X_train, dtype=np.uint8)
        labels_np = np.asarray(y_train).reshape(-1)
        if images_np.ndim != 4 or images_np.shape[1:] != (32, 32, 3):
            raise ValueError("Expected uint8 NHWC images with shape (N, 32, 32, 3).")
        if len(images_np) != len(labels_np) or len(labels_np) == 0:
            raise ValueError("Training images and labels must have equal nonzero length.")

        self.classes, encoded = np.unique(labels_np, return_inverse=True)
        self.cache.clear()
        self.graph = None
        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(images_np), device=self.device
        )
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        reflect = torch.cat(
            (
                torch.arange(4, 0, -1, device=self.device),
                torch.arange(32, device=self.device),
                torch.arange(30, 26, -1, device=self.device),
            )
        )
        padded = images.index_select(1, reflect).index_select(2, reflect)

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
            foreach=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)
        source_parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())

        count = len(labels)
        steps_per_epoch = (count + self.batch - 1) // self.batch
        total_steps = self.max_epochs * steps_per_epoch
        warmup_steps = 5 * steps_per_epoch
        step = 0
        progress = 0.0
        ema_updates = 0
        stop = False
        net.train()

        for epoch in range(self.max_epochs):
            order = torch.randperm(count, device=self.device)
            for indices in order.split(self.batch):
                now = time.monotonic()
                if now >= training_deadline:
                    stop = True
                    break

                time_progress = (now - start) / 4050.0
                progress = min(
                    1.0, max(progress, step / max(1, total_steps - 1), time_progress)
                )
                warmup = min(1.0, (step + 1) / max(1, warmup_steps))
                learning_rate = (
                    0.0002
                    + 0.1998 * 0.5 * (1.0 + np.cos(np.pi * progress))
                ) * warmup
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                strength = 1.0 if progress < 0.9 else 0.5
                x = self._augment(padded, indices, generator, strength)
                target = labels[indices]
                other_target = target
                weight = 1.0
                choice = generator.random()

                if progress < 0.95 and choice < 0.55:
                    permutation = torch.randperm(len(indices), device=self.device)
                    other_target = target[permutation]
                    sampled_weight = generator.beta(1.0, 1.0)
                    side = int(32 * np.sqrt(1.0 - sampled_weight))
                    center_x = int(generator.integers(32))
                    center_y = int(generator.integers(32))
                    x0 = max(0, center_x - side // 2)
                    x1 = min(32, center_x + (side + 1) // 2)
                    y0 = max(0, center_y - side // 2)
                    y1 = min(32, center_y + (side + 1) // 2)
                    x[:, :, y0:y1, x0:x1] = x[
                        permutation, :, y0:y1, x0:x1
                    ]
                    weight = 1.0 - ((x1 - x0) * (y1 - y0)) / 1024.0
                elif progress < 0.95 and choice < 0.75:
                    permutation = torch.randperm(len(indices), device=self.device)
                    other_target = target[permutation]
                    weight = float(generator.beta(0.2, 0.2))
                    x = x * weight + x[permutation] * (1.0 - weight)
                elif generator.random() < 0.35:
                    centers = torch.randint(
                        32, (2, len(indices), 1, 1), device=self.device
                    )
                    mask = (
                        (self.axis.view(1, 32, 1) - centers[0]).abs() < 8
                    ) & (
                        (self.axis.view(1, 1, 32) - centers[1]).abs() < 8
                    )
                    x.masked_fill_(mask[:, None], 0.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16 if cuda else torch.bfloat16,
                    enabled=cuda,
                ):
                    logits = net(x)
                    loss = nn.functional.cross_entropy(
                        logits, target, label_smoothing=0.05
                    )
                    if weight != 1.0:
                        loss = weight * loss + (
                            1.0 - weight
                        ) * nn.functional.cross_entropy(
                            logits, other_target, label_smoothing=0.05
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                step += 1
                if step % 5 == 0:
                    ema_updates += 1
                    decay = min(0.98, (1.0 + ema_updates) / (10.0 + ema_updates))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_parameters, source_parameters, 1.0 - decay
                        )

                if cuda and step % 20 == 0:
                    torch.cuda.synchronize(self.device)

            with torch.no_grad():
                for destination, source in zip(ema.buffers(), net.buffers()):
                    destination.copy_(source)
            if stop:
                break

        if ema_updates == 0:
            ema.load_state_dict(net.state_dict())

        self.net = ema
        del optimizer, scaler, net, source_parameters, ema_parameters
        del decay_parameters, other_parameters, padded

        self.net.eval()
        batchnorms = [
            module for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        for module in batchnorms:
            module.reset_running_stats()
            module.momentum = None
            module.train()

        with torch.no_grad():
            calibration_order = torch.randperm(count, device=self.device)
            calibrated = 0
            for indices in calibration_order.split(self.batch):
                x = images[indices].permute(0, 3, 1, 2).float().div_(255.0)
                x = ((x - self.mean) / self.std).contiguous(
                    memory_format=torch.channels_last
                )
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16 if cuda else torch.bfloat16,
                    enabled=cuda,
                ):
                    self.net(x)
                calibrated += 1
                if calibrated >= 64 or time.monotonic() >= start + 4140.0:
                    break

        self.net.eval()
        del images, labels
        self._fuse_batchnorm()
        if cuda:
            self.net.half()
            torch.cuda.synchronize(self.device)
            self._prepare_graph()
        return self

    def _fuse_batchnorm(self):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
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

    def _forward_images(self, images):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - self.mean) / self.std
        if self.device.type == "cuda":
            x = x.half()
        x = torch.cat((x, x.flip(-1)), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        logits = self.net(x).float()
        n = images.shape[0]
        return (logits[:n] + logits[n:]).argmax(dim=1)

    @torch.no_grad()
    def _prepare_graph(self):
        self.static_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._forward_images(self.static_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.static_output = self._forward_images(self.static_input)
        torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")

        predictions = np.empty(len(images), dtype=self.classes.dtype)
        for index in range(len(images)):
            image = np.ascontiguousarray(images[index:index + 1])
            key = image.tobytes()
            cached = self.cache.get(key)
            if cached is not None:
                predictions[index] = cached
                self.cache.move_to_end(key)
                continue

            if self.graph is not None:
                self.static_input.copy_(torch.from_numpy(image))
                self.graph.replay()
                encoded = int(self.static_output.item())
            else:
                tensor = torch.as_tensor(image, device=self.device)
                encoded = int(self._forward_images(tensor).item())

            label = self.classes[encoded]
            predictions[index] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_limit:
                self.cache.popitem(last=False)

        return predictions
