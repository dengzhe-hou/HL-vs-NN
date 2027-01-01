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
            os.getenv("HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch = 256
        self.cache = OrderedDict()
        self.cache_limit = 20000
        self.graph = None

    def _prepare(self, images):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        return ((x - self.mean) / self.std).contiguous(
            memory_format=torch.channels_last
        )

    def _augment(self, images, strength=1.0, geometry=False, erase=False):
        n = len(images)
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        columns = offsets[1] + torch.where(
            flip,
            31 - self.axis.view(1, 1, 32),
            self.axis.view(1, 1, 32),
        )
        indices = torch.arange(n, device=self.device).view(n, 1, 1)
        x = x.permute(0, 2, 3, 1)[indices, rows, columns]
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

        if geometry:
            angles = (
                torch.rand(n, device=self.device) * 2.0 - 1.0
            ) * (12.0 * math.pi / 180.0)
            angles *= (torch.rand(n, device=self.device) < 0.5)
            cosine, sine = angles.cos(), angles.sin()
            theta = torch.zeros(n, 2, 3, device=self.device)
            theta[:, 0, 0] = cosine
            theta[:, 0, 1] = -sine
            theta[:, 1, 0] = sine
            theta[:, 1, 1] = cosine
            grid = F.affine_grid(theta, x.shape, align_corners=False)
            x = F.grid_sample(
                x, grid, mode="bilinear", padding_mode="reflection",
                align_corners=False
            )

        if strength > 0:
            shape = (n, 1, 1, 1)
            amplitude = 0.35 * strength
            brightness = 1.0 + amplitude * (
                2.0 * torch.rand(shape, device=self.device) - 1.0
            )
            brightness = torch.where(
                torch.rand(shape, device=self.device) < 0.35,
                brightness, 1.0
            )
            x = x * brightness

            contrast = 1.0 + amplitude * (
                2.0 * torch.rand(shape, device=self.device) - 1.0
            )
            contrast = torch.where(
                torch.rand(shape, device=self.device) < 0.35,
                contrast, 1.0
            )
            center = x.mean((1, 2, 3), keepdim=True)
            x = (x - center) * contrast + center

            gray = (
                x[:, 0:1] * 0.299
                + x[:, 1:2] * 0.587
                + x[:, 2:3] * 0.114
            )
            saturation = 1.0 + amplitude * (
                2.0 * torch.rand(shape, device=self.device) - 1.0
            )
            saturation = torch.where(
                torch.rand(shape, device=self.device) < 0.35,
                saturation, 1.0
            )
            saturation = torch.where(
                torch.rand(shape, device=self.device) < 0.02 * strength,
                0.0, saturation
            )
            x = ((x - gray) * saturation + gray).clamp_(0.0, 1.0)

        x = (x - self.mean) / self.std
        if erase:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            half_size = torch.randint(3, 9, (n, 1, 1), device=self.device)
            selected = torch.rand(n, 1, 1, device=self.device) < 0.35
            mask = (
                (self.axis.view(1, 32, 1) - centers[0]).abs() < half_size
            ) & (
                (self.axis.view(1, 1, 32) - centers[1]).abs() < half_size
            ) & selected
            x = x.masked_fill(mask[:, None], 0.0)
        return x.contiguous(memory_format=torch.channels_last)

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

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        deadline = started + 4000.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.cache.clear()
        self.graph = None

        array = np.asarray(X_train)
        if array.ndim != 4 or tuple(array.shape[1:]) != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if array.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        if not len(encoded) or len(array) != len(encoded):
            raise ValueError("Expected nonempty, equally sized images and labels.")

        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        use_cuda = self.device.type == "cuda"
        if use_cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(total * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)
        images = torch.as_tensor(
            np.ascontiguousarray(array), device=self.device
        )
        targets = torch.as_tensor(
            encoded.astype(np.int64, copy=False), device=self.device
        )

        def make_net():
            model = resnet18(weights=None, num_classes=len(self.classes))
            model.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            model.maxpool = nn.Identity()
            nn.init.kaiming_normal_(
                model.conv1.weight, mode="fan_out", nonlinearity="relu"
            )
            return model.to(self.device, memory_format=torch.channels_last)

        net = make_net().train()
        ema = make_net().eval()
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)

        decay, no_decay = [], []
        for parameter in net.parameters():
            (decay if parameter.ndim > 1 else no_decay).append(parameter)

        batch = min(self.batch, len(encoded))
        base_lr = 0.1 * batch / 128.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=base_lr, momentum=0.9, nesterov=True,
            foreach=use_cuda
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
        parameters = list(net.parameters())
        averaged_parameters = list(ema.parameters())
        buffers = list(net.buffers())
        averaged_buffers = list(ema.buffers())

        steps_per_epoch = (len(encoded) + batch - 1) // batch
        planned_epochs = 260
        durations = []
        step = 0
        stop = False
        train_started = time.monotonic()
        progress_floor = 0.0

        for epoch in range(260):
            epoch_started = time.monotonic()
            order = torch.randperm(len(encoded), device=self.device)
            for batch_number, indices in enumerate(order.split(batch)):
                now = time.monotonic()
                if step % 8 == 0 and now >= deadline:
                    stop = True
                    break

                position = epoch + batch_number / steps_per_epoch
                progress = min(
                    1.0,
                    max(
                        progress_floor,
                        position / planned_epochs,
                        (now - train_started) / max(1.0, deadline - train_started)
                    ),
                )
                progress_floor = progress
                warmup = min(1.0, (position + 0.1) / 5.0)
                lr = base_lr * warmup * (
                    0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                # Gradually finish on less mixed examples.
                finish = min(1.0, max(0.0, (progress - 0.80) / 0.17))
                cutmix_probability = 0.55 * (1.0 - 0.75 * finish)
                mixup_probability = 0.25 * (1.0 - finish)
                choice = self.rng.random()
                do_cutmix = choice < cutmix_probability and len(indices) > 1
                do_mixup = (
                    cutmix_probability <= choice
                    < cutmix_probability + mixup_probability
                    and len(indices) > 1
                )

                x = self._augment(
                    images[indices],
                    strength=1.0 - 0.5 * finish,
                    geometry=(finish < 0.5 and self.rng.random() < 0.25),
                    erase=(not do_cutmix and not do_mixup and finish < 0.9),
                )
                y = targets[indices]
                other_y = y
                lam = 1.0
                if do_cutmix:
                    permutation = torch.randperm(len(indices), device=self.device)
                    other_y = y[permutation]
                    side = int(32 * math.sqrt(1.0 - self.rng.beta(1.0, 1.0)))
                    cx, cy = self.rng.integers(0, 32, size=2)
                    left = max(0, int(cx) - side // 2)
                    right = min(32, int(cx) + (side + 1) // 2)
                    top = max(0, int(cy) - side // 2)
                    bottom = min(32, int(cy) + (side + 1) // 2)
                    x[:, :, top:bottom, left:right] = x[
                        permutation, :, top:bottom, left:right
                    ]
                    lam = 1.0 - (right - left) * (bottom - top) / 1024.0
                elif do_mixup:
                    permutation = torch.randperm(len(indices), device=self.device)
                    other_y = y[permutation]
                    lam = float(self.rng.beta(0.2, 0.2))
                    x = x * lam + x[permutation] * (1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16, enabled=use_cuda
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, other_y, label_smoothing=0.05
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                step += 1
                if step % 4 == 0:
                    decay_rate = min(0.998, (1.0 + step) / (10.0 + step)) ** 4
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            averaged_parameters, parameters, 1.0 - decay_rate
                        )

            if use_cuda:
                torch.cuda.synchronize(self.device)
            with torch.no_grad():
                for destination, source in zip(averaged_buffers, buffers):
                    destination.copy_(source)

            if not stop:
                durations.append(time.monotonic() - epoch_started)
            if epoch == 4 and not stop:
                seconds_per_epoch = float(np.median(durations[1:]))
                remaining = max(0.0, deadline - time.monotonic())
                planned_epochs = min(
                    260,
                    epoch + 1 + max(1, int(remaining / (1.04 * seconds_per_epoch)))
                )
            if stop or epoch + 1 >= planned_epochs:
                break

        self.net = ema
        del optimizer, scaler, parameters, averaged_parameters
        del buffers, averaged_buffers, decay, no_decay, net
        if step:
            del x, logits, loss

        # Match batch-normalization statistics to the averaged weights.
        if time.monotonic() < started + 4070.0:
            layers = [
                module for module in self.net.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            momenta = [module.momentum for module in layers]
            for module in layers:
                module.reset_running_stats()
                module.momentum = None
            self.net.train()
            recalibration_order = torch.randperm(len(encoded), device=self.device)
            with torch.no_grad():
                for count, indices in enumerate(recalibration_order.split(batch)):
                    if count >= 64:
                        break
                    if count and time.monotonic() >= started + 4110.0:
                        break
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16, enabled=use_cuda
                    ):
                        self.net(self._augment(images[indices], strength=0.0))
                    if use_cuda and count % 8 == 7:
                        torch.cuda.synchronize(self.device)
            for module, momentum in zip(layers, momenta):
                module.momentum = momentum

        self.net.eval().requires_grad_(False)
        self._fuse(self.net)
        self.inference_dtype = torch.float16 if use_cuda else torch.float32
        self.net.to(dtype=self.inference_dtype)
        del images, targets
        if use_cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            self._capture_single_image()
        return self

    def _single_forward(self, image):
        prepared = self._prepare(image).to(self.inference_dtype)
        views = torch.cat((prepared, prepared.flip(-1)), dim=0)
        logits = self.net(views).float()
        return logits.mean(dim=0).argmax().reshape(1)

    @torch.no_grad()
    def _capture_single_image(self):
        self.single_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.host_input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.host_result = torch.empty(1, dtype=torch.int64, pin_memory=True)
        self.host_input_array = self.host_input.numpy()
        self.host_result_array = self.host_result.numpy()

        current = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(5):
                self._single_forward(self.single_input)
        current.wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.single_result = self._single_forward(self.single_input)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or tuple(images.shape[1:]) != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if images.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")
        if self.constant:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)

        output = np.empty(len(images), dtype=self.classes.dtype)
        # Every uncached image follows the same two-view computation,
        # regardless of call size, order, or previously seen images.
        for index, image in enumerate(images):
            key = image.tobytes()
            if key in self.cache:
                output[index] = self.cache[key]
                self.cache.move_to_end(key)
                continue

            if self.graph is not None:
                np.copyto(self.host_input_array[0], image)
                self.single_input.copy_(self.host_input, non_blocking=True)
                self.graph.replay()
                self.host_result.copy_(self.single_result, non_blocking=True)
                torch.cuda.current_stream(self.device).synchronize()
                prediction = int(self.host_result_array[0])
            else:
                tensor = torch.as_tensor(
                    np.ascontiguousarray(image[None]), device=self.device
                )
                prediction = int(self._single_forward(tensor).item())

            label = self.classes[prediction]
            output[index] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_limit:
                self.cache.popitem(last=False)
        return output
