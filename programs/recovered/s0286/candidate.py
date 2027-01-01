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

    def _augment(self, images, strength=1.0):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        n = len(images)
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
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

        if strength > 0:
            shape = (n, 1, 1, 1)
            amplitude = 0.35 * strength

            brightness = 1 + amplitude * (
                2 * torch.rand(shape, device=self.device) - 1
            )
            brightness = torch.where(
                torch.rand(shape, device=self.device) < 0.35,
                brightness,
                1.0,
            )
            x = x * brightness

            contrast = 1 + amplitude * (
                2 * torch.rand(shape, device=self.device) - 1
            )
            contrast = torch.where(
                torch.rand(shape, device=self.device) < 0.35,
                contrast,
                1.0,
            )
            center = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - center) * contrast + center

            gray = (
                0.299 * x[:, 0:1]
                + 0.587 * x[:, 1:2]
                + 0.114 * x[:, 2:3]
            )
            saturation = 1 + amplitude * (
                2 * torch.rand(shape, device=self.device) - 1
            )
            saturation = torch.where(
                torch.rand(shape, device=self.device) < 0.35,
                saturation,
                1.0,
            )
            saturation = torch.where(
                torch.rand(shape, device=self.device) < 0.02 * strength,
                0.0,
                saturation,
            )
            x = ((x - gray) * saturation + gray).clamp_(0, 1)

        return (x - self.mean) / self.std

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
        training_deadline = started + 3990.0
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
        if len(encoded) == 0 or len(array) != len(encoded):
            raise ValueError("Expected matching nonempty images and labels.")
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
            reserve = max(4 * 1024**3, int(math.ceil(total * 0.10)))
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

        decay_parameters = [p for p in net.parameters() if p.ndim > 1]
        other_parameters = [p for p in net.parameters() if p.ndim <= 1]
        batch = min(self.batch, len(encoded))
        base_lr = 0.1 * batch / 128.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay_parameters, "weight_decay": 5e-4},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )
        net_parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        net_buffers = list(net.buffers())
        ema_buffers = list(ema.buffers())

        steps_per_epoch = (len(encoded) + batch - 1) // batch
        planned_epochs = 280
        durations = []
        step = 0
        stop = False
        progress_floor = 0.0
        train_started = time.monotonic()

        for epoch in range(280):
            epoch_started = time.monotonic()
            order = torch.randperm(len(encoded), device=self.device)

            for batch_number, indices in enumerate(order.split(batch)):
                now = time.monotonic()
                if now >= training_deadline:
                    stop = True
                    break

                position = epoch + batch_number / steps_per_epoch
                epoch_progress = position / max(planned_epochs, 1)
                time_progress = (now - train_started) / max(
                    training_deadline - train_started, 1.0
                )
                progress = min(
                    1.0, max(progress_floor, epoch_progress, time_progress)
                )
                progress_floor = progress
                warmup = min(1.0, (position + 0.1) / 5.0)
                lr = base_lr * warmup * (
                    0.001 + 0.999 * 0.5 * (1 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                # Gradually finish on less distorted training examples.
                finish = min(1.0, max(0.0, (progress - 0.85) / 0.15))
                x = self._augment(images[indices], strength=1 - 0.65 * finish)
                y = targets[indices]
                y_other = y
                lam = 1.0
                mixing = self.rng.random()
                cutmix_probability = 0.55 * (1 - 0.7 * finish)
                mixup_probability = 0.25 * (1 - finish)

                if len(indices) > 1 and mixing < cutmix_probability:
                    permutation = torch.randperm(len(indices), device=self.device)
                    y_other = y[permutation]
                    side = int(32 * math.sqrt(1 - self.rng.beta(1.0, 1.0)))
                    cx, cy = self.rng.integers(0, 32, size=2)
                    x1 = max(0, int(cx) - side // 2)
                    x2 = min(32, int(cx) + (side + 1) // 2)
                    y1 = max(0, int(cy) - side // 2)
                    y2 = min(32, int(cy) + (side + 1) // 2)
                    x[:, :, y1:y2, x1:x2] = x[
                        permutation, :, y1:y2, x1:x2
                    ]
                    lam = 1 - ((x2 - x1) * (y2 - y1)) / 1024.0
                elif (
                    len(indices) > 1
                    and mixing < cutmix_probability + mixup_probability
                ):
                    permutation = torch.randperm(len(indices), device=self.device)
                    y_other = y[permutation]
                    lam = float(self.rng.beta(0.2, 0.2))
                    x = x * lam + x[permutation] * (1 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = net(x)
                    log_probabilities = F.log_softmax(logits.float(), dim=1)
                    primary = F.nll_loss(log_probabilities, y)
                    if lam != 1.0:
                        primary = (
                            lam * primary
                            + (1 - lam) * F.nll_loss(log_probabilities, y_other)
                        )
                    loss = 0.95 * primary - 0.05 * log_probabilities.mean()

                loss.backward()
                optimizer.step()
                step += 1

                if step % 4 == 0:
                    decay = min(0.998, (1 + step) / (10 + step)) ** 4
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_parameters, net_parameters, 1 - decay
                        )

                if use_cuda and step % 20 == 0:
                    torch.cuda.synchronize(self.device)

            if use_cuda:
                torch.cuda.synchronize(self.device)
            with torch.no_grad():
                for destination, source in zip(ema_buffers, net_buffers):
                    destination.copy_(source)
                if step < 4:
                    for destination, source in zip(ema_parameters, net_parameters):
                        destination.copy_(source)

            if not stop:
                durations.append(time.monotonic() - epoch_started)

            if epoch == 4 and not stop:
                typical_epoch = float(np.median(durations[1:]))
                remaining = max(0.0, training_deadline - time.monotonic())
                planned_epochs = min(
                    280, 5 + max(1, int(remaining / (typical_epoch * 1.035)))
                )

            if stop or epoch + 1 >= planned_epochs:
                break

        self.net = ema
        del optimizer, net_parameters, ema_parameters, net_buffers, ema_buffers
        del decay_parameters, other_parameters, net
        if step:
            del x, logits, loss, log_probabilities, primary

        # Recompute batch normalization statistics for the averaged weights.
        normalization_layers = [
            m for m in self.net.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        if time.monotonic() < started + 4060.0:
            old_momenta = [m.momentum for m in normalization_layers]
            for module in normalization_layers:
                module.reset_running_stats()
                module.momentum = None
            self.net.train()
            recalibration_order = torch.randperm(len(encoded), device=self.device)
            with torch.no_grad():
                for count, indices in enumerate(recalibration_order.split(batch)):
                    if count >= 80:
                        break
                    if count and time.monotonic() >= started + 4110.0:
                        break
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=use_cuda,
                    ):
                        self.net(self._augment(images[indices], strength=0.0))
                    if use_cuda and count % 8 == 7:
                        torch.cuda.synchronize(self.device)
            for module, momentum in zip(normalization_layers, old_momenta):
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
        logits = self.net(
            views.contiguous(memory_format=torch.channels_last)
        ).float()
        return logits.mean(dim=0).argmax().view(1)

    @torch.no_grad()
    def _capture_single_image(self):
        self.single_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.host_input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.host_input_array = self.host_input.numpy()
        self.host_result = torch.empty((1,), dtype=torch.int64, pin_memory=True)
        self.host_result_array = self.host_result.numpy()

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(5):
                self._single_forward(self.single_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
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
        n = len(images)
        if self.constant:
            return np.full(n, self.classes[0], dtype=self.classes.dtype)

        output = np.empty(n, dtype=self.classes.dtype)
        pending = {}
        for index, image in enumerate(images):
            key = image.tobytes()
            if key in self.cache:
                output[index] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                pending.setdefault(key, []).append(index)

        # Every uncached image uses the same two-view computation regardless
        # of the size or composition of the caller's batch.
        for key, positions in pending.items():
            image = images[positions[0]]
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
            output[positions] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_limit:
                self.cache.popitem(last=False)

        return output
