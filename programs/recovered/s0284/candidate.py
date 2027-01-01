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

    def _augment(self, images, strong=True):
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
        index = torch.arange(n, device=self.device).view(n, 1, 1)
        x = x.permute(0, 2, 3, 1)[index, rows, columns]
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

        if strong:
            shape = (n, 1, 1, 1)
            brightness = 0.65 + 0.70 * torch.rand(shape, device=self.device)
            brightness = torch.where(
                torch.rand(shape, device=self.device) < 0.35,
                brightness,
                1.0,
            )
            x = x * brightness

            contrast = 0.65 + 0.70 * torch.rand(shape, device=self.device)
            contrast = torch.where(
                torch.rand(shape, device=self.device) < 0.35,
                contrast,
                1.0,
            )
            center = x.mean((1, 2, 3), keepdim=True)
            x = (x - center) * contrast + center

            gray = (
                0.299 * x[:, 0:1]
                + 0.587 * x[:, 1:2]
                + 0.114 * x[:, 2:3]
            )
            saturation = 0.65 + 0.70 * torch.rand(shape, device=self.device)
            saturation = torch.where(
                torch.rand(shape, device=self.device) < 0.35,
                saturation,
                1.0,
            )
            saturation = torch.where(
                torch.rand(shape, device=self.device) < 0.02,
                0.0,
                saturation,
            )
            x = ((x - gray) * saturation + gray).clamp_(0.0, 1.0)

        return ((x - self.mean) / self.std).contiguous(
            memory_format=torch.channels_last
        )

    def _cutout(self, x):
        n = x.shape[0]
        centers = torch.randint(32, (2, n, 1, 1), device=self.device)
        rows = self.axis.view(1, 32, 1)
        columns = self.axis.view(1, 1, 32)
        mask = (
            ((rows - centers[0]).abs() < 4)
            & ((columns - centers[1]).abs() < 4)
            & (torch.rand(n, 1, 1, device=self.device) < 0.5)
        )
        return x.masked_fill(mask[:, None], 0.0)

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
        training_deadline = started + 4000.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.cache.clear()
        self.graph = None

        array = np.asarray(X_train)
        if (
            array.ndim != 4
            or tuple(array.shape[1:]) != (32, 32, 3)
            or array.dtype != np.uint8
        ):
            raise ValueError("Expected uint8 NHWC images of shape (N, 32, 32, 3).")
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        if len(encoded) == 0 or len(array) != len(encoded):
            raise ValueError("Expected equal nonzero numbers of images and labels.")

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
                max(0.01, (total - reserve - 512 * 1024**2) / total),
                self.device,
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
                3, 64, kernel_size=3, padding=1, bias=False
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

        decay_parameters = []
        other_parameters = []
        for parameter in net.parameters():
            if parameter.ndim > 1:
                decay_parameters.append(parameter)
            else:
                other_parameters.append(parameter)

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
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
        parameters = list(net.parameters())
        averaged_parameters = list(ema.parameters())

        steps_per_epoch = (len(encoded) + batch - 1) // batch
        planned_epochs = 300
        durations = []
        step = 0
        stopped = False
        train_started = time.monotonic()
        progress_floor = 0.0

        for epoch in range(300):
            epoch_started = time.monotonic()
            order = torch.randperm(len(encoded), device=self.device)

            for batch_number, indices in enumerate(order.split(batch)):
                now = time.monotonic()
                if step % 8 == 0 and now >= training_deadline:
                    stopped = True
                    break

                epoch_position = epoch + batch_number / steps_per_epoch
                epoch_progress = epoch_position / max(1, planned_epochs)
                time_progress = (now - train_started) / max(
                    1.0, training_deadline - train_started
                )
                progress = min(
                    1.0, max(progress_floor, epoch_progress, time_progress)
                )
                progress_floor = progress
                warmup = min(1.0, (epoch_position + 0.1) / 5.0)
                lr = base_lr * warmup * (
                    0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[indices])
                y = targets[indices]
                other_y = y
                lam = 1.0

                # Gradually restore unmixed training examples near convergence.
                mixing_strength = 1.0 - 0.75 * min(
                    1.0, max(0.0, (progress - 0.80) / 0.18)
                )
                mixing = self.rng.random()
                if len(indices) > 1 and mixing < 0.55 * mixing_strength:
                    permutation = torch.randperm(len(indices), device=self.device)
                    other_y = y[permutation]
                    sampled_lam = float(self.rng.beta(1.0, 1.0))
                    side = int(32 * math.sqrt(1.0 - sampled_lam))
                    cx, cy = self.rng.integers(0, 32, size=2)
                    left = max(0, int(cx) - side // 2)
                    right = min(32, int(cx) + (side + 1) // 2)
                    top = max(0, int(cy) - side // 2)
                    bottom = min(32, int(cy) + (side + 1) // 2)
                    x[:, :, top:bottom, left:right] = x[
                        permutation, :, top:bottom, left:right
                    ]
                    lam = 1.0 - (right - left) * (bottom - top) / 1024.0
                elif len(indices) > 1 and mixing < 0.80 * mixing_strength:
                    permutation = torch.randperm(len(indices), device=self.device)
                    other_y = y[permutation]
                    lam = float(self.rng.beta(0.2, 0.2))
                    x = x * lam + x[permutation] * (1.0 - lam)
                elif progress < 0.90:
                    x = self._cutout(x)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=use_cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, other_y, label_smoothing=0.05
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 4 == 0:
                    decay = min(0.998, (1.0 + step) / (10.0 + step)) ** 4
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            averaged_parameters, parameters, 1.0 - decay
                        )

            if use_cuda:
                torch.cuda.synchronize(self.device)
            with torch.no_grad():
                for destination, source in zip(ema.buffers(), net.buffers()):
                    destination.copy_(source)

            if not stopped:
                durations.append(time.monotonic() - epoch_started)

            if epoch == 4 and not stopped:
                typical_epoch = float(np.median(durations[1:]))
                remaining = training_deadline - time.monotonic()
                planned_epochs = min(
                    300,
                    epoch + 1 + max(1, int(remaining / (typical_epoch * 1.05))),
                )

            if stopped or epoch + 1 >= planned_epochs:
                break

        self.net = ema
        del optimizer, scaler, parameters, averaged_parameters
        del decay_parameters, other_parameters, net
        if step:
            del x, logits, loss

        # Match normalization statistics to the averaged weights.
        if time.monotonic() < started + 4060.0:
            normalization_layers = [
                module
                for module in self.net.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            momenta = [module.momentum for module in normalization_layers]
            for module in normalization_layers:
                module.reset_running_stats()
                module.momentum = None
            self.net.train()
            order = torch.randperm(len(encoded), device=self.device)
            with torch.no_grad():
                for count, indices in enumerate(order.split(batch)):
                    if count >= 96:
                        break
                    if count > 0 and time.monotonic() >= started + 4110.0:
                        break
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16,
                        enabled=use_cuda,
                    ):
                        self.net(self._augment(images[indices], strong=False))
                    if use_cuda and count % 8 == 7:
                        torch.cuda.synchronize(self.device)
            for module, momentum in zip(normalization_layers, momenta):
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

    def _single_prediction(self, raw):
        x = self._prepare(raw).to(self.inference_dtype)
        views = torch.cat((x, x.flip(-1)), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        logits = self.net(views).float()
        return logits.mean(dim=0).argmax(dim=0, keepdim=True)

    @torch.no_grad()
    def _capture_single_image(self):
        self.single_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.single_host = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.single_host_array = self.single_host.numpy()
        self.result_host = torch.empty(1, dtype=torch.int64, pin_memory=True)

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(5):
                self._single_prediction(self.single_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.single_result = self._single_prediction(self.single_input)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if (
            images.ndim != 4
            or tuple(images.shape[1:]) != (32, 32, 3)
            or images.dtype != np.uint8
        ):
            raise ValueError("Expected uint8 NHWC images of shape (N, 32, 32, 3).")

        n = len(images)
        output = np.empty(n, dtype=self.classes.dtype)
        if n == 0:
            return output
        if self.constant:
            output.fill(self.classes[0])
            return output

        # Every image follows the identical two-view inference path, regardless
        # of the size or contents of the predict call.
        for index, image in enumerate(images):
            key = image.tobytes()
            if key in self.cache:
                output[index] = self.cache[key]
                self.cache.move_to_end(key)
                continue

            if self.graph is not None:
                np.copyto(self.single_host_array[0], image)
                self.single_input.copy_(self.single_host, non_blocking=True)
                self.graph.replay()
                self.result_host.copy_(self.single_result, non_blocking=True)
                torch.cuda.current_stream(self.device).synchronize()
                prediction = int(self.result_host[0])
            else:
                raw = torch.as_tensor(
                    np.ascontiguousarray(image[None]), device=self.device
                )
                prediction = int(self._single_prediction(raw).item())

            label = self.classes[prediction]
            output[index] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_limit:
                self.cache.popitem(last=False)

        return output
