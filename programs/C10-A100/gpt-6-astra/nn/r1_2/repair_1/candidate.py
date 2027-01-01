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
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.batch = 256
        self.net = None
        self.cache = OrderedDict()
        self.cache_limit = 16384
        self.graph = None

    def _augment(self, images, strength):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        n = x.shape[0]
        padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = torch.arange(32, device=self.device)
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        index = torch.arange(n, device=self.device).view(n, 1, 1)
        x = padded.permute(0, 2, 3, 1)[index, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

        if strength > 0:
            brightness = 1.0 + (
                torch.rand(n, 1, 1, 1, device=self.device) - 0.5
            ) * (0.4 * strength)
            contrast = 1.0 + (
                torch.rand(n, 1, 1, 1, device=self.device) - 0.5
            ) * (0.4 * strength)
            saturation = 1.0 + (
                torch.rand(n, 1, 1, 1, device=self.device) - 0.5
            ) * (0.4 * strength)
            gray = (
                x[:, 0:1] * 0.299
                + x[:, 1:2] * 0.587
                + x[:, 2:3] * 0.114
            )
            x = gray + (x - gray) * saturation
            center = x.mean(dim=(1, 2, 3), keepdim=True)
            x = ((x - center) * contrast + center) * brightness
            x.clamp_(0.0, 1.0)

        return (x - self.mean) / self.std

    def _inference_logits(self, images):
        x = images.permute(0, 3, 1, 2).to(dtype=self.inference_dtype)
        x = x.mul(1.0 / 255.0)
        x = (x - self.inference_mean) / self.inference_std
        n = x.shape[0]
        x = torch.cat((x, x.flip(-1)), dim=0)
        x = x.contiguous(memory_format=torch.channels_last)
        logits = self.net(x).float()
        return (logits[:n] + logits[n:]) * 0.5

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        deadline = started + 4100.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.cache.clear()
        self.graph = None

        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            properties = torch.cuda.get_device_properties(self.device)
            reserve = max(4 * 1024 ** 3, int(properties.total_memory * 0.10))
            fraction = min(
                0.88, (properties.total_memory - reserve) / properties.total_memory
            )
            torch.cuda.set_per_process_memory_fraction(fraction, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        count = len(encoded)
        if count == 0:
            raise ValueError("Training data must contain at least one image.")

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )
        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)

        net = resnet18(
            weights=None,
            num_classes=len(self.classes),
            zero_init_residual=True,
        )
        net.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        nn.init.kaiming_normal_(
            net.conv1.weight, mode="fan_out", nonlinearity="relu"
        )
        net.maxpool = nn.Identity()
        net = net.to(self.device, memory_format=torch.channels_last)
        net.train()
        self.net = net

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
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
        amp_dtype = torch.float16
        batch = min(self.batch, count)
        steps_per_epoch = math.ceil(count / batch)
        planned_epochs = 240
        epoch_times = []
        ema_parameters = None
        ema_updates = 0
        train_parameters = list(net.parameters())
        completed_epochs = 0
        stopped = False

        for epoch in range(320):
            if epoch >= planned_epochs or time.monotonic() >= deadline:
                break

            epoch_start = time.monotonic()
            order = torch.randperm(count, device=self.device)
            progress = epoch / max(1, planned_epochs)
            mixing_probability = 0.8 if progress < 0.85 else 0.25
            color_strength = 1.0 if progress < 0.85 else 0.5

            for step, indices in enumerate(order.split(batch)):
                if step % 8 == 0 and time.monotonic() >= deadline:
                    stopped = True
                    break

                position = epoch + step / steps_per_epoch
                if position < 5:
                    learning_rate = 0.02 + 0.18 * position / 5.0
                else:
                    phase = min(
                        1.0, (position - 5.0) / max(1.0, planned_epochs - 5.0)
                    )
                    learning_rate = 0.0002 + 0.1998 * (
                        1.0 + math.cos(math.pi * phase)
                    ) * 0.5
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                x = self._augment(images[indices], color_strength)
                y = targets[indices]
                paired_y = None
                mixing_weight = 1.0

                if rng.random() < mixing_probability:
                    permutation = torch.randperm(x.shape[0], device=self.device)
                    paired_y = y[permutation]
                    if rng.random() < 0.5:
                        mixing_weight = float(rng.beta(0.2, 0.2))
                        x = x * mixing_weight + x[permutation] * (
                            1.0 - mixing_weight
                        )
                    else:
                        sampled_weight = float(rng.beta(1.0, 1.0))
                        side = int(32 * math.sqrt(1.0 - sampled_weight))
                        cx, cy = rng.integers(0, 32, size=2)
                        left = max(0, int(cx) - side // 2)
                        right = min(32, int(cx) + (side + 1) // 2)
                        top = max(0, int(cy) - side // 2)
                        bottom = min(32, int(cy) + (side + 1) // 2)
                        x[:, :, top:bottom, left:right] = x[
                            permutation, :, top:bottom, left:right
                        ]
                        mixing_weight = 1.0 - (
                            (right - left) * (bottom - top) / 1024.0
                        )
                elif rng.random() < 0.5:
                    centers = torch.randint(
                        0, 32, (2, x.shape[0], 1, 1), device=self.device
                    )
                    rows = torch.arange(32, device=self.device).view(1, 32, 1)
                    cols = torch.arange(32, device=self.device).view(1, 1, 32)
                    mask = (
                        (rows - centers[0]).abs() < 8
                    ) & ((cols - centers[1]).abs() < 8)
                    x = x.masked_fill(mask.unsqueeze(1), 0.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=use_cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                    if paired_y is not None:
                        loss = mixing_weight * loss + (
                            1.0 - mixing_weight
                        ) * F.cross_entropy(
                            logits, paired_y, label_smoothing=0.05
                        )

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                if progress >= 0.65:
                    with torch.no_grad():
                        if ema_parameters is None:
                            ema_parameters = [
                                parameter.detach().clone()
                                for parameter in train_parameters
                            ]
                        else:
                            ema_updates += 1
                            ema_decay = min(
                                0.995, (1.0 + ema_updates) / (10.0 + ema_updates)
                            )
                            torch._foreach_lerp_(
                                ema_parameters,
                                train_parameters,
                                1.0 - ema_decay,
                            )

            if use_cuda:
                torch.cuda.synchronize(self.device)
            epoch_times.append(time.monotonic() - epoch_start)
            if stopped:
                break
            completed_epochs += 1

            if epoch == 3:
                typical_epoch = float(np.median(epoch_times[1:]))
                remaining = max(0.0, deadline - time.monotonic() - 60.0)
                planned_epochs = max(
                    5,
                    min(320, completed_epochs + int(remaining / typical_epoch)),
                )
            elif epoch >= 4 and epoch % 10 == 4:
                typical_epoch = float(np.median(epoch_times[-5:]))
                remaining = max(0.0, deadline - time.monotonic() - 45.0)
                affordable = completed_epochs + int(remaining / typical_epoch)
                planned_epochs = max(
                    completed_epochs + 1,
                    min(planned_epochs, affordable),
                )

        if ema_parameters is not None:
            with torch.no_grad():
                for parameter, averaged in zip(train_parameters, ema_parameters):
                    parameter.copy_(averaged)

        net.eval()
        if ema_parameters is not None and time.monotonic() < started + 4150.0:
            batchnorms = [
                module for module in net.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            old_momenta = [module.momentum for module in batchnorms]
            for module in batchnorms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            with torch.no_grad():
                calibration_order = torch.randperm(count, device=self.device)
                for indices in calibration_order[:min(count, 12000)].split(batch):
                    if time.monotonic() >= started + 4150.0:
                        break
                    x = images[indices].permute(0, 3, 1, 2).float() / 255.0
                    x = ((x - self.mean) / self.std).contiguous(
                        memory_format=torch.channels_last
                    )
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=amp_dtype,
                        enabled=use_cuda,
                    ):
                        net(x)
            for module, momentum in zip(batchnorms, old_momenta):
                module.momentum = momentum
            net.eval()

        del optimizer, scaler, images, targets, ema_parameters
        self._prepare_inference()
        return self

    def _prepare_inference(self):
        net = self.net.eval()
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
                    block.downsample = nn.Sequential(
                        fuse(block.downsample[0], block.downsample[1])
                    )

        self.inference_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        net.to(dtype=self.inference_dtype, memory_format=torch.channels_last)
        self.inference_mean = self.mean.to(dtype=self.inference_dtype)
        self.inference_std = self.std.to(dtype=self.inference_dtype)

        if self.device.type == "cuda":
            self.graph_input = torch.zeros(
                (1, 32, 32, 3), dtype=torch.uint8, device=self.device
            )
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream), torch.inference_mode():
                for _ in range(4):
                    self._inference_logits(self.graph_input)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
            self.graph = torch.cuda.CUDAGraph()
            with torch.inference_mode():
                with torch.cuda.graph(self.graph):
                    self.graph_prediction = self._inference_logits(
                        self.graph_input
                    ).argmax(dim=1)
            self.graph.replay()
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        result = np.empty(len(images), dtype=self.classes.dtype)

        for index in range(len(images)):
            image = np.ascontiguousarray(images[index])
            key = image.tobytes()
            if key in self.cache:
                result[index] = self.cache[key]
                self.cache.move_to_end(key)
                continue

            source = torch.from_numpy(image).unsqueeze(0)
            if self.graph is not None:
                self.graph_input.copy_(source)
                self.graph.replay()
                prediction = int(self.graph_prediction.item())
            else:
                prediction = int(
                    self._inference_logits(
                        source.to(self.device)
                    ).argmax(dim=1).item()
                )

            label = self.classes[prediction]
            result[index] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_limit:
                self.cache.popitem(last=False)

        return result
