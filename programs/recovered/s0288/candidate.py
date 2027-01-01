import os
import time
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

    def _augment(self, images, strong=True):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        n = x.shape[0]
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = self.axis
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        index = torch.arange(n, device=self.device).view(n, 1, 1)
        x = x.permute(0, 2, 3, 1)[index, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

        if strong:
            shape = (n, 1, 1, 1)
            brightness = 0.65 + 0.70 * torch.rand(shape, device=self.device)
            brightness = torch.where(
                torch.rand(shape, device=self.device) < 0.35,
                brightness,
                torch.ones_like(brightness),
            )
            x = x * brightness

            contrast = 0.65 + 0.70 * torch.rand(shape, device=self.device)
            contrast = torch.where(
                torch.rand(shape, device=self.device) < 0.35,
                contrast,
                torch.ones_like(contrast),
            )
            center = x.mean(dim=(1, 2, 3), keepdim=True)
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
                torch.ones_like(saturation),
            )
            saturation = torch.where(
                torch.rand(shape, device=self.device) < 0.025,
                torch.zeros_like(saturation),
                saturation,
            )
            x = (x - gray) * saturation + gray
            x.clamp_(0.0, 1.0)

        return (x - self.mean) / self.std

    def _prepare(self, images):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        return ((x - self.mean) / self.std).contiguous(
            memory_format=torch.channels_last
        )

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
        training_deadline = started + 4020.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.cache.clear()
        self.graph = None

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        if len(encoded) == 0:
            raise ValueError("The training set must contain at least one image.")
        if len(X_train) != len(encoded):
            raise ValueError("Images and labels must have the same length.")

        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        use_cuda = self.device.type == "cuda"
        if use_cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            total_memory = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(total_memory * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                (total_memory - reserve) / total_memory, self.device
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
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(
            encoded.astype(np.int64, copy=False), device=self.device
        )
        if images.ndim != 4 or tuple(images.shape[1:]) != (32, 32, 3):
            raise ValueError("Expected uint8 NHWC images with shape (N, 32, 32, 3).")

        def make_net():
            net = resnet18(weights=None, num_classes=len(self.classes))
            net.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            net.maxpool = nn.Identity()
            nn.init.kaiming_normal_(
                net.conv1.weight, mode="fan_out", nonlinearity="relu"
            )
            return net.to(self.device, memory_format=torch.channels_last)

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
        net_parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        net_buffers = list(net.buffers())
        ema_buffers = list(ema.buffers())

        steps_per_epoch = (len(encoded) + batch - 1) // batch
        planned_epochs = 240
        epoch_durations = []
        step = 0
        finished_epochs = 0
        stop = False
        train_started = time.monotonic()

        for epoch in range(240):
            epoch_started = time.monotonic()
            order = torch.randperm(len(encoded), device=self.device)

            for batch_number, indices in enumerate(order.split(batch)):
                if step % 10 == 0 and time.monotonic() >= training_deadline:
                    stop = True
                    break

                epoch_position = epoch + batch_number / steps_per_epoch
                epoch_progress = epoch_position / max(planned_epochs, 1)
                time_progress = (
                    time.monotonic() - train_started
                ) / max(training_deadline - train_started, 1.0)
                progress = min(1.0, max(epoch_progress, time_progress))
                warmup = min(1.0, (epoch_position + 0.1) / 5.0)
                lr = base_lr * warmup * (
                    0.001 + 0.999 * 0.5 * (1.0 + np.cos(np.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = float(lr)

                x = self._augment(images[indices])
                y = targets[indices]
                y_other = y
                lam = 1.0
                mixing = self.rng.random()

                if mixing < 0.55 and len(indices) > 1:
                    permutation = torch.randperm(len(indices), device=self.device)
                    y_other = y[permutation]
                    sampled_lam = self.rng.beta(1.0, 1.0)
                    side = int(32 * np.sqrt(1.0 - sampled_lam))
                    cx = int(self.rng.integers(32))
                    cy = int(self.rng.integers(32))
                    x1, x2 = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
                    y1, y2 = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
                    x[:, :, y1:y2, x1:x2] = x[
                        permutation, :, y1:y2, x1:x2
                    ]
                    lam = 1.0 - ((x2 - x1) * (y2 - y1)) / 1024.0
                elif mixing < 0.80 and len(indices) > 1:
                    permutation = torch.randperm(len(indices), device=self.device)
                    y_other = y[permutation]
                    lam = float(self.rng.beta(0.2, 0.2))
                    x = x * lam + x[permutation] * (1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=use_cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, y_other, label_smoothing=0.05
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                step += 1
                if step % 4 == 0:
                    decay = min(0.998, (1.0 + step) / (10.0 + step)) ** 4
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_parameters, net_parameters, 1.0 - decay
                        )

            if use_cuda:
                torch.cuda.synchronize(self.device)
            with torch.no_grad():
                for destination, source in zip(ema_buffers, net_buffers):
                    destination.copy_(source)

            elapsed_epoch = time.monotonic() - epoch_started
            if not stop:
                epoch_durations.append(elapsed_epoch)
                finished_epochs += 1

            if finished_epochs == 5:
                typical_epoch = float(np.median(epoch_durations[1:]))
                remaining = training_deadline - time.monotonic()
                planned_epochs = min(
                    240,
                    finished_epochs + max(1, int(remaining / (typical_epoch * 1.04))),
                )

            if stop or finished_epochs >= planned_epochs:
                break

        self.net = ema
        del optimizer, scaler, net_parameters, ema_parameters
        del net_buffers, ema_buffers, net
        if step:
            del x, logits, loss

        # Re-estimate normalization statistics for the averaged weights.
        if time.monotonic() < started + 4090.0:
            normalization_layers = [
                module
                for module in self.net.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            old_momenta = [module.momentum for module in normalization_layers]
            for module in normalization_layers:
                module.reset_running_stats()
                module.momentum = None
            self.net.train()
            recalibration_order = torch.randperm(len(encoded), device=self.device)
            with torch.no_grad():
                for count, indices in enumerate(recalibration_order.split(batch)):
                    if count >= 64:
                        break
                    if count > 0 and time.monotonic() >= started + 4120.0:
                        break
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16,
                        enabled=use_cuda,
                    ):
                        self.net(self._augment(images[indices], strong=False))
            for module, momentum in zip(normalization_layers, old_momenta):
                module.momentum = momentum

        self.net.eval()
        self.net.requires_grad_(False)
        self._fuse(self.net)
        if use_cuda:
            self.net.half()
        self.inference_dtype = torch.float16 if use_cuda else torch.float32
        del images, targets

        if use_cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            self._capture_single_image()
        return self

    @torch.no_grad()
    def _capture_single_image(self):
        self.single_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                prepared = self._prepare(self.single_input).to(self.inference_dtype)
                self.net(prepared).argmax(dim=1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            prepared = self._prepare(self.single_input).to(self.inference_dtype)
            self.single_result = self.net(prepared).argmax(dim=1)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or tuple(images.shape[1:]) != (32, 32, 3):
            raise ValueError("Expected uint8 NHWC images with shape (N, 32, 32, 3).")
        if images.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")
        n = len(images)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(n, self.classes[0], dtype=self.classes.dtype)

        output = np.empty(n, dtype=self.classes.dtype)
        pending = {}
        for index in range(n):
            key = images[index].tobytes()
            if key in self.cache:
                output[index] = self.cache[key]
                self.cache.move_to_end(key)
            elif key in pending:
                pending[key].append(index)
            else:
                pending[key] = [index]

        keys = list(pending)
        for start in range(0, len(keys), self.batch):
            group = keys[start:start + self.batch]
            positions = [pending[key][0] for key in group]
            host_batch = np.ascontiguousarray(images[positions])

            if len(group) == 1 and self.graph is not None:
                self.single_input.copy_(torch.from_numpy(host_batch))
                self.graph.replay()
                predictions = self.single_result.cpu().numpy()
            else:
                tensor = torch.as_tensor(host_batch, device=self.device)
                prepared = self._prepare(tensor).to(self.inference_dtype)
                predictions = self.net(prepared).argmax(dim=1).cpu().numpy()

            labels = self.classes[predictions]
            for key, label in zip(group, labels):
                output[pending[key]] = label
                self.cache[key] = label
                if len(self.cache) > self.cache_limit:
                    self.cache.popitem(last=False)

        return output
