import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.batch = 256
        self._cache = OrderedDict()
        self._cache_limit = 2048
        self._graph = None

    def _make_network(self, count):
        net = resnet18(weights=None, num_classes=count)
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        return net.to(device=self.device, memory_format=torch.channels_last)

    def _augment(self, images, erase=True):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        n = x.shape[0]
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = self._axis
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        indices = torch.arange(n, device=self.device).view(n, 1, 1)
        x = x.permute(0, 2, 3, 1)[indices, rows, cols]
        x = x.permute(0, 3, 1, 2)

        brightness = torch.empty(n, 1, 1, 1, device=self.device).uniform_(0.85, 1.15)
        contrast = torch.empty(n, 1, 1, 1, device=self.device).uniform_(0.85, 1.15)
        saturation = torch.empty(n, 1, 1, 1, device=self.device).uniform_(0.85, 1.15)
        x = x * brightness
        spatial_mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - spatial_mean) * contrast + spatial_mean
        gray = (
            x[:, 0:1] * 0.299
            + x[:, 1:2] * 0.587
            + x[:, 2:3] * 0.114
        )
        x = ((x - gray) * saturation + gray).clamp_(0.0, 1.0)
        x = (x - self._mean) / self._std

        if erase:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            enabled = torch.rand(n, 1, 1, device=self.device) < 0.25
            mask = (
                (axis.view(1, 32, 1) - centers[0]).abs() < 8
            ) & (
                (axis.view(1, 1, 32) - centers[1]).abs() < 8
            )
            x = x.masked_fill((mask & enabled).unsqueeze(1), 0.0)

        return x.contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        train_deadline = start + 4070.0
        self._cache.clear()
        self._graph = None

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._cuda = self.device.type == "cuda"

        if self._cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        x_array = np.asarray(X_train)
        if x_array.ndim != 4 or x_array.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if x_array.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded)
        if n == 0 or len(x_array) != n:
            raise ValueError("Training images and labels must be nonempty and aligned.")

        self._mean = torch.tensor(
            (0.4914, 0.4822, 0.4465), device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            (0.2470, 0.2435, 0.2616), device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(x_array), device=self.device
        )
        targets = torch.as_tensor(encoded, dtype=torch.long, device=self.device)

        net = self._make_network(len(self.classes))
        ema = self._make_network(len(self.classes))
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        decay_params = []
        other_params = []
        for parameter in net.parameters():
            if parameter.ndim > 1:
                decay_params.append(parameter)
            else:
                other_params.append(parameter)

        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 5e-4},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )

        train_params = list(net.parameters())
        ema_params = list(ema.parameters())
        amp_dtype = torch.bfloat16
        batch = self.batch if self._cuda else 128
        steps_per_epoch = (n + batch - 1) // batch
        planned_epochs = 300
        epoch_durations = []
        updates = 0
        step = 0
        stopped = False
        net.train()

        for epoch in range(planned_epochs):
            epoch_start = time.monotonic()
            if epoch_start >= train_deadline:
                break

            if epoch == 3:
                seconds_per_epoch = sum(epoch_durations[-2:]) / 2.0
                remaining_epochs = int(
                    0.94 * (train_deadline - epoch_start)
                    / max(seconds_per_epoch, 0.01)
                )
                planned_epochs = min(300, epoch + max(1, remaining_epochs))

            if epoch >= planned_epochs:
                break

            order = torch.randperm(n, device=self.device)
            for batch_index, indices in enumerate(order.split(batch)):
                now = time.monotonic()
                if now >= train_deadline:
                    stopped = True
                    break

                epoch_fraction = epoch + batch_index / steps_per_epoch
                progress = max(
                    epoch_fraction / max(planned_epochs, 1),
                    (now - start) / (train_deadline - start),
                )
                progress = min(progress, 1.0)
                warmup = min(1.0, (epoch_fraction + 0.1) / 5.0)
                lr = 0.2 * warmup * (
                    0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                inputs = self._augment(images[indices])
                labels = targets[indices]
                secondary_labels = labels
                weight = 1.0

                mix_choice = rng.random() if progress < 0.92 else 1.0
                if mix_choice < 0.60 and len(indices) > 1:
                    permutation = torch.randperm(len(indices), device=self.device)
                    secondary_labels = labels[permutation]

                    if mix_choice < 0.45:
                        sampled_weight = float(rng.beta(1.0, 1.0))
                        side = int(32 * math.sqrt(1.0 - sampled_weight))
                        center_x = int(rng.integers(32))
                        center_y = int(rng.integers(32))
                        x0 = max(0, center_x - side // 2)
                        x1 = min(32, center_x + (side + 1) // 2)
                        y0 = max(0, center_y - side // 2)
                        y1 = min(32, center_y + (side + 1) // 2)
                        inputs[:, :, y0:y1, x0:x1] = inputs[
                            permutation, :, y0:y1, x0:x1
                        ]
                        weight = 1.0 - ((x1 - x0) * (y1 - y0)) / 1024.0
                    else:
                        weight = float(rng.beta(0.2, 0.2))
                        inputs = inputs.mul(weight).add_(
                            inputs[permutation], alpha=1.0 - weight
                        )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=self._cuda,
                ):
                    logits = net(inputs)
                    loss = F.cross_entropy(
                        logits, labels, label_smoothing=0.05
                    )
                    if weight != 1.0:
                        loss = weight * loss + (1.0 - weight) * F.cross_entropy(
                            logits, secondary_labels, label_smoothing=0.05
                        )

                loss.backward()
                optimizer.step()
                step += 1

                if step % 4 == 0:
                    updates += 1
                    decay = min(0.995, (1.0 + updates) / (10.0 + updates))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_params, train_params, 1.0 - decay
                        )

            if self._cuda:
                torch.cuda.synchronize()

            with torch.no_grad():
                for ema_buffer, buffer in zip(ema.buffers(), net.buffers()):
                    ema_buffer.copy_(buffer)

            epoch_durations.append(time.monotonic() - epoch_start)
            if stopped:
                break

        if updates == 0:
            ema.load_state_dict(net.state_dict())

        del optimizer, train_params, ema_params, decay_params, other_params, net
        self.net = ema

        if time.monotonic() < start + 4130.0:
            batch_norms = [
                module
                for module in self.net.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None

            self.net.train()
            calibration_order = torch.randperm(n, device=self.device)
            with torch.no_grad():
                for calibration_step, indices in enumerate(
                    calibration_order.split(batch)
                ):
                    if calibration_step >= 80:
                        break
                    if calibration_step > 0 and time.monotonic() >= start + 4150.0:
                        break
                    inputs = self._augment(images[indices], erase=False)
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=amp_dtype,
                        enabled=self._cuda,
                    ):
                        self.net(inputs)

        self.net.eval()
        self.net.requires_grad_(False)
        self._fuse_batch_norm()
        del images, targets

        if self._cuda:
            self.net.half()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self._prepare_graph()

        return self

    def _fuse_batch_norm(self):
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

    def _scores(self, raw):
        x = raw.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self._mean) / self._std
        count = x.shape[0]
        x = torch.cat((x, x.flip(3)), dim=0)
        x = x.to(
            dtype=torch.float16 if self._cuda else torch.float32,
            memory_format=torch.channels_last,
        )
        probabilities = self.net(x).float().softmax(dim=1)
        return probabilities[:count] + probabilities[count:]

    @torch.inference_mode()
    def _prepare_graph(self):
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._scores(self._graph_input).argmax(dim=1)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._graph_prediction = self._scores(
                self._graph_input
            ).argmax(dim=1)

        self._graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if images.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if len(images) == 1:
            key = images[0].tobytes()
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return np.asarray([cached], dtype=self.classes.dtype)

            raw = torch.from_numpy(np.array(images, copy=True, order="C"))
            if self._graph is not None:
                self._graph_input.copy_(raw)
                self._graph.replay()
                index = int(self._graph_prediction.item())
            else:
                index = int(
                    self._scores(raw.to(self.device)).argmax(dim=1).item()
                )

            label = self.classes[index]
            self._cache[key] = label
            if len(self._cache) > self._cache_limit:
                self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        predictions = []
        for offset in range(0, len(images), 128):
            raw = torch.from_numpy(
                np.array(images[offset:offset + 128], copy=True, order="C")
            ).to(self.device)
            indices = self._scores(raw).argmax(dim=1).cpu().numpy()
            predictions.append(self.classes[indices])
        return np.concatenate(predictions)
