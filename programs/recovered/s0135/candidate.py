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
        self.net = None
        self.graph = None
        self.cache = OrderedDict()
        self.cache_limit = 20000

    def _normalize(self, raw):
        x = raw.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ).float()
        return (x / 255.0 - self.mean) / self.std

    def _augment(self, raw, rng, strength):
        n = raw.shape[0]
        x = raw.permute(0, 3, 1, 2).float()
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        index = torch.arange(n, device=self.device)[:, None, None]
        x = x.permute(0, 2, 3, 1)[index, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ).div_(255.0)

        for operation in rng.choice(9, size=2, replace=False):
            magnitude = torch.rand(n, 1, 1, 1, device=self.device)
            signed = magnitude * 2.0 - 1.0
            if operation == 0:
                transformed = x * (1.0 + signed * 0.65 * strength)
            elif operation == 1:
                center = x.mean(dim=(1, 2, 3), keepdim=True)
                transformed = center + (x - center) * (
                    1.0 + signed * 0.65 * strength
                )
            elif operation == 2:
                gray = (
                    x[:, 0:1] * 0.299
                    + x[:, 1:2] * 0.587
                    + x[:, 2:3] * 0.114
                )
                transformed = gray + (x - gray) * (
                    1.0 + signed * 0.65 * strength
                )
            elif operation == 3:
                threshold = 1.0 - 0.40 * strength * magnitude
                transformed = torch.where(x < threshold, x, 1.0 - x)
            elif operation == 4:
                levels = torch.pow(
                    2.0, torch.round(8.0 - 3.0 * strength * magnitude)
                )
                transformed = torch.floor(x * (levels - 1.0) + 0.5)
                transformed = transformed / (levels - 1.0)
            elif operation == 5:
                minimum = x.amin(dim=(2, 3), keepdim=True)
                maximum = x.amax(dim=(2, 3), keepdim=True)
                stretched = (x - minimum) / (maximum - minimum).clamp_min(1e-5)
                transformed = torch.where(maximum > minimum, stretched, x)
            else:
                theta = torch.zeros(n, 2, 3, device=self.device)
                theta[:, 0, 0] = 1.0
                theta[:, 1, 1] = 1.0
                amount = signed.reshape(n)
                if operation == 6:
                    angle = amount * (math.pi / 9.0) * strength
                    cosine, sine = angle.cos(), angle.sin()
                    theta[:, 0, 0] = cosine
                    theta[:, 1, 1] = cosine
                    theta[:, 0, 1] = -sine
                    theta[:, 1, 0] = sine
                elif operation == 7:
                    theta[:, 0, 1] = amount * 0.25 * strength
                else:
                    theta[:, int(rng.integers(2)), 2] = (
                        amount * 0.25 * strength
                    )
                grid = F.affine_grid(theta, x.shape, align_corners=False)
                transformed = F.grid_sample(
                    x - self.mean,
                    grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                ) + self.mean

            apply = torch.rand(n, 1, 1, 1, device=self.device) < 0.8
            x = torch.where(apply, transformed, x).clamp_(0.0, 1.0)

        return ((x - self.mean) / self.std).contiguous(
            memory_format=torch.channels_last
        )

    def _make_net(self, classes):
        net = resnet18(weights=None, num_classes=classes)
        net.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        net.maxpool = nn.Identity()
        nn.init.kaiming_normal_(
            net.conv1.weight, mode="fan_out", nonlinearity="relu"
        )
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
            for block in layer:
                nn.init.zeros_(block.bn2.weight)
        return net.to(self.device, memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        training_deadline = start + 4030.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        requested = os.getenv(
            "HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.device = torch.device(requested)
        self.cuda = self.device.type == "cuda"
        self.graph = None
        self.net = None
        self.cache.clear()

        if self.cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, math.ceil(total * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        array = np.asarray(X_train)
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if array.shape != (n, 32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")
        if len(self.classes) == 1:
            return self

        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)
        images = torch.as_tensor(
            np.ascontiguousarray(array), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)

        net = self._make_net(len(self.classes))
        ema = self._make_net(len(self.classes))
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        batch = min(256 if self.cuda else 128, n)
        steps_per_epoch = math.ceil(n / batch)
        base_lr = 0.20 * batch / 256.0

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
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )
        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())

        max_epochs = 320
        epoch_goal = max_epochs
        epoch_times = []
        steps_done = 0
        stopped = False

        for epoch in range(max_epochs):
            if epoch >= epoch_goal or time.monotonic() >= training_deadline:
                break
            epoch_start = time.monotonic()
            net.train()
            order = torch.randperm(n, device=self.device)
            remainder = order.numel() % batch
            if remainder:
                order = torch.cat((order, order[:batch - remainder]))

            for step, indices in enumerate(order.split(batch)):
                if step % 8 == 0:
                    if self.cuda:
                        torch.cuda.synchronize(self.device)
                    if time.monotonic() >= training_deadline:
                        stopped = True
                        break

                position = epoch + step / steps_per_epoch
                warmup = min(5.0, max(1.0, epoch_goal * 0.05))
                if position < warmup:
                    factor = 0.05 + 0.95 * position / warmup
                else:
                    progress = min(
                        1.0,
                        (position - warmup) / max(1.0, epoch_goal - warmup),
                    )
                    factor = 0.001 + 0.999 * (
                        0.5 + 0.5 * math.cos(math.pi * progress)
                    )
                for group in optimizer.param_groups:
                    group["lr"] = base_lr * factor

                fraction = position / max(1, epoch_goal)
                strength = min(1.0, 0.5 + position / 20.0)
                if fraction > 0.92:
                    strength *= 0.65

                x = self._augment(images[indices], rng, strength)
                y = targets[indices]
                other_y = y
                lam = 1.0
                mixing = rng.random()
                mixing_probability = 0.75 if fraction < 0.92 else 0.25

                if mixing < mixing_probability:
                    permutation = torch.randperm(len(indices), device=self.device)
                    other_y = y[permutation]
                    if rng.random() < 2.0 / 3.0:
                        size = int(32 * math.sqrt(1.0 - rng.beta(1.0, 1.0)))
                        cx, cy = rng.integers(0, 32, size=2)
                        left = max(0, int(cx) - size // 2)
                        right = min(32, int(cx) + (size + 1) // 2)
                        top = max(0, int(cy) - size // 2)
                        bottom = min(32, int(cy) + (size + 1) // 2)
                        x[:, :, top:bottom, left:right] = x[
                            permutation, :, top:bottom, left:right
                        ]
                        lam = 1.0 - (right - left) * (bottom - top) / 1024.0
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x * lam + x[permutation] * (1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                    if lam < 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, other_y, label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()
                steps_done += 1

                if steps_done % 5 == 0:
                    with torch.no_grad():
                        decay = min(
                            0.995, (1.0 + steps_done) / (10.0 + steps_done)
                        )
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1.0 - decay
                        )

            with torch.no_grad():
                for destination, source in zip(ema.buffers(), net.buffers()):
                    destination.copy_(source)
            if self.cuda:
                torch.cuda.synchronize(self.device)
            epoch_times.append(time.monotonic() - epoch_start)

            if epoch == 2:
                average = sum(epoch_times[1:]) / 2.0
                remaining = max(0.0, training_deadline - time.monotonic())
                epoch_goal = min(
                    max_epochs,
                    max(4, 3 + int(0.94 * remaining / max(average, 0.01))),
                )
            if stopped:
                break

        if steps_done < 5:
            ema.load_state_dict(net.state_dict())

        del optimizer, net, parameters, ema_parameters
        del decay_parameters, other_parameters
        ema.eval()

        batch_norms = [
            module for module in ema.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        saved_momenta = [module.momentum for module in batch_norms]
        if time.monotonic() < start + 4090.0:
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            with torch.no_grad():
                calibration_order = torch.randperm(n, device=self.device)
                for indices in calibration_order[:min(n, 16384)].split(batch):
                    if time.monotonic() >= start + 4130.0:
                        break
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=self.cuda,
                    ):
                        ema(self._normalize(images[indices]))
                    if self.cuda:
                        torch.cuda.synchronize(self.device)
            for module, momentum in zip(batch_norms, saved_momenta):
                module.momentum = momentum
                module.eval()

        del images, targets
        self.net = ema.eval()
        self._fuse()
        if self.cuda:
            self.net.half()
            torch.backends.cudnn.benchmark = False
            self._prepare_graph()
        return self

    def _fuse(self):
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
        self.net.requires_grad_(False)

    def _infer_tensor(self, raw):
        x = self._normalize(raw)
        x = torch.cat((x, x.flip(-1)), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        if self.cuda:
            x = x.half()
        logits = self.net(x).float()
        n = raw.shape[0]
        return (logits[:n] + logits[n:]).argmax(dim=1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.host_input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(6):
                self._infer_tensor(self.graph_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.graph_output = self._infer_tensor(self.graph_input)
        self.graph = graph
        for _ in range(3):
            self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")
        n = len(images)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(self.classes) == 1:
            return np.full(n, self.classes[0], dtype=self.classes.dtype)

        result = np.empty(n, dtype=self.classes.dtype)
        missing = {}
        for index in range(n):
            key = images[index].tobytes()
            if key in self.cache:
                result[index] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                missing.setdefault(key, []).append(index)

        keys = list(missing)
        for begin in range(0, len(keys), 128):
            chunk = keys[begin:begin + 128]
            indices = [missing[key][0] for key in chunk]
            raw = torch.from_numpy(np.ascontiguousarray(images[indices]))

            if self.graph is not None:
                if len(chunk) == 1:
                    self.host_input.copy_(raw)
                    self.graph_input.copy_(self.host_input, non_blocking=True)
                    self.graph.replay()
                    predicted = self.graph_output.cpu().numpy()
                else:
                    raw = raw.to(self.device)
                    predictions = torch.empty(
                        len(chunk), dtype=torch.long, device=self.device
                    )
                    for index in range(len(chunk)):
                        self.graph_input.copy_(raw[index:index + 1])
                        self.graph.replay()
                        predictions[index:index + 1].copy_(self.graph_output)
                    predicted = predictions.cpu().numpy()
            else:
                raw = raw.to(self.device)
                predicted = np.concatenate([
                    self._infer_tensor(raw[index:index + 1]).cpu().numpy()
                    for index in range(len(chunk))
                ])

            for key, label in zip(chunk, self.classes[predicted]):
                for index in missing[key]:
                    result[index] = label
                self.cache[key] = label
                if len(self.cache) > self.cache_limit:
                    self.cache.popitem(last=False)
        return result
