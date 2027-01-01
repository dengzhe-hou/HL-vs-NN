import math
import os
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 16)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        gate = x.mean((2, 3), keepdim=True)
        gate = F.relu(self.reduce(gate), inplace=True)
        return x * torch.sigmoid(self.expand(gate))


class _Block(nn.Module):
    def __init__(self, incoming, outgoing, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            incoming, outgoing, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(
            outgoing, outgoing, 3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(outgoing)
        self.se = _SE(outgoing)
        self.shortcut = None
        if stride != 1 or incoming != outgoing:
            self.shortcut = nn.Sequential(
                nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outgoing),
            )

    def forward(self, x):
        identity = x if self.shortcut is None else self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.se(self.bn2(self.conv2(x)))
        return F.relu(x + identity, inplace=True)


class _ResNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        blocks = []
        incoming = 64
        for stage, outgoing in enumerate((64, 128, 256, 512)):
            blocks.append(_Block(incoming, outgoing, 1 if stage == 0 else 2))
            blocks.append(_Block(outgoing, outgoing))
            incoming = outgoing
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(512, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for block in self.blocks:
            nn.init.zeros_(block.bn2.weight)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.blocks(x)
        return self.fc(x.mean((2, 3)))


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
        return (x * (1.0 / 255.0) - self.mean) / self.std

    def _augment(self, raw):
        n = raw.shape[0]
        x = raw.permute(0, 3, 1, 2).float()
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        columns = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        index = torch.arange(n, device=self.device)[:, None, None]
        x = x.permute(0, 2, 3, 1)[index, rows, columns]
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ).mul_(1.0 / 255.0)

        shape = (n, 1, 1, 1)
        brightness = 0.8 + 0.4 * torch.rand(shape, device=self.device)
        saturation = 0.7 + 0.6 * torch.rand(shape, device=self.device)
        contrast = 0.8 + 0.4 * torch.rand(shape, device=self.device)
        gray = (
            0.299 * x[:, 0:1]
            + 0.587 * x[:, 1:2]
            + 0.114 * x[:, 2:3]
        )
        center = gray.mean((2, 3), keepdim=True)
        x = ((x - gray) * saturation + gray) * brightness
        x = ((x - center) * contrast + center).clamp_(0.0, 1.0)
        return (x - self.mean) / self.std

    def _erase(self, x):
        n = x.shape[0]
        centers = torch.randint(32, (2, n, 1, 1), device=self.device)
        sizes = torch.randint(4, 9, (n, 1, 1), device=self.device)
        enabled = torch.rand(n, 1, 1, device=self.device) < 0.35
        rows = self.axis.view(1, 32, 1)
        columns = self.axis.view(1, 1, 32)
        mask = (
            ((rows - centers[0]).abs() < sizes)
            & ((columns - centers[1]).abs() < sizes)
            & enabled
        )
        return x.masked_fill_(mask[:, None], 0.0)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        training_deadline = started + 4010.0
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
            reserve = max(4 * 1024 ** 3, int(0.10 * total))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        data = np.asarray(X_train)
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded)
        if n == 0:
            raise ValueError("Training data must not be empty.")
        if data.shape != (n, 32, 32, 3):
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
            np.ascontiguousarray(data), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(encoded, dtype=torch.long, device=self.device)

        net = _ResNet(len(self.classes)).to(
            self.device, memory_format=torch.channels_last
        )
        ema = _ResNet(len(self.classes)).to(
            self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False).eval()

        batch = min(256 if self.cuda else 128, n)
        steps_per_epoch = math.ceil(n / batch)
        base_lr = 0.2 * batch / 256.0
        optimizer = torch.optim.SGD(
            net.parameters(),
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            weight_decay=5e-4,
            foreach=True,
        )
        parameters = list(net.parameters())
        averaged_parameters = list(ema.parameters())
        maximum_epochs = 320
        epoch_goal = maximum_epochs
        epoch_times = []
        updates = 0
        stopped = False
        schedule_progress = 0.0
        schedule_start = None
        last_step_time = 0.1

        for epoch in range(maximum_epochs):
            if epoch >= epoch_goal or time.monotonic() >= training_deadline:
                break
            epoch_started = time.monotonic()
            net.train()
            order = torch.randperm(n, device=self.device)
            remainder = order.numel() % batch
            if remainder:
                order = torch.cat((order, order[:batch - remainder]))

            for step, indices in enumerate(order.split(batch)):
                if step % 8 == 0:
                    if self.cuda:
                        torch.cuda.synchronize(self.device)
                    now = time.monotonic()
                    if now + max(2.0, 10 * last_step_time) >= training_deadline:
                        stopped = True
                        break

                position = epoch + step / steps_per_epoch
                if position < 5.0:
                    lr_factor = 0.05 + 0.95 * position / 5.0
                    progress = 0.0
                else:
                    if schedule_start is None:
                        schedule_start = time.monotonic()
                    epoch_progress = (
                        (position - 5.0) / max(1.0, epoch_goal - 5.0)
                    )
                    time_progress = (
                        (time.monotonic() - schedule_start)
                        / max(1.0, training_deadline - schedule_start - 20.0)
                    )
                    schedule_progress = max(
                        schedule_progress,
                        min(1.0, max(epoch_progress, time_progress)),
                    )
                    progress = schedule_progress
                    lr_factor = 0.001 + 0.999 * (
                        0.5 + 0.5 * math.cos(math.pi * progress)
                    )
                optimizer.param_groups[0]["lr"] = base_lr * lr_factor

                x = self._augment(images[indices])
                y = targets[indices]
                other_y = y
                lam = 1.0
                mix_probability = 0.8 * min(
                    1.0, max(0.0, (0.97 - progress) / 0.12)
                )

                if rng.random() < mix_probability:
                    permutation = torch.randperm(batch, device=self.device)
                    other_y = y[permutation]
                    if rng.random() < 0.75:
                        sampled = float(rng.beta(1.0, 1.0))
                        width = int(32 * math.sqrt(1.0 - sampled))
                        cx, cy = rng.integers(0, 32, size=2)
                        left = max(0, int(cx) - width // 2)
                        right = min(32, int(cx) + (width + 1) // 2)
                        top = max(0, int(cy) - width // 2)
                        bottom = min(32, int(cy) + (width + 1) // 2)
                        x[:, :, top:bottom, left:right] = x[
                            permutation, :, top:bottom, left:right
                        ]
                        lam = 1.0 - (
                            (right - left) * (bottom - top) / 1024.0
                        )
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x * lam + x[permutation] * (1.0 - lam)
                elif progress < 0.9:
                    x = self._erase(x)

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
                updates += 1

                if updates % 5 == 0:
                    decay = min(0.99, (1.0 + updates) / (10.0 + updates))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            averaged_parameters, parameters, 1.0 - decay
                        )

            with torch.no_grad():
                for destination, source in zip(ema.buffers(), net.buffers()):
                    destination.copy_(source)
            if self.cuda:
                torch.cuda.synchronize(self.device)
            elapsed = time.monotonic() - epoch_started
            epoch_times.append(elapsed)
            last_step_time = elapsed / max(1, step + 1)

            if epoch == 4:
                typical_epoch = float(np.median(epoch_times[1:]))
                remaining = max(0.0, training_deadline - time.monotonic())
                epoch_goal = min(
                    maximum_epochs,
                    max(6, 5 + int(0.96 * remaining / max(0.01, typical_epoch))),
                )
            if stopped:
                break

        if updates < 5:
            ema.load_state_dict(net.state_dict())
        del optimizer, net, parameters, averaged_parameters

        ema.eval()
        batch_norms = [
            module for module in ema.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        if time.monotonic() < started + 4070.0:
            original_momenta = [module.momentum for module in batch_norms]
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            calibration_order = torch.randperm(n, device=self.device)
            with torch.no_grad():
                for indices in calibration_order[:min(n, 16384)].split(batch):
                    if len(indices) < 2:
                        continue
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=self.cuda,
                    ):
                        ema(self._normalize(images[indices]))
                    if self.cuda:
                        torch.cuda.synchronize(self.device)
                    if time.monotonic() >= started + 4120.0:
                        break
            for module, momentum in zip(batch_norms, original_momenta):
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
        for block in self.net.blocks:
            block.conv1 = fuse(block.conv1, block.bn1)
            block.bn1 = nn.Identity()
            block.conv2 = fuse(block.conv2, block.bn2)
            block.bn2 = nn.Identity()
            if block.shortcut is not None:
                block.shortcut[0] = fuse(
                    block.shortcut[0], block.shortcut[1]
                )
                block.shortcut[1] = nn.Identity()

    def _infer_one(self, raw):
        x = self._normalize(raw)
        x = torch.cat((x, x.flip(-1)), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        if self.cuda:
            x = x.half()
        logits = self.net(x).float()
        return (logits[0] + logits[1]).argmax().reshape(1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(6):
                self._infer_one(self.graph_input)
        current.wait_stream(stream)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.graph_output = self._infer_one(self.graph_input)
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
        for index, image in enumerate(images):
            key = image.tobytes()
            if key in self.cache:
                result[index] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                missing.setdefault(key, []).append(index)

        keys = list(missing)
        for begin in range(0, len(keys), 128):
            chunk = keys[begin:begin + 128]
            indices = [missing[key][0] for key in chunk]
            raw = torch.from_numpy(
                np.ascontiguousarray(images[indices])
            ).to(self.device)
            predictions = torch.empty(
                len(chunk), dtype=torch.long, device=self.device
            )
            for offset in range(len(chunk)):
                if self.graph is not None:
                    self.graph_input.copy_(raw[offset:offset + 1])
                    self.graph.replay()
                    predictions[offset:offset + 1].copy_(self.graph_output)
                else:
                    predictions[offset:offset + 1].copy_(
                        self._infer_one(raw[offset:offset + 1])
                    )
            labels = self.classes[predictions.cpu().numpy()]
            for key, label in zip(chunk, labels):
                result[missing[key]] = label
                self.cache[key] = label
                if len(self.cache) > self.cache_limit:
                    self.cache.popitem(last=False)
        return result
