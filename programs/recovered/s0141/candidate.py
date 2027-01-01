import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, inputs, outputs, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride, bias=False),
                nn.BatchNorm2d(outputs),
            )
            if stride != 1 or inputs != outputs
            else nn.Identity()
        )

    def forward(self, x):
        residual = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


class _ResNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(64)
        blocks = []
        inputs = 64
        for stage, outputs in enumerate((64, 128, 256, 512)):
            blocks.append(_Block(inputs, outputs, 1 if stage == 0 else 2))
            blocks.append(_Block(outputs, outputs))
            inputs = outputs
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(512, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for block in self.blocks:
            nn.init.zeros_(block.bn2.weight)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)), inplace=True)
        x = self.blocks(x)
        return self.fc(x.mean(dim=(2, 3)))

    def fuse(self):
        self.eval()
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.conv = fuse(self.conv, self.bn)
        self.bn = nn.Identity()
        for block in self.blocks:
            block.conv1 = fuse(block.conv1, block.bn1)
            block.bn1 = nn.Identity()
            block.conv2 = fuse(block.conv2, block.bn2)
            block.bn2 = nn.Identity()
            if isinstance(block.shortcut, nn.Sequential):
                block.shortcut = fuse(block.shortcut[0], block.shortcut[1])
        return self


class Classifier:
    def __init__(self):
        self.batch = 256
        self._cache = OrderedDict()
        self._cache_limit = 16384
        self._graph = None

    def _augment(self, padded, indices):
        n = indices.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self._axis.view(1, 32, 1)
        cols = self._axis.view(1, 1, 32)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - cols, cols)
        x = padded[indices[:, None, None], rows, cols]
        x = x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

        brightness = torch.empty(n, 1, 1, 1, device=self.device).uniform_(0.85, 1.15)
        contrast = torch.empty(n, 1, 1, 1, device=self.device).uniform_(0.85, 1.15)
        saturation = torch.empty(n, 1, 1, 1, device=self.device).uniform_(0.85, 1.15)
        x = x * brightness
        gray = (
            x[:, 0:1] * 0.299
            + x[:, 1:2] * 0.587
            + x[:, 2:3] * 0.114
        )
        x = gray + (x - gray) * saturation
        center = gray.mean(dim=(2, 3), keepdim=True)
        x = (center + (x - center) * contrast).clamp_(0.0, 1.0)
        return ((x - self._mean) / self._std).contiguous(
            memory_format=torch.channels_last
        )

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        deadline = started + 4120.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        self._cache = OrderedDict()
        self._graph = None
        self._constant = len(self.classes) == 1
        if self._constant:
            return self

        self._mean = torch.tensor(
            (0.5071, 0.4867, 0.4408), device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            (0.2675, 0.2565, 0.2761), device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        padded = F.pad(
            images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect"
        ).permute(0, 2, 3, 1).contiguous()
        del images
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)

        net = _ResNet(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _ResNet(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        optimizer = torch.optim.SGD(
            net.parameters(),
            lr=0.2,
            momentum=0.9,
            weight_decay=5e-4,
            nesterov=True,
            foreach=True,
        )
        parameters = list(net.parameters())
        averaged = list(ema.parameters())
        batch_size = self.batch if cuda else 128
        steps_per_epoch = math.ceil(n / batch_size)
        target_epochs = 240
        epoch_times = []
        global_step = 0
        progress = 0.0
        stopped = False
        amp_dtype = torch.bfloat16 if cuda else torch.float32

        for epoch in range(target_epochs):
            epoch_started = time.monotonic()
            if epoch >= target_epochs or epoch_started >= deadline:
                break

            net.train()
            order = torch.randperm(n, device=self.device)
            for step, indices in enumerate(order.split(batch_size)):
                if step % 16 == 0 and time.monotonic() >= deadline:
                    stopped = True
                    break

                fraction = (epoch + step / steps_per_epoch) / max(1, target_epochs)
                progress = max(progress, min(1.0, fraction))
                warmup = min(1.0, (global_step + 1) / (5 * steps_per_epoch))
                lr = 0.2 * warmup * (
                    0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(padded, indices)
                y = targets[indices]
                choice = rng.random()
                coefficient = 1.0
                second_target = y
                mixing_strength = 1.0 if progress < 0.85 else 0.5

                if choice < 0.5 * mixing_strength and len(indices) > 1:
                    permutation = torch.randperm(len(indices), device=self.device)
                    second_target = y[permutation]
                    sampled = float(rng.beta(1.0, 1.0))
                    side = int(32 * math.sqrt(1.0 - sampled))
                    cx, cy = rng.integers(0, 32, size=2)
                    x0 = max(0, int(cx) - side // 2)
                    x1 = min(32, int(cx) + (side + 1) // 2)
                    y0 = max(0, int(cy) - side // 2)
                    y1 = min(32, int(cy) + (side + 1) // 2)
                    x[:, :, y0:y1, x0:x1] = x[
                        permutation, :, y0:y1, x0:x1
                    ]
                    coefficient = 1.0 - ((x1 - x0) * (y1 - y0)) / 1024.0
                elif choice < 0.7 * mixing_strength and len(indices) > 1:
                    permutation = torch.randperm(len(indices), device=self.device)
                    second_target = y[permutation]
                    coefficient = float(rng.beta(0.2, 0.2))
                    x = x * coefficient + x[permutation] * (1.0 - coefficient)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type, dtype=amp_dtype, enabled=cuda
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.1)
                    if coefficient < 1.0:
                        loss = coefficient * loss + (1.0 - coefficient) * F.cross_entropy(
                            logits, second_target, label_smoothing=0.1
                        )
                loss.backward()
                optimizer.step()
                global_step += 1

                if global_step % 4 == 0:
                    decay = min(0.99, (1.0 + global_step) / (10.0 + global_step))
                    with torch.no_grad():
                        torch._foreach_mul_(averaged, decay)
                        torch._foreach_add_(averaged, parameters, alpha=1.0 - decay)

            with torch.no_grad():
                for destination, source in zip(ema.buffers(), net.buffers()):
                    destination.copy_(source)
            if cuda:
                torch.cuda.synchronize()

            epoch_times.append(time.monotonic() - epoch_started)
            if stopped:
                break
            if len(epoch_times) >= 3:
                typical_epoch = float(np.mean(epoch_times[-5:]))
                remaining = max(0.0, deadline - time.monotonic())
                possible = int(remaining / max(typical_epoch * 1.04, 0.001))
                target_epochs = min(target_epochs, epoch + 1 + possible)
            if epoch + 1 >= target_epochs:
                break

        if global_step < 4:
            ema.load_state_dict(net.state_dict())

        del optimizer, parameters, averaged, net, padded, targets
        self.net = ema.eval().fuse()
        self._inference_dtype = torch.float16 if cuda else torch.float32
        self.net.to(dtype=self._inference_dtype, memory_format=torch.channels_last)

        if cuda:
            torch.cuda.empty_cache()
            self._graph_input = torch.zeros(
                (1, 3, 32, 32),
                device=self.device,
                dtype=self._inference_dtype,
            ).contiguous(memory_format=torch.channels_last)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.inference_mode():
                for _ in range(4):
                    self.net(self._graph_input)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(self._graph):
                self._graph_prediction = self.net(self._graph_input).argmax(dim=1)
            torch.cuda.synchronize()
        return self

    def _prepare(self, images):
        x = torch.as_tensor(
            np.ascontiguousarray(images), device=self.device, dtype=torch.uint8
        )
        x = x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self._mean) / self._std
        return x.to(dtype=self._inference_dtype).contiguous(
            memory_format=torch.channels_last
        )

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        count = len(images)
        if count == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self._constant:
            return np.full(count, self.classes[0], dtype=self.classes.dtype)

        result = np.empty(count, dtype=self.classes.dtype)
        missing = OrderedDict()
        for index in range(count):
            key = images[index].tobytes()
            if key in self._cache:
                result[index] = self._cache[key]
                self._cache.move_to_end(key)
            elif key in missing:
                missing[key].append(index)
            else:
                missing[key] = [index]

        entries = list(missing.items())
        for start in range(0, len(entries), 128):
            chunk = entries[start:start + 128]
            selected = [positions[0] for _, positions in chunk]
            x = self._prepare(images[selected])
            if len(chunk) == 1 and self._graph is not None:
                self._graph_input.copy_(x)
                self._graph.replay()
                predictions = self._graph_prediction.cpu().numpy()
            else:
                predictions = self.net(x).argmax(dim=1).cpu().numpy()

            for (key, positions), prediction in zip(chunk, predictions):
                label = self.classes[int(prediction)]
                result[positions] = label
                self._cache[key] = label
                self._cache.move_to_end(key)
                if len(self._cache) > self._cache_limit:
                    self._cache.popitem(last=False)

        return result
