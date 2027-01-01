import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, incoming, width, stride):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(incoming)
        self.conv1 = nn.Conv2d(incoming, width, 3, stride, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.skip = None
        if incoming != width or stride != 1:
            self.skip = nn.Conv2d(incoming, width, 1, stride, bias=False)

    def forward(self, x):
        h = F.relu(self.norm1(x), inplace=True)
        shortcut = x if self.skip is None else self.skip(h)
        h = self.conv1(h)
        return shortcut + self.conv2(F.relu(self.norm2(h), inplace=True))


class _Network(nn.Module):
    def __init__(self, widths, depths, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        incoming = 32
        layers = []
        for stage, (width, count) in enumerate(zip(widths, depths)):
            for block in range(count):
                stride = 2 if stage and block == 0 else 1
                layers.append(_Residual(incoming, width, stride))
                incoming = width
        self.layers = nn.Sequential(*layers)
        self.norm = nn.BatchNorm2d(incoming)
        self.head = nn.Linear(incoming, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.head(F.relu(self.norm(x), inplace=True).mean((2, 3)))


class Classifier:
    def _crop(self, ids, color):
        n = len(ids)
        offset = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offset[0] + self.axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offset[1] + torch.where(flip, 31 - self.axis, self.axis)
        pixels = self.padded[ids[:, None, None], rows, cols].to(self.dtype)
        scale = self.scale
        bias = self.bias
        if color:
            gain = torch.rand(n, 1, 1, 1, device=self.device) * 0.32 + 0.84
            shift = torch.rand(n, 1, 1, 3, device=self.device) * 0.14 - 0.07
            scale = (gain * scale).to(self.dtype)
            bias = (bias + shift * self.inv_std).to(self.dtype)
        return (pixels * scale + bias).permute(0, 3, 1, 2)

    def _regularize(self, x, rng, member, progress):
        strength = min(1.0, max(0.2, (1.0 - progress) / 0.15))
        draw = rng.random()
        cut_prob = (0.40 if member == 0 else 0.30) * strength
        if draw < cut_prob:
            side = max(1, int(32 * math.sqrt(rng.random())))
            cy, cx = rng.integers(32, size=2)
            top, left = max(0, cy - side // 2), max(0, cx - side // 2)
            bottom = min(32, cy + (side + 1) // 2)
            right = min(32, cx + (side + 1) // 2)
            patch = x[:, :, top:bottom, left:right]
            patch.copy_(patch.roll(1, 0))
            return x, 1.0 - (bottom - top) * (right - left) / 1024
        if draw < cut_prob + 0.12 * strength:
            weight = float(rng.beta(0.22, 0.22))
            return torch.lerp(x.roll(1, 0), x, weight), weight
        if draw < 0.92:
            centers = torch.randint(32, (2, len(x), 1, 1), device=self.device)
            radius = 7 if member == 0 else 8
            erase = ((self.axis.view(1, 32, 1) - centers[0]).abs() < radius)
            erase = erase & ((self.axis - centers[1]).abs() < radius)
            x.masked_fill_(erase[:, None], 0)
        return x, 1.0

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def _train_member(self, labels, member, end, rng):
        widths, depths = (
            ((64, 128, 256), (3, 4, 4)) if member == 0
            else ((48, 128, 256), (4, 4, 3))
        )
        def build():
            return _Network(widths, depths, len(self.classes)).to(
                self.device, memory_format=torch.channels_last
            )

        live = build()
        average = build().requires_grad_(False)
        average.load_state_dict(live.state_dict())
        params = list(live.parameters())
        averaged = list(average.parameters())
        opt = torch.optim.SGD(
            [{"params": [p for p in params if p.ndim > 1], "weight_decay": 0.0005},
             {"params": [p for p in params if p.ndim == 1]}],
            lr=0.16, momentum=0.9, nesterov=True, fused=self.cuda
        )
        batch = 256
        steps = math.ceil(len(labels) / batch)
        limit = steps * 210
        start = time.monotonic()
        budget = max(1.0, end - start - 9.0)
        completed = 0
        timed_progress = 0.0
        seconds_per_step = 0.0
        measured_at = start
        while completed < limit and time.monotonic() < start + budget:
            order = torch.randperm(len(labels), device=self.device)
            for ids in order.split(batch):
                estimate = timed_progress + (completed % 16) * seconds_per_step / budget
                progress = min(1.0, max(estimate, completed / limit))
                warm = 0.035
                if progress < warm:
                    factor = 0.06 + 0.94 * progress / warm
                else:
                    factor = 0.005 + 0.995 * (1 + math.cos(
                        math.pi * (progress - warm) / (1 - warm)
                    )) / 2
                for group in opt.param_groups:
                    group["lr"] = 0.16 * factor
                x, weight = self._regularize(self._crop(ids, True), rng, member, progress)
                y = labels[ids]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.cuda):
                    logits = live(x).float()
                    loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                    if weight < 1:
                        partner = F.cross_entropy(logits, y.roll(1), label_smoothing=0.035)
                        loss = weight * loss + (1 - weight) * partner
                loss.backward()
                opt.step()
                completed += 1
                if completed % 5 == 0:
                    blend = max(0.027, 5.0 / completed)
                    with torch.no_grad():
                        torch._foreach_lerp_(averaged, params, blend)
                if completed % 16 == 0:
                    self._sync()
                    now = time.monotonic()
                    timed_progress = (now - start) / budget
                    seconds_per_step = (now - measured_at) / 16
                    measured_at = now
                    if timed_progress >= 1:
                        break

        with torch.no_grad():
            for dest, source in zip(average.buffers(), live.buffers()):
                dest.copy_(source)
            # Estimate inference moments on clean images with the averaged weights.
            norms = [layer for layer in average.modules() if isinstance(layer, nn.BatchNorm2d)]
            sample = torch.randperm(len(labels), device=self.device)[:8192]
            for index, ids in enumerate(sample.split(batch)):
                for layer in norms:
                    layer.momentum = 1.0 / (index + 1)
                clean = self.padded[ids, 4:36, 4:36].to(self.dtype)
                clean = (clean * self.scale + self.bias).permute(0, 3, 1, 2)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.cuda):
                    average(clean)
                if index % 4 == 3:
                    self._sync()
                    if time.monotonic() >= end:
                        break
        return average.eval().to(dtype=self.dtype)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")
        self.dtype = torch.bfloat16 if self.cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
        self.graph = None
        self.models = []
        self.cache = OrderedDict()
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        moments = torch.zeros(2, 3, dtype=torch.float64, device=self.device)
        for chunk in raw.split(512):
            x = chunk.float().mul_(1 / 255)
            moments[0] += x.sum((0, 1, 2))
            moments[1] += x.square_().sum((0, 1, 2))
        mean, second = (moments / (raw.numel() // 3)).float()
        self.inv_std = (second - mean.square()).clamp_min(1e-6).rsqrt()
        self.scale = (self.inv_std / 255).to(self.dtype)
        self.bias = (-mean * self.inv_std).to(self.dtype)
        self.padded = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        self.padded = self.padded.permute(0, 2, 3, 1).contiguous()
        del raw
        self.axis = torch.arange(32, device=self.device)
        for member, end in enumerate((start + 2180, start + 4150)):
            self.models.append(self._train_member(labels, member, end, rng))
        del self.padded
        if self.cuda:
            self._prepare_graph()
        return self

    def _classify(self, raw):
        x = (raw.to(self.dtype) * self.scale + self.bias).permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        total = None
        for index, model in enumerate(self.models):
            left = 0 if index == 0 else 4
            first = padded[:, :, :32, left:left + 32]
            second = padded[:, :, 4:36, 4 - left:36 - left]
            views = torch.cat((x, x.flip((3,)), first, second.flip((3,))), 0)
            center, mirror, a, b = model(views).float().chunk(4)
            logits = center + mirror + 0.5 * (a + b)
            total = logits if total is None else total + logits
        return total.argmax(1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self.input_buffer = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._classify(self.input_buffer)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output_buffer = self._classify(self.input_buffer)
        self.graph.replay()
        self._sync()

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            key = images.tobytes()
            index = self.cache.get(key)
            if index is None:
                raw = torch.from_numpy(np.ascontiguousarray(images))
                if self.graph is None:
                    index = int(self._classify(raw.to(self.device)).item())
                else:
                    self.input_buffer.copy_(raw)
                    self.graph.replay()
                    index = int(self.output_buffer.item())
                self.cache[key] = index
                if len(self.cache) > 10000:
                    self.cache.popitem(last=False)
            else:
                self.cache.move_to_end(key)
            return self.classes[[index]]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for offset in range(0, len(images), 64):
            raw = torch.from_numpy(np.ascontiguousarray(images[offset:offset + 64]))
            indices = self._classify(raw.to(self.device)).cpu().numpy()
            result[offset:offset + len(indices)] = self.classes[indices]
        return result
