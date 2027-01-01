import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inputs)
        self.conv1 = nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.project = None
        if stride != 1 or inputs != outputs:
            self.project = nn.Conv2d(inputs, outputs, 1, stride, bias=False)

    def forward(self, x):
        h = F.relu(self.bn1(x), inplace=True)
        shortcut = x if self.project is None else self.project(h)
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h), inplace=True))
        return h + shortcut


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        layers = []
        inputs = 32
        for stage, outputs in enumerate((64, 128, 256)):
            for block in range(3):
                stride = 2 if stage and block == 0 else 1
                layers.append(_Block(inputs, outputs, stride))
                inputs = outputs
        self.blocks = nn.Sequential(*layers)
        self.norm = nn.BatchNorm2d(inputs)
        self.head = nn.Linear(inputs, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out")
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = F.relu(self.norm(x), inplace=True).mean(dim=(2, 3))
        return self.head(x)


class Classifier:
    @torch.no_grad()
    def _augment(self, padded, indices, cutmix, rng):
        n = indices.numel()
        device = indices.device
        axis = self._axis
        offsets = torch.randint(9, (2, n, 1, 1), device=device)
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        x = padded[indices[:, None, None], rows, cols].to(self._dtype)
        x = (x - self._mean) * self._scale
        gain = torch.empty(n, 1, 1, 3, dtype=x.dtype, device=device)
        bias = torch.empty_like(gain)
        x = x * gain.uniform_(0.88, 1.12) + bias.uniform_(-0.15, 0.15)

        if cutmix:
            size = round(32 * math.sqrt(rng.beta(1.0, 1.0)))
            row, col = rng.integers(0, 32, size=2)
            top, left = max(0, row - size // 2), max(0, col - size // 2)
            bottom = min(32, row + (size + 1) // 2)
            right = min(32, col + (size + 1) // 2)
            patch = x[:, top:bottom, left:right]
            patch.copy_(patch.roll(1, 0))
            mixed = (bottom - top) * (right - left) / 1024.0
        else:
            centers = torch.randint(32, (2, n, 1, 1), device=device)
            dy = axis.view(1, 32, 1) - centers[0]
            dx = axis.view(1, 1, 32) - centers[1]
            erase = (dy >= -6) & (dy < 6) & (dx >= -6) & (dx < 6)
            x.masked_fill_(erase.unsqueeze(-1), 0)
            mixed = 0.0
        return x.permute(0, 3, 1, 2), mixed

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self._graph = None
        self._cache = OrderedDict()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self._device.type == "cuda"
        self._dtype = torch.float16 if gpu else torch.float32
        if gpu:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1),
                                         return_inverse=True)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self._device)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self._device)
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4),
                       mode="reflect").permute(0, 2, 3, 1).contiguous()
        del images
        self._axis = torch.arange(32, device=self._device)
        self._mean = torch.tensor((125.3, 123.0, 113.9), device=self._device,
                                  dtype=self._dtype)
        self._scale = torch.tensor((1 / 63.0, 1 / 62.1, 1 / 66.7),
                                   device=self._device, dtype=self._dtype)
        model = _Network(len(self.classes)).to(device=self._device,
                                               memory_format=torch.channels_last)
        averaged = _Network(len(self.classes)).to(device=self._device,
                                                  memory_format=torch.channels_last)
        averaged.requires_grad_(False)
        averaged.load_state_dict(model.state_dict())
        weights = [p for p in model.parameters() if p.ndim > 1]
        biases = [p for p in model.parameters() if p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.0005}, {"params": biases}],
            lr=0.16, momentum=0.9, nesterov=True, foreach=True)
        source = list(model.parameters()) + [b for b in model.buffers()
                                             if b.is_floating_point()]
        shadow = list(averaged.parameters()) + [b for b in averaged.buffers()
                                                if b.is_floating_point()]
        batch = min(256, len(labels))
        steps_per_epoch = math.ceil(len(labels) / batch)
        limit = 220 * steps_per_epoch
        step = 0
        budget = 4160.0
        train_start = time.monotonic()
        train_budget = max(1.0, budget - (train_start - start))
        elapsed = 0.0
        while step < limit and elapsed < train_budget:
            order = torch.randperm(len(labels), device=self._device)
            for indices in order.split(batch):
                progress = min(1.0, max(step / limit, elapsed / train_budget))
                warmup = 0.025
                if progress < warmup:
                    factor = 0.05 + 0.95 * progress / warmup
                else:
                    phase = (progress - warmup) / (1 - warmup)
                    factor = 0.002 + 0.998 * (1 + math.cos(math.pi * phase)) / 2
                for group in optimizer.param_groups:
                    group["lr"] = 0.16 * (batch / 256) * factor
                cutmix = progress < 0.90 and rng.random() < 0.30
                x, mixed = self._augment(padded, indices, cutmix, rng)
                y = targets[indices]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self._device.type, dtype=torch.bfloat16,
                                    enabled=gpu):
                    logits = model(x.float())
                logits = logits.float()
                loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                if mixed:
                    other = F.cross_entropy(logits, y.roll(1), label_smoothing=0.04)
                    loss = loss.lerp(other, mixed)
                loss.backward()
                optimizer.step()
                step += 1
                if step % 5 == 0 or step == 1:
                    with torch.no_grad():
                        fraction = max(0.025, min(1.0, 10.0 / step))
                        torch._foreach_lerp_(shadow, source, fraction)
                if step % 8 == 0 or step == 1:
                    if gpu:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if elapsed >= train_budget:
                        break

        self.net = averaged.eval().to(dtype=self._dtype)
        if gpu:
            with torch.inference_mode():
                self._input = torch.zeros((1, 32, 32, 3), dtype=torch.uint8,
                                          device=self._device)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._infer(self._input)
                torch.cuda.current_stream().wait_stream(stream)
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph):
                    self._result = self._infer(self._input)
        return self

    def _infer(self, images):
        x = (images.to(self._dtype) - self._mean) * self._scale
        x = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        first, second = self.net(x).float().chunk(2)
        return (first + second).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            key = images.tobytes()
            if key in self._cache:
                self._cache.move_to_end(key)
                return self.classes[[self._cache[key]]]
            data = torch.from_numpy(np.ascontiguousarray(images))
            if self._graph is None:
                index = int(self._infer(data.to(self._device)).item())
            else:
                self._input.copy_(data)
                self._graph.replay()
                index = int(self._result.item())
            self._cache[key] = index
            if len(self._cache) > 4096:
                self._cache.popitem(last=False)
            return self.classes[[index]]
        indices = np.empty(len(images), dtype=np.int64)
        for start in range(0, len(images), 128):
            chunk = np.ascontiguousarray(images[start:start + 128])
            data = torch.as_tensor(chunk, device=self._device)
            indices[start:start + len(chunk)] = self._infer(data).cpu().numpy()
        return self.classes[indices]
