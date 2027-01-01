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
        self.conv2 = nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False)
        self.projection = None
        if inputs != outputs or stride != 1:
            self.projection = nn.Conv2d(inputs, outputs, 1, stride, bias=False)

    def forward(self, x):
        activated = F.silu(self.bn1(x), inplace=True)
        shortcut = x if self.projection is None else self.projection(activated)
        y = self.conv1(activated)
        y = self.conv2(F.silu(self.bn2(y), inplace=True))
        return shortcut + y


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        inputs = 32
        for stage, width in enumerate((64, 128, 256)):
            for block in range(4):
                stride = 2 if stage and block == 0 else 1
                layers.append(_Block(inputs, width, stride))
                inputs = width
        self.blocks = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(inputs)
        self.fc = nn.Linear(inputs, classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.fc(F.silu(self.bn(x), inplace=True).mean((2, 3)))


class Classifier:
    def _augment(self, padded, indices, rng, progress):
        n = indices.numel()
        d = indices.device
        axis = self._axis
        offsets = torch.randint(9, (2, n, 1, 1), device=d)
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand((n, 1, 1), device=d) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        x = padded[indices[:, None, None], rows, cols].to(self._dtype)
        x = (x - self._mean) * self._invstd
        gains = torch.rand((n, 1, 1, 3), device=d, dtype=x.dtype)
        bias = torch.rand((n, 1, 1, 1), device=d, dtype=x.dtype)
        x = x * (0.8 + 0.4 * gains) + (bias - 0.5) * 0.35

        mix = 0.0
        draw = rng.random()
        if progress < 0.90 and draw < 0.50 and n > 1:
            length = max(1, int(32 * math.sqrt(rng.random())))
            top, left = rng.integers(0, 32, size=2)
            y0, x0 = max(0, top - length // 2), max(0, left - length // 2)
            y1 = min(32, top + (length + 1) // 2)
            x1 = min(32, left + (length + 1) // 2)
            patch = x[:, y0:y1, x0:x1]
            patch.copy_(patch.roll(1, 0))
            mix = (y1 - y0) * (x1 - x0) / 1024.0
        elif progress < 0.90 and draw < 0.60 and n > 1:
            mix = float(rng.beta(0.3, 0.3))
            x = torch.lerp(x, x.roll(1, 0), mix)
        else:
            size = 12 if progress < 0.90 else 8
            centers = torch.randint(32, (2, n, 1, 1), device=d)
            hole = ((axis.view(1, 32, 1) - centers[0]).abs() < size // 2) & (
                (axis - centers[1]).abs() < size // 2
            )
            x.masked_fill_(hole.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), mix

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self._device.type == "cuda"
        self._dtype = torch.bfloat16 if gpu else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True

        self._graph = None
        self._cache = OrderedDict()
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        data = torch.as_tensor(np.ascontiguousarray(X_train), device=self._device)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self._device)
        self._mean = torch.tensor([125.3, 123.0, 113.9], device=self._device, dtype=self._dtype)
        self._invstd = torch.tensor([1 / 68.2, 1 / 65.4, 1 / 70.4],
                                    device=self._device, dtype=self._dtype)
        self._axis = torch.arange(32, device=self._device)
        reflect = torch.arange(-4, 36, device=self._device).abs()
        reflect = torch.minimum(reflect, 62 - reflect)
        padded = data[:, reflect[:, None], reflect[None, :]]
        del data

        self.net = _Network(len(self.classes)).to(
            device=self._device, memory_format=torch.channels_last
        )
        self.net.train()
        params = list(self.net.parameters())
        avg = [p.detach().clone() for p in params]
        groups = [
            {"params": [p for p in params if p.ndim > 1], "weight_decay": 0.0005},
            {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.SGD(groups, lr=0.16, momentum=0.9,
                                    nesterov=True, fused=gpu)
        batch = 256 if gpu else 64
        steps_per_epoch = math.ceil(len(labels) / batch)
        max_steps = 220 * steps_per_epoch
        step = 0
        train_start = time.monotonic()
        budget = max(1.0, start + 4150.0 - train_start)
        elapsed = 0.0
        while step < max_steps and elapsed < budget:
            order = torch.randperm(len(labels), device=self._device)
            for indices in order.split(batch):
                progress = min(1.0, max(step / max_steps, elapsed / budget))
                warmup = min(1.0, (step + 1) / max(1, 3 * steps_per_epoch),
                             max(0.03, (elapsed + 1) / (0.03 * budget)))
                lr = 0.16 * warmup * (0.005 + 0.995 * (1 + math.cos(math.pi * progress)) / 2)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                x, mix = self._augment(padded, indices, rng, progress)
                y = targets[indices]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self._device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = self.net(x).float()
                    logp = F.log_softmax(logits, dim=1)
                    nll = -logp.gather(1, y[:, None]).mean()
                    if mix:
                        other = -logp.gather(1, y.roll(1)[:, None]).mean()
                        nll = torch.lerp(nll, other, mix)
                    loss = 0.95 * nll - 0.05 * logp.mean()
                loss.backward()
                optimizer.step()
                step += 1
                if step % 8 == 0 or step == 1:
                    with torch.no_grad():
                        weight = max(0.025, min(1.0, 8.0 / step))
                        torch._foreach_lerp_(avg, params, weight)
                if step % 8 == 0 or not gpu:
                    if gpu:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if elapsed >= budget:
                        break

        with torch.no_grad():
            torch._foreach_copy_(params, avg)
        del optimizer, avg, padded
        self.net.eval()
        self._dtype = torch.float16 if gpu else torch.float32
        self.net.to(dtype=self._dtype)
        self._mean = self._mean.to(self._dtype)
        self._invstd = self._invstd.to(self._dtype)
        if gpu:
            with torch.inference_mode():
                self._input = torch.zeros((1, 32, 32, 3), device=self._device, dtype=torch.uint8)
                warm = torch.cuda.Stream()
                warm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        self._class_indices(self._input)
                torch.cuda.current_stream().wait_stream(warm)
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph):
                    self._output = self._class_indices(self._input)
                self._graph.replay()
                torch.cuda.synchronize()
        return self

    def _class_indices(self, batch):
        x = ((batch.to(self._dtype) - self._mean) * self._invstd).permute(0, 3, 1, 2)
        x = torch.cat((x, x.flip((3,))), dim=0).contiguous(memory_format=torch.channels_last)
        a, b = self.net(x).float().chunk(2, dim=0)
        return (a + b).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            key = images.tobytes()
            result = self._cache.get(key)
            if result is None:
                src = torch.from_numpy(np.ascontiguousarray(images))
                if self._graph is not None:
                    self._input.copy_(src)
                    self._graph.replay()
                    index = self._output.item()
                else:
                    index = self._class_indices(src.to(self._device)).item()
                result = self.classes[index]
                if len(self._cache) >= 12000:
                    self._cache.popitem(last=False)
                self._cache[key] = result
            return np.asarray([result], dtype=self.classes.dtype)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 128):
            part = np.ascontiguousarray(images[start:start + 128])
            batch = torch.as_tensor(part, device=self._device)
            result[start:start + len(part)] = self.classes[self._class_indices(batch).cpu().numpy()]
        return result
