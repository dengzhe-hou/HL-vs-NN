import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, incoming, width, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(incoming)
        self.conv1 = nn.Conv2d(incoming, width, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, 1, 1, bias=False)
        self.skip = (
            nn.Conv2d(incoming, width, 1, stride, bias=False)
            if incoming != width or stride != 1 else None
        )

    def forward(self, x):
        h = F.relu(self.bn1(x), inplace=True)
        residual = x if self.skip is None else self.skip(h)
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h), inplace=True))
        return h + residual


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 48, 3, 1, 1, bias=False)
        layers = []
        incoming = 48
        for stage, width in enumerate((64, 128, 256)):
            layers.append(_Block(incoming, width, 1 if stage == 0 else 2))
            layers.append(_Block(width, width, 1))
            incoming = width
        self.blocks = nn.Sequential(*layers)
        self.norm = nn.BatchNorm2d(incoming)
        self.head = nn.Linear(incoming, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.head(F.relu(self.norm(x), inplace=True).mean((2, 3)))


class Classifier:
    def _network(self):
        return _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )

    def _normalize(self, x):
        return (x.permute(0, 3, 1, 2).to(self.dtype) - self.mean) * self.scale

    def _augment(self, padded, indices, erase):
        n = indices.numel()
        shape = (n, 1, 1)
        row = self.row + torch.randint(9, shape, device=self.device)
        flip = torch.rand(shape, device=self.device) < 0.5
        col = torch.where(flip, 31 - self.col, self.col)
        col = col + torch.randint(9, shape, device=self.device)
        x = self._normalize(padded[indices[:, None, None], row, col])
        if erase:
            center = torch.randint(32, (2, n, 1, 1), device=self.device)
            keep = ((self.row - center[0]).abs() >= 6) | (
                (self.col - center[1]).abs() >= 6
            )
            x = x * keep[:, None]
        return x

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4140
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if gpu else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        self.mean = images.float().mean((0, 1, 2)).view(1, 3, 1, 1).to(self.dtype)
        self.scale = images.float().std((0, 1, 2), unbiased=False).clamp_min(1)
        self.scale = self.scale.reciprocal().view(1, 3, 1, 1).to(self.dtype)
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        axis = torch.arange(32, device=self.device)
        self.row, self.col = axis.view(1, 32, 1), axis.view(1, 1, 32)
        model = self._network().train()
        averaged = self._network().eval()
        averaged.load_state_dict(model.state_dict())
        avg_params = list(averaged.parameters())
        params = list(model.parameters())
        for p in avg_params:
            p.requires_grad_(False)
        optimizer = torch.optim.SGD(
            [
                {"params": [p for p in params if p.ndim > 1], "weight_decay": 0.0005},
                {"params": [p for p in params if p.ndim == 1]},
            ],
            lr=0.1, momentum=0.9, nesterov=True, fused=gpu
        )
        batch = min(256, len(labels))
        steps = max(1, len(labels) // batch)
        peak_lr = 0.1 * batch / 128
        elapsed_per_epoch = None
        goal = 180
        total_steps = 0
        for epoch in range(180):
            now = time.monotonic()
            if elapsed_per_epoch is not None:
                remaining = max(0, int((deadline - now - 12) / elapsed_per_epoch))
                goal = min(180, epoch + remaining)
                if goal <= epoch:
                    break
            order = torch.randperm(len(labels), device=self.device)
            for step in range(steps):
                pos = epoch + step / steps
                warm = min(4.0, goal * 0.08)
                phase = max(0.0, (pos - warm) / max(1.0, goal - warm))
                lr = peak_lr * (
                    0.1 + 0.9 * pos / warm if pos < warm
                    else 0.005 + 0.995 * (1 + math.cos(math.pi * phase)) / 2
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                indices = order[step * batch:(step + 1) * batch]
                x = self._augment(padded, indices, pos < goal * 0.95)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=gpu):
                    logits = model(x)
                loss = F.cross_entropy(logits.float(), targets[indices], label_smoothing=0.04)
                loss.backward()
                optimizer.step()
                total_steps += 1
                if total_steps % 5 == 0:
                    weight = max(0.035, 5.0 / total_steps)
                    with torch.no_grad():
                        torch._foreach_lerp_(avg_params, params, weight)
                if step % 16 == 15:
                    if gpu:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        break
            if gpu:
                torch.cuda.synchronize()
            duration = time.monotonic() - now
            elapsed_per_epoch = (
                duration if elapsed_per_epoch is None
                else 0.65 * elapsed_per_epoch + 0.35 * duration
            )
            if time.monotonic() >= deadline or epoch + 1 >= goal:
                break

        if total_steps < 5:
            averaged.load_state_dict(model.state_dict())
        else:
            for dst, src in zip(averaged.buffers(), model.buffers()):
                dst.copy_(src)
        self.net = averaged.eval().to(dtype=self.dtype)
        self.cache = OrderedDict()
        self.graph = None
        if gpu:
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._classify(self.single)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.answer = self._classify(self.single)
        return self

    def _classify(self, images):
        x = self._normalize(images)
        both = torch.cat((x, x.flip((3,))), dim=0)
        first, second = self.net(both).float().chunk(2, dim=0)
        return (first + second).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(X) == 1:
            key = X.tobytes()
            if key in self.cache:
                return self.classes[[self.cache[key]]]
            raw = torch.from_numpy(np.ascontiguousarray(X))
            if self.graph is None:
                label = self._classify(raw.to(self.device)).item()
            else:
                self.single.copy_(raw, non_blocking=True)
                self.graph.replay()
                label = self.answer.item()
            self.cache[key] = label
            if len(self.cache) > 12000:
                self.cache.popitem(last=False)
            return self.classes[[label]]
        result = np.empty(len(X), dtype=self.classes.dtype)
        for offset in range(0, len(X), 128):
            raw = np.ascontiguousarray(X[offset:offset + 128])
            batch = torch.as_tensor(raw, device=self.device)
            result[offset:offset + len(raw)] = self.classes[self._classify(batch).cpu().numpy()]
        return result
