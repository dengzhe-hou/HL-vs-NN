import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Stage(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.down = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(width)
        nn.init.constant_(self.bn3.weight, 0.3)

    def forward(self, x):
        x = F.gelu(self.bn1(F.max_pool2d(self.down(x), 2)))
        y = F.gelu(self.bn2(self.conv1(x)))
        return F.gelu(x + self.bn3(self.conv2(y)))


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 48, 3, padding=1)
        self.stages = nn.Sequential(
            _Stage(48, 96),
            _Stage(96, 192),
            _Stage(192, 384),
        )
        self.head = nn.Linear(384, classes)

    def forward(self, x):
        x = self.stages(F.gelu(self.stem(x)))
        features = 0.5 * (x.mean((2, 3)) + x.amax((2, 3)))
        return self.head(features)


class Classifier:
    def _augment(self, images, indices, rng, progress):
        n = indices.numel()
        axis = self.axis
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + axis[:, None]
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        x = images[indices[:, None, None], rows, cols]
        gain = torch.empty((n, 1, 1, 3), device=self.device,
                           dtype=x.dtype).uniform_(0.84, 1.16)
        shift = torch.empty_like(gain).uniform_(-0.20, 0.20)
        x = x * gain + shift
        fraction = 0.0
        shift_by = max(1, n // 2)
        if progress < 0.93 and n > 1 and rng.random() < 0.42:
            side = max(1, int(32 * math.sqrt(rng.beta(1.2, 1.2))))
            cy, cx = rng.integers(0, 32, size=2)
            top, left = max(0, cy - side // 2), max(0, cx - side // 2)
            bottom = min(32, cy + (side + 1) // 2)
            right = min(32, cx + (side + 1) // 2)
            patch = x[:, top:bottom, left:right]
            patch.copy_(patch.roll(shift_by, 0))
            fraction = (bottom - top) * (right - left) / 1024.0
        elif rng.random() < 0.65:
            side = int(rng.integers(5, 13))
            center = torch.randint(32, (2, n, 1, 1), device=self.device)
            mask = ((axis[:, None] - center[0]).abs() < side / 2) & (
                (axis - center[1]).abs() < side / 2)
            x.masked_fill_(mask[..., None], 0)
        return x.permute(0, 3, 1, 2), fraction, shift_by

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1),
                                         return_inverse=True)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        sample = raw[::max(1, len(raw) // 1024)].float()
        self.mean = sample.mean((0, 1, 2))
        self.scale = sample.std((0, 1, 2), unbiased=False).clamp_min(1).reciprocal()
        net = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last)
        with torch.no_grad():
            patches = F.unfold(((sample[:512] - self.mean) * self.scale)
                               .permute(0, 3, 1, 2), 3, stride=2)
            patches = patches.transpose(1, 2).reshape(-1, 27)
            values, vectors = torch.linalg.eigh(patches.T @ patches / len(patches))
            filters = vectors.T / (values.clamp_min(0) + 0.02).sqrt()[:, None]
            filters = filters[3:].reshape(24, 3, 3, 3)
            net.stem.weight.copy_(torch.cat((filters, -filters)))
            net.stem.bias.zero_()
        padded = torch.empty((len(raw), 40, 40, 3), device=self.device,
                             dtype=self.dtype)
        for i in range(0, len(raw), 512):
            x = ((raw[i:i + 512].float() - self.mean) * self.scale)
            padded[i:i + len(x)] = F.pad(x.permute(0, 3, 1, 2),
                                         (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
        del raw, patches, sample
        self.axis = torch.arange(32, device=self.device)
        weights, biases = [], []
        for name, param in net.named_parameters():
            if name.startswith("stem."):
                continue
            (weights if param.ndim > 1 else biases).append(param)
        groups = [
            dict(params=weights, weight_decay=0.0005),
            dict(params=biases, weight_decay=0.0),
            dict(params=list(net.stem.parameters()), weight_decay=0.0),
        ]
        opt = torch.optim.SGD(groups, lr=0.1, momentum=0.9, nesterov=True,
                              fused=cuda)
        params = list(net.parameters())
        averages = [param.detach().clone() for param in params]
        batch = 256
        steps_per_epoch = math.ceil(len(labels) / batch)
        limit = 180 * steps_per_epoch
        deadline = start + 4150
        training_start = time.monotonic()
        elapsed = 0.0
        step = 0
        net.train()
        while step < limit and time.monotonic() < deadline:
            order = torch.randperm(len(labels), device=self.device)
            for indices in order.split(batch):
                if step % 12 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - training_start
                    if time.monotonic() >= deadline:
                        break
                progress = min(1.0, max(step / limit,
                                        elapsed / max(1.0, deadline - training_start)))
                warm = min(1.0, (step + 1) / max(1, 3 * steps_per_epoch),
                           1.0)
                lr = 0.16 * (0.04 + 0.96 * warm) * (
                    0.008 + 0.992 * (1 + math.cos(math.pi * progress)) / 2)
                for group, multiplier in zip(opt.param_groups, (1, 1, 0.035)):
                    group["lr"] = lr * multiplier
                x, fraction, shift_by = self._augment(padded, indices, rng, progress)
                y = targets[indices]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    scores = net(x).float()
                    loss = F.cross_entropy(scores, y, label_smoothing=0.045)
                    if fraction:
                        other = F.cross_entropy(scores, y.roll(shift_by),
                                                label_smoothing=0.045)
                        loss = (1 - fraction) * loss + fraction * other
                loss.backward()
                opt.step()
                step += 1
                if step % 5 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(averages, params, max(0.035, 5 / step))
                if step >= limit:
                    break
        with torch.no_grad():
            if step >= 5:
                torch._foreach_copy_(params, averages)
            for layer in net.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.reset_running_stats()
                    layer.momentum = None
            with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                for indices in torch.randperm(len(labels), device=self.device)[:4096].split(batch):
                    net(padded[indices, 4:36, 4:36].permute(0, 3, 1, 2)
                        .contiguous(memory_format=torch.channels_last))
        self.net = net.eval().to(dtype=self.dtype)
        self.graph = None
        if cuda:
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), dtype=torch.uint8,
                                          device=self.device)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._class_indices(self.single)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.single_result = self._class_indices(self.single)
        return self

    def _class_indices(self, raw):
        x = ((raw.float() - self.mean) * self.scale).to(self.dtype)
        x = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        a, b = self.net(x).float().chunk(2)
        return (a + b).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X).reshape(-1, 32, 32, 3)
        indices = torch.empty(len(images), dtype=torch.long, device=self.device)
        for start in range(0, len(images), 128):
            raw = torch.as_tensor(np.ascontiguousarray(images[start:start + 128]),
                                  device=self.device)
            for offset, single in enumerate(raw.split(1)):
                if self.graph is not None:
                    self.single.copy_(single)
                    self.graph.replay()
                    prediction = self.single_result
                else:
                    prediction = self._class_indices(single)
                i = start + offset
                indices[i:i + 1].copy_(prediction)
        return self.classes[indices.cpu().numpy()]
