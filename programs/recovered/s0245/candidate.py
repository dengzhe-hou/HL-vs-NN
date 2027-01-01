import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Stage(nn.Module):
    def __init__(self, inputs, width, residual):
        super().__init__()
        self.conv = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(width)
        self.refine = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(approximate="tanh"),
        )
        self.residual = residual

    def forward(self, x):
        x = F.max_pool2d(self.conv(x), 2)
        x = F.gelu(self.norm(x), approximate="tanh")
        y = self.refine(x)
        return x + y if self.residual else y


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.layers = nn.Sequential(
            _Stage(24, 64, False),
            _Stage(64, 192, True),
            _Stage(192, 320, True),
        )
        self.head = nn.Linear(320, classes, bias=False)

    def forward(self, x):
        x = F.gelu(self.stem(x), approximate="tanh")
        x = self.layers(x)
        x = 0.5 * (x.amax(dim=(2, 3)) + x.mean(dim=(2, 3)))
        return self.head(x)


class Classifier:
    def _augment(self, indices):
        n = indices.numel()
        shape = (n, 1, 1)
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand(shape, device=self.device) < 0.5
        rows = offsets[0] + self.axis[:, None]
        cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        x = self.padded[indices[:, None, None], rows, cols]
        center = torch.randint(32, (2, n, 1, 1), device=self.device)
        hole = ((self.axis[:, None] - center[0]).abs() < 5) & (
            (self.axis - center[1]).abs() < 5
        )
        gain = torch.rand((n, 1, 1, 3), device=self.device, dtype=x.dtype)
        x = x * (0.85 + 0.3 * gain)
        return x.masked_fill(hole[..., None], 0).permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        self.graph = None
        self.dtype = torch.float16 if gpu else torch.float32
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1),
                                         return_inverse=True)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        n = len(images)
        sample = images[::max(1, n // 2048)].float().div_(255)
        self.mean = sample.mean((0, 1, 2))
        self.inv_std = sample.std((0, 1, 2), unbiased=False).clamp_min_(0.01).reciprocal_()
        sample = ((sample[:512] - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        patches = F.unfold(sample, kernel_size=2, stride=2).transpose(1, 2).reshape(-1, 12)
        cov = patches.T @ patches / len(patches)
        values, vectors = torch.linalg.eigh(cov)
        filters = (vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None])
        self.net = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        with torch.no_grad():
            self.net.stem.weight.copy_(torch.cat((filters, -filters)).reshape(24, 3, 2, 2))
            self.net.stem.bias.zero_()
        self.net.stem.weight.requires_grad_(False)
        self.padded = torch.empty((n, 40, 40, 3), device=self.device, dtype=self.dtype)
        for left in range(0, n, 512):
            x = (images[left:left + 512].float() / 255 - self.mean) * self.inv_std
            x = F.pad(x.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
            self.padded[left:left + 512].copy_(x.permute(0, 2, 3, 1))
        del images, sample, patches, x
        self.axis = torch.arange(32, device=self.device)
        batch = min(n, 256)
        steps = math.ceil(n / batch)
        weights = [p for p in self.net.parameters() if p.requires_grad and p.ndim > 1]
        biases = [p for p in self.net.parameters() if p.requires_grad and p.ndim == 1]
        params = weights + biases
        optimizer = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.0005}, {"params": biases}],
            lr=0.1, momentum=0.9, nesterov=True, fused=gpu,
        )
        averages = [p.detach().clone() for p in params]
        step = 0
        training_start = time.monotonic()
        budget = max(1.0, start + 4140 - training_start)
        finished = False
        while not finished:
            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch):
                if step % 8 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - training_start
                    progress = max(step / (140 * steps), elapsed / budget)
                    if progress >= 1:
                        finished = True
                        break
                    if progress < 0.04:
                        factor = 0.05 + 0.95 * progress / 0.04
                    else:
                        factor = 0.006 + 0.994 * (1 + math.cos(
                            math.pi * (progress - 0.04) / 0.96
                        )) / 2
                    for group in optimizer.param_groups:
                        group["lr"] = 0.14 * (batch / 256) ** 0.5 * factor
                x = self._augment(idx)
                y = targets[idx]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = self.net(x.float() if not gpu else x)
                    loss = F.cross_entropy(logits.float(), y, label_smoothing=0.04)
                loss.backward()
                optimizer.step()
                step += 1
                if step % 8 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(averages, params, min(1.0, max(
                            8 / step, 1 - math.exp(-8 / max(1, 2 * steps))
                        )))
        with torch.no_grad():
            for param, avg in zip(params, averages):
                param.copy_(avg)
            self.net.to(dtype=self.dtype)
            for module in self.net.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.reset_running_stats()
                    module.momentum = None
            for idx in torch.randperm(n, device=self.device)[:8192].split(batch):
                x = self.padded[idx, 4:36, 4:36].permute(0, 3, 1, 2)
                self.net(x.contiguous(memory_format=torch.channels_last))
        self.net.eval()
        del self.padded
        if gpu:
            with torch.inference_mode():
                self.single_input = torch.zeros((1, 32, 32, 3), device=self.device,
                                                dtype=torch.uint8)
                for _ in range(3):
                    self._classify(self.single_input)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self.single_output = self._classify(self.single_input)
                self.graph = graph
        return self

    def _classify(self, images):
        x = ((images.float() / 255 - self.mean) * self.inv_std).to(self.dtype)
        x = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        original, mirror = self.net(x).float().chunk(2)
        return (original + mirror).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        images = torch.as_tensor(np.ascontiguousarray(X))
        if len(images) == 0:
            return self.classes[:0].copy()
        if len(images) == 1 and self.graph is not None:
            self.single_input.copy_(images)
            self.graph.replay()
            return self.classes[self.single_output.cpu().numpy()]

        indices = torch.empty(len(images), dtype=torch.long, device=self.device)
        for start in range(0, len(images), 128):
            chunk = images[start:start + 128].to(self.device)
            for offset, image in enumerate(chunk):
                single = image.unsqueeze(0)
                if self.graph is None:
                    output = self._classify(single)
                else:
                    self.single_input.copy_(single)
                    self.graph.replay()
                    output = self.single_output
                index = start + offset
                indices[index:index + 1].copy_(output)
        return self.classes[indices.cpu().numpy()]
