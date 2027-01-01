import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Stage(nn.Module):
    def __init__(self, inputs, width, extra):
        super().__init__()
        self.down = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.extra = None
        if extra:
            self.extra = nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.GELU(),
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
            )
            nn.init.zeros_(self.extra[-1].weight)

    def forward(self, x):
        x = F.gelu(self.bn1(F.max_pool2d(self.down(x), 2)))
        x = F.gelu(self.bn2(self.conv(x)))
        if self.extra is not None:
            x = F.gelu(x + self.extra(x))
        return x


class _Net(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, bias=True)
        self.blocks = nn.Sequential(
            _Stage(24, 64, False),
            _Stage(64, 192, True),
            _Stage(192, 320, False),
        )
        self.head = nn.Linear(320, classes, bias=False)

    def forward(self, x):
        x = self.blocks(F.gelu(self.stem(x)))
        return self.head(x.amax(dim=(2, 3)))


class Classifier:
    def _batch(self, padded, indices, strength):
        n = indices.numel()
        device = indices.device
        axis = self.axis
        offsets = torch.randint(9, (2, n, 1, 1), device=device)
        flip = torch.rand(n, 1, 1, device=device) < 0.5
        rows = offsets[0] + axis.view(1, 32, 1)
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        x = padded[indices[:, None, None], rows, cols].float()
        x = (x - self.mean) * self.inv_std
        gain = 1 + (torch.rand(n, 1, 1, 3, device=device) - 0.5) * 0.28
        shift = (torch.rand(n, 1, 1, 3, device=device) - 0.5) * 0.25
        x = x * gain + shift
        centers = torch.randint(32, (2, n, 1, 1), device=device)
        radius = 3 if strength < 0.1 else 6
        row_mask = (axis.view(1, 32, 1) - centers[0]).abs() < radius
        col_mask = (axis - centers[1]).abs() < radius
        x.masked_fill_((row_mask & col_mask).unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.graph = None
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1),
                                         return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        n = len(targets)
        self.axis = torch.arange(32, device=self.device)
        sample_order = torch.randperm(n, device=self.device)[:1024]
        sample = images[sample_order].float()
        self.mean = sample.mean(dim=(0, 1, 2))
        self.inv_std = sample.std(dim=(0, 1, 2), unbiased=False).clamp_min(1).reciprocal()
        sample = ((sample - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        patches = F.unfold(sample, kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        cov = patches.T @ patches / len(patches)
        values, vectors = torch.linalg.eigh(cov)
        filters = (vectors.T * (values.clamp_min(0) + 0.01).rsqrt()[:, None])
        filters = torch.cat([filters, -filters]).reshape(24, 3, 2, 2)
        del sample, patches

        net = _Net(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        with torch.no_grad():
            net.stem.weight.copy_(filters)
            net.stem.bias.zero_()
        net.stem.weight.requires_grad_(False)
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4),
                       mode="reflect").permute(0, 2, 3, 1).contiguous()
        del images

        batch = 256
        decay = [p for p in net.parameters() if p.requires_grad and p.ndim > 1]
        biases = [p for p in net.parameters() if p.requires_grad and p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": decay, "weight_decay": 0.0005}, {"params": biases}],
            lr=0.12, momentum=0.9, nesterov=True, foreach=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=1024)
        steps = math.ceil(n / batch)
        budget = 4140.0
        epoch_cost = None
        completed = 0
        avg = None
        net.train()
        for epoch in range(140):
            epoch_start = time.monotonic()
            if epoch_cost is None:
                planned = 140
            else:
                remaining = max(0.0, budget - (epoch_start - start))
                planned = min(140, epoch + max(1, int(remaining / epoch_cost)))
            order = torch.randperm(n, device=self.device)
            for j, indices in enumerate(order.split(batch)):
                if j % 8 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() - start >= budget:
                        break
                progress = (epoch + j / steps) / planned
                warm = min(1.0, (completed + 1) / (steps * min(4, planned * 0.08)))
                cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
                lr = 0.12 * warm * (0.008 + 0.992 * cosine)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                x = self._batch(padded, indices, progress)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=cuda):
                    logits = net(x)
                    loss = F.cross_entropy(logits, targets[indices], label_smoothing=0.06)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                completed += 1
                if completed % 5 == 0:
                    with torch.no_grad():
                        params = [p.detach() for p in net.parameters()]
                        if avg is None:
                            avg = [p.clone() for p in params]
                        else:
                            fraction = 1 - math.exp(-5 / min(completed / 4, steps * 0.9))
                            torch._foreach_lerp_(avg, params, fraction)
            if cuda:
                torch.cuda.synchronize()
            now = time.monotonic()
            duration = now - epoch_start
            epoch_cost = duration if epoch_cost is None else 0.7 * epoch_cost + 0.3 * duration
            if now - start >= budget or epoch + 1 >= planned:
                break

        with torch.no_grad():
            if avg is not None:
                for param, value in zip(net.parameters(), avg):
                    param.copy_(value)
        self.net = net.eval()
        self.dtype = torch.float16 if cuda else torch.float32
        self.net.to(dtype=self.dtype)
        del padded, optimizer, avg, scaler
        if cuda:
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), dtype=torch.uint8,
                                          device=self.device)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._infer(self.single)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.single_result = self._infer(self.single)
                torch.cuda.synchronize()
        return self

    def _infer(self, raw):
        x = ((raw.float() - self.mean) * self.inv_std).to(self.dtype)
        x = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        logits = self.net(x).float()
        first, flipped = logits.chunk(2)
        return (first + flipped).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        raw = np.ascontiguousarray(X)
        if raw.ndim == 3:
            raw = raw[None]
        if len(raw) == 1 and self.graph is not None:
            self.single.copy_(torch.from_numpy(raw), non_blocking=True)
            self.graph.replay()
            return self.classes[self.single_result.cpu().numpy()]
        result = np.empty(len(raw), dtype=self.classes.dtype)
        for i in range(0, len(raw), 128):
            x = torch.as_tensor(raw[i:i + 128], device=self.device)
            result[i:i + len(x)] = self.classes[self._infer(x).cpu().numpy()]
        return result
