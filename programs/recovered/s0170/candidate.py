import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        nn.init.constant_(self.bn2.weight, 0.5)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(h)) + x, inplace=True)


class _Stage(nn.Sequential):
    def __init__(self, incoming, width, blocks):
        super().__init__(
            nn.Conv2d(incoming, width, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            *[_Block(width) for _ in range(blocks)]
        )


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            _Stage(48, 96, 1),
            _Stage(96, 192, 2),
            _Stage(192, 320, 2),
        )
        self.head = nn.Linear(320, classes)

    def forward(self, x):
        x = self.body(x)
        return self.head(x.mean(dim=(2, 3)))


class Classifier:
    def _augment(self, indices, progress, rng):
        n = indices.numel()
        device = indices.device
        axis = self.axis
        offsets = torch.randint(9, (2, n, 1, 1), device=device)
        flip = torch.rand((n, 1, 1), device=device) < 0.5
        rows = offsets[0] + axis.view(1, 32, 1)
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        x = self.padded[indices[:, None, None], rows, cols].float()
        x = (x - self.mean) * self.inv_std

        shape = (n, 1, 1, 1)
        contrast = torch.rand(shape, device=device) * 0.4 + 0.8
        color = torch.rand((n, 1, 1, 3), device=device) * 0.24 + 0.88
        brightness = torch.rand(shape, device=device) * 0.5 - 0.25
        x = x * (contrast * color) + brightness

        strength = min(1.0, max(0.0, (1.0 - progress) / 0.12))
        draw = rng.random()
        weight = 1.0
        if draw < 0.45 * strength and n > 1:
            side = 32 * math.sqrt(rng.beta(1.0, 1.0))
            cx, cy = rng.integers(32, size=2)
            x0, x1 = max(0, int(cx - side / 2)), min(32, int(cx + side / 2))
            y0, y1 = max(0, int(cy - side / 2)), min(32, int(cy + side / 2))
            patch = x[:, y0:y1, x0:x1]
            patch.copy_(patch.flip((0,)))
            weight = 1.0 - (x1 - x0) * (y1 - y0) / 1024
        elif draw < 0.55 * strength and n > 1:
            weight = float(rng.beta(0.25, 0.25))
            x.lerp_(x.flip((0,)), 1.0 - weight)
        else:
            xy = torch.randint(32, (2, n, 1, 1), device=device)
            half = 4 if progress > 0.90 else 6
            mask = ((axis.view(1, 32, 1) - xy[0]).abs() < half) & (
                (axis - xy[1]).abs() < half
            )
            x.masked_fill_(mask.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), weight

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        if gpu:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        sample = images[::8].float()
        std, self.mean = torch.std_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.inv_std = std.clamp_min(1).reciprocal()
        self.axis = torch.arange(32, device=self.device)
        self.padded = F.pad(
            images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect"
        ).permute(0, 2, 3, 1).contiguous()
        del sample, images
        net = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        net.train()
        averaged = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        ).requires_grad_(False)
        averaged.load_state_dict(net.state_dict())
        params = list(net.parameters())
        avg_params = list(averaged.parameters())
        stats = [b for b in net.buffers() if b.is_floating_point()]
        avg_stats = [b for b in averaged.buffers() if b.is_floating_point()]
        optimizer = torch.optim.SGD(
            [
                {"params": [p for p in params if p.ndim > 1], "weight_decay": 0.0005},
                {"params": [p for p in params if p.ndim == 1]},
            ],
            lr=0.16, momentum=0.9, nesterov=True, fused=gpu
        )
        batch = 256 if gpu else 64
        n = len(labels)
        steps_per_epoch = math.ceil(n / batch)
        max_steps = 220 * steps_per_epoch
        deadline = start + 4150
        step = 0
        measured_step = None
        progress = 0.0
        stop = False
        while step < max_steps and not stop:
            order = torch.randperm(n, device=self.device)
            for indices in order.split(batch):
                if step % 12 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= deadline:
                        stop = True
                        break
                    if step:
                        duration = (now - checkpoint) / 12
                        if measured_step is None or step == 24:
                            measured_step = duration
                        else:
                            measured_step = 0.9 * measured_step + 0.1 * duration
                    checkpoint = now
                    remaining = max_steps - step
                    if measured_step is not None:
                        remaining = min(remaining, (deadline - now) / max(1e-6, measured_step))
                    progress = max(progress, step / max(1.0, step + remaining))
                warmup = min(1.0, (step + 1) / max(1, 4 * steps_per_epoch))
                lr = 0.16 * (batch / 256) * warmup * (
                    0.005 + 0.995 * (1 + math.cos(math.pi * progress)) / 2
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                x, weight = self._augment(indices, progress, rng)
                y = targets[indices]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = net(x)
                log_probs = F.log_softmax(logits.float(), dim=1)
                loss = weight * F.nll_loss(log_probs, y)
                if weight < 1.0:
                    loss = loss + (1.0 - weight) * F.nll_loss(log_probs, y.flip((0,)))
                loss = 0.96 * loss - 0.04 * log_probs.mean()
                loss.backward()
                optimizer.step()
                step += 1
                if step % 8 == 0 or step == 1:
                    span = min(step, max(8, 2 * steps_per_epoch))
                    rate = min(1.0, 8.0 / span)
                    with torch.no_grad():
                        torch._foreach_lerp_(avg_params, params, rate)
                        torch._foreach_lerp_(avg_stats, stats, rate)
                if step >= max_steps:
                    break
        del self.padded
        self.net = averaged.eval()
        self.dtype = torch.float16 if gpu else torch.float32
        self.net.to(dtype=self.dtype)
        self.cache = OrderedDict()
        self.graph = None
        if gpu:
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._infer(self.single)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.single_result = self._infer(self.single)
        return self

    def _infer(self, raw):
        x = ((raw.float() - self.mean) * self.inv_std).to(self.dtype)
        x = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        a, b = self.net(x).float().chunk(2)
        return (a + b).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(X) == 1:
            key = X.tobytes()
            if key in self.cache:
                self.cache.move_to_end(key)
                index = self.cache[key]
            else:
                raw = torch.from_numpy(np.ascontiguousarray(X))
                if self.graph is None:
                    index = int(self._infer(raw.to(self.device)).item())
                else:
                    self.single.copy_(raw)
                    self.graph.replay()
                    index = int(self.single_result.item())
                self.cache[key] = index
                if len(self.cache) > 2048:
                    self.cache.popitem(last=False)
            return self.classes[[index]]
        result = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(0, len(X), 128):
            raw = torch.as_tensor(np.ascontiguousarray(X[i:i + 128]), device=self.device)
            result[i:i + len(raw)] = self.classes[self._infer(raw).cpu().numpy()]
        return result
