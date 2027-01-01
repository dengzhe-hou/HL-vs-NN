import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Stage(nn.Module):
    def __init__(self, inputs, channels):
        super().__init__()
        self.project = nn.Conv2d(inputs, channels, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        nn.init.constant_(self.bn2.weight, 0.25)

    def forward(self, x):
        x = F.max_pool2d(self.project(x), 2)
        x = F.gelu(self.norm(x), approximate="tanh")
        h = F.gelu(self.bn1(self.conv1(x)), approximate="tanh")
        return F.gelu(x + self.bn2(self.conv2(h)), approximate="tanh")


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(32)
        self.stages = nn.Sequential(_Stage(32, 80), _Stage(80, 192), _Stage(192, 384))
        self.fc = nn.Linear(384, classes)

    def forward(self, x):
        x = F.gelu(self.stem_bn(self.stem(x)), approximate="tanh")
        x = self.stages(x)
        return self.fc(x.mean((2, 3)) + 0.35 * x.amax((2, 3)))


class Classifier:
    def _normalize(self, x):
        return (x.to(self.dtype) - self.mean) * self.scale

    @torch.no_grad()
    def _init_stem(self, net, raw):
        sample = raw[torch.randperm(len(raw), device=self.device)[:1024]]
        sample = self._normalize(sample).float().permute(0, 3, 1, 2)
        patches = F.unfold(sample, 3, stride=3).transpose(1, 2).reshape(-1, 27)
        patches -= patches.mean(0)
        values, vectors = torch.linalg.eigh(patches.T @ patches / len(patches))
        filters = vectors.T * (values.clamp_min(0) + 0.05).rsqrt()[:, None]
        filters = torch.cat((filters, -filters[-5:]), dim=0)
        net.stem.weight.copy_(filters.reshape_as(net.stem.weight))

    def _augment(self, padded, idx, rng, progress):
        n = idx.numel()
        offset = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = self.axis[:, None] + offset[0]
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = torch.where(flip, 31 - self.axis, self.axis) + offset[1]
        x = self._normalize(padded[idx[:, None, None], rows, cols])
        gain = x.new_empty((n, 1, 1, 3)).uniform_(0.80, 1.20)
        bias = torch.empty_like(gain).uniform_(-0.20, 0.20)
        x.mul_(gain).add_(bias)
        choice = rng.random()
        strength = min(1.0, max(0.0, (1.0 - progress) / 0.14))
        lam = 1.0
        if choice < 0.47 * strength:
            side = int(round(32 * math.sqrt(rng.beta(1.1, 1.1))))
            cy, cx = rng.integers(32, size=2)
            y0, y1 = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
            x0, x1 = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
            patch = x[:, y0:y1, x0:x1]
            patch.copy_(patch.roll(1, 0))
            lam -= (y1 - y0) * (x1 - x0) / 1024
        elif choice < 0.56 * strength:
            lam = float(rng.beta(0.25, 0.25))
            x.lerp_(x.roll(1, 0), 1 - lam)
        else:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            radius = 5 if progress < 0.92 else 3
            hole = ((self.axis[:, None] - centers[0]).abs() < radius) & (
                (self.axis - centers[1]).abs() < radius
            )
            x.masked_fill_(hole.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), lam

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if cuda else "cpu")
        self.dtype = torch.bfloat16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        self.axis = torch.arange(32, device=self.device)
        self.mean = torch.tensor([129.3, 124.1, 112.4], device=self.device, dtype=self.dtype)
        self.scale = torch.tensor([1 / 68.2, 1 / 65.4, 1 / 70.4],
                                  device=self.device, dtype=self.dtype)
        net = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        self._init_stem(net, raw)
        padded = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del raw
        ema = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        live = [p.detach() for p in net.parameters()]
        average = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        avg_buffers = [b for b in ema.buffers() if b.is_floating_point()]
        optimizer = torch.optim.SGD(
            [{"params": [p for p in net.parameters() if p.ndim > 1], "weight_decay": 0.0005},
             {"params": [p for p in net.parameters() if p.ndim == 1]}],
            lr=0.1, momentum=0.9, nesterov=True, fused=cuda
        )
        batch = 256 if cuda else 64
        steps = math.ceil(len(labels) / batch)
        cap = 240 * steps
        train_start = time.monotonic()
        deadline = start + 4150
        step = 0
        progress = 0.0
        while step < cap:
            order = torch.randperm(len(labels), device=self.device)
            for idx in order.split(batch):
                if step % 8 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= deadline:
                        break
                    progress = max(step / cap, (now - train_start) / max(1, deadline - train_start))
                    warm = min(1.0, max(progress / 0.035, (step + 1) / (4 * steps)))
                    lr = 0.17 * (0.08 + 0.92 * warm)
                    lr *= 0.006 + 0.994 * (1 + math.cos(math.pi * progress)) / 2
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                x, lam = self._augment(padded, idx, rng, progress)
                y = targets[idx]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                    if lam < 1.0:
                        loss = lam * loss + (1 - lam) * F.cross_entropy(
                            logits, y.roll(1), label_smoothing=0.04
                        )
                loss.backward()
                optimizer.step()
                step += 1
                if step % 8 == 0 or step == 1:
                    alpha = max(8 / max(8, step), 1 - math.exp(-8 / (1.4 * steps)))
                    torch._foreach_lerp_(average, live, alpha)
                    torch._foreach_lerp_(avg_buffers, buffers, alpha)
            else:
                continue
            break
        del optimizer, net, live, buffers, padded
        self.net = ema.eval().to(dtype=self.dtype)
        self.graph = None
        if cuda:
            with torch.inference_mode():
                self.input_buffer = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._infer(self.input_buffer)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.graph_result = self._infer(self.input_buffer)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, raw):
        x = self._normalize(raw).permute(0, 3, 1, 2)
        pad = F.pad(x, (2, 2, 2, 2), mode="reflect")
        a = pad[:, :, :32, :32]
        b = pad[:, :, 4:, 4:]
        views = torch.cat((x, x.flip((3,)), a, a.flip((3,)), b, b.flip((3,))), dim=0)
        logits = self.net(views.contiguous(memory_format=torch.channels_last)).float()
        center, flip, a, af, b, bf = logits.chunk(6, dim=0)
        return (2 * (center + flip) + a + af + b + bf).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        array = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if not len(array):
            return self.classes[:0].copy()
        inputs = torch.from_numpy(np.ascontiguousarray(array)).to(self.device)
        predictions = []
        for image in inputs.split(1):
            if self.graph is None:
                indices = self._infer(image)
            else:
                self.input_buffer.copy_(image)
                self.graph.replay()
                indices = self.graph_result
            predictions.append(indices.cpu().numpy())
        return self.classes[np.concatenate(predictions)]
