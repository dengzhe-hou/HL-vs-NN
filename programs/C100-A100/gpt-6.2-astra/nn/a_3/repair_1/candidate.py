import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride, gated):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.skip = None
        if cin != cout or stride != 1:
            self.skip = nn.Conv2d(cin, cout, 1, stride, bias=False)
        self.gate = None
        if gated:
            hidden = max(16, cout // 8)
            self.gate = nn.Sequential(
                nn.Linear(cout, hidden), nn.ReLU(inplace=True),
                nn.Linear(hidden, cout), nn.Sigmoid()
            )
            nn.init.zeros_(self.gate[2].weight)
            nn.init.zeros_(self.gate[2].bias)

    def forward(self, x):
        h = F.relu(self.bn1(x), inplace=True)
        shortcut = x if self.skip is None else self.skip(h)
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h), inplace=True))
        if self.gate is not None:
            scale = self.gate(h.mean((2, 3))) * 2
            h = h * scale[:, :, None, None]
        return shortcut + h


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        layers = []
        cin = 64
        for stage, (cout, depth) in enumerate(((64, 2), (128, 3), (256, 3), (384, 2))):
            for i in range(depth):
                stride = 2 if stage and i == 0 else 1
                layers.append(_Residual(cin, cout, stride, stage >= 2))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.head(F.relu(self.bn(x), inplace=True).mean((2, 3)))


class Classifier:
    def _normalize(self, x):
        return (x.to(self.dtype) - self.mean) * self.inv_std

    def _augment(self, padded, ids, rng, progress):
        n = ids.numel()
        shape = (n, 1, 1)
        row = self.axis.view(1, 32, 1)
        col = self.axis.view(1, 1, 32)
        flip = torch.rand(shape, device=self.device) < 0.5
        col = torch.where(flip, 31 - col, col)
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        geom = rng.random()
        if geom < 0.24:
            magnitude = torch.empty(shape, device=self.device).uniform_(-0.27, 0.27)
            if geom < 0.08:
                row = row + ((col - 15.5) * magnitude).round().long()
            elif geom < 0.16:
                col = col + ((row - 15.5) * magnitude).round().long()
            else:
                c, s = magnitude.cos(), magnitude.sin()
                dy, dx = row - 15.5, col - 15.5
                row = (c * dy - s * dx + 15.5).round().long()
                col = (s * dy + c * dx + 15.5).round().long()
        row = (row + offsets[0]).clamp_(0, 39)
        col = (col + offsets[1]).clamp_(0, 39)
        pixels = padded[ids[:, None, None], row, col]
        color = rng.random()
        if color < 0.08:
            threshold = int(rng.integers(128, 241))
            pixels = torch.where(pixels >= threshold, 255 - pixels, pixels)
        elif color < 0.16:
            pixels = pixels.bitwise_and(int(rng.choice([224, 240, 248])))
        x = self._normalize(pixels)
        gain = torch.empty((n, 1, 1, 3), device=self.device, dtype=self.dtype)
        bias = torch.empty_like(gain)
        x = x * gain.uniform_(0.80, 1.20) + bias.uniform_(-0.22, 0.22)
        if 0.16 <= color < 0.34:
            sat = torch.empty((n, 1, 1, 1), device=self.device, dtype=self.dtype)
            x = torch.lerp(x.mean(-1, keepdim=True), x, sat.uniform_(0.15, 1.6))

        mix = rng.random()
        strength = min(1.0, max(0.25, (1 - progress) / 0.12))
        lam = 1.0
        if n > 1 and mix < 0.50 * strength:
            side = round(32 * math.sqrt(rng.uniform(0.04, 0.95)))
            cy, cx = rng.integers(32, size=2)
            y0, y1 = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
            x0, x1 = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
            patch = x[:, y0:y1, x0:x1]
            patch.copy_(patch.roll(1, 0))
            lam -= (y1 - y0) * (x1 - x0) / 1024
        elif n > 1 and mix < 0.60 * strength:
            lam = float(rng.beta(0.3, 0.3))
            x.lerp_(x.roll(1, 0), 1.0 - lam)
        elif rng.random() < 0.85:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            radius = int(rng.integers(4, 9))
            mask = ((self.axis.view(1, 32, 1) - centers[0]).abs() < radius) & (
                (self.axis - centers[1]).abs() < radius
            )
            x.masked_fill_(mask.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), lam

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        mirror = torch.arange(-4, 36, device=self.device).abs()
        mirror = torch.minimum(mirror, 62 - mirror)
        padded = raw.index_select(1, mirror).index_select(2, mirror)
        self.axis = torch.arange(32, device=self.device)
        self.mean = torch.tensor([129.3, 124.1, 112.4], device=self.device, dtype=self.dtype)
        self.inv_std = torch.tensor([1 / 68.2, 1 / 65.4, 1 / 70.4],
                                    device=self.device, dtype=self.dtype)
        net = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        live = [p.detach() for p in net.parameters()]
        avg = list(ema.parameters())
        live_stats = [b for b in net.buffers() if b.is_floating_point()]
        avg_stats = [b for b in ema.buffers() if b.is_floating_point()]
        batch = 192 if cuda else 64
        steps_per_epoch = math.ceil(len(labels) / batch)
        optimizer = torch.optim.SGD(
            [{"params": [p for p in net.parameters() if p.ndim > 1], "weight_decay": 0.0005},
             {"params": [p for p in net.parameters() if p.ndim == 1]}],
            lr=0.15, momentum=0.9, nesterov=True, fused=cuda
        )
        max_epochs = 240
        train_start = time.monotonic()
        deadline = start + 4135
        step = 0
        done = False
        for epoch in range(max_epochs):
            order = torch.randperm(len(labels), device=self.device)
            for j, ids in enumerate(order.split(batch)):
                if j % 8 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= deadline:
                        done = True
                        break
                    progress = max(step / (steps_per_epoch * max_epochs),
                                   (now - train_start) / max(deadline - train_start, 1))
                    warm = min(1.0, max((step + 1) / (4 * steps_per_epoch), progress / 0.035))
                    lr = 0.10 * batch / 128 * (0.05 + 0.95 * warm)
                    lr *= 0.005 + 0.995 * (1 + math.cos(math.pi * progress)) / 2
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                x, lam = self._augment(padded, ids, rng, progress)
                y = targets[ids]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = net(x).float()
                    logp = F.log_softmax(logits, dim=1)
                    nll = F.nll_loss(logp, y)
                    if lam < 1.0:
                        nll = lam * nll + (1 - lam) * F.nll_loss(logp, y.roll(1))
                    loss = 0.97 * nll - 0.03 * logp.mean()
                loss.backward()
                optimizer.step()
                step += 1
                if step % 8 == 0 or j + 1 == steps_per_epoch:
                    alpha = min(1.0, max(8 / step, 8 / (1.5 * steps_per_epoch)))
                    torch._foreach_lerp_(avg, live, alpha)
                    torch._foreach_lerp_(avg_stats, live_stats, alpha)
            if done:
                break

        del optimizer, net, live, live_stats, padded
        self.net = ema
        with torch.no_grad():
            order = torch.randperm(len(raw), device=self.device)[:8192]
            norms = [m for m in ema.modules() if isinstance(m, nn.BatchNorm2d)]
            for j, ids in enumerate(order.split(batch)):
                if time.monotonic() > start + 4160:
                    break
                for m in norms:
                    m.momentum = 1.0 / (j + 1)
                x = self._normalize(raw[ids]).permute(0, 3, 1, 2)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    ema(x)
                if cuda and j % 8 == 7:
                    torch.cuda.synchronize()
        self.net.eval().to(dtype=self.dtype)
        self.graph = None
        if cuda:
            with torch.inference_mode():
                self.buffer = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._infer(self.buffer)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.output = self._infer(self.buffer)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, raw):
        x = self._normalize(raw).permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        crops = torch.cat((x, padded[:, :, :32, 1:33],
                           padded[:, :, 4:36, 3:35]), dim=0)
        views = torch.cat((crops, crops.flip((3,))), dim=0)
        scores = self.net(views.contiguous(memory_format=torch.channels_last)).float()
        center, upper, lower = (scores[:len(crops)] + scores[len(crops):]).chunk(3)
        return (center + 0.35 * (upper + lower)).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        array = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if not len(array):
            return self.classes[:0].copy()
        inputs = torch.from_numpy(np.ascontiguousarray(array))
        if self.graph is None:
            result = torch.cat([self._infer(image) for image in inputs.split(1)])
        elif len(inputs) == 1:
            self.buffer.copy_(inputs)
            self.graph.replay()
            result = self.output
        else:
            result = torch.empty(len(inputs), device=self.device, dtype=torch.long)
            offset = 0
            for chunk in inputs.split(32):
                for image in chunk.to(self.device).split(1):
                    self.buffer.copy_(image)
                    self.graph.replay()
                    result[offset:offset + 1].copy_(self.output)
                    offset += 1
        return self.classes[result.cpu().numpy()]
