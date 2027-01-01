import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride, attention):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.gate = None
        if attention:
            hidden = max(24, cout // 8)
            self.gate = nn.Sequential(
                nn.Linear(cout, hidden), nn.SiLU(), nn.Linear(hidden, cout)
            )
            nn.init.zeros_(self.gate[-1].bias)
            nn.init.zeros_(self.gate[-1].weight)

    def forward(self, x):
        h = F.relu(self.norm1(x), inplace=True)
        skip = x if self.shortcut is None else self.shortcut(h)
        h = self.conv1(h)
        h = self.conv2(F.relu(self.norm2(h), inplace=True))
        if self.gate is not None:
            scale = self.gate(h.mean((2, 3))).sigmoid() * 2
            h = h * scale[:, :, None, None]
        return h + skip


class _Model(nn.Module):
    def __init__(self, nclasses):
        super().__init__()
        self.stem = nn.Conv2d(3, 48, 3, padding=1, bias=False)
        blocks = []
        cin = 48
        for stage, (width, depth) in enumerate(((64, 2), (128, 3), (256, 3), (384, 2))):
            for i in range(depth):
                stride = 2 if stage > 0 and i == 0 else 1
                blocks.append(_Residual(cin, width, stride, stage >= 2))
                cin = width
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, nclasses)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = F.relu(self.norm(x), inplace=True)
        return self.head(x.mean((2, 3)))


class Classifier:
    def _normalize(self, images):
        return (images.to(self.dtype) - self.mean) * self.inv_std

    def _augment(self, padded, index, rng):
        n = index.numel()
        offset = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offset[0] + self.axis[:, None]
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offset[1] + torch.where(flip, 31 - self.axis, self.axis)
        x = self._normalize(padded[index[:, None, None], rows, cols])

        if rng.random() < 0.25:
            angle = torch.empty(n, device=self.device).uniform_(-0.23, 0.23)
            scale = torch.empty_like(angle).uniform_(0.90, 1.10)
            c, s = angle.cos() * scale, angle.sin() * scale
            zero = torch.zeros_like(c)
            matrix = torch.stack((c, -s, zero, s, c, zero), dim=1).reshape(n, 2, 3)
            grid = F.affine_grid(matrix, (n, 3, 32, 32), align_corners=False)
            warped = F.grid_sample(
                x.permute(0, 3, 1, 2).float(), grid,
                padding_mode="reflection", align_corners=False
            )
            x = warped.permute(0, 2, 3, 1).contiguous().to(self.dtype)

        gain = torch.empty((n, 1, 1, 3), device=self.device, dtype=self.dtype)
        bias = torch.empty_like(gain)
        x = x * gain.uniform_(0.78, 1.22) + bias.uniform_(-0.24, 0.24)
        if rng.random() < 0.25:
            gray = x.mean(dim=3, keepdim=True)
            saturation = torch.empty_like(gain[..., :1]).uniform_(0.25, 1.65)
            x = gray + (x - gray) * saturation

        choice = rng.random()
        lam = 1.0
        if choice < 0.40:
            side = max(1, round(32 * math.sqrt(rng.uniform(0.06, 0.80))))
            top, left = rng.integers(0, 33 - side, size=2)
            patch = x[:, top:top + side, left:left + side]
            patch.copy_(patch.roll(1, 0))
            lam = 1.0 - side * side / 1024
        elif choice < 0.50:
            lam = float(rng.beta(0.25, 0.25))
            x.lerp_(x.roll(1, 0), 1 - lam)
        else:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            radius = int(rng.integers(4, 8))
            mask = ((self.axis[:, None] - centers[0]).abs() < radius) & (
                (self.axis - centers[1]).abs() < radius
            )
            x.masked_fill_(mask.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), lam

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if cuda else "cpu")
        self.dtype = torch.bfloat16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.classes, target = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(target, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        padded = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del raw
        self.axis = torch.arange(32, device=self.device)
        self.mean = torch.tensor([129.3, 124.1, 112.4], device=self.device, dtype=self.dtype)
        self.inv_std = torch.tensor(
            [1 / 68.2, 1 / 65.4, 1 / 70.4], device=self.device, dtype=self.dtype
        )
        model = _Model(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema = _Model(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        optimizer = torch.optim.SGD(
            [
                {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": 0.0005},
                {"params": [p for p in model.parameters() if p.ndim == 1]},
            ],
            lr=0.1, momentum=0.9, nesterov=True, fused=cuda
        )
        live = [p.detach() for p in model.parameters()]
        average = list(ema.parameters())
        live_stats = [b for b in model.buffers() if b.is_floating_point()]
        avg_stats = [b for b in ema.buffers() if b.is_floating_point()]

        batch = 256 if cuda else 64
        steps = math.ceil(len(labels) / batch)
        max_epochs = 240
        deadline = started + 4135
        train_start = time.monotonic()
        updates = 0
        stop = False
        for epoch in range(max_epochs):
            order = torch.randperm(len(labels), device=self.device)
            for j, index in enumerate(order.split(batch)):
                if j % 8 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= deadline:
                        stop = True
                        break
                    progress = max(
                        (epoch + j / steps) / max_epochs,
                        (now - train_start) / max(1.0, deadline - train_start)
                    )
                    warm = min(1.0, max((epoch + (j + 1) / steps) / 4, progress / 0.04))
                    lr = 0.10 * batch / 128 * (0.06 + 0.94 * warm)
                    lr *= 0.005 + 0.995 * (1 + math.cos(math.pi * progress)) / 2
                    for group in optimizer.param_groups:
                        group["lr"] = lr

                x, lam = self._augment(padded, index, rng)
                y = labels[index]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = model(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                    if lam != 1.0:
                        mixed = F.cross_entropy(logits, y.roll(1), label_smoothing=0.035)
                        loss = lam * loss + (1 - lam) * mixed
                loss.backward()
                optimizer.step()

                if (j + 1) % 8 == 0 or j + 1 == steps:
                    updates += 1
                    alpha = max(1.0 / updates, 1 - math.exp(-8 / (1.6 * steps)))
                    with torch.no_grad():
                        torch._foreach_lerp_(average, live, alpha)
                        torch._foreach_lerp_(avg_stats, live_stats, alpha)
            if stop:
                break

        del padded, optimizer, model, live, live_stats
        self.net = ema.eval().to(dtype=self.dtype)
        self.graph = None
        if cuda:
            with torch.inference_mode():
                self.input_buffer = torch.zeros(
                    (1, 32, 32, 3), device=self.device, dtype=torch.uint8
                )
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._infer(self.input_buffer)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.output_buffer = self._infer(self.input_buffer)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, raw):
        x = self._normalize(raw).permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = [x, x.flip((3,))]
        for top, left in ((0, 0), (4, 4), (0, 4), (4, 0)):
            crop = padded[:, :, top:top + 32, left:left + 32]
            views.extend((crop, crop.flip((3,))))
        inputs = torch.cat(views, dim=0).contiguous(memory_format=torch.channels_last)
        logits = self.net(inputs).float().reshape(10, len(raw), -1)
        scores = logits[:2].mean(0) + logits[2:].mean(0)
        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        array = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if not len(array):
            return self.classes[:0].copy()
        inputs = torch.from_numpy(np.ascontiguousarray(array))
        if self.graph is None:
            result = torch.cat([self._infer(row) for row in inputs.split(1)])
        elif len(inputs) == 1:
            self.input_buffer.copy_(inputs)
            self.graph.replay()
            result = self.output_buffer
        else:
            inputs = inputs.to(self.device)
            result = torch.empty(len(inputs), device=self.device, dtype=torch.long)
            for i in range(len(inputs)):
                self.input_buffer.copy_(inputs[i:i + 1])
                self.graph.replay()
                result[i:i + 1].copy_(self.output_buffer)
        return self.classes[result.cpu().numpy()]
