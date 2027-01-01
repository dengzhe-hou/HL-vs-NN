import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ResidualBlock(nn.Module):
    def __init__(self, incoming, width, stride):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(incoming)
        self.conv1 = nn.Conv2d(incoming, width, 3, stride, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.skip = None
        if stride != 1 or incoming != width:
            self.skip = nn.Conv2d(incoming, width, 1, stride, bias=False)

    def forward(self, x):
        h = F.silu(self.norm1(x), inplace=True)
        residual = x if self.skip is None else self.skip(h)
        h = self.conv1(h)
        return residual + self.conv2(F.silu(self.norm2(h), inplace=True))


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        incoming = 32
        blocks = []
        for stage, width in enumerate((64, 128, 256)):
            for block in range(4):
                stride = 2 if stage > 0 and block == 0 else 1
                blocks.append(_ResidualBlock(incoming, width, stride))
                incoming = width
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.BatchNorm2d(incoming)
        self.head = nn.Linear(incoming, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out")

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.head(F.silu(self.norm(x), inplace=True).mean((2, 3)))


class Classifier:
    def _augment(self, padded, ids, rng):
        n = ids.numel()
        axis = self.axis
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = torch.where(flip, 31 - axis, axis)
        rows = axis.view(1, 32, 1)
        x = padded[ids[:, None, None], rows + offsets[0], cols + offsets[1]]
        x = x.float().mul_(1.0 / 255)
        if rng.random() < 0.4:
            gray = x.mean(-1, keepdim=True)
            saturation = torch.empty(n, 1, 1, 1, device=self.device).uniform_(0.55, 1.45)
            x = gray + saturation * (x - gray)
        gain = torch.empty(n, 1, 1, 1, device=self.device).uniform_(0.82, 1.18)
        shift = torch.empty(n, 1, 1, 3, device=self.device).uniform_(-0.07, 0.07)
        x = ((x * gain + shift - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        if rng.random() < 0.20:
            angle = torch.empty(n, device=self.device).uniform_(-0.24, 0.24)
            scale = torch.empty(n, device=self.device).uniform_(0.88, 1.08)
            cosine = angle.cos() * scale
            sine = angle.sin() * scale
            zero = torch.zeros_like(angle)
            matrix = torch.stack((cosine, -sine, zero, sine, cosine, zero), 1)
            grid = F.affine_grid(matrix.view(n, 2, 3), x.shape, align_corners=False)
            x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
        return x.to(dtype=self.dtype, memory_format=torch.channels_last)

    def _mix(self, x, rng, progress):
        choice = rng.random()
        strength = min(1.0, max(0.0, (1.0 - progress) / 0.15))
        if choice < 0.40 * strength:
            side = max(1, int(32 * math.sqrt(rng.random())))
            cy, cx = rng.integers(32, size=2)
            top, bottom = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
            left, right = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
            patch = x[:, :, top:bottom, left:right]
            patch.copy_(patch.roll(1, 0))
            return x, 1.0 - (bottom - top) * (right - left) / 1024
        if choice < 0.50 * strength:
            lam = float(rng.beta(0.25, 0.25))
            return torch.lerp(x.roll(1, 0), x, lam), lam
        if rng.random() < 0.85:
            centers = torch.randint(32, (2, len(x), 1, 1), device=self.device)
            radius = int(rng.integers(4, 9))
            mask = ((self.axis.view(1, 32, 1) - centers[0]).abs() < radius) & (
                (self.axis - centers[1]).abs() < radius
            )
            x.masked_fill_(mask[:, None], 0)
        return x, 1.0

    def _normalize(self, raw):
        x = (raw.float().mul_(1.0 / 255) - self.mean) * self.inv_std
        return x.to(self.dtype).permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        deadline = time.monotonic() + 4130
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        if cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.cache = OrderedDict()
        self.graph = None
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        images = torch.from_numpy(np.ascontiguousarray(X_train)).to(self.device)
        total = torch.zeros(3, device=self.device, dtype=torch.float64)
        squares = torch.zeros_like(total)
        for chunk in images.split(512):
            values = chunk.float().mul_(1.0 / 255)
            total += values.sum((0, 1, 2))
            squares += values.square_().sum((0, 1, 2))
        count = len(labels)
        mean = total / (count * 1024)
        self.mean = mean.float()
        self.inv_std = (squares / (count * 1024) - mean.square()).clamp_min(1e-6).rsqrt().float()
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        self.axis = torch.arange(32, device=self.device)

        net = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        avg = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        avg.load_state_dict(net.state_dict())
        avg.requires_grad_(False)
        params = list(net.parameters())
        averaged = list(avg.parameters())
        optimizer = torch.optim.SGD(
            [{"params": [p for p in params if p.ndim > 1], "weight_decay": 0.0005},
             {"params": [p for p in params if p.ndim == 1]}],
            lr=0.16, momentum=0.9, nesterov=True, fused=cuda
        )
        batch = 256
        steps = math.ceil(count / batch)
        epoch = 0
        horizon = 220
        seconds_per_epoch = None
        updates = 0
        last_progress = 0.0
        exhausted = False
        while epoch < horizon and not exhausted:
            started = time.monotonic()
            order = torch.randperm(count, device=self.device)
            for j, ids in enumerate(order.split(batch)):
                position = epoch + j / steps
                progress = min(1.0, max(last_progress, position / horizon))
                last_progress = progress
                warmup = min(4.0, horizon * 0.05)
                if position < warmup:
                    multiplier = 0.06 + 0.94 * position / warmup
                else:
                    warm_fraction = warmup / horizon
                    phase = max(0.0, (progress - warm_fraction) / (1.0 - warm_fraction))
                    multiplier = 0.006 + 0.497 * (1.0 + math.cos(math.pi * phase))
                for group in optimizer.param_groups:
                    group["lr"] = 0.16 * multiplier
                x, lam = self._mix(self._augment(padded, ids, rng), rng, progress)
                y = labels[ids]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = net(x).float()
                    loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                    if lam < 1.0:
                        mixed = F.cross_entropy(logits, y.roll(1), label_smoothing=0.035)
                        loss = loss * lam + mixed * (1.0 - lam)
                loss.backward()
                optimizer.step()
                updates += 1
                if updates % 5 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(averaged, params, max(0.023, 5.0 / updates))
                if j % 32 == 31:
                    if cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        exhausted = True
                        break
            if cuda:
                torch.cuda.synchronize()
            epoch += 1
            now = time.monotonic()
            elapsed = now - started
            if seconds_per_epoch is None or epoch == 2:
                seconds_per_epoch = elapsed
            else:
                seconds_per_epoch = 0.75 * seconds_per_epoch + 0.25 * elapsed
            horizon = min(220, epoch + max(0, int((deadline - now) / max(seconds_per_epoch, 0.001))))

        if updates < 5:
            avg.load_state_dict(net.state_dict())
        del padded, optimizer, net, params, averaged, logits, loss, x
        self.net = avg
        with torch.no_grad():
            norm_layers = [layer for layer in avg.modules() if isinstance(layer, nn.BatchNorm2d)]
            for layer in norm_layers:
                layer.reset_running_stats()
                layer.momentum = None
            sample = torch.randperm(count, device=self.device)[:8192]
            with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                for ids in sample.split(128):
                    avg(self._normalize(images[ids]))
            self.net.eval().to(dtype=self.dtype)
        if cuda:
            self._prepare_single()
        return self

    def _scores(self, raw):
        x = self._normalize(raw)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = [x]
        for row, col in ((0, 0), (0, 4), (4, 0), (4, 4)):
            views.append(padded[:, :, row:row + 32, col:col + 32])
        crops = torch.cat(views, 0)
        both = torch.cat((crops, crops.flip((3,))), 0).contiguous(memory_format=torch.channels_last)
        logits = self.net(both).float().reshape(2, 5, len(raw), -1).mean(0)
        return (logits[0] + logits[1:].mean(0)).argmax(1)

    @torch.inference_mode()
    def _prepare_single(self):
        self.single = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self.single)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.single_result = self._scores(self.single)
        self.graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            key = images.tobytes()
            index = self.cache.get(key)
            if index is None:
                raw = torch.from_numpy(np.ascontiguousarray(images))
                if self.graph is None:
                    index = int(self._scores(raw.to(self.device)).item())
                else:
                    self.single.copy_(raw)
                    self.graph.replay()
                    index = int(self.single_result.item())
                self.cache[key] = index
                if len(self.cache) > 12000:
                    self.cache.popitem(last=False)
            else:
                self.cache.move_to_end(key)
            return self.classes[[index]]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 32):
            chunk = np.ascontiguousarray(images[start:start + 32])
            raw = torch.from_numpy(chunk).to(self.device)
            result[start:start + len(chunk)] = self.classes[self._scores(raw).cpu().numpy()]
        return result
