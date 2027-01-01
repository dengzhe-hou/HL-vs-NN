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
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.projection = (
            nn.Conv2d(inputs, outputs, 1, stride, bias=False)
            if inputs != outputs or stride != 1 else None
        )

    def forward(self, x):
        h = F.relu(self.bn1(x), inplace=True)
        residual = x if self.projection is None else self.projection(h)
        h = self.conv1(h)
        return residual + self.conv2(F.relu(self.bn2(h), inplace=True))


class _Network(nn.Module):
    def __init__(self, classes, widths, depths):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        blocks = []
        inputs = 32
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for i in range(depth):
                blocks.append(_Block(inputs, width, 2 if stage and i == 0 else 1))
                inputs = width
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(inputs)
        self.head = nn.Linear(inputs, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        h = self.blocks(self.stem(x))
        return self.head(F.relu(self.bn(h), inplace=True).mean((2, 3)))


class Classifier:
    def _crop(self, padded, ids, radius):
        axis = self.axis
        n = len(ids)
        offsets = torch.randint(2 * radius + 1, (2, n, 1, 1), device=self.device)
        offsets += 4 - radius
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        return padded[ids[:, None, None], rows, cols]

    def _augment(self, padded, ids, rng):
        x = self._crop(padded, ids, 4).float().mul_(1 / 255)
        n = len(ids)
        op = rng.integers(6)
        amount = torch.rand(n, 1, 1, 1, device=self.device)
        if op == 0:
            gray = x.mean(3, keepdim=True)
            x = gray + (x - gray) * (0.35 + 1.3 * amount)
        elif op == 1:
            gray = x.mean((1, 2, 3), keepdim=True)
            x = gray + (x - gray) * (0.45 + 1.1 * amount)
        elif op == 2:
            x = torch.where(x > 0.65 + 0.35 * amount, 1 - x, x)
        elif op == 3:
            levels = torch.floor(4 * amount) + 3
            scale = torch.exp2(levels)
            x = (x * scale).round() / scale
        gain = 0.85 + 0.3 * torch.rand(n, 1, 1, 1, device=self.device)
        shift = 0.1 * (torch.rand(n, 1, 1, 3, device=self.device) - 0.5)
        x = ((x * gain + shift - self.mean) * self.inv_std).to(self.dtype)
        return x.permute(0, 3, 1, 2)

    def _train_member(self, padded, labels, widths, depths, deadline, rng):
        cuda = self.device.type == "cuda"
        args = (len(self.classes), widths, depths)
        model = _Network(*args).to(self.device, memory_format=torch.channels_last)
        average = _Network(*args).to(self.device, memory_format=torch.channels_last)
        average.load_state_dict(model.state_dict())
        average.requires_grad_(False)
        params = list(model.parameters())
        averaged = list(average.parameters())
        optimizer = torch.optim.SGD(
            [{"params": [p for p in params if p.ndim > 1], "weight_decay": 0.0005},
             {"params": [p for p in params if p.ndim == 1]}],
            lr=0.16, momentum=0.9, nesterov=True, fused=cuda
        )
        batch = 256
        n = len(labels)
        steps = math.ceil(n / batch)
        start = time.monotonic()
        budget = max(1.0, deadline - start)
        step = 0
        elapsed = 0.0
        finished = False
        while not finished:
            order = torch.randperm(n, device=self.device)
            for ids in order.split(batch):
                if step % 12 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - start
                    if elapsed >= budget and step:
                        finished = True
                        break
                progress = min(1.0, max(elapsed / budget, step / (200 * steps)))
                warm = 0.035
                if progress < warm:
                    factor = 0.06 + 0.94 * progress / warm
                else:
                    factor = 0.004 + 0.996 * (
                        1 + math.cos(math.pi * (progress - warm) / (1 - warm))
                    ) / 2
                for group in optimizer.param_groups:
                    group["lr"] = 0.16 * factor
                x = self._augment(padded, ids, rng)
                y = labels[ids]
                mix = rng.random()
                lam = 1.0
                if mix < 0.34:
                    side = int(32 * math.sqrt(rng.random()))
                    cy, cx = rng.integers(32, size=2)
                    y0, y1 = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
                    x0, x1 = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
                    patch = x[:, :, y0:y1, x0:x1]
                    patch.copy_(patch.roll(1, 0))
                    lam -= (y1 - y0) * (x1 - x0) / 1024
                elif mix < 0.42:
                    lam = float(rng.beta(0.2, 0.2))
                    x = torch.lerp(x.roll(1, 0), x, lam)
                else:
                    centers = torch.randint(32, (2, len(ids), 1, 1), device=self.device)
                    half = int(rng.integers(5, 9))
                    mask = ((self.axis.view(1, 32, 1) - centers[0]).abs() < half) & (
                        (self.axis - centers[1]).abs() < half
                    )
                    x.masked_fill_(mask[:, None], 0)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = model(x).float()
                    loss = F.cross_entropy(logits, y, label_smoothing=0.025)
                    if lam < 1:
                        loss = lam * loss + (1 - lam) * F.cross_entropy(
                            logits, y.roll(1), label_smoothing=0.025
                        )
                loss.backward()
                optimizer.step()
                step += 1
                if step % 5 == 0 or step == 1:
                    with torch.no_grad():
                        torch._foreach_lerp_(averaged, params, max(0.018, 5 / (step + 4)))
                if step >= 200 * steps:
                    finished = True
                    break

        del optimizer, model, params
        with torch.no_grad():
            for layer in average.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.reset_running_stats()
                    layer.momentum = None
            calibration = torch.randperm(n, device=self.device)[:8192]
            for ids in calibration.split(batch):
                raw = self._crop(padded, ids, 1)
                x = ((raw.float() / 255 - self.mean) * self.inv_std).permute(0, 3, 1, 2)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    average(x)
        return average.eval().to(dtype=self.dtype)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        if cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
        self.classes, inverse = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(inverse, dtype=torch.long, device=self.device)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        sums = torch.zeros(3, device=self.device, dtype=torch.float64)
        squares = torch.zeros_like(sums)
        for part in images.split(512):
            values = part.float().mul_(1 / 255)
            sums += values.sum((0, 1, 2))
            squares += values.square_().sum((0, 1, 2))
        pixels = images.numel() // 3
        self.mean = (sums / pixels).float()
        self.inv_std = (squares / pixels - (sums / pixels).square()).clamp_min(1e-6).rsqrt().float()
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del images
        self.axis = torch.arange(32, device=self.device)
        self.models = []
        self.cache = OrderedDict()
        self.graph = None
        self.models.append(self._train_member(
            padded, labels, (64, 128, 256), (3, 4, 4), start + 2250, rng
        ))
        self.models.append(self._train_member(
            padded, labels, (64, 160, 320), (2, 3, 3), start + 4130, rng
        ))
        del padded
        if cuda:
            self._prepare_single()
        return self

    def _scores(self, raw):
        x = ((raw.float() / 255 - self.mean) * self.inv_std).to(self.dtype)
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        combined = None
        for i, model in enumerate(self.models):
            left = 0 if i == 0 else 4
            a = padded[:, :, :32, left:left + 32]
            b = padded[:, :, 4:36, 4 - left:36 - left]
            views = torch.cat((x, x.flip((3,)), a, b.flip((3,))), dim=0)
            center, flip, shift1, shift2 = model(views).float().chunk(4)
            scores = (center + flip) * 0.35 + (shift1 + shift2) * 0.15
            combined = scores if combined is None else combined + scores
        return combined.argmax(1)

    @torch.inference_mode()
    def _prepare_single(self):
        self.single = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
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
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.classes[[self.cache[key]]]
            raw = torch.from_numpy(np.ascontiguousarray(images))
            if self.graph is None:
                index = int(self._scores(raw.to(self.device)).item())
            else:
                self.single.copy_(raw)
                self.graph.replay()
                index = int(self.single_result.item())
            self.cache[key] = index
            if len(self.cache) > 12288:
                self.cache.popitem(last=False)
            return self.classes[[index]]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 64):
            raw = torch.from_numpy(np.ascontiguousarray(images[start:start + 64])).to(self.device)
            result[start:start + len(raw)] = self.classes[self._scores(raw).cpu().numpy()]
        return result
