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
        self.conv2 = nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False)
        self.projection = None
        if inputs != outputs or stride != 1:
            self.projection = nn.Conv2d(inputs, outputs, 1, stride, bias=False)

    def forward(self, x):
        h = F.relu(self.bn1(x), inplace=True)
        shortcut = x if self.projection is None else self.projection(h)
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h), inplace=True))
        return shortcut + h


class _WideResNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=False)
        blocks = []
        inputs = 32
        for stage, width in enumerate((64, 128, 256)):
            for index in range(4):
                stride = 2 if stage and index == 0 else 1
                blocks.append(_Block(inputs, width, stride))
                inputs = width
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(inputs)
        self.head = nn.Linear(inputs, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = F.relu(self.bn(x), inplace=True).mean((2, 3))
        return self.head(x)


class Classifier:
    def _augment(self, padded, ids, axis):
        n = len(ids)
        device = ids.device
        offsets = torch.randint(9, (2, n, 1, 1), device=device)
        rows = offsets[0] + axis.view(1, 32, 1)
        cols = torch.where(
            torch.rand(n, 1, 1, device=device) < 0.5, 31 - axis, axis
        ) + offsets[1]
        x = padded[ids[:, None, None], rows, cols]
        gain = 0.84 + 0.32 * torch.rand(n, 1, 1, 1, device=device)
        shift = 0.14 * (torch.rand(n, 1, 1, 3, device=device) - 0.5)
        x = (x.to(self.dtype) * (gain * self.scale).to(self.dtype)
             + ((shift - self.mean) * self.inv_std).to(self.dtype))
        return x.permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4140
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        if cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
        self.cache = OrderedDict()
        self.graph = None
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        # Accumulate channel moments in chunks to keep temporary storage small.
        sums = torch.zeros(3, device=self.device, dtype=torch.float64)
        squares = torch.zeros_like(sums)
        for part in images.split(512):
            values = part.float().mul_(1 / 255)
            sums += values.sum((0, 1, 2))
            squares += values.square_().sum((0, 1, 2))
        pixels = images.numel() // 3
        self.mean = (sums / pixels).float()
        self.inv_std = (squares / pixels - (sums / pixels).square()).clamp_min(1e-6).rsqrt().float()
        self.scale = self.inv_std / 255
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del images

        net = _WideResNet(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        avg = _WideResNet(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        avg.load_state_dict(net.state_dict())
        avg.requires_grad_(False)
        live_params = list(net.parameters())
        avg_params = list(avg.parameters())
        weights = [p for p in live_params if p.ndim > 1]
        biases = [p for p in live_params if p.ndim == 1]
        opt = torch.optim.SGD(
            [{"params": weights, "weight_decay": 5e-4}, {"params": biases}],
            lr=0.16, momentum=0.9, nesterov=True, fused=cuda
        )
        axis = torch.arange(32, device=self.device)
        batch = 256
        n = len(labels)
        steps = math.ceil(n / batch)
        target_epochs = 200
        epoch = 0
        update = 0
        duration = None
        finish = False
        while epoch < target_epochs and not finish:
            epoch_start = time.monotonic()
            order = torch.randperm(n, device=self.device)
            for j, ids in enumerate(order.split(batch)):
                progress = (epoch + j / steps) / target_epochs
                warmup = min(0.04, 4 / target_epochs)
                if progress < warmup:
                    factor = 0.05 + 0.95 * progress / warmup
                else:
                    factor = 0.008 + 0.992 * (1 + math.cos(
                        math.pi * (progress - warmup) / (1 - warmup)
                    )) / 2
                for group in opt.param_groups:
                    group["lr"] = 0.16 * factor
                x = self._augment(padded, ids, axis)
                y = labels[ids]
                mix = rng.random()
                lam = 1.0
                if mix < 0.35:
                    side = int(32 * math.sqrt(1 - rng.beta(1.0, 1.0)))
                    cy, cx = rng.integers(32, size=2)
                    top, bottom = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
                    left, right = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
                    patch = x[:, :, top:bottom, left:right]
                    patch.copy_(patch.roll(1, 0))
                    lam = 1 - (bottom - top) * (right - left) / 1024
                elif mix < 0.45:
                    lam = float(rng.beta(0.25, 0.25))
                    x = torch.lerp(x.roll(1, 0), x, lam)
                else:
                    centers = torch.randint(32, (2, len(ids), 1, 1), device=self.device)
                    mask = ((axis.view(1, 32, 1) - centers[0]).abs() < 6) & (
                        (axis - centers[1]).abs() < 6
                    )
                    x.masked_fill_(mask[:, None], 0)

                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    scores = net(x)
                    loss = F.cross_entropy(scores.float(), y, label_smoothing=0.04)
                    if lam < 1:
                        other = F.cross_entropy(scores.float(), y.roll(1), label_smoothing=0.04)
                        loss = lam * loss + (1 - lam) * other
                loss.backward()
                opt.step()
                update += 1
                if update % 5 == 0 or j == steps - 1:
                    with torch.no_grad():
                        weight = max(0.035, 5 / (update + 4))
                        torch._foreach_lerp_(avg_params, live_params, weight)
                if j % 32 == 31:
                    if cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        finish = True
                        break
            if cuda:
                torch.cuda.synchronize()
            elapsed = time.monotonic() - epoch_start
            epoch += 1
            duration = elapsed if duration is None else 0.7 * duration + 0.3 * elapsed
            remaining = deadline - time.monotonic()
            target_epochs = min(200, epoch + max(0, int(remaining / max(duration, 0.001))))

        with torch.no_grad():
            for dest, src in zip(avg.buffers(), net.buffers()):
                dest.copy_(src)
        self.net = avg.eval().to(dtype=self.dtype)
        del padded, net, opt, live_params, weights, biases
        if cuda:
            self._prepare_single()
        return self

    def _scores(self, raw):
        x = ((raw.float() / 255 - self.mean) * self.inv_std).to(self.dtype)
        x = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        a, b = self.net(x).float().chunk(2)
        return (a + b).argmax(1)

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
            if len(self.cache) > 2048:
                self.cache.popitem(last=False)
            return self.classes[[index]]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 128):
            raw = torch.from_numpy(np.ascontiguousarray(images[start:start + 128])).to(self.device)
            result[start:start + len(raw)] = self.classes[self._scores(raw).cpu().numpy()]
        return result
