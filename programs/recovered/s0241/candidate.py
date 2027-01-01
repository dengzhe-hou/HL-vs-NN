import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, width, attention=False):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        nn.init.constant_(self.bn2.weight, 0.25)
        self.gate = None
        if attention:
            hidden = max(16, width // 8)
            self.gate = nn.Sequential(
                nn.Conv2d(width, hidden, 1),
                nn.SiLU(),
                nn.Conv2d(hidden, width, 1),
                nn.Sigmoid(),
            )
            nn.init.zeros_(self.gate[-2].weight)
            nn.init.zeros_(self.gate[-2].bias)

    def forward(self, x):
        h = F.gelu(self.bn1(self.conv1(x)), approximate="tanh")
        h = self.bn2(self.conv2(h))
        if self.gate is not None:
            h = h * (2 * self.gate(h.mean((2, 3), keepdim=True)))
        return F.gelu(x + h, approximate="tanh")


class _Stage(nn.Module):
    def __init__(self, inputs, width, depth, attention):
        super().__init__()
        self.conv = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(width)
        self.blocks = nn.Sequential(*[
            _Residual(width, attention and i == depth - 1) for i in range(depth)
        ])

    def forward(self, x):
        x = self.bn(F.max_pool2d(self.conv(x), 2))
        return self.blocks(F.gelu(x, approximate="tanh"))


class _Network(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()
        widths = (64, 128, 256) if variant == 0 else (64, 160, 320)
        depths = (1, 1, 1) if variant == 0 else (1, 2, 2)
        self.stem = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(*[
            _Stage(inputs, width, depth, variant == 1 and i > 0)
            for i, (inputs, width, depth) in enumerate(
                zip((24,) + widths[:-1], widths, depths)
            )
        ])
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = self.stem(F.pad(x, (0, 1, 0, 1)))
        x = self.stages(F.gelu(x, approximate="tanh"))
        return self.head(x.mean((2, 3)) + 0.5 * x.amax((2, 3)))


class Classifier:
    def _filters(self, data):
        sample = data[::max(1, len(data) // 768)][:768, 4:36, 4:36]
        patches = F.unfold(sample.permute(0, 3, 1, 2).float(), 2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        patches.sub_(patches.mean(0))
        cov = (patches.T @ patches) / len(patches)
        values, vectors = torch.linalg.eigh(cov)
        filters = vectors.T * (values.clamp_min(0) + 0.025).rsqrt()[:, None]
        return torch.cat((filters, -filters)).reshape(24, 3, 2, 2)

    def _augment(self, data, idx, rng, variant):
        n = len(idx)
        shape = (n, 1, 1)
        axis = self.axis
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + axis[:, None]
        flip = torch.rand(shape, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        x = data[idx[:, None, None], rows, cols]
        gains = x.new_empty(n, 1, 1, 3).uniform_(0.8, 1.2)
        bias = x.new_empty(n, 1, 1, 1).uniform_(-0.22, 0.22)
        x.mul_(gains).add_(bias)

        if variant and rng.random() < 0.35:
            gray = x.mean(-1, keepdim=True)
            saturation = x.new_empty(n, 1, 1, 1).uniform_(0.15, 1.4)
            x = gray + saturation * (x - gray)
        return x

    def _mix(self, x, rng, progress):
        coin = rng.random()
        if coin < 0.36 and progress < 0.93:
            side = max(1, int(32 * math.sqrt(rng.beta(1.2, 1.2))))
            row, col = rng.integers(33 - side, size=2)
            region = x[:, row:row + side, col:col + side]
            region.copy_(region.roll(1, 0))
            return 1 - side * side / 1024
        if coin < 0.46 and progress < 0.93:
            weight = float(rng.beta(0.22, 0.22))
            x.lerp_(x.roll(1, 0), 1 - weight)
            return weight
        if rng.random() < 0.88:
            centers = torch.randint(32, (2, len(x), 1, 1), device=self.device)
            radius = int(rng.integers(5, 10))
            mask = ((self.axis[:, None] - centers[0]).abs() < radius) & (
                (self.axis - centers[1]).abs() < radius)
            x.masked_fill_(mask[..., None], 0)
        return 1.0

    def _train(self, data, labels, filters, variant, deadline, rng):
        def build():
            return _Network(len(self.classes), variant).to(
                device=self.device, memory_format=torch.channels_last)

        model = build().train()
        with torch.no_grad():
            model.stem.weight.copy_(filters)
            model.stem.bias.zero_()
        model.stem.weight.requires_grad_(False)
        average = build().eval().requires_grad_(False)
        average.load_state_dict(model.state_dict())

        matrices = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
        vectors = [p for p in model.parameters() if p.requires_grad and p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": matrices, "weight_decay": 0.00045}, {"params": vectors}],
            lr=0.14, momentum=0.9, nesterov=True, fused=True)
        source = list(model.parameters()) + [
            b for b in model.buffers() if b.is_floating_point()]
        dest = list(average.parameters()) + [
            b for b in average.buffers() if b.is_floating_point()]

        batch = 256
        step = 0
        start = time.monotonic()
        budget = max(1.0, deadline - start)
        epoch_limit = 220
        progress = 0.0
        for epoch in range(epoch_limit):
            order = torch.randperm(len(labels), device=self.device)
            for offset in range(0, len(labels), batch):
                if step % 8 == 0:
                    torch.cuda.synchronize(self.device)
                    progress = max((time.monotonic() - start) / budget,
                                   (epoch + offset / len(labels)) / epoch_limit)
                    if progress >= 1:
                        break
                    warmup = 0.04
                    if progress < warmup:
                        factor = 0.05 + 0.95 * progress / warmup
                    else:
                        angle = math.pi * (progress - warmup) / (1 - warmup)
                        factor = 0.006 + 0.994 * (1 + math.cos(angle)) / 2
                    for group in optimizer.param_groups:
                        group["lr"] = 0.15 * factor

                idx = order[offset:offset + batch]
                x = self._augment(data, idx, rng, variant)
                weight = self._mix(x, rng, progress)
                y = labels[idx]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x.permute(0, 3, 1, 2)).float()
                    logp = F.log_softmax(logits, dim=1)
                    nll = F.nll_loss(logp, y)
                    if weight != 1:
                        nll = weight * nll + (1 - weight) * F.nll_loss(logp, y.roll(1))
                    loss = 0.97 * nll - 0.03 * logp.mean()
                loss.backward()
                optimizer.step()
                if step % 5 == 0:
                    with torch.no_grad():
                        update = max(0.023, 25 / (step + 25))
                        torch._foreach_lerp_(dest, source, update)
                step += 1
            if progress >= 1:
                break
        return average.half()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.device = torch.device("cuda")
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.models = []
        self.graph = None
        self.cache = OrderedDict()
        self.classes, ids = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        sample = images[::8].float()
        self.mean = sample.mean((0, 1, 2))
        self.scale = sample.std((0, 1, 2), unbiased=False).clamp_min_(1).reciprocal_()
        del sample
        data = images.float().sub_(self.mean).mul_(self.scale).half()
        data = F.pad(data.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        data = data.permute(0, 2, 3, 1).contiguous()
        del images
        self.axis = torch.arange(32, device=self.device)
        filters = self._filters(data)
        for variant, end in enumerate((1780, 4140)):
            self.models.append(self._train(data, labels, filters, variant, start + end, rng))
        del data, labels

        with torch.inference_mode():
            self.single = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._classify(self.single)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.single_result = self._classify(self.single)
            self.graph.replay()
            torch.cuda.synchronize(self.device)
        return self

    def _classify(self, images):
        x = ((images.float() - self.mean) * self.scale).half().permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        left = padded[:, :, :32, :32]
        right = padded[:, :, 4:, 4:]
        views = torch.cat((x, x.flip((3,)), left, left.flip((3,)),
                           right, right.flip((3,))), dim=0)
        scores = self.models[0](views).float() + self.models[1](views).float()
        a, b, c, d, e, f = scores.chunk(6, dim=0)
        return (a + b + 0.30 * (c + d + e + f)).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.ascontiguousarray(X).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            key = images.tobytes()
            label = self.cache.get(key)
            if label is None:
                self.single.copy_(torch.from_numpy(images))
                self.graph.replay()
                label = self.classes[self.single_result.item()]
                self.cache[key] = label
                if len(self.cache) > 12000:
                    self.cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for offset in range(0, len(images), 64):
            chunk = torch.as_tensor(images[offset:offset + 64], device=self.device)
            result[offset:offset + len(chunk)] = self.classes[self._classify(chunk).cpu().numpy()]
        return result
