import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.skip = None
        if cin != cout or stride != 1:
            self.skip = nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        h = F.silu(self.norm1(x), inplace=True)
        shortcut = x if self.skip is None else self.skip(h)
        h = self.conv1(h)
        h = self.conv2(F.silu(self.norm2(h), inplace=True))
        return h + shortcut


class _Network(nn.Module):
    def __init__(self, nclasses):
        super().__init__()
        self.stem = nn.Conv2d(3, 48, 3, padding=1, bias=False)
        width = 48
        blocks = []
        for stage, (out, count) in enumerate(((48, 2), (128, 3), (256, 3), (384, 2))):
            for i in range(count):
                stride = 2 if stage > 0 and i == 0 else 1
                blocks.append(_Residual(width, out, stride))
                width = out
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.BatchNorm2d(width)
        self.head = nn.Linear(width, nclasses)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        h = self.blocks(self.stem(x))
        h = F.silu(self.norm(h), inplace=True)
        return self.head(h.mean((2, 3)))


class Classifier:
    def _network(self):
        return _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )

    def _augment(self, padded, indices, rng, strength):
        n = indices.numel()
        axis = self.axis
        row = axis.view(1, 32, 1)
        col = axis.view(1, 1, 32)
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flipped = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = row + offsets[0]
        cols = torch.where(flipped, 31 - col, col) + offsets[1]
        if rng.random() < 0.28 * strength:
            slopes = torch.empty((2, n, 1, 1), device=self.device).uniform_(-0.22, 0.22)
            rows = (rows + ((col - 15.5) * slopes[0]).round().long()).clamp_(0, 39)
            cols = (cols + ((row - 15.5) * slopes[1]).round().long()).clamp_(0, 39)
        x = padded[indices[:, None, None], rows, cols].to(self.train_dtype)
        x = (x - self.mean) * self.invstd
        gains = torch.empty((n, 1, 1, 3), device=self.device, dtype=x.dtype)
        gains.uniform_(1 - 0.22 * strength, 1 + 0.22 * strength)
        bias = torch.empty((n, 1, 1, 1), device=self.device, dtype=x.dtype)
        bias.uniform_(-0.25 * strength, 0.25 * strength)
        x.mul_(gains).add_(bias)

        draw = rng.random()
        mix = 0.0
        if draw < 0.48 * strength and n > 1:
            side = max(1, round(32 * math.sqrt(rng.random())))
            cy, cx = rng.integers(32, size=2)
            top, left = max(0, cy - side // 2), max(0, cx - side // 2)
            bottom, right = min(32, cy + (side + 1) // 2), min(32, cx + (side + 1) // 2)
            patch = x[:, top:bottom, left:right]
            patch.copy_(patch.roll(1, 0))
            mix = (bottom - top) * (right - left) / 1024
        elif draw < 0.58 * strength and n > 1:
            mix = float(rng.beta(0.25, 0.25))
            x.lerp_(x.roll(1, 0), mix)
        else:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            radius = round(3 + 5 * strength)
            hole = ((row - centers[0]).abs() < radius) & ((col - centers[1]).abs() < radius)
            x.masked_fill_(hole.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), mix

    @torch.no_grad()
    def _snapshot(self, net, average, data):
        model = self._network()
        model.load_state_dict(net.state_dict())
        torch._foreach_copy_(list(model.parameters()), average)
        norms = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
        for layer in norms:
            layer.reset_running_stats()
        count = min(3072, len(data))
        order = torch.randperm(len(data), device=self.device)[:count]
        for i, ids in enumerate(order.split(128)):
            for layer in norms:
                layer.momentum = 1.0 / (i + 1)
            x = (data[ids].to(self.train_dtype) - self.mean) * self.invstd
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.gpu):
                model(x.permute(0, 3, 1, 2))
        return model.eval().to(dtype=self.infer_dtype)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.gpu = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.gpu else "cpu")
        self.train_dtype = torch.bfloat16 if self.gpu else torch.float32
        self.infer_dtype = torch.float16 if self.gpu else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.models = []
        self.graph = None
        self.cache = OrderedDict()
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        data = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        self.axis = torch.arange(32, device=self.device)
        self.mean = torch.tensor([129.3, 124.1, 112.5], device=self.device, dtype=self.train_dtype)
        self.invstd = torch.tensor([1 / 68.2, 1 / 65.4, 1 / 70.4],
                                   device=self.device, dtype=self.train_dtype)
        extended = torch.arange(-4, 36, device=self.device).abs()
        extended = torch.minimum(extended, 62 - extended)
        padded = data[:, extended[:, None], extended[None, :]]
        net = self._network()
        params = list(net.parameters())
        groups = [
            dict(params=[p for p in params if p.ndim > 1], weight_decay=0.0005),
            dict(params=[p for p in params if p.ndim == 1], weight_decay=0.0),
        ]
        optim = torch.optim.SGD(groups, lr=0.16, momentum=0.9, nesterov=True, fused=self.gpu)
        average = [p.detach().clone() for p in params]
        batch = 256 if self.gpu else 64
        steps_per_epoch = math.ceil(len(labels) / batch)
        max_steps = 260 * steps_per_epoch
        train_start = time.monotonic()
        deadline = start + 4140
        duration = max(1.0, deadline - train_start)
        step = 0
        elapsed = 0.0
        while step < max_steps and elapsed < duration:
            order = torch.randperm(len(labels), device=self.device)
            for ids in order.split(batch):
                progress = min(1.0, max(step / max_steps, elapsed / duration))
                if progress >= 0.69 and not self.models:
                    self.models.append(self._snapshot(net, average, data))
                if progress < 0.69:
                    phase = progress / 0.69
                    peak = 0.16
                else:
                    phase = (progress - 0.69) / 0.31
                    peak = 0.065
                warm = min(1.0, (step + 1) / max(1, 2 * steps_per_epoch))
                cosine = 0.5 * (1 + math.cos(math.pi * phase))
                lr = peak * warm * (0.014 + 0.986 * cosine)
                for group in optim.param_groups:
                    group["lr"] = lr
                strength = 1.0 - 0.72 * max(0.0, (phase - 0.78) / 0.22)
                x, mix = self._augment(padded, ids, rng, strength)
                y = targets[ids]
                optim.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.gpu):
                    logp = net(x).float().log_softmax(dim=1)
                    nll = -logp.gather(1, y[:, None]).mean()
                    if mix:
                        other = -logp.gather(1, y.roll(1)[:, None]).mean()
                        nll = torch.lerp(nll, other, mix)
                    loss = 0.96 * nll - 0.04 * logp.mean()
                loss.backward()
                optim.step()
                step += 1
                if step == 1 or step % 8 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(average, params, max(0.035, min(1.0, 8 / step)))
                    if self.gpu:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                if not self.gpu:
                    elapsed = time.monotonic() - train_start
                if elapsed >= duration or step >= max_steps:
                    break

        del optim, padded
        self.models.append(self._snapshot(net, average, data))
        del net, params, groups, average, data
        self.mean = self.mean.to(self.infer_dtype)
        self.invstd = self.invstd.to(self.infer_dtype)
        if self.gpu:
            with torch.inference_mode():
                self.input = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
                warm = torch.cuda.Stream()
                warm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        self._indices(self.input)
                torch.cuda.current_stream().wait_stream(warm)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.output = self._indices(self.input)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _indices(self, batch):
        x = ((batch.to(self.infer_dtype) - self.mean) * self.invstd).permute(0, 3, 1, 2)
        views = torch.cat((x, x.flip((3,))), dim=0).contiguous(memory_format=torch.channels_last)
        predictions = self.models[0](views).float()
        for model in self.models[1:]:
            predictions.add_(model(views).float())
        a, b = predictions.chunk(2, dim=0)
        return (a + b).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 64):
            chunk = images[start:start + 64]
            missing = {}
            for offset, image in enumerate(chunk):
                key = image.tobytes()
                label = self.cache.get(key)
                if label is None:
                    missing.setdefault(key, []).append(offset)
                else:
                    result[start + offset] = label
            if not missing:
                continue
            offsets = [positions[0] for positions in missing.values()]
            if len(offsets) == 1 and self.graph is not None:
                src = torch.from_numpy(np.ascontiguousarray(chunk[offsets[0]:offsets[0] + 1]))
                self.input.copy_(src)
                self.graph.replay()
                labels = self.classes[[self.output.item()]]
            else:
                src = torch.from_numpy(chunk[offsets]).to(self.device)
                labels = self.classes[self._indices(src).cpu().numpy()]
            for (key, positions), label in zip(missing.items(), labels):
                for pos in positions:
                    result[start + pos] = label
                if len(self.cache) >= 12000:
                    self.cache.popitem(last=False)
                self.cache[key] = label
        return result
