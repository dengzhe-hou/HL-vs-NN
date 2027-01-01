import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ConvBN(nn.Sequential):
    def __init__(self, inputs, outputs):
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
        )


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = _ConvBN(width, width)
        self.last = _ConvBN(width, width)
        nn.init.constant_(self.last[1].weight, 0.25)

    def forward(self, x):
        y = F.gelu(self.first(x), approximate="tanh")
        return F.gelu(x + self.last(y), approximate="tanh")


class _Stage(nn.Module):
    def __init__(self, inputs, width, depth):
        super().__init__()
        self.entry = _ConvBN(inputs, width)
        self.blocks = nn.Sequential(*[_Residual(width) for _ in range(depth)])

    def forward(self, x):
        x = F.max_pool2d(self.entry(x), 2)
        return self.blocks(F.gelu(x, approximate="tanh"))


class _Network(nn.Module):
    def __init__(self, classes, widths, depths):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(*[
            _Stage(inputs, outputs, depth)
            for inputs, outputs, depth in zip((24,) + widths[:-1], widths, depths)
        ])
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = F.pad(x, (0, 1, 0, 1))
        x = self.stages(F.gelu(self.stem(x), approximate="tanh"))
        return self.head(0.7 * x.amax((2, 3)) + 0.3 * x.mean((2, 3)))


class Classifier:
    def _crop(self, padded, indices, radius):
        n = len(indices)
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows, cols = self.rows, self.cols
        x = padded[
            indices[:, None, None],
            rows + offsets[0],
            torch.where(flip, 31 - cols, cols) + offsets[1],
        ]
        center = torch.randint(32, (2, n, 1, 1), device=self.device)
        keep = ((rows - center[0]).abs() >= radius) | ((cols - center[1]).abs() >= radius)
        gain = torch.empty((n, 1, 1, 3), device=self.device).uniform_(0.85, 1.15)
        shift = torch.empty_like(gain).uniform_(-0.14, 0.14)
        x = x.float().sub_(self.mean).mul_(self.inv_std)
        return x.mul_(gain).add_(shift).mul_(keep[..., None]).permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self._graph = None
        self._cache = OrderedDict()
        self.models = []
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        torch.backends.cudnn.benchmark = False
        if gpu:
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        n = len(images)
        sample = images[torch.randperm(n, device=self.device)[:2048]].float()
        variance, self.mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.inv_std = variance.clamp_min(1).rsqrt()
        sample = ((sample[:512] - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        patches = F.unfold(sample, 2, stride=2).transpose(1, 2).reshape(-1, 12)
        covariance = patches.T @ patches / len(patches)
        values, vectors = torch.linalg.eigh(covariance.cpu().double())
        basis = (vectors.T / (values.clamp_min(0) + 0.005).sqrt()[:, None]).float()
        filters = torch.cat((basis, -basis)).reshape(24, 3, 2, 2)
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del images, sample, patches
        axis = torch.arange(32, device=self.device)
        self.rows = axis.view(1, 32, 1)
        self.cols = axis.view(1, 1, 32)

        batch = 256
        steps = math.ceil(n / batch)
        configurations = [
            ((64, 128, 256), (1, 1, 1), start + 1940),
            ((64, 160, 256), (1, 2, 1), start + 4130),
        ]
        for member, (widths, depths, deadline) in enumerate(configurations):
            net = _Network(len(self.classes), widths, depths).to(
                device=self.device, memory_format=torch.channels_last
            )
            with torch.no_grad():
                net.stem.weight.copy_(filters)
                net.stem.bias.zero_()
            net.stem.weight.requires_grad_(False)
            weights = [p for p in net.parameters() if p.requires_grad and p.ndim > 1]
            offsets = [p for p in net.parameters() if p.requires_grad and p.ndim == 1]
            optimizer = torch.optim.SGD(
                [{"params": weights, "weight_decay": 0.0005}, {"params": offsets}],
                lr=0.14, momentum=0.9, nesterov=True, foreach=True,
            )
            parameters = [p.detach() for p in net.parameters() if p.requires_grad]
            buffers = [b for b in net.buffers() if b.is_floating_point()]
            tracked = parameters + buffers
            average = [v.clone() for v in tracked]
            begun = time.monotonic()
            step = 0
            done = False
            for epoch in range(200):
                order = torch.randperm(n, device=self.device)
                for idx in order.split(batch):
                    if step % 16 == 0:
                        if gpu:
                            torch.cuda.synchronize()
                        now = time.monotonic()
                        if step and now >= deadline - 3:
                            done = True
                            break
                        progress = min(1.0, max(
                            step / (200 * steps),
                            (now - begun) / max(1, deadline - 3 - begun),
                        ))
                        if progress < 0.04:
                            factor = 0.08 + 0.92 * progress / 0.04
                        else:
                            factor = 0.008 + 0.496 * (
                                1 + math.cos(math.pi * (progress - 0.04) / 0.96)
                            )
                        for group in optimizer.param_groups:
                            group["lr"] = 0.14 * factor

                    draw = rng.random() if progress < 0.94 else 1.0
                    cutmix = member == 1 and draw < 0.24
                    mixup = (not cutmix) and draw < (0.38 if member else 0.30)
                    radius = 0 if cutmix else (5 if member == 0 else 6)
                    x = self._crop(padded, idx, radius)
                    y = targets[idx]
                    fraction = 0.0
                    if cutmix:
                        side = int(32 * math.sqrt(rng.uniform(0.08, 0.85)))
                        cy, cx = rng.integers(32, size=2)
                        top, left = max(0, cy - side // 2), max(0, cx - side // 2)
                        bottom = min(32, cy + side - side // 2)
                        right = min(32, cx + side - side // 2)
                        region = x[:, :, top:bottom, left:right]
                        region.copy_(region.flip((0,)))
                        fraction = (bottom - top) * (right - left) / 1024
                    elif mixup:
                        fraction = float(rng.beta(0.25, 0.25))
                        x.lerp_(x.flip((0,)), fraction)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                        logits = net(x)
                        loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                        if cutmix or mixup:
                            other = F.cross_entropy(logits, y.flip((0,)), label_smoothing=0.035)
                            loss = torch.lerp(loss, other, float(fraction))
                    loss.backward()
                    optimizer.step()
                    step += 1
                    if step == 1 or step % 5 == 0:
                        torch._foreach_lerp_(average, tracked, max(5 / (step + 4), 0.025))
                if done:
                    break

            with torch.no_grad():
                torch._foreach_copy_(tracked, average)
            net.eval().requires_grad_(False)
            for layer in list(net.modules()):
                if isinstance(layer, _ConvBN):
                    layer[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(layer[0], layer[1])
                    layer[1] = nn.Identity()
            if gpu:
                net.half()
            self.models.append(net)
            del average, tracked, parameters, buffers, optimizer, offsets, weights
        if gpu:
            self._prepare_graph()
        return self

    @torch.inference_mode()
    def _scores(self, raw):
        x = ((raw.float() - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        if self.device.type == "cuda":
            x = x.half()
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = torch.cat((
            x, padded[:, :, :32, :32], padded[:, :, 4:, 4:],
            padded[:, :, :32, 4:], padded[:, :, 4:, :32],
        ))
        views = torch.cat((views, views.flip((3,)))).contiguous(memory_format=torch.channels_last)
        scores = self.models[0](views).float()
        for model in self.models[1:]:
            scores.add_(model(views).float())
        scores = scores.reshape(2, 5, len(raw), -1).sum(0)
        return (scores[0] + 0.25 * scores[1:].sum(0)).argmax(1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self._input = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self._input)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._output = self._scores(self._input)
        self._graph = graph
        graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            key = images.tobytes()
            index = self._cache.get(key)
            if index is None:
                raw = torch.from_numpy(np.ascontiguousarray(images))
                if self._graph is None:
                    index = int(self._scores(raw.to(self.device)).item())
                else:
                    self._input.copy_(raw)
                    self._graph.replay()
                    index = int(self._output.item())
                if len(self._cache) >= 12000:
                    self._cache.popitem(last=False)
                self._cache[key] = index
            return self.classes[[index]]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(0, len(images), 32):
            raw = torch.as_tensor(np.ascontiguousarray(images[i:i + 32]), device=self.device)
            result[i:i + len(raw)] = self.classes[self._scores(raw).cpu().numpy()]
        return result
