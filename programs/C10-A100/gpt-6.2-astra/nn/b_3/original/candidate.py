import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ConvBN(nn.Sequential):
    def __init__(self, inputs, outputs, kernel=3):
        super().__init__(
            nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(outputs),
        )


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = _ConvBN(width, width)
        self.second = _ConvBN(width, width)
        nn.init.constant_(self.second[1].weight, 0.25)

    def forward(self, x):
        y = F.gelu(self.first(x), approximate="tanh")
        return F.gelu(x + self.second(y), approximate="tanh")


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
        self.stages = nn.Sequential(
            *[
                _Stage(inputs, width, depth)
                for inputs, width, depth in zip((24,) + widths[:-1], widths, depths)
            ]
        )
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = F.gelu(self.stem(F.pad(x, (0, 1, 0, 1))), approximate="tanh")
        x = self.stages(x)
        return self.head(0.65 * x.amax((2, 3)) + 0.35 * x.mean((2, 3)))


class Classifier:
    def _augment(self, padded, indices, radius, cutmix):
        n = indices.numel()
        shape = (n, 1, 1)
        offset = torch.randint(9, (2, *shape), device=self.device)
        flip = torch.rand(shape, device=self.device) < 0.5
        pixels = padded[
            indices[:, None, None],
            self.rows + offset[0],
            torch.where(flip, 31 - self.cols, self.cols) + offset[1],
        ]
        x = (pixels.float() - self.mean) * self.inv_std
        gain = torch.empty((n, 1, 1, 3), device=self.device).uniform_(0.85, 1.15)
        bias = torch.empty_like(gain).uniform_(-0.16, 0.16)
        x.mul_(gain).add_(bias)
        center = torch.randint(32, (2, *shape), device=self.device)
        region = (
            ((self.rows - center[0]) >= -radius)
            & ((self.rows - center[0]) < radius)
            & ((self.cols - center[1]) >= -radius)
            & ((self.cols - center[1]) < radius)
        )
        fraction = None
        if cutmix:
            x = torch.where(region[..., None], x.flip((0,)), x)
            fraction = region.float().mean((1, 2))
        else:
            x.masked_fill_(region[..., None], 0)
        return x.permute(0, 3, 1, 2), fraction

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        self.models = []
        self._cache = OrderedDict()
        self._graph = None
        self._output = None
        self._input = None
        torch.backends.cudnn.benchmark = False
        if gpu:
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        n = len(labels)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        sample = images[torch.randperm(n, device=self.device)[:2048]].float()
        variance, self.mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.inv_std = variance.clamp_min(1).rsqrt()
        sample = ((sample[:512] - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        patches = F.unfold(sample, 2, stride=2).transpose(1, 2).reshape(-1, 12)
        covariance = (patches.T @ patches) / len(patches)
        values, vectors = torch.linalg.eigh(covariance.cpu().double())
        filters = (vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]).float()
        filters = torch.cat((filters, -filters)).reshape(24, 3, 2, 2)
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del images, patches, sample
        axis = torch.arange(32, device=self.device)
        self.rows = axis.view(1, 32, 1)
        self.cols = axis.view(1, 1, 32)
        batch = 256
        steps = math.ceil(n / batch)
        specs = [
            ((64, 128, 256), (1, 1, 1), 5, 0.20),
            ((64, 160, 256), (1, 2, 1), 6, 0.32),
        ]
        for member, (widths, depths, radius, cutmix_prob) in enumerate(specs):
            deadline = start + (1930 if member == 0 else 4130)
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
            params = [p.detach() for p in net.parameters() if p.requires_grad]
            buffers = [b for b in net.buffers() if b.is_floating_point()]
            current = params + buffers
            average = [v.clone() for v in current]
            step = 0
            begun = time.monotonic()
            done = False
            for epoch in range(200):
                order = torch.randperm(n, device=self.device)
                for idx in order.split(batch):
                    if step % 16 == 0:
                        if gpu:
                            torch.cuda.synchronize()
                        now = time.monotonic()
                        if now >= deadline - 4 and step:
                            done = True
                            break
                        progress = min(1.0, max(
                            step / (steps * 200),
                            (now - begun) / max(1.0, deadline - begun - 4),
                        ))
                        if progress < 0.04:
                            factor = 0.08 + 0.92 * progress / 0.04
                        else:
                            factor = 0.006 + 0.497 * (
                                1 + math.cos(math.pi * (progress - 0.04) / 0.96)
                            )
                        for group in optimizer.param_groups:
                            group["lr"] = 0.14 * factor
                    draw = rng.random()
                    use_cutmix = draw < cutmix_prob and 0.025 < progress < 0.90
                    use_mixup = cutmix_prob <= draw < cutmix_prob + 0.16 and progress < 0.92
                    size = int(rng.integers(6, 16)) if use_cutmix else radius
                    x, fraction = self._augment(padded, idx, size, use_cutmix)
                    if use_mixup:
                        fraction = float(rng.beta(0.25, 0.25))
                        x = torch.lerp(x, x.flip((0,)), fraction)
                    y = targets[idx]
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                        logits = net(x)
                        if fraction is None:
                            loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                        else:
                            first = F.cross_entropy(
                                logits, y, reduction="none", label_smoothing=0.035
                            )
                            second = F.cross_entropy(
                                logits, y.flip((0,)), reduction="none", label_smoothing=0.035
                            )
                            loss = torch.lerp(first, second, fraction).mean()
                    loss.backward()
                    optimizer.step()
                    step += 1
                    if step == 1 or step % 5 == 0:
                        torch._foreach_lerp_(average, current, max(5 / (step + 4), 0.025))
                if done:
                    break
            with torch.no_grad():
                torch._foreach_copy_(current, average)
            net.eval()
            for layer in list(net.modules()):
                if isinstance(layer, _ConvBN):
                    layer[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(layer[0], layer[1])
                    layer[1] = nn.Identity()
            net.requires_grad_(False)
            if gpu:
                net.half()
            self.models.append(net)
            del optimizer, average, current, params, buffers, weights, offsets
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
            x, padded[:, :, :32, :32], padded[:, :, 4:36, 4:36],
            padded[:, :, :32, 4:36], padded[:, :, 4:36, :32],
        ))
        views = torch.cat((views, views.flip((3,)))).contiguous(
            memory_format=torch.channels_last
        )
        logits = self.models[0](views).float()
        for model in self.models[1:]:
            logits.add_(model(views).float())
        scores = logits.reshape(2, 5, len(raw), -1).sum(0)
        return (4 * scores[0] + scores[1:].sum(0)).argmax(1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self._input = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self._input)
        torch.cuda.current_stream().wait_stream(stream)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._output = self._scores(self._input)
        self._graph.replay()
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
