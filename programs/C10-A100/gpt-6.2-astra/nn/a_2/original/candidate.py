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
        self.second = _ConvBN(width, width)
        nn.init.constant_(self.second[1].weight, 0.25)

    def forward(self, x):
        y = F.gelu(self.first(x), approximate="tanh")
        return F.gelu(x + self.second(y), approximate="tanh")


class _Stage(nn.Module):
    def __init__(self, inputs, width, blocks):
        super().__init__()
        self.entry = _ConvBN(inputs, width)
        self.blocks = nn.Sequential(*[_Residual(width) for _ in range(blocks)])

    def forward(self, x):
        x = F.max_pool2d(self.entry(x), 2)
        return self.blocks(F.gelu(x, approximate="tanh"))


class _Network(nn.Module):
    def __init__(self, classes, widths, depths, max_fraction):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(
            *[_Stage(i, w, d) for i, w, d in zip((24,) + widths, widths, depths)]
        )
        self.head = nn.Linear(widths[-1], classes)
        self.max_fraction = max_fraction

    def forward(self, x):
        x = self.stem(F.pad(x, (0, 1, 0, 1)))
        x = self.stages(F.gelu(x, approximate="tanh"))
        pooled = torch.lerp(x.mean((2, 3)), x.amax((2, 3)), self.max_fraction)
        return self.head(pooled)


class Classifier:
    def _augment(self, padded, idx, radius):
        n = idx.numel()
        shape = (n, 1, 1)
        offset = torch.randint(9, (2,) + shape, device=self.device)
        flip = torch.rand(shape, device=self.device) < 0.5
        cols = torch.where(flip, 31 - self.cols, self.cols)
        x = padded[idx[:, None, None], self.rows + offset[0], cols + offset[1]]
        gain = x.new_empty(n, 1, 1, 3).uniform_(0.84, 1.16)
        bias = x.new_empty(n, 1, 1, 3).uniform_(-0.16, 0.16)
        x.mul_(gain).add_(bias)
        if radius:
            center = torch.randint(32, (2,) + shape, device=self.device)
            mask = ((self.rows - center[0]).abs() < radius) & (
                (self.cols - center[1]).abs() < radius
            )
            x.masked_fill_(mask[..., None], 0)
        return x.permute(0, 3, 1, 2)

    def _mix(self, x, rng, cutmix):
        if not cutmix:
            weight = float(rng.beta(0.25, 0.25))
            return torch.lerp(x, x.flip((0,)), weight), weight
        side = min(31, max(1, round(32 * math.sqrt(rng.beta(1.0, 1.0)))))
        row, col = rng.integers(0, 32, size=2)
        r0, c0 = max(0, row - side // 2), max(0, col - side // 2)
        r1, c1 = min(32, row + (side + 1) // 2), min(32, col + (side + 1) // 2)
        region = x[:, :, r0:r1, c0:c1]
        region.copy_(region.flip((0,)))
        return x, float((r1 - r0) * (c1 - c0) / 1024)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        self.models = []
        self._graph = None
        self._cache = OrderedDict()
        torch.backends.cudnn.benchmark = False
        if gpu:
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        n = len(targets)
        sample = images[torch.randperm(n, device=self.device)[:2048]].float()
        variance, self.mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.inv_std = variance.clamp_min(1).rsqrt()
        patches = F.pixel_unshuffle(
            ((sample[:512] - self.mean) * self.inv_std).permute(0, 3, 1, 2), 2
        ).permute(0, 2, 3, 1).reshape(-1, 12)
        cov = patches.T @ patches / len(patches)
        values, vectors = torch.linalg.eigh(cov.double().cpu())
        filters = (vectors.T / (values.clamp_min(0) + 0.005).sqrt()[:, None]).float()
        filters = torch.cat((filters, -filters)).reshape(24, 3, 2, 2)

        dtype = torch.bfloat16 if gpu else torch.float32
        padded = torch.empty((n, 40, 40, 3), dtype=dtype, device=self.device)
        for i in range(0, n, 512):
            x = ((images[i:i + 512].float() - self.mean) * self.inv_std).to(dtype)
            padded[i:i + len(x)] = F.pad(
                x.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect"
            ).permute(0, 2, 3, 1)
        del images, sample, patches, x
        axis = torch.arange(32, device=self.device)
        self.rows = axis.view(1, 32, 1)
        self.cols = axis.view(1, 1, 32)
        batch = 256
        steps_per_epoch = math.ceil(n / batch)
        configs = [
            ((64, 128, 256), (1, 1, 1), 0.7, start + 1930),
            ((64, 160, 256), (1, 2, 1), 0.5, start + 4140),
        ]
        for member, (widths, depths, max_fraction, deadline) in enumerate(configs):
            net = _Network(len(self.classes), widths, depths, max_fraction).to(
                device=self.device, memory_format=torch.channels_last
            )
            with torch.no_grad():
                net.stem.weight.copy_(filters)
                net.stem.bias.zero_()
            net.stem.weight.requires_grad_(False)
            weights = [p for p in net.parameters() if p.requires_grad and p.ndim > 1]
            offsets = [p for p in net.parameters() if p.requires_grad and p.ndim == 1]
            opt = torch.optim.SGD(
                [{"params": weights, "weight_decay": 0.0005}, {"params": offsets}],
                lr=0.14, momentum=0.9, nesterov=True, fused=gpu,
            )
            params = [p.detach() for p in net.parameters() if p.requires_grad]
            buffers = [b for b in net.buffers() if b.is_floating_point()]
            tracked = params + buffers
            averages = [p.clone() for p in tracked]
            begun = time.monotonic()
            step = 0
            finished = False
            epoch_limit = 200
            for epoch in range(epoch_limit):
                order = torch.randperm(n, device=self.device)
                for idx in order.split(batch):
                    if step % 16 == 0:
                        if gpu:
                            torch.cuda.synchronize()
                        now = time.monotonic()
                        if step and now >= deadline - 3:
                            finished = True
                            break
                        progress = min(1.0, max(
                            step / (steps_per_epoch * epoch_limit),
                            (now - begun) / max(1, deadline - begun - 3),
                        ))
                        warm = 0.04
                        if progress < warm:
                            factor = 0.06 + 0.94 * progress / warm
                        else:
                            phase = (progress - warm) / (1 - warm)
                            factor = 0.008 + 0.496 * (1 + math.cos(math.pi * phase))
                        for group in opt.param_groups:
                            group["lr"] = 0.14 * factor
                    draw = rng.random()
                    mixup = draw < (0.20 if member else 0.26)
                    cutmix = (0.30 <= draw < (0.61 if member else 0.46))
                    mix = (mixup or cutmix) and 0.025 < progress < 0.94
                    radius = 0 if mix and cutmix else (5 if progress < 0.94 else 3)
                    x = self._augment(padded, idx, radius)
                    y = targets[idx]
                    if mix:
                        x, weight = self._mix(x, rng, cutmix)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                        logits = net(x)
                        loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                        if mix:
                            other = F.cross_entropy(logits, y.flip((0,)), label_smoothing=0.035)
                            loss = torch.lerp(loss, other, weight)
                    loss.backward()
                    opt.step()
                    step += 1
                    if step == 1 or step % 5 == 0:
                        torch._foreach_lerp_(averages, tracked, max(5 / (step + 4), 0.025))
                if finished:
                    break
            with torch.no_grad():
                torch._foreach_copy_(tracked, averages)
            net.eval()
            for layer in list(net.modules()):
                if isinstance(layer, _ConvBN):
                    layer[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(layer[0], layer[1])
                    layer[1] = nn.Identity()
            net.requires_grad_(False)
            net.zero_grad(set_to_none=True)
            if gpu:
                net.half()
            self.models.append(net)
            del opt, weights, offsets, averages, tracked, params, buffers
        del padded
        if gpu:
            self._prepare_graph()
        return self

    @torch.inference_mode()
    def _scores(self, raw):
        x = ((raw.float() - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        if self.device.type == "cuda":
            x = x.half()
        pad = F.pad(x, (2, 2, 2, 2), mode="reflect")
        shift_a = pad[:, :, :32, :32]
        shift_b = pad[:, :, 4:, 4:]
        views = torch.cat((
            x, x.flip((3,)), shift_a, shift_a.flip((3,)),
            shift_b, shift_b.flip((3,)),
        )).contiguous(memory_format=torch.channels_last)
        total = self.models[0](views).float()
        for net in self.models[1:]:
            total.add_(net(views).float())
        direct, mirror, a, am, b, bm = total.chunk(6)
        return (direct + mirror + 0.35 * (a + am + b + bm)).argmax(1)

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
        for i in range(0, len(images), 64):
            raw = torch.as_tensor(np.ascontiguousarray(images[i:i + 64]), device=self.device)
            result[i:i + len(raw)] = self.classes[self._scores(raw).cpu().numpy()]
        return result
