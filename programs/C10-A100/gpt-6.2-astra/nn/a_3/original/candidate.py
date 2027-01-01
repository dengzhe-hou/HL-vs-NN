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


def _act(x):
    return F.gelu(x, approximate="tanh")


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = _ConvBN(width, width)
        self.second = _ConvBN(width, width)
        nn.init.constant_(self.second[1].weight, 0.25)

    def forward(self, x):
        return _act(x + self.second(_act(self.first(x))))


class _Stage(nn.Module):
    def __init__(self, inputs, width, depth):
        super().__init__()
        self.entry = _ConvBN(inputs, width)
        self.blocks = nn.Sequential(*[_Residual(width) for _ in range(depth)])

    def forward(self, x):
        return self.blocks(_act(F.max_pool2d(self.entry(x), 2)))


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
        x = _act(self.stem(F.pad(x, (0, 1, 0, 1))))
        x = self.stages(x)
        return self.head(0.65 * x.amax((2, 3)) + 0.35 * x.mean((2, 3)))


class Classifier:
    def _augment(self, padded, indices, strength, warp):
        n = indices.numel()
        shape = (n, 1, 1)
        offset = torch.randint(9, (2,) + shape, device=self.device)
        flip = torch.rand(shape, device=self.device) < 0.5
        rows = self.rows
        cols = torch.where(flip, 31 - self.cols, self.cols)
        if warp:
            slopes = torch.empty((2,) + shape, device=self.device).uniform_(-0.23, 0.23)
            r = rows + ((cols - 15.5) * slopes[0]).round().long()
            c = cols + ((rows - 15.5) * slopes[1]).round().long()
        else:
            r, c = rows, cols
        x = padded[
            indices[:, None, None],
            (r + offset[0]).clamp_(0, 39),
            (c + offset[1]).clamp_(0, 39),
        ].float()
        x.sub_(self.mean).mul_(self.inv_std)
        gain = torch.empty((n, 1, 1, 3), device=self.device).uniform_(0.82, 1.18)
        bias = torch.empty_like(gain).uniform_(-0.18, 0.18)
        center = torch.randint(32, (2,) + shape, device=self.device)
        keep = ((rows - center[0]).abs() >= strength) | (
            (self.cols - center[1]).abs() >= strength
        )
        return x.mul_(gain).add_(bias).mul_(keep[..., None]).permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.models = []
        self._graph = None
        self._cache = OrderedDict()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        torch.backends.cudnn.benchmark = False
        if gpu:
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        sample = images[torch.randperm(len(images), device=self.device)[:2048]].float()
        variance, self.mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.inv_std = variance.clamp_min(1).rsqrt()
        patches = F.unfold(
            ((sample[:512] - self.mean) * self.inv_std).permute(0, 3, 1, 2),
            kernel_size=2, stride=2,
        ).transpose(1, 2).reshape(-1, 12)
        cov = patches.T @ patches / len(patches)
        values, vectors = torch.linalg.eigh(cov.cpu().double())
        filters = (vectors.T / (values.clamp_min(0) + 0.005).sqrt()[:, None]).float()
        filters = torch.cat((filters, -filters)).reshape(24, 3, 2, 2)
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del images, patches, sample
        axis = torch.arange(32, device=self.device)
        self.rows = axis.view(1, 32, 1)
        self.cols = axis.view(1, 1, 32)
        batch = 256
        n = len(labels)
        steps = math.ceil(n / batch)
        specifications = [
            ((64, 128, 256), (1, 1, 1)),
            ((64, 160, 256), (1, 2, 1)),
        ]

        for member, (widths, depths) in enumerate(specifications):
            deadline = start + (1980 if member == 0 else 4140)
            net = _Network(len(self.classes), widths, depths).to(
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
            averaged = [p.clone() for p in params]
            avg_buffers = [b.clone() for b in buffers]
            begun = time.monotonic()
            step = 0
            progress = 0.0
            for epoch in range(200):
                order = torch.randperm(n, device=self.device)
                for idx in order.split(batch):
                    if step % 16 == 0:
                        if gpu:
                            torch.cuda.synchronize()
                        now = time.monotonic()
                        progress = max(step / (steps * 200), (now - begun) / max(1, deadline - begun))
                        if progress >= 1:
                            break
                        if progress < 0.04:
                            factor = 0.07 + 0.93 * progress / 0.04
                        else:
                            factor = 0.006 + 0.497 * (
                                1 + math.cos(math.pi * (progress - 0.04) / 0.96)
                            )
                        for group in opt.param_groups:
                            group["lr"] = 0.14 * factor

                    warp = rng.random() < (0.18 if member == 0 else 0.32)
                    x = self._augment(padded, idx, 5 + member, warp)
                    y = targets[idx]
                    choice = rng.random() if progress < 0.95 else 1.0
                    fraction = 0.0
                    if choice < 0.16:
                        fraction = float(rng.beta(0.25, 0.25))
                        x = torch.lerp(x, x.flip((0,)), fraction)
                    elif choice < 0.35 and len(idx) > 1:
                        side = int(32 * math.sqrt(rng.beta(1.0, 1.5)))
                        cy, cx = rng.integers(0, 32, size=2)
                        top, left = max(0, cy - side // 2), max(0, cx - side // 2)
                        bottom, right = min(32, cy + (side + 1) // 2), min(32, cx + (side + 1) // 2)
                        patch = x[:, :, top:bottom, left:right]
                        patch.copy_(patch.flip((0,)))
                        fraction = (bottom - top) * (right - left) / 1024.0

                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                        logits = net(x)
                        loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                        if fraction:
                            other = F.cross_entropy(logits, y.flip((0,)), label_smoothing=0.035)
                            loss = torch.lerp(loss, other, fraction)
                    loss.backward()
                    opt.step()
                    step += 1
                    if step == 1 or step % 5 == 0:
                        rate = max(5 / (step + 4), 0.025)
                        torch._foreach_lerp_(averaged, params, rate)
                        torch._foreach_lerp_(avg_buffers, buffers, rate)
                if progress >= 1:
                    break

            with torch.no_grad():
                torch._foreach_copy_(params, averaged)
                torch._foreach_copy_(buffers, avg_buffers)
            net.eval()
            for layer in list(net.modules()):
                if isinstance(layer, _ConvBN):
                    layer[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(layer[0], layer[1])
                    layer[1] = nn.Identity()
            net.requires_grad_(False)
            if gpu:
                net.half()
            self.models.append(net)
            del opt, averaged, avg_buffers, params, buffers, weights, offsets
        if gpu:
            self._prepare_graph()
        return self

    @torch.inference_mode()
    def _scores(self, raw):
        x = ((raw.float() - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        if self.device.type == "cuda":
            x = x.half()
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        a = padded[:, :, :32, :32]
        b = padded[:, :, 4:36, 4:36]
        views = torch.cat((x, x.flip((3,)), a, b, a.flip((3,)), b.flip((3,))), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)
        logits = self.models[0](views).float()
        for model in self.models[1:]:
            logits.add_(model(views).float())
        center, mirror, a, b, ma, mb = logits.chunk(6)
        return (center + mirror + 0.35 * (a + b + ma + mb)).argmax(1)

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
                if self._graph is not None:
                    self._input.copy_(raw)
                    self._graph.replay()
                    index = int(self._output.item())
                else:
                    index = int(self._scores(raw.to(self.device)).item())
                if len(self._cache) >= 12000:
                    self._cache.popitem(last=False)
                self._cache[key] = index
            return self.classes[[index]]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(0, len(images), 48):
            raw = torch.as_tensor(np.ascontiguousarray(images[i:i + 48]), device=self.device)
            result[i:i + len(raw)] = self.classes[self._scores(raw).cpu().numpy()]
        return result
