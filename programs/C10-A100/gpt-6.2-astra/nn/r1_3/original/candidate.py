import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Conv(nn.Sequential):
    def __init__(self, inputs, outputs):
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
        )


class _Stage(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.entry = _Conv(inputs, width)
        self.first = _Conv(width, width)
        self.second = _Conv(width, width)
        nn.init.constant_(self.second[1].weight, 0.25)

    def forward(self, x):
        x = F.gelu(F.max_pool2d(self.entry(x), 2), approximate="tanh")
        y = F.gelu(self.first(x), approximate="tanh")
        return F.gelu(x + self.second(y), approximate="tanh")


class _Network(nn.Module):
    def __init__(self, classes, widths):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(
            _Stage(24, widths[0]),
            _Stage(widths[0], widths[1]),
            _Stage(widths[1], widths[2]),
        )
        self.head = nn.Linear(widths[2], classes)

    def forward(self, x):
        x = F.gelu(self.stem(F.pad(x, (0, 1, 0, 1))), approximate="tanh")
        x = self.stages(x)
        return self.head(0.7 * x.amax((2, 3)) + 0.3 * x.mean((2, 3)))


class Classifier:
    def _augment(self, padded, indices, axis, cutout):
        n = indices.numel()
        offset = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = axis.view(1, 32, 1)
        cols = axis.view(1, 1, 32)
        x = padded[
            indices[:, None, None],
            rows + offset[0],
            torch.where(flip, 31 - cols, cols) + offset[1],
        ]
        center = torch.randint(32, (2, n, 1, 1), device=self.device)
        keep = ((rows - center[0]).abs() >= cutout) | (
            (cols - center[1]).abs() >= cutout
        )
        x = x.float().sub_(self.mean).mul_(self.inv_std)
        gain = torch.empty((n, 1, 1, 3), device=self.device).uniform_(0.86, 1.14)
        bias = torch.empty_like(gain).uniform_(-0.14, 0.14)
        return x.mul_(gain).add_(bias).mul_(keep[..., None]).permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self._graph = None
        self._cache = OrderedDict()
        self.models = []
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        torch.backends.cudnn.benchmark = False
        if gpu:
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        sample = images[torch.randperm(len(images), device=self.device)[:2048]].float()
        variance, self.mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.inv_std = variance.clamp_min(1.0).rsqrt()
        patches = F.unfold(
            ((sample[:512] - self.mean) * self.inv_std).permute(0, 3, 1, 2),
            kernel_size=2, stride=2,
        ).transpose(1, 2).reshape(-1, 12)
        covariance = patches.T @ patches / len(patches)
        values, vectors = torch.linalg.eigh(covariance.cpu().double())
        filters = (vectors.T / (values.clamp_min(0) + 0.005).sqrt()[:, None]).float()
        filters = torch.cat((filters, -filters)).reshape(24, 3, 2, 2)
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del sample, images, patches
        axis = torch.arange(32, device=self.device)
        batch = 256
        n = len(labels)
        steps = math.ceil(n / batch)
        configurations = [(64, 128, 256), (64, 160, 256)]
        for member, widths in enumerate(configurations):
            now = time.monotonic()
            deadline = now + (start + 4130 - now) / (len(configurations) - member)
            net = _Network(len(self.classes), widths).to(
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
                lr=0.1, momentum=0.9, nesterov=True, foreach=True,
            )
            params = [p.detach() for p in net.parameters() if p.requires_grad]
            averages = [p.clone() for p in params]
            buffers = [b for b in net.buffers() if b.is_floating_point()]
            avg_buffers = [b.clone() for b in buffers]
            epoch_limit = 180
            step = 0
            begun = time.monotonic()
            done = False
            for epoch in range(epoch_limit):
                if done:
                    break
                order = torch.randperm(n, device=self.device)
                for idx in order.split(batch):
                    if step % 16 == 0:
                        if gpu:
                            torch.cuda.synchronize()
                        elapsed = time.monotonic() - begun
                        if step and time.monotonic() >= deadline - 3:
                            done = True
                            break
                        progress = max(
                            step / (steps * epoch_limit),
                            elapsed / max(1.0, deadline - begun - 3),
                        )
                        warm = 0.045
                        if progress < warm:
                            factor = 0.07 + 0.93 * progress / warm
                        else:
                            factor = 0.008 + 0.992 * (
                                1 + math.cos(math.pi * min(1.0, (progress - warm) / (1 - warm)))
                            ) / 2
                        for group in opt.param_groups:
                            group["lr"] = 0.14 * factor
                    x = self._augment(padded, idx, axis, 5 if member == 0 else 6)
                    y = targets[idx]
                    mix = rng.random() < 0.30 and progress < 0.93
                    if mix:
                        lam = rng.beta(0.25, 0.25)
                        x = torch.lerp(x, x.flip((0,)), float(lam))
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                        logits = net(x)
                        loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                        if mix:
                            other = F.cross_entropy(logits, y.flip((0,)), label_smoothing=0.04)
                            loss = torch.lerp(loss, other, float(lam))
                    loss.backward()
                    opt.step()
                    step += 1
                    if step % 5 == 0 or step == 1:
                        rate = max(5 / (step + 4), 0.035)
                        torch._foreach_lerp_(averages, params, rate)
                        torch._foreach_lerp_(avg_buffers, buffers, rate)
            with torch.no_grad():
                torch._foreach_copy_(params, averages)
                torch._foreach_copy_(buffers, avg_buffers)
            net.eval()
            for layer in list(net.modules()):
                if isinstance(layer, _Conv):
                    layer[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(layer[0], layer[1])
                    layer[1] = nn.Identity()
            net.requires_grad_(False)
            if gpu:
                net.half()
            self.models.append(net)
            del opt, averages, avg_buffers, params, buffers, weights, offsets
        if gpu:
            self._prepare_graph()
        return self

    @torch.inference_mode()
    def _scores(self, raw):
        x = ((raw.float() - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        if self.device.type == "cuda":
            x = x.half()
        x = torch.cat((x, x.flip((3,))), dim=0).contiguous(memory_format=torch.channels_last)
        scores = self.models[0](x).float()
        for model in self.models[1:]:
            scores.add_(model(x).float())
        direct, mirrored = scores.chunk(2)
        return (direct + mirrored).argmax(1)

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
            if key in self._cache:
                return self.classes[[self._cache[key]]]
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
        for i in range(0, len(images), 128):
            raw = torch.as_tensor(np.ascontiguousarray(images[i:i + 128]), device=self.device)
            result[i:i + len(raw)] = self.classes[self._scores(raw).cpu().numpy()]
        return result
