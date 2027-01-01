import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ConvBN(nn.Sequential):
    def __init__(self, incoming, outgoing, kernel=3):
        super().__init__(
            nn.Conv2d(incoming, outgoing, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(outgoing),
        )


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1 = _ConvBN(width, width)
        self.conv2 = _ConvBN(width, width)
        nn.init.constant_(self.conv2[1].weight, 0.2)

    def forward(self, x):
        y = F.gelu(self.conv1(x), approximate="tanh")
        return F.gelu(x + self.conv2(y), approximate="tanh")


class _Stage(nn.Module):
    def __init__(self, incoming, width, depth):
        super().__init__()
        self.entry = _ConvBN(incoming, width)
        self.blocks = nn.Sequential(*[_Residual(width) for _ in range(depth)])

    def forward(self, x):
        x = F.max_pool2d(self.entry(x), 2)
        return self.blocks(F.gelu(x, approximate="tanh"))


class _Network(nn.Module):
    def __init__(self, nclasses, widths, depths):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        stages = []
        incoming = 24
        for width, depth in zip(widths, depths):
            stages.append(_Stage(incoming, width, depth))
            incoming = width
        self.stages = nn.Sequential(*stages)
        self.head = nn.Linear(incoming, nclasses)

    def forward(self, x):
        x = F.gelu(self.stem(F.pad(x, (0, 1, 0, 1))), approximate="tanh")
        x = self.stages(x)
        return self.head(0.5 * (x.amax((2, 3)) + x.mean((2, 3))))


class Classifier:
    def _augment(self, padded, idx, axis, radius):
        count = idx.numel()
        rows = axis.view(1, 32, 1)
        cols = axis.view(1, 1, 32)
        offsets = torch.randint(9, (2, count, 1, 1), device=self.device)
        flips = torch.rand((count, 1, 1), device=self.device) < 0.5
        x = padded[
            idx[:, None, None],
            rows + offsets[0],
            torch.where(flips, 31 - cols, cols) + offsets[1],
        ].float()
        x.sub_(self.mean).mul_(self.inv_std)
        gains = torch.empty((count, 1, 1, 3), device=self.device).uniform_(0.84, 1.16)
        bias = torch.empty_like(gains).uniform_(-0.16, 0.16)
        x.mul_(gains).add_(bias)
        center = torch.randint(32, (2, count, 1, 1), device=self.device)
        keep = ((rows - center[0]).abs() >= radius) | ((cols - center[1]).abs() >= radius)
        return x.mul_(keep.unsqueeze(-1)).permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        self.models = []
        self._cache = OrderedDict()
        self._graph = None
        torch.manual_seed(int(seed))
        torch.set_num_threads(1)
        rng = np.random.default_rng(int(seed))
        torch.backends.cudnn.benchmark = False
        if gpu:
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        count = len(encoded)
        sample_idx = torch.randperm(count, device=self.device)[:2048]
        sample = images[sample_idx].float()
        variance, self.mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.inv_std = variance.clamp_min(1).rsqrt()
        standardized = ((sample[:512] - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        patches = F.unfold(standardized, 2, stride=2).transpose(1, 2).reshape(-1, 12)
        cov = (patches.T @ patches) / len(patches)
        values, vectors = torch.linalg.eigh(cov.cpu().double())
        filters = (vectors.T * (values.clamp_min(0) + 0.008).rsqrt()[:, None]).float()
        filters = torch.cat((filters, -filters)).reshape(24, 3, 2, 2)
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del images, sample, standardized, patches

        axis = torch.arange(32, device=self.device)
        configurations = [
            ((64, 128, 256), (1, 2, 1)),
            ((64, 160, 320), (1, 1, 1)),
        ]
        batch = 256
        steps_per_epoch = math.ceil(count / batch)
        for member, (widths, depths) in enumerate(configurations):
            begun = time.monotonic()
            duration = (start + 4140 - begun) / (len(configurations) - member)
            deadline = begun + duration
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
                lr=0.12, momentum=0.9, nesterov=True, foreach=True,
            )
            params = [p.detach() for p in weights + offsets]
            buffers = [b for b in net.buffers() if b.is_floating_point()]
            averages = [p.clone() for p in params]
            buffer_averages = [b.clone() for b in buffers]
            step = 0
            finished = False
            max_epochs = 220
            for epoch in range(max_epochs):
                order = torch.randperm(count, device=self.device)
                for idx in order.split(batch):
                    if step % 12 == 0:
                        if gpu:
                            torch.cuda.synchronize()
                        now = time.monotonic()
                        if step and now >= deadline - 2:
                            finished = True
                            break
                        progress = min(1.0, max(
                            step / (max_epochs * steps_per_epoch),
                            (now - begun) / max(1.0, duration - 2),
                        ))
                        warmup = 0.04
                        if progress < warmup:
                            factor = 0.08 + 0.92 * progress / warmup
                        else:
                            phase = (progress - warmup) / (1.0 - warmup)
                            factor = 0.006 + 0.497 * (1.0 + math.cos(math.pi * phase))
                        for group in optimizer.param_groups:
                            group["lr"] = 0.14 * factor

                    y = targets[idx]
                    x = self._augment(padded, idx, axis, 5 + member)
                    choice = rng.random() if progress < 0.94 else 1.0
                    fraction = 0.0
                    if choice < 0.22:
                        side = max(1, int(32 * math.sqrt(rng.uniform(0.08, 0.75))))
                        top, left = rng.integers(33 - side, size=2)
                        region = x[:, :, top:top + side, left:left + side]
                        region.copy_(region.flip((0,)))
                        fraction = side * side / 1024.0
                    elif choice < 0.37:
                        fraction = float(rng.beta(0.25, 0.25))
                        x.lerp_(x.flip((0,)), fraction)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                        logits = net(x).float()
                        loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                        if fraction:
                            alternate = F.cross_entropy(logits, y.flip((0,)), label_smoothing=0.035)
                            loss = torch.lerp(loss, alternate, fraction)
                    loss.backward()
                    optimizer.step()
                    step += 1
                    if step == 1 or step % 5 == 0:
                        rate = max(5.0 / (step + 4), 0.025)
                        torch._foreach_lerp_(averages, params, rate)
                        torch._foreach_lerp_(buffer_averages, buffers, rate)
                if finished:
                    break

            with torch.no_grad():
                torch._foreach_copy_(params, averages)
                torch._foreach_copy_(buffers, buffer_averages)
            net.eval()
            for layer in list(net.modules()):
                if isinstance(layer, _ConvBN):
                    layer[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(layer[0], layer[1])
                    layer[1] = nn.Identity()
            net.requires_grad_(False)
            if gpu:
                net.half()
            self.models.append(net)
            del optimizer, weights, offsets, params, buffers, averages, buffer_averages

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
        b = padded[:, :, 4:, 4:]
        views = torch.cat((x, x.flip((3,)), a, b, a.flip((3,)), b.flip((3,))), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)
        scores = self.models[0](views).float()
        for model in self.models[1:]:
            scores.add_(model(views).float())
        direct, mirror, a, b, ma, mb = scores.chunk(6)
        return (3 * (direct + mirror) + a + b + ma + mb).argmax(1)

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
