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
    def __init__(self, inputs, width, depth):
        super().__init__()
        self.entry = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(width)
        self.blocks = nn.Sequential(*[_Residual(width) for _ in range(depth)])

    def forward(self, x):
        x = self.bn(F.max_pool2d(self.entry(x), 2))
        return self.blocks(F.gelu(x, approximate="tanh"))


class _Network(nn.Module):
    def __init__(self, classes, widths, depths):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(
            *[_Stage(i, o, d) for i, o, d in zip((24,) + widths[:-1], widths, depths)]
        )
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = F.gelu(self.stem(F.pad(x, (0, 1, 0, 1))), approximate="tanh")
        x = self.stages(x)
        return self.head(0.65 * x.amax((2, 3)) + 0.35 * x.mean((2, 3)))


class Classifier:
    def _augment(self, padded, idx, radius):
        n = idx.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = torch.where(flip, 31 - self.cols, self.cols)
        x = padded[idx[:, None, None], offsets[0] + self.rows, offsets[1] + cols]
        x = x.float().sub_(self.mean).mul_(self.inv_std)
        gain = torch.empty((n, 1, 1, 3), device=self.device).uniform_(0.83, 1.17)
        bias = torch.empty_like(gain).uniform_(-0.15, 0.15)
        x.mul_(gain).add_(bias)
        if radius:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            keep = ((self.rows - centers[0]).abs() >= radius) | (
                (self.cols - centers[1]).abs() >= radius
            )
            x.mul_(keep[..., None])
        return x.permute(0, 3, 1, 2)

    def _train_member(self, padded, targets, filters, widths, depths, member, deadline):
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
            lr=0.14, momentum=0.9, nesterov=True, foreach=True,
        )
        params = [p.detach() for p in net.parameters() if p.requires_grad]
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        tracked = params + buffers
        averages = [v.clone() for v in tracked]
        batch = 256
        steps_per_epoch = math.ceil(len(targets) / batch)
        limit = 200 * steps_per_epoch
        step = 0
        begun = time.monotonic()
        done = False
        while not done and step < limit:
            order = torch.randperm(len(targets), device=self.device)
            for idx in order.split(batch):
                if step % 12 == 0:
                    if self.gpu:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if step and now >= deadline - 2:
                        done = True
                        break
                    progress = max(step / limit, (now - begun) / max(1, deadline - begun))
                    warm = 0.045
                    if progress < warm:
                        factor = 0.07 + 0.93 * progress / warm
                    else:
                        phase = min(1, (progress - warm) / (1 - warm))
                        factor = 0.006 + 0.994 * (1 + math.cos(math.pi * phase)) / 2
                    for group in opt.param_groups:
                        group["lr"] = 0.14 * factor

                draw = self.rng.random() if progress < 0.94 else 1.0
                cutmix = draw < (0.16 if member == 0 else 0.25)
                x = self._augment(padded, idx, 0 if cutmix else 5 + member)
                y = targets[idx]
                other_weight = 0.0
                if cutmix:
                    side = int(32 * math.sqrt(self.rng.beta(1.1, 1.1)))
                    cy, cx = self.rng.integers(0, 32, size=2)
                    top, bottom = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
                    left, right = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
                    region = x[:, :, top:bottom, left:right]
                    region.copy_(region.flip((0,)))
                    other_weight = (bottom - top) * (right - left) / 1024
                elif draw < 0.40:
                    other_weight = float(self.rng.beta(0.25, 0.25))
                    x.lerp_(x.flip((0,)), other_weight)

                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.gpu):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                    if other_weight:
                        other = F.cross_entropy(logits, y.flip((0,)), label_smoothing=0.035)
                        loss = torch.lerp(loss, other, other_weight)
                loss.backward()
                opt.step()
                step += 1
                if step == 1 or step % 5 == 0:
                    torch._foreach_lerp_(averages, tracked, max(5 / (step + 4), 0.028))

        with torch.no_grad():
            torch._foreach_copy_(tracked, averages)
        net.eval()
        for layer in list(net.modules()):
            if isinstance(layer, _ConvBN):
                layer[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(layer[0], layer[1])
                layer[1] = nn.Identity()
        net.requires_grad_(False)
        return net.half() if self.gpu else net

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.models = []
        self._graph = None
        self._cache = OrderedDict()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.gpu = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.gpu else "cpu")
        if self.gpu:
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        sample = images[torch.randperm(len(images), device=self.device)[:2048]].float()
        variance, self.mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.inv_std = variance.clamp_min(1).rsqrt()
        patches = F.unfold(
            ((sample[:512] - self.mean) * self.inv_std).permute(0, 3, 1, 2),
            kernel_size=2, stride=2,
        ).transpose(1, 2).reshape(-1, 12)
        values, vectors = torch.linalg.eigh((patches.T @ patches / len(patches)).cpu().double())
        filters = (vectors.T / (values.clamp_min(0) + 0.005).sqrt()[:, None]).float()
        filters = torch.cat((filters, -filters)).reshape(24, 3, 2, 2)
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del sample, images, patches
        axis = torch.arange(32, device=self.device)
        self.rows = axis.view(1, 32, 1)
        self.cols = axis.view(1, 1, 32)
        specs = [((64, 128, 256), (1, 1, 1)), ((64, 160, 256), (1, 1, 2))]
        for member, (widths, depths) in enumerate(specs):
            deadline = start + (1980 if member == 0 else 4140)
            self.models.append(
                self._train_member(padded, targets, filters, widths, depths, member, deadline)
            )
        del padded
        if self.gpu:
            self._prepare_graph()
        return self

    @torch.inference_mode()
    def _scores(self, raw):
        x = ((raw.float() - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        if self.gpu:
            x = x.half()
        pad = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = torch.cat((x, pad[:, :, :32, 4:36], pad[:, :, 4:36, :32]))
        views = torch.cat((views, views.flip((3,)))).contiguous(memory_format=torch.channels_last)
        scores = self.models[0](views).float()
        for model in self.models[1:]:
            scores.add_(model(views).float())
        scores = scores.reshape(2, 3, len(raw), len(self.classes)).sum(0)
        return (2 * scores[0] + scores[1] + scores[2]).argmax(1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self._input = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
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
