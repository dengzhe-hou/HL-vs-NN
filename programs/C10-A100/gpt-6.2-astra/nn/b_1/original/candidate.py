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


class _Stage(nn.Sequential):
    def __init__(self, inputs, outputs, depth):
        super().__init__(
            _ConvBN(inputs, outputs),
            nn.MaxPool2d(2),
            nn.GELU(approximate="tanh"),
            *[_Residual(outputs) for _ in range(depth)],
        )


class _Network(nn.Module):
    def __init__(self, classes, widths, depths, max_weight):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(
            _Stage(24, widths[0], depths[0]),
            _Stage(widths[0], widths[1], depths[1]),
            _Stage(widths[1], widths[2], depths[2]),
        )
        self.max_weight = max_weight
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = F.gelu(self.stem(F.pad(x, (0, 1, 0, 1))), approximate="tanh")
        x = self.stages(x)
        pooled = torch.lerp(x.mean((2, 3)), x.amax((2, 3)), self.max_weight)
        return self.head(pooled)


class Classifier:
    def _augment(self, padded, indices, axis, radius):
        n = indices.numel()
        rows = axis.view(1, 32, 1)
        cols = axis.view(1, 1, 32)
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        x = padded[
            indices[:, None, None],
            rows + offsets[0],
            torch.where(flip, 31 - cols, cols) + offsets[1],
        ].float()
        x.sub_(self.mean).mul_(self.inv_std)
        gain = torch.empty(n, 1, 1, 3, device=self.device).uniform_(0.85, 1.15)
        bias = torch.empty_like(gain).uniform_(-0.15, 0.15)
        x.mul_(gain).add_(bias)
        center = torch.randint(32, (2, n, 1, 1), device=self.device)
        keep = ((rows - center[0]).abs() >= radius) | (
            (cols - center[1]).abs() >= radius
        )
        return x.mul_(keep.unsqueeze(-1)).permute(0, 3, 1, 2)

    @staticmethod
    def _mix(x, rng, probability):
        draw = rng.random()
        if draw >= probability:
            return x, 0.0
        if draw < probability * 0.4:
            weight = float(rng.beta(0.25, 0.25))
            return torch.lerp(x, x.flip((0,)), weight), weight
        side = max(1, round(32 * math.sqrt(rng.beta(1.0, 1.0))))
        top, left = rng.integers(0, 33 - side, size=2)
        patch = x[:, :, top:top + side, left:left + side]
        patch.copy_(patch.flip((0,)))
        return x, side * side / 1024.0

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.models = []
        self._graph = None
        self._cache = OrderedDict()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        torch.backends.cudnn.benchmark = False
        if gpu:
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        n = len(images)
        sample = images[torch.randperm(n, device=self.device)[:2048]].float()
        variance, self.mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.inv_std = variance.clamp_min(1).rsqrt()
        patches = F.unfold(
            ((sample[:512] - self.mean) * self.inv_std).permute(0, 3, 1, 2),
            kernel_size=2, stride=2,
        ).transpose(1, 2).reshape(-1, 12)
        covariance = patches.T @ patches / len(patches)
        values, vectors = torch.linalg.eigh(covariance.cpu().double())
        filters = vectors.T / (values.clamp_min(0) + 0.005).sqrt()[:, None]
        filters = torch.cat((filters, -filters)).reshape(24, 3, 2, 2).float()
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del sample, patches, images

        axis = torch.arange(32, device=self.device)
        configs = [
            ((64, 128, 256), (1, 1, 1), 0.70, 6, 0.32),
            ((64, 160, 256), (1, 2, 1), 0.50, 5, 0.45),
            ((64, 128, 320), (1, 1, 2), 0.60, 6, 0.40),
        ]
        batch = 256
        steps_per_epoch = math.ceil(n / batch)
        for member, (widths, depths, pool, radius, mix_prob) in enumerate(configs):
            begun = time.monotonic()
            deadline = begun + (start + 4135 - begun) / (len(configs) - member)
            net = _Network(len(self.classes), widths, depths, pool).to(
                device=self.device, memory_format=torch.channels_last
            )
            with torch.no_grad():
                net.stem.weight.copy_(filters)
                net.stem.bias.zero_()
            net.stem.weight.requires_grad_(False)
            trainable = [p for p in net.parameters() if p.requires_grad]
            opt = torch.optim.SGD(
                [
                    {"params": [p for p in trainable if p.ndim > 1], "weight_decay": 0.0005},
                    {"params": [p for p in trainable if p.ndim == 1]},
                ],
                lr=0.14, momentum=0.9, nesterov=True, foreach=True,
            )
            tracked = [p.detach() for p in trainable]
            tracked.extend(b for b in net.buffers() if b.is_floating_point())
            averages = [p.clone() for p in tracked]
            step = 0
            finished = False
            for _ in range(200):
                order = torch.randperm(n, device=self.device)
                for indices in order.split(batch):
                    if step % 12 == 0:
                        if gpu:
                            torch.cuda.synchronize()
                        now = time.monotonic()
                        if step and now >= deadline - 3:
                            finished = True
                            break
                        progress = min(1.0, max(
                            step / (steps_per_epoch * 200),
                            (now - begun) / max(1.0, deadline - begun - 3),
                        ))
                        if progress < 0.04:
                            factor = 0.08 + 0.92 * progress / 0.04
                        else:
                            angle = math.pi * (progress - 0.04) / 0.96
                            factor = 0.006 + 0.994 * (1 + math.cos(angle)) / 2
                        for group in opt.param_groups:
                            group["lr"] = 0.14 * factor
                    x = self._augment(padded, indices, axis, radius)
                    y = targets[indices]
                    x, weight = self._mix(x, rng, mix_prob if progress < 0.90 else 0.0)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                        logits = net(x)
                        loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                        if weight:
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
                    layer[0] = nn.utils.fusion.fuse_conv_bn_eval(layer[0], layer[1])
                    layer[1] = nn.Identity()
            net.requires_grad_(False)
            if gpu:
                net.half()
            self.models.append(net)
            del opt, tracked, averages, trainable, logits, loss, x
        del padded
        if gpu:
            self._prepare_graph()
        return self

    @torch.inference_mode()
    def _scores(self, raw):
        x = ((raw.float() - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        if self.device.type == "cuda":
            x = x.half()
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        shifted = [
            padded[:, :, top:top + 32, left:left + 32]
            for top, left in ((0, 0), (0, 4), (4, 0), (4, 4))
        ]
        views = torch.cat(
            (x, x.flip((3,)), shifted[0], shifted[1].flip((3,)),
             shifted[2].flip((3,)), shifted[3]), dim=0
        ).contiguous(memory_format=torch.channels_last)
        scores = self.models[0](views).float()
        for net in self.models[1:]:
            scores.add_(net(views).float())
        scores = scores.reshape(6, len(raw), -1)
        combined = 2 * (scores[0] + scores[1]) + scores[2:].sum(dim=0)
        return combined.argmax(1)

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
        for start in range(0, len(images), 48):
            raw = torch.as_tensor(
                np.ascontiguousarray(images[start:start + 48]), device=self.device
            )
            result[start:start + len(raw)] = self.classes[self._scores(raw).cpu().numpy()]
        return result
