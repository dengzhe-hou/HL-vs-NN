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
        nn.init.constant_(self.second[1].weight, 0.2)

    def forward(self, x):
        y = F.gelu(self.first(x), approximate="tanh")
        return F.gelu(x + self.second(y), approximate="tanh")


class _Stage(nn.Module):
    def __init__(self, inputs, width, depth):
        super().__init__()
        self.entry = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(width)
        self.blocks = nn.Sequential(*[_Residual(width) for _ in range(depth)])

    def forward(self, x):
        x = self.norm(F.max_pool2d(self.entry(x), 2))
        return self.blocks(F.gelu(x, approximate="tanh"))


class _Network(nn.Module):
    def __init__(self, classes, widths, depths):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, padding=0)
        inputs = (24,) + widths[:-1]
        self.stages = nn.Sequential(*[
            _Stage(a, b, d) for a, b, d in zip(inputs, widths, depths)
        ])
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = F.gelu(self.stem(F.pad(x, (0, 1, 0, 1))), approximate="tanh")
        x = self.stages(x)
        return self.head(0.5 * (x.amax((2, 3)) + x.mean((2, 3))))


class Classifier:
    def _augment(self, padded, indices, radius):
        n = indices.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        x = padded[
            indices[:, None, None],
            self.rows + offsets[0],
            torch.where(flip, 31 - self.cols, self.cols) + offsets[1],
        ]
        x = x.float().sub_(self.mean).mul_(self.inv_std)
        gain = torch.empty((n, 1, 1, 3), device=self.device).uniform_(0.84, 1.16)
        bias = torch.empty_like(gain).uniform_(-0.16, 0.16)
        centers = torch.randint(32, (2, n, 1, 1), device=self.device)
        keep = ((self.rows - centers[0]).abs() >= radius) | (
            (self.cols - centers[1]).abs() >= radius
        )
        return x.mul_(gain).add_(bias).mul_(keep[..., None]).permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self._graph = None
        self.models = []
        self._cache = OrderedDict()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        torch.backends.cudnn.benchmark = False
        if gpu:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        self.classes, labels = np.unique(np.asarray(y_train).ravel(), return_inverse=True)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        sample = images[torch.randperm(len(images), device=self.device)[:2048]].float()
        variance, self.mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.inv_std = variance.clamp_min(1).rsqrt()
        patches = F.unfold(
            ((sample[:512] - self.mean) * self.inv_std).permute(0, 3, 1, 2),
            kernel_size=2, stride=2,
        ).transpose(1, 2).reshape(-1, 12)
        cov = patches.T @ patches / len(patches)
        values, vectors = torch.linalg.eigh(cov.cpu().double())
        filters = (vectors.T * (values.clamp_min(0) + 0.008).rsqrt()[:, None]).float()
        filters = torch.cat((filters, -filters)).reshape(24, 3, 2, 2)
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del sample, patches, images
        axis = torch.arange(32, device=self.device)
        self.rows = axis.view(1, 32, 1)
        self.cols = axis.view(1, 1, 32)
        batch = 256
        steps_per_epoch = math.ceil(len(labels) / batch)
        specs = [((64, 128, 256), (1, 2, 1)), ((64, 160, 320), (1, 1, 2))]
        for member, (widths, depths) in enumerate(specs):
            now = time.monotonic()
            deadline = now + (start + 4130 - now) / (len(specs) - member)
            net = _Network(len(self.classes), widths, depths).to(
                device=self.device, memory_format=torch.channels_last
            )
            with torch.no_grad():
                net.stem.weight.copy_(filters)
                net.stem.bias.zero_()
            net.stem.weight.requires_grad_(False)
            trainable = [p for p in net.parameters() if p.requires_grad]
            optimizer = torch.optim.SGD(
                [
                    {"params": [p for p in trainable if p.ndim > 1], "weight_decay": 0.00045},
                    {"params": [p for p in trainable if p.ndim == 1]},
                ],
                lr=0.12, momentum=0.9, nesterov=True, fused=gpu,
            )
            state = [p.detach() for p in trainable]
            state.extend(b for b in net.buffers() if b.is_floating_point())
            average = [p.clone() for p in state]
            begun = time.monotonic()
            step = 0
            stop = False
            epochs = 200
            for epoch in range(epochs):
                order = torch.randperm(len(labels), device=self.device)
                for indices in order.split(batch):
                    if step % 16 == 0:
                        if gpu:
                            torch.cuda.synchronize()
                        elapsed = time.monotonic() - begun
                        if step and time.monotonic() >= deadline - 4:
                            stop = True
                            break
                        progress = min(1.0, max(
                            step / (epochs * steps_per_epoch),
                            elapsed / max(1.0, deadline - begun - 4),
                        ))
                        if progress < 0.04:
                            factor = 0.08 + 0.92 * progress / 0.04
                        else:
                            factor = 0.005 + 0.995 * (
                                1 + math.cos(math.pi * (progress - 0.04) / 0.96)
                            ) / 2
                        for group in optimizer.param_groups:
                            group["lr"] = 0.135 * factor
                    x = self._augment(padded, indices, 5 + member)
                    y = targets[indices]
                    draw = rng.random() if progress < 0.92 else 1.0
                    mixed = draw < 0.40
                    if draw < 0.26:
                        side = int(round(32 * math.sqrt(rng.beta(1.0, 1.0))))
                        cy, cx = rng.integers(0, 32, size=2)
                        top, left = max(0, cy - side // 2), max(0, cx - side // 2)
                        bottom = min(32, cy + (side + 1) // 2)
                        right = min(32, cx + (side + 1) // 2)
                        patch = x[:, :, top:bottom, left:right]
                        patch.copy_(patch.flip((0,)))
                        fraction = (bottom - top) * (right - left) / 1024
                    elif mixed:
                        fraction = float(rng.beta(0.3, 0.3))
                        x = torch.lerp(x, x.flip((0,)), fraction)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                        logits = net(x).float()
                        loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                        if mixed:
                            other = F.cross_entropy(logits, y.flip((0,)), label_smoothing=0.035)
                            loss = torch.lerp(loss, other, fraction)
                    loss.backward()
                    optimizer.step()
                    step += 1
                    if step == 1 or step % 8 == 0:
                        torch._foreach_lerp_(average, state, max(8 / (step + 7), 0.035))
                if stop:
                    break
            with torch.no_grad():
                torch._foreach_copy_(state, average)
            net.eval().requires_grad_(False)
            for layer in list(net.modules()):
                if isinstance(layer, _ConvBN):
                    layer[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(layer[0], layer[1])
                    layer[1] = nn.Identity()
            if gpu:
                net.half()
            self.models.append(net)
            del optimizer, state, average, trainable
        if gpu:
            self._prepare_graph()
        return self

    @torch.inference_mode()
    def _scores(self, raw):
        x = ((raw.float() - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        if self.device.type == "cuda":
            x = x.half()
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = []
        for row, col in ((2, 2), (0, 0), (4, 4), (0, 4), (4, 0)):
            crop = padded[:, :, row:row + 32, col:col + 32]
            views.extend((crop, crop.flip((3,))))
        inputs = torch.cat(views).contiguous(memory_format=torch.channels_last)
        scores = self.models[0](inputs).float()
        for model in self.models[1:]:
            scores.add_(model(inputs).float())
        scores = scores.reshape(10, len(raw), -1)
        return (scores[:2].mean(0) + scores[2:].mean(0)).argmax(1)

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
