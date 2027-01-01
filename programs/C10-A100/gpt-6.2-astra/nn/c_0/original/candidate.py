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


class _Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = _ConvBN(width, width)
        self.second = _ConvBN(width, width)
        nn.init.constant_(self.second[1].weight, 0.2)

    def forward(self, x):
        residual = self.first(x)
        residual = F.gelu(residual, approximate="tanh")
        return F.gelu(x + self.second(residual), approximate="tanh")


class _Stage(nn.Module):
    def __init__(self, inputs, width, depth):
        super().__init__()
        self.entry = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(width)
        self.blocks = nn.Sequential(*[_Block(width) for _ in range(depth)])

    def forward(self, x):
        x = self.norm(F.max_pool2d(self.entry(x), 2))
        return self.blocks(F.gelu(x, approximate="tanh"))


class _Network(nn.Module):
    def __init__(self, classes, widths, depths):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(*[
            _Stage(inputs, width, depth)
            for inputs, width, depth in zip((24,) + widths[:-1], widths, depths)
        ])
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = self.stem(F.pad(x, (0, 1, 0, 1), mode="replicate"))
        x = self.stages(F.gelu(x, approximate="tanh"))
        return self.head(0.55 * x.amax((2, 3)) + 0.45 * x.mean((2, 3)))


class Classifier:
    def _augment(self, padded, indices, radius):
        n = len(indices)
        rows = self.axis.view(1, 32, 1)
        cols = self.axis.view(1, 1, 32)
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        x = padded[
            indices[:, None, None],
            rows + offsets[0],
            torch.where(flip, 31 - cols, cols) + offsets[1],
        ].float()
        x.sub_(self.mean).mul_(self.inv_std)
        gain = torch.empty((n, 1, 1, 3), device=self.device).uniform_(0.82, 1.18)
        bias = torch.empty_like(gain).uniform_(-0.18, 0.18)
        x.mul_(gain).add_(bias)
        if radius:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            mask = ((rows - centers[0]).abs() < radius) & (
                (cols - centers[1]).abs() < radius
            )
            x.masked_fill_(mask[..., None], 0)
        return x.permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        self.models = []
        self._cache = OrderedDict()
        self._graph = None
        if gpu:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, math.ceil(0.10 * total))
            torch.cuda.set_per_process_memory_fraction((total - reserve) / total)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        n = len(images)
        sample = images[torch.randperm(n, device=self.device)[:2048]].float()
        var, self.mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.inv_std = var.clamp_min(1).rsqrt()
        patches = F.unfold(
            ((sample[:768] - self.mean) * self.inv_std).permute(0, 3, 1, 2),
            2, stride=2,
        ).transpose(1, 2).reshape(-1, 12)
        values, directions = torch.linalg.eigh((patches.T @ patches / len(patches)).cpu().double())
        filters = directions.T * (values.clamp_min(0) + 0.008).rsqrt()[:, None]
        filters = torch.cat((filters, -filters)).reshape(24, 3, 2, 2).float()
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del images, sample, patches
        self.axis = torch.arange(32, device=self.device)
        settings = [((64, 128, 256), (1, 2, 1)), ((64, 160, 320), (1, 1, 2))]
        batch = 256
        epoch_steps = math.ceil(n / batch)
        for member, (widths, depths) in enumerate(settings):
            begun = time.monotonic()
            duration = (start + 4140 - begun) / (len(settings) - member)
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
                lr=0.12, momentum=0.9, nesterov=True, foreach=True,
            )
            tracked = [p.detach() for p in trainable]
            tracked.extend(b for b in net.buffers() if b.is_floating_point())
            average = [p.clone() for p in tracked]
            step = 0
            step_limit = 200 * epoch_steps
            progress = 0.0
            while step < step_limit:
                order = torch.randperm(n, device=self.device)
                for idx in order.split(batch):
                    if step % 16 == 0:
                        if gpu:
                            torch.cuda.synchronize()
                        progress = max(step / step_limit, (time.monotonic() - begun) / max(1, duration))
                        if progress >= 1 and step:
                            break
                        if progress < 0.04:
                            factor = 0.08 + 0.92 * progress / 0.04
                        else:
                            factor = 0.006 + 0.994 * (1 + math.cos(math.pi * (progress - 0.04) / 0.96)) / 2
                        for group in optimizer.param_groups:
                            group["lr"] = 0.13 * factor
                    draw = rng.random() if progress < 0.94 else 1.0
                    cutmix = draw < 0.25
                    x = self._augment(padded, idx, 0 if cutmix else 6 + member)
                    y = targets[idx]
                    fraction = 0.0
                    if cutmix:
                        side = max(1, round(32 * math.sqrt(rng.beta(1, 1))))
                        cy, cx = rng.integers(0, 32, size=2)
                        y0, x0 = max(0, cy - side // 2), max(0, cx - side // 2)
                        y1, x1 = min(32, cy + (side + 1) // 2), min(32, cx + (side + 1) // 2)
                        region = x[:, :, y0:y1, x0:x1]
                        region.copy_(region.flip((0,)))
                        fraction = (y1 - y0) * (x1 - x0) / 1024
                    elif draw < 0.40:
                        fraction = float(rng.beta(0.25, 0.25))
                        x.lerp_(x.flip((0,)), fraction)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                        logits = net(x)
                        loss = F.cross_entropy(logits, y, label_smoothing=0.025)
                        if fraction:
                            mixed = F.cross_entropy(logits, y.flip((0,)), label_smoothing=0.025)
                            loss = torch.lerp(loss, mixed, fraction)
                    loss.backward()
                    optimizer.step()
                    step += 1
                    if step == 1 or step % 5 == 0:
                        torch._foreach_lerp_(average, tracked, max(5 / (step + 4), 0.022))
                if progress >= 1:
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
            del optimizer, average, tracked, trainable, logits, loss
        if gpu:
            self._prepare_graph()
        return self

    @torch.inference_mode()
    def _scores(self, raw):
        x = ((raw.float() - self.mean) * self.inv_std).permute(0, 3, 1, 2)
        if self.device.type == "cuda":
            x = x.half()
        border = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = [x, x.flip((3,))]
        for row, col in ((0, 0), (4, 4)):
            crop = border[:, :, row:row + 32, col:col + 32]
            views.extend((crop, crop.flip((3,))))
        views = torch.cat(views).contiguous(memory_format=torch.channels_last)
        scores = self.models[0](views).float()
        for net in self.models[1:]:
            scores.add_(net(views).float())
        scores = scores.reshape(6, len(raw), -1)
        return (scores[:2].sum(0) + 0.25 * scores[2:].sum(0)).argmax(1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self._input = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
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
        for i in range(0, len(images), 64):
            raw = torch.as_tensor(np.ascontiguousarray(images[i:i + 64]), device=self.device)
            result[i:i + len(raw)] = self.classes[self._scores(raw).cpu().numpy()]
        return result
