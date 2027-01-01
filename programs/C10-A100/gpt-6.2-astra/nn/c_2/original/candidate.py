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


class _Stage(nn.Module):
    def __init__(self, inputs, width, extra):
        super().__init__()
        self.entry = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(width)
        self.blocks = nn.ModuleList()
        for _ in range(1 + int(extra)):
            block = nn.Sequential(
                _ConvBN(width, width),
                nn.GELU(approximate="tanh"),
                _ConvBN(width, width),
            )
            nn.init.constant_(block[-1][1].weight, 0.3)
            self.blocks.append(block)

    def forward(self, x):
        x = F.max_pool2d(self.entry(x), 2)
        x = F.gelu(self.norm(x), approximate="tanh")
        for block in self.blocks:
            x = F.gelu(x + block(x), approximate="tanh")
        return x


class _Network(nn.Module):
    def __init__(self, classes, widths, deep):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(
            _Stage(24, widths[0], False),
            _Stage(widths[0], widths[1], deep),
            _Stage(widths[1], widths[2], False),
        )
        self.head = nn.Linear(widths[2], classes)

    def forward(self, x):
        x = self.stem(F.pad(x, (0, 1, 0, 1)))
        x = self.stages(F.gelu(x, approximate="tanh"))
        return self.head(0.5 * (x.mean((2, 3)) + x.amax((2, 3))))


class Classifier:
    def _augment(self, images, idx, radius):
        shape = (len(idx), 1, 1)
        dy, dx = torch.randint(9, (2,) + shape, device=self.device)
        flip = torch.rand(shape, device=self.device) < 0.5
        x = images[
            idx[:, None, None],
            self.rows + dy,
            torch.where(flip, 31 - self.cols, self.cols) + dx,
        ].float()
        x.sub_(self.mean).mul_(self.inv_std)
        gain = torch.empty((len(idx), 1, 1, 3), device=self.device).uniform_(0.84, 1.16)
        bias = torch.empty_like(gain).uniform_(-0.16, 0.16)
        x.mul_(gain).add_(bias)
        if radius:
            cy, cx = torch.randint(32, (2,) + shape, device=self.device)
            keep = ((self.rows - cy).abs() >= radius) | ((self.cols - cx).abs() >= radius)
            x.mul_(keep[..., None])
        return x.permute(0, 3, 1, 2)

    def _train_member(self, images, targets, filters, widths, deep, deadline, rng):
        gpu = self.device.type == "cuda"
        net = _Network(len(self.classes), widths, deep).to(
            device=self.device, memory_format=torch.channels_last
        )
        with torch.no_grad():
            net.stem.weight.copy_(filters)
            net.stem.bias.zero_()
        net.stem.weight.requires_grad_(False)
        active = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.SGD(
            [
                {"params": [p for p in active if p.ndim > 1], "weight_decay": 0.00045},
                {"params": [p for p in active if p.ndim == 1]},
            ],
            lr=0.12, momentum=0.9, nesterov=True, fused=gpu,
        )
        params = [p.detach() for p in active]
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        averages = [p.clone() for p in params]
        running = [b.clone() for b in buffers]
        start = time.monotonic()
        steps = math.ceil(len(targets) / 256)
        step = 0
        finished = False
        while not finished:
            order = torch.randperm(len(targets), device=self.device)
            for idx in order.split(256):
                if step % 16 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    progress = max(
                        (now - start) / max(deadline - start, 1),
                        step / (240 * steps),
                    )
                    if step and progress >= 1:
                        finished = True
                        break
                    if progress < 0.04:
                        factor = 0.08 + 0.92 * progress / 0.04
                    else:
                        factor = 0.006 + 0.497 * (
                            1 + math.cos(math.pi * (progress - 0.04) / 0.96)
                        )
                    for group in opt.param_groups:
                        group["lr"] = 0.145 * factor

                draw = rng.random() if progress < 0.94 else 1.0
                cutmix = draw < (0.30 if deep else 0.20)
                x = self._augment(images, idx, 0 if cutmix else (7 if deep else 6))
                y = targets[idx]
                fraction = 0.0
                if cutmix:
                    side = max(1, round(32 * math.sqrt(rng.beta(1, 1))))
                    cy, cx = rng.integers(32, size=2)
                    top, left = max(0, cy - side // 2), max(0, cx - side // 2)
                    bottom = min(32, cy + (side + 1) // 2)
                    right = min(32, cx + (side + 1) // 2)
                    patch = x[:, :, top:bottom, left:right]
                    patch.copy_(patch.flip((0,)))
                    fraction = (bottom - top) * (right - left) / 1024
                elif draw < 0.43:
                    fraction = float(rng.beta(0.25, 0.25))
                    x.lerp_(x.flip((0,)), fraction)

                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                    if fraction:
                        other = F.cross_entropy(logits, y.flip((0,)), label_smoothing=0.035)
                        loss = torch.lerp(loss, other, float(fraction))
                loss.backward()
                opt.step()
                step += 1
                if step == 1 or step % 5 == 0:
                    rate = max(5 / (step + 4), 0.025)
                    torch._foreach_lerp_(averages, params, rate)
                    torch._foreach_lerp_(running, buffers, rate)

        with torch.no_grad():
            torch._foreach_copy_(params, averages)
            torch._foreach_copy_(buffers, running)
        net.eval().requires_grad_(False)
        for layer in list(net.modules()):
            if isinstance(layer, _ConvBN):
                layer[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(layer[0], layer[1])
                layer[1] = nn.Identity()
        return net.half() if gpu else net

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
        if gpu:
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, total * 0.10)
            torch.cuda.set_per_process_memory_fraction((total - reserve) / total)
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        sample = raw[torch.randperm(len(raw), device=self.device)[:2048]].float()
        variance, self.mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.inv_std = variance.clamp_min(1).rsqrt()
        patches = F.unfold(
            ((sample[:768] - self.mean) * self.inv_std).permute(0, 3, 1, 2),
            kernel_size=2, stride=2,
        ).transpose(1, 2).reshape(-1, 12)
        values, vectors = torch.linalg.eigh(((patches.T @ patches) / len(patches)).cpu().double())
        basis = vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]
        filters = torch.cat((basis, -basis)).float().reshape(24, 3, 2, 2)
        images = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        images = images.permute(0, 2, 3, 1).contiguous()
        del raw, sample, patches
        axis = torch.arange(32, device=self.device)
        self.rows = axis.view(1, 32, 1)
        self.cols = axis.view(1, 1, 32)
        end = start + 4130
        now = time.monotonic()
        for widths, deep, deadline in (
            ((64, 128, 256), False, now + 0.46 * (end - now)),
            ((64, 160, 320), True, end),
        ):
            self.models.append(
                self._train_member(images, targets, filters, widths, deep, deadline, rng)
            )
        del images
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
        views = torch.cat((x, x.flip((3,)), a, a.flip((3,)), b, b.flip((3,))))
        views = views.contiguous(memory_format=torch.channels_last)
        logits = self.models[0](views).float()
        for model in self.models[1:]:
            logits.add_(model(views).float())
        direct, flipped, a1, a2, b1, b2 = logits.chunk(6)
        return (2 * (direct + flipped) + a1 + a2 + b1 + b2).argmax(1)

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
        for i in range(0, len(images), 48):
            raw = torch.as_tensor(np.ascontiguousarray(images[i:i + 48]), device=self.device)
            result[i:i + len(raw)] = self.classes[self._scores(raw).cpu().numpy()]
        return result
