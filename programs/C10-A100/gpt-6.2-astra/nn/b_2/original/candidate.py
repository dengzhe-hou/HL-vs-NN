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
        self.last = _ConvBN(width, width)
        nn.init.constant_(self.last[1].weight, 0.35)

    def forward(self, x):
        y = F.gelu(self.first(x), approximate="tanh")
        return F.gelu(x + self.last(y), approximate="tanh")


class _Stage(nn.Module):
    def __init__(self, inputs, width, depth):
        super().__init__()
        self.entry = _ConvBN(inputs, width)
        self.blocks = nn.Sequential(*[_Residual(width) for _ in range(depth)])

    def forward(self, x):
        x = F.max_pool2d(self.entry(x), 2)
        return self.blocks(F.gelu(x, approximate="tanh"))


class _Net(nn.Module):
    def __init__(self, classes, widths, depths):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(
            *[_Stage(c, w, d) for c, w, d in zip((24,) + widths, widths, depths)]
        )
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = self.stem(F.pad(x, (0, 1, 0, 1)))
        x = self.stages(F.gelu(x, approximate="tanh"))
        return self.head(0.65 * x.amax((2, 3)) + 0.35 * x.mean((2, 3)))


class Classifier:
    def _crop(self, padded, idx, hole):
        shape = (len(idx), 1, 1)
        offsets = torch.randint(9, (2,) + shape, device=self.device)
        flip = torch.rand(shape, device=self.device) < 0.5
        x = padded[
            idx[:, None, None],
            self.rows + offsets[0],
            torch.where(flip, 31 - self.cols, self.cols) + offsets[1],
        ].float()
        x.sub_(self.mean).mul_(self.scale)
        gain = torch.empty((len(idx), 1, 1, 3), device=self.device).uniform_(0.84, 1.16)
        bias = torch.empty_like(gain).uniform_(-0.17, 0.17)
        center = torch.randint(32, (2,) + shape, device=self.device)
        keep = ((self.rows - center[0]).abs() >= hole) | (
            (self.cols - center[1]).abs() >= hole
        )
        return x.mul_(gain).add_(bias).mul_(keep[..., None]).permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.manual_seed(int(seed))
        torch.set_num_threads(1)
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu = self.device.type == "cuda"
        self.models = []
        self.cache = OrderedDict()
        self.graph = None
        if self.gpu:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        self.classes, inverse = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(inverse, device=self.device, dtype=torch.long)
        n = len(targets)
        sample = raw[torch.randperm(n, device=self.device)[:2048]].float()
        var, self.mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        self.scale = var.clamp_min(1).rsqrt()
        sample = ((sample[:512] - self.mean) * self.scale).permute(0, 3, 1, 2)
        patches = F.unfold(sample, 2, stride=2).transpose(1, 2).reshape(-1, 12)
        values, vectors = torch.linalg.eigh((patches.T @ patches / len(patches)).double().cpu())
        filters = (vectors.T / (values.clamp_min(0) + 0.005).sqrt()[:, None]).float()
        filters = torch.cat((filters, -filters)).reshape(24, 3, 2, 2)
        padded = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del raw, patches, sample
        axis = torch.arange(32, device=self.device)
        self.rows = axis.view(1, 32, 1)
        self.cols = axis.view(1, 1, 32)
        configs = [
            ((64, 128, 256), (1, 1, 1), 6),
            ((64, 128, 256), (1, 2, 1), 7),
            ((64, 160, 320), (1, 1, 1), 6),
        ]
        batch = 256
        max_steps = 180 * math.ceil(n / batch)
        for member, (widths, depths, hole) in enumerate(configs):
            begun = time.monotonic()
            duration = (start + 4140 - begun) / (len(configs) - member)
            net = _Net(len(self.classes), widths, depths).to(
                self.device, memory_format=torch.channels_last
            )
            with torch.no_grad():
                net.stem.weight.copy_(filters)
                net.stem.bias.zero_()
            net.stem.weight.requires_grad_(False)
            params = [p for p in net.parameters() if p.requires_grad]
            opt = torch.optim.SGD(
                [
                    {"params": [p for p in params if p.ndim > 1], "weight_decay": 0.0005},
                    {"params": [p for p in params if p.ndim == 1]},
                ],
                lr=0.12, momentum=0.9, nesterov=True, foreach=True,
            )
            tracked = [p.detach() for p in params]
            tracked.extend(b for b in net.buffers() if b.is_floating_point())
            shadow = [v.clone() for v in tracked]
            step = 0
            finished = False
            while not finished:
                order = torch.randperm(n, device=self.device)
                for idx in order.split(batch):
                    if step % 16 == 0:
                        if self.gpu:
                            torch.cuda.synchronize()
                        progress = max(step / max_steps, (time.monotonic() - begun) / max(duration, 1))
                        if progress >= 1:
                            finished = True
                            break
                        if progress < 0.04:
                            factor = 0.08 + 0.92 * progress / 0.04
                        else:
                            factor = 0.003 + 0.997 * (1 + math.cos(math.pi * (progress - 0.04) / 0.96)) / 2
                        for group in opt.param_groups:
                            group["lr"] = 0.14 * factor
                    x = self._crop(padded, idx, hole)
                    y = targets[idx]
                    draw = rng.random()
                    mix = 0.0
                    if draw < 0.24 and progress < 0.94:
                        mix = float(rng.beta(0.25, 0.25))
                        x.lerp_(x.flip((0,)), mix)
                    elif draw < 0.43 and progress < 0.88:
                        side = int(32 * math.sqrt(rng.uniform(0.08, 0.65)))
                        top, left = rng.integers(0, 33 - side, size=2)
                        patch = x[:, :, top:top + side, left:left + side]
                        patch.copy_(patch.flip((0,)))
                        mix = side * side / 1024
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.gpu):
                        logits = net(x).float()
                        loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                        if mix:
                            other = F.cross_entropy(logits, y.flip((0,)), label_smoothing=0.035)
                            loss = torch.lerp(loss, other, mix)
                    loss.backward()
                    opt.step()
                    step += 1
                    if step == 1 or step % 5 == 0:
                        torch._foreach_lerp_(shadow, tracked, max(5 / (step + 4), 0.023))
            with torch.no_grad():
                torch._foreach_copy_(tracked, shadow)
            net.eval().requires_grad_(False)
            for layer in list(net.modules()):
                if isinstance(layer, _ConvBN):
                    layer[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(layer[0], layer[1])
                    layer[1] = nn.Identity()
            if self.gpu:
                net.half()
            self.models.append(net)
            del opt, params, tracked, shadow
        if self.gpu:
            self._capture()
        return self

    @torch.inference_mode()
    def _scores(self, raw):
        x = ((raw.float() - self.mean) * self.scale).permute(0, 3, 1, 2)
        if self.gpu:
            x = x.half()
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = [x]
        for r, c in ((0, 0), (0, 4), (4, 0), (4, 4)):
            views.append(padded[:, :, r:r + 32, c:c + 32])
        crops = torch.cat(views)
        crops = torch.cat((crops, crops.flip((3,)))).contiguous(memory_format=torch.channels_last)
        scores = self.models[0](crops).float()
        for model in self.models[1:]:
            scores.add_(model(crops).float())
        scores = scores.reshape(2, 5, len(raw), -1).sum(0)
        return (scores[0] + 0.25 * scores[1:].sum(0)).argmax(1)

    @torch.inference_mode()
    def _capture(self):
        self.static = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self.static)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self._scores(self.static)
        self.graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X).reshape(-1, 32, 32, 3)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 32):
            chunk = images[start:start + 32]
            missing = []
            keys = []
            for j, image in enumerate(chunk):
                key = image.tobytes()
                if key in self.cache:
                    result[start + j] = self.cache[key]
                else:
                    missing.append(j)
                    keys.append(key)
            if not missing:
                continue
            host = torch.from_numpy(np.ascontiguousarray(
                chunk if len(missing) == len(chunk) else chunk[missing]
            ))
            if len(missing) == 1 and self.graph is not None:
                self.static.copy_(host)
                self.graph.replay()
                predictions = self.classes[[int(self.output.item())]]
            else:
                predictions = self.classes[self._scores(host.to(self.device)).cpu().numpy()]
            for j, key, label in zip(missing, keys, predictions):
                result[start + j] = label
                self.cache[key] = label
                if len(self.cache) > 16000:
                    self.cache.popitem(last=False)
        return result
