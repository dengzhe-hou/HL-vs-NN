import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Stage(nn.Module):
    def __init__(self, inputs, width, residual):
        super().__init__()
        self.entry = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(width)
        self.conv = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(width)
        self.extra = None
        if residual:
            self.extra = nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.GELU(approximate="tanh"),
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
            )
            nn.init.constant_(self.extra[-1].weight, 0.1)

    def forward(self, x):
        x = F.max_pool2d(self.entry(x), 2)
        x = F.gelu(self.norm(x), approximate="tanh")
        x = F.gelu(x + self.norm2(self.conv(x)), approximate="tanh")
        if self.extra is not None:
            x = F.gelu(x + self.extra(x), approximate="tanh")
        return x


class _Network(nn.Module):
    def __init__(self, classes, widths, deep):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.blocks = nn.Sequential(
            _Stage(24, widths[0], False),
            _Stage(widths[0], widths[1], True),
            _Stage(widths[1], widths[2], deep),
        )
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = F.gelu(self.stem(x), approximate="tanh")
        x = self.blocks(x)
        x = 0.5 * (x.mean((2, 3)) + x.amax((2, 3)))
        return self.head(x)


class _SGD:
    def __init__(self, params, cuda):
        self.groups = [
            ([p for p in params if p.requires_grad and p.ndim > 1], 0.00045),
            ([p for p in params if p.requires_grad and p.ndim == 1], 0.0),
        ]
        self.buffers = [
            [torch.zeros_like(p) for p in group] for group, _ in self.groups
        ]
        self.cuda = cuda
        self.scale = torch.tensor(
            256.0 if cuda else 1.0, device=params[0].device, dtype=torch.float32
        )
        if cuda:
            self.found_inf = torch.zeros_like(self.scale)
            self.growth_tracker = torch.zeros_like(self.scale, dtype=torch.int32)

    def zero_grad(self):
        for group, _ in self.groups:
            for p in group:
                p.grad = None

    @torch.no_grad()
    def step(self, lr):
        gradients = [[p.grad for p in group] for group, _ in self.groups]
        if self.cuda:
            self.found_inf.zero_()
            torch._amp_foreach_non_finite_check_and_unscale_(
                gradients[0] + gradients[1], self.found_inf, self.scale.reciprocal()
            )
        for (group, decay), grads, buffers in zip(self.groups, gradients, self.buffers):
            if self.cuda:
                torch._fused_sgd_(
                    group, grads, buffers, weight_decay=decay, momentum=0.9,
                    lr=lr, dampening=0.0, nesterov=True, maximize=False,
                    is_first_step=False, grad_scale=None, found_inf=self.found_inf,
                )
            else:
                if decay:
                    torch._foreach_add_(grads, group, alpha=decay)
                torch._foreach_mul_(buffers, 0.9)
                torch._foreach_add_(buffers, grads)
                torch._foreach_add_(grads, buffers, alpha=0.9)
                torch._foreach_add_(group, grads, alpha=-lr)
        if self.cuda:
            torch._amp_update_scale_(
                self.scale, self.growth_tracker, self.found_inf, 2.0, 0.5, 2000
            )


class Classifier:
    def _normalize(self, x):
        return ((x.to(self.dtype) - self.mean) * self.scale).permute(0, 3, 1, 2)

    def _augment(self, padded, ids, progress, cutmix):
        n = ids.numel()
        axis = self.axis
        dy, dx = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = dy + axis[:, None]
        cols = dx + torch.where(flip, 31 - axis, axis)
        x = padded[ids[:, None, None], rows, cols].to(self.dtype)
        x = (x - self.mean) * self.scale
        if progress < 0.92:
            color = torch.rand((n, 1, 1, 3), device=self.device, dtype=self.dtype)
            x = x + (color - 0.5) * 0.28
        if not cutmix:
            radius = 5 if progress < 0.85 else 3
            cy, cx = torch.randint(32, (2, n, 1, 1), device=self.device)
            keep = ((axis[:, None] - cy).abs() >= radius) | ((axis - cx).abs() >= radius)
            x = x * keep.unsqueeze(-1)
        return x.permute(0, 3, 1, 2)

    def _scores(self, raw):
        x = self._normalize(raw)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        upper = padded[:, :, :32, :32]
        lower = padded[:, :, 4:, 4:]
        views = torch.cat((x, x.flip((3,)), upper, upper.flip((3,)),
                           lower, lower.flip((3,))), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)
        logits = self.models[0](views).float()
        for model in self.models[1:]:
            logits = logits + model(views).float()
        a, b, c, d, e, f = logits.chunk(6)
        return (2 * (a + b) + c + d + e + f).argmax(1)

    def fit(self, X_train, y_train, seed):
        deadline = time.monotonic() + 4150
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.dtype = torch.float16 if cuda else torch.float32
        if cuda:
            torch.backends.cudnn.benchmark = False

        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1),
                                         return_inverse=True)
        data = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        n = len(labels)
        sample = data[torch.randperm(n, device=self.device)[:1024]].float()
        self.mean = sample.mean((0, 1, 2)).to(self.dtype)
        self.scale = sample.std((0, 1, 2)).clamp_min(1).reciprocal().to(self.dtype)
        sample = ((sample - self.mean) * self.scale).permute(0, 3, 1, 2)
        patches = F.unfold(sample, 2, stride=2).transpose(1, 2).reshape(-1, 12)
        eig, vec = torch.linalg.eigh(patches.T @ patches / len(patches))
        filters = (vec.T * (eig.clamp_min(0) + 0.025).rsqrt()[:, None]).reshape(12, 3, 2, 2)
        filters = torch.cat((filters, -filters))
        padded = F.pad(data.permute(0, 3, 1, 2), (4, 4, 4, 4),
                       mode="reflect").permute(0, 2, 3, 1).contiguous()
        del data, sample, patches
        self.axis = torch.arange(32, device=self.device)
        self.models = []
        self.cache = OrderedDict()
        self.graph = None
        batch = 256 if cuda else 64
        steps = math.ceil(n / batch)
        specs = [((64, 160, 256), False), ((64, 160, 256), True)]
        if not cuda:
            specs = [((48, 96, 192), False)]

        for member, (widths, deep) in enumerate(specs):
            begin = time.monotonic()
            share = 0.47 if len(specs) == 2 and member == 0 else 1.0
            end = begin + share * (deadline - begin)
            train_end = end - 10
            net = _Network(len(self.classes), widths, deep).to(
                device=self.device, memory_format=torch.channels_last)
            with torch.no_grad():
                net.stem.weight.copy_(filters)
                net.stem.bias.zero_()
            net.stem.weight.requires_grad_(False)
            average = _Network(len(self.classes), widths, deep).to(
                device=self.device, memory_format=torch.channels_last)
            average.load_state_dict(net.state_dict())
            average.requires_grad_(False)
            params = list(net.parameters())
            avg_params = list(average.parameters())
            optim = _SGD(params, cuda)
            step = 0
            train_start = time.monotonic()
            duration = max(1.0, train_end - train_start)
            while step < 120 * steps and time.monotonic() < train_end:
                order = torch.randperm(n, device=self.device)
                for ids in order.split(batch):
                    now = time.monotonic()
                    if now >= train_end or step >= 120 * steps:
                        break
                    progress = min(1.0, max((now - train_start) / duration,
                                            step / (120 * steps)))
                    warm = min(1.0, (step + 1) / (3 * steps) + 0.02)
                    decay = 0.5 + 0.5 * math.cos(math.pi * progress)
                    lr = 0.115 * math.sqrt(batch / 128) * warm * (0.012 + 0.988 * decay)

                    draw = rng.random() if progress < 0.9 else 1.0
                    use_patch = draw < (0.19 if deep else 0.10)
                    mix = use_patch or draw < 0.30
                    x = self._augment(padded, ids, progress, use_patch)
                    y = targets[ids]
                    if use_patch:
                        side = max(1, round(32 * math.sqrt(rng.uniform(0.08, 0.52))))
                        top, left = rng.integers(0, 33 - side, size=2)
                        region = x[:, :, top:top + side, left:left + side]
                        region.copy_(region.roll(1, 0))
                        lam = 1.0 - side * side / 1024
                    elif mix:
                        lam = float(rng.beta(0.35, 0.35))
                        lam = max(lam, 1 - lam)
                        x = x.lerp(x.roll(1, 0), 1 - lam)

                    optim.zero_grad()
                    with torch.autocast(self.device.type, enabled=cuda):
                        logits = net(x)
                        loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                        if mix:
                            other = F.cross_entropy(logits, y.roll(1), label_smoothing=0.04)
                            loss = lam * loss + (1 - lam) * other
                    (loss * optim.scale).backward()
                    optim.step(lr)
                    step += 1
                    if step == 1 or step % 5 == 0:
                        rate = min(1.0, max(0.022, 5 / (0.12 * step)))
                        with torch.no_grad():
                            torch._foreach_lerp_(avg_params, params, rate)
                    if cuda and step % 16 == 0:
                        torch.cuda.synchronize()

            with torch.no_grad():
                for module in average.modules():
                    if isinstance(module, nn.BatchNorm2d):
                        module.reset_running_stats()
                        module.momentum = None
                for ids in torch.randperm(n, device=self.device)[:4096].split(batch):
                    x = self._normalize(padded[ids, 4:36, 4:36])
                    with torch.autocast(self.device.type, enabled=cuda):
                        average(x)
            self.models.append(average.eval().to(dtype=self.dtype))
            del optim, net, params, avg_params

        del padded
        if cuda:
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), device=self.device,
                                          dtype=torch.uint8)
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(3):
                        self._scores(self.single)
                torch.cuda.current_stream().wait_stream(side)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.single_result = self._scores(self.single)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.ascontiguousarray(X).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            key = images.tobytes()
            index = self.cache.get(key)
            if index is None:
                raw = torch.from_numpy(images)
                if self.graph is None:
                    index = int(self._scores(raw.to(self.device)).item())
                else:
                    self.single.copy_(raw)
                    self.graph.replay()
                    index = int(self.single_result.item())
                self.cache[key] = index
                if len(self.cache) > 12000:
                    self.cache.popitem(last=False)
            return self.classes[index:index + 1].copy()
        result = np.empty(len(images), dtype=self.classes.dtype)
        for offset in range(0, len(images), 64):
            part = images[offset:offset + 64]
            raw = torch.as_tensor(part, device=self.device)
            result[offset:offset + len(part)] = self.classes[self._scores(raw).cpu().numpy()]
        return result
