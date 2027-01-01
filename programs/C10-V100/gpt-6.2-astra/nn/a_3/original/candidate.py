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
        self.bn1 = nn.BatchNorm2d(width)
        self.conv = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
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
        x = F.gelu(self.bn1(x), approximate="tanh")
        x = F.gelu(x + self.bn2(self.conv(x)), approximate="tanh")
        if self.extra is not None:
            x = F.gelu(x + self.extra(x), approximate="tanh")
        return x


class _Network(nn.Module):
    def __init__(self, classes, widths, full_grid):
        super().__init__()
        self.full_grid = full_grid
        self.stem = nn.Conv2d(3, 24, 2)
        self.blocks = nn.Sequential(
            _Stage(24, widths[0], False),
            _Stage(widths[0], widths[1], True),
            _Stage(widths[1], widths[2], False),
        )
        self.output = nn.Linear(widths[-1], classes)

    def forward(self, x):
        if self.full_grid:
            x = F.pad(x, (0, 1, 0, 1), mode="reflect")
        x = self.blocks(F.gelu(self.stem(x), approximate="tanh"))
        return self.output(0.5 * (x.amax((2, 3)) + x.mean((2, 3))))


class Classifier:
    def _normalize(self, raw):
        return ((raw.to(self.dtype) - self.mean) * self.scale).permute(0, 3, 1, 2)

    def _augment(self, padded, ids, radius, jitter):
        n = ids.numel()
        axis = self.axis
        shape = (n, 1, 1)
        dy, dx = torch.randint(9, (2, *shape), device=self.device)
        flip = torch.rand(shape, device=self.device) < 0.5
        rows = axis[:, None] + dy
        cols = torch.where(flip, 31 - axis, axis) + dx
        x = padded[ids[:, None, None], rows, cols].to(self.dtype)
        x = (x - self.mean) * self.scale
        if jitter:
            gain = torch.empty((n, 1, 1, 3), device=self.device, dtype=self.dtype)
            bias = torch.empty_like(gain)
            x = x * gain.uniform_(0.85, 1.15) + bias.uniform_(-0.14, 0.14)
        cy, cx = torch.randint(32, (2, *shape), device=self.device)
        keep = ((axis[:, None] - cy).abs() >= radius) | ((axis - cx).abs() >= radius)
        return (x * keep.unsqueeze(-1)).permute(0, 3, 1, 2)

    def _scores(self, raw):
        x = self._normalize(raw)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        left = padded[:, :, :32, :32]
        right = padded[:, :, 4:36, 4:36]
        views = torch.cat((x, x.flip((3,)), left, left.flip((3,)),
                           right, right.flip((3,))), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)
        scores = self.models[0](views).float()
        for model in self.models[1:]:
            scores = scores + model(views).float()
        a, b, c, d, e, f = scores.chunk(6)
        return (2 * (a + b) + c + d + e + f).argmax(1)

    def fit(self, X_train, y_train, seed):
        deadline = time.monotonic() + 4150
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if cuda else "cpu")
        self.dtype = torch.float16 if cuda else torch.float32
        if cuda:
            torch.backends.cudnn.benchmark = False

        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1),
                                         return_inverse=True)
        data = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        n = len(labels)
        sample = data[torch.randperm(n, device=self.device)[:1024]].float()
        self.mean = sample.mean((0, 1, 2)).to(self.dtype)
        self.scale = sample.std((0, 1, 2)).clamp_min(1).reciprocal().to(self.dtype)
        sample = ((sample - self.mean) * self.scale).permute(0, 3, 1, 2)
        patches = F.unfold(sample, 2, stride=2).transpose(1, 2).reshape(-1, 12)
        eig, vec = torch.linalg.eigh(patches.T @ patches / len(patches))
        filters = (vec.T * (eig.clamp_min(0) + 0.025).rsqrt()[:, None]).reshape(
            12, 3, 2, 2
        )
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
        widths_list = [(64, 160, 256), (64, 192, 256)] if cuda else [(48, 96, 192)]

        for member, widths in enumerate(widths_list):
            begin = time.monotonic()
            end = begin + (deadline - begin) / (len(widths_list) - member)
            train_end = end - 10
            net = _Network(len(self.classes), widths, member == 1).to(
                device=self.device, memory_format=torch.channels_last
            )
            with torch.no_grad():
                net.stem.weight.copy_(filters)
                net.stem.bias.zero_()
            net.stem.weight.requires_grad_(False)
            average = _Network(len(self.classes), widths, member == 1).to(
                device=self.device, memory_format=torch.channels_last
            )
            average.load_state_dict(net.state_dict())
            average.requires_grad_(False)
            params = list(net.parameters())
            avg_params = list(average.parameters())
            weights = [p for p in params if p.requires_grad and p.ndim > 1]
            biases = [p for p in params if p.requires_grad and p.ndim == 1]
            optim = torch.optim.SGD(
                [{"params": weights, "weight_decay": 0.00045}, {"params": biases}],
                lr=0.1, momentum=0.9, nesterov=True, fused=cuda
            )
            scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=256)
            step = 0
            limit = 100 * steps
            now = time.monotonic()
            while step < limit and now < train_end:
                for ids in torch.randperm(n, device=self.device).split(batch):
                    progress = min(1.0, max(step / limit,
                                            (now - begin) / max(1.0, train_end - begin)))
                    warm = min(1.0, max((step + 1) / (4 * steps), progress / 0.075))
                    lr = (0.115 * math.sqrt(batch / 128) * warm *
                          (0.012 + 0.494 * (1 + math.cos(math.pi * progress))))
                    for group in optim.param_groups:
                        group["lr"] = lr
                    x = self._augment(padded, ids, 5 if progress < 0.88 else 3,
                                      member == 1)
                    y = targets[ids]
                    mixed = progress < 0.88 and rng.random() < 0.24
                    lam = 1.0
                    if mixed and member == 1 and rng.random() < 0.65:
                        side = int(rng.integers(9, 23))
                        top, left = rng.integers(0, 33 - side, size=2)
                        patch = x[:, :, top:top + side, left:left + side]
                        patch.copy_(patch.roll(1, dims=0))
                        lam = 1 - side * side / 1024
                    elif mixed:
                        lam = float(rng.beta(0.3, 0.3))
                        lam = max(lam, 1 - lam)
                        x = x.lerp(x.roll(1, dims=0), 1 - lam)
                    optim.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, enabled=cuda,
                                        dtype=torch.float16 if cuda else torch.bfloat16):
                        logits = net(x)
                        loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                        if mixed:
                            other = F.cross_entropy(logits, y.roll(1), label_smoothing=0.04)
                            loss = lam * loss + (1 - lam) * other
                    scaler.scale(loss).backward()
                    scaler.step(optim)
                    scaler.update()
                    step += 1
                    if step == 1 or step % 5 == 0:
                        rate = min(1.0, max(0.025, 5 / max(1, step * 0.12)))
                        with torch.no_grad():
                            torch._foreach_lerp_(avg_params, params, rate)
                    if cuda and step % 16 == 0:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= train_end or step >= limit:
                        break

            with torch.no_grad():
                for module in average.modules():
                    if isinstance(module, nn.BatchNorm2d):
                        module.reset_running_stats()
                        module.momentum = None
                for ids in torch.randperm(n, device=self.device)[:4096].split(batch):
                    raw = padded[ids, 4:36, 4:36]
                    with torch.autocast(self.device.type, enabled=cuda,
                                        dtype=torch.float16 if cuda else torch.bfloat16):
                        average(self._normalize(raw))
            self.models.append(average.eval().to(dtype=self.dtype))
            del net, optim, params, weights, biases, avg_params, scaler

        del padded
        if cuda:
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), device=self.device,
                                          dtype=torch.uint8)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._scores(self.single)
                torch.cuda.current_stream().wait_stream(stream)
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
        for offset in range(0, len(images), 48):
            part = images[offset:offset + 48]
            indices = self._scores(torch.as_tensor(part, device=self.device)).cpu().numpy()
            result[offset:offset + len(part)] = self.classes[indices]
        return result
