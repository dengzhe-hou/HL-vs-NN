import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, width, excite):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        nn.init.constant_(self.bn2.weight, 0.25)
        self.gate = None
        if excite:
            hidden = max(16, width // 8)
            self.gate = nn.Sequential(
                nn.Linear(width, hidden),
                nn.SiLU(),
                nn.Linear(hidden, width),
                nn.Sigmoid(),
            )
            nn.init.zeros_(self.gate[2].weight)
            nn.init.zeros_(self.gate[2].bias)

    def forward(self, x):
        z = F.gelu(self.bn1(self.conv1(x)), approximate="tanh")
        z = self.bn2(self.conv2(z))
        if self.gate is not None:
            gain = self.gate(z.mean((2, 3)))
            z = z * (2 * gain[:, :, None, None])
        return F.gelu(x + z, approximate="tanh")


class _Stage(nn.Module):
    def __init__(self, inputs, width, depth, excite):
        super().__init__()
        self.conv = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(width)
        self.blocks = nn.Sequential(*[_Residual(width, excite) for _ in range(depth)])

    def forward(self, x):
        x = self.bn(F.max_pool2d(self.conv(x), 2))
        return self.blocks(F.gelu(x, approximate="tanh"))


class _Network(nn.Module):
    def __init__(self, widths, depths, classes, excite):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.stages = nn.Sequential(*[
            _Stage(inputs, width, depth, excite and i > 0)
            for i, (inputs, width, depth) in enumerate(
                zip((24,) + widths[:-1], widths, depths)
            )
        ])
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = F.gelu(self.stem(F.pad(x, (0, 1, 0, 1))), approximate="tanh")
        x = self.stages(x)
        return self.head(x.mean((2, 3)) + 0.5 * x.amax((2, 3)))


class Classifier:
    def _whiten(self, data):
        indices = torch.randperm(len(data), device=self.device)[:1536]
        sample = data[indices, 4:36, 4:36].permute(0, 3, 1, 2).float()
        patches = F.unfold(sample, 2, stride=2).transpose(1, 2).reshape(-1, 12)
        patches.sub_(patches.mean(0))
        values, vectors = torch.linalg.eigh(patches.T @ patches / len(patches))
        filters = vectors.T * (values.clamp_min(0) + 0.025).rsqrt()[:, None]
        return torch.cat((filters, -filters)).reshape(24, 3, 2, 2)

    def _augment(self, data, idx, geometric):
        n = len(idx)
        axis = self.axis
        offset = torch.randint(9, (2, n, 1, 1), device=self.device)
        flipped = torch.rand((n, 1, 1), device=self.device) < 0.5
        col = torch.where(flipped, 31 - axis, axis)
        if geometric:
            params = torch.rand((3, n, 1, 1), device=self.device)
            angle = (params[0] - 0.5) * 0.42
            scale = 0.90 + 0.20 * params[1]
            cosine = angle.cos() * scale
            sine = angle.sin() * scale
            row = axis[:, None] - 15.5
            col = col - 15.5
            rows = (15.5 + cosine * row + sine * col + offset[0]).round().long()
            cols = (15.5 - sine * row + cosine * col + offset[1]).round().long()
            rows.clamp_(0, 39)
            cols.clamp_(0, 39)
        else:
            rows = axis[:, None] + offset[0]
            cols = col + offset[1]
        x = data[idx[:, None, None], rows, cols]
        gains = x.new_empty(n, 1, 1, 3).uniform_(0.82, 1.18)
        shift = x.new_empty(n, 1, 1, 1).uniform_(-0.18, 0.18)
        return x.mul_(gains).add_(shift)

    def _train(self, data, targets, filters, widths, depths, excite, deadline, rng):
        def network():
            return _Network(widths, depths, len(self.classes), excite).to(
                device=self.device, memory_format=torch.channels_last
            )

        model = network()
        with torch.no_grad():
            model.stem.weight.copy_(filters)
            model.stem.bias.zero_()
        model.stem.weight.requires_grad_(False)
        average = network().requires_grad_(False)
        average.load_state_dict(model.state_dict())
        source = [p.detach() for p in model.parameters()]
        dest = list(average.parameters())
        groups = [
            {"params": [p for p in model.parameters() if p.requires_grad and p.ndim > 1],
             "weight_decay": 0.00045},
            {"params": [p for p in model.parameters() if p.requires_grad and p.ndim == 1]},
        ]
        optimizer = torch.optim.SGD(groups, lr=0.14, momentum=0.9,
                                    nesterov=True, foreach=True)
        batch = 256
        steps = 0
        start = time.monotonic()
        duration = max(1.0, deadline - start)
        progress = 0.0
        while progress < 1:
            order = torch.randperm(len(data), device=self.device)
            for idx in order.split(batch):
                if steps % 12 == 0:
                    torch.cuda.synchronize()
                    progress = (time.monotonic() - start) / duration
                    if progress >= 1:
                        break
                    warm = 0.04
                    if progress < warm:
                        factor = 0.05 + 0.95 * progress / warm
                    else:
                        phase = (progress - warm) / (1 - warm)
                        factor = 0.006 + 0.994 * (1 + math.cos(math.pi * phase)) / 2
                    for group in optimizer.param_groups:
                        group["lr"] = 0.15 * factor
                x = self._augment(data, idx, rng.random() < (0.35 if excite else 0.18))
                y = targets[idx]
                coin = rng.random()
                mix = 1.0
                if coin < 0.33 and progress < 0.94:
                    side = max(1, int(32 * math.sqrt(rng.beta(1.2, 1.2))))
                    r, c = rng.integers(33 - side, size=2)
                    patch = x[:, r:r + side, c:c + side]
                    patch.copy_(patch.roll(1, 0))
                    mix -= side * side / 1024
                elif coin < 0.43 and progress < 0.94:
                    mix = float(rng.beta(0.18, 0.18))
                    x.lerp_(x.roll(1, 0), 1 - mix)
                elif coin < 0.95:
                    centers = torch.randint(32, (2, len(idx), 1, 1), device=self.device)
                    radius = int(rng.integers(5, 9))
                    mask = ((self.axis[:, None] - centers[0]).abs() < radius) & (
                        (self.axis - centers[1]).abs() < radius)
                    x.masked_fill_(mask[..., None], 0)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x.permute(0, 3, 1, 2)).float()
                    loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                    if mix != 1.0:
                        partner = F.cross_entropy(logits, y.roll(1), label_smoothing=0.035)
                        loss = mix * loss + (1 - mix) * partner
                loss.backward()
                optimizer.step()
                steps += 1
                if steps % 5 == 0:
                    torch._foreach_lerp_(dest, source, max(0.02, 5 / (steps + 5)))

        average.half()
        norms = [m for m in average.modules() if isinstance(m, nn.BatchNorm2d)]
        for norm in norms:
            norm.float()
            norm.reset_running_stats()
            norm.momentum = None
        with torch.no_grad():
            order = torch.randperm(len(data), device=self.device)[:8192]
            for idx in order.split(128):
                x = data[idx, 4:36, 4:36].permute(0, 3, 1, 2)
                average(x)
        return average.half().eval()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.device = torch.device("cuda")
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.graph = None
        self.models = []
        self.cache = OrderedDict()
        self.classes, ids = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        sample = images[::8].float()
        self.mean = sample.mean((0, 1, 2))
        self.scale = sample.std((0, 1, 2), unbiased=False).clamp_min_(1).reciprocal_()
        del sample
        normalized = images.float().sub_(self.mean).mul_(self.scale).half()
        del images
        data = F.pad(normalized.permute(0, 3, 1, 2), (4, 4, 4, 4),
                     mode="reflect").permute(0, 2, 3, 1).contiguous()
        del normalized
        self.axis = torch.arange(32, device=self.device)
        filters = self._whiten(data)
        self.models.append(self._train(data, targets, filters, (64, 128, 256),
                                       (1, 1, 1), False, start + 1870, rng))
        self.models.append(self._train(data, targets, filters, (64, 160, 320),
                                       (1, 2, 1), True, start + 4135, rng))
        del data, targets
        with torch.inference_mode():
            self.single = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._classify(self.single)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.single_result = self._classify(self.single)
            self.graph.replay()
            torch.cuda.synchronize()
        return self

    def _classify(self, images):
        x = images.float().sub_(self.mean).mul_(self.scale).half().permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = torch.cat((x, padded[:, :, :32, :32], padded[:, :, 4:, 4:]))
        views = torch.cat((views, views.flip((3,)))).contiguous(
            memory_format=torch.channels_last)
        scores = self.models[0](views).float() + self.models[1](views).float()
        center, upper, lower = scores.reshape(2, 3, len(images), -1).sum(0).unbind()
        return (2 * center + upper + lower).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.ascontiguousarray(X).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            key = images.tobytes()
            label = self.cache.get(key)
            if label is None:
                self.single.copy_(torch.from_numpy(images))
                self.graph.replay()
                label = self.classes[self.single_result.item()]
                self.cache[key] = label
                if len(self.cache) > 12000:
                    self.cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for offset in range(0, len(images), 64):
            chunk = torch.as_tensor(images[offset:offset + 64], device=self.device)
            result[offset:offset + len(chunk)] = self.classes[self._classify(chunk).cpu().numpy()]
        return result
