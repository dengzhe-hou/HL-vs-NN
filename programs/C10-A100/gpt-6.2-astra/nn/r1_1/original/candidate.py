import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Stage(nn.Module):
    def __init__(self, inputs, width, residual):
        super().__init__()
        self.down = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.extra = nn.Conv2d(width, width, 3, padding=1, bias=False) if residual else None
        self.bn3 = nn.BatchNorm2d(width) if residual else None

    def forward(self, x):
        x = F.gelu(self.bn1(F.max_pool2d(self.down(x), 2)), approximate="tanh")
        y = F.gelu(self.bn2(self.conv(x)), approximate="tanh")
        if self.extra is not None:
            y = x + F.gelu(self.bn3(self.extra(y)), approximate="tanh")
        return y


class _Network(nn.Module):
    def __init__(self, classes, widths, filters):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2, bias=True)
        with torch.no_grad():
            self.stem.weight.copy_(filters)
            self.stem.bias.zero_()
        self.stages = nn.Sequential(
            _Stage(24, widths[0], False),
            _Stage(widths[0], widths[1], True),
            _Stage(widths[1], widths[2], True),
        )
        self.head = nn.Linear(widths[2], classes, bias=False)

    def forward(self, x):
        x = F.gelu(self.stem(x), approximate="tanh")
        x = self.stages(x)
        x = 0.65 * x.amax((2, 3)) + 0.35 * x.mean((2, 3))
        return self.head(x)


class Classifier:
    @staticmethod
    def _filters(x):
        patches = F.unfold(x[:1024].float(), kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        values, vectors = torch.linalg.eigh(patches.T @ patches / len(patches))
        filters = (vectors.T / (values.clamp_min(0) + 0.02).sqrt()[:, None]).reshape(12, 3, 2, 2)
        return torch.cat((filters, -filters)).cpu()

    def _augment(self, padded, ids, rng):
        size = len(ids)
        offsets = torch.randint(9, (2, size, 1, 1), device=self.device)
        flip = torch.rand(size, 1, 1, device=self.device) < 0.5
        rows = offsets[0] + self.axis[:, None]
        cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        x = padded[ids[:, None, None], rows, cols]
        color = torch.empty(size, 1, 1, 3, device=self.device, dtype=x.dtype)
        x = x * color.uniform_(0.85, 1.15)
        x.add_(color.uniform_(-0.18, 0.18))
        centers = torch.randint(32, (2, size, 1, 1), device=self.device)
        radius = int(rng.integers(4, 8))
        mask = ((self.axis[:, None] - centers[0]).abs() < radius) & (
            (self.axis - centers[1]).abs() < radius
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
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        sample = images[::max(1, len(images) // 2048)].float()
        self.mean = sample.mean((0, 1, 2))
        self.scale = sample.std((0, 1, 2), unbiased=False).clamp_min(1).reciprocal()
        del sample
        dtype = torch.float16 if gpu else torch.float32
        clean = ((images.float() - self.mean) * self.scale).to(dtype).permute(0, 3, 1, 2)
        del images
        filters = self._filters(clean)
        padded = F.pad(clean, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1).contiguous()
        self.axis = torch.arange(32, device=self.device)
        self.models = []
        self.graph = None
        batch = 256 if gpu else 64
        steps = math.ceil(len(clean) / batch)
        widths_list = [(64, 128, 256), (64, 160, 320)] if gpu else [(64, 128, 256)]
        for member, widths in enumerate(widths_list):
            deadline = start + 4110 * (member + 1) / len(widths_list)
            net = _Network(len(self.classes), widths, filters).to(
                self.device, memory_format=torch.channels_last
            )
            avg = _Network(len(self.classes), widths, filters).to(
                self.device, memory_format=torch.channels_last
            )
            avg.load_state_dict(net.state_dict())
            avg.requires_grad_(False)
            decay = [p for name, p in net.named_parameters() if p.ndim > 1 and name != "stem.weight"]
            other = [p for p in net.parameters() if p.ndim == 1]
            optimizer = torch.optim.SGD(
                [{"params": decay, "weight_decay": 0.0005},
                 {"params": other}, {"params": [net.stem.weight]}],
                lr=0.12, momentum=0.9, nesterov=True, fused=gpu,
            )
            params = list(net.parameters())
            averages = list(avg.parameters())
            t0 = time.monotonic()
            planned = 160 * steps
            step = 0
            while step < planned and time.monotonic() < deadline - 12:
                order = torch.randperm(len(clean), device=self.device)
                for ids in order.split(batch):
                    if step % 24 == 0:
                        if gpu:
                            torch.cuda.synchronize()
                        now = time.monotonic()
                        if now >= deadline - 12:
                            break
                        if step >= 24:
                            rate = step / max(now - t0, 1e-4)
                            planned = min(160 * steps, step + max(1, int((deadline - now - 12) * rate)))
                    progress = min(1.0, step / max(planned, 1))
                    warm = 0.045
                    factor = min(1.0, (progress + 0.002) / warm)
                    factor *= 0.008 + 0.992 * (1 + math.cos(math.pi * max(0., progress - warm) / (1 - warm))) / 2
                    for group, base in zip(optimizer.param_groups, (0.12, 0.085, 0.006)):
                        group["lr"] = base * factor
                    x = self._augment(padded, ids, rng)
                    y = targets[ids]
                    mixed = rng.random() < 0.26 and len(ids) > 1
                    if mixed:
                        side = int(rng.integers(9, 25))
                        top, left = rng.integers(0, 33 - side, size=2)
                        patch = x[:, :, top:top + side, left:left + side]
                        patch.copy_(patch.roll(1, 0))
                        fraction = (side / 32) ** 2
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                        logits = net(x.float())
                        loss = F.cross_entropy(logits.float(), y, label_smoothing=0.035)
                        if mixed:
                            loss = (1 - fraction) * loss + fraction * F.cross_entropy(
                                logits.float(), y.roll(1), label_smoothing=0.035
                            )
                    loss.backward()
                    optimizer.step()
                    step += 1
                    if step % 5 == 0:
                        with torch.no_grad():
                            weight = max(5 / (step + 4), min(1., 5 / max(10., min(steps * 2, planned * 0.035))))
                            torch._foreach_lerp_(averages, params, weight)
                    if step >= planned:
                        break
            if step < 5:
                avg.load_state_dict(net.state_dict())
            del optimizer, params, averages, net
            with torch.no_grad():
                for mod in avg.modules():
                    if isinstance(mod, nn.BatchNorm2d):
                        mod.reset_running_stats()
                        mod.momentum = None
                ids = torch.randperm(len(clean), device=self.device)[:4096]
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    for chunk in ids.split(batch):
                        avg(clean[chunk].float().contiguous(memory_format=torch.channels_last))
            avg.eval().to(dtype=dtype)
            self.models.append(avg)
        del clean, padded
        self.dtype = dtype
        if gpu:
            self.static_input = torch.empty((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
            self.static_input.zero_()
            with torch.inference_mode():
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._classify(self.static_input)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.static_result = self._classify(self.static_input)
        return self

    def _classify(self, images):
        x = ((images.float() - self.mean) * self.scale).to(self.dtype)
        x = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        scores = self.models[0](x).float()
        for model in self.models[1:]:
            scores.add_(model(x).float())
        a, b = scores.chunk(2, dim=0)
        return (a + b).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        data = np.asarray(X)
        if len(data) == 0:
            return self.classes[:0].copy()
        if len(data) == 1 and self.graph is not None:
            self.static_input.copy_(torch.from_numpy(np.ascontiguousarray(data)), non_blocking=True)
            self.graph.replay()
            return self.classes[self.static_result.cpu().numpy()]
        result = []
        for offset in range(0, len(data), 128):
            part = torch.as_tensor(np.ascontiguousarray(data[offset:offset + 128]), device=self.device)
            result.append(self._classify(part).cpu().numpy())
        return self.classes[np.concatenate(result)]
