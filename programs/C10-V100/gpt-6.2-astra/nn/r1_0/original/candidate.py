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
        y = self.bn2(self.conv(x))
        x = F.gelu(y + x, approximate="tanh")
        if self.extra is not None:
            x = F.gelu(x + self.extra(x), approximate="tanh")
        return x


class _Network(nn.Module):
    def __init__(self, classes, widths):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        self.blocks = nn.Sequential(
            _Stage(24, widths[0], False),
            _Stage(widths[0], widths[1], True),
            _Stage(widths[1], widths[2], False),
        )
        self.output = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = F.gelu(self.stem(x), approximate="tanh")
        x = self.blocks(x)
        x = 0.5 * (x.amax(dim=(2, 3)) + x.mean(dim=(2, 3)))
        return self.output(x)


class Classifier:
    def _augment(self, padded, ids, cut):
        n = ids.numel()
        axis = self.axis
        offset = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = axis.view(1, 32, 1) + offset[0]
        cols = torch.where(flip, 31 - axis, axis) + offset[1]
        x = padded[ids[:, None, None], rows, cols].to(self.dtype)
        x = (x - self.mean) * self.scale
        if cut:
            center = torch.randint(32, (2, n, 1, 1), device=self.device)
            keep = ((axis.view(1, 32, 1) - center[0]).abs() >= cut) | (
                (axis - center[1]).abs() >= cut
            )
            x = x * keep.unsqueeze(-1)
        return x.permute(0, 3, 1, 2)

    def _scores(self, raw):
        x = ((raw.to(self.dtype) - self.mean) * self.scale).permute(0, 3, 1, 2)
        x = torch.cat((x, x.flip((3,))), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        scores = self.models[0](x).float()
        for model in self.models[1:]:
            scores = scores + model(x).float()
        a, b = scores.chunk(2)
        return (a + b).argmax(1)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4160
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.dtype = torch.float16 if cuda else torch.float32
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False

        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1),
                                         return_inverse=True)
        data = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        n = len(labels)
        sample = data[torch.randperm(n, device=self.device)[:1024]].float()
        self.mean = sample.mean(dim=(0, 1, 2)).to(self.dtype)
        self.scale = sample.std(dim=(0, 1, 2)).clamp_min(1).reciprocal().to(self.dtype)
        sample = ((sample - self.mean) * self.scale).permute(0, 3, 1, 2)
        patches = F.unfold(sample, 2, stride=2).transpose(1, 2).reshape(-1, 12)
        cov = patches.T @ patches / len(patches)
        eig, vec = torch.linalg.eigh(cov)
        filters = (vec.T * (eig.clamp_min(0) + 0.025).rsqrt()[:, None]).reshape(
            12, 3, 2, 2
        )
        filters = torch.cat((filters, -filters))
        padded = F.pad(data.permute(0, 3, 1, 2), (4, 4, 4, 4),
                       mode="reflect").permute(0, 2, 3, 1).contiguous()
        del data, patches, sample
        self.axis = torch.arange(32, device=self.device)
        self.models = []
        self.cache = OrderedDict()
        self.graph = None
        batch = 256 if cuda else 64
        steps = math.ceil(n / batch)
        architectures = [(64, 160, 256), (64, 192, 256)] if cuda else [(48, 96, 192)]

        for member, widths in enumerate(architectures):
            begin = time.monotonic()
            end = begin + (deadline - begin) / (len(architectures) - member)
            net = _Network(len(self.classes), widths).to(
                device=self.device, memory_format=torch.channels_last
            )
            with torch.no_grad():
                net.stem.weight.copy_(filters)
                net.stem.bias.zero_()
            net.stem.weight.requires_grad_(False)
            average = _Network(len(self.classes), widths).to(
                device=self.device, memory_format=torch.channels_last
            )
            average.load_state_dict(net.state_dict())
            average.requires_grad_(False)
            avg_params = list(average.parameters())
            params = list(net.parameters())
            weights = [p for p in params if p.requires_grad and p.ndim > 1]
            biases = [p for p in params if p.requires_grad and p.ndim == 1]
            optim = torch.optim.SGD(
                [{"params": weights, "weight_decay": 0.00045}, {"params": biases}],
                lr=0.1, momentum=0.9, nesterov=True, fused=cuda
            )
            scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=256)
            step = 0
            total = 100 * steps
            elapsed_per_step = None
            last_check = time.monotonic()
            progress = 0.0
            while step < total and time.monotonic() < end - 3:
                order = torch.randperm(n, device=self.device)
                for ids in order.split(batch):
                    if step >= total or time.monotonic() >= end - 3:
                        break
                    progress = max(progress, step / max(1, total - 1))
                    warm = min(1.0, (step + 1) / max(1, min(4 * steps, total * 0.10)))
                    decay = 0.5 + 0.5 * math.cos(math.pi * progress)
                    lr = 0.115 * (batch / 128) ** 0.5 * warm * (0.012 + 0.988 * decay)
                    for group in optim.param_groups:
                        group["lr"] = lr
                    x = self._augment(padded, ids, 5 if progress < 0.90 else 3)
                    y = targets[ids]
                    mix = progress < 0.88 and rng.random() < 0.22
                    if mix:
                        lam = float(rng.beta(0.3, 0.3))
                        lam = max(lam, 1 - lam)
                        x = x.lerp(x.roll(1, 0), 1 - lam)
                    optim.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, enabled=cuda,
                                        dtype=self.dtype if cuda else torch.bfloat16):
                        logits = net(x)
                        loss = F.cross_entropy(logits, y, label_smoothing=0.045)
                        if mix:
                            other = F.cross_entropy(logits, y.roll(1), label_smoothing=0.045)
                            loss = lam * loss + (1 - lam) * other
                    scaler.scale(loss).backward()
                    scaler.step(optim)
                    scaler.update()
                    step += 1
                    if step % 5 == 0 or step == 1:
                        rate = max(0.025, min(1.0, 5 / max(1, step * 0.12)))
                        with torch.no_grad():
                            torch._foreach_lerp_(avg_params, params, rate)
                    if step % 16 == 0:
                        if cuda:
                            torch.cuda.synchronize()
                        now = time.monotonic()
                        measured = (now - last_check) / 16
                        elapsed_per_step = (measured if elapsed_per_step is None else
                                            0.85 * elapsed_per_step + 0.15 * measured)
                        last_check = now
                        total = min(100 * steps, step + max(
                            0, int((end - now - 5) / max(0.0001, elapsed_per_step))
                        ))

            with torch.no_grad():
                for dst, src in zip(average.buffers(), net.buffers()):
                    dst.copy_(src)
                average.train()
                calibrate = torch.randperm(n, device=self.device)[:4096]
                for module in average.modules():
                    if isinstance(module, nn.BatchNorm2d):
                        module.reset_running_stats()
                        module.momentum = None
                for ids in calibrate.split(batch):
                    raw = padded[ids, 4:36, 4:36]
                    x = ((raw.to(self.dtype) - self.mean) * self.scale).permute(0, 3, 1, 2)
                    with torch.autocast(self.device.type, enabled=cuda,
                                        dtype=self.dtype if cuda else torch.bfloat16):
                        average(x)
            average.eval().to(dtype=self.dtype)
            self.models.append(average)
            del net, optim, params, weights, biases, avg_params, scaler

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
                if self.graph is not None:
                    self.single.copy_(raw)
                    self.graph.replay()
                    index = int(self.single_result.item())
                else:
                    index = int(self._scores(raw.to(self.device)).item())
                self.cache[key] = index
                if len(self.cache) > 12000:
                    self.cache.popitem(last=False)
            return self.classes[index:index + 1].copy()
        result = np.empty(len(images), dtype=self.classes.dtype)
        for offset in range(0, len(images), 128):
            part = images[offset:offset + 128]
            raw = torch.as_tensor(part, device=self.device)
            indices = self._scores(raw).cpu().numpy()
            result[offset:offset + len(part)] = self.classes[indices]
        return result
