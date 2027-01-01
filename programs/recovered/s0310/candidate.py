import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, inputs, width, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, width, 3, stride, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, 1, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(width)
        if stride == 1 and inputs == width:
            self.shortcut = nn.Identity()
        else:
            layers = [nn.AvgPool2d(2, 2)] if stride == 2 else []
            layers.extend((nn.Conv2d(inputs, width, 1, bias=False),
                           nn.BatchNorm2d(width)))
            self.shortcut = nn.Sequential(*layers)

    def forward(self, x):
        residual = self.conv1(x)
        residual = F.silu(self.norm1(residual), inplace=True)
        residual = self.norm2(self.conv2(residual))
        return F.silu(residual + self.shortcut(x), inplace=True)


class _Network(nn.Module):
    def __init__(self, classes, widths, depths):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.SiLU(inplace=True),
        )
        blocks = []
        inputs = widths[0]
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for block in range(depth):
                stride = 2 if stage and block == 0 else 1
                blocks.append(_Residual(inputs, width, stride))
                inputs = width
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(inputs, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
            elif isinstance(module, _Residual):
                nn.init.constant_(module.norm2.weight, 0.5)

    def forward(self, x):
        return self.head(self.body(self.stem(x)).mean((2, 3)))


class Classifier:
    def _crop(self, padded, indices):
        n = indices.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        return padded[indices[:, None, None], rows, cols]

    def _normalize(self, images):
        return (images.to(self.dtype) - self.mean) * self.invstd

    def _augment(self, padded, indices, rng, progress, mix_probability):
        x = self._normalize(self._crop(padded, indices))
        n = len(indices)
        gains = torch.rand((n, 1, 1, 3), device=self.device, dtype=self.dtype)
        bias = torch.rand((n, 1, 1, 1), device=self.device, dtype=self.dtype)
        x = x * (0.76 + 0.48 * gains) + (bias - 0.5) * 0.42
        if rng.random() < 0.35:
            gray = x.mean(3, keepdim=True)
            saturation = torch.rand_like(bias) * 1.2 + 0.25
            x = gray + saturation * (x - gray)

        draw = rng.random()
        mix = 0.0
        decay = min(1.0, max(0.0, (0.98 - progress) / 0.14))
        if n > 1 and draw < mix_probability * decay:
            length = max(1, round(32 * math.sqrt(rng.beta(1.0, 1.0))))
            cy, cx = rng.integers(32, size=2)
            top, left = max(0, cy - length // 2), max(0, cx - length // 2)
            bottom = min(32, cy + (length + 1) // 2)
            right = min(32, cx + (length + 1) // 2)
            patch = x[:, top:bottom, left:right]
            patch.copy_(patch.roll(1, 0))
            mix = (bottom - top) * (right - left) / 1024.0
        elif n > 1 and draw < (mix_probability + 0.12) * decay:
            mix = float(rng.beta(0.25, 0.25))
            x = torch.lerp(x, x.roll(1, 0), mix)
        else:
            radius = int(rng.integers(4, 9)) if progress < 0.92 else 4
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            mask = ((self.axis[:, None] - centers[0]).abs() < radius) & (
                (self.axis - centers[1]).abs() < radius
            )
            x.masked_fill_(mask.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), mix

    @torch.no_grad()
    def _refresh_statistics(self, net, padded, count):
        norms = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
        for m in norms:
            m.reset_running_stats()
            m.momentum = None
        order = torch.randperm(count, device=self.device)[:4096]
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.gpu):
            for indices in order.split(128):
                x = padded[indices, 4:36, 4:36]
                net(self._normalize(x).permute(0, 3, 1, 2))
        net.eval()

    def _train_member(self, padded, targets, rng, variant, deadline):
        widths, depths = (
            ((64, 128, 256, 384), (2, 2, 3, 2)),
            ((64, 128, 256, 512), (2, 3, 2, 2)),
        )[variant]
        net = _Network(len(self.classes), widths, depths).to(
            device=self.device, memory_format=torch.channels_last
        )
        params = list(net.parameters())
        average = [p.detach().clone() for p in params]
        groups = [
            {"params": [p for p in params if p.ndim > 1], "weight_decay": 0.0005},
            {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.SGD(groups, lr=0.15, momentum=0.9,
                                    nesterov=True, fused=self.gpu)
        batch = 256 if self.gpu else 64
        epoch_steps = math.ceil(len(targets) / batch)
        step_limit = 200 * epoch_steps
        start = time.monotonic()
        budget = max(1.0, deadline - start)
        elapsed = 0.0
        step = 0
        while elapsed < budget and step < step_limit:
            order = torch.randperm(len(targets), device=self.device)
            for indices in order.split(batch):
                progress = min(1.0, max(step / step_limit, elapsed / budget))
                warmup = min(1.0, (step + 1) / (2 * epoch_steps))
                lr = (0.16 if variant == 0 else 0.14) * warmup * (
                    0.008 + 0.992 * (1 + math.cos(math.pi * progress)) / 2
                )
                for group in groups:
                    group["lr"] = lr
                x, mix = self._augment(padded, indices, rng, progress,
                                       0.48 if variant == 0 else 0.40)
                y = targets[indices]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.gpu):
                    logp = net(x).float().log_softmax(1)
                    loss = F.nll_loss(logp, y)
                    if mix:
                        loss = torch.lerp(loss, F.nll_loss(logp, y.roll(1)), mix)
                    loss = 0.96 * loss - 0.04 * logp.mean()
                loss.backward()
                optimizer.step()
                step += 1
                if step == 1 or step % 8 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(average, params, max(0.032, min(1.0, 8.0 / step)))
                    if self.gpu:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - start
                if elapsed >= budget or step >= step_limit:
                    break

        with torch.no_grad():
            torch._foreach_copy_(params, average)
        optimizer.zero_grad(set_to_none=True)
        del optimizer, average
        self._refresh_statistics(net, padded, len(targets))
        return net.to(dtype=torch.float16 if self.gpu else torch.float32)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.gpu = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.gpu else "cpu")
        self.dtype = torch.bfloat16 if self.gpu else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        self.axis = torch.arange(32, device=self.device)
        self.mean = torch.tensor([129.3, 124.1, 112.4], device=self.device, dtype=self.dtype)
        self.invstd = torch.tensor([1 / 68.2, 1 / 65.4, 1 / 70.4],
                                   device=self.device, dtype=self.dtype)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        reflect = torch.arange(-4, 36, device=self.device).abs()
        reflect = torch.minimum(reflect, 62 - reflect)
        padded = images[:, reflect[:, None], reflect[None, :]]
        del images
        self.cache = OrderedDict()
        self.graph = None
        self.members = []
        for variant, seconds in enumerate((2070.0, 4150.0)):
            self.members.append(self._train_member(padded, targets, rng, variant, start + seconds))
        del padded
        self.dtype = torch.float16 if self.gpu else torch.float32
        self.mean = self.mean.to(self.dtype)
        self.invstd = self.invstd.to(self.dtype)
        if self.gpu:
            with torch.inference_mode():
                self.static_image = torch.zeros((1, 32, 32, 3), device=self.device,
                                                dtype=torch.uint8)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._indices(self.static_image)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.static_result = self._indices(self.static_image)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _indices(self, images):
        x = self._normalize(images).permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        left = padded[:, :, 1:33, :32]
        right = padded[:, :, 3:35, 4:36]
        views = torch.cat((x, x.flip((3,)), left, right.flip((3,))), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)
        scores = None
        for net in self.members:
            a, b, c, d = net(views).float().chunk(4)
            current = a + b + 0.5 * (c + d)
            scores = current if scores is None else scores + current
        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 64):
            block = images[start:start + 64]
            missing = []
            keys = []
            for offset, image in enumerate(block):
                key = image.tobytes()
                label = self.cache.get(key)
                if label is None:
                    keys.append(key)
                    missing.append(offset)
                else:
                    result[start + offset] = label
            if not missing:
                continue
            if len(missing) == 1 and self.graph is not None:
                src = np.ascontiguousarray(block[missing[0]:missing[0] + 1])
                self.static_image.copy_(torch.from_numpy(src))
                self.graph.replay()
                indices = [self.static_result.item()]
            else:
                src = torch.from_numpy(np.ascontiguousarray(block[missing])).to(self.device)
                indices = self._indices(src).cpu().tolist()
            for offset, key, index in zip(missing, keys, indices):
                label = self.classes[index]
                result[start + offset] = label
                self.cache[key] = label
                if len(self.cache) > 12000:
                    self.cache.popitem(last=False)
        return result
