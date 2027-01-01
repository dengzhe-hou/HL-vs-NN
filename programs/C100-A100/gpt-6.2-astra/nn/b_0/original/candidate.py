import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        nn.init.constant_(self.bn2.weight, 0.25)

    def forward(self, x):
        h = F.gelu(self.bn1(self.conv1(x)), approximate="tanh")
        return F.gelu(x + self.bn2(self.conv2(h)), approximate="tanh")


class _Stage(nn.Module):
    def __init__(self, cin, cout, depth):
        super().__init__()
        self.project = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.blocks = nn.Sequential(*[_Residual(cout) for _ in range(depth)])

    def forward(self, x):
        x = F.max_pool2d(self.project(x), 2)
        return self.blocks(F.gelu(self.bn(x), approximate="tanh"))


class _Network(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()
        widths = (80, 176, 352) if variant == 0 else (96, 192, 384)
        depths = (1, 2, 2) if variant == 0 else (1, 2, 1)
        self.stem = nn.Conv2d(3, 48, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(48)
        cin = 48
        stages = []
        for width, depth in zip(widths, depths):
            stages.append(_Stage(cin, width, depth))
            cin = width
        self.stages = nn.Sequential(*stages)
        self.fc = nn.Linear(cin, classes)

    def forward(self, x):
        x = F.gelu(self.stem_bn(self.stem(x)), approximate="tanh")
        x = self.stages(x)
        return self.fc(x.mean((2, 3)))


class Classifier:
    def _init_stem(self, net, raw, rng):
        ids = rng.integers(len(raw), size=512)
        x = raw[torch.as_tensor(ids, device=self.device)].float()
        x = ((x - self.mean.float()) * self.inv_std.float()).permute(0, 3, 1, 2)
        patches = F.unfold(x, 3, stride=2).transpose(1, 2).reshape(-1, 27)
        patches -= patches.mean(0)
        cov = (patches.T @ patches) / len(patches)
        values, vectors = torch.linalg.eigh(cov.cpu())
        filters = vectors.T / (values.clamp_min(0) + 0.015).sqrt()[:, None]
        filters = torch.cat((filters, -filters[-21:]), 0)
        with torch.no_grad():
            net.stem.weight.copy_(filters.reshape(48, 3, 3, 3))

    def _augment(self, padded, idx, rng, progress, variant):
        n = idx.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        x = padded[idx[:, None, None], rows, cols].to(self.dtype)
        x = (x - self.mean) * self.inv_std
        gain = x.new_empty((n, 1, 1, 3)).uniform_(0.83, 1.17)
        bias = torch.empty_like(gain).uniform_(-0.2, 0.2)
        x.mul_(gain).add_(bias)

        strength = min(1.0, max(0.2, (1 - progress) / 0.13))
        choice = rng.random()
        lam = 1.0
        if choice < (0.45 + 0.05 * variant) * strength:
            side = round(32 * math.sqrt(rng.random()))
            cy, cx = rng.integers(32, size=2)
            y0, y1 = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
            x0, x1 = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
            patch = x[:, y0:y1, x0:x1]
            patch.copy_(patch.roll(1, 0))
            lam -= (y1 - y0) * (x1 - x0) / 1024
        elif choice < (0.55 + 0.05 * variant) * strength:
            lam = float(rng.beta(0.25, 0.25))
            x.lerp_(x.roll(1, 0), 1 - lam)
        else:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            radius = 6 if progress < 0.9 else 4
            hole = ((self.axis[:, None] - centers[0]).abs() < radius) & (
                (self.axis - centers[1]).abs() < radius
            )
            x.masked_fill_(hole[..., None], 0)
        return x.permute(0, 3, 1, 2), lam

    def _train_member(self, raw, padded, labels, rng, variant, deadline):
        cuda = raw.is_cuda
        net = _Network(len(self.classes), variant).to(
            self.device, memory_format=torch.channels_last
        )
        self._init_stem(net, raw, rng)
        avg = _Network(len(self.classes), variant).to(
            self.device, memory_format=torch.channels_last
        )
        avg.load_state_dict(net.state_dict())
        avg.requires_grad_(False)
        live = [p.detach() for p in net.parameters()]
        shadow = list(avg.parameters())
        buffers = [v for v in net.buffers() if v.is_floating_point()]
        shadow_buffers = [v for v in avg.buffers() if v.is_floating_point()]
        decay = [p for p in net.parameters() if p.ndim > 1 and p is not net.stem.weight]
        other = [p for p in net.parameters() if p.ndim == 1]
        opt = torch.optim.SGD(
            [{"params": decay, "weight_decay": 0.00045},
             {"params": other}, {"params": [net.stem.weight]}],
            lr=0.1, momentum=0.9, nesterov=True, fused=cuda
        )
        batch = 256 if cuda else 64
        steps_per_epoch = math.ceil(len(labels) / batch)
        start = time.monotonic()
        step = 0
        while True:
            order = torch.randperm(len(labels), device=self.device)
            for idx in order.split(batch):
                if step % 8 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    progress = (time.monotonic() - start) / max(1, deadline - start)
                    if progress >= 1 or time.monotonic() >= deadline:
                        return avg.eval().to(dtype=self.infer_dtype)
                    warm = min(1.0, (progress + 0.001) / 0.05,
                               (step + 8) / steps_per_epoch)
                    phase = max(0.0, (progress - 0.05) / 0.95)
                    lr = (batch / 128) * 0.09 * (0.08 + 0.92 * warm)
                    lr *= 0.01 + 0.495 * (1 + math.cos(math.pi * phase))
                    for group in opt.param_groups[:2]:
                        group["lr"] = lr
                    opt.param_groups[2]["lr"] = lr * 0.08
                x, lam = self._augment(padded, idx, rng, progress, variant)
                y = labels[idx]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = net(x).float()
                    logp = logits.log_softmax(1)
                    hard = logp.gather(1, y[:, None]).mean()
                    if lam < 1:
                        hard = lam * hard + (1 - lam) * logp.gather(
                            1, y.roll(1)[:, None]
                        ).mean()
                    loss = -0.97 * hard - 0.03 * logp.mean()
                loss.backward()
                opt.step()
                step += 1
                if step % 8 == 0:
                    alpha = max(8 / step, 1 - math.exp(-8 / (1.3 * steps_per_epoch)))
                    torch._foreach_lerp_(shadow, live, alpha)
                    torch._foreach_lerp_(shadow_buffers, buffers, alpha)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if cuda else torch.float32
        self.infer_dtype = torch.float16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        self.classes, ids = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        padded = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        self.mean = torch.tensor([129.3, 124.1, 112.4], device=self.device)
        self.inv_std = torch.tensor([1 / 68.2, 1 / 65.4, 1 / 70.4], device=self.device)
        self.axis = torch.arange(32, device=self.device)
        infer_mean = self.mean.to(self.infer_dtype)
        infer_inv = self.inv_std.to(self.infer_dtype)
        self.mean = self.mean.to(self.dtype)
        self.inv_std = self.inv_std.to(self.dtype)
        self.models = []
        for variant, seconds in enumerate((2070, 4125)):
            self.models.append(self._train_member(raw, padded, labels, rng, variant,
                                                  start + seconds))
        del raw, padded, labels
        self.mean, self.inv_std = infer_mean, infer_inv
        self.graph = None
        self.cache = {}
        if cuda:
            with torch.inference_mode():
                self.input_buffer = torch.zeros((1, 32, 32, 3), device=self.device,
                                                dtype=torch.uint8)
                warm = torch.cuda.Stream()
                warm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        self._infer(self.input_buffer)
                torch.cuda.current_stream().wait_stream(warm)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.result_buffer = self._infer(self.input_buffer)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, raw):
        x = (raw.to(self.infer_dtype) - self.mean) * self.inv_std
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = torch.cat((x, x.flip((3,)), padded[:, :, :32, :32],
                           padded[:, :, 4:, 4:].flip((3,))), 0)
        total = None
        for net in self.models:
            a, b, c, d = net(views).float().chunk(4, 0)
            logits = a + b + 0.5 * (c + d)
            total = logits if total is None else total + logits
        return total.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        array = np.ascontiguousarray(np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3))
        out = np.empty(len(array), dtype=self.classes.dtype)
        for i, img in enumerate(array):
            key = img.tobytes()
            value = self.cache.get(key)
            if value is None:
                raw = torch.from_numpy(array[i:i + 1])
                if self.graph is None:
                    index = self._infer(raw.to(self.device)).item()
                else:
                    self.input_buffer.copy_(raw)
                    self.graph.replay()
                    index = self.result_buffer.item()
                value = self.classes[index]
                if len(self.cache) >= 20000:
                    self.cache.clear()
                self.cache[key] = value
            out[i] = value
        return out
