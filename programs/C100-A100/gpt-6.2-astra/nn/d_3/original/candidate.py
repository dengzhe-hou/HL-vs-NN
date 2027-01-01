import math
import time
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = nn.Identity() if cin == cout else nn.Sequential(
            nn.AvgPool2d(stride),
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
        )

    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)), inplace=True)
        return F.silu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        layers = []
        cin = 64
        for width, count in ((64, 1), (128, 2), (256, 3), (384, 2)):
            for _ in range(count):
                layers.append(_Block(cin, width, 1 if cin == width else 2))
                cin = width
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(cin, classes)

    def forward(self, x):
        return self.head(self.layers(self.stem(x)).mean((2, 3)))


class Classifier:
    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        self.classes, targets = np.unique(np.asarray(y_train).reshape(-1),
                                          return_inverse=True)
        targets = torch.as_tensor(targets, dtype=torch.long, device=self.device)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        n = len(raw)
        sample = raw[::8].float()
        self.mean = sample.mean((0, 1, 2))
        self.scale = sample.std((0, 1, 2), unbiased=False).clamp_min_(1).reciprocal_()
        del sample
        padded = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4),
                       mode="reflect").permute(0, 2, 3, 1).contiguous()
        del raw
        self.net = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last)
        avg = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last)
        avg.load_state_dict(self.net.state_dict())
        avg.requires_grad_(False)
        online = list(self.net.parameters())
        averaged = list(avg.parameters())
        buffers = [v for v in self.net.buffers() if v.is_floating_point()]
        avg_buffers = [v for v in avg.buffers() if v.is_floating_point()]
        batch = 256
        steps = math.ceil(n / batch)
        peak_lr = 0.16
        decay = [p for p in online if p.ndim > 1]
        plain = [p for p in online if p.ndim == 1]
        opt = torch.optim.SGD([{"params": decay, "weight_decay": 0.0005},
                               {"params": plain}], lr=peak_lr, momentum=0.9,
                              nesterov=True, fused=gpu)
        axis = torch.arange(32, device=self.device)
        row = axis.view(1, 32, 1)
        col = axis.view(1, 1, 32)
        deadline = start + 4150
        durations = []
        progress = 0.0
        epoch = 0
        update = 0
        while epoch < 240 and progress < 1.0:
            tick = time.monotonic()
            remaining = deadline - tick
            estimate = float(np.median(durations[-4:])) if durations else 30.0
            if durations and remaining < estimate * 1.04:
                break
            epochs_left = max(1, min(240 - epoch, int(remaining / max(estimate, 0.1))))
            increment = (1.0 - progress) / epochs_left
            order = torch.randperm(n, device=self.device)
            for j, idx in enumerate(order.split(batch)):
                b = len(idx)
                phase = min(1.0, progress + increment * j / steps)
                warm = min(1.0, (epoch + (j + 1) / steps + 0.05) / 3.0)
                lr = peak_lr * warm * (0.005 + 0.995 * (1 + math.cos(math.pi * phase)) / 2)
                for group in opt.param_groups:
                    group["lr"] = lr
                shifts = torch.randint(9, (2, b, 1, 1), device=self.device)
                flip = torch.rand((b, 1, 1), device=self.device) < 0.5
                x = padded[idx[:, None, None], row + shifts[0],
                           torch.where(flip, 31 - col, col) + shifts[1]].float()
                x.sub_(self.mean).mul_(self.scale)
                gain = torch.empty((b, 1, 1, 3), device=self.device).uniform_(0.85, 1.15)
                bias = torch.empty_like(gain).uniform_(-0.14, 0.14)
                x.mul_(gain).add_(bias)
                y = targets[idx]
                p = rng.random()
                lam = 1.0
                if p < 0.45 and phase < 0.94:
                    side = round(32 * math.sqrt(1 - rng.beta(1, 1)))
                    cy, cx = rng.integers(32, size=2)
                    y0, y1 = max(0, cy-side//2), min(32, cy+(side+1)//2)
                    x0, x1 = max(0, cx-side//2), min(32, cx+(side+1)//2)
                    patch = x[:, y0:y1, x0:x1]
                    patch.copy_(patch.flip((0,)))
                    lam = 1 - (y1-y0)*(x1-x0)/1024
                elif p < 0.60 and phase < 0.94:
                    lam = float(rng.beta(0.2, 0.2))
                    x.lerp_(x.flip((0,)), 1 - lam)
                else:
                    cy = torch.randint(32, (b, 1, 1), device=self.device)
                    cx = torch.randint(32, (b, 1, 1), device=self.device)
                    mask = ((row-cy).abs() < 5) & ((col-cx).abs() < 5)
                    x.masked_fill_(mask.unsqueeze(-1), 0)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = self.net(x.permute(0, 3, 1, 2))
                logits = logits.float()
                loss = F.cross_entropy(logits, y, label_smoothing=0.045)
                if lam < 1:
                    loss = lam * loss + (1-lam) * F.cross_entropy(
                        logits, y.flip((0,)), label_smoothing=0.045)
                loss.backward()
                opt.step()
                update += 1
                if update % 5 == 0 or j == steps - 1:
                    alpha = min(1.0, max(5 / (steps * 1.5), 10 / update))
                    with torch.no_grad():
                        torch._foreach_lerp_(averaged, online, alpha)
                        torch._foreach_lerp_(avg_buffers, buffers, alpha)
                if j % 32 == 31:
                    if gpu:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        break
            if gpu:
                torch.cuda.synchronize()
            durations.append(time.monotonic() - tick)
            progress = min(1.0, progress + increment)
            epoch += 1
        self.net = avg.eval()
        del opt, online, averaged, buffers, avg_buffers, decay, plain, padded
        self.graph = None
        self._cached = lru_cache(maxsize=1024)(self._one)
        if gpu:
            self.net.half()
            with torch.inference_mode():
                self.static = torch.zeros((1, 32, 32, 3), device=self.device,
                                          dtype=torch.uint8)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._indices(self.static)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self.result = self._indices(self.static)
                self.graph = graph
        return self

    def _indices(self, raw):
        x = ((raw.float() - self.mean) * self.scale).permute(0, 3, 1, 2)
        if self.device.type == "cuda":
            x = x.half()
        pair = torch.cat((x, x.flip((3,))), dim=0)
        normal, flipped = self.net(pair).float().chunk(2)
        return (normal + flipped).argmax(1)

    @torch.inference_mode()
    def _one(self, pixels):
        raw = torch.from_numpy(np.frombuffer(pixels, dtype=np.uint8).copy()
                               .reshape(1, 32, 32, 3))
        if self.graph is None:
            return self._indices(raw.to(self.device)).item()
        self.static.copy_(raw)
        self.graph.replay()
        return self.result.item()

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(images) == 1:
            return self.classes[[self._cached(images[0].tobytes())]]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 128):
            raw = torch.as_tensor(np.ascontiguousarray(images[start:start+128]),
                                  device=self.device)
            result[start:start+len(raw)] = self.classes[self._indices(raw).cpu().numpy()]
        return result
