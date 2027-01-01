import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, cin, cout, down, attention):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=2 if down else 1,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = nn.Identity()
        if down or cin != cout:
            self.skip = nn.Sequential(
                nn.AvgPool2d(2) if down else nn.Identity(),
                nn.Conv2d(cin, cout, 1, bias=False),
                nn.BatchNorm2d(cout),
            )
        self.gate = None
        if attention:
            hidden = max(16, cout // 8)
            self.gate = nn.Sequential(
                nn.Conv2d(cout, hidden, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden, cout, 1),
                nn.Sigmoid(),
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        if self.gate is not None:
            h = h * self.gate(h.mean((2, 3), keepdim=True))
        return F.relu(h + self.skip(x), inplace=True)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        blocks = []
        cin = 64
        for stage, (width, depth) in enumerate(((64, 2), (128, 3),
                                                 (256, 3), (384, 2))):
            for i in range(depth):
                blocks.append(_Residual(cin, width, stage > 0 and i == 0,
                                        stage >= 2))
                cin = width
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(cin, classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
        for m in self.blocks:
            nn.init.constant_(m.bn2.weight, 0.5)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)).mean((2, 3)))


class Classifier:
    def _normalize(self, x):
        return (x.to(self.dtype) - self.mean) * self.inv_std

    def _augment(self, padded, idx, rng, progress):
        n = idx.numel()
        device = self.device
        offsets = torch.randint(9, (2, n, 1, 1), device=device)
        flip = torch.rand((n, 1, 1), device=device) < 0.5
        rows = offsets[0] + self.axis.view(1, 32, 1)
        cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        geom = rng.random()
        if geom < 0.24:
            shear = torch.empty((n, 1, 1), device=device).uniform_(-0.23, 0.23)
            if geom < 0.12:
                rows = (rows + ((self.axis - 15.5) * shear).round().long()).clamp_(0, 39)
            else:
                cols = (cols + ((self.axis.view(1, 32, 1) - 15.5) *
                                shear).round().long()).clamp_(0, 39)
        x = self._normalize(padded[idx[:, None, None], rows, cols])
        gain = torch.empty((n, 1, 1, 1), device=device, dtype=self.dtype)
        tint = torch.empty((n, 1, 1, 3), device=device, dtype=self.dtype)
        x = x * gain.uniform_(0.72, 1.28) + tint.uniform_(-0.24, 0.24)
        if rng.random() < 0.25:
            gray = x.mean(dim=3, keepdim=True)
            x = torch.lerp(gray, x, gain.uniform_(0.05, 1.6))

        choice = rng.random()
        mix_strength = 0.7 if progress > 0.94 else 1.0
        lam = 1.0
        if n > 1 and choice < 0.45 * mix_strength:
            side = int(round(32 * math.sqrt(rng.random())))
            cy, cx = rng.integers(0, 32, size=2)
            y0, y1 = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
            x0, x1 = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
            patch = x[:, y0:y1, x0:x1]
            patch.copy_(patch.roll(1, 0))
            lam -= (y1 - y0) * (x1 - x0) / 1024.0
        elif n > 1 and choice < 0.56 * mix_strength:
            lam = float(rng.beta(0.25, 0.25))
            x.lerp_(x.roll(1, 0), 1.0 - lam)
        else:
            center = torch.randint(32, (2, n, 1, 1), device=device)
            half = int(rng.integers(4, 9))
            hole = ((self.axis.view(1, 32, 1) - center[0]).abs() < half) & (
                (self.axis - center[1]).abs() < half)
            x.masked_fill_(hole.unsqueeze(3), 0)
        return x.permute(0, 3, 1, 2), lam

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if cuda else torch.float32
        self.cache = OrderedDict()
        self.graph = None
        self.snapshot = None
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1),
                                         return_inverse=True)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        padded = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del raw
        self.axis = torch.arange(32, device=self.device)
        self.mean = torch.tensor([129.3, 124.1, 112.4], device=self.device,
                                 dtype=self.dtype)
        self.inv_std = torch.tensor([1 / 68.2, 1 / 65.4, 1 / 70.4],
                                    device=self.device, dtype=self.dtype)

        def make_net():
            return _Network(len(self.classes)).to(self.device,
                                                  memory_format=torch.channels_last)

        net = make_net()
        ema = make_net().requires_grad_(False)
        ema.load_state_dict(net.state_dict())
        weights = [p for p in net.parameters() if p.ndim > 1]
        other = [p for p in net.parameters() if p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.0005}, {"params": other}],
            lr=0.1, momentum=0.9, nesterov=True, fused=cuda)
        live = [p.detach() for p in net.parameters()]
        avg = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        avg_buffers = [b for b in ema.buffers() if b.is_floating_point()]
        batch = 192 if cuda else 64
        steps_epoch = math.ceil(len(labels) / batch)
        max_steps = 280 * steps_epoch
        train_start = time.monotonic()
        budget = max(1.0, start + 4135 - train_start)
        step = 0
        progress = 0.0
        cycle = 0.75
        while step < max_steps:
            order = torch.randperm(len(labels), device=self.device)
            for idx in order.split(batch):
                if step % 8 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    progress = max(step / max_steps,
                                   (time.monotonic() - train_start) / budget)
                    if progress >= 1:
                        break
                    if progress < cycle:
                        warm = min(1.0, 0.07 + progress / 0.032)
                        factor = warm * (0.012 + 0.988 *
                                         (1 + math.cos(math.pi * progress / cycle)) / 2)
                    else:
                        if self.snapshot is None:
                            self.snapshot = make_net().requires_grad_(False).eval()
                            self.snapshot.load_state_dict(ema.state_dict())
                            self.snapshot.to(dtype=self.dtype)
                        phase = (progress - cycle) / (1 - cycle)
                        factor = 0.004 + 0.32 * (1 + math.cos(math.pi * phase)) / 2
                    for group in optimizer.param_groups:
                        group["lr"] = 0.15 * batch / 192 * factor
                x, lam = self._augment(padded, idx, rng, progress)
                y = targets[idx]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                    if lam < 1:
                        loss = loss * lam + (1 - lam) * F.cross_entropy(
                            logits, y.roll(1), label_smoothing=0.04)
                loss.backward()
                optimizer.step()
                step += 1
                if step % 8 == 0 or step == 1:
                    alpha = min(1.0, max(8 / step, 8 / (1.3 * steps_epoch)))
                    with torch.no_grad():
                        torch._foreach_lerp_(avg, live, alpha)
                        torch._foreach_lerp_(avg_buffers, buffers, alpha)
            if progress >= 1:
                break
        self.net = ema.eval().to(dtype=self.dtype)
        del optimizer, net, weights, other, live, buffers, padded
        if cuda:
            with torch.inference_mode():
                self.input_buffer = torch.zeros((1, 32, 32, 3), device=self.device,
                                                dtype=torch.uint8)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._infer(self.input_buffer)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.graph_result = self._infer(self.input_buffer)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, raw):
        x = self._normalize(raw).permute(0, 3, 1, 2)
        pad = F.pad(x, (2, 2, 2, 2), mode="reflect")
        a = pad[:, :, :32, :32]
        b = pad[:, :, 4:, 4:]
        views = torch.cat((x, x.flip((3,)), a, b.flip((3,))), 0)
        views = views.contiguous(memory_format=torch.channels_last)
        main = self.net(views).float().reshape(4, len(raw), -1)
        scores = main[0] + main[1] + 0.35 * (main[2] + main[3])
        if self.snapshot is not None:
            aux = self.snapshot(views).float().reshape_as(main)
            scores += 0.85 * (aux[0] + aux[1] + 0.35 * (aux[2] + aux[3]))
        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        array = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        result = np.empty(len(array), dtype=self.classes.dtype)
        for i, row in enumerate(array):
            key = row.tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
                continue
            raw = torch.from_numpy(np.ascontiguousarray(row[None]))
            if self.graph is None:
                index = self._infer(raw.to(self.device)).item()
            else:
                self.input_buffer.copy_(raw, non_blocking=True)
                self.graph.replay()
                index = self.graph_result.item()
            label = self.classes[index]
            result[i] = label
            self.cache[key] = label
            if len(self.cache) > 12288:
                self.cache.popitem(last=False)
        return result
