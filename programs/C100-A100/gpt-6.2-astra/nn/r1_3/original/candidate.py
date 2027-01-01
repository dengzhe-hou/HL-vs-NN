import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.skip = None
        if cin != cout or stride != 1:
            self.skip = nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        h = F.relu(self.bn1(x), inplace=True)
        shortcut = x if self.skip is None else self.skip(h)
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h), inplace=True))
        return shortcut + h


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 48, 3, padding=1, bias=False)
        blocks = []
        cin = 48
        for stage, cout in enumerate((64, 128, 256)):
            for depth in range(4):
                stride = 2 if stage and depth == 0 else 1
                blocks.append(_Block(cin, cout, stride))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = F.relu(self.bn(x), inplace=True).mean(dim=(2, 3))
        return self.fc(x)


class Classifier:
    def _normalize(self, x):
        return (x.to(self.dtype) - self.mean) * self.inv_std

    def _augment(self, padded, idx, rng):
        n = idx.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis.view(1, 32, 1)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        x = self._normalize(padded[idx[:, None, None], rows, cols])
        gain = torch.empty((n, 1, 1, 3), device=self.device, dtype=self.dtype)
        bias = torch.empty_like(gain)
        x = x * gain.uniform_(0.85, 1.15) + bias.uniform_(-0.18, 0.18)
        choice = rng.random()
        lam = 1.0
        if n > 1 and choice < 0.38:
            side = round(32 * math.sqrt(rng.random()))
            cy, cx = rng.integers(0, 32, size=2)
            y0, y1 = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
            x0, x1 = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
            patch = x[:, y0:y1, x0:x1]
            patch.copy_(patch.roll(1, 0))
            lam = 1.0 - (y1 - y0) * (x1 - x0) / 1024.0
        elif n > 1 and choice < 0.48:
            lam = float(rng.beta(0.25, 0.25))
            x.lerp_(x.roll(1, 0), 1.0 - lam)
        else:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            hole = ((self.axis.view(1, 32, 1) - centers[0]).abs() < 5) & (
                (self.axis - centers[1]).abs() < 5
            )
            x.masked_fill_(hole.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), lam

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.classes, targets = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(targets, dtype=torch.long, device=self.device)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        padded = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del raw
        self.axis = torch.arange(32, device=self.device)
        self.mean = torch.tensor([129.3, 124.1, 112.4], device=self.device, dtype=self.dtype)
        self.inv_std = torch.tensor([1 / 68.2, 1 / 65.4, 1 / 70.4],
                                    device=self.device, dtype=self.dtype)
        net = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        weights = [p for p in net.parameters() if p.ndim > 1]
        other = [p for p in net.parameters() if p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.0005}, {"params": other}],
            lr=0.1, momentum=0.9, nesterov=True, fused=cuda
        )
        live_params = [p.detach() for p in net.parameters()]
        avg_params = list(ema.parameters())
        live_buffers = [b for b in net.buffers() if b.is_floating_point()]
        avg_buffers = [b for b in ema.buffers() if b.is_floating_point()]
        batch = 192 if cuda else 64
        n = len(labels)
        steps_per_epoch = math.ceil(n / batch)
        batch_groups = math.ceil(steps_per_epoch / 8)
        max_epochs = 220
        deadline = start + 4140
        train_start = time.monotonic()
        step = 0
        finished = False
        for epoch in range(max_epochs):
            order = torch.randperm(n, device=self.device)
            for j, idx in enumerate(order.split(batch)):
                if j % 8 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= deadline:
                        finished = True
                        break
                    progress = max(step / (max_epochs * steps_per_epoch),
                                   (now - train_start) / max(1, deadline - train_start))
                    warmup = min(1.0, (step + 1) / (4 * steps_per_epoch),
                                 1.0)
                    warmup = max(warmup, min(1.0, progress / 0.035))
                    lr = 0.105 * (batch / 128) * (0.06 + 0.94 * warmup)
                    lr *= 0.005 + 0.995 * (1 + math.cos(math.pi * progress)) / 2
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                x, lam = self._augment(padded, idx, rng)
                y = labels[idx]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                    if lam < 1:
                        loss = lam * loss + (1 - lam) * F.cross_entropy(
                            logits, y.roll(1), label_smoothing=0.04
                        )
                loss.backward()
                optimizer.step()
                step += 1
                if (j + 1) % 8 == 0 or j + 1 == steps_per_epoch:
                    with torch.no_grad():
                        alpha = max(1 / (1 + step / 8), 1 / (1.5 * batch_groups))
                        torch._foreach_lerp_(avg_params, live_params, alpha)
                        torch._foreach_lerp_(avg_buffers, live_buffers, alpha)
            if finished:
                break
        self.net = ema.eval().to(dtype=self.dtype)
        self.graph = None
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
                    self.graph_result = self._infer(self.input_buffer)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, raw):
        x = self._normalize(raw)
        views = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        left, right = self.net(views).float().chunk(2, dim=0)
        return (left + right).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        array = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if not len(array):
            return self.classes[:0].copy()
        inputs = torch.as_tensor(np.ascontiguousarray(array), device=self.device)
        if self.graph is None:
            result = torch.cat([self._infer(row) for row in inputs.split(1)])
        elif len(inputs) == 1:
            self.input_buffer.copy_(inputs)
            self.graph.replay()
            result = self.graph_result
        else:
            result = torch.empty(len(inputs), dtype=torch.long, device=self.device)
            for i in range(len(inputs)):
                self.input_buffer.copy_(inputs[i:i + 1])
                self.graph.replay()
                result[i:i + 1].copy_(self.graph_result)
        return self.classes[result.cpu().numpy()]
