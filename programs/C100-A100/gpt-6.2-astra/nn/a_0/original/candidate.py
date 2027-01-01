import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride, attention):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        if stride == 1 and cin == cout:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(stride, stride),
                nn.Conv2d(cin, cout, 1, bias=False),
                nn.BatchNorm2d(cout),
            )
        self.gate = None
        if attention:
            hidden = max(16, cout // 8)
            self.gate = nn.Sequential(
                nn.Linear(cout, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, cout),
                nn.Sigmoid(),
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        if self.gate is not None:
            scale = self.gate(h.mean((2, 3)))
            h = h * scale[:, :, None, None]
        return F.relu(h + self.shortcut(x), inplace=True)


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
        for stage, (width, depth) in enumerate(((64, 2), (128, 3), (256, 3), (384, 2))):
            for block in range(depth):
                stride = 2 if stage and block == 0 else 1
                blocks.append(_Residual(cin, width, stride, stage >= 2))
                cin = width
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(cin, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)).mean((2, 3)))


class Classifier:
    def _model(self):
        return _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)

    def _normalize(self, raw):
        return (raw.to(self.dtype) - self.mean) * self.inv_std

    def _augment(self, padded, idx, rng):
        n = len(idx)
        shifts = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        rows = shifts[0] + self.axis.view(1, 32, 1)
        cols = shifts[1] + torch.where(flip, 31 - self.axis, self.axis)
        x = self._normalize(padded[idx[:, None, None], rows, cols])
        gain = torch.empty(n, 1, 1, 3, device=self.device, dtype=self.dtype)
        bias = torch.empty_like(gain)
        x.mul_(gain.uniform_(0.8, 1.2)).add_(bias.uniform_(-0.24, 0.24))
        choice = rng.random()
        lam = 1.0
        if choice < 0.45:
            side = round(32 * math.sqrt(rng.random()))
            cy, cx = rng.integers(32, size=2)
            y0, y1 = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
            x0, x1 = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
            patch = x[:, y0:y1, x0:x1]
            patch.copy_(patch.roll(1, 0))
            lam = 1.0 - (x1 - x0) * (y1 - y0) / 1024
        elif choice < 0.55:
            lam = float(rng.beta(0.25, 0.25))
            x.lerp_(x.roll(1, 0), 1 - lam)
        else:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            side = int(rng.integers(6, 17))
            dy = self.axis.view(1, 32, 1) - centers[0] + side // 2
            dx = self.axis - centers[1] + side // 2
            erase = (dy >= 0) & (dy < side) & (dx >= 0) & (dx < side)
            x.masked_fill_(erase.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), lam

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if cuda else "cpu")
        self.dtype = torch.bfloat16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.classes, ids = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        padded = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del raw
        self.axis = torch.arange(32, device=self.device)
        self.mean = torch.tensor([129.3, 124.1, 112.4], dtype=self.dtype, device=self.device)
        self.inv_std = torch.tensor(
            [1 / 68.2, 1 / 65.4, 1 / 70.4], dtype=self.dtype, device=self.device
        )
        net = self._model()
        ema = self._model().requires_grad_(False)
        ema.load_state_dict(net.state_dict())
        self.models = []
        self.graph = None
        weights = [p for p in net.parameters() if p.ndim > 1]
        biases = [p for p in net.parameters() if p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.0005}, {"params": biases}],
            lr=0.1, momentum=0.9, nesterov=True, fused=cuda,
        )
        current = [p.detach() for p in net.parameters()]
        average = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        avg_buffers = [b for b in ema.buffers() if b.is_floating_point()]
        batch = 192 if cuda else 64
        n = len(ids)
        steps_per_epoch = math.ceil(n / batch)
        total_steps = 240 * steps_per_epoch
        start_train = time.monotonic()
        budget = max(1, started + 4140 - start_train)
        step = 0
        progress = 0.0
        while step < total_steps and progress < 1:
            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch):
                if step % 8 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    progress = max(step / total_steps, (time.monotonic() - start_train) / budget)
                    if progress >= 1:
                        break
                    if progress < 0.70:
                        phase = progress / 0.70
                        peak = 1.0
                    else:
                        if not self.models:
                            snapshot = self._model().requires_grad_(False)
                            snapshot.load_state_dict(ema.state_dict())
                            self.models.append(snapshot.eval().to(dtype=self.dtype))
                        phase = (progress - 0.70) / 0.30
                        peak = 0.36
                    warm = min(1, (step + 1) / max(1, 3 * steps_per_epoch))
                    lr = 0.105 * batch / 128 * (0.08 + 0.92 * warm)
                    lr *= peak * (0.012 + 0.988 * (1 + math.cos(math.pi * phase)) / 2)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                x, lam = self._augment(padded, idx, rng)
                y = labels[idx]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = net(x).float()
                    loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                    if lam < 1:
                        mixed_loss = F.cross_entropy(logits, y.roll(1), label_smoothing=0.035)
                        loss = lam * loss + (1 - lam) * mixed_loss
                loss.backward()
                optimizer.step()
                step += 1
                if step == 1 or step % 8 == 0:
                    alpha = max(1 / (1 + step // 8), 1 - math.exp(-8 / steps_per_epoch))
                    with torch.no_grad():
                        torch._foreach_lerp_(average, current, alpha)
                        torch._foreach_lerp_(avg_buffers, buffers, alpha)
        self.models.append(ema.eval().to(dtype=self.dtype))
        if cuda:
            with torch.inference_mode():
                self.input_buffer = torch.zeros(
                    (1, 32, 32, 3), dtype=torch.uint8, device=self.device
                )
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
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = [x, x.flip((3,))]
        for row, col in ((0, 0), (4, 4), (0, 4), (4, 0)):
            crop = padded[:, :, row:row + 32, col:col + 32]
            views.append(crop.flip((3,)) if row != col else crop)
        inputs = torch.cat(views).contiguous(memory_format=torch.channels_last)
        score = None
        for model in self.models:
            logits = model(inputs).float().reshape(6, len(raw), -1)
            pooled = logits[:2].sum(0) + 0.25 * logits[2:].sum(0)
            score = pooled if score is None else score + pooled
        return score.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        array = np.ascontiguousarray(np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3))
        if not len(array):
            return self.classes[:0].copy()
        inputs = torch.from_numpy(array)
        if self.graph is None:
            result = torch.cat([self._infer(row.to(self.device)) for row in inputs.split(1)])
        elif len(inputs) == 1:
            self.input_buffer.copy_(inputs)
            self.graph.replay()
            result = self.graph_result
        else:
            inputs = inputs.to(self.device)
            result = torch.empty(len(inputs), dtype=torch.long, device=self.device)
            for i in range(len(inputs)):
                self.input_buffer.copy_(inputs[i:i + 1])
                self.graph.replay()
                result[i:i + 1].copy_(self.graph_result)
        return self.classes[result.cpu().numpy()]
