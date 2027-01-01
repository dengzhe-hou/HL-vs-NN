import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, cin, cout, downsample, excite):
        super().__init__()
        stride = 2 if downsample else 1
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.skip = None
        if downsample or cin != cout:
            self.skip = nn.Sequential(
                nn.AvgPool2d(2) if downsample else nn.Identity(),
                nn.Conv2d(cin, cout, 1, bias=False),
            )
        self.gate = None
        if excite:
            hidden = max(16, cout // 16)
            self.gate = nn.Sequential(
                nn.Linear(cout, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, cout)
            )
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x):
        h = F.relu(self.bn1(x), inplace=True)
        shortcut = x if self.skip is None else self.skip(h)
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h), inplace=True))
        if self.gate is not None:
            scale = 2 * self.gate(h.mean((2, 3))).sigmoid()
            h = h * scale[:, :, None, None]
        return h + shortcut


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 48, 3, padding=1, bias=False)
        layers = []
        cin = 48
        for stage, (width, count) in enumerate(((64, 2), (128, 3), (256, 4), (384, 2))):
            for i in range(count):
                layers.append(_Residual(cin, width, stage > 0 and i == 0,
                                        stage >= 2 and i == count - 1))
                cin = width
        self.body = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.body(self.stem(x))
        return self.head(F.relu(self.bn(x), inplace=True).mean((2, 3)))


class Classifier:
    def _normalize(self, x):
        return (x.to(self.dtype) - self.mean) * self.inv_std

    def _augment(self, images, idx, rng):
        n = idx.numel()
        shape = (n, 1, 1)
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        row = self.axis.view(1, 32, 1)
        col = self.axis.view(1, 1, 32)
        flipped = torch.rand(shape, device=self.device) < 0.5
        rows = offsets[0] + row
        cols = offsets[1] + torch.where(flipped, 31 - col, col)
        if rng.random() < 0.3:
            slope = torch.empty(shape, device=self.device).uniform_(-0.20, 0.20)
            if rng.random() < 0.5:
                rows = (rows + ((col - 15.5) * slope).round().long()).clamp_(0, 39)
            else:
                cols = (cols + ((row - 15.5) * slope).round().long()).clamp_(0, 39)
        x = self._normalize(images[idx[:, None, None], rows, cols])
        color_shape = (n, 1, 1, 3)
        gain = torch.empty(color_shape, device=self.device, dtype=self.dtype).uniform_(0.78, 1.22)
        bias = torch.empty_like(gain).uniform_(-0.22, 0.22)
        x.mul_(gain).add_(bias)
        choice = rng.random()
        lam = 1.0
        if choice < 0.42:
            size = round(32 * math.sqrt(rng.random()))
            cy, cx = rng.integers(32, size=2)
            y0, y1 = max(0, cy - size // 2), min(32, cy + (size + 1) // 2)
            x0, x1 = max(0, cx - size // 2), min(32, cx + (size + 1) // 2)
            patch = x[:, y0:y1, x0:x1]
            patch.copy_(patch.roll(1, 0))
            lam -= (y1 - y0) * (x1 - x0) / 1024
        elif choice < 0.52:
            lam = float(rng.beta(0.25, 0.25))
            x.lerp_(x.roll(1, 0), 1 - lam)
        else:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            radius = int(rng.integers(4, 9))
            hole = ((row - centers[0]).abs() < radius) & ((col - centers[1]).abs() < radius)
            x.masked_fill_(hole.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), lam

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        seed = int(seed)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if cuda else "cpu")
        self.dtype = torch.bfloat16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        images = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        images = images.permute(0, 2, 3, 1).contiguous()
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
        offsets = [p for p in net.parameters() if p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.0005}, {"params": offsets}],
            lr=0.1, momentum=0.9, nesterov=True, fused=cuda
        )
        live = [p.detach() for p in net.parameters()]
        average = list(ema.parameters())
        live.extend(b for b in net.buffers() if b.is_floating_point())
        average.extend(b for b in ema.buffers() if b.is_floating_point())
        batch = 192 if cuda else 64
        n = len(labels)
        epoch_steps = math.ceil(n / batch)
        total_steps = 240 * epoch_steps
        train_start = time.monotonic()
        deadline = start + 4140
        step = 0
        updates = 0
        stop = False
        while step < total_steps and not stop:
            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch):
                if step % 8 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= deadline:
                        stop = True
                        break
                    progress = max(step / total_steps, (now - train_start) / (deadline - train_start))
                    warm = min(1.0, max((step + 1) / (4 * epoch_steps), progress / 0.035))
                    decay = 0.5 + 0.5 * math.cos(math.pi * max(0, progress - 0.035) / 0.965)
                    lr = 0.105 * batch / 128 * (0.05 + 0.95 * warm) * (0.003 + 0.997 * decay)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                x, lam = self._augment(images, idx, rng)
                y = labels[idx]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = net(x).float()
                    log_probs = logits.log_softmax(1)
                    per_image = -log_probs.gather(1, y[:, None]).mean()
                    if lam != 1.0:
                        alternate = -log_probs.gather(1, y.roll(1)[:, None]).mean()
                        per_image = lam * per_image + (1 - lam) * alternate
                    loss = 0.97 * per_image - 0.03 * log_probs.mean()
                loss.backward()
                optimizer.step()
                step += 1
                if step % 8 == 0 or step == total_steps:
                    updates += 1
                    alpha = max(1 / updates, min(1.0, 8 / (1.5 * epoch_steps)))
                    with torch.no_grad():
                        torch._foreach_lerp_(average, live, alpha)
        self.net = ema.eval().to(dtype=self.dtype)
        self.graph = None
        if cuda:
            with torch.inference_mode():
                self.input_buffer = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._infer(self.input_buffer)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.output_buffer = self._infer(self.input_buffer)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, images):
        x = self._normalize(images).permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        first = padded[:, :, :32, :32]
        second = padded[:, :, 4:, 4:]
        views = torch.cat((x, x.flip((3,)), first, first.flip((3,)),
                           second, second.flip((3,))), dim=0)
        logits = self.net(views.contiguous(memory_format=torch.channels_last)).float()
        center, mirror, a, b, c, d = logits.chunk(6)
        return (2 * (center + mirror) + a + b + c + d).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        array = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(array) == 0:
            return self.classes[:0].copy()

        images = torch.as_tensor(np.ascontiguousarray(array), device=self.device)
        if self.graph is not None and len(images) == 1:
            self.input_buffer.copy_(images)
            self.graph.replay()
            return self.classes[self.output_buffer.cpu().numpy()]

        predictions = torch.empty(len(images), dtype=torch.long, device=self.device)
        for i in range(len(images)):
            image = images[i:i + 1]
            if self.graph is not None:
                self.input_buffer.copy_(image)
                self.graph.replay()
                predictions[i:i + 1].copy_(self.output_buffer)
            else:
                predictions[i:i + 1].copy_(self._infer(image))
        return self.classes[predictions.cpu().numpy()]
