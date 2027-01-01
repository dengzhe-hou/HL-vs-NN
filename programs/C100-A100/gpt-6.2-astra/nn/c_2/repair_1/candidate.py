import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Stage(nn.Module):
    def __init__(self, cin, cout, depth):
        super().__init__()
        self.project = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(cout)
        layers = []
        for _ in range(depth):
            layers.extend([
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.GELU(approximate="tanh"),
            ])
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        x = self.project(x)
        x = F.max_pool2d(x, 2)
        x = F.gelu(self.norm(x), approximate="tanh")
        return x + self.body(x)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1, bias=True)
        self.stages = nn.Sequential(
            _Stage(32, 64, 1),
            _Stage(64, 192, 2),
            _Stage(192, 384, 2),
        )
        self.fc = nn.Linear(384, classes)

    def forward(self, x):
        x = self.stages(F.gelu(self.stem(x), approximate="tanh"))
        x = 0.75 * x.mean((2, 3)) + 0.25 * x.amax((2, 3))
        return self.fc(x)


class Classifier:
    def _normalize(self, x):
        return (x.to(self.dtype) - self.mean) * self.scale

    @torch.no_grad()
    def _init_stem(self, net, raw):
        sample = self._normalize(raw[:min(2048, len(raw))]).float()
        patches = F.unfold(sample.permute(0, 3, 1, 2), 3, stride=3)
        patches = patches.transpose(1, 2).reshape(-1, 27)
        cov = (patches.T @ patches) / len(patches)
        values, vectors = torch.linalg.eigh(cov)
        filters = vectors.T * (values.clamp_min(0) + 0.04).rsqrt()[:, None]
        net.stem.weight.copy_(torch.cat((filters, -filters[-5:])).reshape(32, 3, 3, 3))
        net.stem.bias.zero_()

    def _augment(self, padded, idx, rng, progress):
        n = idx.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flips = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offsets[1] + torch.where(flips, 31 - self.axis, self.axis)
        x = self._normalize(padded[idx[:, None, None], rows, cols])
        gain = x.new_empty((n, 1, 1, 3)).uniform_(0.80, 1.20)
        bias = torch.empty_like(gain).uniform_(-0.22, 0.22)
        x.mul_(gain).add_(bias)
        lam = 1.0
        choice = rng.random()
        strength = min(1.0, (1.0 - progress) / 0.12)
        if choice < 0.50 * strength:
            side = round(32 * math.sqrt(rng.random()))
            cy, cx = rng.integers(32, size=2)
            top = max(0, cy - side // 2)
            left = max(0, cx - side // 2)
            bottom = min(32, cy + (side + 1) // 2)
            right = min(32, cx + (side + 1) // 2)
            patch = x[:, top:bottom, left:right]
            patch.copy_(patch.roll(1, 0))
            lam -= (bottom - top) * (right - left) / 1024
        elif choice < 0.60 * strength:
            lam = float(rng.beta(0.25, 0.25))
            x.lerp_(x.roll(1, 0), 1 - lam)
        else:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            hole = ((self.axis[:, None] - centers[0]).abs() < 6) & (
                (self.axis - centers[1]).abs() < 6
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
        self.classes, inverse = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(inverse, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        moments = raw[::8].float()
        std, mean = torch.std_mean(moments, dim=(0, 1, 2), unbiased=False)
        self.mean = mean.to(self.dtype)
        self.scale = std.clamp_min(1).reciprocal().to(self.dtype)
        del moments
        self.axis = torch.arange(32, device=self.device)
        net = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        self._init_stem(net, raw)
        padded = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del raw
        ema = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        weights = [p for p in net.parameters() if p.ndim > 1 and p is not net.stem.weight]
        other = [p for p in net.parameters() if p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.00045}, {"params": other},
             {"params": [net.stem.weight]}],
            lr=0.12, momentum=0.9, nesterov=True, fused=cuda
        )
        live = [p.detach() for p in net.parameters()]
        avg = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        avg_buffers = [b for b in ema.buffers() if b.is_floating_point()]
        batch = 256 if cuda else 64
        n = len(labels)
        steps_per_epoch = math.ceil(n / batch)
        max_epochs = 240
        train_start = time.monotonic()
        budget = max(1.0, start + 4130 - train_start)
        step = 0
        done = False
        for epoch in range(max_epochs):
            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch):
                if step % 8 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    progress = max(elapsed / budget, step / (steps_per_epoch * max_epochs))
                    if progress >= 1:
                        done = True
                        break
                    warmup = min(1.0, 0.04 + progress / 0.045)
                    lr = 0.14 * (batch / 256) * warmup * (
                        0.003 + 0.997 * (1 + math.cos(math.pi * progress)) / 2
                    )
                    for group, multiplier in zip(optimizer.param_groups, (1, 1, 0.035)):
                        group["lr"] = lr * multiplier
                x, lam = self._augment(padded, idx, rng, progress)
                target = labels[idx]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    scores = net(x).float()
                    logp = scores.log_softmax(1)
                    ce = -logp.gather(1, target[:, None]).mean()
                    if lam < 1:
                        ce = lam * ce - (1 - lam) * logp.gather(1, target.roll(1)[:, None]).mean()
                    loss = 0.97 * ce - 0.03 * logp.mean()
                loss.backward()
                optimizer.step()
                step += 1
                if step % 8 == 0 or step == 1:
                    alpha = max(8 / (step + 7), 1 - math.exp(-8 / steps_per_epoch))
                    with torch.no_grad():
                        torch._foreach_lerp_(avg, live, alpha)
                        torch._foreach_lerp_(avg_buffers, buffers, alpha)
            if done:
                break
        self.net = ema.to(dtype=self.dtype).eval()
        self.graph = None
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
                    self.result_buffer = self._infer(self.input_buffer)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, raw):
        x = self._normalize(raw).permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        crops = torch.cat((x, padded[:, :, :32, :32], padded[:, :, 4:, 4:]), dim=0)
        views = torch.cat((crops, crops.flip((3,))), dim=0)
        logits = self.net(views.contiguous(memory_format=torch.channels_last)).float()
        center, a, b = logits.reshape(2, 3, len(raw), -1).sum(0).unbind(0)
        return (2 * center + a + b).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        raw = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if not len(raw):
            return self.classes[:0].copy()
        inputs = torch.from_numpy(np.ascontiguousarray(raw)).to(self.device)
        if self.graph is None:
            result = torch.cat([self._infer(image) for image in inputs.split(1)])
        elif len(inputs) == 1:
            self.input_buffer.copy_(inputs)
            self.graph.replay()
            result = self.result_buffer
        else:
            result = torch.empty(len(inputs), dtype=torch.long, device=self.device)
            for i in range(len(inputs)):
                self.input_buffer.copy_(inputs[i:i + 1])
                self.graph.replay()
                result[i:i + 1].copy_(self.result_buffer)
        return self.classes[result.cpu().numpy()]
