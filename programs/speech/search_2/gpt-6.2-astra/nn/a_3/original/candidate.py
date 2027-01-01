import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, inputs, outputs, stride=(1, 1), dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            inputs, outputs, 3, stride=stride, padding=(1, dilation),
            dilation=(1, dilation), bias=False
        )
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        if inputs == outputs and stride == (1, 1):
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outputs)
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 32, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Block(32, 32),
            _Block(32, 48, (2, 1)),
            _Block(48, 48),
            _Block(48, 80, (2, 2)),
            _Block(80, 80),
            _Block(80, 128, (2, 1)),
            _Block(128, 128, dilation=2)
        )
        self.sequence = nn.Sequential(
            nn.Conv1d(512, 192, 1, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True)
        )
        self.attention = nn.Conv1d(192, 4, 1)
        self.classify = nn.Sequential(
            nn.BatchNorm1d(384),
            nn.Dropout(0.17),
            nn.Linear(384, 35)
        )

    def forward(self, x):
        h = self.sequence(self.encoder(x).flatten(1, 2))
        weight = self.attention(h).float().softmax(dim=-1).unsqueeze(2)
        h = h.float().reshape(h.size(0), 4, 48, h.size(-1))
        mean = (h * weight).sum(dim=-1, keepdim=True)
        var = ((h - mean).square() * weight).sum(dim=-1)
        pooled = torch.cat((mean.flatten(1), (var + 1e-5).sqrt().flatten(1)), dim=1)
        return self.classify(pooled)


class Classifier:
    def _setup(self):
        device = self.device
        self.window = torch.hann_window(400, device=device)
        edges = torch.linspace(
            math.log1p(30 / 700), math.log1p(7900 / 700), 66, device=device
        ).expm1() * 700
        hz = torch.arange(257, device=device) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min_(0)
        self.t = torch.linspace(-1, 1, 101, device=device).view(1, 1, 101)
        self.f = torch.linspace(-1, 1, 64, device=device).view(1, 64, 1)

    def _mel(self, pcm):
        x = pcm.float() * (1 / 32768)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]), dim=1)
        s = torch.stft(
            x, 512, 160, 400, self.window, center=True, pad_mode="constant",
            return_complex=True
        )
        energy = self.filters @ s.abs().square()
        floor = energy.amax(dim=(1, 2), keepdim=True) * 1e-8 + 1e-10
        return torch.maximum(energy, floor).log_()

    def _warp(self, z, t, f):
        t, f = torch.broadcast_tensors(t, f)
        grid = torch.stack((t, f), dim=-1)
        return F.grid_sample(
            z[:, None], grid, mode="bilinear", padding_mode="border",
            align_corners=True
        )[:, 0]

    def _augment(self, z):
        n = z.size(0)

        def sample(lo, hi):
            return torch.empty(n, 1, 1, device=self.device).uniform_(lo, hi)

        t = self.t * sample(0.83, 1.19) + sample(-0.19, 0.19)
        f = self.f * sample(0.94, 1.07) + sample(-0.085, 0.085)
        z = self._warp(z, t, f)
        floor = sample(-2.6, -0.25) + sample(-0.9, 0.9) * self.f
        floor = floor + 0.2 * torch.randn_like(z)
        noisy = torch.logaddexp(z * self.scale, floor * self.scale) / self.scale
        z = torch.where(sample(0, 1) < 0.55, noisy, z)
        tilt = sample(-0.25, 0.25) * self.f
        tilt = tilt + sample(-0.18, 0.18) * torch.cos(
            self.f * sample(2, 6) + sample(-math.pi, math.pi)
        )
        return z + tilt + sample(-0.4, 0.4)

    def _input(self, z, mask=False):
        centered = z - z.mean(dim=-1, keepdim=True)
        relative = centered * (
            centered.square().mean(dim=-1, keepdim=True) + 0.12
        ).rsqrt()
        x = torch.stack((z, relative), dim=1)
        if mask:
            shape = (len(z), 1, 1)

            def band(axis, maximum):
                width = torch.rand(shape, device=self.device) * maximum
                start = torch.rand(shape, device=self.device) * (2 - width) - 1
                return (axis >= start) & (axis < start + width)

            drop = band(self.t, 0.21) | band(self.t, 0.13) | band(self.f, 0.23)
            x.masked_fill_(drop[:, None], 0)
        return x.contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        if gpu:
            total = torch.cuda.get_device_properties(self.device).total_memory
            torch.cuda.set_per_process_memory_fraction(
                min(36 * 1024**3, total - 4 * 1024**3) / total
            )
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self._setup()
        n = len(y_train)
        labels = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
        bank = torch.empty((n, 64, 101), device=self.device, dtype=torch.float16)
        moments = torch.zeros(2, device=self.device, dtype=torch.float64)
        for i in range(0, n, 256):
            pcm = torch.as_tensor(X_train[i:i + 256], device=self.device)
            mel = self._mel(pcm)
            bank[i:i + len(pcm)].copy_(mel)
            moments[0] += mel.sum(dtype=torch.float64)
            moments[1] += mel.square().sum(dtype=torch.float64)
        mean, second = (moments / bank.numel()).float().unbind()
        self.center = mean
        self.scale = (second - mean.square()).clamp_min(1e-4).sqrt()

        self.model = _Encoder().to(self.device, memory_format=torch.channels_last)
        params = list(self.model.parameters())
        running = [b for b in self.model.buffers() if b.is_floating_point()]
        tracked = params + running
        average = [v.detach().clone() for v in tracked]
        opt = torch.optim.AdamW(params, lr=0.0016, weight_decay=0.012, fused=gpu)
        batch = 256 if gpu else 64
        max_steps = 128 * math.ceil(n / batch)
        train_start = time.monotonic()
        budget = max(1.0, start + 4160 - train_start)
        elapsed = 0.0
        step = 0
        self.model.train()
        while step < max_steps and elapsed < budget:
            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch):
                if len(idx) == 1:
                    idx = torch.cat((idx, order[:1]))
                progress = min(1.0, max(step / max_steps, elapsed / budget))
                warm = min(1.0, 0.08 + progress / 0.035)
                phase = max(0.0, (progress - 0.035) / 0.965)
                cosine = 0.5 + 0.5 * math.cos(math.pi * phase)
                opt.param_groups[0]["lr"] = 0.0016 * warm * (0.025 + 0.975 * cosine)

                z = (bank[idx].float() - self.center) / self.scale
                x = self._input(self._augment(z), mask=True)
                y = labels[idx]
                mix = 1.0
                if rng.random() < 0.32:
                    mix = float(rng.beta(0.22, 0.22))
                    mix = max(mix, 1 - mix)
                    x = torch.lerp(x.flip((0,)), x, mix)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = self.model(x).float()
                    loss = F.cross_entropy(logits, y, label_smoothing=0.025)
                    if mix < 1.0:
                        other = F.cross_entropy(logits, y.flip((0,)), label_smoothing=0.025)
                        loss = mix * loss + (1 - mix) * other
                loss.backward()
                opt.step()
                step += 1
                if step % 8 == 0 or step == 1:
                    with torch.no_grad():
                        alpha = max(0.035, min(1.0, 16 / step))
                        torch._foreach_lerp_(average, tracked, alpha)
                    if gpu:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if elapsed >= budget or step >= max_steps:
                        break
        with torch.no_grad():
            torch._foreach_copy_(tracked, average)
        self.model.eval()
        del bank, average, opt
        return self

    @torch.inference_mode()
    def predict(self, X):
        output = np.empty(len(X), dtype=np.int64)
        size = 8
        for i in range(0, len(X), size):
            pcm = torch.as_tensor(X[i:i + size], device=self.device)
            count = len(pcm)
            if count < size:
                pcm = F.pad(pcm, (0, 0, 0, size - count))
            z = (self._mel(pcm).half().float() - self.center) / self.scale
            left = self._warp(
                z, (self.t * 0.97 - 0.025).expand(size, -1, -1), self.f - 0.016
            )
            right = self._warp(
                z, (self.t * 1.03 + 0.025).expand(size, -1, -1), self.f + 0.016
            )
            views = self._input(torch.cat((z, left, right), dim=0))
            base, a, b = self.model(views).split(size)
            scores = 2 * base + a + b
            output[i:i + count] = scores[:count].argmax(dim=1).cpu().numpy()
        return output
