import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = nn.Identity()
        if cin != cout or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False),
                nn.BatchNorm2d(cout),
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)


class _SpeechNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 5, (2, 2), 2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Residual(32, 32, (1, 1)),
            _Residual(32, 48, (2, 2)),
            _Residual(48, 48, (1, 1)),
            _Residual(48, 80, (2, 2)),
            _Residual(80, 80, (1, 1)),
            _Residual(80, 128, (2, 1)),
            _Residual(128, 128, (1, 1)),
        )
        self.head = nn.Sequential(
            nn.Linear(512, 192, bias=False),
            nn.LayerNorm(192),
            nn.ReLU(inplace=True),
            nn.Dropout(0.18),
            nn.Linear(192, 35),
        )

    def forward(self, x):
        x = self.body(x)
        x = F.adaptive_avg_pool2d(x, (2, 2)).flatten(1)
        return self.head(x)


class Classifier:
    def _frontend(self, pcm):
        x = pcm.float() * (1.0 / 32768)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]), 1)
        spec = torch.stft(
            x, 512, 160, 400, self.window, center=True,
            pad_mode="constant", return_complex=True,
        )
        mel = self.filters @ spec.abs().square()
        logmel = mel.clamp_min_(1e-9).log_()
        peak = logmel.amax((1, 2), keepdim=True)
        return ((logmel - peak).clamp_min_(-17.0) + 8.5) / 4.0

    def _mask(self, axis, limit, n):
        width = torch.randint(limit + 1, (n, 1), device=self.device)
        start = (torch.rand(n, 1, device=self.device) * (axis.shape[1] - width + 1)).floor()
        return (axis >= start) & (axis < start + width)

    def _augment(self, z):
        n = z.shape[0]
        r = torch.rand(n, 7, device=self.device)
        theta = torch.zeros(n, 2, 3, device=self.device)
        theta[:, 0, 0] = 0.82 + 0.38 * r[:, 0]
        theta[:, 1, 1] = 0.94 + 0.12 * r[:, 1]
        theta[:, 0, 2] = (r[:, 2] - 0.5) * 0.43
        theta[:, 1, 2] = (r[:, 3] - 0.5) * 0.13
        grid = F.affine_grid(theta, z.shape, align_corners=False)
        z = F.grid_sample(z + 2.125, grid, align_corners=False) - 2.125
        z = z + (r[:, 4] - 0.5).view(n, 1, 1, 1) * self.freq_slope
        floor = (-2.2 + 1.15 * r[:, 5]).view(n, 1, 1, 1)
        z = torch.maximum(z, floor + 0.14 * torch.randn_like(z))
        z = z - z.mean((2, 3), keepdim=True)
        tm = self._mask(self.times, 15, n) | self._mask(self.times, 10, n)
        fm = self._mask(self.freqs, 8, n)
        z.masked_fill_(tm[:, None, None, :] | fm[:, None, :, None], 0)
        return z.contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        self.window = torch.hann_window(400, device=self.device)
        edges = torch.linspace(
            math.log1p(35 / 700), math.log1p(7900 / 700), 66, device=self.device
        ).expm1() * 700
        hz = torch.arange(257, device=self.device) * 31.25
        ramps = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(ramps[:-1], 1 - ramps[1:]).clamp_min_(0)
        self.times = torch.arange(101, device=self.device)[None]
        self.freqs = torch.arange(64, device=self.device)[None]
        self.freq_slope = torch.linspace(-1, 1, 64, device=self.device).view(1, 1, 64, 1)

        count = len(y_train)
        cache = torch.empty(count, 1, 64, 101, device=self.device, dtype=torch.float16)
        for i in range(0, count, 256):
            pcm = torch.as_tensor(np.ascontiguousarray(X_train[i:i + 256]), device=self.device)
            cache[i:i + len(pcm), 0] = self._frontend(pcm)
        labels = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
        self.model = _SpeechNet().to(device=self.device, memory_format=torch.channels_last)
        ema = _SpeechNet().to(device=self.device, memory_format=torch.channels_last)
        ema.load_state_dict(self.model.state_dict())
        ema.requires_grad_(False)
        params = list(self.model.parameters())
        averages = list(ema.parameters())
        decay = [p for p in params if p.ndim > 1]
        direct = [p for p in params if p.ndim == 1]
        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.014},
             {"params": direct, "weight_decay": 0.0}],
            lr=0.0016, fused=True,
        )
        torch.cuda.synchronize()
        train_start = time.monotonic()
        budget = max(1.0, started + 4160 - train_start)
        steps_per_epoch = math.ceil(count / 256)
        max_steps = steps_per_epoch * 140
        step = 0
        progress = 0.0
        while progress < 1.0:
            order = torch.randperm(count, device=self.device)
            for idx in order.split(256):
                if step % 8 == 0:
                    torch.cuda.synchronize()
                    progress = max((time.monotonic() - train_start) / budget, step / max_steps)
                    if progress >= 1:
                        break
                    warm = min(1.0, (step + 8) / (steps_per_epoch * 2), 1.0)
                    cosine = 0.5 + 0.5 * math.cos(math.pi * progress)
                    for group in opt.param_groups:
                        group["lr"] = 0.0016 * (0.025 + 0.975 * cosine) * max(0.08, warm)
                z = self._augment(cache[idx].float())
                target = labels[idx]
                mix = 0.0
                if rng.random() < 0.38:
                    lam = float(rng.beta(0.25, 0.25))
                    mix = min(lam, 1.0 - lam)
                    z = torch.lerp(z, z.roll(1, 0), mix)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    scores = self.model(z)
                    loss = F.cross_entropy(scores, target, label_smoothing=0.035)
                    if mix:
                        other = F.cross_entropy(scores, target.roll(1), label_smoothing=0.035)
                        loss = torch.lerp(loss, other, mix)
                loss.backward()
                opt.step()
                step += 1
                if step % 4 == 0:
                    with torch.no_grad():
                        weight = max(0.012, 4.0 / (step + 4))
                        torch._foreach_lerp_(averages, params, weight)

        with torch.no_grad():
            for dest, src in zip(ema.buffers(), self.model.buffers()):
                dest.copy_(src)
        self.model = ema.eval()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 16):
            part = np.ascontiguousarray(X[i:i + 16])
            pcm = torch.zeros(16, 16000, dtype=torch.int16, device=self.device)
            pcm[:len(part)].copy_(torch.as_tensor(part))
            z = self._frontend(pcm).half().float().unsqueeze(1)
            z = (z - z.mean((2, 3), keepdim=True)).contiguous(memory_format=torch.channels_last)
            scores = self.model(z)
            result[i:i + len(part)] = scores[:len(part)].argmax(1).cpu().numpy()
        return result
