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
        self.skip = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False),
            nn.BatchNorm2d(cout),
        )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)


class _KeywordNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 5, 2, 2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layers = nn.Sequential(
            _Residual(32, 32, 1),
            _Residual(32, 48, 2),
            _Residual(48, 48, 1),
            _Residual(48, 80, 2),
            _Residual(80, 80, 1),
            _Residual(80, 128, (2, 1)),
            _Residual(128, 128, 1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 192, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(192, 35),
        )

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.head(F.adaptive_avg_pool2d(x, (4, 1)))


class Classifier:
    def _setup(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.linspace(
            math.log1p(35 / 700), math.log1p(7800 / 700), 66, device=d
        ).expm1()
        hz = torch.arange(257, device=d) * (16000 / 512)
        slope = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slope[:-1], 1 - slope[1:]).clamp_min_(0)
        self.freq = torch.arange(64, device=d).view(1, 64, 1)
        self.frame = torch.arange(101, device=d).view(1, 1, 101)

    def _spectrogram(self, pcm):
        x = pcm.float().mul_(1 / 32768)
        x = F.pad(x, (1, 0))
        x = x[:, 1:] - 0.96 * x[:, :-1]
        spec = torch.stft(
            x, 512, 160, 400, self.window, center=True,
            pad_mode="constant", return_complex=True,
        )
        energy = self.filters @ spec.abs().square()
        floor = energy.amax((1, 2), keepdim=True).mul_(1e-7).clamp_min_(1e-10)
        return torch.maximum(energy, floor).log_()

    def _normalize(self, x):
        variance, mean = torch.var_mean(x, (1, 2), correction=0, keepdim=True)
        return (x - mean) * (variance + 0.01).rsqrt()

    def _augment(self, x):
        n = x.shape[0]
        r = torch.rand((10, n, 1, 1), device=self.device)
        t = (self.frame - 50) * (0.82 + 0.36 * r[0]) + 50 + 20 * (r[1] - 0.5)
        f = (self.freq - 32) * (0.93 + 0.14 * r[2]) + 32 + 4 * (r[3] - 0.5)
        grid = torch.stack(torch.broadcast_tensors(t / 50 - 1, f / 31.5 - 1), -1)
        x = F.grid_sample(
            x[:, None], grid, align_corners=True, padding_mode="border"
        )[:, 0]
        floor = x.amax((1, 2), keepdim=True) - 6 - 12 * r[4]
        tilt = (self.freq / 63 - 0.5) * (r[5] - 0.5) * 3
        x = self._normalize(torch.logaddexp(x + tilt, floor))
        tw = (r[6] * 17).floor()
        ts = (r[7] * (102 - tw)).floor()
        fw = (r[8] * 9).floor()
        fs = (r[9] * (65 - fw)).floor()
        mask = ((self.frame >= ts) & (self.frame < ts + tw)) | (
            (self.freq >= fs) & (self.freq < fs + fw)
        )
        return x.masked_fill_(mask, 0)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self._setup()
        if self.cuda:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = True

        n = len(y_train)
        features = torch.empty((n, 64, 101), dtype=torch.float16, device=self.device)
        for i in range(0, n, 384):
            pcm = torch.as_tensor(X_train[i:i + 384], device=self.device)
            features[i:i + len(pcm)].copy_(self._spectrogram(pcm))
        labels = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        self.model = _KeywordNet().to(device=self.device, memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=0.0014, weight_decay=0.015, fused=self.cuda
        )
        params = list(self.model.parameters())
        average = [p.detach().clone() for p in params]
        batch = 192
        total_steps = 100 * math.ceil(n / batch)
        step = 0
        if self.cuda:
            torch.cuda.synchronize()
        train_start = time.monotonic()
        budget = max(1.0, 4140 - (train_start - start))
        elapsed = 0.0
        self.model.train()
        while step < total_steps and elapsed < budget:
            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch):
                if len(idx) < 2:
                    continue
                progress = min(1.0, max(step / total_steps, elapsed / budget))
                warm = min(1.0, (step + 1) / 350, 1.0)
                if progress > 0.05:
                    warm = 1.0
                rate = 0.0014 * (0.08 + 0.92 * warm) * (
                    0.025 + 0.975 * (1 + math.cos(math.pi * progress)) / 2
                )
                optimizer.param_groups[0]["lr"] = rate
                x = self._augment(features[idx].float())
                target = labels[idx]
                mix = rng.random() < 0.45
                if mix:
                    ratio = float(rng.beta(0.25, 0.25))
                    ratio = max(ratio, 1 - ratio)
                    x = torch.lerp(x.roll(1, 0), x, ratio)
                x = x[:, None].contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.cuda):
                    logits = self.model(x)
                    loss = F.cross_entropy(logits, target, label_smoothing=0.035)
                    if mix:
                        other = F.cross_entropy(logits, target.roll(1), label_smoothing=0.035)
                        loss = ratio * loss + (1 - ratio) * other
                loss.backward()
                optimizer.step()
                step += 1
                if step % 5 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(average, params, max(0.025, 5 / step))
                if step % 16 == 0:
                    if self.cuda:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if elapsed >= budget:
                        break
                if step >= total_steps:
                    break
        with torch.no_grad():
            if step >= 5:
                torch._foreach_copy_(params, average)
        self.model.eval()
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        result = np.empty(len(X), dtype=np.int64)
        width = 8
        for i in range(0, len(X), width):
            pcm = torch.as_tensor(np.ascontiguousarray(X[i:i + width]), device=self.device)
            count = len(pcm)
            if count < width:
                pcm = F.pad(pcm, (0, 0, 0, width - count))
            x = self._normalize(self._spectrogram(pcm).half().float())
            logits = self.model(x[:, None].contiguous(memory_format=torch.channels_last))
            result[i:i + count] = logits[:count].argmax(1).cpu().numpy()
        return result
