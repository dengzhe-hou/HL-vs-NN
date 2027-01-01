import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(400))
        edges = 700.0 * torch.expm1(
            torch.linspace(math.log1p(30.0 / 700.0), math.log1p(7900.0 / 700.0), 82)
        )
        hz = torch.arange(257, dtype=torch.float32) * 31.25
        rise = (hz[None, :] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
        fall = (edges[2:, None] - hz[None, :]) / (edges[2:] - edges[1:-1])[:, None]
        self.register_buffer("bank", torch.minimum(rise, fall).clamp_min(0))

    def forward(self, pcm):
        x = pcm.float() * (1.0 / 32768.0)
        spectrum = torch.stft(
            x, 512, 160, 400, self.window, center=True,
            pad_mode="constant", return_complex=True
        )
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(self.bank, power).clamp_min_(1e-10).log_()
        mel = (mel - mel.amax(dim=(1, 2), keepdim=True)).clamp_min_(-18.0)
        return (mel + 9.0) * (1.0 / 4.5)


class _Residual(nn.Module):
    def __init__(self, inputs, outputs, stride, dilation=1):
        super().__init__()
        self.first = nn.Conv2d(
            inputs, outputs, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outputs)
        self.second = nn.Conv2d(
            outputs, outputs, 3, padding=(1, dilation),
            dilation=(1, dilation), bias=False
        )
        self.bn2 = nn.BatchNorm2d(outputs)
        if inputs == outputs and stride == (1, 1):
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outputs)
            )

    def forward(self, x):
        y = F.relu(self.bn1(self.first(x)), inplace=True)
        return F.relu(self.bn2(self.second(y)) + self.skip(x), inplace=True)


class _KeywordNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=(2, 2), padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Residual(32, 32, (2, 1)),
            _Residual(32, 48, (2, 2)),
            _Residual(48, 48, (1, 1)),
            _Residual(48, 80, (2, 1)),
            _Residual(80, 80, (1, 1), 2),
            _Residual(80, 128, (2, 2)),
            _Residual(128, 128, (1, 1))
        )
        self.proj = nn.Sequential(
            nn.Conv1d(384, 192, 1, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True)
        )
        self.attention = nn.Conv1d(192, 1, 1)
        self.head = nn.Sequential(nn.Dropout(0.18), nn.Linear(384, 35))

    def forward(self, x):
        x = self.layers(x)
        x = self.proj(x.flatten(1, 2))
        a = self.attention(x).float().softmax(-1)
        x = x.float()
        mean = (a * x).sum(-1)
        std = (a * (x - mean.unsqueeze(-1)).square()).sum(-1).clamp_min(1e-5).sqrt()
        return self.head(torch.cat((mean, std), dim=1))


class Classifier:
    def _augment(self, features):
        n = features.shape[0]
        d = features.device

        def uniform(low, high):
            return torch.empty(n, 1, 1, device=d).uniform_(low, high)

        t = self.time_axis * uniform(0.81, 1.22) + uniform(-0.19, 0.19)
        f = self.freq_axis * uniform(0.91, 1.11) + uniform(-0.075, 0.075)
        grid = torch.stack((t.expand(n, 80, 101), f.expand(n, 80, 101)), -1)
        x = F.grid_sample(
            features.float().unsqueeze(1) + 2.0, grid, align_corners=True
        ).squeeze(1) - 2.0
        floor = uniform(-2.4, -0.85) + uniform(-0.45, 0.45) * self.freq_axis
        x = torch.maximum(x, floor)
        x = x * uniform(0.86, 1.15) + uniform(-0.20, 0.20)

        def band(axis, max_width):
            width = uniform(0.0, max_width)
            start = -1.0 + uniform(0.0, 1.0) * (2.0 - width)
            return (axis >= start) & (axis < start + width)

        mask = band(self.time_axis, 0.23) | band(self.freq_axis, 0.19)
        x = x.masked_fill(mask, 0.0)
        return x.unsqueeze(1).contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4160.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda")
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, (torch.cuda.get_device_properties(0).total_memory - 4 * 1024**3)
                / torch.cuda.get_device_properties(0).total_memory), 0
        )
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.front = _Frontend().to(self.device)
        self.time_axis = torch.linspace(-1, 1, 101, device=self.device).view(1, 1, 101)
        self.freq_axis = torch.linspace(-1, 1, 80, device=self.device).view(1, 80, 1)
        y = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
        n = len(y)
        cache = torch.empty(n, 80, 101, dtype=torch.float16, device=self.device)
        with torch.no_grad():
            for i in range(0, n, 256):
                pcm = torch.as_tensor(X_train[i:i + 256], device=self.device)
                cache[i:i + len(pcm)].copy_(self.front(pcm))

        self.model = _KeywordNet().to(self.device, memory_format=torch.channels_last)
        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.0018, weight_decay=0.018,
                                fused=True)
        batch = 192
        steps_per_epoch = math.ceil(n / batch)
        max_steps = 140 * steps_per_epoch
        target = max_steps
        warm = steps_per_epoch
        step = 0
        torch.cuda.synchronize()
        training_start = time.monotonic()
        now = training_start
        last_check = training_start
        seconds_per_step = None
        while step < target and now < deadline:
            order = torch.randperm(n, device=self.device)
            for ids in order.split(batch):
                if step >= target or now >= deadline:
                    break
                progress = max(0.0, (step - warm) / max(target - warm, 1))
                lr = 0.0018 * min(1.0, (step + 20) / warm)
                lr *= 0.018 + 0.982 * (1.0 + math.cos(math.pi * min(1.0, progress))) / 2.0
                opt.param_groups[0]["lr"] = lr
                x = self._augment(cache[ids])
                labels = y[ids]
                mix = 1.0
                if rng.random() < 0.4:
                    mix = float(rng.beta(0.24, 0.24))
                    mix = max(mix, 1.0 - mix)
                    x = torch.lerp(x.roll(1, 0), x, mix)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(x)
                    loss = F.cross_entropy(logits, labels, label_smoothing=0.035)
                    if mix < 1.0:
                        other = F.cross_entropy(logits, labels.roll(1), label_smoothing=0.035)
                        loss = mix * loss + (1.0 - mix) * other
                loss.backward()
                opt.step()
                step += 1
                if step % 16 == 0:
                    torch.cuda.synchronize()
                    now = time.monotonic()
                    recent = (now - last_check) / 16.0
                    last_check = now
                    if seconds_per_step is None or step == 32:
                        seconds_per_step = recent
                    else:
                        seconds_per_step = 0.94 * seconds_per_step + 0.06 * recent
                    if step >= 32:
                        remaining = int(max(0.0, deadline - now - 2.0) / seconds_per_step)
                        target = min(max_steps, step + remaining)
        self.model.eval()
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        width = 16
        for i in range(0, n, width):
            block = torch.as_tensor(X[i:i + width], device=self.device)
            count = len(block)
            if count < width:
                block = torch.cat((block, block[-1:].expand(width - count, -1)), dim=0)
            features = self.front(block).half().float().unsqueeze(1)
            logits = self.model(features.contiguous(memory_format=torch.channels_last))
            result[i:i + count] = logits[:count].argmax(1).cpu().numpy()
        return result
