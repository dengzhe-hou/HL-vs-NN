import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ResidualUnit(nn.Module):
    def __init__(self, in_channels, channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        if stride == (1, 1) and in_channels == channels:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.AvgPool2d(stride, stride, ceil_mode=True),
                nn.Conv2d(in_channels, channels, 1, bias=False),
                nn.BatchNorm2d(channels),
            )
        hidden = max(8, channels // 8)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        return F.relu(self.skip(x) + h * self.gate(h), inplace=True)


class SpeechNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [
            nn.Conv2d(1, 32, 5, stride=(2, 2), padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        ]
        width = 32
        for channels, stride in (
            (32, (1, 1)),
            (48, (2, 2)),
            (48, (1, 1)),
            (80, (2, 2)),
            (80, (1, 1)),
            (128, (2, 1)),
            (128, (1, 1)),
        ):
            layers.append(ResidualUnit(width, channels, stride))
            width = channels
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(256, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(192, 35),
        )

    def forward(self, x):
        h = self.encoder(x).float()
        mean = h.mean(dim=(2, 3))
        peak = h.amax(dim=(2, 3))
        return self.head(torch.cat((mean, peak), dim=1))


class Classifier:
    def _setup(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = torch.linspace(
            math.log1p(30 / 700), math.log1p(7900 / 700), 66, device=d
        ).expm1() * 700
        frequencies = torch.arange(257, device=d) * 31.25
        slope = (frequencies[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slope[:-1], 1 - slope[1:]).clamp_min_(0)
        self.filters /= self.filters.sum(1, keepdim=True).clamp_min_(1e-6)
        self.freq_axis = torch.linspace(-1, 1, 64, device=d)
        self.time_axis = torch.linspace(-1, 1, 101, device=d)

    def _mel(self, pcm):
        x = pcm.float().mul_(1 / 32768)
        emph = torch.cat((x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]), dim=1)
        spectrum = torch.stft(
            emph, 512, 160, 400, self.window, pad_mode="constant", return_complex=True
        )
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(self.filters, power)
        return mel.clamp_min_(1e-10).log_().to(torch.float16)

    def _normalize(self, z):
        z = torch.maximum(z, z.amax((1, 2), keepdim=True) - 16.0)
        return (z - z.mean((1, 2), keepdim=True)) * 0.24

    def _augment(self, z):
        n = len(z)
        d = self.device
        r = torch.rand(n, 10, 1, device=d)
        t = self.time_axis * (0.80 + 0.42 * r[:, 0]) + 0.32 * (r[:, 1] - 0.5)
        f = self.freq_axis * (0.93 + 0.14 * r[:, 2]) + 0.09 * (r[:, 3] - 0.5)
        f = f + (1 - self.freq_axis.square()) * (r[:, 4] - 0.5) * 0.11
        grid = torch.stack(
            (t[:, None].expand(-1, 64, -1), f[:, :, None].expand(-1, -1, 101)),
            dim=-1,
        )
        z = F.grid_sample(
            z[:, None], grid, padding_mode="border", align_corners=True
        )[:, 0]
        floor = z.amax((1, 2), keepdim=True) - (7 + 15 * r[:, 5:6])
        z = torch.logaddexp(z, floor + self.freq_axis[None, :, None] * (r[:, 6:7] - 0.5) * 5)
        z = self._normalize(z)
        time_mask = (self.time_axis - (2 * r[:, 7] - 1)).abs() < 0.13 * r[:, 8]
        freq_mask = (self.freq_axis - (2 * r[:, 9] - 1)).abs() < (
            0.14 * torch.rand(n, 1, device=d)
        )
        z.masked_fill_(time_mask[:, None] | freq_mask[:, :, None], 0)
        return z[:, None].contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4160
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self._setup()
        d = self.device
        gpu = d.type == "cuda"
        if gpu:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = False

        n = len(y_train)
        cache = torch.empty((n, 64, 101), dtype=torch.float16, device=d)
        for i in range(0, n, 256):
            pcm = torch.as_tensor(X_train[i:i + 256], device=d)
            cache[i:i + len(pcm)] = self._mel(pcm)
        labels = torch.as_tensor(y_train, device=d, dtype=torch.long)
        self.model = SpeechNet().to(device=d, memory_format=torch.channels_last)
        average = SpeechNet().to(device=d, memory_format=torch.channels_last)
        average.load_state_dict(self.model.state_dict())
        average.requires_grad_(False)
        params = list(self.model.parameters())
        avg_params = list(average.parameters())
        buffers = [b for b in self.model.buffers() if b.is_floating_point()]
        avg_buffers = [b for b in average.buffers() if b.is_floating_point()]
        optimizer = torch.optim.AdamW(
            params, lr=0.0015, weight_decay=0.015, fused=gpu
        )
        batch = 192 if gpu else 32
        batches = math.ceil(n / batch)
        train_start = time.monotonic()
        elapsed = 0.0
        step = 0
        for epoch in range(150):
            order = torch.randperm(n, device=d)
            for indices in order.split(batch):
                progress = max(
                    step / (150 * batches),
                    elapsed / max(1.0, deadline - train_start),
                )
                warm = min(1.0, (step + 1) / min(400, batches))
                cosine = 0.5 + 0.5 * math.cos(math.pi * min(progress, 1.0))
                optimizer.param_groups[0]["lr"] = 0.0015 * warm * (0.018 + 0.982 * cosine)
                z = self._augment(cache[indices].float())
                y = labels[indices]
                mix = 1.0
                if rng.random() < 0.35:
                    mix = float(rng.beta(0.25, 0.25))
                    z = torch.lerp(z.roll(1, dims=0), z, mix)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(d.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = self.model(z)
                    loss = F.cross_entropy(logits.float(), y, label_smoothing=0.035)
                    if mix != 1.0:
                        second = F.cross_entropy(
                            logits.float(), y.roll(1), label_smoothing=0.035
                        )
                        loss = mix * loss + (1 - mix) * second
                loss.backward()
                optimizer.step()
                step += 1
                if step % 4 == 0 or step == 1:
                    with torch.no_grad():
                        rate = max(0.012, 4 / (step + 3))
                        torch._foreach_lerp_(avg_params, params, rate)
                        torch._foreach_lerp_(avg_buffers, buffers, rate)
                if step % 8 == 0 or not gpu or step == 1:
                    if gpu:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if train_start + elapsed >= deadline:
                        break
            if time.monotonic() >= deadline:
                break
        self.model = average.eval()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        width = 16
        for i in range(0, len(X), width):
            count = min(width, len(X) - i)
            pcm = torch.zeros((width, 16000), dtype=torch.int16, device=self.device)
            pcm[:count].copy_(torch.as_tensor(X[i:i + count], device=self.device))
            z = self._normalize(self._mel(pcm).float())
            z = z[:, None].contiguous(memory_format=torch.channels_last)
            result[i:i + count] = self.model(z)[:count].argmax(1).cpu().numpy()
        return result
