import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1), dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            cin, cout, 3, stride=stride, padding=(1, dilation),
            dilation=(1, dilation), bias=False
        )
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = nn.Identity()
        if cin != cout or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout)
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)


class _SpeechNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Residual(32, 32),
            _Residual(32, 48, (2, 1)),
            _Residual(48, 48),
            _Residual(48, 80, (2, 2)),
            _Residual(80, 80),
            _Residual(80, 128, (2, 1)),
            _Residual(128, 128, dilation=2)
        )
        self.project = nn.Sequential(
            nn.Conv2d(128, 192, (4, 1), bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True)
        )
        self.context = nn.Sequential(
            nn.Conv2d(192, 192, (1, 5), padding=(0, 2), groups=192, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
            nn.Conv2d(192, 192, 1, bias=False),
            nn.BatchNorm2d(192)
        )
        self.attention = nn.Conv2d(192, 4, 1)
        self.head = nn.Sequential(nn.Dropout(0.16), nn.Linear(384, 35))

    def forward(self, x):
        h = self.project(self.encoder(x))
        h = F.silu(h + self.context(h))
        weights = self.attention(h).float().softmax(dim=-1)
        groups = h.float().reshape(h.shape[0], 4, 48, h.shape[-1])
        mean = (weights * groups).sum(dim=-1, keepdim=True)
        var = (weights * (groups - mean).square()).sum(dim=-1)
        pooled = torch.cat((mean.flatten(1), (var + 1e-5).sqrt().flatten(1)), dim=1)
        return self.head(pooled)


class Classifier:
    def _frontend(self):
        device = self.device
        self.window = torch.hann_window(400, device=device)
        edges = torch.linspace(
            math.log1p(30 / 700), math.log1p(7800 / 700), 66, device=device
        ).expm1() * 700
        hz = torch.arange(257, device=device) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        self.t = torch.linspace(-1, 1, 101, device=device).view(1, 1, 101)
        self.f = torch.linspace(-1, 1, 64, device=device).view(1, 64, 1)

    def _mel(self, pcm):
        x = pcm.float() * (1 / 32768)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]), dim=1)
        spec = torch.stft(
            x, 512, 160, 400, self.window, center=True, pad_mode="constant",
            return_complex=True
        )
        return (self.filters @ spec.abs().square()).clamp_min_(1e-10).log_()

    def _warp(self, z, t, f):
        t, f = torch.broadcast_tensors(t, f)
        grid = torch.stack((t, f), dim=-1).expand(z.shape[0], -1, -1, -1)
        return F.grid_sample(
            z[:, None], grid, mode="bilinear", padding_mode="border",
            align_corners=True
        )[:, 0]

    def _augment(self, z):
        n = len(z)

        def uniform(lo, hi):
            return torch.empty(n, 1, 1, device=z.device).uniform_(lo, hi)

        t = self.t * uniform(0.82, 1.20) + uniform(-0.17, 0.17)
        t = t + (1 - self.t.abs()) * uniform(-0.085, 0.085)
        f = self.f * uniform(0.92, 1.08) + uniform(-0.075, 0.075)
        z = self._warp(z, t, f)
        floor = uniform(-2.9, -0.2) + uniform(-0.8, 0.8) * self.f
        floor = floor + 0.24 * torch.randn_like(z)
        noisy = torch.logaddexp(z * self.scale, floor * self.scale) / self.scale
        z = torch.where(uniform(0, 1) < 0.48, noisy, z)
        z = z + uniform(-0.38, 0.38) + uniform(-0.27, 0.27) * self.f

        def mask(axis, limit):
            width = uniform(0, limit)
            start = uniform(0, 1) * (2 - width) - 1
            return (axis >= start) & (axis < start + width)

        return z.masked_fill(
            mask(self.t, 0.22) | mask(self.t, 0.14) | mask(self.f, 0.23), 0
        )

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        seed = int(seed)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        gpu = torch.cuda.is_available()
        self.device = torch.device("cpu")
        if gpu:
            device_index = torch.cuda.current_device()
            self.device = torch.device("cuda", device_index)
            total = torch.cuda.get_device_properties(device_index).total_memory
            fraction = min(36 * 1024**3, total - 4 * 1024**3) / total
            torch.cuda.memory.set_per_process_memory_fraction(fraction, device_index)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        self._frontend()
        n = len(y_train)
        y = torch.as_tensor(
            np.ascontiguousarray(y_train, dtype=np.int64), device=self.device
        )
        features = torch.empty(n, 64, 101, dtype=torch.float16, device=self.device)
        moments = torch.zeros(2, dtype=torch.float64, device=self.device)
        for pos in range(0, n, 256):
            samples = np.ascontiguousarray(X_train[pos:pos + 256], dtype=np.int16)
            pcm = torch.as_tensor(samples, device=self.device)
            z = self._mel(pcm)
            features[pos:pos + len(z)].copy_(z)
            moments += torch.stack((z.mean(), z.square().mean())).double() * len(z)
        mean, square_mean = (moments.float() / n).unbind()
        self.center = mean
        self.scale = (square_mean - mean.square()).clamp_min(1e-4).sqrt()

        self.model = _SpeechNet().to(self.device, memory_format=torch.channels_last)
        self.model.train()
        params = list(self.model.parameters())
        running = [
            b for name, b in self.model.named_buffers()
            if name.endswith(("running_mean", "running_var"))
        ]
        tracked = params + running
        averages = [p.detach().clone() for p in tracked]
        opt = torch.optim.AdamW(params, lr=0.0015, weight_decay=0.012, fused=gpu)
        batch = 256 if gpu else 64
        epoch_steps = math.ceil(n / batch)
        max_steps = 125 * epoch_steps
        train_start = time.monotonic()
        budget = max(1.0, started + 4160 - train_start)
        elapsed = 0.0
        step = 0
        average_updates = 0
        while elapsed < budget and step < max_steps:
            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch):
                progress = min(1.0, max(step / max_steps, elapsed / budget))
                warm = min(1.0, 0.09 + 0.91 * progress / 0.035)
                phase = max(0.0, (progress - 0.035) / 0.965)
                decay = 0.016 + 0.984 * (0.5 + 0.5 * math.cos(math.pi * phase))
                opt.param_groups[0]["lr"] = 0.0015 * warm * decay
                z = self._augment((features[idx].float() - self.center) / self.scale)
                target = y[idx]
                mix = 1.0
                if rng.random() < 0.38:
                    mix = float(rng.beta(0.25, 0.25))
                    mix = max(mix, 1 - mix)
                    z = torch.lerp(z.flip((0,)), z, mix)
                z = z[:, None].contiguous(memory_format=torch.channels_last)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = self.model(z).float()
                    loss = F.cross_entropy(logits, target, label_smoothing=0.025)
                    if mix < 1:
                        second = F.cross_entropy(
                            logits, target.flip((0,)), label_smoothing=0.025
                        )
                        loss = mix * loss + (1 - mix) * second
                loss.backward()
                opt.step()
                step += 1
                if step % 8 == 0:
                    if progress >= 0.60:
                        average_updates += 1
                        rate = max(1.0 / average_updates, 1 - math.exp(-8 / epoch_steps))
                        with torch.no_grad():
                            torch._foreach_lerp_(averages, tracked, rate)
                    if gpu:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if elapsed >= budget:
                        break
        if average_updates:
            with torch.no_grad():
                torch._foreach_copy_(tracked, averages)
        self.model.eval()
        return self

    @torch.inference_mode()
    def predict(self, X):
        output = np.empty(len(X), dtype=np.int64)
        batch = 8
        for pos in range(0, len(X), batch):
            samples = np.ascontiguousarray(X[pos:pos + batch], dtype=np.int16)
            pcm = torch.as_tensor(samples, device=self.device)
            count = len(pcm)
            if count < batch:
                pcm = F.pad(pcm, (0, 0, 0, batch - count))
            z = (self._mel(pcm).half().float() - self.center) / self.scale
            slower = self._warp(z, self.t * 0.945 - 0.024, self.f - 0.017)
            faster = self._warp(z, self.t * 1.055 + 0.024, self.f + 0.017)
            views = torch.cat((z, slower, faster))[:, None]
            logits = self.model(views.contiguous(memory_format=torch.channels_last))
            base, left, right = logits.split(batch)
            labels = (2 * base + left + right).argmax(dim=1)
            output[pos:pos + count] = labels[:count].cpu().numpy()
        return output
