import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, inputs, outputs, stride=(1, 1), dilation=1):
        super().__init__()
        self.first = nn.Conv2d(
            inputs, outputs, 3, stride=stride, padding=(1, dilation),
            dilation=(1, dilation), bias=False
        )
        self.norm1 = nn.BatchNorm2d(outputs)
        self.second = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(outputs)
        self.shortcut = nn.Identity()
        if inputs != outputs or stride != (1, 1):
            self.shortcut = nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outputs)
            )

    def forward(self, x):
        h = F.relu(self.norm1(self.first(x)), inplace=True)
        return F.relu(self.norm2(self.second(h)) + self.shortcut(x), inplace=True)


class _Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2, bias=False),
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
        self.classifier = nn.Sequential(nn.Dropout(0.15), nn.Linear(384, 35))

    def forward(self, x):
        h = self.sequence(self.encoder(x).flatten(1, 2))
        weights = self.attention(h).float().softmax(dim=-1).unsqueeze(2)
        values = h.float().unflatten(1, (4, 48))
        mean = (values * weights).sum(dim=-1)
        var = ((values - mean.unsqueeze(-1)).square() * weights).sum(dim=-1)
        pooled = torch.cat((mean.flatten(1), (var + 1e-5).sqrt().flatten(1)), dim=1)
        return self.classifier(pooled)


class Classifier:
    def _setup(self):
        device = self.device
        self.window = torch.hann_window(400, device=device)
        edges = torch.linspace(
            math.log1p(30 / 700), math.log1p(7800 / 700), 66, device=device
        ).expm1().mul_(700)
        hz = torch.arange(257, device=device) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min_(0)
        self.t = torch.linspace(-1, 1, 101, device=device).view(1, 1, 101)
        self.f = torch.linspace(-1, 1, 64, device=device).view(1, 64, 1)

    def _mel(self, pcm):
        wave = pcm.float() * (1.0 / 32768)
        wave = torch.cat((wave[:, :1], wave[:, 1:] - 0.96 * wave[:, :-1]), dim=1)
        spectrum = torch.stft(
            wave, 512, 160, 400, self.window, center=True, pad_mode="constant",
            return_complex=True
        )
        return (self.filters @ spectrum.abs().square()).clamp_min_(1e-10).log_()

    def _warp(self, z, t, f):
        grid = torch.stack(torch.broadcast_tensors(t, f), dim=-1)
        return F.grid_sample(
            z.unsqueeze(1), grid.expand(len(z), -1, -1, -1),
            padding_mode="border", align_corners=True
        ).squeeze(1)

    def _augment(self, z):
        def uniform(low, high):
            return torch.empty(len(z), 1, 1, device=z.device).uniform_(low, high)

        t = self.t * uniform(0.80, 1.22) + uniform(-0.18, 0.18)
        f = self.f * uniform(0.94, 1.06) + uniform(-0.085, 0.085)
        z = self._warp(z, t, f)
        floor = uniform(-2.8, -0.18) + self.f * uniform(-0.85, 0.85)
        floor = floor + 0.24 * torch.randn_like(z)
        noisy = torch.logaddexp(z * self.scale, floor * self.scale) / self.scale
        z = torch.where(uniform(0, 1) < 0.55, noisy, z)
        z = z + uniform(-0.38, 0.38) + self.f * uniform(-0.3, 0.3)

        def mask(axis, maximum):
            width = uniform(0, maximum)
            offset = -1 + uniform(0, 1) * (2 - width)
            return (axis >= offset) & (axis < offset + width)

        return z.masked_fill(
            mask(self.t, 0.20) | mask(self.t, 0.14) | mask(self.f, 0.22), 0
        )

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        gpu = torch.cuda.is_available()
        self.device = (
            torch.device("cuda", torch.cuda.current_device()) if gpu else torch.device("cpu")
        )
        if gpu:
            capacity = torch.cuda.get_device_properties(self.device).total_memory
            limit = min(36 * 1024**3, capacity - 4 * 1024**3)
            torch.cuda.set_per_process_memory_fraction(limit / capacity, self.device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self._setup()
        n = len(y_train)
        labels = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        cache = torch.empty(n, 64, 101, dtype=torch.float16, device=self.device)
        moments = torch.zeros(2, dtype=torch.float64, device=self.device)
        for pos in range(0, n, 256):
            mel = self._mel(torch.as_tensor(X_train[pos:pos + 256], device=self.device))
            cache[pos:pos + len(mel)].copy_(mel)
            moments[0] += mel.sum(dtype=torch.float64)
            moments[1] += mel.square().sum(dtype=torch.float64)
        moments = (moments / cache.numel()).float()
        self.center = moments[0]
        self.scale = (moments[1] - self.center.square()).clamp_min(1e-4).sqrt()

        model = _Network().to(self.device, memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.0016, weight_decay=0.015, fused=gpu
        )
        averaged = _Network().to(self.device, memory_format=torch.channels_last)
        averaged.load_state_dict(model.state_dict())
        averaged.requires_grad_(False)
        current = list(model.parameters())
        shadow = list(averaged.parameters())
        batch = 256 if gpu else 64
        epoch_length = math.ceil(n / batch)
        max_steps = epoch_length * 120
        training_start = time.monotonic()
        budget = max(1.0, start + 4160 - training_start)
        step = 0
        elapsed = 0.0
        while step < max_steps and elapsed < budget:
            for idx in torch.randperm(n, device=self.device).split(batch):
                progress = min(1.0, max(elapsed / budget, step / max_steps))
                warm = min(1.0, (step + 1) / 400, 0.10 + progress / 0.025)
                phase = max(0.0, (progress - 0.035) / 0.965)
                cosine = 0.5 + 0.5 * math.cos(math.pi * phase)
                optimizer.param_groups[0]["lr"] = 0.0016 * warm * (0.025 + 0.975 * cosine)

                z = self._augment((cache[idx].float() - self.center) / self.scale)
                target = labels[idx]
                mix = 1.0
                if rng.random() < 0.35:
                    ratio = float(rng.beta(0.3, 0.3))
                    mix = max(ratio, 1 - ratio)
                    z = z.lerp(z.flip((0,)), 1 - mix)
                z = z.unsqueeze(1).contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = model(z).float()
                    loss = F.cross_entropy(logits, target, label_smoothing=0.025)
                    if mix < 1.0:
                        other = F.cross_entropy(
                            logits, target.flip((0,)), label_smoothing=0.025
                        )
                        loss = loss.lerp(other, 1 - mix)
                loss.backward()
                optimizer.step()
                step += 1
                if step % 8 == 0:
                    with torch.no_grad():
                        horizon = min(1.25 * epoch_length, step / 12)
                        torch._foreach_lerp_(shadow, current, 1 - math.exp(-8 / horizon))
                if step == 1 or step % 8 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - training_start
                    if elapsed >= budget:
                        break

        with torch.no_grad():
            if step < 8:
                averaged.load_state_dict(model.state_dict())
            for dst, src in zip(averaged.buffers(), model.buffers()):
                dst.copy_(src)
            # Refresh activation statistics on clean speech with the averaged weights.
            norms = [layer for layer in averaged.modules()
                     if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d))]
            averaged.eval()
            for layer in norms:
                layer.train()
                layer.momentum = 0.12
            indices = torch.randperm(n, device=self.device)[:min(n, 8192)]
            for idx in indices.split(128):
                if time.monotonic() >= start + 4180:
                    break
                z = (cache[idx].float() - self.center) / self.scale
                averaged(z.unsqueeze(1).contiguous(memory_format=torch.channels_last))
                if gpu:
                    torch.cuda.synchronize()
        self.model = averaged.eval()
        return self

    @torch.inference_mode()
    def predict(self, X):
        output = np.empty(len(X), dtype=np.int64)
        size = 12
        for pos in range(0, len(X), size):
            # A fixed view layout gives singleton and grouped calls the same kernels.
            pcm = torch.as_tensor(np.ascontiguousarray(X[pos:pos + size]), device=self.device)
            count = len(pcm)
            if count < size:
                pcm = F.pad(pcm, (0, 0, 0, size - count))
            z = (self._mel(pcm).half().float() - self.center) / self.scale
            left = self._warp(z, self.t * 0.965 - 0.018, self.f - 0.018)
            right = self._warp(z, self.t * 1.035 + 0.018, self.f + 0.018)
            views = torch.cat((z, left, right)).unsqueeze(1)
            scores = self.model(views.contiguous(memory_format=torch.channels_last))
            base, low, high = scores.split(size)
            pred = (2 * base + low + high).argmax(dim=1)
            output[pos:pos + count] = pred[:count].cpu().numpy()
        return output
