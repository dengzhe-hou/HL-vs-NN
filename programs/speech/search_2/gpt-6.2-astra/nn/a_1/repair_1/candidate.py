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
            inputs, outputs, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outputs)
        self.second = nn.Conv2d(
            outputs, outputs, 3, padding=(1, dilation),
            dilation=(1, dilation), bias=False
        )
        self.bn2 = nn.BatchNorm2d(outputs)
        self.skip = nn.Identity()
        if inputs != outputs or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outputs)
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.first(x)), inplace=True)
        return F.relu(self.bn2(self.second(h)) + self.skip(x), inplace=True)


class _SpeechNet(nn.Module):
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
            _Block(128, 128, dilation=2),
        )
        self.project = nn.Sequential(
            nn.Conv1d(512, 192, 1, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True)
        )
        self.attention = nn.Conv1d(192, 4, 1)
        self.head = nn.Sequential(nn.Dropout(0.16), nn.Linear(576, 35))

    def forward(self, x):
        h = self.project(self.encoder(x).flatten(1, 2))
        weights = self.attention(h).float().softmax(-1).unsqueeze(2)
        bands = h.float().reshape(h.shape[0], 4, 48, -1)
        mean = (bands * weights).sum(-1, keepdim=True)
        var = ((bands - mean).square() * weights).sum(-1)
        # The signed difference retains coarse word order after pooling.
        half = h.shape[-1] // 2
        change = bands[..., half:].mean(-1) - bands[..., :half].mean(-1)
        pooled = torch.cat(
            (mean.flatten(1), (var + 1e-5).sqrt().flatten(1), change.flatten(1)),
            dim=1
        )
        return self.head(pooled)


class Classifier:
    def _setup_frontend(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = torch.linspace(
            math.log1p(30 / 700), math.log1p(7850 / 700), 66, device=d
        ).expm1() * 700
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        self.t = torch.linspace(-1, 1, 101, device=d).view(1, 1, 101)
        self.f = torch.linspace(-1, 1, 64, device=d).view(1, 64, 1)

    def _mel(self, pcm):
        x = pcm.float() * (1.0 / 32768)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]), dim=1)
        spectrum = torch.stft(
            x, 512, 160, 400, self.window, center=True, pad_mode="constant",
            return_complex=True
        )
        return (self.filters @ spectrum.abs().square()).clamp_min_(1e-10).log_()

    def _warp(self, z, t, f):
        t, f = torch.broadcast_tensors(t, f)
        grid = torch.stack((t, f), dim=-1).expand(len(z), -1, -1, -1)
        return F.grid_sample(
            z.unsqueeze(1), grid, mode="bilinear", padding_mode="border",
            align_corners=True
        ).squeeze(1)

    def _augment(self, z):
        n = len(z)

        def uniform(low, high):
            return torch.empty(n, 1, 1, device=z.device).uniform_(low, high)

        speed = uniform(0.82, 1.20)
        t = self.t * speed + uniform(-0.17, 0.17)
        t = t + (1 - self.t.square()) * uniform(-0.06, 0.06)
        f = self.f * uniform(0.92, 1.09) + uniform(-0.075, 0.075)
        z = self._warp(z, t, f)
        z = z + uniform(-0.40, 0.40) + uniform(-0.34, 0.34) * self.f
        # Simulate broad microphone response differences.
        center = uniform(-0.9, 0.9)
        response = torch.exp(-((self.f - center) / uniform(0.18, 0.65)).square())
        z = z + response * uniform(-0.58, 0.40)
        floor = uniform(-3.0, -0.25) + uniform(-0.95, 0.95) * self.f
        floor = floor + 0.22 * torch.randn_like(z)
        noisy = torch.logaddexp(z * self.scale, floor * self.scale) / self.scale
        z = torch.where(uniform(0, 1) < 0.48, noisy, z)

        def mask(axis, maximum):
            width = uniform(0, maximum)
            left = -1 + uniform(0, 1) * (2 - width)
            return (axis >= left) & (axis < left + width)

        return z.masked_fill(
            mask(self.t, 0.20) | mask(self.t, 0.14) | mask(self.f, 0.23), 0
        )

    def _input(self, z):
        return z.unsqueeze(1).contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        if gpu:
            total = torch.cuda.get_device_properties(self.device).total_memory
            cap = min(36 * 1024**3, total - 4 * 1024**3)
            torch.cuda.set_per_process_memory_fraction(cap / total, self.device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self._setup_frontend()
        n = len(y_train)
        y = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        features = torch.empty(n, 64, 101, dtype=torch.float16, device=self.device)
        moments = torch.zeros(2, device=self.device, dtype=torch.float64)
        for pos in range(0, n, 256):
            pcm = torch.as_tensor(X_train[pos:pos + 256], device=self.device)
            mel = self._mel(pcm)
            features[pos:pos + len(mel)].copy_(mel)
            moments[0] += mel.sum(dtype=torch.float64)
            moments[1] += mel.square().sum(dtype=torch.float64)
        mean, mean_square = (moments / features.numel()).float().unbind()
        self.center = mean
        self.scale = (mean_square - mean.square()).clamp_min(1e-4).sqrt()
        self.model = _SpeechNet().to(self.device, memory_format=torch.channels_last)
        params = list(self.model.parameters())
        opt = torch.optim.AdamW(params, lr=0.0016, weight_decay=0.012, fused=gpu)
        batch = 256 if gpu else 64
        epoch_steps = math.ceil(n / batch)
        max_steps = 135 * epoch_steps
        train_start = time.monotonic()
        budget = max(1.0, start + 4160 - train_start)
        elapsed = 0.0
        step = 0
        averaged = None
        tracked = [p.detach() for p in params]
        tracked.extend(b for b in self.model.buffers() if b.is_floating_point())
        self.model.train()
        while step < max_steps and elapsed < budget:
            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch):
                progress = min(1.0, max(step / max_steps, elapsed / budget))
                warmup = min(1.0, 0.08 + progress / 0.035)
                phase = max(0.0, (progress - 0.035) / 0.965)
                decay = 0.5 * (1 + math.cos(math.pi * phase))
                opt.param_groups[0]["lr"] = 0.0016 * warmup * (0.018 + 0.982 * decay)
                z = self._augment((features[idx].float() - self.center) / self.scale)
                target = y[idx]
                mix = 1.0
                if rng.random() < 0.38:
                    r = float(rng.beta(0.24, 0.24))
                    mix = max(r, 1 - r)
                    z = torch.lerp(z.flip((0,)), z, mix)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = self.model(self._input(z)).float()
                    loss = F.cross_entropy(logits, target, label_smoothing=0.025)
                    if mix != 1.0:
                        other = F.cross_entropy(
                            logits, target.flip((0,)), label_smoothing=0.025
                        )
                        loss = mix * loss + (1 - mix) * other
                loss.backward()
                opt.step()
                step += 1
                if step % 8 == 0 or step == 1:
                    if progress >= 0.55:
                        if averaged is None:
                            averaged = [p.clone() for p in tracked]
                        else:
                            torch._foreach_lerp_(averaged, tracked, 0.025)
                    if gpu:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if elapsed >= budget:
                        break
        if averaged is not None:
            torch._foreach_copy_(tracked, averaged)
        self.model.eval()
        del features, opt, averaged
        if gpu:
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        size = 8
        for pos in range(0, len(X), size):
            pcm = torch.as_tensor(X[pos:pos + size], device=self.device)
            count = len(pcm)
            if count < size:
                pcm = F.pad(pcm, (0, 0, 0, size - count))
            z = (self._mel(pcm).half().float() - self.center) / self.scale
            early = self._warp(z, self.t * 0.96 - 0.032, self.f * 0.985)
            late = self._warp(z, self.t * 1.04 + 0.032, self.f * 1.015)
            views = self._input(torch.cat((z, early, late), dim=0))
            clean, first, second = self.model(views).split(size)
            scores = clean + 0.5 * (first + second)
            result[pos:pos + count] = scores[:count].argmax(1).cpu().numpy()
        return result
