import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _AcousticBlock(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        if inputs == outputs and stride == (1, 1):
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.AvgPool2d(stride, stride, ceil_mode=True),
                nn.Conv2d(inputs, outputs, 1, bias=False),
                nn.BatchNorm2d(outputs),
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)


class _TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv = nn.Conv1d(
            width, width, 5, padding=2 * dilation, dilation=dilation,
            groups=8, bias=False,
        )
        self.bn = nn.BatchNorm1d(width)
        self.mix = nn.Conv1d(width, width, 1, bias=False)
        self.out = nn.BatchNorm1d(width)

    def forward(self, x):
        h = F.silu(self.bn(self.conv(x)))
        return F.silu(x + self.out(self.mix(h)))


class _CommandNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 5, (2, 2), 2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _AcousticBlock(32, 32, (1, 1)),
            _AcousticBlock(32, 48, (2, 1)),
            _AcousticBlock(48, 64, (2, 2)),
            _AcousticBlock(64, 80, (2, 1)),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(320, 192, 1, bias=False),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            _TemporalBlock(192, 1),
            _TemporalBlock(192, 2),
            _TemporalBlock(192, 3),
        )
        self.attention = nn.Conv1d(192, 1, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(384), nn.Dropout(0.18), nn.Linear(384, classes),
        )

    def forward(self, x):
        h = self.encoder(x.contiguous(memory_format=torch.channels_last))
        h = self.temporal(h.flatten(1, 2))
        p = self.attention(h).float().softmax(-1).to(h.dtype)
        pooled = torch.cat(((h * p).sum(-1), h.mean(-1)), dim=1)
        return self.head(pooled)


class Classifier:
    def _setup_frontend(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        mel_edges = torch.linspace(
            math.log1p(40 / 700), math.log1p(7900 / 700), 66, device=d,
        )
        edges = 700 * mel_edges.expm1()
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min_(0)
        self.freq = torch.linspace(-1, 1, 64, device=d)[None, :, None]
        self.frames = torch.arange(100, device=d)[None, None, :]
        self.bins = torch.arange(64, device=d)[None, :, None]

    def _mel(self, pcm):
        x = pcm.float().mul_(1 / 32768)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), dim=1)
        spec = torch.stft(
            x, 512, 160, 400, self.window, center=True, pad_mode="constant",
            return_complex=True,
        )[:, :, :100]
        power = spec.real.square() + spec.imag.square()
        return (self.filters @ power).clamp_min_(1e-9).log_()

    def _rand(self, n):
        return torch.rand(n, 1, 1, device=self.device)

    def _augment(self, z):
        n = z.shape[0]
        theta = torch.zeros(n, 2, 3, device=self.device)
        u = torch.rand(n, 4, device=self.device)
        theta[:, 0, 0] = 0.81 + 0.40 * u[:, 0]
        theta[:, 1, 1] = 0.91 + 0.18 * u[:, 1]
        theta[:, 0, 2] = 0.40 * (u[:, 2] - 0.5)
        theta[:, 1, 2] = 0.10 * (u[:, 3] - 0.5)
        shape = (n, 1, 64, 100)
        grid = F.affine_grid(theta, shape, align_corners=False)
        z = F.grid_sample(
            z[:, None], grid, padding_mode="border", align_corners=False,
        )[:, 0]
        tilt = (self._rand(n) - 0.5) * 4
        floor = z.amax((1, 2), keepdim=True) - 7 - 19 * self._rand(n)
        z = torch.logaddexp(z, floor + tilt * self.freq)
        z = z + (self._rand(n) - 0.5) * 3 * self.freq
        z = self._normalize(z)
        mask = torch.zeros_like(z, dtype=torch.bool)
        for _ in range(2):
            tw = self._rand(n) * 13
            fw = self._rand(n) * 7
            t0 = self._rand(n) * (101 - tw)
            f0 = self._rand(n) * (65 - fw)
            mask |= (self.frames >= t0) & (self.frames < t0 + tw)
            mask |= (self.bins >= f0) & (self.bins < f0 + fw)
        return z.masked_fill_(mask, 0)[:, None]

    @staticmethod
    def _normalize(z):
        var, mean = torch.var_mean(z, dim=(1, 2), correction=0, keepdim=True)
        return (z - mean) * (var + 0.04).rsqrt()

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        if cuda:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.cuda.set_per_process_memory_fraction(0.89)
        self._setup_frontend()
        n = len(y_train)
        y = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
        cache = torch.empty(n, 64, 100, dtype=torch.float16, device=self.device)
        for start in range(0, n, 256):
            pcm = torch.as_tensor(X_train[start:start + 256], device=self.device)
            cache[start:start + len(pcm)].copy_(self._mel(pcm))
        classes = int(y.max().item()) + 1
        self.model = _CommandNet(classes).to(self.device)
        self.model.encoder.to(memory_format=torch.channels_last)
        averaged = _CommandNet(classes).to(self.device)
        averaged.encoder.to(memory_format=torch.channels_last)
        averaged.load_state_dict(self.model.state_dict())
        averaged.requires_grad_(False)
        params = list(self.model.parameters())
        avg_params = list(averaged.parameters())
        optimizer = torch.optim.AdamW(
            params, lr=0.002, weight_decay=0.015, fused=cuda,
        )
        counts = torch.bincount(y, minlength=classes).float().clamp_min_(1)
        weights = counts.pow(-0.35)
        weights /= weights[y].mean()
        batch = 192
        batches = math.ceil(n / batch)
        deadline = started + 4160
        train_start = time.monotonic()
        span = max(1.0, deadline - train_start)
        step = 0
        stop = False
        elapsed = 0.0
        for epoch in range(160):
            order = torch.randperm(n, device=self.device)
            for indices in order.split(batch):
                if step % 12 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if elapsed >= span and step:
                        stop = True
                        break
                progress = min(1.0, max(elapsed / span, step / (160 * batches)))
                warmup = min(1.0, (step + 1) / 350, 1.0)
                rate = 0.0019 * (0.025 + 0.975 * (1 + math.cos(math.pi * progress)) / 2)
                optimizer.param_groups[0]["lr"] = rate * (0.08 + 0.92 * warmup)
                z = self._augment(cache[indices].float())
                labels = y[indices]
                mix = 1.0
                if rng.random() < 0.4 and len(indices) > 1:
                    mix = float(rng.beta(0.3, 0.3))
                    mix = max(mix, 1 - mix)
                    z = z.mul(mix).add_(z.roll(1, 0), alpha=1 - mix)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
                    logits = self.model(z)
                log_probs = logits.float().log_softmax(1)
                smooth = -0.035 * log_probs.mean(1)
                own = -0.965 * log_probs.gather(1, labels[:, None])[:, 0]
                loss = mix * weights[labels] * (own + smooth)
                if mix < 1:
                    other = labels.roll(1)
                    other_loss = -0.965 * log_probs.gather(1, other[:, None])[:, 0]
                    loss = loss + (1 - mix) * weights[other] * (other_loss + smooth)
                loss.mean().backward()
                optimizer.step()
                step += 1
                if step % 8 == 0 or step == 1:
                    with torch.no_grad():
                        alpha = min(1.0, max(0.027, 8 / step))
                        torch._foreach_lerp_(avg_params, params, alpha)
                        for target, current in zip(averaged.buffers(), self.model.buffers()):
                            if target.is_floating_point():
                                target.lerp_(current, alpha)
                            else:
                                target.copy_(current)
            if stop:
                break
        self.model = averaged.eval()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        batch = 8
        for start in range(0, len(X), batch):
            data = torch.as_tensor(
                np.ascontiguousarray(X[start:start + batch]), device=self.device,
            )
            size = len(data)
            if size < batch:
                data = F.pad(data, (0, 0, 0, batch - size))
            z = self._normalize(self._mel(data).half().float())[:, None]
            labels = self.model(z).argmax(1)
            result[start:start + size] = labels[:size].cpu().numpy()
        return result
