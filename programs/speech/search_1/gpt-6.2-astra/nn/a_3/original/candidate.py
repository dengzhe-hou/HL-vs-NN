import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _AcousticBlock(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
        )
        self.second = nn.Sequential(
            nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False),
            nn.BatchNorm2d(outputs),
        )
        self.skip = nn.Identity()
        if inputs != outputs or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.AvgPool2d(stride, stride, ceil_mode=True),
                nn.Conv2d(inputs, outputs, 1, bias=False),
                nn.BatchNorm2d(outputs),
            )

    def forward(self, x):
        return F.relu(self.second(self.first(x)) + self.skip(x), inplace=True)


class _TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation,
                      groups=8, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
        )
        self.mix = nn.Sequential(
            nn.Conv1d(width, width, 1, bias=False),
            nn.BatchNorm1d(width),
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(width, width // 8, 1),
            nn.SiLU(),
            nn.Conv1d(width // 8, width, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        h = self.mix(self.local(x))
        return F.silu(x + h * self.gate(h))


class _CommandNet(nn.Module):
    def __init__(self, temporal_view):
        super().__init__()
        self.temporal_view = temporal_view
        if temporal_view:
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 32, (5, 5), (2, 1), 2, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                _AcousticBlock(32, 48, (2, 2)),
                _AcousticBlock(48, 64, (2, 1)),
            )
            channels, width, dilations = 512, 192, (1, 2, 4, 1)
        else:
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 32, 5, (2, 2), 2, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                _AcousticBlock(32, 32, (1, 1)),
                _AcousticBlock(32, 48, (2, 1)),
                _AcousticBlock(48, 64, (2, 2)),
                _AcousticBlock(64, 80, (2, 1)),
            )
            channels, width, dilations = 320, 192, (1, 2, 3)

        self.temporal = nn.Sequential(
            nn.Conv1d(channels, width, 1, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            *[_TemporalBlock(width, dilation) for dilation in dilations],
        )
        self.attention = nn.Conv1d(width, 4, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(width * 2),
            nn.Dropout(0.15),
            nn.Linear(width * 2, 35),
        )

    def forward(self, x):
        h = self.encoder(x.contiguous(memory_format=torch.channels_last))
        h = self.temporal(h.flatten(1, 2))
        n, width, frames = h.shape
        p = self.attention(h).float().softmax(-1).unsqueeze(2)
        groups = h.float().reshape(n, 4, width // 4, frames)
        attended = (groups * p).sum(-1).flatten(1)
        return self.head(torch.cat((attended, h.float().mean(-1)), dim=1))


class Classifier:
    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.linspace(
            math.log1p(35 / 700), math.log1p(7950 / 700), 66, device=d,
        ).expm1()
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min_(0)
        self.bins = torch.arange(64, device=d)[None, :, None]
        self.frames = torch.arange(100, device=d)[None, None, :]
        self.frequency = self.bins.float() / 31.5 - 1
        self.time_axis = (self.frames.float() + 0.5) / 50 - 1
        self.frequency_axis = (self.bins.float() + 0.5) / 32 - 1

    def _mel(self, pcm):
        x = pcm.float() * (1 / 32768)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), 1)
        spec = torch.stft(
            x, 512, 160, 400, self.window, center=True,
            pad_mode="constant", return_complex=True,
        )[:, :, :100]
        power = spec.real.square() + spec.imag.square()
        return (self.filters @ power).clamp_min_(1e-9).log_()

    def _random(self, n):
        return torch.rand(n, 1, 1, device=self.device)

    def _warp(self, z, time_scale, freq_scale, shift, freq_shift):
        t = self.time_axis * time_scale + shift
        f = self.frequency_axis * freq_scale + freq_shift
        t, f = torch.broadcast_tensors(t, f)
        grid = torch.stack((t, f), dim=-1).expand(len(z), -1, -1, -1)
        return F.grid_sample(
            z[:, None], grid, mode="bilinear", padding_mode="border",
            align_corners=False,
        )[:, 0]

    @staticmethod
    def _normalize(z, temporal_view):
        if temporal_view:
            z = z - 0.55 * z.mean(-1, keepdim=True)
        variance, mean = torch.var_mean(z, (1, 2), correction=0, keepdim=True)
        return (z - mean) * (variance + 0.04).rsqrt()

    def _augment(self, z, temporal_view):
        n = len(z)
        z = self._warp(
            z, 0.80 + 0.42 * self._random(n),
            0.90 + 0.20 * self._random(n),
            0.34 * (self._random(n) - 0.5),
            0.09 * (self._random(n) - 0.5),
        )
        peak = z.amax((1, 2), keepdim=True)
        floor = peak - 8 - 19 * self._random(n)
        tilt = (self._random(n) - 0.5) * 4
        z = torch.logaddexp(z, floor + tilt * self.frequency)
        z = z + (self._random(n) - 0.5) * 3 * self.frequency
        z = self._normalize(z, temporal_view)
        for _ in range(2):
            tw = self._random(n) * 13
            fw = self._random(n) * 7
            t = self.frames - self._random(n) * (101 - tw)
            f = self.bins - self._random(n) * (65 - fw)
            z.masked_fill_(((t >= 0) & (t < tw)) | ((f >= 0) & (f < fw)), 0)
        return z[:, None]

    def _train_member(self, cache, y, weights, temporal_view, deadline, rng):
        model = _CommandNet(temporal_view).to(self.device)
        model.encoder.to(memory_format=torch.channels_last)
        averaged = _CommandNet(temporal_view).to(self.device)
        averaged.encoder.to(memory_format=torch.channels_last)
        averaged.load_state_dict(model.state_dict())
        averaged.requires_grad_(False)
        params = list(model.parameters())
        avg_params = list(averaged.parameters())
        buffers = [b for b in model.buffers() if b.is_floating_point()]
        avg_buffers = [b for b in averaged.buffers() if b.is_floating_point()]
        optimizer = torch.optim.AdamW(
            params, lr=0.002, weight_decay=0.015, fused=self.cuda,
        )
        batch = 192
        batches = math.ceil(len(y) / batch)
        start = time.monotonic()
        duration = max(1.0, deadline - start)
        step = 0
        progress = 0.0
        while progress < 1:
            order = torch.randperm(len(y), device=self.device)
            for indices in order.split(batch):
                if step % 12 == 0:
                    if self.cuda:
                        torch.cuda.synchronize()
                    progress = max(
                        (time.monotonic() - start) / duration,
                        step / (120 * batches),
                    )
                    if progress >= 1 and step:
                        break
                warmup = min(1.0, (step + 1) / 280)
                cosine = (1 + math.cos(math.pi * min(progress, 1.0))) * 0.5
                optimizer.param_groups[0]["lr"] = (
                    0.0021 * (0.025 + 0.975 * cosine) * (0.08 + 0.92 * warmup)
                )
                z = self._augment(cache[indices].float(), temporal_view)
                labels = y[indices]
                mix = 1.0
                if rng.random() < 0.45:
                    lam = float(rng.beta(0.28, 0.28))
                    mix = max(lam, 1 - lam)
                    z = z.mul(mix).add_(z.roll(1, 0), alpha=1 - mix)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                    enabled=self.cuda):
                    logits = model(z)
                logp = logits.float().log_softmax(1)
                smooth = -0.025 * logp.mean(1)
                own = smooth - 0.975 * logp.gather(1, labels[:, None]).flatten()
                loss = mix * weights[labels] * own
                if mix < 1:
                    others = labels.roll(1)
                    other = smooth - 0.975 * logp.gather(1, others[:, None]).flatten()
                    loss = loss + (1 - mix) * weights[others] * other
                loss.mean().backward()
                optimizer.step()
                step += 1
                if step == 1 or step % 8 == 0:
                    with torch.no_grad():
                        alpha = min(1.0, max(0.032, 8 / step))
                        torch._foreach_lerp_(avg_params, params, alpha)
                        torch._foreach_lerp_(avg_buffers, buffers, alpha)
        return averaged.eval()

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            torch.cuda.set_per_process_memory_fraction(0.88)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
        self._setup()
        y = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
        cache = torch.empty(len(y), 64, 100, dtype=torch.float16, device=self.device)
        for start in range(0, len(y), 256):
            pcm = torch.as_tensor(
                np.ascontiguousarray(X_train[start:start + 256]), device=self.device,
            )
            cache[start:start + len(pcm)].copy_(self._mel(pcm))
        counts = torch.bincount(y, minlength=35).float().clamp_min_(1)
        weights = counts.pow(-0.30)
        weights /= weights[y].mean()
        if self.cuda:
            torch.cuda.synchronize()
        now = time.monotonic()
        deadline = started + 4155
        first_end = now + 0.53 * (deadline - now)
        self.models = []
        for temporal_view, end in ((False, first_end), (True, deadline)):
            self.models.append(
                self._train_member(cache, y, weights, temporal_view, end, rng)
            )
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        batch = 8
        for start in range(0, len(X), batch):
            pcm = torch.as_tensor(
                np.ascontiguousarray(X[start:start + batch]), device=self.device,
            )
            size = len(pcm)
            if size < batch:
                pcm = F.pad(pcm, (0, 0, 0, batch - size))
            mel = self._mel(pcm).half().float()
            views = torch.cat((
                mel,
                self._warp(mel, 0.94, 0.985, -0.015, 0.0),
                self._warp(mel, 1.06, 1.015, 0.015, 0.0),
            ))
            scores = None
            for model in self.models:
                z = self._normalize(views, model.temporal_view)[:, None]
                logits = model(z).reshape(3, batch, 35)
                combined = 0.5 * logits[0] + 0.25 * (logits[1] + logits[2])
                scores = combined if scores is None else scores + combined
            result[start:start + size] = scores[:size].argmax(1).cpu().numpy()
        return result
