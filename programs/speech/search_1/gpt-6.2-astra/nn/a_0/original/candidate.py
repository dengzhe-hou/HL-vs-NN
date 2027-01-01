import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.first = nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
        self.first_bn = nn.BatchNorm2d(outputs)
        self.second = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.second_bn = nn.BatchNorm2d(outputs)
        self.skip = nn.Identity()
        if inputs != outputs or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.AvgPool2d(stride, stride, ceil_mode=True),
                nn.Conv2d(inputs, outputs, 1, bias=False),
                nn.BatchNorm2d(outputs),
            )

    def forward(self, x):
        h = F.relu(self.first_bn(self.first(x)), inplace=True)
        return F.relu(self.second_bn(self.second(h)) + self.skip(x), inplace=True)


class _Context(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(width, width, (1, 5), padding=(0, 2 * dilation),
                      dilation=(1, dilation), groups=8, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(inplace=True),
        )
        self.mix = nn.Sequential(
            nn.Conv2d(width, width, 1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x):
        return F.silu(x + self.mix(self.local(x)))


class _CommandNet(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 5, (2, 2), 2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Residual(32, 32, (1, 1)),
            _Residual(32, 48, (2, 1)),
            _Residual(48, 64, (2, 2)),
            _Residual(64, 80, (2, 1)),
        )
        self.context = nn.Sequential(
            nn.Conv2d(80, 192, (4, 1), bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
            *[_Context(192, d) for d in ((1, 2, 3) if variant == 0 else (1, 2, 4))],
        )
        self.attention = nn.Conv2d(192, 4, 1)
        self.head = nn.Sequential(nn.LayerNorm(384), nn.Dropout(0.16),
                                  nn.Linear(384, classes))

    def forward(self, x):
        h = self.context(self.encoder(x.contiguous(memory_format=torch.channels_last)))
        weights = self.attention(h).flatten(2).float().softmax(-1)
        sequences = h.float().reshape(h.shape[0], 4, 48, h.shape[-1])
        focused = (sequences * weights.unsqueeze(2)).sum(-1).flatten(1)
        return self.head(torch.cat((focused, h.float().mean((2, 3))), dim=1))


class Classifier:
    def _frontend(self, window_length, fft_size):
        self.window_length = window_length
        self.fft_size = fft_size
        self.window = torch.hann_window(window_length, device=self.device)
        edges = 700 * torch.linspace(
            math.log1p(30 / 700), math.log1p(7900 / 700), 66, device=self.device
        ).expm1()
        frequencies = torch.arange(fft_size // 2 + 1, device=self.device) * (16000 / fft_size)
        slopes = (frequencies[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min_(0)

    def _mel(self, pcm):
        x = pcm.float() * (1 / 32768)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), 1)
        s = torch.stft(x, self.fft_size, 160, self.window_length, self.window,
                       center=True, pad_mode="constant", return_complex=True)[:, :, :100]
        return (self.filters @ (s.real.square() + s.imag.square())).clamp_min_(1e-9).log_()

    @staticmethod
    def _normalize(z):
        z = torch.maximum(z, z.amax((1, 2), keepdim=True) - 19)
        var, mean = torch.var_mean(z, dim=(1, 2), correction=0, keepdim=True)
        return (z - mean) * (var + 0.04).rsqrt()

    def _augment(self, z):
        n = len(z)
        u = torch.rand(18, n, 1, 1, device=self.device)
        time_grid = self.time_axis * (0.80 + 0.42 * u[0]) + (u[1] - 0.5) * 0.42
        freq_grid = self.freq_axis * (0.90 + 0.20 * u[2]) + (u[3] - 0.5) * 0.11
        grid = torch.stack((time_grid.expand(-1, 64, -1),
                            freq_grid.expand(-1, -1, 100)), -1)
        z = F.grid_sample(z[:, None], grid, padding_mode="border",
                          align_corners=False)[:, 0]
        peak = z.amax((1, 2), keepdim=True)
        floor = peak - 7.5 - 21 * u[4] + (u[5] - 0.5) * 5 * self.freq_axis
        z = torch.logaddexp(z, floor)
        z = z + (u[6] - 0.5) * 4 * self.freq_axis
        z = z + (u[7] - 0.5) * 2 * torch.cos(math.pi * (self.freq_axis + u[8]))
        z = self._normalize(z)
        mask = torch.zeros_like(z, dtype=torch.bool)
        for i in (9, 13):
            tw = u[i] * 0.24
            fw = u[i + 1] * 0.21
            t0 = u[i + 2] * (2 - tw) - 1
            f0 = u[i + 3] * (2 - fw) - 1
            mask |= (self.time_axis >= t0) & (self.time_axis < t0 + tw)
            mask |= (self.freq_axis >= f0) & (self.freq_axis < f0 + fw)
        return z.masked_fill_(mask, 0)[:, None]

    def _train_member(self, cache, y, weights, rng, variant, deadline):
        classes = len(weights)
        model = _CommandNet(classes, variant).to(
            device=self.device, memory_format=torch.channels_last
        )
        average = _CommandNet(classes, variant).to(
            device=self.device, memory_format=torch.channels_last
        )
        average.load_state_dict(model.state_dict())
        average.requires_grad_(False)
        params = list(model.parameters())
        avg_params = list(average.parameters())
        running = [b for b in model.buffers() if b.is_floating_point()]
        avg_running = [b for b in average.buffers() if b.is_floating_point()]
        optimizer = torch.optim.AdamW(params, lr=0.002, weight_decay=0.018, fused=True)
        batch = 192
        max_steps = 130 * math.ceil(len(y) / batch)
        start = time.monotonic()
        span = max(1, deadline - start)
        step = 0
        progress = 0.0
        while step < max_steps:
            order = torch.randperm(len(y), device=self.device)
            for idx in order.split(batch):
                if step % 12 == 0:
                    torch.cuda.synchronize()
                    progress = max((time.monotonic() - start) / span, step / max_steps)
                    if progress >= 1 and step:
                        return average.eval()
                warm = min(1.0, (step + 1) / 240)
                rate = 0.0021 * (0.025 + 0.975 * (1 + math.cos(math.pi * progress)) / 2)
                optimizer.param_groups[0]["lr"] = rate * (0.08 + 0.92 * warm)
                x = self._augment(cache[idx].float())
                target = y[idx]
                mix = 1.0
                if rng.random() < 0.40:
                    value = float(rng.beta(0.28, 0.28))
                    mix = max(value, 1 - value)
                    x = x.mul(mix).add_(x.roll(1, 0), alpha=1 - mix)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                lp = logits.float().log_softmax(1)
                smooth = -0.025 * lp.mean(1)
                loss = weights[target] * (smooth - 0.975 * lp.gather(1, target[:, None])[:, 0])
                if mix < 1:
                    other = target.roll(1)
                    secondary = smooth - 0.975 * lp.gather(1, other[:, None])[:, 0]
                    loss = mix * loss + (1 - mix) * weights[other] * secondary
                loss.mean().backward()
                optimizer.step()
                step += 1
                if step == 1 or step % 8 == 0:
                    with torch.no_grad():
                        alpha = max(0.035, min(1.0, 16 / step))
                        torch._foreach_lerp_(avg_params, params, alpha)
                        torch._foreach_lerp_(avg_running, running, alpha)
        return average.eval()

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda")
        torch.cuda.set_per_process_memory_fraction(0.88)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.time_axis = ((torch.arange(100, device=self.device) + 0.5) / 50 - 1)[None, None]
        self.freq_axis = ((torch.arange(64, device=self.device) + 0.5) / 32 - 1)[None, :, None]
        y = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        weights = torch.bincount(y, minlength=35).float().clamp_min_(1).pow_(-0.35)
        weights /= weights[y].mean()
        self.members = []
        cache = torch.empty(len(y), 64, 100, dtype=torch.float16, device=self.device)
        for variant, (window, fft, budget) in enumerate(((400, 512, 2120), (512, 512, 4160))):
            self._frontend(window, fft)
            for offset in range(0, len(y), 256):
                pcm = torch.as_tensor(X_train[offset:offset + 256], device=self.device)
                cache[offset:offset + len(pcm)].copy_(self._mel(pcm))
            model = self._train_member(cache, y, weights, rng, variant, started + budget)
            self.members.append((self.window, self.filters, model))
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 128):
            pcm = torch.as_tensor(np.ascontiguousarray(X[start:start + 128]), device=self.device)
            calls = []
            for row in pcm.split(1):
                scores = None
                for window, filters, model in self.members:
                    self.window = window
                    self.window_length = window.numel()
                    self.filters = filters
                    z = self._normalize(self._mel(row).half().float())
                    shifted = F.pad(z, (2, 0), mode="replicate")[:, :, :100]
                    views = torch.stack((z, shifted), 0)
                    logits = model(views)
                    vote = logits[0] * 0.65 + logits[1] * 0.35
                    scores = vote if scores is None else scores + vote
                calls.append(scores.argmax())
            result[start:start + len(pcm)] = torch.stack(calls).cpu().numpy()
        return result
