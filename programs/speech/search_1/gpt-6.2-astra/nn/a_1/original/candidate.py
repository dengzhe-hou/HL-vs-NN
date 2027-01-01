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
        self.bn1 = nn.BatchNorm2d(outputs)
        self.second = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        if inputs == outputs and stride == (1, 1):
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(stride, stride, ceil_mode=True),
                nn.Conv2d(inputs, outputs, 1, bias=False),
                nn.BatchNorm2d(outputs),
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.first(x)), inplace=True)
        return F.relu(self.bn2(self.second(h)) + self.shortcut(x), inplace=True)


class _Temporal(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.local = nn.Conv1d(
            width, width, 5, dilation=dilation, padding=2 * dilation,
            groups=8, bias=False,
        )
        self.bn1 = nn.BatchNorm1d(width)
        self.project = nn.Conv1d(width, width, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(width)
        self.gate = nn.Sequential(
            nn.Linear(width, width // 8), nn.SiLU(),
            nn.Linear(width // 8, width), nn.Sigmoid(),
        )

    def forward(self, x):
        h = F.silu(self.bn1(self.local(x)))
        h = self.bn2(self.project(h))
        return F.silu(x + h * self.gate(h.mean(-1)).unsqueeze(-1))


class _CommandNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 5, (2, 2), 2, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            _Residual(32, 32, (1, 1)),
            _Residual(32, 48, (2, 1)),
            _Residual(48, 64, (2, 2)),
            _Residual(64, 96, (2, 1)),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(384, 192, 1, bias=False),
            nn.BatchNorm1d(192), nn.SiLU(),
            _Temporal(192, 1), _Temporal(192, 2), _Temporal(192, 3),
        )
        self.attention = nn.Conv1d(192, 3, 1)
        self.register_buffer("position", torch.linspace(-1, 1, 25))
        self.register_buffer("centers", torch.tensor([-0.55, 0.0, 0.55]))
        self.head = nn.Sequential(
            nn.LayerNorm(768), nn.Dropout(0.17), nn.Linear(768, classes),
        )

    def forward(self, x):
        h = self.encoder(x.contiguous(memory_format=torch.channels_last))
        h = self.temporal(h.flatten(1, 2))
        bias = -1.8 * (self.position[None, :] - self.centers[:, None]).square()
        attention = (self.attention(h).float() + bias).softmax(-1)
        pooled = torch.bmm(attention.to(h.dtype), h.transpose(1, 2))
        return self.head(torch.cat((pooled.flatten(1), h.mean(-1)), dim=1))


class Classifier:
    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.linspace(
            math.log1p(35 / 700), math.log1p(7950 / 700), 66, device=d,
        ).expm1()
        hz = torch.arange(257, device=d) * 31.25
        slope = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slope[:-1], 1 - slope[1:]).clamp_min_(0)
        self.bins = torch.arange(64, device=d)[None, :, None]
        self.frames = torch.arange(100, device=d)[None, None, :]
        self.freq = self.bins.float() / 31.5 - 1

    def _mel(self, pcm):
        x = pcm.float() * (1 / 32768)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), 1)
        s = torch.stft(
            x, 512, 160, 400, self.window, center=True,
            pad_mode="constant", return_complex=True,
        )[:, :, :100]
        energy = self.filters @ (s.real.square() + s.imag.square())
        return energy.clamp_min_(1e-9).log_()

    @staticmethod
    def _normalize(z):
        peak = z.amax((1, 2), keepdim=True)
        z = torch.maximum(z, peak - 17)
        var, mean = torch.var_mean(z, (1, 2), correction=0, keepdim=True)
        return (z - mean) * (var + 0.04).rsqrt()

    @staticmethod
    def _warp(z, theta):
        grid = F.affine_grid(theta, (len(z), 1, 64, 100), align_corners=False)
        return F.grid_sample(
            z[:, None], grid, padding_mode="border", align_corners=False,
        )[:, 0]

    def _augment(self, z):
        n = len(z)
        d = self.device
        u = torch.rand(n, 8, device=d)
        theta = torch.zeros(n, 2, 3, device=d)
        theta[:, 0, 0] = 0.79 + 0.44 * u[:, 0]
        theta[:, 0, 2] = 0.34 * (u[:, 1] - 0.5)
        theta[:, 1, 1] = 0.90 + 0.20 * u[:, 2]
        theta[:, 1, 2] = 0.105 * (u[:, 3] - 0.5)
        z = self._warp(z, theta)
        peak = z.amax((1, 2), keepdim=True)
        floor = peak - (8 + 22 * u[:, 4, None, None])
        color = (u[:, 5, None, None] - 0.5) * 4 * self.freq
        z = torch.logaddexp(z, floor + color)
        z = z + (u[:, 6, None, None] - 0.5) * 3 * self.freq
        z = z + (u[:, 7, None, None] - 0.5) * 2 * self.freq.square()
        z = self._normalize(z)
        masks = torch.rand(2, 4, n, 1, 1, device=d)
        for widths in masks:
            tw, fw = widths[0] * 12, widths[1] * 7
            t = self.frames - widths[2] * (101 - tw)
            f = self.bins - widths[3] * (65 - fw)
            z.masked_fill_(((t >= 0) & (t < tw)) | ((f >= 0) & (f < fw)), 0)
        return z[:, None]

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.set_per_process_memory_fraction(0.88)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.allow_tf32 = True
        self._setup()
        n = len(X_train)
        y = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        classes = int(y.max().item()) + 1
        cache = torch.empty((n, 64, 100), device=self.device, dtype=torch.float16)
        for start in range(0, n, 256):
            pcm = torch.as_tensor(
                np.ascontiguousarray(X_train[start:start + 256]), device=self.device,
            )
            cache[start:start + len(pcm)].copy_(self._mel(pcm))

        model = _CommandNet(classes).to(self.device)
        model.encoder.to(memory_format=torch.channels_last)
        averaged = _CommandNet(classes).to(self.device)
        averaged.encoder.to(memory_format=torch.channels_last)
        averaged.load_state_dict(model.state_dict())
        averaged.requires_grad_(False)
        params = list(model.parameters())
        avg_params = list(averaged.parameters())
        running = [b for name, b in model.named_buffers() if "running_" in name]
        avg_running = [b for name, b in averaged.named_buffers() if "running_" in name]

        optimizer = torch.optim.AdamW(
            params, lr=0.002, weight_decay=0.012, fused=cuda,
        )
        weights = torch.bincount(y, minlength=classes).float().clamp_min_(1).pow_(-0.32)
        weights /= weights[y].mean()
        batch = 192
        batches = math.ceil(n / batch)
        if cuda:
            torch.cuda.synchronize()
        training_start = time.monotonic()
        available = max(1.0, started + 4160 - training_start)
        step = 0
        clock_fraction = 0.0
        for epoch in range(180):
            order = torch.randperm(n, device=self.device)
            for ix in order.split(batch):
                if step % 12 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    clock_fraction = (time.monotonic() - training_start) / available
                    if clock_fraction >= 1 and step > 0:
                        break
                progress = min(1.0, max(clock_fraction, step / (180 * batches)))
                warmup = min(1.0, (step + 1) / 380)
                cosine = 0.5 + 0.5 * math.cos(math.pi * progress)
                optimizer.param_groups[0]["lr"] = (
                    0.0021 * (0.06 + 0.94 * warmup) * (0.018 + 0.982 * cosine)
                )
                z = self._augment(cache[ix].float())
                labels = y[ix]
                mix = 1.0
                if rng.random() < 0.42:
                    ratio = float(rng.beta(0.28, 0.28))
                    mix = max(ratio, 1 - ratio)
                    z = z.mul(mix).add_(z.roll(1, 0), alpha=1 - mix)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
                    logits = model(z)
                logp = logits.float().log_softmax(1)
                smooth = -0.025 * logp.mean(1)
                loss = weights[labels] * (smooth - 0.975 * logp.gather(1, labels[:, None]).flatten())
                if mix < 1:
                    other = labels.roll(1)
                    other_loss = smooth - 0.975 * logp.gather(1, other[:, None]).flatten()
                    loss = mix * loss + (1 - mix) * weights[other] * other_loss
                loss.mean().backward()
                optimizer.step()
                step += 1
                if step == 1 or step % 8 == 0:
                    alpha = min(1.0, max(0.018, 8 / step))
                    with torch.no_grad():
                        torch._foreach_lerp_(avg_params, params, alpha)
                        torch._foreach_lerp_(avg_running, running, alpha)
            if clock_fraction >= 1:
                break
        self.model = averaged.eval()
        self.view_transforms = torch.tensor(
            [[[0.94, 0, -0.025], [0, 0.98, -0.012]],
             [[1.06, 0, 0.025], [0, 1.02, 0.012]]],
            device=self.device, dtype=torch.float32,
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
            warped = self._warp(mel.repeat(2, 1, 1), self.view_transforms.repeat_interleave(batch, 0))
            features = self._normalize(torch.cat((mel, warped)))[:, None]
            original, slower, faster = self.model(features).split(batch)
            scores = 2 * original + slower + faster
            result[start:start + size] = scores[:size].argmax(1).cpu().numpy()
        return result
