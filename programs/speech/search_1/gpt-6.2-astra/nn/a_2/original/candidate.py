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
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        if cin == cout and stride == (1, 1):
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(stride, stride, ceil_mode=True),
                nn.Conv2d(cin, cout, 1, bias=False),
                nn.BatchNorm2d(cout),
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(h)) + self.shortcut(x), inplace=True)


class _Context(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.local = nn.Conv2d(
            width, width, (1, 5), dilation=(1, dilation),
            padding=(0, 2 * dilation), groups=8, bias=False,
        )
        self.bn = nn.BatchNorm2d(width)
        self.mix = nn.Conv2d(width, width, 1, bias=False)
        self.out = nn.BatchNorm2d(width)

    def forward(self, x):
        h = F.silu(self.bn(self.local(x)))
        return F.silu(x + self.out(self.mix(h)))


class _Recognizer(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.acoustic = nn.Sequential(
            nn.Conv2d(2, 32, 5, (2, 2), 2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Residual(32, 32, (1, 1)),
            _Residual(32, 48, (2, 1)),
            _Residual(48, 64, (2, 2)),
            _Residual(64, 96, (2, 1)),
        )
        self.context = nn.Sequential(
            nn.Conv2d(96, 192, (4, 1), bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(),
            _Context(192, 1),
            _Context(192, 2),
            _Context(192, 3),
        )
        self.attention = nn.Conv2d(192, 2, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(576), nn.Dropout(0.18), nn.Linear(576, classes),
        )

    def forward(self, x):
        h = self.context(self.acoustic(x.contiguous(memory_format=torch.channels_last)))
        weights = self.attention(h).squeeze(2).float().softmax(-1)
        h = h.squeeze(2).float()
        attended = torch.bmm(weights, h.transpose(1, 2)).flatten(1)
        return self.head(torch.cat((attended, h.mean(-1)), dim=1))


class Classifier:
    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.linspace(
            math.log1p(35 / 700), math.log1p(7900 / 700), 66, device=d,
        ).expm1()
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min_(0)
        self.frequency = torch.linspace(-1, 1, 64, device=d)[None, :, None]
        self.bins = torch.arange(64, device=d)[None, :, None]
        self.frames = torch.arange(100, device=d)[None, None, :]
        theta = torch.tensor(
            [[[1.0, 0, 0], [0, 1.0, 0]],
             [[0.94, 0, -0.018], [0, 1.015, 0]],
             [[1.06, 0, 0.018], [0, 0.985, 0]]],
            device=d,
        )
        self.eval_grid = F.affine_grid(theta, (3, 1, 64, 100), align_corners=False)

    def _mel(self, pcm):
        x = pcm.float() * (1 / 32768)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), dim=1)
        spec = torch.stft(
            x, 512, 160, 400, self.window, center=True,
            pad_mode="constant", return_complex=True,
        )[:, :, :100]
        return (self.filters @ (spec.real.square() + spec.imag.square())).clamp_min_(1e-9).log_()

    @staticmethod
    def _channels(z):
        peak = z.amax((1, 2), keepdim=True)
        z = torch.maximum(z, peak - 18.0)
        var, mean = torch.var_mean(z, dim=(1, 2), correction=0, keepdim=True)
        global_view = (z - mean) * (var + 0.06).rsqrt()
        var, mean = torch.var_mean(z, dim=2, correction=0, keepdim=True)
        band_view = (z - mean) * (var + 1.0).rsqrt()
        return torch.stack((global_view, band_view), dim=1)

    def _augment(self, z):
        n = len(z)
        d = self.device
        u = torch.rand(n, 8, device=d)
        theta = torch.zeros(n, 2, 3, device=d)
        theta[:, 0, 0] = 0.80 + 0.43 * u[:, 0]
        theta[:, 1, 1] = 0.90 + 0.20 * u[:, 1]
        theta[:, 0, 2] = 0.36 * (u[:, 2] - 0.5)
        theta[:, 1, 2] = 0.09 * (u[:, 3] - 0.5)
        grid = F.affine_grid(theta, (n, 1, 64, 100), align_corners=False)
        z = F.grid_sample(z[:, None], grid, padding_mode="border", align_corners=False)[:, 0]
        floor = z.amax((1, 2), keepdim=True) - 7 - 23 * u[:, 4, None, None]
        tilt = self.frequency * (u[:, 5, None, None] - 0.5)
        z = torch.logaddexp(z, floor + 5 * tilt)
        z = z + 3 * self.frequency * (u[:, 6, None, None] - 0.5)
        views = self._channels(z)
        mask = torch.zeros_like(z, dtype=torch.bool)
        for _ in range(2):
            r = torch.rand(4, n, 1, 1, device=d)
            tw = 13 * r[0]
            fw = 7 * r[1]
            t0 = r[2] * (101 - tw)
            f0 = r[3] * (65 - fw)
            mask |= (self.frames >= t0) & (self.frames < t0 + tw)
            mask |= (self.bins >= f0) & (self.bins < f0 + fw)
        return views.masked_fill_(mask[:, None], 0)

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
            torch.backends.cudnn.allow_tf32 = True
        self._setup()
        n = len(y_train)
        y = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        cache = torch.empty(n, 64, 100, device=self.device, dtype=torch.float16)
        for start in range(0, n, 256):
            pcm = torch.as_tensor(X_train[start:start + 256], device=self.device)
            cache[start:start + len(pcm)].copy_(self._mel(pcm))
        classes = int(y.max().item()) + 1
        model = _Recognizer(classes).to(self.device, memory_format=torch.channels_last)
        averaged = _Recognizer(classes).to(self.device, memory_format=torch.channels_last)
        averaged.load_state_dict(model.state_dict())
        averaged.requires_grad_(False)
        params = list(model.parameters())
        avg_params = list(averaged.parameters())
        avg_buffers = [b for b in averaged.buffers() if b.is_floating_point()]
        buffers = [b for b in model.buffers() if b.is_floating_point()]
        optimizer = torch.optim.AdamW(params, lr=0.002, weight_decay=0.015, fused=cuda)
        weights = torch.bincount(y, minlength=classes).float().clamp_min_(1).pow_(-0.25)
        weights /= weights[y].mean()
        if cuda:
            torch.cuda.synchronize()
        train_start = time.monotonic()
        span = max(1.0, started + 4160 - train_start)
        batch = 192
        max_steps = 180 * math.ceil(n / batch)
        step = 0
        elapsed = 0.0
        finished = False
        while not finished:
            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch):
                if step % 12 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                progress = max(elapsed / span, step / max_steps)
                if progress >= 1 and step:
                    finished = True
                    break
                cosine = 0.5 + 0.5 * math.cos(math.pi * min(1.0, progress))
                warmup = min(1.0, (step + 1) / 320)
                optimizer.param_groups[0]["lr"] = 0.0019 * (0.025 + 0.975 * cosine) * (0.08 + 0.92 * warmup)
                z = self._augment(cache[idx].float())
                labels = y[idx]
                mix = 1.0
                if rng.random() < 0.38:
                    mix = float(rng.beta(0.28, 0.28))
                    mix = max(mix, 1 - mix)
                    z = z.mul(mix).add_(z.roll(1, 0), alpha=1 - mix)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
                    logits = model(z)
                logp = logits.float().log_softmax(1)
                smooth = -0.025 * logp.mean(1)
                own = smooth - 0.975 * logp.gather(1, labels[:, None]).squeeze(1)
                loss = mix * weights[labels] * own
                if mix < 1:
                    other = labels.roll(1)
                    alt = smooth - 0.975 * logp.gather(1, other[:, None]).squeeze(1)
                    loss = loss + (1 - mix) * weights[other] * alt
                loss.mean().backward()
                optimizer.step()
                step += 1
                if step == 1 or step % 8 == 0:
                    with torch.no_grad():
                        alpha = min(1.0, max(0.022, 8 / step))
                        torch._foreach_lerp_(avg_params, params, alpha)
                        torch._foreach_lerp_(avg_buffers, buffers, alpha)
        self.model = averaged.eval()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 128):
            pcm = torch.as_tensor(np.ascontiguousarray(X[start:start + 128]), device=self.device)
            predictions = []
            for example in pcm.split(1):
                z = self._mel(example).half().float()
                warped = F.grid_sample(
                    z[:, None].expand(3, -1, -1, -1), self.eval_grid,
                    padding_mode="border", align_corners=False,
                )[:, 0]
                logits = self.model(self._channels(warped))
                predictions.append((2 * logits[0] + logits[1] + logits[2]).argmax())
            result[start:start + len(pcm)] = torch.stack(predictions).cpu().numpy()
        return result
