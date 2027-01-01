import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _conv(cin, cout, kernel, stride=(1, 1)):
    padding = tuple(k // 2 for k in kernel)
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, padding, bias=False),
        nn.BatchNorm2d(cout),
    )


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1)):
        super().__init__()
        self.first = _conv(cin, cout, (3, 3), stride)
        self.second = _conv(cout, cout, (3, 3))
        self.skip = (
            nn.Identity() if cin == cout and stride == (1, 1)
            else _conv(cin, cout, (1, 1), stride)
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(cout, max(8, cout // 8), 1),
            nn.SiLU(),
            nn.Conv2d(max(8, cout // 8), cout, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        h = self.second(F.relu(self.first(x), inplace=True))
        return F.relu(self.skip(x) + h * self.gate(h), inplace=True)


class _KeywordNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            _conv(1, 32, (5, 5), (2, 2)),
            nn.ReLU(inplace=True),
            _Residual(32, 32),
            _Residual(32, 48, (2, 2)),
            _Residual(48, 48),
            _Residual(48, 80, (2, 2)),
            _Residual(80, 80),
            _Residual(80, 128, (2, 1)),
            _Residual(128, 128),
        )
        self.head = nn.Sequential(
            nn.Linear(512, 192, bias=False),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(192, 35),
        )

    def forward(self, x):
        h = self.encoder(x)
        avg = F.adaptive_avg_pool2d(h, (2, 1)).flatten(1)
        peak = F.adaptive_max_pool2d(h, (2, 1)).flatten(1)
        return self.head(torch.cat((avg, peak), dim=1))


class Classifier:
    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.expm1(torch.linspace(
            math.log1p(30 / 700), math.log1p(7800 / 700), 66, device=d
        ))
        hz = torch.arange(257, device=d) * (16000 / 512)
        slope = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slope[:-1], 1 - slope[1:]).clamp_min_(0)
        self.samples = torch.arange(16000, device=d, dtype=torch.float32)[None]

    def _mask(self, n, length, max_width):
        widths = torch.randint(max_width + 1, (n, 2, 1), device=self.device)
        starts = (torch.rand(n, 2, 1, device=self.device) *
                  (length + 1 - widths)).floor()
        pos = torch.arange(length, device=self.device) - starts
        return ((pos >= 0) & (pos < widths)).any(1)

    def _features(self, pcm, train):
        x = pcm.float().mul_(1.0 / 32768)
        n = x.shape[0]
        d = self.device
        if train:
            speed = torch.empty(n, 1, device=d).uniform_(0.85, 1.18)
            offset = torch.empty(n, 1, device=d).uniform_(-1400, 1400)
            pos = (self.samples - 7999.5) * speed + 7999.5 + offset
            base = pos.floor()
            idx = base.long().clamp_(0, 15998)
            x = torch.lerp(x.gather(1, idx), x.gather(1, idx + 1), pos - base)
            x = x * ((pos >= 0) & (pos < 15999))
            rms = x.square().mean(1, keepdim=True).clamp_min_(1e-9).sqrt_()
            level = torch.empty(n, 1, device=d).uniform_(-5.9, -1.65).exp_()
            x = x + torch.randn_like(x) * (rms * level)

        x = torch.cat((x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]), dim=1)
        spec = torch.stft(x, n_fft=512, hop_length=160, win_length=400,
                          window=self.window, return_complex=True)
        mel = self.filters @ spec.abs().square()
        mel = mel.clamp_min_(1e-8).log_()
        mean = mel.mean((1, 2), keepdim=True)
        mel = (mel - mean) * torch.rsqrt(mel.var((1, 2), keepdim=True,
                                                 unbiased=False) + 1e-4)
        if train:
            mel.masked_fill_(self._mask(n, mel.size(2), 12)[:, None], 0)
            mel.masked_fill_(self._mask(n, mel.size(1), 7)[:, :, None], 0)
        return mel.unsqueeze(1).contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
        self._setup()
        x = torch.as_tensor(X_train, device=self.device)
        y = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        self.model = _KeywordNet().to(device=self.device,
                                      memory_format=torch.channels_last)
        params = list(self.model.parameters())
        ema = [p.detach().clone() for p in params]
        optimizer = torch.optim.AdamW(params, lr=0.0018, weight_decay=0.012,
                                      fused=cuda)
        batch = 256
        steps_per_epoch = (len(x) + batch - 1) // batch
        max_steps = steps_per_epoch * 110
        weights = torch.bincount(y, minlength=35).clamp_min(1).float().pow(-0.35)
        weights = weights / weights[y].mean()
        deadline = start + 4160
        step = 0
        finished = False
        check_time = time.monotonic()
        clock_step = 0
        sec_per_step = None
        while not finished:
            perm = torch.randperm(len(x), device=self.device)
            for idx in perm.split(batch):
                if step % 12 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if step > clock_step:
                        observed = (now - check_time) / (step - clock_step)
                        sec_per_step = (observed if sec_per_step is None else
                                        0.8 * sec_per_step + 0.2 * observed)
                    check_time, clock_step = now, step
                    if now + 13 * (sec_per_step or 0.1) >= deadline:
                        finished = True
                        break
                progress = max(step / max_steps,
                               (time.monotonic() - start) / (deadline - start))
                warm = min(1.0, (step + 1) / min(400, steps_per_epoch))
                cosine = 0.5 + 0.5 * math.cos(math.pi * min(progress, 1.0))
                optimizer.param_groups[0]["lr"] = 0.0018 * warm * (0.015 + 0.985 * cosine)
                z = self._features(x[idx], True)
                target = y[idx]
                mix = 1.0
                if rng.random() < 0.38:
                    mix = float(rng.beta(0.23, 0.23))
                    mix = max(mix, 1.0 - mix)
                    z = torch.lerp(z.roll(1, 0), z, mix)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
                    logits = self.model(z).float()
                    loss = F.cross_entropy(logits, target, weight=weights,
                                           label_smoothing=0.035)
                    if mix < 1.0:
                        loss = mix * loss + (1.0 - mix) * F.cross_entropy(
                            logits, target.roll(1), weight=weights, label_smoothing=0.035
                        )
                loss.backward()
                optimizer.step()
                step += 1
                if step % 4 == 0 or step == 1:
                    with torch.no_grad():
                        torch._foreach_lerp_(ema, params, max(0.012, 4 / (step + 3)))
                if step >= max_steps:
                    finished = True
                    break
        with torch.no_grad():
            torch._foreach_copy_(params, ema)
        self.model.eval()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        width = 8
        for i in range(0, len(X), width):
            part = np.ascontiguousarray(X[i:i + width])
            pcm = torch.as_tensor(part, device=self.device)
            count = len(pcm)
            if count < width:
                pcm = torch.cat((pcm, pcm[:1].expand(width - count, -1)), dim=0)
            z = self._features(pcm, False)
            result[i:i + count] = self.model(z).argmax(1)[:count].cpu().numpy()
        return result
