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
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(cout, max(8, cout // 8), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(8, cout // 8), cout, 1),
            nn.Sigmoid(),
        )
        self.skip = nn.Identity()
        if cin != cout or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False),
                nn.BatchNorm2d(cout),
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        return F.relu(self.skip(x) + h * self.gate(h), inplace=True)


class _KeywordNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Residual(32, 32, (2, 1)),
            _Residual(32, 32, (1, 1)),
            _Residual(32, 64, (2, 2)),
            _Residual(64, 64, (1, 1)),
            _Residual(64, 96, (2, 2)),
            _Residual(96, 96, (1, 1)),
            _Residual(96, 128, (1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 1)),
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(256, 35),
        )

    def forward(self, x):
        return self.classifier(self.body(x))


class Classifier:
    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        mel = torch.linspace(math.log1p(35 / 700), math.log1p(7800 / 700),
                             66, device=d)
        edges = 700 * mel.expm1()
        bins = torch.arange(257, device=d) * 31.25
        ramps = (bins[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(ramps[:-1], 1 - ramps[1:]).clamp_min_(0)
        self.freq = torch.linspace(-1, 1, 64, device=d).view(1, 64, 1)
        self.frames = torch.linspace(-1, 1, 101, device=d).view(1, 1, 101)

    def _logmel(self, pcm):
        wave = pcm.float().mul_(1 / 32768)
        wave = torch.cat((wave[:, :1], wave[:, 1:] - 0.96 * wave[:, :-1]), 1)
        spectrum = torch.stft(wave, 512, 160, 400, self.window, center=True,
                              pad_mode="constant", return_complex=True)
        power = spectrum.abs().square_()
        return (self.filters @ power).clamp_min_(1e-9).log_().half()

    def _augment(self, z):
        n = z.shape[0]

        def uniform(low, high):
            return torch.empty(n, 1, 1, device=z.device).uniform_(low, high)

        t = self.frames * uniform(0.84, 1.19) + uniform(-0.17, 0.17)
        f = self.freq * uniform(0.96, 1.05) + uniform(-0.067, 0.067)
        grid = torch.stack(torch.broadcast_tensors(t, f), dim=-1)
        z = F.grid_sample(z[:, None], grid, mode="bilinear",
                          padding_mode="border", align_corners=True)[:, 0]
        z = z + uniform(-0.32, 0.32) + self.freq * uniform(-0.42, 0.42)
        floor = uniform(-2.9, -0.95) + self.freq * uniform(-0.6, 0.6)
        z = torch.logaddexp(z * self.scale, floor * self.scale) / self.scale

        mask = torch.abs(self.freq - uniform(-1, 1)) < uniform(0, 0.14)
        time_mask = torch.abs(self.frames - uniform(-1, 1)) < uniform(0, 0.12)
        time_mask |= torch.abs(self.frames - uniform(-1, 1)) < uniform(0, 0.08)
        return z.masked_fill(mask | time_mask, 0)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        if cuda:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
        self._setup()
        n = len(y_train)
        labels = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        cache = torch.empty((n, 64, 101), device=self.device, dtype=torch.float16)
        moments = torch.zeros(2, device=self.device, dtype=torch.float64)
        for i in range(0, n, 256):
            pcm = torch.as_tensor(X_train[i:i + 256], device=self.device)
            z = self._logmel(pcm)
            cache[i:i + len(z)].copy_(z)
            values = z.float()
            moments += torch.stack((values.mean(), values.square().mean())).double() * len(z)
        mean, mean_square = (moments / n).float().unbind()
        self.mean = mean
        self.scale = (mean_square - mean.square()).clamp_min(1.0).sqrt()

        model = _KeywordNet().to(self.device, memory_format=torch.channels_last)
        averaged = _KeywordNet().to(self.device, memory_format=torch.channels_last)
        averaged.load_state_dict(model.state_dict())
        averaged.requires_grad_(False)
        params = list(model.parameters())
        avg_params = list(averaged.parameters())
        optimizer = torch.optim.AdamW(params, lr=0.0015, weight_decay=0.018,
                                      fused=cuda)
        batch = 256
        steps_per_epoch = math.ceil(n / batch)
        max_steps = steps_per_epoch * 120
        train_start = time.monotonic()
        budget = max(1.0, 4160 - (train_start - start))
        step = 0
        elapsed = 0.0
        mix_rng = np.random.default_rng(int(seed))
        model.train()
        while step < max_steps and elapsed < budget:
            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch):
                progress = min(1.0, max(step / max_steps, elapsed / budget))
                warm = min(1.0, (step + 1) / (2 * steps_per_epoch),
                           1.0)
                lr = 0.0018 * (0.025 + 0.975 * (1 + math.cos(math.pi * progress)) / 2)
                optimizer.param_groups[0]["lr"] = lr * max(0.035, warm)
                z = (cache[idx].float() - self.mean) / self.scale
                z = self._augment(z)
                target = labels[idx]
                mixing = mix_rng.random() < 0.4 and len(idx) > 1
                if mixing:
                    alpha = float(mix_rng.beta(0.24, 0.24))
                    alpha = max(alpha, 1 - alpha)
                    z = z.mul(alpha).add_(z.roll(1, 0), alpha=1 - alpha)
                inputs = z.unsqueeze(1).contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
                    logits = model(inputs)
                    loss = F.cross_entropy(logits, target, label_smoothing=0.035)
                    if mixing:
                        second = F.cross_entropy(logits, target.roll(1),
                                                 label_smoothing=0.035)
                        loss = alpha * loss + (1 - alpha) * second
                loss.backward()
                optimizer.step()
                step += 1
                if step % 5 == 0 or step == 1:
                    with torch.no_grad():
                        blend = max(0.024, 5 / (step + 4))
                        torch._foreach_lerp_(avg_params, params, blend)
                if step % 12 == 0 or step == max_steps:
                    if cuda:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if elapsed >= budget or step == max_steps:
                        break

        with torch.no_grad():
            for dst, src in zip(averaged.buffers(), model.buffers()):
                dst.copy_(src)
            averaged.eval()
            norms = [m for m in averaged.modules() if isinstance(m, nn.BatchNorm2d)]
            for m in norms:
                m.reset_running_stats()
                m.momentum = None
                m.train()
            calibration = torch.randperm(n, device=self.device)[:8192]
            for idx in calibration.split(batch):
                z = (cache[idx].float() - self.mean) / self.scale
                averaged(z.unsqueeze(1).contiguous(memory_format=torch.channels_last))
        self.model = averaged.eval()
        return self

    @torch.inference_mode()
    def predict(self, X):
        count = len(X)
        result = np.empty(count, dtype=np.int64)
        group = 16
        for i in range(0, count, group):
            pcm = torch.as_tensor(X[i:i + group], device=self.device)
            size = len(pcm)
            if size < group:
                pcm = F.pad(pcm, (0, 0, 0, group - size))
            z = (self._logmel(pcm).float() - self.mean) / self.scale
            logits = self.model(z.unsqueeze(1).contiguous(memory_format=torch.channels_last))
            result[i:i + size] = logits[:size].argmax(1).cpu().numpy()
        return result
