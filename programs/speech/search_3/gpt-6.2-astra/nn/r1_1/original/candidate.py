import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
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
                nn.Conv2d(inputs, outputs, 1, stride, bias=False),
                nn.BatchNorm2d(outputs),
            )

    def forward(self, x):
        residual = self.skip(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(x)) + residual, inplace=True)


class _SpeechNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 5, (2, 2), 2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Residual(32, 32, (1, 1)),
            _Residual(32, 64, (2, 2)),
            _Residual(64, 64, (1, 1)),
            _Residual(64, 96, (2, 2)),
            _Residual(96, 96, (1, 1)),
            _Residual(96, 128, (2, 1)),
            _Residual(128, 128, (1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(512),
            nn.Dropout(0.18),
            nn.Linear(512, 35),
        )

    def forward(self, x):
        x = self.encoder(x)
        return self.head(F.adaptive_avg_pool2d(x, (2, 2)))


class Classifier:
    def _setup(self):
        device = self.device
        self.window = torch.hann_window(400, device=device)
        edges = 700 * (
            torch.linspace(
                math.log1p(30 / 700), math.log1p(7900 / 700), 66, device=device
            ).exp() - 1
        )
        frequencies = torch.arange(257, device=device) * 31.25
        ramps = (frequencies[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(ramps[:-1], 1 - ramps[1:]).clamp_min_(0)
        self.freq_axis = torch.arange(64, device=device)[None, :, None]
        self.time_axis = torch.arange(101, device=device)[None, None, :]

    def _features(self, samples):
        x = torch.as_tensor(samples, device=self.device).float().mul_(1 / 32768)
        x = torch.cat((x[:, :1] * 0.04, x[:, 1:] - 0.96 * x[:, :-1]), 1)
        spectrum = torch.stft(
            x, 512, 160, 400, self.window, pad_mode="constant", return_complex=True
        )
        mel = self.filters @ spectrum.abs().square()
        peak = mel.amax((1, 2), keepdim=True).clamp_min_(1e-9)
        return (mel / peak).clamp_min_(1e-8).log_().mul_(0.2).add_(1.8)

    def _augment(self, x):
        n = len(x)
        device = self.device
        r = torch.rand((7, n, 1, 1), device=device)
        t = (self.time_axis - 50) * (0.81 + 0.41 * r[0]) + 50 + (r[1] - 0.5) * 20
        f = self.freq_axis * (0.93 + 0.14 * r[2]) + (r[3] - 0.5) * 3.5
        grid = torch.stack(
            (
                (t / 50 - 1).expand(n, 64, 101),
                (f / 31.5 - 1).expand(n, 64, 101),
            ),
            dim=-1,
        )
        x = F.grid_sample(
            x.float().unsqueeze(1), grid, padding_mode="border", align_corners=True
        )[:, 0]
        x = x * (0.85 + 0.3 * r[4]) + (r[5] - 0.5) * 0.45
        x = x + (r[6] - 0.5) * (self.freq_axis / 63 - 0.5)
        for axis, length, max_width in (
            (self.freq_axis, 64, 8),
            (self.time_axis, 101, 12),
            (self.time_axis, 101, 8),
        ):
            width = torch.randint(max_width + 1, (n, 1, 1), device=device)
            start = (torch.rand(n, 1, 1, device=device) * (length - width + 1)).floor()
            x.masked_fill_((axis >= start) & (axis < start + width), 0)
        return x

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        gpu = self.device == "cuda"
        if gpu:
            torch.cuda.set_per_process_memory_fraction(0.89)
            torch.backends.cudnn.benchmark = False
        self._setup()
        n = len(y_train)
        cache = torch.empty(n, 64, 101, device=self.device, dtype=torch.float16)
        with torch.no_grad():
            for i in range(0, n, 256):
                cache[i:i + 256].copy_(self._features(X_train[i:i + 256]))
        y = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        self.model = _SpeechNet().to(device=self.device, memory_format=torch.channels_last)
        averaged = _SpeechNet().to(device=self.device, memory_format=torch.channels_last)
        averaged.load_state_dict(self.model.state_dict())
        averaged.requires_grad_(False)
        params = list(self.model.parameters())
        avg_params = list(averaged.parameters())
        optimizer = torch.optim.AdamW(
            params, lr=0.0016, weight_decay=0.012, fused=gpu
        )
        batch_size = 256
        steps_per_epoch = math.ceil(n / batch_size)
        total_steps = 110 * steps_per_epoch
        train_start = time.monotonic()
        deadline = start + 4170
        step = 0
        elapsed = 0.0
        stop = False
        while step < total_steps and not stop:
            order = torch.randperm(n, device=self.device)
            for indices in order.split(batch_size):
                progress = min(1.0, max(
                    step / total_steps, elapsed / max(1.0, deadline - train_start)
                ))
                warmup = min(1.0, (step + 1) / 300, 0.08 + progress / 0.035)
                lr = 0.0016 * warmup * (
                    0.025 + 0.975 * (1 + math.cos(math.pi * progress)) / 2
                )
                optimizer.param_groups[0]["lr"] = lr
                x = self._augment(cache[indices])
                targets = y[indices]
                mix = 1.0
                if len(indices) > 1 and rng.random() < 0.45:
                    mix = float(rng.beta(0.22, 0.22))
                    mix = max(mix, 1 - mix)
                    x = torch.lerp(x.roll(1, 0), x, mix)
                x = x.unsqueeze(1).contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=gpu):
                    logits = self.model(x)
                    loss = F.cross_entropy(logits, targets, label_smoothing=0.035)
                    if mix < 1:
                        other = F.cross_entropy(
                            logits, targets.roll(1), label_smoothing=0.035
                        )
                        loss = mix * loss + (1 - mix) * other
                loss.backward()
                optimizer.step()
                step += 1
                if step % 4 == 0 or step == 1:
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            avg_params, params, max(0.012, 4 / (step + 3))
                        )
                if step % 8 == 0 or step == 1:
                    if gpu:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    elapsed = now - train_start
                    if now >= deadline:
                        stop = True
                        break
                if step >= total_steps:
                    break
        with torch.no_grad():
            for dest, src in zip(averaged.buffers(), self.model.buffers()):
                dest.copy_(src)
        self.model = averaged.eval()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        size = 16
        for i in range(0, len(X), size):
            batch = np.asarray(X[i:i + size])
            count = len(batch)
            if count < size:
                padded = np.zeros((size, 16000), dtype=np.int16)
                padded[:count] = batch
                batch = padded
            x = self._features(batch).half().float().unsqueeze(1)
            x = x.contiguous(memory_format=torch.channels_last)
            logits = self.model(x)
            result[i:i + count] = logits[:count].argmax(1).cpu().numpy()
        return result
