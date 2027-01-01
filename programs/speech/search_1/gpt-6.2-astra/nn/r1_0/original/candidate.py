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
        nn.init.constant_(self.bn2.weight, 0.2)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)


class _CommandNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 5, (2, 2), 2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.encoder = nn.Sequential(
            _Residual(32, 32, (1, 1)),
            _Residual(32, 48, (2, 2)),
            _Residual(48, 48, (1, 1)),
            _Residual(48, 80, (2, 1)),
            _Residual(80, 80, (1, 1)),
            _Residual(80, 128, (2, 2)),
            _Residual(128, 128, (1, 1)),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(512, 192, 1, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
        )
        self.attention = nn.Conv1d(192, 1, 1)
        self.head = nn.Sequential(nn.Dropout(0.18), nn.Linear(384, 35))

    def forward(self, x):
        x = self.encoder(self.stem(x))
        x = self.temporal(x.flatten(1, 2))
        weights = self.attention(x).float().softmax(-1).to(x.dtype)
        return self.head(torch.cat(((weights * x).sum(-1), x.amax(-1)), 1))


class Classifier:
    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = torch.linspace(
            math.log1p(35 / 700), math.log1p(7800 / 700), 66, device=d
        ).expm1() * 700
        hz = torch.arange(257, device=d) * (16000 / 512)
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min_(0)
        self.freq = torch.linspace(-1, 1, 64, device=d).view(1, 64, 1)
        self.frames = torch.linspace(-1, 1, 101, device=d).view(1, 1, 101)

    def _mel(self, pcm):
        x = pcm.float().mul_(1 / 32768)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]), 1)
        spec = torch.stft(
            x, 512, 160, 400, self.window, pad_mode="constant", return_complex=True
        )
        power = spec.real.square() + spec.imag.square()
        mel = torch.matmul(self.filters, power).clamp_min_(1e-10).log_()
        mel = (mel - mel.amax((1, 2), keepdim=True)).clamp_min_(-18)
        return mel.half()

    def _input(self, mel, augment):
        x = mel.float()
        if augment:
            n = len(x)

            def uniform(low, high):
                return torch.empty(n, 1, 1, device=self.device).uniform_(low, high)

            t = self.frames * uniform(0.81, 1.23) + uniform(-0.19, 0.19)
            f = self.freq * uniform(0.94, 1.07) + uniform(-0.085, 0.085)
            grid = torch.stack(torch.broadcast_tensors(t, f), -1)
            x = F.grid_sample(
                (x + 18).unsqueeze(1), grid, align_corners=True
            ).squeeze(1) - 18
            noise_floor = uniform(-24, -10) + self.freq * uniform(-3, 3)
            x = torch.logaddexp(x, noise_floor)
        x = (x - x.mean((1, 2), keepdim=True)) / x.std(
            (1, 2), keepdim=True, unbiased=False
        ).clamp_min_(1)
        if augment:
            for axis, width in ((self.frames, 0.23), (self.freq, 0.19)):
                span = uniform(0, width)
                start = -1 + uniform(0, 1) * (2 - span)
                x.masked_fill_((axis >= start) & (axis < start + span), 0)
        return x.unsqueeze(1).contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.device = torch.device("cuda")
        torch.cuda.set_per_process_memory_fraction(
            min(0.90, (36 * 1024**3) / torch.cuda.get_device_properties(0).total_memory)
        )
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self._setup()
        n = len(y_train)
        features = torch.empty(n, 64, 101, device=self.device, dtype=torch.float16)
        with torch.no_grad():
            for i in range(0, n, 256):
                pcm = torch.as_tensor(X_train[i:i + 256], device=self.device)
                features[i:i + 256] = self._mel(pcm)
        targets = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        self.model = _CommandNet().to(self.device, memory_format=torch.channels_last)
        average = _CommandNet().to(self.device, memory_format=torch.channels_last)
        average.load_state_dict(self.model.state_dict())
        average.requires_grad_(False)
        params = list(self.model.parameters())
        averaged = list(average.parameters())
        decay = [p for p in params if p.ndim > 1]
        others = [p for p in params if p.ndim == 1]
        opt = torch.optim.AdamW(
            [{"params": decay}, {"params": others, "weight_decay": 0.0}],
            lr=0.0016, weight_decay=0.018, fused=True,
        )
        torch.cuda.synchronize()
        training_start = time.monotonic()
        budget = max(1.0, start + 4160 - training_start)
        step = 0
        batch_size = 192
        steps_per_epoch = math.ceil(n / batch_size)
        progress = 0.0
        for epoch in range(140):
            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch_size):
                if step % 12 == 0:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - training_start
                    progress = max(elapsed / budget, step / (140 * steps_per_epoch))
                    if progress >= 1:
                        break
                    warm = min(1.0, (step + 12) / steps_per_epoch, 1.0)
                    phase = max(0.0, (progress - 0.035) / 0.965)
                    lr = 0.0016 * (0.05 + 0.95 * warm) * (
                        0.012 + 0.988 * (1 + math.cos(math.pi * phase)) / 2
                    )
                    for group in opt.param_groups:
                        group["lr"] = lr
                x = self._input(features[idx], True)
                y = targets[idx]
                mix = 0.0
                if step % 4 == 1:
                    mix = 0.05 + 0.25 * ((step * 0.61803398875) % 1)
                    x = x.lerp(x.roll(1, 0), mix)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(x)
                logits = logits.float()
                loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                if mix:
                    loss = loss.lerp(
                        F.cross_entropy(logits, y.roll(1), label_smoothing=0.035), mix
                    )
                loss.backward()
                opt.step()
                if step % 5 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(averaged, params, max(0.024, 5 / (step + 5)))
                step += 1
            if progress >= 1:
                break
        with torch.no_grad():
            for dst, src in zip(average.buffers(), self.model.buffers()):
                dst.copy_(src)
            average.train()
            for idx in torch.randperm(n, device=self.device)[:4096].split(128):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    average(self._input(features[idx], False))
        self.model = average.eval()
        torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        pcm = torch.zeros(8, 16000, device=self.device, dtype=torch.int16)
        for i in range(0, len(X), 8):
            count = min(8, len(X) - i)
            pcm[:count].copy_(torch.as_tensor(X[i:i + count]))
            features = self._input(self._mel(pcm), False)
            labels[i:i + count] = self.model(features).argmax(1)[:count].cpu().numpy()
        return labels
