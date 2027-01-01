import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, c_in, c_out, stride=(1, 1), dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            c_in, c_out, 3, stride=stride, padding=(1, dilation),
            dilation=(1, dilation), bias=False
        )
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.skip = nn.Identity()
        if c_in != c_out or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out)
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)


class _SpeechNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=(2, 2), padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Residual(32, 32),
            _Residual(32, 48, (2, 1)),
            _Residual(48, 48),
            _Residual(48, 80, (2, 2)),
            _Residual(80, 80),
            _Residual(80, 128, (2, 1)),
            _Residual(128, 128, dilation=2)
        )
        self.sequence = nn.Sequential(
            nn.Conv1d(512, 192, 1, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True)
        )
        self.attention = nn.Conv1d(192, 1, 1)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(384, 35))

    def forward(self, x):
        h = self.encoder(x).flatten(1, 2)
        h = self.sequence(h)
        a = self.attention(h).float().softmax(dim=-1)
        h = h.float()
        mean = (h * a).sum(dim=-1)
        deviation = ((h - mean.unsqueeze(-1)).square() * a).sum(dim=-1)
        return self.head(torch.cat((mean, (deviation + 1e-5).sqrt()), dim=1))


class Classifier:
    def _setup_frontend(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = torch.linspace(
            math.log1p(30 / 700), math.log1p(7800 / 700), 66, device=d
        ).expm1() * 700
        hz = torch.arange(257, device=d) * (16000 / 512)
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        self.grid_t = torch.linspace(-1, 1, 101, device=d).view(1, 1, 101)
        self.grid_f = torch.linspace(-1, 1, 64, device=d).view(1, 64, 1)

    def _mel(self, pcm):
        x = pcm.float().mul_(1.0 / 32768)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]), dim=1)
        s = torch.stft(
            x, 512, 160, 400, self.window, center=True, pad_mode="constant",
            return_complex=True
        )
        return (self.filters @ s.abs().square()).clamp_min_(1e-10).log_()

    def _augment(self, z):
        n = z.shape[0]
        d = z.device

        def uniform(low, high):
            return torch.empty(n, 1, 1, device=d).uniform_(low, high)

        t = self.grid_t * uniform(0.83, 1.19) + uniform(-0.19, 0.19)
        f = self.grid_f * uniform(0.92, 1.08) + uniform(-0.075, 0.075)
        t, f = torch.broadcast_tensors(t, f)
        grid = torch.stack((t, f), dim=-1)
        z = F.grid_sample(
            z.unsqueeze(1), grid, mode="bilinear", padding_mode="border",
            align_corners=True
        ).squeeze(1)
        noise_floor = uniform(-2.8, -0.15) + uniform(-0.8, 0.8) * self.grid_f
        noise_floor = noise_floor + 0.22 * torch.randn_like(z)
        noisy = torch.logaddexp(z * self.scale, noise_floor * self.scale) / self.scale
        z = torch.where(uniform(0, 1) < 0.5, noisy, z)
        z = z + uniform(-0.35, 0.35) + uniform(-0.22, 0.22) * self.grid_f

        def mask(axis, maximum):
            width = uniform(0, maximum)
            start = -1 + uniform(0, 1) * (2 - width)
            return (axis >= start) & (axis < start + width)

        return z.masked_fill(
            mask(self.grid_t, 0.22) | mask(self.grid_t, 0.14)
            | mask(self.grid_f, 0.22), 0
        )

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        if gpu:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, (36 * 1024**3) / torch.cuda.get_device_properties(0).total_memory)
            )
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self._setup_frontend()
        n = len(y_train)
        y = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        features = torch.empty(n, 64, 101, dtype=torch.float16, device=self.device)
        sums = torch.zeros(2, device=self.device, dtype=torch.float64)
        for pos in range(0, n, 256):
            pcm = torch.as_tensor(X_train[pos:pos + 256], device=self.device)
            mel = self._mel(pcm)
            features[pos:pos + len(mel)].copy_(mel)
            sums[0] += mel.sum(dtype=torch.float64)
            sums[1] += mel.square().sum(dtype=torch.float64)
        moments = (sums / features.numel()).float()
        self.center = moments[0].clone()
        self.scale = (moments[1] - self.center.square()).clamp_min(1e-4).sqrt()
        self.model = _SpeechNet().to(self.device, memory_format=torch.channels_last)
        opt = torch.optim.AdamW(
            self.model.parameters(), lr=0.0015, weight_decay=0.012, fused=gpu
        )
        rng = np.random.default_rng(seed)
        batch = 256 if gpu else 64
        steps_per_epoch = math.ceil(n / batch)
        max_steps = steps_per_epoch * 110
        step = 0
        train_start = time.monotonic()
        budget = max(1.0, start + 4160 - train_start)
        elapsed = 0.0
        self.model.train()
        while step < max_steps and elapsed < budget:
            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch):
                progress = max(step / max_steps, elapsed / budget)
                warm = max(0.08, min(1.0, progress / 0.035))
                decay = (1 + math.cos(math.pi * min(1.0, max(0.0, (progress - 0.035) / 0.965)))) / 2
                opt.param_groups[0]["lr"] = 0.0015 * warm * (0.025 + 0.975 * decay)
                z = (features[idx].float() - self.center) / self.scale
                z = self._augment(z)
                target = y[idx]
                mix = 1.0
                if rng.random() < 0.35:
                    mix = float(rng.beta(0.25, 0.25))
                    mix = max(mix, 1 - mix)
                    z = mix * z + (1 - mix) * z.flip((0,))
                z = z.unsqueeze(1).contiguous(memory_format=torch.channels_last)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    pred = self.model(z)
                    loss = F.cross_entropy(pred.float(), target, label_smoothing=0.035)
                    if mix < 1.0:
                        loss = mix * loss + (1 - mix) * F.cross_entropy(
                            pred.float(), target.flip((0,)), label_smoothing=0.035
                        )
                loss.backward()
                opt.step()
                step += 1
                if step % 8 == 0 or step == 1:
                    if gpu:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if elapsed >= budget:
                        break
        self.model.eval()
        del features, opt
        if gpu:
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        output = np.empty(len(X), dtype=np.int64)
        size = 16
        for pos in range(0, len(X), size):
            part = torch.as_tensor(X[pos:pos + size], device=self.device)
            count = len(part)
            if count != size:
                part = F.pad(part, (0, 0, 0, size - count))
            z = (self._mel(part).half().float() - self.center) / self.scale
            z = z.unsqueeze(1).contiguous(memory_format=torch.channels_last)
            output[pos:pos + count] = self.model(z)[:count].argmax(dim=1).cpu().numpy()
        return output
