import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _LogMel(nn.Module):
    def __init__(self):
        super().__init__()
        edges = 700 * torch.expm1(torch.linspace(
            math.log1p(30 / 700), math.log1p(7800 / 700), 82
        ))
        frequencies = torch.arange(257) * (16000 / 512)
        slopes = (frequencies[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        filters /= filters.sum(1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("filters", filters)
        self.register_buffer("window", torch.hann_window(400))

    def forward(self, pcm):
        x = pcm.float() * (1 / 32768)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.95 * x[:, :-1]), dim=1)
        spec = torch.stft(x, 512, 160, 400, self.window, center=True,
                          pad_mode="constant", return_complex=True)
        power = spec.real.square() + spec.imag.square()
        mel = torch.matmul(self.filters, power)
        return mel.clamp_min_(1e-9).log_()


class _Residual(nn.Module):
    def __init__(self, inputs, channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.skip = nn.Identity() if inputs == channels and stride == 1 else nn.Sequential(
            nn.Conv2d(inputs, channels, 1, stride, bias=False),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)


class _SpeechNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 5, 2, 2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Residual(32, 32, 1),
            _Residual(32, 48, 2),
            _Residual(48, 48, 1),
            _Residual(48, 80, 2),
            _Residual(80, 80, 1),
            _Residual(80, 128, (2, 1)),
            _Residual(128, 128, 1),
        )
        self.proj = nn.Sequential(
            nn.Conv1d(128 * 5, 192, 1, bias=False),
            nn.BatchNorm1d(192),
            nn.ReLU(inplace=True),
        )
        self.attention = nn.Conv1d(192, 1, 1)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(384, 35))

    def forward(self, x):
        h = self.encoder(x).flatten(1, 2)
        h = self.proj(h)
        weights = self.attention(h).float().softmax(dim=-1)
        h = h.float()
        pooled = torch.cat(((weights * h).sum(-1), h.mean(-1)), dim=1)
        return self.head(pooled)


class Classifier:
    def _normalize(self, x):
        mean = x.mean(dim=(1, 2), keepdim=True)
        scale = (x - mean).square().mean(dim=(1, 2), keepdim=True)
        return (x - 0.75 * mean - 0.25 * x.mean(-1, keepdim=True)) * (
            scale + 0.5
        ).rsqrt()

    def _augment(self, x):
        n = x.size(0)
        device = x.device
        r = torch.rand(n, 10, 1, 1, device=device)
        t = self.time_axis * (0.80 + 0.43 * r[:, 0]) + (r[:, 1] - 0.5) * 0.38
        f = self.freq_axis * (0.91 + 0.18 * r[:, 2]) + (r[:, 3] - 0.5) * 0.14
        f = f + (1 - self.freq_axis.square()) * (r[:, 4] - 0.5) * 0.10
        t, f = torch.broadcast_tensors(t, f)
        grid = torch.stack((t, f), dim=-1)
        x = F.grid_sample(x[:, None].float(), grid, padding_mode="border",
                          align_corners=True)[:, 0]
        noise = -19 + 11 * r[:, 5] + self.freq_axis * (r[:, 6] - 0.5) * 6
        x = torch.logaddexp(x, noise)
        x = self._normalize(x)
        x = x + (r[:, 7] - 0.5) * self.freq_axis * 0.48
        x = x + (r[:, 8] - 0.5) * torch.cos(
            self.freq_axis * math.pi + r[:, 9] * math.pi
        ) * 0.32

        def mask(axis, maximum, length):
            width = torch.rand(n, 1, 1, device=device) * (2 * maximum / length)
            start = torch.rand_like(width) * (2 - width) - 1
            return (axis >= start) & (axis < start + width)

        hidden = mask(self.time_axis, 14, 101) | mask(self.time_axis, 9, 101)
        hidden = hidden | mask(self.freq_axis, 11, 80) | mask(self.freq_axis, 6, 80)
        return x.masked_fill_(hidden, 0)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda")
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, (36 * 1024 ** 3) / torch.cuda.get_device_properties(0).total_memory)
        )
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        self.front = _LogMel().to(self.device)
        self.time_axis = torch.linspace(-1, 1, 101, device=self.device)[None, None, :]
        self.freq_axis = torch.linspace(-1, 1, 80, device=self.device)[None, :, None]
        n = len(y_train)
        features = torch.empty(n, 80, 101, device=self.device, dtype=torch.float16)
        labels = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
        with torch.no_grad():
            for i in range(0, n, 256):
                pcm = torch.as_tensor(np.ascontiguousarray(X_train[i:i + 256]),
                                      device=self.device)
                features[i:i + len(pcm)].copy_(self.front(pcm))
        net = _SpeechNet().to(device=self.device, memory_format=torch.channels_last)
        self.model = _SpeechNet().to(device=self.device, memory_format=torch.channels_last)
        self.model.load_state_dict(net.state_dict())
        self.model.requires_grad_(False)
        self.model.eval()
        online = list(net.parameters())
        averaged = list(self.model.parameters())
        live_stats = [b for b in net.buffers() if b.is_floating_point()]
        avg_stats = [b for b in self.model.buffers() if b.is_floating_point()]
        opt = torch.optim.AdamW(online, lr=0.0015, weight_decay=0.015, fused=True)
        rng = np.random.default_rng(seed)
        batch = 256
        steps_per_epoch = math.ceil(n / batch)
        max_steps = 145 * steps_per_epoch
        torch.cuda.synchronize()
        train_start = time.monotonic()
        duration = max(1, start + 4175 - train_start)
        step = 0
        elapsed = 0.0
        while step < max_steps and elapsed < duration:
            order = torch.randperm(n, device=self.device)
            for ids in order.split(batch):
                progress = max(step / max_steps, min(1, elapsed / duration))
                warm = min(1, (step + 1) / (2 * steps_per_epoch),
                           1.0)
                lr = 0.0015 * (0.05 + 0.95 * warm) * (
                    0.015 + 0.985 * (1 + math.cos(math.pi * progress)) / 2
                )
                opt.param_groups[0]["lr"] = lr
                x = self._augment(features[ids])
                y = labels[ids]
                mix = 0.0
                if rng.random() < 0.45:
                    mix = float(rng.beta(0.3, 0.3))
                    mix = min(mix, 1 - mix)
                    x = x.lerp(x.roll(1, 0), mix)
                x = x[:, None].contiguous(memory_format=torch.channels_last)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                    if mix:
                        other = F.cross_entropy(logits, y.roll(1), label_smoothing=0.035)
                        loss = loss.lerp(other, mix)
                loss.backward()
                opt.step()
                step += 1
                if step % 8 == 0 or step == 1:
                    with torch.no_grad():
                        rate = min(1.0, max(0.025, 8 / step))
                        torch._foreach_lerp_(averaged, online, rate)
                        torch._foreach_lerp_(avg_stats, live_stats, rate)
                if step % 16 == 0 or step == max_steps:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if elapsed >= duration or step >= max_steps:
                        break
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        size = 16
        for i in range(0, len(X), size):
            part = np.ascontiguousarray(X[i:i + size])
            pcm = torch.as_tensor(part, device=self.device)
            if len(part) < size:
                pcm = F.pad(pcm, (0, 0, 0, size - len(part)))
            x = self._normalize(self.front(pcm))
            x = x[:, None].contiguous(memory_format=torch.channels_last)
            logits = self.model(x)
            result[i:i + len(part)] = logits[:len(part)].argmax(1).cpu().numpy()
        return result
