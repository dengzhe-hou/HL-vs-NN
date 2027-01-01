import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        window = torch.hann_window(400)
        phase = (2 * math.pi / 512) * (
            torch.arange(400, dtype=torch.float64)[:, None]
            * torch.arange(257, dtype=torch.float64)[None, :]
        )
        basis = torch.cat((phase.cos(), phase.sin()), dim=1).float()
        self.register_buffer("basis", (basis * window[:, None]).contiguous())

        edges = 700 * torch.expm1(torch.linspace(
            math.log1p(35 / 700), math.log1p(7900 / 700), 82
        ))
        frequencies = torch.arange(257) * (16000 / 512)
        rising = (frequencies[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
        falling = (edges[2:] - frequencies[:, None]) / (edges[2:] - edges[1:-1])
        self.register_buffer("mel", torch.minimum(rising, falling).clamp_min(0))

    def forward(self, pcm):
        x = pcm.float() * (1.0 / 32768)
        x = x - 0.97 * F.pad(x[:, :-1], (1, 0))
        frames = F.pad(x, (200, 200)).unfold(1, 400, 160)
        real, imag = (frames.contiguous() @ self.basis).chunk(2, dim=-1)
        energy = (real.square() + imag.square()) @ self.mel
        log_energy = energy.clamp_min_(1e-9).log_()
        peak = log_energy.amax(dim=(1, 2), keepdim=True)
        return ((log_energy - peak).clamp_min_(-16) + 8).mul_(0.22).transpose(1, 2)


class _Residual(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(outputs)
        self.skip = nn.Identity() if inputs == outputs and stride == 1 else nn.Sequential(
            nn.Conv2d(inputs, outputs, 1, stride, bias=False),
            nn.BatchNorm2d(outputs),
        )

    def forward(self, x):
        h = F.relu(self.norm1(self.conv1(x)), inplace=True)
        return F.relu(self.norm2(self.conv2(h)) + self.skip(x), inplace=True)


class _SpeechNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 5, 2, 2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Residual(32, 48, (2, 1)),
            _Residual(48, 48, 1),
            _Residual(48, 80, 2),
            _Residual(80, 80, 1),
            _Residual(80, 128, 2),
            _Residual(128, 128, 1),
            _Residual(128, 160, (1, 1)),
        )
        self.head = nn.Sequential(
            nn.Linear(480, 256, bias=False),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 35),
        )

    def forward(self, x):
        h = self.body(x)
        bands = F.adaptive_avg_pool2d(h, (2, 1)).flatten(1)
        peaks = h.amax(dim=-1).mean(dim=-1)
        return self.head(torch.cat((bands, peaks), dim=1))


class Classifier:
    def _augment(self, x):
        n = x.shape[0]
        device = x.device
        r = torch.rand(n, 10, 1, 1, device=device)
        t = self.time_grid * (0.79 + 0.45 * r[:, 0]) + 0.32 * (r[:, 1] - 0.5)
        f = self.freq_grid * (0.92 + 0.16 * r[:, 2]) + 0.095 * (r[:, 3] - 0.5)
        t, f = torch.broadcast_tensors(t, f)
        grid = torch.stack((t, f), dim=-1)
        x = F.grid_sample(x.float(), grid, padding_mode="border", align_corners=True)
        floor = -1.76 + 1.55 * r[:, 4:5].square()
        x = torch.maximum(x, floor)
        x = x * (0.85 + 0.3 * r[:, 5:6]) + (r[:, 6:7] - 0.5) * 0.32
        x = x + (r[:, 7:8] - 0.5) * self.freq_grid * 0.65
        masks = torch.rand(n, 8, 1, 1, device=device)
        mask = torch.zeros((n, 80, 101), device=device, dtype=torch.bool)
        for i, axis, limit in ((0, self.freq_grid, 0.22), (2, self.time_grid, 0.26),
                               (4, self.freq_grid, 0.12), (6, self.time_grid, 0.18)):
            width = masks[:, i] * limit
            start = masks[:, i + 1] * (2 - width) - 1
            mask |= (axis >= start) & (axis < start + width)
        return x.masked_fill_(mask.unsqueeze(1), 0)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        device = torch.device("cuda")
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, (36 * 1024**3) / torch.cuda.get_device_properties(device).total_memory)
        )
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.front = _Frontend().to(device)
        self.model = _SpeechNet().to(device=device, memory_format=torch.channels_last)
        self.time_grid = torch.linspace(-1, 1, 101, device=device).view(1, 1, 101)
        self.freq_grid = torch.linspace(-1, 1, 80, device=device).view(1, 80, 1)
        n = len(y_train)
        labels = torch.as_tensor(y_train, device=device, dtype=torch.long)
        features = torch.empty((n, 1, 80, 101), device=device, dtype=torch.float16)
        with torch.no_grad():
            for i in range(0, n, 256):
                pcm = torch.as_tensor(X_train[i:i + 256], device=device)
                features[i:i + len(pcm), 0].copy_(self.front(pcm))
        counts = torch.bincount(labels, minlength=35).float().clamp_min_(1)
        weights = counts.rsqrt()
        weights = weights / weights[labels].mean()
        params = list(self.model.parameters())
        avg = [p.detach().clone() for p in params]
        opt = torch.optim.AdamW(params, lr=0.002, weight_decay=0.013, fused=True)
        torch.cuda.synchronize()
        train_start = time.monotonic()
        budget = max(1.0, started + 4170 - train_start)
        elapsed = 0.0
        step = 0
        batch = 192
        steps_per_epoch = math.ceil(n / batch)
        max_steps = steps_per_epoch * 135
        while step < max_steps and elapsed < budget:
            indices = torch.randperm(n, device=device)
            for idx in indices.split(batch):
                progress = min(1.0, max(step / max_steps, elapsed / budget))
                warmup = min(1.0, (step + 1) / 400, 0.1 + progress / 0.035)
                lr = 0.0022 * warmup * (0.025 + 0.975 * (1 + math.cos(math.pi * progress)) / 2)
                opt.param_groups[0]["lr"] = lr
                x = self._augment(features[idx])
                y = labels[idx]
                mix = float(rng.beta(0.35, 0.35)) if rng.random() < 0.48 else 1.0
                mix = max(mix, 1.0 - mix)
                if mix < 0.998:
                    x = torch.lerp(x.roll(1, 0), x, mix)
                x = x.contiguous(memory_format=torch.channels_last)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(x)
                lp = F.log_softmax(logits.float(), dim=1)
                row = lp.gather(1, y[:, None]).squeeze(1)
                loss = -mix * weights[y] * row
                other = y.roll(1)
                loss = loss - (1 - mix) * weights[other] * lp.gather(1, other[:, None]).squeeze(1)
                loss = 0.975 * loss.mean() - 0.025 * lp.mean()
                loss.backward()
                opt.step()
                step += 1
                if step % 5 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(avg, params, max(0.012, 5 / (step + 5)))
                if step % 12 == 0 or step == 1:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if elapsed >= budget:
                        break
        with torch.no_grad():
            if step >= 5:
                torch._foreach_copy_(params, avg)
        self.model.eval()
        del features, opt, avg
        self._input = torch.zeros((1, 16000), device=device, dtype=torch.int16)
        with torch.inference_mode():
            for _ in range(3):
                self._infer_one()
            torch.cuda.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._decision = self._infer_one()
        return self

    def _infer_one(self):
        feature = self.front(self._input).half().float().unsqueeze(1)
        logits = self.model(feature.contiguous(memory_format=torch.channels_last))
        return logits.argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            chunk = np.ascontiguousarray(X[start:start + 256])
            pcm = torch.as_tensor(chunk, device=self._input.device)
            labels = torch.empty(len(chunk), device=self._input.device, dtype=torch.long)
            for i in range(len(chunk)):
                self._input.copy_(pcm[i:i + 1])
                self._graph.replay()
                labels[i:i + 1].copy_(self._decision)
            result[start:start + len(chunk)] = labels.cpu().numpy()
        return result
