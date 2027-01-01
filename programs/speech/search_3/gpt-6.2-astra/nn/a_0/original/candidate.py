import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _LogMel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(400))
        edges = 700 * torch.expm1(torch.linspace(
            math.log1p(30 / 700), math.log1p(7950 / 700), 82
        ))
        hz = torch.arange(257, dtype=torch.float32)[:, None] * 31.25
        up = (hz - edges[:-2]) / (edges[1:-1] - edges[:-2])
        down = (edges[2:] - hz) / (edges[2:] - edges[1:-1])
        self.register_buffer("filters", torch.minimum(up, down).clamp_min(0))

    def forward(self, pcm):
        x = pcm.float() / 32768
        x = x - 0.97 * F.pad(x[:, :-1], (1, 0))
        frames = F.pad(x, (200, 200)).unfold(1, 400, 160)
        spectrum = torch.fft.rfft(frames * self.window, n=512)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = (power @ self.filters).clamp_min_(1e-10).log_()
        mel = mel - mel.amax(dim=(1, 2), keepdim=True)
        return ((mel.clamp_min_(-18) + 9) * 0.2).transpose(1, 2)


class _Block(nn.Module):
    def __init__(self, inputs, outputs, stride=1):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
        )
        self.second = nn.Sequential(
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
        )
        if inputs == outputs and stride == 1:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride, bias=False),
                nn.BatchNorm2d(outputs),
            )

    def forward(self, x):
        return F.relu(self.second(self.first(x)) + self.shortcut(x), inplace=True)


class _CommandNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 5, 2, 2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Block(32, 48, (2, 1)),
            _Block(48, 48),
            _Block(48, 80, 2),
            _Block(80, 80),
            _Block(80, 128, 2),
            _Block(128, 128),
            _Block(128, 160, (2, 1)),
            _Block(160, 160),
        )
        self.attention = nn.Conv1d(160, 1, 1)
        self.classifier = nn.Sequential(
            nn.Linear(800, 256, bias=False),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(256, 35),
        )

    def forward(self, x):
        x = self.encoder(x)
        sequence = x.mean(dim=2)
        weights = self.attention(sequence).softmax(dim=-1)
        attended = (sequence * weights).sum(dim=-1)
        bands = F.adaptive_avg_pool2d(x, (2, 1)).flatten(1)
        halves = F.adaptive_avg_pool1d(sequence, 2).flatten(1)
        return self.classifier(torch.cat((attended, bands, halves), dim=1))


class Classifier:
    def _warp(self, x, t, f):
        t, f = torch.broadcast_tensors(t, f)
        grid = torch.stack((t, f), dim=-1)
        return F.grid_sample(x, grid, padding_mode="border", align_corners=True)

    def _augment(self, x):
        x = x.float()
        n = len(x)
        r = torch.rand(n, 16, 1, 1, device=x.device)
        t = self.t * (0.8 + 0.43 * r[:, 0]) + 0.32 * (r[:, 1] - 0.5)
        t = t + (1 - self.t.square()) * (r[:, 2] - 0.5) * 0.11
        f = self.f * (0.92 + 0.16 * r[:, 3]) + 0.105 * (r[:, 4] - 0.5)
        x = self._warp(x, t, f)
        floor = -1.8 + 1.55 * r[:, 5:6].square()
        x = torch.maximum(x, floor)
        x = x + (r[:, 6:7] - 0.5) * self.f * 0.65
        x = x * (0.86 + 0.28 * r[:, 7:8])
        mask = torch.zeros((n, 80, 101), device=x.device, dtype=torch.bool)
        for i, axis, limit in ((8, self.f, 0.21), (10, self.t, 0.25),
                               (12, self.f, 0.12), (14, self.t, 0.16)):
            width = r[:, i] * limit
            start = r[:, i + 1] * (2 - width) - 1
            mask |= (axis >= start) & (axis < start + width)
        return x.masked_fill_(mask[:, None], 0)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        device = torch.device("cuda")
        total_memory = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(36 * 1024**3, total_memory - 4 * 1024**3) / total_memory
        )
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False

        self.front = _LogMel().to(device)
        self.model = _CommandNet().to(device=device, memory_format=torch.channels_last)
        self.t = torch.linspace(-1, 1, 101, device=device).reshape(1, 1, 101)
        self.f = torch.linspace(-1, 1, 80, device=device).reshape(1, 80, 1)
        n = len(y_train)
        features = torch.empty((n, 1, 80, 101), device=device, dtype=torch.float16)
        labels = torch.as_tensor(y_train, device=device, dtype=torch.long)
        with torch.no_grad():
            for i in range(0, n, 256):
                pcm = torch.as_tensor(X_train[i:i + 256], device=device)
                features[i:i + len(pcm), 0].copy_(self.front(pcm))

        counts = torch.bincount(labels, minlength=35).float().clamp_min_(1)
        class_weight = counts.pow(-0.35)
        class_weight /= class_weight[labels].mean()
        params = list(self.model.parameters())
        ema = [p.detach().clone() for p in params]
        opt = torch.optim.AdamW(params, lr=0.002, weight_decay=0.014, fused=True)
        batch = 192
        max_steps = 140 * math.ceil(n / batch)
        step = 0
        torch.cuda.synchronize()
        train_start = time.monotonic()
        budget = max(1.0, started + 4150 - train_start)
        elapsed = 0.0
        while step < max_steps and elapsed < budget:
            order = torch.randperm(n, device=device)
            for idx in order.split(batch):
                progress = min(1.0, max(elapsed / budget, step / max_steps))
                warmup = min(1.0, (step + 1) / 350)
                cosine = (1 + math.cos(math.pi * progress)) * 0.5
                opt.param_groups[0]["lr"] = 0.0021 * warmup * (0.025 + 0.975 * cosine)
                x = self._augment(features[idx])
                y = labels[idx]
                mix = 1.0
                if rng.random() < 0.48:
                    ratio = float(rng.beta(0.32, 0.32))
                    mix = max(ratio, 1 - ratio)
                    x = torch.lerp(x.roll(1, 0), x, mix)
                x = x.contiguous(memory_format=torch.channels_last)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(x)
                logp = logits.float().log_softmax(1)
                other = y.roll(1)
                first = -logp.gather(1, y[:, None]).flatten() * class_weight[y]
                second = -logp.gather(1, other[:, None]).flatten() * class_weight[other]
                loss = 0.98 * torch.lerp(second, first, mix).mean() - 0.02 * logp.mean()
                loss.backward()
                opt.step()
                step += 1
                if step % 5 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(ema, params, max(0.012, 5 / (step + 5)))
                if step == 1 or step % 10 == 0:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if elapsed >= budget:
                        break

        with torch.no_grad():
            if step >= 5:
                torch._foreach_copy_(params, ema)
            self.model.eval()
            norms = [m for m in self.model.modules() if isinstance(m, nn.BatchNorm2d)]
            for m in norms:
                m.train()
                m.momentum = None
                m.reset_running_stats()
            subset = torch.randperm(n, device=device)[:8192]
            for idx in subset.split(128):
                x = features[idx].float().contiguous(memory_format=torch.channels_last)
                self.model(x)
            self.model.eval()
        del features, ema, opt
        self._pcm = torch.zeros((1, 16000), dtype=torch.int16, device=device)
        scales = torch.tensor([1.0, 0.94, 1.06], device=device).view(3, 1, 1)
        freq_scales = torch.tensor([1.0, 1.018, 0.982], device=device).view(3, 1, 1)
        t, f = torch.broadcast_tensors(self.t * scales, self.f * freq_scales)
        self._views = torch.stack((t, f), dim=-1)
        with torch.inference_mode():
            for _ in range(3):
                self._infer_one()
            torch.cuda.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._decision = self._infer_one()
        return self

    def _infer_one(self):
        x = self.front(self._pcm).half().float().unsqueeze(1)
        views = F.grid_sample(x.expand(3, -1, -1, -1), self._views,
                              padding_mode="border", align_corners=True)
        logits = self.model(views.contiguous(memory_format=torch.channels_last))
        return (2 * logits[0] + logits[1] + logits[2]).argmax().view(1)

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 256):
            pcm = torch.as_tensor(np.ascontiguousarray(X[i:i + 256]), device=self._pcm.device)
            decisions = torch.empty(len(pcm), dtype=torch.long, device=pcm.device)
            for j in range(len(pcm)):
                self._pcm.copy_(pcm[j:j + 1])
                self._graph.replay()
                decisions[j:j + 1].copy_(self._decision)
            result[i:i + len(pcm)] = decisions.cpu().numpy()
        return result
