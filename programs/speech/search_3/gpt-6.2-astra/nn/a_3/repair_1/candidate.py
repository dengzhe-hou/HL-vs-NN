import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _LogMel(nn.Module):
    def __init__(self):
        super().__init__()
        phase = (2 * math.pi / 512) * (
            torch.arange(400, dtype=torch.float64)[:, None]
            * torch.arange(257, dtype=torch.float64)[None, :]
        )
        basis = torch.cat((phase.cos(), phase.sin()), dim=1).float()
        self.register_buffer("basis", basis * torch.hann_window(400)[:, None])
        edges = 700 * torch.expm1(torch.linspace(
            math.log1p(35 / 700), math.log1p(7900 / 700), 82
        ))
        hz = torch.arange(257)[:, None] * 31.25
        low = (hz - edges[:-2]) / (edges[1:-1] - edges[:-2])
        high = (edges[2:] - hz) / (edges[2:] - edges[1:-1])
        self.register_buffer("mel", torch.minimum(low, high).clamp_min_(0))

    def forward(self, pcm):
        wave = pcm.float() * (1 / 32768)
        wave = wave - 0.97 * F.pad(wave[:, :-1], (1, 0))
        frames = F.pad(wave, (200, 200)).unfold(1, 400, 160)
        real, imag = (frames.contiguous() @ self.basis).chunk(2, dim=-1)
        power = (real.square() + imag.square()) @ self.mel
        energy = power.clamp_min_(1e-9).log_()
        energy = energy - energy.amax((1, 2), keepdim=True)
        return ((energy.clamp_min_(-16) + 8) * 0.22).transpose(1, 2)


class _Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )
        self.second = nn.Sequential(
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
        )
        if stride == 1 and cin == cout:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False),
                nn.BatchNorm2d(cout),
            )

    def forward(self, x):
        return F.relu(self.skip(x) + self.second(self.first(x)), inplace=True)


class _SpeechNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 5, 2, 2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Block(32, 48, (2, 1)),
            _Block(48, 48),
            _Block(48, 80, 2),
            _Block(80, 80),
            _Block(80, 128, 2),
            _Block(128, 128),
            _Block(128, 160, (1, 1)),
        )
        self.attention = nn.Conv1d(160, 1, 1)
        self.head = nn.Sequential(
            nn.Linear(800, 256, bias=False),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(256, 35),
        )

    def forward(self, x):
        h = self.body(x)
        local = F.adaptive_avg_pool2d(h, (2, 2)).flatten(1)
        frames = h.mean(dim=2)
        attention = self.attention(frames).float().softmax(dim=-1)
        focused = (frames * attention.to(frames.dtype)).sum(dim=-1)
        return self.head(torch.cat((local, focused), dim=1))


class Classifier:
    def _warp(self, x, t, f):
        t, f = torch.broadcast_tensors(t, f)
        return F.grid_sample(
            x, torch.stack((t, f), dim=-1),
            mode="bilinear", padding_mode="border", align_corners=True,
        )

    def _augment(self, x, background):
        n = len(x)
        r = torch.rand(n, 18, 1, 1, device=x.device)
        t = self.t * (0.78 + 0.46 * r[:, 0]) + 0.30 * (r[:, 1] - 0.5)
        t = t + (1 - self.t.square()) * (r[:, 2] - 0.5) * 0.13
        f = self.f * (0.90 + 0.20 * r[:, 3]) + 0.11 * (r[:, 4] - 0.5)
        x = self._warp(x.float(), t, f)
        if background:
            # Overlay a quieter utterance in the log-power domain.
            quiet = x.roll(1, dims=0) - (0.85 + 1.15 * r[:, 5:6])
            x = 0.22 * torch.logaddexp(x / 0.22, quiet / 0.22)
        floor = -1.76 + 1.45 * r[:, 6:7].square()
        x = torch.maximum(x, floor)
        x = x * (0.85 + 0.30 * r[:, 7:8]) + 0.32 * (r[:, 8:9] - 0.5)
        x = x + 0.72 * (r[:, 9:10] - 0.5) * self.f
        mask = torch.zeros((n, 80, 101), dtype=torch.bool, device=x.device)
        for i, axis, limit in (
            (10, self.f, 0.23), (12, self.t, 0.25),
            (14, self.f, 0.12), (16, self.t, 0.16),
        ):
            width = limit * r[:, i]
            start = (2 - width) * r[:, i + 1] - 1
            mask |= (axis >= start) & (axis < start + width)
        return x.masked_fill_(mask[:, None], 0)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        device = torch.device("cuda", torch.cuda.current_device())
        total = torch.cuda.get_device_properties(device).total_memory
        allowed = min(36 * 1024**3, total - 4 * 1024**3)
        torch.cuda.set_per_process_memory_fraction(allowed / total, device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.front = _LogMel().to(device)
        self.model = _SpeechNet().to(device=device, memory_format=torch.channels_last)
        self.t = torch.linspace(-1, 1, 101, device=device).view(1, 1, 101)
        self.f = torch.linspace(-1, 1, 80, device=device).view(1, 80, 1)
        n = len(y_train)
        labels = torch.as_tensor(y_train, dtype=torch.long, device=device)
        features = torch.empty((n, 1, 80, 101), dtype=torch.float16, device=device)
        with torch.no_grad():
            for i in range(0, n, 256):
                pcm = torch.as_tensor(X_train[i:i + 256], device=device)
                features[i:i + len(pcm), 0].copy_(self.front(pcm))

        counts = torch.bincount(labels, minlength=35).float().clamp_min_(1)
        weights = counts.pow(-0.35)
        weights /= weights[labels].mean()
        params = list(self.model.parameters())
        average = [p.detach().clone() for p in params]
        optimizer = torch.optim.AdamW(params, lr=0.0022, weight_decay=0.013, fused=True)
        batch = 192
        max_steps = math.ceil(n / batch) * 150
        torch.cuda.synchronize()
        train_start = time.monotonic()
        budget = max(1, started + 4155 - train_start)
        elapsed = 0.0
        step = 0
        while elapsed < budget and step < max_steps:
            order = torch.randperm(n, device=device)
            for idx in order.split(batch):
                progress = min(1, max(step / max_steps, elapsed / budget))
                warm = min(1, (step + 1) / 320)
                cosine = (1 + math.cos(math.pi * progress)) / 2
                optimizer.param_groups[0]["lr"] = 0.0022 * warm * (0.018 + 0.982 * cosine)
                x = self._augment(features[idx], rng.random() < 0.25)
                y = labels[idx]
                mix = float(rng.beta(0.35, 0.35)) if rng.random() < 0.45 else 1.0
                mix = max(mix, 1 - mix)
                if mix < 1:
                    x = torch.lerp(x.roll(1, 0), x, mix)
                x = x.contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(x)
                lp = F.log_softmax(logits.float(), dim=1)
                first = -lp.gather(1, y[:, None]).flatten() * weights[y]
                other = y.roll(1)
                second = -lp.gather(1, other[:, None]).flatten() * weights[other]
                loss = 0.98 * torch.lerp(second, first, mix).mean() - 0.02 * lp.mean()
                loss.backward()
                optimizer.step()
                step += 1
                if step % 5 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(average, params, max(0.012, 5 / (step + 5)))
                if step == 1 or step % 12 == 0:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    if elapsed >= budget:
                        break

        with torch.no_grad():
            if step >= 5:
                torch._foreach_copy_(params, average)
            # Estimate inference statistics on unmasked inputs with the averaged weights.
            norms = [m for m in self.model.modules() if isinstance(m, nn.BatchNorm2d)]
            self.model.eval()
            for m in norms:
                m.train()
            calibration = torch.randperm(n, device=device)[:batch * 40]
            for j, idx in enumerate(calibration.split(batch)):
                for m in norms:
                    m.momentum = 1 / (j + 1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    self.model(features[idx].float().contiguous(memory_format=torch.channels_last))
        self.model.eval()
        del features, optimizer, average
        self.input_pcm = torch.zeros((1, 16000), device=device, dtype=torch.int16)
        # All examples use the same three views and the same captured kernels.
        scale = torch.tensor([1.0, 0.95, 1.05], device=device).view(3, 1, 1)
        shift = torch.tensor([0.0, -0.025, 0.025], device=device).view(3, 1, 1)
        t, f = torch.broadcast_tensors(self.t * scale + shift, self.f + shift * 0.45)
        self.view_grid = torch.stack((t, f), dim=-1)
        with torch.inference_mode():
            for _ in range(3):
                self._infer_one()
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.decision = self._infer_one()
        return self

    def _infer_one(self):
        feature = self.front(self.input_pcm).half().float().unsqueeze(1)
        views = F.grid_sample(
            feature.expand(3, -1, -1, -1), self.view_grid,
            padding_mode="border", align_corners=True,
        )
        logits = self.model(views.contiguous(memory_format=torch.channels_last))
        return (2 * logits[0] + logits[1] + logits[2]).argmax().view(1)

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            chunk = np.ascontiguousarray(X[start:start + 256])
            pcm = torch.as_tensor(chunk, device=self.input_pcm.device)
            decisions = torch.empty(len(chunk), device=pcm.device, dtype=torch.long)
            for i in range(len(chunk)):
                self.input_pcm.copy_(pcm[i:i + 1])
                self.graph.replay()
                decisions[i:i + 1].copy_(self.decision)
            result[start:start + len(chunk)] = decisions.cpu().numpy()
        return result
