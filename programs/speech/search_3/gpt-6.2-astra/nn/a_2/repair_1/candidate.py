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
        self.register_buffer("basis", (basis * torch.hann_window(400)[:, None]).contiguous())
        edges = 700 * torch.expm1(torch.linspace(math.log1p(35 / 700),
                                                 math.log1p(7900 / 700), 82))
        hz = torch.arange(257)[:, None] * 31.25
        up = (hz - edges[:-2]) / (edges[1:-1] - edges[:-2])
        down = (edges[2:] - hz) / (edges[2:] - edges[1:-1])
        self.register_buffer("mel", torch.minimum(up, down).clamp_min_(0))

    def forward(self, pcm):
        x = pcm.float().mul_(1 / 32768)
        x = x - 0.97 * F.pad(x[:, :-1], (1, 0))
        frames = F.pad(x, (200, 200)).unfold(1, 400, 160)
        re, im = (frames.contiguous() @ self.basis).chunk(2, dim=-1)
        energy = (re.square() + im.square()) @ self.mel
        z = energy.clamp_min_(1e-9).log_()
        z = (z - z.amax((1, 2), keepdim=True)).clamp_min_(-16)
        return z.add_(8).mul_(0.22).transpose(1, 2).unsqueeze(1)


class _Block(nn.Module):
    def __init__(self, cin, cout, stride=1, gate=False):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)
        )
        self.gate = nn.Sequential(
            nn.Linear(cout, cout // 8), nn.SiLU(), nn.Linear(cout // 8, cout), nn.Sigmoid()
        ) if gate else None

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        if self.gate is not None:
            h = h * self.gate(h.mean((2, 3)))[:, :, None, None]
        return F.relu(h + self.shortcut(x), inplace=True)


class _SpeechNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 5, 2, 2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Block(32, 48, (2, 1)),
            _Block(48, 48),
            _Block(48, 80, 2),
            _Block(80, 80, gate=True),
            _Block(80, 128, 2),
            _Block(128, 128, gate=True),
            _Block(128, 160, (1, 1), gate=True),
        )
        self.attention = nn.Conv1d(160, 2, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(800),
            nn.Linear(800, 256),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(256, 35),
        )

    def forward(self, x):
        h = self.features(x)
        sequence = h.mean(2)
        attention = self.attention(sequence).softmax(-1)
        attended = (sequence @ attention.transpose(1, 2)).flatten(1)
        bands = F.adaptive_avg_pool2d(h, (2, 1)).flatten(1)
        peaks = h.amax(dim=3).mean(dim=2)
        return self.head(torch.cat((bands, peaks, attended), dim=1))


class Classifier:
    def _sample_grid(self, x, t, f):
        t, f = torch.broadcast_tensors(t, f)
        grid = torch.stack((t, f), -1)
        return F.grid_sample(x, grid, padding_mode="border", align_corners=True)

    def _augment(self, x):
        n = x.size(0)
        r = torch.rand(n, 18, 1, 1, device=x.device)
        t = self.t * (0.80 + 0.43 * r[:, 0]) + 0.30 * (r[:, 1] - 0.5)
        f = self.f * (0.92 + 0.16 * r[:, 2]) + 0.11 * (r[:, 3] - 0.5)
        f = f + (1 - self.f.square()) * (r[:, 4] - 0.5) * 0.065
        x = self._sample_grid(x.float(), t, f)
        floor = -1.76 + 1.45 * r[:, 5:6].square()
        x = torch.maximum(x, floor + (r[:, 6:7] - 0.5) * self.f * 0.5)
        x = x * (0.86 + 0.28 * r[:, 7:8]) + (r[:, 8:9] - 0.5) * 0.34
        x = x + (r[:, 9:10] - 0.5) * self.f * 0.72
        mask = torch.zeros((n, 80, 101), device=x.device, dtype=torch.bool)
        for j, axis, limit in ((10, self.f, 0.22), (12, self.t, 0.26),
                               (14, self.f, 0.13), (16, self.t, 0.18)):
            width = r[:, j] * limit
            start = r[:, j + 1] * (2 - width) - 1
            mask |= (axis >= start) & (axis < start + width)
        return x.masked_fill_(mask[:, None], 0)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        device = torch.device("cuda", 0)
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(total - 4 * 1024**3, 36 * 1024**3) / total, device
        )
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.front = _LogMel().to(device)
        self.model = _SpeechNet().to(device=device, memory_format=torch.channels_last)
        self.t = torch.linspace(-1, 1, 101, device=device).view(1, 1, 101)
        self.f = torch.linspace(-1, 1, 80, device=device).view(1, 80, 1)
        labels = torch.as_tensor(y_train, device=device, dtype=torch.long)
        n = len(labels)
        features = torch.empty((n, 1, 80, 101), device=device, dtype=torch.float16)
        with torch.no_grad():
            for i in range(0, n, 256):
                pcm = torch.as_tensor(np.ascontiguousarray(X_train[i:i + 256]), device=device)
                features[i:i + len(pcm)].copy_(self.front(pcm))

        counts = torch.bincount(labels, minlength=35).float().clamp_min_(1)
        weights = counts.pow(-0.35)
        weights /= weights[labels].mean()
        params = list(self.model.parameters())
        ema = [p.detach().clone() for p in params]
        optimizer = torch.optim.AdamW(params, lr=0.002, weight_decay=0.014, fused=True)
        torch.cuda.synchronize()
        train_start = time.monotonic()
        budget = max(1.0, start + 4150 - train_start)
        elapsed = 0.0
        batch = 192
        max_steps = 145 * math.ceil(n / batch)
        step = 0
        while step < max_steps and elapsed < budget:
            for ids in torch.randperm(n, device=device).split(batch):
                progress = min(1.0, max(elapsed / budget, step / max_steps))
                warmup = min(1.0, (step + 1) / 350)
                lr = 0.0021 * warmup * (0.02 + 0.98 * (1 + math.cos(math.pi * progress)) / 2)
                optimizer.param_groups[0]["lr"] = lr
                x = self._augment(features[ids])
                y = labels[ids]
                mix = float(rng.beta(0.38, 0.38)) if rng.random() < 0.5 else 1.0
                mix = max(mix, 1 - mix)
                if mix < 0.999:
                    x = torch.lerp(x.roll(1, 0), x, mix)
                else:
                    mix = 1.0
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(x.contiguous(memory_format=torch.channels_last))
                logp = logits.float().log_softmax(1)
                other = y.roll(1)
                loss = -mix * weights[y] * logp.gather(1, y[:, None]).flatten()
                loss -= (1 - mix) * weights[other] * logp.gather(1, other[:, None]).flatten()
                loss = 0.98 * loss.mean() - 0.02 * logp.mean()
                loss.backward()
                optimizer.step()
                step += 1
                if step % 5 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(ema, params, max(0.012, 5 / (step + 5)))
                if step % 10 == 0 or step == 1:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                if elapsed >= budget or step >= max_steps:
                    break

        with torch.no_grad():
            if step >= 5:
                torch._foreach_copy_(params, ema)
            self.model.eval()
            norms = [m for m in self.model.modules() if isinstance(m, nn.BatchNorm2d)]
            for norm in norms:
                norm.train()
                norm.reset_running_stats()
                norm.momentum = None
            calibration = torch.randperm(n, device=device)[:min(n, 8192)]
            for ids in calibration.split(128):
                x = features[ids].float().contiguous(memory_format=torch.channels_last)
                self.model(x)
            self.model.eval()

        del features, ema, optimizer
        self._input = torch.zeros((1, 16000), dtype=torch.int16, device=device)
        self._view_t = self.t * torch.tensor([0.94, 1.06], device=device).view(2, 1, 1)
        self._view_f = self.f + torch.tensor([-0.018, 0.018], device=device).view(2, 1, 1)
        with torch.inference_mode():
            for _ in range(3):
                self._infer()
            torch.cuda.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._decision = self._infer()
        return self

    def _infer(self):
        x = self.front(self._input).half().float()
        extra = self._sample_grid(x.expand(2, -1, -1, -1), self._view_t, self._view_f)
        views = torch.cat((x, extra), 0).contiguous(memory_format=torch.channels_last)
        scores = self.model(views)
        return (2 * scores[0] + scores[1] + scores[2]).argmax().view(1)

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            pcm = torch.as_tensor(np.ascontiguousarray(X[start:start + 256]),
                                  device=self._input.device)
            labels = torch.empty(len(pcm), dtype=torch.long, device=pcm.device)
            for i in range(len(pcm)):
                self._input.copy_(pcm[i:i + 1])
                self._graph.replay()
                labels[i:i + 1].copy_(self._decision)
            result[start:start + len(pcm)] = labels.cpu().numpy()
        return result
