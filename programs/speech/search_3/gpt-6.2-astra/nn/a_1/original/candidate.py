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
        self.register_buffer("basis", (window[:, None] * basis).contiguous())
        edges = 700 * torch.expm1(torch.linspace(
            math.log1p(35 / 700), math.log1p(7900 / 700), 82
        ))
        hz = torch.arange(257)[:, None] * 31.25
        left = (hz - edges[:-2]) / (edges[1:-1] - edges[:-2])
        right = (edges[2:] - hz) / (edges[2:] - edges[1:-1])
        self.register_buffer("mel", torch.minimum(left, right).clamp_min_(0))

    def forward(self, pcm):
        x = pcm.float().mul_(1 / 32768)
        x = x - 0.97 * F.pad(x[:, :-1], (1, 0))
        frames = F.pad(x, (200, 200)).unfold(1, 400, 160)
        real, imag = (frames.contiguous() @ self.basis).chunk(2, dim=-1)
        power = (real.square() + imag.square()) @ self.mel
        spec = power.clamp_min_(1e-9).log_()
        spec = spec - spec.amax(dim=(1, 2), keepdim=True)
        return spec.clamp_min_(-16).add_(8).mul_(0.22).transpose(1, 2)


class _Block(nn.Module):
    def __init__(self, inputs, outputs, stride, gated):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False),
            nn.BatchNorm2d(outputs),
        )
        if inputs == outputs and stride == 1:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(inputs, outputs, 1, stride, bias=False),
                nn.BatchNorm2d(outputs),
            )
        self.gate = None
        if gated:
            hidden = max(16, outputs // 4)
            self.gate = nn.Sequential(
                nn.Linear(outputs, hidden), nn.SiLU(),
                nn.Linear(hidden, outputs), nn.Sigmoid(),
            )

    def forward(self, x):
        h = self.main(x)
        if self.gate is not None:
            h = h * self.gate(h.mean(dim=(2, 3)))[:, :, None, None]
        return F.relu(h + self.skip(x), inplace=True)


class _SpeechNet(nn.Module):
    def __init__(self, variant):
        super().__init__()
        first_stride = (2, 1) if variant == 0 else (1, 2)
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 5, 2, 2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            _Block(32, 48, first_stride, False),
            _Block(48, 48, 1, False),
            _Block(48, 80, 2, False),
            _Block(80, 80, 1, variant == 1),
            _Block(80, 128, 2, False),
            _Block(128, 128, 1, True),
            _Block(128, 160, 1, True),
        )
        self.head = nn.Sequential(
            nn.Linear(800, 256, bias=False),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.17),
            nn.Linear(256, 35),
        )

    def forward(self, x):
        h = self.body(x)
        regions = F.adaptive_avg_pool2d(h, (2, 2)).flatten(1)
        peaks = h.amax(dim=3).mean(dim=2)
        return self.head(torch.cat((regions, peaks), dim=1))


class Classifier:
    def _augment(self, features):
        n = features.shape[0]
        device = features.device
        r = torch.rand(n, 12, 1, 1, device=device)
        t = self.times * (0.79 + 0.45 * r[:, 0]) + 0.30 * (r[:, 1] - 0.5)
        f = self.freqs * (0.91 + 0.18 * r[:, 2]) + 0.105 * (r[:, 3] - 0.5)
        f = f + (1 - self.freqs.square()) * (r[:, 4] - 0.5) * 0.055
        grid = torch.stack(torch.broadcast_tensors(t, f), dim=-1)
        x = F.grid_sample(features.float(), grid, padding_mode="border", align_corners=True)
        floor = -1.76 + 1.45 * r[:, 5:6].square()
        floor = floor + (r[:, 6:7] - 0.5) * self.freqs * 0.4
        x = torch.maximum(x, floor)
        x = x * (0.85 + 0.3 * r[:, 7:8]) + (r[:, 8:9] - 0.5) * 0.32
        x = x + (r[:, 9:10] - 0.5) * self.freqs * 0.72
        masks = torch.rand(n, 8, 1, 1, device=device)
        mask = torch.zeros((n, 80, 101), device=device, dtype=torch.bool)
        for i, axis, limit in ((0, self.freqs, 0.22), (2, self.times, 0.26),
                               (4, self.freqs, 0.12), (6, self.times, 0.18)):
            width = masks[:, i] * limit
            start = masks[:, i + 1] * (2 - width) - 1
            mask |= (axis >= start) & (axis < start + width)
        return x.masked_fill_(mask.unsqueeze(1), 0)

    def _train_member(self, model, features, labels, weights, rng, deadline):
        n = len(labels)
        batch = 192
        max_steps = math.ceil(n / batch) * 112
        params = list(model.parameters())
        average = [p.detach().clone() for p in params]
        opt = torch.optim.AdamW(params, lr=0.0022, weight_decay=0.013, fused=True)
        torch.cuda.synchronize()
        start = time.monotonic()
        duration = max(1.0, deadline - start)
        elapsed = 0.0
        step = 0
        model.train()
        while step < max_steps and elapsed < duration:
            for index in torch.randperm(n, device=labels.device).split(batch):
                progress = min(1.0, max(step / max_steps, elapsed / duration))
                warmup = min(1.0, (step + 1) / 180, 0.12 + progress / 0.035)
                cosine = (1 + math.cos(math.pi * progress)) * 0.5
                opt.param_groups[0]["lr"] = 0.0022 * warmup * (0.018 + 0.982 * cosine)
                x = self._augment(features[index])
                y = labels[index]
                mix = 1.0
                if rng.random() < 0.48:
                    fraction = float(rng.beta(0.35, 0.35))
                    mix = max(fraction, 1 - fraction)
                    x = torch.lerp(x.roll(1, dims=0), x, mix)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x.contiguous(memory_format=torch.channels_last))
                logp = F.log_softmax(logits.float(), dim=1)
                other = y.roll(1)
                loss = mix * weights[y] * logp.gather(1, y[:, None]).flatten()
                loss += (1 - mix) * weights[other] * logp.gather(1, other[:, None]).flatten()
                loss = -0.98 * loss.mean() - 0.02 * logp.mean()
                loss.backward()
                opt.step()
                step += 1
                if step % 4 == 0:
                    with torch.no_grad():
                        rate = max(0.014, 4 / (step + 4))
                        torch._foreach_lerp_(average, params, rate)
                if step % 8 == 0 or step == 1:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - start
                    if elapsed >= duration:
                        break
                if step >= max_steps:
                    break
        with torch.no_grad():
            if step >= 4:
                torch._foreach_copy_(params, average)
            # Estimate inference statistics using clean training utterances.
            selected = torch.randperm(n, device=labels.device)[:6144]
            norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
            for norm in norms:
                norm.reset_running_stats()
                norm.momentum = None
            for idx in selected.split(batch):
                x = features[idx].float().contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model(x)
        model.eval()

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        device = torch.device("cuda")
        capacity = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(36 * 1024**3, capacity - 4 * 1024**3) / capacity)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.front = _Frontend().to(device)
        self.times = torch.linspace(-1, 1, 101, device=device).view(1, 1, 101)
        self.freqs = torch.linspace(-1, 1, 80, device=device).view(1, 80, 1)
        labels = torch.as_tensor(y_train, dtype=torch.long, device=device)
        n = len(labels)
        features = torch.empty((n, 1, 80, 101), device=device, dtype=torch.float16)
        with torch.no_grad():
            for i in range(0, n, 256):
                pcm = torch.as_tensor(np.ascontiguousarray(X_train[i:i + 256]), device=device)
                features[i:i + len(pcm), 0].copy_(self.front(pcm))
        counts = torch.bincount(labels, minlength=35).float().clamp_min_(1)
        weights = counts.pow(-0.35)
        weights = weights / weights[labels].mean()
        torch.cuda.synchronize()
        ready = time.monotonic()
        finish = started + 4160
        midpoint = ready + 0.5 * (finish - ready)
        self.models = []
        for variant, deadline in enumerate((midpoint, finish)):
            model = _SpeechNet(variant).to(device=device, memory_format=torch.channels_last)
            self._train_member(model, features, labels, weights, rng, deadline)
            self.models.append(model)
        del features
        self._input = torch.zeros((1, 16000), dtype=torch.int16, device=device)
        # Keep the deployment batch identical for every utterance.
        t = self.times * torch.tensor([1.0, 0.96, 1.045], device=device).view(3, 1, 1)
        t = t + torch.tensor([0.0, -0.024, 0.024], device=device).view(3, 1, 1)
        f = self.freqs + torch.tensor([0.0, 0.012, -0.012], device=device).view(3, 1, 1)
        self._grid = torch.stack(torch.broadcast_tensors(t, f), dim=-1)
        with torch.inference_mode():
            for _ in range(3):
                self._infer_one()
            torch.cuda.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._decision = self._infer_one()
        return self

    def _infer_one(self):
        clean = self.front(self._input).half().float().unsqueeze(1)
        views = F.grid_sample(clean.expand(3, -1, -1, -1), self._grid,
                              align_corners=True, padding_mode="border")
        views = views.contiguous(memory_format=torch.channels_last)
        logits = self.models[0](views) + self.models[1](views)
        return (2 * logits[0] + logits[1] + logits[2]).argmax().view(1)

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
