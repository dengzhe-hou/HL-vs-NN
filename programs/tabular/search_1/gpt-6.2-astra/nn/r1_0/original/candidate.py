import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _TerrainNet(nn.Module):
    def __init__(self, n_features, n_numeric, width, dropout):
        super().__init__()
        self.n_numeric = n_numeric
        self.numeric_projection = nn.Linear(n_numeric * 16, width, bias=False)
        self.input_projection = nn.Linear(n_features, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width * 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(width * 2, width),
            )
            for _ in range(3)
        ])
        self.key_hidden = nn.Linear(n_features, 96)
        self.key_numeric = nn.Linear(n_numeric * 16, 96, bias=False)
        self.key_output = nn.Linear(96, 24)
        self.raw_scale = nn.Parameter(torch.zeros(n_features))
        self.norm = nn.LayerNorm(width)
        self.classifier = nn.Linear(width, 7)
        self.local_weight = nn.Linear(width, 1)
        self.temperature = nn.Linear(width, 1)
        nn.init.zeros_(self.local_weight.weight)
        nn.init.constant_(self.local_weight.bias, -0.5)
        nn.init.zeros_(self.temperature.weight)
        nn.init.zeros_(self.temperature.bias)

    def encode_key(self, x, bins, metric):
        hidden = F.silu(self.key_hidden(x) + self.key_numeric(bins))
        learned = self.key_output(hidden)
        scale = torch.exp(self.raw_scale.clamp(-2.0, 2.0))
        return torch.cat((learned * 0.35, metric * scale), dim=1)

    def forward(self, x, bins, metric, bank, norms, labels, exclude=None):
        keys = self.encode_key(x, bins, metric)
        with torch.no_grad():
            scores = 2.0 * (keys @ bank.T) - norms
            if exclude is not None:
                scores.scatter_(1, exclude[:, None], -torch.inf)
            neighbors = scores.topk(min(48, bank.shape[0] - int(exclude is not None)),
                                    dim=1).indices

        h = self.input_projection(x) + self.numeric_projection(bins)
        for block in self.blocks:
            h = h + block(h)
        h = self.norm(h)
        logits = self.classifier(h)

        distances = (keys[:, None] - bank[neighbors]).square().sum(-1)
        bandwidth = 0.15 + 2.0 * torch.sigmoid(self.temperature(h))
        relative = distances - distances[:, :1]
        weights = torch.softmax(-relative / bandwidth, dim=1)
        local = (weights[:, :, None] * labels[neighbors]).sum(1)
        strength = 2.0 * torch.sigmoid(self.local_weight(h))
        return logits + strength * (local + 0.015).log()


class Classifier:
    @staticmethod
    def _array(x):
        return np.ascontiguousarray(x, dtype=np.float32)

    def _columns(self, a):
        elev, aspect, slope, water, vertical, road, morning, noon, evening, fire = a[:, :10].T
        angle = aspect * (math.pi / 180.0)
        tilt = slope * (math.pi / 180.0)
        north = torch.cos(angle)
        east = torch.sin(angle)
        extras = (
            north, east, north * torch.sin(tilt), east * torch.sin(tilt),
            torch.log1p(water.clamp_min(0)), torch.asinh(vertical / 25),
            torch.log1p(road.clamp_min(0)), torch.log1p(fire.clamp_min(0)),
            elev - vertical, torch.hypot(water, vertical),
            road + fire, road - fire, road + water, fire + water,
            morning - evening, (morning + noon + evening) / 3,
        )
        return torch.cat((a[:, :10], torch.stack(extras, dim=1)), dim=1)

    def _prepare(self, a):
        numeric = self._columns(a)
        z = ((numeric - self.mean) / self.std).clamp(-6, 6)
        x = torch.cat((z, a[:, 10:]), dim=1)
        bins = ((numeric[:, :, None] - self.left) * self.inv_width).clamp(0, 1)
        bins = (bins - 0.5).flatten(1)
        metric = x * self.metric_weights
        return x, bins, metric

    @staticmethod
    @torch.no_grad()
    def _bank(model, x, bins, metric):
        bank = torch.cat([
            model.encode_key(x[i:i + 512], bins[i:i + 512], metric[i:i + 512])
            for i in range(0, x.shape[0], 512)
        ])
        return bank, bank.square().sum(1)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        a = torch.as_tensor(self._array(X_train), device=self.device)
        y = torch.as_tensor(np.ascontiguousarray(y_train), device=self.device,
                            dtype=torch.long)
        self.labels = F.one_hot(y, 7).float()
        numeric = self._columns(a)
        self.mean = numeric.mean(0)
        self.std = numeric.std(0, unbiased=False).clamp_min(1e-4)
        cuts = torch.quantile(numeric, torch.linspace(0, 1, 17, device=self.device),
                              dim=0).T.contiguous()
        self.left = cuts[:, :-1]
        self.inv_width = (cuts[:, 1:] - self.left).clamp_min(1e-4).reciprocal()
        self.metric_weights = a.new_tensor(
            [1.65, 0, 0.28, 0.7, 0.45, 1.2, 0.2, 0.28, 0.2, 1.2,
             0.24, 0.24, 0.2, 0.2, 0.2, 0.18, 0.18, 0.18, 0.55, 0.18,
             0.14, 0.14, 0.08, 0.08, 0.1, 0.1] + [1.7] * 4 + [1.05] * 40
        )
        x, bins, metric = self._prepare(a)
        self.members = []
        configurations = [(192, 0.15, 100), (256, 0.19, 115),
                          (192, 0.12, 90), (224, 0.18, 105),
                          (256, 0.15, 100)]
        for member, (width, dropout, epochs) in enumerate(configurations):
            if member and time.monotonic() - started > 3980:
                break
            torch.manual_seed(int(seed) + 1709 * member)
            model = _TerrainNet(x.shape[1], numeric.shape[1], width, dropout).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.012)
            average = None
            count = 0
            for epoch in range(epochs):
                model.train()
                bank, norms = self._bank(model, x, bins, metric)
                phase = epoch / max(1, epochs - 1)
                lr = 0.0015 * min(1.0, (epoch + 1) / 4) * (
                    0.08 + 0.92 * (0.5 + 0.5 * math.cos(math.pi * phase)))
                for group in opt.param_groups:
                    group["lr"] = lr
                for ids in torch.randperm(len(y), device=self.device).split(256):
                    logits = model(x[ids], bins[ids], metric[ids], bank, norms,
                                   self.labels, ids)
                    loss = F.cross_entropy(logits, y[ids], label_smoothing=0.035)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                if phase >= 0.63 and epoch % 4 == 0:
                    with torch.no_grad():
                        count += 1
                        if average is None:
                            average = [p.detach().clone() for p in model.parameters()]
                        else:
                            for avg, p in zip(average, model.parameters()):
                                avg.lerp_(p.detach(), 1.0 / count)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() - started > 4110:
                    break
            with torch.no_grad():
                if average is not None:
                    for p, avg in zip(model.parameters(), average):
                        p.copy_(avg)
                model.eval()
                bank, norms = self._bank(model, x, bins, metric)
            self.members.append((model, bank, norms))
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 32):
            part = self._array(X[i:i + 32])
            size = len(part)
            if size < 32:
                padded = np.empty((32, 54), dtype=np.float32)
                padded[:size] = part
                padded[size:] = part[-1]
                part = padded
            a = torch.as_tensor(part, device=self.device)
            x, bins, metric = self._prepare(a)
            total = a.new_zeros((32, 7))
            for model, bank, norms in self.members:
                logits = model(x, bins, metric, bank, norms, self.labels)
                total.add_(logits.softmax(1))
            result[i:i + size] = total[:size].argmax(1).cpu().numpy()
        return result
