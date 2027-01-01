import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _TerrainFeatures:
    def _numeric(self, x):
        elevation, aspect, slope, water, vertical, road, morning, noon, evening, fire = x[:, :10].unbind(1)
        azimuth = torch.deg2rad(aspect)
        tilt = torch.deg2rad(slope)
        east = azimuth.sin()
        north = azimuth.cos()
        return torch.stack((
            elevation, aspect, slope, water, vertical, road, morning, noon,
            evening, fire, east, north, east * tilt.sin(), north * tilt.sin(),
            elevation - vertical, torch.hypot(water, vertical),
            torch.atan2(vertical, water + 1.0), road - fire,
            morning - evening,
        ), dim=1)

    def fit(self, x, bins):
        z = self._numeric(x)
        self.mean = z.mean(0)
        self.scale = z.std(0, unbiased=False).clamp_min(1e-5)
        q = torch.linspace(0.0, 1.0, bins + 1, device=x.device)
        edges = torch.quantile(z, q, dim=0).T.contiguous()
        self.lower = edges[:, :-1].contiguous()
        self.width = (edges[:, 1:] - self.lower).clamp_min(
            self.scale[:, None] * 0.0001
        )
        return self

    def __call__(self, x):
        z = self._numeric(x)
        linear = ((z - self.mean) / self.scale).clamp(-7.0, 7.0)
        ramps = ((z[:, :, None] - self.lower) / self.width).clamp_(0, 1)
        return torch.cat((linear, ramps.flatten(1), x[:, 10:54] * 2.0), dim=1)


class _Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, width * 2)
        self.down = nn.Linear(width * 2, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.down(self.drop(F.silu(self.up(self.norm(x)))))


class _TerrainNet(nn.Module):
    def __init__(self, inputs, width, dropout):
        super().__init__()
        self.input = nn.Linear(inputs, width)
        self.encoder = _Block(width, dropout)
        self.key = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48))
        self.decoder = nn.Sequential(
            _Block(width, dropout), _Block(width, dropout),
            nn.LayerNorm(width), nn.Linear(width, 7)
        )
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        self.log_label_weight = nn.Parameter(torch.tensor(0.0))

    def encode(self, x):
        hidden = self.encoder(self.input(x))
        return hidden, F.normalize(self.key(hidden), dim=-1)

    def combine(self, hidden, key, neighbor_keys, neighbor_labels):
        distance = (key[:, None, :] - neighbor_keys).square().sum(-1)
        scores = -self.log_scale.exp().clamp(max=160.0) * distance
        weights = scores.softmax(dim=1)
        votes = (weights[:, :, None] * neighbor_labels).sum(dim=1)
        logits = self.decoder(hidden)
        return logits + self.log_label_weight.exp().clamp(max=3.0) * (votes + 0.015).log()


class Classifier:
    def _bank(self, model, x):
        with torch.no_grad():
            model.eval()
            return torch.cat([model.encode(part)[1] for part in x.split(1024)])

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(int(seed))
        raw = torch.as_tensor(np.ascontiguousarray(X_train), dtype=torch.float32,
                              device=self.device)
        y = torch.as_tensor(np.ascontiguousarray(y_train), dtype=torch.long,
                            device=self.device)
        self.labels = F.one_hot(y, num_classes=7).float()
        self.members = []
        self.feature_maps = {}
        n = len(y)
        for member, bins in enumerate((24, 48, 16, 32, 24, 48, 16, 32)):
            if member and time.monotonic() - started > 3950:
                break
            torch.manual_seed(int(seed) + 1031 * member)
            if bins not in self.feature_maps:
                self.feature_maps[bins] = _TerrainFeatures().fit(raw, bins)
            x = self.feature_maps[bins](raw)
            model = _TerrainNet(x.shape[1], (160, 192)[member % 2],
                                (0.12, 0.18, 0.15)[member % 3]).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001,
                                    weight_decay=0.012)
            epochs = (72, 84, 64, 76)[member % 4]
            k = min((32, 48, 24, 40)[member % 4], n - 1)
            snapshots = []
            for epoch in range(epochs):
                bank = self._bank(model, x)
                model.train()
                phase = max(0.0, (epoch - 3) / (epochs - 4))
                lr = 0.0012 * min(1.0, (epoch + 1) / 4.0) * (
                    0.08 + 0.92 * (1 + math.cos(math.pi * phase)) / 2
                )
                for group in opt.param_groups:
                    group["lr"] = lr
                for ids in torch.randperm(n, device=self.device).split(192):
                    h, key = model.encode(x[ids])
                    with torch.no_grad():
                        similarity = key.detach() @ bank.T
                        similarity.scatter_(1, ids[:, None], -float("inf"))
                        near = similarity.topk(k, sorted=False).indices
                    logits = model.combine(h, key, bank[near], self.labels[near])
                    loss = F.cross_entropy(logits, y[ids], label_smoothing=0.025)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                if epoch in (epochs * 3 // 4, epochs * 7 // 8, epochs - 1):
                    snapshots.append([p.detach().clone() for p in model.parameters()])
                if time.monotonic() - started > 4030:
                    break
            if snapshots:
                with torch.no_grad():
                    for p, copies in zip(model.parameters(), zip(*snapshots)):
                        p.copy_(torch.stack(copies).mean(0))
            bank = self._bank(model, x)
            self.members.append((bins, model, bank, k))
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        size = 32
        for start in range(0, len(X), size):
            part = np.ascontiguousarray(X[start:start + size])
            count = len(part)
            raw = torch.as_tensor(part, dtype=torch.float32, device=self.device)
            if count < size:
                raw = torch.cat((raw, raw[-1:].expand(size - count, -1)), dim=0)
            features = {b: transform(raw) for b, transform in self.feature_maps.items()}
            probs = torch.zeros(size, 7, device=self.device)
            for bins, model, bank, k in self.members:
                hidden, key = model.encode(features[bins])
                near = (key @ bank.T).topk(k, sorted=True).indices
                logits = model.combine(hidden, key, bank[near], self.labels[near])
                probs.add_(logits.softmax(dim=1))
            result[start:start + count] = probs[:count].argmax(dim=1).cpu().numpy()
        return result
