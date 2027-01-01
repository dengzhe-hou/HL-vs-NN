import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _terrain_features(X):
    a = np.asarray(X, dtype=np.float32)
    elevation, aspect, slope, water, vertical, road, h9, h12, h15, fire = a[:, :10].T
    direction = aspect * np.float32(math.pi / 180.0)
    gradient = np.sin(slope * np.float32(math.pi / 180.0))
    east = np.sin(direction)
    north = np.cos(direction)
    horizontal = np.maximum(water, 1.0)
    return np.column_stack((
        elevation, slope, water, vertical, road, h9, h12, h15, fire,
        east, north, gradient * east, gradient * north,
        elevation - vertical, np.hypot(water, vertical),
        np.arctan2(vertical, horizontal),
        np.minimum(road, fire), road - fire, h9 - h15,
    )).astype(np.float32, copy=False)


class _Residual(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
        )

    def forward(self, x):
        return x + self.layers(x)


class _TerrainNet(nn.Module):
    def __init__(self, n_numeric, bins, width, dropout):
        super().__init__()
        self.input = nn.Linear(n_numeric * (bins + 1) + 44, width)
        self.categories = nn.Linear(44, width, bias=False)
        self.encoder = _Residual(width, dropout)
        self.key = nn.Linear(width, 64)
        self.body = nn.Sequential(
            _Residual(width, dropout),
            _Residual(width, dropout),
            nn.LayerNorm(width),
        )
        self.head = nn.Linear(width, 7)
        self.neighbor_value = nn.Embedding(7, width)
        self.difference = nn.Sequential(
            nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.context = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))
        self.log_scale = nn.Parameter(torch.tensor(3.5))

    def encode(self, x):
        h = self.encoder(self.input(x) + self.categories(x[:, -44:]))
        return h, F.normalize(self.key(h), dim=1, eps=1e-6)

    def classify(self, h, q, keys, labels, exclude=None):
        similarity = q @ keys.T
        if exclude is not None:
            similarity.scatter_(1, exclude[:, None], -2.0)
        k = min(48, keys.shape[0] - int(exclude is not None))
        sim, idx = similarity.topk(k, dim=1)
        weight = (sim * self.log_scale.clamp(2.0, 5.0).exp()).softmax(1)
        values = self.neighbor_value(labels[idx]) + self.difference(q[:, None] - keys[idx])
        context = (weight[:, :, None] * values).sum(1)
        direct = self.head(self.body(h))
        return direct + self.context(context), direct


class Classifier:
    def __init__(self):
        self.members = []

    def _transform(self, numeric, indicators, spec):
        center, scale, left, inv_width = spec
        linear = ((numeric - center) / scale).clamp(-6, 6)
        piecewise = ((numeric[:, :, None] - left) * inv_width).clamp(0, 1)
        return torch.cat((linear, piecewise.flatten(1), indicators), dim=1)

    @torch.no_grad()
    def _keys(self, model, x):
        return torch.cat([model.encode(chunk)[1] for chunk in x.split(512)])

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(int(seed))
        numeric_np = _terrain_features(X_train)
        numeric = torch.as_tensor(numeric_np, device=self.device)
        indicators = torch.as_tensor(
            np.ascontiguousarray(np.asarray(X_train)[:, 10:]), device=self.device,
            dtype=torch.float32,
        )
        self.labels = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
        center = numeric.mean(0)
        scale = numeric.std(0, unbiased=False).clamp_min(1e-5)
        self.members = []
        for member, bins in enumerate((24, 40, 16, 32, 48)):
            if self.members and time.monotonic() - start > 3850:
                break
            torch.manual_seed(int(seed) + 1009 * member)
            edges = np.quantile(
                numeric_np, np.linspace(0, 1, bins + 1), axis=0,
            ).T.astype(np.float32)
            left = torch.tensor(edges[:, :-1].copy(), device=self.device)
            widths = torch.tensor(np.diff(edges, axis=1).copy(), device=self.device)
            spec = (center, scale, left, widths.clamp_min(1e-5).reciprocal())
            x = self._transform(numeric, indicators, spec)
            width = (192, 192, 256, 224, 192)[member]
            model = _TerrainNet(numeric.shape[1], bins, width, 0.16).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.015)
            epochs = (95, 100, 105, 95, 100)[member]
            averaged = None
            snapshots = 0
            for epoch in range(epochs):
                model.eval()
                bank = self._keys(model, x)
                model.train()
                progress = epoch / max(epochs - 1, 1)
                lr = 0.0012 * min((epoch + 1) / 4.0, 1.0)
                lr *= 0.07 + 0.93 * (1 + math.cos(math.pi * progress)) / 2
                for group in opt.param_groups:
                    group["lr"] = lr
                for idx in torch.randperm(len(x), device=self.device).split(192):
                    h, q = model.encode(x[idx])
                    logits, direct = model.classify(h, q, bank, self.labels, idx)
                    loss = F.cross_entropy(logits, self.labels[idx], label_smoothing=0.035)
                    loss = loss + 0.25 * F.cross_entropy(
                        direct, self.labels[idx], label_smoothing=0.05,
                    )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()
                    bank.index_copy_(0, idx, q.detach())
                if progress >= 0.65 and (epoch % 4 == 0 or epoch == epochs - 1):
                    with torch.no_grad():
                        snapshots += 1
                        if averaged is None:
                            averaged = [p.detach().clone() for p in model.parameters()]
                        else:
                            for avg, p in zip(averaged, model.parameters()):
                                avg.lerp_(p, 1.0 / snapshots)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() - start > 4080:
                    break
            if averaged is not None:
                with torch.no_grad():
                    for p, avg in zip(model.parameters(), averaged):
                        p.copy_(avg)
            model.eval()
            self.members.append((model, spec, self._keys(model, x)))
        return self

    @torch.inference_mode()
    def predict(self, X):
        a = np.asarray(X, dtype=np.float32)
        result = np.empty(len(a), dtype=np.int64)
        batch = 32
        for start in range(0, len(a), batch):
            rows = a[start:start + batch]
            n = len(rows)
            block = np.empty((batch, 54), dtype=np.float32)
            block[:n] = rows
            block[n:] = rows[-1]
            numeric = torch.as_tensor(_terrain_features(block), device=self.device)
            indicators = torch.as_tensor(block[:, 10:].copy(), device=self.device)
            total = torch.zeros((batch, 7), device=self.device)
            for model, spec, bank in self.members:
                h, q = model.encode(self._transform(numeric, indicators, spec))
                logits, direct = model.classify(h, q, bank, self.labels)
                total.add_((0.92 * logits + 0.08 * direct).softmax(1))
            result[start:start + n] = total[:n].argmax(1).cpu().numpy()
        return result
