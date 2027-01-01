import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _terrain(x):
    elevation, aspect, slope, water, vertical, road, h9, h12, h15, fire = x[:, :10].T
    angle = aspect * (math.pi / 180.0)
    grade = slope * (math.pi / 180.0)
    east = angle.sin()
    north = angle.cos()
    extra = torch.stack(
        (
            east, north, east * grade.sin(), north * grade.sin(),
            elevation - vertical, torch.hypot(water, vertical),
            torch.atan2(vertical, water + 1.0),
            road + fire, road - fire, torch.minimum(road, fire),
            road + water, fire + water,
            h9 - h15, h12 - (h9 + h15) * 0.5,
        ),
        dim=1,
    )
    return torch.cat((x[:, :10], extra), dim=1)


class _TerrainNet(nn.Module):
    def __init__(self, knots, mean, scale, width, retrieval):
        super().__init__()
        self.register_buffer("lower", knots[:, :-1].contiguous())
        self.register_buffer("inv_gap", (knots[:, 1:] - knots[:, :-1]).clamp_min(1e-4).reciprocal())
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        d = mean.numel()
        self.retrieval = retrieval
        self.piece_weight = nn.Parameter(torch.empty(d, knots.shape[1] - 1, 12))
        nn.init.normal_(self.piece_weight, std=0.12)
        self.stem = nn.Linear(d * 13 + 44, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                          nn.SiLU(), nn.Dropout(0.12),
                          nn.Linear(width * 2, width), nn.Dropout(0.06))
            for _ in range(2)
        ])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 7)
        if retrieval:
            self.key = nn.Linear(width, 48)
            self.metric = nn.Parameter(torch.full((10,), -0.7))
            self.category_metric = nn.Parameter(torch.tensor([0.0, -0.6]))
            self.temperature = nn.Parameter(torch.tensor(2.0))
            self.gate = nn.Linear(width, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, -0.5)

    def encode(self, x, indicators):
        z = ((x - self.mean) / self.scale).clamp(-7, 7)
        pieces = ((x.unsqueeze(-1) - self.lower) * self.inv_gap).clamp(0, 1) - 0.5
        embedded = torch.bmm(pieces.transpose(0, 1), self.piece_weight)
        h = self.stem(torch.cat((embedded.transpose(0, 1).flatten(1), z, indicators), dim=1))
        for block in self.blocks:
            h = h + block(h)
        h = self.norm(h)
        if not self.retrieval:
            return h, None
        category_scale = F.softplus(self.category_metric)
        k = torch.cat((
            F.normalize(self.key(h), dim=1, eps=1e-6) * 2.5,
            z[:, :10] * F.softplus(self.metric),
            indicators[:, :4] * category_scale[0],
            indicators[:, 4:] * category_scale[1],
        ), dim=1)
        return h, k

    def classify(self, h, k, bank, squared, labels, exclude=None):
        logits = self.head(h)
        if not self.retrieval:
            return logits
        distances = squared.unsqueeze(0) - 2.0 * (k @ bank.T)
        if exclude is not None:
            distances.scatter_(1, exclude.unsqueeze(1), float("inf"))
        count = min(48, len(bank) - int(exclude is not None))
        if count == 0:
            return logits
        nearest, indices = distances.topk(count, largest=False)
        weights = F.softmax(-nearest * self.temperature.exp().clamp(max=16), dim=1)
        votes = (weights.unsqueeze(2) * labels[indices]).sum(1)
        gate = self.gate(h).sigmoid()
        probs = (1.0 - gate) * logits.softmax(1) + gate * votes
        return probs.clamp_min(1e-12).log()


class Classifier:
    @torch.no_grad()
    def _bank(self, model, x, c):
        model.eval()
        bank = torch.cat([model.encode(x[i:i + 512], c[i:i + 512])[1]
                          for i in range(0, len(x), 512)])
        return bank, bank.square().sum(1)

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        raw = torch.as_tensor(np.ascontiguousarray(X_train), dtype=torch.float32,
                              device=self.device)
        y = torch.as_tensor(np.ascontiguousarray(y_train), dtype=torch.long,
                            device=self.device)
        self.labels = F.one_hot(y, num_classes=7).float()
        x = _terrain(raw).contiguous()
        c = raw[:, 10:].contiguous()
        mean = x.mean(0)
        scale = x.std(0, unbiased=False).clamp_min(1e-3)
        self.members = []
        for member, bins in enumerate((24, 32, 48, 20, 40, 64)):
            torch.manual_seed(int(seed) + 1009 * member)
            levels = torch.linspace(0.0, 1.0, bins + 1, device=self.device)
            knots = torch.quantile(x, levels, dim=0).T.contiguous()
            model = _TerrainNet(knots, mean, scale, 192, member % 3 != 2).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.015)
            bank = squared = None
            epochs = 90 if model.retrieval else 75
            for epoch in range(epochs):
                lr = 0.0015 * min(1.0, (epoch + 1) / 4.0)
                lr *= 0.06 + 0.94 * (1.0 + math.cos(math.pi * epoch / epochs)) * 0.5
                for group in opt.param_groups:
                    group["lr"] = lr
                use_bank = model.retrieval and epoch >= 4
                if use_bank:
                    bank, squared = self._bank(model, x, c)
                model.train()
                for ids in torch.randperm(len(y), device=self.device).split(256):
                    h, k = model.encode(x[ids], c[ids])
                    if use_bank:
                        logits = model.classify(h, k, bank, squared, self.labels, ids)
                        loss = F.cross_entropy(logits, y[ids], label_smoothing=0.012)
                        loss = loss + 0.2 * F.cross_entropy(model.head(h), y[ids],
                                                             label_smoothing=0.025)
                    else:
                        loss = F.cross_entropy(model.head(h), y[ids], label_smoothing=0.025)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                    opt.step()
            model.eval()
            if model.retrieval:
                bank, squared = self._bank(model, x, c)
            self.members.append((model, bank, squared))
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 64):
            values = np.ascontiguousarray(X[start:start + 64], dtype=np.float32)
            size = len(values)
            raw = torch.zeros((64, 54), dtype=torch.float32, device=self.device)
            raw[:size].copy_(torch.from_numpy(values))
            x = _terrain(raw).contiguous()
            c = raw[:, 10:].contiguous()
            probs = torch.zeros((64, 7), device=self.device)
            for model, bank, squared in self.members:
                h, k = model.encode(x, c)
                probs.add_(model.classify(h, k, bank, squared, self.labels).softmax(1))
            result[start:start + size] = probs[:size].argmax(1).cpu().numpy()
        return result
