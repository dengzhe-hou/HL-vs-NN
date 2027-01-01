import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _TerrainNet(nn.Module):
    def __init__(self, knots, width, key_dim):
        super().__init__()
        self.register_buffer("left", knots[:, :-1].contiguous())
        self.register_buffer(
            "scale", (knots[:, 1:] - knots[:, :-1]).clamp_min(0.025).reciprocal()
        )
        n_numeric, n_bins = self.left.shape
        self.numeric = nn.Linear(n_numeric * n_bins + n_numeric, width)
        self.land = nn.Linear(44, width, bias=False)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width * 2),
                nn.SiLU(),
                nn.Dropout(0.11),
                nn.Linear(width * 2, width),
            )
            for _ in range(2)
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 7)
        self.key = nn.Linear(width, key_dim)
        self.gate = nn.Linear(width, 1)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(0.12)))
        self.log_prior = nn.Parameter(torch.tensor(math.log(0.18)))
        self.n_numeric = n_numeric

    def encode(self, x):
        z = x[:, : self.n_numeric]
        bins = ((z.unsqueeze(-1) - self.left) * self.scale).clamp(0, 1)
        h = self.numeric(torch.cat((z, bins.flatten(1)), dim=1))
        h = h + self.land(x[:, self.n_numeric :])
        for block in self.blocks:
            h = h + block(h)
        h = self.norm(h)
        return self.head(h), F.normalize(self.key(h), dim=-1), self.gate(h)

    def combine(self, logits, gate, similarity, neighbor_labels):
        temperature = self.log_temperature.exp().clamp(0.015, 0.6)
        weights = F.softmax(similarity / temperature, dim=1)
        votes = (weights.unsqueeze(-1) * neighbor_labels).sum(dim=1)
        prior = self.log_prior.exp().clamp(0.02, 1.0)
        local = (votes + prior * logits.softmax(1)) / (1.0 + prior)
        mix = 0.95 * gate.sigmoid()
        return mix * local + (1.0 - mix) * logits.softmax(1)


class Classifier:
    @staticmethod
    def _raw(a):
        elevation, aspect, slope, water, vertical, road, am, noon, pm, fire = a[:, :10].T
        angle = aspect * (math.pi / 180.0)
        tilt = slope * (math.pi / 180.0)
        east = angle.sin()
        north = angle.cos()
        return torch.stack(
            (
                elevation, aspect, slope, water, vertical, road, am, noon, pm, fire,
                east, north, tilt.sin() * east, tilt.sin() * north,
                elevation - vertical, torch.hypot(water, vertical),
                torch.atan2(vertical, water + 1.0),
                road - fire, torch.minimum(road, fire), (road + fire) * 0.5,
                am - pm, noon - (am + pm) * 0.5,
            ),
            dim=1,
        )

    def _features(self, a):
        numeric = ((self._raw(a) - self.center) / self.spread).clamp(-8, 8)
        return torch.cat((numeric, a[:, 10:54]), dim=1)

    @staticmethod
    @torch.no_grad()
    def _bank(model, x):
        model.eval()
        return torch.cat([model.encode(part)[1] for part in x.split(512)])

    @staticmethod
    @torch.no_grad()
    def _candidates(bank, count):
        chunks = []
        for start in range(0, len(bank), 256):
            keys = bank[start : start + 256]
            sim = keys @ bank.T
            rows = torch.arange(len(keys), device=bank.device)
            sim[rows, rows + start] = -2
            chunks.append(sim.topk(count, dim=1).indices)
        return torch.cat(chunks)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False

        a = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device, dtype=torch.float32)
        y = torch.as_tensor(np.ascontiguousarray(y_train), device=self.device, dtype=torch.long)
        raw = self._raw(a)
        self.center = raw.mean(0)
        self.spread = raw.std(0, unbiased=False).clamp_min(1e-4)
        x = self._features(a)
        self.labels = F.one_hot(y, 7).float()
        self.members = []
        n_numeric = raw.shape[1]
        count = min(64, len(y) - 1)
        for member, n_bins in enumerate((24, 40, 16, 32, 48, 20, 36, 28)):
            if self.members and time.monotonic() - start > 3870:
                break
            torch.manual_seed(int(seed) + 193 * member)
            levels = torch.linspace(0, 1, n_bins + 1, device=self.device)
            knots = torch.quantile(x[:, :n_numeric], levels, dim=0).T
            model = _TerrainNet(knots, (160, 192, 128)[member % 3], 48).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.015)
            epochs = (112, 136, 96, 124)[member % 4]
            batch_size = 192
            bank = None
            for epoch in range(epochs):
                if epoch >= 5 and (epoch - 5) % 2 == 0 and count:
                    bank = self._bank(model, x)
                    neighbors = self._candidates(bank, count)
                model.train()
                rate = 0.00125 * min(1.0, (epoch + 1) / 4.0)
                rate *= 0.06 + 0.94 * (1 + math.cos(math.pi * epoch / epochs)) / 2
                for group in opt.param_groups:
                    group["lr"] = rate
                for idx in torch.randperm(len(y), device=self.device).split(batch_size):
                    logits, keys, gate = model.encode(x[idx])
                    loss = F.cross_entropy(logits, y[idx], label_smoothing=0.035)
                    if bank is not None:
                        ids = neighbors[idx]
                        sim = (keys.unsqueeze(1) * bank[ids]).sum(-1)
                        sim = sim.masked_fill(torch.rand_like(sim) < 0.12, -3.0)
                        pred = model.combine(logits, gate, sim, self.labels[ids])
                        selected = pred.gather(1, y[idx, None]).clamp_min(1e-9)
                        loss = 0.38 * loss - 0.62 * selected.log().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() - start > 4110:
                    break
            if epoch >= 16 or not self.members:
                self.members.append((model.eval(), self._bank(model, x)))
        self.count = min(64, len(y))
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        outputs = []
        for start in range(0, len(X), 32):
            part = np.ascontiguousarray(X[start : start + 32])
            a = torch.as_tensor(part, device=self.device, dtype=torch.float32)
            size = len(a)
            if size < 32:
                a = torch.cat((a, a[-1:].expand(32 - size, -1)), dim=0)
            x = self._features(a)
            total = x.new_zeros((32, 7))
            for model, bank in self.members:
                logits, keys, gate = model.encode(x)
                sim, ids = (keys @ bank.T).topk(self.count, dim=1)
                total.add_(model.combine(logits, gate, sim, self.labels[ids]))
            outputs.append(total[:size].argmax(1).cpu().numpy())
        return np.concatenate(outputs)
