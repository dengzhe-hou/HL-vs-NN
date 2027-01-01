import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _terrain(x):
    elev, aspect, slope, water, rise, road, am, noon, pm, fire = x[:, :10].unbind(1)
    angle = torch.deg2rad(aspect)
    grade = torch.deg2rad(slope)
    return torch.stack((
        elev, aspect, slope, water, rise, road, am, noon, pm, fire,
        elev - rise, torch.hypot(water, rise), torch.atan2(rise, water + 15),
        angle.sin(), angle.cos(), grade.sin() * angle.sin(),
        grade.sin() * angle.cos(), am - pm, road - fire, road + fire,
        water + road, water - road, water + fire, water - fire,
        (road + 30).log() - (fire + 30).log(),
    ), dim=1)


def _geography(x, scales):
    elev, water, rise, road, fire = x[:, [0, 3, 4, 5, 9]].unbind(1)
    continuous = torch.stack((elev, road, fire, water, rise), 1) / scales
    return torch.cat((continuous, x[:, 10:14] * 100.0), 1)


class _ForestNet(nn.Module):
    def __init__(self, n_features, width, dropout):
        super().__init__()
        self.input = nn.Linear(n_features, width)
        self.residual = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(width * 2, width),
        )
        self.key = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64))
        self.pair = nn.Sequential(nn.Linear(64 + 12, 64), nn.SiLU(), nn.Linear(64, 1))
        self.delta = nn.Sequential(nn.Linear(64 + 12, 96), nn.SiLU(), nn.Linear(96, width))
        self.label = nn.Embedding(7, width)
        self.head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(2 * width, 7),
        )
        self.scale = nn.Parameter(torch.tensor(2.8))
        self.vote = nn.Parameter(torch.tensor(0.65))

    def encode(self, x):
        h = self.input(x)
        h = h + self.residual(h)
        return h, F.normalize(self.key(h), dim=1)

    def classify(self, h, q, keys, relative, labels, duplicates):
        diff = q[:, None] - keys
        pairs = torch.cat((diff * 4.0, relative), dim=2)
        penalty = diff.square().sum(2) * self.scale.clamp(0, 5).exp()
        attention = (self.pair(pairs).squeeze(2) - penalty).masked_fill(
            duplicates, -torch.inf
        ).softmax(1)
        values = self.label(labels) + self.delta(pairs)
        context = (F.dropout(attention, 0.1, self.training)[:, :, None] * values).sum(1)
        votes = (F.one_hot(labels, 7) * attention[:, :, None]).sum(1)
        return self.head(h + context) + self.vote * (votes + 0.012).log()


class Classifier:
    def _raw(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device, dtype=torch.float32)

    def _features(self, raw):
        numeric = _terrain(raw)
        linear = ((numeric - self.mean) / self.std).clamp(-10, 10)
        bins = ((numeric[:, :, None] - self.lower) * self.inverse).clamp(0, 1)
        soil = raw[:, 14:]
        zones = torch.stack([soil[:, a:b].sum(1) for a, b in (
            (0, 6), (6, 9), (9, 13), (13, 14), (14, 17), (17, 18),
            (18, 21), (21, 23), (23, 34), (34, 40),
        )], dim=1)
        return torch.cat((linear, bins.flatten(1), raw[:, 10:] * 3, zones * 2), 1)

    @staticmethod
    def _neighbors(query, bank, geo_idx, count, exclude=None):
        sim = query.detach() @ bank.T
        if exclude is not None:
            sim.scatter_(1, exclude[:, None], -torch.inf)
        learned = sim.topk(count, dim=1).indices
        repeated = (geo_idx[:, :, None] == learned[:, None, :]).any(2)
        return (torch.cat((learned, geo_idx), 1),
                torch.cat((torch.zeros_like(learned, dtype=torch.bool), repeated), 1))

    @staticmethod
    def _nearest_geo(geo, bank_geo, count, exclude=None):
        dist = torch.cdist(geo, bank_geo, compute_mode="donot_use_mm_for_euclid_dist")
        if exclude is not None:
            dist.scatter_(1, exclude[:, None], torch.inf)
        return dist.topk(count, dim=1, largest=False).indices

    @staticmethod
    def _relative(raw, other):
        delta = raw[:, None, :10] - other[:, :, :10]
        scale = delta.new_tensor([50, 60, 8, 100, 40, 100, 30, 30, 30, 100])
        aspect = (delta[:, :, 1:2] + 180).remainder(360) - 180
        delta = torch.cat((delta[:, :, :1], aspect, delta[:, :, 2:]), 2) / scale
        soil = (raw[:, None, 14:] * other[:, :, 14:]).sum(2, keepdim=True)
        wild = (raw[:, None, 10:14] * other[:, :, 10:14]).sum(2, keepdim=True)
        return torch.cat((delta.sign() * delta.abs().log1p(), soil, wild), 2)

    @staticmethod
    def _bank(model, x):
        return torch.cat([model.encode(part)[1] for part in x.split(1024)])

    def _score(self, model, x, raw, bank, bank_raw, bank_y, geo_idx, count):
        h, q = model.encode(x)
        idx, dup = self._neighbors(q, bank, geo_idx, count)
        return model.classify(h, q, bank[idx], self._relative(raw, bank_raw[idx]),
                              bank_y[idx], dup)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_float32_matmul_precision("highest")
        self.raw = self._raw(X_train)
        self.labels = torch.as_tensor(np.ascontiguousarray(y_train),
                                      dtype=torch.long, device=self.device)
        numeric = _terrain(self.raw)
        self.mean = numeric.mean(0)
        self.std = numeric.std(0, unbiased=False).clamp_min(1e-4)
        quantiles = torch.linspace(0, 1, 33, device=self.device)
        edges = torch.quantile(numeric, quantiles, dim=0).T
        self.lower = edges[:, :-1].contiguous()
        self.inverse = (edges[:, 1:] - self.lower).clamp_min(1e-4).reciprocal()
        features = self._features(self.raw)
        self.members = []
        configs = (
            (160, 24, 24, 0.11, (55, 110, 110, 150, 75)),
            (160, 32, 16, 0.12, (80, 95, 95, 240, 110)),
            (192, 20, 32, 0.10, (40, 140, 140, 125, 60)),
            (144, 40, 20, 0.14, (70, 105, 105, 180, 85)),
            (192, 24, 24, 0.12, (50, 100, 100, 200, 100)),
        )
        for member, (width, count, local, dropout, scale_values) in enumerate(configs):
            now = time.monotonic()
            remaining = started + 4140 - now
            if self.members and remaining < 25:
                break
            deadline = now + remaining / (len(configs) - member)
            scales = self.raw.new_tensor(scale_values)
            all_geo = _geography(self.raw, scales)
            order = torch.randperm(len(features), device=self.device)
            hold = len(order) // 12
            valid, train = order[:hold], order[hold:]
            x, raw, labels = features[train], self.raw[train], self.labels[train]
            geo = all_geo[train]
            indices = torch.arange(len(train), device=self.device)
            train_local = torch.cat([
                self._nearest_geo(geo[b], geo, local, b) for b in indices.split(256)
            ])
            valid_local = self._nearest_geo(all_geo[valid], geo, local)
            model = _ForestNet(x.shape[1], width, dropout).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.025)
            best = float("inf")
            stale = 0
            state = None
            for epoch in range(150):
                opt.param_groups[0]["lr"] = (
                    0.0011 * min(1, (epoch + 1) / 4)
                    * (0.20 + 0.80 * (1 + math.cos(math.pi * epoch / 150)) / 2)
                )
                model.eval()
                with torch.no_grad():
                    bank = self._bank(model, x)
                batches = torch.randperm(len(x), device=self.device).split(192)
                for step, batch in enumerate(batches):
                    if step and step % 16 == 0:
                        model.eval()
                        with torch.no_grad():
                            bank = self._bank(model, x)
                    model.train()
                    h, q = model.encode(x[batch])
                    selected, dup = self._neighbors(q, bank, train_local[batch], count, batch)
                    unique, inverse = selected.flatten().unique(return_inverse=True)
                    model.eval()
                    _, keys = model.encode(x[unique])
                    model.train()
                    keys = keys[inverse].reshape(len(batch), count + local, -1)
                    relative = self._relative(raw[batch], raw[selected])
                    logits = model.classify(h, q, keys, relative, labels[selected], dup)
                    loss = F.cross_entropy(logits, labels[batch], label_smoothing=0.012)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 4)
                    opt.step()
                    if step % 8 == 7 and time.monotonic() >= deadline:
                        break
                model.eval()
                with torch.no_grad():
                    bank = self._bank(model, x)
                    scores = torch.cat([
                        self._score(model, features[v], self.raw[v], bank, raw, labels, g, count)
                        for v, g in zip(valid.split(128), valid_local.split(128))
                    ])
                    value = F.cross_entropy(scores, self.labels[valid]).item()
                if state is None or value < best - 0.0003:
                    best = value
                    state = {k: p.detach().clone() for k, p in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                if (epoch >= 48 and stale >= 22) or time.monotonic() >= deadline:
                    break
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                bank = self._bank(model, features)
            self.members.append((model, bank, all_geo, scales, count, local))
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not len(X):
            return np.empty(0, dtype=np.int64)
        outputs = []
        for start in range(0, len(X), 16):
            raw = self._raw(X[start:start + 16])
            n = len(raw)
            if n < 16:
                raw = torch.cat((raw, raw[-1:].expand(16 - n, -1)))
            x = self._features(raw)
            scores = raw.new_zeros((16, 7))
            for model, bank, all_geo, scales, count, local in self.members:
                geo_idx = self._nearest_geo(_geography(raw, scales), all_geo, local)
                logits = self._score(model, x, raw, bank, self.raw, self.labels, geo_idx, count)
                scores.add_(logits.softmax(1))
            outputs.append(scores[:n].argmax(1))
        return torch.cat(outputs).cpu().numpy()
