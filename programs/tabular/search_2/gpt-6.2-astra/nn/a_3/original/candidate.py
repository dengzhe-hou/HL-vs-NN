import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _terrain(raw):
    elevation, aspect, slope, water, rise, road, morning, noon, afternoon, fire = raw[:, :10].unbind(1)
    angle = aspect * (math.pi / 180.0)
    grade = slope * (math.pi / 180.0)
    east = angle.sin()
    north = angle.cos()
    return torch.stack((
        elevation, aspect, slope, water, rise, road, morning, noon, afternoon, fire,
        elevation - rise, torch.hypot(water, rise), torch.atan2(rise, water + 1.0),
        east, north, grade.sin() * east, grade.sin() * north,
        morning - afternoon, torch.minimum(road, fire), road - fire, road + fire,
        torch.log1p(road.clamp_min(0)) - torch.log1p(fire.clamp_min(0)),
        road - water, fire - water, noon - morning, noon - afternoon,
    ), dim=1)


def _spatial(raw):
    # Nearby map cells have similar distances to roads, fire points and water.
    # Keep separate scales for these distances and the more local terrain shape.
    return torch.cat((
        raw[:, 0:1] / 65.0,
        raw[:, 5:6] / 135.0,
        raw[:, 9:10] / 135.0,
        raw[:, 3:4] / 115.0,
        (raw[:, 0:1] - raw[:, 4:5]) / 100.0,
        raw[:, 4:5] / 65.0,
        raw[:, 6:9] / 65.0,
        raw[:, 10:14] * 8.0,
        raw[:, 14:54] * 1.4,
    ), dim=1)


def _nearest(query, bank, bank_norm, count, exclude=None):
    scores = 2.0 * (query @ bank.T) - bank_norm
    if exclude is not None:
        scores.scatter_(1, exclude[:, None], -float("inf"))
    return scores.topk(count, dim=1).indices


class _TerrainNet(nn.Module):
    def __init__(self, inputs, width, key_dim, dropout):
        super().__init__()
        self.input = nn.Linear(inputs, width)
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
        )
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, key_dim))
        self.log_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.label = nn.Embedding(7, width)
        self.pair = nn.Sequential(
            nn.Linear(key_dim + 12, width),
            nn.SiLU(),
            nn.Linear(width, width + 1),
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, 7),
        )
        self.vote_weight = nn.Parameter(torch.tensor(0.7))

    def encode(self, x):
        hidden = self.input(x)
        hidden = hidden + self.block(hidden)
        return hidden, F.normalize(self.project(hidden), dim=-1)

    def classify(self, hidden, query, neighbor_key, query_geo, neighbor_geo, labels, duplicate):
        difference = query[:, None, :] - neighbor_key
        geo_diff = query_geo[:, None, :] - neighbor_geo
        terrain_diff = geo_diff[:, :, :9]
        same_area = 1.0 - geo_diff[:, :, 9:13].abs().sum(-1, keepdim=True) / 16.0
        same_soil = 1.0 - geo_diff[:, :, 13:].abs().sum(-1, keepdim=True) / 2.8
        spatial_dist = terrain_diff[:, :, :5].square().sum(-1, keepdim=True).log1p()
        compressed = terrain_diff.sign() * terrain_diff.abs().log1p()
        pair = self.pair(torch.cat((difference, compressed, same_area, same_soil, spatial_dist), -1))
        cost = difference.square().sum(-1) * self.log_scale.clamp(0.0, 5.0).exp()
        attention = (pair[:, :, -1] - cost - 0.35 * spatial_dist.squeeze(-1))
        weights = attention.masked_fill(duplicate, -float("inf")).softmax(-1)
        values = self.label(labels) + pair[:, :, :-1]
        context = (F.dropout(weights, 0.10, self.training).unsqueeze(-1) * values).sum(1)
        votes = (F.one_hot(labels, 7).to(weights.dtype) * weights.unsqueeze(-1)).sum(1)
        return self.readout(hidden + context) + self.vote_weight * (votes + 0.012).log()


class Classifier:
    def _raw(self, X):
        return torch.as_tensor(np.ascontiguousarray(X), device=self.device, dtype=torch.float32)

    def _features(self, raw):
        numeric = _terrain(raw)
        linear = ((numeric - self.center) / self.scale).clamp(-8, 8)
        bins = ((numeric[:, :, None] - self.lower) * self.inv_width).clamp(0, 1)
        soil = raw[:, 14:54]
        groups = torch.stack([soil[:, a:b].sum(1) for a, b in
                              ((0, 6), (6, 9), (9, 13), (13, 17), (17, 18),
                               (18, 21), (21, 23), (23, 34), (34, 40))], 1)
        return torch.cat((linear, bins.flatten(1), raw[:, 10:54] * 3.0, groups * 2.0), 1)

    @staticmethod
    def _indices(query, bank, local, k, exclude=None):
        scores = query.detach() @ bank.T
        if exclude is not None:
            scores.scatter_(1, exclude[:, None], -float("inf"))
        learned = scores.topk(k, dim=1).indices
        duplicate_local = (local[:, :, None] == learned[:, None, :]).any(-1)
        return (torch.cat((learned, local), 1),
                torch.cat((torch.zeros_like(learned, dtype=torch.bool), duplicate_local), 1))

    @staticmethod
    @torch.no_grad()
    def _bank(model, x):
        model.eval()
        return torch.cat([model.encode(part)[1] for part in x.split(768)])

    def _infer(self, model, x, geo, bank, bank_geo, bank_y, local, k):
        hidden, query = model.encode(x)
        idx, duplicate = self._indices(query, bank, local, k)
        return model.classify(hidden, query, bank[idx], geo, bank_geo[idx], bank_y[idx], duplicate)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        raw = self._raw(X_train)
        y = torch.as_tensor(np.ascontiguousarray(y_train), device=self.device, dtype=torch.long)
        numeric = _terrain(raw)
        self.center = numeric.mean(0)
        self.scale = numeric.std(0, unbiased=False).clamp_min(1e-4)
        quantiles = torch.linspace(0, 1, 33, device=self.device)
        edges = torch.quantile(numeric, quantiles, dim=0).T
        self.lower = edges[:, :-1].contiguous()
        self.inv_width = (edges[:, 1:] - self.lower).clamp_min(1e-4).reciprocal()
        x = self._features(raw)
        self.geo = _spatial(raw)
        self.geo_norm = self.geo.square().sum(1)
        self.bank_y = y
        self.members = []
        configs = ((128, 64, 20, 16, 0.09), (160, 80, 32, 16, 0.12),
                   (144, 64, 16, 24, 0.08), (128, 80, 32, 12, 0.13),
                   (160, 64, 24, 20, 0.10))
        folds = torch.randperm(len(y), device=self.device).tensor_split(16)
        deadline = start + 4150
        for member, (width, key_dim, k, local_k, dropout) in enumerate(configs):
            now = time.monotonic()
            if member and deadline - now < 15:
                break
            member_end = now + (deadline - now) / (len(configs) - member)
            valid = folds[member]
            train = torch.cat([fold for j, fold in enumerate(folds) if j != member])
            tx, tg, ty = x[train], self.geo[train], y[train]
            tg_norm = tg.square().sum(1)
            rows = torch.arange(len(train), device=self.device)
            local_train = torch.cat([_nearest(tg[r], tg, tg_norm, local_k, r)
                                     for r in rows.split(256)])
            local_valid = torch.cat([_nearest(self.geo[r], tg, tg_norm, local_k)
                                     for r in valid.split(256)])
            model = _TerrainNet(x.size(1), width, key_dim, dropout).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.0011, weight_decay=0.025)
            best = float("inf")
            best_state = None
            stale = 0
            epoch_seconds = 0.0
            for epoch in range(140):
                epoch_start = time.monotonic()
                if epoch and epoch_start + 1.25 * epoch_seconds + 2 >= member_end:
                    break
                bank = self._bank(model, tx)
                rate = 0.0011 * min(1.0, (epoch + 1) / 3)
                opt.param_groups[0]["lr"] = rate * (0.22 + 0.78 * (1 + math.cos(math.pi * epoch / 140)) / 2)
                order = torch.randperm(len(train), device=self.device)
                for batch in order.split(192):
                    model.train()
                    hidden, query = model.encode(tx[batch])
                    idx, duplicate = self._indices(query, bank, local_train[batch], k, batch)
                    unique, inverse = idx.flatten().unique(return_inverse=True)
                    model.eval()
                    _, current = model.encode(tx[unique])
                    bank[unique] = current.detach()
                    model.train()
                    logits = model.classify(hidden, query, current[inverse].reshape(*idx.shape, key_dim),
                                            tg[batch], tg[idx], ty[idx], duplicate)
                    loss = F.cross_entropy(logits, ty[batch], label_smoothing=0.014)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                    opt.step()
                with torch.no_grad():
                    bank = self._bank(model, tx)
                    logits = torch.cat([self._infer(model, x[v], self.geo[v], bank, tg, ty, l, k)
                                        for v, l in zip(valid.split(192), local_valid.split(192))])
                    objective = F.cross_entropy(logits, y[valid]).item()
                if objective < best - 0.0003:
                    best = objective
                    best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                elapsed = time.monotonic() - epoch_start
                epoch_seconds = max(elapsed, 0.9 * epoch_seconds)
                if epoch >= 45 and stale >= 22:
                    break
            if best_state is not None:
                model.load_state_dict(best_state)
            self.members.append((model, self._bank(model, x), k, local_k))
        self.max_local = max(member[3] for member in self.members)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        results = []
        for start in range(0, len(X), 16):
            raw = self._raw(X[start:start + 16])
            count = len(raw)
            if count < 16:
                raw = torch.cat((raw, raw[-1:].expand(16 - count, -1)))
            x, geo = self._features(raw), _spatial(raw)
            local = _nearest(geo, self.geo, self.geo_norm, self.max_local)
            scores = sum(self._infer(model, x, geo, bank, self.geo, self.bank_y,
                                     local[:, :local_k], k).softmax(1)
                         for model, bank, k, local_k in self.members)
            results.append(scores[:count].argmax(1))
        return torch.cat(results).cpu().numpy()
