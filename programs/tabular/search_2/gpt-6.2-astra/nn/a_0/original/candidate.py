import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _terrain(raw):
    elev, aspect, slope, water, rise, road, morning, noon, afternoon, fire = raw[:, :10].unbind(1)
    angle = torch.deg2rad(aspect)
    grade = torch.deg2rad(slope)
    return torch.stack((
        elev, aspect, slope, water, rise, road, morning, noon, afternoon, fire,
        elev - rise, torch.hypot(water, rise), torch.atan2(rise, water + 1),
        angle.sin(), angle.cos(), grade.sin() * angle.sin(), grade.sin() * angle.cos(),
        morning - afternoon, road - fire, road + fire, torch.minimum(road, fire),
        torch.log1p(road.clamp_min(0)) - torch.log1p(fire.clamp_min(0)),
        water + rise, water - rise,
    ), dim=1)


def _location(raw, scales):
    # Distances to fixed landscape features vary smoothly across nearby cells.
    return torch.cat((
        raw[:, [0, 3, 4, 5, 9]] / scales,
        30.0 * raw[:, 10:14],
    ), dim=1)


def _features(raw, center, scale, lower, inverse):
    numeric = _terrain(raw)
    linear = ((numeric - center) / scale).clamp(-8, 8)
    bins = ((numeric.unsqueeze(-1) - lower) * inverse).clamp(0, 1)
    soil = raw[:, 14:54]
    soil_groups = torch.stack([
        soil[:, a:b].sum(1) for a, b in
        ((0, 6), (6, 9), (9, 13), (13, 17), (17, 18), (18, 21),
         (21, 23), (23, 34), (34, 40))
    ], dim=1)
    return torch.cat((linear, bins.flatten(1), 3 * raw[:, 10:], 2 * soil_groups), dim=1)


class _TerrainNet(nn.Module):
    def __init__(self, inputs, width, key_dim, dropout):
        super().__init__()
        self.first = nn.Linear(inputs, width)
        self.residual = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(2 * width, width),
        )
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, key_dim))
        self.label = nn.Embedding(7, width)
        self.message = nn.Sequential(
            nn.Linear(key_dim + 11, width), nn.SiLU(), nn.Linear(width, width + 2),
        )
        self.temperature = nn.Parameter(torch.tensor([2.9, 2.4]))
        self.geo_penalty = nn.Parameter(torch.tensor([-2.5, -0.3]))
        self.mix = nn.Linear(width, 2)
        self.output = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(width * 2, 7),
        )
        self.vote_strength = nn.Parameter(torch.tensor(0.65))

    def encode(self, x):
        h = self.first(x)
        h = h + self.residual(h)
        return h, F.normalize(self.project(h), dim=-1)

    def read(self, h, key, keys, labels, offsets, same_soil, split):
        delta = key.unsqueeze(1) - keys
        key_dist = delta.square().sum(-1)
        geo_dist = offsets.square().sum(-1).clamp_min(1e-8).sqrt()
        edge = torch.cat((
            delta, offsets.sign() * offsets.abs().log1p(),
            geo_dist.log1p().unsqueeze(-1), same_soil.unsqueeze(-1),
        ), dim=-1)
        messages = self.message(edge)
        adjustments = messages[:, :, -2:]
        temps = self.temperature.clamp(0, 5).exp()
        penalties = F.softplus(self.geo_penalty)
        distances = (key_dist[:, :, None] * temps
                     + geo_dist.log1p()[:, :, None] * penalties)
        logits = adjustments - distances
        mix = self.mix(h).softmax(1)
        w = torch.cat((
            logits[:, :split, 0].softmax(1) * mix[:, :1],
            logits[:, split:, 1].softmax(1) * mix[:, 1:],
        ), dim=1)
        values = self.label(labels) + messages[:, :, :-2]
        context = (values * F.dropout(w, 0.10, self.training).unsqueeze(-1)).sum(1)
        votes = (F.one_hot(labels, 7) * w.unsqueeze(-1)).sum(1)
        return self.output(h + context) + self.vote_strength * (votes + 0.012).log()


class Classifier:
    def _raw(self, X):
        return torch.as_tensor(np.ascontiguousarray(X), device=self.device, dtype=torch.float32)

    def _transform(self, raw):
        return _features(raw, self.center, self.scale, self.lower, self.inverse)

    @staticmethod
    def _bank(model, x):
        return torch.cat([model.encode(part)[1] for part in x.split(512)])

    @staticmethod
    def _geo_indices(loc, bank, k, exclude=None):
        chunks = []
        for offset in range(0, len(loc), 256):
            query = loc[offset:offset + 256]
            dist = torch.cdist(query, bank, compute_mode="donot_use_mm_for_euclid_dist")
            if exclude is not None:
                dist.scatter_(1, exclude[offset:offset + len(query), None], float("inf"))
            chunks.append(dist.topk(k, largest=False).indices)
        return torch.cat(chunks)

    @staticmethod
    def _read(model, h, q, nkeys, ids, loc, loc_bank, soil, soil_bank, labels, k):
        offsets = loc[:, None] - loc_bank[ids]
        same_soil = (soil[:, None] == soil_bank[ids]).to(q.dtype)
        return model.read(h, q, nkeys, labels[ids], offsets, same_soil, k)

    def _evaluate(self, model, x, bank, loc, loc_bank, soil, soil_bank, labels, geo, k):
        h, q = model.encode(x)
        near = (q @ bank.T).topk(k).indices
        ids = torch.cat((near, geo), dim=1)
        return self._read(model, h, q, bank[ids], ids, loc, loc_bank,
                          soil, soil_bank, labels, k)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        raw = self._raw(X_train)
        labels = torch.as_tensor(np.ascontiguousarray(y_train), device=self.device).long()
        numeric = _terrain(raw)
        self.center = numeric.mean(0)
        self.scale = numeric.std(0, unbiased=False).clamp_min(1e-4)
        edges = torch.quantile(numeric, torch.linspace(0, 1, 33, device=self.device), dim=0).T
        self.lower = edges[:, :-1].contiguous()
        self.inverse = edges.diff(dim=1).clamp_min(0.0001).reciprocal()
        x = self._transform(raw)
        soil = raw[:, 14:].argmax(1)
        self.labels = labels
        self.soil = soil
        self.members = []
        configs = (
            (160, 64, 24, 16, .10, (60, 135, 48, 135, 135)),
            (144, 64, 32, 24, .12, (48, 220, 80, 115, 115)),
            (192, 80, 20, 20, .09, (70, 100, 55, 150, 150)),
            (160, 80, 40, 16, .13, (40, 200, 70, 160, 160)),
            (176, 64, 24, 32, .11, (55, 160, 65, 100, 100)),
            (144, 72, 16, 24, .08, (80, 140, 45, 140, 140)),
        )
        deadline = started + 4150
        for member, (width, key_dim, k, g, drop, factors) in enumerate(configs):
            remaining = deadline - time.monotonic()
            if remaining < 30 and self.members:
                break
            cutoff = time.monotonic() + remaining / (len(configs) - member)
            scales = raw.new_tensor(factors)
            loc = _location(raw, scales)
            order = torch.randperm(len(x), device=self.device)
            nvalid = max(1, len(x) // 16)
            train, valid = order[nvalid:], order[:nvalid]
            xt, yt, lt, st = x[train], labels[train], loc[train], soil[train]
            xv, yv, lv, sv = x[valid], labels[valid], loc[valid], soil[valid]
            positions = torch.arange(len(train), device=self.device)
            geo_train = self._geo_indices(lt, lt, g, positions)
            geo_valid = self._geo_indices(lv, lt, g)
            model = _TerrainNet(x.size(1), width, key_dim, drop).to(self.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0011, weight_decay=.025)
            best_loss, best_state, stale = float("inf"), None, 0
            for epoch in range(140):
                model.eval()
                with torch.no_grad():
                    bank = self._bank(model, xt)
                model.train()
                rate = .0011 * min(1., (epoch + 1) / 4)
                rate *= .16 + .84 * (1 + math.cos(math.pi * epoch / 140)) / 2
                optimizer.param_groups[0]["lr"] = rate
                permutation = torch.randperm(len(train), device=self.device)
                for batch in permutation.split(192):
                    h, q = model.encode(xt[batch])
                    with torch.no_grad():
                        sim = q.detach() @ bank.T
                        sim.scatter_(1, batch[:, None], -float("inf"))
                        near = sim.topk(k).indices
                        ids = torch.cat((near, geo_train[batch]), dim=1)
                        active, inverse = ids.flatten().unique(return_inverse=True)
                    model.eval()
                    active_keys = model.encode(xt[active])[1]
                    model.train()
                    nkeys = active_keys[inverse].reshape(len(batch), k + g, key_dim)
                    pred = self._read(model, h, q, nkeys, ids, lt[batch], lt,
                                      st[batch], st, yt, k)
                    loss = F.cross_entropy(pred, yt[batch], label_smoothing=.012)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 4.)
                    optimizer.step()
                    with torch.no_grad():
                        bank[active] = active_keys.detach()
                model.eval()
                with torch.no_grad():
                    bank = self._bank(model, xt)
                    preds = []
                    for i in range(0, len(valid), 128):
                        s = slice(i, i + 128)
                        preds.append(self._evaluate(model, xv[s], bank, lv[s], lt,
                                                    sv[s], st, yt, geo_valid[s], k))
                    valid_loss = F.cross_entropy(torch.cat(preds), yv).item()
                if valid_loss < best_loss - .0003:
                    best_loss, stale = valid_loss, 0
                    best_state = {n: v.detach().clone() for n, v in model.state_dict().items()}
                else:
                    stale += 1
                if (epoch >= 45 and stale >= 21) or time.monotonic() >= cutoff:
                    break
            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                full_bank = self._bank(model, x)
            self.members.append((model, full_bank, loc, scales, k, g))
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not len(X):
            return np.empty(0, dtype=np.int64)
        results = []
        for i in range(0, len(X), 32):
            raw = self._raw(X[i:i + 32])
            count = len(raw)
            if count < 32:
                raw = torch.cat((raw, raw[-1:].expand(32 - count, -1)))
            x = self._transform(raw)
            soil = raw[:, 14:].argmax(1)
            scores = raw.new_zeros((32, 7))
            for model, bank, loc_bank, scales, k, g in self.members:
                loc = _location(raw, scales)
                geo = self._geo_indices(loc, loc_bank, g)
                logits = self._evaluate(model, x, bank, loc, loc_bank, soil,
                                        self.soil, self.labels, geo, k)
                scores.add_(logits.softmax(1))
            results.append(scores[:count].argmax(1))
        return torch.cat(results).cpu().numpy()
