import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _terrain(raw):
    elevation, aspect, slope, water, rise, road, morning, noon, evening, fire = raw[:, :10].unbind(1)
    angle = aspect * (math.pi / 180.0)
    grade = slope * (math.pi / 180.0)
    return torch.stack((
        elevation, aspect, slope, water, rise, road, morning, noon, evening, fire,
        elevation - rise, torch.hypot(water, rise), torch.atan2(rise, water + 1),
        angle.sin(), angle.cos(), grade.sin() * angle.sin(), grade.sin() * angle.cos(),
        morning - evening, noon - morning, torch.minimum(road, fire),
        road - fire, road + fire, water + road, water + fire,
        torch.log1p(road.clamp_min(0)) - torch.log1p(fire.clamp_min(0)),
    ), dim=1)


def _location(raw, scales):
    # Road, fire and water distances vary smoothly between adjacent map cells.
    coords = raw[:, [0, 5, 9, 3, 4]] / scales
    return torch.cat((coords, raw[:, 10:14] * 32), dim=1).contiguous()


def _nearby(query, bank, count, exclude=None):
    distances = torch.cdist(query, bank, compute_mode="donot_use_mm_for_euclid_dist")
    if exclude is not None:
        distances.scatter_(1, exclude[:, None], float("inf"))
    return distances.topk(count, largest=False, sorted=True).indices


class _Network(nn.Module):
    def __init__(self, inputs, width, key_size, dropout):
        super().__init__()
        self.project = nn.Linear(inputs, width)
        self.block = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(2 * width, width),
        )
        self.key = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, key_size))
        self.label = nn.Embedding(7, width)
        self.delta = nn.Sequential(nn.Linear(key_size, width), nn.SiLU(), nn.Linear(width, width))
        self.metric_scale = nn.Parameter(torch.tensor(3.0))
        self.geo_attention = nn.Sequential(nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 1))
        self.geo_scale = nn.Parameter(torch.tensor(0.0))
        self.mix = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))
        self.output = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(2 * width, 7),
        )

    def encode(self, x):
        h = self.project(x)
        h = h + self.block(h)
        return h, F.normalize(self.key(h), dim=-1)

    def classify(self, h, query, keys, labels, geo_delta, soil_match, n_metric):
        difference = query[:, None] - keys
        learned_distance = difference.square().sum(-1)
        scale = self.metric_scale.clamp(0, 5).exp()
        metric_weights = (-learned_distance[:, :n_metric] * scale).softmax(1)
        geo_distance = geo_delta.square().sum(-1).clamp_min(1e-8).sqrt()
        geo_features = torch.cat((
            geo_delta.sign() * geo_delta.abs().log1p(),
            soil_match[..., None], geo_distance.log1p()[..., None],
            learned_distance[:, n_metric:, None],
        ), dim=-1)
        geo_score = self.geo_attention(geo_features).squeeze(-1)
        geo_score = geo_score - geo_distance.log1p() * self.geo_scale.clamp(-2, 3).exp()
        geo_weights = geo_score.softmax(1)
        gates = self.mix(h).sigmoid()
        weights = torch.cat((
            metric_weights * (1 - gates[:, :1]), geo_weights * gates[:, :1],
        ), dim=1)
        votes = (F.one_hot(labels, 7).to(h.dtype) * weights[..., None]).sum(1)
        values = self.label(labels) + self.delta(difference)
        context = (values * F.dropout(weights, 0.12, self.training)[..., None]).sum(1)
        return self.output(h + context) + (0.3 + gates[:, 1:]) * (votes + 0.012).log()


class Classifier:
    def _raw(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=self.device)

    def _features(self, raw):
        z = _terrain(raw)
        bins = ((z[:, :, None] - self.lower) * self.inv_width).clamp_(0, 1)
        soil = raw[:, 14:]
        groups = torch.stack([
            soil[:, a:b].sum(1) for a, b in
            ((0, 6), (6, 9), (9, 13), (13, 17), (17, 18),
             (18, 21), (21, 23), (23, 34), (34, 40))
        ], dim=1)
        return torch.cat((
            ((z - self.center) / self.scale).clamp(-8, 8),
            bins.flatten(1), raw[:, 10:] * 3, groups * 2,
        ), dim=1)

    @staticmethod
    def _bank(model, x):
        return torch.cat([model.encode(block)[1] for block in x.split(768)])

    @staticmethod
    def _score(model, x, geo, soil, bank, locations, soils, labels, k, g):
        h, query = model.encode(x)
        metric_ids = (query @ bank.T).topk(k, dim=1).indices
        geo_ids = _nearby(geo, locations, g)
        ids = torch.cat((metric_ids, geo_ids), dim=1)
        return model.classify(
            h, query, bank[ids], labels[ids], geo[:, None] - locations[geo_ids],
            (soil[:, None] == soils[geo_ids]).to(x.dtype), k,
        )

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        raw = self._raw(X_train)
        labels = torch.as_tensor(np.ascontiguousarray(y_train), dtype=torch.long, device=self.device)
        numeric = _terrain(raw)
        self.center = numeric.mean(0)
        self.scale = numeric.std(0, unbiased=False).clamp_min(1e-4)
        quantiles = torch.linspace(0, 1, 41, device=self.device)
        edges = torch.quantile(numeric, quantiles, dim=0).T.contiguous()
        self.lower = edges[:, :-1].contiguous()
        self.inv_width = (edges[:, 1:] - self.lower).clamp_min(0.0001).reciprocal()
        x = self._features(raw)
        soil = raw[:, 14:].argmax(1)
        self.soils = soil
        self.labels = labels
        self.members = []
        configs = (
            (144, 64, 24, 24, .10, (20, 65, 65, 90, 30)),
            (160, 80, 40, 16, .13, (28, 50, 50, 140, 50)),
            (128, 64, 16, 32, .09, (15, 80, 80, 75, 35)),
            (176, 80, 32, 24, .12, (25, 60, 75, 100, 45)),
            (144, 96, 24, 32, .11, (18, 75, 55, 120, 40)),
        )
        for member, (width, key_size, k, g, dropout, scales) in enumerate(configs):
            remaining = start + 4140 - time.monotonic()
            if remaining < 15 and self.members:
                break
            deadline = time.monotonic() + remaining / (len(configs) - member)
            scales = raw.new_tensor(scales)
            geo = _location(raw, scales)
            order = torch.randperm(len(x), device=self.device)
            hold = max(1, len(x) // 18)
            valid, train = order[:hold], order[hold:]
            tx, tg, ts, ty = x[train], geo[train], soil[train], labels[train]
            n = len(tx)
            geo_candidates = min(g + 12, n - 1)
            geo_ids = torch.cat([
                _nearby(tg[part], tg, geo_candidates, part)
                for part in torch.arange(n, device=self.device).split(256)
            ])
            model = _Network(x.shape[1], width, key_size, dropout).to(self.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.024)
            best = float("inf")
            state = None
            stale = 0
            for epoch in range(135):
                rate = .0012 * min(1., (epoch + 1) / 4)
                optimizer.param_groups[0]["lr"] = rate * (
                    .16 + .84 * (1 + math.cos(epoch * math.pi / 135)) / 2
                )
                model.eval()
                with torch.no_grad():
                    bank = self._bank(model, tx)
                for step, batch in enumerate(torch.randperm(n, device=self.device).split(192)):
                    model.train()
                    h, query = model.encode(tx[batch])
                    with torch.no_grad():
                        sim = query.detach() @ bank.T
                        sim.scatter_(1, batch[:, None], -float("inf"))
                        candidates = sim.topk(k + 12, dim=1).indices
                        # Subsample close neighbors to vary the local label evidence.
                        mi = torch.rand_like(candidates, dtype=torch.float32).topk(k, dim=1).indices
                        metric_ids = candidates.gather(1, mi)
                        candidates = geo_ids[batch]
                        gi = torch.rand_like(candidates, dtype=torch.float32).topk(g, dim=1).indices
                        local_ids = candidates.gather(1, gi)
                        ids = torch.cat((metric_ids, local_ids), dim=1)
                        unique, inverse = ids.flatten().unique(return_inverse=True)
                    model.eval()
                    _, active_keys = model.encode(tx[unique])
                    model.train()
                    keys = active_keys[inverse].reshape(len(batch), k + g, key_size)
                    logits = model.classify(
                        h, query, keys, ty[ids], tg[batch, None] - tg[local_ids],
                        (ts[batch, None] == ts[local_ids]).float(), k,
                    )
                    loss = F.cross_entropy(logits, ty[batch], label_smoothing=.012)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 4.)
                    optimizer.step()
                    with torch.no_grad():
                        bank[unique] = active_keys.detach()
                    if step % 8 == 7 and time.monotonic() >= deadline - 2:
                        break
                model.eval()
                with torch.no_grad():
                    bank = self._bank(model, tx)
                    pred = torch.cat([
                        self._score(model, x[p], geo[p], soil[p], bank, tg, ts, ty, k, g)
                        for p in valid.split(192)
                    ])
                    score = F.cross_entropy(pred, labels[valid]).item()
                if score < best - .00025:
                    best = score
                    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                if (epoch >= 48 and stale >= 23) or time.monotonic() >= deadline - 2:
                    break
            if state is not None:
                model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                full_bank = self._bank(model, x)
            self.members.append((model, full_bank, geo, scales, k, g))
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
            x = self._features(raw)
            soil = raw[:, 14:].argmax(1)
            scores = x.new_zeros((16, 7))
            for model, bank, locations, scales, k, g in self.members:
                logits = self._score(
                    model, x, _location(raw, scales), soil, bank, locations,
                    self.soils, self.labels, k, g,
                )
                scores.add_(logits.softmax(1))
            results.append(scores[:count].argmax(1))
        return torch.cat(results).cpu().numpy()
