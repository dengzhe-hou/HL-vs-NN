import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Terrain:
    def __init__(self, raw, bins):
        z = self.numeric(raw)
        self.mean = z.mean(0)
        self.scale = z.std(0, unbiased=False).clamp_min(0.001)
        q = torch.linspace(0, 1, bins + 1, device=raw.device)
        edges = torch.quantile(z, q, dim=0).T.contiguous()
        self.left = edges[:, :-1]
        self.span = (edges[:, 1:] - self.left).clamp_min(self.scale[:, None] * 0.001)

    @staticmethod
    def numeric(raw):
        elev, aspect, slope, water, height, road, morning, noon, evening, fire = raw[:, :10].T
        a = torch.deg2rad(aspect)
        s = torch.deg2rad(slope)
        east, north = a.sin(), a.cos()
        extra = torch.stack((
            east, north, east * s.sin(), north * s.sin(),
            elev - height, torch.hypot(water, height),
            torch.atan2(height, water + 1),
            road + fire, road - fire, road + water, fire + water,
            morning - evening, noon - (morning + evening) * 0.5,
            torch.minimum(road, fire), road - water, fire - water,
        ), dim=1)
        return torch.cat((raw[:, :10], extra), dim=1)

    def __call__(self, raw):
        z = self.numeric(raw)
        standardized = ((z - self.mean) / self.scale).clamp(-8, 8)
        pieces = ((z.unsqueeze(2) - self.left) / self.span).clamp(0, 1)
        return torch.cat((standardized, pieces.flatten(1) - 0.5, raw[:, 10:] * 2), dim=1)


def _physical(raw, scales):
    # Road, fire and stream distances change gradually between nearby cells.
    elevation, water, height, road, fire = raw[:, [0, 3, 4, 5, 9]].T
    a = torch.deg2rad(raw[:, 1])
    s = torch.deg2rad(raw[:, 2]).sin()
    continuous = torch.stack((
        (elevation - 2600) / scales[0], water / scales[1],
        height / scales[2], (road - 2400) / scales[3],
        (fire - 1900) / scales[4], s * a.sin() * 2, s * a.cos() * 2,
    ), dim=1)
    return torch.cat((continuous, raw[:, 10:14] * 32, raw[:, 14:] * scales[5]), dim=1)


def _pair_coordinates(raw):
    aspect = torch.deg2rad(raw[:, 1])
    slope = torch.deg2rad(raw[:, 2]).sin()
    return torch.stack((
        raw[:, 0] / 16, raw[:, 3] / 40, raw[:, 4] / 12,
        raw[:, 5] / 55, raw[:, 9] / 55,
        (raw[:, 0] - raw[:, 4]) / 16,
        slope * aspect.sin() * 6, slope * aspect.cos() * 6,
        raw[:, 6] / 16, raw[:, 7] / 16, raw[:, 8] / 16,
    ), dim=1)


def _physical_ids(query, reference, k, exclude=None):
    distance = torch.cdist(query, reference, compute_mode="donot_use_mm_for_euclid_dist")
    if exclude is not None:
        distance.scatter_(1, exclude[:, None], float("inf"))
    return distance.topk(k, largest=False).indices


class _Residual(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.path = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(2 * width, width),
        )

    def forward(self, x):
        return x + self.path(x)


class _Model(nn.Module):
    def __init__(self, inputs, width, dropout, k):
        super().__init__()
        self.k = k
        self.body = nn.Sequential(
            nn.Linear(inputs, width), _Residual(width, dropout),
            _Residual(width, dropout), nn.LayerNorm(width),
        )
        self.key = nn.Linear(width, 48)
        self.base = nn.Linear(width, 7)
        self.pair = nn.Sequential(nn.Linear(26, 64), nn.SiLU(), nn.Linear(64, 36))
        self.labels = nn.Embedding(7, 32)
        self.delta = nn.Linear(48, 32)
        self.head = nn.Sequential(
            nn.Linear(width + 4 * 32 + 28, width), nn.LayerNorm(width),
            nn.SiLU(), nn.Dropout(dropout), nn.Linear(width, 7),
        )
        self.temp = nn.Parameter(torch.tensor([2.7, 2.0, 1.6, 2.4]))
        self.radius = nn.Parameter(torch.tensor([-1.5, -0.2, 0.2, -0.7]))
        self.mix = nn.Parameter(torch.zeros(4))
        self.vote_scale = nn.Parameter(torch.tensor(0.75))

    def encode(self, x):
        h = self.body(x)
        return h, F.normalize(self.key(h), dim=-1)

    def classify(self, h, key, near, labels, coords, near_coords, categories, near_categories):
        offset = coords[:, None] - near_coords
        magnitude = offset.abs().log1p()
        semantic_delta = key[:, None] - near
        semantic_dist = semantic_delta.square().sum(-1, keepdim=True)
        same = (categories[:, None] == near_categories).float()
        radius = offset[:, :, :5].square().mean(-1, keepdim=True).clamp_min(1e-10).sqrt().log1p()
        pairs = torch.cat((magnitude, offset.sign() * magnitude, same, semantic_dist, radius), dim=-1)
        representation = self.pair(pairs)
        attention = (
            representation[:, :, :4] - semantic_dist * self.temp.exp().clamp_max(80)
            - radius * self.radius.exp().clamp_max(12)
        ).softmax(dim=1).transpose(1, 2)
        values = self.labels(labels) + representation[:, :, 4:] + self.delta(semantic_delta)
        pooled = attention @ values
        votes = attention @ F.one_hot(labels, 7).to(h.dtype)
        consensus = (votes * self.mix.softmax(0)[None, :, None]).sum(1)
        out = self.head(torch.cat((h, pooled.flatten(1), votes.flatten(1)), dim=1))
        base = self.base(h)
        return base + out + self.vote_scale * (consensus + 0.015).log(), base


class Classifier:
    @staticmethod
    def _tensor(x, device):
        return torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32), device=device)

    @staticmethod
    def _categories(x):
        return torch.stack((x[:, 10:14].argmax(1), x[:, 14:].argmax(1)), dim=1)

    @staticmethod
    @torch.no_grad()
    def _keys(model, x):
        return torch.cat([model.encode(part)[1] for part in x.split(512)])

    @staticmethod
    def _forward(model, x, coords, cats, ref_coords, ref_cats, labels, bank, physical):
        h, key = model.encode(x)
        learned = (key @ bank.T).topk(model.k, dim=1).indices
        ids = torch.cat((physical, learned), dim=1)
        return model.classify(
            h, key, bank[ids], labels[ids], coords, ref_coords[ids], cats, ref_cats[ids]
        )[0]

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        raw = self._tensor(X_train, self.device)
        self.labels = torch.as_tensor(np.ascontiguousarray(y_train), device=self.device).long()
        self.coords = _pair_coordinates(raw)
        self.cats = self._categories(raw)
        self.members = []
        rng = np.random.default_rng(seed)
        folds = [[] for _ in range(14)]
        for label in np.unique(y_train):
            order = rng.permutation(np.flatnonzero(y_train == label))
            for fold, subset in zip(folds, np.array_split(order, len(folds))):
                fold.extend(subset.tolist())

        configs = [
            (16, 160, 0.12, 20, (28, 90, 35, 100, 100, 1.6)),
            (24, 192, 0.14, 24, (18, 110, 45, 140, 140, 2.0)),
            (12, 192, 0.10, 16, (40, 100, 50, 75, 75, 1.1)),
            (20, 160, 0.15, 28, (24, 75, 30, 120, 120, 2.6)),
            (32, 160, 0.12, 20, (32, 140, 65, 95, 95, 1.8)),
            (16, 192, 0.16, 24, (23, 90, 40, 90, 90, 1.2)),
        ]
        for member, (bins, width, dropout, k, scales) in enumerate(configs):
            now = time.monotonic()
            remaining = start + 4120 - now
            if remaining < 30 and self.members:
                break
            deadline = now + remaining / (len(configs) - member)
            valid = torch.tensor(folds[member], dtype=torch.long, device=self.device)
            mask = torch.ones(len(raw), dtype=torch.bool, device=self.device)
            mask[valid] = False
            features = _Terrain(raw[mask], bins)
            x = features(raw)
            train = x[mask]
            targets = self.labels[mask]
            coords = self.coords[mask]
            cats = self.cats[mask]
            physical = _physical(raw, scales)
            ref = physical[mask]
            indices = torch.arange(len(train), device=self.device)
            candidates = torch.cat([
                _physical_ids(ref[part], ref, k + 8, part) for part in indices.split(128)
            ])
            val_candidates = torch.cat([
                _physical_ids(physical[part], ref, k) for part in valid.split(128)
            ])
            model = _Model(x.shape[1], width, dropout, k).to(self.device)
            lr = 0.0014
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.015,
                                    fused=self.device.type == "cuda")
            best, stale, best_state = math.inf, 0, None
            for epoch in range(160):
                model.eval()
                bank = self._keys(model, train)
                with torch.no_grad():
                    learned = []
                    for part in indices.split(256):
                        scores = bank[part] @ bank.T
                        scores.scatter_(1, part[:, None], -2)
                        learned.append(scores.topk(k + 8).indices)
                    learned = torch.cat(learned)
                model.train()
                for batch in torch.randperm(len(train), device=self.device).split(192):
                    sources = []
                    for pool in (candidates[batch], learned[batch]):
                        # Preserve the closest matches while perturbing the context.
                        priority = torch.rand_like(pool, dtype=torch.float32)
                        priority[:, :4] += 1
                        sources.append(pool.gather(1, priority.topk(k).indices))
                    ids = torch.cat(sources, dim=1)
                    h, key = model.encode(train[batch])
                    logits, base = model.classify(
                        h, key, bank[ids], targets[ids], coords[batch], coords[ids],
                        cats[batch], cats[ids],
                    )
                    loss = F.cross_entropy(logits, targets[batch], label_smoothing=0.018)
                    loss = loss + 0.20 * F.cross_entropy(base, targets[batch])
                    # Keep query coordinates aligned with the epoch's reference keys.
                    loss = loss + 0.16 * (key - bank[batch]).square().sum(1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                    opt.step()
                    if time.monotonic() >= deadline:
                        break
                model.eval()
                with torch.no_grad():
                    bank = self._keys(model, train)
                    val_logits = torch.cat([
                        self._forward(model, x[part], self.coords[part], self.cats[part],
                                      coords, cats, targets, bank, neighbors)
                        for part, neighbors in zip(valid.split(192), val_candidates.split(192))
                    ])
                    metric = F.cross_entropy(val_logits, self.labels[valid]).item()
                if metric < best - 0.0004:
                    best, stale = metric, 0
                    best_state = {name: tensor.detach().clone()
                                  for name, tensor in model.state_dict().items()}
                else:
                    stale += 1
                    if stale >= 10:
                        if lr < 0.0003:
                            break
                        lr *= 0.4
                        for group in opt.param_groups:
                            group["lr"] = lr
                        model.load_state_dict(best_state)
                        stale = 0
                if time.monotonic() >= deadline:
                    break
            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            self.members.append((features, model, self._keys(model, x), physical, scales))
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        result = []
        for start in range(0, len(X), 32):
            chunk = self._tensor(X[start:start + 32], self.device)
            n = len(chunk)
            if n < 32:
                chunk = torch.cat((chunk, chunk[-1:].expand(32 - n, -1)))
            coords, cats = _pair_coordinates(chunk), self._categories(chunk)
            scores = torch.zeros((32, 7), device=self.device)
            for features, model, bank, physical, scales in self.members:
                neighbors = _physical_ids(_physical(chunk, scales), physical, model.k)
                logits = self._forward(model, features(chunk), coords, cats, self.coords,
                                       self.cats, self.labels, bank, neighbors)
                scores.add_(logits.softmax(1))
            result.append(scores[:n].argmax(1).cpu().numpy())
        return np.concatenate(result)
