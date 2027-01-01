import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Terrain:
    def __init__(self, raw, bins):
        values = self.values(raw)
        self.mean = values.mean(0)
        self.std = values.std(0, unbiased=False).clamp_min(0.01)
        q = torch.linspace(0, 1, bins + 1, device=raw.device)
        edges = torch.quantile(values, q, dim=0).T.contiguous()
        self.left = edges[:, :-1]
        self.span = (edges[:, 1:] - self.left).clamp_min(self.std[:, None] * 0.001)

    @staticmethod
    def values(raw):
        e, aspect, slope, w, v, r, am, noon, pm, f = raw[:, :10].T
        a = torch.deg2rad(aspect)
        s = torch.deg2rad(slope)
        east = s.sin() * a.sin()
        north = s.sin() * a.cos()
        more = torch.stack(
            (a.sin(), a.cos(), east, north, e - v, torch.hypot(w, v),
             torch.atan2(v, w + 1), r + f, r - f, r + w, f + w,
             am - pm, noon - (am + pm) * 0.5, torch.minimum(r, f)),
            dim=1,
        )
        return torch.cat((raw[:, :10], more), dim=1)

    def transform(self, raw):
        values = self.values(raw)
        linear = ((values - self.mean) / self.std).clamp(-7, 7)
        pieces = ((values.unsqueeze(2) - self.left) / self.span).clamp(0, 1)
        return torch.cat((linear, pieces.flatten(1) - 0.5, raw[:, 10:] * 2), dim=1)

    @staticmethod
    def location(raw, variant):
        e, _, _, w, v, r, _, _, _, f = raw[:, :10].T
        height_scale = (68., 100., 48.)[variant]
        water_scale = (190., 280., 140.)[variant]
        coordinates = torch.stack(
            ((e - 2600) / height_scale, r / 260., f / 260.,
             w / water_scale, (e - v - 2600) / 150.), dim=1
        )
        return torch.cat((coordinates, raw[:, 10:14] * 24.), dim=1)


class _Residual(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.path = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(width * 2, width),
        )

    def forward(self, x):
        return x + self.path(x)


class _ForestNet(nn.Module):
    def __init__(self, inputs, width, dropout, k):
        super().__init__()
        self.k = k
        self.body = nn.Sequential(
            nn.Linear(inputs, width), _Residual(width, dropout),
            _Residual(width, dropout), nn.LayerNorm(width),
        )
        self.key = nn.Sequential(
            nn.Linear(inputs, 96), nn.LayerNorm(96), nn.SiLU(),
            nn.Linear(96, 40),
        )
        self.base = nn.Linear(width, 7)
        self.labels = nn.Embedding(7, 32)
        self.pair = nn.Sequential(nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, 34))
        self.query = nn.Linear(width, 32)
        self.output = nn.Sequential(
            nn.Linear(width + 78, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(width, 7),
        )
        self.log_temp = nn.Parameter(torch.tensor([2.8, 2.2]))
        self.geo_cost = nn.Parameter(torch.tensor([-2., 0.]))
        self.vote = nn.Parameter(torch.tensor([0.4, 0.4]))

    def keys(self, x):
        return F.normalize(self.key(x), dim=-1)

    def classify(self, x, keys, near, geo, near_geo, soil, near_soil, labels, ids):
        h = self.body(x)
        delta = keys[:, None] - near
        offset = geo[:, None, :5] - near_geo[:, :, :5]
        distance = offset.square().sum(-1)
        same_area = (geo[:, None, 5:] == near_geo[:, :, 5:]).all(-1)
        pair_data = torch.cat((
            delta * 5, offset.clamp(-8, 8), distance.log1p().unsqueeze(-1),
            (soil[:, None] == near_soil).float().unsqueeze(-1),
            same_area.float().unsqueeze(-1),
        ), dim=-1)
        pair = self.pair(pair_data)
        value = pair[:, :, :32]
        score = pair[:, :, 32:] + (self.query(h)[:, None] * value).mean(-1, keepdim=True)
        score = score - delta.square().sum(-1, keepdim=True) * self.log_temp.exp().clamp(max=90)
        score = score - distance.log1p().unsqueeze(-1) * F.softplus(self.geo_cost)
        # Both searches can return the same row. Give each distinct neighbor
        # one contribution, retaining the occurrence from the learned search.
        k = ids.shape[1] // 2
        duplicate = (ids[:, k:, None] == ids[:, None, :k]).any(-1)
        mask = torch.cat((torch.zeros_like(duplicate), duplicate), dim=1)
        weights = score.masked_fill(mask.unsqueeze(-1), -1e8).softmax(1).transpose(1, 2)
        pooled = weights @ (self.labels(labels) + value)
        votes = weights @ F.one_hot(labels, 7).float()
        log_votes = (votes + 0.02).log()
        base = self.base(h)
        logits = base + self.output(torch.cat((h, pooled.flatten(1), log_votes.flatten(1)), 1))
        return logits + (log_votes * self.vote[None, :, None]).sum(1), base


class Classifier:
    @staticmethod
    def _nearest(q, ref, k, exclude=None, euclidean=False):
        scores = q @ ref.T
        if euclidean:
            scores = 2 * scores - ref.square().sum(1)
        if exclude is not None:
            scores.scatter_(1, exclude[:, None], -1e20)
        return scores.topk(k, dim=1).indices

    def _table(self, x, k, euclidean=False):
        rows = torch.arange(len(x), device=x.device)
        return torch.cat([
            self._nearest(x[idx], x, k, idx, euclidean) for idx in rows.split(256)
        ])

    @staticmethod
    def _bank(net, x):
        return torch.cat([net.keys(batch) for batch in x.split(1024)])

    def _infer(self, net, x, geo, soil, bank, ref_geo, ref_soil, labels):
        keys = net.keys(x)
        learned = self._nearest(keys, bank, net.k)
        spatial = self._nearest(geo, ref_geo, net.k, euclidean=True)
        ids = torch.cat((learned, spatial), dim=1)
        return net.classify(x, keys, bank[ids], geo, ref_geo[ids], soil,
                            ref_soil[ids], labels[ids], ids)[0]

    @staticmethod
    def _sample(table, idx, k):
        candidates = table[idx]
        choice = torch.rand(candidates.shape, device=idx.device).topk(k, dim=1).indices
        return candidates.gather(1, choice)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        raw = torch.as_tensor(np.ascontiguousarray(X_train, dtype=np.float32), device=self.device)
        labels = torch.as_tensor(np.ascontiguousarray(y_train), device=self.device).long()
        soil = raw[:, 14:].argmax(1)
        soil = torch.where(raw[:, 14:].sum(1) > 0, soil, -1)
        rng = np.random.default_rng(seed)
        folds = [[] for _ in range(14)]
        for c in np.unique(y_train):
            for fold, subset in zip(folds, np.array_split(rng.permutation(np.flatnonzero(y_train == c)), 14)):
                fold.extend(subset.tolist())
        configs = [(16, 160, 16), (24, 192, 20), (12, 192, 12),
                   (32, 160, 24), (20, 192, 16), (16, 224, 20)]
        self.members = []
        for m, (bins, width, k) in enumerate(configs):
            now = time.monotonic()
            remaining = start + 4100 - now
            if self.members and remaining < 35:
                break
            deadline = now + remaining / (len(configs) - m)
            val = torch.tensor(folds[m], dtype=torch.long, device=self.device)
            train = torch.ones(len(raw), dtype=torch.bool, device=self.device)
            train[val] = False
            feat = _Terrain(raw[train], bins)
            x = feat.transform(raw)
            geo = feat.location(raw, m % 3)
            xt, gt, st, yt = x[train], geo[train], soil[train], labels[train]
            spatial_table = self._table(gt, k + 5, euclidean=True)
            net = _ForestNet(x.shape[1], width, 0.12 + 0.025 * (m % 3), k).to(self.device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.0013, weight_decay=0.015,
                                    fused=self.device.type == "cuda")
            best = math.inf
            state = None
            stale = 0
            reductions = 0
            for epoch in range(150):
                net.eval()
                with torch.no_grad():
                    bank = self._bank(net, xt)
                    learned_table = self._table(bank, k + 5)
                net.train()
                for idx in torch.randperm(len(yt), device=self.device).split(192):
                    ids = torch.cat((self._sample(learned_table, idx, k),
                                     self._sample(spatial_table, idx, k)), dim=1)
                    unique, inverse = torch.unique(ids.flatten(), return_inverse=True)
                    near = net.keys(xt[unique])[inverse].reshape(len(idx), 2 * k, -1)
                    logits, base = net.classify(
                        xt[idx], net.keys(xt[idx]), near, gt[idx], gt[ids],
                        st[idx], st[ids], yt[ids], ids,
                    )
                    loss = F.cross_entropy(logits, yt[idx], label_smoothing=0.018)
                    loss = loss + 0.14 * F.cross_entropy(base, yt[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 3.)
                    opt.step()
                    if time.monotonic() >= deadline:
                        break
                net.eval()
                with torch.no_grad():
                    bank = self._bank(net, xt)
                    logits = torch.cat([self._infer(net, x[i], geo[i], soil[i], bank, gt, st, yt)
                                        for i in val.split(128)])
                    metric = F.cross_entropy(logits, labels[val]).item()
                if metric < best - 0.00035:
                    best = metric
                    state = {name: p.detach().clone() for name, p in net.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                if time.monotonic() >= deadline:
                    break
                if stale >= 11:
                    if reductions == 2:
                        break
                    reductions += 1
                    stale = 0
                    net.load_state_dict(state)
                    for group in opt.param_groups:
                        group["lr"] *= 0.38
            if state is not None:
                net.load_state_dict(state)
            net.eval()
            with torch.no_grad():
                bank = self._bank(net, x)
            self.members.append((feat, m % 3, net, bank, geo, soil, labels))
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not len(X):
            return np.empty(0, dtype=np.int64)
        result = []
        for start in range(0, len(X), 16):
            chunk = torch.as_tensor(np.ascontiguousarray(X[start:start + 16], dtype=np.float32),
                                    device=self.device)
            n = len(chunk)
            if n < 16:
                chunk = torch.cat((chunk, chunk[-1:].expand(16 - n, -1)))
            soil = chunk[:, 14:].argmax(1)
            soil = torch.where(chunk[:, 14:].sum(1) > 0, soil, -1)
            total = torch.zeros((16, 7), device=self.device)
            for feat, variant, net, bank, geo, ref_soil, labels in self.members:
                logits = self._infer(net, feat.transform(chunk), feat.location(chunk, variant),
                                     soil, bank, geo, ref_soil, labels)
                total.add_(logits.softmax(1))
            result.append(total[:n].argmax(1))
        return torch.cat(result).cpu().numpy()
