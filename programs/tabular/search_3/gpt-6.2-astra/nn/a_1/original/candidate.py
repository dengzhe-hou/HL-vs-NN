import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Terrain:
    def __init__(self, raw, bins):
        z = self.continuous(raw)
        self.mean = z.mean(0)
        self.std = z.std(0, unbiased=False).clamp_min(1e-4)
        q = torch.linspace(0, 1, bins + 1, device=raw.device)
        edges = torch.quantile(z, q, dim=0).T.contiguous()
        self.left = edges[:, :-1]
        self.width = (edges[:, 1:] - self.left).clamp_min(
            0.001 * self.std[:, None]
        )

    @staticmethod
    def continuous(x):
        e, a, s, w, v, r, morning, noon, evening, f = x[:, :10].T
        a = torch.deg2rad(a)
        s = torch.deg2rad(s)
        extra = torch.stack(
            (
                a.sin(), a.cos(), s.sin() * a.sin(), s.sin() * a.cos(),
                e - v, torch.hypot(w, v), torch.atan2(v, w + 1),
                r + f, r - f, r + w, f + w, morning - evening,
                noon - 0.5 * (morning + evening),
                r.minimum(f), r.maximum(f), v.abs().log1p(), w.log1p(),
            ),
            dim=1,
        )
        return torch.cat((x[:, :10], extra), dim=1)

    def __call__(self, x):
        z = self.continuous(x)
        linear = ((z - self.mean) / self.std).clamp(-8, 8)
        pieces = ((z[:, :, None] - self.left) / self.width).clamp(0, 1)
        return torch.cat((linear, pieces.flatten(1) - 0.5, 2 * x[:, 10:]), 1)


def _locations(x, elevation_scale, water_scale):
    e, _, _, w, v, r, _, _, _, f = x[:, :10].T
    coordinates = torch.stack(
        ((e - 2750) / elevation_scale, r / 240, f / 240,
         w / water_scale, v / 135), dim=1
    )
    return torch.cat((coordinates, 5 * x[:, 10:14], 0.7 * x[:, 14:]), dim=1)


def _pair_data(x):
    e, a, s, w, v, r, h9, h12, h15, f = x[:, :10].T
    a = torch.deg2rad(a)
    tilt = torch.deg2rad(s).sin()
    soil = x[:, 14:].argmax(1).float()
    wild = x[:, 10:14].argmax(1).float()
    return torch.stack(
        (e / 35, r / 90, f / 90, w / 65, v / 25, (e - v) / 40,
         tilt * a.sin() * 6, tilt * a.cos() * 6, h9 / 20, h12 / 20,
         h15 / 20, soil, wild), dim=1
    )


def _physical_neighbors(query, reference, norms, k, exclude=None):
    scores = 2 * (query @ reference.T) - norms
    if exclude is not None:
        scores.scatter_(1, exclude[:, None], -torch.inf)
    return scores.topk(k, dim=1).indices


class _Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.body = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(2 * width, width),
        )

    def forward(self, x):
        return x + self.body(x)


class _Model(nn.Module):
    def __init__(self, inputs, width, dropout):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(inputs, width), _Block(width, dropout),
            _Block(width, dropout), nn.LayerNorm(width),
        )
        self.key = nn.Linear(width, 48)
        self.base = nn.Linear(width, 7)
        self.label = nn.Embedding(7, 32)
        self.delta = nn.Sequential(nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 32))
        self.pair = nn.Sequential(
            nn.Linear(15, 64), nn.SiLU(), nn.Linear(64, 3)
        )
        self.readout = nn.Sequential(
            nn.Linear(width + 32 + 21 + 6, width), nn.LayerNorm(width),
            nn.SiLU(), nn.Dropout(dropout), nn.Linear(width, 7),
        )
        self.temperature = nn.Parameter(torch.tensor([3.0, 2.0, 0.7]))
        self.spatial = nn.Parameter(torch.tensor([-2.2, -0.4, 0.8]))
        self.vote = nn.Parameter(torch.tensor([0.35, 0.18, 0.18]))

    def encode(self, x):
        h = self.encoder(x)
        return h, F.normalize(self.key(h), dim=-1)

    def classify(self, h, key, near, labels, query_data, near_data, ids):
        diff = key[:, None] - near
        d2 = diff.square().sum(-1)
        offset = query_data[:, None] - near_data
        absolute = torch.log1p(offset[:, :, :11].abs())
        geometry = absolute[:, :, :4].sum(-1)
        pair = torch.cat(
            (absolute, (offset[:, :, 11:] != 0).to(h.dtype),
             d2.unsqueeze(-1), (offset[:, :, :1] / 3).tanh()), dim=-1
        )
        scores = (
            self.pair(pair)
            - d2.unsqueeze(-1) * self.temperature.exp().clamp_max(100)
            - geometry.unsqueeze(-1) * F.softplus(self.spatial)
        )
        # Both searches can return the same reference. Sorted ids make
        # it possible to discard duplicates without changing batch shape.
        repeated = F.pad(ids[:, 1:] == ids[:, :-1], (1, 0), value=False)
        scores = scores.masked_fill(repeated.unsqueeze(-1), -1e4)
        weights = scores.softmax(dim=1)
        one_hot = F.one_hot(labels, 7).to(h.dtype)
        votes = weights.transpose(1, 2) @ one_hot
        log_votes = (votes + 0.018).log()
        values = self.label(labels) + self.delta(diff * 5)
        pooled = (weights[:, :, :1] * values).sum(1)
        support = torch.cat(
            (scores.amax(1), torch.logsumexp(scores, dim=1)), dim=1
        )
        summary = torch.cat((h, pooled, log_votes.flatten(1), support), dim=1)
        return self.base(h) + self.readout(summary) + (
            self.vote[None, :, None] * log_votes
        ).sum(1)


class Classifier:
    @staticmethod
    def _bank(net, x):
        return torch.cat([net.encode(part)[1] for part in x.split(768)])

    @staticmethod
    def _infer(net, x, data, locations, bank, ref_data, ref_loc, norms, y, k):
        h, key = net.encode(x)
        learned = (key @ bank.T).topk(k, dim=1).indices
        local = _physical_neighbors(locations, ref_loc, norms, k)
        ids = torch.cat((learned, local), dim=1).sort(dim=1).values
        return net.classify(h, key, bank[ids], y[ids], data, ref_data[ids], ids)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        raw = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32), device=self.device
        )
        y_np = np.ascontiguousarray(y_train, dtype=np.int64)
        y = torch.as_tensor(y_np, device=self.device)
        data = _pair_data(raw)
        self.data = data
        self.labels = y
        self.members = []
        rng = np.random.default_rng(seed)
        folds = [[] for _ in range(14)]
        for c in np.unique(y_np):
            rows = rng.permutation(np.flatnonzero(y_np == c))
            for fold, part in zip(folds, np.array_split(rows, len(folds))):
                fold.extend(part.tolist())

        configs = [
            (16, 160, 0.12, 20, 65, 260),
            (24, 192, 0.15, 24, 95, 360),
            (12, 160, 0.10, 16, 50, 190),
            (20, 192, 0.16, 28, 120, 450),
            (32, 160, 0.14, 20, 80, 220),
            (16, 192, 0.12, 24, 60, 390),
        ]
        for m, (bins, width, drop, k, elev_scale, water_scale) in enumerate(configs):
            now = time.monotonic()
            remaining = start + 4100 - now
            if remaining < 45 and self.members:
                break
            end = now + remaining / (len(configs) - m)
            valid = torch.tensor(folds[m], device=self.device, dtype=torch.long)
            mask = torch.ones(len(y), device=self.device, dtype=torch.bool)
            mask[valid] = False
            feat = _Terrain(raw[mask], bins)
            x = feat(raw)
            loc = _locations(raw, elev_scale, water_scale)
            xt, yt, dt, lt = x[mask], y[mask], data[mask], loc[mask]
            norms = lt.square().sum(1)
            all_rows = torch.arange(len(yt), device=self.device)
            local_pool = torch.cat([
                _physical_neighbors(lt[idx], lt, norms, k + 6, idx)
                for idx in all_rows.split(256)
            ])
            net = _Model(x.shape[1], width, drop).to(self.device)
            lr = 0.0014
            opt = torch.optim.AdamW(
                net.parameters(), lr=lr, weight_decay=0.012,
                fused=self.device.type == "cuda",
            )
            best = math.inf
            best_state = None
            stale = 0
            for epoch in range(130):
                net.eval()
                with torch.no_grad():
                    bank = self._bank(net, xt)
                    learned_pool = []
                    for idx in all_rows.split(256):
                        sim = bank[idx] @ bank.T
                        sim.scatter_(1, idx[:, None], -2)
                        learned_pool.append(sim.topk(k + 6, dim=1).indices)
                    learned_pool = torch.cat(learned_pool)
                net.train()
                for idx in torch.randperm(len(yt), device=self.device).split(192):
                    pools = torch.stack((learned_pool[idx], local_pool[idx]), dim=1)
                    # Preserve the closest two candidates from each metric.
                    sample = torch.rand_like(pools[:, :, 2:], dtype=torch.float32)
                    take = sample.topk(k - 2, dim=-1).indices + 2
                    ids = torch.cat(
                        (pools[:, :, :2], pools.gather(2, take)), dim=2
                    ).flatten(1).sort(dim=1).values
                    unique, inverse = ids.flatten().unique(return_inverse=True)
                    h, key = net.encode(xt[idx])
                    near = net.encode(xt[unique])[1][inverse].reshape(len(idx), -1, 48)
                    logits = net.classify(
                        h, key, near, yt[ids], dt[idx], dt[ids], ids
                    )
                    loss = F.cross_entropy(logits, yt[idx], label_smoothing=0.018)
                    loss = loss + 0.18 * F.cross_entropy(net.base(h), yt[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                    opt.step()
                    if time.monotonic() >= end:
                        break
                net.eval()
                with torch.no_grad():
                    bank = self._bank(net, xt)
                    logits = torch.cat([
                        self._infer(net, x[v], data[v], loc[v], bank, dt, lt,
                                    norms, yt, k)
                        for v in valid.split(192)
                    ])
                    metric = F.cross_entropy(logits, y[valid]).item()
                if metric < best - 0.0004:
                    best = metric
                    best_state = {
                        name: p.detach().clone() for name, p in net.state_dict().items()
                    }
                    stale = 0
                else:
                    stale += 1
                if time.monotonic() >= end:
                    break
                if stale >= 12:
                    if lr < 0.0003:
                        break
                    lr *= 0.4
                    for group in opt.param_groups:
                        group["lr"] = lr
                    net.load_state_dict(best_state)
                    stale = 0
            if best_state is not None:
                net.load_state_dict(best_state)
            net.eval()
            with torch.no_grad():
                bank = self._bank(net, x)
            self.members.append(
                (feat, net, bank, loc, loc.square().sum(1), k, elev_scale, water_scale)
            )
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        raw = torch.as_tensor(
            np.ascontiguousarray(X, dtype=np.float32), device=self.device
        )
        result = []
        for part in raw.split(32):
            n = len(part)
            if n < 32:
                part = torch.cat((part, part[-1:].expand(32 - n, -1)), dim=0)
            data = _pair_data(part)
            scores = torch.zeros((32, 7), device=self.device)
            for feat, net, bank, loc, norms, k, es, ws in self.members:
                logits = self._infer(
                    net, feat(part), data, _locations(part, es, ws), bank,
                    self.data, loc, norms, self.labels, k
                )
                scores.add_(logits.softmax(1))
            result.append(scores[:n].argmax(1))
        return torch.cat(result).cpu().numpy()
