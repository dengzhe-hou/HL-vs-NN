import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Terrain:
    def __init__(self, raw, bins):
        values = self.continuous(raw)
        self.mean = values.mean(0)
        self.scale = values.std(0, unbiased=False).clamp_min(0.01)
        levels = torch.linspace(0, 1, bins + 1, device=raw.device)
        edges = torch.quantile(values, levels, dim=0).T.contiguous()
        self.left = edges[:, :-1]
        self.width = (edges[:, 1:] - self.left).clamp_min(
            0.001 * self.scale[:, None]
        )

    @staticmethod
    def continuous(x):
        elevation, aspect, slope, water, height, road, am, noon, pm, fire = x[:, :10].T
        angle = torch.deg2rad(aspect)
        tilt = torch.deg2rad(slope).sin()
        extra = torch.stack(
            (
                angle.sin(), angle.cos(), tilt * angle.sin(), tilt * angle.cos(),
                elevation - height, torch.hypot(water, height),
                torch.atan2(height, water + 1), road + fire, road - fire,
                road + water, fire + water, am - pm, noon - (am + pm) * 0.5,
            ),
            dim=1,
        )
        return torch.cat((x[:, :10], extra), dim=1)

    def __call__(self, raw):
        values = self.continuous(raw)
        pieces = ((values[:, :, None] - self.left) / self.width).clamp(0, 1)
        return torch.cat(
            (((values - self.mean) / self.scale).clamp(-7, 7),
             pieces.flatten(1) - 0.5, raw[:, 10:] * 2),
            dim=1,
        )


def _location(raw, elevation_scale):
    elevation, water, height, road, fire = raw[:, [0, 3, 4, 5, 9]].T
    coords = torch.stack(
        ((elevation - 2700) / elevation_scale, (road - 2200) / 300,
         (fire - 1800) / 300, water / 350, (elevation - height - 2700) / 120),
        dim=1,
    )
    return torch.cat((coords, raw[:, 10:14] * 16), dim=1)


def _pair_data(raw):
    aspect = torch.deg2rad(raw[:, 1])
    tilt = torch.deg2rad(raw[:, 2]).sin()
    return torch.stack(
        (raw[:, 0] / 40, raw[:, 3] / 80, raw[:, 4] / 30,
         raw[:, 5] / 100, raw[:, 9] / 100, tilt * aspect.sin() * 5,
         tilt * aspect.cos() * 5, (raw[:, 0] - raw[:, 4]) / 40,
         raw[:, 14:].argmax(1).float(), raw[:, 10:14].argmax(1).float()),
        dim=1,
    )


def _location_neighbors(query, reference, count, exclude_self=False):
    ref_norm = reference.square().sum(1)
    parts = []
    for start in range(0, len(query), 256):
        part = query[start:start + 256]
        score = 2 * (part @ reference.T) - ref_norm
        if exclude_self:
            score[:, start:start + len(part)].fill_diagonal_(-torch.inf)
        parts.append(score.topk(count, dim=1).indices)
    return torch.cat(parts)


class _Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.branch = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(2 * width, width),
        )

    def forward(self, x):
        return x + self.branch(x)


class _Model(nn.Module):
    def __init__(self, inputs, width, dropout, neighbors):
        super().__init__()
        self.neighbors = neighbors
        self.encoder = nn.Sequential(
            nn.Linear(inputs, width), _Block(width, dropout),
            _Block(width, dropout), nn.LayerNorm(width),
        )
        self.key = nn.Linear(width, 48)
        self.base = nn.Linear(width, 7)
        self.labels = nn.Embedding(7, 32)
        self.offset = nn.Sequential(nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, 32))
        self.local = nn.Sequential(nn.Linear(19, 64), nn.SiLU(), nn.Linear(64, 33))
        self.readout = nn.Sequential(
            nn.Linear(width + 80, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(width, 7),
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(18.0)))
        self.vote = nn.Parameter(torch.tensor([0.45, 0.45]))

    def encode(self, x):
        h = self.encoder(x)
        return h, F.normalize(self.key(h), dim=1)

    def forward(self, h, key, near, labels, query_data, near_data, local_labels):
        diff = key[:, None] - near
        score = -diff.square().sum(-1) * self.log_temp.exp().clamp(3, 80)
        weight = score.softmax(1).unsqueeze(-1)
        learned = (weight * (self.labels(labels) + self.offset(diff * 5))).sum(1)
        vote = (weight * F.one_hot(labels, 7)).sum(1)

        delta = query_data[:, None, :8] - near_data[:, :, :8]
        signed = torch.asinh(delta)
        matches = (query_data[:, None, 8:] == near_data[:, :, 8:]).float()
        distance = delta[:, :, [0, 1, 3, 4]].abs().amax(-1, keepdim=True)
        pair = torch.cat((signed, signed.abs(), matches, distance.log1p()), dim=-1)
        local = self.local(pair)
        local_score = local[:, :, :1] - distance.log1p() * 2
        local_weight = local_score.softmax(1)
        local_pool = (local_weight * (self.labels(local_labels) + local[:, :, 1:])).sum(1)
        local_vote = (local_weight * F.one_hot(local_labels, 7)).sum(1)
        summary = torch.cat(
            (h, learned, local_pool, vote, local_vote, distance.amin(1).log1p(),
             local_weight.amax(1)), dim=1,
        )
        return (self.base(h) + self.readout(summary)
                + self.vote[0] * (vote + 0.025).log()
                + self.vote[1] * (local_vote + 0.025).log())


class Classifier:
    @staticmethod
    def _bank(net, x):
        return torch.cat([net.encode(chunk)[1] for chunk in x.split(512)])

    @staticmethod
    def _infer(net, x, data, bank, ref_data, labels, local_ids):
        h, key = net.encode(x)
        ids = (key @ bank.T).topk(net.neighbors, dim=1).indices
        return net(h, key, bank[ids], labels[ids], data, ref_data[local_ids],
                   labels[local_ids])

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        raw = torch.as_tensor(np.ascontiguousarray(X_train, dtype=np.float32),
                              device=self.device)
        self.y = torch.as_tensor(np.ascontiguousarray(y_train, dtype=np.int64),
                                 device=self.device)
        self.data = _pair_data(raw)
        self.members = []
        rng = np.random.default_rng(seed)
        folds = [[] for _ in range(14)]
        for label in np.unique(y_train):
            rows = rng.permutation(np.flatnonzero(y_train == label))
            for fold, part in zip(folds, np.array_split(rows, len(folds))):
                fold.extend(part.tolist())

        configs = (
            (16, 160, 0.12, 24, 65, 32), (24, 192, 0.15, 32, 95, 48),
            (12, 160, 0.10, 16, 45, 32), (20, 192, 0.17, 32, 120, 48),
            (32, 160, 0.12, 24, 80, 40), (16, 192, 0.15, 28, 55, 48),
        )
        for member, (bins, width, dropout, k, scale, local_k) in enumerate(configs):
            now = time.monotonic()
            remaining = start + 4090 - now
            if self.members and remaining < 45:
                break
            deadline = now + remaining / (len(configs) - member)
            valid = torch.tensor(folds[member], dtype=torch.long, device=self.device)
            mask = torch.ones(len(raw), dtype=torch.bool, device=self.device)
            mask[valid] = False
            feat = _Terrain(raw[mask], bins)
            x = feat(raw)
            xt, yt, dt = x[mask], self.y[mask], self.data[mask]
            xv, yv, dv = x[valid], self.y[valid], self.data[valid]
            loc = _location(raw, scale)
            train_loc = loc[mask]
            geo = _location_neighbors(train_loc, train_loc, local_k + 6, True)
            geo_val = _location_neighbors(loc[valid], train_loc, local_k)
            net = _Model(x.shape[1], width, dropout, k).to(self.device)
            lr = 0.0014
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.012,
                                    fused=self.device.type == "cuda")
            best = float("inf")
            best_state = None
            stale = 0
            for epoch in range(145):
                with torch.no_grad():
                    net.eval()
                    bank = self._bank(net, xt)
                    pools = []
                    for offset in range(0, len(bank), 384):
                        block = bank[offset:offset + 384]
                        sim = block @ bank.T
                        sim[:, offset:offset + len(block)].fill_diagonal_(-2)
                        pools.append(sim.topk(k + 8, dim=1).indices)
                    pools = torch.cat(pools)
                net.train()
                for rows in torch.randperm(len(xt), device=self.device).split(192):
                    pool = pools[rows]
                    ids = pool.gather(1, torch.rand_like(pool, dtype=torch.float32)
                                      .topk(k, dim=1).indices)
                    pool = geo[rows]
                    local_ids = pool.gather(1, torch.rand_like(pool, dtype=torch.float32)
                                            .topk(local_k, dim=1).indices)
                    h, key = net.encode(xt[rows])
                    unique, inverse = ids.flatten().unique(return_inverse=True)
                    near = net.encode(xt[unique])[1][inverse].reshape(len(rows), k, -1)
                    logits = net(h, key, near, yt[ids], dt[rows],
                                 dt[local_ids], yt[local_ids])
                    loss = (F.cross_entropy(logits, yt[rows], label_smoothing=0.02)
                            + 0.16 * F.cross_entropy(net.base(h), yt[rows]))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 3)
                    opt.step()
                    if time.monotonic() >= deadline:
                        break
                net.eval()
                with torch.no_grad():
                    bank = self._bank(net, xt)
                    logits = torch.cat([
                        self._infer(net, xb, db, bank, dt, yt, indices)
                        for xb, db, indices in zip(xv.split(128), dv.split(128),
                                                   geo_val.split(128))
                    ])
                    metric = F.cross_entropy(logits, yv).item()
                if metric < best - 0.0004:
                    best = metric
                    best_state = {n: p.detach().clone() for n, p in net.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                if time.monotonic() >= deadline:
                    break
                if stale >= 11:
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
            self.members.append((feat, net, bank, scale, loc, loc.square().sum(1), local_k))
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not len(X):
            return np.empty(0, dtype=np.int64)
        raw = torch.as_tensor(np.ascontiguousarray(X, dtype=np.float32),
                              device=self.device)
        predictions = []
        for chunk in raw.split(32):
            count = len(chunk)
            if count < 32:
                chunk = torch.cat((chunk, chunk[-1:].expand(32 - count, -1)))
            data = _pair_data(chunk)
            scores = torch.zeros((32, 7), device=self.device)
            for feat, net, bank, scale, loc, norm, local_k in self.members:
                proximity = 2 * (_location(chunk, scale) @ loc.T) - norm
                ids = proximity.topk(local_k, dim=1).indices
                logits = self._infer(net, feat(chunk), data, bank, self.data, self.y, ids)
                scores.add_(logits.softmax(1))
            predictions.append(scores[:count].argmax(1))
        return torch.cat(predictions).cpu().numpy()
