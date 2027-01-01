import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Terrain:
    def __init__(self, raw, bins):
        v = self.numeric(raw)
        quantiles = torch.linspace(0, 1, bins + 1, device=raw.device)
        knots = torch.quantile(v, quantiles, dim=0).T.contiguous()
        self.left = knots[:, :-1].contiguous()
        self.span = knots.diff(dim=1).clamp_min(1e-5)
        self.mean = v.mean(0)
        self.scale = v.std(0, unbiased=False).clamp_min(0.025)

    @staticmethod
    def numeric(raw):
        elev, aspect, slope, water, vertical, road, am, noon, pm, fire = raw[:, :10].unbind(1)
        direction = torch.deg2rad(aspect)
        grade = torch.deg2rad(slope)
        east = grade.sin() * direction.sin()
        north = grade.sin() * direction.cos()
        extra = torch.stack((
            east, north, direction.sin(), direction.cos(),
            elev - vertical, torch.hypot(water, vertical),
            torch.atan2(vertical, water.clamp_min(1)),
            road - fire, road + fire, torch.minimum(road, fire),
            am - pm, noon - am, water + road, water + fire,
        ), dim=1)
        return torch.cat((raw[:, :10], extra), dim=1)

    def __call__(self, raw):
        v = self.numeric(raw)
        scaled = ((v - self.mean) / self.scale).clamp(-6, 6)
        ramps = ((v.unsqueeze(2) - self.left) / self.span).clamp(0, 1)
        soil = raw[:, 14:]
        groups = torch.stack((
            soil[:, :6].sum(1), soil[:, 6:8].sum(1), soil[:, 8:13].sum(1),
            soil[:, 13:15].sum(1), soil[:, 15:17].sum(1),
            soil[:, 17:34].sum(1), soil[:, 34:].sum(1),
        ), dim=1)
        return torch.cat((scaled, ramps.flatten(1), raw[:, 10:] * 3, groups * 2), dim=1)


def _location(raw, variant):
    elev, water, height, road, fire = raw[:, [0, 3, 4, 5, 9]].unbind(1)
    slope = torch.deg2rad(raw[:, 2]).sin()
    angle = torch.deg2rad(raw[:, 1])
    vertical_scale = (75., 110., 90.)[variant]
    water_scale = (210., 330., 165.)[variant]
    coords = torch.stack((
        (elev - 2500.) / vertical_scale,
        road / 300., fire / 300., water / water_scale,
        height / 95., slope * angle.sin(), slope * angle.cos(),
    ), dim=1)
    return torch.cat((coords, raw[:, 10:14] * 12., raw[:, 14:] * 0.45), dim=1)


class _Residual(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(2 * width, width),
        )

    def forward(self, x):
        return x + self.layers(x)


class _LocalNet(nn.Module):
    def __init__(self, features, width, dropout):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(features, width), _Residual(width, dropout))
        self.key = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48))
        self.log_temperature = nn.Parameter(torch.tensor(3.8))
        self.pair = nn.Sequential(nn.Linear(48 + 7 + 3, 64), nn.SiLU(), nn.Linear(64, 2))
        self.change = nn.Sequential(nn.Linear(48 + 7, 64), nn.SiLU(), nn.Linear(64, width))
        self.label_embedding = nn.Embedding(7, width)
        self.merge = nn.Linear(2 * width, width)
        self.readout = nn.Sequential(
            _Residual(width, dropout), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 7)
        )
        self.vote_weight = nn.Parameter(torch.tensor([0.4, 0.4]))

    def encode(self, x):
        h = self.encoder(x)
        return h, F.normalize(self.key(h), dim=-1)

    def classify(self, h, q, neighbor_keys, loc, neighbor_loc, neighbor_labels):
        difference = q[:, None] - neighbor_keys
        dist = difference.square().sum(-1)
        displacement = loc[:, None, :7] - neighbor_loc[:, :, :7]
        spatial_dist = displacement.square().sum(-1).clamp_min(1e-12).sqrt()
        area = (loc[:, None, 7:11] * neighbor_loc[:, :, 7:11]).sum(-1) / 144.
        soil = (loc[:, None, 11:] * neighbor_loc[:, :, 11:]).sum(-1) / (0.45 ** 2)
        displacement = displacement.sign() * displacement.abs().log1p()
        pair = torch.cat((difference, displacement), dim=-1)
        evidence = torch.stack((spatial_dist.log1p(), area, soil), dim=-1)
        adjustment = self.pair(torch.cat((pair, evidence), dim=-1))
        semantic = -0.5 * self.log_temperature.clamp(2, 5).exp() * dist
        geographic = -2.5 * spatial_dist.log1p() - 4. * (1. - area)
        scores = torch.stack((semantic, geographic - 2. * dist), dim=-1) + adjustment
        weights = scores.softmax(dim=1).transpose(1, 2)
        values = self.label_embedding(neighbor_labels) + self.change(pair)
        context = torch.bmm(weights, values).flatten(1)
        votes = torch.bmm(weights, F.one_hot(neighbor_labels, 7).to(q.dtype))
        return self.readout(h + self.merge(context)) + (
            self.vote_weight[None, :, None] * (votes + 0.018).log()
        ).sum(1)


def _nearest(loc, bank, count, exclude=None):
    scores = 2. * (loc @ bank.T) - bank.square().sum(1)
    if exclude is not None:
        scores.scatter_(1, exclude[:, None], -torch.inf)
    return scores.topk(count, dim=1).indices


def _semantic(q, bank, count, spatial, exclude=None):
    scores = q @ bank.T
    scores.scatter_(1, spatial, -torch.inf)
    if exclude is not None:
        scores.scatter_(1, exclude[:, None], -torch.inf)
    return scores.topk(count, dim=1).indices


class Classifier:
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            budget = min(40 * 2**30, free - 4 * 2**30)
            if budget <= 0:
                raise RuntimeError("Insufficient free GPU memory")
            torch.cuda.set_per_process_memory_fraction(budget / total)
            torch.backends.cuda.matmul.allow_tf32 = False
        raw = torch.as_tensor(np.ascontiguousarray(X_train, dtype=np.float32), device=self.device)
        self.labels = torch.as_tensor(np.ascontiguousarray(y_train, dtype=np.int64), device=self.device)
        self.members = []
        n = len(raw)
        all_ids = torch.arange(n, device=self.device)
        settings = (
            (20, 160, 0.12, 16, 20), (32, 192, 0.15, 24, 16),
            (14, 160, 0.10, 16, 28), (24, 192, 0.14, 24, 24),
            (18, 192, 0.16, 20, 16), (28, 160, 0.12, 16, 24),
        )
        for member, (bins, width, dropout, ks, km) in enumerate(settings):
            remaining = started + 4150. - time.monotonic()
            if self.members and remaining < 100:
                break
            variant = member % 3
            transform = _Terrain(raw, bins)
            x = transform(raw)
            loc = _location(raw, variant)
            spatial = torch.cat([
                _nearest(loc[ids], loc, ks, ids) for ids in all_ids.split(512)
            ])
            net = _LocalNet(x.shape[1], width, dropout).to(self.device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.012)
            deadline = time.monotonic() + remaining / (len(settings) - member)
            train_start = time.monotonic()
            for epoch in range(100):
                fraction = max(epoch / 100., (time.monotonic() - train_start) /
                               max(1., deadline - train_start))
                lr = 0.00115 * min(1., (epoch + 1) / 4.) * (
                    0.075 + 0.925 * (1. + math.cos(math.pi * min(1., fraction))) / 2.
                )
                opt.param_groups[0]["lr"] = lr
                net.eval()
                with torch.no_grad():
                    keys = torch.cat([net.encode(chunk)[1] for chunk in x.split(512)])
                    semantic = torch.cat([
                        _semantic(keys[ids], keys, km, spatial[ids], ids)
                        for ids in all_ids.split(512)
                    ])
                    neighbors = torch.cat((spatial, semantic), dim=1)
                net.train()
                for ids in torch.randperm(n, device=self.device).split(256):
                    near = neighbors[ids]
                    h, q = net.encode(x[ids])
                    # Refresh a subset with gradients while retaining a full retrieval bank.
                    refreshed = near[:, ::4].reshape(-1)
                    unique, inverse = refreshed.unique(return_inverse=True)
                    nearby_keys = keys[near]
                    nearby_keys[:, ::4] = net.encode(x[unique])[1][inverse].reshape(
                        len(ids), -1, q.shape[1]
                    )
                    logits = net.classify(h, q, nearby_keys, loc[ids], loc[near], self.labels[near])
                    loss = F.cross_entropy(logits, self.labels[ids], label_smoothing=0.025)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 3.)
                    opt.step()
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() >= deadline:
                    break
            net.eval()
            with torch.no_grad():
                bank = torch.cat([net.encode(chunk)[1] for chunk in x.split(512)])
            self.members.append((transform, net, bank, loc, variant, ks, km))
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for offset in range(0, len(X), 16):
            chunk = np.ascontiguousarray(X[offset:offset + 16], dtype=np.float32)
            size = len(chunk)
            raw = torch.zeros((16, 54), dtype=torch.float32, device=self.device)
            raw[:size].copy_(torch.from_numpy(chunk))
            prob = raw.new_zeros((16, 7))
            for transform, net, bank, locations, variant, ks, km in self.members:
                loc = _location(raw, variant)
                h, q = net.encode(transform(raw))
                spatial = _nearest(loc, locations, ks)
                semantic = _semantic(q, bank, km, spatial)
                near = torch.cat((spatial, semantic), dim=1)
                logits = net.classify(h, q, bank[near], loc, locations[near], self.labels[near])
                prob.add_(logits.softmax(1))
            result[offset:offset + size] = prob[:size].argmax(1).cpu().numpy()
        return result
