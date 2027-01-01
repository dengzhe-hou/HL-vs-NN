import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Features:
    def __init__(self, raw):
        z = self._continuous(raw)
        self.mean = z.mean(0)
        self.std = z.std(0, unbiased=False).clamp_min(1.0e-4)
        self.freq = raw[:, 10:].mean(0)
        self.scale = (self.freq * (1.0 - self.freq)).sqrt().clamp_min(0.22)

        groups = raw.new_zeros(40, 13)
        for i, (lo, hi) in enumerate((
            (0, 6), (6, 8), (8, 13), (13, 17),
            (17, 34), (34, 40),
        )):
            groups[lo:hi, i] = 1.0

        for i, (lo, hi) in enumerate((
            (0, 6), (6, 8), (8, 17), (17, 23),
            (23, 34), (34, 37), (37, 40),
        )):
            groups[lo:hi, 6 + i] = 1.0
        self.groups = groups

    @staticmethod
    def _continuous(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.0)
        slope = s * (math.pi / 180.0)
        sa, ca = angle.sin(), angle.cos()
        ss = slope.sin()
        hydro = (h.square() + v.square() + 1.0).sqrt()
        water = e - v

        return torch.stack((
            e, s, h, v, r, m, n, p, f,
            sa, ca, sa * ss, ca * ss,
            hydro, water,
            torch.log1p(h.clamp_min(0.0)),
            torch.log1p(r.clamp_min(0.0)),
            torch.log1p(f.clamp_min(0.0)),
            v.sign() * torch.log1p(v.abs()),
            r - f, r + f,
            torch.minimum(r, f),
            torch.maximum(r, f),
            r - h, f - h,
            m - p, m + p, m - n, n - p,
            v / hydro,
            torch.atan2(v, h + 1.0),
            torch.log((r + 50.0) / (f + 50.0)),
            (r.square() + f.square() + 1.0).sqrt(),
            h * ss, h * slope.tan().clamp_max(3.0),
            v - h * ss,
            e + v,
            torch.minimum(h, torch.minimum(r, f)),
            (m + 2.0 * n + p) / 4.0,
            (m - p).abs(),
            s * ca, s * sa,
            (v < 0.0).float(),
            (h == 0.0).float(),
            torch.log1p((r - f).abs()),
            torch.log1p((r - h).abs()),
            torch.log1p((f - h).abs()),
        ), dim=1)

    def __call__(self, raw):
        z = ((self._continuous(raw) - self.mean) / self.std).clamp(-6.0, 6.0)
        cat = (raw[:, 10:] - self.freq) / self.scale
        groups = raw[:, 14:] @ self.groups
        return torch.cat((z, cat, groups), dim=1)


class _Periodic(nn.Module):
    def __init__(self, dim, count, sigma, channels=4):
        super().__init__()
        self.dim = dim
        self.freq = nn.Parameter(torch.randn(dim, count) * sigma)
        self.phase = nn.Parameter(torch.zeros(dim, count))
        self.weight = nn.Parameter(
            torch.randn(dim, 2 * count, channels) / math.sqrt(count)
        )
        self.bias = nn.Parameter(torch.zeros(dim, channels))

    def forward(self, x):
        t = x[:, :self.dim, None] * self.freq + self.phase
        t = torch.cat((t.sin(), t.cos()), dim=-1)
        t = torch.einsum("bdf,dfc->bdc", t, self.weight)
        return F.silu(t + self.bias).flatten(1)


class _Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        z = self.drop(F.silu(self.fc1(self.norm(x))))
        return x + self.drop(self.fc2(z))


class _MLP(nn.Module):
    def __init__(self, dim, variant):
        super().__init__()
        width = (192, 256, 192, 256)[variant]
        self.periodic = _Periodic(
            15, 10, (3.0, 7.0, 14.0, 22.0)[variant]
        )
        self.input = nn.Linear(dim + 60, width)
        self.blocks = nn.Sequential(*[
            _Block(width, (0.17, 0.19, 0.16, 0.20)[variant])
            for _ in range((3, 3, 4, 3)[variant])
        ])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))

    def forward(self, x):
        h = self.input(torch.cat((x, self.periodic(x)), dim=1))
        return self.head(self.blocks(h))


class _Retrieval(nn.Module):
    def __init__(self, dim, variant):
        super().__init__()
        width = 160
        self.k = (48, 80, 112, 64)[variant]
        self.periodic = _Periodic(
            15, 8, (1.5, 3.0, 5.0, 8.0)[variant]
        )
        self.input = nn.Linear(dim + 60, width)
        self.encoder = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.key = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64))
        self.delta = nn.Sequential(
            nn.Linear(64, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
        )
        self.mix = nn.Linear(64 + 28 + 4, width)
        self.blocks = nn.Sequential(_Block(width, 0.16), _Block(width, 0.13))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))
        self.aux = nn.Linear(width, 7)
        self.log_scale = nn.Parameter(torch.tensor(-1.3))
        self.context_drop = (0.15, 0.23, 0.30, 0.20)[variant]

    def encode(self, x):
        h = self.input(torch.cat((x, self.periodic(x)), dim=1))
        h = h + self.encoder(h)
        return h, self.key(h)

    def forward(self, x, ref_x, ref_y, exclude=None, ref_key=None):
        if exclude is not None:
            all_h, keys = self.encode(ref_x)
            h, q = all_h[exclude], keys[exclude]
        else:
            h, q = self.encode(x)
            keys = ref_key if ref_key is not None else self.encode(ref_x)[1]

        with torch.no_grad():
            dist = (
                q.square().sum(1, keepdim=True)
                + keys.square().sum(1).unsqueeze(0)
                - 2.0 * (q @ keys.T)
            ).clamp_min_(0.0)
            if exclude is not None:
                dist.scatter_(1, exclude[:, None], float("inf"))
            k = min(self.k, keys.shape[0] - int(exclude is not None))
            idx = dist.topk(k, dim=1, largest=False, sorted=True).indices

        diff = q[:, None] - keys[idx]
        d = diff.square().sum(-1)
        logits = -d * self.log_scale.exp().clamp(0.03, 5.0)
        if self.training:
            mask = torch.rand_like(logits) < self.context_drop
            mask[:, -1] = False
            logits = logits.masked_fill(mask, -1.0e4)

        w = logits.softmax(1)
        w2 = (logits * 0.32).softmax(1)
        dy = ref_y[idx]
        votes = torch.bmm(w[:, None], dy).squeeze(1)
        broad = torch.bmm(w2[:, None], dy).squeeze(1)
        context = torch.bmm(w[:, None], self.delta(diff)).squeeze(1)
        stats = torch.stack((
            w.square().sum(1),
            w2.square().sum(1),
            torch.log1p((d * w).sum(1)),
            torch.log1p((d * w2).sum(1)),
        ), dim=1)
        features = torch.cat((
            context, votes, torch.log(votes + 0.01),
            broad, torch.log(broad + 0.01), stats
        ), dim=1)
        out = self.head(self.blocks(h + self.mix(features)))
        if self.training:
            return out, self.aux(h)
        return out


class _Geometry:
    def __init__(self, raw):
        self.coordinates = self._coordinates(raw)
        self.soil = raw[:, 14:].argmax(1)
        self.wilderness = raw[:, 10:14].argmax(1)
        self.k = min(144, len(raw) - 1)
        self.rel_k = min(64, self.k)
        self.scales = raw.new_tensor((
            60.0, 100.0, 40.0, 160.0, 160.0, 10.0, 30.0,
            25.0, 40.0, 12.0, 12.0, 70.0, 200.0, 200.0,
        ))
        self.pair_dim = 56
        self.eye = torch.eye(
            self.rel_k, dtype=torch.bool, device=raw.device
        )[None]

    @staticmethod
    def _coordinates(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        a = a * (math.pi / 180.0)
        return torch.stack((
            e, h, v, r, f, s, m, n, p,
            s * a.sin(), s * a.cos(),
            e - v, r - f, r + f,
        ), dim=1)

    def _make(self, x, exclude=None, relations=True):
        q = self._coordinates(x)
        c = self.coordinates
        soil = x[:, 14:].argmax(1)
        wild = x[:, 10:14].argmax(1)
        same_soil = soil[:, None] == self.soil[None, :]
        same_wild = wild[:, None] == self.wilderness[None, :]

        de = (q[:, None, 0] - c[None, :, 0]).abs()
        dh = (q[:, None, 1] - c[None, :, 1]).abs()
        dv = (q[:, None, 2] - c[None, :, 2]).abs()
        dr = (q[:, None, 3] - c[None, :, 3]).abs()
        df = (q[:, None, 4] - c[None, :, 4]).abs()
        dw = (q[:, None, 11] - c[None, :, 11]).abs()
        da = (
            (q[:, None, 9] - c[None, :, 9]).square()
            + (q[:, None, 10] - c[None, :, 10]).square()
        )

        geo = (
            (de / 65.0).square()
            + (dr / 210.0).square()
            + (df / 210.0).square()
            + (dh / 155.0).square()
            + (dv / 65.0).square()
            + (~same_wild).float() * 20.0
        )
        terrain = (
            (de / 110.0).square()
            + (dh / 230.0).square()
            + (dv / 85.0).square()
            + (dr / 850.0).square()
            + (df / 850.0).square()
            + da / 196.0
            + (~same_soil).float() * 3.5
            + (~same_wild).float() * 8.0
        )
        spatial = (
            (de / 55.0).square()
            + (dr / 150.0).square()
            + (df / 150.0).square()
            + (dh / 140.0).square()
            + (dw / 100.0).square()
            + da / 625.0
            + (~same_wild).float() * 30.0
        )
        score = torch.minimum(
            geo + (~same_soil).float(),
            terrain * 2.25,
        )
        score = torch.minimum(score, 0.90 * spatial + 0.15)
        if exclude is not None:
            score.scatter_(1, exclude[:, None], float("inf"))
        selected, idx = score.topk(
            self.k, dim=1, largest=False, sorted=True
        )

        neighbors = c[idx]
        delta = q[:, None, :] - neighbors
        normalized = delta / self.scales
        absolute = torch.log1p(normalized.abs())
        signed = normalized.sign() * absolute

        de = delta[:, :, 0].abs()
        dh = delta[:, :, 1].abs()
        dv = delta[:, :, 2].abs()
        dr = delta[:, :, 3].abs()
        df = delta[:, :, 4].abs()
        dw = delta[:, :, 11].abs()
        ds = (delta[:, :, 9].square() + delta[:, :, 10].square()).sqrt()
        lower = torch.maximum(torch.maximum(dr, df), dh)
        radial = (dr.square() + df.square() + dh.square() + 1.0).sqrt()
        slope_mean = (q[:, None, 5] + neighbors[:, :, 5]) * (math.pi / 360.0)
        slope_mean = slope_mean.tan().clamp_max(2.0)
        slope_cos = (
            q[:, None, 9] * neighbors[:, :, 9]
            + q[:, None, 10] * neighbors[:, :, 10]
        ) / (q[:, None, 5] * neighbors[:, :, 5] + 1.0)

        extras = torch.stack((
            same_soil.gather(1, idx).float(),
            same_wild.gather(1, idx).float(),
            torch.log1p(geo.gather(1, idx)),
            torch.log1p(terrain.gather(1, idx)),
            torch.log1p(selected),
            torch.log1p(de / 10.0),
            torch.log1p(dr / 30.0),
            torch.log1p(df / 30.0),
            torch.log1p(dh / 30.0),
            torch.log1p(torch.maximum(dr, df) / 50.0),
            (de < 15.0).float(),
            (dh < 15.0).float(),
            torch.log1p(spatial.gather(1, idx)),
            torch.log1p(lower / 30.0),
            torch.log1p(radial / 60.0),
            torch.log1p(dw / 12.0),
            torch.log1p(dv / 10.0),
            torch.log1p(ds / 5.0),
            slope_cos,
            torch.log1p(de / (5.0 + lower * slope_mean)),
            torch.log1p(de / (5.0 + radial * 0.15)),
            torch.log1p((de - slope_mean * lower).abs() / 20.0),
            (dw < 5.0).float(),
            (lower < 31.0).float(),
            (lower < 61.0).float(),
            torch.log1p(torch.minimum(dr, df) / 30.0),
            torch.log1p((dr - df).abs() / 30.0),
            torch.log1p((dh - lower).abs() / 30.0),
        ), dim=-1)

        pair = torch.cat((signed, absolute, extras), dim=-1)
        rel = None
        if relations:
            rel = self._relations(neighbors[:, :self.rel_k], idx[:, :self.rel_k])
        return idx, pair, rel

    def _relations(self, c, idx):
        def square_delta(j, scale):
            v = c[:, :, j] / scale
            return (v[:, :, None] - v[:, None, :]).square()

        dist = (
            square_delta(0, 60.0)
            + square_delta(1, 145.0)
            + square_delta(2, 60.0)
            + square_delta(3, 185.0)
            + square_delta(4, 185.0)
            + square_delta(9, 23.0)
            + square_delta(10, 23.0)
        )
        soil = self.soil[idx]
        wild = self.wilderness[idx]
        dist = dist + (soil[:, :, None] != soil[:, None, :]).float() * 0.75
        dist = dist + (wild[:, :, None] != wild[:, None, :]).float() * 20.0
        dist.masked_fill_(self.eye, 1000.0)
        return dist.to(torch.float16)

    @torch.no_grad()
    def prepare(self, x, training=False, chunk=192):
        indices, pairs, relations = [], [], []
        for i in range(0, len(x), chunk):
            xb = x[i:i + chunk]
            exclude = None
            if training:
                exclude = torch.arange(i, i + len(xb), device=x.device)
            idx, pair, rel = self._make(xb, exclude)
            indices.append(idx)
            pairs.append(pair)
            relations.append(rel)
        return torch.cat(indices), torch.cat(pairs), torch.cat(relations)


class _PairNet(nn.Module):
    def __init__(self, dim, pair_dim, variant):
        super().__init__()
        self.k = (80, 144, 112, 64)[variant]
        self.drop_rate = (0.16, 0.26, 0.21, 0.12)[variant]
        self.periodic = _Periodic(
            15, 8, (2.0, 4.0, 7.0, 11.0)[variant]
        )
        self.input = nn.Linear(dim + 60, 160)
        self.query = nn.Sequential(
            nn.LayerNorm(160), nn.Linear(160, 24), nn.SiLU()
        )
        self.pair_input = nn.Linear(pair_dim, 80)
        self.query_input = nn.Linear(24, 80, bias=False)
        self.pair_hidden = nn.Sequential(
            nn.SiLU(), nn.Linear(80, 80), nn.SiLU()
        )
        self.attention = nn.Linear(80, 8)
        self.value = nn.Linear(80, 16)
        self.context = nn.Sequential(
            nn.Linear(8 * 7 * 2 + 8 * 16 + 16, 192),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(192, 160),
        )
        self.blocks = nn.Sequential(_Block(160, 0.15), _Block(160, 0.13))
        self.head = nn.Sequential(nn.LayerNorm(160), nn.Linear(160, 7))
        self.aux = nn.Linear(160, 7)
        self.prior = nn.Parameter(torch.tensor((
            2.0, 0.8, 0.3, 0.0, 1.0, 0.1, 0.5, 0.0
        )))
        self.local_prior = nn.Parameter(torch.tensor((
            0.0, 0.3, 0.0, 0.0, 0.3, 0.0, 1.0, 0.0
        )))

    def forward(self, x, idx, pair, labels):
        idx = idx[:, :self.k]
        pair = pair[:, :self.k]
        h = self.input(torch.cat((x, self.periodic(x)), dim=1))
        q = self.query(h)
        z = self.pair_input(pair) + self.query_input(q)[:, None, :]
        z = self.pair_hidden(z)
        score = (
            self.attention(z)
            - pair[:, :, 32:33] * self.prior
            - pair[:, :, 41:42] * self.local_prior
        )
        if self.training:
            mask = torch.rand(
                score.size(0), score.size(1), 1, device=score.device
            ) < self.drop_rate
            mask[:, -1] = False
            score = score.masked_fill(mask, -1.0e4)
        weights = score.transpose(1, 2).softmax(-1)
        votes = torch.bmm(weights, labels[idx])
        summary = torch.bmm(weights, self.value(z))
        strength = weights.square().sum(-1)
        radius = torch.bmm(weights, pair[:, :, 32:33]).squeeze(-1)
        ctx = torch.cat((
            votes.flatten(1),
            torch.log(votes + 0.012).flatten(1),
            summary.flatten(1),
            strength, radius,
        ), dim=1)
        out = self.head(self.blocks(h + self.context(ctx)))
        if self.training:
            return out, self.aux(h)
        return out


class _RelationalNet(nn.Module):
    def __init__(self, dim, pair_dim, variant):
        super().__init__()
        self.drop_rate = (0.12, 0.22, 0.30, 0.17)[variant]
        self.k = (48, 64, 64, 40)[variant]
        self.periodic = _Periodic(
            15, 8, (1.8, 4.0, 7.0, 10.0)[variant]
        )
        self.input = nn.Linear(dim + 60, 160)
        self.query = nn.Sequential(
            nn.LayerNorm(160), nn.Linear(160, 32), nn.SiLU()
        )
        self.edge = nn.Linear(pair_dim, 80)
        self.qedge = nn.Linear(32, 80, bias=False)
        self.edge_hidden = nn.Sequential(
            nn.SiLU(), nn.Linear(80, 80), nn.SiLU()
        )
        self.message = nn.Linear(80, 16)
        self.relation = nn.Sequential(
            nn.Linear(80 + 32 + 12, 96),
            nn.SiLU(),
            nn.Linear(96, 80),
            nn.SiLU(),
        )
        self.attention = nn.Linear(80, 8)
        self.value = nn.Linear(80, 16)
        self.class_value = nn.Linear(80, 12)
        self.class_query = nn.Linear(160, 24)
        self.class_head = nn.Sequential(
            nn.Linear(8 * 2 + 12 * 2 + 24 + 3, 64),
            nn.SiLU(),
            nn.Dropout(0.11),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.context = nn.Sequential(
            nn.Linear(8 * 7 * 2 + 8 * 16 + 16, 192),
            nn.SiLU(),
            nn.Dropout(0.13),
            nn.Linear(192, 160),
        )
        self.blocks = nn.Sequential(_Block(160, 0.16), _Block(160, 0.13))
        self.head = nn.Sequential(nn.LayerNorm(160), nn.Linear(160, 7))
        self.aux = nn.Linear(160, 7)
        self.prior = nn.Parameter(torch.tensor((
            2.3, 1.0, 0.5, 0.0, 1.4, 0.1, 0.3, 0.0
        )))
        self.rel_scale = nn.Parameter(torch.tensor((0.4, -1.4)))
        self.class_scale = nn.Parameter(torch.tensor(0.65))

    def forward(self, x, idx, pair, rel, labels):
        k = min(self.k, rel.shape[1])
        idx = idx[:, :k]
        pair = pair[:, :k]
        rel = rel[:, :k, :k].float()
        batch = len(x)

        h = self.input(torch.cat((x, self.periodic(x)), dim=1))
        q = self.query(h)
        z = self.edge_hidden(self.edge(pair) + self.qedge(q)[:, None])
        y = labels[idx]

        if self.training:
            keep = torch.rand(batch, k, device=x.device) >= self.drop_rate
            keep[:, -1] = True
        else:
            keep = torch.ones(batch, k, dtype=torch.bool, device=x.device)

        message = self.message(z)
        rel_features = []
        messages = []
        scale = self.rel_scale.exp().clamp(0.04, 5.0)

        for j in range(2):
            affinity = (-rel * scale[j]).exp() * keep[:, None, :]
            mass = affinity.sum(-1, keepdim=True)
            w = affinity / (mass + 0.025)
            local = torch.bmm(w, y)
            same = (local * y).sum(-1, keepdim=True)
            consensus = local.square().sum(-1, keepdim=True)
            peak = local.amax(-1, keepdim=True)
            eff = w.square().sum(-1, keepdim=True)
            rel_features.extend((
                torch.log1p(mass),
                same,
                consensus,
                peak,
                eff,
                torch.log1p(mass * same),
            ))
            messages.append(torch.bmm(w, message))

        z = self.relation(torch.cat((z, *messages, *rel_features), dim=-1))
        score = self.attention(z) - pair[:, :, 32:33] * self.prior
        score = score.masked_fill(~keep[:, :, None], -1.0e4)

        weights = score.transpose(1, 2).softmax(-1)
        votes = torch.bmm(weights, y)
        summary = torch.bmm(weights, self.value(z))
        strength = weights.square().sum(-1)
        radius = torch.bmm(weights, pair[:, :, 32:33]).squeeze(-1)
        ctx = torch.cat((
            votes.flatten(1),
            torch.log(votes + 0.012).flatten(1),
            summary.flatten(1),
            strength, radius,
        ), dim=1)
        hidden = self.blocks(h + self.context(ctx))
        global_logits = self.head(hidden)

        cv = self.class_value(z)
        class_counts = (y * keep[:, :, None]).sum(1)
        class_mask = y.transpose(1, 2) * keep[:, None, :]
        local_weight = class_mask * weights[:, 0:1]
        broad_weight = class_mask * weights[:, 3:4]
        local_values = torch.bmm(local_weight, cv)
        local_values = local_values / (local_weight.sum(-1, keepdim=True) + 0.015)
        broad_values = torch.bmm(broad_weight, cv)
        broad_values = broad_values / (broad_weight.sum(-1, keepdim=True) + 0.015)
        nearest = pair[:, None, :, 32].masked_fill(
            class_mask == 0.0, 10.0
        ).amin(-1)
        class_stats = torch.stack((
            torch.log1p(class_counts),
            nearest.clamp_max(6.0),
            (class_counts > 0.0).float(),
        ), dim=-1)
        class_q = self.class_query(hidden)[:, None].expand(-1, 7, -1)
        class_features = torch.cat((
            votes.transpose(1, 2),
            torch.log(votes + 0.012).transpose(1, 2),
            local_values, broad_values, class_q, class_stats,
        ), dim=-1)
        correction = self.class_head(class_features).squeeze(-1)
        out = global_logits + self.class_scale * correction
        if self.training:
            return out, self.aux(h)
        return out


class Classifier:
    def __init__(self):
        self.models = []
        self.device = None

    def _seed(self, seed):
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

    def _build(self, family, variant, dim):
        if family == 0:
            model = _PairNet(dim, 56, variant)
        elif family == 1:
            model = _RelationalNet(dim, 56, variant)
        elif family == 2:
            model = _Retrieval(dim, variant)
        else:
            model = _MLP(dim, variant)
        return model.to(self.device)

    @staticmethod
    def _forward(model, family, x, ref_x, ref_y, pairs, ix, key=None):
        if family == 0:
            return model(x, pairs[0][ix], pairs[1][ix], ref_y)
        if family == 1:
            return model(x, pairs[0][ix], pairs[1][ix], pairs[2][ix], ref_y)
        if family == 2:
            return model(x, ref_x, ref_y, ref_key=key)
        return model(x)

    @torch.no_grad()
    def _evaluate(self, model, family, x, ref_x, ref_y, pairs):
        model.eval()
        key = model.encode(ref_x)[1] if family == 2 else None
        outputs = []
        for i in range(0, len(x), 256):
            ix = slice(i, i + 256)
            outputs.append(self._forward(
                model, family, x[ix], ref_x, ref_y, pairs, ix, key
            ))
        return torch.cat(outputs)

    def _train(self, family, variant, seed, x, y, onehot, pairs,
               epochs, schedule_epochs, validation=None, checkpoints=(),
               stop_time=None):
        self._seed(seed)
        model = self._build(family, variant, x.shape[1])
        lr = (0.0019, 0.00175, 0.0018, 0.0021)[family]
        batch = (256, 256, 256, 256)[family]
        opt = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=0.012,
            fused=self.device.type == "cuda"
        )
        records = []
        n = len(y)
        deadline = self.deadline if stop_time is None else min(
            self.deadline, stop_time
        )
        smoothing = (0.010, 0.010, 0.012, 0.018)[family]
        aux_weight = (0.16, 0.13, 0.15, 0.0)[family]

        for epoch in range(1, epochs + 1):
            model.train()
            progress = (epoch - 1) / max(1, schedule_epochs - 1)
            warmup = min(1.0, epoch / 4.0)
            factor = 0.07 + 0.93 * 0.5 * (1.0 + math.cos(math.pi * progress))
            opt.param_groups[0]["lr"] = lr * warmup * factor
            order = torch.randperm(n, device=self.device)

            for ix in order.split(batch):
                opt.zero_grad(set_to_none=True)
                if family == 0:
                    pred, aux = model(x[ix], pairs[0][ix], pairs[1][ix], onehot)
                elif family == 1:
                    pred, aux = model(
                        x[ix], pairs[0][ix], pairs[1][ix], pairs[2][ix], onehot
                    )
                elif family == 2:
                    pred, aux = model(x[ix], x, onehot, exclude=ix)
                else:
                    pred = model(x[ix])

                loss = F.cross_entropy(pred, y[ix], label_smoothing=smoothing)
                if family != 3:
                    loss = loss + aux_weight * F.cross_entropy(aux, y[ix])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 2.0, foreach=True
                )
                opt.step()

            if validation is not None and epoch in checkpoints:
                vx, vpairs = validation
                records.append(self._evaluate(
                    model, family, vx, x, onehot, vpairs
                ).detach())

            if epoch % 4 == 0 or epoch == epochs:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() >= deadline:
                    break

        model.eval()
        return model, records, epoch

    def _folds(self, y, seed):
        rng = np.random.default_rng(seed + 817)
        folds = [[] for _ in range(5)]
        for c in range(7):
            ids = np.flatnonzero(y == c)
            rng.shuffle(ids)
            for j, group in enumerate(np.array_split(ids, 5)):
                folds[j].extend(group.tolist())
        for j in range(3):
            tr = []
            for k in range(5):
                if k != j:
                    tr.extend(folds[k])
            va = list(folds[j])
            rng.shuffle(tr)
            rng.shuffle(va)
            yield (
                torch.as_tensor(tr, dtype=torch.long, device=self.device),
                torch.as_tensor(va, dtype=torch.long, device=self.device),
            )

    def _calibrate(self, folds, checkpoints):
        targets = torch.cat([entry[1] for entry in folds])
        rows = torch.arange(len(targets), device=self.device)
        temperatures = (
            0.65, 0.72, 0.80, 0.88, 0.96,
            1.04, 1.13, 1.23, 1.35, 1.50, 1.70,
        )
        best_epochs = []
        best_temps = []
        family_probs = []

        for family in range(4):
            candidate_probs = []
            candidate_scores = []
            for j, ep in enumerate(checkpoints):
                for temp in temperatures:
                    pieces = []
                    for predictions, _ in folds:
                        logits = predictions[family][:, j]
                        pieces.append((logits / temp).softmax(-1).mean(0))
                    p = torch.cat(pieces)
                    nll = -p[rows, targets].clamp_min(1.0e-8).log().mean()
                    brier = (p - F.one_hot(targets, 7).float()).square().sum(1).mean()
                    candidate_scores.append(nll + 0.30 * brier)
                    candidate_probs.append(p)

            scores = torch.stack(candidate_scores)
            best = int(scores.argmin().item())
            j, t = divmod(best, len(temperatures))
            best_epochs.append(checkpoints[j])
            best_temps.append(temperatures[t])
            family_probs.append(candidate_probs[best])

        probabilities = torch.stack(family_probs).detach()
        initial = probabilities.new_tensor((0.37, 0.36, 0.19, 0.08))
        params = initial.log().clone().requires_grad_(True)
        bias = torch.zeros(7, device=self.device, requires_grad=True)
        opt = torch.optim.Adam([params, bias], lr=0.045)
        target_onehot = F.one_hot(targets, 7).float()

        for _ in range(160):
            opt.zero_grad(set_to_none=True)
            w = params.softmax(0)
            mix = (probabilities * w[:, None, None]).sum(0)
            centered = bias - bias.mean()
            logits = mix.clamp_min(1.0e-8).log() + centered
            p = logits.softmax(1)
            loss = F.cross_entropy(logits, targets)
            loss = loss + 0.30 * (p - target_onehot).square().sum(1).mean()
            loss = loss + 0.009 * (w - initial).square().sum()
            loss = loss + 0.035 * centered.square().sum()
            loss.backward()
            opt.step()

        w = 0.97 * params.detach().softmax(0) + 0.03 * initial
        bias = (bias.detach() - bias.detach().mean()).clamp(-0.22, 0.22)
        return best_epochs, best_temps, w.cpu().tolist(), bias * 0.75

    def _validation(self, raw, y, onehot, labels_np, seed, checkpoints, schedule):
        completed_folds = []
        cutoff = self.start + 1400.0
        for fold_id, (ti, vi) in enumerate(self._folds(labels_np, seed)):
            if time.monotonic() >= cutoff:
                break
            traw, vraw = raw[ti], raw[vi]
            prep = _Features(traw)
            tx, vx = prep(traw), prep(vraw)
            ty, vy = y[ti], y[vi]
            to = onehot[ti]
            geometry = _Geometry(traw)
            tpairs = geometry.prepare(traw, training=True)
            vpairs = geometry.prepare(vraw)
            predictions = [[] for _ in range(4)]
            stop = False

            for repeat in range(2):
                for family in (0, 1, 2, 3):
                    if time.monotonic() >= cutoff:
                        stop = True
                        break
                    variant = (fold_id + 2 * repeat) % 4
                    model, records, completed = self._train(
                        family, variant,
                        seed + 1031 + 419 * fold_id + 97 * repeat + family,
                        tx, ty, to, tpairs,
                        schedule, schedule,
                        validation=(vx, vpairs),
                        checkpoints=checkpoints,
                        stop_time=cutoff
                    )
                    if completed == schedule:
                        predictions[family].append(torch.stack(records))
                    else:
                        stop = True
                    del model, records
                    if stop:
                        break
                if stop:
                    break

            usable = min(len(p) for p in predictions)
            if usable:
                completed_folds.append((
                    [torch.stack(p[:usable]) for p in predictions],
                    vy.clone(),
                ))

            del predictions, tpairs, vpairs, geometry, prep, tx, vx
            del traw, vraw, ty, vy, to
            if stop:
                break

        if completed_folds:
            return self._calibrate(completed_folds, checkpoints)
        return None

    def fit(self, X_train, y_train, seed):
        self.start = time.monotonic()
        self.deadline = self.start + 3990.0
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.89)
            torch.backends.cuda.matmul.allow_tf32 = True

        seed = int(seed)
        self._seed(seed)
        self.models = []
        raw = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32), device=self.device
        )
        labels_np = np.ascontiguousarray(y_train, dtype=np.int64).reshape(-1)
        y = torch.as_tensor(labels_np, dtype=torch.long, device=self.device)
        onehot = F.one_hot(y, 7).float()

        schedule = 72
        checkpoints = (12, 20, 28, 38, 48, 58, 66, 72)
        best_epochs = [48, 48, 58, 66]
        best_temps = [1.04, 1.04, 1.04, 1.0]
        weights = [0.37, 0.36, 0.19, 0.08]
        self.bias = torch.zeros(7, device=self.device)

        if self.device.type == "cuda":
            calibrated = self._validation(
                raw, y, onehot, labels_np, seed, checkpoints, schedule
            )
            if calibrated is not None:
                best_epochs, best_temps, weights, self.bias = calibrated
            torch.cuda.empty_cache()

        self.prep = _Features(raw)
        self.ref_x = self.prep(raw)
        self.ref_y = onehot
        self.geometry = _Geometry(raw)
        pairs = self.geometry.prepare(raw, training=True)
        self.temperatures = best_temps
        self.weights = weights
        self.epochs = best_epochs

        if self.device.type == "cuda":
            desired = [
                min(14, max(6, int(round(6 + 15 * w)))) for w in weights
            ]
        else:
            desired = [2, 2, 1, 1]

        durations = [0.0] * 4
        family_order = sorted(range(4), key=lambda f: -weights[f])
        for repeat in range(max(desired)):
            for family in family_order:
                if repeat >= desired[family]:
                    continue
                remaining = self.deadline - time.monotonic()
                if self.models and remaining < max(15.0, 1.18 * durations[family]):
                    continue

                t0 = time.monotonic()
                variant = repeat % 4
                epochs = best_epochs[family]
                model, _, completed = self._train(
                    family, variant,
                    seed + 12001 + 193 * repeat + 17 * family,
                    self.ref_x, y, self.ref_y, pairs,
                    epochs, schedule
                )

                if completed >= min(epochs, 12) or not self.models:
                    model.requires_grad_(False)
                    key = None
                    if family == 2:
                        with torch.no_grad():
                            key = model.encode(self.ref_x)[1].detach()
                    self.models.append((family, model, key))

                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                durations[family] = max(
                    durations[family], time.monotonic() - t0
                )
                if time.monotonic() >= self.deadline:
                    break
            if time.monotonic() >= self.deadline:
                break

        del pairs
        counts = [sum(f == i for f, _, _ in self.models) for i in range(4)]
        total = sum(weights[i] for i in range(4) if counts[i])
        self.model_weights = [
            weights[f] / (total * counts[f]) for f, _, _ in self.models
        ]
        self.has_pairs = counts[0] + counts[1] > 0
        self.has_relations = counts[1] > 0
        self.inference_batch = 32

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.no_grad():
                refreshed = []
                for family, model, key in self.models:
                    if family == 2:
                        key = model.encode(self.ref_x)[1].detach()
                    refreshed.append((family, model, key))
                self.models = refreshed
            torch.cuda.empty_cache()
            with torch.inference_mode():
                self._predict_block(raw[:1])
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def _predict_block(self, raw):
        n = len(raw)
        if n < self.inference_batch:
            raw = torch.cat((
                raw, raw[:1].expand(self.inference_batch - n, -1)
            ), dim=0)

        x = self.prep(raw)
        pairs = None
        if self.has_pairs:
            pairs = self.geometry._make(
                raw, exclude=None, relations=self.has_relations
            )

        result = torch.zeros(
            self.inference_batch, 7, device=self.device, dtype=torch.float32
        )
        for (family, model, key), weight in zip(self.models, self.model_weights):
            if family == 0:
                logits = model(x, pairs[0], pairs[1], self.ref_y)
            elif family == 1:
                logits = model(x, pairs[0], pairs[1], pairs[2], self.ref_y)
            elif family == 2:
                logits = model(x, self.ref_x, self.ref_y, ref_key=key)
            else:
                logits = model(x)
            result.add_(
                (logits / self.temperatures[family]).softmax(1), alpha=weight
            )
        return (result[:n].clamp_min(1.0e-9).log() + self.bias).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        a = np.asarray(X, dtype=np.float32)
        if a.size == 0:
            return np.empty(0, dtype=np.int64)
        a = np.ascontiguousarray(a.reshape(-1, 54))
        raw = torch.as_tensor(a, device=self.device)
        outputs = [
            self._predict_block(raw[i:i + self.inference_batch])
            for i in range(0, len(raw), self.inference_batch)
        ]
        return torch.cat(outputs).cpu().numpy()
