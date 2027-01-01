import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Features:
    def __init__(self, x):
        z = self._continuous(x)
        self.mean = z.mean(0)
        self.std = z.std(0, unbiased=False).clamp_min(1.0e-4)
        self.freq = x[:, 10:].mean(0)
        self.scale = (self.freq * (1.0 - self.freq)).sqrt().clamp_min(0.23)

    def _continuous(self, x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        a = a * (math.pi / 180.0)
        slope = s * (math.pi / 180.0)
        sa, ca = a.sin(), a.cos()
        ss = slope.sin()
        hydro = (h.square() + v.square() + 1.0).sqrt()
        return torch.stack((
            e, h, v, r, f, s, e - v,
            sa, ca, sa * ss, ca * ss, m, n, p, hydro,
            r - f, r + f, r - h, f - h,
            torch.minimum(r, f), torch.maximum(r, f),
            torch.log1p(h.clamp_min(0)),
            torch.log1p(r.clamp_min(0)),
            torch.log1p(f.clamp_min(0)),
            v.sign() * torch.log1p(v.abs()),
            m - p, m + p, m - n, n - p, m + n + p,
            v / hydro, torch.atan2(v, h + 1.0),
            torch.log((r + 50.0) / (f + 50.0)),
            (r.square() + f.square() + 1.0).sqrt(),
            sa * s, ca * s,
            h * ss, v - h * ss,
            e + v, e - 0.5 * v,
            torch.minimum(h, torch.minimum(r, f)),
            torch.maximum(h, torch.maximum(r, f)),
            (r - f).abs(),
            (m - p).abs(),
            (h + 30.0).sqrt(),
            (f + 30.0).sqrt(),
            (r + 30.0).sqrt(),
        ), 1)

    def __call__(self, x):
        z = ((self._continuous(x) - self.mean) / self.std).clamp(-6, 6)
        raw = x[:, 10:]
        soil = x[:, 14:]
        climate = torch.stack((
            soil[:, :6].sum(1),
            soil[:, 6:8].sum(1),
            soil[:, 8:13].sum(1),
            soil[:, 13:17].sum(1),
            soil[:, 17:34].sum(1),
            soil[:, 34:].sum(1),
        ), 1)
        geology = torch.stack((
            soil[:, :6].sum(1) + soil[:, 8:17].sum(1),
            soil[:, 6:8].sum(1),
            soil[:, 17:23].sum(1),
            soil[:, 23:34].sum(1),
            soil[:, 34:].sum(1),
        ), 1)
        return torch.cat((
            z, (raw - self.freq) / self.scale, climate, geology,
        ), 1)


class _Raster:
    def __init__(self, x):
        self.device = x.device
        distances = torch.cat((x[:, 3], x[:, 5], x[:, 9]))
        maximum = int(distances.max().item()) + 120
        self.size = maximum + 1
        radius = (maximum + 29) // 30 + 13

        offsets = []
        for i in range(1, 13):
            for j in range(i + 1):
                offsets.append((i * i + j * j, i, j))
        offsets.sort()
        offsets = offsets[:60]

        axis = torch.arange(
            -radius, radius + 1, device=x.device, dtype=torch.float32
        )
        u, v = torch.meshgrid(axis, axis, indexing="ij")
        u = u.reshape(-1)
        v = v.reshape(-1)
        d = 30.0 * (u.square() + v.square()).sqrt()

        sample = distances.long().clamp(0, maximum)
        best = -1
        self.rounding = 0
        for mode in range(3):
            dd = self._round(d, mode)
            valid = dd <= maximum
            possible = torch.zeros(
                self.size, dtype=torch.bool, device=x.device
            )
            possible[dd[valid]] = True
            hits = int(possible[sample].sum().item())
            if hits > best:
                best = hits
                self.rounding = mode

        d0 = self._round(d, self.rounding)
        valid0 = d0 <= maximum
        u, v, d0 = u[valid0], v[valid0], d0[valid0]
        self.table = torch.zeros(
            self.size * self.size, dtype=torch.int64, device=x.device
        )
        lengths = []
        masks = [0, 0, 0, 0]
        for bit, (sq, i, j) in enumerate(offsets):
            d1 = self._round(
                30.0 * ((u + i).square() + (v + j).square()).sqrt(),
                self.rounding
            )
            valid = d1 <= maximum
            loc = d0[valid] * self.size + d1[valid]
            value = 1 << bit
            self.table[loc] = self.table[loc] | value
            lengths.append(30.0 * math.sqrt(sq))
            for k, cutoff in enumerate((2, 5, 13, 32)):
                if sq <= cutoff:
                    masks[k] |= value

        self.lengths = torch.tensor(
            lengths + [450.0], device=x.device, dtype=torch.float32
        )
        self.masks = masks

    @staticmethod
    def _round(x, mode):
        if mode == 0:
            return x.round().long()
        if mode == 1:
            return x.floor().long()
        return x.ceil().long()

    def _lookup(self, a, b):
        a = a.long().clamp(0, self.size - 1)
        b = b.long().clamp(0, self.size - 1)
        return self.table[a * self.size + b]

    def _shortest(self, bits):
        low = bits & (-bits)
        position = low.clamp_min(1).float().log2().round().long()
        position = torch.where(bits != 0, position, 60)
        return self.lengths[position]

    def features(self, q, c):
        h = self._lookup(q[:, None, 1], c[:, :, 1])
        r = self._lookup(q[:, None, 3], c[:, :, 3])
        f = self._lookup(q[:, None, 4], c[:, :, 4])
        rf = r & f
        hr = h & r
        hf = h & f
        all_three = rf & h
        two = rf | hr | hf

        d3 = self._shortest(all_three)
        d2 = self._shortest(two)
        drf = self._shortest(rf)
        dh = (q[:, None, 1] - c[:, :, 1]).abs()
        dr = (q[:, None, 3] - c[:, :, 3]).abs()
        df = (q[:, None, 4] - c[:, :, 4]).abs()
        de = (q[:, None, 0] - c[:, :, 0]).abs()
        lower = torch.maximum(dh, torch.maximum(dr, df))
        d2 = torch.maximum(d2, lower - 1.0)
        drf = torch.maximum(drf, lower - 1.0)

        return torch.stack((
            (all_three != 0).float(),
            (rf != 0).float(),
            (hr != 0).float(),
            (hf != 0).float(),
            ((all_three & self.masks[0]) != 0).float(),
            ((all_three & self.masks[1]) != 0).float(),
            ((all_three & self.masks[2]) != 0).float(),
            ((all_three & self.masks[3]) != 0).float(),
            ((two & self.masks[0]) != 0).float()
            * (lower <= 44.0).float(),
            ((two & self.masks[1]) != 0).float()
            * (lower <= 69.0).float(),
            ((two & self.masks[2]) != 0).float()
            * (lower <= 110.0).float(),
            ((rf & self.masks[2]) != 0).float(),
            torch.log1p(d3 / 30.0),
            torch.log1p(d2 / 30.0),
            torch.log1p(drf / 30.0),
            torch.log1p(de / (d3 * 0.15 + 2.0)),
            torch.log1p(de / (d2 * 0.15 + 2.0)),
            torch.log1p((d3 - lower).clamp_min(0) / 30.0),
        ), -1)


class _Geometry:
    def __init__(self, raw, raster):
        self.raster = raster
        self.c = self._coordinates(raw)
        self.soil = raw[:, 14:].argmax(1)
        self.wild = raw[:, 10:14].argmax(1)
        self.k = min(144, len(raw) - 1)
        self.scales = raw.new_tensor([
            55.0, 105.0, 38.0, 150.0, 150.0, 10.0,
            30.0, 25.0, 40.0, 11.0, 11.0, 55.0,
            200.0, 200.0, 0.28, 0.28,
        ])
        self.density = None

    @staticmethod
    def _coordinates(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        a = a * (math.pi / 180.0)
        sa, ca = a.sin(), a.cos()
        slope = (s * (math.pi / 180.0)).tan().clamp_max(2.0)
        return torch.stack((
            e, h, v, r, f, s, m, n, p,
            s * sa, s * ca, e - v, r - f, r + f,
            slope * sa, slope * ca,
        ), 1)

    def _neighbors(self, x, exclude):
        q = self._coordinates(x)
        c = self.c
        soil = x[:, 14:].argmax(1)
        wild = x[:, 10:14].argmax(1)
        same_soil = soil[:, None] == self.soil[None, :]
        same_wild = wild[:, None] == self.wild[None, :]

        de = (q[:, None, 0] - c[None, :, 0]).abs()
        dh = (q[:, None, 1] - c[None, :, 1]).abs()
        dv = (q[:, None, 2] - c[None, :, 2]).abs()
        dr = (q[:, None, 3] - c[None, :, 3]).abs()
        df = (q[:, None, 4] - c[None, :, 4]).abs()
        dw = (q[:, None, 11] - c[None, :, 11]).abs()
        da = (q[:, None, 9] - c[None, :, 9]).square()
        da = da + (q[:, None, 10] - c[None, :, 10]).square()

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
        lower = torch.maximum(dh, torch.maximum(dr, df))
        local = (
            (lower / 145.0).square()
            + (de / 45.0).square()
            + (dw / 45.0).square() * 0.35
            + da / 900.0
            + (~same_wild).float() * 25.0
        )
        score = torch.minimum(
            geo + (~same_soil).float() * 0.85,
            terrain * 2.25
        )
        score = torch.minimum(score, local * 1.25)
        if exclude is not None:
            score.scatter_(1, exclude[:, None], float("inf"))
        val, idx = score.topk(self.k, dim=1, largest=False, sorted=True)
        return (
            q, idx, val, geo.gather(1, idx), terrain.gather(1, idx),
            local.gather(1, idx),
            same_soil.gather(1, idx), same_wild.gather(1, idx)
        )

    @staticmethod
    def _density(val):
        k = val.shape[1]
        positions = (0, 2, 7, 15, 31, 63)
        return torch.stack([
            torch.log1p(val[:, min(i, k - 1)]) for i in positions
        ], 1)

    def _make(self, x, exclude):
        q, idx, score, geo, terrain, local, soil, wild = self._neighbors(
            x, exclude
        )
        c = self.c[idx]
        delta = q[:, None] - c
        norm = delta / self.scales
        absolute = torch.log1p(norm.abs())
        signed = norm.sign() * absolute

        de, dh, dv, dr, df = [
            delta[:, :, j].abs() for j in range(5)
        ]
        dw = delta[:, :, 11].abs()
        lower = torch.maximum(dh, torch.maximum(dr, df))
        aspect_delta = (
            delta[:, :, 9].square() + delta[:, :, 10].square() + 0.01
        ).sqrt()
        average_slope = (
            (q[:, None, 14] + c[:, :, 14]).square()
            + (q[:, None, 15] + c[:, :, 15]).square()
            + 0.0001
        ).sqrt() * 0.5
        slope_dist = de / (average_slope + 0.045)
        spatial = torch.maximum(lower, slope_dist)

        extras = torch.stack((
            soil.float(), wild.float(),
            torch.log1p(geo), torch.log1p(terrain),
            torch.log1p(score), torch.log1p(local),
            torch.log1p(de / 10.0),
            torch.log1p(dh / 30.0),
            torch.log1p(dv / 10.0),
            torch.log1p(dr / 30.0),
            torch.log1p(df / 30.0),
            torch.log1p(dw / 10.0),
            torch.log1p(lower / 30.0),
            torch.log1p(torch.maximum(dr, df) / 30.0),
            torch.log1p(aspect_delta / 5.0),
            torch.log1p(slope_dist / 60.0),
            torch.log1p(spatial / 60.0),
            torch.log1p(de / (lower * average_slope + 3.0)),
            torch.log1p((dr - df).abs() / 30.0),
            torch.log1p((dh - dr).abs() / 30.0),
            torch.log1p((dh - df).abs() / 30.0),
            (de < 15.0).float(),
            (dh < 15.0).float(),
            (dw < 2.0).float(),
            (dw < 8.0).float(),
            (lower < 31.0).float(),
            (lower < 61.0).float(),
            (lower < 121.0).float(),
            (dh == 0).float(),
            (dr == 0).float(),
            (df == 0).float(),
            (de == 0).float(),
        ), -1)

        raster_features = self.raster.features(q, c)
        density = self._density(score)
        nearby_density = self.density[idx]
        density_difference = nearby_density - density[:, None]
        pair = torch.cat((
            signed, absolute, extras, raster_features,
            nearby_density, density_difference
        ), -1)
        return idx, pair, density

    @torch.no_grad()
    def prepare(self, x, training=False, chunk=256):
        if training:
            density = []
            for i in range(0, len(x), chunk):
                xb = x[i:i + chunk]
                exclude = torch.arange(i, i + len(xb), device=x.device)
                values = self._neighbors(xb, exclude)[2]
                density.append(self._density(values))
            self.density = torch.cat(density)
        indices, pairs, densities = [], [], []
        for i in range(0, len(x), chunk):
            xb = x[i:i + chunk]
            exclude = None
            if training:
                exclude = torch.arange(i, i + len(xb), device=x.device)
            idx, pair, density = self._make(xb, exclude)
            indices.append(idx)
            pairs.append(pair)
            densities.append(density)
        return torch.cat(indices), torch.cat(pairs), torch.cat(densities)


class _Periodic(nn.Module):
    def __init__(self, dim, frequencies, sigma, out=4):
        super().__init__()
        self.dim = dim
        self.freq = nn.Parameter(torch.randn(dim, frequencies) * sigma)
        self.phase = nn.Parameter(torch.zeros(dim, frequencies))
        self.weight = nn.Parameter(
            torch.randn(dim, frequencies * 2, out) / math.sqrt(frequencies)
        )
        self.bias = nn.Parameter(torch.zeros(dim, out))

    def forward(self, x):
        t = x[:, :self.dim, None] * self.freq + self.phase
        t = torch.cat((t.sin(), t.cos()), -1)
        z = torch.einsum("bdf,dfk->bdk", t, self.weight)
        return F.silu(z + self.bias).flatten(1)


class _Block(nn.Module):
    def __init__(self, width, dropout, expansion=2):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * expansion)
        self.fc2 = nn.Linear(width * expansion, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        z = self.drop(F.silu(self.fc1(self.norm(x))))
        return x + self.drop(self.fc2(z))


class _Base(nn.Module):
    def __init__(self, dim, width, sigma):
        super().__init__()
        self.periodic = _Periodic(15, 8, sigma)
        self.input = nn.Linear(dim + 60, width)

    def forward(self, x):
        return self.input(torch.cat((x, self.periodic(x)), 1))


class _PairNet(nn.Module):
    def __init__(self, dim, pair_dim, variant):
        super().__init__()
        width = 192
        self.k = (96, 144, 112, 128)[variant]
        self.drop_rate = (0.13, 0.24, 0.19, 0.29)[variant]
        self.base = _Base(dim, width, (1.8, 4.0, 7.0, 2.8)[variant])
        self.query = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 32), nn.SiLU()
        )
        self.edge = nn.Linear(pair_dim, 96)
        self.edge_query = nn.Linear(32, 96, bias=False)
        self.edge_hidden = nn.Sequential(
            nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
            nn.Linear(96, 64), nn.SiLU()
        )
        self.attention = nn.Linear(64, 12)
        self.value = nn.Linear(64, 16)
        self.context = nn.Sequential(
            nn.Linear(12 * 7 * 2 + 12 * 16 + 24, width),
            nn.SiLU(), nn.Dropout(0.12), nn.Linear(width, width)
        )
        self.blocks = nn.Sequential(
            _Block(width, 0.16), _Block(width, 0.14)
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))
        self.aux = nn.Linear(width, 7)
        self.prior = nn.Parameter(torch.tensor([
            1.8, 0.8, 0.3, 0.0, 1.2, 0.1,
            0.5, 0.0, 2.7, 0.6, 1.0, 0.2
        ]))

    def forward(self, x, idx, pair, labels):
        idx = idx[:, :self.k]
        pair = pair[:, :self.k]
        h = self.base(x)
        q = self.query(h)
        z = self.edge(pair) + self.edge_query(q)[:, None]
        z = self.edge_hidden(z)
        scores = self.attention(z) - pair[:, :, 36:37] * self.prior
        if self.training:
            mask = torch.rand(
                scores.size(0), scores.size(1), 1, device=x.device
            ) < self.drop_rate
            mask[:, -1] = False
            scores = scores.masked_fill(mask, -1.0e4)
        weights = scores.transpose(1, 2).softmax(-1)
        votes = torch.bmm(weights, labels[idx])
        summary = torch.bmm(weights, self.value(z))
        strength = weights.square().sum(-1)
        peak = weights.amax(-1)
        ctx = torch.cat((
            votes.flatten(1), torch.log(votes + 0.012).flatten(1),
            summary.flatten(1), strength, peak
        ), 1)
        out = self.head(self.blocks(h + self.context(ctx)))
        if self.training:
            return out, self.aux(h)
        return out


class _ClassNet(nn.Module):
    def __init__(self, dim, pair_dim, variant):
        super().__init__()
        width = 160
        self.k = (112, 144, 96, 144)[variant]
        self.drop_rate = (0.14, 0.23, 0.10, 0.28)[variant]
        self.base = _Base(dim, width, (2.0, 4.5, 1.3, 6.0)[variant])
        self.query = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 32), nn.SiLU()
        )
        self.edge = nn.Linear(pair_dim, 96)
        self.edge_query = nn.Linear(32, 96, bias=False)
        self.edge_hidden = nn.Sequential(
            nn.SiLU(), nn.Linear(96, 96), nn.SiLU(),
            nn.Linear(96, 64), nn.SiLU()
        )
        self.attention = nn.Linear(64, 12)
        self.evidence = nn.Linear(64, 16)
        self.values = nn.Linear(64, 12)
        self.class_identity = nn.Parameter(torch.randn(7, 12) * 0.2)
        self.prior = nn.Parameter(torch.tensor([
            1.8, 0.4, 0.0, 1.0, 0.2, 2.4,
            0.9, 0.0, 0.5, 1.4, 0.3, 0.1
        ]))
        self.global_context = nn.Sequential(
            nn.Linear(12 * 12 + 12 * 7 + 12, width),
            nn.SiLU(), nn.Dropout(0.12), nn.Linear(width, width)
        )
        self.blocks = nn.Sequential(
            _Block(width, 0.16), _Block(width, 0.13)
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))
        self.aux = nn.Linear(width, 7)
        self.class_query = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 32), nn.SiLU()
        )
        self.class_model = nn.Sequential(
            nn.Linear(12 * 2 + 16 * 2 + 12 + 32 + 2, 96),
            nn.SiLU(), nn.Dropout(0.11),
            nn.Linear(96, 64), nn.SiLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x, idx, pair, labels):
        idx = idx[:, :self.k]
        pair = pair[:, :self.k]
        h = self.base(x)
        q = self.query(h)
        z = self.edge(pair) + self.edge_query(q)[:, None]
        z = self.edge_hidden(z)
        scores = self.attention(z) - pair[:, :, 36:37] * self.prior
        evidence = torch.sigmoid(self.evidence(z))
        neighbor_labels = labels[idx]

        if self.training:
            mask = torch.rand(
                scores.size(0), scores.size(1), 1, device=x.device
            ) < self.drop_rate
            mask[:, -1] = False
            scores = scores.masked_fill(mask, -1.0e4)
            evidence = evidence.masked_fill(mask, 0.0)
            neighbor_labels = neighbor_labels.masked_fill(mask, 0.0)

        weights = scores.transpose(1, 2).softmax(-1)
        votes = torch.bmm(weights, neighbor_labels)
        summary = torch.bmm(weights, self.values(z))
        strength = weights.square().sum(-1)
        global_features = torch.cat((
            summary.flatten(1),
            votes.flatten(1),
            strength,
        ), 1)
        g = self.blocks(h + self.global_context(global_features))
        base_logits = self.head(g)
        class_votes = votes.transpose(1, 2)
        label_matrix = neighbor_labels.transpose(1, 2)
        counts = label_matrix.sum(-1, keepdim=True)
        mass = torch.bmm(label_matrix, evidence)
        second = torch.bmm(label_matrix, evidence.square())
        concentrated = second / (mass + 0.025)
        query = self.class_query(g)
        class_features = torch.cat((
            class_votes,
            torch.log(class_votes + 0.008),
            torch.log1p(mass),
            concentrated,
            self.class_identity[None].expand(x.shape[0], -1, -1),
            query[:, None].expand(-1, 7, -1),
            torch.log1p(counts),
            base_logits[:, :, None],
        ), -1)
        correction = self.class_model(class_features).squeeze(-1)
        out = base_logits + correction
        if self.training:
            return out, self.aux(h)
        return out


class _Retrieval(nn.Module):
    def __init__(self, dim, variant):
        super().__init__()
        width = 192
        self.k = (48, 80, 112, 64)[variant]
        self.base = _Base(dim, width, (1.5, 3.0, 5.0, 2.2)[variant])
        self.encoder = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width),
            nn.SiLU(), nn.Linear(width, width)
        )
        self.key = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64))
        self.delta = nn.Sequential(
            nn.Linear(64, 96), nn.SiLU(), nn.Linear(96, 64)
        )
        self.mix = nn.Linear(64 + 28, width)
        self.blocks = nn.Sequential(
            _Block(width, 0.17), _Block(width, 0.14)
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))
        self.aux = nn.Linear(width, 7)
        self.log_scale = nn.Parameter(torch.tensor(-1.3))
        self.context_drop = (0.15, 0.23, 0.30, 0.18)[variant]

    def encode(self, x):
        h = self.base(x)
        h = h + self.encoder(h)
        return h, self.key(h)

    def forward(self, x, ref_x, ref_y, exclude=None, ref_key=None):
        if exclude is not None:
            all_h, keys = self.encode(ref_x)
            h, q = all_h[exclude], keys[exclude]
        else:
            h, q = self.encode(x)
            keys = ref_key
        dist = (
            q.square().sum(1, keepdim=True)
            + keys.square().sum(1).unsqueeze(0)
            - 2.0 * (q @ keys.T)
        ).clamp_min(0)
        if exclude is not None:
            dist.scatter_(1, exclude[:, None], float("inf"))
        k = min(self.k, keys.shape[0] - int(exclude is not None))
        d, idx = torch.topk(dist, k, 1, largest=False, sorted=True)
        logits = -d * self.log_scale.exp().clamp(0.03, 5.0)
        if self.training:
            mask = torch.rand_like(logits) < self.context_drop
            mask[:, -1] = False
            logits = logits.masked_fill(mask, -1.0e4)
        w = logits.softmax(1)
        w2 = (logits * 0.35).softmax(1)
        dy = ref_y[idx]
        votes = torch.bmm(w[:, None], dy).squeeze(1)
        votes2 = torch.bmm(w2[:, None], dy).squeeze(1)
        delta = self.delta(q[:, None] - keys[idx])
        context = torch.bmm(w[:, None], delta).squeeze(1)
        features = torch.cat((
            context, votes, torch.log(votes + 0.01),
            votes2, torch.log(votes2 + 0.01)
        ), 1)
        out = self.head(self.blocks(h + self.mix(features)))
        if self.training:
            return out, self.aux(h)
        return out


class Classifier:
    def __init__(self):
        self.models = []
        self.device = None
        self.graph = None

    def _seed(self, seed):
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _build(self, family, variant, dim, pair_dim):
        if family == 0:
            model = _ClassNet(dim, pair_dim, variant)
        elif family == 1:
            model = _PairNet(dim, pair_dim, variant)
        else:
            model = _Retrieval(dim, variant)
        return model.to(self.device)

    @torch.no_grad()
    def _evaluate(self, model, family, x, ref_x, ref_y, pairs):
        model.eval()
        key = model.encode(ref_x)[1] if family == 2 else None
        outputs = []
        for i in range(0, len(x), 256):
            xb = x[i:i + 256]
            if family == 2:
                out = model(xb, ref_x, ref_y, ref_key=key)
            else:
                out = model(
                    xb, pairs[0][i:i + 256], pairs[1][i:i + 256], ref_y
                )
            outputs.append(out)
        return torch.cat(outputs)

    def _train(self, family, variant, seed, x, y, onehot, pairs,
               epochs, schedule_epochs, validation=None, checkpoints=(),
               stop_time=None):
        self._seed(seed)
        model = self._build(family, variant, x.shape[1], pairs[1].shape[-1])
        lr = (0.00185, 0.00190, 0.00180)[family]
        opt = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=0.013,
            fused=self.device.type == "cuda"
        )
        params = list(model.parameters())
        ema = [p.detach().clone() for p in params]
        records = []
        limit = self.deadline if stop_time is None else min(
            self.deadline, stop_time
        )
        steps = 0
        for epoch in range(1, epochs + 1):
            model.train()
            progress = (epoch - 1) / max(1, schedule_epochs - 1)
            factor = 0.06 + 0.94 * 0.5 * (
                1.0 + math.cos(math.pi * progress)
            )
            opt.param_groups[0]["lr"] = lr * min(1.0, epoch / 4.0) * factor
            order = torch.randperm(len(y), device=self.device)
            for ix in order.split(256):
                opt.zero_grad(set_to_none=True)
                if family == 2:
                    pred, aux = model(x[ix], x, onehot, exclude=ix)
                else:
                    pred, aux = model(
                        x[ix], pairs[0][ix], pairs[1][ix], onehot
                    )
                loss = F.cross_entropy(
                    pred, y[ix],
                    label_smoothing=(0.008, 0.010, 0.012)[family]
                )
                loss = loss + (0.14, 0.16, 0.15)[family] * F.cross_entropy(
                    aux, y[ix]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0, foreach=True)
                opt.step()
                steps += 1
                if steps % 2 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema, params, max(0.055, 2.0 / (steps + 2.0))
                        )

            if validation is not None and epoch in checkpoints:
                vx, vpairs = validation
                with torch.no_grad():
                    current = [p.detach().clone() for p in params]
                    torch._foreach_copy_(params, ema)
                    records.append(self._evaluate(
                        model, family, vx, x, onehot, vpairs
                    ).detach())
                    torch._foreach_copy_(params, current)
                    del current
            if epoch % 3 == 0 or epoch == epochs:
                self._sync()
                if time.monotonic() >= limit:
                    break
        with torch.no_grad():
            torch._foreach_copy_(params, ema)
        model.eval()
        return model, records, epoch

    def _split(self, y, seed):
        rng = np.random.default_rng(seed + 817)
        train, val = [], []
        for c in range(7):
            ids = np.flatnonzero(y == c)
            rng.shuffle(ids)
            n = max(1, int(round(len(ids) * 0.17)))
            val.extend(ids[:n])
            train.extend(ids[n:])
        rng.shuffle(train)
        rng.shuffle(val)
        return (
            torch.as_tensor(train, device=self.device, dtype=torch.long),
            torch.as_tensor(val, device=self.device, dtype=torch.long)
        )

    def _calibrate(self, predictions, targets, checkpoints):
        temperatures = (
            0.65, 0.72, 0.80, 0.88, 0.95, 1.0,
            1.08, 1.16, 1.25, 1.36, 1.50, 1.65
        )
        best_epochs, best_temps, probs = [], [], []
        row = torch.arange(len(targets), device=self.device)
        for family in range(3):
            logs = predictions[family]
            best = float("inf")
            best_p = None
            best_ep = checkpoints[-1]
            best_t = 1.0
            for j, ep in enumerate(checkpoints):
                for temp in temperatures:
                    p = (logs[:, j] / temp).softmax(-1).mean(0)
                    score = -p[row, targets].clamp_min(1.0e-8).log().mean()
                    value = score.item()
                    if value < best:
                        best = value
                        best_ep = ep
                        best_t = temp
                        best_p = p
            best_epochs.append(best_ep)
            best_temps.append(best_t)
            probs.append(best_p)

        probabilities = torch.stack(probs)
        prior = probabilities.new_tensor([0.43, 0.39, 0.18])
        weights = prior.log().requires_grad_()
        optimizer = torch.optim.Adam([weights], lr=0.055)
        for _ in range(140):
            optimizer.zero_grad(set_to_none=True)
            w = weights.softmax(0)
            p = (probabilities * w[:, None, None]).sum(0)
            loss = -p[row, targets].clamp_min(1.0e-8).log().mean()
            loss = loss + 0.008 * (w - prior).square().sum()
            loss.backward()
            optimizer.step()
        w = weights.detach().softmax(0)
        w = 0.95 * w + 0.05 * prior
        return best_epochs, best_temps, w.cpu().tolist()

    def _validation(self, raw, labels_np, y, onehot, seed, raster,
                    schedule_epochs, checkpoints, validation_deadline):
        fold_predictions = []
        fold_targets = []
        durations = [0.0, 0.0, 0.0]
        for fold in range(2):
            if time.monotonic() >= validation_deadline:
                break
            ti, vi = self._split(labels_np, seed + fold * 9209)
            traw, vraw = raw[ti], raw[vi]
            prep = _Features(traw)
            geom = _Geometry(traw, raster)
            tpairs = geom.prepare(traw, training=True)
            vpairs = geom.prepare(vraw)
            tx = torch.cat((prep(traw), tpairs[2]), 1)
            vx = torch.cat((prep(vraw), vpairs[2]), 1)
            ty, vy, to = y[ti], y[vi], onehot[ti]
            results = [[], [], []]
            for repeat in range(3):
                for family in (0, 1, 2):
                    remaining = validation_deadline - time.monotonic()
                    if remaining < max(5.0, durations[family] * 1.08):
                        break
                    t0 = time.monotonic()
                    model, rec, completed = self._train(
                        family, (repeat + fold) % 4,
                        seed + 1031 + 97 * repeat + family + 3001 * fold,
                        tx, ty, to, tpairs, schedule_epochs, schedule_epochs,
                        validation=(vx, vpairs), checkpoints=checkpoints,
                        stop_time=validation_deadline
                    )
                    durations[family] = max(
                        durations[family], time.monotonic() - t0
                    )
                    if completed != schedule_epochs:
                        del model, rec
                        break
                    results[family].append(torch.stack(rec))
                    del model, rec
                if min(len(r) for r in results) < repeat + 1:
                    break

            usable = min(len(r) for r in results)
            if usable:
                fold_predictions.append([
                    torch.stack(r[:usable]) for r in results
                ])
                fold_targets.append(vy)
            del results, geom, tpairs, vpairs, prep, tx, vx
            del traw, vraw, ty, to, ti, vi
            if usable < 2:
                break

        if not fold_predictions:
            return None, durations
        usable = min(p[0].shape[0] for p in fold_predictions)
        predictions = [
            torch.cat([p[f][:usable] for p in fold_predictions], dim=2)
            for f in range(3)
        ]
        targets = torch.cat(fold_targets)
        return self._calibrate(
            predictions, targets, checkpoints
        ), durations

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.deadline = start + 4050.0
        self.models = []
        self.graph = None
        torch.set_num_threads(1)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.set_per_process_memory_fraction(0.88)
            torch.backends.cuda.matmul.allow_tf32 = True
        seed = int(seed)
        self._seed(seed)

        raw = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32),
            device=self.device
        )
        labels_np = np.ascontiguousarray(
            np.asarray(y_train, dtype=np.int64).reshape(-1)
        )
        y = torch.as_tensor(labels_np, dtype=torch.long, device=self.device)
        onehot = F.one_hot(y, 7).float()
        raster = _Raster(raw)
        schedule_epochs = 78
        checkpoints = (18, 26, 34, 44, 54, 64, 72, 78)
        best_epochs = [64, 64, 64]
        best_temps = [1.0, 1.0, 1.0]
        weights = [0.43, 0.39, 0.18]
        durations = [0.0, 0.0, 0.0]

        if cuda:
            calibration, durations = self._validation(
                raw, labels_np, y, onehot, seed, raster,
                schedule_epochs, checkpoints, start + 1350.0
            )
            if calibration is not None:
                best_epochs, best_temps, weights = calibration
            torch.cuda.empty_cache()

        self.prep = _Features(raw)
        self.geometry = _Geometry(raw, raster)
        pairs = self.geometry.prepare(raw, training=True)
        self.ref_x = torch.cat((self.prep(raw), pairs[2]), 1)
        self.ref_y = onehot
        self.temperatures = best_temps
        self.weights = weights
        repeats = (13, 12, 8) if cuda else (2, 2, 1)

        for repeat in range(max(repeats)):
            trained = False
            for family in (0, 1, 2):
                if repeat >= repeats[family]:
                    continue
                remaining = self.deadline - time.monotonic()
                estimate = durations[family]
                if self.models and remaining < max(12.0, 1.15 * estimate):
                    continue
                t0 = time.monotonic()
                epochs = best_epochs[family]
                model, _, completed = self._train(
                    family, repeat % 4,
                    seed + 12001 + 193 * repeat + 17 * family,
                    self.ref_x, y, self.ref_y, pairs,
                    epochs, schedule_epochs
                )
                if completed >= min(epochs, 12) or not self.models:
                    key = None
                    if family == 2:
                        with torch.no_grad():
                            key = model.encode(self.ref_x)[1].detach()
                    model.requires_grad_(False)
                    self.models.append((family, model, key))
                    trained = True
                self._sync()
                durations[family] = time.monotonic() - t0
                if time.monotonic() >= self.deadline:
                    break
            if not trained or time.monotonic() >= self.deadline:
                break

        del pairs
        counts = [sum(f == i for f, _, _ in self.models) for i in range(3)]
        total = sum(weights[i] for i in range(3) if counts[i])
        self.model_weights = [
            weights[f] / (total * counts[f]) for f, _, _ in self.models
        ]
        self.inference_batch = 32
        if cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False
            self._capture(raw)
        return self

    @torch.inference_mode()
    def _forward_block(self, raw):
        idx, pair, density = self.geometry._make(raw, None)
        x = torch.cat((self.prep(raw), density), 1)
        result = torch.zeros(
            raw.shape[0], 7, device=self.device, dtype=torch.float32
        )
        for (family, model, key), weight in zip(
            self.models, self.model_weights
        ):
            if family == 2:
                logits = model(x, self.ref_x, self.ref_y, ref_key=key)
            else:
                logits = model(x, idx, pair, self.ref_y)
            result.add_(
                (logits / self.temperatures[family]).softmax(1),
                alpha=weight
            )
        return result.argmax(1)

    @torch.inference_mode()
    def _capture(self, raw):
        self.static_input = raw[:self.inference_batch].clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward_block(self.static_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.static_output = self._forward_block(self.static_input)
        self.graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def _predict_block(self, raw):
        n = len(raw)
        if self.graph is not None:
            self.static_input[:n].copy_(raw)
            if n < self.inference_batch:
                self.static_input[n:].copy_(
                    raw[:1].expand(self.inference_batch - n, -1)
                )
            self.graph.replay()
            return self.static_output[:n].clone()
        if n < self.inference_batch:
            raw = torch.cat((
                raw, raw[:1].expand(self.inference_batch - n, -1)
            ), 0)
        return self._forward_block(raw)[:n]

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
