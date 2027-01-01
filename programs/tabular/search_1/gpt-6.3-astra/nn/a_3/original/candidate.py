import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Linear(nn.Module):
    def __init__(self, members, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(members, inputs, outputs))
        self.bias = nn.Parameter(torch.zeros(members, 1, outputs))
        bound = math.sqrt(3.0 / inputs)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


class _Block(nn.Module):
    def __init__(self, members, inputs, outputs, dropout):
        super().__init__()
        self.linear = _Linear(members, inputs, outputs)
        self.norm = nn.BatchNorm1d(members * outputs, momentum=0.10)
        self.dropout = dropout

    def forward(self, x):
        x = self.linear(x)
        m, b, d = x.shape
        x = self.norm(x.permute(1, 0, 2).reshape(b, m * d))
        x = x.reshape(b, m, d).transpose(0, 1)
        return F.dropout(F.silu(x), self.dropout, self.training)


class _Features:
    def __init__(self, x):
        numeric, continuous, spatial = self._raw(x)
        self.mean = numeric.mean(0)
        self.scale = numeric.std(0).clamp_min(1e-4)
        self.spatial_mean = spatial.mean(0)
        self.indicator_mean = x[:, 10:].mean(0)

        levels = torch.linspace(0.015, 0.985, 21, device=x.device)
        self.knots = torch.quantile(continuous, levels, dim=0).T.contiguous()
        gaps = self.knots[:, 1:] - self.knots[:, :-1]
        floor = continuous.std(0).clamp_min(1e-4)[:, None] * 0.025
        self.width = torch.maximum(gaps, floor)

        self.period_scale = x.new_tensor([
            115.0, 22.0, 160.0, 65.0, 550.0,
            65.0, 70.0, 85.0, 550.0, 110.0,
            165.0, 720.0, 720.0, 130.0, 460.0, 460.0
        ])
        self.spatial_scale = x.new_tensor([
            95.0, 300.0, 300.0, 150.0, 75.0, 105.0
        ])

    @staticmethod
    def _raw(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.0)
        slope = s * (math.pi / 180.0)
        east = torch.sin(angle)
        north = torch.cos(angle)
        steep = torch.sin(slope)
        water = e - v
        dist = torch.sqrt(h.square() + v.square() + 1.0)
        inclination = torch.atan2(v, h + 1.0)
        terrain = torch.tan(slope).clamp_max(3.0)
        projected = terrain * h
        rf = torch.sqrt(r.square() + f.square() + 1.0)

        numeric = torch.stack([
            e, east, north, s, h, v, r, m, n, p, f,
            water, dist, inclination, v.abs(),
            torch.log1p(h), torch.log1p(r), torch.log1p(f),
            torch.log1p(v.abs()), r - f, r + f,
            r - h, f - h, torch.minimum(r, f),
            torch.maximum(r, f), m - p, n - m, n - p,
            m + n + p, steep * east, steep * north,
            torch.cos(slope), e + v, e - 0.25 * h,
            f / (r + f + 100.0), h / (dist + 1.0),
            rf, e - 0.5 * v, e + 0.15 * h,
            projected, v - projected, v + projected,
            v / (projected + 15.0),
            terrain * east, terrain * north,
            (m + p) * 0.5 - n,
            torch.log1p(rf),
            torch.log1p(r) - torch.log1p(f),
            torch.log1p(h) - torch.log1p(r),
            torch.log1p(h) - torch.log1p(f),
            (h == 0).float(), (v < 0).float(),
            (r - f).abs(), torch.minimum(h, r),
            torch.minimum(h, f)
        ], dim=1)

        continuous = torch.stack([
            e, s, h, v, r, m, n, p, f, water,
            dist, r - f, r + f, e - 0.5 * v,
            r - h, f - h
        ], dim=1)

        spatial = torch.stack([e, r, f, h, v, water], dim=1)
        return numeric, continuous, spatial

    def transform(self, x):
        numeric, continuous, spatial = self._raw(x)
        z = ((numeric - self.mean) / self.scale).clamp(-5.0, 5.0)
        indicators = x[:, 10:] - self.indicator_mean
        indicators = torch.cat([
            indicators[:, :4] * 2.9,
            indicators[:, 4:] * 3.9
        ], dim=1)

        a = x[:, 1:2] * (math.pi / 180.0)
        harmonics = torch.cat([
            torch.sin(2.0 * a), torch.cos(2.0 * a),
            torch.sin(3.0 * a), torch.cos(3.0 * a),
            torch.sin(4.0 * a), torch.cos(4.0 * a)
        ], dim=1)

        bins = (
            (continuous[:, :, None] - self.knots[None, :, :-1])
            / self.width[None, :, :]
        ).clamp(0.0, 1.0)
        bins = (bins - 0.5).flatten(1)

        base = torch.cat([z, indicators, harmonics], dim=1)
        periodic = (continuous - self.knots[:, 10]) / self.period_scale
        spatial = (spatial - self.spatial_mean) / self.spatial_scale
        return base, bins, periodic, spatial

    @staticmethod
    def geometry(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.0)
        slope = s * (math.pi / 180.0)
        east = torch.sin(angle)
        north = torch.cos(angle)
        steep = torch.sin(slope)
        return torch.stack([
            e / 55.0, r / 160.0, f / 160.0,
            h / 105.0, v / 40.0, (e - v) / 65.0,
            s / 14.0, m / 45.0, n / 45.0, p / 55.0,
            east, north, steep * east * 3.0, steep * north * 3.0,
            torch.log1p(h), torch.log1p(r), torch.log1p(f),
            torch.atan2(v, h + 1.0),
            (e - 0.5 * v) / 55.0,
            torch.tan(slope).clamp_max(2.0)
        ], dim=1)


class _GridGeometry:
    def __init__(self, x):
        self.device = x.device
        observed = x[:, [3, 5, 9]].long().cpu().numpy().reshape(-1)
        self.limit = int(observed.max()) + 90

        steps = sorted(
            (u * u + v * v, u, v)
            for u in range(1, 25)
            for v in range(u + 1)
            if u * u + v * v <= 24 * 24
        )[:189]

        self.blocks = (len(steps) + 62) // 63
        self.band = int(math.ceil(30.0 * math.sqrt(steps[-1][0]))) + 3
        side = self.limit // 30 + 3
        axis = np.arange(-side, side + 1, dtype=np.int32)
        xx, yy = np.meshgrid(axis, axis, indexing="ij")
        xx = xx.reshape(-1)
        yy = yy.reshape(-1)
        radial = 30.0 * np.sqrt(
            (xx * xx + yy * yy).astype(np.float64)
        )

        candidates = (0.5, 0.0, 0.999999)
        best_score = -1
        offset = 0.5
        for shift in candidates:
            d = np.floor(radial + shift).astype(np.int32)
            possible = np.bincount(d, minlength=self.limit + 1)
            score = int(np.count_nonzero(possible[observed]))
            if score > best_score:
                best_score = score
                offset = shift

        first = np.floor(radial + offset).astype(np.int32)
        valid = first <= self.limit
        xx = xx[valid]
        yy = yy[valid]
        first = first[valid]
        counts = np.bincount(first, minlength=self.limit + 1)
        counts = np.log1p(counts.astype(np.float32))
        self.multiplicity = torch.as_tensor(counts, device=x.device)

        size = (self.limit + 1) * self.band
        table = np.zeros((self.blocks, size), dtype=np.int64)
        lengths = np.full(self.blocks * 63 + 1, 900.0, dtype=np.float32)

        for i, (squared, u, v) in enumerate(steps):
            second = np.floor(
                30.0 * np.sqrt(
                    ((xx + u) ** 2 + (yy + v) ** 2).astype(np.float64)
                ) + offset
            ).astype(np.int32)
            low = np.minimum(first, second)
            diff = np.abs(first - second)
            use = (second <= self.limit) & (diff < self.band)
            ids = low[use] * self.band + diff[use]
            table[i // 63, ids] |= np.int64(1 << (i % 63))
            lengths[i] = 30.0 * math.sqrt(squared)

        self.table = torch.as_tensor(table, device=x.device)
        self.lengths = torch.as_tensor(lengths, device=x.device)

    def _lookup(self, a, b):
        low = torch.minimum(a, b)
        diff = (a - b).abs()
        valid = (low >= 0) & (torch.maximum(a, b) <= self.limit)
        valid = valid & (diff < self.band)
        ids = low.clamp(0, self.limit) * self.band
        ids = ids + diff.clamp_max(self.band - 1)
        flags = self.table[:, ids]
        return flags * valid.unsqueeze(0)

    def _minimum(self, flags):
        present = flags != 0
        first = present.to(torch.int32).argmax(dim=0)
        bits = flags.gather(0, first.unsqueeze(0)).squeeze(0)
        lowest = bits & (-bits)
        bit = torch.log2(lowest.float().clamp_min(1.0)).long()
        index = first * 63 + bit
        index = torch.where(
            bits != 0, index, torch.full_like(index, self.blocks * 63)
        )
        return self.lengths[index]

    def pair_features(self, x, reference):
        q = x[:, None, [3, 5, 9]].long()
        ref = reference[:, :, [3, 5, 9]].long()
        flags = self._lookup(q, ref)
        hydro, road, fire = flags.unbind(-1)
        combinations = torch.stack([
            hydro, road, fire, road & fire,
            hydro & road, hydro & fire, hydro & road & fire
        ], dim=-1)

        minimum = self._minimum(combinations)
        exists = (minimum < 899.0).float()
        closeness = torch.exp(-minimum / 165.0) * exists
        scaled = torch.log1p(minimum / 60.0)
        delta = (q - ref).abs().float()
        lower = torch.stack([
            delta[:, :, 0], delta[:, :, 1], delta[:, :, 2],
            torch.maximum(delta[:, :, 1], delta[:, :, 2]),
            torch.maximum(delta[:, :, 0], delta[:, :, 1]),
            torch.maximum(delta[:, :, 0], delta[:, :, 2]),
            delta.amax(dim=-1)
        ], dim=-1)
        excess = torch.log1p((minimum - lower).clamp_min(0.0) / 60.0)

        q_mult = self.multiplicity[q.clamp(0, self.limit)]
        ref_mult = self.multiplicity[ref.clamp(0, self.limit)]
        multiplicity = (q_mult + ref_mult) * 0.25

        return torch.cat([
            scaled, closeness * 2.0, exists, excess,
            multiplicity, (q == ref).float()
        ], dim=-1)


class _TabNet(nn.Module):
    def __init__(self, members, base_dim, bin_dim, device):
        super().__init__()
        self.members = members
        groups = torch.arange(members, device=device) % 4

        univariate = torch.linspace(-1.8, 2.0, 8, device=device)
        univariate = univariate[None, None, :].expand(members, 16, 8)
        freq = torch.exp(
            univariate + 0.22 * torch.randn(members, 16, 8, device=device)
        )
        importance = torch.tensor([
            1.0, 0.35, 0.60, 0.52, 1.0,
            0.30, 0.30, 0.30, 1.0, 0.85,
            0.45, 0.72, 0.65, 0.70, 0.55, 0.55
        ], device=device)

        self.register_buffer("freq", freq)
        self.register_buffer("importance", importance[None, None, :, None])

        projection = torch.randn(members, 6, 80, device=device)
        projection[:, 3:5, :] *= 0.35
        projection[:, 5:, :] *= 0.45
        radii = torch.exp(
            torch.empty(members, 1, 80, device=device).uniform_(-1.4, 1.75)
        )
        projection = projection * radii
        self.register_buffer("projection", projection)

        def group_weight(values):
            return torch.tensor(values, device=device)[groups, None, None]

        self.register_buffer(
            "bin_weight", group_weight([0.68, 0.38, 0.40, 0.27])
        )
        self.register_buffer(
            "period_weight", group_weight([0.0, 0.51, 0.29, 0.18])
        )
        self.register_buffer(
            "spatial_weight", group_weight([0.0, 0.14, 0.47, 0.72])
        )
        self.register_buffer(
            "base_weight", group_weight([1.0, 1.0, 1.0, 0.88])
        )

        dimensions = base_dim + bin_dim + 16 * 16 + 160
        self.first = _Block(members, dimensions, 288, 0.17)
        self.second = _Block(members, 288, 256, 0.22)
        self.third = _Block(members, 256, 192, 0.17)
        self.fourth = _Block(members, 192, 128, 0.09)
        self.output = _Linear(members, 128, 7)

    def forward(self, features):
        base, bins, periodic, spatial = features
        m = self.members
        if base.ndim == 2:
            base = base.unsqueeze(0).expand(m, -1, -1)
            bins = bins.unsqueeze(0).expand(m, -1, -1)
            periodic = periodic.unsqueeze(0).expand(m, -1, -1)
            spatial = spatial.unsqueeze(0).expand(m, -1, -1)

        phase = periodic.unsqueeze(-1) * self.freq[:, None, :, :]
        waves = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)
        waves = (waves * self.importance).flatten(2)
        phase2 = torch.bmm(spatial, self.projection)
        waves2 = torch.cat([torch.sin(phase2), torch.cos(phase2)], dim=-1)

        x = torch.cat([
            base * self.base_weight, bins * self.bin_weight,
            waves * self.period_weight, waves2 * self.spatial_weight
        ], dim=-1)

        x = self.first(x)
        x = self.second(x)
        x = self.third(x)
        x = self.fourth(x)
        return self.output(x)


class _Neighborhood:
    def __init__(self, x, y, grid, k=64):
        self.k = min(k, len(x) - 1)
        self.x = x
        self.grid = grid
        self.g = _Features.geometry(x)
        self.wilderness = x[:, 10:14].argmax(1)
        self.soil = x[:, 14:].argmax(1)
        self.labels = F.one_hot(y, 7).float()

    def _indices(self, g, wilderness, soil, self_indices):
        ref = self.g
        e = g[:, 0:1] - ref[:, 0].unsqueeze(0)
        distance = e.square()
        for j in (1, 2):
            difference = g[:, j:j + 1] - ref[:, j].unsqueeze(0)
            distance.add_(difference.square())

        for j, weight, cap in (
            (3, 0.46, 16.0), (4, 0.27, 16.0),
            (5, 0.20, 16.0), (12, 0.10, 9.0), (13, 0.10, 9.0)
        ):
            difference = g[:, j:j + 1] - ref[:, j].unsqueeze(0)
            distance.add_(difference.square().clamp_max_(cap), alpha=weight)

        distance.add_(
            (soil[:, None] != self.soil[None, :]).float(), alpha=0.82
        )
        distance.add_(
            (wilderness[:, None] != self.wilderness[None, :]).float(),
            alpha=10000.0
        )
        if self_indices is not None:
            distance.scatter_(1, self_indices[:, None], float("inf"))

        return torch.topk(
            distance, self.k, dim=1, largest=False, sorted=True
        ).indices

    def make(self, x, self_indices=None):
        g = _Features.geometry(x)
        wilderness = x[:, 10:14].argmax(1)
        soil = x[:, 14:].argmax(1)
        ids = self._indices(g, wilderness, soil, self_indices)

        reference = self.x[ids]
        ref_g = self.g[ids]
        delta = g[:, None, :] - ref_g
        signed = torch.asinh(delta)
        absolute = signed.abs()
        same_soil = (soil[:, None] == self.soil[ids]).float()
        same_wilderness = (
            wilderness[:, None] == self.wilderness[ids]
        ).float()

        e, r, f, h, v, w = delta[:, :, :6].unbind(-1)
        geo = torch.sqrt(e.square() + r.square() + f.square() + 1e-6)
        terrain = torch.sqrt(
            geo.square() + 0.5 * h.square() + 0.35 * v.square() + 1e-6
        )
        road_fire = torch.sqrt(r.square() + f.square() + 1e-6)
        horizontal = torch.maximum(r.abs(), f.abs()) * 160.0
        horizontal = torch.maximum(horizontal, h.abs() * 105.0)
        elevation = e.abs() * 55.0

        inner = (
            g[:, None, 10] * ref_g[:, :, 10]
            + g[:, None, 11] * ref_g[:, :, 11]
        )
        cross = (
            g[:, None, 10] * ref_g[:, :, 11]
            - g[:, None, 11] * ref_g[:, :, 10]
        )
        average_slope = 0.5 * (g[:, None, 19] + ref_g[:, :, 19])
        implied = elevation / (average_slope + 0.055)
        normal_diff = torch.sqrt(
            delta[:, :, 12].square() + delta[:, :, 13].square() + 1e-6
        )

        extras = torch.stack([
            same_soil, same_wilderness,
            torch.log1p(geo), torch.log1p(terrain),
            torch.log1p(road_fire),
            1.0 / (0.5 + geo),
            1.0 / (0.5 + terrain),
            torch.asinh(r - f), torch.asinh(r + f),
            torch.log1p(torch.maximum(r.abs(), f.abs())),
            torch.log1p(torch.minimum(r.abs(), f.abs())),
            e / (0.5 + geo), h / (0.5 + terrain),
            v / (0.5 + terrain),
            torch.log1p(horizontal / 60.0),
            torch.log1p(implied / 75.0),
            torch.log1p((implied - horizontal).clamp_min(0.0) / 75.0),
            elevation / (horizontal + 45.0),
            inner, cross, normal_diff,
            torch.exp(-w.abs() * 6.0),
            torch.exp(-e.abs() * 5.0),
            torch.exp(-h.abs() * 3.0),
            torch.exp(-r.abs() * 4.0),
            torch.exp(-f.abs() * 4.0),
            torch.asinh(e - v),
            torch.asinh(e + v),
            torch.asinh(h - r),
            torch.asinh(h - f),
            (reference[:, :, 3] == 0).float(),
            (reference[:, :, 4] < 0).float(),
            (w.abs() < 0.008).float(),
            (e.abs() < 0.01).float(),
            (v.abs() < 0.01).float(),
            torch.log1p(geo + normal_diff),
            torch.log1p(terrain + 0.5 * normal_diff)
        ], dim=-1)

        grid_features = self.grid.pair_features(x, reference)
        pair = torch.cat([signed, absolute, extras, grid_features], dim=-1)
        return pair, self.labels[ids]

    def data(self, x, training=False):
        pairs = []
        labels = []
        for start in range(0, len(x), 192):
            end = min(start + 192, len(x))
            ids = None
            if training:
                ids = torch.arange(start, end, device=x.device)
            pair, label = self.make(x[start:end], ids)
            pairs.append(pair)
            labels.append(label)
        return torch.cat(pairs, dim=0), torch.cat(labels, dim=0)


class _GraphNet(nn.Module):
    def __init__(self, members, base_dim, bin_dim, pair_dim, device):
        super().__init__()
        self.members = members
        self.heads = 12
        self.pair1 = _Linear(members, pair_dim, 80)
        self.pair2 = _Linear(members, 80, 64)
        self.context = _Linear(members, base_dim, 80)
        self.attention = _Linear(members, 64, self.heads)
        self.values = _Linear(members, 64, 10)
        self.evidence = _Linear(members, 64, 8)

        prior = torch.tensor([
            0.0, 0.5, 1.0, 1.5, 2.0, 2.5,
            3.0, 3.5, 4.0, 5.0, 6.0, 8.0
        ], device=device)
        self.register_buffer("prior", prior.view(1, 1, 1, -1))

        groups = torch.arange(members, device=device) % 3
        keep = torch.tensor([0.72, 0.83, 0.92], device=device)[groups]
        self.register_buffer("keep", keep.view(members, 1, 1, 1))
        grid_weight = torch.tensor([0.0, 0.65, 1.0], device=device)[groups]
        self.register_buffer(
            "grid_weight", grid_weight.view(members, 1, 1, 1)
        )

        self.query = _Block(members, base_dim + bin_dim, 192, 0.19)
        self.query_logits = _Linear(members, 192, 7)
        pooled_dim = self.heads * 17
        self.first = _Block(
            members, 192 + pooled_dim + 28 + 7 * 8, 256, 0.22
        )
        self.second = _Block(members, 256, 192, 0.17)
        self.third = _Block(members, 192, 128, 0.10)
        self.output = _Linear(members, 128, 7)

        self.class_first = _Linear(members, self.heads + 8 + 5, 40)
        self.class_second = _Linear(members, 40, 24)
        self.class_output = _Linear(members, 24, 1)

    def forward(self, base, bins, pair, labels):
        m = self.members
        if base.ndim == 2:
            base = base.unsqueeze(0).expand(m, -1, -1)
            bins = bins.unsqueeze(0).expand(m, -1, -1)
            pair = pair.unsqueeze(0).expand(m, -1, -1, -1)
            labels = labels.unsqueeze(0).expand(m, -1, -1, -1)

        b, k = pair.shape[1:3]
        query = self.query(torch.cat([base, bins * 0.46], dim=-1))
        q_logits = self.query_logits(query)
        context = self.context(base).unsqueeze(2)

        pair_input = torch.cat([
            pair[:, :, :, :-34],
            pair[:, :, :, -34:] * self.grid_weight
        ], dim=-1)

        z = self.pair1(pair_input.reshape(m, b * k, -1))
        z = z.reshape(m, b, k, 80)
        z = F.silu(z + 0.28 * context)
        z = F.silu(self.pair2(z.reshape(m, b * k, 80)))

        attention = self.attention(z).reshape(m, b, k, self.heads)
        values = torch.tanh(self.values(z)).reshape(m, b, k, 10)
        evidence = self.evidence(z).reshape(m, b, k, 8)

        same_soil = pair[:, :, :, 40:41]
        log_distance = pair[:, :, :, 42:43]
        log_terrain = pair[:, :, :, 43:44]
        normal = pair[:, :, :, 60:61]

        attention = attention - self.prior * log_distance
        simple_score = -3.0 * log_distance + 0.85 * same_soil
        close_score = -7.0 * log_distance
        terrain_score = -5.0 * log_terrain + 1.15 * same_soil - 0.5 * normal

        if self.training:
            mask = torch.rand(m, b, k, 1, device=pair.device) > self.keep
            mask[:, :, -1, :] = False
            attention = attention.masked_fill(mask, -1e4)
            simple_score = simple_score.masked_fill(mask, -1e4)
            close_score = close_score.masked_fill(mask, -1e4)
            terrain_score = terrain_score.masked_fill(mask, -1e4)
            available = (~mask).to(pair.dtype)
        else:
            available = torch.ones_like(log_distance)

        attention = torch.softmax(attention, dim=2)
        joined = torch.cat([labels, values], dim=-1)
        pooled = torch.matmul(attention.transpose(-1, -2), joined)
        votes = pooled[:, :, :, :7].transpose(-1, -2)

        simple = (torch.softmax(simple_score, dim=2) * labels).sum(dim=2)
        close = (torch.softmax(close_score, dim=2) * labels).sum(dim=2)
        terrain_vote = (
            torch.softmax(terrain_score, dim=2) * labels
        ).sum(dim=2)

        strength = (
            F.softplus(evidence.clamp(-12.0, 12.0))
            * torch.exp(-2.5 * log_distance)
            * available
        )
        class_evidence = torch.matmul(
            labels.transpose(-1, -2), strength
        )
        class_evidence = torch.log1p(class_evidence * 3.0)

        class_counts = (available * labels).sum(dim=2)
        proportions = class_counts / available.sum(dim=2).clamp_min(1.0)
        class_features = torch.cat([
            votes * 3.0, class_evidence,
            simple.unsqueeze(-1) * 3.0,
            close.unsqueeze(-1) * 2.0,
            terrain_vote.unsqueeze(-1) * 2.0,
            proportions.unsqueeze(-1) * 3.0,
            q_logits.unsqueeze(-1) * 0.4
        ], dim=-1)

        class_hidden = F.silu(
            self.class_first(class_features.reshape(m, b * 7, -1))
        )
        class_hidden = F.silu(self.class_second(class_hidden))
        class_logits = self.class_output(class_hidden).reshape(m, b, 7)

        x = torch.cat([
            query, pooled.reshape(m, b, -1) * 2.35,
            simple * 3.0, close * 2.0, terrain_vote * 2.0,
            proportions * 2.0, class_evidence.reshape(m, b, -1)
        ], dim=-1)
        x = self.first(x)
        x = self.second(x)
        x = self.third(x)
        return self.output(x) + 0.35 * q_logits + 0.60 * class_logits


class Classifier:
    def __init__(self):
        self.device = None
        self.models = []
        self.batch_size = 16

    @staticmethod
    def _array(x):
        return np.ascontiguousarray(x, dtype=np.float32)

    @staticmethod
    def _schedule(epoch, epochs, peak):
        if epoch < 4:
            return peak * (0.25 + 0.75 * (epoch + 1) / 4.0)
        t = (epoch - 4.0) / max(1.0, epochs - 5.0)
        return peak * (0.035 + 0.965 * 0.5 * (1.0 + math.cos(math.pi * t)))

    @staticmethod
    def _permutations(members, n, device):
        return torch.stack([
            torch.randperm(n, device=device) for _ in range(members)
        ], dim=0)

    @staticmethod
    def _snapshot(model):
        return {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }

    @staticmethod
    def _probabilities(logits, graph):
        result = []
        groups = 3 if graph else 4
        for group in range(groups):
            group_logits = logits[group::groups]
            for t in (0.82, 1.13):
                result.append(
                    torch.softmax(group_logits / t, dim=-1).mean(dim=0)
                )
        return torch.stack(result, dim=0)

    @torch.no_grad()
    def _evaluate(self, model, features, graph_data=None):
        result = []
        graph = graph_data is not None
        model.eval()
        for start in range(0, features[0].shape[0], 96):
            end = start + 96
            if graph:
                logits = model(
                    features[0][start:end], features[1][start:end],
                    graph_data[0][start:end], graph_data[1][start:end]
                )
            else:
                logits = model(tuple(z[start:end] for z in features))
            result.append(self._probabilities(logits, graph))
        return torch.cat(result, dim=1)

    def _new_model(self, members, base_dim, bin_dim, pair_dim):
        if pair_dim:
            return _GraphNet(
                members, base_dim, bin_dim, pair_dim, self.device
            ).to(self.device)
        return _TabNet(
            members, base_dim, bin_dim, self.device
        ).to(self.device)

    def _train(self, x, y, members, graph, validation=None, deadline=None):
        device = x.device
        transform = _Features(x)
        features = transform.transform(x)
        base_dim = features[0].shape[1]
        bin_dim = features[1].shape[1]
        neighborhood = None
        graph_data = None
        valid_features = None
        valid_graph = None
        pair_dim = 0

        if validation is not None:
            valid_features = transform.transform(validation)

        if graph:
            neighborhood = _Neighborhood(x, y, self.grid)
            graph_data = neighborhood.data(x, training=True)
            pair_dim = graph_data[0].shape[-1]
            if validation is not None:
                valid_graph = neighborhood.data(validation)
            batch = 160
            epochs = 96
            peak = 0.0028
            checkpoints = (32, 62, 96)
        else:
            batch = 256
            epochs = 116
            peak = 0.0033
            checkpoints = (42, 80, 116)

        model = self._new_model(members, base_dim, bin_dim, pair_dim)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=peak,
            betas=(0.9, 0.975),
            weight_decay=0.012,
            fused=(device.type == "cuda")
        )

        snapshots = []
        predictions = []
        n = len(y)

        for epoch in range(epochs):
            model.train()
            lr = self._schedule(epoch, epochs, peak)
            for group in optimizer.param_groups:
                group["lr"] = lr

            order = self._permutations(members, n, device)
            for start in range(0, n, batch):
                indices = order[:, start:start + batch]
                if indices.shape[1] < 16:
                    continue
                optimizer.zero_grad(set_to_none=True)

                if graph:
                    logits = model(
                        features[0][indices], features[1][indices],
                        graph_data[0][indices], graph_data[1][indices]
                    )
                else:
                    logits = model(tuple(z[indices] for z in features))

                loss = F.cross_entropy(
                    logits.flatten(0, 1),
                    y[indices].flatten(),
                    label_smoothing=0.006 if graph else 0.009
                )
                loss.backward()
                optimizer.step()

            checkpoint = epoch + 1 in checkpoints
            stop = False
            if deadline is not None and (epoch + 1) % 3 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                stop = time.monotonic() >= deadline

            if checkpoint or stop:
                model.eval()
                if validation is not None:
                    predictions.append(
                        self._evaluate(model, valid_features, valid_graph)
                    )
                else:
                    snapshots.append(self._snapshot(model))

            if stop:
                break

        if validation is not None:
            while len(predictions) < 3:
                predictions.append(predictions[-1])
            return torch.cat(predictions, dim=0)

        while len(snapshots) < 3:
            snapshots.append(snapshots[-1])

        return (
            transform, neighborhood,
            (members, base_dim, bin_dim, pair_dim), snapshots
        )

    @staticmethod
    def _blend(validation, y):
        valid = validation.double().clamp_min(1e-9)
        count = valid.shape[0]
        idx = torch.arange(len(y), device=y.device)
        likelihood = valid[:, idx, y]
        prior = torch.ones(count, dtype=torch.float64, device=y.device)
        prior[:24] *= 0.46 / 24.0
        prior[24:] *= 0.54 / 18.0
        prior /= prior.sum()

        weights = prior.clone()
        for _ in range(240):
            mix = (weights[:, None] * likelihood).sum(0).clamp_min(1e-12)
            gradient = (likelihood / mix[None, :]).mean(1)
            gradient = gradient - 0.006 * torch.log(
                (weights / prior).clamp_min(1e-12)
            )
            weights = weights * torch.exp(
                1.7 * (gradient - gradient.mean())
            )
            weights = weights / weights.sum()

        weights = 0.94 * weights + 0.06 * prior
        probabilities = (weights[:, None, None] * valid).sum(dim=0)
        logp = probabilities.clamp_min(1e-9).log()

        bias = torch.zeros(7, device=y.device, dtype=torch.float64)
        scale = torch.ones_like(bias)
        bias.requires_grad_()
        scale.requires_grad_()
        optimizer = torch.optim.Adam([bias, scale], lr=0.025)

        for _ in range(100):
            optimizer.zero_grad(set_to_none=True)
            logits = logp * scale + bias
            loss = F.cross_entropy(logits, y)
            loss = loss + 0.007 * bias.square().sum()
            loss = loss + 0.012 * (scale - 1.0).square().sum()
            loss.backward()
            optimizer.step()

        bias = 0.70 * (bias.detach() - bias.detach().mean())
        scale = 1.0 + 0.70 * (scale.detach() - 1.0)
        return weights.float(), bias.float(), scale.float()

    @staticmethod
    def _splits(y, seed, count):
        rng = np.random.RandomState(seed)
        classes = []
        for label in range(7):
            ids = np.flatnonzero(y == label)
            rng.shuffle(ids)
            classes.append(ids)

        for fold in range(count):
            training = []
            validation = []
            for ids in classes:
                cut = max(1, int(round(len(ids) * 0.18)))
                start = fold * cut
                end = start + cut
                validation.append(ids[start:end])
                training.append(np.concatenate([ids[:start], ids[end:]]))
            train = np.concatenate(training)
            valid = np.concatenate(validation)
            rng.shuffle(train)
            rng.shuffle(valid)
            yield train, valid

    def _prepare(self, trained, weights, graph):
        transform, neighborhood, specification, states = trained
        per_checkpoint = 6 if graph else 8
        components = []

        for i, state in enumerate(states):
            instance = self._new_model(*specification)
            instance.load_state_dict(state)
            instance.eval()
            instance.requires_grad_(False)
            w = weights[
                i * per_checkpoint:(i + 1) * per_checkpoint
            ].reshape(-1, 1, 1).contiguous()
            components.append((instance, w))

        return transform, neighborhood, components

    def fit(self, X_train, y_train, seed):
        start_time = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        gpu = self.device.type == "cuda"

        if gpu:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        x_np = self._array(X_train)
        y_np = np.ascontiguousarray(y_train, dtype=np.int64)
        x = torch.as_tensor(x_np, device=self.device)
        y = torch.as_tensor(y_np, device=self.device)

        self.models = []
        self.grid = _GridGeometry(x)

        val_tab_members = 12 if gpu else 4
        val_graph_members = 9 if gpu else 3
        tab_members = 28 if gpu else 4
        graph_members = 18 if gpu else 3
        folds = 3 if gpu else 1
        predictions = []
        targets = []

        for fold, (train_np, valid_np) in enumerate(
            self._splits(y_np, int(seed), folds)
        ):
            if fold > 0 and time.monotonic() - start_time > 1490.0:
                break

            train_ids = torch.as_tensor(
                train_np, dtype=torch.long, device=self.device
            )
            valid_ids = torch.as_tensor(
                valid_np, dtype=torch.long, device=self.device
            )

            x_train = x[train_ids]
            y_train_t = y[train_ids]
            x_valid = x[valid_ids]
            fold_start = time.monotonic()
            remaining = max(
                60.0, start_time + 1770.0 - fold_start
            )
            fold_budget = remaining / max(1, folds - fold)

            tab_valid = self._train(
                x_train, y_train_t, val_tab_members, False,
                validation=x_valid,
                deadline=fold_start + 0.33 * fold_budget
            )
            graph_valid = self._train(
                x_train, y_train_t, val_graph_members, True,
                validation=x_valid,
                deadline=fold_start + fold_budget
            )

            predictions.append(torch.cat([tab_valid, graph_valid], dim=0))
            targets.append(y[valid_ids])
            del tab_valid, graph_valid, x_train, y_train_t, x_valid

        validation = torch.cat(predictions, dim=1)
        self.weights, self.bias, self.scale = self._blend(
            validation, torch.cat(targets)
        )
        del validation, predictions, targets

        now = time.monotonic()
        remaining = max(60.0, start_time + 4070.0 - now)
        tab = self._train(
            x, y, tab_members, False,
            deadline=now + remaining * 0.32
        )
        self.models.append(self._prepare(tab, self.weights[:24], False))
        del tab

        graph = self._train(
            x, y, graph_members, True,
            deadline=start_time + 4070.0
        )
        self.models.append(self._prepare(graph, self.weights[24:], True))
        del graph

        if gpu:
            torch.cuda.synchronize(self.device)
        return self

    @torch.inference_mode()
    def _predict_block(self, x):
        total = torch.zeros(
            (self.batch_size, 7), dtype=torch.float32, device=self.device
        )
        features = self.models[0][0].transform(x)

        for transform, neighborhood, components in self.models:
            graph = neighborhood is not None
            if graph:
                pair, labels = neighborhood.make(x)

            for model, weights in components:
                if graph:
                    logits = model(features[0], features[1], pair, labels)
                else:
                    logits = model(features)
                probabilities = self._probabilities(logits, graph)
                total.add_((probabilities * weights).sum(dim=0))

        scores = total.clamp_min(1e-9).log() * self.scale + self.bias
        return scores.argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        array = self._array(X)
        n = len(array)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        outputs = []
        for start in range(0, n, self.batch_size):
            part = array[start:start + self.batch_size]
            size = len(part)
            if size != self.batch_size:
                padded = np.empty((self.batch_size, 54), dtype=np.float32)
                padded[:size] = part
                padded[size:] = part[-1]
                part = padded

            x = torch.as_tensor(part, device=self.device)
            outputs.append(self._predict_block(x)[:size])

        return torch.cat(outputs, dim=0).cpu().numpy().astype(
            np.int64, copy=False
        )
