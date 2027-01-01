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
        x = self.norm(x.transpose(1, 2).reshape(1, m * d, b))
        x = x.reshape(m, d, b).transpose(1, 2)
        return F.dropout(F.silu(x), self.dropout, self.training)


class _Features:
    def __init__(self, x):
        numeric, continuous, spatial = self._raw(x)
        self.mean = numeric.mean(0)
        self.std = numeric.std(0).clamp_min(1e-4)
        self.spatial_mean = spatial.mean(0)
        self.indicator_mean = x[:, 10:].mean(0)

        levels = torch.linspace(0.015, 0.985, 21, device=x.device)
        self.knots = torch.quantile(continuous, levels, dim=0).T.contiguous()
        self.width = torch.maximum(
            self.knots[:, 1:] - self.knots[:, :-1],
            continuous.std(0).clamp_min(1e-4)[:, None] * 0.027
        )

        self.period_scale = x.new_tensor([
            115.0, 20.0, 175.0, 57.0, 580.0,
            63.0, 65.0, 80.0, 580.0, 115.0,
            175.0, 760.0, 760.0, 100.0, 150.0
        ])
        self.spatial_scale = x.new_tensor([
            95.0, 310.0, 310.0, 155.0, 75.0
        ])

    @staticmethod
    def _raw(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.0)
        slope = s * (math.pi / 180.0)
        east = torch.sin(angle)
        north = torch.cos(angle)
        steep = torch.sin(slope)
        gradient = torch.tan(slope.clamp_max(1.35))
        water = e - v
        dist = torch.sqrt(h.square() + v.square() + 1.0)
        inclination = torch.atan2(v, h + 1.0)
        logh = torch.log1p(h)
        logr = torch.log1p(r)
        logf = torch.log1p(f)
        predicted = h * gradient
        relief = v - predicted
        minimum = torch.minimum(r, f)
        maximum = torch.maximum(r, f)

        numeric = torch.stack([
            e, east, north, s, h, v, r, m, n, p, f,
            water, dist, inclination, v.abs(),
            logh, logr, logf, torch.log1p(v.abs()),
            r - f, r + f, r - h, f - h,
            minimum, maximum, m - p, n - m, n - p,
            m + n + p, steep * east, steep * north,
            torch.cos(slope), e + v, e - 0.25 * h,
            f / (r + f + 100.0), h / (dist + 1.0),
            torch.sqrt(r.square() + f.square() + 1.0),
            torch.log1p(minimum), torch.log1p(maximum),
            torch.minimum(h, minimum),
            torch.maximum(h, maximum),
            gradient * east, gradient * north,
            v / (h + 30.0), predicted, relief,
            v / (predicted + 20.0),
            water - 0.10 * h, e - 0.10 * r,
            e - 0.10 * f, e + 0.10 * r,
            e + 0.10 * f, e - 0.5 * v,
            torch.sqrt(h + 1.0),
            torch.sqrt(f + 1.0),
            torch.sqrt(r + 1.0),
            torch.sin(2.0 * angle),
            torch.cos(2.0 * angle),
            torch.sin(3.0 * angle),
            torch.cos(3.0 * angle),
            (h == 0).float(), (v < 0).float(),
            (v == 0).float(), (s == 0).float(),
            (m + p) - 2.0 * n,
            torch.abs(m - p),
            torch.asinh(v / 25.0),
            torch.asinh(relief / 35.0)
        ], dim=1)

        continuous = torch.stack([
            e, s, h, v, r, m, n, p, f, water,
            dist, r - f, r + f, e - 0.5 * v,
            minimum
        ], dim=1)
        spatial = torch.stack([e, r, f, h, v], dim=1)
        return numeric, continuous, spatial

    def transform(self, x):
        numeric, continuous, spatial = self._raw(x)
        z = ((numeric - self.mean) / self.std).clamp(-5.0, 5.0)

        indicators = x[:, 10:] - self.indicator_mean
        indicators = torch.cat([
            indicators[:, :4] * 2.9,
            indicators[:, 4:] * 4.0
        ], dim=1)

        bins = (
            (continuous[:, :, None] - self.knots[None, :, :-1])
            / self.width[None, :, :]
        ).clamp(0.0, 1.0)
        bins = (bins - 0.5).flatten(1)

        base = torch.cat([z, indicators], dim=1)
        periodic = (continuous - self.knots[:, 10]) / self.period_scale
        spatial = (spatial - self.spatial_mean) / self.spatial_scale
        return base, bins, periodic, spatial


class _TabNet(nn.Module):
    def __init__(self, members, base_dim, bin_dim, device):
        super().__init__()
        self.members = members
        groups = torch.arange(members, device=device) % 4
        univariate = torch.linspace(-1.85, 2.05, 8, device=device)
        univariate = univariate[None, None, :].expand(members, 15, 8)
        freq = torch.exp(
            univariate + 0.22 * torch.randn(members, 15, 8, device=device)
        )
        importance = torch.tensor([
            1.0, 0.35, 0.62, 0.52, 1.0,
            0.30, 0.30, 0.30, 1.0, 0.82,
            0.40, 0.70, 0.60, 0.52, 0.58
        ], device=device)
        self.register_buffer("freq", freq)
        self.register_buffer("importance", importance[None, None, :, None])

        projection = torch.randn(members, 5, 96, device=device)
        projection[:, 3:, :] *= 0.36
        radii = torch.exp(
            torch.empty(members, 1, 96, device=device).uniform_(-1.45, 1.65)
        )
        projection = projection * radii
        projection[groups == 3, 3:, :] *= 0.25
        self.register_buffer("projection", projection)

        for name, values in (
            ("bin_weight", [0.72, 0.42, 0.40, 0.32]),
            ("period_weight", [0.0, 0.55, 0.30, 0.24]),
            ("spatial_weight", [0.0, 0.14, 0.48, 0.67])
        ):
            self.register_buffer(
                name, torch.tensor(values, device=device)[groups, None, None]
            )

        dimensions = base_dim + bin_dim + 15 * 16 + 192
        self.first = _Block(members, dimensions, 288, 0.17)
        self.second = _Block(members, 288, 256, 0.23)
        self.third = _Block(members, 256, 192, 0.17)
        self.fourth = _Block(members, 192, 128, 0.09)
        self.output = _Linear(members, 128, 7)

    def forward(self, base, bins, periodic, spatial):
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
            base,
            bins * self.bin_weight,
            waves * self.period_weight,
            waves2 * self.spatial_weight
        ], dim=-1)
        x = self.first(x)
        x = self.second(x)
        x = self.third(x)
        x = self.fourth(x)
        return self.output(x)


class _Grid:
    def __init__(self, x):
        device = x.device
        self.limit = int(x[:, [3, 5, 9]].max().item()) + 600
        self.limit = max(1000, self.limit)
        radius = 12
        shifts = [
            (i, j) for i in range(1, radius + 1)
            for j in range(i + 1)
            if i * i + j * j <= radius * radius
        ]
        shifts.sort(key=lambda z: z[0] * z[0] + z[1] * z[1])
        self.shifts = torch.tensor(shifts, device=device, dtype=torch.float32)
        self.length = self.shifts.square().sum(1).sqrt() * 30.0
        self.count = len(shifts)
        self.bound = radius * 30 + 2
        self.width = 2 * self.bound + 1

        side = int(math.ceil(self.limit / 30.0)) + 1
        axis = torch.arange(-side, side + 1, device=device, dtype=torch.float32)
        xx, yy = torch.meshgrid(axis, axis, indexing="ij")
        xx = xx.flatten()
        yy = yy.flatten()
        raw = torch.sqrt(xx.square() + yy.square()) * 30.0
        valid = raw < self.limit - 0.5
        xx, yy, raw = xx[valid], yy[valid], raw[valid]

        observed = x[:, [3, 5, 9]].long().flatten()
        rounded = raw.round().long()
        truncated = raw.floor().long()
        hr = torch.zeros(self.limit, device=device)
        ht = torch.zeros_like(hr)
        ones = torch.ones_like(raw)
        hr.scatter_add_(0, rounded, ones)
        ht.scatter_add_(0, truncated, ones)
        self.rounded = bool(
            ((hr[observed] > 0).float().sum()
             >= (ht[observed] > 0).float().sum()).item()
        )
        source = rounded if self.rounded else truncated
        self.population = hr if self.rounded else ht
        self.population = self.population.clamp_min(1.0)

        table = torch.zeros(
            self.limit, self.count, self.width,
            device=device, dtype=torch.float32
        )
        flat = table.view(-1)
        for j, (dx, dy) in enumerate(shifts):
            target = torch.sqrt(
                (xx + dx).square() + (yy + dy).square()
            ) * 30.0
            target = target.round().long() if self.rounded else target.floor().long()
            delta = (target - source + self.bound).clamp(0, self.width - 1)
            index = (source * self.count + j) * self.width + delta
            flat.scatter_add_(0, index, ones)

        self.table = table.to(torch.uint8)
        self.offset = torch.arange(self.count, device=device)
        self.scale = (2.0 * self.length + 1.0)
        self.masks = [
            self.length <= 65.0,
            (self.length > 65.0) & (self.length <= 135.0),
            (self.length > 135.0) & (self.length <= 225.0),
            self.length > 225.0
        ]
        self.angular = torch.stack([
            self.shifts[:, 0], self.shifts[:, 1]
        ], dim=1) * 30.0

    def _lookup(self, a, b):
        a = a.long().clamp(0, self.limit - 1)
        b = b.long().clamp(0, self.limit - 1)
        delta = b - a
        index = (delta + self.bound).clamp(0, self.width - 1)
        hits = self.table[a[..., None], self.offset, index[..., None]].float()
        feasible = delta.abs()[..., None] <= self.length + 1.0
        hits = hits * feasible
        denom = torch.sqrt(self.population[a] * self.population[b])
        evidence = hits * self.scale / denom[..., None]
        return hits, evidence.clamp_max(100.0), feasible.float()

    def features(self, q, ref):
        h1, r1, f1 = q[:, 3:4], q[:, 5:6], q[:, 9:10]
        h2, r2, f2 = ref[:, :, 3], ref[:, :, 5], ref[:, :, 9]
        hc, he, hp = self._lookup(h1, h2)
        rc, re, rp = self._lookup(r1, r2)
        fc, fe, fp = self._lookup(f1, f2)

        water = (q[:, 0:1] - q[:, 4:5]) - (ref[:, :, 0] - ref[:, :, 4])
        same_water = (water == 0).float()[..., None]
        water_match = torch.exp(-water.abs()[..., None] / 5.0)

        de = (q[:, 0:1] - ref[:, :, 0]).abs()[..., None]
        angle1 = q[:, 1:2] * (math.pi / 180.0)
        angle2 = ref[:, :, 1] * (math.pi / 180.0)
        slope1 = torch.tan(q[:, 2:3] * (math.pi / 180.0))
        slope2 = torch.tan(ref[:, :, 2] * (math.pi / 180.0))
        gx = (slope1 * angle1.sin() + slope2 * angle2.sin()).abs() * 0.5
        gy = (slope1 * angle1.cos() + slope2 * angle2.cos()).abs() * 0.5
        gx, gy = gx[..., None], gy[..., None]
        dx, dy = self.angular[:, 0], self.angular[:, 1]

        residual = torch.minimum(
            (de - (gx * dx + gy * dy)).abs(),
            (de - (gx * dx - gy * dy).abs()).abs()
        )
        residual = torch.minimum(
            residual,
            torch.minimum(
                (de - (gx * dy + gy * dx)).abs(),
                (de - (gx * dy - gy * dx).abs()).abs()
            )
        )
        slope_fit = torch.exp(-residual / (3.5 + 0.065 * self.length))
        elevation_fit = torch.exp(
            -de / (8.0 + self.length * (0.11 + 0.45 * (gx + gy)))
        )

        possible = hp * rp * fp
        fire = (0.075 + fe).sqrt()
        road = (0.45 + re).sqrt()
        hydro = (0.65 + he * (0.25 + 2.75 * water_match)).sqrt()
        joint = possible * fire * road * hydro
        fitted = joint * (0.22 + 0.78 * slope_fit) * elevation_fit
        exact = (fc > 0).float() * (rc > 0).float() * possible
        triple = exact * (hc > 0).float()

        features = []
        for mask in self.masks:
            for value in (joint, fitted, exact, triple):
                selected = value[..., mask]
                features.append(torch.log1p(selected.mean(-1) * 3.0))
            features.append(torch.log1p(fitted[..., mask].amax(-1)))
            features.append(
                torch.log1p((fe * possible)[..., mask].mean(-1))
            )

        for value in (
            (fc > 0).float() * possible,
            exact,
            triple,
            triple * same_water,
            possible
        ):
            minimum = torch.where(
                value > 0, self.length, 480.0
            ).amin(-1)
            features.append(torch.log1p(minimum / 60.0))

        features.extend([
            torch.log1p((fitted * (120.0 / self.length)).amax(-1)),
            torch.log1p((joint * (90.0 / self.length)).amax(-1)),
            torch.log1p((exact * slope_fit).sum(-1)),
            torch.log1p((triple * slope_fit).sum(-1)),
            torch.log1p((he * water_match * possible).amax(-1)),
            torch.log1p((re * possible).amax(-1)),
            torch.log1p((fe * possible).amax(-1))
        ])
        return torch.stack(features, dim=-1)


class _Neighborhood:
    def __init__(self, x, y, grid, k=80):
        self.x = x
        self.grid = grid
        self.k = min(k, len(x) - 1)
        self.g = self._geometry(x)
        self.wilderness = x[:, 10:14].argmax(1)
        self.soil = x[:, 14:].argmax(1)
        self.labels = F.one_hot(y, 7).float()

    @staticmethod
    def _geometry(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.0)
        slope = s * (math.pi / 180.0)
        return torch.stack([
            e / 55.0, r / 160.0, f / 160.0,
            h / 105.0, v / 40.0, (e - v) / 65.0,
            s / 14.0, m / 45.0, n / 45.0, p / 55.0,
            torch.sin(angle), torch.cos(angle),
            torch.sin(slope) * torch.sin(angle) * 3.0,
            torch.sin(slope) * torch.cos(angle) * 3.0
        ], dim=1)

    def _indices(self, g, wilderness, soil, self_indices):
        ref = self.g
        e = g[:, 0:1] - ref[None, :, 0]
        r = g[:, 1:2] - ref[None, :, 1]
        f = g[:, 2:3] - ref[None, :, 2]
        distance = e.square() + r.square() + f.square()

        for j, weight in ((3, 0.46), (4, 0.29), (5, 0.19)):
            difference = g[:, j:j + 1] - ref[None, :, j]
            distance.add_(difference.square().clamp_max_(16.0), alpha=weight)

        distance.add_(
            (soil[:, None] != self.soil[None, :]).float(), alpha=0.83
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
        g = self._geometry(x)
        wilderness = x[:, 10:14].argmax(1)
        soil = x[:, 14:].argmax(1)
        indices = self._indices(g, wilderness, soil, self_indices)
        ref = self.x[indices]
        delta = g[:, None, :] - self.g[indices]
        signed = torch.asinh(delta)
        absolute = signed.abs()

        same_soil = (soil[:, None] == self.soil[indices]).float()
        same_wilderness = (wilderness[:, None] == self.wilderness[indices]).float()
        e, r, f, h, v = delta[:, :, :5].unbind(-1)

        geo = torch.sqrt(e.square() + r.square() + f.square() + 1e-6)
        terrain = torch.sqrt(
            geo.square() + 0.5 * h.square() + 0.35 * v.square() + 1e-6
        )
        road_fire = torch.sqrt(r.square() + f.square() + 1e-6)

        water_delta = (
            (x[:, 0:1] - x[:, 4:5]) -
            (ref[:, :, 0] - ref[:, :, 4])
        )
        dh = x[:, 3:4] - ref[:, :, 3]
        dr = x[:, 5:6] - ref[:, :, 5]
        df = x[:, 9:10] - ref[:, :, 9]
        de = x[:, 0:1] - ref[:, :, 0]
        dv = x[:, 4:5] - ref[:, :, 4]
        da = (x[:, 1:2] - ref[:, :, 1]) * (math.pi / 180.0)
        steep = torch.tan(
            (x[:, 2:3] + ref[:, :, 2]) * (math.pi / 360.0)
        )
        lower = torch.maximum(torch.maximum(dr.abs(), df.abs()), dh.abs())
        angular = torch.sqrt(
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
            e / (0.5 + geo),
            h / (0.5 + terrain),
            v / (0.5 + terrain),
            (water_delta == 0).float(),
            (water_delta.abs() <= 2).float(),
            torch.exp(-water_delta.abs() / 8.0),
            torch.asinh(water_delta / 15.0),
            torch.log1p(water_delta.abs() / 10.0),
            (dh == 0).float(), (dr == 0).float(), (df == 0).float(),
            (dv == 0).float(), (de == 0).float(),
            torch.cos(da), torch.sin(da),
            torch.log1p(angular),
            torch.log1p(lower / 60.0),
            torch.asinh(de / (10.0 + steep * lower)),
            torch.asinh((de - dh * steep) / 25.0),
            torch.asinh((dv - dh * steep) / 25.0),
            torch.log1p(
                (de.abs() - steep * lower).clamp_min(0) / 15.0
            ),
            torch.log1p((dr.abs() - df.abs()).abs() / 60.0),
            torch.log1p((dh.abs() - df.abs()).abs() / 60.0),
            torch.log1p((dh.abs() - dr.abs()).abs() / 60.0),
            torch.log1p(
                torch.sqrt(dr.square() + df.square() + dh.square() + 1.0)
                / 100.0
            ),
            (x[:, 3:4] == 0).float().expand_as(dh),
            (ref[:, :, 3] == 0).float(),
            torch.asinh((ref[:, :, 0] - 2750.0) / 350.0),
            torch.log1p(ref[:, :, 3] / 120.0),
            torch.log1p(ref[:, :, 5] / 750.0),
            torch.log1p(ref[:, :, 9] / 750.0)
        ], dim=-1)

        grid = self.grid.features(x, ref)
        pair = torch.cat([signed, absolute, extras, grid], dim=-1)
        labels = self.labels[indices]
        return pair, labels

    def dataset(self, x, training=False):
        pairs = []
        labels = []
        for start in range(0, len(x), 128):
            end = min(start + 128, len(x))
            ids = (
                torch.arange(start, end, device=x.device)
                if training else None
            )
            pair, label = self.make(x[start:end], ids)
            pairs.append(pair)
            labels.append(label)
        return torch.cat(pairs, dim=0), torch.cat(labels, dim=0)


class _GraphNet(nn.Module):
    def __init__(self, members, base_dim, bin_dim, pair_dim, device, shared):
        super().__init__()
        self.members = members
        self.shared = shared
        self.heads = 12
        self.pair1 = _Linear(members, pair_dim, 80)
        self.pair2 = _Linear(members, 80, 64)
        self.context = _Linear(members, base_dim, 80)
        self.attention = _Linear(members, 64, self.heads)
        self.values = _Linear(members, 64, 8)

        prior = torch.tensor([
            0.0, 0.5, 1.0, 1.5, 2.0, 2.5,
            3.0, 3.5, 4.0, 5.0, 6.0, 8.0
        ], device=device)
        self.register_buffer("prior", prior.view(1, 1, 1, -1))
        keep = torch.linspace(0.69, 0.94, members, device=device)
        self.register_buffer("keep", keep.view(members, 1, 1, 1))

        self.query = _Block(members, base_dim + bin_dim, 160, 0.20)
        self.first = _Block(members, 160 + 180 + 28, 224, 0.22)
        self.second = _Block(members, 224, 160, 0.17)
        self.third = _Block(members, 160, 96, 0.09)
        self.output = _Linear(members, 96, 7)

        if shared:
            self.edge_score = _Linear(members, 64, 8)
            self.query_class = _Linear(members, 160, 7 * 12)
            self.query_global = _Linear(members, 160, 24)
            self.class1 = _Linear(members, 12 + 24 + 12 + 8 + 8 + 4 + 7, 80)
            self.class2 = _Linear(members, 80, 48)
            self.class_out = _Linear(members, 48, 1)
            self.register_buffer(
                "identity", torch.eye(7, device=device).view(1, 1, 7, 7)
            )
            self.register_buffer(
                "edge_prior",
                torch.tensor(
                    [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 7.0, 9.0],
                    device=device
                ).view(1, 1, 1, 8)
            )

    def forward(self, base, bins, pair, labels):
        m = self.members
        if base.ndim == 2:
            base = base.unsqueeze(0).expand(m, -1, -1)
            bins = bins.unsqueeze(0).expand(m, -1, -1)
            pair = pair.unsqueeze(0).expand(m, -1, -1, -1)
            labels = labels.unsqueeze(0).expand(m, -1, -1, -1)

        b, k = pair.shape[1:3]
        query = self.query(torch.cat([base, bins * 0.46], dim=-1))
        context = self.context(base).unsqueeze(2)
        z = self.pair1(pair.reshape(m, b * k, -1))
        z = F.silu(z.reshape(m, b, k, 80) + 0.23 * context)
        z = F.silu(self.pair2(z.reshape(m, b * k, 80)))

        attention = self.attention(z).reshape(m, b, k, self.heads)
        values = torch.tanh(self.values(z)).reshape(m, b, k, 8)
        log_distance = pair[:, :, :, 30:31]
        terrain = pair[:, :, :, 31:32]
        same_soil = pair[:, :, :, 28:29]
        attention = attention - self.prior * log_distance

        if self.training:
            mask = torch.rand(m, b, k, 1, device=pair.device) > self.keep
            mask[:, :, -1, :] = False
            attention = attention.masked_fill(mask, -1e4)
        else:
            mask = None

        attention = torch.softmax(attention, dim=2)
        joined = torch.cat([labels, values], dim=-1)
        pooled = torch.matmul(
            attention.transpose(-1, -2), joined
        ).reshape(m, b, -1)

        scores = torch.cat([
            -3.0 * log_distance + 0.85 * same_soil,
            -7.0 * log_distance,
            -5.0 * terrain + 1.5 * same_soil,
            -1.5 * terrain + 2.8 * same_soil
        ], dim=-1)
        if mask is not None:
            scores = scores.masked_fill(mask, -1e4)
        simple = torch.matmul(
            torch.softmax(scores, dim=2).transpose(-1, -2), labels
        )

        x = torch.cat([
            query, pooled * 2.45, simple.flatten(2) * 2.65
        ], dim=-1)
        x = self.first(x)
        x = self.second(x)
        x = self.third(x)
        logits = self.output(x)

        if self.shared:
            score = self.edge_score(z).reshape(m, b, k, 8)
            score = 4.5 * torch.tanh(score / 4.5)
            score = score - self.edge_prior * log_distance
            if mask is not None:
                score = score.masked_fill(mask, -1e4)

            evidence = torch.matmul(
                labels.transpose(-1, -2), torch.exp(score)
            )
            density = torch.log1p(evidence)
            relative = evidence / (0.08 + evidence.sum(2, keepdim=True))
            class_attention = torch.matmul(
                labels.transpose(-1, -2), attention
            )
            qclass = self.query_class(query).reshape(m, b, 7, 12)
            qglobal = self.query_global(query).unsqueeze(2).expand(-1, -1, 7, -1)
            identity = self.identity.expand(m, b, -1, -1)

            local = torch.cat([
                qclass, qglobal,
                class_attention * 3.0,
                density, relative * 3.0,
                simple.transpose(-1, -2) * 3.0,
                identity
            ], dim=-1)
            local = F.silu(self.class1(local.reshape(m, b * 7, -1)))
            local = F.dropout(local, 0.14, self.training)
            local = F.silu(self.class2(local))
            correction = self.class_out(local).reshape(m, b, 7)
            logits = logits * 0.65 + correction

        return logits


class Classifier:
    def __init__(self):
        self.device = None
        self.models = []
        self.batch_size = 32

    @staticmethod
    def _array(x):
        return np.ascontiguousarray(x, dtype=np.float32)

    @staticmethod
    def _schedule(epoch, epochs, peak):
        if epoch < 5:
            return peak * (0.22 + 0.78 * (epoch + 1) / 5.0)
        t = (epoch - 5.0) / max(1.0, epochs - 6.0)
        return peak * (0.035 + 0.965 * 0.5 * (1.0 + math.cos(math.pi * t)))

    @staticmethod
    def _permutations(members, n, device):
        return torch.stack([
            torch.randperm(n, device=device) for _ in range(members)
        ], dim=0)

    @staticmethod
    def _probabilities(logits, kind):
        groups = 4 if kind == 0 else 1
        m, b, c = logits.shape
        grouped = logits.reshape(m // groups, groups, b, c)
        p1 = torch.softmax(grouped / 0.90, dim=-1).mean(0)
        p2 = torch.softmax(grouped / 1.22, dim=-1).mean(0)
        p3 = torch.softmax(grouped.mean(0) / 1.12, dim=-1)
        return torch.stack([p1, p2, p3], dim=1).flatten(0, 1)

    @torch.no_grad()
    def _evaluate(self, model, data, kind):
        result = []
        model.eval()
        n = len(data[0])
        for start in range(0, n, 96):
            logits = model(*(z[start:start + 96] for z in data))
            result.append(self._probabilities(logits, kind))
        return torch.cat(result, dim=1)

    def _build(self, kind, members, data):
        bd, kd = data[0].shape[-1], data[1].shape[-1]
        if kind == 0:
            return _TabNet(members, bd, kd, self.device).to(self.device)
        return _GraphNet(
            members, bd, kd, data[2].shape[-1],
            self.device, shared=(kind == 2)
        ).to(self.device)

    def _train(self, data, y, kind, members, validation, deadline):
        device = self.device
        model = self._build(kind, members, data)
        if kind == 0:
            batch, epochs, peak = 256, 112, 0.0034
            checkpoints = (42, 76, 112)
        elif kind == 1:
            batch, epochs, peak = 192, 92, 0.0029
            checkpoints = (34, 62, 92)
        else:
            batch, epochs, peak = 192, 84, 0.00265
            checkpoints = (32, 56, 84)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=peak,
            betas=(0.9, 0.975), weight_decay=0.014,
            fused=(device.type == "cuda")
        )
        saved = []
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
                logits = model(*(z[indices] for z in data))
                loss = F.cross_entropy(
                    logits.flatten(0, 1),
                    y[indices].flatten(),
                    label_smoothing=0.007 if kind else 0.010
                )
                loss.backward()
                optimizer.step()

            stop = False
            if (epoch + 1) % 3 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                stop = time.monotonic() >= deadline

            if epoch + 1 in checkpoints or stop:
                model.eval()
                if validation is not None:
                    saved.append(self._evaluate(model, validation, kind))
                else:
                    instance = self._build(kind, members, data)
                    instance.load_state_dict(model.state_dict())
                    instance.eval()
                    instance.requires_grad_(False)
                    saved.append(instance)

            if stop:
                break

        while len(saved) < 3:
            saved.append(saved[-1])

        if validation is not None:
            return torch.cat(saved, dim=0)
        return saved

    @staticmethod
    def _folds(y, seed, count):
        rng = np.random.RandomState(seed + 731)
        folds = [[] for _ in range(count)]
        for label in range(7):
            ix = np.flatnonzero(y == label)
            rng.shuffle(ix)
            for j, part in enumerate(np.array_split(ix, count)):
                folds[j].append(part)
        for j in range(count):
            val = np.concatenate(folds[j])
            rng.shuffle(val)
            mask = np.ones(len(y), dtype=bool)
            mask[val] = False
            train = np.flatnonzero(mask)
            rng.shuffle(train)
            yield train, val

    @staticmethod
    def _prior(device):
        values = []
        for mass, groups in ((0.32, 4), (0.30, 1), (0.38, 1)):
            for epoch_mass in (0.19, 0.36, 0.45):
                for _ in range(groups):
                    for temp_mass in (0.31, 0.40, 0.29):
                        values.append(mass * epoch_mass * temp_mass / groups)
        return torch.tensor(values, device=device, dtype=torch.float32)

    def _blend(self, predictions, y):
        prior = self._prior(self.device)
        if predictions is None:
            self.weights = prior
            self.class_weights = prior[:, None].expand(-1, 7).contiguous()
            self.bias = torch.zeros(7, device=self.device)
            self.temperature = torch.tensor(1.0, device=self.device)
            self.log_mix = torch.tensor(0.15, device=self.device)
            return

        p = predictions.detach().clamp_min(1e-7)
        logp = p.log()
        count = p.shape[0]
        family = torch.tensor(
            [0] * 36 + [1] * 9 + [2] * 9,
            device=self.device, dtype=torch.long
        )

        global_shift = nn.Parameter(torch.zeros(count, device=self.device))
        class_shift = nn.Parameter(torch.zeros(3, 7, device=self.device))
        bias = nn.Parameter(torch.zeros(7, device=self.device))
        temperature = nn.Parameter(torch.zeros((), device=self.device))
        ratio = nn.Parameter(torch.tensor(-1.5, device=self.device))

        optimizer = torch.optim.Adam(
            [global_shift, class_shift, bias, temperature, ratio], lr=0.045
        )
        log_prior = prior.log()
        factor = max(1.0, 5000.0 / len(y))

        for step in range(320):
            optimizer.zero_grad(set_to_none=True)
            w = torch.softmax(log_prior + global_shift, dim=0)
            cw = torch.softmax(
                log_prior[:, None] + global_shift[:, None] + class_shift[family],
                dim=0
            )
            arithmetic = (cw[:, None, :] * p).sum(0).clamp_min(1e-7).log()
            geometric = (cw[:, None, :] * logp).sum(0)
            rho = torch.sigmoid(ratio)
            score = (
                (1.0 - rho) * arithmetic + rho * geometric
            ) * temperature.exp() + bias

            loss = F.cross_entropy(score, y)
            loss = loss + factor * (
                0.0030 * (w * (w.clamp_min(1e-9).log() - log_prior)).sum()
                + 0.0035 * class_shift.square().mean()
                + 0.0120 * bias.square().mean()
                + 0.0015 * temperature.square()
                + 0.00010 * (ratio + 1.5).square()
            )
            loss.backward()
            optimizer.step()
            if step == 220:
                optimizer.param_groups[0]["lr"] = 0.012

        with torch.no_grad():
            w = torch.softmax(log_prior + global_shift, dim=0)
            cw = torch.softmax(
                log_prior[:, None] + global_shift[:, None] + class_shift[family],
                dim=0
            )
            self.weights = 0.94 * w + 0.06 * prior
            self.class_weights = (
                0.91 * cw + 0.06 * w[:, None] + 0.03 * prior[:, None]
            ).contiguous()
            self.bias = (bias - bias.mean()).detach() * 0.86
            self.temperature = temperature.exp().detach()
            self.log_mix = torch.sigmoid(ratio).detach()

    def _validation_fold(self, x, y, train_ids, valid_ids, deadline, members):
        tx, ty = x[train_ids], y[train_ids]
        vx = x[valid_ids]
        transform = _Features(tx)
        train_features = transform.transform(tx)
        valid_features = transform.transform(vx)
        neighborhood = _Neighborhood(tx, ty, self.grid)
        graph_train = neighborhood.dataset(tx, training=True)
        graph_valid = neighborhood.dataset(vx)
        train_graph = train_features[:2] + graph_train
        valid_graph = valid_features[:2] + graph_valid

        outputs = []
        for kind in range(3):
            if time.monotonic() >= deadline:
                return None
            data = train_features if kind == 0 else train_graph
            validation = valid_features if kind == 0 else valid_graph
            result = self._train(
                data, ty, kind, members[kind], validation, deadline
            )
            outputs.append(result)
            if time.monotonic() >= deadline:
                return None
        return torch.cat(outputs, dim=0)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        seed = int(seed)
        torch.manual_seed(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"

        if gpu:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        x_np = self._array(X_train)
        y_np = np.ascontiguousarray(y_train, dtype=np.int64)
        x = torch.as_tensor(x_np, device=self.device)
        y = torch.as_tensor(y_np, device=self.device)

        self.models = []
        self.grid = _Grid(x)
        self.transform = _Features(x)
        features = self.transform.transform(x)
        self.neighborhood = _Neighborhood(x, y, self.grid)
        graph_data = self.neighborhood.dataset(x, training=True)
        graph_features = features[:2] + graph_data

        full_members = (24, 12, 12) if gpu else (4, 2, 2)
        val_members = (12, 6, 6) if gpu else (4, 1, 1)
        full_deadlines = (start + 850.0, start + 2050.0, start + 3260.0)

        for kind in range(3):
            data = features if kind == 0 else graph_features
            models = self._train(
                data, y, kind, full_members[kind], None,
                full_deadlines[kind]
            )
            self.models.append(models)

        del graph_data, graph_features, features, data
        if gpu:
            torch.cuda.synchronize(self.device)

        validation_end = start + 4070.0
        fold_predictions = []
        fold_labels = []
        elapsed_folds = []
        nfolds = 5 if gpu else 3

        for train_np, valid_np in self._folds(y_np, seed, nfolds):
            now = time.monotonic()
            if now >= validation_end:
                break
            if elapsed_folds and (
                now + 1.12 * max(elapsed_folds) >= validation_end
            ):
                break

            train_ids = torch.as_tensor(
                train_np, dtype=torch.long, device=self.device
            )
            valid_ids = torch.as_tensor(
                valid_np, dtype=torch.long, device=self.device
            )
            result = self._validation_fold(
                x, y, train_ids, valid_ids, validation_end, val_members
            )
            if result is None:
                break
            fold_predictions.append(result)
            fold_labels.append(y[valid_ids])
            if gpu:
                torch.cuda.synchronize(self.device)
            elapsed_folds.append(time.monotonic() - now)

        if fold_predictions:
            self._blend(
                torch.cat(fold_predictions, dim=1),
                torch.cat(fold_labels, dim=0)
            )
        else:
            self._blend(None, y)

        if gpu:
            torch.cuda.synchronize(self.device)

        return self

    @torch.inference_mode()
    def _predict_block(self, x):
        features = self.transform.transform(x)
        graph = features[:2] + self.neighborhood.make(x)
        parts = []
        for kind, models in enumerate(self.models):
            data = features if kind == 0 else graph
            for model in models:
                logits = model(*data)
                parts.append(self._probabilities(logits, kind))

        p = torch.cat(parts, dim=0).clamp_min(1e-7)
        w = self.class_weights[:, None, :]
        arithmetic = (w * p).sum(0).clamp_min(1e-7).log()
        geometric = (w * p.log()).sum(0)
        score = (
            (1.0 - self.log_mix) * arithmetic + self.log_mix * geometric
        ) * self.temperature + self.bias
        return score.argmax(dim=1)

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
