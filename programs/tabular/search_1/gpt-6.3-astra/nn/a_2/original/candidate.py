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
        nn.init.uniform_(self.weight, -math.sqrt(3 / inputs),
                         math.sqrt(3 / inputs))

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
        numeric, continuous, spatial = self.raw(x)
        self.mean = numeric.mean(0)
        self.scale = numeric.std(0).clamp_min(1e-4)
        self.center = spatial.mean(0)
        self.indicator_mean = x[:, 10:].mean(0)

        q = torch.linspace(0.015, 0.985, 25, device=x.device)
        self.knots = torch.quantile(continuous, q, dim=0).T.contiguous()
        gaps = self.knots[:, 1:] - self.knots[:, :-1]
        floor = continuous.std(0).clamp_min(1e-4)[:, None] * 0.025
        self.width = torch.maximum(gaps, floor)

        self.period_scale = x.new_tensor([
            115., 22., 165., 60., 550., 65., 70., 85.,
            550., 120., 175., 700., 700., 115., 115., 350.
        ])
        self.spatial_scale = x.new_tensor([
            95., 300., 300., 145., 70., 95.
        ])

    @staticmethod
    def raw(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.)
        slope = s * (math.pi / 180.)
        east, north = angle.sin(), angle.cos()
        steep = slope.sin()
        water = e - v
        dist = (h.square() + v.square() + 1.).sqrt()
        inclination = torch.atan2(v, h + 1.)
        potential = h * torch.tan(slope)
        low = torch.minimum(r, f)
        high = torch.maximum(r, f)

        numeric = torch.stack([
            e, east, north, s, h, v, r, m, n, p, f,
            water, dist, inclination, v.abs(),
            torch.log1p(h), torch.log1p(r), torch.log1p(f),
            torch.log1p(v.abs()), r - f, r + f, r - h, f - h,
            low, high, m - p, n - m, n - p, m + n + p,
            steep * east, steep * north, slope.cos(),
            e + v, e - 0.25 * h, f / (r + f + 100.),
            h / (dist + 1.), (r.square() + f.square() + 1.).sqrt(),
            e - 0.10 * h, e + 0.10 * h,
            e - 0.5 * v, e - 1.5 * v,
            potential, potential - v, potential + v,
            v / (h + 30.), v / (potential + 30.),
            torch.log1p(low), torch.log1p(high),
            torch.log1p((r - f).abs()), (r - f).abs(),
            torch.minimum(low, h), r + h, f + h,
            torch.log1p(dist), east * s, north * s,
            (2. * angle).sin(), (2. * angle).cos(),
            (3. * angle).sin(), (3. * angle).cos(),
            (v == 0).float(), (v < 0).float(), (h == 0).float(),
            (s == 0).float(), (p == 0).float(),
            torch.log1p((potential - v).abs()),
            e + 8. * s, e - 8. * s,
            e + 0.08 * f, e - 0.08 * f,
            e + 0.08 * r, e - 0.08 * r
        ], 1)

        continuous = torch.stack([
            e, s, h, v, r, m, n, p, f, water,
            dist, r - f, r + f, e - 0.5 * v,
            e - 0.1 * h, low
        ], 1)
        spatial = torch.stack([e, r, f, h, v, water], 1)
        return numeric, continuous, spatial

    def transform(self, x):
        numeric, continuous, spatial = self.raw(x)
        z = ((numeric - self.mean) / self.scale).clamp(-5., 5.)
        ind = x[:, 10:] - self.indicator_mean
        base = torch.cat([z, ind[:, :4] * 3., ind[:, 4:] * 4.2], 1)
        bins = ((continuous[:, :, None] - self.knots[None, :, :-1])
                / self.width[None]).clamp(0., 1.)
        bins = (bins - 0.5).flatten(1)
        periodic = (continuous - self.knots[:, 12]) / self.period_scale
        spatial = (spatial - self.center) / self.spatial_scale
        return base, bins, periodic, spatial

    @staticmethod
    def geometry(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.)
        slope = s * (math.pi / 180.)
        return torch.stack([
            e / 52., r / 150., f / 150., h / 95., v / 38.,
            (e - v) / 62., s / 13., m / 42., n / 42., p / 52.,
            angle.sin(), angle.cos(),
            slope.sin() * angle.sin() * 3.,
            slope.sin() * angle.cos() * 3.,
            torch.atan2(v, h + 1.) * 3.,
            (e - 0.5 * v) / 55.
        ], 1)


class _Lattice:
    def __init__(self, x):
        device = x.device
        self.limit = 15
        self.radius = self.limit * 30 + 2
        self.max_distance = max(8000, int(x[:, [3, 5, 9]].max()) + 60)
        limit = self.max_distance // 30 + 2

        ii, jj = torch.tril_indices(limit + 1, limit + 1, device=device)
        lengths = 30. * (ii.double().square() + jj.double().square()).sqrt()
        modes = [lengths.round(), lengths.floor(), lengths.ceil()]
        observed = x[:, 3].long().unique()
        scores = []
        for candidate in modes:
            valid = candidate[candidate <= self.max_distance].long()
            exist = torch.zeros(self.max_distance + 1, device=device,
                                dtype=torch.bool)
            exist[valid] = True
            scores.append(exist[observed].float().mean())
        self.mode = int(torch.stack(scores).argmax())

        distance = modes[self.mode].long()
        valid = distance <= self.max_distance
        distance = distance[valid]
        ii, jj = ii[valid], jj[valid]

        dx, dy = torch.tril_indices(self.limit + 1, self.limit + 1,
                                    device=device)
        keep = (dx.square() + dy.square() <= self.limit ** 2)
        dx, dy = dx[keep], dy[keep]
        self.length = (dx.float().square() + dy.float().square()).sqrt()
        self.nshifts = len(dx)
        self.width = 2 * self.radius + 1
        self.table = torch.zeros(
            (self.max_distance + 1, self.width, self.nshifts),
            dtype=torch.bool, device=device
        )

        shifts = torch.arange(self.nshifts, device=device)[None]
        for u, v in ((dx, dy), (dy, dx)):
            for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                for start in range(0, len(ii), 4096):
                    sl = slice(start, start + 4096)
                    xx = ii[sl, None] + sx * u[None]
                    yy = jj[sl, None] + sy * v[None]
                    d = 30. * (xx.double().square() +
                               yy.double().square()).sqrt()
                    if self.mode == 0:
                        d = d.round()
                    elif self.mode == 1:
                        d = d.floor()
                    else:
                        d = d.ceil()
                    delta = d.long() - distance[sl, None]
                    self.table[distance[sl, None],
                               delta + self.radius, shifts] = True

        self.penalty = torch.where(
            self.length > 0, self.length, self.length.new_full((), 18.)
        )
        self.kernel = torch.exp(-self.length / 3.5)
        self.kernel[0] = 0.

    def _matches(self, a, b):
        delta = b - a
        valid = ((delta.abs() <= self.radius) &
                 (a >= 0) & (a <= self.max_distance))
        result = self.table[
            a.clamp(0, self.max_distance),
            (delta + self.radius).clamp(0, self.width - 1)
        ]
        return result & valid[..., None]

    def features(self, query, neighbor):
        h, r, f = query[:, [3, 5, 9]].long().unbind(1)
        hh, rr, ff = neighbor[:, :, [3, 5, 9]].long().unbind(2)

        fire = self._matches(f[:, None], ff)
        road = self._matches(r[:, None], rr)
        hydro = self._matches(h[:, None], hh)
        rf = road & fire
        rh = road & hydro
        fh = fire & hydro
        all_three = rf & hydro

        parts = []
        for match in (fire, road, hydro, rf, fh, rh, all_three):
            nearest = torch.where(match, self.penalty, 18.).amin(-1)
            density = (match.float() * self.kernel).sum(-1)
            parts.extend([
                nearest / 12.,
                1. / (nearest + 0.5),
                torch.log1p(density)
            ])

        de = (query[:, 0, None] - neighbor[:, :, 0]).abs()
        dw = ((query[:, 0] - query[:, 4])[:, None] -
              (neighbor[:, :, 0] - neighbor[:, :, 4])).abs()
        dr = (r[:, None] - rr).abs().float()
        df = (f[:, None] - ff).abs().float()
        dh = (h[:, None] - hh).abs().float()
        lower = torch.maximum(torch.maximum(dr, df), dh) / 30.
        slope = (query[:, 2, None] + neighbor[:, :, 2]) * (math.pi / 360.)
        steep = slope.tan().clamp(0., 2.)
        nearest = torch.where(all_three, self.penalty, 18.).amin(-1)
        estimated = 30. * nearest * steep

        parts.extend([
            torch.log1p(lower) / 2.,
            torch.log1p((nearest - lower).clamp_min(0.)),
            torch.log1p(de / (estimated + 5.)),
            torch.log1p((de - estimated).clamp_min(0.) / 10.),
            (dw == 0).float(),
            torch.exp(-dw / 5.),
            torch.exp(-dw / 20.),
            (dr == 0).float(),
            (df == 0).float(),
            (dh == 0).float(),
            (de == 0).float(),
            torch.exp(-de / 10.),
            torch.exp(-de / 30.),
            (nearest <= 2.).float(),
            (nearest <= 4.).float(),
            (nearest <= 8.).float()
        ])
        return torch.stack(parts, -1)


class _Neighborhood:
    def __init__(self, x, y, lattice, k=72):
        self.x = x
        self.g = _Features.geometry(x)
        self.wilderness = x[:, 10:14].argmax(1)
        self.soil = x[:, 14:].argmax(1)
        self.labels = F.one_hot(y, 7).float()
        self.lattice = lattice
        self.k = min(k, len(x) - 1)

    def indices(self, x, g, self_ids):
        wilderness = x[:, 10:14].argmax(1)
        soil = x[:, 14:].argmax(1)
        distance = (g[:, :1] - self.g[:, 0][None]).square()

        for j in (1, 2):
            delta = g[:, j:j + 1] - self.g[:, j][None]
            distance.add_(delta.square())

        for j, weight, top in ((3, 0.43, 16.), (4, 0.28, 16.),
                               (5, 0.20, 16.), (12, 0.08, 4.),
                               (13, 0.08, 4.)):
            delta = g[:, j:j + 1] - self.g[:, j][None]
            distance.add_(delta.square().clamp_max_(top), alpha=weight)

        distance.add_((soil[:, None] != self.soil[None]).float(),
                      alpha=0.92)
        distance.add_((wilderness[:, None] != self.wilderness[None]).float(),
                      alpha=10000.)

        if self_ids is not None:
            distance.scatter_(1, self_ids[:, None], float("inf"))

        return distance.topk(self.k, dim=1, largest=False, sorted=True).indices

    def make(self, x, self_ids=None):
        g = _Features.geometry(x)
        indices = self.indices(x, g, self_ids)
        delta = g[:, None] - self.g[indices]
        signed = torch.asinh(delta)
        absolute = signed.abs()
        soil = x[:, 14:].argmax(1)
        wilderness = x[:, 10:14].argmax(1)
        same_soil = (soil[:, None] == self.soil[indices]).float()
        same_area = (wilderness[:, None] == self.wilderness[indices]).float()

        e, r, f, h, v, w = delta[:, :, :6].unbind(-1)
        geo = (e.square() + r.square() + f.square() + 1e-6).sqrt()
        road_fire = (r.square() + f.square() + 1e-6).sqrt()
        terrain = (geo.square() + 0.5 * h.square() +
                   0.35 * v.square() + 1e-6).sqrt()
        aspect = (delta[:, :, 10].square() +
                  delta[:, :, 11].square() + 1e-6).sqrt()
        gradient = (delta[:, :, 12].square() +
                    delta[:, :, 13].square() + 1e-6).sqrt()
        maximum = torch.maximum(r.abs(), f.abs())
        minimum = torch.minimum(r.abs(), f.abs())

        extra = torch.stack([
            same_soil, same_area,
            torch.log1p(geo), torch.log1p(terrain),
            torch.log1p(road_fire),
            1. / (0.5 + geo), 1. / (0.5 + terrain),
            torch.asinh(r - f), torch.asinh(r + f),
            torch.log1p(maximum), torch.log1p(minimum),
            e / (0.5 + geo), h / (0.5 + terrain),
            v / (0.5 + terrain),
            torch.log1p(aspect), torch.log1p(gradient),
            torch.log1p((maximum + h.abs()) * 0.5),
            torch.log1p((maximum - h.abs()).abs()),
            torch.exp(-geo), torch.exp(-terrain),
            torch.exp(-road_fire), torch.exp(-w.abs()),
            r / (road_fire + 0.25), f / (road_fire + 0.25),
            (e * v) / (1. + e.abs() * v.abs()),
            (e * h) / (1. + e.abs() * h.abs())
        ], -1)

        pair = torch.cat([signed, absolute, extra], -1)
        if self.lattice is not None:
            lattice = self.lattice.features(x, self.x[indices])
            pair = torch.cat([pair, lattice], -1)
        return pair, self.labels[indices]

    def collect(self, x, training):
        pairs, labels = [], []
        for start in range(0, len(x), 128):
            end = min(start + 128, len(x))
            ids = torch.arange(start, end, device=x.device) if training else None
            pair, label = self.make(x[start:end], ids)
            pairs.append(pair)
            labels.append(label)
        return torch.cat(pairs), torch.cat(labels)


class _TabNet(nn.Module):
    def __init__(self, members, base_dim, bin_dim, device):
        super().__init__()
        self.members = members
        group = torch.arange(members, device=device) % 4
        frequencies = torch.linspace(-1.8, 2.0, 8, device=device)
        frequencies = frequencies[None, None].expand(members, 16, 8)
        frequencies = frequencies + 0.23 * torch.randn_like(frequencies)
        importance = torch.tensor([
            1., 0.35, 0.65, 0.55, 1., 0.32, 0.32, 0.32,
            1., 0.85, 0.48, 0.75, 0.75, 0.75, 0.65, 0.55
        ], device=device)
        self.register_buffer("freq", frequencies.exp())
        self.register_buffer("importance", importance[None, None, :, None])

        projection = torch.randn(members, 6, 96, device=device)
        projection[:, 3:5] *= 0.42
        projection[:, 5] *= 0.45
        radii = torch.empty(members, 1, 96, device=device).uniform_(-1.5, 1.55)
        projection = projection * radii.exp()
        self.register_buffer("projection", projection)

        for name, values in (
            ("bin_weight", [0.72, 0.42, 0.36, 0.48]),
            ("period_weight", [0., 0.56, 0.28, 0.30]),
            ("spatial_weight", [0., 0.12, 0.53, 0.33]),
            ("base_weight", [1., 1., 1., 1.25])
        ):
            val = torch.tensor(values, device=device)[group, None, None]
            self.register_buffer(name, val)

        dim = base_dim + bin_dim + 256 + 192
        self.first = _Block(members, dim, 256, 0.17)
        self.second = _Block(members, 256, 256, 0.23)
        self.third = _Block(members, 256, 192, 0.18)
        self.fourth = _Block(members, 192, 128, 0.10)
        self.output = _Linear(members, 128, 7)

    def encode(self, features):
        base, bins, periodic, spatial = features
        if base.ndim == 2:
            base, bins, periodic, spatial = [
                a.unsqueeze(0).expand(self.members, -1, -1)
                for a in features
            ]
        phase = periodic.unsqueeze(-1) * self.freq[:, None]
        waves = torch.cat([phase.sin(), phase.cos()], -1)
        waves = (waves * self.importance).flatten(2)
        spatial_phase = torch.bmm(spatial, self.projection)
        spatial_waves = torch.cat([spatial_phase.sin(),
                                   spatial_phase.cos()], -1)
        return torch.cat([
            base * self.base_weight,
            bins * self.bin_weight,
            waves * self.period_weight,
            spatial_waves * self.spatial_weight
        ], -1)

    def forward(self, features):
        z = self.first(self.encode(features))
        z = self.second(z)
        z = self.third(z)
        z = self.fourth(z)
        return self.output(z)


class _GraphNet(nn.Module):
    def __init__(self, members, base_dim, bin_dim, pair_dim, device, variant):
        super().__init__()
        self.members = members
        self.variant = variant
        self.heads = 12
        self.pair_dim = pair_dim
        self.pair1 = _Linear(members, pair_dim, 64)
        self.pair2 = _Linear(members, 64, 64)
        self.context = _Linear(members, base_dim, 64)
        self.attention = _Linear(members, 64, self.heads)
        self.value = _Linear(members, 64, 8)
        self.evidence = _Linear(members, 64, 6)

        if variant:
            self.label_context = _Linear(members, 7, 64)
            self.label_gate = _Linear(members, 64, 7)
            self.query = _Block(members, base_dim + bin_dim, 128, 0.24)
            query_dim = 128
        else:
            self.query = _Block(members, base_dim + bin_dim, 160, 0.18)
            query_dim = 160

        prior = torch.tensor([
            0., 0.5, 1., 1.5, 2., 2.5, 3., 3.5, 4., 5., 6., 8.
        ], device=device)
        self.register_buffer("prior", prior.view(1, 1, 1, -1))
        keep = torch.linspace(0.68 if variant else 0.73,
                              0.95, members, device=device)
        self.register_buffer("keep", keep.view(members, 1, 1, 1))

        pooled = self.heads * 15 + 7 * 6 + 7 * 5
        self.first = _Block(members, query_dim + pooled, 256, 0.23)
        self.second = _Block(members, 256, 192, 0.18)
        self.third = _Block(members, 192, 128, 0.10)
        self.output = _Linear(members, 128, 7)

    def forward(self, base, bins, pair, labels):
        m = self.members
        if base.ndim == 2:
            base = base[None].expand(m, -1, -1)
            bins = bins[None].expand(m, -1, -1)
            pair = pair[None].expand(m, -1, -1, -1)
            labels = labels[None].expand(m, -1, -1, -1)

        b, k = pair.shape[1:3]
        query = self.query(torch.cat([base, bins * 0.45], -1))
        ctx = self.context(base).unsqueeze(2)
        z = self.pair1(pair.reshape(m, b * k, -1)).reshape(m, b, k, 64)
        z = z + (0.22 if self.variant else 0.32) * ctx
        if self.variant:
            label_emb = self.label_context(labels.reshape(m, b * k, 7))
            z = z + 0.55 * label_emb.reshape(m, b, k, 64)

        z = F.silu(z).reshape(m, b * k, 64)
        z = F.silu(self.pair2(z))
        logits = self.attention(z).reshape(m, b, k, self.heads)
        values = self.value(z).tanh().reshape(m, b, k, 8)
        evidence = self.evidence(z).reshape(m, b, k, 6)

        same_soil = pair[..., 32:33]
        geo = pair[..., 34:35]
        terrain = pair[..., 35:36]
        road_fire = pair[..., 36:37]
        logits = logits - self.prior * (terrain if self.variant else geo)

        if self.variant:
            gate = self.label_gate(z).reshape(m, b, k, 7)
            logits = logits + 0.35 * (gate * labels).sum(-1, keepdim=True)

        if self.training:
            mask = torch.rand(m, b, k, 1, device=pair.device) > self.keep
            mask[:, :, -1] = False
            logits = logits.masked_fill(mask, -1e4)
            valid = (~mask).float()
        else:
            valid = 1.

        attention = logits.softmax(2)
        joined = torch.cat([labels, values], -1)
        pooled = torch.matmul(attention.transpose(-1, -2), joined)
        pooled = pooled.reshape(m, b, -1)

        score = torch.cat([
            -3. * geo + 0.9 * same_soil,
            -7. * geo,
            -4.5 * terrain + 1.5 * same_soil,
            -4. * road_fire + 0.45 * same_soil,
            -1.5 * terrain
        ], -1)
        if self.training:
            score = score.masked_fill(mask, -1e4)
        votes = torch.matmul(score.softmax(2).transpose(-1, -2), labels)
        votes = votes.reshape(m, b, -1)

        strength = torch.exp(
            (evidence - 2.5 * terrain + 0.4 * same_soil).clamp(-12., 5.)
        ) * valid
        masses = torch.matmul(strength.transpose(-1, -2), labels)
        masses = torch.log1p(masses).reshape(m, b, -1)

        x = torch.cat([query, pooled * 2.5, masses * 1.35,
                       votes * 2.7], -1)
        x = self.first(x)
        x = self.second(x)
        x = self.third(x)
        return self.output(x)


class _SpatialNet(nn.Module):
    def __init__(self, members, base_dim, bin_dim, pair_dim, device):
        super().__init__()
        self.members = members
        self.pair_dim = pair_dim
        self.pair1 = _Linear(members, pair_dim, 64)
        self.pair2 = _Linear(members, 64, 48)
        self.similarity = _Linear(members, 48, 12)
        self.context = _Linear(members, base_dim, 64)
        self.query = _Block(members, base_dim + bin_dim, 128, 0.22)
        self.classifier1 = _Block(members, 128 + 7 * 12 * 3 + 12, 256, 0.24)
        self.classifier2 = _Block(members, 256, 160, 0.18)
        self.classifier3 = _Block(members, 160, 96, 0.10)
        self.output = _Linear(members, 96, 7)
        keep = torch.linspace(0.70, 0.96, members, device=device)
        self.register_buffer("keep", keep.view(members, 1, 1, 1))
        radial = torch.tensor([
            0.5, 1., 1.5, 2., 2.5, 3., 3.5, 4., 5., 6., 7., 9.
        ], device=device)
        self.register_buffer("radial", radial.view(1, 1, 1, -1))

    def forward(self, base, bins, pair, labels):
        m = self.members
        if base.ndim == 2:
            base = base[None].expand(m, -1, -1)
            bins = bins[None].expand(m, -1, -1)
            pair = pair[None].expand(m, -1, -1, -1)
            labels = labels[None].expand(m, -1, -1, -1)
        b, k = pair.shape[1:3]
        query = self.query(torch.cat([base, bins * 0.42], -1))
        z = self.pair1(pair.reshape(m, b * k, -1)).reshape(m, b, k, 64)
        z = F.silu(z + 0.20 * self.context(base).unsqueeze(2))
        z = F.silu(self.pair2(z.reshape(m, b * k, 64)))
        score = self.similarity(z).reshape(m, b, k, 12)

        geo = pair[..., 34:35]
        terrain = pair[..., 35:36]
        same_soil = pair[..., 32:33]
        score = score - self.radial * (0.45 * geo + 0.55 * terrain)
        score = score + 0.55 * same_soil

        if self.training:
            mask = torch.rand(m, b, k, 1, device=pair.device) > self.keep
            mask[:, :, -1] = False
            score = score.masked_fill(mask, -1e4)

        strength = score.clamp(max=6.).exp()
        mass = torch.matmul(strength.transpose(-1, -2), labels)
        total = mass.sum(-1, keepdim=True)
        share = mass / total.clamp_min(1e-8)
        concentration = torch.matmul(
            strength.square().transpose(-1, -2), labels
        )
        nearest = concentration.sqrt() / (0.25 + mass)
        density = torch.log1p(total.squeeze(-1))
        features = torch.cat([
            query, share.flatten(2) * 2.7,
            torch.log1p(mass).flatten(2),
            nearest.flatten(2) * 1.5,
            density
        ], -1)
        z = self.classifier1(features)
        z = self.classifier2(z)
        z = self.classifier3(z)
        return self.output(z)


class Classifier:
    def __init__(self):
        self.device = None
        self.models = []
        self.batch_size = 32
        self.transform = None
        self.neighborhood = None
        self.weights = None
        self.bias = None

    @staticmethod
    def _schedule(epoch, epochs, peak):
        if epoch < 4:
            return peak * (0.25 + 0.75 * (epoch + 1) / 4.)
        t = (epoch - 4.) / max(1., epochs - 5.)
        return peak * (0.035 + 0.965 * 0.5 * (1. + math.cos(math.pi * t)))

    @staticmethod
    def _splits(y, seed, folds):
        rng = np.random.RandomState(seed)
        partitions = [[] for _ in range(folds)]
        for c in range(7):
            ids = np.flatnonzero(y == c)
            rng.shuffle(ids)
            for i, part in enumerate(np.array_split(ids, folds)):
                partitions[i].append(part)
        result = []
        for i in range(folds):
            valid = np.concatenate(partitions[i])
            train = np.concatenate([
                np.concatenate(partitions[j])
                for j in range(folds) if j != i
            ])
            rng.shuffle(train)
            rng.shuffle(valid)
            result.append((train, valid))
        return result

    def _build(self, kind, members, base_dim, bin_dim, pair_dim):
        if kind == 0:
            model = _TabNet(members, base_dim, bin_dim, self.device)
        elif kind == 3:
            model = _SpatialNet(members, base_dim, bin_dim,
                                pair_dim, self.device)
        else:
            model = _GraphNet(members, base_dim, bin_dim, pair_dim,
                              self.device, kind == 2)
        return model.to(self.device)

    @staticmethod
    def _probabilities(logits, kind):
        result = []
        groups = 4 if kind == 0 else 1
        for j in range(groups):
            z = logits[j::groups]
            for temperature in (0.82, 1.13):
                result.append((z / temperature).softmax(-1).mean(0))
        return torch.stack(result)

    @torch.no_grad()
    def _evaluate(self, model, kind, features, graph):
        model.eval()
        outputs = []
        for start in range(0, len(features[0]), 128):
            sl = slice(start, start + 128)
            if kind == 0:
                logits = model(tuple(z[sl] for z in features))
            else:
                logits = model(features[0][sl], features[1][sl],
                               graph[0][sl], graph[1][sl])
            outputs.append(self._probabilities(logits, kind))
        return torch.cat(outputs, dim=1)

    def _train(self, kind, members, features, graph, y,
               valid_features, valid_graph, deadline):
        device = self.device
        base_dim = features[0].shape[-1]
        bin_dim = features[1].shape[-1]
        pair_dim = graph[0].shape[-1] if graph is not None else 0
        model = self._build(kind, members, base_dim, bin_dim, pair_dim)

        if kind == 0:
            epochs, batch, peak = 112, 256, 0.0035
            checkpoints = (42, 76, 112)
        elif kind == 1:
            epochs, batch, peak = 92, 192, 0.0030
            checkpoints = (34, 62, 92)
        elif kind == 2:
            epochs, batch, peak = 84, 192, 0.0028
            checkpoints = (30, 56, 84)
        else:
            epochs, batch, peak = 88, 192, 0.0030
            checkpoints = (32, 60, 88)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=peak, betas=(0.9, 0.975),
            weight_decay=0.012, fused=device.type == "cuda"
        )
        outputs = []
        n = len(y)
        for epoch in range(epochs):
            model.train()
            lr = self._schedule(epoch, epochs, peak)
            for group in optimizer.param_groups:
                group["lr"] = lr

            order = torch.stack([
                torch.randperm(n, device=device) for _ in range(members)
            ])
            for start in range(0, n, batch):
                ids = order[:, start:start + batch]
                if ids.shape[1] < 16:
                    continue
                optimizer.zero_grad(set_to_none=True)
                if kind == 0:
                    logits = model(tuple(z[ids] for z in features))
                else:
                    logits = model(features[0][ids], features[1][ids],
                                   graph[0][ids], graph[1][ids])
                target = y[ids]
                loss = F.cross_entropy(
                    logits.flatten(0, 1), target.flatten(),
                    label_smoothing=0.010 if kind == 0 else 0.006
                )
                loss.backward()
                optimizer.step()

            stop = False
            if (epoch + 1) % 4 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                stop = time.monotonic() >= deadline

            if epoch + 1 in checkpoints or stop:
                model.eval()
                if valid_features is not None:
                    outputs.append(self._evaluate(
                        model, kind, valid_features, valid_graph
                    ))
                else:
                    snapshot = self._build(
                        kind, members, base_dim, bin_dim, pair_dim
                    )
                    snapshot.load_state_dict(model.state_dict())
                    snapshot.eval().requires_grad_(False)
                    outputs.append(snapshot)
            if stop:
                break

        while len(outputs) < 3:
            outputs.append(outputs[-1])

        if valid_features is not None:
            return torch.cat(outputs, 0)
        return outputs

    @staticmethod
    def _blend(oof, labels):
        device = oof.device
        probs = oof.double().clamp_min(1e-9)
        count = len(probs)
        prior = torch.empty(count, device=device, dtype=torch.float64)
        prior[:24] = 0.30 / 24
        prior[24:30] = 0.30 / 6
        prior[30:36] = 0.21 / 6
        prior[36:42] = 0.19 / 6
        prior /= prior.sum()

        idx = torch.arange(len(labels), device=device)
        likelihood = probs[:, idx, labels]
        weights = prior.clone()
        for _ in range(240):
            mix = (weights[:, None] * likelihood).sum(0).clamp_min(1e-12)
            gradient = (likelihood / mix[None]).mean(1)
            gradient -= 0.0035 * (weights / prior).clamp_min(1e-12).log()
            weights *= torch.exp(1.8 * (gradient - gradient.mean()))
            weights /= weights.sum()

        weights = 0.94 * weights + 0.06 * prior
        family = torch.cat([
            torch.full((24,), 0, device=device, dtype=torch.long),
            torch.full((6,), 1, device=device, dtype=torch.long),
            torch.full((6,), 2, device=device, dtype=torch.long),
            torch.full((6,), 3, device=device, dtype=torch.long)
        ])

        family_probs = []
        family_weights = []
        for i in range(4):
            mask = family == i
            w = weights[mask]
            family_weights.append(w.sum())
            family_probs.append(
                (probs[mask] * w[:, None, None]).sum(0) / w.sum()
            )
        family_probs = torch.stack(family_probs)
        family_weights = torch.stack(family_weights)

        adjustments = torch.zeros(4, 7, dtype=torch.float64,
                                  device=device, requires_grad=True)
        bias = torch.zeros(7, dtype=torch.float64, device=device,
                           requires_grad=True)
        scale = torch.zeros((), dtype=torch.float64, device=device,
                            requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [adjustments, bias, scale],
            lr=0.7, max_iter=65, line_search_fn="strong_wolfe"
        )

        def closure():
            optimizer.zero_grad()
            a = family_weights.log()[:, None] + adjustments
            class_weights = a.softmax(0)
            mixed = (family_probs * class_weights[:, None]).sum(0)
            scores = mixed.clamp_min(1e-10).log() * scale.exp() + bias
            loss = F.cross_entropy(scores, labels)
            loss = loss + 0.004 * adjustments.square().mean()
            loss = loss + 0.012 * bias.square().mean()
            loss = loss + 0.004 * scale.square()
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            adjusted = (family_weights.log()[:, None] +
                        0.78 * adjustments).softmax(0)
            final = weights[:, None] * adjusted[family] / family_weights[family, None]
            correction = 0.78 * bias / scale.exp()
        return final.float(), correction.float()

    def _run_split(self, x, y, valid, lattice, members, deadline, final):
        transform = _Features(x)
        features = transform.transform(x)
        valid_features = transform.transform(valid) if valid is not None else None
        neighborhood = _Neighborhood(x, y, lattice)
        graph = None
        valid_graph = None
        outputs = []

        if final:
            self.transform = transform
            self.neighborhood = neighborhood

        budgets = [0.18, 0.30, 0.28, 0.24]
        for kind in range(4):
            if kind == 1:
                graph = neighborhood.collect(x, True)
                if valid is not None:
                    valid_graph = neighborhood.collect(valid, False)

            now = time.monotonic()
            fraction = budgets[kind] / sum(budgets[kind:])
            end = now + max(0., deadline - now) * fraction

            result = self._train(
                kind, members[kind], features, graph, y,
                valid_features, valid_graph, end
            )
            if final:
                self.models.append((kind, result))
            else:
                outputs.append(result)

        if not final:
            return torch.cat(outputs, 0)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        gpu = self.device.type == "cuda"
        if gpu:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = False

        self.models = []
        self.transform = None
        self.neighborhood = None

        x_np = np.ascontiguousarray(X_train, dtype=np.float32)
        y_np = np.ascontiguousarray(y_train, dtype=np.int64)
        x = torch.as_tensor(x_np, device=self.device)
        y = torch.as_tensor(y_np, device=self.device)

        lattice = _Lattice(x) if gpu else None
        folds = 4 if gpu else 2
        val_members = (12, 6, 5, 5) if gpu else (4, 2, 2, 2)
        full_members = (32, 16, 12, 12) if gpu else (8, 3, 3, 3)
        splits = self._splits(y_np, int(seed), folds)
        oof = torch.empty(42, len(y), 7, device=self.device)

        for fold, (training, validation) in enumerate(splits):
            train_ids = torch.as_tensor(training, device=self.device,
                                        dtype=torch.long)
            valid_ids = torch.as_tensor(validation, device=self.device,
                                        dtype=torch.long)
            now = time.monotonic()
            deadline = now + max(0., start + 2540. - now) / (folds - fold)
            prediction = self._run_split(
                x[train_ids], y[train_ids], x[valid_ids],
                lattice, val_members, deadline, False
            )
            oof[:, valid_ids] = prediction
            del prediction

        self.weights, self.bias = self._blend(oof, y)
        del oof

        self._run_split(
            x, y, None, lattice, full_members, start + 4070., True
        )
        if gpu:
            torch.cuda.synchronize(self.device)
        return self

    @torch.inference_mode()
    def _predict_block(self, x):
        features = self.transform.transform(x)
        pair, labels = self.neighborhood.make(x)
        total = torch.zeros(len(x), 7, dtype=torch.float32,
                            device=self.device)
        offset = 0
        for kind, snapshots in self.models:
            width = 8 if kind == 0 else 2
            for model in snapshots:
                if kind == 0:
                    logits = model(features)
                else:
                    logits = model(features[0], features[1], pair, labels)
                probabilities = self._probabilities(logits, kind)
                w = self.weights[offset:offset + width]
                total.add_((probabilities * w[:, None, :]).sum(0))
                offset += width

        return (total.clamp_min(1e-10).log() + self.bias).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        array = np.ascontiguousarray(X, dtype=np.float32)
        n = len(array)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        outputs = []
        for start in range(0, n, self.batch_size):
            part = array[start:start + self.batch_size]
            size = len(part)
            if size < self.batch_size:
                padded = np.empty((self.batch_size, 54), dtype=np.float32)
                padded[:size] = part
                padded[size:] = part[-1]
                part = padded
            x = torch.as_tensor(part, device=self.device)
            outputs.append(self._predict_block(x)[:size])
        return torch.cat(outputs).cpu().numpy().astype(np.int64, copy=False)
