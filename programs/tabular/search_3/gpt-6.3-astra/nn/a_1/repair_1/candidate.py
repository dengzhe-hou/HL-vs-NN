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
        self.scale = (self.freq * (1.0 - self.freq)).sqrt().clamp_min(0.205)
        self.selected_indices = torch.tensor(
            [0, 2, 3, 4, 8, 14], dtype=torch.long, device=x.device
        )

        codes = [
            2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502,
            4201, 4703, 4704, 4744, 4758, 5101, 5151, 6101,
            6102, 6731, 7101, 7102, 7103, 7201, 7202, 7700,
            7701, 7702, 7709, 7710, 7745, 7746, 7755, 7756,
            7757, 7790, 8703, 8707, 8708, 8771, 8772, 8776,
        ]
        groups = []
        for divisor, modulus in ((1000, 10), (100, 10), (100, 100)):
            ids = [(c // divisor) % modulus for c in codes]
            unique = sorted(set(ids))
            groups.extend([[float(i == k) for i in ids] for k in unique])
        self.groups = x.new_tensor(groups).T.contiguous()

        self.wild_mean = []
        self.wild_std = []
        selected = z.index_select(1, self.selected_indices)
        for j in range(4):
            w = x[:, 10 + j:11 + j]
            count = w.sum().clamp_min(1.0)
            mean = (selected * w).sum(0) / count
            std = (((selected - mean).square() * w).sum(0) / count).sqrt()
            self.wild_mean.append(mean)
            self.wild_std.append(std.clamp_min(10.0))
        self.wild_mean = torch.stack(self.wild_mean)
        self.wild_std = torch.stack(self.wild_std)

    def _continuous(self, x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.0)
        slope = s * (math.pi / 180.0)
        sa, ca = angle.sin(), angle.cos()
        ss = slope.sin()
        hydro = (h.square() + v.square() + 1.0).sqrt()
        return torch.stack((
            e, s, h, v, r, m, n, p, f,
            sa, ca, sa * ss, ca * ss,
            hydro, e - v,
            r - f, r + f, r - h, f - h,
            torch.log1p(h.clamp_min(0)),
            torch.log1p(r.clamp_min(0)),
            torch.log1p(f.clamp_min(0)),
            v.sign() * torch.log1p(v.abs()),
            torch.minimum(r, f),
            torch.maximum(r, f),
            m - p, m + p, m - n, n - p,
            v / hydro,
            torch.atan2(v, h + 1.0),
            torch.log((r + 50.0) / (f + 50.0)),
            (r.square() + f.square() + 1.0).sqrt(),
            e + v,
            e - 0.5 * v,
            h * ss,
            v - h * ss,
            v / (h + 30.0),
            slope.cos(),
            sa * s, ca * s,
            (2.0 * angle).sin() * ss,
            (2.0 * angle).cos() * ss,
            (r - f).abs(),
            (r - h).abs(),
            (f - h).abs(),
            torch.minimum(torch.minimum(r, f), h),
            torch.log1p((r - f).abs()),
            torch.log1p(hydro),
            torch.log((h + 30.0) / (r + 50.0)),
            torch.log((h + 30.0) / (f + 50.0)),
            (h == 0).float(),
            (v == 0).float(),
            (v < 0).float(),
            (s == 0).float(),
            (p == 0).float(),
        ), dim=1)

    def __call__(self, x):
        z = self._continuous(x)
        selected = z.index_select(1, self.selected_indices)
        wild = x[:, 10:14]
        local = (
            (selected - wild @ self.wild_mean)
            / (wild @ self.wild_std).clamp_min(10.0)
        ).clamp(-5.0, 5.0)
        z = ((z - self.mean) / self.std).clamp(-6.0, 6.0)
        raw = x[:, 10:]
        cat = (raw - self.freq) / self.scale
        grouped = x[:, 14:] @ self.groups
        return torch.cat((z, cat, grouped, local), dim=1)


class _Lattice:
    def __init__(self, raw):
        device = raw.device
        self.radius = 450
        self.span = 2 * self.radius + 1
        self.maximum = int(raw[:, [3, 5, 9]].max().item()) + 600

        offsets = [
            (i, j)
            for i in range(1, 16)
            for j in range(i + 1)
            if i * i + j * j <= 225
        ]
        offsets.sort(key=lambda t: t[0] ** 2 + t[1] ** 2)
        off = raw.new_tensor(offsets)
        self.dx = off[:, 0] * 30.0
        self.dy = off[:, 1] * 30.0
        self.length = (self.dx.square() + self.dy.square()).sqrt()
        self.count = len(offsets)

        limit = int(math.ceil(self.maximum / 30.0)) + 1
        axis = torch.arange(-limit, limit + 1, device=device, dtype=torch.float32)
        u, v = torch.meshgrid(axis, axis, indexing="ij")
        u, v = u.flatten(), v.flatten()
        length = (u.square() + v.square()).sqrt() * 30.0
        valid = length <= self.maximum
        u, v, length = u[valid], v[valid], length[valid]

        candidates = (
            length.round().long(),
            length.floor().long(),
            length.ceil().long(),
        )
        observed = raw[:, [3, 5, 9]].long().flatten().clamp(0, self.maximum)
        coverage = []
        for candidate in candidates:
            present = torch.zeros(self.maximum + 1, device=device)
            present.index_fill_(0, candidate.clamp_max(self.maximum), 1.0)
            coverage.append(float(present[observed].mean().item()))
        self.rounding = int(np.argmax(coverage))
        first = candidates[self.rounding]
        del candidates, observed, length

        size = (self.maximum + 1) * self.span * self.count
        table = torch.zeros(size, dtype=torch.uint8, device=device)

        for start in range(0, self.count, 8):
            end = min(start + 8, self.count)
            ox = off[start:end, 0]
            oy = off[start:end, 1]
            d = (
                (u[:, None] + ox).square()
                + (v[:, None] + oy).square()
            ).sqrt() * 30.0
            if self.rounding == 0:
                second = d.round().long()
            elif self.rounding == 1:
                second = d.floor().long()
            else:
                second = d.ceil().long()
            difference = second - first[:, None]
            good = (
                (difference.abs() <= self.radius)
                & (first[:, None] <= self.maximum)
            )
            columns = torch.arange(start, end, device=device)
            address = (
                (first[:, None] * self.span + difference + self.radius)
                * self.count + columns
            )
            table.index_fill_(0, address[good], 1)
        self.table = table.view(-1, self.count)

    def _lookup(self, a, b):
        a = a.long()
        b = b.long()
        difference = b - a
        valid = (
            (a >= 0)
            & (a <= self.maximum)
            & (difference.abs() <= self.radius)
        )
        address = (
            a.clamp(0, self.maximum) * self.span
            + difference.clamp(-self.radius, self.radius)
            + self.radius
        )
        return self.table[address].bool() & valid.unsqueeze(-1)

    def features(self, q, neighbors, delta):
        road = self._lookup(q[:, None, 3], neighbors[:, :, 3])
        fire = self._lookup(q[:, None, 4], neighbors[:, :, 4])
        water = self._lookup(q[:, None, 1], neighbors[:, :, 1])
        lower = torch.maximum(
            torch.maximum(delta[:, :, 3].abs(), delta[:, :, 4].abs()),
            delta[:, :, 1].abs(),
        )
        feasible = self.length >= lower.unsqueeze(-1) - 1.1
        road = road & feasible
        fire = fire & feasible
        water = water & feasible
        rf = road & fire
        rh = road & water
        fh = fire & water
        all_three = rf & water

        gx = (q[:, None, 14] + neighbors[:, :, 14]) * 0.5
        gy = (q[:, None, 15] + neighbors[:, :, 15]) * 0.5
        big = torch.maximum(gx.abs(), gy.abs()).unsqueeze(-1)
        small = torch.minimum(gx.abs(), gy.abs()).unsqueeze(-1)
        de = delta[:, :, 0].abs().unsqueeze(-1)
        a = big * self.dx
        b = small * self.dy
        c = big * self.dy
        d = small * self.dx
        residual = torch.minimum(
            torch.minimum((de - a - b).abs(), (de - (a - b).abs()).abs()),
            torch.minimum((de - c - d).abs(), (de - (c - d).abs()).abs()),
        )
        residual = residual / (3.0 + self.length * 0.065)
        cost = self.length / 100.0 + residual.clamp_max(5.0) * 0.7

        out = []
        for match in (road, fire, water, rf, rh, fh, all_three):
            minimum = torch.where(match, self.length, 600.0).amin(-1)
            count = match.sum(-1).float()
            out.extend((
                torch.log1p(minimum / 30.0),
                torch.log1p(count),
            ))
        for match in (fire, road, rf, all_three):
            out.append(torch.where(match, cost, 10.0).amin(-1) * 0.25)
        return torch.stack(out, dim=-1)


class _Geometry:
    def __init__(self, raw, lattice):
        self.raw = raw
        self.lattice = lattice
        self.coordinates = self._coordinates(raw)
        self.soil = raw[:, 14:].argmax(1)
        self.wilderness = raw[:, 10:14].argmax(1)
        self.k = min(144, len(raw) - 1)
        self.scales = raw.new_tensor([
            60.0, 100.0, 40.0, 160.0, 160.0, 10.0, 30.0,
            25.0, 40.0, 12.0, 12.0, 70.0, 200.0, 200.0,
        ])

    def _coordinates(self, x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        a = a * (math.pi / 180.0)
        tangent = (s * (math.pi / 180.0)).tan().clamp_max(2.0)
        return torch.stack((
            e, h, v, r, f, s, m, n, p,
            s * a.sin(), s * a.cos(),
            e - v, r - f, r + f,
            tangent * a.sin(), tangent * a.cos(),
        ), dim=1)

    def make(self, x, exclude=None, detailed=True):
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
            + ((q[:, None, 9] - c[None, :, 9]) / 14.0).square()
            + ((q[:, None, 10] - c[None, :, 10]) / 14.0).square()
            + (~same_soil).float() * 3.5
            + (~same_wild).float() * 8.0
        )
        location = (
            (de / 58.0).square()
            + (dr / 165.0).square()
            + (df / 165.0).square()
            + (dh / 130.0).square()
            + ((q[:, None, 11] - c[None, :, 11]) / 60.0).square()
            + (~same_wild).float() * 30.0
            + (~same_soil).float() * 0.45
        )
        score = torch.minimum(
            torch.minimum(geo + (~same_soil).float(), terrain * 2.25),
            location * 0.95,
        )
        if exclude is not None:
            score.scatter_(1, exclude[:, None], float("inf"))
        idx = score.topk(self.k, dim=1, largest=False, sorted=True).indices

        neighbors = c[idx]
        delta = q[:, None, :14] - neighbors[:, :, :14]
        normalized = delta / self.scales
        absolute = torch.log1p(normalized.abs())
        signed = normalized.sign() * absolute
        extras = torch.stack((
            same_soil.gather(1, idx).float(),
            same_wild.gather(1, idx).float(),
            torch.log1p(geo.gather(1, idx)),
            torch.log1p(terrain.gather(1, idx)),
            torch.log1p(score.gather(1, idx)),
            torch.log1p(delta[:, :, 0].abs() / 10.0),
            torch.log1p(delta[:, :, 3].abs() / 30.0),
            torch.log1p(delta[:, :, 4].abs() / 30.0),
            torch.log1p(delta[:, :, 1].abs() / 30.0),
            torch.log1p(torch.maximum(
                delta[:, :, 3].abs(), delta[:, :, 4].abs()
            ) / 50.0),
            (delta[:, :, 0].abs() < 15.0).float(),
            (delta[:, :, 1].abs() < 15.0).float(),
        ), dim=-1)
        pair = torch.cat((signed, absolute, extras), dim=-1)
        if not detailed:
            return idx, pair

        de, dh, dv, dr, df = delta[:, :, :5].unbind(-1)
        lower = torch.maximum(torch.maximum(dr.abs(), df.abs()), dh.abs())
        slope_mean = (
            q[:, None, 5] + neighbors[:, :, 5]
        ) * (math.pi / 360.0)
        expected = lower * slope_mean.tan().clamp_max(2.0)
        gradient = (
            delta[:, :, 9].square() + delta[:, :, 10].square() + 0.01
        ).sqrt()
        water_elevation = delta[:, :, 11]
        extra = torch.stack((
            torch.log1p(lower / 30.0),
            torch.log1p(gradient / 5.0),
            torch.log1p(water_elevation.abs() / 5.0),
            torch.log1p((de.abs() - expected).abs() / 10.0),
            torch.log1p(de.abs() / (lower + 15.0) * 5.0),
            torch.log1p(dv.abs() / 10.0),
            torch.log1p((dr.abs() - df.abs()).abs() / 30.0),
            torch.log1p((dh.abs() - dr.abs()).abs() / 30.0),
            torch.log1p((dh.abs() - df.abs()).abs() / 30.0),
            (water_elevation == 0).float(),
            (water_elevation.abs() <= 3.0).float(),
            (dh == 0).float(),
            (dr == 0).float(),
            (df == 0).float(),
            (de == 0).float(),
            torch.log1p(location.gather(1, idx)),
            torch.log1p(neighbors[:, :, 1] / 100.0),
            torch.log1p(neighbors[:, :, 5] / 10.0),
            torch.log1p(neighbors[:, :, 3] / 500.0),
            torch.log1p(neighbors[:, :, 4] / 500.0),
            (neighbors[:, :, 0] - 2700.0) / 400.0,
            neighbors[:, :, 2] / 80.0,
        ), dim=-1)
        if self.lattice is not None:
            lattice = self.lattice.features(q, neighbors, delta)
            pair = torch.cat((pair, extra, lattice), dim=-1)
        else:
            pair = torch.cat((pair, extra), dim=-1)
        return idx, pair

    @torch.no_grad()
    def prepare(self, x, training=False):
        indices, features = [], []
        chunk = 96 if self.lattice is not None else 192
        for start in range(0, len(x), chunk):
            xb = x[start:start + chunk]
            exclude = None
            if training:
                exclude = torch.arange(start, start + len(xb), device=x.device)
            idx, pair = self.make(xb, exclude)
            indices.append(idx)
            features.append(pair)
        return torch.cat(indices), torch.cat(features)


class _Periodic(nn.Module):
    def __init__(self, dim, frequencies, sigma, out=4):
        super().__init__()
        self.dim = dim
        self.out = out
        freq = torch.randn(dim, frequencies) * sigma
        freq[:, :2] *= 0.3
        self.freq = nn.Parameter(freq)
        self.phase = nn.Parameter(torch.zeros(dim, frequencies))
        self.weight = nn.Parameter(
            torch.randn(dim, frequencies * 2, out) / math.sqrt(frequencies)
        )
        self.bias = nn.Parameter(torch.zeros(dim, out))

    def forward(self, x):
        t = x[:, :self.dim, None] * self.freq + self.phase
        t = torch.cat((t.sin(), t.cos()), dim=-1)
        z = torch.bmm(t.transpose(0, 1), self.weight).transpose(0, 1)
        return F.silu(z + self.bias).flatten(1)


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
        width = (192, 256, 224)[variant]
        self.periodic = _Periodic(19, 10, (3.0, 7.5, 15.0)[variant])
        self.input = nn.Linear(dim + 76, width)
        self.blocks = nn.Sequential(*[
            _Block(width, (0.17, 0.20, 0.16)[variant])
            for _ in range((3, 3, 4)[variant])
        ])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))

    def forward(self, x):
        h = self.input(torch.cat((x, self.periodic(x)), dim=1))
        return self.output(self.blocks(h))


class _Retrieval(nn.Module):
    def __init__(self, dim, variant):
        super().__init__()
        width = 160
        self.k = (48, 80, 112)[variant]
        self.periodic = _Periodic(19, 6, (1.5, 3.0, 5.0)[variant])
        self.input = nn.Linear(dim + 76, width)
        self.encoder = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.key = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64))
        self.delta = nn.Sequential(
            nn.Linear(64, 96), nn.SiLU(), nn.Linear(96, 64)
        )
        self.mix = nn.Linear(64 + 14 + 3, width)
        self.blocks = nn.Sequential(_Block(width, 0.16), _Block(width, 0.13))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))
        self.aux = nn.Linear(width, 7)
        self.log_scale = nn.Parameter(torch.tensor(-1.3))
        self.context_drop = (0.14, 0.23, 0.30)[variant]

    def encode(self, x):
        h = self.input(torch.cat((x, self.periodic(x)), dim=1))
        h = h + self.encoder(h)
        return h, self.key(h)

    def forward(self, x, ref_x, ref_y, exclude=None, reference=None):
        if exclude is not None:
            all_h, keys = self.encode(ref_x)
            h, q = all_h[exclude], keys[exclude]
            norm = keys.square().sum(1)
        else:
            h, q = self.encode(x)
            keys, norm = reference

        dist = (
            q.square().sum(1, keepdim=True) + norm.unsqueeze(0)
            - 2.0 * (q @ keys.T)
        ).clamp_min(0.0)
        if exclude is not None:
            dist.scatter_(1, exclude[:, None], float("inf"))
        k = min(self.k, len(keys) - int(exclude is not None))
        d, idx = dist.topk(k, dim=1, largest=False, sorted=True)
        logits = -d * self.log_scale.exp().clamp(0.03, 5.0)
        if self.training:
            mask = torch.rand_like(logits) < self.context_drop
            mask[:, -1] = False
            logits = logits.masked_fill(mask, -1.0e4)
        w = logits.softmax(1)
        votes = torch.bmm(w[:, None], ref_y[idx]).squeeze(1)
        delta = self.delta(q[:, None] - keys[idx])
        context = torch.bmm(w[:, None], delta).squeeze(1)
        stats = torch.stack((
            w.square().sum(1),
            torch.log1p(d[:, 0]),
            torch.log1p((w * d).sum(1)),
        ), dim=1)
        features = torch.cat((
            context, votes, torch.log(votes + 0.01), stats
        ), dim=1)
        out = self.head(self.blocks(h + self.mix(features)))
        if self.training:
            return out, self.aux(h)
        return out


class _PairNet(nn.Module):
    def __init__(self, dim, pair_dim, variant, rich):
        super().__init__()
        self.rich = rich
        self.k = (80, 128, 112)[variant] if not rich else (96, 144, 128)[variant]
        self.drop_rate = (
            (0.17, 0.28, 0.22)[variant]
            if not rich else (0.14, 0.24, 0.30)[variant]
        )
        self.pair_dim = pair_dim if rich else 40
        width = 192 if rich else 160
        hidden = 96 if rich else 64
        heads = 12 if rich else 8
        self.heads = heads

        self.periodic = _Periodic(
            19, 8 if rich else 6, (2.0, 4.5, 8.0)[variant]
        )
        self.input = nn.Linear(dim + 76, width)
        self.query = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 24), nn.SiLU()
        )
        self.pair_input = nn.Linear(self.pair_dim, hidden)
        self.query_input = nn.Linear(24, hidden, bias=False)
        self.pair_hidden = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU()
        )
        self.attention = nn.Linear(hidden, heads)
        self.value = nn.Linear(hidden, 16)
        self.prior = nn.Parameter(torch.tensor([
            1.6, 0.8, 0.3, 0.0, 1.0, 0.1, 0.5, 0.0,
            2.5, 0.15, 1.3, 0.6,
        ][:heads]))

        context_dim = heads * (14 + 16 + 2)
        if rich:
            self.edge_values = nn.Linear(hidden, 16)
            self.class_encoder = nn.Sequential(
                nn.Linear(heads * 2 + 16 + 3, 48),
                nn.SiLU(),
                nn.Linear(48, 24),
                nn.SiLU(),
            )
            self.class_score = nn.Linear(24, 1)
            context_dim += 7 * 24
            self.class_scale = nn.Parameter(torch.tensor(0.5))

        self.context = nn.Sequential(
            nn.Linear(context_dim, width),
            nn.SiLU(),
            nn.Dropout(0.13),
            nn.Linear(width, width),
        )
        self.blocks = nn.Sequential(
            _Block(width, 0.16), _Block(width, 0.13)
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))
        self.aux = nn.Linear(width, 7)

    def forward(self, x, idx, pair, labels):
        idx = idx[:, :self.k]
        pair = pair[:, :self.k, :self.pair_dim]
        h = self.input(torch.cat((x, self.periodic(x)), dim=1))
        q = self.query(h)
        z = self.pair_input(pair) + self.query_input(q)[:, None, :]
        z = self.pair_hidden(z)
        score = self.attention(z) - pair[:, :, 32:33] * self.prior
        if self.training:
            mask = torch.rand(
                score.size(0), score.size(1), 1, device=score.device
            ) < self.drop_rate
            mask[:, -1] = False
            score = score.masked_fill(mask, -1.0e4)
        else:
            mask = None

        weights = score.transpose(1, 2).softmax(-1)
        neighbor_y = labels[idx]
        votes = torch.bmm(weights, neighbor_y)
        summary = torch.bmm(weights, self.value(z))
        strength = weights.square().sum(-1)
        distance = torch.bmm(weights, pair[:, :, 32:33]).squeeze(-1)
        log_votes = torch.log(votes + 0.012)
        pieces = [
            votes.flatten(1), log_votes.flatten(1),
            summary.flatten(1), strength, distance,
        ]
        if self.rich:
            active = neighbor_y
            if mask is not None:
                active = active * (~mask).float()
            membership = active.transpose(1, 2)
            kernel = (
                self.edge_values(z) - pair[:, :, 32:33]
            ).sigmoid()
            evidence = torch.bmm(membership, kernel)
            count = membership.sum(-1, keepdim=True)
            local = torch.bmm(
                membership, (-pair[:, :, 32:33] * 2.0).exp()
            )
            nearest = torch.where(
                membership.bool(),
                pair[:, :, 32].unsqueeze(1),
                9.0,
            ).amin(2, keepdim=True)
            class_in = torch.cat((
                votes.transpose(1, 2),
                log_votes.transpose(1, 2),
                torch.log1p(evidence),
                torch.log1p(count),
                torch.log1p(local * 5.0),
                nearest,
            ), dim=-1)
            encoded = self.class_encoder(class_in)
            pieces.append(encoded.flatten(1))
            class_logits = self.class_score(encoded).squeeze(-1)

        context = self.context(torch.cat(pieces, dim=1))
        out = self.head(self.blocks(h + context))
        if self.rich:
            out = out + self.class_scale * class_logits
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

    def _build(self, family, variant, dim, pair_dim):
        if family == 0:
            model = _PairNet(dim, pair_dim, variant, True)
        elif family == 1:
            model = _PairNet(dim, pair_dim, variant, False)
        elif family == 2:
            model = _Retrieval(dim, variant)
        else:
            model = _MLP(dim, variant)
        return model.to(self.device)

    @torch.no_grad()
    def _reference(self, model, x):
        keys = model.encode(x)[1].contiguous()
        return keys, keys.square().sum(1)

    @torch.no_grad()
    def _evaluate(self, model, family, x, ref_x, ref_y, pairs):
        model.eval()
        reference = self._reference(model, ref_x) if family == 2 else None
        outputs = []
        for i in range(0, len(x), 256):
            xb = x[i:i + 256]
            if family < 2:
                out = model(
                    xb, pairs[0][i:i + 256], pairs[1][i:i + 256], ref_y
                )
            elif family == 2:
                out = model(xb, ref_x, ref_y, reference=reference)
            else:
                out = model(xb)
            outputs.append(out)
        return torch.cat(outputs)

    def _train(self, family, variant, seed, x, y, onehot, pairs,
               epochs, validation=None, deadline=None):
        self._seed(seed)
        model = self._build(family, variant, x.shape[1], pairs[1].shape[-1])
        lr = (0.00175, 0.0019, 0.0018, 0.0021)[family]
        batch_size = 256
        opt = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=0.012,
            fused=self.device.type == "cuda",
        )
        records = []
        n = len(y)
        for epoch in range(1, epochs + 1):
            model.train()
            progress = (epoch - 1) / max(1, self.schedule_epochs - 1)
            warmup = min(1.0, epoch / 4.0)
            factor = 0.075 + 0.925 * 0.5 * (1.0 + math.cos(math.pi * progress))
            opt.param_groups[0]["lr"] = lr * warmup * factor
            order = torch.randperm(n, device=self.device)
            for ix in order.split(batch_size):
                opt.zero_grad(set_to_none=True)
                if family < 2:
                    pred, aux = model(x[ix], pairs[0][ix], pairs[1][ix], onehot)
                    loss = F.cross_entropy(pred, y[ix], label_smoothing=0.010)
                    loss = loss + (0.14 if family == 0 else 0.18) * F.cross_entropy(
                        aux, y[ix]
                    )
                elif family == 2:
                    pred, aux = model(x[ix], x, onehot, exclude=ix)
                    loss = F.cross_entropy(pred, y[ix], label_smoothing=0.012)
                    loss = loss + 0.15 * F.cross_entropy(aux, y[ix])
                else:
                    pred = model(x[ix])
                    loss = F.cross_entropy(pred, y[ix], label_smoothing=0.018)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

            if validation is not None and epoch in self.checkpoints:
                vx, vpairs = validation
                records.append(self._evaluate(
                    model, family, vx, x, onehot, vpairs
                ).detach())

            if epoch % 4 == 0 and deadline is not None:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() >= deadline:
                    break
        model.eval()
        return model, records, epoch

    def _folds(self, y, seed, folds):
        rng = np.random.default_rng(seed + 817)
        parts = [[] for _ in range(folds)]
        for c in range(7):
            ids = np.flatnonzero(y == c)
            rng.shuffle(ids)
            for i, group in enumerate(np.array_split(ids, folds)):
                parts[i].extend(group.tolist())
        result = []
        for i in range(folds):
            val = np.asarray(parts[i], dtype=np.int64)
            train = np.asarray([
                idx for j, group in enumerate(parts) if i != j for idx in group
            ], dtype=np.int64)
            rng.shuffle(train)
            rng.shuffle(val)
            result.append((
                torch.as_tensor(train, device=self.device),
                torch.as_tensor(val, device=self.device),
            ))
        return result

    def _calibrate(self, predictions, targets):
        temperatures = (
            0.62, 0.70, 0.78, 0.86, 0.94, 1.0,
            1.08, 1.17, 1.28, 1.40, 1.55, 1.72,
        )
        best_epochs, best_temps, probabilities = [], [], []
        row = torch.arange(len(targets), device=self.device)

        for family in range(4):
            logs = predictions[family]
            scores = []
            candidates = []
            for j, ep in enumerate(self.checkpoints):
                for temp in temperatures:
                    p = (logs[:, j] / temp).softmax(-1).mean(0)
                    score = -p[row, targets].clamp_min(1.0e-8).log().mean()
                    scores.append(score)
                    candidates.append((ep, temp))
            chosen = int(torch.stack(scores).argmin().item())
            ep, temp = candidates[chosen]
            best_epochs.append(ep)
            best_temps.append(temp)
            j = self.checkpoints.index(ep)
            probabilities.append((logs[:, j] / temp).softmax(-1).mean(0))

        probabilities = torch.stack(probabilities).detach()
        prior = probabilities.new_tensor([0.40, 0.27, 0.23, 0.10])
        mixing = nn.Parameter(prior.log())
        adjustment = nn.Parameter(torch.zeros(4, 7, device=self.device))
        bias = nn.Parameter(torch.zeros(7, device=self.device))
        optimizer = torch.optim.Adam([mixing, adjustment, bias], lr=0.045)
        for _ in range(180):
            optimizer.zero_grad(set_to_none=True)
            w = (mixing[:, None] + adjustment).softmax(0)
            p = (probabilities * w[:, None, :]).sum(0)
            logits = p.clamp_min(1.0e-8).log() + bias
            loss = F.cross_entropy(logits, targets)
            loss = loss + 0.005 * (mixing.softmax(0) - prior).square().sum()
            loss = loss + 0.0025 * adjustment.square().sum()
            loss = loss + 0.008 * bias.square().sum()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            w = (mixing[:, None] + 0.75 * adjustment).softmax(0)
            w = 0.96 * w + 0.04 * prior[:, None]
            correction = 0.80 * (bias - bias.mean())
        return best_epochs, best_temps, w.detach(), correction.detach()

    def _validation(self, raw, y, labels_np, onehot, lattice, seed, deadline):
        folds = self._folds(labels_np, int(seed), 4)
        collected = []
        collected_y = []
        durations = [0.0] * 4

        for fold_id, (ti, vi) in enumerate(folds):
            if time.monotonic() >= deadline:
                break
            traw, vraw = raw[ti], raw[vi]
            prep = _Features(traw)
            tx, vx = prep(traw), prep(vraw)
            ty, vy = y[ti], y[vi]
            training_y = onehot[ti]
            geom = _Geometry(traw, lattice)
            tpairs = geom.prepare(traw, training=True)
            vpairs = geom.prepare(vraw)
            predictions = [[] for _ in range(4)]

            for repeat in range(3):
                expected = sum(durations)
                if expected > 0.0 and time.monotonic() + 1.08 * expected > deadline:
                    break
                completed_repeat = True
                for family in range(4):
                    if time.monotonic() >= deadline:
                        completed_repeat = False
                        break
                    t0 = time.monotonic()
                    model, rec, completed = self._train(
                        family, (repeat + fold_id) % 3,
                        int(seed) + 1031 + 1399 * fold_id + 97 * repeat + family,
                        tx, ty, training_y, tpairs,
                        self.schedule_epochs, validation=(vx, vpairs),
                        deadline=deadline,
                    )
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    durations[family] = max(
                        durations[family], time.monotonic() - t0
                    )
                    if completed != self.schedule_epochs:
                        completed_repeat = False
                        del model, rec
                        break
                    predictions[family].append(torch.stack(rec))
                    del model, rec
                if not completed_repeat:
                    break

            usable = min(len(p) for p in predictions)
            if usable:
                collected.append([
                    torch.stack(p[:usable]) for p in predictions
                ])
                collected_y.append(vy)

            del predictions, tpairs, vpairs, geom, prep, tx, vx
            del traw, vraw, ty, training_y

            if usable < 3 or time.monotonic() + sum(durations) > deadline:
                break

        if not collected:
            return None
        repeats = min(fold[0].shape[0] for fold in collected)
        combined = [
            torch.cat([fold[f][:repeats] for fold in collected], dim=2)
            for f in range(4)
        ]
        return self._calibrate(combined, torch.cat(collected_y))

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.deadline = start + 4040.0
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.graph = None
        self.models = []
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.88)
            torch.backends.cuda.matmul.allow_tf32 = True
        self._seed(seed)

        raw = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32), device=self.device
        )
        labels_np = np.ascontiguousarray(y_train, dtype=np.int64).reshape(-1)
        y = torch.as_tensor(labels_np, dtype=torch.long, device=self.device)
        onehot = F.one_hot(y, 7).float()

        self.schedule_epochs = 80
        self.checkpoints = (16, 26, 36, 46, 56, 66, 74, 80)
        best_epochs = [66, 66, 66, 56]
        best_temps = [1.0, 1.0, 1.0, 1.0]
        weights = raw.new_tensor([0.40, 0.28, 0.22, 0.10])[:, None].expand(4, 7)
        bias = raw.new_zeros(7)

        lattice = _Lattice(raw) if self.device.type == "cuda" else None
        if self.device.type == "cuda":
            calibration = self._validation(
                raw, y, labels_np, onehot, lattice, seed, start + 1550.0
            )
            if calibration is not None:
                best_epochs, best_temps, weights, bias = calibration
            torch.cuda.empty_cache()

        self.prep = _Features(raw)
        self.ref_x = self.prep(raw)
        self.ref_y = onehot
        self.geometry = _Geometry(raw, lattice)
        pairs = self.geometry.prepare(raw, training=True)
        self.temperatures = best_temps
        self.bias = bias
        self.weights = weights

        targets = (15, 12, 9, 6) if self.device.type == "cuda" else (2, 2, 1, 1)
        durations = [0.0] * 4
        counts = [0] * 4

        for repeat in range(max(targets)):
            for family in range(4):
                if repeat >= targets[family]:
                    continue
                remaining = self.deadline - time.monotonic()
                if self.models and remaining < max(15.0, 1.18 * durations[family]):
                    continue
                t0 = time.monotonic()
                epochs = best_epochs[family]
                variant = repeat % 3
                model, _, completed = self._train(
                    family, variant,
                    int(seed) + 12001 + 193 * repeat + 17 * family,
                    self.ref_x, y, self.ref_y, pairs, epochs,
                    deadline=self.deadline,
                )
                if completed >= min(epochs, 16) or not self.models:
                    model.requires_grad_(False)
                    reference = None
                    if family == 2:
                        reference = self._reference(model, self.ref_x)
                    self.models.append((family, model, reference))
                    counts[family] += 1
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
        available = raw.new_tensor([float(c > 0) for c in counts])
        total = (weights * available[:, None]).sum(0).clamp_min(1.0e-8)
        self.model_weights = [
            (weights[f] / (total * counts[f])).contiguous()
            for f, _, _ in self.models
        ]
        self.has_pairs = counts[0] + counts[1] > 0
        self.has_rich = counts[0] > 0
        self.inference_batch = 32

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            self._prepare_graph(raw)
        return self

    @torch.inference_mode()
    def _infer(self, raw):
        x = self.prep(raw)
        if self.has_pairs:
            idx, pair = self.geometry.make(raw, detailed=self.has_rich)
        result = raw.new_zeros((self.inference_batch, 7))
        for (family, model, reference), weight in zip(
            self.models, self.model_weights
        ):
            if family < 2:
                logits = model(x, idx, pair, self.ref_y)
            elif family == 2:
                logits = model(
                    x, self.ref_x, self.ref_y, reference=reference
                )
            else:
                logits = model(x)
            result.add_(
                (logits / self.temperatures[family]).softmax(1) * weight
            )
        return (result.clamp_min(1.0e-9).log() + self.bias).argmax(1)

    @torch.inference_mode()
    def _prepare_graph(self, raw):
        self.static_input = raw[:1].expand(self.inference_batch, -1).clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._infer(self.static_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.static_output = self._infer(self.static_input)
        self.graph = graph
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
            ), dim=0)
        return self._infer(raw)[:n]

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
