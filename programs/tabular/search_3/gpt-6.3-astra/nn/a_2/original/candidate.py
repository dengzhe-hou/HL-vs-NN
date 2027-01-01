import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Features:
    def __init__(self, raw):
        z = self.continuous(raw)
        self.mean = z.mean(0)
        self.std = z.std(0, unbiased=False).clamp_min(1.0e-4)
        self.freq = raw[:, 10:].mean(0)
        self.scale = (self.freq * (1.0 - self.freq)).sqrt().clamp_min(0.21)
        self.groups = raw.new_zeros((40, 16))
        climate = [
            0, 0, 0, 0, 0, 0, 1, 1, 2, 2,
            2, 2, 2, 3, 3, 3, 3, 4, 4, 4,
            4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
            4, 4, 4, 4, 5, 5, 5, 5, 5, 5,
        ]
        geology = [
            0, 0, 0, 0, 0, 0, 1, 1, 2, 2,
            2, 2, 2, 3, 3, 3, 3, 4, 4, 4,
            4, 4, 4, 5, 5, 5, 5, 5, 5, 5,
            5, 5, 5, 5, 6, 6, 6, 6, 6, 6,
        ]
        for i in range(40):
            self.groups[i, climate[i]] = 1.0
            self.groups[i, 6 + geology[i]] = 1.0
        self.groups[[0, 1, 2, 5, 13, 16, 18, 19, 20, 32, 33, 34, 35, 36], 13] = 1.0
        self.groups[[3, 4, 9, 10, 11, 12, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31], 14] = 1.0
        self.groups[[6, 7, 8, 14, 15, 17, 37, 38, 39], 15] = 1.0

    @staticmethod
    def continuous(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        a = a * (math.pi / 180.0)
        t = s * (math.pi / 180.0)
        sa, ca = a.sin(), a.cos()
        ss = t.sin()
        hydro = (h.square() + v.square() + 1.0).sqrt()
        return torch.stack((
            e, s, h, v, r, m, n, p, f,
            sa, ca, sa * ss, ca * ss,
            hydro, e - v,
            torch.log1p(h.clamp_min(0)),
            torch.log1p(r.clamp_min(0)),
            torch.log1p(f.clamp_min(0)),
            v.sign() * torch.log1p(v.abs()),
            r - f, r + f,
            torch.minimum(r, f), torch.maximum(r, f),
            r - h, f - h,
            m - p, m + p, m - n, n - p,
            v / hydro,
            torch.atan2(v, h + 1.0),
            torch.log((r + 50.0) / (f + 50.0)),
            (r.square() + f.square() + 1.0).sqrt(),
            e + v,
            v - h * t.tan(),
            h * t.tan(),
            (r - f).abs(),
            (r - h).abs(), (f - h).abs(),
            torch.minimum(h, torch.minimum(r, f)),
            torch.maximum(h, torch.maximum(r, f)),
            (r + f + h) / 3.0,
            sa * t.tan(), ca * t.tan(),
            (h == 0).float(), (v == 0).float(),
            (v < 0).float(),
            (m + 2.0 * n + p) / 4.0,
        ), dim=1)

    def __call__(self, x):
        z = ((self.continuous(x) - self.mean) / self.std).clamp(-6.0, 6.0)
        indicators = (x[:, 10:] - self.freq) / self.scale
        groups = x[:, 14:] @ self.groups
        return torch.cat((z, indicators, groups), dim=1)


class _Grid:
    def __init__(self, raw, radius=18):
        self.radius = radius
        self.device = raw.device
        self.bound = radius * 30 + 1
        self.span = 2 * self.bound + 1
        self.limit = int(raw[:, [3, 5, 9]].max().item()) + 1

        offsets = []
        for u in range(1, radius + 1):
            for v in range(u + 1):
                if u * u + v * v <= radius * radius:
                    offsets.append((u, v))
        offsets.sort(key=lambda z: z[0] * z[0] + z[1] * z[1])
        uv = torch.tensor(offsets, device=self.device, dtype=torch.float32)
        self.u = uv[:, 0] * 30.0
        self.v = uv[:, 1] * 30.0
        self.length = (self.u.square() + self.v.square()).sqrt()
        self.size = len(offsets)
        self.offset_ids = torch.arange(self.size, device=self.device)
        self.missing = float(self.bound + 150)

        maxcell = self.limit // 30 + 3
        a = torch.arange(maxcell + 1, device=self.device, dtype=torch.float32)
        xx, yy = torch.meshgrid(a, a, indexing="ij")
        good = yy <= xx
        xx = xx[good] * 30.0
        yy = yy[good] * 30.0
        rr = (xx.square() + yy.square()).sqrt()
        observed = raw[:, [3, 5, 9]].long().flatten()
        counts = torch.bincount(observed, minlength=self.limit + 2)
        rounded = rr.round().long()
        floored = rr.floor().long()
        valid_r = torch.zeros_like(counts, dtype=torch.bool)
        valid_f = torch.zeros_like(counts, dtype=torch.bool)
        valid_r[rounded[rounded < len(counts)]] = True
        valid_f[floored[floored < len(counts)]] = True
        self.use_floor = bool(
            (counts[valid_f].sum() > counts[valid_r].sum()).item()
        )
        base = floored if self.use_floor else rounded
        keep = base <= self.limit
        xx, yy, base = xx[keep], yy[keep], base[keep]

        self.table = torch.zeros(
            ((self.limit + 1) * self.span, self.size),
            dtype=torch.uint8, device=self.device
        )
        flat = self.table.view(-1)
        for start in range(0, len(base), 2048):
            x = xx[start:start + 2048, None]
            y = yy[start:start + 2048, None]
            b = base[start:start + 2048, None]
            for u, v in ((self.u, self.v), (self.v, self.u)):
                for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    d = ((x + sx * u).square() + (y + sy * v).square()).sqrt()
                    d = d.floor() if self.use_floor else d.round()
                    delta = (d.long() - b).clamp(-self.bound, self.bound)
                    index = (
                        (b * self.span + delta + self.bound) * self.size
                        + self.offset_ids
                    )
                    flat.scatter_(0, index.flatten(), 1)

    def _lookup(self, a, b):
        a = a.long()
        b = b.long()
        delta = b - a
        valid = (
            (a >= 0) & (a <= self.limit)
            & (delta.abs() <= self.bound)
        )
        rows = (
            a.clamp(0, self.limit) * self.span
            + delta.clamp(-self.bound, self.bound) + self.bound
        )
        return self.table[rows].bool() & valid[..., None]

    def _minimum(self, mask):
        return torch.where(mask, self.length, self.missing).amin(-1)

    def _elevation_cost(self, mask, gradient_x, gradient_y, de):
        gx = gradient_x.abs()[..., None]
        gy = gradient_y.abs()[..., None]
        target = de.abs()[..., None]
        a = gx * self.u
        b = gy * self.v
        c = gx * self.v
        d = gy * self.u
        residual = torch.minimum(
            torch.minimum(
                (target - (a + b)).abs(),
                (target - (a - b).abs()).abs(),
            ),
            torch.minimum(
                (target - (c + d)).abs(),
                (target - (c - d).abs()).abs(),
            ),
        )
        cost = self.length / 100.0 + residual / (3.0 + self.length * 0.045)
        return torch.where(mask, cost, 10.0).amin(-1)

    def features(self, q, c, delta):
        rh = self._lookup(q[:, None, 1], c[:, :, 1])
        rr = self._lookup(q[:, None, 3], c[:, :, 3])
        rf = self._lookup(q[:, None, 4], c[:, :, 4])
        both = rr & rf
        hr = rh & rr
        hf = rh & rf
        all_three = both & rh
        two = both | hr | hf
        mh = self._minimum(rh)
        mr = self._minimum(rr)
        mf = self._minimum(rf)
        mb = self._minimum(both)
        mhr = self._minimum(hr)
        mhf = self._minimum(hf)
        mt = self._minimum(all_three)
        m2 = self._minimum(two)

        gx = (q[:, None, 14] + c[:, :, 14]) * 0.5
        gy = (q[:, None, 15] + c[:, :, 15]) * 0.5
        de = delta[:, :, 0]
        cost2 = self._elevation_cost(two, gx, gy, de)
        cost3 = self._elevation_cost(all_three, gx, gy, de)
        costb = self._elevation_cost(both, gx, gy, de)
        diff = torch.maximum(delta[:, :, 3].abs(), delta[:, :, 4].abs())
        hydro_diff = delta[:, :, 11].abs()
        return torch.stack((
            torch.log1p(mh / 30.0),
            torch.log1p(mr / 30.0),
            torch.log1p(mf / 30.0),
            torch.log1p(mb / 30.0),
            torch.log1p(mhr / 30.0),
            torch.log1p(mhf / 30.0),
            torch.log1p(mt / 30.0),
            torch.log1p(m2 / 30.0),
            torch.log1p((mb - diff).clamp_min(0) / 30.0),
            torch.log1p(both.sum(-1).float()),
            torch.log1p(two.sum(-1).float()),
            torch.log1p(all_three.sum(-1).float()),
            (mb <= 90.0).float(),
            (mt <= 90.0).float(),
            (m2 <= 60.0).float(),
            (mt < self.missing).float(),
            (mb < self.missing).float(),
            (hydro_diff <= 1.0).float(),
            torch.log1p(hydro_diff / 3.0),
            torch.log1p(cost2),
            torch.log1p(cost3),
            torch.log1p(costb),
        ), dim=-1)


class _Geometry:
    def __init__(self, raw, grid):
        self.raw = raw
        self.grid = grid
        self.coordinates = self._coordinates(raw)
        self.soil = raw[:, 14:].argmax(1)
        self.wilderness = raw[:, 10:14].argmax(1)
        self.k = min(128, len(raw) - 1)
        self.pair_dim = 72
        self.scales = raw.new_tensor([
            60.0, 100.0, 40.0, 160.0, 160.0, 10.0,
            30.0, 25.0, 40.0, 12.0, 12.0, 70.0,
            200.0, 200.0, 0.2, 0.2,
        ])

    @staticmethod
    def _coordinates(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        a = a * (math.pi / 180.0)
        t = (s * (math.pi / 180.0)).tan()
        return torch.stack((
            e, h, v, r, f, s, m, n, p,
            s * a.sin(), s * a.cos(),
            e - v, r - f, r + f,
            t * a.sin(), t * a.cos(),
        ), dim=1)

    def _make(self, x, exclude=None):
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
        mismatch_w = (~same_wild).float()
        mismatch_s = (~same_soil).float()

        geo = (
            (de / 65.0).square()
            + (dr / 210.0).square()
            + (df / 210.0).square()
            + (dh / 155.0).square()
            + (dv / 65.0).square()
            + mismatch_w * 20.0
        )
        terrain = (
            (de / 110.0).square()
            + (dh / 230.0).square()
            + (dv / 85.0).square()
            + (dr / 850.0).square()
            + (df / 850.0).square()
            + ((q[:, None, 9] - c[None, :, 9]) / 14.0).square()
            + ((q[:, None, 10] - c[None, :, 10]) / 14.0).square()
            + mismatch_s * 3.5
            + mismatch_w * 8.0
        )
        spatial = (
            (de / 55.0).square()
            + (torch.maximum(dr, df) / 175.0).square()
            + (dh / 190.0).square()
            + (dv / 85.0).square()
            + mismatch_w * 24.0
            + mismatch_s * 0.15
        )
        score = torch.minimum(
            torch.minimum(geo + mismatch_s, terrain * 2.25),
            spatial * 1.25
        )
        if exclude is not None:
            score.scatter_(1, exclude[:, None], float("inf"))
        _, idx = score.topk(self.k, dim=1, largest=False, sorted=True)
        neighbors = c[idx]
        delta = q[:, None, :] - neighbors
        normalized = delta / self.scales
        absolute = torch.log1p(normalized.abs())
        signed = normalized.sign() * absolute
        dh0 = delta[:, :, 1].abs()
        dr0 = delta[:, :, 3].abs()
        df0 = delta[:, :, 4].abs()
        de0 = delta[:, :, 0].abs()
        dxy = torch.maximum(dr0, df0)
        gradient = (
            (q[:, None, 14] + neighbors[:, :, 14]).square()
            + (q[:, None, 15] + neighbors[:, :, 15]).square()
        ).sqrt() * 0.5
        extras = torch.stack((
            same_soil.gather(1, idx).float(),
            same_wild.gather(1, idx).float(),
            torch.log1p(geo.gather(1, idx)),
            torch.log1p(terrain.gather(1, idx)),
            torch.log1p(score.gather(1, idx)),
            torch.log1p(de0 / 10.0),
            torch.log1p(dr0 / 30.0),
            torch.log1p(df0 / 30.0),
            torch.log1p(dh0 / 30.0),
            torch.log1p(dxy / 50.0),
            (de0 < 15.0).float(),
            (dh0 < 15.0).float(),
            torch.log1p(spatial.gather(1, idx)),
            torch.log1p(delta[:, :, 11].abs() / 10.0),
            torch.log1p(de0 / (3.0 + dxy * gradient)),
            torch.log1p((dr0 + df0 + dh0) / 90.0),
            (delta[:, :, 11] == 0).float(),
            (delta[:, :, 2] == 0).float(),
        ), dim=-1)
        grid_features = self.grid.features(q, neighbors, delta)
        return idx, torch.cat((signed, absolute, extras, grid_features), dim=-1)

    @torch.no_grad()
    def prepare(self, x, training=False, chunk=96):
        indices = []
        features = []
        for i in range(0, len(x), chunk):
            xb = x[i:i + chunk]
            exclude = None
            if training:
                exclude = torch.arange(i, i + len(xb), device=x.device)
            idx, pair = self._make(xb, exclude)
            indices.append(idx)
            features.append(pair)
        return torch.cat(indices), torch.cat(features)


class _Periodic(nn.Module):
    def __init__(self, dim, frequencies, sigma, channels=4):
        super().__init__()
        self.dim = dim
        self.freq = nn.Parameter(torch.randn(dim, frequencies) * sigma)
        self.phase = nn.Parameter(torch.zeros(dim, frequencies))
        self.weight = nn.Parameter(
            torch.randn(dim, frequencies * 2, channels) / math.sqrt(frequencies)
        )
        self.bias = nn.Parameter(torch.zeros(dim, channels))

    def forward(self, x):
        t = x[:, :self.dim, None] * self.freq + self.phase
        z = torch.cat((t.sin(), t.cos()), dim=-1)
        z = torch.einsum("bdf,dfk->bdk", z, self.weight) + self.bias
        return F.silu(z).flatten(1)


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
        width = (192, 256, 192)[variant]
        self.periodic = _Periodic(15, 10, (2.5, 6.0, 13.0)[variant])
        self.input = nn.Linear(dim + 60, width)
        self.blocks = nn.Sequential(*[
            _Block(width, (0.16, 0.19, 0.17)[variant])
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
        self.periodic = _Periodic(15, 8, (1.5, 3.0, 5.0)[variant])
        self.input = nn.Linear(dim + 60, width)
        self.encoder = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width),
            nn.SiLU(), nn.Linear(width, width),
        )
        self.key = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64))
        self.delta = nn.Sequential(
            nn.Linear(64, 96), nn.SiLU(), nn.Linear(96, 64),
        )
        self.mix = nn.Linear(64 + 14, width)
        self.blocks = nn.Sequential(_Block(width, 0.16), _Block(width, 0.13))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))
        self.aux = nn.Linear(width, 7)
        self.log_scale = nn.Parameter(torch.tensor(-1.3))
        self.context_drop = (0.13, 0.21, 0.27)[variant]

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

        dist = (
            q.square().sum(1, keepdim=True)
            + keys.square().sum(1).unsqueeze(0)
            - 2.0 * (q @ keys.T)
        ).clamp_min(0.0)
        if exclude is not None:
            dist.scatter_(1, exclude[:, None], float("inf"))
        k = min(self.k, keys.shape[0] - int(exclude is not None))
        d, idx = torch.topk(dist, k, dim=1, largest=False, sorted=True)
        logits = -d * self.log_scale.exp().clamp(0.03, 5.0)
        if self.training:
            mask = torch.rand_like(logits) < self.context_drop
            mask[:, -1] = False
            logits = logits.masked_fill(mask, -1.0e4)
        w = logits.softmax(1)
        votes = torch.bmm(w[:, None], ref_y[idx]).squeeze(1)
        delta = self.delta(q[:, None] - keys[idx])
        context = torch.bmm(w[:, None], delta).squeeze(1)
        features = torch.cat((context, votes, torch.log(votes + 0.01)), dim=1)
        out = self.head(self.blocks(h + self.mix(features)))
        if self.training:
            return out, self.aux(h)
        return out


class _PairNet(nn.Module):
    def __init__(self, dim, variant, shared):
        super().__init__()
        self.shared = shared
        self.k = (80, 128, 112)[variant]
        self.drop_rate = (0.13, 0.25, 0.19)[variant]
        width = 160
        hidden = 80 if shared else 64
        self.periodic = _Periodic(15, 8, (1.7, 3.5, 6.0)[variant])
        self.input = nn.Linear(dim + 60, width)
        self.query = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 24), nn.SiLU()
        )
        self.pair_input = nn.Linear(72, hidden)
        self.query_input = nn.Linear(24, hidden, bias=False)
        self.pair_hidden = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU()
        )
        self.attention = nn.Linear(hidden, 8)
        self.value = nn.Linear(hidden, 16)
        self.prior = nn.Parameter(torch.tensor([
            1.5, 0.8, 0.3, 0.0, 1.0, 0.1, 0.5, 0.0
        ]))
        self.grid_prior = nn.Parameter(torch.tensor([
            0.0, 0.0, 0.0, 0.0, 1.0, 1.3, 0.7, 0.3
        ]))
        self.context = nn.Sequential(
            nn.Linear(8 * 7 * 2 + 8 * 16 + 8, width),
            nn.SiLU(), nn.Dropout(0.12), nn.Linear(width, width),
        )
        self.blocks = nn.Sequential(_Block(width, 0.15), _Block(width, 0.13))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))
        self.aux = nn.Linear(width, 7)
        if shared:
            self.compatibility = nn.Linear(hidden, 1)
            self.class_value = nn.Linear(hidden, 12)
            self.class_query = nn.Sequential(
                nn.LayerNorm(width), nn.Linear(width, 7 * 8)
            )
            self.class_head = nn.Sequential(
                nn.Linear(8 + 8 + 8 + 12 + 4, 64),
                nn.SiLU(), nn.Dropout(0.12),
                nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1),
            )

    def forward(self, x, idx, pair, labels):
        idx = idx[:, :self.k]
        pair = pair[:, :self.k]
        h = self.input(torch.cat((x, self.periodic(x)), dim=1))
        q = self.query(h)
        z = self.pair_input(pair) + self.query_input(q)[:, None, :]
        z = self.pair_hidden(z)
        score = (
            self.attention(z)
            - pair[:, :, 36:37] * self.prior
            - pair[:, :, 57:58] * self.grid_prior
        )
        if self.training:
            mask = torch.rand(
                score.size(0), score.size(1), 1, device=score.device
            ) < self.drop_rate
            mask[:, -1] = False
            score = score.masked_fill(mask, -1.0e4)
        else:
            mask = None
        weights = score.transpose(1, 2).softmax(-1)
        neighbor_labels = labels[idx]
        votes = torch.bmm(weights, neighbor_labels)
        summary = torch.bmm(weights, self.value(z))
        strength = weights.square().sum(-1)
        ctx = torch.cat((
            votes.flatten(1),
            torch.log(votes + 0.012).flatten(1),
            summary.flatten(1),
            strength,
        ), dim=1)
        combined = self.blocks(h + self.context(ctx))
        out = self.head(combined)
        if self.shared:
            compatibility = self.compatibility(z).squeeze(-1)
            local = compatibility - 0.55 * pair[:, :, 36]
            if mask is not None:
                local = local.masked_fill(mask.squeeze(-1), -1.0e4)
            support = local.softmax(1)
            weighted = neighbor_labels * support[:, :, None]
            mass = weighted.sum(1)
            class_summary = torch.bmm(
                weighted.transpose(1, 2), self.class_value(z)
            ) / (mass[:, :, None] + 0.025)
            peak = weighted.amax(1)
            concentration = weighted.square().sum(1) / (
                mass.square() + 0.001
            )
            class_features = torch.cat((
                self.class_query(combined).reshape(-1, 7, 8),
                votes.transpose(1, 2),
                torch.log(votes.transpose(1, 2) + 0.012),
                class_summary,
                torch.stack((
                    mass, torch.log(mass + 0.008), peak, concentration
                ), dim=-1),
            ), dim=-1)
            out = out + self.class_head(class_features).squeeze(-1)
            if self.training:
                return out, self.aux(h), compatibility, neighbor_labels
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

    def _build(self, family, variant, dim):
        if family == 0:
            model = _MLP(dim, variant)
        elif family == 1:
            model = _Retrieval(dim, variant)
        else:
            model = _PairNet(dim, variant, family == 3)
        return model.to(self.device)

    @torch.no_grad()
    def _evaluate(self, model, family, x, ref_x, ref_y, pairs):
        model.eval()
        outputs = []
        key = model.encode(ref_x)[1] if family == 1 else None
        for i in range(0, len(x), 256):
            xb = x[i:i + 256]
            if family == 0:
                out = model(xb)
            elif family == 1:
                out = model(xb, ref_x, ref_y, ref_key=key)
            else:
                out = model(
                    xb, pairs[0][i:i + 256], pairs[1][i:i + 256], ref_y
                )
            outputs.append(out)
        return torch.cat(outputs)

    def _train(self, family, variant, seed, x, y, onehot, pairs,
               epochs, schedule_epochs, validation=None, checkpoints=()):
        self._seed(seed)
        model = self._build(family, variant, x.shape[1])
        lr = (0.0021, 0.0018, 0.0019, 0.00165)[family]
        batch_size = 256
        opt = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=0.012,
            fused=self.device.type == "cuda"
        )
        records = []
        n = len(y)
        for epoch in range(1, epochs + 1):
            model.train()
            progress = (epoch - 1) / max(1, schedule_epochs - 1)
            warmup = min(1.0, epoch / 4.0)
            factor = 0.07 + 0.93 * 0.5 * (
                1.0 + math.cos(math.pi * min(progress, 1.0))
            )
            opt.param_groups[0]["lr"] = lr * warmup * factor
            order = torch.randperm(n, device=self.device)
            for ix in order.split(batch_size):
                opt.zero_grad(set_to_none=True)
                if family == 0:
                    pred = model(x[ix])
                    loss = F.cross_entropy(pred, y[ix], label_smoothing=0.016)
                elif family == 1:
                    pred, aux = model(x[ix], x, onehot, exclude=ix)
                    loss = F.cross_entropy(pred, y[ix], label_smoothing=0.009)
                    loss = loss + 0.14 * F.cross_entropy(aux, y[ix])
                elif family == 2:
                    pred, aux = model(
                        x[ix], pairs[0][ix], pairs[1][ix], onehot
                    )
                    loss = F.cross_entropy(pred, y[ix], label_smoothing=0.009)
                    loss = loss + 0.16 * F.cross_entropy(aux, y[ix])
                else:
                    pair = pairs[1][ix]
                    pred, aux, compatibility, neighbor_labels = model(
                        x[ix], pairs[0][ix], pair, onehot
                    )
                    loss = F.cross_entropy(pred, y[ix], label_smoothing=0.007)
                    loss = loss + 0.14 * F.cross_entropy(aux, y[ix])
                    target = (
                        neighbor_labels * onehot[ix, None, :]
                    ).sum(-1)
                    pair_loss = F.binary_cross_entropy_with_logits(
                        compatibility, target, reduction="none"
                    )
                    importance = (
                        -0.65 * pair[:, :compatibility.shape[1], 36]
                    ).softmax(1)
                    loss = loss + 0.12 * (pair_loss * importance).sum(1).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            if validation is not None and epoch in checkpoints:
                vx, vpairs = validation
                records.append(self._evaluate(
                    model, family, vx, x, onehot, vpairs
                ).detach())
            if epoch % 4 == 0:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() >= self.deadline:
                    break
        model.eval()
        return model, records, epoch

    @staticmethod
    def _splits(y, seed, folds=5):
        rng = np.random.default_rng(seed + 817)
        pieces = [[] for _ in range(folds)]
        for c in range(7):
            ids = np.flatnonzero(y == c)
            rng.shuffle(ids)
            for i, chunk in enumerate(np.array_split(ids, folds)):
                pieces[i].extend(chunk.tolist())
        result = []
        for i in range(folds):
            val = np.asarray(pieces[i], dtype=np.int64)
            train = np.concatenate([
                np.asarray(pieces[j], dtype=np.int64)
                for j in range(folds) if j != i
            ])
            rng.shuffle(train)
            rng.shuffle(val)
            result.append((train, val))
        return result

    def _calibrate(self, predictions, targets, checkpoints):
        temperatures = torch.tensor(
            [0.65, 0.72, 0.80, 0.88, 0.96, 1.04, 1.13, 1.23, 1.36, 1.50],
            device=self.device
        )
        best_epochs = []
        best_temps = []
        probs = []
        row = torch.arange(len(targets), device=self.device)
        for family in range(4):
            logs = torch.cat(predictions[family], dim=1)
            candidates = (
                logs[:, None] / temperatures[None, :, None, None]
            ).softmax(-1)
            nll = -candidates[:, :, row, targets].clamp_min(1.0e-8).log().mean(-1)
            best = int(nll.flatten().argmin().item())
            j = best // len(temperatures)
            t = best % len(temperatures)
            best_epochs.append(checkpoints[j])
            best_temps.append(float(temperatures[t].item()))
            probs.append(candidates[j, t])

        probabilities = torch.stack(probs)
        initial = torch.tensor([0.12, 0.23, 0.30, 0.35], device=self.device)
        weights = initial.log().requires_grad_()
        bias = torch.zeros(7, device=self.device, requires_grad=True)
        optimizer = torch.optim.Adam([weights, bias], lr=0.045)
        for _ in range(180):
            optimizer.zero_grad(set_to_none=True)
            w = weights.softmax(0)
            p = (probabilities * w[:, None, None]).sum(0)
            logits = p.clamp_min(1.0e-8).log() + bias
            loss = F.cross_entropy(logits, targets)
            loss = loss + 0.009 * (w - initial).square().sum()
            loss = loss + 0.012 * bias.square().sum()
            loss.backward()
            optimizer.step()
        w = 0.94 * weights.detach().softmax(0) + 0.06 * initial
        correction = bias.detach() - bias.detach().mean()
        return best_epochs, best_temps, w.cpu().tolist(), correction * 0.7

    def _validation(self, raw, y, labels_np, onehot, seed, grid, start):
        schedule = 80
        checkpoints = (20, 30, 40, 50, 60, 70, 80)
        predictions = [[] for _ in range(4)]
        targets = []
        splits = self._splits(labels_np, seed)
        for fold, (train, val) in enumerate(splits[:3]):
            if time.monotonic() - start > 1250.0:
                break
            ti = torch.as_tensor(train, device=self.device)
            vi = torch.as_tensor(val, device=self.device)
            traw, vraw = raw[ti], raw[vi]
            prep = _Features(traw)
            tx, vx = prep(traw), prep(vraw)
            ty, vy = y[ti], y[vi]
            to = onehot[ti]
            geom = _Geometry(traw, grid)
            tpairs = geom.prepare(traw, training=True)
            vpairs = geom.prepare(vraw)
            fold_predictions = [[] for _ in range(4)]
            complete = True
            for repeat in range(2):
                for family in (3, 2, 1, 0):
                    if time.monotonic() - start > 1450.0:
                        complete = False
                        break
                    variant = (fold + repeat) % 3
                    model, rec, completed = self._train(
                        family, variant,
                        seed + 1031 + 1009 * fold + 97 * repeat + family,
                        tx, ty, to, tpairs, schedule, schedule,
                        validation=(vx, vpairs), checkpoints=checkpoints
                    )
                    if completed != schedule:
                        complete = False
                        del model, rec
                        break
                    fold_predictions[family].append(torch.stack(rec))
                    del model, rec
                if not complete:
                    break
            usable = min(len(p) for p in fold_predictions)
            if usable:
                for family in range(4):
                    logits = torch.stack(fold_predictions[family][:usable])
                    mean_probability = logits.softmax(-1).mean(0)
                    predictions[family].append(
                        mean_probability.clamp_min(1.0e-8).log()
                    )
                targets.append(vy)
            del fold_predictions, tpairs, vpairs, geom, prep
            del tx, vx, traw, vraw, ty, vy, to, ti, vi
            if not complete:
                break
        if targets:
            return self._calibrate(
                predictions, torch.cat(targets), checkpoints
            )
        return (
            [65, 65, 65, 65],
            [1.0, 1.0, 1.0, 1.0],
            [0.12, 0.23, 0.30, 0.35],
            torch.zeros(7, device=self.device)
        )

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.deadline = start + 3990.0
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.graph = None
        self.models = []
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.88)
            torch.backends.cuda.matmul.allow_tf32 = False
        seed = int(seed)
        self._seed(seed)
        raw = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32), device=self.device
        )
        labels_np = np.ascontiguousarray(y_train, dtype=np.int64).reshape(-1)
        y = torch.as_tensor(labels_np, dtype=torch.long, device=self.device)
        onehot = F.one_hot(y, 7).float()
        grid = _Grid(raw, radius=18 if self.device.type == "cuda" else 8)
        if self.device.type == "cuda":
            epochs, temperatures, weights, bias = self._validation(
                raw, y, labels_np, onehot, seed, grid, start
            )
            torch.cuda.empty_cache()
        else:
            epochs = [56, 56, 56, 56]
            temperatures = [1.0] * 4
            weights = [0.12, 0.23, 0.30, 0.35]
            bias = torch.zeros(7, device=self.device)

        self.prep = _Features(raw)
        self.ref_x = self.prep(raw)
        self.ref_y = onehot
        self.geometry = _Geometry(raw, grid)
        pairs = self.geometry.prepare(raw, training=True)
        self.temperatures = temperatures
        self.weights = weights
        self.bias = bias
        durations = [0.0] * 4
        repeats = (6, 9, 12, 12) if self.device.type == "cuda" else (1, 1, 2, 2)
        schedule = 80
        for repeat in range(max(repeats)):
            for family in (3, 2, 1, 0):
                if repeat >= repeats[family]:
                    continue
                remaining = self.deadline - time.monotonic()
                if self.models and remaining < max(15.0, 1.2 * durations[family]):
                    continue
                t0 = time.monotonic()
                variant = repeat % 3
                target_epochs = epochs[family]
                model, _, completed = self._train(
                    family, variant,
                    seed + 12001 + 193 * repeat + 17 * family,
                    self.ref_x, y, onehot, pairs,
                    target_epochs, schedule
                )
                if completed == target_epochs or not self.models:
                    model.requires_grad_(False)
                    key = None
                    if family == 1:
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
        self.has_pairs = bool(counts[2] or counts[3])
        self.inference_batch = 32
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            self._capture(raw[:self.inference_batch])
        return self

    @torch.inference_mode()
    def _forward_block(self, raw):
        x = self.prep(raw)
        if self.has_pairs:
            idx, pair = self.geometry._make(raw)
        result = torch.zeros(
            self.inference_batch, 7, device=self.device, dtype=torch.float32
        )
        for (family, model, key), weight in zip(self.models, self.model_weights):
            if family == 0:
                logits = model(x)
            elif family == 1:
                logits = model(x, self.ref_x, self.ref_y, ref_key=key)
            else:
                logits = model(x, idx, pair, self.ref_y)
            result.add_(
                (logits / self.temperatures[family]).softmax(1),
                alpha=weight
            )
        return (result.clamp_min(1.0e-9).log() + self.bias).argmax(1)

    @torch.inference_mode()
    def _capture(self, example):
        self.static_input = example.contiguous().clone()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward_block(self.static_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.static_output = self._forward_block(self.static_input)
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
        return self._forward_block(raw)[:n]

    @torch.inference_mode()
    def predict(self, X):
        a = np.asarray(X, dtype=np.float32)
        if a.size == 0:
            return np.empty(0, dtype=np.int64)
        a = np.ascontiguousarray(a.reshape(-1, 54))
        raw = torch.as_tensor(a, device=self.device)
        result = [
            self._predict_block(raw[i:i + self.inference_batch])
            for i in range(0, len(raw), self.inference_batch)
        ]
        return torch.cat(result).cpu().numpy()
