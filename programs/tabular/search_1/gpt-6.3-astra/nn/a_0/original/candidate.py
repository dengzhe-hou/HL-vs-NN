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
        self.norm = nn.BatchNorm1d(members * outputs, momentum=0.12)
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
        self.center = spatial.mean(0)
        self.indicator_mean = x[:, 10:].mean(0)

        levels = torch.linspace(0.015, 0.985, 25, device=x.device)
        self.knots = torch.quantile(continuous, levels, dim=0).T.contiguous()
        gaps = self.knots[:, 1:] - self.knots[:, :-1]
        floor = continuous.std(0).clamp_min(1e-4)[:, None] * 0.022
        self.width = torch.maximum(gaps, floor)

        self.period_scale = x.new_tensor([
            115.0, 22.0, 175.0, 60.0, 560.0,
            65.0, 70.0, 85.0, 560.0, 115.0,
            180.0, 750.0, 750.0, 650.0, 650.0
        ])
        self.spatial_scale = x.new_tensor([
            95.0, 315.0, 315.0, 155.0, 72.0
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
        logh = torch.log1p(h)
        logr = torch.log1p(r)
        logf = torch.log1p(f)
        tangent = torch.tan(slope.clamp_max(1.35))

        numeric = torch.stack([
            e, east, north, s, h, v, r, m, n, p, f,
            water, dist, inclination, v.abs(),
            logh, logr, logf, torch.log1p(v.abs()),
            r - f, r + f, r - h, f - h,
            torch.minimum(r, f), torch.maximum(r, f),
            m - p, n - m, n - p, m + n + p,
            steep * east, steep * north, torch.cos(slope),
            e + v, e - 0.25 * h, f / (r + f + 100.0),
            h / (dist + 1.0),
            torch.sqrt(r.square() + f.square() + 1.0),
            logr - logf, logh - logr, logh - logf,
            v / (h + 30.0), v - h * tangent,
            e - 0.5 * v, e - 0.12 * h,
            e + 0.12 * h, r + h, f + h,
            torch.minimum(h, torch.minimum(r, f)),
            torch.maximum(h, torch.maximum(r, f)),
            s * east, s * north,
            (m + p) * 0.5 - n,
            (r - f).abs(), (r - h).abs(), (f - h).abs(),
            torch.sqrt(h + 1.0), torch.sqrt(f + 1.0),
            torch.sqrt(r + 1.0)
        ], dim=1)

        continuous = torch.stack([
            e, s, h, v, r, m, n, p, f, water,
            dist, r - f, r + f, r - h, f - h
        ], dim=1)

        spatial = torch.stack([e, r, f, h, v], dim=1)
        return numeric, continuous, spatial

    def transform(self, x):
        numeric, continuous, spatial = self._raw(x)
        z = ((numeric - self.mean) / self.std).clamp(-5.0, 5.0)

        indicators = x[:, 10:] - self.indicator_mean
        indicators = torch.cat([
            indicators[:, :4] * 3.0,
            indicators[:, 4:] * 4.5
        ], dim=1)

        angle = x[:, 1:2] * (math.pi / 180.0)
        harmonics = torch.cat([
            torch.sin(2.0 * angle), torch.cos(2.0 * angle),
            torch.sin(3.0 * angle), torch.cos(3.0 * angle)
        ], dim=1)

        bins = (
            (continuous[:, :, None] - self.knots[None, :, :-1])
            / self.width[None, :, :]
        ).clamp(0.0, 1.0)
        bins = (bins - 0.5).flatten(1)
        base = torch.cat([z, indicators, harmonics], dim=1)
        periodic = (continuous - self.knots[:, 12]) / self.period_scale
        spatial = (spatial - self.center) / self.spatial_scale

        return base, bins, periodic, spatial

    @staticmethod
    def geometry(x):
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


class _Raster:
    def __init__(self, x):
        self.side = 33
        self.limit = 10000
        self.device = x.device

        axis = np.arange(self.limit // 30 + 3, dtype=np.int32)
        u, v = np.triu_indices(len(axis))
        a = axis[v]
        b = axis[u]
        exact = np.sqrt(a.astype(np.float64) ** 2 + b.astype(np.float64) ** 2)
        exact *= 30.0

        observed = x[:, [5, 9, 3]].long().cpu().numpy()
        rounded = np.rint(exact).astype(np.int32)
        truncated = exact.astype(np.int32)
        self.tables = []

        for column in range(3):
            values = observed[:, column]
            scores = []
            for candidate in (rounded, truncated):
                valid = candidate <= self.limit
                counts = np.bincount(
                    candidate[valid], minlength=self.limit + 1
                )
                scores.append(np.mean(counts[values.clip(0, self.limit)] > 0))

            radius = rounded if scores[0] >= scores[1] else truncated
            upper = min(
                self.limit,
                max(2000, int(values.max()) + 900)
            )
            valid = radius <= upper
            rv = radius[valid]
            av = a[valid]
            bv = b[valid]
            counts = np.bincount(rv, minlength=self.limit + 1)
            width = max(1, int(counts.max()))
            table = np.full(
                (self.limit + 2, width, 2), 20000, dtype=np.int32
            )
            order = np.argsort(rv, kind="stable")
            sr = rv[order]
            positions = np.arange(len(sr)) - np.repeat(
                np.cumsum(counts) - counts, counts
            )
            table[sr, positions, 0] = av[order]
            table[sr, positions, 1] = bv[order]
            self.tables.append(torch.as_tensor(table, device=x.device))

        grid = torch.arange(self.side, device=x.device, dtype=torch.float32)
        radius = torch.sqrt(grid[:, None].square() + grid[None, :].square())
        radius[0, 0] = 48.0
        self.radius = radius.reshape(1, -1)
        self.far = torch.tensor(48.0, device=x.device)

    def _codes(self, d1, d2, table):
        side = self.side
        p = table[d1]
        q = table[d2]

        px = p[:, :, 0:1]
        py = p[:, :, 1:2]
        qx = q[:, :, 0]
        qy = q[:, :, 1]

        tx = torch.stack([
            qx, qx, -qx, -qx, qy, qy, -qy, -qy
        ], dim=2).flatten(1)
        ty = torch.stack([
            qy, -qy, qy, -qy, qx, -qx, qx, -qx
        ], dim=2).flatten(1)

        dx = (px - tx[:, None, :]).abs()
        dy = (py - ty[:, None, :]).abs()
        hi = torch.maximum(dx, dy)
        lo = torch.minimum(dx, dy)

        valid = (
            (hi < side) & (hi > 0)
            & (px < 10000) & (tx[:, None, :].abs() < 10000)
            & (ty[:, None, :].abs() < 10000)
        )
        code = torch.where(valid, hi * side + lo, side * side)
        code = code.flatten(1).long()
        result = torch.zeros(
            (len(d1), side * side + 1),
            dtype=torch.float32, device=d1.device
        )
        result.scatter_(1, code, 1.0)
        return result[:, :-1]

    def _minimum(self, mask):
        return torch.where(mask > 0.5, self.radius, self.far).amin(1)

    def _chunk(self, left, right):
        road, fire, water = [
            self._codes(left[:, j], right[:, j], self.tables[j])
            for j in range(3)
        ]
        n = len(left)
        side = self.side

        rf = road * fire
        rw = road * water
        fw = fire * water
        all_three = rf * water

        expanded = F.max_pool2d(
            torch.stack([road, fire, water], dim=1).reshape(n, 3, side, side),
            kernel_size=3, stride=1, padding=1
        ).flatten(2)
        er, ef, ew = expanded.unbind(1)

        lengths = torch.stack([
            self._minimum(road),
            self._minimum(fire),
            self._minimum(water),
            self._minimum(rf),
            self._minimum(rw),
            self._minimum(fw),
            self._minimum(all_three),
            self._minimum(fire * er),
            self._minimum(fire * ew),
            self._minimum(road * ew),
            self._minimum(fire * er * ew),
            self._minimum(road * ef * ew)
        ], dim=1)

        exact = lengths[:, 3:7]
        counts = torch.stack([
            rf.sum(1), rw.sum(1), fw.sum(1), all_three.sum(1)
        ], dim=1)

        return torch.cat([
            torch.log1p(lengths) * 0.75 - 1.5,
            3.0 / (lengths + 1.0),
            (exact < 48.0).float(),
            torch.log1p(counts).clamp_max(4.0)
        ], dim=1)

    def make(self, left, right):
        shape = right.shape[:2]
        left = left[:, None, :].expand(-1, shape[1], -1).reshape(-1, 3)
        right = right.reshape(-1, 3)
        left = left.long().clamp(0, self.limit + 1)
        right = right.long().clamp(0, self.limit + 1)
        chunks = []
        for start in range(0, len(left), 8192):
            chunks.append(self._chunk(
                left[start:start + 8192],
                right[start:start + 8192]
            ))
        return torch.cat(chunks, dim=0).reshape(shape[0], shape[1], -1)


class _Neighborhood:
    def __init__(self, x, y, raster, k=72):
        self.k = min(k, len(x) - 1)
        self.g = _Features.geometry(x)
        self.wilderness = x[:, 10:14].argmax(1)
        self.soil = x[:, 14:].argmax(1)
        self.labels = F.one_hot(y, 7).float()
        self.distances = x[:, [5, 9, 3]].long()
        self.raster = raster
        self.raw = x[:, :10].contiguous()

    def _indices(self, g, wilderness, soil, self_indices):
        ref = self.g
        d = g[:, 0:1] - ref[:, 0].unsqueeze(0)
        distance = d.square()

        for j in (1, 2):
            d = g[:, j:j + 1] - ref[:, j].unsqueeze(0)
            distance.add_(d.square())

        for j, weight in ((3, 0.42), (4, 0.26), (5, 0.16)):
            d = g[:, j:j + 1] - ref[:, j].unsqueeze(0)
            distance.add_(d.square().clamp_max_(16.0), alpha=weight)

        distance.add_(
            (soil[:, None] != self.soil[None, :]).float(), alpha=0.72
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
        indices = self._indices(g, wilderness, soil, self_indices)

        delta = g[:, None, :] - self.g[indices]
        signed = torch.asinh(delta)
        absolute = signed.abs()

        same_soil = (soil[:, None] == self.soil[indices]).float()
        same_wilderness = (
            wilderness[:, None] == self.wilderness[indices]
        ).float()

        e, r, f, h, v, w = delta[:, :, :6].unbind(2)
        geo = torch.sqrt(e.square() + r.square() + f.square() + 1e-6)
        terrain = torch.sqrt(
            geo.square() + 0.5 * h.square() + 0.35 * v.square() + 1e-6
        )
        road_fire = torch.sqrt(r.square() + f.square() + 1e-6)
        direction = torch.sqrt(
            delta[:, :, 12].square() + delta[:, :, 13].square() + 1e-6
        )

        raw = self.raw[indices]
        diff = x[:, None, :10] - raw
        lower_bound = torch.maximum(
            torch.maximum(diff[:, :, 5].abs(), diff[:, :, 9].abs()),
            diff[:, :, 3].abs()
        )
        elevation = diff[:, :, 0]
        local_slope = (
            0.5 * (x[:, None, 2] + raw[:, :, 2])
        ) * (math.pi / 180.0)
        grade = torch.tan(local_slope.clamp_max(1.35))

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
            torch.log1p(direction),
            torch.log1p(lower_bound / 100.0),
            torch.asinh(elevation / (lower_bound + 30.0) * 3.0),
            torch.asinh(
                (elevation.abs() - grade * lower_bound) / 35.0
            ),
            torch.asinh(w / (0.5 + terrain)),
            torch.log1p(
                torch.sqrt(r.square() + f.square() + h.square() + 1e-6)
            ),
            (diff[:, :, 3] == 0).float(),
            (diff[:, :, 5] == 0).float(),
            (diff[:, :, 9] == 0).float(),
            (diff[:, :, 0] == diff[:, :, 4]).float(),
            torch.asinh((r.abs() - f.abs()) * 2.0),
            torch.asinh((h.abs() - r.abs()) * 2.0),
            torch.asinh((h.abs() - f.abs()) * 2.0)
        ], dim=-1)

        raster = self.raster.make(
            x[:, [5, 9, 3]], self.distances[indices]
        )
        pair = torch.cat([signed, absolute, extras, raster], dim=-1)
        return pair, self.labels[indices]

    def data(self, x, training):
        pairs = []
        labels = []
        for start in range(0, len(x), 192):
            end = min(start + 192, len(x))
            ids = (
                torch.arange(start, end, device=x.device)
                if training else None
            )
            pair, label = self.make(x[start:end], ids)
            pairs.append(pair)
            labels.append(label)
        return torch.cat(pairs), torch.cat(labels)


class _TabNet(nn.Module):
    def __init__(self, members, base_dim, bin_dim, device):
        super().__init__()
        self.members = members
        groups = torch.arange(members, device=device) % 4

        grid = torch.linspace(-1.8, 2.0, 8, device=device)
        freq = grid[None, None, :].expand(members, 15, 8)
        freq = torch.exp(freq + 0.24 * torch.randn_like(freq))
        importance = torch.tensor([
            1.0, 0.32, 0.63, 0.53, 1.0,
            0.30, 0.30, 0.30, 1.0, 0.82,
            0.48, 0.80, 0.70, 0.53, 0.53
        ], device=device)
        self.register_buffer("freq", freq)
        self.register_buffer("importance", importance[None, None, :, None])

        projection = torch.randn(members, 5, 96, device=device)
        projection[:, 3:, :] *= 0.42
        projection *= torch.exp(
            torch.empty(members, 1, 96, device=device).uniform_(-1.4, 1.75)
        )
        self.register_buffer("projection", projection)

        for name, values in (
            ("bin_weight", [0.65, 0.34, 0.36, 0.26]),
            ("period_weight", [0.0, 0.56, 0.28, 0.26]),
            ("spatial_weight", [0.0, 0.13, 0.47, 0.65]),
            ("base_weight", [1.0, 1.0, 1.0, 0.78])
        ):
            self.register_buffer(
                name, torch.tensor(values, device=device)[groups, None, None]
            )

        dimensions = base_dim + bin_dim + 15 * 16 + 192
        self.first = _Block(members, dimensions, 320, 0.17)
        self.second = _Block(members, 320, 256, 0.23)
        self.third = _Block(members, 256, 192, 0.18)
        self.fourth = _Block(members, 192, 128, 0.10)
        self.output = _Linear(members, 128, 7)

    def encode(self, features):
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

        return torch.cat([
            base * self.base_weight,
            bins * self.bin_weight,
            waves * self.period_weight,
            waves2 * self.spatial_weight
        ], dim=-1)

    def forward(self, features):
        x = self.encode(features)
        x = self.first(x)
        x = self.second(x)
        x = self.third(x)
        x = self.fourth(x)
        return self.output(x)


class _GraphNet(nn.Module):
    def __init__(self, members, base_dim, bin_dim, pair_dim, device, kind):
        super().__init__()
        self.members = members
        self.kind = kind
        self.heads = 16

        self.pair1 = _Linear(members, pair_dim, 80)
        self.pair2 = _Linear(members, 80, 64)
        self.context = _Linear(members, base_dim, 80)
        self.attention = _Linear(members, 64, self.heads)
        self.values = _Linear(members, 64, 12)

        prior = torch.tensor([
            0.0, 0.25, 0.5, 0.75,
            1.0, 1.5, 2.0, 2.5,
            3.0, 3.5, 4.0, 5.0,
            6.0, 7.0, 8.0, 10.0
        ], device=device)
        self.register_buffer("prior", prior.view(1, 1, 1, -1))

        keep = torch.linspace(0.69, 0.96, members, device=device)
        self.register_buffer("keep", keep.view(members, 1, 1, 1))

        self.query = _Block(members, base_dim + bin_dim, 192, 0.19)
        pooled_dim = self.heads * 19
        self.first = _Block(members, 192 + pooled_dim + 21, 256, 0.22)
        self.second = _Block(members, 256, 192, 0.18)
        self.third = _Block(members, 192, 128, 0.10)
        self.output = _Linear(members, 128, 7)

        if kind == 2:
            self.message = _Linear(members, 64, 24)
            self.class_query = _Linear(members, 192, 7 * 16)
            self.class_context = _Linear(members, 128, 24)
            self.class_first = _Linear(members, 16 * 2 + 24 + 16 + 24 + 4, 80)
            self.class_second = _Linear(members, 80, 48)
            self.class_output = _Linear(members, 48, 1)

    def forward(self, base, bins, pair, labels):
        m = self.members
        if base.ndim == 2:
            base = base.unsqueeze(0).expand(m, -1, -1)
            bins = bins.unsqueeze(0).expand(m, -1, -1)
            pair = pair.unsqueeze(0).expand(m, -1, -1, -1)
            labels = labels.unsqueeze(0).expand(m, -1, -1, -1)

        b, k = pair.shape[1:3]
        query = self.query(torch.cat([base, bins * 0.43], dim=-1))
        context = self.context(base).unsqueeze(2)
        z = self.pair1(pair.reshape(m, b * k, -1))
        z = F.silu(z.reshape(m, b, k, 80) + 0.29 * context)
        z = F.silu(self.pair2(z.reshape(m, b * k, 80)))

        attention = self.attention(z).reshape(m, b, k, self.heads)
        values = torch.tanh(self.values(z)).reshape(m, b, k, 12)

        log_distance = pair[:, :, :, 30:31]
        terrain = pair[:, :, :, 31:32]
        same_soil = pair[:, :, :, 28:29]
        attention = attention - self.prior * log_distance

        if self.training:
            mask = torch.rand(m, b, k, 1, device=pair.device) > self.keep
            mask[:, :, -1, :] = False
            attention = attention.masked_fill(mask, -1e4)

        attention = torch.softmax(attention, dim=2)
        joined = torch.cat([labels, values], dim=-1)
        pooled = torch.matmul(attention.transpose(-1, -2), joined)
        mass = pooled[:, :, :, :7].transpose(-1, -2)

        simple_scores = torch.cat([
            -3.0 * log_distance + 0.85 * same_soil,
            -7.0 * log_distance,
            -4.0 * terrain + 1.35 * same_soil
        ], dim=-1)

        if self.training:
            simple_scores = simple_scores.masked_fill(mask, -1e4)

        simple_weights = torch.softmax(simple_scores, dim=2)
        simple = torch.matmul(simple_weights.transpose(-1, -2), labels)

        x = torch.cat([
            query,
            pooled.reshape(m, b, -1) * 2.5,
            simple.reshape(m, b, -1) * 2.8
        ], dim=-1)
        x = self.first(x)
        x = self.second(x)
        x = self.third(x)
        logits = self.output(x)

        if self.kind == 1:
            return logits

        messages = torch.tanh(self.message(z)).reshape(m, b, k, 24)
        weighted_messages = messages * simple_weights[:, :, :, 0:1]
        moments = torch.matmul(
            labels.transpose(-1, -2), weighted_messages
        )
        moments = moments / (
            simple[:, :, 0, :].unsqueeze(-1) + 0.035
        )

        class_query = self.class_query(query).reshape(m, b, 7, 16)
        shared = self.class_context(x).unsqueeze(2).expand(-1, -1, 7, -1)
        class_features = torch.cat([
            mass * 3.0,
            torch.log(mass + 0.003) * 0.4,
            moments,
            class_query,
            shared,
            simple.transpose(-1, -2) * 3.0,
            logits.unsqueeze(-1)
        ], dim=-1)

        out = class_features.reshape(m, b * 7, -1)
        out = F.silu(self.class_first(out))
        out = F.dropout(out, 0.14, self.training)
        out = F.silu(self.class_second(out))
        out = self.class_output(out).reshape(m, b, 7)
        return logits + out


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
    def _probabilities(logits, kind):
        temperatures = (0.78, 1.06, 1.38)
        if kind:
            return torch.stack([
                torch.softmax(logits / t, dim=-1).mean(dim=0)
                for t in temperatures
            ], dim=0)

        result = []
        for group in range(4):
            group_logits = logits[group::4]
            for t in temperatures:
                result.append(
                    torch.softmax(group_logits / t, dim=-1).mean(dim=0)
                )
        return torch.stack(result, dim=0)

    @torch.no_grad()
    def _evaluate(self, model, features, graph_data, kind):
        result = []
        n = features[0].shape[0]
        model.eval()

        for start in range(0, n, 128):
            end = min(n, start + 128)
            if kind:
                logits = model(
                    features[0][start:end],
                    features[1][start:end],
                    graph_data[0][start:end],
                    graph_data[1][start:end]
                )
            else:
                logits = model(tuple(z[start:end] for z in features))
            result.append(self._probabilities(logits, kind))
        return torch.cat(result, dim=1)

    def _build(self, members, kind, features, graph_data):
        base_dim = features[0].shape[-1]
        bin_dim = features[1].shape[-1]
        if kind:
            model = _GraphNet(
                members, base_dim, bin_dim,
                graph_data[0].shape[-1], self.device, kind
            )
        else:
            model = _TabNet(
                members, base_dim, bin_dim, self.device
            )
        return model.to(self.device)

    def _train(
        self, features, y, members, kind, graph_data=None,
        valid_features=None, valid_graph=None, deadline=None
    ):
        device = y.device
        model = self._build(members, kind, features, graph_data)

        if kind == 0:
            batch = 256
            epochs = 112
            peak = 0.0034
            checkpoints = (42, 76, 112)
            smoothing = 0.010
        elif kind == 1:
            batch = 192
            epochs = 92
            peak = 0.0029
            checkpoints = (32, 60, 92)
            smoothing = 0.006
        else:
            batch = 192
            epochs = 84
            peak = 0.0026
            checkpoints = (30, 56, 84)
            smoothing = 0.006

        if device.type != "cuda":
            epochs = 36
            checkpoints = (14, 25, 36)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=peak,
            betas=(0.9, 0.975),
            weight_decay=0.014,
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

                if kind:
                    logits = model(
                        features[0][indices],
                        features[1][indices],
                        graph_data[0][indices],
                        graph_data[1][indices]
                    )
                else:
                    logits = model(tuple(z[indices] for z in features))

                target = y[indices]
                loss = F.cross_entropy(
                    logits.flatten(0, 1),
                    target.flatten(),
                    label_smoothing=smoothing
                )
                loss.backward()
                optimizer.step()

            stop = False
            if deadline is not None and (epoch + 1) % 3 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                stop = time.monotonic() >= deadline

            if epoch + 1 in checkpoints or stop:
                model.eval()
                if valid_features is not None:
                    predictions.append(self._evaluate(
                        model, valid_features, valid_graph, kind
                    ))
                else:
                    snapshots.append(self._snapshot(model))

            if stop:
                break

        if valid_features is not None:
            while len(predictions) < 3:
                predictions.append(predictions[-1])
            return torch.cat(predictions, dim=0)

        while len(snapshots) < 3:
            snapshots.append(snapshots[-1])

        result = []
        for i, state in enumerate(snapshots):
            if i == len(snapshots) - 1:
                instance = model
            else:
                instance = self._build(members, kind, features, graph_data)
            instance.load_state_dict(state)
            instance.eval()
            instance.requires_grad_(False)
            result.append(instance)
        return result

    @staticmethod
    def _prior(device):
        parts = []
        for count, weight in ((36, 0.27), (9, 0.34), (9, 0.39)):
            part = torch.full(
                (count,), weight / count, dtype=torch.float64, device=device
            )
            part = part.reshape(3, -1)
            part *= torch.tensor(
                [0.65, 1.15, 1.20], dtype=torch.float64, device=device
            )[:, None]
            parts.append(part.flatten())
        prior = torch.cat(parts)
        return prior / prior.sum()

    @classmethod
    def _blend(cls, validation, y):
        valid = validation.double()
        idx = torch.arange(len(y), device=y.device)
        likelihood = valid[:, idx, y].clamp_min(1e-10)
        prior = cls._prior(y.device)
        weights = prior.clone()

        for _ in range(240):
            mix = (weights[:, None] * likelihood).sum(0).clamp_min(1e-12)
            gradient = (likelihood / mix[None, :]).mean(1)
            gradient -= 0.0035 * torch.log(
                (weights / prior).clamp_min(1e-12)
            )
            weights *= torch.exp(1.6 * (gradient - gradient.mean()))
            weights /= weights.sum()

        weights = 0.94 * weights + 0.06 * prior
        return weights.float()

    @staticmethod
    def _folds(y, seed, count):
        rng = np.random.RandomState(seed)
        parts = [[] for _ in range(count)]
        for label in range(7):
            ids = np.flatnonzero(y == label)
            rng.shuffle(ids)
            for i, group in enumerate(np.array_split(ids, count)):
                parts[i].append(group)

        all_ids = np.arange(len(y))
        result = []
        for part in parts:
            valid = np.concatenate(part)
            mask = np.ones(len(y), dtype=bool)
            mask[valid] = False
            train = all_ids[mask]
            rng.shuffle(train)
            rng.shuffle(valid)
            result.append((train, valid))
        return result

    def _validation(self, x, y, y_np, seed, start_time):
        gpu = self.device.type == "cuda"
        folds = self._folds(y_np, seed, 4)
        predictions = []
        targets = []
        validation_end = start_time + 2200.0

        for fold_number, (train_np, valid_np) in enumerate(folds):
            if fold_number and time.monotonic() >= validation_end - 150.0:
                break

            train_ids = torch.as_tensor(
                train_np, dtype=torch.long, device=self.device
            )
            valid_ids = torch.as_tensor(
                valid_np, dtype=torch.long, device=self.device
            )

            xt = x[train_ids]
            yt = y[train_ids]
            xv = x[valid_ids]
            transform = _Features(xt)
            features = transform.transform(xt)
            valid_features = transform.transform(xv)

            remaining = max(1.0, validation_end - time.monotonic())
            fold_budget = remaining / (len(folds) - fold_number)
            fold_start = time.monotonic()

            tab = self._train(
                features, yt, 12 if gpu else 4, 0,
                valid_features=valid_features,
                deadline=fold_start + 0.23 * fold_budget
            )

            neighborhood = _Neighborhood(xt, yt, self.raster)
            graph_data = neighborhood.data(xt, True)
            valid_graph = neighborhood.data(xv, False)

            graph = self._train(
                features, yt, 6 if gpu else 2, 1,
                graph_data=graph_data,
                valid_features=valid_features,
                valid_graph=valid_graph,
                deadline=fold_start + 0.58 * fold_budget
            )

            relational = self._train(
                features, yt, 6 if gpu else 2, 2,
                graph_data=graph_data,
                valid_features=valid_features,
                valid_graph=valid_graph,
                deadline=fold_start + fold_budget
            )

            predictions.append(torch.cat([tab, graph, relational], dim=0))
            targets.append(y[valid_ids])

            del graph_data, valid_graph, neighborhood
            del features, valid_features, transform
            del tab, graph, relational, xt, yt, xv

            if not gpu:
                break

        return self._blend(torch.cat(predictions, dim=1), torch.cat(targets))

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

        x_np = self._array(X_train)
        y_np = np.ascontiguousarray(y_train, dtype=np.int64)
        x = torch.as_tensor(x_np, device=self.device)
        y = torch.as_tensor(y_np, device=self.device)

        self.models = []
        self.raster = _Raster(x)
        self.weights = self._validation(
            x, y, y_np, int(seed), start_time
        )

        self.transform = _Features(x)
        features = self.transform.transform(x)
        final_start = time.monotonic()
        remaining = max(1.0, start_time + 4050.0 - final_start)

        tab = self._train(
            features, y, 32 if gpu else 4, 0,
            deadline=final_start + 0.23 * remaining
        )
        self.models.append((0, tab, self.weights[:36].reshape(3, 12, 1, 1)))

        self.neighborhood = _Neighborhood(x, y, self.raster)
        graph_data = self.neighborhood.data(x, True)

        graph = self._train(
            features, y, 16 if gpu else 2, 1,
            graph_data=graph_data,
            deadline=final_start + 0.58 * remaining
        )
        self.models.append((1, graph, self.weights[36:45].reshape(3, 3, 1, 1)))

        relational = self._train(
            features, y, 16 if gpu else 2, 2,
            graph_data=graph_data,
            deadline=start_time + 4050.0
        )
        self.models.append((
            2, relational, self.weights[45:54].reshape(3, 3, 1, 1)
        ))

        del graph_data, features

        if gpu:
            torch.cuda.synchronize(self.device)
        return self

    @torch.inference_mode()
    def _predict_block(self, x):
        features = self.transform.transform(x)
        pair, labels = self.neighborhood.make(x)
        total = torch.zeros(
            (self.batch_size, 7), dtype=torch.float32, device=self.device
        )

        for kind, models, weights in self.models:
            for i, model in enumerate(models):
                if kind:
                    logits = model(features[0], features[1], pair, labels)
                else:
                    logits = model(features)
                probabilities = self._probabilities(logits, kind)
                total.add_((probabilities * weights[i]).sum(dim=0))

        return total.argmax(dim=1)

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
