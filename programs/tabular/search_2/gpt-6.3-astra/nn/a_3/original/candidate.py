import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ParallelLinear(nn.Module):
    def __init__(self, ensemble, n_in, n_out, gain=1.0, bias=True):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(ensemble, n_in, n_out) * (gain / math.sqrt(n_in))
        )
        self.bias = (
            nn.Parameter(torch.zeros(ensemble, 1, n_out)) if bias else None
        )

    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(0).expand(self.weight.shape[0], -1, -1)
        if self.bias is None:
            return torch.bmm(x, self.weight)
        return torch.baddbmm(self.bias, x, self.weight)


class _ParallelBN(nn.Module):
    def __init__(self, ensemble, width):
        super().__init__()
        self.bn = nn.BatchNorm1d(ensemble * width, momentum=0.08)

    def forward(self, x):
        e, b, h = x.shape
        z = x.transpose(0, 1).reshape(b, e * h)
        return self.bn(z).reshape(b, e, h).transpose(0, 1)


class _BaseNet(nn.Module):
    def __init__(self, n_features, knots, ensemble=24, width=256):
        super().__init__()
        self.ensemble = ensemble
        self.group = ensemble // 6
        g = self.group
        d, k = knots.shape
        self.d = d
        self.k = k

        self.knots = nn.Parameter(
            knots[None].repeat(g, 1, 1) + 0.025 * torch.randn(g, d, k)
        )
        self.sharpness = nn.Parameter(
            torch.empty(g, d, k).uniform_(1.1, 2.6)
        )

        scales = torch.tensor(
            [
                [3.0, 2.0, 2.0, 5.0, 5.0, 3.0, 1.5, 1.5, 1.5, 2.0],
                [9.0, 5.0, 4.0, 21.0, 21.0, 8.0, 3.0, 3.0, 3.0, 4.0],
            ]
        ).repeat_interleave(g, 0)

        self.freq = nn.Parameter(
            torch.randn(2 * g, d, k)
            * scales[:, :, None]
            * torch.empty(2 * g, 1, 1).uniform_(0.75, 1.25)
        )
        self.phase = nn.Parameter(
            torch.rand(2 * g, d, k) * (2.0 * math.pi)
        )

        spatial_scale = torch.tensor(
            [
                [5.0, 1.0, 1.0, 14.0, 14.0, 3.0, 0.45, 0.45, 0.45, 0.8],
                [8.0, 1.9, 1.0, 28.0, 28.0, 4.0, 0.22, 0.22, 0.25, 1.0],
            ]
        ).repeat_interleave(g, 0)
        spatial = torch.randn(2 * g, d, d * k)
        spatial = spatial * spatial_scale[:, :, None]
        spatial = spatial * torch.exp(
            torch.empty(2 * g, 1, d * k).uniform_(-1.65, 0.55)
        )
        self.spatial = nn.Parameter(spatial)
        self.spatial_phase = nn.Parameter(
            torch.rand(2 * g, 1, d * k) * (2.0 * math.pi)
        )

        spacing = torch.empty_like(knots)
        spacing[:, 1:-1] = (knots[:, 2:] - knots[:, :-2]) * 0.5
        spacing[:, 0] = knots[:, 1] - knots[:, 0]
        spacing[:, -1] = knots[:, -1] - knots[:, -2]
        spacing = spacing.clamp(0.075, 0.65)
        self.centers = nn.Parameter(
            knots[None].repeat(g, 1, 1)
            + torch.randn(g, d, k) * spacing[None] * 0.12
        )
        self.log_width = nn.Parameter(
            spacing[None].log().repeat(g, 1, 1)
            + torch.empty(g, d, 1).uniform_(-0.35, 0.55)
        )

        self.fc1 = _ParallelLinear(
            ensemble, n_features + d * k, width, 1.5, False
        )
        self.bn1 = _ParallelBN(ensemble, width)
        self.fc2 = _ParallelLinear(ensemble, width, width, 1.5, False)
        self.bn2 = _ParallelBN(ensemble, width)
        self.fc3 = _ParallelLinear(ensemble, width, width, 1.5, False)
        self.bn3 = _ParallelBN(ensemble, width)
        self.fc4 = _ParallelLinear(ensemble, width, width, 1.5, False)
        self.bn4 = _ParallelBN(ensemble, width)
        self.out = _ParallelLinear(ensemble, width, 7, 0.65)

    def encoding_parameters(self):
        return [
            self.knots, self.sharpness, self.freq, self.phase,
            self.spatial, self.spatial_phase, self.centers, self.log_width,
        ]

    def forward(self, x, u):
        g = self.group
        b = x.shape[0]
        v = u[None, :, :, None]

        piece = torch.tanh(
            (v - self.knots[:, None]) * self.sharpness.exp()[:, None]
        ).reshape(g, b, -1)
        periodic = torch.sin(
            v * self.freq[:, None] + self.phase[:, None]
        ).reshape(2 * g, b, -1)
        spatial = torch.sin(
            torch.bmm(u[None].expand(2 * g, -1, -1), self.spatial)
            + self.spatial_phase
        )
        radial = (v - self.centers[:, None]) * (
            -self.log_width.clamp(-4.5, 1.0)
        ).exp()[:, None]
        radial = torch.exp(-0.5 * radial.square()).reshape(g, b, -1)

        extra = torch.cat(
            (
                piece * 0.52,
                periodic * 0.68,
                spatial[:g] * 0.64,
                spatial[g:] * 0.56,
                radial * 1.35,
            ),
            dim=0,
        )
        h = torch.cat(
            (x[None].expand(self.ensemble, -1, -1), extra), dim=-1
        )
        h = F.silu(self.bn1(self.fc1(h)))
        h = F.dropout(h, 0.13, self.training)
        h = F.silu(self.bn2(self.fc2(h)))
        skip = h
        h = F.dropout(h, 0.22, self.training)
        h = F.silu(self.bn3(self.fc3(h)))
        h = F.dropout(h, 0.22, self.training)
        h = F.silu(self.bn4(self.fc4(h)) + 0.35 * skip)
        h = F.dropout(h, 0.12, self.training)
        return self.out(h)


class _LocalNet(nn.Module):
    def __init__(
        self, pair_dim, query_dim, base_dim, fixed_dim, ensemble=10
    ):
        super().__init__()
        self.ensemble = ensemble
        self.heads = 24
        self.p1 = _ParallelLinear(ensemble, pair_dim, 96, 1.35)
        self.p2 = _ParallelLinear(ensemble, 96, 64, 1.35)
        self.p3 = _ParallelLinear(ensemble, 64, self.heads, 0.65)

        self.c1 = _ParallelLinear(ensemble, 64 + 7, 32, 1.15)
        self.c2 = _ParallelLinear(ensemble, 32, 8, 0.45)

        local_dim = self.heads * 2 + fixed_dim + 8
        self.l1 = _ParallelLinear(ensemble, local_dim, 64, 1.0)
        self.l2 = _ParallelLinear(ensemble, 64, 32, 1.2)
        self.aux = _ParallelLinear(ensemble, 32, 1, 0.35)

        self.q1 = _ParallelLinear(
            ensemble, base_dim + query_dim + local_dim + 32 + 7, 128, 1.15
        )
        self.q2 = _ParallelLinear(ensemble, 128, 80, 1.3)
        self.q3 = _ParallelLinear(ensemble, 80, 40, 1.2)
        self.out = _ParallelLinear(ensemble, 40, 1, 0.16)

        self.register_buffer("classes", torch.eye(7))
        self.register_buffer(
            "decay",
            torch.tensor(
                [
                    0.25, 0.4, 0.6, 0.8, 1.0, 1.2, 1.45, 1.7,
                    2.0, 2.35, 2.75, 3.2, 0.4, 0.6, 0.8, 1.0,
                    1.25, 1.55, 1.9, 2.3, 2.8, 3.4, 4.0, 4.8,
                ]
            ).reshape(1, 1, 1, self.heads),
        )

    def forward(self, pair, labels, fixed, query, base):
        b, k, d = pair.shape
        e = self.ensemble
        h = F.silu(self.p1(pair.reshape(b * k, d)))
        h = F.dropout(h, 0.08, self.training)
        h = F.silu(self.p2(h))

        affinity = self.p3(h).reshape(e, b, k, self.heads)
        affinity = affinity - self.decay * pair[None, :, :, 0:1]

        label_input = labels.reshape(1, b * k, 7).expand(e, -1, -1)
        adjustment = self.c2(
            F.silu(self.c1(torch.cat((h, label_input), dim=-1)))
        ).reshape(e, b, k, 8)
        affinity = torch.cat(
            (affinity[..., :16], affinity[..., 16:] + adjustment),
            dim=-1,
        )

        weights = torch.exp(affinity.clamp(-15.0, 8.0))
        if self.training:
            keep = (
                torch.rand(e, b, k, 1, device=pair.device) > 0.035
            ).to(weights.dtype)
            weights = weights * keep

        lab = labels.transpose(1, 2)[None].expand(e, -1, -1, -1)
        pool = torch.bmm(
            lab.reshape(e * b, 7, k),
            weights.reshape(e * b, k, self.heads),
        ).reshape(e, b, 7, self.heads)

        logpool = torch.log(pool + 0.025)
        relative = logpool - torch.log(pool.sum(2, keepdim=True) + 0.175)

        fixed_pool = torch.bmm(labels.transpose(1, 2), fixed)
        fixed_pool = torch.log(fixed_pool + 0.025)
        fixed_pool = fixed_pool - torch.logsumexp(
            fixed_pool, dim=1, keepdim=True
        )

        strong = weights[..., 16:].square()
        concentration = torch.bmm(
            lab.reshape(e * b, 7, k),
            strong.reshape(e * b, k, 8),
        ).reshape(e, b, 7, 8)
        concentration = (
            (concentration + 0.000625).log()
            - 2.0 * (pool[..., 16:] + 0.025).log()
        )

        local = torch.cat(
            (
                logpool * 0.48,
                relative * 0.48,
                fixed_pool[None].expand(e, -1, -1, -1) * 0.55,
                concentration * 0.5,
            ),
            dim=-1,
        ).reshape(e, b * 7, -1)

        summary = F.silu(self.l1(local))
        summary = F.dropout(summary, 0.12, self.training)
        summary = F.silu(self.l2(summary))
        auxiliary = self.aux(summary).reshape(e, b, 7)

        shared = torch.cat(
            (
                base,
                query[:, None, :].expand(-1, 7, -1),
                self.classes[None].expand(b, -1, -1),
            ),
            dim=-1,
        ).reshape(1, b * 7, -1).expand(e, -1, -1)

        features = torch.cat((shared, local, summary), dim=-1)
        z = F.silu(self.q1(features))
        z = F.dropout(z, 0.20, self.training)
        z = F.silu(self.q2(z))
        z = F.dropout(z, 0.15, self.training)
        z = F.silu(self.q3(z))
        residual = self.out(z).reshape(e, b, 7)

        logits = base[None, :, :, 0] * 0.78 + residual
        if self.training:
            return logits, auxiliary
        return logits


class Classifier:
    def __init__(self):
        self.device = None
        self._graph = None

    def _initialize_constants(self):
        device = self.device
        soil_codes = [
            2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502,
            4201, 4703, 4704, 4744, 4758, 5101, 5151, 6101,
            6102, 6731, 7101, 7102, 7103, 7201, 7202, 7700,
            7701, 7702, 7709, 7710, 7745, 7746, 7755, 7756,
            7757, 7790, 8703, 8707, 8708, 8771, 8772, 8776,
        ]
        climate = torch.tensor(
            [v // 1000 for v in soil_codes], device=device
        )
        geology = torch.tensor(
            [(v // 100) % 10 for v in soil_codes], device=device
        )
        self.climate_table = F.one_hot(climate, 9).float()
        self.geology_table = F.one_hot(geology, 10).float()
        self.eye = torch.eye(7, device=device)

        self.pair_scale = torch.tensor(
            [
                25.0, 90.0, 90.0, 75.0, 22.0, 28.0,
                7.0, 7.0, 7.0, 28.0, 28.0, 35.0,
            ],
            device=device,
        )
        self.metric_scales = torch.tensor(
            [
                [34.0, 135.0, 135.0, 105.0, 35.0, 45.0,
                 14.0, 14.0, 16.0],
                [75.0, 78.0, 78.0, 320.0, 105.0, 105.0,
                 42.0, 42.0, 42.0],
                [21.0, 390.0, 390.0, 82.0, 28.0, 30.0,
                 9.0, 9.0, 10.0],
                [55.0, 190.0, 190.0, 165.0, 60.0, 70.0,
                 24.0, 24.0, 25.0],
                [105.0, 65.0, 65.0, 100.0, 55.0, 105.0,
                 35.0, 35.0, 35.0],
            ],
            device=device,
        )
        self.metric_penalties = torch.tensor(
            [
                [1.6, 28.0],
                [0.35, 35.0],
                [3.0, 22.0],
                [4.5, 32.0],
                [0.12, 36.0],
            ],
            device=device,
        )
        self.metric_multiplier = torch.tensor(
            [1.0, 1.0, 1.0, 1.55, 1.15], device=device
        )

    def _initialize_lattice(self, a):
        device = self.device
        observed = a[:, [3, 5, 9]].round().long()
        max_observed = int(observed.max().item())
        self.lattice_max = max_observed + 420
        self.lattice_radius = 300
        self.lattice_stride = 2 * self.lattice_radius + 1

        offsets = [
            (i, j)
            for i in range(1, 11)
            for j in range(i + 1)
            if i * i + j * j <= 100
        ]
        radii = torch.tensor(
            [30.0 * math.sqrt(i * i + j * j) for i, j in offsets],
            device=device,
        )
        self.lattice_radii = radii
        self.lattice_prior = (
            torch.tensor(
                [4.0 if j == 0 or i == j else 8.0 for i, j in offsets],
                device=device,
            )
            / (radii / 30.0).pow(1.25)
        )
        self.lattice_prior /= self.lattice_prior.sum()

        extent = self.lattice_max // 30 + 13
        coord = torch.arange(-extent, extent + 1, device=device)
        xx, yy = torch.meshgrid(coord, coord, indexing="ij")
        xx = xx.flatten().float()
        yy = yy.flatten().float()
        distance = 30.0 * torch.sqrt(xx.square() + yy.square())

        rounded = distance.round().long()
        truncated = distance.floor().long()
        max_bin = self.lattice_max + 1
        round_counts = torch.bincount(
            rounded[rounded < max_bin], minlength=max_bin
        )
        floor_counts = torch.bincount(
            truncated[truncated < max_bin], minlength=max_bin
        )
        round_score = (round_counts[observed] > 0).float().mean()
        floor_score = (floor_counts[observed] > 0).float().mean()
        use_round = bool((round_score >= floor_score).item())

        origin = rounded if use_round else truncated
        valid = origin <= self.lattice_max
        origin = origin[valid]
        xx = xx[valid]
        yy = yy[valid]
        counts = torch.bincount(origin, minlength=max_bin).float()
        denom = counts[origin].clamp_min(1.0)

        size = max_bin * self.lattice_stride
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        table = torch.zeros(
            (size + 1, len(offsets)), dtype=dtype, device=device
        )
        for h, (i, j) in enumerate(offsets):
            other = 30.0 * torch.sqrt((xx + i).square() + (yy + j).square())
            other = other.round().long() if use_round else other.floor().long()
            delta = other - origin
            mask = delta.abs() <= self.lattice_radius
            key = (
                origin[mask] * self.lattice_stride
                + delta[mask]
                + self.lattice_radius
            )
            p = torch.zeros(size, device=device)
            p.scatter_add_(0, key, denom[mask].reciprocal())
            table[:size, h] = p.to(dtype)

        self.lattice_table = table
        self.lattice_invalid = size
        self.lattice_counts = counts

    def _lattice_features(self, space, neighbor, diff):
        q = space[:, None, 1:4].round().long()
        r = neighbor[:, :, 1:4].round().long()
        delta = r - q
        valid = (
            (q >= 0)
            & (q <= self.lattice_max)
            & (delta.abs() <= self.lattice_radius)
        )
        key = q * self.lattice_stride + delta + self.lattice_radius
        key = torch.where(valid, key, self.lattice_invalid)
        lookup = self.lattice_table[key].float()

        radius = self.lattice_radii
        prior = self.lattice_prior
        possible = (
            delta.abs().amax(2, keepdim=True).float() <= radius + 1.0
        ).float()
        p0, p1, p2 = lookup.unbind(2)

        match0 = (p0 > 0).float()
        match1 = (p1 > 0).float()
        match2 = (p2 > 0).float()
        both = match0 * match1
        triple = both * match2
        any_two = torch.maximum(
            both, torch.maximum(match0 * match2, match1 * match2)
        )

        def support(mask):
            return (mask * prior * possible).sum(-1, keepdim=True)

        def nearest(mask):
            distance = torch.where(
                (mask * possible) > 0, radius, 420.0
            ).amin(-1, keepdim=True)
            return torch.log1p(distance / 30.0)

        scale = (2.0 * radius + 1.0).sqrt()
        evidence0 = torch.log1p(p0 * scale)
        evidence1 = torch.log1p(p1 * scale)
        evidence2 = torch.log1p(p2 * scale)

        spatial = (evidence0 + evidence1) * possible
        combined = (spatial + 0.75 * evidence2) * possible
        joint = (
            (0.08 + p0 * scale)
            * (0.08 + p1 * scale)
            * (0.15 + p2 * scale)
            * prior
            * possible
        )
        joint_sum = joint.sum(-1, keepdim=True)
        mean_radius = (
            (joint * radius).sum(-1, keepdim=True) + 0.001 * 360.0
        ) / (joint_sum + 0.001)

        elev_delta = diff[:, :, 0:1].abs()
        slope = (
            space[:, None, 8:9] + neighbor[:, :, 8:9]
        ) * (math.pi / 360.0)
        expected_vertical = torch.tan(slope) * mean_radius

        return torch.cat(
            (
                nearest(both),
                nearest(triple),
                nearest(any_two),
                nearest(match0),
                nearest(match1),
                nearest(match2),
                torch.log1p(50.0 * support(both)),
                torch.log1p(100.0 * support(triple)),
                torch.log1p(25.0 * support(any_two)),
                torch.log1p(20.0 * support(match0)),
                torch.log1p(20.0 * support(match1)),
                torch.log1p(20.0 * support(match2)),
                spatial.amax(-1, keepdim=True),
                combined.amax(-1, keepdim=True),
                torch.log1p(40.0 * joint_sum),
                torch.log1p(mean_radius / 60.0),
                torch.log1p(elev_delta / (expected_vertical + 3.0)),
                torch.log1p(
                    delta.abs().amax(2, keepdim=True).float() / 30.0
                ),
            ),
            dim=-1,
        )

    def _raw_features(self, a):
        elev, aspect, slope, water, vertical, roads, h9, h12, h3, fire = (
            a[:, i] for i in range(10)
        )
        wild = a[:, 10:14]
        soil = a[:, 14:54]
        rad = aspect * (math.pi / 180.0)
        sr = slope * (math.pi / 180.0)
        north = torch.cos(rad)
        east = torch.sin(rad)
        sx = slope * east
        sy = slope * north
        water_elev = elev - vertical
        water_dist = torch.sqrt(water.square() + vertical.square())
        climate = soil @ self.climate_table
        geology = soil @ self.geology_table
        tangent = torch.tan(sr)
        hydraulic_slope = vertical / (water + 30.0)

        numeric = torch.stack(
            (
                elev,
                slope,
                water,
                vertical,
                roads,
                h9,
                h12,
                h3,
                fire,
                north,
                east,
                sx,
                sy,
                torch.sin(sr),
                torch.cos(sr),
                water_elev,
                water_dist,
                torch.log1p(water),
                torch.log1p(roads),
                torch.log1p(fire),
                torch.asinh(vertical / 20.0),
                hydraulic_slope,
                roads - fire,
                roads + fire,
                torch.minimum(roads, fire),
                torch.maximum(roads, fire),
                h9 - h3,
                h9 + h3 - 2.0 * h12,
                torch.cos(2.0 * rad),
                torch.sin(2.0 * rad),
                water * torch.cos(sr),
                water * torch.sin(sr),
                elev + vertical,
                tangent * east,
                tangent * north,
                torch.asinh((vertical - water * tangent) / 30.0),
                torch.asinh((vertical + water * tangent) / 30.0),
                torch.log1p(water_dist),
                torch.log1p(vertical.abs()),
                torch.log1p((roads - fire).abs()),
                (roads - fire) / (roads + fire + 30.0),
                torch.sqrt(roads.square() + fire.square()),
                h9 + h12 + h3,
                torch.atan2(vertical, water + 1.0),
                water_elev + 0.5 * vertical,
                hydraulic_slope - tangent,
                hydraulic_slope + tangent,
                torch.log1p(torch.minimum(roads, fire)),
            ),
            dim=1,
        )

        categorical = torch.cat(
            (
                wild * 2.2,
                soil * 3.2,
                climate * 1.4,
                geology * 1.1,
                (water == 0).float()[:, None],
                (vertical < 0).float()[:, None],
                (h3 == 0).float()[:, None],
                (vertical == 0).float()[:, None],
                (slope <= 2).float()[:, None],
                (roads < fire).float()[:, None],
            ),
            dim=1,
        )

        u = torch.stack(
            (
                elev, water, vertical, roads, fire, water_elev,
                sx, sy, slope, water_dist,
            ),
            dim=1,
        )

        space = torch.stack(
            (
                elev, roads, fire, water, vertical, water_elev,
                sx, sy, slope, h9, h12, h3,
                soil.argmax(1).float(),
                wild.argmax(1).float(),
                climate.argmax(1).float(),
                geology.argmax(1).float(),
            ),
            dim=1,
        )
        return numeric, categorical, u, space

    def _features(self, a):
        numeric, categorical, u, space = self._raw_features(a)
        z = ((numeric - self.mean) / self.std).clamp(-5.0, 5.0)
        x = torch.cat((z, categorical), dim=1)
        u = ((u - self.u_mean) / self.u_std).clamp(-6.0, 6.0)
        query = torch.cat(
            (
                z[:, :13],
                z[:, 15:18],
                z[:, 20:22],
                a[:, 10:14],
                categorical[:, 44:53] * 0.65,
                categorical[:, 53:63] * 0.65,
                categorical[:, 63:66],
            ),
            dim=1,
        )
        return x, u, space, query

    def _train_base(self, x, u, y, keep_models=False, val=None):
        n = len(y)
        quantiles = torch.linspace(0.025, 0.975, 16, device=self.device)
        knots = torch.quantile(u, quantiles, dim=0).T.contiguous().cpu()
        model = _BaseNet(x.shape[1], knots).to(self.device)

        encoding = model.encoding_parameters()
        encoding_ids = {id(p) for p in encoding}
        ordinary = [
            p for p in model.parameters() if id(p) not in encoding_ids
        ]
        opt = torch.optim.AdamW(
            [
                {"params": ordinary, "lr": 0.003},
                {"params": encoding, "lr": 0.005},
            ],
            weight_decay=0.008,
            fused=self.device.type == "cuda",
        )

        epochs = 100
        snapshots = []
        val_predictions = []
        batch_size = 256

        for epoch in range(epochs):
            model.train()
            if epoch < 5:
                factor = 0.25 + 0.75 * (epoch + 1) / 5.0
            else:
                phase = (epoch - 5) / (epochs - 6)
                factor = 0.045 + 0.955 * (
                    0.5 + 0.5 * math.cos(math.pi * phase)
                )
            opt.param_groups[0]["lr"] = 0.003 * factor
            opt.param_groups[1]["lr"] = 0.005 * factor

            perm = torch.randperm(n, device=self.device)
            for idx in perm.split(batch_size):
                if len(idx) < 2:
                    continue
                opt.zero_grad(set_to_none=True)
                logits = model(x[idx], u[idx])
                target = y[idx][None].expand(model.ensemble, -1)
                loss = F.cross_entropy(
                    logits.flatten(0, 1),
                    target.reshape(-1),
                    label_smoothing=0.010,
                )
                loss.backward()
                opt.step()

            if epoch in (57, 99):
                model.eval()
                if val is not None:
                    vx, vu = val
                    with torch.no_grad():
                        pred = torch.cat(
                            [
                                model(vx[i:i + 512], vu[i:i + 512])
                                for i in range(0, len(vx), 512)
                            ],
                            dim=1,
                        )
                        val_predictions.append(pred)
                if keep_models:
                    if epoch == 99:
                        saved = model
                    else:
                        saved = _BaseNet(x.shape[1], knots).to(self.device)
                        saved.load_state_dict(model.state_dict())
                    saved.eval()
                    saved.requires_grad_(False)
                    snapshots.append(saved)

        if keep_models:
            return snapshots
        return self._base_statistics(val_predictions)

    def _base_statistics(self, predictions):
        grouped = []
        for logits in predictions:
            e, b, c = logits.shape
            p = F.softmax(logits, dim=-1)
            grouped.append(p.reshape(6, e // 6, b, c).mean(1))

        groups = torch.cat(grouped, dim=0)
        all_p = torch.cat(
            [F.softmax(z, dim=-1) for z in predictions], dim=0
        )
        p = groups.mean(0)
        logp = p.clamp_min(1e-7).log()
        centered = logp - logp.amax(1, keepdim=True)
        group_log = groups.clamp_min(1e-7).log()
        group_log = group_log - group_log.amax(2, keepdim=True)

        vote = self.eye[all_p.argmax(2)].mean(0)
        spread = all_p.std(0, unbiased=False)
        geometric = torch.stack(
            [F.log_softmax(z, dim=-1).mean(0) for z in predictions]
        ).mean(0)
        geometric = geometric - geometric.amax(1, keepdim=True)

        entropy = -(p * logp).sum(1, keepdim=True)
        top = p.topk(2, dim=1).values
        margin = top[:, 0:1] - top[:, 1:2]
        disagreement = groups.std(0, unbiased=False)
        early = grouped[0].mean(0)
        late = grouped[-1].mean(0)

        return torch.cat(
            (
                centered[:, :, None],
                p[:, :, None],
                vote[:, :, None],
                spread[:, :, None],
                geometric[:, :, None].clamp_min(-15.0) * 0.5,
                group_log.permute(1, 2, 0).clamp_min(-12.0) * 0.5,
                entropy[:, None].expand(-1, 7, -1),
                margin[:, None].expand(-1, 7, -1),
                disagreement[:, :, None],
                (late - early)[:, :, None],
                groups.amax(0)[:, :, None],
                groups.amin(0)[:, :, None],
            ),
            dim=2,
        )

    def _find_indices(self, space, reference, k, exclude=None):
        ref, _, scaled_ref, _ = reference
        soil_diff = (space[:, 12:13] != ref[None, :, 12]).float()
        wild_diff = (space[:, 13:14] != ref[None, :, 13]).float()

        best = None
        for i in range(len(scaled_ref)):
            q = space[:, :9] / self.metric_scales[i]
            d = torch.cdist(
                q,
                scaled_ref[i],
                p=2.0,
                compute_mode="donot_use_mm_for_euclid_dist",
            ).square()
            d = (
                d
                + self.metric_penalties[i, 0] * soil_diff
                + self.metric_penalties[i, 1] * wild_diff
            ) * self.metric_multiplier[i].square()
            best = d if best is None else torch.minimum(best, d)

        if exclude is not None:
            best.scatter_(1, exclude[:, None], float("inf"))

        return torch.topk(best, k, dim=1, largest=False, sorted=True)

    @torch.no_grad()
    def _prepare_reference(self, space, y):
        labels = self.eye[y]
        scaled = tuple(
            (space[:, :9] / self.metric_scales[i]).contiguous()
            for i in range(len(self.metric_scales))
        )
        reference = (space, labels, scaled, None)
        context = []
        for start in range(0, len(space), 256):
            stop = min(len(space), start + 256)
            own = torch.arange(start, stop, device=self.device)
            ds, idx = self._find_indices(
                space[start:stop], reference, 32, exclude=own
            )
            dist = torch.sqrt(ds + 1e-6)
            same = (y[idx] == y[start:stop, None]).float()
            near = torch.exp(-1.8 * dist)
            far = torch.exp(-0.55 * dist)
            near_total = near.sum(1)
            far_total = far.sum(1)
            same_near = (near * same).sum(1)
            same_far = (far * same).sum(1)
            closest_same = torch.where(
                same > 0, dist, 12.0
            ).amin(1)
            closest_other = torch.where(
                same == 0, dist, 12.0
            ).amin(1)
            context.append(
                torch.stack(
                    (
                        torch.log1p(dist[:, 0]),
                        torch.log1p(dist[:, 3]),
                        torch.log1p(dist[:, 15]),
                        torch.log1p(near_total),
                        torch.log1p(far_total),
                        (same_near + 0.05) / (near_total + 0.1),
                        (same_far + 0.1) / (far_total + 0.2),
                        same[:, :5].mean(1),
                        same[:, :16].mean(1),
                        torch.log1p(closest_same),
                        torch.log1p(closest_other),
                        torch.log1p(same_near),
                        torch.log1p(near_total - same_near),
                    ),
                    dim=1,
                )
            )
        return space, labels, scaled, torch.cat(context, dim=0)

    def _neighbors(self, space, reference):
        ref, ref_labels, _, ref_context = reference
        best, idx = self._find_indices(space, reference, self.k_neighbors)
        neighbor = ref[idx]
        labels = ref_labels[idx]
        diff = space[:, None, :12] - neighbor[:, :, :12]
        normalized = diff / self.pair_scale
        absolute = normalized.abs()
        logabs = torch.log1p(absolute)
        signed = torch.asinh(normalized)

        same = (
            space[:, None, 12:16] == neighbor[:, :, 12:16]
        ).float()

        metric_dist = []
        for i in range(len(self.metric_scales)):
            z = diff[:, :, :9] / self.metric_scales[i]
            di = z.square().sum(2)
            di = (
                di
                + self.metric_penalties[i, 0] * (1.0 - same[:, :, 0])
                + self.metric_penalties[i, 1] * (1.0 - same[:, :, 1])
            )
            metric_dist.append(torch.sqrt(di + 1e-6))
        distances = torch.stack(metric_dist, dim=2)
        min_dist = torch.sqrt(best + 1e-6)
        geographical = torch.sqrt(
            normalized[:, :, 1].square()
            + normalized[:, :, 2].square()
            + 1e-6
        )
        terrain = torch.sqrt(
            normalized[:, :, 6].square()
            + normalized[:, :, 7].square()
            + 1e-6
        )
        horizontal = diff[:, :, 1:4].abs().amax(2, keepdim=True)
        slope_mean = (
            space[:, None, 8:9] + neighbor[:, :, 8:9]
        ) * (math.pi / 360.0)
        vertical_estimate = horizontal * torch.tan(slope_mean)
        elevation = diff[:, :, 0:1].abs()
        hydro_elevation = diff[:, :, 5:6].abs()
        context = ref_context[idx]
        lattice = self._lattice_features(space, neighbor, diff)

        pair = torch.cat(
            (
                min_dist[:, :, None],
                torch.log1p(distances),
                logabs,
                signed * 0.45,
                same,
                torch.log1p(geographical)[:, :, None],
                torch.log1p(terrain)[:, :, None],
                (diff[:, :, 3:4] == 0).float(),
                (diff[:, :, 5:6] == 0).float(),
                (neighbor[:, :, 3:4] == 0).float(),
                (space[:, None, 3:4] == 0).float().expand(
                    -1, self.k_neighbors, -1
                ),
                (diff[:, :, 0:1] == 0).float(),
                (diff[:, :, 1:3] == 0).float(),
                torch.log1p(elevation / (vertical_estimate + 4.0)),
                torch.log1p(hydro_elevation / (horizontal + 10.0)),
                torch.log1p(horizontal / 60.0),
                torch.log1p(
                    (diff[:, :, 1:2].abs() - diff[:, :, 2:3].abs()).abs()
                    / 30.0
                ),
                (signed[:, :, 0:1] * signed[:, :, 4:5]).clamp(-6, 6) * 0.3,
                (signed[:, :, 1:2] * signed[:, :, 2:3]).clamp(-6, 6) * 0.3,
                context,
                torch.log1p(min_dist[:, :, None]) - context[:, :, 0:1],
                torch.log1p(min_dist[:, :, None]) - context[:, :, 1:2],
                lattice,
            ),
            dim=2,
        )

        fixed = torch.cat(
            (
                torch.exp(-distances * 0.65),
                torch.exp(-distances * 1.7),
                torch.exp(-min_dist[:, :, None] * 3.0),
                torch.exp(-min_dist[:, :, None] * 0.30),
                torch.exp(-min_dist[:, :, None] * 1.1)
                * (0.2 + context[:, :, 5:6]),
                torch.exp(-min_dist[:, :, None] * 1.7)
                * (0.1 + same[:, :, 0:1]),
                torch.exp(-min_dist[:, :, None] * 1.45)
                * (0.15 + lattice[:, :, 6:7]),
                torch.exp(-min_dist[:, :, None] * 1.45)
                * (0.15 + lattice[:, :, 7:8]),
            ),
            dim=2,
        )
        return pair, labels, fixed

    @torch.no_grad()
    def _build_neighbor_data(self, space, reference):
        parts = [
            self._neighbors(space[i:i + 160], reference)
            for i in range(0, len(space), 160)
        ]
        return tuple(
            torch.cat([part[j] for part in parts], dim=0)
            for j in range(3)
        )

    def _train_local(self, pair, labels, fixed, query, base, y):
        dimensions = (
            pair.shape[-1], query.shape[-1], base.shape[-1], fixed.shape[-1]
        )
        model = _LocalNet(*dimensions).to(self.device)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=0.0019,
            weight_decay=0.028,
            fused=self.device.type == "cuda",
        )

        n = len(y)
        epochs = 40
        snapshots = []
        for epoch in range(epochs):
            if epoch < 3:
                factor = (epoch + 1) / 3.0
            else:
                factor = 0.07 + 0.93 * (
                    0.5 + 0.5 * math.cos(
                        math.pi * (epoch - 3) / (epochs - 4)
                    )
                )
            opt.param_groups[0]["lr"] = 0.0019 * factor
            model.train()
            perm = torch.randperm(n, device=self.device)
            for idx in perm.split(160):
                opt.zero_grad(set_to_none=True)
                logits, auxiliary = model(
                    pair[idx], labels[idx], fixed[idx], query[idx], base[idx]
                )
                target = y[idx][None].expand(model.ensemble, -1).reshape(-1)
                loss = F.cross_entropy(
                    logits.flatten(0, 1),
                    target,
                    label_smoothing=0.003,
                )
                loss = loss + 0.105 * F.cross_entropy(
                    auxiliary.flatten(0, 1),
                    target,
                    label_smoothing=0.01,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

            if epoch in (24, 39):
                if epoch == 39:
                    saved = model
                else:
                    saved = _LocalNet(*dimensions).to(self.device)
                    saved.load_state_dict(model.state_dict())
                saved.eval()
                saved.requires_grad_(False)
                snapshots.append(saved)

        return snapshots

    def _cross_fit(self, x, u, space, query, y, n_folds):
        n = len(y)
        folds = torch.empty(n, dtype=torch.long, device=self.device)
        for c in range(7):
            idx = torch.where(y == c)[0]
            idx = idx[torch.randperm(len(idx), device=self.device)]
            folds[idx] = torch.arange(
                len(idx), device=self.device
            ) % n_folds

        oof_base = None
        oof_pair = None
        oof_labels = None
        oof_fixed = None

        for fold in range(n_folds):
            tr = torch.where(folds != fold)[0]
            va = torch.where(folds == fold)[0]
            prediction = self._train_base(
                x[tr], u[tr], y[tr], val=(x[va], u[va])
            )
            with torch.no_grad():
                reference = self._prepare_reference(space[tr], y[tr])
                pair, labels, fixed = self._build_neighbor_data(
                    space[va], reference
                )
                if oof_base is None:
                    oof_base = prediction.new_empty(
                        (n,) + prediction.shape[1:]
                    )
                    oof_pair = pair.new_empty((n,) + pair.shape[1:])
                    oof_labels = labels.new_empty((n,) + labels.shape[1:])
                    oof_fixed = fixed.new_empty((n,) + fixed.shape[1:])

                oof_base[va] = prediction
                oof_pair[va] = pair
                oof_labels[va] = labels
                oof_fixed[va] = fixed
                del reference, pair, labels, fixed, prediction

        return self._train_local(
            oof_pair, oof_labels, oof_fixed, query, oof_base, y
        )

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._graph = None
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self._initialize_constants()
        a = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32),
            device=self.device,
        )
        y = torch.as_tensor(
            np.ascontiguousarray(y_train, dtype=np.int64),
            device=self.device,
        )

        self.k_neighbors = 80
        self._initialize_lattice(a)
        numeric, _, raw_u, _ = self._raw_features(a)
        self.mean = numeric.mean(0)
        self.std = numeric.std(0).clamp_min(1e-5)
        self.u_mean = raw_u.mean(0)
        self.u_std = raw_u.std(0).clamp_min(1e-5)
        x, u, space, query = self._features(a)

        self.locals = []
        self.models = []
        for n_folds in (7, 8):
            self.locals.append(
                self._cross_fit(x, u, space, query, y, n_folds)
            )
            self.models.append(
                self._train_base(x, u, y, keep_models=True)
            )

        self.reference = self._prepare_reference(space, y)
        if self.device.type == "cuda":
            self._capture_inference(a[:1])
        return self

    @torch.no_grad()
    def _infer(self, a):
        x, u, space, query = self._features(a)
        pair, labels, fixed = self._neighbors(space, self.reference)
        probabilities = []

        for models, locals_ in zip(self.models, self.locals):
            predictions = [model(x, u) for model in models]
            base = self._base_statistics(predictions)

            early_logits = locals_[0](pair, labels, fixed, query, base)
            late_logits = locals_[1](pair, labels, fixed, query, base)

            early_prob = F.softmax(early_logits, dim=-1).mean(0)
            late_prob = F.softmax(late_logits, dim=-1).mean(0)
            local_prob = 0.36 * early_prob + 0.64 * late_prob
            base_prob = base[:, :, 1]
            probabilities.append(0.935 * local_prob + 0.065 * base_prob)

        return torch.stack(probabilities, dim=0).mean(0).argmax(1)

    @torch.no_grad()
    def _capture_inference(self, example):
        self._input = example.clone().contiguous()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(5):
                self._infer(self._input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._output = self._infer(self._input)

    @torch.no_grad()
    def predict(self, X):
        a = np.asarray(X, dtype=np.float32)
        if a.ndim == 1:
            a = a.reshape(1, -1)
        if len(a) == 0:
            return np.empty(0, dtype=np.int64)

        a = torch.as_tensor(np.ascontiguousarray(a), device=self.device)
        result = torch.empty(len(a), dtype=torch.long, device=self.device)
        if self._graph is not None:
            for i in range(len(a)):
                self._input.copy_(a[i:i + 1])
                self._graph.replay()
                result[i:i + 1].copy_(self._output)
        else:
            for i in range(len(a)):
                result[i:i + 1] = self._infer(a[i:i + 1])
        return result.cpu().numpy()
