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

        self.knots = nn.Parameter(
            knots.unsqueeze(0).repeat(g, 1, 1)
            + 0.022 * torch.randn(g, d, k)
        )
        self.sharpness = nn.Parameter(
            torch.empty(g, d, k).uniform_(1.1, 2.65)
        )

        scales = torch.tensor(
            [
                [3.0, 2.0, 2.0, 5.0, 5.0, 3.0, 1.5, 1.5, 1.5, 2.0],
                [9.0, 5.0, 4.0, 21.0, 21.0, 8.0, 3.0, 3.0, 3.0, 4.0],
                [14.0, 3.5, 3.0, 35.0, 35.0, 12.0, 1.5, 1.5, 1.5, 3.0],
            ]
        )
        scales = scales.repeat_interleave(g, dim=0)
        self.freq = nn.Parameter(
            torch.randn(3 * g, d, k)
            * scales[:, :, None]
            * torch.empty(3 * g, 1, 1).uniform_(0.72, 1.28)
        )
        self.phase = nn.Parameter(
            torch.rand(3 * g, d, k) * (2.0 * math.pi)
        )

        spatial_scales = torch.tensor(
            [
                [5.0, 1.0, 1.0, 14.0, 14.0, 3.0, 0.45, 0.45, 0.45, 0.8],
                [8.0, 0.55, 0.35, 24.0, 24.0, 4.0, 0.20, 0.20, 0.15, 0.4],
            ]
        ).repeat_interleave(g, dim=0)
        spatial = torch.randn(2 * g, d, d * k)
        spatial = spatial * spatial_scales[:, :, None]
        spatial = spatial * torch.exp(
            torch.empty(2 * g, 1, d * k).uniform_(-1.8, 0.62)
        )
        self.spatial = nn.Parameter(spatial)
        self.spatial_phase = nn.Parameter(
            torch.rand(2 * g, 1, d * k) * (2.0 * math.pi)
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

    def forward(self, x, u):
        g = self.group
        b = x.shape[0]
        v = u[None, :, :, None]

        piece = torch.tanh(
            (v - self.knots[:, None]) * self.sharpness.exp()[:, None]
        ).reshape(g, b, -1)
        periodic = torch.sin(
            v * self.freq[:, None] + self.phase[:, None]
        ).reshape(3 * g, b, -1)
        spatial = torch.sin(
            torch.bmm(u[None].expand(2 * g, -1, -1), self.spatial)
            + self.spatial_phase
        )
        extra = torch.cat(
            (piece * 0.52, periodic * 0.68, spatial * 0.64), dim=0
        )
        h = torch.cat(
            (x.unsqueeze(0).expand(self.ensemble, -1, -1), extra), dim=-1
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
        self, pair_dim, query_dim, base_dim, fixed_dim, ensemble=12
    ):
        super().__init__()
        self.ensemble = ensemble
        self.heads = 24

        self.p1 = _ParallelLinear(ensemble, pair_dim, 96, 1.3)
        self.p2 = _ParallelLinear(ensemble, 96, 64, 1.3)
        self.p3 = _ParallelLinear(ensemble, 64, self.heads, 0.65)
        self.context = _ParallelLinear(ensemble, query_dim, 64, 0.50)
        self.label_context = _ParallelLinear(ensemble, 7, 64, 0.38)

        self.q1 = _ParallelLinear(
            ensemble,
            base_dim + query_dim + self.heads * 2 + fixed_dim + 7,
            128,
            1.3,
        )
        self.q2 = _ParallelLinear(ensemble, 128, 96, 1.3)
        self.q3 = _ParallelLinear(ensemble, 96, 48, 1.2)
        self.out = _ParallelLinear(ensemble, 48, 1, 0.18)

        self.register_buffer("classes", torch.eye(7))
        self.register_buffer(
            "decay",
            torch.exp(
                torch.linspace(math.log(0.28), math.log(3.6), self.heads)
            ).reshape(1, 1, 1, self.heads),
        )
        self.register_buffer(
            "context_mask",
            (torch.arange(ensemble) % 3 != 0).float().view(ensemble, 1, 1, 1),
        )
        self.register_buffer(
            "label_mask",
            (torch.arange(ensemble) % 3 == 2).float().view(ensemble, 1, 1, 1),
        )
        self.register_buffer(
            "prior",
            torch.linspace(0.62, 0.98, ensemble).reshape(ensemble, 1, 1),
        )

    def forward(self, pair, labels, fixed, query, base):
        b, k, d = pair.shape
        e = self.ensemble

        h = F.silu(self.p1(pair.reshape(b * k, d)))
        h = F.dropout(h, 0.075, self.training)
        h = self.p2(h).reshape(e, b, k, 64)
        qc = self.context(query).unsqueeze(2)
        lc = self.label_context(labels.reshape(b * k, 7)).reshape(e, b, k, 64)
        h = F.silu(
            h + qc * self.context_mask + lc * self.label_mask
        )
        affinity = self.p3(h.reshape(e, b * k, 64))
        affinity = affinity.reshape(e, b, k, self.heads)
        affinity = affinity - self.decay * pair[None, :, :, 0:1]
        weights = torch.exp(affinity.clamp(-15.0, 8.0))

        if self.training:
            drop_rate = torch.rand(
                e, b, 1, 1, device=weights.device
            ) * 0.16
            mask = (
                torch.rand(e, b, k, 1, device=weights.device) >= drop_rate
            ).to(weights.dtype)
            weights = weights * mask

        lab = labels.transpose(1, 2).unsqueeze(0).expand(e, -1, -1, -1)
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

        shared = torch.cat(
            (
                base,
                query[:, None, :].expand(-1, 7, -1),
                fixed_pool * 0.65,
                self.classes[None].expand(b, -1, -1),
            ),
            dim=-1,
        )

        features = torch.cat(
            (
                shared.unsqueeze(0).expand(e, -1, -1, -1),
                logpool * 0.45,
                relative * 0.5,
            ),
            dim=-1,
        ).reshape(e, b * 7, -1)

        z = F.silu(self.q1(features))
        z = F.dropout(z, 0.20, self.training)
        z = F.silu(self.q2(z))
        z = F.dropout(z, 0.17, self.training)
        z = F.silu(self.q3(z))
        residual = self.out(z).reshape(e, b, 7)
        return base[None, :, :, 0] * self.prior + residual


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
        climate = torch.tensor([v // 1000 for v in soil_codes], device=device)
        geology = torch.tensor(
            [(v // 100) % 10 for v in soil_codes], device=device
        )
        self.climate_table = F.one_hot(climate, 9).float()
        self.geology_table = F.one_hot(geology, 10).float()
        self.eye = torch.eye(7, device=device)

        self.pair_scale = torch.tensor(
            [25.0, 90.0, 90.0, 75.0, 22.0, 28.0,
             7.0, 7.0, 7.0, 28.0, 28.0, 35.0],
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
                [42.0, 92.0, 92.0, 145.0, 56.0, 19.0,
                 21.0, 21.0, 25.0],
            ],
            device=device,
        )
        self.metric_penalties = torch.tensor(
            [[1.6, 28.0], [0.35, 35.0], [3.0, 22.0], [0.9, 30.0]],
            device=device,
        )
        self.rank_weights = torch.arange(
            1, self.k_neighbors + 1, dtype=torch.float32, device=device
        )
        self._build_grid_table()

    def _build_grid_table(self):
        radius = 10
        max_distance = 8000
        offsets = [
            (i, j)
            for i in range(1, radius + 1)
            for j in range(i + 1)
            if i * i + j * j <= radius * radius
        ]
        m = len(offsets)
        offsets = np.asarray(offsets, dtype=np.int32)
        dx = offsets[:, 0]
        dy = offsets[:, 1]
        lengths = np.sqrt(dx.astype(np.float64) ** 2 + dy ** 2)
        multiplicity = np.where((dy == 0) | (dx == dy), 4.0, 8.0)

        ox = np.stack((dx, dx, -dx, -dx, dy, dy, -dy, -dy), axis=1)
        oy = np.stack((dy, -dy, dy, -dy, dx, -dx, dx, -dx), axis=1)

        limit = max_distance // 30 + 2
        gx, gy = np.tril_indices(limit + 1)
        r = np.rint(30.0 * np.sqrt(gx * gx + gy * gy)).astype(np.int32)
        valid = r <= max_distance
        gx = gx[valid].astype(np.int32)
        gy = gy[valid].astype(np.int32)
        r = r[valid]
        order = np.argsort(r)
        gx, gy, r = gx[order], gy[order], r[order]
        boundaries = np.searchsorted(r, np.arange(max_distance + 2))
        delta_limit = 30 * radius
        table = np.zeros(
            (max_distance + 1, delta_limit + 1, m), dtype=np.float16
        )
        col = np.arange(m, dtype=np.int32)[None, :, None]

        for value in range(max_distance + 1):
            left, right = boundaries[value], boundaries[value + 1]
            if left == right:
                continue
            ax = gx[left:right, None, None] + ox[None]
            ay = gy[left:right, None, None] + oy[None]
            new_r = np.rint(
                30.0 * np.sqrt(ax * ax + ay * ay)
            ).astype(np.int32)
            delta = new_r - value
            valid = (delta >= 0) & (delta <= delta_limit)
            index = (delta * m + col)[valid]
            counts = np.bincount(
                index, minlength=(delta_limit + 1) * m
            ).reshape(delta_limit + 1, m)
            table[value] = counts.astype(np.float32) / (8.0 * (right - left))

        self.grid_table = torch.from_numpy(table).to(self.device)
        self.grid_max = max_distance
        self.grid_delta = delta_limit
        prior = multiplicity * np.exp(-lengths / 3.5)
        prior /= prior.sum()
        self.grid_prior = torch.tensor(
            prior, dtype=torch.float32, device=self.device
        )
        self.grid_length = torch.tensor(
            lengths, dtype=torch.float32, device=self.device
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

        numeric = torch.stack(
            (
                elev, slope, water, vertical, roads, h9, h12, h3, fire,
                north, east, sx, sy, torch.sin(sr), torch.cos(sr),
                water_elev, water_dist, torch.log1p(water),
                torch.log1p(roads), torch.log1p(fire),
                torch.asinh(vertical / 20.0),
                vertical / (water + 30.0),
                roads - fire, roads + fire,
                torch.minimum(roads, fire), torch.maximum(roads, fire),
                h9 - h3, h9 + h3 - 2.0 * h12,
                torch.cos(2.0 * rad), torch.sin(2.0 * rad),
                water * torch.cos(sr), water * torch.sin(sr),
                elev + vertical,
                torch.log1p(water_dist),
                torch.sqrt(roads.square() + fire.square()),
                torch.abs(roads - fire),
                torch.atan2(vertical, water + 1.0),
                water * north, water * east,
                torch.minimum(water, roads),
                torch.minimum(water, fire),
                h9 + h12 + h3,
                torch.tan(sr.clamp(max=1.4)),
                water * torch.tan(sr.clamp(max=1.4)) - vertical,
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
                soil.argmax(1).float(), wild.argmax(1).float(),
                climate.argmax(1).float(), geology.argmax(1).float(),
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
            ),
            dim=1,
        )
        return x, u, space, query

    @staticmethod
    def _schedule(epoch, epochs, warmup, floor):
        if epoch < warmup:
            return 0.2 + 0.8 * (epoch + 1) / warmup
        phase = (epoch - warmup) / (epochs - warmup - 1)
        return floor + (1.0 - floor) * (
            0.5 + 0.5 * math.cos(math.pi * phase)
        )

    def _train_base(self, x, u, y, keep_models=False, val=None):
        n = len(y)
        quantiles = torch.linspace(0.02, 0.98, 16, device=self.device)
        knots = torch.quantile(u, quantiles, dim=0).T.contiguous().cpu()
        model = _BaseNet(x.shape[1], knots).to(self.device)

        frequency_params = [
            model.knots, model.sharpness, model.freq, model.phase,
            model.spatial, model.spatial_phase,
        ]
        frequency_ids = {id(p) for p in frequency_params}
        other_params = [
            p for p in model.parameters() if id(p) not in frequency_ids
        ]
        opt = torch.optim.AdamW(
            [
                {"params": other_params, "lr": 0.003},
                {"params": frequency_params, "lr": 0.005},
            ],
            weight_decay=0.008,
            fused=self.device.type == "cuda",
        )

        epochs = 108
        snapshots = []
        val_predictions = []

        for epoch in range(epochs):
            model.train()
            factor = self._schedule(epoch, epochs, 5, 0.04)
            opt.param_groups[0]["lr"] = 0.003 * factor
            opt.param_groups[1]["lr"] = 0.005 * factor

            perm = torch.randperm(n, device=self.device)
            for idx in perm.split(256):
                if len(idx) < 2:
                    continue
                opt.zero_grad(set_to_none=True)
                logits = model(x[idx], u[idx])
                target = y[idx][None].expand(model.ensemble, -1)
                loss = F.cross_entropy(
                    logits.flatten(0, 1),
                    target.reshape(-1),
                    label_smoothing=0.01,
                )
                loss.backward()
                opt.step()

            if epoch in (62, 107):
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
                    if epoch == 107:
                        saved = model
                    else:
                        saved = _BaseNet(x.shape[1], knots).to(self.device)
                        saved.load_state_dict(model.state_dict())
                    saved.eval()
                    saved.requires_grad_(False)
                    snapshots.append(saved)

        if keep_models:
            return snapshots
        return val_predictions

    def _base_statistics(self, predictions):
        grouped = []
        probs = []
        for logits in predictions:
            e, b, c = logits.shape
            p = F.softmax(logits, dim=-1)
            grouped.append(p.reshape(6, e // 6, b, c).mean(1))
            probs.append(p)

        groups = torch.stack(grouped, dim=0)
        groups = groups.reshape(-1, 2, 6, b, c).mean(0).flatten(0, 1)
        all_p = torch.cat(probs, dim=0)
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
            ),
            dim=2,
        )

    def _prepare_reference(self, space, y):
        return (
            space,
            self.eye[y],
            tuple(
                (space[:, :9] / self.metric_scales[i]).contiguous()
                for i in range(len(self.metric_scales))
            ),
        )

    def _grid_features(self, space, neighbor):
        q = space[:, None, 1:4]
        r = neighbor[:, :, 1:4]
        small = torch.minimum(q, r).long()
        delta = (q - r).abs().long()
        valid = (
            (small <= self.grid_max)
            & (small >= 0)
            & (delta <= self.grid_delta)
        )
        table = self.grid_table[
            small.clamp(0, self.grid_max),
            delta.clamp(0, self.grid_delta),
        ].float()
        table = table * valid[:, :, :, None]
        prior = self.grid_prior
        length = self.grid_length
        a, b, c = table.unbind(2)
        result = []

        for p in (a, b, c):
            mass = (p * prior).sum(-1)
            near = (p * prior * torch.exp(-length / 1.65)).sum(-1)
            result.extend(
                (
                    torch.log1p(150.0 * mass),
                    torch.log1p(600.0 * near),
                )
            )

        for p in (a * b, a * c, b * c):
            mass = (p * prior).sum(-1)
            near = (p * prior * torch.exp(-length / 2.0)).sum(-1)
            result.extend(
                (
                    torch.log1p(25000.0 * mass),
                    torch.log1p(80000.0 * near),
                )
            )

        joint = a * b * c
        result.append(torch.log1p(2500000.0 * (joint * prior).sum(-1)))

        common = ((a > 0) & (b > 0)).float()
        possible = torch.where(
            common > 0, length, torch.full_like(common, 12.0)
        ).amin(-1)
        result.append(possible / 10.0)
        result.append((possible <= 2.0).float())
        result.append((possible <= 5.0).float())
        return torch.stack(result, dim=-1)

    def _neighbor_context(self, neighbor, labels, distances):
        b, k, _ = neighbor.shape
        anchors = min(48, k)
        same_label = torch.bmm(
            labels, labels[:, :anchors].transpose(1, 2)
        )
        same_soil = (
            neighbor[:, :, None, 12] == neighbor[:, None, :anchors, 12]
        ).float()
        same_wild = (
            neighbor[:, :, None, 13] == neighbor[:, None, :anchors, 13]
        ).float()

        row = torch.arange(k, device=self.device)
        col = torch.arange(anchors, device=self.device)
        offdiag = (row[:, None] != col[None, :]).float()[None]
        result = []

        for i in (0, 1):
            v = neighbor[:, :, :9] / self.metric_scales[i]
            d = torch.cdist(
                v.contiguous(),
                v[:, :anchors].contiguous(),
                p=2.0,
                compute_mode="donot_use_mm_for_euclid_dist",
            ).square()
            d = (
                d
                + self.metric_penalties[i, 0] * (1.0 - same_soil)
                + self.metric_penalties[i, 1] * (1.0 - same_wild)
            )
            d = torch.sqrt(d + 1e-6)
            for rate in (0.85, 2.35):
                weight = torch.exp(-rate * d) * offdiag
                total = weight.sum(-1)
                agree = (weight * same_label).sum(-1)
                result.extend(
                    (
                        torch.log1p(total) * 0.5,
                        (agree + 0.04) / (total + 0.08),
                    )
                )

            closest_same = (
                d + 30.0 * (1.0 - offdiag * same_label)
            ).amin(-1).clamp_max(8.0)
            closest_other = (
                d + 30.0 * (1.0 - offdiag * (1.0 - same_label))
            ).amin(-1).clamp_max(8.0)
            query_d = distances[:, :, i]
            result.extend(
                (
                    torch.log1p(closest_same),
                    torch.log1p(closest_other),
                    torch.log((query_d + 0.15) / (closest_same + 0.15)),
                    torch.log((query_d + 0.15) / (closest_other + 0.15)),
                )
            )

        return torch.stack(result, dim=-1)

    def _neighbors(self, space, reference, exclude=None):
        ref, ref_labels, scaled_ref = reference
        qsoil = space[:, 12:13]
        qwild = space[:, 13:14]
        soil_diff = (qsoil != ref[None, :, 12]).float()
        wild_diff = (qwild != ref[None, :, 13]).float()

        best = None
        for i in range(len(self.metric_scales)):
            q = space[:, :9] / self.metric_scales[i]
            d = torch.cdist(
                q.contiguous(),
                scaled_ref[i],
                p=2.0,
                compute_mode="donot_use_mm_for_euclid_dist",
            ).square()
            d = (
                d
                + self.metric_penalties[i, 0] * soil_diff
                + self.metric_penalties[i, 1] * wild_diff
            )
            best = d if best is None else torch.minimum(best, d)

        if exclude is not None:
            best.scatter_(1, exclude[:, None], float("inf"))

        best, idx = torch.topk(
            best, self.k_neighbors, dim=1, largest=False, sorted=True
        )
        neighbor = ref[idx]
        labels = ref_labels[idx]
        diff = space[:, None, :12] - neighbor[:, :, :12]
        normalized = diff / self.pair_scale
        absolute = normalized.abs()
        logabs = torch.log1p(absolute)
        signed = torch.asinh(normalized)

        same = (space[:, None, 12:16] == neighbor[:, :, 12:16]).float()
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

        spatial_lower = diff[:, :, 1:4].abs().amax(2)
        slope_mean = (
            space[:, None, 8] + neighbor[:, :, 8]
        ) * (math.pi / 360.0)
        expected_height = spatial_lower * torch.tan(slope_mean.clamp(max=1.35))
        vertical_excess = (
            diff[:, :, 0].abs() - expected_height
        ).clamp_min(0.0)
        aspect_dot = (
            space[:, None, 6:8] * neighbor[:, :, 6:8]
        ).sum(2) / (
            space[:, None, 8] * neighbor[:, :, 8] + 1.0
        )
        height_ratio = diff[:, :, 0].abs() / (spatial_lower + 30.0)

        grid = self._grid_features(space, neighbor)
        context = self._neighbor_context(neighbor, labels, distances)

        rank = self.rank_weights[None, :].expand(len(space), -1)
        rel_dist = min_dist / (min_dist[:, :1] + 0.15)

        extras = torch.stack(
            (
                torch.log1p(geographical),
                torch.log1p(terrain),
                torch.log1p(spatial_lower / 30.0),
                torch.log1p(vertical_excess / 10.0),
                torch.log1p(height_ratio * 5.0),
                aspect_dot,
                torch.log1p(rank) * 0.35,
                torch.log1p(rel_dist),
                torch.log1p(diff[:, :, 1:3].abs().amin(2) / 30.0),
                torch.log1p(
                    (diff[:, :, 1].abs() - diff[:, :, 2].abs()).abs() / 30.0
                ),
                torch.log1p(
                    (diff[:, :, 0] - diff[:, :, 4]).abs() / 10.0
                ),
            ),
            dim=-1,
        )

        pair = torch.cat(
            (
                min_dist[:, :, None],
                torch.log1p(distances),
                logabs,
                signed * 0.45,
                same,
                extras,
                (diff[:, :, 3:4] == 0).float(),
                (diff[:, :, 5:6] == 0).float(),
                (neighbor[:, :, 3:4] == 0).float(),
                (space[:, None, 3:4] == 0).float().expand(
                    -1, self.k_neighbors, -1
                ),
                (diff[:, :, 0:1] == 0).float(),
                (diff[:, :, 1:3] == 0).float(),
                grid * 0.5,
                context * 0.7,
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
                * same[:, :, 0:1],
                torch.exp(-geographical[:, :, None] * 1.4)
                * torch.exp(-absolute[:, :, 0:1] * 0.6)
                * same[:, :, 1:2],
                (1.0 / rank[:, :, None]),
                torch.exp(-rank[:, :, None] * 0.24),
            ),
            dim=2,
        )
        return pair, labels, fixed

    @torch.no_grad()
    def _build_neighbor_data(self, space, reference):
        n = len(space)
        outputs = None
        for start in range(0, n, 128):
            end = min(start + 128, n)
            exclude = torch.arange(start, end, device=self.device)
            part = self._neighbors(space[start:end], reference, exclude)
            if outputs is None:
                outputs = tuple(
                    t.new_empty((n,) + t.shape[1:]) for t in part
                )
            for target, values in zip(outputs, part):
                target[start:end].copy_(values)
        return outputs

    def _train_local(self, pair, labels, fixed, query, base, y):
        args = (
            pair.shape[-1], query.shape[-1], base.shape[-1], fixed.shape[-1]
        )
        model = _LocalNet(*args).to(self.device)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=0.002,
            weight_decay=0.028,
            fused=self.device.type == "cuda",
        )

        n = len(y)
        epochs = 44
        snapshots = []
        for epoch in range(epochs):
            factor = self._schedule(epoch, epochs, 3, 0.07)
            opt.param_groups[0]["lr"] = 0.002 * factor
            model.train()
            perm = torch.randperm(n, device=self.device)
            for idx in perm.split(128):
                opt.zero_grad(set_to_none=True)
                logits = model(
                    pair[idx], labels[idx], fixed[idx], query[idx], base[idx]
                )
                target = y[idx].unsqueeze(0).expand(model.ensemble, -1)
                loss = F.cross_entropy(
                    logits.flatten(0, 1),
                    target.reshape(-1),
                    label_smoothing=0.004,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

            if epoch in (24, 43):
                if epoch == 43:
                    saved = model
                else:
                    saved = _LocalNet(*args).to(self.device)
                    saved.load_state_dict(model.state_dict())
                saved.eval()
                saved.requires_grad_(False)
                snapshots.append(saved)

        return snapshots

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

        a = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32),
            device=self.device,
        )
        y = torch.as_tensor(
            np.ascontiguousarray(y_train, dtype=np.int64),
            device=self.device,
        )
        self.k_neighbors = min(80, len(y) - 1)
        self._initialize_constants()

        numeric, _, raw_u, _ = self._raw_features(a)
        self.mean = numeric.mean(0)
        self.std = numeric.std(0).clamp_min(1e-5)
        self.u_mean = raw_u.mean(0)
        self.u_std = raw_u.std(0).clamp_min(1e-5)
        x, u, space, query = self._features(a)

        n = len(y)
        folds_count = 8
        repeats = 2
        oof_predictions = []

        for repeat in range(repeats):
            folds = torch.empty(n, dtype=torch.long, device=self.device)
            for c in range(7):
                idx = torch.where(y == c)[0]
                idx = idx[torch.randperm(len(idx), device=self.device)]
                folds[idx] = (
                    torch.arange(len(idx), device=self.device) + c
                ) % folds_count

            repeat_predictions = None
            for fold in range(folds_count):
                tr = torch.where(folds != fold)[0]
                va = torch.where(folds == fold)[0]
                prediction = self._train_base(
                    x[tr], u[tr], y[tr], val=(x[va], u[va])
                )
                if repeat_predictions is None:
                    repeat_predictions = [
                        p.new_empty((p.shape[0], n, p.shape[2]))
                        for p in prediction
                    ]
                for dest, p in zip(repeat_predictions, prediction):
                    dest[:, va, :] = p

            oof_predictions.extend(repeat_predictions)

        with torch.no_grad():
            oof_base = self._base_statistics(oof_predictions)
        del oof_predictions, repeat_predictions, prediction

        self.reference = self._prepare_reference(space, y)
        pair, labels, fixed = self._build_neighbor_data(space, self.reference)

        self.local = self._train_local(
            pair, labels, fixed, query, oof_base, y
        )
        del pair, labels, fixed, oof_base

        self.models = []
        for _ in range(repeats):
            self.models.extend(
                self._train_base(x, u, y, keep_models=True)
            )

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            self._capture_inference(a[:1])
        return self

    @torch.no_grad()
    def _infer(self, a):
        x, u, space, query = self._features(a)
        predictions = [model(x, u) for model in self.models]
        base = self._base_statistics(predictions)
        pair, labels, fixed = self._neighbors(space, self.reference)
        local_probs = [
            F.softmax(
                model(pair, labels, fixed, query, base), dim=-1
            ).mean(0)
            for model in self.local
        ]
        local_prob = 0.42 * local_probs[0] + 0.58 * local_probs[1]
        base_prob = base[:, :, 1]
        blended = 0.93 * local_prob + 0.07 * base_prob
        return blended.argmax(dim=1)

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
        a = torch.as_tensor(
            np.ascontiguousarray(a), device=self.device
        )
        result = torch.empty(
            len(a), dtype=torch.long, device=self.device
        )
        if self._graph is not None:
            for i in range(len(a)):
                self._input.copy_(a[i:i + 1])
                self._graph.replay()
                result[i:i + 1].copy_(self._output)
        else:
            for i in range(len(a)):
                result[i:i + 1] = self._infer(a[i:i + 1])
        return result.cpu().numpy()
