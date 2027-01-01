import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Linear(nn.Module):
    def __init__(self, e, d, h, gain=1.0, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(e, d, h) * (gain / math.sqrt(d)))
        self.bias = nn.Parameter(torch.zeros(e, 1, h)) if bias else None

    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(0).expand(self.weight.shape[0], -1, -1)
        if self.bias is None:
            return torch.bmm(x, self.weight)
        return torch.baddbmm(self.bias, x, self.weight)


class _BN(nn.Module):
    def __init__(self, e, h):
        super().__init__()
        self.bn = nn.BatchNorm1d(e * h, momentum=0.075)

    def forward(self, x):
        e, b, h = x.shape
        x = x.transpose(0, 1).reshape(b, e * h)
        return self.bn(x).reshape(b, e, h).transpose(0, 1)


class _BaseNet(nn.Module):
    def __init__(self, n_features, knots, ensemble=24, width=256):
        super().__init__()
        self.ensemble = ensemble
        self.group = ensemble // 4
        g = self.group
        d, k = knots.shape

        self.knots = nn.Parameter(
            knots.unsqueeze(0).repeat(g, 1, 1) + 0.025 * torch.randn(g, d, k)
        )
        self.sharpness = nn.Parameter(torch.empty(g, d, k).uniform_(1.15, 2.6))

        low = torch.tensor(
            [3.0, 2.0, 2.0, 5.0, 5.0, 3.0, 1.5, 1.5, 1.5, 2.0]
        )
        high = torch.tensor(
            [10.0, 5.0, 4.0, 24.0, 24.0, 9.0, 3.0, 3.0, 3.0, 4.0]
        )
        scales = torch.cat(
            (
                low[None, :, None].expand(g, -1, k),
                high[None, :, None].expand(g, -1, k),
            ),
            0,
        )
        self.freq = nn.Parameter(
            torch.randn(2 * g, d, k)
            * scales
            * torch.empty(2 * g, 1, 1).uniform_(0.75, 1.30)
        )
        self.phase = nn.Parameter(torch.rand(2 * g, d, k) * (2.0 * math.pi))

        spatial_scale = torch.tensor(
            [5.0, 1.0, 1.0, 15.0, 15.0, 3.0, 0.5, 0.5, 0.45, 0.8]
        )
        spatial = torch.randn(g, d, d * k) * spatial_scale[None, :, None]
        spatial = spatial * torch.exp(
            torch.empty(g, 1, d * k).uniform_(-1.55, 0.75)
        )
        self.spatial = nn.Parameter(spatial)
        self.spatial_phase = nn.Parameter(
            torch.rand(g, 1, d * k) * (2.0 * math.pi)
        )

        self.layers = nn.ModuleList(
            [
                _Linear(ensemble, n_features + d * k, width, 1.5, False),
                _Linear(ensemble, width, width, 1.5, False),
                _Linear(ensemble, width, width, 1.5, False),
                _Linear(ensemble, width, width, 1.5, False),
            ]
        )
        self.norms = nn.ModuleList([_BN(ensemble, width) for _ in range(4)])
        self.out = _Linear(ensemble, width, 7, 0.65)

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
            torch.bmm(u[None].expand(g, -1, -1), self.spatial)
            + self.spatial_phase
        )
        extra = torch.cat((piece * 0.52, periodic * 0.68, spatial * 0.64), 0)
        h = torch.cat((x[None].expand(self.ensemble, -1, -1), extra), -1)
        h = F.silu(self.norms[0](self.layers[0](h)))
        h = F.dropout(h, 0.13, self.training)
        h = F.silu(self.norms[1](self.layers[1](h)))
        skip = h
        h = F.dropout(h, 0.22, self.training)
        h = F.silu(self.norms[2](self.layers[2](h)))
        h = F.dropout(h, 0.22, self.training)
        h = F.silu(self.norms[3](self.layers[3](h)) + 0.35 * skip)
        return self.out(F.dropout(h, 0.12, self.training))


class _LocalNet(nn.Module):
    def __init__(self, pair_dim, query_dim, base_dim, fixed_dim, ensemble=12):
        super().__init__()
        e = ensemble
        self.ensemble = e
        self.heads = 20
        self.p1 = _Linear(e, pair_dim, 96, 1.25)
        self.p2 = _Linear(e, 96, 64, 1.30)
        self.p3 = _Linear(e, 64, self.heads, 0.65)

        self.q1 = _Linear(
            e, base_dim + query_dim + self.heads * 2 + fixed_dim + 7, 128, 1.25
        )
        self.q2 = _Linear(e, 128, 80, 1.25)
        self.q3 = _Linear(e, 80, 40, 1.2)
        self.out = _Linear(e, 40, 1, 0.16)
        self.register_buffer("classes", torch.eye(7))
        self.register_buffer(
            "decay", torch.linspace(0.25, 2.9, self.heads).reshape(1, 1, 1, -1)
        )
        self.register_buffer(
            "base_weight", torch.linspace(0.64, 0.98, e).reshape(e, 1, 1)
        )

    def forward(self, pair, labels, fixed, query, base):
        b, k, d = pair.shape
        e = self.ensemble
        h = F.silu(self.p1(pair.reshape(b * k, d)))
        h = F.dropout(h, 0.10, self.training)
        h = F.silu(self.p2(h))
        affinity = self.p3(h).reshape(e, b, k, self.heads)
        affinity = affinity - self.decay * pair[None, :, :, 0:1]
        weights = torch.exp(affinity.clamp(-15.0, 8.0))

        lab = labels.transpose(1, 2)[None].expand(e, -1, -1, -1)
        pool = torch.bmm(
            lab.reshape(e * b, 7, k),
            weights.reshape(e * b, k, self.heads),
        ).reshape(e, b, 7, self.heads)
        logpool = torch.log(pool + 0.025)
        relative = logpool - torch.log(pool.sum(2, keepdim=True) + 0.175)

        fixed_pool = torch.bmm(labels.transpose(1, 2), fixed)
        fixed_pool = torch.log(fixed_pool + 0.025)
        fixed_pool = fixed_pool - torch.logsumexp(fixed_pool, 1, keepdim=True)

        shared = torch.cat(
            (
                base,
                query[:, None, :].expand(-1, 7, -1),
                fixed_pool * 0.65,
                self.classes[None].expand(b, -1, -1),
            ),
            -1,
        )
        features = torch.cat(
            (
                shared[None].expand(e, -1, -1, -1),
                logpool * 0.48,
                relative * 0.48,
            ),
            -1,
        ).reshape(e, b * 7, -1)
        z = F.silu(self.q1(features))
        z = F.dropout(z, 0.20, self.training)
        z = F.silu(self.q2(z))
        z = F.dropout(z, 0.17, self.training)
        z = F.silu(self.q3(z))
        residual = self.out(z).reshape(e, b, 7)
        return self.base_weight * base[None, :, :, 0] + residual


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
                [34.0, 135.0, 135.0, 105.0, 35.0, 45.0, 14.0, 14.0, 16.0],
                [75.0, 78.0, 78.0, 320.0, 105.0, 105.0, 42.0, 42.0, 42.0],
                [21.0, 390.0, 390.0, 82.0, 28.0, 30.0, 9.0, 9.0, 10.0],
                [48.0, 115.0, 96.0, 145.0, 44.0, 55.0, 23.0, 23.0, 26.0],
            ],
            device=device,
        )
        self.metric_penalties = torch.tensor(
            [[1.6, 28.0], [0.35, 35.0], [3.0, 22.0], [0.85, 30.0]],
            device=device,
        )
        self.k_neighbors = 80

    @torch.no_grad()
    def _build_grid(self, a):
        device = self.device
        radius = 14
        limit = max(8000, int(a[:, [3, 5, 9]].max().item()) + 600)
        self.grid_limit = limit
        self.grid_delta = radius * 30 + 2
        self.grid_width = 2 * self.grid_delta + 1

        offsets = [
            (i, j)
            for i in range(1, radius + 1)
            for j in range(i + 1)
            if i * i + j * j <= radius * radius
        ]
        offsets.sort(key=lambda p: p[0] * p[0] + p[1] * p[1])
        offsets = torch.tensor(offsets, device=device, dtype=torch.float32)
        self.grid_x = offsets[:, 0] * 30.0
        self.grid_y = offsets[:, 1] * 30.0
        self.grid_r = torch.sqrt(self.grid_x.square() + self.grid_y.square())

        bound = limit // 30 + 2
        axis = torch.arange(-bound, bound + 1, device=device, dtype=torch.float32)
        xx, yy = torch.meshgrid(axis, axis, indexing="ij")
        length = torch.sqrt(xx.square() + yy.square()) * 30.0
        valid = length <= limit + 0.49
        xx, yy, length = xx[valid], yy[valid], length[valid]

        observed = a[:, [3, 5, 9]].long().flatten().clamp(0, limit)
        rounded = length.round().long().clamp(0, limit)
        floored = length.floor().long().clamp(0, limit)
        round_hits = torch.bincount(rounded, minlength=limit + 1)[observed]
        floor_hits = torch.bincount(floored, minlength=limit + 1)[observed]
        use_floor = bool(
            ((floor_hits > 0).sum() > (round_hits > 0).sum()).item()
        )
        origin = floored if use_floor else rounded

        counts = torch.bincount(origin, minlength=limit + 1).float()
        self.grid_count = torch.log1p(counts / 8.0)
        n_offsets = len(offsets)
        table = torch.zeros(
            ((limit + 1) * self.grid_width, n_offsets),
            device=device,
            dtype=torch.uint8,
        )
        for start in range(0, n_offsets, 8):
            off = offsets[start:start + 8]
            distance = (
                (xx[:, None] + off[None, :, 0]).square()
                + (yy[:, None] + off[None, :, 1]).square()
            ).sqrt() * 30.0
            target = distance.floor().long() if use_floor else distance.round().long()
            delta = target - origin[:, None] + self.grid_delta
            row = origin[:, None] * self.grid_width + delta
            col = torch.arange(start, start + len(off), device=device)
            table[row, col[None, :]] = 1
        self.grid_table = table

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
                torch.asinh(vertical / 20.0), vertical / (water + 30.0),
                roads - fire, roads + fire, torch.minimum(roads, fire),
                torch.maximum(roads, fire), h9 - h3, h9 + h3 - 2.0 * h12,
                torch.cos(2.0 * rad), torch.sin(2.0 * rad),
                water * torch.cos(sr), water * torch.sin(sr),
                elev + vertical, torch.atan2(vertical, water + 1.0),
                torch.log1p((roads - fire).abs()),
                torch.sqrt(roads.square() + fire.square()),
                vertical - water * torch.tan(sr),
                water_elev - 0.25 * water,
                elev + 0.20 * water,
                torch.sin(sr) * east, torch.sin(sr) * north,
            ),
            1,
        )

        categorical = torch.cat(
            (
                wild * 2.2, soil * 3.2, climate * 1.4, geology * 1.1,
                (water == 0).float()[:, None],
                (vertical < 0).float()[:, None],
                (h3 == 0).float()[:, None],
                (vertical == 0).float()[:, None],
                (slope == 0).float()[:, None],
            ),
            1,
        )
        u = torch.stack(
            (elev, water, vertical, roads, fire, water_elev, sx, sy, slope, water_dist),
            1,
        )
        space = torch.stack(
            (
                elev, roads, fire, water, vertical, water_elev,
                sx, sy, slope, h9, h12, h3,
                soil.argmax(1).float(), wild.argmax(1).float(),
                climate.argmax(1).float(), geology.argmax(1).float(),
                torch.tan(sr) * east, torch.tan(sr) * north,
            ),
            1,
        )
        return numeric, categorical, u, space

    def _features(self, a):
        numeric, categorical, u, space = self._raw_features(a)
        z = ((numeric - self.mean) / self.std).clamp(-5.0, 5.0)
        x = torch.cat((z, categorical), 1)
        u = ((u - self.u_mean) / self.u_std).clamp(-6.0, 6.0)
        query = torch.cat(
            (
                z[:, :13], z[:, 15:18], z[:, 20:22], a[:, 10:14],
                categorical[:, 44:53] * 0.65,
            ),
            1,
        )
        return x, u, space, query

    def _train_base(self, x, u, y, val=None):
        n = len(y)
        quantiles = torch.linspace(0.02, 0.98, 20, device=self.device)
        knots = torch.quantile(u, quantiles, dim=0).T.contiguous().cpu()
        model = _BaseNet(x.shape[1], knots).to(self.device)
        special = [
            model.knots, model.sharpness, model.freq, model.phase,
            model.spatial, model.spatial_phase,
        ]
        special_ids = {id(p) for p in special}
        ordinary = [p for p in model.parameters() if id(p) not in special_ids]
        opt = torch.optim.AdamW(
            [
                {"params": ordinary, "lr": 0.003},
                {"params": special, "lr": 0.005},
            ],
            weight_decay=0.008,
            fused=self.device.type == "cuda",
        )
        epochs = 100
        snapshots = []
        predictions = []
        for epoch in range(epochs):
            model.train()
            if epoch < 5:
                factor = 0.25 + 0.75 * (epoch + 1) / 5.0
            else:
                phase = (epoch - 5) / (epochs - 6)
                factor = 0.04 + 0.96 * (0.5 + 0.5 * math.cos(math.pi * phase))
            opt.param_groups[0]["lr"] = 0.003 * factor
            opt.param_groups[1]["lr"] = 0.005 * factor

            for idx in torch.randperm(n, device=self.device).split(256):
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

            if epoch in (55, 99):
                model.eval()
                if val is not None:
                    vx, vu = val
                    with torch.no_grad():
                        predictions.append(
                            torch.cat(
                                [
                                    model(vx[i:i + 512], vu[i:i + 512])
                                    for i in range(0, len(vx), 512)
                                ],
                                1,
                            )
                        )
                else:
                    if epoch == 99:
                        saved = model
                    else:
                        saved = _BaseNet(x.shape[1], knots).to(self.device)
                        saved.load_state_dict(model.state_dict())
                    saved.eval()
                    saved.requires_grad_(False)
                    snapshots.append(saved)
        if val is None:
            return snapshots
        return self._base_statistics(predictions)

    def _base_statistics(self, predictions):
        groups = []
        probabilities = []
        for logits in predictions:
            e, b, c = logits.shape
            p = F.softmax(logits, -1)
            probabilities.append(p)
            groups.append(p.reshape(4, e // 4, b, c).mean(1))
        groups = torch.cat(groups, 0)
        all_p = torch.cat(probabilities, 0)
        p = groups.mean(0)
        logp = p.clamp_min(1e-7).log()
        centered = logp - logp.amax(1, keepdim=True)
        group_log = groups.clamp_min(1e-7).log()
        group_log = group_log - group_log.amax(2, keepdim=True)

        vote = self.eye[all_p.argmax(2)].mean(0)
        spread = all_p.std(0, unbiased=False)
        geometric = torch.stack(
            [F.log_softmax(z, -1).mean(0) for z in predictions]
        ).mean(0)
        geometric = geometric - geometric.amax(1, keepdim=True)
        entropy = -(p * logp).sum(1, keepdim=True)
        top = p.topk(2, dim=1).values
        margin = top[:, :1] - top[:, 1:2]
        return torch.cat(
            (
                centered[:, :, None], p[:, :, None], vote[:, :, None],
                spread[:, :, None], geometric[:, :, None].clamp_min(-15.0) * 0.5,
                group_log.permute(1, 2, 0).clamp_min(-12.0) * 0.5,
                entropy[:, None].expand(-1, 7, -1),
                margin[:, None].expand(-1, 7, -1),
            ),
            2,
        )

    def _grid_matches(self, q, n):
        q = q.long()
        n = n.long()
        delta = n - q
        valid = (
            (q >= 0) & (q <= self.grid_limit)
            & (delta.abs() <= self.grid_delta)
        )
        row = (
            q.clamp(0, self.grid_limit) * self.grid_width
            + delta.clamp(-self.grid_delta, self.grid_delta)
            + self.grid_delta
        )
        m = self.grid_table.index_select(0, row.reshape(-1))
        return m.reshape(*row.shape, -1).bool() & valid[..., None]

    def _grid_features(self, space, neighbor, diff):
        road = self._grid_matches(space[:, None, 1], neighbor[:, :, 1])
        fire = self._grid_matches(space[:, None, 2], neighbor[:, :, 2])
        water = self._grid_matches(space[:, None, 3], neighbor[:, :, 3])

        lower = diff[:, :, 1:4].abs().amax(-1, keepdim=True)
        feasible = self.grid_r + 1.1 >= lower
        road = road & feasible
        fire = fire & feasible
        water = water & feasible

        joint = road & fire
        two = joint | (water & (road | fire))
        three = joint & water

        gx = 0.5 * (space[:, None, 16:17] + neighbor[:, :, 16:17])
        gy = 0.5 * (space[:, None, 17:18] + neighbor[:, :, 17:18])
        dz = diff[:, :, 0:1].abs()

        ax = gx.abs() * self.grid_x
        ay = gy.abs() * self.grid_y
        bx = gx.abs() * self.grid_y
        by = gy.abs() * self.grid_x
        mismatch = torch.minimum(
            torch.minimum((dz - ax - ay).abs(), (dz - (ax - ay).abs()).abs()),
            torch.minimum((dz - bx - by).abs(), (dz - (bx - by).abs()).abs()),
        )
        residual = mismatch / (3.0 + 0.075 * self.grid_r)
        distance = self.grid_r / 90.0
        score = distance + 0.75 * residual.clamp_max(6.0)

        def shortest(mask):
            return torch.where(mask, distance, 5.5).amin(-1)

        def best(mask):
            return torch.where(mask, score, 7.0).amin(-1)

        df = shortest(fire)
        dr = shortest(road)
        dw = shortest(water)
        dj = shortest(joint)
        dt = shortest(two)
        da = shortest(three)
        sf = best(fire)
        sj = best(joint)
        st = best(two)
        sa = best(three)
        near = (self.grid_r <= 180.0) & feasible

        qfire = space[:, None, 2].long().clamp(0, self.grid_limit)
        nfire = neighbor[:, :, 2].long().clamp(0, self.grid_limit)
        qroad = space[:, None, 1].long().clamp(0, self.grid_limit)
        nroad = neighbor[:, :, 1].long().clamp(0, self.grid_limit)

        grid = torch.stack(
            (
                df * 0.45, dr * 0.45, dw * 0.45,
                dj * 0.45, dt * 0.45, da * 0.45,
                sf * 0.35, sj * 0.35, st * 0.35, sa * 0.35,
                torch.log1p((fire & near).sum(-1).float()),
                torch.log1p((joint & near).sum(-1).float()),
                torch.log1p((two & near).sum(-1).float()),
                torch.log1p((three & near).sum(-1).float()),
                self.grid_count[qfire].expand_as(df),
                self.grid_count[nfire],
                self.grid_count[qroad].expand_as(df),
                self.grid_count[nroad],
                (df < 5.5).float(),
                (dj < 5.5).float(),
                (dt < 5.5).float(),
                (da < 5.5).float(),
            ),
            -1,
        )
        return grid, sf, sj, st, sa

    @torch.no_grad()
    def _prepare_reference(self, space, y):
        scaled = tuple(
            (space[:, :9] / scale).contiguous()
            for scale in self.metric_scales
        )
        labels = self.eye[y]
        reference = (space, labels, scaled, None)
        quality = []
        for start in range(0, len(space), 192):
            stop = min(start + 192, len(space))
            q = space[start:stop]
            row = torch.arange(start, stop, device=self.device)
            dist, idx = self._search(q, reference, 32, row)
            same = (y[idx] == y[row, None]).float()
            d = torch.sqrt(dist + 1e-6)
            w1 = torch.exp(-1.5 * d)
            w2 = torch.exp(-0.55 * d)
            same1 = (w1 * same).sum(1)
            other1 = (w1 * (1.0 - same)).sum(1)
            same2 = (w2 * same).sum(1)
            other2 = (w2 * (1.0 - same)).sum(1)
            quality.append(
                torch.stack(
                    (
                        torch.log1p(same1),
                        torch.log1p(other1),
                        torch.log1p(same2),
                        torch.log1p(other2),
                        (same1 + 0.1) / (same1 + other1 + 0.2),
                        (same2 + 0.2) / (same2 + other2 + 0.4),
                        same[:, :5].mean(1),
                        same[:, :16].mean(1),
                        d[:, 0].clamp_max(6.0) * 0.5,
                        d[:, 7].clamp_max(8.0) * 0.4,
                    ),
                    1,
                )
            )
        return space, labels, scaled, torch.cat(quality, 0)

    def _search(self, space, reference, k, exclude=None):
        ref, _, scaled_ref, _ = reference
        soil_diff = (space[:, 12:13] != ref[None, :, 12]).float()
        wild_diff = (space[:, 13:14] != ref[None, :, 13]).float()
        best = None
        for i in range(4):
            q = space[:, :9] / self.metric_scales[i]
            d = torch.cdist(
                q, scaled_ref[i], p=2.0,
                compute_mode="donot_use_mm_for_euclid_dist",
            ).square()
            d = (
                d + self.metric_penalties[i, 0] * soil_diff
                + self.metric_penalties[i, 1] * wild_diff
            )
            best = d if best is None else torch.minimum(best, d)
        if exclude is not None:
            best.scatter_(1, exclude[:, None], float("inf"))
        return torch.topk(best, k, dim=1, largest=False, sorted=True)

    def _neighbors(self, space, reference):
        ref, ref_labels, _, quality = reference
        best, idx = self._search(space, reference, self.k_neighbors)
        neighbor = ref[idx]
        labels = ref_labels[idx]
        diff = space[:, None, :12] - neighbor[:, :, :12]
        normalized = diff / self.pair_scale
        logabs = torch.log1p(normalized.abs())
        signed = torch.asinh(normalized)
        same = (space[:, None, 12:16] == neighbor[:, :, 12:16]).float()

        metric_dist = []
        for i in range(4):
            z = diff[:, :, :9] / self.metric_scales[i]
            di = (
                z.square().sum(2)
                + self.metric_penalties[i, 0] * (1.0 - same[:, :, 0])
                + self.metric_penalties[i, 1] * (1.0 - same[:, :, 1])
            )
            metric_dist.append(torch.sqrt(di + 1e-6))
        distances = torch.stack(metric_dist, 2)
        min_dist = torch.sqrt(best + 1e-6)
        geographical = torch.sqrt(normalized[:, :, 1:3].square().sum(2) + 1e-6)
        terrain = torch.sqrt(normalized[:, :, 6:8].square().sum(2) + 1e-6)

        grid, sf, sj, st, sa = self._grid_features(space, neighbor, diff)

        density = torch.stack(
            (
                min_dist - min_dist[:, :1],
                min_dist / (min_dist[:, 7:8] + 0.15),
                min_dist / (min_dist[:, 31:32] + 0.15),
                (min_dist[:, 7:8] - min_dist[:, :1]).expand_as(min_dist),
                min_dist[:, :1].expand_as(min_dist),
            ),
            2,
        ).clamp_max(6.0)

        pair = torch.cat(
            (
                min_dist[:, :, None],
                torch.log1p(distances), logabs, signed * 0.45, same,
                torch.log1p(geographical)[:, :, None],
                torch.log1p(terrain)[:, :, None],
                (diff[:, :, 3:4] == 0).float(),
                (diff[:, :, 5:6] == 0).float(),
                (neighbor[:, :, 3:4] == 0).float(),
                (space[:, None, 3:4] == 0).float().expand(-1, self.k_neighbors, -1),
                (diff[:, :, 0:1] == 0).float(),
                (diff[:, :, 1:3] == 0).float(),
                grid, density, quality[idx],
            ),
            2,
        )

        terrain_cost = (
            0.35 * normalized[:, :, 0].abs()
            + 0.18 * terrain
            + 0.45 * (1.0 - same[:, :, 0])
            + 4.0 * (1.0 - same[:, :, 1])
        )
        fixed = torch.cat(
            (
                torch.exp(-distances * 0.65),
                torch.exp(-distances * 1.7),
                torch.exp(-min_dist[:, :, None] * 3.0),
                torch.exp(-min_dist[:, :, None] * 0.30),
                torch.exp(-sf - terrain_cost)[:, :, None],
                torch.exp(-sj - terrain_cost)[:, :, None],
                torch.exp(-st - terrain_cost)[:, :, None],
                torch.exp(-sa - terrain_cost)[:, :, None],
                torch.exp(-0.75 * sf - 0.65 * min_dist)[:, :, None],
                torch.exp(-0.75 * st - 0.65 * min_dist)[:, :, None],
            ),
            2,
        )
        return pair, labels, fixed

    @torch.no_grad()
    def _neighbor_data(self, space, reference):
        parts = [
            self._neighbors(space[i:i + 128], reference)
            for i in range(0, len(space), 128)
        ]
        return tuple(torch.cat([p[j] for p in parts], 0) for j in range(3))

    def _train_local(self, data, query, y):
        base, pair, labels, fixed = data
        args = (pair.shape[-1], query.shape[-1], base.shape[-1], fixed.shape[-1])
        model = _LocalNet(*args).to(self.device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.0018, weight_decay=0.035,
            fused=self.device.type == "cuda",
        )
        n = len(y)
        epochs = 46
        snapshots = []
        for epoch in range(epochs):
            if epoch < 3:
                factor = (epoch + 1) / 3.0
            else:
                phase = (epoch - 3) / (epochs - 4)
                factor = 0.07 + 0.93 * (0.5 + 0.5 * math.cos(math.pi * phase))
            opt.param_groups[0]["lr"] = 0.0018 * factor
            model.train()
            for idx in torch.randperm(n, device=self.device).split(160):
                repeat = torch.randint(base.shape[0], (len(idx),), device=self.device)
                opt.zero_grad(set_to_none=True)
                logits = model(
                    pair[repeat, idx], labels[repeat, idx], fixed[repeat, idx],
                    query[idx], base[repeat, idx],
                )
                target = y[idx][None].expand(model.ensemble, -1)
                loss = F.cross_entropy(
                    logits.flatten(0, 1), target.reshape(-1),
                    label_smoothing=0.004,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            if epoch in (28, 45):
                if epoch == 45:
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
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._graph = None
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self._initialize_constants()
        a = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32), device=self.device
        )
        y = torch.as_tensor(
            np.ascontiguousarray(y_train, dtype=np.int64), device=self.device
        )
        self._build_grid(a)
        numeric, _, raw_u, _ = self._raw_features(a)
        self.mean = numeric.mean(0)
        self.std = numeric.std(0).clamp_min(1e-5)
        self.u_mean = raw_u.mean(0)
        self.u_std = raw_u.std(0).clamp_min(1e-5)
        x, u, space, query = self._features(a)

        n = len(y)
        repeats = 2
        n_folds = 6
        oof = None
        for repeat in range(repeats):
            folds = torch.empty(n, dtype=torch.long, device=self.device)
            for c in range(7):
                idx = torch.where(y == c)[0]
                idx = idx[torch.randperm(len(idx), device=self.device)]
                folds[idx] = torch.arange(len(idx), device=self.device) % n_folds

            for fold in range(n_folds):
                tr = torch.where(folds != fold)[0]
                va = torch.where(folds == fold)[0]
                prediction = self._train_base(
                    x[tr], u[tr], y[tr], val=(x[va], u[va])
                )
                reference = self._prepare_reference(space[tr], y[tr])
                pair, labels, fixed = self._neighbor_data(space[va], reference)
                values = (prediction, pair, labels, fixed)
                if oof is None:
                    oof = tuple(
                        v.new_empty((repeats, n) + v.shape[1:]) for v in values
                    )
                for dest, value in zip(oof, values):
                    dest[repeat, va] = value
                del reference, prediction, pair, labels, fixed, values

        self.local_models = self._train_local(oof, query, y)
        del oof
        self.models = [
            self._train_base(x, u, y),
            self._train_base(x, u, y),
        ]
        self.reference = self._prepare_reference(space, y)
        if self.device.type == "cuda":
            self._capture_inference(a[:1])
        return self

    @torch.no_grad()
    def _infer(self, a):
        x, u, space, query = self._features(a)
        pair, labels, fixed = self._neighbors(space, self.reference)
        local_probs = []
        base_probs = []
        for models in self.models:
            base = self._base_statistics([m(x, u) for m in models])
            base_probs.append(base[:, :, 1])
            for local in self.local_models:
                logits = local(pair, labels, fixed, query, base)
                local_probs.append(F.softmax(logits, -1).mean(0))
        local_prob = torch.stack(local_probs).mean(0)
        base_prob = torch.stack(base_probs).mean(0)
        return (0.94 * local_prob + 0.06 * base_prob).argmax(1)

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
