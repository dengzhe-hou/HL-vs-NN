import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Linear(nn.Module):
    def __init__(self, e, n, m, gain=1.0, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(e, n, m) * (gain / math.sqrt(n)))
        self.bias = nn.Parameter(torch.zeros(e, 1, m)) if bias else None

    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(0).expand(self.weight.shape[0], -1, -1)
        if self.bias is None:
            return torch.bmm(x, self.weight)
        return torch.baddbmm(self.bias, x, self.weight)


class _BN(nn.Module):
    def __init__(self, e, width):
        super().__init__()
        self.bn = nn.BatchNorm1d(e * width, momentum=0.08)

    def forward(self, x):
        e, b, h = x.shape
        x = x.transpose(0, 1).reshape(b, e * h)
        return self.bn(x).reshape(b, e, h).transpose(0, 1)


class _Base(nn.Module):
    def __init__(self, n, knots, ensemble=24, width=256):
        super().__init__()
        self.ensemble = ensemble
        self.g = ensemble // 6
        g = self.g
        d, k = knots.shape
        self.d = d
        self.k = k

        self.knots = nn.Parameter(
            knots[None].repeat(g, 1, 1) + torch.randn(g, d, k) * 0.025
        )
        self.sharpness = nn.Parameter(torch.empty(g, d, k).uniform_(1.25, 2.9))

        scales = torch.tensor([
            [3.0, 2.0, 2.0, 5.0, 5.0, 3.0, 1.5, 1.5, 1.5, 2.0],
            [8.0, 4.0, 4.0, 22.0, 22.0, 8.0, 2.5, 2.5, 3.0, 4.0],
            [5.0, 3.0, 2.0, 39.0, 39.0, 6.0, 1.1, 1.1, 1.2, 2.0],
        ])
        scales = scales.repeat_interleave(g, 0)[:, :, None]
        self.freq = nn.Parameter(
            torch.randn(3 * g, d, k) * scales
            * torch.empty(3 * g, 1, 1).uniform_(0.8, 1.2)
        )
        self.phase = nn.Parameter(torch.rand(3 * g, d, k) * (2 * math.pi))

        spatial_scales = torch.tensor([
            [5.0, 1.0, 1.0, 14.0, 14.0, 3.0, 0.45, 0.45, 0.45, 0.8],
            [3.8, 0.48, 0.45, 32.0, 32.0, 2.0, 0.18, 0.18, 0.15, 0.35],
        ])
        spatial_scales = spatial_scales.repeat_interleave(g, 0)[:, :, None]
        self.spatial = nn.Parameter(
            torch.randn(2 * g, d, d * k) * spatial_scales
            * torch.empty(2 * g, 1, d * k).uniform_(-1.55, 0.72).exp()
        )
        self.spatial_phase = nn.Parameter(
            torch.rand(2 * g, 1, d * k) * (2 * math.pi)
        )

        self.fc1 = _Linear(ensemble, n + d * k, width, 1.5, False)
        self.bn1 = _BN(ensemble, width)
        self.fc2 = _Linear(ensemble, width, width, 1.5, False)
        self.bn2 = _BN(ensemble, width)
        self.fc3 = _Linear(ensemble, width, width, 1.5, False)
        self.bn3 = _BN(ensemble, width)
        self.fc4 = _Linear(ensemble, width, width, 1.5, False)
        self.bn4 = _BN(ensemble, width)
        self.out = _Linear(ensemble, width, 7, 0.65)

    def forward(self, x, u):
        b = x.shape[0]
        g = self.g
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
        extra = torch.cat((piece * 0.52, periodic * 0.68, spatial * 0.64), 0)
        h = torch.cat((x[None].expand(self.ensemble, -1, -1), extra), -1)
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


class _Local(nn.Module):
    def __init__(self, pair_dim, query_dim, base_dim, fixed_dim,
                 ensemble=10, heads=24, width=96, contextual=True):
        super().__init__()
        self.ensemble = ensemble
        self.heads = heads
        self.contextual = contextual
        self.p1 = _Linear(ensemble, pair_dim, width, 1.3)
        self.p2 = _Linear(ensemble, width, 64, 1.3)
        self.p3 = _Linear(ensemble, 64, heads, 0.65)

        self.q1 = _Linear(
            ensemble, base_dim + query_dim + heads * 2 + fixed_dim + 7 + 7,
            128, 1.25
        )
        self.q2 = _Linear(ensemble, 128, 80, 1.3)
        self.q3 = _Linear(ensemble, 80 + (48 if contextual else 0), 48, 1.2)
        self.out = _Linear(ensemble, 48, 1, 0.16)
        if contextual:
            self.context = _Linear(ensemble, 80, 24, 1.1)

        self.register_buffer("classes", torch.eye(7))
        self.register_buffer(
            "decay", torch.linspace(0.25, 3.25, heads).reshape(1, 1, 1, heads)
        )

    def forward(self, pair, labels, fixed, query, base):
        b, k, d = pair.shape
        e = self.ensemble
        h = F.silu(self.p1(pair.reshape(b * k, d)))
        h = F.dropout(h, 0.09, self.training)
        h = F.silu(self.p2(h))
        affinity = self.p3(h).reshape(e, b, k, self.heads)
        affinity = affinity - self.decay * pair[None, :, :, :1]
        weights = torch.exp(affinity.clamp(-15.0, 8.0))
        lab = labels.transpose(1, 2)[None].expand(e, -1, -1, -1)
        pool = torch.bmm(
            lab.reshape(e * b, 7, k),
            weights.reshape(e * b, k, self.heads),
        ).reshape(e, b, 7, self.heads)
        logpool = (pool + 0.018).log()
        relative = logpool - (pool.sum(2, keepdim=True) + 0.126).log()
        fp = (torch.bmm(labels.transpose(1, 2), fixed) + 0.018).log()
        fp = fp - torch.logsumexp(fp, 1, keepdim=True)

        shared = torch.cat((
            base,
            query[:, None].expand(-1, 7, -1),
            fp * 0.65,
            self.classes[None].expand(b, -1, -1),
            base[:, None, :, 1].expand(-1, 7, -1),
        ), -1)
        features = torch.cat((
            shared[None].expand(e, -1, -1, -1),
            logpool * 0.5,
            relative * 0.5,
        ), -1).reshape(e, b * 7, -1)

        z = F.silu(self.q1(features))
        z = F.dropout(z, 0.20, self.training)
        z = F.silu(self.q2(z))
        if self.contextual:
            ctx = F.silu(self.context(z)).reshape(e, b, 7, 24)
            avg = (ctx * base[None, :, :, 1:2]).sum(2, keepdim=True)
            maximum = ctx.amax(2, keepdim=True)
            ctx = torch.cat((avg, maximum), -1).expand(-1, -1, 7, -1)
            z = torch.cat((z, ctx.reshape(e, b * 7, 48)), -1)
        z = F.dropout(z, 0.16, self.training)
        z = F.silu(self.q3(z))
        residual = self.out(z).reshape(e, b, 7)
        return 0.80 * base[None, :, :, 0] + residual


class Classifier:
    def __init__(self):
        self.device = None
        self._graph = None

    def _constants(self):
        device = self.device
        codes = [
            2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502,
            4201, 4703, 4704, 4744, 4758, 5101, 5151, 6101,
            6102, 6731, 7101, 7102, 7103, 7201, 7202, 7700,
            7701, 7702, 7709, 7710, 7745, 7746, 7755, 7756,
            7757, 7790, 8703, 8707, 8708, 8771, 8772, 8776,
        ]
        climate = torch.tensor([v // 1000 for v in codes], device=device)
        geology = torch.tensor([(v // 100) % 10 for v in codes], device=device)
        self.climate = F.one_hot(climate, 9).float()
        self.geology = F.one_hot(geology, 10).float()
        self.eye = torch.eye(7, device=device)
        self.pair_scale = torch.tensor(
            [25, 90, 90, 75, 22, 28, 7, 7, 7, 28, 28, 35],
            device=device, dtype=torch.float32
        )
        self.scales = torch.tensor([
            [34, 135, 135, 105, 35, 45, 14, 14, 16],
            [75, 78, 78, 320, 105, 105, 42, 42, 42],
            [21, 390, 390, 82, 28, 30, 9, 9, 10],
            [48, 100, 100, 165, 60, 55, 23, 23, 28],
        ], dtype=torch.float32, device=device)
        self.penalties = torch.tensor([
            [1.6, 28.0], [0.35, 35.0], [3.0, 22.0], [0.75, 32.0],
        ], device=device)

    def _make_lattice(self, a):
        radii = a[:, [3, 5, 9]].detach().cpu().numpy().astype(np.int64)
        limit = max(10000, int(radii.max()) + 1200)
        side = limit // 30 + 2
        i, j = np.tril_indices(side)
        r = 30.0 * np.sqrt(i * i + j * j)
        observed = np.unique(radii)
        best_score = -1
        for offset in (0.0, 0.5):
            rr = np.floor(r + offset + 1e-8).astype(np.int64)
            valid = rr <= limit
            count = np.bincount(rr[valid], minlength=limit + 1)
            score = int((count[observed] > 0).sum())
            if score > best_score:
                best_score = score
                selected = rr
        valid = selected <= limit
        rr = selected[valid]
        ii = i[valid]
        jj = j[valid]
        order = np.argsort(rr, kind="stable")
        rr, ii, jj = rr[order], ii[order], jj[order]
        counts = np.bincount(rr, minlength=limit + 1)
        m = min(16, int(counts.max()))
        rank = np.arange(len(rr)) - np.repeat(np.cumsum(counts) - counts, counts)
        keep = rank < m
        table = np.full((limit + 2, m, 2), -1000, dtype=np.int32)
        table[rr[keep], rank[keep], 0] = ii[keep]
        table[rr[keep], rank[keep], 1] = jj[keep]
        self.radius_limit = limit
        self.lattice = torch.as_tensor(table, device=self.device)
        self.lattice_width = m

        max_step = 34
        x, y = np.tril_indices(max_step + 1)
        order = np.argsort(x * x + y * y, kind="stable")
        x, y = x[order], y[order]
        lookup = np.full((max_step + 2, max_step + 2), len(x), dtype=np.int64)
        lookup[x, y] = np.arange(len(x))
        self.lookup = torch.as_tensor(lookup, device=self.device)
        self.step_limit = max_step
        self.step_count = len(x)
        self.steps = torch.as_tensor(
            np.stack((np.append(x, 100), np.append(y, 100)), 1),
            dtype=torch.float32, device=self.device
        )
        self.step_ids = torch.arange(self.step_count, device=self.device)
        self.step_norm = self.steps.square().sum(1).sqrt()
        self.signs = torch.tensor(
            [[1, 1], [1, -1], [-1, 1], [-1, -1]],
            dtype=torch.int32, device=self.device
        )

    def _raw(self, a):
        elev, aspect, slope, water, vertical, roads, h9, h12, h3, fire = a[:, :10].unbind(1)
        wild, soil = a[:, 10:14], a[:, 14:54]
        rad = aspect * (math.pi / 180.0)
        sr = slope * (math.pi / 180.0)
        north, east = torch.cos(rad), torch.sin(rad)
        sx, sy = slope * east, slope * north
        we = elev - vertical
        wd = (water.square() + vertical.square()).sqrt()
        climate = soil @ self.climate
        geology = soil @ self.geology
        gradient = torch.tan(sr)
        gx, gy = gradient * east, gradient * north
        avgdist = (roads + fire) * 0.5

        numeric = torch.stack((
            elev, slope, water, vertical, roads, h9, h12, h3, fire,
            north, east, sx, sy, sr.sin(), sr.cos(), we, wd,
            torch.log1p(water), torch.log1p(roads), torch.log1p(fire),
            torch.asinh(vertical / 20), vertical / (water + 30),
            roads - fire, roads + fire, torch.minimum(roads, fire),
            torch.maximum(roads, fire), h9 - h3, h9 + h3 - 2 * h12,
            torch.cos(2 * rad), torch.sin(2 * rad), water * sr.cos(),
            water * sr.sin(), elev + vertical, gx, gy,
            vertical - water * gradient, vertical + water * gradient,
            roads - water, fire - water, (roads - fire) / (avgdist + 100),
            torch.log1p(wd), elev - 0.5 * vertical,
        ), 1)
        cat = torch.cat((
            wild * 2.2, soil * 3.2, climate * 1.4, geology * 1.1,
            (water == 0).float()[:, None], (vertical < 0).float()[:, None],
            (h3 == 0).float()[:, None], (vertical == 0).float()[:, None],
            (slope == 0).float()[:, None],
        ), 1)
        u = torch.stack((
            elev, water, vertical, roads, fire, we, sx, sy, slope, wd,
        ), 1)
        space = torch.stack((
            elev, roads, fire, water, vertical, we, sx, sy, slope, h9, h12, h3,
            soil.argmax(1).float(), wild.argmax(1).float(),
            climate.argmax(1).float(), geology.argmax(1).float(), gx, gy,
        ), 1)
        return numeric, cat, u, space

    def _features(self, a):
        num, cat, u, space = self._raw(a)
        z = ((num - self.mean) / self.std).clamp(-5, 5)
        x = torch.cat((z, cat), 1)
        u = ((u - self.u_mean) / self.u_std).clamp(-6, 6)
        query = torch.cat((
            z[:, :13], z[:, 15:18], z[:, 20:24], a[:, 10:14],
            cat[:, 44:53] * 0.65, cat[:, 53:63] * 0.55,
        ), 1)
        return x, u, space, query

    def _base_statistics(self, predictions):
        probs = [v.softmax(-1) for v in predictions]
        groups = torch.cat([
            p.reshape(6, p.shape[0] // 6, p.shape[1], 7).mean(1)
            for p in probs
        ], 0)
        all_p = torch.cat(probs, 0)
        p = groups.mean(0)
        logp = p.clamp_min(1e-7).log()
        centered = logp - logp.amax(1, keepdim=True)
        group_log = groups.clamp_min(1e-7).log()
        group_log = group_log - group_log.amax(2, keepdim=True)
        vote = self.eye[all_p.argmax(2)].mean(0)
        spread = all_p.std(0, unbiased=False)
        geometric = torch.stack([
            v.log_softmax(-1).mean(0) for v in predictions
        ]).mean(0)
        geometric = geometric - geometric.amax(1, keepdim=True)
        entropy = -(p * logp).sum(1, keepdim=True)
        top = p.topk(2, dim=1).values
        margin = top[:, :1] - top[:, 1:2]
        return torch.cat((
            centered[:, :, None], p[:, :, None], vote[:, :, None],
            spread[:, :, None], geometric[:, :, None].clamp_min(-15) * 0.5,
            group_log.permute(1, 2, 0).clamp_min(-12) * 0.5,
            entropy[:, None].expand(-1, 7, -1),
            margin[:, None].expand(-1, 7, -1),
        ), 2)

    def _train_base(self, x, u, y, val=None):
        device = self.device
        quantiles = torch.linspace(0.025, 0.975, 16, device=device)
        knots = torch.quantile(u, quantiles, dim=0).T.contiguous().cpu()
        model = _Base(x.shape[1], knots).to(device)
        special = [
            model.knots, model.sharpness, model.freq, model.phase,
            model.spatial, model.spatial_phase,
        ]
        ids = {id(p) for p in special}
        normal = [p for p in model.parameters() if id(p) not in ids]
        opt = torch.optim.AdamW(
            [{"params": normal, "lr": 0.003},
             {"params": special, "lr": 0.005}],
            weight_decay=0.008, fused=device.type == "cuda"
        )
        epochs = 96
        outputs = []
        for epoch in range(epochs):
            model.train()
            if epoch < 5:
                factor = 0.25 + 0.75 * (epoch + 1) / 5
            else:
                factor = 0.045 + 0.955 * (
                    0.5 + 0.5 * math.cos(math.pi * (epoch - 5) / (epochs - 6))
                )
            opt.param_groups[0]["lr"] = 0.003 * factor
            opt.param_groups[1]["lr"] = 0.005 * factor
            for idx in torch.randperm(len(y), device=device).split(256):
                if len(idx) <= 1:
                    continue
                opt.zero_grad(set_to_none=True)
                logits = model(x[idx], u[idx])
                target = y[idx][None].expand(model.ensemble, -1)
                loss = F.cross_entropy(
                    logits.flatten(0, 1), target.reshape(-1),
                    label_smoothing=0.010
                )
                loss.backward()
                opt.step()

            if epoch in (55, epochs - 1):
                model.eval()
                if val is not None:
                    vx, vu = val
                    with torch.no_grad():
                        outputs.append(torch.cat([
                            model(vx[i:i + 512], vu[i:i + 512])
                            for i in range(0, len(vx), 512)
                        ], 1))
                else:
                    if epoch == epochs - 1:
                        saved = model
                    else:
                        saved = _Base(x.shape[1], knots).to(device)
                        saved.load_state_dict(model.state_dict())
                    outputs.append(saved.eval().requires_grad_(False))
        return self._base_statistics(outputs) if val is not None else outputs

    def _reference(self, space, y):
        return (
            space, self.eye[y],
            tuple((space[:, :9] / scale).contiguous() for scale in self.scales),
        )

    def _nearest(self, space, reference, exclude=None):
        ref, _, scaled = reference
        soil = (space[:, 12:13] != ref[None, :, 12]).float()
        wild = (space[:, 13:14] != ref[None, :, 13]).float()
        best = None
        for i in range(4):
            d = torch.cdist(
                space[:, :9] / self.scales[i], scaled[i],
                compute_mode="donot_use_mm_for_euclid_dist"
            ).square()
            d = d + self.penalties[i, 0] * soil + self.penalties[i, 1] * wild
            best = d if best is None else torch.minimum(best, d)
        if exclude is not None:
            best.scatter_(1, exclude[:, None], float("inf"))
        return torch.topk(best, self.k, dim=1, largest=False, sorted=True)

    def _lattice_matches(self, q, r):
        n = q.shape[0]
        m = self.lattice_width
        c = self.step_count
        lim = self.step_limit
        qv = self.lattice[q.long().clamp(0, self.radius_limit + 1)]
        rv = self.lattice[r.long().clamp(0, self.radius_limit + 1)]
        rv = torch.cat((rv, rv.flip(-1)), 1)
        rv = (rv[:, :, None, :] * self.signs[None, None]).reshape(n, 8 * m, 2)
        valid = (qv[:, :, 0:1] >= 0) & (rv[:, None, :, 0].abs() < 900)
        dx = (qv[:, :, None, 0] - rv[:, None, :, 0]).abs()
        dy = (qv[:, :, None, 1] - rv[:, None, :, 1]).abs()
        hi = torch.maximum(dx, dy).clamp_max(lim + 1)
        lo = torch.minimum(dx, dy).clamp_max(lim + 1)
        code = self.lookup[hi.long(), lo.long()]
        code = torch.where(valid, code, c)
        match = torch.zeros((n, c + 1), device=q.device, dtype=torch.bool)
        match.scatter_(1, code.reshape(n, -1), True)
        return match[:, :c]

    def _geometry(self, space, neighbor, diff):
        b, k = neighbor.shape[:2]
        n = b * k
        matches = []
        for j in (1, 2, 3):
            q = space[:, j:j + 1].expand(-1, k).reshape(-1)
            r = neighbor[:, :, j].reshape(-1)
            matches.append(self._lattice_matches(q, r))
        road, fire, water = matches
        rf = road & fire
        rw = road & water
        fw = fire & water
        triple = rf & water
        two = rf | rw | fw
        masks = (road, fire, water, rf, rw, fw, triple, two)
        ids = self.step_ids[None]
        features = []
        for mask in masks:
            first = torch.where(mask, ids, self.step_count).amin(1)
            dist = self.step_norm[first]
            features.append(torch.log1p(dist.clamp_max(36) / 3))
            features.append((dist <= 5).float())
            features.append((dist <= 12).float())
            features.append((first < self.step_count).float())
        features.append(torch.log1p(rf.sum(1).float()) * 0.5)
        features.append(torch.log1p(triple.sum(1).float()) * 0.5)
        features.append(torch.log1p(two.sum(1).float()) * 0.5)

        grad = (
            (space[:, None, 16:18] + neighbor[:, :, 16:18]) * 0.5
        ).reshape(n, 2).abs()
        dz = diff[:, :, 0].reshape(n, 1).abs()
        lower = diff[:, :, 1:4].abs().amax(2).reshape(n, 1)
        for mask in (rf, two, triple):
            chosen = torch.where(mask, ids, self.step_count).topk(
                6, dim=1, largest=False, sorted=True
            ).values
            steps = self.steps[chosen] * 30
            x, y = steps.unbind(2)
            gx, gy = grad[:, :1], grad[:, 1:2]
            err = torch.minimum(
                torch.minimum((dz - (gx * x + gy * y)).abs(),
                              (dz - (gx * x - gy * y).abs()).abs()),
                torch.minimum((dz - (gx * y + gy * x)).abs(),
                              (dz - (gx * y - gy * x).abs()).abs())
            )
            length = self.step_norm[chosen] * 30
            valid = (chosen < self.step_count) & (length + 1.5 >= lower)
            cost = err / (4.0 + 0.055 * length) + length / 300
            cost = torch.where(valid, cost, 12.0)
            features.append(torch.log1p(cost.amin(1)))
            features.append(torch.log1p(cost[:, 0]))
            features.append((cost < 1.0).float().sum(1) * 0.5)
        return torch.stack(features, 1).reshape(b, k, -1)

    def _pairs(self, space, reference, best, idx, density):
        ref, ref_labels, _ = reference
        neighbor = ref[idx]
        labels = ref_labels[idx]
        diff = space[:, None, :12] - neighbor[:, :, :12]
        norm = diff / self.pair_scale
        absolute = norm.abs()
        same = (space[:, None, 12:16] == neighbor[:, :, 12:16]).float()
        metric_dist = []
        for i in range(4):
            z = diff[:, :, :9] / self.scales[i]
            d = z.square().sum(2)
            d = d + self.penalties[i, 0] * (1 - same[:, :, 0])
            d = d + self.penalties[i, 1] * (1 - same[:, :, 1])
            metric_dist.append((d + 1e-6).sqrt())
        distances = torch.stack(metric_dist, 2)
        minimum = (best + 1e-6).sqrt()
        geographical = (norm[:, :, 1:3].square().sum(2) + 1e-6).sqrt()
        terrain = (norm[:, :, 6:8].square().sum(2) + 1e-6).sqrt()
        lower = diff[:, :, 1:4].abs().amax(2)
        elev = diff[:, :, 0].abs()
        grad = (
            space[:, None, 16:18] + neighbor[:, :, 16:18]
        ).square().sum(2).sqrt() * 0.5
        qdensity = minimum[:, self.density_idx]
        rdensity = density[idx]
        density_features = torch.cat((
            torch.log1p(rdensity),
            torch.log1p(qdensity)[:, None].expand_as(rdensity),
            torch.log((rdensity + 0.15) / (qdensity[:, None] + 0.15)),
            torch.log1p(minimum[:, :, None] / (rdensity + 0.15)),
        ), 2)
        geom = self._geometry(space, neighbor, diff)
        other = torch.stack((
            torch.log1p(geographical),
            torch.log1p(terrain),
            torch.log1p(lower / 60),
            torch.log1p(elev / (5 + lower * grad)),
            torch.log1p((elev - lower * grad).abs() / 12),
            torch.log1p((diff[:, :, 1] + diff[:, :, 2]).abs() / 90),
            torch.log1p((diff[:, :, 1] - diff[:, :, 2]).abs() / 90),
            torch.log1p(minimum / (minimum[:, :1] + 0.15)),
            (diff[:, :, 3] == 0).float(),
            (diff[:, :, 5] == 0).float(),
            (neighbor[:, :, 3] == 0).float(),
            (space[:, 3:4] == 0).float().expand_as(minimum),
            (diff[:, :, 0] == 0).float(),
            (diff[:, :, 1] == 0).float(),
            (diff[:, :, 2] == 0).float(),
            (diff[:, :, 4] == 0).float(),
            (diff[:, :, 6:9].abs().sum(2) == 0).float(),
        ), 2)
        pair = torch.cat((
            minimum[:, :, None], torch.log1p(distances),
            torch.log1p(absolute), torch.asinh(norm) * 0.45,
            same, other, density_features, geom,
        ), 2)
        fixed = torch.cat((
            torch.exp(-distances * 0.65),
            torch.exp(-distances * 1.7),
            torch.exp(-minimum[:, :, None] * 3.0),
            torch.exp(-minimum[:, :, None] * 0.30),
            torch.exp(-minimum[:, :, None] / (qdensity[:, None, 1:2] + 0.1)),
            torch.exp(-minimum[:, :, None] / (rdensity[:, :, 1:2] + 0.1)),
        ), 2)
        return pair, labels, fixed

    @torch.no_grad()
    def _training_pairs(self, space):
        n = len(space)
        best_parts, index_parts = [], []
        for i in range(0, n, 192):
            rows = torch.arange(i, min(i + 192, n), device=self.device)
            best, idx = self._nearest(space[i:i + 192], self.reference, rows)
            best_parts.append(best)
            index_parts.append(idx)
        best = torch.cat(best_parts)
        idx = torch.cat(index_parts)
        self.density = (best[:, self.density_idx] + 1e-6).sqrt().contiguous()
        parts = []
        for i in range(0, n, 32):
            parts.append(self._pairs(
                space[i:i + 32], self.reference, best[i:i + 32],
                idx[i:i + 32], self.density
            ))
        return tuple(torch.cat([p[j] for p in parts], 0) for j in range(3))

    def _train_local(self, data, query, bases, y, contextual):
        pair, labels, fixed = data
        device = self.device
        model = _Local(
            pair.shape[-1], query.shape[-1], bases.shape[-1],
            fixed.shape[-1], ensemble=10, heads=24 if contextual else 16,
            width=96 if contextual else 80, contextual=contextual
        ).to(device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.0019, weight_decay=0.028,
            fused=device.type == "cuda"
        )
        epochs = 43 if contextual else 36
        n = len(y)
        rank = torch.arange(self.k, device=device)[None]
        for epoch in range(epochs):
            if epoch < 4:
                factor = (epoch + 1) / 4
            else:
                factor = 0.065 + 0.935 * (
                    0.5 + 0.5 * math.cos(math.pi * (epoch - 4) / (epochs - 5))
                )
            opt.param_groups[0]["lr"] = 0.0019 * factor
            model.train()
            for idx in torch.randperm(n, device=device).split(144):
                b = len(idx)
                opt.zero_grad(set_to_none=True)
                choice = torch.randint(bases.shape[0], (b,), device=device)
                base = bases[choice, idx]
                p = pair[idx]
                lab = labels[idx]
                f = fixed[idx]
                if epoch < epochs - 5:
                    drop = torch.rand(b, 1, device=device) * 0.18
                    keep = torch.rand(b, self.k, device=device) >= drop
                    keep = keep | (rank >= self.k - 4)
                    lab = lab * keep[:, :, None]
                logits = model(p, lab, f, query[idx], base)
                target = y[idx][None].expand(model.ensemble, -1)
                loss = F.cross_entropy(
                    logits.flatten(0, 1), target.reshape(-1),
                    label_smoothing=0.003
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        return model.eval().requires_grad_(False)

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._graph = None
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self._constants()
        a = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32), device=self.device
        )
        y = torch.as_tensor(
            np.ascontiguousarray(y_train, dtype=np.int64), device=self.device
        )
        self.k = 88
        self.density_idx = torch.tensor([0, 3, 11, 31], device=self.device)
        self._make_lattice(a)
        numeric, _, raw_u, _ = self._raw(a)
        self.mean = numeric.mean(0)
        self.std = numeric.std(0).clamp_min(1e-5)
        self.u_mean = raw_u.mean(0)
        self.u_std = raw_u.std(0).clamp_min(1e-5)
        x, u, space, query = self._features(a)
        self.reference = self._reference(space, y)
        data = self._training_pairs(space)

        n = len(y)
        all_bases = []
        for repeat in range(2):
            folds = torch.empty(n, dtype=torch.long, device=self.device)
            for c in range(7):
                idx = torch.where(y == c)[0]
                idx = idx[torch.randperm(len(idx), device=self.device)]
                folds[idx] = torch.arange(len(idx), device=self.device) % 6
            oof = None
            for fold in range(6):
                tr = torch.where(folds != fold)[0]
                va = torch.where(folds == fold)[0]
                pred = self._train_base(
                    x[tr], u[tr], y[tr], val=(x[va], u[va])
                )
                if oof is None:
                    oof = pred.new_empty((n,) + pred.shape[1:])
                oof[va] = pred
            all_bases.append(oof)
        bases = torch.stack(all_bases)
        self.locals = [
            self._train_local(data, query, bases, y, True),
            self._train_local(data, query, bases, y, False),
        ]
        del data, bases, all_bases
        self.models = self._train_base(x, u, y)
        if self.device.type == "cuda":
            self._capture(a[:1])
        return self

    @torch.no_grad()
    def _infer(self, a):
        x, u, space, query = self._features(a)
        base = self._base_statistics([model(x, u) for model in self.models])
        best, idx = self._nearest(space, self.reference)
        pair, labels, fixed = self._pairs(
            space, self.reference, best, idx, self.density
        )
        probabilities = [
            model(pair, labels, fixed, query, base).softmax(-1).mean(0)
            for model in self.locals
        ]
        blended = (
            0.49 * probabilities[0] + 0.44 * probabilities[1]
            + 0.07 * base[:, :, 1]
        )
        return blended.argmax(1)

    @torch.no_grad()
    def _capture(self, example):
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
