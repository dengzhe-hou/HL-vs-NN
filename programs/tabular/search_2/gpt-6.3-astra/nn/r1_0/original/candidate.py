import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _NumericEncoder(nn.Module):
    def __init__(self, x, mode, scale):
        super().__init__()
        self.mode = mode
        self.n = min(24, x.shape[1])
        if mode == 0:
            self.out_dim = 0
            return

        self.width = 12
        if mode == 1:
            self.freq = nn.Parameter(
                torch.randn(self.n, 16, device=x.device) * scale
            )
            d = 32
        else:
            q = torch.linspace(0.002, 0.998, 33, device=x.device)
            bounds = torch.quantile(x[:, :self.n], q, dim=0).T.contiguous()
            left = bounds[:, :-1]
            delta = (bounds[:, 1:] - left).clamp_min(0.025)
            self.register_buffer("left", left)
            self.register_buffer("inv_delta", delta.reciprocal())
            d = 32

        self.weight = nn.Parameter(
            torch.randn(self.n, d, self.width, device=x.device)
            * math.sqrt(2.0 / d)
        )
        self.bias = nn.Parameter(
            torch.zeros(self.n, self.width, device=x.device)
        )
        self.out_dim = self.n * self.width

    def forward(self, x):
        z = x[:, :self.n, None]
        if self.mode == 1:
            z = z * self.freq * (2.0 * math.pi)
            z = torch.cat((torch.sin(z), torch.cos(z)), dim=2)
        else:
            z = ((z - self.left) * self.inv_delta).clamp(0.0, 1.0)
            z = z - 0.5

        z = torch.bmm(z.transpose(0, 1), self.weight).transpose(0, 1)
        return F.silu(z + self.bias).flatten(1)


class _ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.BatchNorm1d(width)
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout * 0.5)

    def forward(self, x):
        z = self.norm(x)
        z = self.fc1(z)
        z = self.drop1(F.silu(z))
        z = self.drop2(self.fc2(z))
        return x + z


class _TabularNet(nn.Module):
    def __init__(self, x, mode, scale, width, dropout, depth):
        super().__init__()
        self.encoder = _NumericEncoder(x, mode, scale)
        self.mode = mode
        self.input = nn.Linear(x.shape[1] + self.encoder.out_dim, width)
        self.blocks = nn.ModuleList(
            [_ResidualBlock(width, dropout) for _ in range(depth)]
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(width, 7),
        )

    def forward(self, x, pair=None, labels=None):
        if self.mode:
            x = torch.cat((x, self.encoder(x)), dim=1)
        x = self.input(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


class _NeighborhoodNet(nn.Module):
    def __init__(self, x, pair_dim, variant, scale):
        super().__init__()
        self.variant = variant
        self.groups = 3
        self.heads = 12
        self.encoder = _NumericEncoder(x, 1 if variant else 0, scale)

        self.pair_net = nn.Sequential(
            nn.Linear(pair_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, self.heads),
        )

        self.null_score = nn.Parameter(
            torch.full((1, self.groups, 1, self.heads), -1.0)
        )
        self.evidence_weight = nn.Parameter(
            torch.full((self.groups, self.heads), -3.0)
        )

        local_dim = self.groups * self.heads * 7 * 2
        self.local = nn.Sequential(
            nn.Linear(local_dim, 192),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.15),
        )

        self.query = nn.Sequential(
            nn.Linear(x.shape[1] + self.encoder.out_dim, 192),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.12),
        )

        self.combine = nn.Linear(384, 256)
        self.blocks = nn.ModuleList(
            [_ResidualBlock(256, 0.18) for _ in range(2)]
        )
        self.output = nn.Sequential(
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 7),
        )

    def forward(self, x, pair, labels):
        b, g, k, d = pair.shape
        score = self.pair_net(pair)
        if self.training:
            mask = torch.rand(
                (b, g, k, 1), device=pair.device
            ) < (0.12 if self.variant else 0.08)
            score = score.masked_fill(mask, -30.0)

        null = self.null_score.expand(b, -1, -1, -1)
        attention = torch.softmax(
            torch.cat((score, null), dim=2), dim=2
        )[:, :, :k, :]

        lab = labels.reshape(b * g, k, 7)
        weighted = torch.bmm(
            attention.reshape(b * g, k, self.heads).transpose(1, 2),
            lab,
        ).reshape(b, g, self.heads, 7)

        density = torch.bmm(
            torch.sigmoid(score).reshape(
                b * g, k, self.heads
            ).transpose(1, 2),
            lab,
        ).reshape(b, g, self.heads, 7)

        density = torch.log1p(density)
        local = torch.cat(
            (torch.sqrt(weighted + 0.0001), density * 0.5), dim=3
        )
        local = self.local(local.flatten(1))

        if self.variant:
            x = torch.cat((x, self.encoder(x)), dim=1)

        query = self.query(x)
        h = self.combine(torch.cat((query, local), dim=1))
        for block in self.blocks:
            h = block(h)

        evidence = (
            F.softplus(self.evidence_weight)[None, :, :, None]
            * torch.log(weighted + 0.025)
        ).sum(dim=(1, 2))

        return self.output(h) + evidence


class Classifier:
    def __init__(self):
        self.models = []
        self.batch_size = 64
        self.neighbor_count = 32
        self.n_groups = 5

    @staticmethod
    def _engineer(a):
        e, aspect, slope, h, v, road, s9, s12, s15, fire = a[:, :10].unbind(1)

        angle = aspect * (math.pi / 180.0)
        inclination = slope * (math.pi / 180.0)
        sn = torch.sin(angle)
        cs = torch.cos(angle)
        grade = torch.sin(inclination)
        hydro_dist = torch.sqrt(h.square() + v.square() + 1.0)

        features = [
            e,
            h,
            v,
            road,
            fire,
            slope,
            s9,
            s12,
            s15,
            sn,
            cs,
            e - v,
            hydro_dist,
            road - fire,
            road + fire,
            h + road,
            h + fire,
            road - h,
            fire - h,
            sn * grade,
            cs * grade,
            torch.atan2(v, h + 1.0),
            torch.log1p(h),
            torch.asinh(v / 20.0),
            aspect,
            torch.log1p(road),
            torch.log1p(fire),
            torch.abs(v),
            (s9 + s12 + s15) / 3.0,
            s9 - s15,
            s9 - s12,
            s12 - s15,
            torch.minimum(road, fire),
            torch.maximum(road, fire),
            torch.minimum(h, torch.minimum(road, fire)),
            (h + road + fire) / 3.0,
            e + v,
            e - hydro_dist * 0.1,
            e + hydro_dist * 0.1,
            torch.cos(inclination),
            v / (hydro_dist + 5.0),
            h / (hydro_dist + 5.0),
            torch.log1p(hydro_dist),
            torch.log1p(torch.abs(road - fire)),
            torch.abs(road - fire),
            torch.abs(road - h),
            torch.abs(fire - h),
            torch.sqrt(road.square() + fire.square() + 1.0),
            torch.sqrt(road.square() + h.square() + 1.0),
            torch.sqrt(fire.square() + h.square() + 1.0),
            e / (1.0 + slope),
            (s9 + s15) * 0.5 - s12,
        ]
        return torch.stack(features, dim=1)

    def _features(self, a):
        continuous = (self._engineer(a) - self.mean) / self.std
        continuous = continuous.clamp(-5.0, 5.0)
        wilderness = a[:, 10:14]
        soil = a[:, 14:54]

        return torch.cat(
            (
                continuous,
                wilderness * 2.0,
                soil * 3.5,
                (continuous[:, :1] * wilderness) * 1.5,
            ),
            dim=1,
        )

    @staticmethod
    def _descriptors(a):
        e, aspect, slope, h, v, road, s9, s12, s15, fire = a[:, :10].unbind(1)
        angle = aspect * (math.pi / 180.0)
        sn = torch.sin(angle)
        cs = torch.cos(angle)
        soil = a[:, 14:54].argmax(1).float()
        wild = a[:, 10:14].argmax(1).float()
        return torch.stack(
            (
                e,
                road,
                fire,
                h,
                v,
                e - v,
                slope,
                sn,
                cs,
                s9,
                s12,
                s15,
                soil,
                wild,
                torch.sqrt(h.square() + v.square() + 1.0),
            ),
            dim=1,
        ).contiguous()

    def _neighbor_indices(self, q, ref, exclude=None):
        def difference(j, unit):
            return torch.abs(
                q[:, j, None] - ref[None, :, j]
            ) / unit

        de = difference(0, 35.0)
        dr = difference(1, 175.0)
        df = difference(2, 175.0)
        dh = difference(3, 95.0)
        dv = difference(4, 35.0)
        dw = (q[:, 13, None] != ref[None, :, 13]).float()
        ds = (q[:, 12, None] != ref[None, :, 12]).float()

        spatial = de + dr + df
        terrain = (
            0.65 * dh
            + 0.5 * dv
            + 0.25 * difference(5, 35.0)
        )

        d0 = spatial + 0.25 * terrain + 6.0 * dw
        d1 = (
            1.35 * de
            + 0.62 * (dr + df)
            + terrain
            + 2.4 * ds
            + 6.0 * dw
        )
        d2 = (
            1.5 * de
            + 0.32 * (dr + df)
            + 0.55 * dh
            + 0.4 * dv
            + 0.35 * difference(6, 8.0)
            + 0.25 * difference(9, 25.0)
            + 0.25 * difference(10, 25.0)
            + 0.25 * difference(11, 35.0)
            + 3.8 * ds
            + 5.0 * dw
        )

        result = []
        for dist in (d0, d1, d2):
            if exclude is not None:
                dist.scatter_(1, exclude[:, None], float("inf"))
            result.append(
                torch.topk(
                    dist,
                    self.neighbor_count,
                    dim=1,
                    largest=False,
                    sorted=True,
                ).indices
            )
        return torch.stack(result, dim=1)

    def _pair_features(self, q, ref, indices):
        neighbor = ref[indices]
        query = q[:, None, None, :]
        delta = neighbor - query
        absolute = delta.abs()

        units = self.pair_units
        normalized = absolute[..., :12] / units
        logdiff = torch.log1p(normalized)
        signed = torch.asinh(delta[..., :7] / units[:7])
        same_soil = (absolute[..., 12] == 0).float()
        same_wild = (absolute[..., 13] == 0).float()

        de = normalized[..., 0]
        dr = normalized[..., 1]
        df = normalized[..., 2]
        dh = normalized[..., 3]
        dv = normalized[..., 4]

        angular = (
            neighbor[..., 7] * query[..., 7]
            + neighbor[..., 8] * query[..., 8]
        )
        ratio = torch.minimum(dr, df) / (torch.maximum(dr, df) + 0.1)
        spatial = de + dr + df
        full = spatial + dh + dv
        rank = self.rank_features.expand(
            q.shape[0], 3, -1, -1
        )

        extras = torch.stack(
            (
                same_soil,
                same_wild,
                angular,
                ratio,
                torch.log1p(spatial),
                torch.log1p(full),
                torch.log1p(torch.maximum(dr, df)),
                torch.log1p(absolute[..., 14] / 95.0),
                torch.exp(-de),
                torch.exp(-dr),
                torch.exp(-df),
                torch.exp(-dh),
                torch.exp(-dv),
                torch.exp(-spatial * 0.5),
                torch.exp(-full * 0.3),
                (absolute[..., 0] <= 5.0).float(),
                (absolute[..., 1] <= 45.0).float(),
                (absolute[..., 2] <= 45.0).float(),
                (absolute[..., 3] <= 30.0).float(),
                torch.log1p(
                    torch.abs(delta[..., 1] - delta[..., 2]) / 175.0
                ),
                torch.log1p(
                    torch.abs(delta[..., 1] + delta[..., 2]) / 175.0
                ),
            ),
            dim=-1,
        )

        return torch.cat((logdiff, signed, extras, rank), dim=-1)

    @torch.no_grad()
    def _make_neighborhood(self, q, ref, ref_y, exclude_self):
        parts = []
        label_parts = []
        for start in range(0, len(q), 256):
            stop = min(start + 256, len(q))
            qi = q[start:stop]
            exclude = None
            if exclude_self:
                exclude = torch.arange(
                    start, stop, device=self.device
                )
            indices = self._neighbor_indices(qi, ref, exclude)
            parts.append(self._pair_features(qi, ref, indices))
            label_parts.append(ref_y[indices])
        return torch.cat(parts, dim=0), torch.cat(label_parts, dim=0)

    def _build(self, group, x, pair_dim, rep):
        if group == 0:
            model = _TabularNet(
                x, 0, 1.0, 256, 0.20, 3
            )
        elif group == 1:
            scales = (0.55, 1.25, 0.85, 1.8)
            model = _TabularNet(
                x,
                1,
                scales[rep % len(scales)],
                256,
                0.18,
                3,
            )
        elif group == 2:
            model = _TabularNet(
                x, 2, 1.0, 256, 0.20, 3
            )
        elif group == 3:
            model = _NeighborhoodNet(
                x, pair_dim, 0, 1.0
            )
        else:
            model = _NeighborhoodNet(
                x, pair_dim, 1, (0.6, 1.2, 0.9)[rep % 3]
            )
        return model.to(self.device)

    def _train_one(self, group, x, y, pair, local_y, rep):
        model = self._build(group, x, pair.shape[-1], rep)
        neighborhood = group >= 3
        epochs = (62, 55, 60, 48, 48)[group]
        batch = 256
        max_lr = (0.0026, 0.002, 0.0024, 0.002, 0.0018)[group]

        if rep % 2:
            max_lr *= 0.85
            epochs += 6

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=max_lr,
            weight_decay=0.012,
            fused=self.device == "cuda",
        )

        n = len(y)
        steps = math.ceil(n / batch)
        total = steps * epochs
        warmup = max(1, int(total * 0.07))
        step = 0
        smoothing = 0.008 if neighborhood else 0.012

        model.train()
        for epoch in range(epochs):
            order = torch.randperm(n, device=self.device)
            batches = order.split(batch)
            if len(batches[-1]) == 1:
                batches = list(batches)
                batches[-2] = torch.cat((batches[-2], batches[-1]))
                batches.pop()

            for idx in batches:
                if step < warmup:
                    lr = max_lr * (0.12 + 0.88 * step / warmup)
                else:
                    progress = (step - warmup) / max(1, total - warmup)
                    lr = max_lr * (
                        0.045 + 0.955 * 0.5 *
                        (1.0 + math.cos(math.pi * progress))
                    )
                optimizer.param_groups[0]["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                if neighborhood:
                    logits = model(x[idx], pair[idx], local_y[idx])
                else:
                    logits = model(x[idx])
                loss = F.cross_entropy(
                    logits, y[idx], label_smoothing=smoothing
                )
                loss.backward()
                optimizer.step()
                step += 1

            if epoch % 8 == 7:
                if self.device == "cuda":
                    torch.cuda.synchronize()
                if time.perf_counter() >= self.deadline:
                    break

        model.eval()
        model.requires_grad_(False)
        return model

    @torch.no_grad()
    def _model_logits(self, model, group, x, pair, labels):
        output = []
        for start in range(0, len(x), 256):
            stop = start + 256
            if group >= 3:
                output.append(
                    model(
                        x[start:stop],
                        pair[start:stop],
                        labels[start:stop],
                    )
                )
            else:
                output.append(model(x[start:stop]))
        return torch.cat(output, dim=0)

    @staticmethod
    def _calibration_features(mean_logits, mean_probs):
        logits = mean_logits - mean_logits.mean(dim=-1, keepdim=True)
        logp = mean_probs.clamp_min(1.0e-7).log()
        logp = logp - logp.mean(dim=-1, keepdim=True)
        return torch.cat((logits, logp), dim=1)

    def _fit_blender(self, features, y):
        m = features.shape[1]
        raw = nn.Parameter(
            torch.full((m,), -2.25, device=self.device)
        )
        offsets = nn.Parameter(
            torch.zeros((m, 7), device=self.device)
        )
        bias = nn.Parameter(torch.zeros(7, device=self.device))
        opt = torch.optim.Adam(
            [raw, offsets, bias], lr=0.035
        )

        for step in range(350):
            if step == 220:
                opt.param_groups[0]["lr"] = 0.01
            weights = F.softplus(raw[:, None] + offsets)
            scores = (features * weights[None]).sum(1) + bias
            loss = (
                F.cross_entropy(scores, y)
                + 0.0015 * offsets.square().mean()
                + 0.002 * bias.square().mean()
                + 0.0003 * raw.square().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        self.blend_weights = F.softplus(
            raw[:, None] + offsets
        ).detach()
        self.blend_bias = bias.detach()

    def fit(self, X_train, y_train, seed):
        started = time.perf_counter()
        self.deadline = started + 3850.0

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.set_float32_matmul_precision("highest")

        a = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32),
            device=self.device,
        ).clone()
        y = torch.as_tensor(
            np.ascontiguousarray(y_train, dtype=np.int64),
            device=self.device,
        ).clone()

        self.models = [[] for _ in range(self.n_groups)]
        engineered = self._engineer(a)
        self.mean = engineered.mean(0)
        self.std = engineered.std(0).clamp_min(1.0e-5)
        x = self._features(a)
        desc = self._descriptors(a)
        onehot = F.one_hot(y, num_classes=7).float()

        self.pair_units = torch.tensor(
            [
                35.0, 175.0, 175.0, 95.0, 35.0, 35.0,
                8.0, 1.0, 1.0, 25.0, 25.0, 35.0,
            ],
            dtype=torch.float32,
            device=self.device,
        )

        rank = torch.arange(
            self.neighbor_count,
            dtype=torch.float32,
            device=self.device,
        )
        self.rank_features = torch.stack(
            (
                torch.log1p(rank) / math.log(self.neighbor_count),
                1.0 / (rank + 1.0),
                (rank == 0).float(),
            ),
            dim=-1,
        )[None, None]

        self.reference = desc
        self.reference_y = onehot
        n = len(y)

        rng = np.random.default_rng(int(seed))
        fold_count = 5
        fold_ids = np.empty(n, dtype=np.int64)
        y_np = np.asarray(y_train)
        for c in range(7):
            indices = np.flatnonzero(y_np == c)
            rng.shuffle(indices)
            fold_ids[indices] = np.arange(len(indices)) % fold_count

        folds = torch.as_tensor(fold_ids, device=self.device)
        oof_logits = torch.zeros(
            n, self.n_groups, 7, device=self.device
        )
        oof_probs = torch.zeros_like(oof_logits)
        oof_counts = torch.zeros(
            n, self.n_groups, 1, device=self.device
        )

        repetitions = 2 if self.device == "cuda" else 1
        full_repetitions = 4 if self.device == "cuda" else 1

        for fold in range(fold_count):
            if time.perf_counter() >= self.deadline:
                break

            tr = torch.where(folds != fold)[0]
            va = torch.where(folds == fold)[0]

            xt = x[tr]
            yt = y[tr]
            xv = x[va]
            dt = desc[tr]
            lt = onehot[tr]

            pair_train, labels_train = self._make_neighborhood(
                dt, dt, lt, True
            )
            pair_val, labels_val = self._make_neighborhood(
                desc[va], dt, lt, False
            )

            for rep in range(repetitions):
                for group in (3, 4, 1, 2, 0):
                    if (
                        time.perf_counter() >= self.deadline
                        and any(self.models)
                    ):
                        break

                    model = self._train_one(
                        group,
                        xt,
                        yt,
                        pair_train,
                        labels_train,
                        rep + fold * repetitions,
                    )
                    self.models[group].append(model)
                    logits = self._model_logits(
                        model, group, xv, pair_val, labels_val
                    )
                    oof_logits[va, group] += logits
                    oof_probs[va, group] += logits.softmax(dim=1)
                    oof_counts[va, group] += 1.0

                if time.perf_counter() >= self.deadline:
                    break

            del pair_train, labels_train, pair_val, labels_val

        self.active_groups = [
            i for i in range(self.n_groups) if self.models[i]
        ]

        counts = oof_counts[:, self.active_groups]
        eligible = (counts.squeeze(-1) > 0).all(dim=1)
        if int(eligible.sum().item()) >= 500:
            mean_logits = (
                oof_logits[eligible][:, self.active_groups]
                / counts[eligible]
            )
            mean_probs = (
                oof_probs[eligible][:, self.active_groups]
                / counts[eligible]
            )
            calibration = self._calibration_features(
                mean_logits, mean_probs
            )
            self._fit_blender(calibration, y[eligible])
        else:
            size = 2 * len(self.active_groups)
            self.blend_weights = torch.full(
                (size, 7), 1.0 / size, device=self.device
            )
            self.blend_bias = torch.zeros(7, device=self.device)

        if time.perf_counter() < self.deadline:
            pair_all, labels_all = self._make_neighborhood(
                desc, desc, onehot, True
            )
            for rep in range(full_repetitions):
                for group in (3, 4, 1, 2, 0):
                    if time.perf_counter() >= self.deadline:
                        break
                    if group not in self.active_groups:
                        continue
                    model = self._train_one(
                        group,
                        x,
                        y,
                        pair_all,
                        labels_all,
                        rep + fold_count * repetitions,
                    )
                    self.models[group].append(model)
                if time.perf_counter() >= self.deadline:
                    break
            del pair_all, labels_all

        if self.device == "cuda":
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def _predict_block(self, a):
        x = self._features(a)
        q = self._descriptors(a)
        indices = self._neighbor_indices(q, self.reference)
        pair = self._pair_features(q, self.reference, indices)
        labels = self.reference_y[indices]

        all_logits = []
        all_probs = []
        for group in self.active_groups:
            models = self.models[group]
            logits_sum = torch.zeros(
                (len(a), 7), device=self.device
            )
            probs_sum = torch.zeros_like(logits_sum)
            for model in models:
                if group >= 3:
                    z = model(x, pair, labels)
                else:
                    z = model(x)
                logits_sum.add_(z)
                probs_sum.add_(z.softmax(dim=1))
            all_logits.append(logits_sum / len(models))
            all_probs.append(probs_sum / len(models))

        features = self._calibration_features(
            torch.stack(all_logits, dim=1),
            torch.stack(all_probs, dim=1),
        )
        scores = (
            features * self.blend_weights[None]
        ).sum(dim=1) + self.blend_bias
        return scores.argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        output = []
        b = self.batch_size
        for start in range(0, n, b):
            block = X[start:start + b]
            count = len(block)
            if count < b:
                padded = np.empty((b, 54), dtype=np.float32)
                padded[:count] = block
                padded[count:] = block[0]
                block = padded
            a = torch.as_tensor(
                np.ascontiguousarray(block), device=self.device
            )
            output.append(self._predict_block(a)[:count])
        return torch.cat(output).cpu().numpy().astype(
            np.int64, copy=False
        )
