import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Transform:
    def _numeric(self, X):
        a = np.asarray(X, dtype=np.float64)
        e, az, sl, h, v, r, m, n, p, f = a[:, :10].T
        angle = az * (math.pi / 180.0)
        slope = sl * (math.pi / 180.0)
        ca = np.cos(angle)
        sa = np.sin(angle)
        ss = np.sin(slope)
        soil = np.argmax(a[:, 14:54], axis=1)
        water = np.hypot(h, v)
        z = np.column_stack((
            e, az, sl, h, v, r, m, n, p, f,
            ca, sa, ss * ca, ss * sa,
            e - v, e + v, np.abs(v), water,
            v / (h + 30.0),
            np.log1p(h), np.log1p(r), np.log1p(f),
            np.log1p(np.abs(v)),
            (r + f) * 0.5, r - f, np.abs(r - f),
            r + h, r - h, f + h, f - h,
            np.minimum(r, f), np.maximum(r, f),
            (m + n + p) / 3.0, m - p, n - m, n - p,
            soil.astype(np.float64),
            np.sqrt(np.maximum(0.0, h)),
            np.sign(v) * np.sqrt(np.abs(v)),
        ))
        coords = np.column_stack((
            e, r, f, h, v, e - v, sl, ca, sa,
            m, n, p, ss * ca, ss * sa,
            (r + f) * 0.5, (r - f) * 0.5,
            water, soil, np.argmax(a[:, 10:14], axis=1),
        ))
        return z, coords

    def fit(self, X):
        z, _ = self._numeric(X)
        self.mean = z.mean(axis=0)
        self.std = np.maximum(z.std(axis=0), 1e-5)
        self.selected = np.array([
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
            14, 17, 23, 24, 36
        ])
        self.rank_data = []
        for j in self.selected:
            values, counts = np.unique(z[:, j], return_counts=True)
            ranks = (np.cumsum(counts) - 0.5 * counts) / len(z)
            self.rank_data.append((values, ranks))
        self.centers = np.linspace(0.0, 1.0, 19, dtype=np.float64)
        freq = np.asarray(X[:, 14:54], dtype=np.float64).mean(axis=0)
        self.soil_scale = np.clip(
            1.15 / np.sqrt(freq + 0.035), 2.0, 4.5
        )
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        z, coords = self._numeric(X)
        standard = np.clip((z - self.mean) / self.std, -5.0, 5.0)
        ranks = np.column_stack([
            np.interp(z[:, j], values, q)
            for j, (values, q) in zip(self.selected, self.rank_data)
        ])
        base = np.concatenate((
            standard,
            (ranks - 0.5) * 2.5,
            X[:, 10:14] * 2.5,
            X[:, 14:54] * self.soil_scale,
        ), axis=1)
        distance = (ranks[:, :, None] - self.centers[None, None, :]) * 18.0
        local = np.exp(-0.5 * (distance / 0.85) ** 2)
        local = local.reshape(len(X), -1) * 1.7
        full = np.concatenate((base, local), axis=1)
        return (
            np.ascontiguousarray(base, dtype=np.float32),
            np.ascontiguousarray(full, dtype=np.float32),
            np.ascontiguousarray(coords, dtype=np.float32),
        )


class _Residual(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
            nn.Dropout(dropout * 0.45),
        )

    def forward(self, x):
        return x + self.layers(x)


class _Tabular(nn.Module):
    def __init__(self, dim, width, dropout, depth):
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(dim, width, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.blocks = nn.Sequential(*[
            _Residual(width, dropout) for _ in range(depth)
        ])
        self.output = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(width, 7),
        )

    def forward(self, x, pair=None, labels=None):
        x = self.blocks(self.input(x))
        return self.output(x), None


class _Neighborhood(nn.Module):
    def __init__(self, dim, pair_dim, variant):
        super().__init__()
        self.variant = variant
        self.heads = 8
        width = 160 if variant == 0 else 192
        pair_width = 64 if variant == 0 else 96
        dropout = 0.28 if variant == 0 else 0.32
        self.encoder = nn.Sequential(
            nn.Linear(dim, width, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Dropout(dropout * 0.55),
            _Residual(width, dropout),
            nn.BatchNorm1d(width),
            nn.SiLU(),
        )
        self.base = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(width, 7),
        )
        self.query = nn.Sequential(
            nn.Linear(width, 16),
            nn.Tanh(),
        )
        self.pair_input = nn.Linear(pair_dim, pair_width)
        self.conditional = nn.Linear(16, pair_width, bias=False)
        self.pair_net = nn.Sequential(
            nn.SiLU(),
            nn.Linear(pair_width, pair_width),
            nn.SiLU(),
            nn.Linear(pair_width, self.heads),
        )
        self.context = nn.Sequential(
            nn.Linear(width, 24),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.register_buffer(
            "identity", torch.eye(7, dtype=torch.float32)
        )
        self.register_buffer(
            "prior_weights",
            torch.tensor([
                [0.90, 0.00, 0.00],
                [0.45, 0.00, 0.00],
                [0.00, 0.80, 0.00],
                [0.00, 0.35, 0.00],
                [0.00, 0.00, 0.75],
                [0.00, 0.00, 0.35],
                [0.25, 0.25, 0.20],
                [0.00, 0.00, 0.00],
            ], dtype=torch.float32)
        )
        self.shared = nn.Sequential(
            nn.Linear(3 * self.heads + 2 * self.heads + 24 + 7 + 2, 96),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        if variant == 3:
            self.joint = nn.Sequential(
                nn.Linear(7 * self.heads * 2 + 24 + 7 + self.heads, 128),
                nn.BatchNorm1d(128),
                nn.SiLU(),
                nn.Dropout(0.32),
                nn.Linear(128, 7),
            )
        self.logit_scale = nn.Parameter(torch.tensor(0.7))

    def forward(self, x, pair, labels):
        b = x.shape[0]
        hidden = self.encoder(x)
        base = self.base(hidden)
        context = self.context(hidden)
        q = self.query(hidden)
        h = self.pair_input(pair)
        h = h + self.conditional(q).unsqueeze(1)
        logits = self.pair_net(h)
        logits = logits - F.linear(pair[:, :, :3], self.prior_weights)
        if self.training:
            rate = torch.rand((b, 1, 1), device=x.device) * 0.30 + 0.03
            mask = torch.rand(
                (b, pair.shape[1], 1), device=x.device
            ) < rate
            mask[:, -1, :] = False
            logits = logits.masked_fill(mask, -10000.0)
        scores = logits.transpose(1, 2)
        weights = torch.softmax(scores, dim=-1)
        votes = torch.bmm(weights, labels)
        density = torch.logsumexp(scores, dim=-1)
        peak = weights.amax(dim=-1)
        log_votes = torch.log(votes + 0.003)
        class_features = torch.cat((
            votes.transpose(1, 2) * 3.0,
            log_votes.transpose(1, 2) * 0.65,
            torch.sqrt(votes.transpose(1, 2) + 1e-5) * 2.0,
            (density * 0.25).unsqueeze(1).expand(-1, 7, -1),
            peak.unsqueeze(1).expand(-1, 7, -1),
            context.unsqueeze(1).expand(-1, 7, -1),
            self.identity.unsqueeze(0).expand(b, -1, -1),
            base.unsqueeze(-1) * 0.4,
            F.log_softmax(base, dim=1).unsqueeze(-1) * 0.3,
        ), dim=-1)
        result = self.shared(class_features).squeeze(-1)
        result = result + self.logit_scale * base
        if self.variant == 3:
            joint_features = torch.cat((
                votes.reshape(b, -1) * 3.0,
                log_votes.reshape(b, -1) * 0.5,
                context, base * 0.4, density * 0.25,
            ), dim=1)
            result = result + self.joint(joint_features)
        return result, base


class Classifier:
    def __init__(self):
        self.models = []
        self.k_neighbors = 80
        self.inference_batch = 64

    def _tensor(self, a):
        return torch.as_tensor(a, device=self.device, dtype=torch.float32)

    def _dataset(self, X):
        return tuple(self._tensor(a) for a in self.transformer.transform(X))

    def _neighbors(self, query, support, exclude=None):
        count = min(self.k_neighbors, len(support) - int(exclude is not None))
        results = []
        block = 128
        for start in range(0, len(query), block):
            x = query[start:start + block]
            def delta(j):
                return (x[:, None, j] - support[None, :, j]).abs()

            de = delta(0)
            dr = delta(1)
            df = delta(2)
            dh = delta(3)
            dv = delta(4)
            dw = delta(18).ne(0).float()
            ds = delta(17).ne(0).float()
            da = delta(7).square() + delta(8).square()
            dsl = delta(6)
            d0 = (
                torch.log1p(de / 20.0) * 1.55
                + torch.log1p(dr / 70.0)
                + torch.log1p(df / 70.0)
                + torch.log1p(dh / 60.0) * 0.65
                + torch.log1p(dv / 18.0) * 0.55
                + ds * 0.65 + dw * 5.0
            )
            d1 = (
                (de / 55.0).square()
                + (dr / 240.0).square()
                + (df / 240.0).square()
                + (dh / 150.0).square()
                + (dv / 45.0).square()
                + da * 0.35 + (dsl / 18.0).square()
                + ds * 1.4 + dw * 20.0
            )
            d2 = (
                (de / 85.0).square()
                + (dr / 650.0).square()
                + (df / 650.0).square()
                + (dh / 200.0).square()
                + (dv / 60.0).square()
                + da * 1.15 + (dsl / 10.0).square()
                + (delta(9) / 42.0).square() * 0.3
                + (delta(11) / 55.0).square() * 0.3
                + ds * 3.5 + dw * 15.0
            )
            if exclude is not None:
                rows = torch.arange(len(x), device=self.device)
                cols = exclude[start:start + len(x)]
                d0[rows, cols] = float("inf")
                d1[rows, cols] = float("inf")
                d2[rows, cols] = float("inf")
            i0 = torch.topk(
                d0, count, dim=1, largest=False, sorted=True
            ).indices
            i1 = torch.topk(
                d1, count, dim=1, largest=False, sorted=True
            ).indices
            i2 = torch.topk(
                d2, count, dim=1, largest=False, sorted=True
            ).indices
            candidates = torch.cat((i0, i1, i2), dim=1)
            ranks = torch.arange(count, device=self.device, dtype=torch.float32)
            costs = torch.cat((ranks, ranks * 1.18 + 0.2, ranks * 1.55 + 0.4))
            cost = torch.full_like(d0, 1e6)
            cost.scatter_reduce_(
                1, candidates, costs[None, :].expand(len(x), -1),
                reduce="amin", include_self=True
            )
            chosen = torch.topk(
                cost, count, dim=1, largest=False, sorted=True
            ).indices
            results.append(chosen)
        return torch.cat(results, dim=0)

    def _pairs(self, query, support, indices):
        output = []
        for start in range(0, len(query), 512):
            x = query[start:start + 512, None, :]
            near = support[indices[start:start + 512]]
            diff = x - near
            ad = diff.abs()
            de, dr, df, dh, dv = [ad[:, :, j] for j in range(5)]
            same_soil = (ad[:, :, 17] == 0).float()
            same_area = (ad[:, :, 18] == 0).float()
            da = ad[:, :, 7].square() + ad[:, :, 8].square()
            dsl = ad[:, :, 6]
            spatial = (
                torch.log1p(de / 20.0) * 1.55
                + torch.log1p(dr / 70.0)
                + torch.log1p(df / 70.0)
                + torch.log1p(dh / 60.0) * 0.65
                + torch.log1p(dv / 18.0) * 0.55
                + (1.0 - same_soil) * 0.65
                + (1.0 - same_area) * 5.0
            )
            medium = torch.sqrt(
                (de / 55.0).square()
                + (dr / 240.0).square()
                + (df / 240.0).square()
                + (dh / 150.0).square()
                + (dv / 45.0).square()
                + da * 0.35
                + (dsl / 18.0).square()
                + (1.0 - same_soil) * 1.4
                + (1.0 - same_area) * 20.0
            )
            broad = torch.sqrt(
                (de / 85.0).square()
                + (dr / 650.0).square()
                + (df / 650.0).square()
                + (dh / 200.0).square()
                + (dv / 60.0).square()
                + da * 1.15
                + (dsl / 10.0).square()
                + (ad[:, :, 9] / 42.0).square() * 0.3
                + (ad[:, :, 11] / 55.0).square() * 0.3
                + (1.0 - same_soil) * 3.5
                + (1.0 - same_area) * 15.0
            )
            extras = torch.stack((
                spatial, medium.clamp_max(12.0), broad.clamp_max(12.0),
                same_soil, same_area, da * 0.5,
                (de < 8.0).float(), (de < 25.0).float(),
                (dr <= 31.0).float(), (df <= 31.0).float(),
                (dh <= 31.0).float(), (dv <= 10.0).float(),
                (dr <= 61.0).float() * (df <= 61.0).float(),
                torch.log1p(torch.maximum(dr, df) / 45.0),
                torch.log1p(torch.minimum(dr, df) / 45.0),
                torch.log1p((dr - df).abs() / 45.0),
                torch.log1p((de - dv).abs() / 15.0),
                torch.log1p((dr - dh).abs() / 45.0),
                torch.log1p((df - dh).abs() / 45.0),
                torch.log1p((dr + df + dh) / 80.0),
                ((near[:, :, 0] - 2700.0) / 400.0).clamp(-4.0, 4.0),
                (near[:, :, 3] / 400.0).clamp(0.0, 4.0),
                (near[:, :, 4] / 70.0).clamp(-4.0, 4.0),
                (near[:, :, 6] / 20.0).clamp(0.0, 4.0),
                near[:, :, 17] / 20.0 - 1.0,
            ), dim=-1)
            scaled = diff[:, :, :18] / self.pair_scales
            signed = torch.sign(scaled) * torch.log1p(scaled.abs())
            output.append(torch.cat((
                extras, signed.abs(), signed,
            ), dim=-1))
        return torch.cat(output, dim=0)

    def _prepare_neighbors(self, query, support, support_y, exclude=None):
        indices = self._neighbors(query, support, exclude)
        pair = self._pairs(query, support, indices)
        labels = F.one_hot(support_y[indices], num_classes=7).float()
        return pair, labels

    def _build(self, variant, dim, pair_dim):
        if variant == 2:
            return _Tabular(dim, 256, 0.34, 2).to(self.device)
        return _Neighborhood(dim, pair_dim, variant).to(self.device)

    @staticmethod
    def _input(data, variant):
        return data[0] if variant == 0 else data[1]

    @torch.no_grad()
    def _evaluate(self, model, x, pair, labels, variant):
        model.eval()
        result = []
        for start in range(0, len(x), 512):
            sl = slice(start, start + 512)
            if variant == 2:
                logits, _ = model(x[sl])
            else:
                logits, _ = model(x[sl], pair[sl], labels[sl])
            result.append(logits)
        return torch.cat(result, dim=0)

    def _train(self, variant, data, target, neighbors, run_seed,
               epochs, checkpoints=(), validation=None):
        torch.manual_seed(run_seed)
        x = self._input(data, variant)
        pair, labels = neighbors
        model = self._build(variant, x.shape[1], pair.shape[-1])
        lr = [0.0030, 0.0026, 0.0024, 0.0025][variant]
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=0.035,
            fused=self.device.type == "cuda"
        )
        batch_size = 256
        n = len(target)
        predictions = []
        completed = 0
        for epoch in range(epochs):
            if epoch > 0 and time.monotonic() >= self.deadline:
                break
            model.train()
            fraction = epoch / max(1, self.schedule_epochs - 1)
            multiplier = min(1.0, (epoch + 1) / 3.0)
            multiplier *= 0.12 + 0.88 * 0.5 * (
                1.0 + math.cos(math.pi * fraction)
            )
            for group in optimizer.param_groups:
                group["lr"] = lr * multiplier
            order = torch.randperm(n, device=self.device)
            chunks = list(order.split(batch_size))
            if len(chunks) > 1 and len(chunks[-1]) < 64:
                chunks[-2] = torch.cat((chunks[-2], chunks[-1]))
                chunks.pop()
            for idx in chunks:
                optimizer.zero_grad(set_to_none=True)
                xb = x[idx]
                yb = target[idx]
                if variant == 2:
                    logits, auxiliary = model(xb)
                else:
                    logits, auxiliary = model(xb, pair[idx], labels[idx])
                loss = F.cross_entropy(
                    logits, yb, label_smoothing=0.008 if variant == 2 else 0.003
                )
                if auxiliary is not None:
                    loss = loss + 0.18 * F.cross_entropy(auxiliary, yb)
                loss.backward()
                optimizer.step()
            completed = epoch + 1
            if completed in checkpoints and validation is not None:
                val_data, val_neighbors = validation
                vx = self._input(val_data, variant)
                vp, vl = val_neighbors
                predictions.append(
                    self._evaluate(model, vx, vp, vl, variant).cpu().numpy()
                )
            if self.device.type == "cuda" and completed % 4 == 0:
                torch.cuda.synchronize()
        model.eval()
        return model, predictions, completed

    @staticmethod
    def _probability(logits, temperature):
        a = logits.astype(np.float64) / temperature
        a -= a.max(axis=-1, keepdims=True)
        a = np.exp(a)
        return a / a.sum(axis=-1, keepdims=True)

    def _calibrate(self, oof, y):
        variants = sorted(oof)
        best_epoch = {}
        temperatures = {}
        prob = []
        row = np.arange(len(y))
        for variant in variants:
            logits = np.stack(oof[variant], axis=0)
            best_loss = float("inf")
            best = None
            for j, epoch in enumerate(self.checkpoints):
                for temp in (0.80, 0.90, 1.0, 1.10, 1.20, 1.35, 1.50):
                    p = self._probability(logits[j], temp)
                    loss = -np.log(p[row, y] + 1e-12).mean()
                    if loss < best_loss:
                        best_loss = loss
                        best = (epoch, temp, p)
            best_epoch[variant] = best[0]
            temperatures[variant] = best[1]
            prob.append(best[2])
        correct = np.stack([p[row, y] for p in prob], axis=1)
        weights = np.full(len(variants), 1.0 / len(variants))
        for _ in range(250):
            mixture = np.maximum(correct @ weights, 1e-12)
            update = (correct / mixture[:, None]).mean(axis=0)
            weights *= update
            weights = 0.997 * weights / weights.sum() + 0.003 / len(weights)
        weights = 0.90 * weights + 0.10 / len(weights)
        return (
            best_epoch,
            temperatures,
            {v: float(w) for v, w in zip(variants, weights)}
        )

    def fit(self, X_train, y_train, seed):
        start_time = time.monotonic()
        self.deadline = start_time + 3970.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.models = []
        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int64)
        rng = np.random.default_rng(int(seed))
        self.pair_scales = self._tensor(np.array([
            25.0, 85.0, 85.0, 60.0, 20.0, 25.0,
            7.0, 0.5, 0.5, 20.0, 20.0, 25.0,
            0.15, 0.15, 75.0, 75.0, 60.0, 5.0,
        ], dtype=np.float32))
        self.schedule_epochs = 64
        self.checkpoints = (20, 36, 50, 64)
        variants = (0, 1, 2, 3)
        self.transformer = _Transform().fit(X_train)
        all_data = self._dataset(X_train)
        all_y = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        n = len(y_train)
        folds = 4
        fold_id = np.empty(n, dtype=np.int64)
        for c in range(7):
            ids = np.flatnonzero(y_train == c)
            rng.shuffle(ids)
            fold_id[ids] = np.arange(len(ids)) % folds

        oof_parts = {v: [[] for _ in self.checkpoints] for v in variants}
        truth_parts = []
        epoch_times = {}
        for fold in range(folds):
            elapsed = time.monotonic() - start_time
            if fold > 0 and elapsed > 1350.0:
                break
            tr_np = np.flatnonzero(fold_id != fold)
            va_np = np.flatnonzero(fold_id == fold)
            tr = torch.as_tensor(tr_np, device=self.device, dtype=torch.long)
            va = torch.as_tensor(va_np, device=self.device, dtype=torch.long)
            train_data = tuple(a[tr] for a in all_data)
            val_data = tuple(a[va] for a in all_data)
            train_y = all_y[tr]
            train_neighbors = self._prepare_neighbors(
                train_data[2], train_data[2], train_y,
                torch.arange(len(tr), device=self.device)
            )
            val_neighbors = self._prepare_neighbors(
                val_data[2], train_data[2], train_y
            )
            fold_predictions = {}
            for variant in variants:
                before = time.monotonic()
                model, preds, completed = self._train(
                    variant, train_data, train_y, train_neighbors,
                    int(seed) + 10007 * (fold + 1) + 317 * variant,
                    self.schedule_epochs, self.checkpoints,
                    (val_data, val_neighbors)
                )
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                epoch_times[variant] = (
                    (time.monotonic() - before) / max(1, completed)
                )
                del model
                if len(preds) != len(self.checkpoints):
                    break
                fold_predictions[variant] = preds
            del train_neighbors, val_neighbors, train_data, val_data
            if len(fold_predictions) != len(variants):
                break
            truth_parts.append(y_train[va_np])
            for variant in variants:
                for j, prediction in enumerate(fold_predictions[variant]):
                    oof_parts[variant][j].append(prediction)

        if truth_parts:
            oof = {
                v: [np.concatenate(parts, axis=0) for parts in oof_parts[v]]
                for v in variants
            }
            epochs, temperatures, weights = self._calibrate(
                oof, np.concatenate(truth_parts)
            )
            del oof
        else:
            epochs = {0: 50, 1: 50, 2: 50, 3: 50}
            temperatures = {0: 1.0, 1: 1.0, 2: 1.1, 3: 1.0}
            weights = {0: 0.28, 1: 0.32, 2: 0.15, 3: 0.25}
        del oof_parts

        self.support = all_data[2]
        self.support_y = all_y
        full_neighbors = self._prepare_neighbors(
            self.support, self.support, all_y,
            torch.arange(n, device=self.device)
        )
        ordered = sorted(variants, key=lambda v: -weights[v])
        counts = {v: 0 for v in variants}
        desired = {
            v: max(3, min(12, int(round(4 + 18 * weights[v]))))
            for v in variants
        }
        plan = []
        for repeat in range(max(desired.values())):
            for variant in ordered:
                if repeat < desired[variant]:
                    plan.append((variant, repeat))
        for variant, repeat in plan:
            estimate = epoch_times.get(variant, 0.5) * epochs[variant] * 1.55
            remaining = self.deadline - time.monotonic()
            if self.models and remaining < max(10.0, estimate):
                continue
            chosen_epochs = epochs[variant]
            if repeat > 0:
                offset = (0, -4, 4, -2, 2, -6, 6)[repeat % 7]
                chosen_epochs = min(
                    self.schedule_epochs, max(16, chosen_epochs + offset)
                )
            before = time.monotonic()
            model, _, completed = self._train(
                variant, all_data, all_y, full_neighbors,
                int(seed) + 700001 + 7919 * repeat + 503 * variant,
                chosen_epochs
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            epoch_times[variant] = (
                (time.monotonic() - before) / max(1, completed)
            )
            if completed >= min(12, chosen_epochs) or not self.models:
                self.models.append((variant, model))
                counts[variant] += 1
            if time.monotonic() >= self.deadline:
                break
        del full_neighbors
        self.temperatures = temperatures
        weight_total = sum(weights[v] for v in variants if counts[v])
        self.model_weights = {
            v: weights[v] / (weight_total * counts[v])
            for v in variants if counts[v]
        }
        self.needs_neighbors = any(v != 2 for v, _ in self.models)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        batch_size = self.inference_batch
        predictions = []
        for start in range(0, n, batch_size):
            block = X[start:start + batch_size]
            actual = len(block)
            if actual < batch_size:
                padded = np.empty((batch_size, 54), dtype=np.float32)
                padded[:actual] = block
                padded[actual:] = block[-1]
                block = padded
            data = self._dataset(block)
            if self.needs_neighbors:
                pair, labels = self._prepare_neighbors(
                    data[2], self.support, self.support_y
                )
            else:
                pair, labels = None, None
            probabilities = torch.zeros(
                (batch_size, 7), device=self.device, dtype=torch.float32
            )
            for variant, model in self.models:
                x = self._input(data, variant)
                logits, _ = model(x, pair, labels)
                probabilities.add_(
                    torch.softmax(logits / self.temperatures[variant], dim=1),
                    alpha=self.model_weights[variant]
                )
            predictions.append(probabilities[:actual].argmax(dim=1))
        return torch.cat(predictions).cpu().numpy().astype(np.int64, copy=False)
