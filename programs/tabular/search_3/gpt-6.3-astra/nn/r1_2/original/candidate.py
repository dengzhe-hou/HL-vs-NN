import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Features:
    def __init__(self, x):
        self.device = x.device
        z = self._continuous(x)
        self.mean = z.mean(0)
        self.std = z.std(0).clamp_min(0.01)
        self.freq = x[:, 10:].mean(0)
        self.cat_scale = 1.6 * (self.freq + 0.025).pow(-0.25)
        self.knots = {}
        p = self._piece_inputs(x)
        for n in (16, 40):
            q = torch.linspace(0.0, 1.0, n + 1, device=x.device)
            k = torch.quantile(p, q, dim=0).transpose(0, 1).contiguous()
            self.knots[n] = (k[:, :-1], (k[:, 1:] - k[:, :-1]).clamp_min(0.1))

    def _continuous(self, x):
        e, a, s, h, v, r, m, u, t, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.0)
        slope = s * (math.pi / 180.0)
        sin_a = torch.sin(angle)
        cos_a = torch.cos(angle)
        sin_s = torch.sin(slope)
        d = torch.sqrt(h.square() + v.square() + 1.0)
        return torch.stack((
            e, a, s, h, v, r, m, u, t, f,
            sin_a, cos_a,
            sin_a * sin_s, cos_a * sin_s,
            torch.cos(slope),
            d, e - v, e + v,
            torch.log1p(h), torch.asinh(v / 20.0),
            torch.log1p(r), torch.log1p(f),
            torch.atan2(v, h + 1.0),
            r - f, r + f,
            torch.minimum(r, f), torch.maximum(r, f),
            torch.minimum(h, torch.minimum(r, f)),
            m - t, m + t, m + u + t,
            u - (m + t) * 0.5,
            torch.sqrt(r.square() + f.square() + 1.0),
            h - v, h + v,
            torch.log1p(d),
        ), dim=1)

    def _piece_inputs(self, x):
        return torch.cat((
            x[:, :10],
            x[:, 0:1] - x[:, 4:5],
            x[:, 5:6] - x[:, 9:10],
        ), dim=1)

    def transform(self, x, variant):
        z = ((self._continuous(x) - self.mean) / self.std).clamp(-6.0, 6.0)
        c = (x[:, 10:] - self.freq) * self.cat_scale
        base = torch.cat((z, c), dim=1)
        n = 16 if variant == 0 else 40
        lo, width = self.knots[n]
        p = ((self._piece_inputs(x).unsqueeze(-1) - lo) / width).clamp(0.0, 1.0)
        local = p[:, :, :-1] - p[:, :, 1:]
        cumulative = (p - 0.5) * (1.8 / math.sqrt(n))
        local = local * (1.0 if variant == 0 else 1.65)
        full = torch.cat((base, cumulative.flatten(1), local.flatten(1)), dim=1)
        return full, base

    def metric(self, x, variant):
        e, a, s, h, v, r, m, u, t, f = x[:, :10].unbind(1)
        a = a * (math.pi / 180.0)
        if variant == 0:
            scales = (58.0, 14.0, 180.0, 65.0, 460.0, 68.0, 450.0)
            aspect = 0.72
            soil = 1.15
            wild = 3.0
        else:
            scales = (76.0, 19.0, 230.0, 85.0, 300.0, 95.0, 300.0)
            aspect = 0.48
            soil = 0.85
            wild = 3.5
        z = torch.stack((
            (e - 2700.0) / scales[0],
            torch.sin(a) * aspect,
            torch.cos(a) * aspect,
            s / scales[1],
            h / scales[2],
            v / scales[3],
            (r - 1800.0) / scales[4],
            (m - 200.0) / scales[5],
            (u - 220.0) / scales[5],
            (t - 130.0) / scales[5],
            (f - 1800.0) / scales[6],
        ), dim=1)
        return torch.cat((z, x[:, 10:14] * wild, x[:, 14:] * soil), dim=1)


class _Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, x):
        return x + self.net(x)


class _Backbone(nn.Module):
    def __init__(self, dim, width, depth, dropout):
        super().__init__()
        self.input = nn.Linear(dim, width)
        self.blocks = nn.Sequential(*[
            _Block(width, dropout) for _ in range(depth)
        ])
        self.out = nn.Sequential(nn.BatchNorm1d(width), nn.SiLU())

    def forward(self, x):
        return self.out(self.blocks(self.input(x)))


class _MLP(nn.Module):
    def __init__(self, dim, variant):
        super().__init__()
        width = 192 if variant == 0 else 224
        self.encoder = _Backbone(
            dim, width, 3 if variant == 0 else 2,
            0.20 if variant == 0 else 0.24,
        )
        self.head = nn.Linear(width, 7)

    def forward(self, x):
        return self.head(self.encoder(x))


def _distance(a, b):
    return (
        a.square().sum(1, keepdim=True)
        + b.square().sum(1).unsqueeze(0)
        - 2.0 * (a @ b.transpose(0, 1))
    ).clamp_min_(0.0)


class _MetricNet(nn.Module):
    def __init__(self, dim, metric_dim, variant):
        super().__init__()
        self.encoder = _Backbone(dim, 160, 2, 0.16)
        self.head = nn.Linear(160, 7)
        self.projection = nn.Linear(160, 32, bias=False)
        self.log_scale = nn.Parameter(torch.zeros(metric_dim))
        self.log_temperature = nn.Parameter(torch.tensor(0.0))
        self.mix = nn.Parameter(torch.tensor(0.2))
        self.variant = variant

    def encode(self, x, metric):
        h = self.encoder(x)
        learned = self.projection(h)
        raw = metric * self.log_scale.clamp(-1.5, 1.5).exp()
        vector = torch.cat((raw, learned * 0.8), dim=1)
        return self.head(h), vector

    def classify(self, logits, query, keys, labels, exclude=None):
        distances = _distance(query, keys)
        temperature = self.log_temperature.clamp(-1.2, 1.2).exp()
        if self.variant == 0:
            weights = -2.7 * torch.sqrt(distances + 0.04) / temperature
        else:
            weights = -0.72 * distances / temperature
        if exclude is not None:
            weights.scatter_(1, exclude[:, None], -1.0e9)
        votes = weights.softmax(1) @ labels
        alpha = 0.35 + 0.85 * self.mix.sigmoid()
        return 0.72 * logits + alpha * torch.log(votes + 0.004)

    def forward(self, x, metric, labels):
        logits, vectors = self.encode(x, metric)
        ids = torch.arange(x.shape[0], device=x.device)
        result = self.classify(logits, vectors, vectors, labels, ids)
        return result, logits


class _NeighborNet(nn.Module):
    def __init__(self, dim, base_dim, variant):
        super().__init__()
        self.encoder = _Backbone(dim, 160, 2, 0.20)
        self.head = nn.Linear(160, 7)
        self.context = nn.Linear(160, 24)
        self.support = nn.Sequential(
            nn.Linear(base_dim, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
        )
        self.relation = nn.Sequential(
            nn.Linear(29 + 48, 80),
            nn.SiLU(),
            nn.Linear(80, 48),
            nn.SiLU(),
            nn.Linear(48, 6),
        )
        self.combine = nn.Sequential(
            nn.Linear(9, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        self.register_buffer(
            "rates",
            torch.tensor([0.4, 0.8, 1.3, 2.0, 3.0, 4.5])
        )
        self.variant = variant

    def forward(self, x, metric, indices, support_metric, support_context,
                support_labels):
        h = self.encoder(x)
        logits = self.head(h)
        q = self.context(h)
        neighbors = support_metric[indices]
        delta = neighbors[:, :, :11] - metric[:, None, :11]
        sq = delta.square()
        same_wild = (
            neighbors[:, :, 11:15] * metric[:, None, 11:15]
        ).sum(-1, keepdim=True).gt(0).float()
        same_soil = (
            neighbors[:, :, 15:] * metric[:, None, 15:]
        ).sum(-1, keepdim=True).gt(0).float()
        dist = torch.sqrt(
            (neighbors - metric[:, None, :]).square().sum(-1, keepdim=True)
            + 0.001
        )
        features = torch.cat((
            delta.clamp(-5.0, 5.0),
            delta.abs().clamp_max(5.0),
            same_wild,
            same_soil,
            dist,
            torch.log1p(dist),
            sq[:, :, 0:1].clamp_max(12.0),
            sq[:, :, 6:7].clamp_max(12.0),
            sq[:, :, 10:11].clamp_max(12.0),
            q[:, None, :].expand(-1, indices.shape[1], -1),
            support_context[indices],
        ), dim=2)
        scores = self.relation(features) - self.rates * dist
        if self.training:
            mask = torch.rand(
                scores.shape[0], scores.shape[1], 1, device=scores.device
            ) < 0.12
            mask[:, 0, :] = False
            scores = scores.masked_fill(mask, -1.0e5)
        attention = scores.softmax(1)
        votes = torch.bmm(
            attention.transpose(1, 2), support_labels[indices]
        ).transpose(1, 2)
        log_votes = torch.log(votes + 0.003)
        closest = dist[:, 0, :].expand(-1, 7)
        inputs = torch.cat((
            logits.unsqueeze(-1),
            log_votes,
            closest.unsqueeze(-1),
            logits.softmax(1).unsqueeze(-1),
        ), dim=-1)
        adjustment = self.combine(inputs).squeeze(-1)
        result = 0.68 * logits + 0.65 * log_votes[:, :, 2] + adjustment
        return result, logits


class Classifier:
    def __init__(self):
        self.models = []
        self.device = None

    def _new_model(self, kind, variant, dim, base_dim, metric_dim):
        if kind == 0:
            model = _MLP(dim, variant)
        elif kind == 1:
            model = _MetricNet(dim, metric_dim, variant)
        else:
            model = _NeighborNet(dim, base_dim, variant)
        return model.to(self.device)

    @torch.no_grad()
    def _neighbors(self, query, reference, count, exclude_self=False):
        result = []
        for start in range(0, len(query), 512):
            part = query[start:start + 512]
            d = _distance(part, reference)
            if exclude_self:
                rows = torch.arange(len(part), device=self.device)
                d[rows, rows + start] = float("inf")
            result.append(d.topk(count, dim=1, largest=False, sorted=True).indices)
        return torch.cat(result, dim=0)

    def _prepare(self, raw, y):
        features = _Features(raw)
        data = {}
        for variant in (0, 1):
            full, base = features.transform(raw, variant)
            metric = features.metric(raw, variant)
            count = 48 if variant == 0 else 80
            count = min(count, len(raw) - 1)
            indices = self._neighbors(metric, metric, count, True)
            data[variant] = (full, base, metric, indices)
        labels = F.one_hot(y, num_classes=7).float()
        return features, data, labels

    @torch.no_grad()
    def _snapshot(self, model, kind, variant, full, base, metric, labels):
        saved = self._new_model(
            kind, variant, full.shape[1], base.shape[1], metric.shape[1]
        )
        saved.load_state_dict(model.state_dict())
        saved.eval()
        saved.requires_grad_(False)
        if kind == 1:
            keys = saved.encode(full, metric)[1].contiguous()
        elif kind == 2:
            keys = saved.support(base).contiguous()
        else:
            keys = None
        return saved, keys

    def _train(self, kind, variant, data, labels, y, seed):
        torch.manual_seed(seed)
        full, base, metric, indices = data[variant]
        dim = full.shape[1]
        model = self._new_model(
            kind, variant, dim, base.shape[1], metric.shape[1]
        )
        if kind == 0:
            epochs = 112
            batch_size = 256
            max_lr = 0.003
            checkpoints = (48, 80, 112)
            weight_decay = 0.012
        elif kind == 1:
            epochs = 128
            batch_size = 3072
            max_lr = 0.004
            checkpoints = (56, 92, 128)
            weight_decay = 0.012
        else:
            epochs = 96
            batch_size = 384
            max_lr = 0.0028
            checkpoints = (40, 68, 96)
            weight_decay = 0.015

        opt = torch.optim.AdamW(
            model.parameters(), lr=max_lr, weight_decay=weight_decay,
            fused=self.device.type == "cuda",
        )
        n = len(y)
        steps = max(1, math.ceil(n / batch_size))
        total = epochs * steps
        warmup = max(1, int(0.065 * total))
        step = 0
        snapshots = []
        for epoch in range(1, epochs + 1):
            model.train()
            order = torch.randperm(n, device=self.device)
            for idx in order.tensor_split(steps):
                if step < warmup:
                    rate = 0.12 + 0.88 * (step + 1) / warmup
                else:
                    phase = (step - warmup) / max(1, total - warmup)
                    rate = 0.035 + 0.965 * 0.5 * (1.0 + math.cos(math.pi * phase))
                for group in opt.param_groups:
                    group["lr"] = max_lr * rate
                step += 1
                opt.zero_grad(set_to_none=True)
                if kind == 0:
                    logits = model(full[idx])
                    loss = F.cross_entropy(
                        logits, y[idx],
                        label_smoothing=0.015 if variant == 0 else 0.008,
                    )
                elif kind == 1:
                    logits, auxiliary = model(
                        full[idx], metric[idx], labels[idx]
                    )
                    loss = (
                        F.cross_entropy(logits, y[idx])
                        + 0.28 * F.cross_entropy(
                            auxiliary, y[idx], label_smoothing=0.015
                        )
                    )
                else:
                    neighbor_ids = indices[idx]
                    support_ids, inverse = torch.unique(
                        neighbor_ids.flatten(), sorted=True, return_inverse=True
                    )
                    inverse = inverse.reshape_as(neighbor_ids)
                    context = model.support(base[support_ids])
                    logits, auxiliary = model(
                        full[idx], metric[idx], inverse, metric[support_ids],
                        context, labels[support_ids],
                    )
                    loss = (
                        F.cross_entropy(logits, y[idx])
                        + 0.30 * F.cross_entropy(
                            auxiliary, y[idx], label_smoothing=0.015
                        )
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

            if epoch in checkpoints:
                snapshots.append(self._snapshot(
                    model, kind, variant, full, base, metric, labels
                ))
        return snapshots

    @torch.no_grad()
    def _query_data(self, raw, features, data):
        query = {}
        for variant in (0, 1):
            full, base = features.transform(raw, variant)
            metric = features.metric(raw, variant)
            reference = data[variant][2]
            count = data[variant][3].shape[1]
            indices = self._neighbors(metric, reference, count)
            query[variant] = (full, metric, indices)
        return query

    @torch.no_grad()
    def _evaluate(self, kind, variant, snapshot, query, data, labels):
        model, keys = snapshot
        full, metric, indices = query[variant]
        if kind == 0:
            return model(full)
        if kind == 1:
            logits, vectors = model.encode(full, metric)
            return model.classify(logits, vectors, keys, labels)
        return model(
            full, metric, indices, data[variant][2], keys, labels
        )[0]

    @torch.no_grad()
    def _validation_predictions(self, snapshots, kind, variant, query,
                                data, labels):
        values = []
        n = query[variant][0].shape[0]
        for snapshot in snapshots:
            chunks = []
            for start in range(0, n, 256):
                sub = {
                    variant: tuple(
                        a[start:start + 256] for a in query[variant]
                    )
                }
                logits = self._evaluate(
                    kind, variant, snapshot, sub, data, labels
                )
                chunks.append(logits)
            values.append(torch.cat(chunks, dim=0))
        return torch.stack(values, dim=1)

    def _split(self, y, rng):
        train = []
        valid = []
        for k in range(7):
            ids = np.flatnonzero(y == k)
            rng.shuffle(ids)
            nv = max(1, int(round(len(ids) * 0.16)))
            valid.append(ids[:nv])
            train.append(ids[nv:])
        train = np.concatenate(train)
        valid = np.concatenate(valid)
        rng.shuffle(train)
        rng.shuffle(valid)
        return train, valid

    @torch.no_grad()
    def _blend(self, logits, target):
        temperatures = torch.tensor(
            [0.75, 1.0, 1.3, 1.65], device=self.device
        )
        p = (logits.unsqueeze(2) / temperatures[None, None, :, None]).softmax(-1)
        correct = p.gather(
            3, target[:, None, None, None].expand(-1, p.shape[1], p.shape[2], 1)
        ).squeeze(-1).reshape(len(target), -1).double()
        w = torch.ones(correct.shape[1], dtype=torch.float64, device=self.device)
        w /= w.sum()
        prior = w.clone()
        for _ in range(160):
            likelihood = (correct @ w).clamp_min(1.0e-12)
            responsibilities = w * (correct / likelihood[:, None]).mean(0)
            w = 0.995 * responsibilities + 0.005 * prior
            w /= w.sum()
        weights = w.reshape(logits.shape[1], len(temperatures)).float()
        weights = weights * 0.94 + 0.06 / weights.numel()
        return temperatures, weights

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.models = []
        raw = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32),
            device=self.device,
        )
        y_np = np.asarray(y_train, dtype=np.int64).reshape(-1)
        y = torch.as_tensor(y_np, dtype=torch.long, device=self.device)
        rng = np.random.default_rng(int(seed))
        configurations = [
            (kind, variant) for kind in range(3) for variant in range(2)
        ]
        validation_logits = []
        validation_targets = []

        for split_id in range(2):
            train_ids, valid_ids = self._split(y_np, rng)
            train_ids = torch.as_tensor(train_ids, device=self.device)
            valid_ids = torch.as_tensor(valid_ids, device=self.device)
            train_raw = raw[train_ids]
            train_y = y[train_ids]
            features, data, labels = self._prepare(train_raw, train_y)
            query = self._query_data(raw[valid_ids], features, data)
            all_logits = []
            for config_id, (kind, variant) in enumerate(configurations):
                snapshots = self._train(
                    kind, variant, data, labels, train_y,
                    int(seed) + 1009 * (split_id + 1) + 37 * config_id,
                )
                all_logits.append(self._validation_predictions(
                    snapshots, kind, variant, query, data, labels
                ))
                del snapshots
            validation_logits.append(torch.cat(all_logits, dim=1))
            validation_targets.append(y[valid_ids])
            del features, data, labels, query, all_logits, train_raw, train_y

        self.temperatures, self.weights = self._blend(
            torch.cat(validation_logits, dim=0),
            torch.cat(validation_targets, dim=0),
        )
        del validation_logits, validation_targets
        self.features, self.data, self.labels = self._prepare(raw, y)

        group_weights = self.weights.reshape(6, 3, -1).sum((1, 2))
        group_weights = group_weights.cpu().numpy()
        repeats = np.full(6, 3, dtype=np.int64)
        for _ in range(12):
            best = int(np.argmax(group_weights / (repeats * (repeats + 1))))
            repeats[best] += 1

        for config_id, (kind, variant) in enumerate(configurations):
            count = int(repeats[config_id])
            for rep in range(count):
                snapshots = self._train(
                    kind, variant, self.data, self.labels, y,
                    int(seed) + 20011 + 997 * rep + 53 * config_id,
                )
                for j, snapshot in enumerate(snapshots):
                    weight = self.weights[config_id * 3 + j] / count
                    self.models.append((kind, variant, snapshot, weight))
        return self

    @torch.no_grad()
    def predict(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        result = []
        block_size = 64
        for start in range(0, len(X), block_size):
            part = X[start:start + block_size]
            size = len(part)
            padded = np.empty((block_size, 54), dtype=np.float32)
            padded[:size] = part
            if size < block_size:
                padded[size:] = part[0]
            raw = torch.as_tensor(padded, device=self.device)
            query = self._query_data(raw, self.features, self.data)
            scores = torch.zeros(
                (block_size, 7), dtype=torch.float32, device=self.device
            )
            for kind, variant, snapshot, weight in self.models:
                logits = self._evaluate(
                    kind, variant, snapshot, query, self.data, self.labels
                )
                probabilities = (
                    logits[:, None, :] / self.temperatures[None, :, None]
                ).softmax(-1)
                scores.add_((probabilities * weight[None, :, None]).sum(1))
            result.append(scores[:size].argmax(1))
        return torch.cat(result).cpu().numpy().astype(np.int64, copy=False)
