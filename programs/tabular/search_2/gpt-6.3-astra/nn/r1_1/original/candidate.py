import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Features:
    def __init__(self, x):
        z = self._numeric(x)
        self.mean = z.mean(0)
        self.std = z.std(0).clamp_min(1e-5)
        p = x[:, 10:].mean(0)
        self.cat_scale = (p * (1.0 - p) + 0.025).pow(-0.25)
        self.cat_scale[:4] *= 1.3
        self.n_numeric = z.shape[1]

    @staticmethod
    def _numeric(x):
        e, a, s, h, v, r, m, n, t, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.0)
        slope = s * (math.pi / 180.0)
        ca = angle.cos()
        sa = angle.sin()
        ss = slope.sin()
        water = (h.square() + v.square()).sqrt()
        return torch.stack([
            e, a, s, h, v, r, m, n, t, f,
            ca, sa, ca * ss, sa * ss,
            slope.cos(), water, e - v,
            torch.atan2(v, h + 1.0),
            torch.log1p(h), torch.log1p(r), torch.log1p(f),
            torch.asinh(v / 20.0),
            r + f, r - f,
            h + r, h + f,
            torch.minimum(r, f),
            torch.maximum(r, f),
            m - t, m + t - 2.0 * n,
            (m + n + t) / 3.0,
            (h == 0).float(), (v < 0).float(),
        ], dim=1)

    def __call__(self, x):
        z = ((self._numeric(x) - self.mean) / self.std).clamp(-6.0, 6.0)
        return torch.cat([z, x[:, 10:] * self.cat_scale], dim=1)


class _LinearEnsemble(nn.Module):
    def __init__(self, members, din, dout):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(members, din, dout))
        self.bias = nn.Parameter(torch.zeros(members, 1, dout))
        nn.init.uniform_(self.weight, -math.sqrt(3.0 / din), math.sqrt(3.0 / din))

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


class _EnsembleBlock(nn.Module):
    def __init__(self, members, din, dout, dropout):
        super().__init__()
        self.linear = _LinearEnsemble(members, din, dout)
        self.bn = nn.BatchNorm1d(members * dout, momentum=0.08)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.linear(x)
        k, b, d = x.shape
        x = self.bn(x.transpose(0, 1).reshape(b, k * d))
        x = x.reshape(b, k, d).transpose(0, 1)
        return self.dropout(F.silu(x))


class _PeriodicEnsemble(nn.Module):
    def __init__(self, din, members=8, width=192):
        super().__init__()
        self.members = members
        self.register_buffer(
            "indices",
            torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17])
        )
        frequencies = torch.randn(members, 12, 6)
        scales = torch.tensor(
            [0.12, 0.25, 0.5, 0.85, 1.25, 1.8, 2.5, 3.5]
        )[:members]
        frequencies *= scales[:, None, None]
        frequencies[:, :, 0] = 0.12
        self.freq = nn.Parameter(frequencies)
        self.register_buffer("spatial_idx", torch.tensor([0, 3, 4, 5, 9]))
        proj = torch.randn(members, 5, 32)
        proj *= torch.tensor([2.5, 0.7, 0.35, 3.0, 3.0])[None, :, None]
        proj *= torch.linspace(0.15, 1.1, members)[:, None, None]
        self.proj = nn.Parameter(proj)
        self.block1 = _EnsembleBlock(members, din + 144 + 64, width, 0.16)
        self.block2 = _EnsembleBlock(members, width, width, 0.20)
        self.block3 = _EnsembleBlock(members, width, 128, 0.12)
        self.output = _LinearEnsemble(members, 128, 7)

    def forward(self, x):
        z = x.index_select(1, self.indices)
        p = z[None, :, :, None] * self.freq[:, None, :, :]
        p = p.flatten(2) * (2.0 * math.pi)
        spatial = x.index_select(1, self.spatial_idx)
        q = torch.bmm(
            spatial.unsqueeze(0).expand(self.members, -1, -1),
            self.proj
        ) * (2.0 * math.pi)
        z = torch.cat([
            x.unsqueeze(0).expand(self.members, -1, -1),
            0.55 * p.sin(), 0.55 * p.cos(),
            0.38 * q.sin(), 0.38 * q.cos()
        ], dim=2)
        h = self.block1(z)
        h = self.block2(h) + 0.35 * h
        return self.output(self.block3(h))


def _geometry(x, variant):
    if variant == 0:
        scales = [48.0, 185.0, 55.0, 235.0, 235.0]
        soil, wild, shade = 0.92, 4.0, 0.18
    elif variant == 1:
        scales = [75.0, 145.0, 65.0, 165.0, 165.0]
        soil, wild, shade = 1.15, 4.5, 0.30
    elif variant == 2:
        scales = [35.0, 260.0, 65.0, 300.0, 300.0]
        soil, wild, shade = 1.35, 4.0, 0.35
    else:
        scales = [85.0, 220.0, 90.0, 145.0, 145.0]
        soil, wild, shade = 0.55, 4.0, 0.12
    z = torch.stack([
        (x[:, 0] - 2700.0) / scales[0],
        x[:, 3] / scales[1],
        x[:, 4] / scales[2],
        x[:, 5] / scales[3],
        x[:, 9] / scales[4]
    ], dim=1)
    return torch.cat([
        z,
        x[:, 10:14] * wild,
        x[:, 14:] * soil,
        x[:, 6:9] * (shade / 38.0)
    ], dim=1).contiguous()


def _nearest(q, ref, k, exclude_self=False):
    pieces = []
    for start in range(0, len(q), 512):
        z = q[start:start + 512]
        d = torch.cdist(
            z, ref, p=2,
            compute_mode="donot_use_mm_for_euclid_dist"
        )
        if exclude_self:
            i = torch.arange(len(z), device=z.device)
            d[i, i + start] = float("inf")
        pieces.append(torch.topk(d, k, dim=1, largest=False, sorted=True).indices)
    return torch.cat(pieces, dim=0)


def _pair_features(q, ref, idx):
    b = ref[idx]
    a = q[:, None, :]
    d = (a[:, :, :10] - b[:, :, :10]).abs()
    e, asp, slope, water, vertical, road, h1, h2, h3, fire = d.unbind(2)
    asp = torch.minimum(asp, 360.0 - asp)
    same_soil = (a[:, :, 14:] * b[:, :, 14:]).sum(2)
    same_wild = (a[:, :, 10:14] * b[:, :, 10:14]).sum(2)
    dv = ((a[:, :, 0] - a[:, :, 4]) -
          (b[:, :, 0] - b[:, :, 4])).abs()
    physical = torch.maximum(torch.maximum(road, fire), water)
    spatial = (road.square() + fire.square() + water.square()).sqrt()
    shade = (h1.square() + h2.square() + h3.square()).sqrt()
    relative = (water.square() + vertical.square()).sqrt()
    min_water = torch.minimum(a[:, :, 3], b[:, :, 3])
    max_water = torch.maximum(a[:, :, 3], b[:, :, 3])
    return torch.stack([
        torch.log1p(e / 12.0),
        torch.log1p(road / 45.0),
        torch.log1p(fire / 45.0),
        torch.log1p(water / 35.0),
        torch.log1p(vertical / 12.0),
        torch.log1p(dv / 15.0),
        torch.log1p(physical / 55.0),
        torch.log1p(spatial / 80.0),
        torch.log1p(relative / 45.0),
        asp / 90.0,
        slope / 12.0,
        h1 / 45.0, h2 / 35.0, h3 / 50.0,
        torch.log1p(shade / 22.0),
        same_soil, same_wild,
        (a[:, :, 4] * b[:, :, 4] < 0).float(),
        torch.log1p(min_water / 80.0),
        torch.log1p(max_water / 120.0),
        (e / 65.0).clamp_max(6.0),
        (physical / 250.0).clamp_max(6.0),
        (water / 180.0).clamp_max(6.0),
        (vertical / 60.0).clamp_max(6.0)
    ], dim=2)


def _all_pairs(q, ref, idx):
    return torch.cat([
        _pair_features(q[i:i + 512], ref, idx[i:i + 512])
        for i in range(0, len(q), 512)
    ], dim=0)


class _EvidenceNet(nn.Module):
    def __init__(self, din, heads=12):
        super().__init__()
        self.heads = heads
        self.prior = nn.Sequential(
            nn.Linear(din, 192),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(192, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.15)
        )
        self.base = nn.Linear(128, 7)
        self.context = nn.Linear(128, 12)
        self.pair = nn.Sequential(
            nn.Linear(24, 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, heads)
        )
        self.register_buffer(
            "decay", torch.linspace(0.3, 1.9, heads).view(1, 1, heads)
        )
        self.label_code = nn.Parameter(torch.randn(7, 5) * 0.15)
        self.combine = nn.Sequential(
            nn.Linear(heads * 3 + 18, 64),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x, pair, labels):
        h = self.prior(x)
        base = self.base(h)
        raw = self.pair(pair)
        distance = (
            0.65 * pair[:, :, 0] +
            0.75 * pair[:, :, 6] +
            0.25 * pair[:, :, 3] +
            0.20 * pair[:, :, 4] +
            0.65 * (1.0 - pair[:, :, 15]) +
            2.0 * (1.0 - pair[:, :, 16])
        )
        scores = raw - distance.unsqueeze(2) * self.decay
        weights = scores.clamp(-18.0, 7.0).exp()
        if self.training:
            mask = torch.rand(
                weights.shape[:2] + (1,), device=weights.device
            ) > 0.15
            weights = weights * mask
        evidence = torch.bmm(labels.transpose(1, 2), weights)
        total = evidence.sum(1, keepdim=True)
        fraction = evidence / (total + 1e-5)
        log_evidence = torch.log1p(evidence * 12.0)
        log_total = torch.log1p(total * 2.0).expand(-1, 7, -1)
        ctx = self.context(h).unsqueeze(1).expand(-1, 7, -1)
        code = self.label_code.unsqueeze(0).expand(len(x), -1, -1)
        inp = torch.cat([
            fraction * 4.0,
            log_evidence,
            log_total,
            base.unsqueeze(2),
            ctx, code
        ], dim=2)
        correction = self.combine(inp).squeeze(2)
        return base + correction, base


class _RetrievalNet(nn.Module):
    def __init__(self, din, width=128, key_dim=48, heads=4):
        super().__init__()
        self.width = width
        self.heads = heads
        self.key_dim = key_dim
        self.encoder = nn.Sequential(
            nn.Linear(din, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU()
        )
        self.key = nn.Linear(width, key_dim, bias=False)
        self.metric = nn.Sequential(
            nn.Linear(24, 48),
            nn.SiLU(),
            nn.Linear(48, heads)
        )
        self.log_temperature = nn.Parameter(torch.linspace(-0.6, 0.8, heads))
        self.value = nn.Sequential(
            nn.Linear(key_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 32)
        )
        self.base = nn.Linear(width, 7)
        self.decoder = nn.Sequential(
            nn.Linear(width + heads * (32 + 14), 192),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(192, 96),
            nn.BatchNorm1d(96),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(96, 7)
        )

    def forward(self, x, ref, idx, pair, labels, train_idx=None):
        if train_idx is None:
            h = self.encoder(x)
            ref_keys = self.key(self.encoder(ref))
            qkeys = self.key(h)
        else:
            all_h = self.encoder(ref)
            h = all_h[train_idx]
            ref_keys = self.key(all_h)
            qkeys = ref_keys[train_idx]
        diff = qkeys[:, None, :] - ref_keys[idx]
        key_dist = diff.square().sum(2, keepdim=True)
        fixed = (
            pair[:, :, 0] * 0.65 +
            pair[:, :, 6] * 0.80 +
            pair[:, :, 3] * 0.25 +
            pair[:, :, 4] * 0.15 +
            (1.0 - pair[:, :, 15]) * 0.55 +
            (1.0 - pair[:, :, 16]) * 1.8
        )
        scores = (
            self.metric(pair)
            - key_dist * self.log_temperature.exp().view(1, 1, -1)
            - fixed.unsqueeze(2)
        )
        if self.training:
            mask = torch.rand(
                scores.shape[:2] + (1,), device=scores.device
            ) < 0.18
            scores = scores.masked_fill(mask, -1e4)
        weights = scores.softmax(1).transpose(1, 2)
        values = self.value(diff)
        context = torch.bmm(weights, values)
        prob = torch.bmm(weights, labels)
        local = torch.cat([
            context, prob * 4.0, torch.log1p(prob * 60.0)
        ], dim=2).flatten(1)
        base = self.base(h)
        return base + self.decoder(torch.cat([h, local], dim=1)), base


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = 64
        self.k = 96

    def _new_model(self, kind, din):
        if kind == 0:
            return _PeriodicEnsemble(din).to(self.device)
        if kind == 1:
            return _EvidenceNet(din).to(self.device)
        return _RetrievalNet(din).to(self.device)

    def _snapshot(self, model, kind, din):
        result = self._new_model(kind, din)
        result.load_state_dict(model.state_dict())
        result.eval()
        result.requires_grad_(False)
        return result

    def _data(self, raw, y):
        transform = _Features(raw)
        x = transform(raw)
        return {
            "raw": raw,
            "x": x,
            "y": y,
            "labels": F.one_hot(y, num_classes=7).float(),
            "transform": transform,
            "geometry": {}
        }

    def _training_neighbors(self, data, variant):
        raw = data["raw"]
        g = _geometry(raw, variant)
        data["geometry"][variant] = g
        idx = _nearest(g, g, self.k, True)
        pair = _all_pairs(raw, raw, idx)
        labels = data["labels"][idx]
        return idx, pair, labels

    def _train(self, data, kind, neighbors, epochs):
        x = data["x"]
        y = data["y"]
        din = x.shape[1]
        model = self._new_model(kind, din)
        if kind == 0:
            lr = 0.0022
            decay = 0.025
            batch = 256
        elif kind == 1:
            lr = 0.0032
            decay = 0.018
            batch = 256
        else:
            lr = 0.0020
            decay = 0.025
            batch = 256
        if kind != 0:
            idx, pairs, labels = neighbors
        opt = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=decay,
            fused=self.device.type == "cuda"
        )
        snapshots = []
        checkpoints = {max(1, int(epochs * 0.56)), epochs}
        model.train()
        for epoch in range(1, epochs + 1):
            progress = (epoch - 1) / max(1, epochs - 1)
            factor = (0.10 + 0.90 * 0.5 *
                      (1.0 + math.cos(math.pi * progress)))
            if epoch <= 4:
                factor *= 0.25 + 0.75 * epoch / 4.0
            opt.param_groups[0]["lr"] = lr * factor
            order = torch.randperm(len(y), device=self.device)
            for ii in order.split(batch):
                if len(ii) < 2:
                    continue
                opt.zero_grad(set_to_none=True)
                target = y[ii]
                if kind == 0:
                    logits = model(x[ii])
                    loss = F.cross_entropy(
                        logits.flatten(0, 1),
                        target.repeat(model.members),
                        label_smoothing=0.008
                    )
                else:
                    if kind == 1:
                        logits, base = model(x[ii], pairs[ii], labels[ii])
                    else:
                        logits, base = model(
                            x[ii], x, idx[ii], pairs[ii], labels[ii], ii
                        )
                    loss = (
                        F.cross_entropy(logits, target, label_smoothing=0.006)
                        + 0.12 * F.cross_entropy(base, target)
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
            if epoch in checkpoints:
                snapshots.append(self._snapshot(model, kind, din))
        return snapshots

    def _build_ensemble(self, data, repeats, validation=False):
        models = []
        epochs = [100, 85, 85]
        if self.device.type == "cpu":
            epochs = [55, 45, 45]
        for rep in range(repeats):
            if rep > 0 and time.monotonic() > self._deadline:
                break
            if rep % 2 == 0:
                snapshots = self._train(data, 0, None, epochs[0])
                for checkpoint, model in enumerate(snapshots):
                    models.append((0, checkpoint, 0, model))
            variant = rep % 4
            neighbors = self._training_neighbors(data, variant)
            for kind in (1, 2):
                snapshots = self._train(data, kind, neighbors, epochs[kind])
                for checkpoint, model in enumerate(snapshots):
                    models.append((kind, checkpoint, variant, model))
            del neighbors
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            if validation and time.monotonic() - self._start > 1250.0:
                break
        return models

    @torch.no_grad()
    def _channels_batch(self, raw, data, models):
        x = data["transform"](raw)
        neighbor_data = {}
        groups = [[] for _ in range(6)]
        for kind, checkpoint, variant, model in models:
            if kind == 0:
                logits = model(x)
            else:
                if variant not in neighbor_data:
                    q = _geometry(raw, variant)
                    idx = _nearest(q, data["geometry"][variant], self.k)
                    pair = _pair_features(raw, data["raw"], idx)
                    labels = data["labels"][idx]
                    neighbor_data[variant] = (idx, pair, labels)
                idx, pair, labels = neighbor_data[variant]
                if kind == 1:
                    logits = model(x, pair, labels)[0].unsqueeze(0)
                else:
                    logits = model(
                        x, data["x"], idx, pair, labels
                    )[0].unsqueeze(0)
            groups[kind * 2 + checkpoint].append(logits)
        channels = []
        for group in groups:
            z = torch.cat(group, dim=0)
            avg = z.mean(0)
            logp = z.softmax(2).mean(0).clamp_min(1e-8).log()
            channels.append(avg - avg.mean(1, keepdim=True))
            channels.append(logp - logp.mean(1, keepdim=True))
        return torch.stack(channels, dim=2)

    @torch.no_grad()
    def _channels(self, raw, data, models):
        outputs = []
        for batch in raw.split(self.batch_size):
            n = len(batch)
            if n < self.batch_size:
                batch = torch.cat([
                    batch,
                    batch[:1].expand(self.batch_size - n, -1)
                ], dim=0)
            outputs.append(self._channels_batch(batch, data, models)[:n])
        return torch.cat(outputs, dim=0)

    def _calibrate(self, features, targets):
        z = features.detach().double().cpu()
        y = targets.detach().cpu()
        initial = torch.tensor(
            [0.045, 0.045, 0.045, 0.045,
             0.10, 0.10, 0.10, 0.10,
             0.10, 0.10, 0.10, 0.10],
            dtype=torch.float64
        )
        coefficients = nn.Parameter(initial.clone())
        bias = nn.Parameter(torch.zeros(7, dtype=torch.float64))
        opt = torch.optim.Adam([coefficients, bias], lr=0.015)
        for step in range(350):
            if step == 200:
                opt.param_groups[0]["lr"] = 0.004
            opt.zero_grad(set_to_none=True)
            scores = (z * coefficients).sum(2) + bias
            loss = (
                F.cross_entropy(scores, y)
                + 0.012 * (coefficients - initial).square().sum()
                + 0.015 * bias.square().sum()
            )
            loss.backward()
            opt.step()
            with torch.no_grad():
                coefficients.clamp_(min=0.0, max=1.5)
                bias.sub_(bias.mean())
        self.weights = coefficients.detach().float().to(self.device)
        self.bias = bias.detach().float().to(self.device)

    def fit(self, X_train, y_train, seed=0):
        self._start = time.monotonic()
        self._deadline = self._start + 3550.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
        raw = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32),
            device=self.device
        )
        y = torch.as_tensor(
            np.ascontiguousarray(y_train, dtype=np.int64),
            device=self.device
        )
        rng = np.random.default_rng(int(seed))
        labels_np = np.asarray(y_train)
        tr = []
        va = []
        for c in range(7):
            indices = rng.permutation(np.flatnonzero(labels_np == c))
            count = int(round(len(indices) * 0.20))
            va.append(indices[:count])
            tr.append(indices[count:])
        tr = torch.as_tensor(
            rng.permutation(np.concatenate(tr)),
            dtype=torch.long, device=self.device
        )
        va = torch.as_tensor(
            rng.permutation(np.concatenate(va)),
            dtype=torch.long, device=self.device
        )
        validation_data = self._data(raw[tr], y[tr])
        validation_repeats = 4 if self.device.type == "cuda" else 1
        validation_models = self._build_ensemble(
            validation_data, validation_repeats, validation=True
        )
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        validation_features = self._channels(
            raw[va], validation_data, validation_models
        )
        self._calibrate(validation_features, y[va])
        del validation_data, validation_models, validation_features
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        self.data = self._data(raw, y)
        repeats = 10 if self.device.type == "cuda" else 2
        self.models = self._build_ensemble(self.data, repeats)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        raw = torch.as_tensor(
            np.ascontiguousarray(X, dtype=np.float32),
            device=self.device
        )
        outputs = []
        for batch in raw.split(self.batch_size):
            n = len(batch)
            if n < self.batch_size:
                batch = torch.cat([
                    batch,
                    batch[:1].expand(self.batch_size - n, -1)
                ], dim=0)
            z = self._channels_batch(batch, self.data, self.models)
            scores = (z * self.weights).sum(2) + self.bias
            outputs.append(scores.argmax(1)[:n])
        return torch.cat(outputs).cpu().numpy()
