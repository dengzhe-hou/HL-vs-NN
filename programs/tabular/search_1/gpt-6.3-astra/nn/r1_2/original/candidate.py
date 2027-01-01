import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _EnsembleLinear(nn.Module):
    def __init__(self, members, n_in, n_out):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(members, n_in, n_out))
        self.bias = nn.Parameter(torch.zeros(members, 1, n_out))
        nn.init.uniform_(self.weight, -math.sqrt(3.0 / n_in), math.sqrt(3.0 / n_in))

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


class _EnsembleNorm(nn.Module):
    def __init__(self, members, width):
        super().__init__()
        self.norm = nn.BatchNorm1d(members * width, momentum=0.08)

    def forward(self, x):
        m, b, d = x.shape
        x = x.transpose(0, 1).reshape(b, m * d)
        x = self.norm(x)
        return x.reshape(b, m, d).transpose(0, 1).contiguous()


class _ForestNet(nn.Module):
    def __init__(self, kind, members, dense_dim, numeric_dim, spatial_dim, bins_dim):
        super().__init__()
        self.kind = kind
        self.members = members
        self.numeric_dim = numeric_dim

        if kind == 0:
            input_dim = dense_dim
            dropout = 0.22
        elif kind == 1:
            input_dim = dense_dim + bins_dim
            dropout = 0.23
        elif kind == 2:
            channels = 9
            scales = torch.exp(
                torch.empty(members, 1, numeric_dim, channels).uniform_(
                    math.log(0.6), math.log(13.0)
                )
            )
            freq = torch.randn(members, 1, numeric_dim, channels) * scales
            self.frequency = nn.Parameter(freq)
            input_dim = dense_dim + 2 * channels * numeric_dim
            dropout = 0.24
        else:
            channels = 128
            scales = torch.exp(
                torch.empty(members, 1, channels).uniform_(
                    math.log(0.12), math.log(2.4)
                )
            )
            projection = torch.randn(members, spatial_dim, channels)
            projection = projection * scales / math.sqrt(spatial_dim)
            projection[:, :3] *= 1.65
            self.projection = nn.Parameter(projection)
            input_dim = dense_dim + 2 * channels
            dropout = 0.25

        width = 256
        self.fc1 = _EnsembleLinear(members, input_dim, width)
        self.bn1 = _EnsembleNorm(members, width)
        self.fc2 = _EnsembleLinear(members, width, width)
        self.bn2 = _EnsembleNorm(members, width)
        self.fc3 = _EnsembleLinear(members, width, 128)
        self.bn3 = _EnsembleNorm(members, 128)
        self.out = _EnsembleLinear(members, 128, 7)
        self.dropout = dropout

    def forward(self, features):
        dense, numeric, spatial, bins = features
        m = self.members
        x = dense.unsqueeze(0).expand(m, -1, -1)

        if self.kind == 1:
            z = bins.unsqueeze(0).expand(m, -1, -1)
            x = torch.cat((x, z), dim=2)
        elif self.kind == 2:
            z = numeric[None, :, :, None] * self.frequency
            z = torch.cat((z.sin(), z.cos()), dim=-1).flatten(2)
            x = torch.cat((x, z * 0.85), dim=2)
        elif self.kind == 3:
            z = torch.bmm(
                spatial.unsqueeze(0).expand(m, -1, -1),
                self.projection
            )
            x = torch.cat((x, z.sin() * 0.8, z.cos() * 0.8), dim=2)

        x = self.fc1(x)
        x = F.silu(self.bn1(x))
        x = F.dropout(x, self.dropout * 0.8, self.training)
        x = self.fc2(x)
        x = F.silu(self.bn2(x))
        x = F.dropout(x, self.dropout, self.training)
        x = self.fc3(x)
        x = F.silu(self.bn3(x))
        x = F.dropout(x, self.dropout * 0.75, self.training)
        return self.out(x)


class _LocalNet(nn.Module):
    def __init__(self, pair_dim, n_predictions):
        super().__init__()
        self.heads = 10
        self.pair = nn.Sequential(
            nn.Linear(pair_dim, 48),
            nn.SiLU(),
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Linear(32, self.heads)
        )
        self.mix = nn.Parameter(torch.zeros(n_predictions))
        self.temperature = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("classes", torch.eye(7))
        self.register_buffer(
            "distance_scales",
            torch.tensor([0.3, 0.6, 1.0, 1.7, 2.6, 4.0, 0.6, 1.2, 2.0, 3.2])
        )
        self.combine = nn.Sequential(
            nn.Linear(2 * n_predictions + 3 * self.heads + 7 + 4 + 5, 64),
            nn.SiLU(),
            nn.Dropout(0.13),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(32, 1)
        )
        nn.init.normal_(self.combine[-1].weight, std=0.025)
        nn.init.zeros_(self.combine[-1].bias)

    def forward(self, predictions, pairs, labels, wilderness):
        b = predictions.shape[0]
        predictions = predictions.clamp_min(1e-7)
        mixture = self.mix.softmax(0)
        base = (predictions * mixture[None, :, None]).sum(1)
        base_log = base.clamp_min(1e-7).log()

        scores = self.pair(pairs)
        scores = scores - pairs[:, :, :1] * self.distance_scales
        weights = scores.softmax(dim=1)
        values = torch.bmm(weights.transpose(1, 2), labels).transpose(1, 2)
        strengths = torch.bmm(
            torch.sigmoid(scores).transpose(1, 2), labels
        ).transpose(1, 2)
        strengths = torch.log1p(strengths)

        confidence = weights.amax(1)
        confidence = confidence[:, None, :].expand(-1, 7, -1)

        p = predictions.transpose(1, 2)
        entropy = -(base * base_log).sum(1, keepdim=True)
        maximum = base.amax(1, keepdim=True)
        spread = p.std(2, unbiased=False)
        context = torch.stack(
            (
                base,
                base_log.clamp_min(-10.0) * 0.25,
                spread,
                entropy.expand(-1, 7),
                maximum.expand(-1, 7)
            ),
            dim=2
        )

        z = torch.cat(
            (
                p.sqrt(),
                p.log().clamp_min(-10.0) * 0.25,
                values.sqrt().clamp_max(1.0),
                strengths,
                confidence,
                self.classes[None].expand(b, -1, -1),
                wilderness[:, None, :].expand(-1, 7, -1),
                context
            ),
            dim=2
        )
        correction = self.combine(z).squeeze(-1)
        return base_log * self.temperature.exp() + correction


class Classifier:
    def _raw_features(self, x):
        e, a, s, h, v, r, m, n, t, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.0)
        slope = s * (math.pi / 180.0)
        sa = angle.sin()
        ca = angle.cos()
        ss = slope.sin()
        cs = slope.cos()
        water = torch.sqrt(h.square() + v.square())
        road_fire = r + f
        minimum = torch.minimum(r, f)
        maximum = torch.maximum(r, f)
        signed_water = torch.sign(v) * torch.log1p(v.abs())
        delta = r - f
        shade_mean = (m + n + t) / 3.0
        shade_range = torch.maximum(torch.maximum(m, n), t) - torch.minimum(
            torch.minimum(m, n), t
        )

        numeric = torch.stack(
            (
                e, h, v, r, f, s, m, n, t,
                e - v, e + v, water, road_fire, delta,
                minimum, maximum, h + v, h - v,
                sa, ca
            ),
            dim=1
        )

        additional = torch.stack(
            (
                a, ss, cs, ss * sa, ss * ca,
                torch.log1p(h), signed_water, torch.log1p(r),
                torch.log1p(f), torch.log1p(water),
                torch.atan2(v, h + 1.0),
                v / (h + 30.0),
                h * ss, v - h * ss,
                e - h, e + h,
                r + h, r - h, f + h, f - h,
                delta.abs(), r / (road_fire + 1.0),
                m - t, m - n, n - t, shade_mean, shade_range,
                torch.sqrt(r.square() + f.square()),
                torch.sqrt(r.square() + h.square()),
                torch.sqrt(f.square() + h.square()),
                (h == 0).float(), (v < 0).float(),
                (t == 0).float()
            ),
            dim=1
        )
        continuous = torch.cat((numeric, additional), dim=1)

        soil = x[:, 14:54]
        wilderness = x[:, 10:14]
        categories = torch.cat(
            (
                wilderness * 3.0,
                soil * 4.0,
                (soil @ self.soil_climate) * 1.8,
                (soil @ self.soil_geology) * 1.6
            ),
            dim=1
        )

        spatial = torch.stack(
            (
                (e - 2750.0) / 65.0,
                r / 310.0,
                f / 310.0,
                h / 160.0,
                v / 70.0,
                (e - v - 2750.0) / 90.0,
                sa * 0.65,
                ca * 0.65,
                s / 24.0
            ),
            dim=1
        )
        return continuous, numeric, spatial, categories

    def _prepare_features(self, x):
        continuous, numeric, spatial, categories = self._raw_features(x)
        dense = ((continuous - self.mean) / self.std).clamp(-5.0, 5.0)
        dense = torch.cat((dense, categories), dim=1)
        normalized = ((numeric - self.numeric_mean) / self.numeric_std).clamp(
            -5.0, 5.0
        )
        bins = (
            (numeric[:, :, None] - self.bin_left[None])
            / self.bin_width[None]
        ).clamp(0.0, 1.0)
        bins = (bins - 0.5).flatten(1) * 1.5
        return dense, normalized, spatial, bins

    def _geometry(self, x):
        e, a, s, h, v, r, m, n, t, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.0)
        return torch.stack(
            (
                e, r, f, h, v, s, angle.sin(), angle.cos(),
                m, n, t, e - v,
                x[:, 10:14].argmax(1).float(),
                x[:, 14:54].argmax(1).float(),
                torch.sqrt(h.square() + v.square()),
                torch.atan2(v, h + 1.0)
            ),
            dim=1
        )

    def _neighbors(self, q, ref, ref_y):
        def difference(j):
            return (q[:, j:j + 1] - ref[None, :, j]).abs()

        de = difference(0) / 65.0
        dr = difference(1) / 300.0
        df = difference(2) / 300.0
        dh = difference(3) / 150.0
        dv = difference(4) / 65.0
        ds = difference(5) / 12.0
        dw = (q[:, 12:13] != ref[None, :, 12]).float()
        soil = (q[:, 13:14] != ref[None, :, 13]).float()

        geographic = de.square() + dr.square() + df.square()
        local = geographic + dh.square() * 0.65 + dv.square() * 0.35
        local = local + ds.square() * 0.10 + soil * 0.75
        alternative = geographic * 0.60 + dh.square() * 0.15 + soil * 2.25
        distance = torch.minimum(local, alternative + 0.45) + dw * 100.0

        count = min(self.neighbor_count, ref.shape[0])
        indices = torch.topk(
            distance, count, dim=1, largest=False, sorted=True
        ).indices

        near = ref[indices]
        diff = q[:, None, :] - near
        ad = diff.abs()
        de = ad[:, :, 0] / 65.0
        dr = ad[:, :, 1] / 300.0
        df = ad[:, :, 2] / 300.0
        dh = ad[:, :, 3] / 150.0
        dv = ad[:, :, 4] / 65.0
        ds = ad[:, :, 5] / 12.0
        da = torch.sqrt(diff[:, :, 6].square() + diff[:, :, 7].square())
        same_wilderness = (ad[:, :, 12] == 0).float()
        same_soil = (ad[:, :, 13] == 0).float()
        geographic = torch.sqrt(de.square() + dr.square() + df.square())
        local = torch.sqrt(
            geographic.square() + dh.square() * 0.65 + dv.square() * 0.35
        )
        road_fire = torch.sqrt(dr.square() + df.square())
        shade = torch.sqrt(
            ad[:, :, 8].square() + ad[:, :, 9].square() + ad[:, :, 10].square()
        ) / 60.0

        pairs = torch.stack(
            (
                torch.log1p(local),
                torch.log1p(geographic),
                torch.log1p(road_fire),
                torch.log1p(de),
                torch.log1p(dr),
                torch.log1p(df),
                torch.log1p(dh),
                torch.log1p(dv),
                torch.log1p(ds),
                da,
                torch.log1p(shade),
                torch.log1p(ad[:, :, 11] / 65.0),
                torch.log1p(ad[:, :, 14] / 150.0),
                ad[:, :, 15],
                same_wilderness,
                same_soil,
                torch.exp(-de),
                torch.exp(-dr),
                torch.exp(-df),
                torch.exp(-dh),
                torch.exp(-dv),
                torch.exp(-geographic),
                torch.exp(-local),
                (ad[:, :, 0] < 5.0).float(),
                (ad[:, :, 1] < 20.0).float(),
                (ad[:, :, 2] < 20.0).float(),
                (ad[:, :, 3] < 20.0).float(),
                torch.log1p(torch.maximum(dr, df)),
                torch.log1p(torch.minimum(dr, df)),
                diff[:, :, 0].div(100.0).clamp(-3.0, 3.0),
                diff[:, :, 4].div(80.0).clamp(-3.0, 3.0)
            ),
            dim=2
        )
        labels = F.one_hot(ref_y[indices], 7).float()
        return pairs, labels

    def _all_neighbors(self, query, ref, labels):
        pairs = []
        targets = []
        for q in query.split(self.block_size):
            p, y = self._neighbors(q, ref, labels)
            pairs.append(p)
            targets.append(y)
        return torch.cat(pairs, 0), torch.cat(targets, 0)

    def _new_model(self, kind, members):
        return _ForestNet(
            kind, members, *self.feature_dims
        ).to(self.device)

    @staticmethod
    def _probabilities(logits):
        individual = (logits / 1.12).softmax(dim=-1).mean(0)
        pooled = (logits.mean(0) / 1.28).softmax(dim=-1)
        return individual * 0.80 + pooled * 0.20

    @torch.no_grad()
    def _evaluate_model(self, model, features):
        model.eval()
        result = []
        for start in range(0, features[0].shape[0], 512):
            batch = tuple(z[start:start + 512] for z in features)
            result.append(self._probabilities(model(batch)))
        return torch.cat(result, 0)

    def _train_family(self, kind, features, y, members, validation=None):
        model = self._new_model(kind, members)
        epochs = 82
        checkpoints = (20, 44, 82)
        batch_size = 256
        lr = (0.0030, 0.0026, 0.0021, 0.0022)[kind]

        opt = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=0.018,
            betas=(0.9, 0.995),
            fused=self.device.type == "cuda"
        )
        n = y.shape[0]
        predictions = []
        snapshots = []

        for epoch in range(1, epochs + 1):
            model.train()
            if epoch <= 4:
                rate = lr * (0.3 + 0.7 * epoch / 4.0)
            else:
                progress = (epoch - 4.0) / (epochs - 4.0)
                rate = lr * (0.055 + 0.945 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            for group in opt.param_groups:
                group["lr"] = rate

            permutation = torch.randperm(n, device=self.device)
            for idx in permutation.split(batch_size):
                if idx.numel() < 16:
                    continue
                batch = tuple(z.index_select(0, idx) for z in features)
                target = y.index_select(0, idx)
                opt.zero_grad(set_to_none=True)
                logits = model(batch)
                loss = F.cross_entropy(
                    logits.flatten(0, 1),
                    target.repeat(members),
                    label_smoothing=0.008
                )
                loss.backward()
                opt.step()

            if epoch in checkpoints:
                model.eval()
                if validation is not None:
                    predictions.append(self._evaluate_model(model, validation))
                else:
                    snapshot = self._new_model(kind, members)
                    snapshot.load_state_dict(model.state_dict())
                    snapshot.eval()
                    snapshot.requires_grad_(False)
                    snapshots.append(snapshot)

        if validation is not None:
            return torch.stack(predictions, dim=1)
        return snapshots

    def _fit_local_models(self, predictions, pairs, labels, wilderness, y):
        self.local_models = []
        n = y.shape[0]
        n_predictions = predictions.shape[1]
        for member in range(10):
            model = _LocalNet(pairs.shape[2], n_predictions).to(self.device)
            opt = torch.optim.AdamW(
                model.parameters(),
                lr=0.003,
                weight_decay=0.035,
                fused=self.device.type == "cuda"
            )
            epochs = (16, 22, 28, 20, 25)[member % 5]
            for epoch in range(epochs):
                model.train()
                rate = 0.003 * (
                    0.12 + 0.88 * 0.5 *
                    (1.0 + math.cos(math.pi * epoch / epochs))
                )
                for group in opt.param_groups:
                    group["lr"] = rate
                perm = torch.randperm(n, device=self.device)
                for idx in perm.split(192):
                    opt.zero_grad(set_to_none=True)
                    p = predictions.index_select(0, idx)
                    d = pairs.index_select(0, idx)
                    l = labels.index_select(0, idx)
                    w = wilderness.index_select(0, idx)
                    target = y.index_select(0, idx)
                    logits = model(p, d, l, w)
                    loss = F.cross_entropy(logits, target, label_smoothing=0.004)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()
            model.eval()
            model.requires_grad_(False)
            self.local_models.append(model)

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.block_size = 128
        self.neighbor_count = 96

        x = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32),
            dtype=torch.float32,
            device=self.device
        )
        y = torch.as_tensor(
            np.ascontiguousarray(y_train, dtype=np.int64),
            dtype=torch.long,
            device=self.device
        )
        codes = torch.tensor(
            [
                2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502,
                4201, 4703, 4704, 4744, 4758, 5101, 5151, 6101,
                6102, 6731, 7101, 7102, 7103, 7201, 7202, 7700,
                7701, 7702, 7709, 7710, 7745, 7746, 7755, 7756,
                7757, 7790, 8703, 8707, 8708, 8771, 8772, 8776
            ],
            device=self.device,
            dtype=torch.long
        )
        self.soil_climate = F.one_hot(codes // 1000, 9).float()
        self.soil_geology = F.one_hot((codes // 100) % 10, 8).float()

        continuous, numeric, _, _ = self._raw_features(x)
        self.mean = continuous.mean(0)
        self.std = continuous.std(0).clamp_min(0.05)
        self.numeric_mean = numeric.mean(0)
        self.numeric_std = numeric.std(0).clamp_min(0.05)

        quantiles = torch.linspace(0.0, 1.0, 17, device=self.device)
        edges = torch.quantile(numeric, quantiles, dim=0).transpose(0, 1)
        self.bin_left = edges[:, :-1].contiguous()
        self.bin_width = (edges[:, 1:] - edges[:, :-1]).clamp_min(
            self.numeric_std[:, None] * 0.005
        ).contiguous()

        features = self._prepare_features(x)
        self.feature_dims = tuple(z.shape[1] for z in features)
        self.reference = self._geometry(x).contiguous()
        self.reference_y = y.clone()
        wilderness = x[:, 10:14].contiguous()

        n = y.shape[0]
        nfolds = 5
        fold = torch.empty(n, dtype=torch.long, device=self.device)
        for cls in range(7):
            idx = torch.where(y == cls)[0]
            idx = idx[torch.randperm(idx.numel(), device=self.device)]
            fold[idx] = torch.arange(idx.numel(), device=self.device) % nfolds

        oof = torch.empty(n, 12, 7, device=self.device)
        oof_pairs = None
        oof_labels = None

        for k in range(nfolds):
            train_idx = torch.where(fold != k)[0]
            val_idx = torch.where(fold == k)[0]
            train_features = tuple(z.index_select(0, train_idx) for z in features)
            val_features = tuple(z.index_select(0, val_idx) for z in features)
            train_y = y.index_select(0, train_idx)

            pairs, neighbor_labels = self._all_neighbors(
                self.reference.index_select(0, val_idx),
                self.reference.index_select(0, train_idx),
                train_y
            )
            if oof_pairs is None:
                oof_pairs = torch.empty(
                    n, pairs.shape[1], pairs.shape[2],
                    device=self.device
                )
                oof_labels = torch.empty(
                    n, neighbor_labels.shape[1], 7,
                    device=self.device
                )
            oof_pairs[val_idx] = pairs
            oof_labels[val_idx] = neighbor_labels

            for kind in range(4):
                prediction = self._train_family(
                    kind, train_features, train_y, 8, val_features
                )
                oof[val_idx, kind * 3:kind * 3 + 3] = prediction

        self._fit_local_models(
            oof, oof_pairs, oof_labels, wilderness, y
        )
        del oof, oof_pairs, oof_labels

        self.models = []
        for kind in range(4):
            self.models.extend(
                self._train_family(kind, features, y, 12)
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def _predict_block(self, x):
        features = self._prepare_features(x)
        probabilities = torch.stack(
            [self._probabilities(model(features)) for model in self.models],
            dim=1
        )
        geometry = self._geometry(x)
        pairs, labels = self._neighbors(
            geometry, self.reference, self.reference_y
        )
        wilderness = x[:, 10:14]
        local = torch.stack(
            [
                model(probabilities, pairs, labels, wilderness).softmax(1)
                for model in self.local_models
            ],
            dim=0
        ).mean(0)
        base = probabilities.mean(1)
        return (0.955 * local + 0.045 * base).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        x = torch.as_tensor(
            np.ascontiguousarray(X, dtype=np.float32),
            dtype=torch.float32,
            device=self.device
        )
        if x.shape[0] == 0:
            return np.empty(0, dtype=np.int64)

        results = []
        for block in x.split(self.block_size):
            count = block.shape[0]
            if count < self.block_size:
                block = torch.cat(
                    (
                        block,
                        block[:1].expand(self.block_size - count, -1)
                    ),
                    dim=0
                )
            results.append(self._predict_block(block)[:count])
        return torch.cat(results).cpu().numpy()
