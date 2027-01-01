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
        self.device = x.device
        numeric, continuous, spatial = self._raw(x)
        self.mean = numeric.mean(0)
        self.scale = numeric.std(0).clamp_min(1e-4)
        self.spatial_mean = spatial.mean(0)

        levels = torch.linspace(0.025, 0.975, 17, device=x.device)
        self.knots = torch.quantile(continuous, levels, dim=0).T.contiguous()
        gaps = self.knots[:, 1:] - self.knots[:, :-1]
        floor = continuous.std(0).clamp_min(1e-4)[:, None] * 0.035
        self.width = torch.maximum(gaps, floor)
        self.indicator_mean = x[:, 10:].mean(0)

        self.period_scale = x.new_tensor([
            130.0, 22.0, 180.0, 65.0, 650.0,
            65.0, 70.0, 85.0, 650.0, 130.0,
            180.0, 850.0, 850.0
        ])
        self.spatial_scale = x.new_tensor([
            105.0, 350.0, 350.0, 165.0, 80.0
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

        numeric = torch.stack([
            e, east, north, s, h, v, r, m, n, p, f,
            water, dist, inclination, v.abs(),
            torch.log1p(h), torch.log1p(r), torch.log1p(f),
            torch.log1p(v.abs()), r - f, r + f,
            r - h, f - h, torch.minimum(r, f),
            torch.maximum(r, f), m - p, n - m, n - p,
            m + n + p, steep * east, steep * north,
            torch.cos(slope), e + v, e - 0.25 * h,
            f / (r + f + 100.0), h / (dist + 1.0),
            torch.sqrt(r.square() + f.square() + 1.0)
        ], dim=1)

        continuous = torch.stack([
            e, s, h, v, r, m, n, p, f, water,
            dist, r - f, r + f
        ], dim=1)

        spatial = torch.stack([e, r, f, h, v], dim=1)
        return numeric, continuous, spatial

    def transform(self, x):
        numeric, continuous, spatial = self._raw(x)
        z = ((numeric - self.mean) / self.scale).clamp(-5.0, 5.0)

        indicators = x[:, 10:] - self.indicator_mean
        indicators = torch.cat([
            indicators[:, :4] * 2.8,
            indicators[:, 4:] * 3.8
        ], dim=1)

        a = x[:, 1:2] * (math.pi / 180.0)
        harmonics = torch.cat([
            torch.sin(2.0 * a), torch.cos(2.0 * a),
            torch.sin(3.0 * a), torch.cos(3.0 * a)
        ], dim=1)

        bins = (
            (continuous[:, :, None] - self.knots[None, :, :-1])
            / self.width[None, :, :]
        ).clamp(0.0, 1.0)
        bins = (bins - 0.5).flatten(1)

        base = torch.cat([z, indicators, harmonics], dim=1)
        periodic = (
            (continuous - self.knots[:, 8]) / self.period_scale
        )
        spatial = (spatial - self.spatial_mean) / self.spatial_scale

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


class _TabNet(nn.Module):
    def __init__(self, members, base_dim, bin_dim, device):
        super().__init__()
        self.members = members
        groups = torch.arange(members, device=device) % 3
        self.register_buffer("groups", groups)

        univariate = torch.linspace(-1.7, 1.8, 7, device=device)
        univariate = univariate[None, None, :].expand(members, 13, 7)
        univariate = univariate + 0.24 * torch.randn(
            members, 13, 7, device=device
        )
        freq = torch.exp(univariate)
        importance = torch.tensor([
            1.0, 0.38, 0.65, 0.55, 1.0,
            0.35, 0.35, 0.35, 1.0, 0.8,
            0.5, 0.75, 0.65
        ], device=device)

        self.register_buffer("freq", freq)
        self.register_buffer("importance", importance[None, None, :, None])

        projection = torch.randn(members, 5, 64, device=device)
        projection[:, 3:, :] *= 0.40
        radii = torch.exp(
            torch.empty(members, 1, 64, device=device).uniform_(-1.3, 1.65)
        )
        projection = projection * radii
        self.register_buffer("projection", projection)

        self.register_buffer(
            "bin_weight",
            torch.tensor([0.72, 0.40, 0.43], device=device)[groups, None, None]
        )
        self.register_buffer(
            "period_weight",
            torch.tensor([0.0, 0.54, 0.31], device=device)[groups, None, None]
        )
        self.register_buffer(
            "spatial_weight",
            torch.tensor([0.0, 0.16, 0.49], device=device)[groups, None, None]
        )

        dimensions = base_dim + bin_dim + 13 * 14 + 128
        self.first = _Block(members, dimensions, 256, 0.18)
        self.second = _Block(members, 256, 256, 0.23)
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
            base,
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


class _Neighborhood:
    def __init__(self, x, y, k=64):
        self.k = min(k, len(x) - 1)
        self.g = _Features.geometry(x)
        self.wilderness = x[:, 10:14].argmax(1)
        self.soil = x[:, 14:].argmax(1)
        self.labels = F.one_hot(y, 7).float()

    def _indices(self, g, wilderness, soil, self_indices):
        ref = self.g
        delta = g[:, 0:1] - ref[:, 0].unsqueeze(0)
        distance = delta.square()
        for j in (1, 2):
            difference = g[:, j:j + 1] - ref[:, j].unsqueeze(0)
            distance.add_(difference.square())

        for j, weight in ((3, 0.48), (4, 0.30), (5, 0.18)):
            difference = g[:, j:j + 1] - ref[:, j].unsqueeze(0)
            distance.add_(difference.square().clamp_max_(16.0), alpha=weight)

        distance.add_(
            (soil[:, None] != self.soil[None, :]).float(), alpha=0.85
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

        e = delta[:, :, 0]
        r = delta[:, :, 1]
        f = delta[:, :, 2]
        h = delta[:, :, 3]
        v = delta[:, :, 4]

        geo = torch.sqrt(e.square() + r.square() + f.square() + 1e-6)
        terrain = torch.sqrt(
            geo.square() + 0.5 * h.square() + 0.35 * v.square() + 1e-6
        )
        road_fire = torch.sqrt(r.square() + f.square() + 1e-6)

        extras = torch.stack([
            same_soil, same_wilderness,
            torch.log1p(geo), torch.log1p(terrain),
            torch.log1p(road_fire),
            1.0 / (0.5 + geo),
            1.0 / (0.5 + terrain),
            torch.asinh(r - f), torch.asinh(r + f),
            torch.log1p(torch.maximum(r.abs(), f.abs())),
            torch.log1p(torch.minimum(r.abs(), f.abs())),
            e / (0.5 + geo),
            h / (0.5 + terrain),
            v / (0.5 + terrain)
        ], dim=-1)

        pair = torch.cat([signed, absolute, extras], dim=-1)
        labels = self.labels[indices]
        return pair, labels

    def training_data(self, x):
        pairs = []
        labels = []
        for start in range(0, len(x), 256):
            end = min(start + 256, len(x))
            ids = torch.arange(start, end, device=x.device)
            pair, label = self.make(x[start:end], ids)
            pairs.append(pair)
            labels.append(label)
        return torch.cat(pairs, dim=0), torch.cat(labels, dim=0)


class _GraphNet(nn.Module):
    def __init__(self, members, base_dim, bin_dim, pair_dim, device):
        super().__init__()
        self.members = members
        self.heads = 12
        self.pair1 = _Linear(members, pair_dim, 64)
        self.pair2 = _Linear(members, 64, 64)
        self.context = _Linear(members, base_dim, 64)
        self.attention = _Linear(members, 64, self.heads)
        self.values = _Linear(members, 64, 8)

        prior = torch.tensor([
            0.0, 0.5, 1.0, 1.5, 2.0, 2.5,
            3.0, 3.5, 4.0, 5.0, 6.0, 8.0
        ], device=device)
        self.register_buffer("prior", prior.view(1, 1, 1, -1))

        keep = torch.linspace(0.67, 0.92, members, device=device)
        self.register_buffer("keep", keep.view(members, 1, 1, 1))

        self.query = _Block(members, base_dim + bin_dim, 160, 0.20)
        pooled_dim = self.heads * 15
        self.first = _Block(
            members, 160 + pooled_dim + 14, 224, 0.23
        )
        self.second = _Block(members, 224, 160, 0.18)
        self.third = _Block(members, 160, 96, 0.10)
        self.output = _Linear(members, 96, 7)

    def forward(self, base, bins, pair, labels):
        m = self.members
        if base.ndim == 2:
            base = base.unsqueeze(0).expand(m, -1, -1)
            bins = bins.unsqueeze(0).expand(m, -1, -1)
            pair = pair.unsqueeze(0).expand(m, -1, -1, -1)
            labels = labels.unsqueeze(0).expand(m, -1, -1, -1)

        b, k = pair.shape[1:3]
        query = self.query(torch.cat([base, bins * 0.48], dim=-1))
        context = self.context(base).unsqueeze(2)

        z = self.pair1(pair.reshape(m, b * k, -1))
        z = z.reshape(m, b, k, 64)
        z = F.silu(z + 0.30 * context)
        z = F.silu(self.pair2(z.reshape(m, b * k, 64)))

        attention = self.attention(z).reshape(m, b, k, self.heads)
        values = torch.tanh(self.values(z)).reshape(m, b, k, 8)

        log_distance = pair[:, :, :, 30:31]
        same_soil = pair[:, :, :, 28:29]
        attention = attention - self.prior * log_distance

        if self.training:
            mask = torch.rand(
                m, b, k, 1, device=pair.device
            ) > self.keep
            mask[:, :, -1, :] = False
            attention = attention.masked_fill(mask, -1e4)

        attention = torch.softmax(attention, dim=2)

        joined = torch.cat([labels, values], dim=-1)
        pooled = torch.matmul(
            attention.transpose(-1, -2), joined
        ).reshape(m, b, -1)

        simple_score = -3.0 * log_distance + 0.85 * same_soil
        if self.training:
            simple_score = simple_score.masked_fill(mask, -1e4)
        simple = (
            torch.softmax(simple_score, dim=2) * labels
        ).sum(dim=2)

        close_score = -7.0 * log_distance
        if self.training:
            close_score = close_score.masked_fill(mask, -1e4)
        close = (
            torch.softmax(close_score, dim=2) * labels
        ).sum(dim=2)

        x = torch.cat([
            query, pooled * 2.5, simple * 3.0, close * 2.0
        ], dim=-1)
        x = self.first(x)
        x = self.second(x)
        x = self.third(x)
        return self.output(x)


class Classifier:
    def __init__(self):
        self.device = None
        self.models = []
        self.batch_size = 64

    @staticmethod
    def _array(x):
        return np.ascontiguousarray(x, dtype=np.float32)

    @staticmethod
    def _schedule(epoch, epochs, peak):
        if epoch < 4:
            return peak * (0.25 + 0.75 * (epoch + 1) / 4.0)
        t = (epoch - 4.0) / max(1.0, epochs - 5.0)
        return peak * (0.045 + 0.955 * 0.5 * (1.0 + math.cos(math.pi * t)))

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
    def _probabilities(logits, graph):
        if graph:
            return torch.stack([
                torch.softmax(logits / t, dim=-1).mean(dim=0)
                for t in (0.85, 1.15)
            ], dim=0)

        result = []
        for group in range(3):
            group_logits = logits[group::3]
            for t in (0.85, 1.15):
                result.append(
                    torch.softmax(group_logits / t, dim=-1).mean(dim=0)
                )
        return torch.stack(result, dim=0)

    @torch.no_grad()
    def _evaluate(self, model, features, graph_data=None):
        result = []
        graph = graph_data is not None
        n = features[0].shape[0]
        model.eval()

        for start in range(0, n, 128):
            end = min(n, start + 128)
            if graph:
                logits = model(
                    features[0][start:end],
                    features[1][start:end],
                    graph_data[0][start:end],
                    graph_data[1][start:end]
                )
            else:
                logits = model(tuple(z[start:end] for z in features))
            result.append(self._probabilities(logits, graph))
        return torch.cat(result, dim=1)

    def _train(self, x, y, members, graph, validation=None, deadline=None):
        device = x.device
        transform = _Features(x)
        features = transform.transform(x)
        base_dim = features[0].shape[1]
        bin_dim = features[1].shape[1]
        neighborhood = None
        graph_data = None
        valid_features = None
        valid_graph = None

        if validation is not None:
            valid_features = transform.transform(validation)

        if graph:
            neighborhood = _Neighborhood(x, y)
            graph_data = neighborhood.training_data(x)
            if validation is not None:
                chunks = [
                    neighborhood.make(validation[i:i + 256])
                    for i in range(0, len(validation), 256)
                ]
                valid_graph = tuple(
                    torch.cat([chunk[j] for chunk in chunks], dim=0)
                    for j in range(2)
                )
            model = _GraphNet(
                members, base_dim, bin_dim,
                graph_data[0].shape[-1], device
            ).to(device)
            batch = 192
            epochs = 88
            peak = 0.0030
            checkpoints = (34, 60, 88)
        else:
            model = _TabNet(
                members, base_dim, bin_dim, device
            ).to(device)
            batch = 256
            epochs = 104
            peak = 0.0035
            checkpoints = (40, 72, 104)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=peak,
            betas=(0.9, 0.975),
            weight_decay=0.012,
            fused=(device.type == "cuda")
        )

        snapshots = []
        predictions = []
        n = len(y)

        for epoch in range(epochs):
            model.train()
            lr = self._schedule(epoch, epochs, peak)
            for p in optimizer.param_groups:
                p["lr"] = lr

            order = self._permutations(members, n, device)
            for start in range(0, n, batch):
                indices = order[:, start:start + batch]
                if indices.shape[1] < 16:
                    continue

                optimizer.zero_grad(set_to_none=True)

                if graph:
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
                    label_smoothing=0.008 if graph else 0.012
                )
                loss.backward()
                optimizer.step()

            checkpoint = epoch + 1 in checkpoints
            stop = False

            if deadline is not None and (epoch + 1) % 4 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                stop = time.monotonic() >= deadline

            if checkpoint or stop:
                model.eval()
                if validation is not None:
                    predictions.append(
                        self._evaluate(model, valid_features, valid_graph)
                    )
                else:
                    snapshots.append(self._snapshot(model))

            if stop:
                break

        if validation is not None:
            while len(predictions) < 3:
                predictions.append(predictions[-1])
            return torch.cat(predictions, dim=0)

        while len(snapshots) < 3:
            snapshots.append(snapshots[-1])

        model.eval()
        return transform, neighborhood, model, snapshots

    @staticmethod
    def _blend(validation, y):
        count = validation.shape[0]
        valid = validation.double()
        idx = torch.arange(len(y), device=y.device)
        likelihood = valid[:, idx, y].clamp_min(1e-10)

        prior = torch.ones(count, dtype=torch.float64, device=y.device)
        prior[:18] *= 0.64 / 18.0
        prior[18:] *= 0.36 / 6.0
        prior /= prior.sum()

        weights = prior.clone()
        for _ in range(180):
            mix = (weights[:, None] * likelihood).sum(0).clamp_min(1e-12)
            gradient = (likelihood / mix[None, :]).mean(1)
            gradient = gradient - 0.006 * torch.log(
                (weights / prior).clamp_min(1e-12)
            )
            weights = weights * torch.exp(1.9 * (gradient - gradient.mean()))
            weights = weights / weights.sum()

        weights = 0.91 * weights + 0.09 * prior
        return weights.float()

    @staticmethod
    def _stratified_split(y, seed):
        rng = np.random.RandomState(seed)
        training = []
        validation = []
        for label in range(7):
            ix = np.flatnonzero(y == label)
            rng.shuffle(ix)
            cut = max(1, int(round(len(ix) * 0.17)))
            validation.append(ix[:cut])
            training.append(ix[cut:])
        train = np.concatenate(training)
        valid = np.concatenate(validation)
        rng.shuffle(train)
        rng.shuffle(valid)
        return train, valid

    def fit(self, X_train, y_train, seed):
        start_time = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = False

        x_np = self._array(X_train)
        y_np = np.ascontiguousarray(y_train, dtype=np.int64)
        x = torch.as_tensor(x_np, device=self.device)
        y = torch.as_tensor(y_np, device=self.device)

        train_np, valid_np = self._stratified_split(y_np, int(seed))
        train_ids = torch.as_tensor(
            train_np, dtype=torch.long, device=self.device
        )
        valid_ids = torch.as_tensor(
            valid_np, dtype=torch.long, device=self.device
        )

        x_train = x[train_ids]
        y_train_t = y[train_ids]
        x_valid = x[valid_ids]
        y_valid = y[valid_ids]

        gpu = self.device.type == "cuda"
        val_tab_members = 12 if gpu else 3
        val_graph_members = 6 if gpu else 2
        tab_members = 24 if gpu else 6
        graph_members = 12 if gpu else 3

        tab_valid = self._train(
            x_train, y_train_t, val_tab_members, False,
            validation=x_valid,
            deadline=start_time + 680.0
        )
        graph_valid = self._train(
            x_train, y_train_t, val_graph_members, True,
            validation=x_valid,
            deadline=start_time + 1550.0
        )

        validation = torch.cat([tab_valid, graph_valid], dim=0)
        self.weights = self._blend(validation, y_valid)

        del validation, tab_valid, graph_valid
        del x_train, y_train_t, x_valid, y_valid

        self.models = []

        tab = self._train(
            x, y, tab_members, False,
            deadline=start_time + 2650.0
        )
        self.models.append(self._prepare(tab, self.weights[:18], False))
        del tab

        graph = self._train(
            x, y, graph_members, True,
            deadline=start_time + 4060.0
        )
        self.models.append(self._prepare(graph, self.weights[18:], True))
        del graph

        if gpu:
            torch.cuda.synchronize(self.device)
        return self

    def _prepare(self, trained, weights, graph):
        transform, neighborhood, model, states = trained
        per_checkpoint = 2 if graph else 6
        components = []

        for i, state in enumerate(states):
            if graph:
                instance = _GraphNet(
                    model.members,
                    model.context.weight.shape[1],
                    model.query.linear.weight.shape[1]
                    - model.context.weight.shape[1],
                    model.pair1.weight.shape[1],
                    self.device
                ).to(self.device)
            else:
                base_dim = transform.mean.numel() + 44 + 4
                bin_dim = transform.width.numel()
                instance = _TabNet(
                    model.members, base_dim, bin_dim, self.device
                ).to(self.device)

            instance.load_state_dict(state)
            instance.eval()
            instance.requires_grad_(False)
            w = weights[
                i * per_checkpoint:(i + 1) * per_checkpoint
            ].reshape(-1, 1, 1).contiguous()
            components.append((instance, w))

        return transform, neighborhood, components

    @torch.inference_mode()
    def _predict_block(self, x):
        total = torch.zeros(
            (self.batch_size, 7), dtype=torch.float32, device=self.device
        )

        for transform, neighborhood, components in self.models:
            features = transform.transform(x)
            graph = neighborhood is not None
            if graph:
                pair, labels = neighborhood.make(x)

            for model, weights in components:
                if graph:
                    logits = model(features[0], features[1], pair, labels)
                else:
                    logits = model(features)
                probabilities = self._probabilities(logits, graph)
                total.add_((probabilities * weights).sum(dim=0))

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
