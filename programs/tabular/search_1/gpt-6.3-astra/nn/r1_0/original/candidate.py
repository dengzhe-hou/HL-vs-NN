import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Features(nn.Module):
    def __init__(self, x, extended):
        super().__init__()
        self.extended = extended
        u = self._numeric(x)
        self.register_buffer("mean", u.mean(0))
        self.register_buffer("std", u.std(0, unbiased=False).clamp_min(0.01))
        self.n_numeric = u.shape[1]

    def _numeric(self, x):
        a = x[:, :10]
        elevation, aspect, slope, water, vertical, road, morning, noon, evening, fire = a.unbind(1)
        angle = aspect * (math.pi / 180.0)
        incline = slope * (math.pi / 180.0)
        sin_a = angle.sin()
        cos_a = angle.cos()
        sin_s = incline.sin()
        values = [
            elevation, slope, water, vertical, road,
            morning, noon, evening, fire, sin_a, cos_a,
            elevation - vertical,
        ]
        if self.extended:
            values.extend([
                torch.sqrt(water.square() + vertical.square()),
                vertical.abs(),
                torch.log1p(water.clamp_min(0)),
                torch.log1p(road.clamp_min(0)),
                torch.log1p(fire.clamp_min(0)),
                torch.asinh(vertical / 25.0),
                sin_a * sin_s,
                cos_a * sin_s,
                road - fire,
                road + fire,
                road - water,
                fire - water,
                torch.minimum(road, fire),
                (morning + noon + evening) / 3.0,
                morning - evening,
                torch.atan2(vertical, water + 1.0),
            ])
        return torch.stack(values, 1)

    def forward(self, x):
        u = ((self._numeric(x) - self.mean) / self.std).clamp(-6.0, 6.0)
        flags = torch.stack([
            (x[:, 3] == 0).float(),
            (x[:, 4] == 0).float(),
            (x[:, 4] < 0).float(),
            (x[:, 2] == 0).float(),
            (x[:, 8] == 0).float(),
        ], 1)
        categorical = torch.cat((x[:, 10:14] * 2.0, x[:, 14:] * 2.5, flags), 1)
        return u, categorical


class _Periodic(nn.Module):
    def __init__(self, n, frequencies, width, scale):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(n, frequencies) * scale)
        self.weight = nn.Parameter(torch.empty(n, 2 * frequencies, width))
        self.bias = nn.Parameter(torch.zeros(n, width))
        nn.init.normal_(self.weight, std=1.0 / math.sqrt(frequencies))
        self.out_dim = n * width

    def forward(self, x):
        angles = x.unsqueeze(-1) * self.freq * (2.0 * math.pi)
        h = torch.cat((angles.cos(), angles.sin()), -1)
        h = torch.bmm(h.transpose(0, 1), self.weight).transpose(0, 1)
        return F.silu(h + self.bias).flatten(1)


class _Piecewise(nn.Module):
    def __init__(self, x, bins, width):
        super().__init__()
        n = x.shape[1]
        q = torch.linspace(0, 1, bins + 1, device=x.device)
        edges = torch.quantile(x, q, dim=0).T.contiguous()
        self.register_buffer("left", edges[:, :-1].contiguous())
        self.register_buffer("inverse", (edges[:, 1:] - edges[:, :-1]).clamp_min(1e-4).reciprocal())
        self.weight = nn.Parameter(torch.randn(n, bins, width) * (2.0 / math.sqrt(bins)))
        self.bias = nn.Parameter(torch.zeros(n, width))
        self.out_dim = n * width

    def forward(self, x):
        h = ((x.unsqueeze(-1) - self.left) * self.inverse).clamp(0.0, 1.0) - 0.5
        h = torch.bmm(h.transpose(0, 1), self.weight).transpose(0, 1)
        return F.silu(h + self.bias).flatten(1)


class _Residual(nn.Module):
    def __init__(self, d, dropout, batch_norm=False):
        super().__init__()
        self.norm = nn.BatchNorm1d(d) if batch_norm else nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d * 2)
        self.fc2 = nn.Linear(d * 2, d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.fc1(self.norm(x))
        h = self.dropout(F.silu(h))
        return x + self.fc2(h)


class _Encoder(nn.Module):
    def __init__(self, numeric, category_dim, config):
        super().__init__()
        n = numeric.shape[1]
        d = config["d"]
        if config["embedding"] == "piece":
            self.embedding = _Piecewise(numeric, 32, 12)
        else:
            self.embedding = _Periodic(n, 16, 12, config["scale"])
        self.proj = nn.Linear(self.embedding.out_dim + n + category_dim, d)

    def forward(self, u, c):
        return self.proj(torch.cat((self.embedding(u), u, c), 1))


class _Head(nn.Module):
    def __init__(self, d, depth, dropout, batch_norm=False):
        super().__init__()
        self.blocks = nn.Sequential(*[
            _Residual(d, dropout, batch_norm) for _ in range(depth)
        ])
        norm = nn.BatchNorm1d(d) if batch_norm else nn.LayerNorm(d)
        self.output = nn.Sequential(norm, nn.SiLU(), nn.Linear(d, 7))

    def forward(self, x):
        return self.output(self.blocks(x))


class _MLP(nn.Module):
    def __init__(self, x, y, config):
        super().__init__()
        self.features = _Features(x, config["extended"])
        u, c = self.features(x)
        self.encoder = _Encoder(u, c.shape[1], config)
        self.head = _Head(config["d"], 3, config["dropout"], True)
        self.train_u = u
        self.train_c = c

    def train_forward(self, idx):
        return self.head(self.encoder(self.train_u[idx], self.train_c[idx]))

    def prepare(self):
        pass

    def release(self):
        self.train_u = None
        self.train_c = None

    def forward(self, x):
        u, c = self.features(x)
        return self.head(self.encoder(u, c))


def _nearest(q, bank, bank_norm, count, exclude=None):
    dist = torch.addmm(bank_norm.unsqueeze(0), q, bank.T, beta=1.0, alpha=-2.0)
    if exclude is not None:
        dist.scatter_(1, exclude[:, None], float("inf"))
    return torch.topk(dist, count, dim=1, largest=False, sorted=True).indices


class _Retrieval(nn.Module):
    def __init__(self, x, y, config):
        super().__init__()
        d = config["d"]
        self.features = _Features(x, config["extended"])
        u, c = self.features(x)
        self.encoder = _Encoder(u, c.shape[1], config)
        self.train_u = u
        self.train_c = c
        self.register_buffer("labels", y)
        self.key = nn.Linear(d, 96, bias=False)
        self.key_block = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.label_embedding = nn.Embedding(7, d)
        nn.init.normal_(self.label_embedding.weight, std=0.45)
        self.delta = nn.Sequential(
            nn.Linear(96, d),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(d, d, bias=False),
        )
        self.context_dropout = nn.Dropout(config["attention_dropout"])
        self.head = _Head(d, 2, config["dropout"])
        self.k = min(config["neighbors"], len(y) - 1)
        self.bank = None
        self.bank_norm = None

    def make_key(self, h):
        return self.key(h + self.key_block(h))

    def classify(self, h, q, bank, bank_norm, exclude=None):
        with torch.no_grad():
            idx = _nearest(q.detach(), bank.detach(), bank_norm, self.k, exclude)
        keys = bank[idx]
        diff = q[:, None, :] - keys
        scores = -diff.square().sum(-1)
        weights = self.context_dropout(scores.softmax(1))
        values = self.label_embedding(self.labels[idx]) + self.delta(diff)
        context = torch.bmm(weights.unsqueeze(1), values).squeeze(1)
        return self.head(h + context)

    def train_forward(self, idx):
        h = self.encoder(self.train_u, self.train_c)
        bank = self.make_key(h)
        norm = bank.detach().square().sum(1)
        return self.classify(h[idx], bank[idx], bank, norm, idx)

    @torch.no_grad()
    def prepare(self):
        h = self.encoder(self.train_u, self.train_c)
        self.bank = self.make_key(h).contiguous()
        self.bank_norm = self.bank.square().sum(1)

    def release(self):
        self.train_u = None
        self.train_c = None

    def forward(self, x):
        u, c = self.features(x)
        h = self.encoder(u, c)
        return self.classify(h, self.make_key(h), self.bank, self.bank_norm)


class _Spatial(nn.Module):
    def __init__(self, x, y, config):
        super().__init__()
        d = config["d"]
        self.features = _Features(x, config["extended"])
        u, c = self.features(x)
        self.encoder = _Encoder(u, c.shape[1], config)
        self.train_u = u
        self.train_c = c
        self.register_buffer("raw", x)
        self.register_buffer("targets", F.one_hot(y, 7).float())
        self.register_buffer("coordinate_mean", x[:, :10].mean(0))
        self.register_buffer("pair_scale", x.new_tensor([
            20.0, 45.0, 6.0, 90.0, 25.0, 100.0, 20.0, 15.0, 25.0, 100.0
        ]))
        self.k = min(64, len(y) - 1)
        self.heads = 6
        coords = self.coordinates(x)
        self.register_buffer("coords", coords)
        self.register_buffer("coords_norm", coords.square().sum(1))
        self.pair_net = nn.Sequential(
            nn.Linear(27, 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
        )
        self.attention = nn.Linear(48, self.heads)
        self.query = nn.Linear(d, 12)
        self.query_attention = nn.Linear(48, 12)
        self.null_score = nn.Parameter(torch.zeros(self.heads))
        self.value = nn.Linear(48, 16)
        self.context = nn.Sequential(
            nn.Linear(self.heads * (7 + 16), d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.drop = nn.Dropout(0.2)
        self.head = _Head(d, 2, config["dropout"])
        self.train_neighbors = None
        self.train_pairs = None

    def coordinates(self, x):
        a = x[:, :10] - self.coordinate_mean
        return torch.cat((
            a[:, 0:1] / 35.0,
            a[:, 3:4] / 170.0,
            a[:, 4:5] / 65.0,
            a[:, 5:6] / 140.0,
            a[:, 9:10] / 140.0,
            x[:, 10:14] * 30.0,
            x[:, 14:] * 1.3,
        ), 1)

    def pair_features(self, x, idx):
        neighbor = self.raw[idx]
        delta = x[:, None, :10] - neighbor[:, :, :10]
        angle = delta[:, :, 1]
        angle = torch.remainder(angle + 180.0, 360.0) - 180.0
        delta = torch.cat((delta[:, :, :1], angle.unsqueeze(-1), delta[:, :, 2:]), -1)
        scaled = delta / self.pair_scale
        signed = torch.asinh(scaled)
        magnitude = torch.log1p(scaled.abs())
        soil_match = (x[:, None, 14:] * neighbor[:, :, 14:]).sum(-1)
        wilderness_match = (x[:, None, 10:14] * neighbor[:, :, 10:14]).sum(-1)
        horizontal = torch.sqrt(delta[:, :, 5].square() + delta[:, :, 9].square())
        hydro = (delta[:, :, 0] - delta[:, :, 4]).abs()
        extra = torch.stack((
            soil_match,
            wilderness_match,
            torch.log1p(horizontal / 50.0),
            torch.log1p(hydro / 20.0),
            (delta[:, :, 0].abs() < 5.0).float(),
            (delta[:, :, 3] == 0).float(),
            torch.log1p(torch.maximum(delta[:, :, 5].abs(), delta[:, :, 9].abs()) / 30.0),
        ), -1)
        return torch.cat((signed, magnitude, extra), -1)

    @torch.no_grad()
    def setup_training(self):
        neighbors = []
        pairs = []
        for idx in torch.arange(len(self.raw), device=self.raw.device).split(512):
            loc = _nearest(self.coords[idx], self.coords, self.coords_norm, self.k, idx)
            neighbors.append(loc)
            pairs.append(self.pair_features(self.raw[idx], loc))
        self.train_neighbors = torch.cat(neighbors)
        self.train_pairs = torch.cat(pairs)

    def classify(self, h, idx, pairs):
        z = self.pair_net(pairs)
        scores = self.attention(z)
        q = self.query(h).reshape(-1, self.heads, 2)
        a = self.query_attention(z).reshape(z.shape[0], z.shape[1], self.heads, 2)
        scores = scores + (a * q[:, None]).sum(-1)
        scores = scores.transpose(1, 2)
        null = self.null_score[None, :, None].expand(h.shape[0], -1, 1)
        weights = torch.cat((scores, null), -1).softmax(-1)[:, :, :-1]
        weights = self.drop(weights)
        values = torch.cat((self.targets[idx], self.value(z)), -1)
        context = torch.bmm(weights, values).flatten(1)
        return self.head(h + self.context(context))

    def train_forward(self, idx):
        h = self.encoder(self.train_u[idx], self.train_c[idx])
        return self.classify(h, self.train_neighbors[idx], self.train_pairs[idx])

    def prepare(self):
        pass

    def release(self):
        self.train_neighbors = None
        self.train_pairs = None
        self.train_u = None
        self.train_c = None

    def forward(self, x):
        u, c = self.features(x)
        h = self.encoder(u, c)
        idx = _nearest(self.coordinates(x), self.coords, self.coords_norm, self.k)
        return self.classify(h, idx, self.pair_features(x, idx))


class Classifier:
    def __init__(self):
        self.models = []
        self.batch_size = 64

    def _configs(self):
        return [
            dict(kind="retrieval", embedding="periodic", extended=False,
                 scale=0.65, d=160, dropout=0.18, attention_dropout=0.25,
                 neighbors=64, lr=0.0022, wd=0.002, epochs=90, batch=512),
            dict(kind="mlp", embedding="periodic", extended=True,
                 scale=1.4, d=256, dropout=0.25,
                 lr=0.0025, wd=0.005, epochs=110, batch=256),
            dict(kind="spatial", embedding="periodic", extended=False,
                 scale=0.8, d=192, dropout=0.22,
                 lr=0.002, wd=0.004, epochs=90, batch=384),
            dict(kind="retrieval", embedding="periodic", extended=True,
                 scale=0.35, d=160, dropout=0.2, attention_dropout=0.3,
                 neighbors=96, lr=0.002, wd=0.003, epochs=90, batch=512),
            dict(kind="mlp", embedding="piece", extended=True,
                 scale=0.0, d=256, dropout=0.25,
                 lr=0.0025, wd=0.005, epochs=110, batch=256),
            dict(kind="retrieval", embedding="piece", extended=False,
                 scale=0.0, d=160, dropout=0.18, attention_dropout=0.25,
                 neighbors=64, lr=0.002, wd=0.003, epochs=90, batch=512),
            dict(kind="mlp", embedding="periodic", extended=False,
                 scale=3.0, d=256, dropout=0.25,
                 lr=0.002, wd=0.005, epochs=110, batch=256),
        ]

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _build(self, x, y, config):
        cls = {
            "mlp": _MLP,
            "retrieval": _Retrieval,
            "spatial": _Spatial,
        }[config["kind"]]
        model = cls(x, y, config).to(self.device)
        if isinstance(model, _Spatial):
            model.setup_training()
        return model

    @torch.no_grad()
    def _evaluate(self, model, x):
        model.eval()
        model.prepare()
        return torch.cat([model(a) for a in x.split(256)], 0)

    def _train(self, x, y, config, seed, epochs, validation=None):
        torch.manual_seed(int(seed))
        model = self._build(x, y, config)
        decay = []
        no_decay = []
        for name, p in model.named_parameters():
            if p.ndim < 2 or name.endswith("freq"):
                no_decay.append(p)
            else:
                decay.append(p)
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": config["wd"]},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=config["lr"],
            betas=(0.9, 0.99),
            fused=self.device.type == "cuda",
        )
        batch = config["batch"]
        total_epochs = config["epochs"]
        checkpoints = sorted(set([
            int(total_epochs * 0.2),
            int(total_epochs * 0.35),
            int(total_epochs * 0.5),
            int(total_epochs * 0.65),
            int(total_epochs * 0.8),
            total_epochs,
        ]))
        records = {}
        completed = 0
        for epoch in range(1, epochs + 1):
            model.train()
            progress = (epoch - 1) / max(1, total_epochs - 1)
            lr = config["lr"] * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            if epoch <= 3:
                lr *= (epoch + 1) / 4.0
            for group in optimizer.param_groups:
                group["lr"] = lr
            permutation = torch.randperm(len(y), device=self.device)
            for idx in permutation.split(batch):
                if idx.numel() < 2:
                    continue
                optimizer.zero_grad(set_to_none=True)
                logits = model.train_forward(idx)
                loss = F.cross_entropy(logits, y[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            completed = epoch
            if validation is not None and epoch in checkpoints:
                records[epoch] = self._evaluate(model, validation).detach().clone()
            if epoch % 4 == 0 or epoch == epochs:
                self._sync()
                if time.perf_counter() >= self.deadline:
                    break
        model.eval()
        model.prepare()
        model.release()
        return model, records, completed

    def _split(self, y, seed):
        rng = np.random.RandomState(seed)
        training = []
        validation = []
        for label in range(7):
            idx = np.flatnonzero(y == label)
            rng.shuffle(idx)
            n = max(1, int(round(len(idx) * 0.17)))
            validation.extend(idx[:n])
            training.extend(idx[n:])
        rng.shuffle(training)
        rng.shuffle(validation)
        return (
            torch.tensor(training, dtype=torch.long, device=self.device),
            torch.tensor(validation, dtype=torch.long, device=self.device),
        )

    @torch.no_grad()
    def _choose_epoch(self, records, targets):
        best = None
        best_loss = float("inf")
        temperatures = torch.linspace(0.65, 1.65, 31, device=self.device)
        for epoch in sorted(records):
            logits = torch.stack(records[epoch]).mean(0)
            z = logits.unsqueeze(0) / temperatures[:, None, None]
            losses = -z.log_softmax(-1).gather(
                2, targets[None, :, None].expand(len(temperatures), -1, -1)
            ).squeeze(-1).mean(1)
            value = float(losses.min())
            if value < best_loss:
                best_loss = value
                best = epoch
        return best

    def _blend(self, predictions, targets):
        z = torch.stack(predictions, 0).detach()
        n = z.shape[0]
        z = z - z.mean(-1, keepdim=True)
        weights = torch.zeros(n, device=self.device, requires_grad=True)
        log_scale = torch.zeros((), device=self.device, requires_grad=True)
        opt = torch.optim.Adam([weights, log_scale], lr=0.045)
        for _ in range(220):
            opt.zero_grad(set_to_none=True)
            w = weights.softmax(0)
            mixed = (z * w[:, None, None]).sum(0) * log_scale.exp()
            loss = F.cross_entropy(mixed, targets)
            loss = loss + 0.012 * (w - 1.0 / n).square().sum()
            loss = loss + 0.002 * log_scale.square()
            loss.backward()
            opt.step()
        return weights.detach().softmax(0).cpu().numpy()

    def fit(self, X_train, y_train, seed):
        start = time.perf_counter()
        self.deadline = start + 4070.0
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(int(seed))
        self.models = []
        x = torch.as_tensor(np.ascontiguousarray(X_train, dtype=np.float32), device=self.device)
        labels = np.asarray(y_train, dtype=np.int64).reshape(-1)
        y = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        configs = self._configs()
        train_idx, val_idx = self._split(labels, int(seed) + 104729)
        tx, ty = x[train_idx], y[train_idx]
        vx, vy = x[val_idx], y[val_idx]
        pilot_records = [{} for _ in configs]
        pilot_cost = [0.0 for _ in configs]
        pilot_counts = [0 for _ in configs]
        fallback = None
        pilot_limit = start + 1350.0
        for repetition in range(3):
            for j, config in enumerate(configs):
                now = time.perf_counter()
                if now >= pilot_limit or now >= self.deadline:
                    break
                if repetition and now + pilot_cost[j] > pilot_limit:
                    continue
                before = time.perf_counter()
                model, records, completed = self._train(
                    tx, ty, config, int(seed) + 1009 * (j + 1) + 7919 * repetition,
                    config["epochs"], vx
                )
                self._sync()
                elapsed = time.perf_counter() - before
                pilot_cost[j] = max(pilot_cost[j], elapsed)
                if records:
                    for epoch, logits in records.items():
                        pilot_records[j].setdefault(epoch, []).append(logits)
                    pilot_counts[j] += 1
                if fallback is None:
                    fallback = model
                else:
                    del model
                if completed != config["epochs"]:
                    break
            if time.perf_counter() >= pilot_limit:
                break

        active = []
        chosen_epochs = {}
        validation_predictions = []
        for j in range(len(configs)):
            if not pilot_records[j]:
                continue
            epoch = self._choose_epoch(pilot_records[j], vy)
            chosen_epochs[j] = epoch
            validation_predictions.append(torch.stack(pilot_records[j][epoch]).mean(0))
            active.append(j)

        if not active:
            if fallback is None:
                fallback, _, _ = self._train(x, y, configs[1], int(seed), 40)
            self.models = [(fallback, 1.0)]
            return self

        weights = self._blend(validation_predictions, vy)
        family_weights = {j: float(w) for j, w in zip(active, weights)}
        del pilot_records, validation_predictions, tx, ty, vx, vy
        trained = {j: [] for j in active}
        estimated = {
            j: max(0.1, pilot_cost[j] * chosen_epochs[j] / configs[j]["epochs"] * 1.35)
            for j in active
        }
        order = sorted(active, key=lambda j: -family_weights[j])
        for repetition in range(7):
            for j in order:
                remaining = self.deadline - time.perf_counter()
                if remaining < estimated[j] + 12.0:
                    continue
                if repetition >= 3 and family_weights[j] < 0.035:
                    continue
                if repetition >= 5 and family_weights[j] < 0.08:
                    continue
                before = time.perf_counter()
                model, _, completed = self._train(
                    x, y, configs[j],
                    int(seed) + 1000003 + 1543 * j + 65537 * repetition,
                    chosen_epochs[j],
                )
                self._sync()
                elapsed = time.perf_counter() - before
                estimated[j] = max(elapsed * 1.15, estimated[j] * 0.8)
                if completed == chosen_epochs[j] or not any(trained.values()):
                    trained[j].append(model)
                    fallback = None
                else:
                    del model
                if time.perf_counter() >= self.deadline:
                    break
            if time.perf_counter() >= self.deadline:
                break
            if all(self.deadline - time.perf_counter() < estimated[j] + 12.0 for j in active):
                break

        total_weight = sum(family_weights[j] for j in active if trained[j])
        if total_weight == 0.0:
            self.models = [(fallback, 1.0)]
        else:
            for j in active:
                if trained[j]:
                    weight = family_weights[j] / (total_weight * len(trained[j]))
                    for model in trained[j]:
                        self.models.append((model, weight))
        self._sync()
        return self

    @torch.inference_mode()
    def predict(self, X):
        a = np.ascontiguousarray(X, dtype=np.float32)
        n = len(a)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        x = torch.as_tensor(a, device=self.device)
        result = []
        b = self.batch_size
        for start in range(0, n, b):
            part = x[start:start + b]
            count = part.shape[0]
            if count < b:
                part = torch.cat((part, part[:1].expand(b - count, -1)), 0)
            logits = torch.zeros((b, 7), dtype=torch.float32, device=self.device)
            for model, weight in self.models:
                logits.add_(model(part), alpha=weight)
            result.append(logits[:count].argmax(1))
        return torch.cat(result).cpu().numpy()
