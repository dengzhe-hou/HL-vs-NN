import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Features:
    def __init__(self, x):
        z = self.continuous(x)
        self.mean = z.mean(0)
        self.std = z.std(0, unbiased=False).clamp_min(1.0e-3)
        self.knots = torch.quantile(
            z[:, :12].contiguous(),
            torch.linspace(0.0, 1.0, 17, device=x.device),
            dim=0,
        ).T.contiguous()
        self.width = (self.knots[:, 1:] - self.knots[:, :-1]).clamp_min(
            self.std[:12, None] * 0.008
        )
        self.n_cont = z.shape[1]
        self.n_base = self.n_cont + 44
        self.n_piece = 12 * 16

    @staticmethod
    def continuous(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.0)
        slope = s * (math.pi / 180.0)
        sn = torch.sin(angle)
        cs = torch.cos(angle)
        inc = torch.sin(slope)
        water = torch.sqrt(h.square() + v.square())
        return torch.stack(
            (
                e, a, s, h, v, r, m, n, p, f,
                e - v, water,
                sn, cs, inc * sn, inc * cs,
                torch.log1p(h.clamp_min(0)),
                torch.asinh(v / 20.0),
                torch.log1p(r.clamp_min(0)),
                torch.log1p(f.clamp_min(0)),
                r - f, r + f,
                r - h, f - h,
                torch.minimum(r, f),
                torch.maximum(r, f),
                m - p, m + p, n - (m + p) * 0.5,
                v / (h + 30.0),
                torch.sqrt(r.square() + f.square()),
                torch.log1p(water),
                (r - f) / (r + f + 100.0),
                (h == 0).float(),
                (v < 0).float(),
            ),
            dim=1,
        )

    def transform(self, x):
        z = self.continuous(x)
        base = torch.cat(
            (
                ((z - self.mean) / self.std).clamp(-6.0, 6.0),
                x[:, 10:14] * 2.5,
                x[:, 14:] * 3.5,
            ),
            dim=1,
        )
        piece = (
            (z[:, :12, None] - self.knots[:, :-1]) / self.width
        ).clamp(0.0, 1.0)
        piece = (piece - 0.5).flatten(1)
        return base.contiguous(), piece.contiguous()


class _Residual(nn.Module):
    def __init__(self, width, dropout, expansion=2):
        super().__init__()
        self.norm = nn.BatchNorm1d(width)
        self.fc1 = nn.Linear(width, width * expansion)
        self.fc2 = nn.Linear(width * expansion, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.fc1(self.norm(x))
        h = self.drop(F.silu(h))
        return x + self.fc2(h)


class _Periodic(nn.Module):
    def __init__(self, n_features, n_freq):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(n_features, n_freq) * 1.6)
        with torch.no_grad():
            self.freq[:, :3].mul_(0.25)
            self.freq[0].mul_(1.8)
            self.freq[5].mul_(1.5)
            self.freq[9].mul_(1.5)
        self.n_features = n_features

    def forward(self, x):
        u = x[:, :self.n_features, None] * self.freq
        u = u * (2.0 * math.pi)
        return torch.cat((torch.sin(u), torch.cos(u)), dim=2).flatten(1)


class _DenseNet(nn.Module):
    def __init__(self, features, kind):
        super().__init__()
        self.kind = kind
        width = 224 if kind == 0 else 192
        if kind == 0:
            self.periodic = None
            d = features.n_base + features.n_piece
        else:
            self.periodic = _Periodic(12, 8)
            d = features.n_base + 12 * 16
        self.input = nn.Linear(d, width)
        self.blocks = nn.Sequential(
            _Residual(width, 0.22 if kind == 0 else 0.25),
            _Residual(width, 0.22 if kind == 0 else 0.25),
            _Residual(width, 0.16 if kind == 0 else 0.20),
        )
        self.output = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(width, 7),
        )

    def forward(self, x, piece, edges=None, labels=None):
        if self.kind == 0:
            z = torch.cat((x, piece), dim=1)
        else:
            z = torch.cat((x, self.periodic(x)), dim=1)
        return self.output(self.blocks(self.input(z)))


class _Neighborhood:
    def __init__(self, x, y, k=96):
        self.x = x.contiguous()
        self.y = F.one_hot(y, 7).float().contiguous()
        self.k = min(k, len(x) - 1)
        self.device = x.device
        self.scales = x.new_tensor(
            [35.0, 35.0, 5.0, 65.0, 18.0, 140.0,
             18.0, 14.0, 23.0, 140.0, 38.0, 65.0]
        )
        self.metrics = self._metrics(x)
        self.norms = [t.square().sum(1).unsqueeze(0) for t in self.metrics]
        self.transposes = [t.T.contiguous() for t in self.metrics]
        self.raw = self._raw(x)
        self.soil = x[:, 14:].argmax(1)
        self.area = x[:, 10:14].argmax(1)

    @staticmethod
    def _raw(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        return torch.stack(
            (
                e, a, s, h, v, r, m, n, p, f,
                e - v, torch.sqrt(h.square() + v.square()),
            ),
            dim=1,
        )

    @staticmethod
    def _metrics(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.0)
        sn = torch.sin(angle)
        cs = torch.cos(angle)
        e = e - 2800.0
        r = r - 2000.0
        f = f - 1800.0
        h = h - 200.0
        m = m - 210.0
        n = n - 220.0
        p = p - 140.0
        area = x[:, 10:14]
        soil = x[:, 14:]

        spatial = torch.stack(
            (
                e / 65.0, r / 180.0, f / 180.0,
                h / 150.0, v / 55.0,
                sn * 0.28, cs * 0.28, s / 24.0,
            ),
            dim=1,
        )
        spatial = torch.cat((spatial, area * 5.0, soil * 0.55), dim=1)

        terrain = torch.stack(
            (
                e / 58.0, r / 650.0, f / 650.0,
                h / 130.0, v / 35.0,
                sn * 0.75, cs * 0.75, s / 12.0,
                m / 40.0, n / 32.0, p / 52.0,
            ),
            dim=1,
        )
        terrain = torch.cat((terrain, area * 3.5, soil * 1.35), dim=1)

        location = torch.stack(
            (
                e / 95.0, r / 105.0, f / 105.0,
                h / 240.0, v / 85.0,
            ),
            dim=1,
        )
        location = torch.cat((location, area * 6.0), dim=1)

        ecological = torch.stack(
            (
                e / 45.0, r / 1000.0, f / 1000.0,
                h / 175.0, v / 48.0,
                sn * 0.45, cs * 0.45, s / 18.0,
            ),
            dim=1,
        )
        ecological = torch.cat(
            (ecological, area * 3.0, soil * 2.2), dim=1
        )
        return spatial, terrain, location, ecological

    def _indices(self, x, offset=None):
        qmetrics = self._metrics(x)
        best = None
        weights = (1.0, 0.68, 1.4, 1.12)
        for j, q in enumerate(qmetrics):
            d = torch.addmm(
                self.norms[j], q, self.transposes[j],
                beta=1.0, alpha=-2.0,
            )
            d.add_(q.square().sum(1, keepdim=True))
            d.clamp_min_(0.0)
            d.mul_(weights[j])
            if best is None:
                best = d
            else:
                best = torch.minimum(best, d)
        if offset is not None:
            ii = torch.arange(len(x), device=x.device)
            best[ii, ii + offset] = float("inf")
        return torch.topk(
            best, self.k, dim=1, largest=False, sorted=True
        ).indices

    def _edges(self, x, idx):
        q = self._raw(x)
        neighbor = self.raw[idx]
        diff = neighbor - q[:, None, :]
        aspect = torch.remainder(diff[:, :, 1] + 180.0, 360.0) - 180.0
        diff[:, :, 1] = aspect
        delta = diff / self.scales
        ad = delta.abs()
        abslog = torch.log1p(ad)
        signed = delta / (1.0 + ad)

        area = x[:, 10:14].argmax(1)
        soil = x[:, 14:].argmax(1)
        same_area = (self.area[idx] == area[:, None]).float()
        same_soil = (self.soil[idx] == soil[:, None]).float()

        de = diff[:, :, 0]
        dh = diff[:, :, 3]
        dv = diff[:, :, 4]
        dr = diff[:, :, 5]
        df = diff[:, :, 9]
        loc = torch.sqrt(dr.square() + df.square())
        hydro = torch.sqrt(dh.square() + dv.square())
        close = torch.maximum(dr.abs(), df.abs())
        joint = torch.sqrt(
            (de / 45.0).square()
            + (dr / 150.0).square()
            + (df / 150.0).square()
            + (dh / 100.0).square()
        )
        slope = q[:, None, 2]
        nslope = neighbor[:, :, 2]
        a = q[:, None, 1] * (math.pi / 180.0)
        na = neighbor[:, :, 1] * (math.pi / 180.0)
        dx = torch.sin(a) * slope - torch.sin(na) * nslope
        dy = torch.cos(a) * slope - torch.cos(na) * nslope
        orient = torch.sqrt(dx.square() + dy.square())
        extra = torch.stack(
            (
                same_area,
                same_soil,
                torch.log1p(loc / 75.0),
                torch.log1p(hydro / 45.0),
                torch.log1p(close / 90.0),
                torch.log1p(joint),
                torch.log1p(orient / 7.0),
                torch.log1p((dr - df).abs() / 100.0),
                torch.log1p((dr + df).abs() / 100.0),
                torch.log1p((de - dv).abs() / 25.0),
                torch.exp(-loc / 120.0),
                torch.exp(-de.abs() / 30.0),
                torch.exp(-dh.abs() / 60.0),
                torch.exp(-joint),
                (dh == 0).float(),
                (dv == 0).float(),
                (dr == 0).float(),
                (df == 0).float(),
                (de == 0).float(),
                (q[:, None, 3] == 0).float().expand_as(de),
                (neighbor[:, :, 3] == 0).float(),
                (de.abs() / (loc + 30.0)).clamp_max(3.0),
            ),
            dim=2,
        )
        return torch.cat((abslog, signed, extra), dim=2).contiguous()

    def prepare(self, x, training=False, chunk=512):
        all_edges = []
        all_labels = []
        for start in range(0, len(x), chunk):
            q = x[start:start + chunk]
            idx = self._indices(q, start if training else None)
            all_edges.append(self._edges(q, idx))
            all_labels.append(self.y[idx])
        return torch.cat(all_edges, 0), torch.cat(all_labels, 0)


class _RetrievalNet(nn.Module):
    def __init__(self, features, edge_dim, kind):
        super().__init__()
        self.kind = kind
        self.heads = 12
        self.value_dim = 8
        self.edge_width = 64
        self.contextual = kind == 2
        width = 192
        if self.contextual:
            self.periodic = None
            dim = features.n_base + features.n_piece
        else:
            self.periodic = _Periodic(12, 6)
            dim = features.n_base + 144
        self.query = nn.Sequential(
            nn.Linear(dim, width),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(width, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
        )
        self.edge_input = nn.Linear(edge_dim, self.edge_width)
        if self.contextual:
            self.context = nn.Linear(128, self.edge_width, bias=False)
        self.edge_hidden = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.edge_width, self.edge_width),
            nn.SiLU(),
            nn.Linear(self.edge_width, self.heads + self.value_dim),
        )
        self.sharpness = nn.Parameter(
            torch.linspace(-0.8, 0.8, self.heads)
        )
        self.vote_strength = nn.Parameter(torch.tensor(2.0))
        self.merge = nn.Linear(
            128 + self.heads * (7 + self.value_dim + 2), width
        )
        self.blocks = nn.Sequential(
            _Residual(width, 0.22),
            _Residual(width, 0.18),
        )
        self.out = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(width, 7),
        )
        self.neighbor_dropout = 0.16 if self.contextual else 0.27

    def forward(self, x, piece, edges, labels):
        if self.contextual:
            q = torch.cat((x, piece), dim=1)
        else:
            q = torch.cat((x, self.periodic(x)), dim=1)
        q = self.query(q)
        z = self.edge_input(edges)
        if self.contextual:
            z = z + 0.4 * self.context(q).unsqueeze(1)
        z = self.edge_hidden(z)
        scores = z[:, :, :self.heads]
        values = z[:, :, self.heads:]
        scores = scores - edges[:, :, 29:30] * (
            0.5 + F.softplus(self.sharpness)
        )
        if self.training:
            keep = torch.rand(
                scores.shape[0], scores.shape[1], 1,
                device=scores.device,
            ) >= self.neighbor_dropout
            scores = scores.masked_fill(~keep, -1.0e4)
        attn = torch.softmax(scores.transpose(1, 2), dim=2)
        votes = torch.bmm(attn, labels)
        summary = torch.bmm(attn, values)
        concentration = attn.square().sum(2, keepdim=True)
        peak = attn.amax(2, keepdim=True)
        pooled = torch.cat(
            (
                torch.sqrt(votes + 0.002) * 2.0,
                summary,
                concentration,
                peak,
            ),
            dim=2,
        ).flatten(1)
        h = self.merge(torch.cat((q, pooled), dim=1))
        logits = self.out(self.blocks(h))
        return logits + self.vote_strength * votes.mean(1)


class Classifier:
    def __init__(self):
        self.models = []
        self.batch_size = 128

    @staticmethod
    def _split(y, seed):
        rng = np.random.default_rng(seed)
        train = []
        valid = []
        for c in range(7):
            ix = np.flatnonzero(y == c)
            rng.shuffle(ix)
            n = max(1, int(round(len(ix) * 0.16)))
            valid.extend(ix[:n])
            train.extend(ix[n:])
        train = np.asarray(train, dtype=np.int64)
        valid = np.asarray(valid, dtype=np.int64)
        rng.shuffle(train)
        rng.shuffle(valid)
        return train, valid

    @staticmethod
    def _build(features, kind, edge_dim):
        if kind < 2:
            return _DenseNet(features, kind)
        return _RetrievalNet(features, edge_dim, kind)

    @staticmethod
    def _schedule(step, total, warm):
        if step < warm:
            return 0.15 + 0.85 * (step + 1) / warm
        progress = (step - warm) / max(1, total - warm)
        return 0.055 + 0.945 * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    @staticmethod
    def _validation_logits(model, data):
        x, p, e, l = data
        model.eval()
        result = []
        with torch.no_grad():
            for start in range(0, len(x), 256):
                stop = start + 256
                result.append(
                    model(
                        x[start:stop],
                        p[start:stop],
                        None if e is None else e[start:stop],
                        None if l is None else l[start:stop],
                    )
                )
        return torch.cat(result, dim=0)

    def _train(
        self, features, kind, data, y, seed,
        epochs, schedule_epochs, validation=None, checkpoints=(),
    ):
        torch.manual_seed(int(seed))
        x, piece, edges, labels = data
        edge_dim = 0 if edges is None else edges.shape[2]
        model = self._build(features, kind, edge_dim).to(self.device)
        lr = (0.0024, 0.0019, 0.0020, 0.0018)[kind]
        decay = (0.015, 0.018, 0.018, 0.022)[kind]
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=decay,
            fused=self.device.type == "cuda",
        )
        batch = 256
        steps = (len(y) + batch - 1) // batch
        total = schedule_epochs * steps
        warm = min(3 * steps, max(1, total // 10))
        observations = []
        step = 0
        for epoch in range(1, epochs + 1):
            model.train()
            order = torch.randperm(len(y), device=self.device)
            if len(order) % batch == 1:
                order = torch.cat((order, order[:1]))
            for idx in order.split(batch):
                optimizer.param_groups[0]["lr"] = (
                    lr * self._schedule(step, total, warm)
                )
                optimizer.zero_grad(set_to_none=True)
                logits = model(
                    x[idx],
                    piece[idx],
                    None if kind < 2 else edges[idx],
                    None if kind < 2 else labels[idx],
                )
                loss = F.cross_entropy(
                    logits, y[idx],
                    label_smoothing=0.012 if kind < 2 else 0.008,
                )
                loss.backward()
                optimizer.step()
                step += 1

            if validation is not None and epoch in checkpoints:
                observations.append(
                    self._validation_logits(model, validation)
                )
            if epoch % 5 == 0:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() >= self._deadline:
                    break

        model.eval()
        return model, observations

    def _select(self, predictions, targets, checkpoints):
        temperatures = torch.tensor(
            [0.72, 0.82, 0.92, 1.0, 1.10, 1.22, 1.36, 1.52, 1.72],
            device=self.device,
        )
        selected_epochs = []
        selected_temps = []
        chosen_probs = []
        rows = torch.arange(len(targets), device=self.device)
        for kind in range(4):
            logits = torch.cat(predictions[kind], dim=1)
            scaled = (
                logits[:, None, :, :]
                / temperatures[None, :, None, None]
            )
            log_probs = scaled.log_softmax(-1)
            losses = -log_probs[:, :, rows, targets].mean(-1)
            smooth = losses.clone()
            if len(losses) > 2:
                smooth[1:-1] = (
                    losses[:-2] * 0.15
                    + losses[1:-1] * 0.70
                    + losses[2:] * 0.15
                )
            best = int(smooth.argmin().item())
            ei, ti = divmod(best, len(temperatures))
            selected_epochs.append(checkpoints[kind][ei])
            selected_temps.append(float(temperatures[ti].item()))
            chosen_probs.append(log_probs[ei, ti].exp())

        probs = torch.stack(chosen_probs, dim=0)
        correct = probs[:, rows, targets].clamp_min(1.0e-8)
        weights = torch.full(
            (4,), 0.25, device=self.device, dtype=torch.float32
        )
        for _ in range(100):
            mixture = (weights[:, None] * correct).sum(0)
            responsibilities = (
                weights[:, None] * correct / mixture[None, :]
            )
            weights = 0.96 * responsibilities.mean(1) + 0.01
            weights = weights / weights.sum()
        weights = 0.88 * weights + 0.03
        return selected_epochs, selected_temps, weights.cpu().tolist()

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        self._deadline = started + 4050.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")

        x_np = np.ascontiguousarray(X_train, dtype=np.float32)
        y_np = np.ascontiguousarray(y_train, dtype=np.int64).reshape(-1)
        raw = torch.as_tensor(x_np, device=self.device)
        y = torch.as_tensor(y_np, device=self.device)
        self.models = []

        checkpoints = (
            (18, 30, 44, 60, 78, 96),
            (16, 28, 40, 54, 70, 86),
            (12, 20, 30, 42, 56, 70),
            (12, 20, 30, 42, 56, 70),
        )
        max_epochs = [c[-1] for c in checkpoints]
        chosen_epochs = [60, 54, 42, 42]
        temperatures = [1.0, 1.0, 1.0, 1.0]
        weights = [0.20, 0.18, 0.34, 0.28]
        predictions = [[] for _ in range(4)]
        validation_targets = []
        fold_times = []

        n_folds = 3 if self.device.type == "cuda" else 1
        for fold in range(n_folds):
            fold_start = time.monotonic()
            if fold_times and (
                fold_start + 1.2 * max(fold_times)
                > started + 1600.0
            ):
                break
            tr_np, va_np = self._split(
                y_np, int(seed) + 137 + 1877 * fold
            )
            tr = torch.as_tensor(tr_np, device=self.device)
            va = torch.as_tensor(va_np, device=self.device)
            xt, yt = raw[tr], y[tr]
            xv, yv = raw[va], y[va]
            features = _Features(xt)
            bt, pt = features.transform(xt)
            bv, pv = features.transform(xv)
            bank = _Neighborhood(xt, yt)
            et, lt = bank.prepare(xt, training=True)
            ev, lv = bank.prepare(xv)
            train_data = (bt, pt, et, lt)
            valid_data = (bv, pv, ev, lv)
            fold_predictions = []
            complete = True

            for kind in range(4):
                if time.monotonic() > started + 1750.0:
                    complete = False
                    break
                model, obs = self._train(
                    features, kind, train_data, yt,
                    int(seed) + 10007 * (fold + 1) + 131 * kind,
                    max_epochs[kind], max_epochs[kind],
                    validation=valid_data,
                    checkpoints=checkpoints[kind],
                )
                del model
                if len(obs) != len(checkpoints[kind]):
                    complete = False
                    break
                fold_predictions.append(torch.stack(obs, dim=0))

            if complete:
                for kind in range(4):
                    predictions[kind].append(fold_predictions[kind])
                validation_targets.append(yv)
                fold_times.append(time.monotonic() - fold_start)

            del bank, et, lt, ev, lv, train_data, valid_data
            del bt, pt, bv, pv, xt, yt, xv, features
            if not complete:
                break

        if validation_targets:
            chosen_epochs, temperatures, weights = self._select(
                predictions,
                torch.cat(validation_targets),
                checkpoints,
            )
        del predictions, validation_targets

        self.features = _Features(raw)
        self.bank = _Neighborhood(raw, y)
        base, piece = self.features.transform(raw)
        edges, labels = self.bank.prepare(raw, training=True)
        full_data = (base, piece, edges, labels)
        counts = [0, 0, 0, 0]
        durations = [[] for _ in range(4)]
        order = sorted(range(4), key=lambda k: -weights[k])
        repetitions = 12 if self.device.type == "cuda" else 3

        for rep in range(repetitions):
            for kind in order:
                now = time.monotonic()
                if durations[kind]:
                    estimate = max(durations[kind]) * 1.22
                elif fold_times:
                    estimate = max(fold_times) * 0.4
                else:
                    estimate = 30.0
                if self.models and now + estimate >= self._deadline:
                    continue
                if now >= self._deadline and self.models:
                    break
                run_seed = (
                    int(seed) + 1000003 + rep * 4099 + kind * 313
                )
                model, _ = self._train(
                    self.features,
                    kind,
                    full_data,
                    y,
                    run_seed,
                    chosen_epochs[kind],
                    max_epochs[kind],
                )
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                durations[kind].append(time.monotonic() - now)
                model.requires_grad_(False)
                self.models.append((kind, model))
                counts[kind] += 1
            if time.monotonic() >= self._deadline:
                break

        del full_data, edges, labels, base, piece
        self.temperatures = temperatures
        total_weight = sum(
            weights[k] for k in range(4) if counts[k] > 0
        )
        self.model_weights = [
            weights[k] / (counts[k] * total_weight)
            if counts[k] else 0.0
            for k in range(4)
        ]
        self.has_retrieval = counts[2] + counts[3] > 0
        return self

    @torch.inference_mode()
    def predict(self, X):
        array = np.ascontiguousarray(X, dtype=np.float32)
        if len(array) == 0:
            return np.empty(0, dtype=np.int64)
        raw = torch.as_tensor(array, device=self.device)
        outputs = []
        batch = self.batch_size
        for start in range(0, len(raw), batch):
            q = raw[start:start + batch]
            n = len(q)
            if n != batch:
                q = torch.cat(
                    (q, q[-1:].expand(batch - n, -1)), dim=0
                )
            q = q.contiguous()
            base, piece = self.features.transform(q)
            if self.has_retrieval:
                idx = self.bank._indices(q)
                edges = self.bank._edges(q, idx)
                labels = self.bank.y[idx]
            else:
                edges = None
                labels = None
            probs = torch.zeros(
                (batch, 7), dtype=torch.float32, device=self.device
            )
            for kind, model in self.models:
                logits = model(base, piece, edges, labels)
                p = torch.softmax(
                    logits / self.temperatures[kind], dim=1
                )
                probs.add_(p, alpha=self.model_weights[kind])
            outputs.append(probs[:n].argmax(1))
        return torch.cat(outputs, dim=0).cpu().numpy()
