import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Features:
    def __init__(self, x):
        z = self._continuous(x)
        self.mean = z.mean(0)
        self.std = z.std(0, unbiased=False).clamp_min(1.0e-4)
        self.freq = x[:, 10:].mean(0)
        self.scale = (self.freq * (1.0 - self.freq)).sqrt().clamp_min(0.22)
        self.n_cont = z.shape[1]
        self.n_cat = 44 + 6 + 5

    def _continuous(self, x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.0)
        slope = s * (math.pi / 180.0)
        sa = angle.sin()
        ca = angle.cos()
        ss = slope.sin()
        hydro = torch.sqrt(h.square() + v.square() + 1.0)
        return torch.stack((
            e, s, h, v, r, m, n, p, f,
            sa, ca, sa * ss, ca * ss,
            hydro, e - v,
            torch.log1p(h.clamp_min(0)),
            torch.log1p(r.clamp_min(0)),
            torch.log1p(f.clamp_min(0)),
            v.sign() * torch.log1p(v.abs()),
            r - f, r + f,
            torch.minimum(r, f),
            torch.maximum(r, f),
            r - h, f - h,
            m - p, m + p, m - n, n - p,
            v / hydro,
            torch.atan2(v, h + 1.0),
            torch.log((r + 50.0) / (f + 50.0)),
            torch.sqrt(r.square() + f.square() + 1.0),
        ), dim=1)

    def __call__(self, x):
        z = ((self._continuous(x) - self.mean) / self.std).clamp(-6.0, 6.0)
        raw = x[:, 10:]
        soil = x[:, 14:]
        climate = torch.stack((
            soil[:, :6].sum(1),
            soil[:, 6:8].sum(1),
            soil[:, 8:13].sum(1),
            soil[:, 13:17].sum(1),
            soil[:, 17:34].sum(1),
            soil[:, 34:].sum(1),
        ), dim=1)
        geology = torch.stack((
            soil[:, [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16]].sum(1),
            soil[:, [6, 7]].sum(1),
            soil[:, [17, 18, 19, 20, 21, 22]].sum(1),
            soil[:, [23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33]].sum(1),
            soil[:, 34:].sum(1),
        ), dim=1)
        cat = torch.cat(((raw - self.freq) / self.scale, climate, geology), dim=1)
        return torch.cat((z, cat), dim=1)


class _Periodic(nn.Module):
    def __init__(self, dim, frequencies, sigma):
        super().__init__()
        self.dim = dim
        self.freq = nn.Parameter(torch.randn(dim, frequencies) * sigma)
        self.phase = nn.Parameter(torch.zeros(dim, frequencies))
        self.weight = nn.Parameter(
            torch.randn(dim, frequencies * 2, 4) / math.sqrt(frequencies)
        )
        self.bias = nn.Parameter(torch.zeros(dim, 4))

    def forward(self, x):
        t = x[:, :self.dim, None] * self.freq + self.phase
        t = torch.cat((t.sin(), t.cos()), dim=-1)
        t = torch.einsum("bdf,dfk->bdk", t, self.weight) + self.bias
        return F.silu(t).flatten(1)


class _Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        z = self.fc1(self.norm(x))
        z = self.drop(F.silu(z))
        return x + self.drop(self.fc2(z))


class _MLP(nn.Module):
    def __init__(self, dim, variant):
        super().__init__()
        width = (192, 256, 192)[variant]
        self.periodic = _Periodic(15, 8, (2.5, 6.0, 13.0)[variant])
        self.input = nn.Linear(dim + 60, width)
        self.blocks = nn.Sequential(*[
            _Block(width, (0.16, 0.19, 0.16)[variant])
            for _ in range((3, 3, 4)[variant])
        ])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))

    def forward(self, x):
        z = torch.cat((x, self.periodic(x)), dim=1)
        return self.output(self.blocks(self.input(z)))


class _Retrieval(nn.Module):
    def __init__(self, dim, variant):
        super().__init__()
        width = 160
        self.k = (48, 80, 112)[variant]
        self.periodic = _Periodic(15, 6, (1.5, 3.0, 5.0)[variant])
        self.input = nn.Linear(dim + 60, width)
        self.encoder = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.key = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 64),
        )
        self.delta = nn.Sequential(
            nn.Linear(64, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
        )
        self.mix = nn.Linear(64 + 14, width)
        self.blocks = nn.Sequential(_Block(width, 0.16), _Block(width, 0.13))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))
        self.aux = nn.Linear(width, 7)
        self.log_scale = nn.Parameter(torch.tensor(-1.3))
        self.context_drop = (0.15, 0.23, 0.30)[variant]

    def encode(self, x):
        h = self.input(torch.cat((x, self.periodic(x)), dim=1))
        h = h + self.encoder(h)
        return h, self.key(h)

    def forward(self, x, ref_x, ref_y, exclude=None, ref_key=None):
        if exclude is not None:
            all_h, keys = self.encode(ref_x)
            h, q = all_h[exclude], keys[exclude]
        else:
            h, q = self.encode(x)
            keys = ref_key if ref_key is not None else self.encode(ref_x)[1]

        dist = (
            q.square().sum(1, keepdim=True)
            + keys.square().sum(1).unsqueeze(0)
            - 2.0 * (q @ keys.T)
        ).clamp_min(0.0)
        if exclude is not None:
            dist.scatter_(1, exclude[:, None], float("inf"))
        k = min(self.k, keys.shape[0] - int(exclude is not None))
        d, idx = torch.topk(dist, k, dim=1, largest=False, sorted=False)
        logits = -d * self.log_scale.exp().clamp(0.03, 5.0)
        if self.training:
            mask = torch.rand_like(logits) < self.context_drop
            mask[:, 0] = False
            logits = logits.masked_fill(mask, -1.0e4)
        w = logits.softmax(1)
        dy = ref_y[idx]
        votes = torch.bmm(w[:, None], dy).squeeze(1)
        delta = self.delta(q[:, None] - keys[idx])
        context = torch.bmm(w[:, None], delta).squeeze(1)
        features = torch.cat((context, votes, torch.log(votes + 0.01)), dim=1)
        out = self.head(self.blocks(h + self.mix(features)))
        if self.training:
            return out, self.aux(h)
        return out


class _Geometry:
    def __init__(self, raw):
        self.raw = raw
        self.coordinates = self._coordinates(raw)
        self.soil = raw[:, 14:].argmax(1)
        self.wilderness = raw[:, 10:14].argmax(1)
        self.k = min(128, len(raw) - 1)
        self.pair_dim = 40

    def _coordinates(self, x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        a = a * (math.pi / 180.0)
        return torch.stack((
            e, h, v, r, f, s, m, n, p,
            s * a.sin(), s * a.cos(),
            e - v, r - f, r + f,
        ), dim=1)

    def _make(self, x, exclude):
        q = self._coordinates(x)
        c = self.coordinates
        soil = x[:, 14:].argmax(1)
        wild = x[:, 10:14].argmax(1)
        same_soil = soil[:, None] == self.soil[None, :]
        same_wild = wild[:, None] == self.wilderness[None, :]

        de = (q[:, None, 0] - c[None, :, 0]).abs()
        dh = (q[:, None, 1] - c[None, :, 1]).abs()
        dv = (q[:, None, 2] - c[None, :, 2]).abs()
        dr = (q[:, None, 3] - c[None, :, 3]).abs()
        df = (q[:, None, 4] - c[None, :, 4]).abs()

        geo = (
            (de / 65.0).square()
            + (dr / 210.0).square()
            + (df / 210.0).square()
            + (dh / 155.0).square()
            + (dv / 65.0).square()
        )
        geo = geo + (~same_wild).float() * 20.0
        terrain = (
            (de / 110.0).square()
            + (dh / 230.0).square()
            + (dv / 85.0).square()
            + (dr / 850.0).square()
            + (df / 850.0).square()
            + ((q[:, None, 9] - c[None, :, 9]) / 14.0).square()
            + ((q[:, None, 10] - c[None, :, 10]) / 14.0).square()
            + (~same_soil).float() * 3.5
            + (~same_wild).float() * 8.0
        )
        score = torch.minimum(
            geo + (~same_soil).float() * 1.0,
            terrain * 2.25,
        )
        if exclude is not None:
            score.scatter_(1, exclude[:, None], float("inf"))
        _, idx = score.topk(self.k, dim=1, largest=False, sorted=True)
        delta = q[:, None, :] - c[idx]
        scales = x.new_tensor([
            60.0, 100.0, 40.0, 160.0, 160.0, 10.0, 30.0,
            25.0, 40.0, 12.0, 12.0, 70.0, 200.0, 200.0,
        ])
        normalized = delta / scales
        absolute = normalized.abs()
        signed = normalized.sign() * torch.log1p(absolute)
        absolute = torch.log1p(absolute)
        extras = torch.stack((
            same_soil.gather(1, idx).float(),
            same_wild.gather(1, idx).float(),
            torch.log1p(geo.gather(1, idx)),
            torch.log1p(terrain.gather(1, idx)),
            torch.log1p(score.gather(1, idx)),
            torch.log1p(delta[:, :, 0].abs() / 10.0),
            torch.log1p(delta[:, :, 3].abs() / 30.0),
            torch.log1p(delta[:, :, 4].abs() / 30.0),
            torch.log1p(delta[:, :, 1].abs() / 30.0),
            torch.log1p(torch.maximum(
                delta[:, :, 3].abs(), delta[:, :, 4].abs()
            ) / 50.0),
            (delta[:, :, 0].abs() < 15.0).float(),
            (delta[:, :, 1].abs() < 15.0).float(),
        ), dim=-1)
        pair = torch.cat((signed, absolute, extras), dim=-1)
        return idx, pair

    @torch.no_grad()
    def prepare(self, x, training=False, chunk=192):
        all_idx = []
        all_pair = []
        for i in range(0, len(x), chunk):
            xb = x[i:i + chunk]
            exclude = None
            if training:
                exclude = torch.arange(i, i + len(xb), device=x.device)
            idx, pair = self._make(xb, exclude)
            all_idx.append(idx)
            all_pair.append(pair)
        return torch.cat(all_idx), torch.cat(all_pair)


class _PairNet(nn.Module):
    def __init__(self, dim, pair_dim, variant):
        super().__init__()
        self.k = (80, 128, 112)[variant]
        self.drop_rate = (0.18, 0.28, 0.22)[variant]
        self.periodic = _Periodic(15, 6, (2.0, 4.0, 7.0)[variant])
        self.input = nn.Linear(dim + 60, 160)
        self.query = nn.Sequential(
            nn.LayerNorm(160), nn.Linear(160, 16), nn.SiLU()
        )
        self.pair_input = nn.Linear(pair_dim, 64)
        self.query_input = nn.Linear(16, 64, bias=False)
        self.pair_hidden = nn.Sequential(
            nn.SiLU(), nn.Linear(64, 64), nn.SiLU()
        )
        self.attention = nn.Linear(64, 8)
        self.value = nn.Linear(64, 16)
        self.context = nn.Sequential(
            nn.Linear(8 * 7 * 2 + 8 * 16 + 8, 160),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(160, 160),
        )
        self.blocks = nn.Sequential(_Block(160, 0.15), _Block(160, 0.13))
        self.head = nn.Sequential(nn.LayerNorm(160), nn.Linear(160, 7))
        self.aux = nn.Linear(160, 7)
        self.prior = nn.Parameter(torch.tensor([
            1.4, 0.8, 0.3, 0.0, 1.0, 0.1, 0.5, 0.0
        ]))

    def forward(self, x, idx, pair, labels):
        idx = idx[:, :self.k]
        pair = pair[:, :self.k]
        h = self.input(torch.cat((x, self.periodic(x)), dim=1))
        q = self.query(h)
        z = self.pair_input(pair) + self.query_input(q)[:, None, :]
        z = self.pair_hidden(z)
        score = self.attention(z) - pair[:, :, 32:33] * self.prior
        if self.training:
            mask = torch.rand(
                score.size(0), score.size(1), 1, device=score.device
            ) < self.drop_rate
            mask[:, -1] = False
            score = score.masked_fill(mask, -1.0e4)
        weights = score.transpose(1, 2).softmax(-1)
        votes = torch.bmm(weights, labels[idx])
        summary = torch.bmm(weights, self.value(z))
        strength = weights.square().sum(-1)
        ctx = torch.cat((
            votes.flatten(1),
            torch.log(votes + 0.015).flatten(1),
            summary.flatten(1),
            strength,
        ), dim=1)
        out = self.head(self.blocks(h + self.context(ctx)))
        if self.training:
            return out, self.aux(h)
        return out


class Classifier:
    def __init__(self):
        self.models = []
        self.device = None

    def _seed(self, seed):
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

    def _build(self, family, variant, dim):
        if family == 0:
            model = _MLP(dim, variant)
        elif family == 1:
            model = _Retrieval(dim, variant)
        else:
            model = _PairNet(dim, 40, variant)
        return model.to(self.device)

    @torch.no_grad()
    def _evaluate(self, model, family, x, ref_x, ref_y, pairs):
        model.eval()
        outputs = []
        key = None
        if family == 1:
            key = model.encode(ref_x)[1]
        for i in range(0, len(x), 256):
            xb = x[i:i + 256]
            if family == 0:
                out = model(xb)
            elif family == 1:
                out = model(xb, ref_x, ref_y, ref_key=key)
            else:
                out = model(
                    xb, pairs[0][i:i + 256], pairs[1][i:i + 256], ref_y
                )
            outputs.append(out)
        return torch.cat(outputs)

    def _train(self, family, variant, seed, x, y, onehot, pairs,
               epochs, schedule_epochs, validation=None, checkpoints=()):
        self._seed(seed)
        model = self._build(family, variant, x.shape[1])
        lr = (0.0021, 0.0018, 0.0019)[family]
        batch_size = (256, 256, 256)[family]
        opt = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=0.012,
            fused=self.device.type == "cuda"
        )
        records = []
        n = len(y)
        for epoch in range(1, epochs + 1):
            model.train()
            progress = (epoch - 1) / max(1, schedule_epochs - 1)
            warmup = min(1.0, epoch / 4.0)
            factor = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))
            opt.param_groups[0]["lr"] = lr * warmup * factor
            order = torch.randperm(n, device=self.device)
            for ix in order.split(batch_size):
                opt.zero_grad(set_to_none=True)
                if family == 0:
                    pred = model(x[ix])
                    loss = F.cross_entropy(pred, y[ix], label_smoothing=0.018)
                elif family == 1:
                    pred, aux = model(x[ix], x, onehot, exclude=ix)
                    loss = F.cross_entropy(pred, y[ix], label_smoothing=0.012)
                    loss = loss + 0.15 * F.cross_entropy(aux, y[ix])
                else:
                    pred, aux = model(x[ix], pairs[0][ix], pairs[1][ix], onehot)
                    loss = F.cross_entropy(pred, y[ix], label_smoothing=0.012)
                    loss = loss + 0.18 * F.cross_entropy(aux, y[ix])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            if validation is not None and epoch in checkpoints:
                vx, vpairs = validation
                records.append(self._evaluate(
                    model, family, vx, x, onehot, vpairs
                ).detach())
            if epoch % 4 == 0:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() >= self.deadline:
                    break
        model.eval()
        return model, records, epoch

    def _split(self, y, seed):
        rng = np.random.default_rng(seed + 817)
        train = []
        val = []
        for c in range(7):
            ids = np.flatnonzero(y == c)
            rng.shuffle(ids)
            n = max(1, int(round(len(ids) * 0.16)))
            val.extend(ids[:n])
            train.extend(ids[n:])
        rng.shuffle(train)
        rng.shuffle(val)
        return (
            torch.as_tensor(train, device=self.device, dtype=torch.long),
            torch.as_tensor(val, device=self.device, dtype=torch.long),
        )

    def _calibrate(self, predictions, targets, checkpoints):
        temperatures = (0.70, 0.80, 0.90, 1.0, 1.12, 1.25, 1.40, 1.60)
        best_epochs = []
        best_temps = []
        probs = []
        row = torch.arange(len(targets), device=self.device)
        for family in range(3):
            logs = torch.stack(predictions[family], dim=0)
            best = float("inf")
            best_p = None
            best_epoch = checkpoints[-1]
            best_t = 1.0
            for j, ep in enumerate(checkpoints):
                for temp in temperatures:
                    p = (logs[:, j] / temp).softmax(-1).mean(0)
                    score = -p[row, targets].clamp_min(1.0e-8).log().mean().item()
                    if score < best:
                        best = score
                        best_epoch = ep
                        best_t = temp
                        best_p = p
            best_epochs.append(best_epoch)
            best_temps.append(best_t)
            probs.append(best_p)
        probabilities = torch.stack(probs)
        weights = torch.zeros(3, device=self.device, requires_grad=True)
        optimizer = torch.optim.Adam([weights], lr=0.07)
        for _ in range(120):
            optimizer.zero_grad(set_to_none=True)
            w = weights.softmax(0)
            p = (probabilities * w[:, None, None]).sum(0)
            loss = -p[row, targets].clamp_min(1.0e-8).log().mean()
            loss = loss + 0.012 * (w - 1.0 / 3.0).square().sum()
            loss.backward()
            optimizer.step()
        w = weights.detach().softmax(0)
        w = 0.94 * w + 0.02
        return best_epochs, best_temps, w.cpu().tolist()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.deadline = start + 3990.0
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.89)
            torch.backends.cuda.matmul.allow_tf32 = True
        self._seed(seed)
        self.models = []
        raw = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32), device=self.device
        )
        labels_np = np.asarray(y_train, dtype=np.int64).reshape(-1)
        y = torch.as_tensor(labels_np, dtype=torch.long, device=self.device)
        onehot = F.one_hot(y, 7).float()
        schedule_epochs = 76
        checkpoints = (20, 32, 44, 56, 66, 76)
        best_epochs = [66, 66, 66]
        best_temps = [1.0, 1.0, 1.0]
        weights = [0.24, 0.36, 0.40]

        if self.device.type == "cuda":
            ti, vi = self._split(labels_np, int(seed))
            traw, vraw = raw[ti], raw[vi]
            prep = _Features(traw)
            tx, vx = prep(traw), prep(vraw)
            ty, vy = y[ti], y[vi]
            to = onehot[ti]
            geom = _Geometry(traw)
            tpairs = geom.prepare(traw, training=True)
            vpairs = geom.prepare(vraw)
            predictions = [[], [], []]
            valid = True
            for repeat in range(3):
                for family in (2, 1, 0):
                    if time.monotonic() - start > 1250.0:
                        valid = False
                        break
                    model, rec, completed = self._train(
                        family, repeat, int(seed) + 1031 + 97 * repeat + family,
                        tx, ty, to, tpairs, schedule_epochs, schedule_epochs,
                        validation=(vx, vpairs), checkpoints=checkpoints
                    )
                    if completed != schedule_epochs:
                        valid = False
                        break
                    predictions[family].append(torch.stack(rec))
                    del model, rec
                if not valid:
                    break
            usable = min(len(p) for p in predictions)
            if usable:
                predictions = [p[:usable] for p in predictions]
                best_epochs, best_temps, weights = self._calibrate(
                    predictions, vy, checkpoints
                )
            del predictions, tpairs, vpairs, geom, prep, tx, vx, traw, vraw
            del ty, vy, to, ti, vi
            torch.cuda.empty_cache()

        self.prep = _Features(raw)
        self.ref_x = self.prep(raw)
        self.ref_y = onehot
        self.geometry = _Geometry(raw)
        pairs = self.geometry.prepare(raw, training=True)
        self.temperatures = best_temps
        self.weights = weights
        repeats = 9 if self.device.type == "cuda" else 2
        durations = [0.0, 0.0, 0.0]
        for repeat in range(repeats):
            for family in (2, 1, 0):
                remaining = self.deadline - time.monotonic()
                if self.models and remaining < max(12.0, 1.15 * durations[family]):
                    continue
                t0 = time.monotonic()
                epochs = best_epochs[family]
                variant = repeat % 3
                model, _, completed = self._train(
                    family, variant,
                    int(seed) + 12001 + 193 * repeat + 17 * family,
                    self.ref_x, y, self.ref_y, pairs,
                    epochs, schedule_epochs
                )
                if completed >= min(epochs, 12) or not self.models:
                    key = None
                    if family == 1:
                        with torch.no_grad():
                            key = model.encode(self.ref_x)[1].detach()
                    model.requires_grad_(False)
                    self.models.append((family, model, key))
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                durations[family] = max(
                    durations[family], time.monotonic() - t0
                )
                if time.monotonic() >= self.deadline:
                    break
            if time.monotonic() >= self.deadline:
                break
        del pairs
        counts = [sum(f == i for f, _, _ in self.models) for i in range(3)]
        total = sum(weights[i] for i in range(3) if counts[i])
        self.model_weights = [
            weights[f] / (total * counts[f]) for f, _, _ in self.models
        ]
        self.has_pairs = counts[2] > 0
        self.inference_batch = 32
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            with torch.inference_mode():
                self._predict_block(raw[:1])
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def _predict_block(self, raw):
        n = len(raw)
        if n < self.inference_batch:
            raw = torch.cat((
                raw, raw[:1].expand(self.inference_batch - n, -1)
            ), dim=0)
        x = self.prep(raw)
        if self.has_pairs:
            idx, pair = self.geometry._make(raw, None)
        result = torch.zeros(
            self.inference_batch, 7, device=self.device, dtype=torch.float32
        )
        for (family, model, key), weight in zip(self.models, self.model_weights):
            if family == 0:
                logits = model(x)
            elif family == 1:
                logits = model(x, self.ref_x, self.ref_y, ref_key=key)
            else:
                logits = model(x, idx, pair, self.ref_y)
            result.add_(
                (logits / self.temperatures[family]).softmax(1), alpha=weight
            )
        return result[:n].argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        a = np.asarray(X, dtype=np.float32)
        if a.size == 0:
            return np.empty(0, dtype=np.int64)
        a = np.ascontiguousarray(a.reshape(-1, 54))
        raw = torch.as_tensor(a, device=self.device)
        result = [
            self._predict_block(raw[i:i + self.inference_batch])
            for i in range(0, len(raw), self.inference_batch)
        ]
        return torch.cat(result).cpu().numpy()
