import math
import numpy as np
import torch


def _unit(x):
    return x / x.square().sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()


def _power(x):
    return x.sign() * x.abs().sqrt()


def _dct(n, k, device):
    i = torch.arange(n, device=device, dtype=torch.float32)
    j = torch.arange(k, device=device, dtype=torch.float32)
    a = torch.cos((math.pi / n) * j[:, None] * (i[None, :] + 0.5))
    a *= math.sqrt(2.0 / n)
    a[0] *= math.sqrt(0.5)
    return a


def _patch_matrix(n, centers, width, count, device):
    offsets = torch.arange(width, device=device)
    indices = centers[:, None] + offsets[None, :] - width // 2
    indices = indices.clamp(0, n - 1)
    basis = _dct(width, count, device)
    a = torch.zeros(len(centers), count, n, device=device)
    a.scatter_add_(
        2,
        indices[:, None, :].expand(-1, count, -1),
        basis[None, :, :].expand(len(centers), -1, -1),
    )
    return a.flatten(0, 1)


class Classifier:
    def _setup(self, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu = self.device.type == "cuda"
        self.storage = torch.float16 if self.gpu else torch.float32
        self.rng = np.random.default_rng(seed)
        self.batch = 16
        d = self.device

        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(
                math.log1p(35.0 / 700.0),
                math.log1p(7950.0 / 700.0),
                66,
                device=d,
            ).exp() - 1.0
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        mel = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0.0)
        self.mel = mel / mel.sum(1, keepdim=True).clamp_min(1e-6).sqrt()

        self.variants = 5
        warp = torch.tensor([0.0, -0.055, 0.055, -0.105, 0.105], device=d)
        f = torch.arange(64, device=d, dtype=torch.float32)
        shift = 25.0 * (1.0 - torch.exp(-(f + 1.5) / 25.0))
        source = (f[None, :] + warp[:, None] * shift[None, :]).clamp(0, 63)
        lo = source.floor().long()
        hi = (lo + 1).clamp_max(63)
        frac = source - lo
        self.warp = torch.zeros(self.variants, 64, 64, device=d)
        self.warp.scatter_add_(2, lo[:, :, None], (1.0 - frac)[:, :, None])
        self.warp.scatter_add_(2, hi[:, :, None], frac[:, :, None])

        self.time = torch.arange(100, device=d, dtype=torch.float32)
        self.tmix = torch.tensor(
            [0.52, 0.35, 0.69, 0.58, 0.44], device=d
        )[None, :, None]
        self.tempo = torch.tensor(
            [1.0, 0.94, 1.06, 1.075, 0.925], device=d
        )[None, :, None]
        self.noise_scale = torch.tensor(
            [0.7, 0.38, 1.15, 0.85, 0.5], device=d
        )[None, :, None, None]

        t = self.time
        sm = torch.exp(-0.5 * ((t[:, None] - t[None, :]) / 3.0).square())
        self.smooth_time = sm / sm.sum(1, keepdim=True)

        self.raw_freq = _dct(64, 48, d)
        self.raw_freq[0] *= 0.35
        self.raw_centers = torch.linspace(-0.075, 1.075, 40, device=d)

        self.specs = [
            dict(kind="local", fw=17, fk=7, tw=15, tk=6,
                 rank=36, clusters=768, weight=0.205),
            dict(kind="local", fw=29, fk=8, tw=31, tk=7,
                 rank=44, clusters=768, weight=0.205),
            dict(kind="temporal", fk=25, tw=13, tk=4,
                 rank=48, clusters=64, words=2048, weight=0.245),
            dict(kind="temporal", fk=21, tw=33, tk=7,
                 rank=48, clusters=64, words=2048, weight=0.245),
        ]
        self.raw_weight = 0.10

        for s in self.specs:
            local = s["kind"] == "local"
            centers = torch.arange(0, 100, 3 if local else 2, device=d)
            s["indices"] = centers
            s["nt"] = len(centers)
            widths = [
                s["tw"],
                max(s["tk"] + 1, int(round(s["tw"] * 1.10))),
                max(s["tk"] + 1, int(round(s["tw"] * 0.90))),
                max(s["tk"] + 1, int(round(s["tw"] * 0.94))),
                max(s["tk"] + 1, int(round(s["tw"] * 1.06))),
            ]
            s["time_matrix"] = torch.stack([
                _patch_matrix(100, centers, w, s["tk"], d).T.contiguous()
                * math.sqrt(s["tw"] / w)
                for w in widths
            ])
            if local:
                fc = torch.arange(2, 64, 4, device=d)
                s["nf"] = len(fc)
                s["freq_matrix"] = _patch_matrix(
                    64, fc, s["fw"], s["fk"], d
                )
                fp = torch.linspace(2.0, 61.0, 6, device=d)
                fw = torch.exp(-0.5 * (
                    (fp[:, None] - fc.float()[None, :]) / 7.6
                ).square())
                s["freq_pool"] = (
                    fw / fw.sum(1, keepdim=True)
                ).to(self.storage)
            else:
                s["freq_matrix"] = _dct(64, s["fk"], d)
                s["freq_matrix"][0] *= 0.40
                s["freq_matrix"][1] *= 0.85

            s["pool8"] = torch.linspace(-0.025, 1.025, 8, device=d)
            s["pool6"] = torch.linspace(0.0, 1.0, 6, device=d)

        self.models = []
        self.banks = []
        self.means = []
        self.coef = None

    def _tensor(self, x):
        if isinstance(x, torch.Tensor):
            return x.to(device=self.device, dtype=torch.float32)
        return torch.as_tensor(
            np.ascontiguousarray(x), device=self.device, dtype=torch.float32
        )

    def _frontend(self, x):
        x = self._tensor(x) * (1.0 / 32768.0)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), dim=1)
        spectrum = torch.stft(
            x, 512, 160, 400, self.window,
            center=True, pad_mode="constant", return_complex=True
        )
        p = self.mel @ spectrum[:, :, :100].abs().square()
        floor = p.kthvalue(12, dim=2, keepdim=True).values
        clean = (p - 0.8 * floor).clamp_min(0.0)
        strength = clean.sqrt().mean(dim=1)
        strength = strength @ self.smooth_time
        peak = strength.amax(dim=1, keepdim=True).clamp_min(1e-7)
        level = strength / peak
        background = level.kthvalue(12, dim=1, keepdim=True).values
        threshold = (background * 1.45 + 0.038).clamp(0.045, 0.30)
        activity = level.square() / (level.square() + threshold.square())
        activity = activity @ self.smooth_time
        mass = activity + 0.012
        total = mass.sum(dim=1, keepdim=True)
        center = (mass * self.time).sum(dim=1, keepdim=True) / total
        variance = (
            mass * (self.time[None, :] - center).square()
        ).sum(dim=1, keepdim=True) / total
        width = (3.65 * variance.sqrt() + 5.0).clamp(24.0, 105.0)
        linear = 0.5 + (self.time[None, :] - center) / width
        cumulative = (mass.cumsum(dim=1) - 0.5 * mass) / total
        pos = (
            self.tmix * cumulative[:, None, :]
            + (1.0 - self.tmix) * linear[:, None, :]
        )
        pos = (pos - 0.5) * self.tempo + 0.5

        scale = clean.mean(dim=1).amax(dim=1).clamp_min(1e-8)
        p = p / scale[:, None, None]
        floor = floor / scale[:, None, None]
        p = self.warp[None, :, :, :] @ p[:, None, :, :]
        floor = self.warp[None, :, :, :] @ floor[:, None, :, :]

        base = 0.00012 + self.noise_scale * floor
        logmel = torch.log1p(p / base)
        w = (0.15 + activity)[:, None, None, :]
        mean = (logmel * w).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)
        centered = logmel - 0.76 * mean
        energy = (
            centered.square().mean(dim=(-2, -1), keepdim=True) + 0.20
        ).sqrt()
        centered = centered / energy

        smooth = logmel @ self.smooth_time
        contrast = logmel - 0.46 * smooth - 0.45 * mean
        contrast = contrast / (
            contrast.square().mean(dim=(-2, -1), keepdim=True) + 0.12
        ).sqrt()

        return centered, contrast, pos, activity

    def _pool_weights(self, pos, activity, indices, targets, sigma):
        p = pos.index_select(2, indices)
        a = activity.index_select(1, indices)
        w = torch.exp(
            -0.5 * ((p[:, :, None, :] - targets[None, None, :, None])
                    / sigma).square()
        )
        w = w * (0.20 + 0.80 * a[:, None, None, :])
        return w / w.sum(-1, keepdim=True).clamp_min(1e-8)

    def _descriptors(self, front, s):
        centered, contrast, pos, activity = front
        local = s["kind"] == "local"
        if local:
            x = 0.58 * centered + 0.42 * contrast
        elif s["tw"] < 20:
            x = 0.72 * centered + 0.28 * contrast
        else:
            x = 0.85 * centered + 0.15 * contrast

        b, v = x.shape[:2]
        x = x @ s["time_matrix"]
        x = s["freq_matrix"] @ x
        if local:
            x = x.reshape(b, v, s["nf"], s["fk"], s["nt"], s["tk"])
            x = x.permute(0, 1, 2, 4, 3, 5).contiguous()
            x = x.flatten(-2)
            x[..., 0] *= 0.20
            x = x / (
                x.square().mean(-1, keepdim=True) + 0.12
            ).sqrt()
        else:
            x = x.reshape(b, v, s["fk"], s["nt"], s["tk"])
            x = x.permute(0, 1, 3, 2, 4).contiguous().flatten(-2)
            x = x / (
                x.square().mean(-1, keepdim=True) + 0.45
            ).sqrt()
        return x

    def _project(self, x, model):
        z = (x - model["mean"]) @ model["proj"]
        return z / (
            0.78 * z.square().mean(dim=-1, keepdim=True) + 0.22
        ).sqrt()

    def _kmeans(self, z, count, iterations):
        n = len(z)
        count = min(count, n)
        ids = torch.as_tensor(
            self.rng.choice(n, count, replace=False),
            device=self.device, dtype=torch.long
        )
        centers = z.index_select(0, ids).clone()
        for iteration in range(iterations):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(count, device=self.device)
            bias = -0.5 * centers.square().sum(1)
            for start in range(0, n, 8192):
                q = z[start:start + 8192]
                labels = (q @ centers.T + bias).argmax(dim=1)
                sums.index_add_(0, labels, q)
                counts.index_add_(
                    0, labels, torch.ones_like(labels, dtype=torch.float32)
                )
            centers = torch.where(
                counts[:, None] > 0,
                sums / counts[:, None].clamp_min(1.0),
                centers,
            )
        return centers

    def _dictionary(self, z, count, iterations, temperature):
        centers = self._kmeans(z, count, iterations)
        centers2 = centers.square().sum(dim=1)
        residual = z.new_zeros(())
        for start in range(0, len(z), 8192):
            q = z[start:start + 8192]
            score = (q @ centers.T - 0.5 * centers2).amax(dim=1)
            residual += (q.square().sum(1) - 2.0 * score).sum()
        variance = (residual / (len(z) * z.size(1))).clamp(0.18, 1.5)
        inverse = 1.0 / (variance * temperature)
        return {
            "centers": centers,
            "matrix": (centers.T * inverse).contiguous().to(self.storage),
            "bias": (-0.5 * centers2 * inverse).to(self.storage),
        }

    def _assign(self, z, dictionary):
        logits = z.to(self.storage) @ dictionary["matrix"]
        logits.add_(dictionary["bias"])
        return logits.softmax(dim=-1)

    def _learn(self, X, s, indices):
        local = s["kind"] == "local"
        samples = []
        per_clip = 48 if local else 36
        for start in range(0, len(indices), 64):
            ids = indices[start:start + 64]
            front = self._frontend(X[ids])
            x = self._descriptors(front, s)
            x = x.reshape(len(ids), -1, x.size(-1))
            choice = torch.as_tensor(
                self.rng.integers(0, x.size(1), size=(len(ids), per_clip)),
                device=self.device, dtype=torch.long
            )
            q = x.gather(1, choice[:, :, None].expand(-1, -1, x.size(-1)))
            samples.append(q.flatten(0, 1))
        x = torch.cat(samples, dim=0)
        del samples

        mean = x.mean(dim=0)
        x = x - mean
        cov = (x.T @ x) / max(1, len(x) - 1)
        values, vectors = torch.linalg.eigh(cov.double())
        rank = min(s["rank"], x.size(1))
        values = values[-rank:].flip(0).float().clamp_min(1e-5)
        vectors = vectors[:, -rank:].flip(1).float()
        exponent = 0.33 if local else 0.39
        proj = vectors / (
            values + 0.015 * values.mean()
        ).pow(exponent)[None, :]
        norm = (values * proj.square().sum(dim=0)).mean().sqrt()
        proj = proj / norm.clamp_min(1e-5)
        model = {"mean": mean, "proj": proj}
        z = self._project(x + mean, model).contiguous()
        del x

        if local:
            model["dict"] = self._dictionary(z, s["clusters"], 17, 1.10)
        else:
            model["dict"] = self._dictionary(z, s["clusters"], 22, 1.16)
            model["words"] = self._dictionary(z, s["words"], 16, 1.05)
            dictionary = model["dict"]
            k = dictionary["centers"].size(0)
            n = z.new_zeros(k)
            first = z.new_zeros(k, z.size(1))
            second = torch.zeros_like(first)
            for start in range(0, len(z), 8192):
                q = z[start:start + 8192]
                a = self._assign(q, dictionary).float()
                n += a.sum(0)
                first.addmm_(a.T, q)
                second.addmm_(a.T, q.square())
            mu = first / n[:, None].clamp_min(1e-5)
            var = (
                second / n[:, None].clamp_min(1e-5) - mu.square()
            ).clamp_min(0.075)
            model["mu"] = mu
            model["invstd"] = var.rsqrt()
            model["prior"] = (n / n.sum()).clamp_min(1e-5)
        return model

    def _local_feature(self, front, s, model):
        x = self._descriptors(front, s)
        b, v, nf, nt = x.shape[:4]
        z = self._project(x, model)
        a = self._assign(z.flatten(0, -2), model["dict"])
        k = a.size(-1)
        a = a.reshape(b * v * nf, nt, k)
        w = self._pool_weights(
            front[2], front[3], s["indices"], s["pool8"], 0.112
        )
        w = w[:, :, None, :, :].expand(-1, -1, nf, -1, -1)
        w = w.reshape(b * v * nf, 8, nt).to(self.storage)
        pooled = torch.bmm(w, a).reshape(b * v, nf, 8 * k)
        pooled = s["freq_pool"] @ pooled
        pooled = pooled.reshape(b, v, 6, 8, k).float()
        pooled = pooled.mean(dim=1)
        pooled = (pooled + 1e-9).sqrt()
        pooled = _unit(pooled)
        return _unit(pooled.flatten(1))

    def _temporal_feature(self, front, s, model):
        x = self._descriptors(front, s)
        b, v, nt = x.shape[:3]
        z = self._project(x, model).reshape(b * v, nt, -1)
        a = self._assign(z, model["dict"]).float()
        k = a.size(-1)
        d = z.size(-1)
        w = self._pool_weights(
            front[2], front[3], s["indices"], s["pool6"], 0.154
        )
        activity = front[3].index_select(1, s["indices"])
        global_w = 0.15 + activity
        global_w = global_w / global_w.sum(1, keepdim=True)
        global_w = global_w[:, None, None, :].expand(-1, v, -1, -1)
        w = torch.cat((global_w, w), dim=2).reshape(b * v, 7, nt)

        weighted = w[:, :, :, None] * a[:, None, :, :]
        weighted = weighted.transpose(2, 3).contiguous().reshape(b * v, 7 * k, nt)
        counts = weighted.sum(-1).reshape(b * v, 7, k, 1)
        moments = torch.bmm(
            weighted, torch.cat((z, z[:, :, :15].square()), dim=-1)
        ).reshape(b * v, 7, k, d + 15)
        first = moments[..., :d]
        second = moments[..., d:]
        mu = model["mu"]
        invstd = model["invstd"]
        prior = model["prior"]
        residual = (first - counts * mu) * invstd
        residual2 = (
            second - 2.0 * first[..., :15] * mu[:, :15]
            + counts * mu[:, :15].square()
        ) * invstd[:, :15].square() - counts
        occupancy = counts - prior[None, None, :, None]
        values = torch.cat(
            (residual, 0.48 * residual2, 1.8 * occupancy), dim=-1
        )
        values = values / prior[None, None, :, None].pow(0.30)
        values = values.reshape(b, v, 7, -1).mean(dim=1)
        values = _unit(_power(values))
        values[:, 0] *= 1.28
        fisher = _unit(values.flatten(1))

        words = self._assign(z, model["words"])
        w8 = self._pool_weights(
            front[2], front[3], s["indices"], s["pool8"], 0.125
        ).reshape(b * v, 8, nt).to(self.storage)
        hist = torch.bmm(w8, words).float().reshape(b, v, 8, -1)
        hist = hist.mean(dim=1)
        hist = _unit((hist + 1e-10).sqrt())
        hist = _unit(hist.flatten(1))
        return torch.cat(
            (math.sqrt(0.64) * fisher, math.sqrt(0.36) * hist), dim=1
        )

    def _raw_feature(self, front):
        centered, contrast, pos, activity = front
        b, v = pos.shape[:2]
        w = torch.exp(
            -0.5 * (
                (pos[:, :, None, :] - self.raw_centers[None, None, :, None])
                / 0.034
            ).square()
        )
        w = w * (0.15 + 0.85 * activity[:, None, None, :])
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
        x = (self.raw_freq @ centered) @ w.transpose(-1, -2)
        y = (self.raw_freq @ contrast) @ w.transpose(-1, -2)
        x = x.mean(dim=1)
        y = y.mean(dim=1)
        dx = torch.cat((x[:, :, 1:], x[:, :, -1:]), dim=-1)
        dx = dx - torch.cat((x[:, :, :1], x[:, :, :-1]), dim=-1)
        return torch.cat(
            (
                math.sqrt(0.48) * _unit(x.flatten(1)),
                math.sqrt(0.30) * _unit(y.flatten(1)),
                math.sqrt(0.22) * _unit(dx.flatten(1)),
            ),
            dim=1,
        )

    def _feature(self, front, i):
        if i == 4:
            return self._raw_feature(front)
        s = self.specs[i]
        model = self.models[i]
        if s["kind"] == "local":
            return self._local_feature(front, s, model)
        return self._temporal_feature(front, s, model)

    def _center(self, x, mean):
        return _unit(x.to(self.storage).float() - mean).to(self.storage)

    def _make_bank(self, X, i, existing_mean=None):
        n = len(X)
        step = 64 if i < 2 else 128
        bank = None
        for start in range(0, n, step):
            end = min(n, start + step)
            front = self._frontend(X[start:end])
            feature = self._feature(front, i)
            if bank is None:
                bank = torch.empty(
                    (n, feature.size(1)), device=self.device, dtype=self.storage
                )
            bank[start:end].copy_(feature)
            del feature, front
        if existing_mean is None:
            total = torch.zeros(
                bank.size(1), device=self.device, dtype=torch.float32
            )
            for start in range(0, n, 1024):
                total += bank[start:start + 1024].float().sum(dim=0)
            mean = total / n
        else:
            mean = existing_mean
        for start in range(0, n, 512):
            chunk = bank[start:start + 512]
            chunk.copy_(self._center(chunk, mean))
        return bank, mean

    def _dot(self, a, b):
        if self.gpu:
            return torch.mm(a, b.T, out_dtype=torch.float32)
        return torch.mm(a, b.T)

    def _kernel_component(self, value, i):
        if i == 4:
            return (
                value * 0.35
                + value.square() * 0.80
                + value.pow(3) * 0.65
            ) * self.raw_weight
        weight = self.specs[i]["weight"]
        if i < 2:
            return (value + 0.33 * value.square()) * weight
        return (value + 0.18 * value.square()) * weight

    def _kernel_final(self, x):
        return x + 0.52 * x.square() + 0.22 * x.pow(3)

    def _accumulate(self, rows, spans, bank, i):
        for r, (a, b) in enumerate(spans):
            left = bank[a:b]
            for c in range(r + 1):
                u, v = spans[c]
                part = self._dot(left, bank[u:v])
                rows[r][:, u:v].add_(self._kernel_component(part, i))
                del part

    def _solve(self, rows, spans, targets, ridge):
        rhs = targets.clone()
        for r, (a, b) in enumerate(spans):
            row = rows[r]
            for j in range(r + 1):
                u, v = spans[j]
                tile = row[:, u:v]
                tile.copy_(self._kernel_final(tile))
            diagonal = row[:, a:b]
            diagonal.diagonal().add_(ridge)

        for r, (a, b) in enumerate(spans):
            row = rows[r]
            for j in range(r):
                u, v = spans[j]
                tile = row[:, u:v]
                if u:
                    tile.addmm_(row[:, :u], rows[j][:, :u].T, alpha=-1.0)
                solved = torch.linalg.solve_triangular(
                    rows[j][:, u:v].T, tile, upper=True, left=False
                )
                tile.copy_(solved)
                del solved

            diagonal = row[:, a:b]
            if a:
                diagonal.addmm_(row[:, :a], row[:, :a].T, alpha=-1.0)
            factor, info = torch.linalg.cholesky_ex(diagonal)
            if int(info.item()) != 0:
                raise RuntimeError("Kernel Cholesky factorization failed")
            diagonal.copy_(factor)
            del factor
            if a:
                rhs[a:b].addmm_(row[:, :a], rhs[:a], alpha=-1.0)
            rhs[a:b].copy_(torch.linalg.solve_triangular(
                diagonal, rhs[a:b], upper=False
            ))

        for r in range(len(spans) - 1, -1, -1):
            a, b = spans[r]
            row = rows[r]
            rhs[a:b].copy_(torch.linalg.solve_triangular(
                row[:, a:b].T, rhs[a:b], upper=True
            ))
            if a:
                rhs[:a].addmm_(row[:, :a].T, rhs[a:b], alpha=-1.0)
            rows[r] = None
        return rhs

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self._setup(seed)
        n = len(X_train)
        y = torch.as_tensor(
            np.ascontiguousarray(y_train), device=self.device, dtype=torch.long
        )
        self.classes = int(y.max().item()) + 1
        targets = torch.zeros(n, self.classes, device=self.device)
        targets.scatter_(1, y[:, None], 1.0)

        sample_count = min(n, 4608)
        for s in self.specs:
            indices = self.rng.choice(n, sample_count, replace=False)
            self.models.append(self._learn(X_train, s, indices))

        if self.gpu:
            torch.cuda.empty_cache()

        block = 6144 if self.gpu else 2048
        spans = [(a, min(n, a + block)) for a in range(0, n, block)]
        rows = [
            torch.zeros(b - a, b, device=self.device, dtype=torch.float32)
            for a, b in spans
        ]
        self.banks = [None] * 5
        self.means = [None] * 5

        for i in (4, 0, 1, 2, 3):
            bank, mean = self._make_bank(X_train, i)
            self.means[i] = mean
            self._accumulate(rows, spans, bank, i)
            if i in (0, 4):
                self.banks[i] = bank
            del bank
            if self.gpu:
                torch.cuda.empty_cache()

        self.coef = self._solve(rows, spans, targets, 0.17)
        del rows, targets

        if self.gpu:
            torch.cuda.empty_cache()

        for i in (1, 2, 3):
            bank, _ = self._make_bank(X_train, i, self.means[i])
            self.banks[i] = bank
            del bank
            if self.gpu:
                torch.cuda.empty_cache()

        return self

    def _predict_fixed(self, x):
        front = self._frontend(x)
        kernel = torch.zeros(
            self.batch, self.coef.size(0),
            device=self.device, dtype=torch.float32
        )
        for i in (4, 0, 1, 2, 3):
            feature = self._center(self._feature(front, i), self.means[i])
            value = self._dot(feature, self.banks[i])
            kernel.add_(self._kernel_component(value, i))
        kernel = self._kernel_final(kernel)
        return (kernel @ self.coef).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        outputs = []
        for start in range(0, n, self.batch):
            end = min(start + self.batch, n)
            x = self._tensor(X[start:end])
            count = end - start
            if count < self.batch:
                padded = x.new_zeros((self.batch, 16000))
                padded[:count].copy_(x)
                x = padded
            outputs.append(self._predict_fixed(x)[:count])
        return torch.cat(outputs).cpu().numpy()
