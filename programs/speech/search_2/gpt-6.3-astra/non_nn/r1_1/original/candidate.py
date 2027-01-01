import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x / x.square().sum(dim, keepdim=True).clamp_min(1e-12).sqrt()


def _power(x, exponent):
    return x.sign() * x.abs().pow(exponent)


def _dct(n, k, device):
    a = torch.arange(k, device=device, dtype=torch.float32)
    b = torch.arange(n, device=device, dtype=torch.float32)
    m = torch.cos((math.pi / n) * a[:, None] * (b[None, :] + 0.5))
    m *= math.sqrt(2.0 / n)
    m[0] *= math.sqrt(0.5)
    return m


def _mm(a, b):
    if a.is_cuda and a.dtype == torch.float16:
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.mm(a, b)


class _Frontend:
    def __init__(self, device):
        self.device = device
        self.window = torch.hann_window(400, device=device)
        edges = 700.0 * (
            torch.linspace(
                math.log1p(45.0 / 700.0),
                math.log1p(7900.0 / 700.0),
                66,
                device=device,
            ).exp() - 1.0
        )
        hz = torch.arange(257, device=device, dtype=torch.float32) * 31.25
        slope = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slope[:-1], 1.0 - slope[1:]).clamp_min(0.0)
        self.filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-6).sqrt()

        self.warps = (1.0, 0.946, 1.057, 0.973, 1.028)
        self.speeds = (1.0, 0.94, 1.06, 1.105, 0.905)
        centers = edges[1:-1]
        mats = []
        for factor in self.warps:
            target = centers * (
                1.0 + (factor - 1.0) * (1.0 - (centers / 8200.0).pow(3))
            )
            pos = (
                (torch.log1p(target / 700.0) - math.log1p(45.0 / 700.0))
                * 65.0
                / (math.log1p(7900.0 / 700.0) - math.log1p(45.0 / 700.0))
                - 1.0
            ).clamp(0.0, 63.0)
            idx = torch.arange(64, device=device, dtype=torch.float32)
            mats.append((1.0 - (idx[:, None] - pos[None, :]).abs()).clamp_min(0.0))
        self.warp_matrix = torch.stack(mats)
        self.warp_matrix[0] = torch.eye(64, device=device)

        t = torch.arange(100, device=device, dtype=torch.float32)
        self.t = t
        self.sample_t = torch.arange(1, 100, 2, device=device, dtype=torch.float32)

        def smooth(sigma):
            z = (-0.5 * ((t[:, None] - t[None, :]) / sigma).square()).exp()
            return z / z.sum(1, keepdim=True)

        self.energy_smoothing = smooth(2.0)
        self.local_smoothing = smooth(13.0)

    def temporal_matrix(self, taps, spacing, sigma, orders):
        offsets = torch.arange(taps, device=self.device, dtype=torch.float32)
        offsets = (offsets - (taps - 1) * 0.5) * spacing
        dct = _dct(taps, orders, self.device)
        matrices = []
        for speed in self.speeds:
            centers = self.sample_t[:, None] + speed * offsets[None, :]
            centers = centers.clamp(0.0, 99.0)
            w = (-0.5 * (
                (centers[:, :, None] - self.t[None, None, :])
                / (sigma * speed)
            ).square()).exp()
            w = w / w.sum(-1, keepdim=True)
            matrices.append((dct @ w).reshape(50 * orders, 100))
        return torch.stack(matrices)

    def __call__(self, X, augment):
        a = torch.as_tensor(
            np.ascontiguousarray(X), device=self.device
        ).float() * (1.0 / 32768.0)
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), dim=1)
        spec = torch.stft(
            a,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        p = spec.real.square() + spec.imag.square()
        m = (self.filters @ p[:, :, :100]).transpose(1, 2).contiguous()
        e = m.mean(2)
        ref = e.topk(6, dim=1).values.mean(1).clamp_min(1e-10)
        m = m / ref[:, None, None]
        e = m.mean(2)
        smooth_e = e @ self.energy_smoothing.T
        floor_e = smooth_e.kthvalue(13, dim=1).values[:, None]
        ratio = (smooth_e + 1e-6) / (0.0035 + 2.5 * floor_e)
        activity = torch.sigmoid(1.35 * ratio.log())
        activity = activity * (smooth_e + 0.0001).pow(0.105)
        mass = activity + 0.004
        mass = mass / mass.sum(1, keepdim=True)
        center = (mass * self.t).sum(1, keepdim=True)
        spread = (
            mass * (self.t[None, :] - center).square()
        ).sum(1, keepdim=True).sqrt().clamp(7.0, 25.0)
        linear = (self.t[None, :] - center) / (1.65 * spread + 12.0)
        cumulative = 2.0 * (mass.cumsum(1) - 0.5 * mass) - 1.0
        position = 0.5 + 0.5 * (0.69 * linear + 0.31 * cumulative)
        position2 = 0.5 + 0.5 * (
            (self.t[None, :] - center) / (0.85 * spread + 24.0)
        )
        position = position[:, 1::2]
        position2 = position2[:, 1::2]
        activity50 = activity[:, 1::2]

        noise = m.kthvalue(13, dim=1, keepdim=True).values
        band_mean = m.mean(1, keepdim=True)
        log_a = (m + 0.000023 + 0.45 * noise).log()
        mean_weight = activity + 0.25
        mean_weight = mean_weight / mean_weight.sum(1, keepdim=True)
        log_a = log_a - 0.85 * (
            log_a * mean_weight[:, :, None]
        ).sum(1, keepdim=True)

        log_b = (m + 0.00007 + 0.012 * band_mean + 1.2 * noise).log()
        log_b = log_b - 0.60 * (band_mean + 0.0002).log()

        local = self.local_smoothing @ m
        log_c = torch.log1p(
            5.0 * (m / (0.00008 + 0.65 * noise + 0.075 * local)).pow(0.65)
        )
        log_c = log_c - 0.65 * log_c.mean(1, keepdim=True)

        s = len(self.speeds) if augment else 1
        warp = self.warp_matrix[:s]
        outputs = []
        for v in (log_a, log_b, log_c):
            outputs.append(torch.matmul(v[:, None, :, :], warp[None, :, :, :]))
        return outputs, position, position2, activity50


class _View:
    def __init__(
        self,
        frontend,
        kind,
        source,
        taps,
        spacing,
        sigma,
        orders,
        frequencies,
        bins,
        components,
        gamma=4.0,
        groups=1,
        width=64,
        pca_dim=0,
        alignment=1.0,
        pooling_width=0.68,
    ):
        self.device = frontend.device
        self.kind = kind
        self.source = source
        self.orders = orders
        self.frequencies = frequencies
        self.bins = bins
        self.components = components
        self.groups = groups
        self.gamma = gamma
        self.pca_dim = pca_dim
        self.alignment = alignment
        self.pooling_width = pooling_width
        self.temporal = frontend.temporal_matrix(taps, spacing, sigma, orders)
        self.half = self.device.type == "cuda"
        self.work_dtype = torch.float16 if self.half else torch.float32

        if groups == 1:
            self.freq = _dct(64, frequencies, self.device).T.contiguous()
        else:
            freq = torch.zeros(64, groups * frequencies, device=self.device)
            starts = np.rint(np.linspace(0, 64 - width, groups)).astype(int)
            basis = _dct(width, frequencies, self.device).T
            for j, start in enumerate(starts):
                freq[start:start + width, j * frequencies:(j + 1) * frequencies] = basis
            self.freq = freq

        self.bin_centers = (
            torch.arange(bins, device=self.device, dtype=torch.float32) + 0.5
        ) / bins
        self.desc_dim = orders * frequencies

        if kind == "nystrom":
            self.dim = bins * groups * components
        elif kind == "fisher":
            self.dim = bins * components * 2 * pca_dim
        else:
            self.tri = torch.triu_indices(
                pca_dim, pca_dim, device=self.device
            )
            self.dim = bins * (pca_dim * (pca_dim + 1) // 2 + pca_dim)

    def descriptors(self, data):
        x = data[0][self.source]
        b, s = x.shape[:2]
        x = x @ self.freq
        x = torch.matmul(self.temporal[None, :s], x)
        x = x.reshape(b * s, 50, self.orders, self.groups, self.frequencies)
        return x.permute(3, 0, 1, 2, 4).reshape(
            self.groups, b * s, 50, self.desc_dim
        )

    def pooling(self, data, s):
        pos = self.alignment * data[1] + (1.0 - self.alignment) * data[2]
        act = data[3]
        z = (pos[:, None, :] - self.bin_centers[None, :, None])
        w = (-0.5 * (z * (self.bins / self.pooling_width)).square()).exp()
        w = w * (0.065 + act[:, None, :].clamp_min(0.0).sqrt())
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-8)
        return w[:, None].expand(-1, s, -1, -1).reshape(-1, self.bins, 50)

    def _standardize(self, x):
        return (x - self.mean[:, None, None, :]) * self.scale[:, None, None, :]

    def _spherical_kmeans(self, x, k, iterations):
        n = len(x)
        k = min(k, n)
        initial = torch.randperm(n, device=self.device)[:k]
        centers = x[initial].clone()
        points = x.to(self.work_dtype)
        for _ in range(iterations):
            ct = centers.to(self.work_dtype).T.contiguous()
            assignments = []
            for start in range(0, n, 8192):
                sim = points[start:start + 8192] @ ct
                assignments.append(sim.argmax(1))
            assignment = torch.cat(assignments)
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignment, x)
            norm = sums.square().sum(1, keepdim=True).sqrt()
            centers = torch.where(
                norm > 1e-6, sums / norm.clamp_min(1e-6), centers
            )
        return centers

    def _fit_nystrom(self, x):
        centers_all = []
        transforms = []
        means = []
        k = self.components
        for g in range(self.groups):
            z = _unit(x[g])
            if len(z) < k:
                z = z.repeat((k + len(z) - 1) // len(z), 1)
            centers = self._spherical_kmeans(
                z, k, 17 if self.groups == 1 else 14
            )
            gram = centers @ centers.T
            gram = ((gram.clamp(-1.0, 1.0) - 1.0) * self.gamma).exp()
            gram = (gram + gram.T) * 0.5
            gram.diagonal().add_(0.025)
            values, vectors = torch.linalg.eigh(gram)
            transform = (
                vectors * values.clamp_min(0.025).rsqrt()[None, :]
            ) @ vectors.T
            reference = z[:min(len(z), 24576)]
            mean = torch.zeros(k, device=self.device)
            ct = centers.to(self.work_dtype).T.contiguous()
            for start in range(0, len(reference), 4096):
                score = (
                    reference[start:start + 4096].to(self.work_dtype) @ ct
                ).float()
                score = ((score.clamp(-1.0, 1.0) - 1.0) * self.gamma).exp()
                mean += score.sum(0)
            mean /= len(reference)
            centers_all.append(centers.to(self.work_dtype))
            transforms.append(transform.to(self.work_dtype))
            means.append(mean)
        self.centers = torch.stack(centers_all)
        self.transform = torch.stack(transforms)
        self.kernel_mean = torch.stack(means)

    def _posterior(self, x, temperature=1.0):
        inv = self.var.reciprocal()
        score = x @ (self.mu * inv).T
        score.addmm_(x.square(), inv.T, alpha=-0.5)
        offset = self.pi.log() - 0.5 * (
            self.mu.square() * inv + self.var.log()
        ).sum(1)
        return ((score + offset) / temperature).softmax(1)

    def _fit_fisher(self, x):
        k = self.components
        if len(x) < k:
            x = x.repeat((k + len(x) - 1) // len(x), 1)
        idx = torch.randperm(len(x), device=self.device)[:k]
        self.mu = x[idx].clone() * 0.8
        self.var = torch.ones_like(self.mu)
        self.pi = x.new_full((k,), 1.0 / k)
        for iteration in range(32):
            p = self._posterior(x, 1.15 if iteration < 5 else 1.0)
            counts = p.sum(0).clamp_min(0.01)
            self.pi = counts / counts.sum()
            self.mu = (p.T @ x) / counts[:, None]
            self.var = (
                (p.T @ x.square()) / counts[:, None] - self.mu.square()
            ).clamp_min(0.055)

    def fit(self, data):
        x = self.descriptors(data)
        x = x.reshape(self.groups, -1, self.desc_dim)
        activity = data[3].reshape(-1)
        keep = torch.rand(len(activity), device=self.device) < (
            0.24 + 0.85 * activity
        ).clamp_max(1.0)
        indices = torch.where(keep)[0]
        indices = indices[torch.randperm(len(indices), device=self.device)]
        indices = indices[:150000]
        if len(indices) < 128:
            indices = torch.arange(len(activity), device=self.device)
        x = x[:, indices].contiguous()
        self.mean = x.mean(1)
        std = x.std(1, unbiased=False).clamp_min(0.025)
        exponent = 0.83 if self.kind == "nystrom" else 0.95
        self.scale = std.pow(-exponent)
        x = (x - self.mean[:, None, :]) * self.scale[:, None, :]

        if self.kind == "nystrom":
            self._fit_nystrom(x)
        else:
            z = x[0]
            cov = z.T @ z / max(1, len(z) - 1)
            values, vectors = torch.linalg.eigh(cov)
            values = values[-self.pca_dim:].clamp_min(0.015)
            vectors = vectors[:, -self.pca_dim:]
            exponent = 0.5 if self.kind == "fisher" else 0.33
            self.projection = vectors * values.pow(-exponent)[None, :]
            if self.kind == "fisher":
                self._fit_fisher((z @ self.projection).clamp(-6.0, 6.0))

    def _encode_nystrom(self, x, w):
        g, n, t, d = x.shape
        x = _unit(x).reshape(g, n * t, d).to(self.work_dtype)
        scores = torch.bmm(x, self.centers.transpose(1, 2))
        scores = scores.reshape(g * n, t, self.components)
        scores.clamp_(-1.0, 1.0).sub_(1.0).mul_(self.gamma).exp_()
        weights = w[None].expand(g, -1, -1, -1).reshape(g * n, self.bins, t)
        pooled = torch.bmm(weights.to(self.work_dtype), scores)
        del scores
        pooled = pooled.reshape(g, n * self.bins, self.components).float()
        pooled -= 0.85 * self.kernel_mean[:, None, :]
        pooled = torch.bmm(pooled.to(self.work_dtype), self.transform).float()
        pooled = pooled.reshape(g, n, self.bins, self.components)
        pooled = _power(pooled, 0.76)
        if g > 1:
            pooled = _unit(pooled)
        pooled = pooled.permute(1, 2, 0, 3).reshape(n, self.bins, -1)
        return _unit(pooled)

    def _encode_fisher(self, x, w):
        z = (x[0] @ self.projection).clamp(-6.0, 6.0)
        n, t, d = z.shape
        p = self._posterior(z.reshape(-1, d), 1.25).reshape(n, t, -1)
        weighted = w[:, :, :, None] * p[:, None, :, :]
        weighted = weighted.permute(0, 1, 3, 2).reshape(
            n, self.bins * self.components, t
        )
        count = weighted.sum(2).reshape(n, self.bins, self.components, 1)
        moments = torch.bmm(weighted, torch.cat((z, z.square()), dim=2))
        moments = moments.reshape(n, self.bins, self.components, 2 * d)
        first = moments[..., :d]
        second = moments[..., d:]
        mu = self.mu[None, None]
        var = self.var[None, None]
        pi = self.pi[None, None, :, None].clamp_min(0.0001)
        f = (first - count * mu) / (var * pi).sqrt()
        h = (
            (second - 2.0 * first * mu + count * mu.square()) / var - count
        ) / (2.0 * pi).sqrt()
        fv = torch.cat((f, 0.80 * h), dim=3).flatten(2)
        return _unit(_power(fv, 0.5))

    def _encode_covariance(self, x, w):
        z = (x[0] @ self.projection).clamp(-5.0, 5.0)
        n, t, d = z.shape
        means = torch.bmm(w, z)
        weighted = z[:, None, :, :] * w[:, :, :, None]
        second = torch.matmul(z[:, None].transpose(-1, -2), weighted)
        second = second - 0.45 * means[:, :, :, None] * means[:, :, None, :]
        second = second[:, :, self.tri[0], self.tri[1]]
        second = _unit(_power(second, 0.57))
        means = _unit(_power(means, 0.75))
        return _unit(torch.cat((second, 0.65 * means), dim=2))

    def encode(self, data):
        b, s = data[0][0].shape[:2]
        x = self._standardize(self.descriptors(data))
        w = self.pooling(data, s)
        if self.kind == "nystrom":
            out = self._encode_nystrom(x, w)
        elif self.kind == "fisher":
            out = self._encode_fisher(x, w)
        else:
            out = self._encode_covariance(x, w)
        out = out.reshape(b, s, self.bins, -1)
        if s > 1:
            out = 0.30 * out[:, 0] + 0.70 * out[:, 1:].mean(1)
        else:
            out = out[:, 0]
        return _unit(out).flatten(1)


class Classifier:
    def _setup(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.work_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self.frontend = _Frontend(self.device)
        f = self.frontend
        self.views = [
            _View(
                f, "nystrom", 0, 5, 3.0, 1.32, 4, 24, 8, 4096,
                gamma=4.25, alignment=1.0, pooling_width=0.69,
            ),
            _View(
                f, "nystrom", 1, 9, 4.6, 2.15, 6, 20, 6, 4096,
                gamma=3.5, alignment=0.55, pooling_width=0.70,
            ),
            _View(
                f, "fisher", 0, 7, 2.8, 1.45, 4, 20, 6, 80,
                pca_dim=40, alignment=0.80, pooling_width=0.76,
            ),
            _View(
                f, "nystrom", 2, 7, 2.8, 1.40, 5, 8, 8, 640,
                gamma=3.8, groups=8, width=16,
                alignment=1.0, pooling_width=0.72,
            ),
            _View(
                f, "covariance", 1, 7, 3.0, 1.55, 5, 18, 6, 0,
                pca_dim=88, alignment=0.70, pooling_width=0.80,
            ),
        ]

    def _quantize(self, x):
        maximum = x.abs().amax(1, keepdim=True).clamp_min(1e-12)
        q = (x * (127.0 / maximum)).round().clamp_(-127, 127).to(torch.int8)
        invnorm = q.float().square().sum(1).clamp_min(1.0).rsqrt()
        return q, invnorm

    def _features(self, X):
        data = self.frontend(X, True)
        result = []
        for view in self.views:
            result.append(self._quantize(view.encode(data)))
        return result

    def _train_features(self, X_train, permutation):
        n = len(permutation)
        self.features = [
            (
                torch.empty((n, v.dim), device=self.device, dtype=torch.int8),
                torch.empty(n, device=self.device, dtype=torch.float32),
            )
            for v in self.views
        ]
        batch = 96 if self.device.type == "cuda" else 8
        for start in range(0, n, batch):
            stop = min(start + batch, n)
            values = self._features(X_train[permutation[start:stop]])
            for (q, r), (storage, norms) in zip(values, self.features):
                storage[start:stop].copy_(q)
                norms[start:stop].copy_(r)
            del values

    def _raw_kernel(self, feature, nrows, ncols):
        q, scale = feature
        k = torch.empty((nrows, ncols), dtype=torch.float32, device=self.device)
        block = 4096
        for j in range(0, ncols, block):
            end = min(j + block, ncols)
            right = q[j:end].to(self.work_dtype)
            for i in range(0, nrows, block):
                stop = min(i + block, nrows)
                left = q[i:stop].to(self.work_dtype)
                v = _mm(left, right.T)
                v.mul_(scale[i:stop, None])
                v.mul_(scale[None, j:end])
                k[i:stop, j:end].copy_(v)
                del left, v
            del right
        return k

    def _combine(self, kernels, weights):
        out = torch.zeros_like(kernels[0])
        for k, weight in zip(kernels, weights):
            out.add_(k, alpha=float(weight))
        return out

    def _nonlinear(self, k, fraction):
        if fraction == 0.0:
            return k
        return k * ((1.0 - fraction) + fraction * k)

    def _validation_score(self, raw, y, ntrain, fraction, reg):
        gram = self._nonlinear(raw[:ntrain], fraction).clone()
        gram.diagonal().add_(reg)
        chol = torch.linalg.cholesky(gram)
        del gram
        coef = torch.cholesky_solve(y[:ntrain], chol)
        del chol
        score = self._nonlinear(raw[ntrain:], fraction) @ coef
        truth = y[ntrain:].argmax(1)
        correct = (score.argmax(1) == truth).float().mean()
        centered = score - score.mean(1, keepdim=True)
        standardized = centered / centered.square().mean(1, keepdim=True).sqrt().clamp_min(1e-6)
        logprob = (standardized * 1.55).log_softmax(1)
        loss = -logprob.gather(1, truth[:, None]).mean()
        return float((correct - 0.018 * loss).item())

    def _select(self, y):
        n = len(y)
        weights = np.array([0.27, 0.22, 0.19, 0.21, 0.11], dtype=np.float64)
        fraction = 0.30
        reg = 0.12
        if n < 1000:
            return weights, fraction, reg

        ntrain = min(16384, int(0.80 * n))
        nvalid = min(4096, n - ntrain)
        total = ntrain + nvalid
        target = y[:total]
        kernels = [self._raw_kernel(f, total, ntrain) for f in self.features]
        raw = self._combine(kernels, weights)
        best = -float("inf")
        for f in (0.0, 0.20, 0.42, 0.68):
            for lam in (0.025, 0.12, 0.55, 1.6):
                score = self._validation_score(raw, target, ntrain, f, lam)
                if score > best:
                    best = score
                    fraction = f
                    reg = lam
        del raw

        candidates = [(best, weights.copy())]
        for j in range(len(weights)):
            for factor in (0.35, 2.25):
                w = weights.copy()
                w[j] *= factor
                w /= w.sum()
                raw = self._combine(kernels, w)
                score = self._validation_score(raw, target, ntrain, fraction, reg)
                candidates.append((score, w))
                del raw

        scores = np.array([a for a, _ in candidates])
        mix = np.exp((scores - scores.max()) / 0.0025)
        mix /= mix.sum()
        blended = sum(float(a) * w for a, (_, w) in zip(mix, candidates))
        strongest = candidates[int(scores.argmax())][1]
        weights = 0.55 * blended + 0.45 * strongest
        weights /= weights.sum()

        raw = self._combine(kernels, weights)
        best = -float("inf")
        chosen = (fraction, reg)
        for f in sorted(set((max(0.0, fraction - 0.12), fraction, min(0.82, fraction + 0.12)))):
            for lam in (reg * 0.5, reg, reg * 2.0):
                score = self._validation_score(raw, target, ntrain, f, lam)
                if score > best:
                    best = score
                    chosen = (f, lam)
        del raw, kernels
        return weights, chosen[0], chosen[1]

    def _kernel_panel(self, start, stop):
        n = len(self.features[0][0])
        panel = torch.zeros(
            (n - start, stop - start), dtype=torch.float32, device=self.device
        )
        block = 4096
        for weight, (q, scale) in zip(self.weights, self.features):
            right = q[start:stop].to(self.work_dtype)
            for i in range(start, n, block):
                end = min(n, i + block)
                left = q[i:end].to(self.work_dtype)
                v = _mm(left, right.T)
                v.mul_(scale[i:end, None])
                v.mul_(scale[None, start:stop])
                panel[i - start:end - start].add_(v, alpha=float(weight))
                del left, v
            del right
        if self.fraction:
            for i in range(0, len(panel), block):
                x = panel[i:i + block]
                x.mul_(1.0 - self.fraction + self.fraction * x)
        panel[:stop - start].diagonal().add_(self.reg)
        return panel

    def _solve(self, y):
        n = len(y)
        block = 4096
        factors = []
        forward = torch.empty_like(y)
        for start in range(0, n, block):
            stop = min(n, start + block)
            width = stop - start
            panel = self._kernel_panel(start, stop)
            rhs = y[start:stop].clone()

            for previous, previous_stop, old in factors:
                offset = start - previous
                cross = old[offset:offset + width]
                panel.addmm_(old[offset:], cross.T, alpha=-1.0)
                rhs.addmm_(cross, forward[previous:previous_stop], alpha=-1.0)

            diagonal = torch.linalg.cholesky(panel[:width])
            panel[:width].copy_(diagonal)
            if stop < n:
                for i in range(width, len(panel), 8192):
                    part = panel[i:i + 8192]
                    solved = torch.linalg.solve_triangular(
                        diagonal.T, part, upper=True, left=False
                    )
                    part.copy_(solved)
                    del solved
            forward[start:stop] = torch.linalg.solve_triangular(
                diagonal, rhs, upper=False
            )
            factors.append((start, stop, panel))
            del diagonal, rhs

        coef = torch.empty_like(y)
        while factors:
            start, stop, panel = factors.pop()
            width = stop - start
            rhs = forward[start:stop].clone()
            if stop < n:
                rhs.addmm_(panel[width:].T, coef[stop:], alpha=-1.0)
            coef[start:stop] = torch.linalg.solve_triangular(
                panel[:width].T, rhs, upper=True
            )
            del panel, rhs
        return coef

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        rng = np.random.default_rng(seed)
        self._setup()

        labels = np.asarray(y_train, dtype=np.int64)
        n = len(labels)
        permutation = rng.permutation(n)
        self.classes = np.unique(labels)
        targets = np.searchsorted(self.classes, labels[permutation])
        target_indices = torch.as_tensor(
            targets, device=self.device, dtype=torch.long
        )
        y = torch.eye(
            len(self.classes), device=self.device, dtype=torch.float32
        )[target_indices]
        y -= 1.0 / len(self.classes)

        sample = permutation[:min(n, 4096)]
        sample_batches = []
        for i in range(0, len(sample), 256):
            sample_batches.append(
                self.frontend(X_train[sample[i:i + 256]], False)
            )
        data = (
            [
                torch.cat([batch[0][j] for batch in sample_batches], dim=0)
                for j in range(3)
            ],
            torch.cat([batch[1] for batch in sample_batches], dim=0),
            torch.cat([batch[2] for batch in sample_batches], dim=0),
            torch.cat([batch[3] for batch in sample_batches], dim=0),
        )
        del sample_batches
        for view in self.views:
            view.fit(data)
        del data

        self._train_features(X_train, permutation)
        self.weights, self.fraction, self.reg = self._select(y)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.coef = self._solve(y)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    def _predict_block(self, X):
        features = self._features(X)
        n = len(self.coef)
        b = len(X)
        kernel = torch.zeros((b, n), device=self.device, dtype=torch.float32)
        block = 8192
        for weight, (test, test_scale), (train, train_scale) in zip(
            self.weights, features, self.features
        ):
            left = test.to(self.work_dtype)
            for start in range(0, n, block):
                stop = min(start + block, n)
                right = train[start:stop].to(self.work_dtype)
                v = _mm(left, right.T)
                v.mul_(test_scale[:, None])
                v.mul_(train_scale[None, start:stop])
                kernel[:, start:stop].add_(v, alpha=float(weight))
                del right, v
            del left
        kernel = self._nonlinear(kernel, self.fraction)
        return (kernel @ self.coef).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        batch = 32 if self.device.type == "cuda" else 8
        predictions = []
        for start in range(0, n, batch):
            stop = min(start + batch, n)
            size = stop - start
            if size == batch:
                block = np.ascontiguousarray(X[start:stop])
            else:
                block = np.zeros((batch, 16000), dtype=np.int16)
                block[:size] = X[start:stop]
            predictions.append(self._predict_block(block)[:size])
        indices = torch.cat(predictions).cpu().numpy()
        return self.classes[indices].astype(np.int64, copy=False)
