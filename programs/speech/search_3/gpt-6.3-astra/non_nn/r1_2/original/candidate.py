import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x / torch.linalg.vector_norm(x, dim=dim, keepdim=True).clamp_min(1e-8)


def _power(x, p=0.5):
    return x.sign() * x.abs().pow(p)


def _dct(n, k, device):
    a = torch.arange(n, device=device, dtype=torch.float32) + 0.5
    b = torch.arange(k, device=device, dtype=torch.float32)
    c = torch.cos((math.pi / n) * b[:, None] * a[None])
    c *= math.sqrt(2.0 / n)
    c[0] *= math.sqrt(0.5)
    return c


def _shift(x, axis, amount):
    n = x.shape[axis]
    if amount > 0:
        return torch.cat(
            [x.narrow(axis, amount, n - amount),
             x.narrow(axis, n - 1, 1).expand(
                 *[amount if i == axis else s for i, s in enumerate(x.shape)]
             )],
            dim=axis
        )
    amount = -amount
    return torch.cat(
        [x.narrow(axis, 0, 1).expand(
            *[amount if i == axis else s for i, s in enumerate(x.shape)]
        ), x.narrow(axis, 0, n - amount)],
        dim=axis
    )


def _smooth(x, axis):
    return 0.25 * (_shift(x, axis, 1) + _shift(x, axis, -1)) + 0.5 * x


def _difference(x, axis, step=1):
    return 0.5 * (_shift(x, axis, step) - _shift(x, axis, -step))


class _PCA:
    def __init__(self, dim, shrink=0.04, standardize=True, exponent=0.5):
        self.dim = dim
        self.shrink = shrink
        self.standardize = standardize
        self.exponent = exponent

    def fit(self, x):
        self.mean = x.mean(0)
        if self.standardize:
            self.scale = x.std(0).clamp_min(1e-4)
        else:
            self.scale = torch.ones_like(self.mean)
        u = (x - self.mean) / self.scale
        covariance = (u.T @ u) / max(1, len(u) - 1)
        v, w = torch.linalg.eigh(covariance.double())
        v = v[-self.dim:].float().clamp_min(1e-7)
        w = w[:, -self.dim:].float()
        floor = self.shrink * v.mean()
        self.transform = (w / (v + floor).pow(self.exponent)) / self.scale[:, None]
        self.offset = -(self.mean @ self.transform)
        return self

    def __call__(self, x):
        return x @ self.transform + self.offset


class _Fisher:
    def __init__(self, components, dim, second, temperature):
        self.k = components
        self.dim = dim
        self.second = second
        self.temperature = temperature
        self.pca = _PCA(dim, shrink=0.035, standardize=True, exponent=0.5)

    def _prepare(self):
        self.precision = self.var.reciprocal()
        self.linear = (self.mu * self.precision).T.contiguous()
        self.quadratic = (-0.5 * self.precision).T.contiguous()
        self.offset = self.pi.log() - 0.5 * (
            self.mu.square() * self.precision + self.var.log()
        ).sum(1)
        self.invstd = self.var.rsqrt()
        self.prior_scale = (self.pi * self.k).clamp_min(0.12).pow(-0.32)

    def posterior(self, z, temp):
        scores = z @ self.linear
        scores.add_(z.square() @ self.quadratic)
        scores.add_(self.offset)
        return (scores / temp).softmax(-1)

    def fit(self, x, generator):
        self.pca.fit(x)
        z = self.pca(x).clamp(-6.0, 6.0).contiguous()
        n = len(z)
        device = z.device
        ids = torch.randperm(n, device=device, generator=generator)[:self.k]
        self.mu = z[ids].clone()
        z2 = z.square()
        for iteration in range(10):
            total = z.new_zeros(self.k)
            first = z.new_zeros(self.k, self.dim)
            bias = -0.5 * self.mu.square().sum(1)
            for start in range(0, n, 32768):
                a = z[start:start + 32768]
                scores = a @ self.mu.T + bias
                index = scores.argmax(1, keepdim=True)
                scores.zero_().scatter_(1, index, 1.0)
                total.add_(scores.sum(0))
                first.addmm_(scores.T, a)
            alive = total > 4
            m = first / total.clamp_min(1)[:, None]
            replacements = z[torch.randint(
                n, (self.k,), generator=generator, device=device
            )]
            self.mu = torch.where(alive[:, None], m, replacements)
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((self.k,), 1.0 / self.k)
        for iteration in range(23):
            self._prepare()
            total = z.new_zeros(self.k)
            first = z.new_zeros(self.k, self.dim)
            second = z.new_zeros(self.k, self.dim)
            temp = 1.0 + max(0, 5 - iteration) * 0.08
            for start in range(0, n, 32768):
                a = z[start:start + 32768]
                p = self.posterior(a, temp)
                total.add_(p.sum(0))
                first.addmm_(p.T, a)
                second.addmm_(p.T, z2[start:start + 32768])
            mass = total.clamp_min(0.1)[:, None]
            m = first / mass
            v = (second / mass - m.square()).clamp_min(0.035)
            alive = total > 8
            self.mu = torch.where(alive[:, None], m, self.mu)
            self.var = torch.where(alive[:, None], v, self.var)
            self.pi = (total + 2.0) / (total.sum() + 2.0 * self.k)
        self._prepare()
        return self

    def encode(self, x, weights):
        b, t, _ = x.shape
        z = self.pca(x).clamp(-6.0, 6.0)
        p = self.posterior(z, self.temperature)
        bins = weights.shape[1]
        a = (weights[:, :, :, None] * p[:, None, :, :]).reshape(
            b, bins * self.k, t
        )
        count = a.sum(2).reshape(b, bins, self.k, 1)
        first = torch.bmm(a, z).reshape(b, bins, self.k, self.dim)
        residual = first - count * self.mu
        f = residual * self.invstd
        scale = self.prior_scale[None, None, :, None]
        pieces = [f * scale]
        if self.second:
            second = torch.bmm(a, z.square()).reshape(b, bins, self.k, self.dim)
            second = (
                (second - 2.0 * first * self.mu + count * self.mu.square())
                * self.precision - count
            )
            pieces.append(second * (0.57 * scale))
        expected = weights.sum(-1)[:, :, None, None] * self.pi[None, None, :, None]
        pieces.append((count - expected) * scale * 2.5)
        result = torch.cat(pieces, -1).flatten(2)
        result = _unit(_power(result, 0.46))
        result[:, 0].mul_(1.35)
        return _unit(result.flatten(1))


class _PatchDictionary:
    def __init__(self, time_width, freq_width, time_step, freq_step,
                 dim, words, frequency_bins, time_bins, temperature):
        self.tw = time_width
        self.fw = freq_width
        self.ts = time_step
        self.fs = freq_step
        self.dim = dim
        self.words = words
        self.fb = frequency_bins
        self.tb = time_bins
        self.temperature = temperature
        self.pca = _PCA(dim, shrink=0.12, standardize=False, exponent=0.42)

    def setup(self, device):
        self.tindex = torch.arange(0, 101, self.ts, device=device)
        self.findex = torch.arange(0, 80, self.fs, device=device)
        self.nt = len(self.tindex)
        self.nf = len(self.findex)
        self.time_map = (
            torch.arange(101 + self.tw - 1, device=device) - self.tw // 2
        ).clamp(0, 100)
        self.freq_map = (
            torch.arange(80 + self.fw - 1, device=device) - self.fw // 2
        ).clamp(0, 79)
        centers = (torch.arange(self.fb, device=device) + 0.5) / self.fb
        position = (self.findex.float() + 0.5) / 80.0
        fw = torch.exp(
            -0.5 * ((position[None] - centers[:, None]) * self.fb / 0.68).square()
        )
        self.fweight = fw / fw.sum(1, keepdim=True)
        self.temporal_centers = (
            torch.arange(self.tb, device=device, dtype=torch.float32) + 0.5
        ) / self.tb

    def patches(self, image):
        x = image.index_select(1, self.time_map).index_select(2, self.freq_map)
        x = x.unfold(1, self.tw, self.ts).unfold(2, self.fw, self.fs)
        return x.contiguous().flatten(3)

    def normalize(self, x):
        x = x - x.mean(-1, keepdim=True)
        return x / (x.square().mean(-1, keepdim=True) + 0.45).sqrt()

    def fit(self, patches, generator):
        x = self.normalize(patches)
        self.pca.fit(x)
        z = _unit(self.pca(x)).contiguous()
        n = len(z)
        device = z.device
        ids = torch.randperm(n, device=device, generator=generator)[:self.words]
        centers = z[ids].clone()
        for iteration in range(27):
            mass = z.new_zeros(self.words)
            sums = z.new_zeros(self.words, self.dim)
            for start in range(0, n, 16384):
                a = z[start:start + 16384]
                s = a @ centers.T
                if iteration < 22:
                    idx = s.argmax(1, keepdim=True)
                    s.zero_().scatter_(1, idx, 1.0)
                else:
                    s = (s / 0.035).softmax(1)
                mass.add_(s.sum(0))
                sums.addmm_(s.T, a)
            fresh = z[torch.randint(
                n, (self.words,), device=device, generator=generator
            )]
            centers = torch.where(
                (mass > 3)[:, None], _unit(sums), fresh
            )
        self.centers = centers.T.contiguous()
        return self

    def encode(self, image, position, activity):
        b = len(image)
        x = self.patches(image)
        contrast = x.std(-1, unbiased=False)
        z = _unit(self.pca(self.normalize(x)))
        scores = z.reshape(-1, self.dim) @ self.centers
        p = (scores / self.temperature).softmax(-1)
        p = p.reshape(b, self.nt, self.nf, self.words)
        local_weight = contrast / (contrast + 0.75)
        p.mul_(local_weight[..., None])
        q = p.reshape(b * self.nt, self.nf, self.words)
        q = torch.matmul(self.fweight, q)
        q = q.reshape(b, self.nt, self.fb * self.words)
        pos = position.index_select(1, self.tindex)
        act = activity.index_select(1, self.tindex)
        diff = (pos[:, None] - self.temporal_centers[None, :, None]) * self.tb
        w = torch.exp(-0.5 * (diff / 0.7).square())
        w = torch.cat([torch.ones_like(w[:, :1]), w], 1)
        w.mul_((0.08 + 0.92 * act)[:, None])
        w = w / w.sum(2, keepdim=True).clamp_min(0.2)
        h = torch.bmm(w, q).reshape(b, self.tb + 1, self.fb, self.words)
        h = h.clamp_min(0.0).pow(0.48)
        h = _unit(h)
        h[:, 0].mul_(1.3)
        return _unit(h.flatten(1))


class Classifier:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.inference_batch = 32

    def _setup(self, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        d = self.device
        self.generator = torch.Generator(device=d)
        self.generator.manual_seed(int(seed))
        self.win = torch.hann_window(400, device=d)
        self.frame_time = torch.arange(101, device=d, dtype=torch.float32)
        self.cepstrum = _dct(80, 32, d).T.contiguous()
        self.short_basis = _dct(9, 4, d).T.contiguous()
        self.long_basis = _dct(23, 7, d).T.contiguous()
        self.short_index = (torch.arange(109, device=d) - 4).clamp(0, 100)
        self.long_index = (torch.arange(123, device=d) - 11).clamp(0, 100)
        self.time_centers = (
            torch.arange(6, device=d, dtype=torch.float32) + 0.5
        ) / 6
        self.dense_centers = (
            torch.arange(32, device=d, dtype=torch.float32) + 0.5
        ) / 32
        self.hog_centers = (
            torch.arange(24, device=d, dtype=torch.float32) + 0.5
        ) / 24
        fcenters = (torch.arange(24, device=d) + 0.5) / 24
        fposition = (torch.arange(80, device=d) + 0.5) / 80
        wf = torch.exp(
            -0.5 * ((fposition[None] - fcenters[:, None]) * 24 / 0.7).square()
        )
        self.hog_freq = wf / wf.sum(1, keepdim=True)
        angle = torch.arange(8, device=d) * (math.pi / 4)
        self.cosine = angle.cos()
        self.sine = angle.sin()
        self.views = (1.0, 0.942, 1.062)
        filters = []
        hz = torch.arange(257, device=d) * (16000.0 / 512.0)
        edges = 700.0 * (
            torch.linspace(
                math.log1p(35.0 / 700),
                math.log1p(7450.0 / 700),
                82, device=d
            ).exp() - 1
        )
        for scale in self.views:
            e = edges * scale
            slopes = (hz[None] - e[:-1, None]) / e.diff()[:, None]
            f = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
            f = f / f.sum(1, keepdim=True).clamp_min(1e-6).sqrt()
            filters.append(f.T)
        self.filters = torch.cat(filters, 1).contiguous()
        self.fisher_short = _Fisher(96, 48, True, 1.32)
        self.fisher_long = _Fisher(128, 56, False, 1.38)
        self.patch_short = _PatchDictionary(
            11, 16, 2, 4, 40, 384, 9, 10, 0.058
        )
        self.patch_long = _PatchDictionary(
            23, 32, 3, 5, 64, 512, 8, 8, 0.047
        )
        self.patch_short.setup(d)
        self.patch_long.setup(d)
        self.feature_sizes = [
            7 * 96 * 97,
            7 * 128 * 57,
            11 * 9 * 384,
            9 * 8 * 512,
            32 * 40 * 3 + 24 * 24 * 8,
        ]
        self.quantization = 22.0

    def _spectrum(self, X, all_views=True):
        x = torch.as_tensor(X, device=self.device).float() * (1.0 / 32768.0)
        x = torch.cat([x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]], 1)
        x = torch.cat([x.new_zeros(len(x), 200), x, x.new_zeros(len(x), 200)], 1)
        frames = x.unfold(1, 400, 160)
        power = torch.fft.rfft(frames * self.win, n=512, dim=-1).abs().square()
        if all_views:
            mel = power @ self.filters
            mel = mel.reshape(len(x), 101, len(self.views), 80)
            return mel.permute(0, 2, 1, 3).contiguous()
        return (power @ self.filters[:, :80])[:, None]

    def _acoustic(self, mel):
        energy = mel.mean(-1)
        peak = energy.amax(1, keepdim=True).clamp_min(1e-12)
        valid = energy > peak * 1e-9
        count = valid.sum(1).clamp_min(1)
        qindex = ((count - 1).float() * 0.13).long()
        ordered = mel.masked_fill(~valid[:, :, None], 1e12).sort(dim=1).values
        noise = ordered.gather(
            1, qindex[:, None, None].expand(-1, 1, 80)
        ).clamp_max(peak[:, :, None] * 4.0)
        floor = 0.85 * noise + peak[:, :, None] * 1.5e-5 + 1e-12
        relative = torch.log1p(mel / floor)
        logmel = (mel + floor).log()
        logmel = logmel - peak.log()[:, :, None]
        db = 4.34294482 * (energy / peak + 1e-10).log()
        amplitude = ((db + 43.0) / 32.0).clamp(0, 1)
        contrast = relative.topk(20, dim=2).values.mean(2)
        contrast = ((contrast - 0.8) / 3.8).clamp(0, 1)
        activity = amplitude * (0.32 + 0.68 * contrast)
        activity = _smooth(_smooth(activity, 1), 1)
        activity = activity.clamp(0.0, 1.0)
        mass = activity.pow(1.28) + 0.003
        total = mass.sum(1, keepdim=True)
        center = (mass * self.frame_time).sum(1, keepdim=True) / total
        deviation = (
            (mass * (self.frame_time - center).square()).sum(1, keepdim=True)
            / total
        ).sqrt()
        width = (3.75 * deviation).clamp(27.0, 100.0)
        width = 0.83 * width + 0.17 * 68.0
        linear = (self.frame_time - center) / width + 0.5
        cdf = (mass.cumsum(1) - 0.5 * mass) / total
        position = 0.68 * linear + 0.32 * cdf
        position = position.clamp(-0.35, 1.35)
        channel = (
            logmel * (0.08 + activity[:, :, None])
        ).sum(1, keepdim=True) / (
            0.08 + activity[:, :, None]
        ).sum(1, keepdim=True)
        centered = logmel - channel
        image = logmel - 0.33 * channel
        image = image - image.mean((1, 2), keepdim=True)
        image = image.clamp(-9, 9)
        normalized = centered / (
            (centered.square() * (0.15 + activity[:, :, None])).sum(1, keepdim=True)
            / (0.15 + activity[:, :, None]).sum(1, keepdim=True) + 1.8
        ).sqrt()
        cep = (0.72 * centered + 0.28 * image) @ self.cepstrum
        return cep, normalized, image, position, activity

    def _short_features(self, cep):
        x = cep[:, :, :28]
        w = x.index_select(1, self.short_index).unfold(1, 9, 1)
        coeff = w @ self.short_basis
        return torch.cat([
            x,
            coeff[:, :, :26, 0],
            coeff[:, :, :24, 1],
            coeff[:, :, :20, 2],
            coeff[:, :, :16, 3],
        ], -1)

    def _long_features(self, cep, normalized):
        x = cep[:, :, :22]
        w = x.index_select(1, self.long_index).unfold(1, 23, 1)
        c = w @ self.long_basis
        normalized_cep = normalized @ self.cepstrum[:, :18]
        return torch.cat([
            x,
            c[:, :, :22, 0],
            c[:, :, :22, 1],
            c[:, :, :20, 2],
            c[:, :, :18, 3],
            c[:, :, :16, 4],
            c[:, :, :14, 5],
            c[:, :, :12, 6],
            normalized_cep,
        ], -1)

    def _weights(self, position, activity, broad):
        distance = (position[:, None] - self.time_centers[None, :, None]) * 6
        width = 0.75 if broad else 0.63
        weights = torch.exp(-0.5 * (distance / width).square())
        weights = torch.cat([torch.ones_like(weights[:, :1]), weights], 1)
        weights.mul_((0.045 + 0.955 * activity)[:, None])
        return weights

    def _dense(self, normalized, image, position, activity):
        b = len(image)
        x = _smooth(normalized, 2)
        static = 0.8 * x + 0.2 * image
        static = static.reshape(b, 101, 40, 2).mean(3)
        slope = _difference(_smooth(static, 1), 1, 2)
        curve = _difference(slope, 1, 2)
        distance = (position[:, None] - self.dense_centers[None, :, None]) * 32
        w = torch.exp(-0.5 * (distance / 0.9).square())
        w = w * (0.025 + 0.975 * activity)[:, None]
        w = w / w.sum(2, keepdim=True).clamp_min(0.2)
        pieces = []
        for signal, weight in ((static, 1.2), (slope, 1.0), (curve, 0.75)):
            pooled = torch.bmm(w, signal).flatten(1)
            pieces.append(_unit(_power(pooled, 0.8)) * weight)
        smooth = _smooth(_smooth(image, 1), 2)
        dt = _difference(smooth, 1)
        df = _difference(smooth, 2)
        directions = (
            dt[..., None] * self.cosine + df[..., None] * self.sine
        ).clamp_min(0)
        directions = directions.square() / (
            dt.square() + df.square() + 0.12
        ).sqrt()[..., None]
        directions = torch.matmul(
            self.hog_freq, directions.reshape(b * 101, 80, 8)
        ).reshape(b, 101, 24 * 8)
        distance = (position[:, None] - self.hog_centers[None, :, None]) * 24
        w = torch.exp(-0.5 * (distance / 0.9).square())
        w = w * (0.03 + 0.97 * activity)[:, None]
        w = w / w.sum(2, keepdim=True).clamp_min(0.2)
        hog = torch.bmm(w, directions).clamp_min(0).sqrt()
        hog = hog.reshape(b, 24, 24, 8)
        hog = hog / (hog.square().sum(3, keepdim=True) + 0.1).sqrt()
        pieces.append(_unit(hog.flatten(1)) * 1.45)
        return _unit(torch.cat(pieces, 1))

    def _learn_dictionaries(self, X, rng):
        n = min(len(X), 6144)
        indices = rng.choice(len(X), size=n, replace=False)
        short_parts = []
        long_parts = []
        patch_a = []
        patch_b = []
        for start in range(0, n, 64):
            batch = X[indices[start:start + 64]]
            mel = self._spectrum(batch, False)[:, 0]
            cep, norm, image, position, activity = self._acoustic(mel)
            s = self._short_features(cep)
            l = self._long_features(cep, norm)
            probabilities = 0.08 + 0.92 * activity
            selection = torch.multinomial(
                probabilities, 64, replacement=False, generator=self.generator
            )
            short_parts.append(s.gather(
                1, selection[:, :, None].expand(-1, -1, s.shape[-1])
            ).flatten(0, 1))
            long_parts.append(l.gather(
                1, selection[:, :, None].expand(-1, -1, l.shape[-1])
            ).flatten(0, 1))
            for dictionary, parts, samples in (
                (self.patch_short, patch_a, 48),
                (self.patch_long, patch_b, 42),
            ):
                patches = dictionary.patches(image)
                a = activity.index_select(1, dictionary.tindex)
                p = (0.06 + 0.94 * a[:, :, None]).expand(
                    -1, -1, dictionary.nf
                ).reshape(len(image), -1)
                idx = torch.multinomial(
                    p, samples, replacement=False, generator=self.generator
                )
                patches = patches.flatten(1, 2)
                parts.append(patches.gather(
                    1, idx[:, :, None].expand(-1, -1, patches.shape[-1])
                ).flatten(0, 1))
        x = torch.cat(short_parts)
        short_parts.clear()
        self.fisher_short.fit(x, self.generator)
        del x
        x = torch.cat(long_parts)
        long_parts.clear()
        self.fisher_long.fit(x, self.generator)
        del x
        x = torch.cat(patch_a)
        patch_a.clear()
        self.patch_short.fit(x, self.generator)
        del x
        x = torch.cat(patch_b)
        patch_b.clear()
        self.patch_long.fit(x, self.generator)
        del x
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def _features(self, X):
        mel = self._spectrum(X, True)
        result = None
        for view, weight in enumerate((0.44, 0.28, 0.28)):
            cep, norm, image, position, activity = self._acoustic(mel[:, view])
            short = self.fisher_short.encode(
                self._short_features(cep),
                self._weights(position, activity, False)
            )
            long = self.fisher_long.encode(
                self._long_features(cep, norm),
                self._weights(position, activity, True)
            )
            pa = self.patch_short.encode(image, position, activity)
            pb = self.patch_long.encode(image, position, activity)
            dense = self._dense(norm, image, position, activity)
            items = [short, long, pa, pb, dense]
            if result is None:
                result = [item.mul_(weight) for item in items]
            else:
                for target, item in zip(result, items):
                    target.add_(item, alpha=weight)
        return [_unit(item) for item in result]

    def _learn_centers(self, X, indices):
        sums = [torch.zeros(d, device=self.device) for d in self.feature_sizes]
        squares = [torch.zeros_like(a) for a in sums]
        n = len(indices)
        for start in range(0, n, 64):
            f = self._features(X[indices[start:start + 64]])
            for i, x in enumerate(f):
                sums[i].add_(x.sum(0))
                squares[i].add_(x.square().sum(0))
        self.means = [s / n for s in sums]
        self.scales = []
        for i, d in enumerate(self.feature_sizes):
            variance = (squares[i] / n - self.means[i].square()).clamp_min(0)
            rel = variance / variance.mean().clamp_min(1e-12)
            exponent = 0.12 if i < 2 else 0.19
            self.scales.append((rel + 0.25).pow(-exponent))

    def _quantize(self, items):
        out = []
        norms = []
        for i, x in enumerate(items):
            x = _unit((x - self.means[i]) * self.scales[i])
            q = (
                x * (self.quantization * math.sqrt(self.feature_sizes[i]))
            ).round_().clamp_(-127, 127).to(torch.int8)
            invnorm = q.float().square().sum(1).clamp_min(1.0).rsqrt()
            out.append(q)
            norms.append(invnorm)
        return out, norms

    def _dot(self, a, b):
        if self.device == "cuda":
            return torch._int_mm(a, b.T).float()
        return a.float() @ b.float().T

    def _similarity(self, a, b, an, bn):
        dot = self._dot(a, b)
        dot.mul_(an[:, None])
        dot.mul_(bn[None, :])
        return dot

    def _component_gram(self, group, n):
        x = self.features[group]
        norm = self.norms[group]
        result = torch.empty(n, n, device=self.device)
        block = 2048
        for i in range(0, n, block):
            end = min(i + block, n)
            for j in range(0, i + 1, block):
                stop = min(j + block, n)
                s = self._similarity(
                    x[i:end], x[j:stop], norm[i:end], norm[j:stop]
                )
                result[i:end, j:stop].copy_(s)
                if j != i:
                    result[j:stop, i:end].copy_(s.T)
        return result

    def _kernel(self, similarity, a, b):
        s = similarity
        return s * (1.0 + s * (a + b * s)) + 0.015

    def _select(self, labels):
        n = self.n
        if n < 1024:
            self.weights = (0.25, 0.25, 0.20, 0.20, 0.10)
            self.kernel_a = 0.8
            self.kernel_b = 0.3
            self.ridge = 0.12
            self.balance = 0.12
            return
        total = min(20480, (n // 128) * 128)
        train = (int(total * 0.8) // 128) * 128
        components = [
            self._component_gram(i, total) for i in range(len(self.feature_sizes))
        ]
        y = labels[:train]
        frequency = y.mean(0).clamp_min(1e-5)
        target = y - frequency
        truth = labels[train:total].argmax(1)
        choices = [
            (0.26, 0.25, 0.19, 0.20, 0.10),
            (0.35, 0.34, 0.12, 0.13, 0.06),
            (0.17, 0.18, 0.27, 0.28, 0.10),
            (0.23, 0.33, 0.13, 0.23, 0.08),
            (0.21, 0.20, 0.18, 0.19, 0.22),
        ]
        shapes = [
            (0.0, 0.0, 0.18),
            (0.35, 0.0, 0.08),
            (0.85, 0.25, 0.06),
            (1.60, 0.65, 0.06),
            (2.80, 1.50, 0.08),
        ]
        best_score = -1e30
        best = None
        for weights in choices:
            s = torch.zeros_like(components[0])
            for c, weight in zip(components, weights):
                s.add_(c, alpha=weight)
            for a, b, ridge in shapes:
                matrix = self._kernel(s[:train, :train], a, b)
                matrix.diagonal().add_(ridge)
                factor = torch.linalg.cholesky(matrix)
                coef = torch.cholesky_solve(target, factor)
                pred = self._kernel(s[train:, :train], a, b) @ coef + frequency
                del factor, coef, matrix
                for balance in (0.0, 0.15, 0.30):
                    adjusted = pred * (frequency / frequency.mean()).pow(-balance)
                    accuracy = (adjusted.argmax(1) == truth).float().mean()
                    normalized = adjusted / adjusted.std(1, keepdim=True).clamp_min(1e-6)
                    logprob = normalized.log_softmax(1)
                    score = accuracy + 0.012 * logprob.gather(
                        1, truth[:, None]
                    ).mean()
                    value = float(score)
                    if value > best_score:
                        best_score = value
                        best = (weights, a, b, ridge, balance)
            del s
        self.weights, self.kernel_a, self.kernel_b, self.ridge, self.balance = best
        del components
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def _gram_block(self, i, end, j, stop):
        result = torch.zeros(end - i, stop - j, device=self.device)
        for g, weight in enumerate(self.weights):
            x = self.features[g]
            norm = self.norms[g]
            s = self._similarity(x[i:end], x[j:stop], norm[i:end], norm[j:stop])
            result.add_(s, alpha=weight)
        return self._kernel(result, self.kernel_a, self.kernel_b)

    def _solve(self, labels):
        n = self.padded_n
        block = 4096
        rows = []
        starts = list(range(0, n, block))
        frequency = labels[:self.n].mean(0).clamp_min(1e-6)
        self.frequency = frequency
        self.class_scale = (frequency / frequency.mean()).pow(-self.balance)
        rhs = labels.clone()
        rhs[:self.n].sub_(frequency)
        if self.device == "cuda":
            torch.cuda.empty_cache()
        for i in starts:
            end = min(n, i + block)
            row = torch.empty(end - i, end, device=self.device)
            for j in range(0, end, block):
                stop = min(j + block, end)
                k = self._gram_block(i, end, j, stop)
                if end > self.n:
                    k[self.n - i:].zero_()
                if stop > self.n:
                    k[:, self.n - j:].zero_()
                row[:, j:stop].copy_(k)
                del k
            diagonal = row[:, i:end]
            diagonal.diagonal().add_(self.ridge)
            for index, j in enumerate(starts):
                if j >= i:
                    break
                stop = min(j + block, n)
                previous = rows[index]
                current = row[:, j:stop]
                if j:
                    current.addmm_(row[:, :j], previous[:, :j].T, alpha=-1.0)
                solved = torch.linalg.solve_triangular(
                    previous[:, j:stop].T, current, upper=True, left=False
                )
                current.copy_(solved)
                del solved
            if i:
                diagonal.addmm_(row[:, :i], row[:, :i].T, alpha=-1.0)
            factor = torch.linalg.cholesky(diagonal)
            diagonal.copy_(factor)
            del factor
            if i:
                rhs[i:end].addmm_(row[:, :i], rhs[:i], alpha=-1.0)
            rhs[i:end].copy_(torch.linalg.solve_triangular(
                diagonal, rhs[i:end], upper=False
            ))
            rows.append(row)
        for index in range(len(starts) - 1, -1, -1):
            i = starts[index]
            end = min(n, i + block)
            row = rows[index]
            rhs[i:end].copy_(torch.linalg.solve_triangular(
                row[:, i:end].T, rhs[i:end], upper=True
            ))
            if i:
                rhs[:i].addmm_(row[:, :i].T, rhs[i:end], alpha=-1.0)
            rows[index] = None
        self.coef = rhs.contiguous()
        del rows
        if self.device == "cuda":
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._setup(seed)
        rng = np.random.default_rng(seed)
        self.n = len(X_train)
        self.padded_n = ((self.n + 127) // 128) * 128
        self.classes = int(np.max(y_train)) + 1
        order = rng.permutation(self.n)
        self._learn_dictionaries(X_train, rng)
        center_indices = rng.choice(
            self.n, min(3072, self.n), replace=False
        )
        self._learn_centers(X_train, center_indices)
        if self.device == "cuda":
            torch.cuda.empty_cache()
        self.features = [
            torch.empty(
                (self.padded_n, d), device=self.device, dtype=torch.int8
            ) for d in self.feature_sizes
        ]
        self.norms = [
            torch.empty(self.padded_n, device=self.device)
            for _ in self.feature_sizes
        ]
        for start in range(0, self.n, 64):
            end = min(start + 64, self.n)
            items = self._features(X_train[order[start:end]])
            q, norms = self._quantize(items)
            for g in range(len(q)):
                self.features[g][start:end].copy_(q[g])
                self.norms[g][start:end].copy_(norms[g])
            del items, q, norms
        if self.padded_n > self.n:
            for f, norm in zip(self.features, self.norms):
                f[self.n:].zero_()
                norm[self.n:].zero_()
        labels = torch.zeros(
            self.padded_n, self.classes, device=self.device
        )
        label_ids = torch.as_tensor(
            np.asarray(y_train)[order], device=self.device, dtype=torch.long
        )
        labels[:self.n].scatter_(1, label_ids[:, None], 1.0)
        if self.device == "cuda":
            torch.cuda.empty_cache()
        self._select(labels)
        self._solve(labels)
        return self

    def _predict_fixed(self, X):
        q, norms = self._quantize(self._features(X))
        scores = torch.zeros(
            self.inference_batch, self.classes, device=self.device
        )
        block = 8192
        for start in range(0, self.padded_n, block):
            stop = min(start + block, self.padded_n)
            s = torch.zeros(
                stop - start, self.inference_batch, device=self.device
            )
            for g, weight in enumerate(self.weights):
                sim = self._similarity(
                    self.features[g][start:stop], q[g],
                    self.norms[g][start:stop], norms[g]
                )
                s.add_(sim, alpha=weight)
            k = self._kernel(s, self.kernel_a, self.kernel_b)
            scores.addmm_(k.T, self.coef[start:stop])
        scores.add_(self.frequency)
        scores.mul_(self.class_scale)
        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        outputs = []
        b = self.inference_batch
        for start in range(0, n, b):
            end = min(start + b, n)
            count = end - start
            if count == b:
                batch = X[start:end]
            else:
                batch = np.zeros((b, 16000), dtype=np.int16)
                batch[:count] = X[start:end]
            prediction = self._predict_fixed(batch)
            outputs.append(prediction[:count])
        return torch.cat(outputs).cpu().numpy()
