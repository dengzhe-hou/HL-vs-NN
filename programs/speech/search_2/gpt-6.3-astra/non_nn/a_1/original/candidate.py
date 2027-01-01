import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x / x.square().sum(dim=dim, keepdim=True).clamp_min(1e-12).sqrt()


def _power(x, exponent):
    return x.sign() * x.abs().pow(exponent)


def _dct(n, k, device):
    a = torch.arange(k, device=device, dtype=torch.float32)
    b = torch.arange(n, device=device, dtype=torch.float32)
    m = torch.cos((math.pi / n) * a[:, None] * (b[None, :] + 0.5))
    m *= math.sqrt(2.0 / n)
    m[0] *= math.sqrt(0.5)
    return m


def _temporal_basis(width, order, device):
    d = _dct(width, order, device)
    w = torch.hann_window(width + 2, periodic=False, device=device)[1:-1]
    d = d * (0.35 + 0.65 * w)[None, :]
    d[1:] -= d[1:].sum(1, keepdim=True) * (d[:1] / d[0].sum())
    return _unit(d)


def _smooth_time(x, width):
    h = width // 2
    z = torch.cat(
        (
            x[..., :1].expand(*x.shape[:-1], h),
            x,
            x[..., -1:].expand(*x.shape[:-1], h),
        ),
        -1,
    )
    z = torch.cat((torch.zeros_like(z[..., :1]), z.cumsum(-1)), -1)
    return (z[..., width:] - z[..., :-width]) / width


def _temporal_transform(x, basis, stride=1):
    h = basis.shape[1] // 2
    z = torch.cat(
        (
            x[..., :1].expand(*x.shape[:-1], h),
            x,
            x[..., -1:].expand(*x.shape[:-1], h),
        ),
        -1,
    )
    return z.unfold(-1, basis.shape[1], stride) @ basis.T


def _sample_rows(raw, weights, count, rng):
    b, n, d = raw.shape
    random = torch.as_tensor(
        rng.random((b, n), dtype=np.float32), device=raw.device
    )
    keys = random.clamp_min(1e-8).log() / weights.clamp_min(1e-4)
    ids = keys.topk(min(count, n), 1).indices
    return raw.gather(1, ids[:, :, None].expand(-1, -1, d)).flatten(0, 1)


class _Acoustics:
    def __init__(self, device):
        self.device = device
        self.window = torch.hann_window(400, device=device)
        self.cepstrum = _dct(64, 32, device)
        self.time = torch.arange(100, dtype=torch.float32, device=device)
        self.absolute = (self.time + 0.5) / 100.0
        self.filters = {}
        self.warps = (1.0, 0.94, 1.06, 0.97, 1.03)

        hz = torch.arange(257, device=device, dtype=torch.float32) * 31.25
        low = math.log1p(35.0 / 700.0)
        high = math.log1p(7800.0 / 700.0)
        edges = 700.0 * (
            torch.linspace(low, high, 66, device=device).exp() - 1.0
        )

        for warp in self.warps:
            pivot = 4800.0
            warped = torch.where(
                edges <= pivot,
                edges * warp,
                pivot * warp
                + (edges - pivot) * (8000.0 - pivot * warp)
                / (8000.0 - pivot),
            )
            slopes = (
                (hz[None, :] - warped[:-1, None])
                / (warped[1:] - warped[:-1])[:, None]
            )
            f = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
            self.filters[warp] = f / f.sum(1, keepdim=True).clamp_min(1e-6)

    def spectrum(self, X):
        if isinstance(X, np.ndarray):
            X = np.ascontiguousarray(X)
        a = torch.as_tensor(X, device=self.device).float()
        a = a / a.abs().amax(1, keepdim=True).clamp_min(1.0)
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), 1)
        z = torch.stft(
            a,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        z = z[:, :, :100]
        return z.real.square() + z.imag.square()

    def analyze(self, power, warp=1.0):
        p = self.filters[warp] @ power
        p = p / p.amax((1, 2), keepdim=True).clamp_min(1e-10)
        logp = (p + 3e-7).log()

        floor = logp.kthvalue(16, dim=2, keepdim=True).values
        excess = (logp - floor - 0.65).clamp_min(0.0)
        excess = torch.minimum(excess, (logp + 11.5).clamp_min(0.0))

        energy = _smooth_time(excess.topk(14, dim=1).values.mean(1), 5)
        upper = energy.topk(10, dim=1).values.mean(1, keepdim=True)
        threshold = 0.19 * upper + 0.36
        activity = torch.sigmoid((energy - threshold) * 2.0)
        activity = _smooth_time(activity, 7)
        activity *= upper / (upper + 0.4)

        density = activity + 0.045
        total = density.sum(1, keepdim=True)
        center = (density * self.time).sum(1, keepdim=True) / total
        variance = (
            density * (self.time - center).square()
        ).sum(1, keepdim=True) / total
        radius = variance.sqrt().clamp(10.0, 29.0)
        linear = (self.time - center) / (3.8 * radius)
        cumulative = (density.cumsum(1) - 0.5 * density) / total - 0.5
        aligned = 0.5 + 0.55 * cumulative + 0.45 * linear
        position = (0.88 * aligned + 0.12 * self.absolute).clamp(-0.45, 1.45)

        weights = 0.13 + 0.87 * activity
        mean = (
            logp * weights[:, None, :]
        ).sum(2, keepdim=True) / weights.sum(1)[:, None, None]
        centered = logp - mean
        relative = logp - logp.mean((1, 2), keepdim=True)
        standard = 0.82 * centered + 0.18 * relative

        local_mean = _smooth_time(logp, 31)
        contrast = logp - 0.53 * local_mean - 0.47 * mean
        enhanced = 0.62 * contrast + 0.38 * (
            excess - excess.mean(2, keepdim=True)
        )

        broad = _smooth_time(p, 41)
        compressed = torch.log1p(
            4.0 * p / (broad + 0.000025).pow(0.78)
        )
        compressed_mean = (
            compressed * weights[:, None, :]
        ).sum(2, keepdim=True) / weights.sum(1)[:, None, None]
        compressed = compressed - 0.85 * compressed_mean
        compressed = compressed / (
            compressed.square().mean((1, 2), keepdim=True) + 0.035
        ).sqrt()

        sharp = torch.sigmoid(
            (energy - 0.27 * upper - 0.32) * 2.5
        )
        sharp = _smooth_time(sharp, 5)
        sharp *= upper / (upper + 0.5)
        density2 = 0.035 + 0.65 * sharp + 0.35 * (
            energy / (upper + 0.4)
        ).clamp(0.0, 1.25)
        total2 = density2.sum(1, keepdim=True)
        cumulative2 = (density2.cumsum(1) - 0.5 * density2) / total2
        aligned2 = (
            0.55 * cumulative2 + 0.35 * aligned + 0.10 * self.absolute
        ).clamp(-0.45, 1.45)

        return (
            standard,
            enhanced,
            position,
            weights,
            compressed,
            aligned2,
            0.09 + 0.91 * sharp,
        )


class _Whitening:
    def __init__(self, dimension, exponent):
        self.dimension = dimension
        self.exponent = exponent

    def fit(self, x):
        self.mean = x.mean(0)
        x = x - self.mean
        self.scale = x.square().mean(0).clamp_min(1e-6).sqrt()
        self.scale = self.scale.clamp_min(self.scale.mean() * 0.08)
        x = x / self.scale
        covariance = (x.T @ x) / max(1, len(x) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        v = values[-self.dimension:]
        v = v.clamp_min(v.mean().clamp_min(1e-5) * 0.02)
        self.projection = vectors[:, -self.dimension:] / v.pow(
            self.exponent
        )[None, :]
        return x @ self.projection

    def transform(self, x):
        return ((x - self.mean) / self.scale) @ self.projection


class _View:
    def __init__(self, frontend):
        self.frontend = frontend
        self.device = frontend.device
        self.warp_weights = (0.44, 0.16, 0.16, 0.12, 0.12)

    def encode_power(self, power):
        result = None
        for warp, weight in zip(self.frontend.warps, self.warp_weights):
            analysis = self.frontend.analyze(power, warp)
            f = self.encode_analysis(analysis)
            if result is None:
                result = f * weight
            else:
                result.add_(f, alpha=weight)
        return _unit(result)


class _FisherView(_View):
    def __init__(self, frontend, kind):
        super().__init__(frontend)
        self.kind = kind
        self.components = 80
        self.dimension = 40
        self.whitening = _Whitening(self.dimension, 0.45)
        self.warp_weights = (0.46, 0.17, 0.17, 0.10, 0.10)

        if kind == 0:
            self.basis = _temporal_basis(9, 4, self.device)
            self.ncep = 26
        else:
            self.basis = _temporal_basis(23, 6, self.device)
            self.ncep = 21

        self.centers = (
            torch.arange(5, device=self.device, dtype=torch.float32) + 0.5
        ) / 5.0
        self.size = 6 * 2 * self.components * self.dimension

    def descriptors(self, analysis):
        standard, enhanced, position, weights = analysis[:4]
        if self.kind == 0:
            x = standard
            auxiliary = self.frontend.cepstrum[:10] @ enhanced
        else:
            x = 0.72 * enhanced + 0.28 * standard
            auxiliary = self.frontend.cepstrum[:10] @ standard

        cep = self.frontend.cepstrum[:self.ncep] @ x
        z = _temporal_transform(cep, self.basis)
        z = z.permute(0, 2, 3, 1).contiguous().flatten(2)
        z = torch.cat((z, auxiliary.transpose(1, 2)), 2)
        return z, position, weights

    def _prepare_posterior(self):
        precision = self.var.reciprocal()
        self.linear = (self.mu * precision).T.contiguous()
        self.quadratic = (-0.5 * precision).T.contiguous()
        self.offset = self.pi.log() - 0.5 * (
            self.mu.square() * precision + self.var.log()
        ).sum(1)

    def posterior(self, z):
        score = z @ self.linear
        score.addmm_(z.square(), self.quadratic)
        score += self.offset
        return (score * 0.90).softmax(1)

    def learn(self, X, indices, rng):
        samples = []
        for start in range(0, len(indices), 128):
            ids = indices[start:start + 128]
            power = self.frontend.spectrum(X[ids])
            analysis = self.frontend.analyze(power)
            z, _, w = self.descriptors(analysis)
            samples.append(_sample_rows(z, w + 0.08, 64, rng))

        x = torch.cat(samples, 0)
        del samples
        z = self.whitening.fit(x).clamp(-6.0, 6.0)
        del x

        k = self.components
        ids = rng.choice(len(z), k, replace=len(z) < k)
        self.mu = z[ids].clone()
        overall = z.var(0, unbiased=False).clamp_min(0.04)
        self.var = overall[None, :].expand(k, -1).clone()
        self.pi = z.new_full((k,), 1.0 / k)

        for iteration in range(30):
            self._prepare_posterior()
            count = z.new_zeros(k)
            first = z.new_zeros(k, self.dimension)
            second = torch.zeros_like(first)

            for start in range(0, len(z), 32768):
                part = z[start:start + 32768]
                p = self.posterior(part)
                count += p.sum(0)
                first.addmm_(p.T, part)
                second.addmm_(p.T, part.square())

            count.clamp_min_(1e-4)
            mean = first / count[:, None]
            variance = second / count[:, None] - mean.square()
            shrinkage = 8.0 / (count[:, None] + 8.0)
            variance = (
                (1.0 - shrinkage) * variance
                + shrinkage * overall[None, :]
            )
            variance = torch.maximum(variance, 0.035 * overall[None, :])
            variance.clamp_min_(0.009)

            if iteration < 22:
                dead = count < max(2.0, len(z) * 0.00004)
                replacement = torch.as_tensor(
                    rng.integers(0, len(z), size=k),
                    dtype=torch.long,
                    device=self.device,
                )
                mean = torch.where(dead[:, None], z[replacement], mean)
                variance = torch.where(
                    dead[:, None], overall[None, :], variance
                )
                count = torch.where(
                    dead, count.new_full((), len(z) / (4.0 * k)), count
                )

            self.mu = mean
            self.var = variance
            self.pi = (count + 0.1) / (count.sum() + 0.1 * k)

        self._prepare_posterior()
        self.first_scale = (self.var * self.pi[:, None]).rsqrt()
        self.second_scale = (2.0 * self.pi[:, None]).rsqrt()

    def encode_analysis(self, analysis):
        raw, position, weight = self.descriptors(analysis)
        b, t, _ = raw.shape
        z = self.whitening.transform(raw).clamp(-6.0, 6.0)
        p = self.posterior(z.reshape(-1, self.dimension))
        p = p.reshape(b, t, self.components)

        if self.kind == 1:
            position = 0.78 * position + 0.22 * self.frontend.absolute

        distance = (position[:, :, None] - self.centers) / 0.137
        spatial = (-0.5 * distance.square()).exp()
        pooling = torch.cat((torch.ones_like(spatial[:, :, :1]), spatial), 2)
        pooling *= weight[:, :, None]
        pooling /= pooling.sum(1, keepdim=True).clamp_min(1e-6)

        weighted = p[:, None, :, :] * pooling.transpose(1, 2)[:, :, :, None]
        count = weighted.sum(2).unsqueeze(-1)
        weighted = weighted.transpose(2, 3)
        first = weighted @ z[:, None, :, :]
        second = weighted @ z.square()[:, None, :, :]

        fv1 = (first - count * self.mu) * self.first_scale
        fv2 = (
            (second - 2.0 * first * self.mu + count * self.mu.square())
            / self.var - count
        ) * self.second_scale

        fv = _power(torch.cat((fv1, 0.8 * fv2), 3), 0.48)
        norm = fv.square().sum(3, keepdim=True).clamp_min(1e-8)
        fv /= norm.pow(0.12)
        fv = _unit(fv.flatten(2))
        fv[:, 0] *= 1.32
        return _unit(fv.flatten(1))


class _SphericalDictionary:
    def __init__(self, dimension, clusters, exponent, temperature):
        self.dimension = dimension
        self.clusters = clusters
        self.temperature = temperature
        self.whitening = _Whitening(dimension, exponent)

    def fit(self, raw, rng):
        z = _unit(self.whitening.fit(raw))
        k = self.clusters
        ids = rng.choice(len(z), k, replace=len(z) < k)
        centers = z[ids].clone()
        batch = 16384 if k <= 768 else 8192

        for iteration in range(26):
            sums = torch.zeros_like(centers)
            counts = z.new_zeros(k)
            for start in range(0, len(z), batch):
                part = z[start:start + batch]
                similarities = part @ centers.T
                labels = similarities.argmax(1)
                sums.index_add_(0, labels, part)
                counts.index_add_(
                    0, labels, torch.ones_like(labels, dtype=z.dtype)
                )

            replacements = torch.as_tensor(
                rng.integers(0, len(z), size=k),
                device=z.device,
                dtype=torch.long,
            )
            centers = torch.where(
                (counts < 2.0)[:, None],
                z[replacements],
                _unit(sums),
            )

        for _ in range(3):
            sums = torch.zeros_like(centers)
            for start in range(0, len(z), batch):
                part = z[start:start + batch]
                similarities = part @ centers.T
                similarities *= self.temperature * 1.5
                memberships = similarities.softmax(1)
                sums.addmm_(memberships.T, part)
            centers = _unit(sums)

        self.centroids = centers.T.contiguous()

    def memberships(self, raw):
        z = _unit(self.whitening.transform(raw))
        z = z.reshape(-1, self.dimension)
        logits = z @ self.centroids
        logits *= self.temperature
        return logits.softmax(1)


class _PatchView(_View):
    def __init__(self, frontend, kind):
        super().__init__(frontend)
        self.kind = kind

        if kind == 0:
            self.freq_width = 16
            self.freq_order = 8
            self.time_width = 11
            self.time_order = 6
            self.dimension = 40
            self.temperature = 32.0
            self.clusters = 512
            self.bins = 8
            self.frequency_bins = 8
            self.time_sigma = 0.095
            self.freq_sigma = 0.092
            exponent = 0.28
        elif kind == 1:
            self.freq_width = 28
            self.freq_order = 12
            self.time_width = 23
            self.time_order = 8
            self.dimension = 64
            self.temperature = 42.0
            self.clusters = 512
            self.bins = 8
            self.frequency_bins = 8
            self.time_sigma = 0.111
            self.freq_sigma = 0.092
            exponent = 0.28
        else:
            self.freq_width = 40
            self.freq_order = 16
            self.time_width = 17
            self.time_order = 7
            self.dimension = 72
            self.temperature = 44.0
            self.clusters = 384
            self.bins = 8
            self.frequency_bins = 7
            self.time_sigma = 0.090
            self.freq_sigma = 0.108
            exponent = 0.34
            self.warp_weights = (0.38, 0.18, 0.18, 0.13, 0.13)

        self.dictionary = _SphericalDictionary(
            self.dimension, self.clusters, exponent, self.temperature
        )
        self.time_basis = _temporal_basis(
            self.time_width, self.time_order, self.device
        )
        self.freq_basis = _dct(
            self.freq_width, self.freq_order, self.device
        )
        fw = torch.hann_window(
            self.freq_width + 2, periodic=False, device=self.device
        )[1:-1]
        self.freq_basis = _unit(self.freq_basis * (0.45 + 0.55 * fw))

        location = (
            torch.arange(16, device=self.device, dtype=torch.float32) + 0.5
        ) / 16.0
        target = (
            torch.arange(
                self.frequency_bins, device=self.device, dtype=torch.float32
            ) + 0.5
        ) / self.frequency_bins
        fd = (location[:, None] - target[None, :]) / self.freq_sigma
        self.frequency_pool = (-0.5 * fd.square()).exp()
        self.frequency_pool /= self.frequency_pool.sum(0, keepdim=True)
        self.time_centers = (
            torch.arange(self.bins, device=self.device, dtype=torch.float32)
            + 0.5
        ) / self.bins
        self.size = self.bins * self.frequency_bins * self.clusters

        left = self.freq_width // 2 - 2
        indexes = torch.arange(
            -left, 64 + self.freq_width - 4 - left, device=self.device
        )
        indexes = torch.where(indexes < 0, -indexes - 1, indexes)
        indexes = torch.where(indexes >= 64, 127 - indexes, indexes)
        self.frequency_index = indexes.long()

    def descriptors(self, analysis):
        standard, enhanced, position, weights, compressed, aligned, sharp = analysis
        if self.kind == 0:
            x = 0.72 * standard + 0.28 * enhanced
        elif self.kind == 1:
            x = 0.23 * standard + 0.77 * enhanced
        else:
            x = 0.32 * standard + 0.35 * enhanced + 0.75 * compressed
            position = aligned
            weights = 0.35 * weights + 0.65 * sharp

        t = _temporal_transform(x, self.time_basis, 2)
        t = t.index_select(1, self.frequency_index)
        patches = t.unfold(1, self.freq_width, 4)
        coeff = patches @ self.freq_basis.T
        coeff = coeff.permute(0, 2, 1, 3, 4).contiguous().flatten(3)
        coeff[..., 0] *= 0.35
        coeff /= (coeff.square().mean(3, keepdim=True) + 0.35).sqrt()
        return coeff, position[:, ::2], weights[:, ::2]

    def learn(self, X, indices, rng):
        samples = []
        for start in range(0, len(indices), 64):
            ids = indices[start:start + 64]
            power = self.frontend.spectrum(X[ids])
            raw, _, w = self.descriptors(self.frontend.analyze(power))
            b, t, f, d = raw.shape
            probabilities = (w[:, :, None] + 0.15).expand(-1, -1, f)
            samples.append(
                _sample_rows(
                    raw.reshape(b, t * f, d),
                    probabilities.reshape(b, t * f),
                    80,
                    rng,
                )
            )
        x = torch.cat(samples)
        del samples
        self.dictionary.fit(x, rng)

    def encode_analysis(self, analysis):
        raw, position, weights = self.descriptors(analysis)
        b, t, f, d = raw.shape
        membership = self.dictionary.memberships(raw)
        membership = membership.reshape(b, t, f * self.clusters)

        if self.kind == 1:
            position = (
                0.78 * position + 0.22 * self.frontend.absolute[::2]
            )

        distance = (
            position[:, :, None] - self.time_centers[None, None, :]
        ) / self.time_sigma
        temporal = (-0.5 * distance.square()).exp()
        temporal *= weights[:, :, None]
        temporal /= temporal.sum(1, keepdim=True).clamp_min(1e-6)

        histogram = temporal.transpose(1, 2) @ membership
        histogram = histogram.reshape(b * self.bins, f, self.clusters)
        histogram = self.frequency_pool.T @ histogram
        histogram = histogram.reshape(
            b, self.bins, self.frequency_bins, self.clusters
        )
        histogram = (histogram + 1e-9).pow(
            0.44 if self.kind != 2 else 0.40
        )
        return _unit(_unit(histogram).flatten(1))


class _SegmentView(_View):
    def __init__(self, frontend):
        super().__init__(frontend)
        self.short_basis = _temporal_basis(11, 4, self.device)
        self.long_basis = _temporal_basis(31, 6, self.device)
        self.clusters = 2048
        self.dimension = 80
        self.bins = 9
        self.size = (self.bins + 1) * self.clusters
        self.dictionary = _SphericalDictionary(
            self.dimension, self.clusters, 0.32, 39.0
        )
        self.centers = (
            torch.arange(self.bins, device=self.device, dtype=torch.float32)
            + 0.5
        ) / self.bins
        self.warp_weights = (0.38, 0.16, 0.16, 0.15, 0.15)

    def descriptors(self, analysis):
        standard, enhanced, position, weights, compressed, aligned, sharp = analysis
        short = self.frontend.cepstrum[:24] @ (
            0.66 * standard + 0.34 * enhanced
        )
        long = self.frontend.cepstrum[:17] @ (
            0.28 * standard + 0.55 * enhanced + 0.40 * compressed
        )
        a = _temporal_transform(short, self.short_basis)
        b = _temporal_transform(long, self.long_basis)
        a = a.permute(0, 2, 3, 1).contiguous().flatten(2)
        b = b.permute(0, 2, 3, 1).contiguous().flatten(2)
        c = (self.frontend.cepstrum[:16] @ compressed).transpose(1, 2)
        raw = torch.cat((a, b, c), 2)
        position = 0.40 * position + 0.60 * aligned
        weights = 0.50 * weights + 0.50 * sharp
        return raw, position, weights

    def learn(self, X, indices, rng):
        samples = []
        for start in range(0, len(indices), 96):
            ids = indices[start:start + 96]
            power = self.frontend.spectrum(X[ids])
            raw, _, weights = self.descriptors(
                self.frontend.analyze(power)
            )
            samples.append(_sample_rows(raw, weights + 0.04, 64, rng))
        x = torch.cat(samples)
        del samples
        self.dictionary.fit(x, rng)

    def encode_analysis(self, analysis):
        raw, position, weights = self.descriptors(analysis)
        membership = self.dictionary.memberships(raw)
        membership = membership.reshape(len(raw), raw.shape[1], self.clusters)
        distance = (position[:, :, None] - self.centers) / 0.090
        spatial = (-0.5 * distance.square()).exp()
        temporal = torch.cat(
            (torch.ones_like(spatial[:, :, :1]), spatial), 2
        )
        temporal *= weights[:, :, None]
        temporal /= temporal.sum(1, keepdim=True).clamp_min(1e-6)
        histogram = temporal.transpose(1, 2) @ membership
        histogram = _unit((histogram + 1e-10).pow(0.39))
        histogram[:, 0] *= 1.45
        return _unit(histogram.flatten(1))


class _PackedFeatures:
    def __init__(self, n, dimension, device):
        self.device = device
        self.data = torch.empty(
            (n, dimension), dtype=torch.int8, device=device
        )
        self.scale = torch.empty(
            (n, 1), dtype=torch.float32, device=device
        )
        self.dtype = (
            torch.float16 if device.type == "cuda" else torch.float32
        )

    def store(self, start, x):
        scale = x.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127.0
        q = (x / scale).round().clamp_(-127, 127)
        self.data[start:start + len(x)].copy_(q)
        self.scale[start:start + len(x)].copy_(scale)

    def normalize(self, center):
        for start in range(0, len(self.data), 512):
            end = min(start + 512, len(self.data))
            x = self.data[start:end].float() * self.scale[start:end]
            x -= center
            scale = x.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127.0
            q = (x / scale).round().clamp_(-127, 127)
            self.data[start:end].copy_(q)
            self.scale[start:end].copy_(
                q.square().sum(1, keepdim=True).clamp_min(1.0).rsqrt()
            )

    def rows(self, start, end):
        x = self.data[start:end].to(self.dtype)
        x.mul_(self.scale[start:end].to(self.dtype))
        return x

    def expand(self):
        result = torch.empty(
            self.data.shape, dtype=self.dtype, device=self.device
        )
        for start in range(0, len(self.data), 1024):
            end = min(start + 1024, len(self.data))
            result[start:end].copy_(self.rows(start, end))
        return result


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def _empty_cache(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _train_features(self, view, X, order):
        n = len(order)
        encoded = _PackedFeatures(n, view.size, self.device)
        if isinstance(view, _PatchView):
            batch = 96
        elif isinstance(view, _SegmentView):
            batch = 128
        else:
            batch = 160

        if self.device.type == "cpu":
            batch = 12

        total = torch.zeros(view.size, device=self.device)
        for start in range(0, n, batch):
            ids = order[start:start + batch]
            power = self.frontend.spectrum(X[ids])
            f = view.encode_power(power)
            total += f.sum(0)
            encoded.store(start, f)

        view.center = total / n
        encoded.normalize(view.center)
        return encoded

    def _dot(self, a, b):
        if a.dtype == torch.float16 and self.device.type == "cuda":
            return torch.mm(a, b.T, out_dtype=torch.float32)
        return a @ b.T

    def _kernel(self, similarities, weights, quadratic, cubic, separate):
        combined = similarities[0] * weights[0]
        for j in range(1, len(similarities)):
            combined.add_(similarities[j], alpha=weights[j])

        if quadratic == 0.0 and cubic == 0.0:
            return combined

        result = combined * (
            1.0 + (1.0 - separate) * combined
            * (quadratic + cubic * combined)
        )
        if separate > 0.0:
            for j, s in enumerate(similarities):
                result.add_(
                    s.square() * (quadratic + cubic * s),
                    alpha=separate * weights[j],
                )
        return result

    def _validation_grams(self, data, train_size, valid_size):
        grams = []
        total = train_size + valid_size
        for features in data:
            train = features.rows(0, train_size)
            g = torch.empty(
                (total, train_size),
                device=self.device,
                dtype=torch.float32,
            )
            for start in range(0, total, 2048):
                end = min(start + 2048, total)
                if end <= train_size:
                    rows = train[start:end]
                else:
                    rows = features.rows(start, end)
                g[start:end] = self._dot(rows, train)
                del rows
            grams.append(g)
            del train
        return grams

    def _criterion(self, scores, labels):
        row = torch.arange(len(scores), device=self.device)
        true_score = scores[row, labels]
        correct = (scores.argmax(1) == labels).float().mean()
        losses = []
        for temperature in (6.0, 9.0, 13.0, 19.0, 28.0, 41.0, 60.0, 88.0):
            losses.append(
                (
                    torch.logsumexp(scores * temperature, 1)
                    - true_score * temperature
                ).mean()
            )
        return 1.0 - correct + 0.10 * torch.stack(losses).min()

    def _choose_kernel(self, data, labels):
        n = len(labels)
        balanced = (0.215, 0.175, 0.190, 0.170, 0.125, 0.125)
        default = (balanced, 0.85, 0.35, 0.30, 0.12)
        if n < 1200:
            self.svm_weight = 0.45
            self.svm_scale = 0.60
            self.prior_power = 0.0
            return default

        if self.device.type == "cuda":
            train_size = min(16384, int(n * 0.77))
            valid_size = min(4096, n - train_size)
        else:
            train_size = min(2000, int(n * 0.77))
            valid_size = min(500, n - train_size)

        train_labels = labels[:train_size]
        valid_labels = labels[
            train_size:train_size + valid_size
        ].argmax(1)
        prior = train_labels.mean(0)
        target = train_labels - prior
        grams = self._validation_grams(data, train_size, valid_size)

        best_score = float("inf")
        best = default

        def evaluate(weights, q, c, separate, regularizers):
            nonlocal best_score, best
            matrix = self._kernel(grams, weights, q, c, separate)
            training = matrix[:train_size]
            validation = matrix[train_size:]
            training.diagonal().fill_(1.0 + q + c)

            for lam in regularizers:
                a = training.clone()
                a.diagonal().add_(lam)
                factor, info = torch.linalg.cholesky_ex(
                    a, check_errors=False
                )
                del a
                if int(info.item()) != 0:
                    del factor
                    continue
                coef = torch.cholesky_solve(target, factor)
                del factor
                scores = validation @ coef + prior
                criterion = float(self._criterion(scores, valid_labels).item())
                if criterion < best_score:
                    best_score = criterion
                    best = (weights, q, c, separate, lam)

        for q, c, separate in (
            (0.0, 0.0, 0.0),
            (0.25, 0.0, 0.20),
            (0.65, 0.15, 0.25),
            (1.0, 0.50, 0.35),
            (1.8, 1.4, 0.35),
            (2.5, 3.0, 0.65),
        ):
            evaluate(balanced, q, c, separate, (0.035, 0.30))

        _, q, c, separate, lam = best
        for weights in (
            (0.29, 0.24, 0.14, 0.12, 0.09, 0.12),
            (0.14, 0.12, 0.25, 0.22, 0.17, 0.10),
            (0.26, 0.10, 0.26, 0.11, 0.14, 0.13),
            (0.12, 0.24, 0.12, 0.24, 0.14, 0.14),
            (0.16, 0.14, 0.16, 0.15, 0.16, 0.23),
            (0.17, 0.14, 0.17, 0.15, 0.24, 0.13),
            (0.24, 0.20, 0.22, 0.19, 0.075, 0.075),
        ):
            evaluate(weights, q, c, separate, (lam,))

        weights, q, c, separate, lam = best
        evaluate(weights, q, c, separate, (0.010, 0.10, 0.65))
        if q > 0:
            evaluate(weights, q, c, 0.0, (best[-1],))
            evaluate(weights, q, c, 0.75, (best[-1],))

        weights, q, c, separate, lam = best
        matrix = self._kernel(grams, weights, q, c, separate)
        del grams
        self._empty_cache()

        training = matrix[:train_size]
        training.diagonal().fill_(1.0 + q + c + lam)
        validation = matrix[train_size:]
        factor = torch.linalg.cholesky(training)
        ridge = validation @ torch.cholesky_solve(target, factor) + prior
        del factor

        panels = []
        for left in range(0, train_size, self.block):
            right = min(left + self.block, train_size)
            panels.append(training[left:, left:right].contiguous())

        svm_coef = self._svm_solve(
            panels, train_labels, lam, 1.0 + q + c, 22
        )
        svm = validation @ svm_coef
        del panels, svm_coef

        ridge_spread = (ridge - ridge.mean(1, keepdim=True)).square().mean()
        svm_spread = (svm - svm.mean(1, keepdim=True)).square().mean()
        ratio = float(
            (ridge_spread / svm_spread.clamp_min(1e-10)).sqrt().item()
        )
        ratio = min(3.0, max(0.08, ratio))
        self.svm_scale = ratio

        best_loss = float("inf")
        best_weight = 0.0
        best_power = 0.0
        prior_ratio = (
            prior.clamp_min(1.0 / train_size) * labels.shape[1]
        )
        for weight in (0.0, 0.20, 0.40, 0.60, 0.80, 1.0):
            combined = (1.0 - weight) * ridge + weight * ratio * svm
            for exponent in (0.0, 0.06, 0.12, 0.20):
                adjusted = combined * prior_ratio.pow(-exponent)[None, :]
                loss = float(self._criterion(adjusted, valid_labels).item())
                if loss < best_loss:
                    best_loss = loss
                    best_weight = weight
                    best_power = exponent

        self.svm_weight = best_weight
        self.prior_power = best_power
        return best

    def _build_panels(self, data):
        n = len(data[0].data)
        block = self.block
        weights, q, c, separate, lam = self.kernel_parameters
        panels = []

        for left in range(0, n, block):
            right = min(left + block, n)
            panel = torch.empty(
                (n - left, right - left),
                device=self.device,
                dtype=torch.float32,
            )
            references = [x.rows(left, right) for x in data]

            for bottom in range(left, n, block):
                top = min(bottom + block, n)
                similarities = []
                for j, x in enumerate(data):
                    if bottom == left:
                        rows = references[j]
                    else:
                        rows = x.rows(bottom, top)
                    similarities.append(self._dot(rows, references[j]))
                    del rows
                entry = self._kernel(similarities, weights, q, c, separate)
                panel[bottom - left:top - left].copy_(entry)
                del similarities, entry

            del references
            panel[:right - left].diagonal().fill_(1.0 + q + c + lam)
            panels.append(panel)
        return panels

    def _solve_panels(self, panels, target):
        n = len(target)
        block = self.block
        rhs = target.clone()

        for i, panel in enumerate(panels):
            left = i * block
            width = panel.shape[1]
            right = left + width
            diagonal = panel[:width]
            factor, info = torch.linalg.cholesky_ex(
                diagonal, check_errors=False
            )
            if int(info.item()) != 0:
                raise RuntimeError("Kernel matrix factorization failed")
            diagonal.copy_(factor)
            del factor

            rhs[left:right] = torch.linalg.solve_triangular(
                diagonal, rhs[left:right], upper=False
            )

            for start in range(width, len(panel), block):
                end = min(start + block, len(panel))
                section = panel[start:end]
                section.copy_(
                    torch.linalg.solve_triangular(
                        diagonal, section.T, upper=False
                    ).T
                )

            if right < n:
                rhs[right:].addmm_(
                    panel[width:], rhs[left:right], alpha=-1.0
                )

            for j in range(i + 1, len(panels)):
                destination = panels[j]
                offset = (j - i) * block
                side = panel[offset:offset + destination.shape[1]]
                for start in range(0, len(destination), block * 2):
                    end = min(start + block * 2, len(destination))
                    destination[start:end].addmm_(
                        panel[offset + start:offset + end],
                        side.T,
                        alpha=-1.0,
                    )

        for i in range(len(panels) - 1, -1, -1):
            panel = panels[i]
            left = i * block
            width = panel.shape[1]
            right = left + width
            if right < n:
                rhs[left:right].addmm_(
                    panel[width:].T, rhs[right:], alpha=-1.0
                )
            rhs[left:right] = torch.linalg.solve_triangular(
                panel[:width].T, rhs[left:right], upper=True
            )
            panels[i] = None

        return rhs

    def _svm_project(self, z, true_ids, denominator):
        true_value = z.gather(1, true_ids)
        other = z.scatter(1, true_ids, float("inf"))
        sorted_other = other.sort(1).values[:, :-1]
        cumulative = sorted_other.cumsum(1)
        candidates = (true_value + cumulative) / denominator
        threshold = torch.minimum(
            true_value, candidates.amin(1, keepdim=True)
        )
        result = (other - threshold).clamp_max_(0.0)
        result.scatter_(1, true_ids, -result.sum(1, keepdim=True))
        return result

    def _svm_steps(self, panels, coordinate_block, shift, diagonal):
        steps = []
        for panel in panels:
            width = panel.shape[1]
            parts = []
            for start in range(0, width, coordinate_block):
                end = min(start + coordinate_block, width)
                d = panel[start:end, start:end]
                if len(d) == coordinate_block:
                    parts.append(d)
                else:
                    padded = d.new_zeros((coordinate_block, coordinate_block))
                    padded[:len(d), :len(d)] = d
                    parts.append(padded)

            matrices = torch.stack(parts)
            matrices.diagonal(dim1=1, dim2=2).add_(shift)
            size = matrices.shape[1]
            initial = torch.arange(
                size, dtype=torch.float32, device=self.device
            )
            vectors = torch.stack(
                (
                    torch.ones_like(initial),
                    torch.sin(initial * 1.719 + 0.7),
                    torch.cos(initial * 0.813 + 0.3),
                    torch.sin(initial * 0.177 + 1.8),
                ), 1
            )
            vectors = vectors[None, :, :].expand(len(matrices), -1, -1)
            for _ in range(16):
                vectors = _unit(matrices @ vectors, dim=1)
            eigen = (vectors * (matrices @ vectors)).sum(1).amax(1)
            relaxation = (
                1.25 * diagonal / eigen.clamp_min(diagonal)
            ).clamp_max(1.0)
            steps.append(relaxation)
        return steps

    def _svm_solve(self, panels, labels, ridge, base_diagonal, sweeps):
        n, classes = labels.shape
        if classes == 1:
            return torch.zeros_like(labels)

        block = self.block
        coordinate_block = 128
        alpha = torch.zeros_like(labels)
        true_ids = labels.argmax(1, keepdim=True)
        denominator = torch.arange(
            2, classes + 1, dtype=torch.float32, device=self.device
        )[None, :]

        svm_ridge = 0.055 * base_diagonal
        shift = svm_ridge - ridge
        diagonal = base_diagonal + svm_ridge
        steps = self._svm_steps(
            panels, coordinate_block, shift, diagonal
        )

        for sweep in range(sweeps):
            if sweep % 2 == 0:
                sequence = range(len(panels))
            else:
                sequence = range(len(panels) - 1, -1, -1)

            for i in sequence:
                left = i * block
                panel = panels[i]
                width = panel.shape[1]
                right = left + width
                local = panel[:width]
                a = alpha[left:right]
                scores = local @ a

                if right < n:
                    scores.addmm_(panel[width:].T, alpha[right:])

                for j in range(i):
                    offset = left - j * block
                    section = panels[j][offset:offset + width]
                    scores.addmm_(
                        section, alpha[j * block:j * block + section.shape[1]]
                    )

                count = (width + coordinate_block - 1) // coordinate_block
                if sweep % 2 == 0:
                    chunks = range(count)
                else:
                    chunks = range(count - 1, -1, -1)

                for k in chunks:
                    start = k * coordinate_block
                    end = min(start + coordinate_block, width)
                    old = a[start:end]
                    z = old + (
                        labels[left + start:left + end]
                        - scores[start:end] - shift * old
                    ) / diagonal
                    candidate = self._svm_project(
                        z, true_ids[left + start:left + end], denominator
                    )
                    delta = (candidate - old) * steps[i][k]
                    old.add_(delta)
                    scores.addmm_(local[:, start:end], delta)

        return alpha

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        rng = np.random.default_rng(seed)
        n = len(y_train)
        order = rng.permutation(n)
        labels_numpy = np.asarray(y_train, dtype=np.int64)
        self.classes = int(labels_numpy.max()) + 1
        class_ids = torch.as_tensor(
            labels_numpy[order], dtype=torch.long, device=self.device
        )
        labels = torch.eye(
            self.classes, dtype=torch.float32, device=self.device
        )[class_ids]

        self.frontend = _Acoustics(self.device)
        self.views = [
            _FisherView(self.frontend, 0),
            _FisherView(self.frontend, 1),
            _PatchView(self.frontend, 0),
            _PatchView(self.frontend, 1),
            _PatchView(self.frontend, 2),
            _SegmentView(self.frontend),
        ]
        self.block = 3072 if self.device.type == "cuda" else 512
        learning_indices = rng.choice(
            n, min(n, 6144), replace=False
        )
        packed = []

        for view in self.views:
            view.learn(X_train, learning_indices, rng)
            self._empty_cache()
            packed.append(self._train_features(view, X_train, order))
            self._empty_cache()

        self.kernel_parameters = self._choose_kernel(packed, labels)
        self._empty_cache()

        self.prior = labels.mean(0)
        self.class_scale = (
            self.prior.clamp_min(1.0 / n) * self.classes
        ).pow(-self.prior_power)
        target = labels - self.prior
        panels = self._build_panels(packed)
        self._empty_cache()

        weights, q, c, separate, lam = self.kernel_parameters
        if self.svm_weight > 0.0:
            svm = self._svm_solve(
                panels, labels, lam, 1.0 + q + c, 32
            )
        else:
            svm = torch.zeros_like(labels)

        if self.svm_weight < 1.0:
            ridge = self._solve_panels(panels, target)
        else:
            ridge = torch.zeros_like(labels)

        del panels
        self.coef = (
            (1.0 - self.svm_weight) * ridge
            + self.svm_weight * self.svm_scale * svm
        )
        self.bias = (1.0 - self.svm_weight) * self.prior
        del ridge, svm, target, labels
        self._empty_cache()

        self.training_features = []
        for j in range(len(packed)):
            self.training_features.append(packed[j].expand())
            packed[j] = None
            self._empty_cache()

        self.predict_batch = 16 if self.device.type == "cuda" else 1
        return self

    def _predict_fixed(self, X):
        power = self.frontend.spectrum(X)
        accumulated = [None] * len(self.views)

        for k, warp in enumerate(self.frontend.warps):
            analysis = self.frontend.analyze(power, warp)
            for j, view in enumerate(self.views):
                f = view.encode_analysis(analysis)
                weight = view.warp_weights[k]
                if accumulated[j] is None:
                    accumulated[j] = f * weight
                else:
                    accumulated[j].add_(f, alpha=weight)

        features = []
        for j, view in enumerate(self.views):
            raw = _unit(accumulated[j])
            features.append(
                _unit(raw - view.center).to(self.training_features[j].dtype)
            )

        weights, q, c, separate, _ = self.kernel_parameters
        scores = self.bias[None, :].expand(len(X), -1).clone()
        n = len(self.coef)

        for start in range(0, n, 16384):
            end = min(start + 16384, n)
            similarities = [
                self._dot(test, train[start:end])
                for test, train in zip(features, self.training_features)
            ]
            kernel = self._kernel(
                similarities, weights, q, c, separate
            )
            scores.addmm_(kernel, self.coef[start:end])

        return (scores * self.class_scale).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        batch = self.predict_batch
        predictions = []
        for start in range(0, n, batch):
            end = min(n, start + batch)
            part = X[start:end]
            count = end - start
            if count != batch:
                if isinstance(part, np.ndarray):
                    padded = np.zeros((batch, 16000), dtype=part.dtype)
                    padded[:count] = part
                else:
                    padded = torch.zeros(
                        (batch, 16000),
                        dtype=part.dtype,
                        device=part.device,
                    )
                    padded[:count] = part
                part = padded
            predictions.append(self._predict_fixed(part)[:count])

        return torch.cat(predictions).cpu().numpy()
