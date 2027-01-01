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
        dim=-1,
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


def _sample_rows(raw, probabilities, count, rng):
    b, n, d = raw.shape
    random_scores = torch.as_tensor(
        rng.random((b, n), dtype=np.float32), device=raw.device
    )
    keys = random_scores.clamp_min(1e-8).log() / probabilities
    selected = keys.topk(min(n, count), 1).indices
    return raw.gather(
        1, selected[:, :, None].expand(-1, -1, d)
    ).flatten(0, 1)


def _spherical_dictionary(z, k, temperature, rng, iterations):
    device = z.device
    ids = torch.as_tensor(
        rng.choice(len(z), k, replace=len(z) < k),
        device=device,
        dtype=torch.long,
    )
    centers = z.index_select(0, ids).clone()
    chunk = 16384 if k <= 1024 else 8192

    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = z.new_zeros(k)
        for start in range(0, len(z), chunk):
            part = z[start:start + chunk]
            similarity = part @ centers.T
            labels = similarity.argmax(1)
            del similarity
            sums.index_add_(0, labels, part)
            counts.index_add_(0, labels, part.new_ones(len(part)))

        replacements = torch.as_tensor(
            rng.integers(0, len(z), size=k),
            dtype=torch.long,
            device=device,
        )
        centers = torch.where(
            (counts < 2.0)[:, None],
            z.index_select(0, replacements),
            _unit(sums),
        )

    for _ in range(3):
        sums = torch.zeros_like(centers)
        for start in range(0, len(z), chunk):
            part = z[start:start + chunk]
            similarity = part @ centers.T
            similarity.mul_(temperature * 1.5)
            memberships = similarity.softmax(1)
            del similarity
            sums.addmm_(memberships.T, part)
            del memberships
        centers = _unit(sums)

    return centers.T.contiguous()


class _Acoustics:
    def __init__(self, device):
        self.device = device
        self.window = torch.hann_window(400, device=device)
        self.cepstrum = _dct(64, 36, device)
        self.time = torch.arange(100, device=device, dtype=torch.float32)
        self.absolute = (self.time + 0.5) / 100.0
        self.filters = {}

        hz = torch.arange(257, device=device, dtype=torch.float32) * 31.25
        low = math.log1p(35.0 / 700.0)
        high = math.log1p(7800.0 / 700.0)
        edges = 700.0 * (
            torch.linspace(low, high, 66, device=device).exp() - 1.0
        )

        for warp in (1.0, 0.94, 1.06, 0.97, 1.03, 0.92, 1.08):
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
        return z.real[:, :, :100].square() + z.imag[:, :, :100].square()

    def analyze(self, power, warp=1.0):
        p = self.filters[warp] @ power
        peak = p.amax((1, 2), keepdim=True).clamp_min(1e-10)
        p = p / peak
        logp = (p + 3e-7).log()

        floor = logp.kthvalue(16, dim=2, keepdim=True).values
        excess = (logp - floor - 0.65).clamp_min(0.0)
        excess = torch.minimum(excess, (logp + 11.5).clamp_min(0.0))

        energy = excess.topk(14, dim=1).values.mean(1)
        energy = _smooth_time(energy, 5)
        upper = energy.topk(10, dim=1).values.mean(1, keepdim=True)
        threshold = 0.19 * upper + 0.36
        activity = torch.sigmoid((energy - threshold) * 2.0)
        activity = _smooth_time(activity, 7)
        activity = activity * (upper / (upper + 0.4))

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
        position = (0.88 * aligned + 0.12 * self.absolute).clamp(
            -0.45, 1.45
        )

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

        return standard, enhanced, position, weights


class _Whitening:
    def __init__(self, dimension, exponent):
        self.dimension = dimension
        self.exponent = exponent

    def fit(self, x):
        self.mean = x.mean(0)
        x = x - self.mean
        scale = x.square().mean(0).clamp_min(1e-6).sqrt()
        self.scale = scale.clamp_min(scale.mean() * 0.08)
        x = x / self.scale
        covariance = (x.T @ x) / max(1, len(x) - 1)
        covariance = (covariance + covariance.T) * 0.5
        eigenvalues, vectors = torch.linalg.eigh(covariance)
        v = eigenvalues[-self.dimension:]
        v = v.clamp_min(v.mean().clamp_min(1e-5) * 0.02)
        self.projection = (
            vectors[:, -self.dimension:] / v.pow(self.exponent)[None, :]
        ).contiguous()
        return x @ self.projection

    def transform(self, x):
        return ((x - self.mean) / self.scale) @ self.projection


class _View:
    warps = (
        (1.0, 0.44),
        (0.94, 0.17),
        (1.06, 0.17),
        (0.97, 0.11),
        (1.03, 0.11),
    )

    def encode_power(self, power):
        result = None
        for warp, weight in self.warps:
            analysis = self.frontend.analyze(power, warp)
            f = self.encode_analysis(analysis)
            if result is None:
                result = f * weight
            else:
                result.add_(f, alpha=weight)
        return _unit(result)


class _FisherView(_View):
    def __init__(self, frontend, kind):
        self.frontend = frontend
        self.device = frontend.device
        self.kind = kind
        self.components = 80
        self.dimension = 40
        self.whitening = _Whitening(self.dimension, 0.45)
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
        self.batch = 160

    def descriptors(self, analysis):
        standard, enhanced, position, weights = analysis
        if self.kind == 0:
            x = standard
            auxiliary = self.frontend.cepstrum[:10] @ enhanced
        else:
            x = 0.72 * enhanced + 0.28 * standard
            auxiliary = self.frontend.cepstrum[:10] @ standard

        cep = self.frontend.cepstrum[:self.ncep] @ x
        z = _temporal_transform(cep, self.basis)
        z = z.permute(0, 2, 3, 1).contiguous().flatten(2)
        z = torch.cat((z, auxiliary.transpose(1, 2)), dim=2)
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
        return score.mul_(0.90).softmax(1)

    def learn(self, X, indices, rng):
        samples = []
        for start in range(0, len(indices), 128):
            ids = indices[start:start + 128]
            power = self.frontend.spectrum(X[ids])
            z, _, w = self.descriptors(self.frontend.analyze(power))
            samples.append(_sample_rows(z, w + 0.08, 64, rng))

        x = torch.cat(samples, 0)
        del samples
        z = self.whitening.fit(x).clamp(-6.0, 6.0)
        del x

        k = self.components
        ids = torch.as_tensor(
            rng.choice(len(z), k, replace=len(z) < k),
            device=self.device,
            dtype=torch.long,
        )
        self.mu = z.index_select(0, ids).clone()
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

            count = count.clamp_min(1e-4)
            mean = first / count[:, None]
            variance = second / count[:, None] - mean.square()
            shrinkage = 8.0 / (count[:, None] + 8.0)
            variance = (
                (1.0 - shrinkage) * variance
                + shrinkage * overall[None, :]
            )
            variance = torch.maximum(variance, 0.035 * overall[None, :])
            variance = variance.clamp_min(0.009)

            if iteration < 22:
                dead = count < max(2.0, len(z) * 0.00004)
                replacement = torch.as_tensor(
                    rng.integers(0, len(z), size=k),
                    dtype=torch.long,
                    device=self.device,
                )
                mean = torch.where(
                    dead[:, None], z.index_select(0, replacement), mean
                )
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
        pooling = pooling * weight[:, :, None]
        pooling = pooling / pooling.sum(1, keepdim=True).clamp_min(1e-6)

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
        fv = fv / norm.pow(0.12)
        fv = _unit(fv.flatten(2))
        fv[:, 0] *= 1.32
        return _unit(fv.flatten(1))


class _PatchView(_View):
    def __init__(self, frontend, kind):
        self.frontend = frontend
        self.device = frontend.device
        self.kind = kind
        self.clusters = 448
        self.bins = 8
        self.frequency_bins = 8
        self.batch = 96

        if kind == 0:
            self.freq_width = 16
            self.freq_order = 8
            self.time_width = 11
            self.time_order = 6
            self.dimension = 40
            self.temperature = 32.0
        else:
            self.freq_width = 28
            self.freq_order = 12
            self.time_width = 23
            self.time_order = 8
            self.dimension = 64
            self.temperature = 42.0

        self.whitening = _Whitening(self.dimension, 0.28)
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

        frequency_centers = (
            torch.arange(16, device=self.device, dtype=torch.float32) + 0.5
        ) / 16.0
        target = (
            torch.arange(8, device=self.device, dtype=torch.float32) + 0.5
        ) / 8.0
        fd = (frequency_centers[:, None] - target[None, :]) / 0.092
        self.frequency_pool = (-0.5 * fd.square()).exp()
        self.frequency_pool /= self.frequency_pool.sum(0, keepdim=True)
        self.time_centers = target
        self.size = self.bins * self.frequency_bins * self.clusters

        left = self.freq_width // 2 - 2
        indexes = torch.arange(
            -left, 64 + self.freq_width - 4 - left,
            device=self.device,
        )
        indexes = torch.where(indexes < 0, -indexes - 1, indexes)
        indexes = torch.where(indexes >= 64, 127 - indexes, indexes)
        self.frequency_index = indexes.long()

    def descriptors(self, analysis):
        standard, enhanced, position, weights = analysis
        if self.kind == 0:
            x = 0.72 * standard + 0.28 * enhanced
        else:
            x = 0.23 * standard + 0.77 * enhanced

        t = _temporal_transform(x, self.time_basis, 2)
        t = t.index_select(1, self.frequency_index)
        patches = t.unfold(1, self.freq_width, 4)
        coeff = patches @ self.freq_basis.T
        coeff = coeff.permute(0, 2, 1, 3, 4).contiguous().flatten(3)
        coeff[..., 0] *= 0.35
        coeff = coeff / (
            coeff.square().mean(3, keepdim=True) + 0.35
        ).sqrt()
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
                    88,
                    rng,
                )
            )

        raw = torch.cat(samples, 0)
        del samples
        z = _unit(self.whitening.fit(raw))
        del raw
        self.centroids = _spherical_dictionary(
            z, self.clusters, self.temperature, rng, 26
        )

    def encode_analysis(self, analysis):
        raw, position, weights = self.descriptors(analysis)
        b, t, f, d = raw.shape
        z = _unit(self.whitening.transform(raw))
        logits = z.reshape(b * t * f, self.dimension) @ self.centroids
        logits.mul_(self.temperature)
        membership = logits.softmax(1).reshape(b, t, f * self.clusters)
        del logits, z, raw

        if self.kind == 1:
            position = 0.78 * position + 0.22 * self.frontend.absolute[::2]

        time_distance = (
            position[:, :, None] - self.time_centers
        ) / (0.095 if self.kind == 0 else 0.111)
        temporal = (-0.5 * time_distance.square()).exp()
        temporal *= weights[:, :, None]
        temporal /= temporal.sum(1, keepdim=True).clamp_min(1e-6)

        histogram = temporal.transpose(1, 2) @ membership
        histogram = histogram.reshape(b * self.bins, f, self.clusters)
        histogram = self.frequency_pool.T @ histogram
        histogram = histogram.reshape(
            b, self.bins, self.frequency_bins, self.clusters
        )
        histogram = _unit((histogram + 1e-9).pow(0.44))
        return _unit(histogram.flatten(1))


class _ContextView(_View):
    warps = (
        (1.0, 0.38),
        (0.94, 0.16),
        (1.06, 0.16),
        (0.97, 0.10),
        (1.03, 0.10),
        (0.92, 0.05),
        (1.08, 0.05),
    )

    def __init__(self, frontend):
        self.frontend = frontend
        self.device = frontend.device
        self.dimension = 96
        self.clusters = 2560
        self.temperature = 43.0
        self.whitening = _Whitening(self.dimension, 0.24)
        self.short_basis = _temporal_basis(11, 4, self.device)
        self.long_basis = _temporal_basis(31, 7, self.device)
        self.centers = (
            torch.arange(7, device=self.device, dtype=torch.float32) + 0.5
        ) / 7.0
        self.size = self.clusters * 8
        self.batch = 96

    def descriptors(self, analysis):
        standard, enhanced, position, weights = analysis
        short = self.frontend.cepstrum[:24] @ (
            0.76 * standard + 0.24 * enhanced
        )
        long = self.frontend.cepstrum[:20] @ (
            0.32 * standard + 0.68 * enhanced
        )
        short = _temporal_transform(short, self.short_basis, 2)
        long = _temporal_transform(long, self.long_basis, 2)
        short = short.permute(0, 2, 3, 1).contiguous().flatten(2)
        long = long.permute(0, 2, 3, 1).contiguous().flatten(2)

        short = short / (
            short.square().mean(2, keepdim=True) + 1.5
        ).sqrt()
        long = long / (
            long.square().mean(2, keepdim=True) + 2.0
        ).sqrt()

        raw = torch.cat((short, long), 2)
        return raw, position[:, ::2], weights[:, ::2]

    def learn(self, X, indices, rng):
        samples = []
        for start in range(0, len(indices), 96):
            ids = indices[start:start + 96]
            power = self.frontend.spectrum(X[ids])
            raw, _, weights = self.descriptors(
                self.frontend.analyze(power)
            )
            samples.append(
                _sample_rows(raw, weights.square() + 0.025, 34, rng)
            )

        raw = torch.cat(samples, 0)
        del samples
        z = _unit(self.whitening.fit(raw))
        del raw
        self.centroids = _spherical_dictionary(
            z, self.clusters, self.temperature, rng, 25
        )

    def encode_analysis(self, analysis):
        raw, position, weights = self.descriptors(analysis)
        b, t, _ = raw.shape
        z = _unit(self.whitening.transform(raw))
        logits = z.flatten(0, 1) @ self.centroids
        logits.mul_(self.temperature)
        membership = logits.softmax(1).reshape(b, t, self.clusters)
        del logits, z, raw

        position = 0.92 * position + 0.08 * self.frontend.absolute[::2]
        distance = (position[:, :, None] - self.centers) / 0.105
        temporal = (-0.5 * distance.square()).exp()
        temporal = torch.cat(
            (torch.ones_like(temporal[:, :, :1]), temporal), 2
        )
        temporal *= weights[:, :, None].pow(1.25)
        temporal /= temporal.sum(1, keepdim=True).clamp_min(1e-6)

        histogram = temporal.transpose(1, 2) @ membership
        histogram = _unit((histogram + 1e-10).pow(0.40))
        histogram[:, 0] *= 1.35
        return _unit(histogram.flatten(1))


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def _empty_cache(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _train_features(self, view, X, offload):
        n = len(X)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        destination = torch.device("cpu") if offload else self.device
        encoded = torch.empty(
            (n, view.size), dtype=dtype, device=destination
        )
        batch = view.batch if self.device.type == "cuda" else 12
        total = torch.zeros(view.size, device=self.device)

        for start in range(0, n, batch):
            power = self.frontend.spectrum(X[start:start + batch])
            f = view.encode_power(power)
            encoded[start:start + len(f)].copy_(f.to(dtype))
            total += f.sum(0)
            del f, power

        view.center = total / n
        for start in range(0, n, 1024):
            part = encoded[start:start + 1024]
            z = part.to(device=self.device, dtype=torch.float32)
            z = _unit(z - view.center)
            part.copy_(z.to(dtype))
            del z

        return encoded

    def _feature_slice(self, data, start, end):
        x = data[start:end]
        if x.device != self.device:
            x = x.to(self.device)
        return x

    def _feature_indices(self, data, indices):
        ids = torch.as_tensor(
            indices, dtype=torch.long, device=data.device
        )
        return data.index_select(0, ids).to(self.device)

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

        nonlinear = combined.square()
        if cubic != 0.0:
            nonlinear.mul_(combined * cubic + quadratic)
        else:
            nonlinear.mul_(quadratic)
        combined.add_(nonlinear, alpha=1.0 - separate)
        del nonlinear

        if separate != 0.0:
            for j, s in enumerate(similarities):
                term = s.square()
                if cubic != 0.0:
                    term.mul_(s * cubic + quadratic)
                else:
                    term.mul_(quadratic)
                combined.add_(term, alpha=separate * weights[j])
                del term

        return combined

    def _calibrated_scores(self, scores, prior, exponent):
        scale = (prior.mean() / prior.clamp_min(1e-7)).pow(exponent)
        return scores * scale[None, :]

    def _choose_kernel(self, data, labels, rng):
        n = len(labels)
        balanced = (0.245, 0.195, 0.225, 0.185, 0.15)
        default = (balanced, 1.0, 0.5, 0.32, 0.18, 0.12)
        if n < 1200:
            return default

        if self.device.type == "cuda":
            train_size = min(14336, int(n * 0.77))
            valid_size = min(4096, n - train_size)
        else:
            train_size = min(2200, int(n * 0.77))
            valid_size = min(600, n - train_size)

        indices = rng.choice(n, train_size + valid_size, replace=False)
        train_idx = indices[:train_size]
        valid_idx = indices[train_size:]
        train_ids = torch.as_tensor(
            train_idx, device=self.device, dtype=torch.long
        )
        valid_ids = torch.as_tensor(
            valid_idx, device=self.device, dtype=torch.long
        )
        train_labels = labels.index_select(0, train_ids)
        valid_labels = labels.index_select(0, valid_ids).argmax(1)
        prior = train_labels.mean(0)
        target = train_labels - prior
        grams = []

        for features in data:
            train = self._feature_indices(features, train_idx)
            valid = self._feature_indices(features, valid_idx)
            g = torch.empty(
                (train_size + valid_size, train_size),
                device=self.device,
                dtype=torch.float32,
            )
            for i in range(0, train_size, 2048):
                end = min(train_size, i + 2048)
                g[i:end] = self._dot(train[i:end], train)
            g[train_size:] = self._dot(valid, train)
            grams.append(g)
            del train, valid

        self._empty_cache()
        best_score = float("inf")
        best = default
        row = torch.arange(valid_size, device=self.device)
        temperatures = torch.tensor(
            [9.0, 13.0, 18.0, 25.0, 35.0, 49.0, 68.0, 94.0],
            device=self.device,
        )

        def evaluate(weights, q, c, separate, regularizers):
            nonlocal best_score, best
            matrix = self._kernel(grams, weights, q, c, separate)
            training = matrix[:train_size]
            validation = matrix[train_size:]
            training.diagonal().fill_(1.0 + q + c)

            for regularizer in regularizers:
                a = training.clone()
                a.diagonal().add_(regularizer)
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
                del coef

                criteria = []
                exponents = (-0.08, 0.0, 0.10, 0.20, 0.30, 0.40)
                for exponent in exponents:
                    score = self._calibrated_scores(
                        scores, prior, exponent
                    )
                    correct = (
                        score.argmax(1) == valid_labels
                    ).float().mean()
                    truth = score[row, valid_labels]
                    logits = score[None, :, :] * temperatures[:, None, None]
                    loss = (
                        torch.logsumexp(logits, 2)
                        - temperatures[:, None] * truth[None, :]
                    ).mean(1).min()
                    criteria.append(
                        1.0 - correct + 0.11 * loss
                        + 0.0015 * (exponent - 0.12) ** 2
                    )

                values = torch.stack(criteria).cpu().numpy()
                index = int(values.argmin())
                criterion = float(values[index])
                if criterion < best_score:
                    best_score = criterion
                    best = (
                        weights, q, c, separate,
                        regularizer, exponents[index],
                    )

        for q, c, separate in (
            (0.0, 0.0, 0.0),
            (0.4, 0.0, 0.25),
            (0.9, 0.35, 0.30),
            (1.6, 1.1, 0.35),
            (2.5, 2.5, 0.55),
            (3.5, 5.0, 0.40),
        ):
            evaluate(balanced, q, c, separate, (0.045, 0.38))

        _, q, c, separate, lam, _ = best
        for weights in (
            (0.32, 0.26, 0.16, 0.13, 0.13),
            (0.16, 0.13, 0.30, 0.25, 0.16),
            (0.29, 0.12, 0.29, 0.13, 0.17),
            (0.14, 0.27, 0.14, 0.27, 0.18),
            (0.20, 0.16, 0.20, 0.16, 0.28),
            (0.17, 0.13, 0.17, 0.13, 0.40),
            (0.27, 0.22, 0.25, 0.21, 0.05),
            (0.20, 0.20, 0.20, 0.20, 0.20),
        ):
            evaluate(weights, q, c, separate, (lam,))

        weights, q, c, separate, lam, exponent = best

        if q != 0.0:
            for fraction in (0.0, 0.70, 1.0):
                evaluate(weights, q, c, fraction, (lam,))

        weights, q, c, separate, lam, exponent = best
        evaluate(weights, q, c, separate, (0.012, 0.13, 0.85, 1.8))

        return best

    def _build_panels(self, data):
        n = data[0].shape[0]
        block = self.block
        weights, q, c, separate, lam, _ = self.kernel_parameters
        panels = []

        for left in range(0, n, block):
            right = min(left + block, n)
            panel = torch.empty(
                (n - left, right - left),
                device=self.device,
                dtype=torch.float32,
            )
            references = [
                self._feature_slice(x, left, right) for x in data
            ]

            for bottom in range(left, n, block):
                top = min(bottom + block, n)
                similarities = []
                for j, x in enumerate(data):
                    if bottom == left:
                        rows = references[j]
                    else:
                        rows = self._feature_slice(x, bottom, top)
                    similarities.append(self._dot(rows, references[j]))
                    del rows

                entry = self._kernel(
                    similarities, weights, q, c, separate
                )
                panel[bottom - left:top - left].copy_(entry)
                del similarities, entry

            del references
            panel[:right - left].diagonal().fill_(
                1.0 + q + c + lam
            )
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

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        rng = np.random.default_rng(seed)
        n = len(y_train)
        labels_numpy = np.asarray(y_train, dtype=np.int64)
        self.classes = int(labels_numpy.max()) + 1
        class_ids = torch.as_tensor(
            labels_numpy, dtype=torch.long, device=self.device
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
            _ContextView(self.frontend),
        ]
        self.block = 4096 if self.device.type == "cuda" else 1024
        learning_indices = rng.choice(n, min(n, 6144), replace=False)
        self.training_features = []
        self._empty_cache()

        for j, view in enumerate(self.views):
            view.learn(X_train, learning_indices, rng)
            self._empty_cache()
            features = self._train_features(
                view,
                X_train,
                offload=(
                    j == 0 and n > 30000 and self.device.type == "cuda"
                ),
            )
            self.training_features.append(features)
            del features
            self._empty_cache()

        self.kernel_parameters = self._choose_kernel(
            self.training_features, labels, rng
        )
        self._empty_cache()

        self.prior = labels.mean(0)
        target = labels - self.prior
        panels = self._build_panels(self.training_features)
        self._empty_cache()
        self.coef = self._solve_panels(panels, target)
        del panels
        self._empty_cache()

        for j in range(len(self.training_features)):
            if self.training_features[j].device != self.device:
                self.training_features[j] = self.training_features[j].to(
                    self.device
                )

        exponent = self.kernel_parameters[5]
        self.score_scale = (
            self.prior.mean() / self.prior.clamp_min(1e-7)
        ).pow(exponent)
        self.predict_batch = 16 if self.device.type == "cuda" else 1
        self._empty_cache()
        return self

    def _predict_fixed(self, X):
        power = self.frontend.spectrum(X)
        accumulators = [None] * len(self.views)

        for warp in (1.0, 0.94, 1.06, 0.97, 1.03, 0.92, 1.08):
            analysis = self.frontend.analyze(power, warp)
            for j, view in enumerate(self.views):
                weight = 0.0
                for value, amount in view.warps:
                    if value == warp:
                        weight = amount
                        break
                if weight == 0.0:
                    continue
                f = view.encode_analysis(analysis)
                if accumulators[j] is None:
                    accumulators[j] = f * weight
                else:
                    accumulators[j].add_(f, alpha=weight)
                del f

        features = []
        for j, (view, train) in enumerate(
            zip(self.views, self.training_features)
        ):
            raw = _unit(accumulators[j])
            features.append(_unit(raw - view.center).to(train.dtype))
            accumulators[j] = None

        weights, q, c, separate, _, _ = self.kernel_parameters
        scores = self.prior[None, :].expand(len(X), -1).clone()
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

        return (scores * self.score_scale).argmax(1)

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
                        (batch, 16000), dtype=part.dtype, device=part.device
                    )
                    padded[:count] = part
                part = padded
            predictions.append(self._predict_fixed(part)[:count])

        return torch.cat(predictions).cpu().numpy()
