import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x * x.square().sum(dim=dim, keepdim=True).clamp_min(1e-12).rsqrt()


def _power(x, exponent):
    return x.sign() * x.abs().pow(exponent)


def _dct(n, k, device):
    a = torch.arange(k, dtype=torch.float32, device=device)
    b = torch.arange(n, dtype=torch.float32, device=device)
    basis = torch.cos((math.pi / n) * a[:, None] * (b[None] + 0.5))
    basis *= math.sqrt(2.0 / n)
    basis[0] *= math.sqrt(0.5)
    return basis


def _temporal_basis(width, order, device):
    basis = _dct(width, order, device)
    window = torch.hann_window(
        width + 2, periodic=False, device=device
    )[1:-1]
    basis *= 0.35 + 0.65 * window
    basis[1:] -= basis[1:].sum(1, keepdim=True) * (
        basis[:1] / basis[0].sum()
    )
    return _unit(basis)


def _smooth_time(x, width):
    h = width // 2
    padded = torch.cat(
        (
            x[..., :1].expand(*x.shape[:-1], h),
            x,
            x[..., -1:].expand(*x.shape[:-1], h),
        ),
        -1,
    )
    cumulative = torch.cat(
        (torch.zeros_like(padded[..., :1]), padded.cumsum(-1)), -1
    )
    return (cumulative[..., width:] - cumulative[..., :-width]) / width


def _temporal_transform(x, basis, stride=1):
    h = basis.shape[1] // 2
    padded = torch.cat(
        (
            x[..., :1].expand(*x.shape[:-1], h),
            x,
            x[..., -1:].expand(*x.shape[:-1], h),
        ),
        -1,
    )
    return padded.unfold(-1, basis.shape[1], stride) @ basis.T


class _Acoustics:
    def __init__(self, device):
        self.device = device
        self.window = torch.hann_window(400, device=device)
        self.cepstrum = _dct(64, 32, device)
        self.time = torch.arange(100, dtype=torch.float32, device=device)
        self.absolute = (self.time + 0.5) / 100.0
        self.warps = (1.0, 0.94, 1.06, 0.97, 1.03)
        self.filters = {}

        hz = torch.arange(257, dtype=torch.float32, device=device) * 31.25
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
                (hz[None] - warped[:-1, None])
                / (warped[1:] - warped[:-1])[:, None]
            )
            filters = torch.minimum(
                slopes[:-1], 1.0 - slopes[1:]
            ).clamp_min(0.0)
            self.filters[warp] = filters / filters.sum(
                1, keepdim=True
            ).clamp_min(1e-6)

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

    def _alignment(self, density, cumulative_weight, absolute_weight):
        total = density.sum(1, keepdim=True).clamp_min(1e-6)
        center = (density * self.time).sum(1, keepdim=True) / total
        variance = (
            density * (self.time - center).square()
        ).sum(1, keepdim=True) / total
        radius = variance.sqrt().clamp(10.0, 29.0)
        linear = (self.time - center) / (3.8 * radius)
        cumulative = (density.cumsum(1) - 0.5 * density) / total - 0.5
        aligned = (
            0.5
            + cumulative_weight * cumulative
            + (1.0 - cumulative_weight) * linear
        )
        return (
            (1.0 - absolute_weight) * aligned
            + absolute_weight * self.absolute
        ).clamp(-0.45, 1.45)

    def analyze(self, power, warp=1.0):
        p = self.filters[warp] @ power
        peak = p.amax((1, 2), keepdim=True).clamp_min(1e-10)
        p = p / peak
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

        position = self._alignment(activity + 0.045, 0.55, 0.12)
        weights = 0.13 + 0.87 * activity
        mean = (
            (logp * weights[:, None]).sum(2, keepdim=True)
            / weights.sum(1)[:, None, None]
        )

        centered = logp - mean
        relative = logp - logp.mean((1, 2), keepdim=True)
        standard = 0.82 * centered + 0.18 * relative

        local_mean = _smooth_time(logp, 31)
        contrast = logp - 0.53 * local_mean - 0.47 * mean
        enhanced = 0.62 * contrast + 0.38 * (
            excess - excess.mean(2, keepdim=True)
        )

        amplitude = (p + 1e-8).sqrt()
        background = _smooth_time(amplitude, 41).clamp_min(0.0)
        reference = (
            0.70 * background
            + 0.30 * amplitude.mean(2, keepdim=True)
        )
        normalized = amplitude / (reference + 0.0015).pow(0.82)
        compressed = (normalized + 0.12).pow(0.40)
        compressed = compressed - compressed.mean(2, keepdim=True)
        compressed *= 6.0

        adaptive = (
            0.55 * compressed
            + 0.25 * enhanced
            + 0.20 * standard
        )

        prominence = energy / upper.clamp_min(0.4)
        prominence = _smooth_time(prominence.clamp(0.0, 1.35), 9)
        density = (
            0.045
            + activity * (0.42 + 0.58 * prominence)
        )
        anchored = self._alignment(density, 0.38, 0.055)
        adaptive_weights = (
            0.085
            + 0.915 * activity * (0.70 + 0.30 * prominence)
        )

        return (
            standard,
            enhanced,
            position,
            weights,
            adaptive,
            anchored,
            adaptive_weights,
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
        eigenvalues, vectors = torch.linalg.eigh(covariance)
        values = eigenvalues[-self.dimension:]
        values = values.clamp_min(
            values.mean().clamp_min(1e-5) * 0.02
        )
        self.projection = (
            vectors[:, -self.dimension:]
            / values.pow(self.exponent)[None]
        ).contiguous()
        return x @ self.projection

    def transform(self, x):
        return ((x - self.mean) / self.scale) @ self.projection


class _FisherView:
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
            self.warp_weights = (0.46, 0.17, 0.17, 0.10, 0.10)
        else:
            self.basis = _temporal_basis(23, 6, self.device)
            self.ncep = 21
            self.warp_weights = (0.42, 0.17, 0.17, 0.12, 0.12)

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
            x = 0.68 * enhanced + 0.23 * standard + 0.09 * analysis[4]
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
        return (score * 0.90).softmax(1)

    def learn(self, X, indices, rng):
        samples = []
        for start in range(0, len(indices), 128):
            ids = indices[start:start + 128]
            power = self.frontend.spectrum(X[ids])
            analysis = self.frontend.analyze(power)
            z, _, weights = self.descriptors(analysis)
            random_scores = torch.as_tensor(
                rng.random((len(ids), z.shape[1]), dtype=np.float32),
                device=self.device,
            )
            keys = random_scores.clamp_min(1e-8).log() / (weights + 0.08)
            selected = keys.topk(min(64, z.shape[1]), 1).indices
            sampled = z.gather(
                1, selected[:, :, None].expand(-1, -1, z.shape[2])
            )
            samples.append(sampled.flatten(0, 1))

        x = torch.cat(samples, 0)
        del samples
        z = self.whitening.fit(x).clamp(-6.0, 6.0)
        del x

        k = self.components
        ids = rng.choice(len(z), k, replace=len(z) < k)
        self.mu = z[ids].clone()
        overall = z.var(0, unbiased=False).clamp_min(0.04)
        self.var = overall[None].expand(k, -1).clone()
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
                + shrinkage * overall[None]
            )
            variance = torch.maximum(variance, 0.035 * overall[None])
            variance = variance.clamp_min(0.009)

            if iteration < 22:
                dead = count < max(2.0, len(z) * 0.00004)
                replacement = torch.as_tensor(
                    rng.integers(0, len(z), size=k),
                    dtype=torch.long,
                    device=self.device,
                )
                mean = torch.where(dead[:, None], z[replacement], mean)
                variance = torch.where(
                    dead[:, None], overall[None], variance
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
            position = (
                0.76 * position
                + 0.16 * self.frontend.absolute
                + 0.08 * analysis[5]
            )

        distance = (position[:, :, None] - self.centers) / 0.137
        spatial = (-0.5 * distance.square()).exp()
        pooling = torch.cat(
            (torch.ones_like(spatial[:, :, :1]), spatial), 2
        )
        pooling *= weight[:, :, None]
        pooling /= pooling.sum(1, keepdim=True).clamp_min(1e-6)

        weighted = p[:, None] * pooling.transpose(1, 2)[:, :, :, None]
        count = weighted.sum(2).unsqueeze(-1)
        weighted = weighted.transpose(2, 3)
        first = weighted @ z[:, None]
        second = weighted @ z.square()[:, None]

        residual = first - count * self.mu
        fv1 = residual * self.first_scale
        fv2 = (
            (second - 2.0 * first * self.mu + count * self.mu.square())
            / self.var - count
        ) * self.second_scale

        fv = torch.cat((fv1, 0.8 * fv2), 3)
        fv = _power(fv, 0.48)
        norm = fv.square().sum(3, keepdim=True).clamp_min(1e-8)
        fv = fv / norm.pow(0.12)
        fv = _unit(fv.flatten(2))
        fv[:, 0] *= 1.32
        return _unit(fv.flatten(1))


class _PatchView:
    def __init__(self, frontend, kind):
        self.frontend = frontend
        self.device = frontend.device
        self.kind = kind
        self.frequency_bins = 8
        self.clusters = 512
        self.bins = 8
        self.stride = 2

        if kind == 0:
            self.freq_width = 16
            self.freq_order = 8
            self.time_width = 11
            self.time_order = 6
            self.dimension = 40
            self.temperature = 32.0
            self.time_sigma = 0.095
            self.frequency_sigma = 0.092
            self.warp_weights = (0.44, 0.16, 0.16, 0.12, 0.12)
            self.exponent = 0.44
        elif kind == 1:
            self.freq_width = 28
            self.freq_order = 12
            self.time_width = 23
            self.time_order = 8
            self.dimension = 64
            self.temperature = 42.0
            self.time_sigma = 0.111
            self.frequency_sigma = 0.092
            self.warp_weights = (0.44, 0.16, 0.16, 0.12, 0.12)
            self.exponent = 0.44
        else:
            self.freq_width = 40
            self.freq_order = 15
            self.time_width = 31
            self.time_order = 9
            self.dimension = 72
            self.temperature = 37.0
            self.time_sigma = 0.083
            self.frequency_sigma = 0.088
            self.clusters = 320
            self.bins = 10
            self.warp_weights = (0.36, 0.18, 0.18, 0.14, 0.14)
            self.exponent = 0.48

        self.whitening = _Whitening(
            self.dimension, 0.28 if kind != 2 else 0.24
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

        frequency_centers = (
            torch.arange(16, device=self.device, dtype=torch.float32) + 0.5
        ) / 16.0
        target = (
            torch.arange(
                self.frequency_bins, device=self.device, dtype=torch.float32
            ) + 0.5
        ) / self.frequency_bins
        fd = (
            frequency_centers[:, None] - target[None]
        ) / self.frequency_sigma
        self.frequency_pool = (-0.5 * fd.square()).exp()
        self.frequency_pool /= self.frequency_pool.sum(0, keepdim=True)
        self.time_centers = (
            torch.arange(
                self.bins, device=self.device, dtype=torch.float32
            ) + 0.5
        ) / self.bins

        self.size = self.bins * self.frequency_bins * self.clusters

        left = self.freq_width // 2 - 2
        indexes = torch.arange(
            -left,
            64 + self.freq_width - 4 - left,
            device=self.device,
        )
        indexes = torch.where(indexes < 0, -indexes - 1, indexes)
        indexes = torch.where(indexes >= 64, 127 - indexes, indexes)
        self.frequency_index = indexes.long()

    def descriptors(self, analysis):
        standard, enhanced, position, weights = analysis[:4]

        if self.kind == 0:
            x = 0.72 * standard + 0.28 * enhanced
        elif self.kind == 1:
            x = 0.23 * standard + 0.77 * enhanced
        else:
            x = analysis[4]
            position = analysis[5]
            weights = analysis[6]

        t = _temporal_transform(x, self.time_basis, self.stride)
        t = t.index_select(1, self.frequency_index)
        patches = t.unfold(1, self.freq_width, 4)
        coeff = patches @ self.freq_basis.T
        coeff = coeff.permute(0, 2, 1, 3, 4).contiguous().flatten(3)

        coeff[..., 0] *= 0.35 if self.kind != 2 else 0.22
        coeff = coeff * (
            coeff.square().mean(3, keepdim=True)
            + (0.35 if self.kind != 2 else 0.22)
        ).rsqrt()

        return (
            coeff,
            position[:, ::self.stride],
            weights[:, ::self.stride],
        )

    def learn(self, X, indices, rng):
        samples = []
        for start in range(0, len(indices), 64):
            ids = indices[start:start + 64]
            power = self.frontend.spectrum(X[ids])
            analysis = self.frontend.analyze(power)
            raw, _, weights = self.descriptors(analysis)
            b, t, f, d = raw.shape
            probabilities = (weights[:, :, None] + 0.15).expand(-1, -1, f)
            probabilities = probabilities.reshape(b, -1)
            random_scores = torch.as_tensor(
                rng.random((b, t * f), dtype=np.float32),
                device=self.device,
            )
            keys = random_scores.clamp_min(1e-8).log() / probabilities
            selected = keys.topk(min(80, t * f), 1).indices
            subset = raw.reshape(b, -1, d).gather(
                1, selected[:, :, None].expand(-1, -1, d)
            )
            samples.append(subset.flatten(0, 1))

        raw = torch.cat(samples, 0)
        del samples
        z = _unit(self.whitening.fit(raw))
        del raw

        k = self.clusters
        ids = rng.choice(len(z), k, replace=len(z) < k)
        centers = z[ids].clone()

        for iteration in range(26):
            sums = torch.zeros_like(centers)
            counts = z.new_zeros(k)

            for start in range(0, len(z), 16384):
                part = z[start:start + 16384]
                similarity = part @ centers.T
                labels = similarity.argmax(1)
                sums.index_add_(0, labels, part)
                counts.index_add_(
                    0, labels, torch.ones_like(labels, dtype=z.dtype)
                )

            replacements = torch.as_tensor(
                rng.integers(0, len(z), size=k),
                device=self.device,
                dtype=torch.long,
            )
            centers = torch.where(
                (counts < 2.0)[:, None],
                z[replacements],
                _unit(sums),
            )

        for _ in range(4):
            sums = torch.zeros_like(centers)
            for start in range(0, len(z), 16384):
                part = z[start:start + 16384]
                similarities = part @ centers.T
                memberships = (
                    similarities * (self.temperature * 1.5)
                ).softmax(1)
                sums.addmm_(memberships.T, part)
            centers = _unit(sums)

        self.centroids = centers.T.contiguous()

    def encode_analysis(self, analysis):
        raw, position, weights = self.descriptors(analysis)
        b, t, f, d = raw.shape

        z = _unit(self.whitening.transform(raw))
        z = z.reshape(b * t * f, self.dimension)
        logits = z @ self.centroids
        logits *= self.temperature
        membership = logits.softmax(1).reshape(b, t, f, self.clusters)
        del logits, raw, z

        if self.kind == 1:
            absolute = self.frontend.absolute[::self.stride]
            position = 0.78 * position + 0.22 * absolute
        elif self.kind == 2:
            position = (
                0.80 * position
                + 0.20 * analysis[2][:, ::self.stride]
            )

        time_distance = (
            position[:, :, None] - self.time_centers[None, None]
        ) / self.time_sigma
        temporal = (-0.5 * time_distance.square()).exp()
        temporal *= weights[:, :, None]
        temporal /= temporal.sum(1, keepdim=True).clamp_min(1e-6)

        histogram = temporal.transpose(1, 2) @ membership.reshape(
            b, t, f * self.clusters
        )
        histogram = histogram.reshape(b * self.bins, f, self.clusters)
        histogram = self.frequency_pool.T @ histogram
        histogram = histogram.reshape(
            b, self.bins, self.frequency_bins, self.clusters
        )

        histogram = (histogram + 1e-9).pow(self.exponent)
        histogram = _unit(histogram)
        return _unit(histogram.flatten(1))


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def _empty_cache(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _encode_views(self, power, views):
        outputs = [None] * len(views)
        for index, warp in enumerate(self.frontend.warps):
            analysis = self.frontend.analyze(power, warp)
            for j, view in enumerate(views):
                feature = view.encode_analysis(analysis)
                weight = view.warp_weights[index]
                if outputs[j] is None:
                    outputs[j] = feature * weight
                else:
                    outputs[j].add_(feature, alpha=weight)
                del feature
            del analysis
        return [_unit(output) for output in outputs]

    def _train_group(self, views, X, order, offload):
        n = len(X)
        dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        encoded = [
            torch.empty((n, view.size), dtype=dtype, device=self.device)
            for view in views
        ]
        totals = [
            torch.zeros(view.size, device=self.device) for view in views
        ]

        batch = 72 if any(isinstance(v, _PatchView) for v in views) else 128
        if self.device.type == "cpu":
            batch = 12

        for start in range(0, n, batch):
            ids = order[start:start + batch]
            power = self.frontend.spectrum(X[ids])
            features = self._encode_views(power, views)
            for j, feature in enumerate(features):
                encoded[j][start:start + len(feature)].copy_(feature)
                totals[j] += feature.sum(0)
            del features, power

        for j, view in enumerate(views):
            view.center = totals[j] / n
            for start in range(0, n, 768):
                data = encoded[j][start:start + 768]
                normalized = _unit(data.float() - view.center)
                data.copy_(normalized)
            if offload[j] and self.device.type == "cuda":
                encoded[j] = encoded[j].cpu()

        return encoded

    def _feature_slice(self, data, start, end):
        x = data[start:end]
        if x.device != self.device:
            x = x.to(self.device)
        return x

    def _dot(self, a, b):
        if a.dtype == torch.float16 and self.device.type == "cuda":
            return torch.mm(a, b.T, out_dtype=torch.float32)
        return a @ b.T

    def _kernel(self, similarities, weights, q, c, separate):
        combined = similarities[0] * weights[0]
        for j in range(1, len(similarities)):
            combined.add_(similarities[j], alpha=weights[j])

        if q == 0.0 and c == 0.0:
            return combined

        if separate == 0.0:
            return combined * (1.0 + combined * (q + c * combined))

        result = combined * (
            1.0 + (1.0 - separate) * combined * (q + c * combined)
        )
        for j, similarity in enumerate(similarities):
            result.add_(
                similarity.square() * (q + c * similarity),
                alpha=separate * weights[j],
            )
        return result

    def _choose_kernel(self, data, labels):
        n = len(labels)
        balanced = (0.235, 0.205, 0.215, 0.205, 0.140)
        default = (balanced, 0.85, 0.35, 0.35, 0.12)

        if n < 1200:
            return default, 0.12

        if self.device.type == "cuda":
            train_size = min(14336, int(n * 0.77))
            valid_size = min(3584, n - train_size)
        else:
            train_size = min(1800, int(n * 0.77))
            valid_size = min(500, n - train_size)

        total = train_size + valid_size
        train_labels = labels[:train_size]
        valid_labels = labels[train_size:total].argmax(1)
        prior = train_labels.mean(0)
        target = train_labels - prior
        grams = []

        for features in data:
            train = self._feature_slice(features, 0, train_size)
            g = torch.empty(
                (total, train_size),
                device=self.device,
                dtype=torch.float32,
            )
            for start in range(0, total, 1536):
                end = min(total, start + 1536)
                rows = self._feature_slice(features, start, end)
                g[start:end] = self._dot(rows, train)
                del rows
            grams.append(g)
            del train

        best_score = float("inf")
        best = default
        best_balance = 0.12
        row = torch.arange(valid_size, device=self.device)
        relative_prior = prior.clamp_min(1e-5) / prior.mean()

        def assess(score):
            nonlocal best_score, best, best_balance
            local_best = float("inf")
            local_balance = 0.0

            for balance in (0.0, 0.12, 0.24, 0.36):
                adjusted = score * relative_prior.pow(-balance)
                correct = (adjusted.argmax(1) == valid_labels).float().mean()
                true_score = adjusted[row, valid_labels]
                losses = []
                for temperature in (12.0, 18.0, 26.0, 38.0, 55.0, 80.0):
                    losses.append(
                        (
                            torch.logsumexp(adjusted * temperature, 1)
                            - true_score * temperature
                        ).mean()
                    )
                cross_entropy = torch.stack(losses).min()
                criterion = float(
                    (1.0 - correct + 0.075 * cross_entropy).item()
                )
                if criterion < local_best:
                    local_best = criterion
                    local_balance = balance

            return local_best, local_balance

        def evaluate(weights, q, c, separate, regularizers):
            nonlocal best_score, best, best_balance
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
                score = validation @ coef + prior
                criterion, balance = assess(score)
                if criterion < best_score:
                    best_score = criterion
                    best = (weights, q, c, separate, regularizer)
                    best_balance = balance

        for q, c, separate in (
            (0.0, 0.0, 0.0),
            (0.35, 0.0, 0.30),
            (0.80, 0.30, 0.35),
            (1.40, 0.80, 0.35),
            (2.20, 2.00, 0.55),
        ):
            evaluate(balanced, q, c, separate, (0.035, 0.32))

        _, q, c, separate, lam = best

        for weights in (
            (0.32, 0.27, 0.17, 0.15, 0.09),
            (0.15, 0.13, 0.27, 0.25, 0.20),
            (0.30, 0.13, 0.27, 0.15, 0.15),
            (0.15, 0.28, 0.15, 0.27, 0.15),
            (0.20, 0.17, 0.19, 0.18, 0.26),
            (0.27, 0.22, 0.24, 0.22, 0.05),
        ):
            evaluate(weights, q, c, separate, (lam,))

        weights, q, c, separate, lam = best
        evaluate(weights, q, c, separate, (0.012, 0.10, 0.70))
        if q > 0.0:
            evaluate(weights, q, c, 0.0, (lam,))
            evaluate(weights, q, c, 0.75, (lam,))

        return best, best_balance

    def _kernel_block(self, data, references, start, end, same):
        similarities = []
        for j, features in enumerate(data):
            if same:
                rows = references[j]
            else:
                rows = self._feature_slice(features, start, end)
            similarities.append(self._dot(rows, references[j]))
            del rows

        weights, q, c, separate, _ = self.kernel_parameters
        entry = self._kernel(similarities, weights, q, c, separate)
        return entry

    def _build_svm_matrix(self, data):
        n = len(data[0])
        block = self.block
        weights, q, c, separate, lam = self.kernel_parameters
        dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        matrix = torch.empty((n, n), dtype=dtype, device=self.device)

        for left in range(0, n, block):
            right = min(left + block, n)
            references = [
                self._feature_slice(features, left, right)
                for features in data
            ]

            for bottom in range(left, n, block):
                top = min(bottom + block, n)
                entry = self._kernel_block(
                    data, references, bottom, top, bottom == left
                )
                matrix[bottom:top, left:right].copy_(entry)
                if bottom != left:
                    matrix[left:right, bottom:top].copy_(entry.T)
                del entry

            del references

        matrix.diagonal().fill_(1.0 + q + c)
        return matrix

    def _svm_coordinate_descent(self, kernel, labels, rng):
        n, classes = labels.shape
        _, q, c, _, lam = self.kernel_parameters
        diagonal = 1.0 + q + c
        regularization = max(0.035, min(0.30, 0.25 * lam + 0.045))
        bias_kernel = 0.003

        target = labels - self.prior
        alpha = torch.zeros_like(labels)
        scores = torch.zeros_like(labels)

        positive = labels > 0.5
        relative_prior = self.prior / self.prior.mean()
        class_scale = relative_prior.clamp_min(0.1).pow(-0.22)
        positive_reg = regularization / class_scale
        negative_reg = regularization * 1.20

        penalty = torch.where(
            positive,
            positive_reg[None].expand(n, -1),
            labels.new_full((n, classes), negative_reg),
        )

        inverse = (
            diagonal + bias_kernel + penalty
        ).reciprocal()

        width = 384 if self.device.type == "cuda" else 128
        blocks = (n + width - 1) // width
        epochs = 14 if n >= 10000 else 20

        for epoch in range(epochs):
            order = rng.permutation(blocks)
            largest_change = labels.new_zeros(())

            for block_id in order:
                start = int(block_id) * width
                end = min(n, start + width)
                length = end - start

                old = alpha[start:end]
                local = old.clone()
                residual = (
                    target[start:end]
                    - scores[start:end]
                    - penalty[start:end] * old
                )

                gram = kernel[start:end, start:end].float().contiguous()
                gram.add_(bias_kernel)
                gram.diagonal().fill_(diagonal + bias_kernel)

                signs = positive[start:end]
                inverse_local = inverse[start:end]

                if epoch % 2 == 0:
                    for i in range(length):
                        candidate = local[i] + residual[i] * inverse_local[i]
                        value = torch.where(
                            signs[i],
                            candidate.clamp_min(0.0),
                            candidate.clamp_max(0.0),
                        )
                        change = value - local[i]
                        local[i].copy_(value)
                        if i + 1 < length:
                            residual[i + 1:].addcmul_(
                                gram[i + 1:, i, None],
                                change[None],
                                value=-1.0,
                            )
                else:
                    for i in range(length - 1, -1, -1):
                        candidate = local[i] + residual[i] * inverse_local[i]
                        value = torch.where(
                            signs[i],
                            candidate.clamp_min(0.0),
                            candidate.clamp_max(0.0),
                        )
                        change = value - local[i]
                        local[i].copy_(value)
                        if i > 0:
                            residual[:i].addcmul_(
                                gram[:i, i, None],
                                change[None],
                                value=-1.0,
                            )

                delta = local - old
                largest_change = torch.maximum(
                    largest_change, delta.abs().amax()
                )
                old.copy_(local)

                slab = kernel[start:end]
                if slab.dtype == torch.float16:
                    for first in range(0, n, 16384):
                        last = min(first + 16384, n)
                        scores[first:last].addmm_(
                            slab[:, first:last].T.float(), delta
                        )
                else:
                    scores.addmm_(slab.T, delta)

                scores.add_(delta.sum(0), alpha=bias_kernel)
                del gram, local, residual, delta

            if epoch >= 7 and float(largest_change.item()) < 0.00035:
                break

        bias = self.prior + bias_kernel * alpha.sum(0)
        return alpha, bias

    def _build_panels(self, data):
        n = data[0].shape[0]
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
            references = [
                self._feature_slice(features, left, right)
                for features in data
            ]

            for bottom in range(left, n, block):
                top = min(bottom + block, n)
                entry = self._kernel_block(
                    data, references, bottom, top, bottom == left
                )
                panel[bottom - left:top - left].copy_(entry)
                del entry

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
            labels_numpy[order],
            dtype=torch.long,
            device=self.device,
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
        ]
        self.block = 2560 if self.device.type == "cuda" else 768

        learning_indices = rng.choice(
            n, min(n, 5376), replace=False
        )

        self.training_features = []
        for group_ids in ((0, 1), (2, 3), (4,)):
            group = [self.views[j] for j in group_ids]
            for view in group:
                view.learn(X_train, learning_indices, rng)
                self._empty_cache()

            group_features = self._train_group(
                group,
                X_train,
                order,
                [j == 0 and n > 30000 for j in group_ids],
            )
            self.training_features.extend(group_features)
            del group_features
            self._empty_cache()

        self.prior = labels.mean(0)
        self.kernel_parameters, balance = self._choose_kernel(
            self.training_features, labels
        )
        self._empty_cache()

        kernel = self._build_svm_matrix(self.training_features)
        svm_coef, svm_bias = self._svm_coordinate_descent(
            kernel, labels, rng
        )
        del kernel
        self._empty_cache()

        target = labels - self.prior
        panels = self._build_panels(self.training_features)
        self._empty_cache()

        ridge_coef = self._solve_panels(panels, target)
        del panels
        self._empty_cache()

        ridge_weight = 0.57
        svm_weight = 1.0 - ridge_weight

        relative_prior = (
            self.prior.clamp_min(1e-5) / self.prior.mean()
        )
        ridge_scale = relative_prior.pow(-balance)
        svm_scale = relative_prior.pow(-0.5 * balance)

        self.coef = (
            ridge_weight * ridge_coef * ridge_scale[None]
            + svm_weight * svm_coef * svm_scale[None]
        ).contiguous()
        self.bias = (
            ridge_weight * self.prior * ridge_scale
            + svm_weight * svm_bias * svm_scale
        )

        del ridge_coef, svm_coef, target, labels

        for j, features in enumerate(self.training_features):
            if features.device != self.device:
                self.training_features[j] = features.to(self.device)

        self.predict_batch = 16 if self.device.type == "cuda" else 1
        self._empty_cache()
        return self

    def _predict_fixed(self, X):
        power = self.frontend.spectrum(X)
        encoded = self._encode_views(power, self.views)
        features = [
            _unit(raw - view.center).to(train.dtype)
            for raw, view, train in zip(
                encoded, self.views, self.training_features
            )
        ]

        weights, q, c, separate, _ = self.kernel_parameters
        scores = self.bias[None].expand(len(X), -1).clone()
        n = len(self.coef)

        for start in range(0, n, 12288):
            end = min(n, start + 12288)
            similarities = [
                self._dot(test, train[start:end])
                for test, train in zip(features, self.training_features)
            ]
            kernel = self._kernel(
                similarities, weights, q, c, separate
            )
            scores.addmm_(kernel, self.coef[start:end])

        return scores.argmax(1)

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
