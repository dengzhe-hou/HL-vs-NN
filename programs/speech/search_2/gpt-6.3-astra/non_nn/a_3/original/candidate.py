import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x / x.square().sum(dim=dim, keepdim=True).clamp_min(1e-12).sqrt()


def _signed_power(x, exponent):
    return x.sign() * x.abs().pow(exponent)


def _dct(n, k, device):
    a = torch.arange(k, device=device, dtype=torch.float32)
    b = torch.arange(n, device=device, dtype=torch.float32)
    d = torch.cos((math.pi / n) * a[:, None] * (b[None, :] + 0.5))
    d *= math.sqrt(2.0 / n)
    d[0] *= math.sqrt(0.5)
    return d


def _basis(width, order, device, taper=0.65):
    d = _dct(width, order, device)
    w = torch.hann_window(width + 2, periodic=False, device=device)[1:-1]
    d *= (1.0 - taper + taper * w)[None, :]
    d[1:] -= d[1:].sum(1, keepdim=True) * (d[:1] / d[0].sum())
    return _unit(d)


def _smooth(x, width):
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


def _temporal(x, basis, stride=1):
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


class _Acoustics:
    def __init__(self, device):
        self.device = device
        self.window = torch.hann_window(400, device=device)
        self.short_window = torch.hann_window(304, device=device)
        self.cepstrum = _dct(64, 32, device)
        self.time = torch.arange(100, device=device, dtype=torch.float32)
        self.absolute = (self.time + 0.5) / 100.0
        self.filters = {}

        hz = torch.arange(257, device=device, dtype=torch.float32) * 31.25
        edges = 700.0 * (
            torch.linspace(
                math.log1p(35.0 / 700.0),
                math.log1p(7800.0 / 700.0),
                66,
                device=device,
            ).exp() - 1.0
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

    def spectrum(self, X, short=False):
        if isinstance(X, np.ndarray):
            X = np.ascontiguousarray(X)
        a = torch.as_tensor(X, device=self.device).float()
        a = a / a.abs().amax(1, keepdim=True).clamp_min(1.0)
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), 1)
        window = self.short_window if short else self.window
        z = torch.stft(
            a,
            n_fft=512,
            hop_length=160,
            win_length=len(window),
            window=window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        return z.real[:, :, :100].square() + z.imag[:, :, :100].square()

    def analyze(self, power, warp=1.0, extra=False):
        p = self.filters[warp] @ power
        p = p / p.amax((1, 2), keepdim=True).clamp_min(1e-10)
        logp = (p + 3e-7).log()
        floor = logp.kthvalue(16, dim=2, keepdim=True).values
        excess = (logp - floor - 0.65).clamp_min(0.0)
        excess = torch.minimum(excess, (logp + 11.5).clamp_min(0.0))

        energy = _smooth(excess.topk(14, dim=1).values.mean(1), 5)
        upper = energy.topk(10, dim=1).values.mean(1, keepdim=True)
        activity = torch.sigmoid((energy - 0.19 * upper - 0.36) * 2.0)
        activity = _smooth(activity, 7) * (upper / (upper + 0.4))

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

        contrast = logp - 0.53 * _smooth(logp, 31) - 0.47 * mean
        enhanced = 0.62 * contrast + 0.38 * (
            excess - excess.mean(2, keepdim=True)
        )

        if not extra:
            return standard, enhanced, position, weights, None, None

        noise = floor.exp()
        clean = (p - 0.72 * noise).clamp_min(0.0)
        envelope = _smooth(clean, 27).clamp_min(0.0)
        reference = (
            0.76 * envelope
            + 0.24 * clean.mean(2, keepdim=True)
            + 0.8 * noise
            + 1.5e-6
        )
        pcen = torch.log1p(6.0 * clean / reference.pow(0.82))
        pcen = pcen - 0.68 * (
            pcen * weights[:, None, :]
        ).sum(2, keepdim=True) / weights.sum(1)[:, None, None]
        pcen = 2.8 * pcen

        strong = torch.sigmoid((energy - 0.31 * upper - 0.35) * 2.4)
        strong = _smooth(strong, 9)
        mass = 0.025 + strong * (0.4 + 0.6 * activity)
        mass_sum = mass.sum(1, keepdim=True)
        mid = (mass * self.time).sum(1, keepdim=True) / mass_sum
        radius2 = (
            (mass * (self.time - mid).square()).sum(1, keepdim=True)
            / mass_sum
        ).sqrt().clamp(9.0, 27.0)
        cdf = (mass.cumsum(1) - 0.5 * mass) / mass_sum
        tight = (
            0.48 * cdf
            + 0.52 * (0.5 + (self.time - mid) / (3.9 * radius2))
        ).clamp(-0.55, 1.55)

        return standard, enhanced, position, weights, pcen, tight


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
        v = eigenvalues[-self.dimension:]
        v = v.clamp_min(v.mean().clamp_min(1e-5) * 0.02)
        self.projection = (
            vectors[:, -self.dimension:] / v.pow(self.exponent)[None, :]
        ).contiguous()
        return x @ self.projection

    def transform(self, x):
        return ((x - self.mean) / self.scale) @ self.projection


class _View:
    def __init__(self, frontend):
        self.frontend = frontend
        self.device = frontend.device
        self.short = False
        self.extra = False
        self.warps = (
            (1.0, 0.44),
            (0.94, 0.16),
            (1.06, 0.16),
            (0.97, 0.12),
            (1.03, 0.12),
        )

    def encode_power(self, power):
        result = None
        for warp, weight in self.warps:
            analysis = self.frontend.analyze(power, warp, self.extra)
            f = self.encode_analysis(analysis)
            if result is None:
                result = f * weight
            else:
                result.add_(f, alpha=weight)
        return _unit(result)

    def sample_descriptors(self, X, indices, rng, per_sample, batch):
        samples = []
        for start in range(0, len(indices), batch):
            ids = indices[start:start + batch]
            power = self.frontend.spectrum(X[ids], self.short)
            analysis = self.frontend.analyze(power, 1.0, self.extra)
            raw, _, w = self.descriptors(analysis)
            b = len(raw)
            if raw.ndim == 4:
                w = (w[:, :, None] + 0.15).expand(-1, -1, raw.shape[2])
            else:
                w = w + 0.08
            w = w.reshape(b, -1)
            raw = raw.reshape(b, -1, raw.shape[-1])
            random_scores = torch.as_tensor(
                rng.random((b, raw.shape[1]), dtype=np.float32),
                device=self.device,
            )
            keys = random_scores.clamp_min(1e-8).log() / w
            selected = keys.topk(min(per_sample, raw.shape[1]), 1).indices
            subset = raw.gather(
                1, selected[:, :, None].expand(-1, -1, raw.shape[-1])
            )
            samples.append(subset.flatten(0, 1))
        return torch.cat(samples, 0)


class _FisherView(_View):
    def __init__(self, frontend, kind):
        super().__init__(frontend)
        self.kind = kind
        self.components = 80
        self.dimension = 40
        self.whitening = _Whitening(self.dimension, 0.45)
        if kind == 0:
            self.basis = _basis(9, 4, self.device)
            self.ncep = 26
        else:
            self.basis = _basis(23, 6, self.device)
            self.ncep = 21
        self.centers = (
            torch.arange(5, device=self.device, dtype=torch.float32) + 0.5
        ) / 5.0
        self.size = 6 * 2 * self.components * self.dimension
        self.warps = (
            (1.0, 0.46),
            (0.94, 0.17),
            (1.06, 0.17),
            (0.97, 0.10),
            (1.03, 0.10),
        )

    def descriptors(self, analysis):
        standard, enhanced, position, weights = analysis[:4]
        if self.kind == 0:
            x = standard
            auxiliary = self.frontend.cepstrum[:10] @ enhanced
        else:
            x = 0.72 * enhanced + 0.28 * standard
            auxiliary = self.frontend.cepstrum[:10] @ standard

        cep = self.frontend.cepstrum[:self.ncep] @ x
        z = _temporal(cep, self.basis)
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
        raw = self.sample_descriptors(X, indices, rng, 64, 128)
        z = self.whitening.fit(raw).clamp(-6.0, 6.0)
        del raw

        k = self.components
        ids = rng.choice(len(z), k, replace=len(z) < k)
        self.mu = z[ids].clone()
        overall = z.var(0, unbiased=False).clamp_min(0.04)
        self.var = overall[None, :].expand(k, -1).clone()
        self.pi = z.new_full((k,), 1.0 / k)

        for iteration in range(29):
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

            if iteration < 21:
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
        fv = _signed_power(torch.cat((fv1, 0.8 * fv2), 3), 0.48)
        norm = fv.square().sum(3, keepdim=True).clamp_min(1e-8)
        fv = fv / norm.pow(0.12)
        fv = _unit(fv.flatten(2))
        fv[:, 0] *= 1.32
        return _unit(fv.flatten(1))


class _PatchView(_View):
    def __init__(self, frontend, kind):
        super().__init__(frontend)
        self.kind = kind
        self.bins = 8
        self.frequency_bins = 8
        self.stride = 2

        settings = (
            (16, 8, 11, 6, 40, 512, 32.0, 0.28, 0.095, 0.092),
            (28, 12, 23, 8, 64, 512, 42.0, 0.28, 0.111, 0.092),
            (20, 10, 17, 7, 48, 384, 35.0, 0.32, 0.090, 0.080),
            (40, 16, 33, 9, 80, 448, 45.0, 0.24, 0.118, 0.110),
        )
        (
            self.freq_width,
            self.freq_order,
            self.time_width,
            self.time_order,
            self.dimension,
            self.clusters,
            self.temperature,
            exponent,
            self.time_sigma,
            freq_sigma,
        ) = settings[kind]

        if kind >= 2:
            self.extra = True
            self.short = kind == 2
            self.warps = (
                (1.0, 0.40),
                (0.94, 0.17),
                (1.06, 0.17),
                (0.97, 0.13),
                (1.03, 0.13),
            )

        self.whitening = _Whitening(self.dimension, exponent)
        self.time_basis = _basis(
            self.time_width, self.time_order, self.device
        )
        self.freq_basis = _dct(
            self.freq_width, self.freq_order, self.device
        )
        fw = torch.hann_window(
            self.freq_width + 2, periodic=False, device=self.device
        )[1:-1]
        self.freq_basis = _unit(self.freq_basis * (0.45 + 0.55 * fw))
        self.frequency_centers = (
            torch.arange(16, device=self.device, dtype=torch.float32) + 0.5
        ) / 16.0
        target = (
            torch.arange(8, device=self.device, dtype=torch.float32) + 0.5
        ) / 8.0
        fd = (self.frequency_centers[:, None] - target[None, :]) / freq_sigma
        self.frequency_pool = (-0.5 * fd.square()).exp()
        self.frequency_pool /= self.frequency_pool.sum(0, keepdim=True)
        self.time_centers = target
        self.size = self.bins * self.frequency_bins * self.clusters

        left = self.freq_width // 2 - 2
        indexes = torch.arange(
            -left, 64 + self.freq_width - 4 - left, device=self.device
        )
        indexes = torch.where(indexes < 0, -indexes - 1, indexes)
        indexes = torch.where(indexes >= 64, 127 - indexes, indexes)
        self.frequency_index = indexes.long()

    def descriptors(self, analysis):
        standard, enhanced, position, weights, pcen, tight = analysis
        if self.kind == 0:
            x = 0.72 * standard + 0.28 * enhanced
        elif self.kind == 1:
            x = 0.23 * standard + 0.77 * enhanced
        elif self.kind == 2:
            x = 0.55 * pcen + 0.30 * enhanced + 0.15 * standard
            position = 0.76 * tight + 0.24 * position
            weights = weights.pow(1.25)
        else:
            x = 0.49 * standard + 0.34 * enhanced + 0.17 * pcen
            position = 0.45 * tight + 0.55 * position

        t = _temporal(x, self.time_basis, self.stride)
        t = t.index_select(1, self.frequency_index)
        patches = t.unfold(1, self.freq_width, 4)
        coeff = patches @ self.freq_basis.T
        coeff = coeff.permute(0, 2, 1, 3, 4).contiguous().flatten(3)
        coeff[..., 0] *= 0.35 if self.kind < 2 else 0.24
        coeff = coeff / (
            coeff.square().mean(3, keepdim=True) + 0.35
        ).sqrt()
        return coeff, position[:, ::self.stride], weights[:, ::self.stride]

    def learn(self, X, indices, rng):
        raw = self.sample_descriptors(X, indices, rng, 88, 64)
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
                labels = (part @ centers.T).argmax(1)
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
                (counts < 2.0)[:, None], z[replacements], _unit(sums)
            )

        for _ in range(3):
            sums = torch.zeros_like(centers)
            for start in range(0, len(z), 16384):
                part = z[start:start + 16384]
                memberships = (
                    (part @ centers.T) * (self.temperature * 1.5)
                ).softmax(1)
                sums.addmm_(memberships.T, part)
            centers = _unit(sums)

        self.centroids = centers.T.contiguous()

    def encode_analysis(self, analysis):
        raw, position, weights = self.descriptors(analysis)
        b, t, f, d = raw.shape
        z = _unit(self.whitening.transform(raw)).reshape(
            b * t * f, self.dimension
        )
        logits = z @ self.centroids
        logits *= self.temperature
        membership = logits.softmax(1).reshape(b, t, f, self.clusters)
        del logits, z, raw

        if self.kind == 1:
            position = (
                0.78 * position
                + 0.22 * self.frontend.absolute[::self.stride]
            )

        time_distance = (
            position[:, :, None] - self.time_centers[None, None, :]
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

        histogram = (histogram + 1e-9).pow(
            0.44 if self.kind < 2 else 0.48
        )
        histogram = _unit(histogram)
        return _unit(histogram.flatten(1))


class _PackedFeatures:
    def __init__(self, n, width, device):
        self.device = device
        self.width = width
        self.values = torch.empty(
            (n, width), dtype=torch.int8, device=device
        )
        self.scale = torch.empty(
            (n, 1), dtype=torch.float32, device=device
        )

    def put(self, start, x):
        end = start + len(x)
        scale = x.abs().amax(1, keepdim=True).clamp_min(1e-10) / 127.0
        q = (x / scale).round_().clamp_(-127, 127).to(torch.int8)
        self.values[start:end].copy_(q)
        self.scale[start:end].copy_(scale)

    def get(self, start, end):
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        x = self.values[start:end].to(dtype)
        x.mul_(self.scale[start:end].to(dtype))
        return x

    def expand(self):
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        data = torch.empty(
            self.values.shape, dtype=dtype, device=self.device
        )
        for start in range(0, len(data), 2048):
            end = min(start + 2048, len(data))
            data[start:end].copy_(self.get(start, end))
        self.values = None
        self.scale = None
        return data


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def _empty_cache(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _dot(self, a, b):
        if a.dtype == torch.float16:
            return torch.mm(a, b.T, out_dtype=torch.float32)
        return a @ b.T

    def _train_features(self, view, X, order):
        n = len(order)
        data = _PackedFeatures(n, view.size, self.device)
        batch = 96 if isinstance(view, _PatchView) else 160
        if self.device.type == "cpu":
            batch = 12
        total = torch.zeros(view.size, device=self.device)

        for start in range(0, n, batch):
            ids = order[start:start + batch]
            power = self.frontend.spectrum(X[ids], view.short)
            f = view.encode_power(power)
            total.add_(f.sum(0))
            data.put(start, f)

        view.center = total / n
        for start in range(0, n, 1024):
            end = min(start + 1024, n)
            z = data.get(start, end).float()
            z = _unit(z - view.center)
            data.put(start, z)

        return data

    def _kernel(self, similarities):
        combined = similarities[0] * self.weights[0]
        for j in range(1, len(similarities)):
            combined.add_(similarities[j], alpha=self.weights[j])

        q = self.quadratic
        c = self.cubic
        separate = self.separate
        result = combined * (
            1.0
            + (1.0 - separate) * combined * (q + c * combined)
        )
        for j, s in enumerate(similarities):
            result.add_(
                s.square() * (q + c * s),
                alpha=separate * self.weights[j],
            )
        result.mul_(self.kernel_scale)
        result.add_(self.kernel_bias)
        return result

    def _build_kernel(self, data, n):
        block = self.block
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        strips = [
            torch.empty(
                (min(block, n - start), n),
                device=self.device,
                dtype=dtype,
            )
            for start in range(0, n, block)
        ]

        for i, left in enumerate(range(0, n, block)):
            right = min(left + block, n)
            references = [x.get(left, right) for x in data]
            for j in range(i, len(strips)):
                bottom = j * block
                top = min(bottom + block, n)
                similarities = []
                for k, x in enumerate(data):
                    rows = references[k] if j == i else x.get(bottom, top)
                    similarities.append(self._dot(references[k], rows))
                    del rows
                entry = self._kernel(similarities)
                if i == j:
                    entry.diagonal().fill_(1.0 + self.kernel_bias)
                strips[i][:, bottom:top].copy_(entry)
                if i != j:
                    strips[j][:, left:right].copy_(entry.T)
                del similarities, entry
            del references
        return strips

    def _svm_solution(self, strips, class_ids, rng):
        n = len(class_ids)
        classes = self.classes
        block = self.block
        group = 96 if self.device.type == "cuda" else 32
        alpha = torch.zeros((n, classes), device=self.device)
        scores = torch.zeros_like(alpha)
        denominator = torch.arange(
            1, classes + 1, device=self.device, dtype=torch.float32
        )[None, :]
        diagonal = 1.0 + self.kernel_bias
        regularizer = 0.035
        epochs = 23 if self.device.type == "cuda" else 10

        for epoch in range(epochs):
            strip_order = rng.permutation(len(strips))
            for strip_id in strip_order:
                strip_id = int(strip_id)
                strip = strips[strip_id]
                offset = strip_id * block
                permutation = torch.as_tensor(
                    rng.permutation(len(strip)),
                    dtype=torch.long,
                    device=self.device,
                )

                for start in range(0, len(strip), group):
                    local = permutation[start:start + group]
                    ids = local + offset
                    rows = strip.index_select(0, local)
                    old = alpha.index_select(0, ids)
                    y = class_ids.index_select(0, ids)[:, None]
                    prediction = scores.index_select(0, ids)

                    b = (diagonal * old - prediction) / (
                        diagonal + regularizer
                    )
                    positive = b.gather(1, y) + 1.0 / (
                        diagonal + regularizer
                    )
                    b.scatter_(1, y, float("inf"))
                    negative = b.sort(dim=1).values[:, :-1]
                    prefix = torch.cat((positive, negative), 1).cumsum(1)
                    threshold = (prefix / denominator).amin(
                        1, keepdim=True
                    )
                    proposal = (b - threshold).clamp_max_(0.0)
                    proposal.scatter_(1, y, positive - threshold)

                    submatrix = rows.index_select(1, ids).float()
                    submatrix.diagonal().zero_()
                    bound = submatrix.square().sum().sqrt()
                    relaxation = (
                        1.45 * (diagonal + regularizer)
                        / (diagonal + regularizer + bound)
                    ).clamp_max(0.90)
                    delta = (proposal - old) * relaxation
                    alpha.index_copy_(0, ids, old + delta)

                    if rows.dtype == torch.float16:
                        update = torch.mm(
                            rows.T,
                            delta.to(torch.float16),
                            out_dtype=torch.float32,
                        )
                    else:
                        update = rows.T @ delta
                    scores.add_(update)

            if epoch in (7, 15):
                for i, strip in enumerate(strips):
                    start = i * block
                    end = start + len(strip)
                    if strip.dtype == torch.float16:
                        scores[start:end] = torch.mm(
                            strip,
                            alpha.to(torch.float16),
                            out_dtype=torch.float32,
                        )
                    else:
                        scores[start:end] = strip @ alpha

        return alpha

    def _to_panels(self, strips, n, regularizer):
        panels = [None] * len(strips)
        for j in range(len(strips) - 1, -1, -1):
            left = j * self.block
            strip = strips[j]
            width = len(strip)
            panel = torch.empty(
                (n - left, width),
                device=self.device,
                dtype=torch.float32,
            )
            panel.copy_(strip[:, left:].T)
            panel[:width].diagonal().add_(regularizer)
            panels[j] = panel
            strips[j] = None
            del strip, panel
            if j % 5 == 0:
                self._empty_cache()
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
            _PatchView(self.frontend, 3),
        ]
        self.block = 3072 if self.device.type == "cuda" else 768
        self.weights = (0.185, 0.165, 0.195, 0.180, 0.145, 0.130)
        self.quadratic = 1.65
        self.cubic = 0.70
        self.separate = 0.32
        self.kernel_scale = 1.0 / (
            1.0 + self.quadratic + self.cubic
        )
        self.kernel_bias = 0.0025

        learning_indices = rng.choice(
            n, min(n, 5376), replace=False
        )
        packed = []
        for view in self.views:
            view.learn(X_train, learning_indices, rng)
            self._empty_cache()
            features = self._train_features(view, X_train, order)
            packed.append(features)
            del features
            self._empty_cache()

        strips = self._build_kernel(packed, n)
        self._empty_cache()

        svm_coef = self._svm_solution(strips, class_ids, rng)
        self._empty_cache()

        self.prior = labels.mean(0)
        target = labels - self.prior
        panels = self._to_panels(strips, n, 0.065)
        del strips
        self._empty_cache()

        ridge_coef = self._solve_panels(panels, target)
        del panels
        self._empty_cache()

        self.coef = 0.57 * ridge_coef + 0.43 * svm_coef
        self.intercept = 0.57 * self.prior
        del ridge_coef, svm_coef

        self.training_features = []
        for j in range(len(packed)):
            features = packed[j].expand()
            packed[j] = None
            self.training_features.append(features)
            del features
            self._empty_cache()

        self.predict_batch = 16 if self.device.type == "cuda" else 1
        return self

    def _predict_fixed(self, X):
        power = self.frontend.spectrum(X)
        short_power = self.frontend.spectrum(X, True)
        features = []

        for view, train in zip(self.views, self.training_features):
            raw = view.encode_power(short_power if view.short else power)
            f = _unit(raw - view.center)
            features.append(f.to(train.dtype))

        scores = self.intercept[None, :].expand(len(X), -1).clone()
        n = len(self.coef)
        for start in range(0, n, 16384):
            end = min(start + 16384, n)
            similarities = [
                self._dot(test, train[start:end])
                for test, train in zip(features, self.training_features)
            ]
            kernel = self._kernel(similarities)
            scores.addmm_(kernel, self.coef[start:end])

        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        if isinstance(X, np.ndarray):
            X = np.ascontiguousarray(X)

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
