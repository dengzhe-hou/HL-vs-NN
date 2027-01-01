import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x / x.square().sum(dim=dim, keepdim=True).clamp_min(1e-12).sqrt()


def _power(x, exponent=0.5):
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
    w = 0.35 + 0.65 * w
    d = d * w[None, :]
    d[1:] -= d[1:].sum(1, keepdim=True) * (
        d[:1] / d[0].sum()
    )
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
    patches = z.unfold(-1, basis.shape[1], stride)
    return patches @ basis.T


class _Acoustics:
    def __init__(self, device):
        self.device = device
        self.window = torch.hann_window(400, device=device)
        self.cepstrum = _dct(64, 32, device)
        self.time = torch.arange(100, device=device, dtype=torch.float32)
        self.filters = {}

        hz = torch.arange(257, device=device, dtype=torch.float32) * 31.25
        low = math.log1p(35.0 / 700.0)
        high = math.log1p(7800.0 / 700.0)
        edges = 700.0 * (
            torch.linspace(low, high, 66, device=device).exp() - 1.0
        )

        for warp in (1.0, 0.94, 1.06, 0.97, 1.03):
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
        absolute = (self.time + 0.5) / 100.0
        position = 0.88 * aligned + 0.12 * absolute
        position = position.clamp(-0.45, 1.45)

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
        self.scale = x.square().mean(0).clamp_min(1e-6).sqrt()
        self.scale = self.scale.clamp_min(self.scale.mean() * 0.08)
        x = x / self.scale
        covariance = (x.T @ x) / max(1, len(x) - 1)
        eigenvalues, vectors = torch.linalg.eigh(covariance)
        v = eigenvalues[-self.dimension:]
        v = v.clamp_min(v.mean().clamp_min(1e-5) * 0.02)
        self.projection = vectors[:, -self.dimension:] / v.pow(
            self.exponent
        )[None, :]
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
            self.basis = _temporal_basis( nine := 9, 4, self.device)
            self.ncep = 26
        else:
            self.basis = _temporal_basis(23, 6, self.device)
            self.ncep = 21
        self.centers = (
            torch.arange(5, device=self.device, dtype=torch.float32) + 0.5
        ) / 5.0
        self.size = 6 * 2 * self.components * self.dimension

    def descriptors(self, analysis):
        standard, enhanced, position, weights = analysis
        if self.kind == 0:
            x = standard
        else:
            x = 0.72 * enhanced + 0.28 * standard

        cep = self.frontend.cepstrum[:self.ncep] @ x
        z = _temporal_transform(cep, self.basis)
        z = z.permute(0, 2, 3, 1).contiguous().flatten(2)

        if self.kind == 0:
            auxiliary = self.frontend.cepstrum[:10] @ enhanced
        else:
            auxiliary = self.frontend.cepstrum[:10] @ standard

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
            a = self.frontend.analyze(power)
            z, _, w = self.descriptors(a)
            n = min(64, z.shape[1])
            random_scores = torch.as_tensor(
                rng.random((len(ids), z.shape[1]), dtype=np.float32),
                device=self.device,
            )
            keys = random_scores.clamp_min(1e-8).log() / (w + 0.08)
            selected = keys.topk(n, 1).indices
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
        self.var = overall[None, :].expand(k, -1).clone()
        self.pi = z.new_full((k,), 1.0 / k)

        for iteration in range(27):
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

            dead = count < max(2.0, len(z) * 0.00004)
            if iteration < 20:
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
            position = (
                0.78 * position
                + 0.22 * (self.frontend.time + 0.5) / 100.0
            )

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

    def encode_power(self, power):
        result = None
        for warp, weight in (
            (1.0, 0.46),
            (0.94, 0.17),
            (1.06, 0.17),
            (0.97, 0.10),
            (1.03, 0.10),
        ):
            a = self.frontend.analyze(power, warp)
            f = self.encode_analysis(a)
            if result is None:
                result = f * weight
            else:
                result.add_(f, alpha=weight)
        return _unit(result)


class _PatchView:
    def __init__(self, frontend, kind):
        self.frontend = frontend
        self.device = frontend.device
        self.kind = kind
        self.clusters = 512
        self.bins = 8
        self.frequency_bins = 8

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

        self.frequency_centers = (
            torch.arange(16, device=self.device, dtype=torch.float32) + 0.5
        ) / 16.0
        target = (
            torch.arange(8, device=self.device, dtype=torch.float32) + 0.5
        ) / 8.0
        fd = (self.frequency_centers[:, None] - target[None, :]) / 0.092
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
        coeff = coeff.permute(0, 2, 1, 3, 4).contiguous()
        coeff = coeff.flatten(3)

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
            analysis = self.frontend.analyze(power)
            raw, _, w = self.descriptors(analysis)
            b, t, f, d = raw.shape
            probabilities = (w[:, :, None] + 0.15).expand(-1, -1, f)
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

        for iteration in range(24):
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

        for _ in range(3):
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
        del logits

        if self.kind == 1:
            absolute = (self.frontend.time[::2] + 0.5) / 100.0
            position = 0.78 * position + 0.22 * absolute

        time_distance = (
            position[:, :, None] - self.time_centers[None, None, :]
        ) / (0.095 if self.kind == 0 else 0.111)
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

        histogram = (histogram + 1e-9).pow(0.44)
        histogram = _unit(histogram)
        return _unit(histogram.flatten(1))

    def encode_power(self, power):
        result = None
        for warp, weight in (
            (1.0, 0.44),
            (0.94, 0.16),
            (1.06, 0.16),
            (0.97, 0.12),
            (1.03, 0.12),
        ):
            a = self.frontend.analyze(power, warp)
            f = self.encode_analysis(a)
            if result is None:
                result = f * weight
            else:
                result.add_(f, alpha=weight)
        return _unit(result)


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
        encoded = torch.empty(
            (n, view.size), dtype=dtype, device=self.device
        )
        batch = 96 if isinstance(view, _PatchView) else 160
        if self.device.type == "cpu":
            batch = 16

        total = torch.zeros(view.size, device=self.device)
        for start in range(0, n, batch):
            power = self.frontend.spectrum(X[start:start + batch])
            f = view.encode_power(power)
            encoded[start:start + len(f)].copy_(f)
            total += f.sum(0)

        view.center = total / n
        for start in range(0, n, 1024):
            z = encoded[start:start + 1024].float()
            z = _unit(z - view.center)
            encoded[start:start + len(z)].copy_(z)

        if offload and self.device.type == "cuda":
            return encoded.cpu()
        return encoded

    def _feature_slice(self, data, start, end):
        x = data[start:end]
        if x.device != self.device:
            x = x.to(self.device)
        return x

    def _feature_indices(self, data, indices):
        if data.device.type == "cpu":
            ids = torch.as_tensor(indices, dtype=torch.long)
            return data.index_select(0, ids).to(self.device)
        ids = torch.as_tensor(
            indices, dtype=torch.long, device=self.device
        )
        return data.index_select(0, ids)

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

        if separate == 0.0:
            return combined * (
                1.0 + combined * (quadratic + cubic * combined)
            )

        result = combined * (
            1.0
            + (1.0 - separate) * combined * (
                quadratic + cubic * combined
            )
        )
        for j in range(len(similarities)):
            s = similarities[j]
            result.add_(
                s.square() * (quadratic + cubic * s),
                alpha=separate * weights[j],
            )
        return result

    def _choose_kernel(self, data, labels, rng):
        n = len(labels)
        default = ((0.29, 0.23, 0.26, 0.22), 1.0, 0.5, 0.35, 0.18)
        if n < 1200:
            return default

        if self.device.type == "cuda":
            train_size = min(16384, int(n * 0.77))
            valid_size = min(3072, n - train_size)
        else:
            train_size = min(2400, int(n * 0.77))
            valid_size = min(600, n - train_size)

        indices = rng.choice(
            n, train_size + valid_size, replace=False
        )
        train_idx = indices[:train_size]
        valid_idx = indices[train_size:]
        train_labels = labels[train_idx]
        valid_labels = labels[valid_idx].argmax(1)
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

        best_score = float("inf")
        best = default

        def evaluate(weights, q, c, separate, regularizers):
            nonlocal best_score, best
            matrix = self._kernel(grams, weights, q, c, separate)
            training = matrix[:train_size]
            validation = matrix[train_size:]
            training.diagonal().fill_(1.0 + q + c)

            for regularizer in regularizers:
                a = training.clone()
                a.diagonal().add_(regularizer)
                l, info = torch.linalg.cholesky_ex(a, check_errors=False)
                del a
                if int(info.item()) != 0:
                    del l
                    continue
                coef = torch.cholesky_solve(target, l)
                del l
                score = validation @ coef + prior
                correct = (score.argmax(1) == valid_labels).float().mean()
                row = torch.arange(valid_size, device=self.device)
                true_score = score[row, valid_labels]
                losses = []
                for temperature in (10.0, 15.0, 22.0, 32.0, 46.0, 68.0):
                    loss = (
                        torch.logsumexp(score * temperature, 1)
                        - true_score * temperature
                    ).mean()
                    losses.append(loss)
                cross_entropy = torch.stack(losses).min()
                criterion = float(
                    (1.0 - correct + 0.085 * cross_entropy).item()
                )
                if criterion < best_score:
                    best_score = criterion
                    best = (weights, q, c, separate, regularizer)

        balanced = (0.29, 0.23, 0.26, 0.22)
        for q, c, separate in (
            (0.0, 0.0, 0.0),
            (0.45, 0.0, 0.25),
            (1.0, 0.5, 0.35),
            (1.8, 1.4, 0.35),
            (2.5, 3.0, 0.65),
        ):
            evaluate(balanced, q, c, separate, (0.04, 0.35))

        _, q, c, separate, lam = best
        for weights in (
            (0.39, 0.31, 0.17, 0.13),
            (0.18, 0.14, 0.36, 0.32),
            (0.36, 0.14, 0.36, 0.14),
            (0.17, 0.33, 0.17, 0.33),
            (0.25, 0.25, 0.25, 0.25),
        ):
            evaluate(weights, q, c, separate, (lam,))

        weights, q, c, separate, lam = best
        evaluate(weights, q, c, separate, (0.012, 0.12, 0.8))
        return best

    def _build_panels(self, data):
        n = data[0].shape[0]
        block = self.block
        weights, q, c, separate, _ = self.kernel_parameters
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
                1.0 + q + c + self.kernel_parameters[4]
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
        ]
        self.block = 4096 if self.device.type == "cuda" else 1024
        learning_indices = rng.choice(
            n, min(n, 4608), replace=False
        )
        self.training_features = []

        for j, view in enumerate(self.views):
            view.learn(X_train, learning_indices, rng)
            self._empty_cache()
            features = self._train_features(
                view, X_train, offload=(j == 0 and n > 30000)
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

        self.predict_batch = 16 if self.device.type == "cuda" else 1
        self._empty_cache()
        return self

    def _predict_fixed(self, X):
        power = self.frontend.spectrum(X)
        features = []
        for view, train in zip(self.views, self.training_features):
            raw = view.encode_power(power)
            features.append(_unit(raw - view.center).to(train.dtype))

        weights, q, c, separate, _ = self.kernel_parameters
        scores = self.prior[None, :].expand(len(X), -1).clone()
        n = len(self.coef)
        for start in range(0, n, 8192):
            end = min(start + 8192, n)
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
                        (batch, 16000), dtype=part.dtype, device=part.device
                    )
                    padded[:count] = part
                part = padded
            predictions.append(self._predict_fixed(part)[:count])

        return torch.cat(predictions).cpu().numpy()
