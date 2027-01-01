import math
import numpy as np
import torch


def _normalize(x, dim=-1, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min(eps))


def _power(x):
    return x.sign() * x.abs().sqrt()


def _windows(x, size, stride=1):
    b, h, w, c = x.shape
    z = x.unfold(1, size, stride).unfold(2, size, stride)
    return z.permute(0, 1, 2, 4, 5, 3).reshape(
        b, z.shape[1], z.shape[2], size * size * c
    )


def _pool_matrix(side, width, stride, device):
    centers = torch.arange(
        0, side - width + 1, stride, device=device, dtype=torch.float32
    ) + (width - 1) * 0.5
    coords = torch.arange(side, device=device, dtype=torch.float32)
    delta = coords[None, :] - centers[:, None]
    weights = torch.exp(-0.5 * (delta / (width * 0.38)) ** 2)
    weights = weights * (delta.abs() <= (width - 1) * 0.5)
    weights = weights / weights.sum(1, keepdim=True)
    return torch.einsum("ai,bj->abij", weights, weights).reshape(
        centers.numel() ** 2, side ** 2
    ).contiguous()


def _spatial_matrix(side, grid, device, include_global=True, sigma=0.53):
    axis = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    distance = (axis[None, :] - centers[:, None]) * grid
    w = torch.exp(-0.5 * (distance / sigma) ** 2)
    w = w / w.sum(0, keepdim=True)
    p = torch.einsum("ai,bj->abij", w, w).reshape(grid * grid, side * side)
    if include_global:
        p = torch.cat((torch.ones_like(p[:1]), p), dim=0)
    return (p / p.sum(1, keepdim=True)).contiguous()


def _resampling_matrix(scale, device):
    axis = torch.arange(32, device=device, dtype=torch.float32)
    locations = (axis - 15.5) / scale + 15.5
    support = torch.arange(-8, 40, device=device, dtype=torch.float32)
    distance = (locations[:, None] - support[None, :]).abs()
    distance = distance * min(1.0, scale)
    a = -0.65
    inner = (
        (a + 2.0) * distance.pow(3)
        - (a + 3.0) * distance.square()
        + 1.0
    )
    outer = (
        a * distance.pow(3)
        - 5.0 * a * distance.square()
        + 8.0 * a * distance
        - 4.0 * a
    )
    interpolation = torch.where(
        distance < 1.0,
        inner,
        torch.where(distance < 2.0, outer, torch.zeros_like(distance)),
    )
    reflected = support.abs()
    reflected = torch.where(reflected > 31, 62 - reflected, reflected).long()
    matrix = torch.zeros((32, 32), device=device)
    matrix.index_add_(1, reflected, interpolation)
    return (matrix / matrix.sum(1, keepdim=True)).contiguous()


class _Views:
    def __init__(self, device):
        self.matrices = (
            _resampling_matrix(1.145, device),
            _resampling_matrix(0.905, device),
        )
        self.weights = (0.52, 0.275, 0.205)

    def resample(self, x, matrix):
        b = len(x)
        z = x.permute(0, 3, 1, 2).reshape(b * 3, 32, 32)
        z = torch.matmul(matrix, z)
        z = torch.matmul(z, matrix.T)
        return z.reshape(b, 3, 32, 32).permute(0, 2, 3, 1).clamp_(0, 1)

    def make(self, images):
        x = images.float().mul_(1.0 / 255.0)
        scales = [x]
        for matrix in self.matrices:
            scales.append(self.resample(x, matrix))
        x = torch.cat(scales, dim=0)
        return torch.cat((x, x.flip(2)), dim=0)

    def combine(self, features, n):
        d = features.shape[-1]
        z = features.reshape(2, 3, n, d)
        z = z[0] + z[1]
        return _normalize(
            z[0] * self.weights[0]
            + z[1] * self.weights[1]
            + z[2] * self.weights[2]
        )


class _PCA:
    def __init__(self, dims, whitening, floor):
        self.dims = dims
        self.whitening = whitening
        self.floor = floor

    def fit(self, x):
        x = x.reshape(-1, x.shape[-1])
        self.mean = x.mean(0)
        d = x.shape[1]
        cov = torch.zeros((d, d), device=x.device, dtype=torch.float32)
        for start in range(0, len(x), 8192):
            z = x[start:start + 8192] - self.mean
            cov.addmm_(z.T, z)
        cov.div_(max(1, len(x) - 1))
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0)[:self.dims].clamp_min(1e-10)
        vectors = vectors.flip(1)[:, :self.dims]
        regularizer = values.mean() * self.floor
        scale = (values + regularizer).pow(-0.5 * self.whitening)
        self.matrix = (vectors * scale[None, :]).contiguous()
        self.bias = -(self.mean @ self.matrix)
        self.multiplier = math.sqrt(self.matrix.shape[1])
        return self

    def transform(self, x):
        shape = x.shape
        z = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        z = _normalize(z) * self.multiplier
        return z.reshape(*shape[:-1], -1)


def _spherical_kmeans(x, k, generator, iterations=23):
    x = _normalize(x)
    n, d = x.shape
    device = x.device
    if n >= k:
        ids = torch.randperm(n, generator=generator, device=device)[:k]
    else:
        ids = torch.randint(n, (k,), generator=generator, device=device)
    centers = x[ids].clone()
    ones = torch.ones(min(n, 8192), device=device, dtype=x.dtype)
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device)
        transposed = centers.T.contiguous()
        for start in range(0, n, 8192):
            batch = x[start:start + 8192]
            similarities = batch @ transposed
            labels = similarities.argmax(1)
            sums.index_add_(0, labels, batch)
            counts.index_add_(0, labels, ones[:len(batch)])
        replacements = x[torch.randint(n, (k,), generator=generator, device=device)]
        centers = torch.where(
            (counts > 1)[:, None], _normalize(sums), replacements
        )
    return centers.contiguous()


class _Fisher:
    def __init__(self, components, second_dims, temperature=1.30):
        self.k = components
        self.second_dims = second_dims
        self.temperature = temperature

    def _prepare(self):
        inv = self.variance.reciprocal()
        linear = (self.means * inv).T.contiguous()
        quadratic = (-0.5 * inv).T.contiguous()
        offset = (
            self.prior.log()
            - 0.5 * (self.means.square() * inv + self.variance.log()).sum(1)
        )
        self.inv_std = inv.sqrt()
        self.inv_prior = self.prior.rsqrt()
        self.logit_matrix = (
            torch.cat((linear, quadratic), dim=0) / self.temperature
        ).contiguous()
        self.logit_bias = offset / self.temperature

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        xx = torch.cat((z, z.square()), dim=1)
        logits = torch.addmm(self.logit_bias, xx, self.logit_matrix)
        return logits.softmax(-1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        self.d = x.shape[1]
        self.second_dims = min(self.second_dims, self.d)
        n = len(x)
        device = x.device
        centers = _spherical_kmeans(x, self.k, generator, iterations=18)
        self.means = centers * (math.sqrt(self.d) * 0.68)
        global_var = x.var(0, unbiased=False).clamp_min(0.03)
        self.variance = global_var[None, :].expand(self.k, -1).clone() * 0.70
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)
        for iteration in range(23):
            self._prepare()
            counts = torch.zeros(self.k, device=device)
            sums = torch.zeros_like(self.means)
            squares = torch.zeros_like(self.means)
            for start in range(0, n, 8192):
                batch = x[start:start + 8192]
                q = self.posterior(batch)
                counts.add_(q.sum(0))
                sums.addmm_(q.T, batch)
                squares.addmm_(q.T, batch.square())
            denom = counts[:, None].clamp_min(1e-5)
            means = sums / denom
            variance = squares / denom - means.square()
            variance = 0.88 * variance + 0.12 * global_var[None, :]
            variance = torch.maximum(variance, 0.095 * global_var[None, :] + 0.012)
            empty = counts < max(4.0, n / self.k * 0.007)
            replacements = x[
                torch.randint(n, (self.k,), generator=generator, device=device)
            ]
            self.means = torch.where(empty[:, None], replacements * 0.75, means)
            self.variance = torch.where(
                empty[:, None], global_var[None, :] * 0.70, variance
            )
            self.prior = counts + 0.002 * n / self.k
            self.prior = self.prior / self.prior.sum()
        self._prepare()
        self.output_dims = self.k * (1 + self.d + self.second_dims)
        return self

    def encode(self, x, spatial, q=None):
        b, length, d = x.shape
        if q is None:
            q = self.posterior(x)
        regions = spatial.shape[0]
        weighted = q.transpose(1, 2)[:, None, :, :] * spatial[None, :, None, :]
        weighted = weighted.reshape(b, regions * self.k, length)
        moments = torch.cat((x, x[:, :, :self.second_dims].square()), dim=2)
        stats = torch.bmm(weighted, moments).reshape(
            b, regions, self.k, d + self.second_dims
        )
        mass = weighted.sum(2).reshape(b, regions, self.k, 1)
        first_raw = stats[..., :d]
        first = (first_raw - mass * self.means) * self.inv_std
        sd = self.second_dims
        second = (
            stats[..., d:]
            - 2.0 * first_raw[..., :sd] * self.means[:, :sd]
            + mass * self.means[:, :sd].square()
        ) / self.variance[:, :sd] - mass
        zero = (mass - self.prior[None, None, :, None]) * 1.5
        fv = torch.cat((zero, first, second * 0.7071067811865476), dim=-1)
        fv = fv * self.inv_prior[None, None, :, None]
        fv = _power(fv)
        fv = fv * torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.025)
        fv = _normalize(fv.flatten(2))
        if regions == 5:
            fv[:, 0].mul_(1.28)
        return _normalize(fv.flatten(1))

    def local_statistics(self, x, q, pooling, dims=8):
        b, length, d = x.shape
        z = x[:, :, :dims]
        weighted = q[:, :, :, None] * z[:, :, None, :]
        weighted = weighted.reshape(b, length, self.k * dims)
        first = torch.matmul(pooling, weighted).reshape(
            b, pooling.shape[0], self.k, dims
        )
        mass = torch.matmul(pooling, q)
        first = (
            first - mass[..., None] * self.means[:, :dims]
        ) * self.inv_std[:, :dims]
        first = first * self.inv_prior[None, None, :, None].sqrt()
        return _normalize(_power(first).flatten(2))


class _VisualVocabulary:
    def __init__(self, size, softness=3.25):
        self.size = size
        self.softness = softness

    def fit(self, x, generator):
        z = _normalize(x)
        centers = _spherical_kmeans(z, self.size, generator, iterations=25)
        sample = z[:min(len(z), 16384)]
        top = (sample @ centers.T).topk(12, dim=1).values
        gap = (top[:, 0] - top[:, 7]).median()
        self.temperature = float((gap / self.softness).clamp(0.013, 0.085).item())
        self.matrix = (centers.T / self.temperature).contiguous()
        return self

    def encode(self, x):
        return (_normalize(x) @ self.matrix).softmax(-1)


class _PolynomialVocabulary:
    def __init__(self, size, power=5):
        self.size = size
        self.power = power

    def fit(self, x, generator):
        z = _normalize(x)
        centers = _spherical_kmeans(z, self.size, generator, iterations=24)
        self.matrix = centers.T.contiguous()
        return self

    def encode(self, x):
        similarities = (_normalize(x) @ self.matrix).clamp_min_(0)
        squared = similarities.square()
        if self.power == 5:
            codes = squared.square() * similarities
        elif self.power == 6:
            codes = squared.square() * squared
        else:
            codes = squared.square()
        return _normalize(codes)


class _Descriptor:
    def __init__(self, mode, device):
        self.mode = mode
        self.device = device
        self.opponent = torch.tensor(
            [
                [0.5773502692, 0.7071067812, 0.4082482905],
                [0.5773502692, -0.7071067812, 0.4082482905],
                [0.5773502692, 0.0, -0.8164965809],
            ],
            dtype=torch.float32,
            device=device,
        )
        angles = torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 8)
        self.directions = torch.stack((angles.cos(), angles.sin()), dim=0)
        signed_angles = torch.arange(
            8, device=device, dtype=torch.float32
        ) * (math.pi / 4)
        self.signed_directions = torch.stack(
            (signed_angles.cos(), signed_angles.sin()), dim=0
        )
        if mode == 0:
            self.side = 27
            self.pool_width = 5
            self.pool_stride = 2
        elif mode == 1:
            self.side = 13
            self.pool_width = 3
            self.pool_stride = 1
        elif mode == 2:
            self.side = 12
            self.pool_width = 3
            self.pool_stride = 1
        else:
            self.side = 24
            self.pool_width = 6
            self.pool_stride = 2

    def _gradient(self, x):
        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        dx[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        dx[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        dy[:, 1:-1] = x[:, 2:] - x[:, :-2]
        dy[:, 0] = x[:, 1] - x[:, 0]
        dy[:, -1] = x[:, -1] - x[:, -2]
        return dx, dy

    def _orientations(self, gx, gy):
        magnitude = (gx.square() + gy.square() + 1e-10).sqrt()
        direction = torch.cat((gx, gy), dim=-1) / magnitude
        unsigned = (direction @ self.directions).square()
        unsigned = unsigned.square().square().square()
        unsigned = unsigned / unsigned.sum(-1, keepdim=True).clamp_min(1e-8)
        signed = (direction @ self.signed_directions).clamp_min_(0)
        signed = signed.square().square()
        signed = signed / signed.sum(-1, keepdim=True).clamp_min(1e-8)
        return unsigned, signed, magnitude

    def _dense_gradient(self, x, opponent):
        dx, dy = self._gradient(x)
        energy = dx.square() + dy.square()
        strongest = energy.argmax(-1, keepdim=True)
        gx = dx.gather(-1, strongest)
        gy = dy.gather(-1, strongest)
        gx = 0.72 * gx + 0.28 * dx.mean(-1, keepdim=True)
        gy = 0.72 * gy + 0.28 * dy.mean(-1, keepdim=True)
        unsigned, signed, magnitude = self._orientations(gx, gy)
        magnitude = (magnitude + 0.002).sqrt()
        gradient = torch.cat((unsigned, signed * 0.85), dim=-1) * magnitude
        pixel = torch.cat((gradient, opponent, opponent.square()), dim=-1)
        cells = pixel.unfold(1, 3, 1).unfold(2, 3, 1).mean((-1, -2))
        patches = cells.unfold(1, 7, 1).unfold(2, 7, 1)
        patches = patches[..., ::3, ::3]
        patches = patches.permute(0, 1, 2, 4, 5, 3).reshape(
            len(x), 24, 24, 9, 22
        )
        hog = patches[..., :16]
        hog = _normalize(hog.flatten(3))
        hog = _normalize(hog.clamp_max(0.24))
        color = patches[..., 16:19]
        mean = color.mean(3, keepdim=True)
        variance = (
            patches[..., 19:22].mean(3, keepdim=True) - mean.square()
        ).clamp_min_(0)
        residual = (color - mean) * torch.rsqrt(
            variance.mean(-1, keepdim=True) + 0.0018
        )
        residual = residual.flatten(3) * 0.065
        contrast = (variance.squeeze(3) + 0.0008).log() * 0.035
        brightness = (mean[..., 0] - 0.86) * 0.20
        chroma = mean[..., 1:].squeeze(3) * 0.52
        return torch.cat((hog, residual, brightness, chroma, contrast), dim=-1)

    def raw(self, x):
        opponent = x @ self.opponent
        if self.mode == 0:
            patches = _windows(opponent, 6)
            patches = patches.reshape(len(x), 27, 27, 36, 3)
            means = patches.mean(3, keepdim=True)
            residual = patches - means
            variance = residual.square().mean((3, 4), keepdim=True)
            residual = residual * torch.rsqrt(variance + 0.0014)
            mean_color = means.squeeze(3)
            mean_color = torch.cat(
                (
                    (mean_color[..., :1] - 0.86) * 2.2,
                    mean_color[..., 1:] * 5.5,
                ),
                dim=-1,
            )
            contrast = (variance.squeeze(3) + 0.0002).log() * 0.46
            return torch.cat(
                (residual.flatten(3), mean_color * 2.0, contrast), dim=-1
            )

        if self.mode == 3:
            return self._dense_gradient(x, opponent)

        dx, dy = self._gradient(x)
        energy = dx.square() + dy.square()
        strongest = energy.argmax(-1, keepdim=True)
        gx = dx.gather(-1, strongest)
        gy = dy.gather(-1, strongest)
        if self.mode == 2:
            gx = 0.55 * gx + 0.45 * dx.mean(-1, keepdim=True)
            gy = 0.55 * gy + 0.45 * dy.mean(-1, keepdim=True)
        unsigned, signed, magnitude = self._orientations(gx, gy)
        orientation_features = torch.cat((unsigned, signed * 0.65), dim=-1) * magnitude
        pixel = torch.cat((orientation_features, opponent, opponent.square()), dim=-1)
        if self.mode == 1:
            cells = pixel.reshape(len(x), 16, 2, 16, 2, 22).mean((2, 4))
        else:
            cells = pixel.unfold(1, 4, 2).unfold(2, 4, 2).mean((-1, -2))
        patches = _windows(cells, 4)
        patches = patches.reshape(len(x), self.side, self.side, 16, 22)
        hog = patches[..., :16]
        hog = hog / (hog.sum((3, 4), keepdim=True) + 0.035)
        hog = hog.clamp_min_(0).sqrt_()
        hog = _normalize(hog.flatten(3))
        color = patches[..., 16:19]
        mean = color.mean(3, keepdim=True)
        color_variance = (
            patches[..., 19:22].mean(3, keepdim=True) - mean.square()
        ).clamp_min_(0)
        variation = color - mean
        variation = variation * torch.rsqrt(
            color_variance.mean(-1, keepdim=True) + 0.0025
        )
        variation = variation.flatten(3) * 0.069
        brightness = (mean[..., 0] - 0.86) * 0.42
        chroma = mean[..., 1:].squeeze(3) * 0.9
        contrast = (color_variance.squeeze(3) + 0.0008).log() * 0.047
        if self.mode == 1:
            return torch.cat(
                (hog, variation, brightness, chroma, contrast), dim=-1
            )
        return torch.cat(
            (hog, variation * 1.25, brightness * 1.3, chroma * 1.3, contrast),
            dim=-1,
        )


class _Pipeline:
    def __init__(self, mode, device, generator, views):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.views = views
        self.descriptor = _Descriptor(mode, device)
        side = self.descriptor.side
        self.base_spatial = _spatial_matrix(side, 2, device)
        self.hist_spatial = _spatial_matrix(
            side, 3, device, include_global=False, sigma=0.50
        )
        self.pooling = _pool_matrix(
            side, self.descriptor.pool_width, self.descriptor.pool_stride, device
        )
        self.pooled_side = math.isqrt(self.pooling.shape[0])
        self.upper_side = self.pooled_side - 2
        self.upper_spatial = _spatial_matrix(self.upper_side, 2, device)
        self.word_spatial = _spatial_matrix(
            self.upper_side, 3, device, include_global=False, sigma=0.57
        )
        self.deep_pooling = _pool_matrix(self.upper_side, 3, 1, device)
        self.deep_pooled_side = self.upper_side - 2
        self.deep_side = self.deep_pooled_side - 2
        self.deep_spatial = _spatial_matrix(
            self.deep_side, 2, device, sigma=0.63
        )

        self.base_pca = _PCA(
            40, (0.78, 0.60, 0.60, 0.68)[mode], 0.055
        )
        self.base_fisher = _Fisher(64, 40, 1.32)
        self.vocabulary = _VisualVocabulary(768)
        self.pool_pca = _PCA(72, 0.58, 0.045)
        self.upper_pca = _PCA(56, 0.66, 0.055)
        self.upper_fisher = _Fisher(80, 16, 1.38)
        self.upper_words = _PolynomialVocabulary(1536, 5)
        self.deep_pool_pca = _PCA(80, 0.48, 0.055)
        self.deep_pca = _PCA(80, 0.58, 0.06)
        self.deep_words = _PolynomialVocabulary(1024, 6)
        self.sample_batch = (48, 96, 96, 48)[mode]
        self.batch = (16, 32, 32, 16)[mode]
        self.dims = (
            64 * 81 * 5,
            768 * 9,
            80 * 73 * 5,
            1536 * 9,
            1024 * 5,
        )

    def _sample(self, images, transform, count, per_image):
        n = min(len(images), (count + per_image - 1) // per_image)
        permutation = torch.randperm(
            len(images), generator=self.generator, device=self.device
        )[:n]
        samples = []
        for start in range(0, n, self.sample_batch):
            batch = images[permutation[start:start + self.sample_batch]]
            batch = batch.float().mul_(1.0 / 255.0)
            flip = torch.rand(
                len(batch), 1, 1, 1, generator=self.generator, device=self.device
            ) < 0.5
            batch = torch.where(flip, batch.flip(2), batch)
            z = transform(batch)
            z = z.reshape(len(batch), -1, z.shape[-1])
            indices = torch.randint(
                z.shape[1],
                (len(batch), per_image),
                device=self.device,
                generator=self.generator,
            )
            selected = z.gather(1, indices[..., None].expand(-1, -1, z.shape[-1]))
            samples.append(selected.flatten(0, 1).contiguous())
        return torch.cat(samples, dim=0)[:count]

    def _base(self, images):
        raw = self.descriptor.raw(images)
        z = self.base_pca.transform(raw)
        return z.reshape(len(images), -1, z.shape[-1])

    def _pooled_from_base(self, base, q, words):
        histogram = torch.matmul(self.pooling, words)
        histogram = _normalize(histogram.clamp_min_(0).sqrt_())
        local = self.base_fisher.local_statistics(base, q, self.pooling, 8)
        return torch.cat((histogram, local * 0.80), dim=-1)

    def _pooled(self, images):
        base = self._base(images)
        q = self.base_fisher.posterior(base)
        words = self.vocabulary.encode(base)
        return self._pooled_from_base(base, q, words)

    def _upper_input_from_pool(self, pooled):
        z = self.pool_pca.transform(pooled)
        z = z.reshape(len(z), self.pooled_side, self.pooled_side, -1)
        return _windows(z, 3)

    def _upper_input(self, images):
        return self._upper_input_from_pool(self._pooled(images))

    def _upper(self, images):
        upper = self.upper_pca.transform(self._upper_input(images))
        return upper.reshape(len(images), -1, upper.shape[-1])

    def _deep_pool_from_codes(self, codes):
        z = torch.matmul(self.deep_pooling, codes)
        return _normalize(z.clamp_min_(0).sqrt_())

    def _deep_pool(self, images):
        upper = self._upper(images)
        codes = self.upper_words.encode(upper)
        return self._deep_pool_from_codes(codes)

    def _deep_input_from_pool(self, pooled):
        z = self.deep_pool_pca.transform(pooled)
        z = z.reshape(len(z), self.deep_pooled_side, self.deep_pooled_side, -1)
        return _windows(z, 3)

    def _deep_input(self, images):
        return self._deep_input_from_pool(self._deep_pool(images))

    def fit(self, images):
        raw = self._sample(images, self.descriptor.raw, 168000, 24)
        self.base_pca.fit(raw)
        base_sample = self.base_pca.transform(raw)
        del raw
        self.base_fisher.fit(base_sample, self.generator)
        self.vocabulary.fit(base_sample, self.generator)
        del base_sample

        pooled = self._sample(images, self._pooled, 128000, 20)
        self.pool_pca.fit(pooled)
        del pooled

        upper = self._sample(images, self._upper_input, 156000, 24)
        self.upper_pca.fit(upper)
        upper_sample = self.upper_pca.transform(upper)
        del upper
        self.upper_fisher.fit(upper_sample, self.generator)
        self.upper_words.fit(upper_sample, self.generator)
        del upper_sample

        deep_pooled = self._sample(images, self._deep_pool, 98000, 16)
        self.deep_pool_pca.fit(deep_pooled)
        del deep_pooled

        deep_input = self._sample(images, self._deep_input, 112000, 16)
        self.deep_pca.fit(deep_input)
        deep_sample = self.deep_pca.transform(deep_input)
        del deep_input
        self.deep_words.fit(deep_sample, self.generator)
        del deep_sample
        return self

    def _encode_views(self, images):
        base = self._base(images)
        q = self.base_fisher.posterior(base)
        first = self.base_fisher.encode(base, self.base_spatial, q)
        words = self.vocabulary.encode(base)
        hist = torch.matmul(self.hist_spatial, words)
        hist = _normalize(hist.clamp_min_(0).sqrt_())
        hist = _normalize(hist.flatten(1))
        pooled = self._pooled_from_base(base, q, words)
        del words, q, base

        upper_input = self._upper_input_from_pool(pooled)
        del pooled
        upper = self.upper_pca.transform(upper_input)
        del upper_input
        upper = upper.reshape(len(images), -1, upper.shape[-1])
        second = self.upper_fisher.encode(upper, self.upper_spatial)
        upper_codes = self.upper_words.encode(upper)
        del upper

        upper_hist = torch.matmul(self.word_spatial, upper_codes)
        upper_hist = _normalize(upper_hist.clamp_min_(0).sqrt_())
        upper_hist = _normalize(upper_hist.flatten(1))

        deep_pool = self._deep_pool_from_codes(upper_codes)
        del upper_codes
        deep_input = self._deep_input_from_pool(deep_pool)
        del deep_pool
        deep = self.deep_pca.transform(deep_input)
        del deep_input
        deep = deep.reshape(len(images), -1, deep.shape[-1])
        deep_codes = self.deep_words.encode(deep)
        deep_hist = torch.matmul(self.deep_spatial, deep_codes)
        deep_hist = _normalize(deep_hist.clamp_min_(0).sqrt_())
        deep_hist[:, 0].mul_(1.25)
        deep_hist = _normalize(deep_hist.flatten(1))
        return first, hist, second, upper_hist, deep_hist

    def encode_prepared(self, views, n):
        blocks = self._encode_views(views)
        return tuple(self.views.combine(x, n) for x in blocks)

    def encode(self, images):
        return self.encode_prepared(self.views.make(images), len(images))


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.banks = []
        self.means = []
        self.graph = None

    def _center_bank(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, dtype=torch.float32, device=self.device)
        for start in range(0, n, 512):
            mean.add_(bank[start:start + 512].float().sum(0))
        mean.div_(n)
        for start in range(0, n, 512):
            z = bank[start:start + 512].float()
            bank[start:start + 512].copy_(_normalize(z - mean))
        return mean

    def _block_kernel(self, x):
        return x * (0.89 + 0.11 * x)

    def _gram_add(self, gram, bank, weight):
        n = bank.shape[0]
        block = 1024 if self.device.type == "cuda" else 256
        transposed = bank.T
        for start in range(0, n, block):
            end = min(n, start + block)
            if self.device.type == "cuda":
                values = torch.mm(
                    bank[start:end], transposed, out_dtype=torch.float32
                )
            else:
                values = torch.mm(bank[start:end], transposed)
            values.mul_(values.mul(0.11).add_(0.89))
            gram[start:end].add_(values, alpha=weight)
            del values

    def _kernel(self, x):
        return x * (0.735 + x * (0.215 + 0.05 * x))

    def _solve(self, gram, targets):
        n = len(gram)
        for start in range(0, n, 768):
            part = gram[start:start + 768]
            part.copy_(self._kernel(part))
        gram.diagonal().add_(0.135)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.30)
            factor = torch.linalg.cholesky(gram)
        intermediate = torch.linalg.solve_triangular(
            factor, targets, upper=False
        )
        result = torch.linalg.solve_triangular(
            factor.T, intermediate, upper=True
        )
        return result.contiguous()

    def _fit_pipeline(self, pipeline, images):
        pipeline.fit(images)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        banks = [
            torch.empty(
                (self.n, d), device=self.device, dtype=self.storage_dtype
            )
            for d in pipeline.dims
        ]
        for start in range(0, self.n, pipeline.batch):
            end = min(self.n, start + pipeline.batch)
            features = pipeline.encode(images[start:end])
            for bank, z in zip(banks, features):
                bank[start:end].copy_(z)
            del features, z
        means = [self._center_bank(bank) for bank in banks]
        return banks, means

    def _fit_kernel(self, targets):
        n = self.n
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        offload = self.device.type == "cuda" and n >= 24000
        for i in range(len(self.banks)):
            for j, weight in enumerate(self.weights[i]):
                self._gram_add(gram, self.banks[i][j], weight)
            if offload and i < 2:
                self.banks[i] = [bank.cpu() for bank in self.banks[i]]
                torch.cuda.empty_cache()

        self.alpha = self._solve(gram, targets)
        del gram
        if offload:
            torch.cuda.empty_cache()
            for i in range(2):
                self.banks[i] = [
                    bank.to(self.device) for bank in self.banks[i]
                ]

    def _scores(self, images):
        b = len(images)
        prepared = self.views.make(images)
        similarities = torch.zeros(
            (b, self.n), device=self.device, dtype=torch.float32
        )
        for pipeline, banks, means, weights in zip(
            self.pipelines, self.banks, self.means, self.weights
        ):
            blocks = pipeline.encode_prepared(prepared, b)
            for z, bank, mean, weight in zip(blocks, banks, means, weights):
                z = _normalize(z - mean).to(self.storage_dtype)
                if self.device.type == "cuda":
                    values = torch.mm(z, bank.T, out_dtype=torch.float32)
                else:
                    values = torch.mm(z, bank.T)
                similarities.add_(self._block_kernel(values), alpha=weight)
            del blocks
        return self._kernel(similarities) @ self.alpha + self.class_mean

    def _prepare_inference(self):
        self.graph = None
        if self.device.type != "cuda":
            return
        self.static_image = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self.static_image).argmax(1)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.static_result = self._scores(self.static_image).argmax(1)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.graph = None
        self.pipelines = []
        self.banks = []
        self.means = []
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.cuda.empty_cache()

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.n = len(labels)
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        indices = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        targets = torch.zeros(
            (self.n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, indices[:, None], 1.0)
        self.class_mean = targets.mean(0)
        targets.sub_(self.class_mean)
        self.storage_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self.views = _Views(self.device)
        self.weights = (
            (0.069, 0.035, 0.098, 0.060, 0.033),
            (0.069, 0.034, 0.095, 0.061, 0.033),
            (0.048, 0.024, 0.066, 0.042, 0.023),
            (0.048, 0.025, 0.066, 0.046, 0.025),
        )
        total_weight = sum(sum(row) for row in self.weights)
        self.weights = tuple(
            tuple(weight / total_weight for weight in row)
            for row in self.weights
        )

        for mode in range(4):
            pipeline = _Pipeline(mode, self.device, self.generator, self.views)
            banks, means = self._fit_pipeline(pipeline, images)
            self.pipelines.append(pipeline)
            self.banks.append(banks)
            self.means.append(means)
            del banks, means
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        del images, indices
        self._fit_kernel(targets)
        del targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize(self.device)
        self._prepare_inference()
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None, ...]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(len(X), self.classes[0], dtype=self.classes.dtype)

        images = torch.as_tensor(
            np.ascontiguousarray(X), device=self.device, dtype=torch.uint8
        )
        if self.graph is not None:
            if len(images) == 1:
                self.static_image.copy_(images)
                self.graph.replay()
                indices = self.static_result.cpu().numpy()
            else:
                results = torch.empty(
                    len(images), device=self.device, dtype=torch.long
                )
                for i in range(len(images)):
                    self.static_image.copy_(images[i:i + 1])
                    self.graph.replay()
                    results[i:i + 1].copy_(self.static_result)
                indices = results.cpu().numpy()
        else:
            results = [
                self._scores(images[i:i + 1]).argmax(1)
                for i in range(len(images))
            ]
            indices = torch.cat(results).cpu().numpy()
        return self.classes[indices]
