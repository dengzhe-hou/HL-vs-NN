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
    axis = torch.arange(side, device=device, dtype=torch.float32)
    centers = torch.arange(
        0, side - width + 1, stride, device=device, dtype=torch.float32
    ) + (width - 1) * 0.5
    delta = axis[None, :] - centers[:, None]
    weights = torch.exp(-0.5 * (delta / (width * 0.38)).square())
    weights.mul_(delta.abs() <= (width - 1) * 0.5)
    weights.div_(weights.sum(1, keepdim=True))
    return torch.einsum("ai,bj->abij", weights, weights).reshape(
        centers.numel() ** 2, side ** 2
    ).contiguous()


def _spatial_matrix(side, grid, device, include_global=True, sigma=0.53):
    axis = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    distance = (axis[None, :] - centers[:, None]) * grid
    w = torch.exp(-0.5 * (distance / sigma).square())
    w.div_(w.sum(0, keepdim=True))
    p = torch.einsum("ai,bj->abij", w, w).reshape(grid * grid, side * side)
    if include_global:
        p = torch.cat((torch.ones_like(p[:1]), p), dim=0)
    return (p / p.sum(1, keepdim=True)).contiguous()


def _resampling_matrix(scale, device):
    pos = torch.arange(32, device=device, dtype=torch.float32)
    source = (pos - 15.5) / scale + 15.5
    extended = torch.arange(-5, 37, device=device, dtype=torch.float32)
    width = max(1.0, 1.0 / scale)
    weights = (1.0 - (source[:, None] - extended[None, :]).abs() / width).clamp_min_(0)
    indices = extended.long()
    indices = torch.where(indices < 0, -indices, indices)
    indices = torch.where(indices > 31, 62 - indices, indices)
    result = torch.zeros(32, 32, device=device, dtype=torch.float32)
    result.index_add_(1, indices, weights)
    return (result / result.sum(1, keepdim=True)).contiguous()


class _Views:
    def __init__(self, device):
        self.device = device
        self.zoom = _resampling_matrix(1.145, device)
        self.shrink = _resampling_matrix(0.895, device)
        self.weights = (1.0, 0.66, 0.43)
        self.count = 6

    def resize(self, x, matrix):
        b = len(x)
        z = torch.matmul(matrix, x.reshape(b, 32, 96))
        z = z.reshape(b, 32, 32, 3).transpose(1, 2)
        z = torch.matmul(matrix, z.reshape(b, 32, 96))
        return z.reshape(b, 32, 32, 3).transpose(1, 2).contiguous()

    def make(self, images):
        x = images.float()
        a = self.resize(x, self.zoom)
        b = self.resize(x, self.shrink)
        views = torch.cat((x, a, b), dim=0)
        return torch.cat((views, views.flip(2)), dim=0)

    def combine(self, x, n):
        x = x.reshape(2, 3, n, -1)
        x = x[0] + x[1]
        return _normalize(x[0] + self.weights[1] * x[1] + self.weights[2] * x[2])

    def sample(self, images, generator):
        x = images.float()
        choices = torch.rand(
            (len(images), 1, 1, 1), device=self.device, generator=generator
        )
        z = self.resize(x, self.zoom)
        s = self.resize(x, self.shrink)
        x = torch.where(choices < 0.25, z, x)
        x = torch.where(choices > 0.84, s, x)
        flip = torch.rand(
            (len(images), 1, 1, 1), device=self.device, generator=generator
        ) < 0.5
        return torch.where(flip, x.flip(2), x)


class _PCA:
    def __init__(self, dims, whitening, floor):
        self.dims = dims
        self.whitening = whitening
        self.floor = floor

    def fit(self, x):
        x = x.reshape(-1, x.shape[-1])
        mean = x.mean(0)
        d = x.shape[1]
        cov = torch.zeros((d, d), device=x.device, dtype=torch.float32)
        for start in range(0, len(x), 8192):
            z = x[start:start + 8192] - mean
            cov.addmm_(z.T, z)
        cov.div_(max(1, len(x) - 1))
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0)[:self.dims].clamp_min(1e-10)
        vectors = vectors.flip(1)[:, :self.dims]
        regularizer = values.mean() * self.floor
        scale = (values + regularizer).pow(-0.5 * self.whitening)
        self.matrix = (vectors * scale[None, :]).contiguous()
        self.bias = -(mean @ self.matrix)
        self.multiplier = math.sqrt(self.matrix.shape[1])
        return self

    def transform(self, x):
        shape = x.shape
        z = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        z = _normalize(z) * self.multiplier
        return z.reshape(*shape[:-1], -1)


def _spherical_kmeans(x, k, generator, iterations=20):
    x = _normalize(x)
    n, d = x.shape
    device = x.device
    if n >= k:
        ids = torch.randperm(n, generator=generator, device=device)[:k]
    else:
        ids = torch.randint(n, (k,), generator=generator, device=device)
    centers = x[ids].clone()
    chunk = 8192 if k <= 1024 else 4096
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device)
        matrix = centers.T.contiguous()
        for start in range(0, n, chunk):
            batch = x[start:start + chunk]
            labels = (batch @ matrix).argmax(1)
            sums.index_add_(0, labels, batch)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=x.dtype))
        replacements = x[torch.randint(n, (k,), generator=generator, device=device)]
        centers = torch.where((counts > 1)[:, None], _normalize(sums), replacements)
    return centers.contiguous()


class _Fisher:
    def __init__(self, components, second_dims, temperature=1.30):
        self.k = components
        self.second_dims = second_dims
        self.temperature = temperature

    def _prepare(self):
        inv = self.variance.reciprocal()
        linear = (self.means * inv).T
        quadratic = (-0.5 * inv).T
        offset = self.prior.log() - 0.5 * (
            self.means.square() * inv + self.variance.log()
        ).sum(1)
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
        centers = _spherical_kmeans(x, self.k, generator, iterations=17)
        self.means = centers * (math.sqrt(self.d) * 0.68)
        global_var = x.var(0, unbiased=False).clamp_min(0.03)
        self.variance = global_var[None, :].expand(self.k, -1).clone() * 0.70
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)
        for iteration in range(21):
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
            variance = 0.89 * variance + 0.11 * global_var[None, :]
            variance = torch.maximum(variance, 0.090 * global_var[None, :] + 0.012)
            empty = counts < max(3.0, n / self.k * 0.007)
            replacements = x[
                torch.randint(n, (self.k,), generator=generator, device=device)
            ]
            self.means = torch.where(empty[:, None], replacements * 0.75, means)
            self.variance = torch.where(
                empty[:, None], global_var[None, :] * 0.70, variance
            )
            self.prior = counts + 0.002 * n / self.k
            self.prior.div_(self.prior.sum())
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
        sd = self.second_dims
        moments = torch.cat((x, x[:, :, :sd].square()), dim=2)
        stats = torch.bmm(weighted, moments).reshape(b, regions, self.k, d + sd)
        mass = weighted.sum(2).reshape(b, regions, self.k, 1)
        first_raw = stats[..., :d]
        first = (first_raw - mass * self.means) * self.inv_std
        second = (
            stats[..., d:]
            - 2.0 * first_raw[..., :sd] * self.means[:, :sd]
            + mass * self.means[:, :sd].square()
        ) / self.variance[:, :sd] - mass
        zero = (mass - self.prior[None, None, :, None]) * 1.5
        fv = torch.cat((zero, first, second * 0.7071067811865476), dim=-1)
        fv = _power(fv * self.inv_prior[None, None, :, None])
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
    def __init__(self, size):
        self.size = size

    def fit(self, x, generator):
        z = _normalize(x)
        centers = _spherical_kmeans(z, self.size, generator, iterations=25)
        sample = z[:min(len(z), 16384)]
        top = (sample @ centers.T).topk(12, dim=1).values
        gap = (top[:, 0] - top[:, 7]).median()
        temperature = float((gap / 3.25).clamp(0.013, 0.085).item())
        self.matrix = (centers.T / temperature).contiguous()
        return self

    def encode(self, x):
        return (_normalize(x) @ self.matrix).softmax(-1)


class _KernelVocabulary:
    def __init__(self, size, exponent):
        self.size = size
        self.exponent = exponent

    def fit(self, x, generator):
        z = _normalize(x)
        centers = _spherical_kmeans(z, self.size, generator, iterations=18)
        self.matrix = centers.T.contiguous()
        sample = z[:min(8192, len(z))]
        values = (sample @ self.matrix).topk(48, dim=1).values
        self.threshold = float(
            (values[:, -1].median() * 0.40).clamp(0.045, 0.19).item()
        )
        return self

    def encode(self, x):
        z = _normalize(x) @ self.matrix
        z.sub_(self.threshold).clamp_min_(0)
        if self.exponent == 4:
            z.square_().square_()
        elif self.exponent == 5:
            z = z.square().square() * z
        else:
            z.pow_(self.exponent)
        return _normalize(z, eps=1e-20)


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
        else:
            self.side = 12
            self.pool_width = 3
            self.pool_stride = 1

    def raw(self, images):
        x = images.float() * (1.0 / 255.0)
        opponent = x @ self.opponent
        if self.mode == 0:
            patches = _windows(opponent, 6).reshape(len(x), 27, 27, 36, 3)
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

        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        dx[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        dx[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        dy[:, 1:-1] = x[:, 2:] - x[:, :-2]
        dy[:, 0] = x[:, 1] - x[:, 0]
        dy[:, -1] = x[:, -1] - x[:, -2]
        energy = dx.square() + dy.square()
        strongest = energy.argmax(-1, keepdim=True)
        gx = dx.gather(-1, strongest)
        gy = dy.gather(-1, strongest)
        if self.mode == 2:
            gx = 0.55 * gx + 0.45 * dx.mean(-1, keepdim=True)
            gy = 0.55 * gy + 0.45 * dy.mean(-1, keepdim=True)
        magnitude = (gx.square() + gy.square() + 1e-10).sqrt()
        direction = torch.cat((gx, gy), dim=-1) / magnitude
        unsigned = (direction @ self.directions).square()
        unsigned = unsigned.square().square().square()
        unsigned = unsigned / unsigned.sum(-1, keepdim=True).clamp_min(1e-8)
        signed = (direction @ self.signed_directions).clamp_min_(0)
        signed = signed.square().square()
        signed = signed / signed.sum(-1, keepdim=True).clamp_min(1e-8)
        grad = torch.cat((unsigned, signed * 0.65), dim=-1) * magnitude
        pixel = torch.cat((grad, opponent, opponent.square()), dim=-1)
        if self.mode == 1:
            cells = pixel.reshape(len(x), 16, 2, 16, 2, 22).mean((2, 4))
        else:
            cells = pixel.unfold(1, 4, 2).unfold(2, 4, 2).mean((-1, -2))
        patches = _windows(cells, 4)
        patches = patches.reshape(len(x), self.side, self.side, 16, 22)
        hog = patches[..., :16]
        hog = hog / (hog.sum((3, 4), keepdim=True) + 0.035)
        hog = _normalize(hog.clamp_min_(0).sqrt_().flatten(3))
        color = patches[..., 16:19]
        mean = color.mean(3, keepdim=True)
        color_variance = (
            patches[..., 19:22].mean(3, keepdim=True) - mean.square()
        ).clamp_min_(0)
        variation = (color - mean) * torch.rsqrt(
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
        self.hist_spatial = _spatial_matrix(side, 3, device, False, 0.51)
        self.pooling = _pool_matrix(
            side, self.descriptor.pool_width, self.descriptor.pool_stride, device
        )
        self.pooled_side = math.isqrt(self.pooling.shape[0])
        self.upper_side = self.pooled_side - 2
        self.upper_spatial = _spatial_matrix(self.upper_side, 2, device)
        self.upper_hist_spatial = _spatial_matrix(
            self.upper_side, 4, device, False, 0.64
        )
        self.upper_pooling = _pool_matrix(self.upper_side, 3, 1, device)
        self.middle_side = self.upper_side - 2
        self.deep_side = self.middle_side - 2
        self.deep_spatial = _spatial_matrix(
            self.deep_side, 3, device, False, 0.69
        )
        self.base_pca = _PCA(40, 0.78 if mode == 0 else 0.60, 0.055)
        self.base_fisher = _Fisher(64, 40, 1.32)
        self.vocabulary = _VisualVocabulary(1024)
        self.pool_pca = _PCA(80, 0.58, 0.045)
        self.upper_pca = _PCA(64, 0.64, 0.055)
        self.upper_fisher = _Fisher(96, 16, 1.38)
        self.upper_words = _KernelVocabulary(3072, 5)
        self.middle_pca = _PCA(96, 0.48, 0.060)
        self.deep_pca = _PCA(112, 0.53, 0.065)
        self.deep_words = _KernelVocabulary(3072, 4)
        self.middle_channels = 1536
        self.sample_batch = 32 if mode == 0 else 64
        self.batch = 12 if mode == 0 else 24
        self.extra_dims = (3072 * 16, 3072 * 9)

    def _sample(self, images, transform, count, per_image):
        n = min(len(images), (count + per_image - 1) // per_image)
        permutation = torch.randperm(
            len(images), generator=self.generator, device=self.device
        )[:n]
        samples = []
        for start in range(0, n, self.sample_batch):
            batch = images[permutation[start:start + self.sample_batch]]
            batch = self.views.sample(batch, self.generator)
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
        z = self.upper_pca.transform(self._upper_input(images))
        return z.reshape(len(images), -1, z.shape[-1])

    def _middle_from_words(self, words):
        z = torch.matmul(
            self.upper_pooling, words[..., :self.middle_channels]
        )
        return _normalize(z.clamp_min_(0).sqrt_())

    def _middle(self, images):
        upper = self._upper(images)
        return self._middle_from_words(self.upper_words.encode(upper))

    def _deep_input_from_middle(self, middle):
        z = self.middle_pca.transform(middle)
        z = z.reshape(len(z), self.middle_side, self.middle_side, -1)
        return _windows(z, 3)

    def _deep_input(self, images):
        return self._deep_input_from_middle(self._middle(images))

    def fit(self, images):
        raw = self._sample(images, self.descriptor.raw, 176000, 28)
        self.base_pca.fit(raw)
        base_sample = self.base_pca.transform(raw)
        del raw
        self.base_fisher.fit(base_sample, self.generator)
        self.vocabulary.fit(base_sample, self.generator)
        del base_sample

        pooled = self._sample(images, self._pooled, 128000, 24)
        self.pool_pca.fit(pooled)
        del pooled

        upper = self._sample(images, self._upper_input, 168000, 24)
        self.upper_pca.fit(upper)
        upper_sample = self.upper_pca.transform(upper)
        del upper
        self.upper_fisher.fit(upper_sample, self.generator)
        self.upper_words.fit(upper_sample, self.generator)
        del upper_sample

        middle = self._sample(images, self._middle, 108000, 20)
        self.middle_pca.fit(middle)
        del middle

        deep = self._sample(images, self._deep_input, 128000, 16)
        self.deep_pca.fit(deep)
        deep_sample = self.deep_pca.transform(deep)
        del deep
        self.deep_words.fit(deep_sample, self.generator)
        del deep_sample

        self.dims = (
            self.base_fisher.output_dims * 5,
            self.vocabulary.size * 9,
            self.upper_fisher.output_dims * 5,
        )
        return self

    def _extra_from_upper(self, upper):
        words = self.upper_words.encode(upper)
        hist = torch.matmul(self.upper_hist_spatial, words)
        hist = _normalize(hist.clamp_min_(0).sqrt_())
        hist = _normalize(hist.flatten(1))

        middle = self._middle_from_words(words)
        del words
        deep_input = self._deep_input_from_middle(middle)
        deep = self.deep_pca.transform(deep_input)
        deep = deep.reshape(len(deep), -1, deep.shape[-1])
        deep_words = self.deep_words.encode(deep)
        deep_hist = torch.matmul(self.deep_spatial, deep_words)
        deep_hist = _normalize(deep_hist.clamp_min_(0).sqrt_())
        deep_hist = _normalize(deep_hist.flatten(1))
        return hist, deep_hist

    def _encode_views(self, images, include_main, include_extra):
        base = self._base(images)
        q = self.base_fisher.posterior(base)
        words = self.vocabulary.encode(base)
        if include_main:
            first = self.base_fisher.encode(base, self.base_spatial, q)
            hist = torch.matmul(self.hist_spatial, words)
            hist = _normalize(hist.clamp_min_(0).sqrt_())
            hist = _normalize(hist.flatten(1))
        pooled = self._pooled_from_base(base, q, words)
        del words, q, base
        upper_input = self._upper_input_from_pool(pooled)
        upper = self.upper_pca.transform(upper_input)
        upper = upper.reshape(len(images), -1, upper.shape[-1])
        del upper_input, pooled
        if include_main:
            second = self.upper_fisher.encode(upper, self.upper_spatial)
            main = (first, hist, second)
        else:
            main = ()
        if include_extra:
            extra = self._extra_from_upper(upper)
        else:
            extra = ()
        return main + extra

    def encode(self, images, include_main=True, include_extra=True):
        n = len(images)
        views = self.views.make(images)
        blocks = self._encode_views(views, include_main, include_extra)
        return tuple(self.views.combine(x, n) for x in blocks)


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.banks = []
        self.means = []
        self.extra_means = []
        self.primal = []
        self.graph = None

    def _center_bank(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, dtype=torch.float32, device=self.device)
        for start in range(0, n, 384):
            mean.add_(bank[start:start + 384].float().sum(0))
        mean.div_(n)
        for start in range(0, n, 384):
            part = bank[start:start + 384]
            z = part.float()
            part.copy_(_normalize(z - mean))
        return mean

    def _gram_add(self, gram, bank, weight):
        n = bank.shape[0]
        block = 1024 if self.cuda else 256
        matrix = bank.T
        for start in range(0, n, block):
            end = min(n, start + block)
            if self.cuda:
                values = torch.mm(
                    bank[start:end], matrix, out_dtype=torch.float32
                )
                gram[start:end].add_(values, alpha=weight)
                del values
            else:
                gram[start:end].addmm_(bank[start:end], matrix, alpha=weight)

    def _kernel(self, x):
        return x * (0.65 + x * (0.28 + 0.07 * x))

    def _apply_kernel(self, gram):
        for start in range(0, len(gram), 768):
            part = gram[start:start + 768]
            part.copy_(self._kernel(part))

    def _solve(self, gram, targets):
        gram.diagonal().add_(0.105)
        if self.cuda:
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.28)
            if self.cuda:
                torch.cuda.empty_cache()
            factor = torch.linalg.cholesky(gram)
        intermediate = torch.linalg.solve_triangular(
            factor, targets, upper=False
        )
        result = torch.linalg.solve_triangular(
            factor.T, intermediate, upper=True
        )
        return result.contiguous()

    def _allocate_banks(self, dims):
        return [
            torch.empty(
                (self.n, d), device=self.device, dtype=self.storage_dtype
            )
            for d in dims
        ]

    def _fill_banks(self, pipeline, images, banks, main, extra):
        for start in range(0, self.n, pipeline.batch):
            end = min(self.n, start + pipeline.batch)
            features = pipeline.encode(images[start:end], main, extra)
            for bank, z in zip(banks, features):
                bank[start:end].copy_(z)
            del features, z

    def _fit_main(self, images, gram):
        for mode in range(3):
            pipeline = _Pipeline(
                mode, self.device, self.generator, self.views
            ).fit(images)
            self.pipelines.append(pipeline)
            banks = self._allocate_banks(pipeline.dims)
            self._fill_banks(pipeline, images, banks, True, False)
            means = []
            for bank, weight in zip(banks, self.weights[mode]):
                means.append(self._center_bank(bank))
                self._gram_add(gram, bank, weight)
            self.banks.append(banks)
            self.means.append(means)
            if self.cuda:
                torch.cuda.empty_cache()
        self._apply_kernel(gram)

    def _fit_extra_gram(self, images, gram):
        for mode, pipeline in enumerate(self.pipelines):
            banks = self._allocate_banks(pipeline.extra_dims)
            self._fill_banks(pipeline, images, banks, False, True)
            means = []
            for bank, weight in zip(banks, self.extra_weights[mode]):
                means.append(self._center_bank(bank))
                self._gram_add(gram, bank, weight)
            self.extra_means.append(means)
            del banks, bank
            if self.cuda:
                torch.cuda.empty_cache()

    def _fit_primal(self, images):
        for mode, pipeline in enumerate(self.pipelines):
            banks = self._allocate_banks(pipeline.extra_dims)
            self._fill_banks(pipeline, images, banks, False, True)
            matrices = []
            for bank, mean, weight in zip(
                banks, self.extra_means[mode], self.extra_weights[mode]
            ):
                d = bank.shape[1]
                matrix = torch.zeros(
                    (d, self.alpha.shape[1]),
                    device=self.device,
                    dtype=torch.float32,
                )
                for start in range(0, self.n, 512):
                    end = min(self.n, start + 512)
                    z = _normalize(bank[start:end].float() - mean)
                    if self.cuda:
                        z = z.half().float()
                    matrix.addmm_(z.T, self.alpha[start:end], alpha=weight)
                matrices.append(matrix)
                del matrix, z
            self.primal.append(matrices)
            del banks, bank
            if self.cuda:
                torch.cuda.empty_cache()

    def _scores(self, images):
        b = len(images)
        similarities = torch.zeros(
            (b, self.n), device=self.device, dtype=torch.float32
        )
        scores = torch.zeros(
            (b, self.alpha.shape[1]), device=self.device, dtype=torch.float32
        )
        for mode, pipeline in enumerate(self.pipelines):
            blocks = pipeline.encode(images, True, True)
            for z, bank, mean, weight in zip(
                blocks[:3],
                self.banks[mode],
                self.means[mode],
                self.weights[mode],
            ):
                z = _normalize(z - mean).to(self.storage_dtype)
                if self.cuda:
                    values = torch.mm(z, bank.T, out_dtype=torch.float32)
                    similarities.add_(values, alpha=weight)
                else:
                    similarities.addmm_(z, bank.T, alpha=weight)
            for z, mean, matrix in zip(
                blocks[3:], self.extra_means[mode], self.primal[mode]
            ):
                z = _normalize(z - mean)
                scores.addmm_(z, matrix)
            del blocks
        scores.addmm_(self._kernel(similarities), self.alpha)
        return scores + self.class_mean

    def _capture(self, example):
        self.graph_input = example.clone()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self.graph_input).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.graph_output = self._scores(self.graph_input).argmax(1)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        torch.set_num_threads(1)
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.n = len(labels)
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        self.storage_dtype = torch.float16 if self.cuda else torch.float32
        self.views = _Views(self.device)
        self.weights = (
            (0.108, 0.064, 0.178),
            (0.118, 0.066, 0.186),
            (0.086, 0.049, 0.145),
        )
        self.extra_weights = (
            (0.102, 0.078),
            (0.113, 0.089),
            (0.083, 0.065),
        )

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        indices = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )
        targets = torch.zeros(
            (self.n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, indices[:, None], 1.0)
        self.class_mean = targets.mean(0)
        targets.sub_(self.class_mean)
        del indices

        gram = torch.zeros(
            (self.n, self.n), device=self.device, dtype=torch.float32
        )
        self._fit_main(images, gram)
        self._fit_extra_gram(images, gram)
        self.alpha = self._solve(gram, targets)
        del gram, targets
        if self.cuda:
            torch.cuda.empty_cache()

        self._fit_primal(images)
        if self.cuda:
            example = images[:1].clone()
            del images
            torch.cuda.empty_cache()
            self._capture(example)
            del example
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
                self.graph_input.copy_(images)
                self.graph.replay()
                return self.classes[self.graph_output.cpu().numpy()]
            indices = torch.empty(
                len(images), device=self.device, dtype=torch.long
            )
            for i in range(len(images)):
                self.graph_input.copy_(images[i:i + 1])
                self.graph.replay()
                indices[i:i + 1].copy_(self.graph_output)
            return self.classes[indices.cpu().numpy()]

        results = []
        for i in range(len(images)):
            results.append(self._scores(images[i:i + 1]).argmax(1))
        return self.classes[torch.cat(results).cpu().numpy()]
