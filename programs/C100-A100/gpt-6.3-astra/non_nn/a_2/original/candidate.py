import math
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min_(eps))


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
    axis = torch.arange(side, device=device, dtype=torch.float32)
    distance = axis[None, :] - centers[:, None]
    weights = torch.exp(-0.5 * (distance / (width * 0.38)).square())
    weights.mul_(distance.abs() <= (width - 1) * 0.5)
    weights.div_(weights.sum(1, keepdim=True))
    return torch.einsum("ai,bj->abij", weights, weights).reshape(
        centers.numel() ** 2, side ** 2
    ).contiguous()


def _spatial_matrix(side, grid, device, global_region=True, spread=0.53):
    axis = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    distance = (axis[None, :] - centers[:, None]) * grid
    weights = torch.exp(-0.5 * (distance / spread).square())
    weights.div_(weights.sum(0, keepdim=True))
    p = torch.einsum("ai,bj->abij", weights, weights).reshape(
        grid * grid, side * side
    )
    if global_region:
        p = torch.cat((torch.ones_like(p[:1]), p), 0)
    return (p / p.sum(1, keepdim=True)).contiguous()


def _resize_matrix(scale, device):
    axis = torch.arange(32, dtype=torch.float32, device=device)
    positions = (axis - 15.5) * scale + 15.5
    left = positions.floor().long()
    indices = left[:, None] + torch.arange(-1, 3, device=device)[None, :]
    distance = (positions[:, None] - indices.float()).abs()
    a = -0.65
    weights = torch.where(
        distance <= 1.0,
        ((a + 2.0) * distance - (a + 3.0)) * distance.square() + 1.0,
        ((a * distance - 5.0 * a) * distance + 8.0 * a) * distance - 4.0 * a,
    )
    indices = torch.where(indices < 0, -indices, indices)
    indices = torch.where(indices >= 32, 62 - indices, indices)
    matrix = torch.zeros((32, 32), dtype=torch.float32, device=device)
    matrix.scatter_add_(1, indices, weights)
    matrix.div_(matrix.sum(1, keepdim=True))
    return matrix.contiguous()


class _Views:
    def __init__(self, device):
        self.zoom_in = _resize_matrix(0.875, device)
        self.zoom_out = _resize_matrix(1.125, device)

    def _resize(self, images, matrix):
        x = images.permute(0, 3, 1, 2)
        x = torch.matmul(matrix, x)
        x = torch.matmul(x, matrix.T)
        return x.permute(0, 2, 3, 1).clamp_(0.0, 255.0)

    def make(self, images):
        x = images.float()
        enlarged = self._resize(x, self.zoom_in)
        reduced = self._resize(x, self.zoom_out)
        views = torch.cat((x, enlarged, reduced), 0)
        return torch.cat((views, views.flip(2)), 0)

    def random(self, images, generator):
        x = images.float()
        r = torch.rand(
            (len(x), 1, 1, 1), device=x.device, generator=generator
        )
        enlarged = self._resize(x, self.zoom_in)
        reduced = self._resize(x, self.zoom_out)
        x = torch.where(r < 0.23, enlarged, x)
        x = torch.where(r > 0.77, reduced, x)
        flip = torch.rand(
            (len(x), 1, 1, 1), device=x.device, generator=generator
        ) < 0.5
        return torch.where(flip, x.flip(2), x)

    def combine(self, x, n):
        x = x.reshape(2, 3, n, -1)
        x = _unit(x[0] + x[1])
        return _unit(x[0] + 0.47 * x[1] + 0.39 * x[2])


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
        values = values.flip(0)[:self.dims].clamp_min_(1e-10)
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
        z = _unit(z) * self.multiplier
        return z.reshape(*shape[:-1], -1)


def _spherical_kmeans(x, k, generator, iterations):
    z = _unit(x)
    n, d = z.shape
    device = z.device
    if n >= k:
        ids = torch.randperm(n, device=device, generator=generator)[:k]
    else:
        ids = torch.randint(n, (k,), device=device, generator=generator)
    centers = z[ids].clone()
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, dtype=z.dtype, device=device)
        matrix = centers.T.contiguous()
        for start in range(0, n, 8192):
            batch = z[start:start + 8192]
            similarities = batch @ matrix
            labels = similarities.argmax(1)
            sums.index_add_(0, labels, batch)
            counts.index_add_(
                0, labels, torch.ones_like(labels, dtype=z.dtype)
            )
        replacements = z[
            torch.randint(n, (k,), generator=generator, device=device)
        ]
        centers = torch.where(
            (counts > 1)[:, None], _unit(sums), replacements
        )
    return centers.contiguous()


class _Vocabulary:
    def __init__(self, size, softness):
        self.size = size
        self.softness = softness

    def fit(self, x, generator):
        z = _unit(x.reshape(-1, x.shape[-1]))
        centers = _spherical_kmeans(z, self.size, generator, 25)
        sample = z[:min(len(z), 24576)]
        top = (sample @ centers.T).topk(10, dim=1).values
        gap = (top[:, 0] - top[:, 7]).median()
        temperature = (gap / self.softness).clamp(0.010, 0.085)
        self.matrix = (centers.T / temperature).contiguous()
        return self

    def encode(self, x):
        return (_unit(x) @ self.matrix).softmax(-1)


class _Fisher:
    def __init__(self, components, second_dims, temperature, shrinkage=0.12):
        self.k = components
        self.second_dims = second_dims
        self.temperature = temperature
        self.shrinkage = shrinkage

    def _prepare(self):
        inv = self.variance.reciprocal()
        linear = (self.means * inv).T
        quadratic = (-0.5 * inv).T
        offset = self.prior.log() - 0.5 * (
            self.means.square() * inv + self.variance.log()
        ).sum(1)
        self.logit_matrix = (
            torch.cat((linear, quadratic), dim=0) / self.temperature
        ).contiguous()
        self.logit_bias = offset / self.temperature
        self.inv_std = inv.sqrt()
        self.inv_prior = self.prior.rsqrt()
        self.local_scale = self.inv_prior.sqrt()
        self.means_square = self.means.square()

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        xx = torch.cat((z, z.square()), 1)
        logits = torch.addmm(self.logit_bias, xx, self.logit_matrix)
        return logits.softmax(-1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        n, self.d = x.shape
        self.second_dims = min(self.second_dims, self.d)
        device = x.device
        centers = _spherical_kmeans(x, self.k, generator, 17)
        self.means = centers * (math.sqrt(self.d) * 0.68)
        global_var = x.var(0, unbiased=False).clamp_min_(0.03)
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
            variance = (
                (1.0 - self.shrinkage) * variance
                + self.shrinkage * global_var[None, :]
            )
            variance = torch.maximum(
                variance, 0.095 * global_var[None, :] + 0.012
            )
            empty = counts < max(4.0, n / self.k * 0.007)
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
        stats = torch.bmm(weighted, moments).reshape(
            b, regions, self.k, d + sd
        )
        mass = weighted.sum(2).reshape(b, regions, self.k, 1)
        raw = stats[..., :d]
        first = (raw - mass * self.means) * self.inv_std
        second = (
            stats[..., d:]
            - 2.0 * raw[..., :sd] * self.means[:, :sd]
            + mass * self.means_square[:, :sd]
        ) / self.variance[:, :sd] - mass
        zero = (mass - self.prior[None, None, :, None]) * 1.5
        fv = torch.cat((zero, first, second * 0.7071067811865476), -1)
        fv.mul_(self.inv_prior[None, None, :, None])
        fv = _power(fv)
        fv.mul_(torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.025))
        fv = _unit(fv.flatten(2))
        if regions == 5:
            fv[:, 0].mul_(1.32)
        return _unit(fv.flatten(1))

    def local_statistics(self, x, q, pooling, dims):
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
        first.mul_(self.local_scale[None, None, :, None])
        return _unit(_power(first).flatten(2))


class _Descriptor:
    def __init__(self, mode, device):
        self.mode = mode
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
        self.directions = torch.stack((angles.cos(), angles.sin()), 0)
        angles = torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 4)
        self.signed_directions = torch.stack((angles.cos(), angles.sin()), 0)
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
            residual.mul_(torch.rsqrt(variance + 0.0014))
            mean_color = means.squeeze(3)
            mean_color = torch.cat(
                (
                    (mean_color[..., :1] - 0.86) * 2.2,
                    mean_color[..., 1:] * 5.5,
                ),
                -1,
            )
            contrast = (variance.squeeze(3) + 0.0002).log() * 0.46
            return torch.cat(
                (residual.flatten(3), mean_color * 2.0, contrast), -1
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
        direction = torch.cat((gx, gy), -1) / magnitude
        unsigned = (direction @ self.directions).square()
        unsigned = unsigned.square().square().square()
        unsigned.div_(unsigned.sum(-1, keepdim=True).clamp_min_(1e-8))
        signed = (direction @ self.signed_directions).clamp_min_(0)
        signed = signed.square().square()
        signed.div_(signed.sum(-1, keepdim=True).clamp_min_(1e-8))
        grad = torch.cat((unsigned, signed * 0.65), -1) * magnitude

        if self.mode == 2:
            ox = dx @ self.opponent[:, 1:]
            oy = dy @ self.opponent[:, 1:]
            color_energy = (ox.square() + oy.square() + 1e-10).sqrt()
            pixel = torch.cat(
                (grad, opponent, opponent.square(), color_energy), -1
            )
            cells = pixel.unfold(1, 4, 2).unfold(2, 4, 2).mean((-1, -2))
        else:
            pixel = torch.cat((grad, opponent, opponent.square()), -1)
            cells = pixel.reshape(len(x), 16, 2, 16, 2, 22).mean((2, 4))

        patches = _windows(cells, 4)
        patches = patches.reshape(len(x), self.side, self.side, 16, cells.shape[-1])
        hog = patches[..., :16]
        hog = hog / (hog.sum((3, 4), keepdim=True) + 0.035)
        hog = _unit(hog.clamp_min_(0).sqrt_().flatten(3))
        color = patches[..., 16:19]
        mean = color.mean(3, keepdim=True)
        color_variance = (
            patches[..., 19:22].mean(3, keepdim=True) - mean.square()
        ).clamp_min_(0)
        variation = color - mean
        variation.mul_(
            torch.rsqrt(color_variance.mean(-1, keepdim=True) + 0.0025)
        )
        variation = variation.flatten(3) * 0.069
        brightness = (mean[..., 0] - 0.86) * 0.42
        chroma = mean[..., 1:].squeeze(3) * 0.9
        contrast = (color_variance.squeeze(3) + 0.0008).log() * 0.047
        if self.mode == 1:
            return torch.cat(
                (hog, variation, brightness, chroma, contrast), -1
            )
        color_edges = patches[..., 22:24]
        color_edges = color_edges / (
            color_edges.sum((3, 4), keepdim=True) + 0.12
        )
        color_edges = color_edges.clamp_min_(0).sqrt_().flatten(3)
        return torch.cat(
            (
                hog,
                variation * 1.25,
                brightness * 1.3,
                chroma * 1.3,
                contrast,
                color_edges * 0.34,
            ),
            -1,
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
        self.hist_spatial = _spatial_matrix(side, 3, device, False, 0.48)
        self.pooling = _pool_matrix(
            side, self.descriptor.pool_width, self.descriptor.pool_stride, device
        )
        self.pooled_side = math.isqrt(self.pooling.shape[0])
        self.upper_side = self.pooled_side - 2
        self.upper_spatial = _spatial_matrix(self.upper_side, 2, device)
        self.upper_hist_spatial = _spatial_matrix(
            self.upper_side, 3, device, False, 0.50
        )
        self.upper_pooling = _pool_matrix(self.upper_side, 3, 1, device)
        self.context_side = self.upper_side - 2
        self.deep_side = self.context_side - 2
        self.deep_spatial = _spatial_matrix(
            self.deep_side, 2, device, True, 0.58
        )

        self.base_pca = _PCA(48, 0.78 if mode == 0 else 0.60, 0.055)
        self.base_fisher = _Fisher(48, 31, 1.30)
        self.vocabulary = _Vocabulary(1024, 3.30)
        self.pool_pca = _PCA(96, 0.58, 0.045)
        self.upper_pca = _PCA(72, 0.65, 0.055)
        self.upper_fisher = _Fisher(112, 23, 1.36)
        self.upper_vocabulary = _Vocabulary(1152, 3.15)
        self.context_pca = _PCA(96, 0.54, 0.055)
        self.deep_pca = _PCA(80, 0.60, 0.065)
        self.deep_fisher = _Fisher(80, 15, 1.40, 0.15)

        self.sample_batch = 40 if mode == 0 else 72
        self.batch = 14 if mode == 0 else 28

    def _sample(self, images, transform, count, per_image):
        n = min(len(images), (count + per_image - 1) // per_image)
        permutation = torch.randperm(
            len(images), generator=self.generator, device=self.device
        )[:n]
        samples = []
        for start in range(0, n, self.sample_batch):
            batch = images[permutation[start:start + self.sample_batch]]
            batch = self.views.random(batch, self.generator)
            z = transform(batch)
            z = z.reshape(len(batch), -1, z.shape[-1])
            indices = torch.randint(
                z.shape[1],
                (len(batch), per_image),
                device=self.device,
                generator=self.generator,
            )
            selected = z.gather(
                1, indices[..., None].expand(-1, -1, z.shape[-1])
            )
            samples.append(selected.flatten(0, 1).contiguous())
        return torch.cat(samples, 0)[:count]

    def _base(self, images):
        raw = self.descriptor.raw(images)
        z = self.base_pca.transform(raw)
        return z.reshape(len(images), -1, z.shape[-1])

    def _pool_base(self, base, q, words):
        histogram = torch.matmul(self.pooling, words)
        histogram = _unit(histogram.clamp_min_(0).sqrt_())
        residuals = self.base_fisher.local_statistics(
            base, q, self.pooling, 12
        )
        return torch.cat((histogram, residuals * 0.80), -1)

    def _pooled(self, images):
        base = self._base(images)
        q = self.base_fisher.posterior(base)
        words = self.vocabulary.encode(base)
        return self._pool_base(base, q, words)

    def _upper_input_from_pool(self, pooled):
        z = self.pool_pca.transform(pooled)
        z = z.reshape(len(z), self.pooled_side, self.pooled_side, -1)
        return _windows(z, 3)

    def _upper_input(self, images):
        return self._upper_input_from_pool(self._pooled(images))

    def _upper(self, images):
        z = self.upper_pca.transform(self._upper_input(images))
        return z.reshape(len(images), -1, z.shape[-1])

    def _pool_upper(self, upper, q, words):
        histogram = torch.matmul(self.upper_pooling, words)
        histogram = _unit(histogram.clamp_min_(0).sqrt_())
        residuals = self.upper_fisher.local_statistics(
            upper, q, self.upper_pooling, 8
        )
        pooled_mean = torch.matmul(self.upper_pooling, upper)
        pooled_mean = _unit(pooled_mean)
        return torch.cat(
            (histogram, residuals * 0.72, pooled_mean * 0.44), -1
        )

    def _context(self, images):
        upper = self._upper(images)
        q = self.upper_fisher.posterior(upper)
        words = self.upper_vocabulary.encode(upper)
        return self._pool_upper(upper, q, words)

    def _deep_input_from_context(self, context):
        z = self.context_pca.transform(context)
        z = z.reshape(len(z), self.context_side, self.context_side, -1)
        return _windows(z, 3)

    def _deep_input(self, images):
        return self._deep_input_from_context(self._context(images))

    def fit(self, images):
        raw = self._sample(images, self.descriptor.raw, 168000, 28)
        self.base_pca.fit(raw)
        base = self.base_pca.transform(raw)
        del raw
        self.base_fisher.fit(base, self.generator)
        self.vocabulary.fit(base, self.generator)
        del base

        pooled = self._sample(images, self._pooled, 112000, 20)
        self.pool_pca.fit(pooled)
        del pooled

        upper_input = self._sample(images, self._upper_input, 144000, 24)
        self.upper_pca.fit(upper_input)
        upper = self.upper_pca.transform(upper_input)
        del upper_input
        self.upper_fisher.fit(upper, self.generator)
        self.upper_vocabulary.fit(upper, self.generator)
        del upper

        context = self._sample(images, self._context, 96000, 20)
        self.context_pca.fit(context)
        del context

        deep_input = self._sample(images, self._deep_input, 112000, 20)
        self.deep_pca.fit(deep_input)
        deep = self.deep_pca.transform(deep_input)
        del deep_input
        self.deep_fisher.fit(deep, self.generator)
        del deep

        self.dims = (
            self.base_fisher.output_dims * 5,
            self.vocabulary.size * 9,
            self.upper_fisher.output_dims * 5,
            self.upper_vocabulary.size * 9,
            self.deep_fisher.output_dims * 5,
        )
        return self

    def _encode_views(self, images):
        base = self._base(images)
        q = self.base_fisher.posterior(base)
        first = self.base_fisher.encode(base, self.base_spatial, q)
        words = self.vocabulary.encode(base)
        hist = torch.matmul(self.hist_spatial, words)
        hist = _unit(_unit(hist.clamp_min_(0).sqrt_()).flatten(1))
        pooled = self._pool_base(base, q, words)
        del base, q, words

        upper_input = self._upper_input_from_pool(pooled)
        del pooled
        upper = self.upper_pca.transform(upper_input)
        del upper_input
        upper = upper.reshape(len(images), -1, upper.shape[-1])
        q = self.upper_fisher.posterior(upper)
        second = self.upper_fisher.encode(upper, self.upper_spatial, q)
        words = self.upper_vocabulary.encode(upper)
        upper_hist = torch.matmul(self.upper_hist_spatial, words)
        upper_hist = _unit(
            _unit(upper_hist.clamp_min_(0).sqrt_()).flatten(1)
        )
        context = self._pool_upper(upper, q, words)
        del upper, q, words

        deep_input = self._deep_input_from_context(context)
        del context
        deep = self.deep_pca.transform(deep_input)
        del deep_input
        deep = deep.reshape(len(images), -1, deep.shape[-1])
        third = self.deep_fisher.encode(deep, self.deep_spatial)
        return first, hist, second, upper_hist, third

    def encode(self, images):
        n = len(images)
        views = self.views.make(images)
        blocks = self._encode_views(views)
        return tuple(self.views.combine(z, n) for z in blocks)


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.banks = []
        self.means = []
        self.primal = []
        self.graph = None

    def _center_bank(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, dtype=torch.float32, device=self.device)
        for start in range(0, n, 512):
            z = bank[start:start + 512].float()
            mean.add_(z.sum(0))
        mean.div_(n)
        for start in range(0, n, 512):
            z = bank[start:start + 512].float()
            bank[start:start + 512].copy_(_unit(z - mean))
        return mean

    def _gram_add(self, gram, bank, weight):
        n = bank.shape[0]
        if self.device.type == "cuda":
            transposed = bank.T
            for start in range(0, n, 1024):
                end = min(n, start + 1024)
                values = torch.mm(
                    bank[start:end], transposed, out_dtype=torch.float32
                )
                gram[start:end].add_(values, alpha=weight)
                del values
        else:
            for start in range(0, n, 256):
                end = min(n, start + 256)
                gram[start:end].addmm_(
                    bank[start:end], bank.T, alpha=weight
                )

    def _kernel(self, x):
        return x * (0.405 + x * (0.270 + 0.085 * x))

    def _solve(self, gram, targets):
        n = len(gram)
        gram.diagonal().add_(0.105)
        rhs = torch.cat(
            (
                targets,
                torch.ones((n, 1), device=self.device, dtype=torch.float32),
            ),
            1,
        )
        if self.device.type == "cpu":
            factor = torch.linalg.cholesky(gram)
            solution = torch.cholesky_solve(rhs, factor)
        else:
            torch.cuda.empty_cache()
            previous_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                block = 4096
                for start in range(0, n, block):
                    end = min(start + block, n)
                    diagonal = gram[start:end, start:end]
                    diagonal = (diagonal + diagonal.T) * 0.5
                    factor = torch.linalg.cholesky(diagonal)
                    gram[start:end, start:end].copy_(factor)
                    if end < n:
                        panel = torch.linalg.solve_triangular(
                            factor,
                            gram[end:, start:end].T,
                            upper=False,
                        ).T.contiguous()
                        gram[end:, start:end].copy_(panel)
                        for row in range(end, n, 2048):
                            stop = min(row + 2048, n)
                            gram[row:stop, end:].addmm_(
                                panel[row - end:stop - end],
                                panel.T,
                                alpha=-1.0,
                            )
                        del panel
                    del factor, diagonal

                solution = rhs.clone()
                for start in range(0, n, block):
                    end = min(start + block, n)
                    part = torch.linalg.solve_triangular(
                        gram[start:end, start:end],
                        solution[start:end],
                        upper=False,
                    )
                    solution[start:end].copy_(part)
                    if end < n:
                        solution[end:].addmm_(
                            gram[end:, start:end], part, alpha=-1.0
                        )

                last = ((n - 1) // block) * block
                for start in range(last, -1, -block):
                    end = min(start + block, n)
                    part = torch.linalg.solve_triangular(
                        gram[start:end, start:end].T,
                        solution[start:end],
                        upper=True,
                    )
                    solution[start:end].copy_(part)
                    if start:
                        solution[:start].addmm_(
                            gram[start:end, :start].T, part, alpha=-1.0
                        )
            finally:
                torch.backends.cuda.matmul.allow_tf32 = previous_tf32

        inverse_ones = solution[:, -1:]
        coefficients = solution[:, :-1]
        intercept = coefficients.sum(0) / inverse_ones.sum().clamp_min(1e-8)
        coefficients = coefficients - inverse_ones * intercept
        return coefficients.contiguous(), intercept.contiguous()

    def _make_primal(self, host_bank, weight):
        d = host_bank.shape[1]
        result = torch.zeros(
            (d, len(self.classes)), device=self.device, dtype=torch.float32
        )
        for start in range(0, self.n, 1024):
            end = min(start + 1024, self.n)
            z = host_bank[start:end].to(
                device=self.device, dtype=torch.float32
            )
            result.addmm_(z.T, self.alpha[start:end], alpha=weight)
        return result.contiguous()

    def _prepare_graph(self):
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
                self.static_result = self._scores(self.static_image).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.static_result = self._scores(self.static_image).argmax(1)
        self.graph = graph
        self.graph_stream = stream

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.graph = None
        self.pipelines = []
        self.banks = []
        self.means = []
        self.primal = []
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.cuda.empty_cache()

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.n = len(labels)
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        n = self.n
        self.views = _Views(self.device)
        self.storage_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            device=self.device,
            dtype=torch.uint8,
        )
        indices = torch.as_tensor(
            encoded, device=self.device, dtype=torch.long
        )
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, indices[:, None], 1.0)
        self.class_mean = targets.mean(0)
        targets.sub_(self.class_mean)

        self.mode_weights = (0.355, 0.355, 0.290)
        self.kernel_weights = (0.305, 0.155, 0.540)
        self.linear_weights = (0.070, 0.170)
        gram = torch.zeros(
            (n, n), dtype=torch.float32, device=self.device
        )
        host_banks = []

        for mode in range(3):
            pipeline = _Pipeline(
                mode, self.device, self.generator, self.views
            )
            pipeline.fit(images)
            self.pipelines.append(pipeline)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            banks = [
                torch.empty(
                    (n, d), dtype=self.storage_dtype, device=self.device
                )
                for d in pipeline.dims[:3]
            ]
            linear_banks = [
                torch.empty(
                    (n, d), dtype=self.storage_dtype, device="cpu"
                )
                for d in pipeline.dims[3:]
            ]

            for start in range(0, n, pipeline.batch):
                end = min(n, start + pipeline.batch)
                blocks = pipeline.encode(images[start:end])
                for j in range(3):
                    banks[j][start:end].copy_(blocks[j])
                for j in range(2):
                    linear_banks[j][start:end].copy_(
                        blocks[j + 3].to(dtype=self.storage_dtype)
                    )
                del blocks

            means = []
            for j in range(3):
                mean = self._center_bank(banks[j])
                means.append(mean)
                self._gram_add(
                    gram,
                    banks[j],
                    self.mode_weights[mode] * self.kernel_weights[j],
                )
            self.banks.append(banks)
            self.means.append(means)
            host_banks.append(linear_banks)
            del banks, linear_banks
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        del images, indices
        for start in range(0, n, 1024):
            part = gram[start:start + 1024]
            part.copy_(self._kernel(part))
        del part

        for mode in range(3):
            for j in range(2):
                host_bank = host_banks[mode][j]
                bank = host_bank.to(self.device)
                mean = self._center_bank(bank)
                self.means[mode].append(mean)
                self._gram_add(
                    gram,
                    bank,
                    self.mode_weights[mode] * self.linear_weights[j],
                )
                if self.device.type == "cuda":
                    host_bank.copy_(bank)
                del bank, host_bank
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

        self.alpha, intercept = self._solve(gram, targets)
        self.bias = self.class_mean + intercept
        del gram, targets, intercept
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        for mode in range(3):
            projections = []
            for j in range(2):
                weight = self.mode_weights[mode] * self.linear_weights[j]
                projections.append(
                    self._make_primal(host_banks[mode][j], weight)
                )
                host_banks[mode][j] = None
            self.primal.append(projections)
        del host_banks

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize(self.device)
            self._prepare_graph()
            torch.cuda.synchronize(self.device)
        return self

    def _scores(self, images):
        b = len(images)
        similarities = torch.zeros(
            (b, self.n), device=self.device, dtype=torch.float32
        )
        linear = torch.zeros(
            (b, len(self.classes)), device=self.device, dtype=torch.float32
        )
        for mode in range(3):
            blocks = self.pipelines[mode].encode(images)
            means = self.means[mode]
            banks = self.banks[mode]
            mode_weight = self.mode_weights[mode]
            for j in range(3):
                z = _unit(blocks[j] - means[j]).to(self.storage_dtype)
                weight = mode_weight * self.kernel_weights[j]
                if self.device.type == "cuda":
                    values = torch.mm(
                        z, banks[j].T, out_dtype=torch.float32
                    )
                    similarities.add_(values, alpha=weight)
                else:
                    similarities.addmm_(z, banks[j].T, alpha=weight)
            for j in range(2):
                z = _unit(blocks[j + 3] - means[j + 3])
                linear.addmm_(z, self.primal[mode][j])
            del blocks
        return self._kernel(similarities) @ self.alpha + linear + self.bias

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
            np.ascontiguousarray(X),
            device=self.device,
            dtype=torch.uint8,
        )
        if self.graph is not None:
            indices = torch.empty(
                len(images), dtype=torch.long, device=self.device
            )
            for i in range(len(images)):
                self.static_image.copy_(images[i:i + 1])
                self.graph.replay()
                indices[i:i + 1].copy_(self.static_result)
            return self.classes[indices.cpu().numpy()]

        results = []
        for i in range(len(images)):
            results.append(self._scores(images[i:i + 1]).argmax(1))
        return self.classes[torch.cat(results).cpu().numpy()]
