import math
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min(eps))


def _power(x):
    return x.sign() * x.abs().sqrt()


def _windows(x, size, stride=1):
    z = x.unfold(1, size, stride).unfold(2, size, stride)
    return z.permute(0, 1, 2, 4, 5, 3).reshape(
        x.shape[0], z.shape[1], z.shape[2], -1
    )


def _pool_matrix(side, width, stride, device):
    centers = torch.arange(
        0, side - width + 1, stride, device=device, dtype=torch.float32
    ) + (width - 1) * 0.5
    axis = torch.arange(side, device=device, dtype=torch.float32)
    delta = axis[None, :] - centers[:, None]
    weights = torch.exp(-0.5 * (delta / (width * 0.39)).square())
    weights.mul_(delta.abs() <= (width - 1) * 0.5)
    weights.div_(weights.sum(1, keepdim=True))
    return torch.einsum("ai,bj->abij", weights, weights).reshape(
        len(centers) ** 2, side ** 2
    ).contiguous()


def _spatial_matrix(side, grid, device, global_region=True, sigma=0.53):
    axis = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    delta = (axis[None] - centers[:, None]) * grid
    weights = torch.exp(-0.5 * (delta / sigma).square())
    weights.div_(weights.sum(0, keepdim=True))
    p = torch.einsum("ai,bj->abij", weights, weights).reshape(
        grid * grid, side * side
    )
    if global_region:
        p = torch.cat((torch.ones_like(p[:1]), p), 0)
    return (p / p.sum(1, keepdim=True)).contiguous()


def _resampling_matrix(scale, offset, device):
    a = torch.arange(32, device=device, dtype=torch.float32)
    x = (a - 15.5) * scale + 15.5 + offset
    lo = x.floor().long()
    indices = lo[:, None] + torch.arange(-1, 3, device=device)[None]
    distance = (x[:, None] - indices.float()).abs()
    d2 = distance.square()
    d3 = d2 * distance
    weights = torch.where(
        distance <= 1.0,
        1.5 * d3 - 2.5 * d2 + 1.0,
        -0.5 * d3 + 2.5 * d2 - 4.0 * distance + 2.0,
    )
    indices = indices.abs()
    indices = torch.where(indices > 31, 62 - indices, indices)
    matrix = torch.zeros((32, 32), device=device)
    matrix.scatter_add_(1, indices, weights)
    return (matrix / matrix.sum(1, keepdim=True)).contiguous()


class _Views:
    def __init__(self, device, mode):
        if mode == 0:
            settings = (
                (1.0, 0.0, 0.0),
                (1.0, 1.0, -1.0),
                (1.0, -1.0, 1.0),
                (0.875, 0.0, 0.0),
                (1.095, 0.0, 0.0),
            )
            weights = (0.38, 0.115, 0.115, 0.245, 0.145)
        elif mode == 1:
            settings = (
                (1.0, 0.0, 0.0),
                (1.0, 1.0, 0.0),
                (1.0, 0.0, 1.0),
                (1.0, -1.0, -1.0),
                (0.875, 0.0, 0.0),
                (1.095, 0.0, 0.0),
            )
            weights = (0.30, 0.13, 0.13, 0.13, 0.19, 0.12)
        else:
            settings = (
                (1.0, 0.0, 0.0),
                (1.0, -1.0, 1.0),
                (1.0, 1.0, -1.0),
                (0.89, 0.0, 0.0),
                (1.11, 0.0, 0.0),
            )
            weights = (0.36, 0.13, 0.13, 0.235, 0.145)
        self.count = len(settings)
        self.vertical = torch.stack(
            [_resampling_matrix(s, y, device) for s, y, x in settings]
        )
        self.horizontal = torch.stack(
            [_resampling_matrix(s, x, device) for s, y, x in settings]
        )
        self.weights = torch.tensor(
            weights, device=device, dtype=torch.float32
        ).reshape(self.count, 1, 1)

    def apply(self, images):
        n = len(images)
        x = images.float().mul_(1.0 / 255.0)
        x = x.permute(1, 0, 2, 3).reshape(32, n * 32 * 3)
        y = (self.vertical.reshape(-1, 32) @ x).reshape(
            self.count, 32, n, 32, 3
        )
        y = y.permute(0, 2, 1, 4, 3).reshape(self.count, n * 32 * 3, 32)
        y = torch.bmm(y, self.horizontal.transpose(1, 2))
        y = y.reshape(self.count, n, 32, 3, 32)
        y = y.permute(0, 1, 2, 4, 3).reshape(-1, 32, 32, 3)
        y = y.clamp_(0, 1)
        return torch.cat((y, y.flip(2)), 0)

    def combine(self, x, n):
        x = x.reshape(2, self.count, n, -1)
        z = x[0] + x[1]
        return _unit((z * self.weights).sum(0))


class _PCA:
    def __init__(self, dims, whitening, floor):
        self.dims = dims
        self.whitening = whitening
        self.floor = floor

    def fit(self, x):
        x = x.reshape(-1, x.shape[-1])
        d = x.shape[1]
        mean = x.mean(0)
        cov = torch.zeros((d, d), device=x.device, dtype=torch.float32)
        for start in range(0, len(x), 4096):
            z = x[start:start + 4096] - mean
            cov.addmm_(z.T, z)
        cov.div_(max(1, len(x) - 1))
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0)[:self.dims].clamp_min(1e-10)
        vectors = vectors.flip(1)[:, :self.dims]
        regularizer = values.mean() * self.floor
        scale = (values + regularizer).pow(-0.5 * self.whitening)
        self.matrix = (vectors * scale[None]).contiguous()
        self.bias = -(mean @ self.matrix)
        self.multiplier = math.sqrt(self.matrix.shape[1])
        return self

    def transform(self, x):
        shape = x.shape
        z = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        z = _unit(z) * self.multiplier
        return z.reshape(*shape[:-1], -1)


def _spherical_kmeans(x, k, generator, iterations):
    x = _unit(x)
    n, d = x.shape
    device = x.device
    if n >= k:
        ids = torch.randperm(n, generator=generator, device=device)[:k]
    else:
        ids = torch.randint(n, (k,), generator=generator, device=device)
    centers = x[ids].clone()
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device)
        matrix = centers.T.contiguous()
        for start in range(0, n, 8192):
            batch = x[start:start + 8192]
            sim = batch @ matrix
            labels = sim.argmax(1)
            sums.index_add_(0, labels, batch)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=x.dtype))
        replacement = x[
            torch.randint(n, (k,), generator=generator, device=device)
        ]
        centers = torch.where(
            (counts > 1)[:, None], _unit(sums), replacement
        )
    return centers.contiguous()


class _Fisher:
    def __init__(self, components, second_dims, temperature):
        self.k = components
        self.second_dims = second_dims
        self.temperature = temperature

    def _prepare(self):
        inv = self.variance.reciprocal()
        self.inv_std = inv.sqrt()
        self.inv_prior = self.prior.rsqrt()
        self.logit_matrix = torch.cat(
            ((self.means * inv).T, (-0.5 * inv).T), dim=0
        ).contiguous() / self.temperature
        self.logit_bias = (
            self.prior.log()
            - 0.5 * (self.means.square() * inv + self.variance.log()).sum(1)
        ) / self.temperature

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        xx = torch.cat((z, z.square()), 1)
        logits = torch.addmm(self.logit_bias, xx, self.logit_matrix)
        return logits.softmax(-1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        self.d = x.shape[1]
        self.second_dims = min(self.second_dims, self.d)
        n = len(x)
        device = x.device
        centers = _spherical_kmeans(x, self.k, generator, 19)
        self.means = centers * (math.sqrt(self.d) * 0.68)
        global_var = x.var(0, unbiased=False).clamp_min(0.03)
        self.variance = global_var[None].expand(self.k, -1).clone() * 0.70
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)
        for iteration in range(22):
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
            variance = 0.88 * variance + 0.12 * global_var[None]
            variance = torch.maximum(variance, 0.095 * global_var[None] + 0.012)
            empty = counts < max(4.0, n / self.k * 0.007)
            replacement = x[
                torch.randint(n, (self.k,), generator=generator, device=device)
            ]
            self.means = torch.where(empty[:, None], replacement * 0.75, means)
            self.variance = torch.where(
                empty[:, None], global_var[None] * 0.70, variance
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
        weighted = q.transpose(1, 2)[:, None] * spatial[None, :, None]
        weighted = weighted.reshape(b, regions * self.k, length)
        sd = self.second_dims
        moments = torch.cat((x, x[..., :sd].square()), 2)
        stats = torch.bmm(weighted, moments).reshape(
            b, regions, self.k, d + sd
        )
        mass = weighted.sum(2).reshape(b, regions, self.k, 1)
        raw = stats[..., :d]
        first = (raw - mass * self.means) * self.inv_std
        second = (
            stats[..., d:]
            - 2.0 * raw[..., :sd] * self.means[:, :sd]
            + mass * self.means[:, :sd].square()
        ) / self.variance[:, :sd] - mass
        zero = (mass - self.prior[None, None, :, None]) * 1.5
        fv = torch.cat((zero, first, second * 0.7071067811865476), -1)
        fv = _power(fv * self.inv_prior[None, None, :, None])
        fv = fv * torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.025)
        fv = _unit(fv.flatten(2))
        if regions == 5:
            fv[:, 0].mul_(1.32)
        return _unit(fv.flatten(1))

    def local_statistics(self, x, q, pooling, dims):
        b, length, d = x.shape
        z = x[..., :dims]
        weighted = (q[..., None] * z[:, :, None]).reshape(
            b, length, self.k * dims
        )
        first = torch.matmul(pooling, weighted).reshape(
            b, pooling.shape[0], self.k, dims
        )
        mass = torch.matmul(pooling, q)
        first = (
            first - mass[..., None] * self.means[:, :dims]
        ) * self.inv_std[:, :dims]
        first = first * self.inv_prior[None, None, :, None].sqrt()
        return _unit(_power(first).flatten(2))


class _Vocabulary:
    def __init__(self, size, sharpness):
        self.size = size
        self.sharpness = sharpness

    def fit(self, x, generator):
        x = _unit(x)
        centers = _spherical_kmeans(x, self.size, generator, 28)
        sample = x[:min(len(x), 24576)]
        top = (sample @ centers.T).topk(12, dim=1).values
        gap = (top[:, 0] - top[:, 7]).median()
        temperature = (gap / self.sharpness).clamp(0.012, 0.085)
        self.matrix = (centers.T / temperature).contiguous()
        return self

    def encode(self, x):
        return (_unit(x) @ self.matrix).softmax(-1)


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

    def raw(self, x):
        if x.dtype == torch.uint8:
            x = x.float().mul_(1.0 / 255.0)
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
        strongest = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, strongest)
        gy = dy.gather(-1, strongest)
        if self.mode == 2:
            gx = 0.52 * gx + 0.48 * dx.mean(-1, keepdim=True)
            gy = 0.52 * gy + 0.48 * dy.mean(-1, keepdim=True)
        magnitude = (gx.square() + gy.square() + 1e-10).sqrt()
        direction = torch.cat((gx, gy), -1) / magnitude
        unsigned = (direction @ self.directions).square()
        unsigned = unsigned.square().square().square()
        unsigned = unsigned / unsigned.sum(-1, keepdim=True).clamp_min(1e-8)
        signed = (direction @ self.signed_directions).clamp_min_(0)
        signed = signed.square().square()
        signed = signed / signed.sum(-1, keepdim=True).clamp_min(1e-8)
        signed_weight = 0.70 if self.mode == 1 else 0.48
        orientation = torch.cat((unsigned, signed * signed_weight), -1) * magnitude
        pixel = torch.cat((orientation, opponent, opponent.square()), -1)

        if self.mode == 1:
            cells = pixel.reshape(len(x), 16, 2, 16, 2, 22).mean((2, 4))
        else:
            cells = pixel.unfold(1, 4, 2).unfold(2, 4, 2).mean((-1, -2))

        patches = _windows(cells, 4).reshape(
            len(x), self.side, self.side, 16, 22
        )
        hog = patches[..., :16]
        hog = hog / (hog.sum((3, 4), keepdim=True) + 0.035)
        hog = _unit(hog.clamp_min_(0).sqrt_().flatten(3))
        color = patches[..., 16:19]
        mean = color.mean(3, keepdim=True)
        variance = (
            patches[..., 19:22].mean(3, keepdim=True) - mean.square()
        ).clamp_min_(0)
        variation = (color - mean) * torch.rsqrt(
            variance.mean(-1, keepdim=True) + 0.0025
        )
        variation = variation.flatten(3) * 0.069
        brightness = (mean[..., 0] - 0.86) * 0.42
        chroma = mean[..., 1:].squeeze(3) * 0.9
        contrast = (variance.squeeze(3) + 0.0008).log() * 0.047

        if self.mode == 1:
            return torch.cat(
                (hog, variation, brightness, chroma, contrast), -1
            )

        coarse = opponent.reshape(len(x), 16, 2, 16, 2, 3).mean((2, 4))
        color_patch = _windows(coarse, 5).reshape(
            len(x), self.side, self.side, 25, 3
        )
        color_patch = color_patch - color_patch.mean(3, keepdim=True)
        color_patch = color_patch * torch.rsqrt(
            color_patch.square().mean((3, 4), keepdim=True) + 0.0015
        )
        return torch.cat(
            (
                hog,
                variation * 0.9,
                brightness * 1.3,
                chroma * 1.3,
                contrast,
                color_patch.flatten(3) * 0.063,
            ),
            -1,
        )


class _Pipeline:
    def __init__(self, mode, device, generator):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.descriptor = _Descriptor(mode, device)
        self.views = _Views(device, mode)
        side = self.descriptor.side
        self.base_spatial = _spatial_matrix(side, 2, device)
        self.hist_spatial = _spatial_matrix(side, 3, device, False, 0.49)
        self.pooling = _pool_matrix(
            side, self.descriptor.pool_width, self.descriptor.pool_stride, device
        )
        self.pooled_side = math.isqrt(self.pooling.shape[0])
        self.upper_side = self.pooled_side - 2
        self.upper_spatial = _spatial_matrix(self.upper_side, 2, device)
        self.upper_hist_spatial = _spatial_matrix(
            self.upper_side, 3, device, False, 0.53
        )
        self.upper_pool = _pool_matrix(self.upper_side, 3, 1, device)
        self.deep_side = self.upper_side - 4
        self.deep_spatial = _spatial_matrix(
            self.deep_side, 2, device, True, 0.57
        )

        self.base_pca = _PCA(
            40, (0.79, 0.62, 0.69)[mode], (0.052, 0.055, 0.045)[mode]
        )
        self.base_fisher = _Fisher(64, 40, 1.32)
        self.vocabulary = _Vocabulary(1024, 3.45)
        self.pool_pca = _PCA(88, 0.60, 0.045)
        self.upper_pca = _PCA(64, 0.66, 0.052)
        self.upper_fisher = _Fisher(96, 16, 1.38)
        self.upper_vocabulary = _Vocabulary(1536, 3.55)
        self.deep_pool_pca = _PCA(80, 0.58, 0.055)
        self.deep_pca = _PCA(64, 0.63, 0.060)
        self.deep_fisher = _Fisher(64, 16, 1.40)
        self.sample_batch = 32 if mode == 0 else 64
        self.batch = 10 if mode == 0 else 16

    def _sample(self, images, transform, count, per_image):
        n = min(len(images), (count + per_image - 1) // per_image)
        permutation = torch.randperm(
            len(images), generator=self.generator, device=self.device
        )[:n]
        samples = []
        for start in range(0, n, self.sample_batch):
            batch = images[permutation[start:start + self.sample_batch]]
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
            selection = z.gather(1, indices[..., None].expand(-1, -1, z.shape[-1]))
            samples.append(selection.flatten(0, 1).contiguous())
        return torch.cat(samples, 0)[:count]

    def _base(self, images):
        z = self.base_pca.transform(self.descriptor.raw(images))
        return z.reshape(len(images), -1, z.shape[-1])

    def _pool_base(self, base, q, words):
        hist = torch.matmul(self.pooling, words)
        hist = _unit(hist.clamp_min_(0).sqrt_())
        local = self.base_fisher.local_statistics(base, q, self.pooling, 8)
        return torch.cat((hist, local * 0.80), -1)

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
        hist = torch.matmul(self.upper_pool, words)
        hist = _unit(hist.clamp_min_(0).sqrt_())
        local = self.upper_fisher.local_statistics(upper, q, self.upper_pool, 8)
        mean = _unit(torch.matmul(self.upper_pool, upper))
        return torch.cat((hist, local * 0.72, mean * 0.38), -1)

    def _deep_pooled(self, images):
        upper = self._upper(images)
        q = self.upper_fisher.posterior(upper)
        words = self.upper_vocabulary.encode(upper)
        return self._pool_upper(upper, q, words)

    def _deep_input_from_pool(self, pooled):
        z = self.deep_pool_pca.transform(pooled)
        side = self.upper_side - 2
        z = z.reshape(len(z), side, side, -1)
        return _windows(z, 3)

    def _deep_input(self, images):
        return self._deep_input_from_pool(self._deep_pooled(images))

    def fit(self, images):
        raw = self._sample(images, self.descriptor.raw, 192000, 32)
        self.base_pca.fit(raw)
        base = self.base_pca.transform(raw)
        del raw
        self.base_fisher.fit(base, self.generator)
        self.vocabulary.fit(base, self.generator)
        del base

        pooled = self._sample(images, self._pooled, 128000, 24)
        self.pool_pca.fit(pooled)
        del pooled

        raw_upper = self._sample(images, self._upper_input, 168000, 24)
        self.upper_pca.fit(raw_upper)
        upper = self.upper_pca.transform(raw_upper)
        del raw_upper
        self.upper_fisher.fit(upper, self.generator)
        self.upper_vocabulary.fit(upper, self.generator)
        del upper

        deep_pool = self._sample(images, self._deep_pooled, 96000, 18)
        self.deep_pool_pca.fit(deep_pool)
        del deep_pool

        deep_input = self._sample(images, self._deep_input, 120000, 18)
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
        upper_hist = _unit(_unit(upper_hist.clamp_min_(0).sqrt_()).flatten(1))
        pooled = self._pool_upper(upper, q, words)
        del upper, q, words

        deep_input = self._deep_input_from_pool(pooled)
        del pooled
        deep = self.deep_pca.transform(deep_input)
        del deep_input
        deep = deep.reshape(len(images), -1, deep.shape[-1])
        third = self.deep_fisher.encode(deep, self.deep_spatial)
        return first, hist, second, upper_hist, third

    def encode(self, images):
        n = len(images)
        views = self.views.apply(images)
        return tuple(
            self.views.combine(block, n) for block in self._encode_views(views)
        )


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.banks = []
        self.means = []
        self._graph = None

    def _center_bank(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        for start in range(0, n, 512):
            mean.add_(bank[start:start + 512].float().sum(0))
        mean.div_(n)
        for start in range(0, n, 512):
            z = bank[start:start + 512].float()
            bank[start:start + 512].copy_(_unit(z - mean))
        return mean

    def _gram_add(self, gram, bank, weight, quadratic):
        n = len(bank)
        block = 1024 if self.device.type == "cuda" else 256
        transpose = bank.T
        for start in range(0, n, block):
            end = min(n, start + block)
            if self.device.type == "cuda":
                values = torch.mm(
                    bank[start:end], transpose, out_dtype=torch.float32
                )
            else:
                values = bank[start:end] @ transpose
            gram[start:end].add_(values, alpha=weight * (1.0 - quadratic))
            gram[start:end].addcmul_(
                values, values, value=weight * quadratic
            )
            del values

    def _kernel(self, similarities):
        return similarities * (
            0.72 + similarities * (0.235 + 0.045 * similarities)
        )

    def _solve(self, gram, targets):
        n = len(gram)
        for start in range(0, n, 768):
            part = gram[start:start + 768]
            part.copy_(self._kernel(part))
        gram.diagonal().add_(0.085)

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.30)
            factor = torch.linalg.cholesky(gram)
        z = torch.linalg.solve_triangular(factor, targets, upper=False)
        alpha = torch.linalg.solve_triangular(factor.T, z, upper=True)
        return alpha.contiguous()

    def _encode_training(self, pipeline, images):
        n = len(images)
        banks = [
            torch.empty((n, d), device=self.device, dtype=self.storage_dtype)
            for d in pipeline.dims
        ]
        for start in range(0, n, pipeline.batch):
            end = min(n, start + pipeline.batch)
            features = pipeline.encode(images[start:end])
            for bank, feature in zip(banks, features):
                bank[start:end].copy_(feature)
            del features, feature
        return banks

    def _capture(self):
        self._input = torch.empty(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        self._input.fill_(127)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self._input).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._output = self._scores(self._input).argmax(1)
        self._graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._graph = None
        self.pipelines = []
        self.banks = []
        self.means = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.cuda.empty_cache()

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.n = n = len(labels)
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        indices = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, indices[:, None], 1.0)
        self.class_mean = targets.mean(0)
        targets.sub_(self.class_mean)

        self.storage_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self.weights = (
            (0.075, 0.033, 0.112, 0.048, 0.077),
            (0.080, 0.035, 0.115, 0.050, 0.080),
            (0.062, 0.028, 0.095, 0.042, 0.068),
        )
        self.quadratic = (0.075, 0.14, 0.085, 0.15, 0.075)
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)

        offload = False
        if self.device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(self.device).total_memory
            offload = total_memory < 60 * 1024 ** 3 and n >= 25000

        for mode in range(3):
            pipeline = _Pipeline(mode, self.device, self.generator)
            pipeline.fit(images)
            self.pipelines.append(pipeline)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            banks = self._encode_training(pipeline, images)
            means = []
            for bank, weight, quadratic in zip(
                banks, self.weights[mode], self.quadratic
            ):
                means.append(self._center_bank(bank))
                self._gram_add(gram, bank, weight, quadratic)
            del bank
            self.means.append(means)
            if offload and mode == 0:
                self.banks.append([bank.cpu() for bank in banks])
            else:
                self.banks.append(banks)
            del banks
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        del images, indices
        self.alpha = self._solve(gram, targets)
        del gram, targets

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            if offload:
                for i in range(len(self.banks[0])):
                    self.banks[0][i] = self.banks[0][i].to(self.device)
            torch.cuda.empty_cache()
            torch.cuda.synchronize(self.device)
            self._capture()
        return self

    def _scores(self, images):
        b = len(images)
        similarities = torch.zeros(
            (b, self.n), device=self.device, dtype=torch.float32
        )
        for pipeline, banks, means, weights in zip(
            self.pipelines, self.banks, self.means, self.weights
        ):
            blocks = pipeline.encode(images)
            for z, bank, mean, weight, quadratic in zip(
                blocks, banks, means, weights, self.quadratic
            ):
                z = _unit(z - mean).to(self.storage_dtype)
                if self.device.type == "cuda":
                    z = z.expand(8, -1).contiguous()
                    values = torch.mm(
                        z, bank.T, out_dtype=torch.float32
                    )[:1]
                else:
                    values = z @ bank.T
                similarities.add_(values, alpha=weight * (1.0 - quadratic))
                similarities.addcmul_(values, values, value=weight * quadratic)
            del blocks
        return self._kernel(similarities) @ self.alpha + self.class_mean

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(len(X), self.classes[0], dtype=self.classes.dtype)
        images = torch.as_tensor(
            np.ascontiguousarray(X), device=self.device, dtype=torch.uint8
        )
        if self._graph is not None:
            if len(images) == 1:
                self._input.copy_(images)
                self._graph.replay()
                indices = self._output.cpu().numpy()
            else:
                result = torch.empty(
                    len(images), device=self.device, dtype=torch.long
                )
                for i in range(len(images)):
                    self._input.copy_(images[i:i + 1])
                    self._graph.replay()
                    result[i:i + 1].copy_(self._output)
                indices = result.cpu().numpy()
        else:
            result = [
                self._scores(images[i:i + 1]).argmax(1)
                for i in range(len(images))
            ]
            indices = torch.cat(result).cpu().numpy()
        return self.classes[indices]
