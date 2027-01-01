import math
import numpy as np
import torch


def _normalize(x, dim=-1, eps=1e-12):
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
    coords = torch.arange(side, device=device, dtype=torch.float32)
    delta = coords[None, :] - centers[:, None]
    weights = torch.exp(-0.5 * (delta / (width * 0.39)).square())
    weights.mul_(delta.abs() <= (width - 1) * 0.5)
    weights.div_(weights.sum(1, keepdim=True))
    return torch.einsum("ai,bj->abij", weights, weights).reshape(
        centers.numel() ** 2, side ** 2
    ).contiguous()


def _spatial_matrix(side, grid, device, global_region=True, sigma=0.53):
    axis = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    distance = (axis[None, :] - centers[:, None]) * grid
    w = torch.exp(-0.5 * (distance / sigma).square())
    w.div_(w.sum(0, keepdim=True))
    p = torch.einsum("ai,bj->abij", w, w).reshape(grid * grid, side * side)
    if global_region:
        p = torch.cat((torch.ones_like(p[:1]), p), dim=0)
    return (p / p.sum(1, keepdim=True)).contiguous()


class _Views:
    def __init__(self, device):
        specifications = (
            (1.0, 0.0, 0.0, 0.0, 2.8),
            (1.0, -2.0, 0.0, 0.0, 0.85),
            (1.0, 2.0, 0.0, 0.0, 0.85),
            (1.0, 0.0, -2.0, 0.0, 0.85),
            (1.0, 0.0, 2.0, 0.0, 0.85),
            (0.84, 0.0, 0.0, 0.0, 1.25),
            (0.90, -1.15, -0.8, -5.0, 0.70),
            (0.90, 1.15, 0.8, 5.0, 0.70),
            (1.105, 0.0, 0.0, 0.0, 0.75),
        )
        axis = torch.arange(32, dtype=torch.float32, device=device) - 15.5
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        indices = []
        coefficients = []
        weights = []
        for scale, tx, ty, angle, weight in specifications:
            theta = angle * math.pi / 180.0
            cs = math.cos(theta) * scale
            sn = math.sin(theta) * scale
            x = cs * xx - sn * yy + 15.5 + tx
            y = sn * xx + cs * yy + 15.5 + ty
            x = 31.0 - (torch.remainder(x, 62.0) - 31.0).abs()
            y = 31.0 - (torch.remainder(y, 62.0) - 31.0).abs()
            x0 = x.floor().long()
            y0 = y.floor().long()
            x1 = (x0 + 1).clamp_max_(31)
            y1 = (y0 + 1).clamp_max_(31)
            fx = x - x0
            fy = y - y0
            ids = torch.stack(
                (y0 * 32 + x0, y0 * 32 + x1, y1 * 32 + x0, y1 * 32 + x1),
                dim=-1,
            )
            coeff = torch.stack(
                ((1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx),
                dim=-1,
            )
            indices.extend((ids, ids.flip(1)))
            coefficients.extend((coeff, coeff.flip(1)))
            weights.extend((weight, weight))
        self.count = len(weights)
        self.indices = torch.stack(indices).reshape(-1).contiguous()
        self.coefficients = torch.stack(coefficients).reshape(
            1, self.count * 1024, 4, 1
        ).contiguous()
        self.weights = torch.tensor(weights, device=device, dtype=torch.float32)
        self.weights.div_(self.weights.sum())

    def apply(self, images):
        b = len(images)
        flat = images.reshape(b, 1024, 3).float()
        samples = flat.index_select(1, self.indices).reshape(
            b, self.count * 1024, 4, 3
        )
        samples.mul_(self.coefficients)
        return samples.sum(2).reshape(b * self.count, 32, 32, 3)

    def aggregate(self, features, n):
        z = features.reshape(n, self.count, -1)
        return _normalize(torch.matmul(self.weights, z))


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
        z = _normalize(z) * self.multiplier
        return z.reshape(*shape[:-1], -1)


def _spherical_kmeans(x, k, generator, iterations=22):
    x = _normalize(x.reshape(-1, x.shape[-1]))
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
        transposed = centers.T.contiguous()
        for start in range(0, n, 8192):
            batch = x[start:start + 8192]
            similarities = batch @ transposed
            labels = similarities.argmax(1)
            sums.index_add_(0, labels, batch)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=x.dtype))
        replacements = x[torch.randint(n, (k,), generator=generator, device=device)]
        centers = torch.where(
            (counts > 1)[:, None], _normalize(sums), replacements
        )
    return centers.contiguous()


class _Fisher:
    def __init__(self, components, second_dims, temperature):
        self.k = components
        self.second_dims = second_dims
        self.temperature = temperature

    def _prepare(self, temperature):
        inv = self.variance.reciprocal()
        linear = (self.means * inv).T
        quadratic = (-0.5 * inv).T
        offset = self.prior.log() - 0.5 * (
            self.means.square() * inv + self.variance.log()
        ).sum(1)
        self.inv_std = inv.sqrt()
        self.inv_prior = self.prior.rsqrt()
        self.logit_matrix = (
            torch.cat((linear, quadratic), dim=0) / temperature
        ).contiguous()
        self.logit_bias = offset / temperature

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
        self.means = centers * (math.sqrt(self.d) * 0.65)
        global_var = x.var(0, unbiased=False).clamp_min_(0.03)
        self.variance = global_var[None, :].expand(self.k, -1).clone() * 0.72
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)
        for iteration in range(22):
            self._prepare(1.12 if iteration < 6 else 1.04)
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
            variance = torch.maximum(variance, 0.085 * global_var[None, :] + 0.012)
            empty = counts < max(2.0, n / self.k * 0.008)
            replacements = x[
                torch.randint(n, (self.k,), generator=generator, device=device)
            ]
            self.means = torch.where(empty[:, None], replacements * 0.70, means)
            self.variance = torch.where(
                empty[:, None], global_var[None, :] * 0.72, variance
            )
            self.prior = counts + 0.003 * n / self.k
            self.prior.div_(self.prior.sum())
        self._prepare(self.temperature)
        self.output_dims = self.k * (self.d + self.second_dims)
        return self

    def encode(self, x, spatial, q=None):
        b, length, d = x.shape
        if q is None:
            q = self.posterior(x)
        regions = spatial.shape[0]
        weighted = q.transpose(1, 2)[:, None, :, :] * spatial[None, :, None, :]
        weighted = weighted.reshape(b, regions * self.k, length)
        sd = self.second_dims
        if sd:
            moments = torch.cat((x, x[:, :, :sd].square()), dim=2)
        else:
            moments = x
        stats = torch.bmm(weighted, moments).reshape(
            b, regions, self.k, d + sd
        )
        mass = weighted.sum(2).reshape(b, regions, self.k, 1)
        first_raw = stats[..., :d]
        first = (first_raw - mass * self.means) * self.inv_std
        if sd:
            second = (
                stats[..., d:]
                - 2.0 * first_raw[..., :sd] * self.means[:, :sd]
                + mass * self.means[:, :sd].square()
            ) / self.variance[:, :sd] - mass
            fv = torch.cat((first, second * 0.7071067811865476), dim=-1)
        else:
            fv = first
        fv = _power(fv * self.inv_prior[None, None, :, None])
        fv.mul_(torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.075))
        fv = _normalize(fv.flatten(2))
        if regions == 5:
            fv[:, 0].mul_(1.38)
        return _normalize(fv.flatten(1))

    def local_statistics(self, x, q, pooling, dims):
        b, length, d = x.shape
        z = x[:, :, :dims]
        weighted = (q[:, :, :, None] * z[:, :, None, :]).reshape(
            b, length, self.k * dims
        )
        first = torch.matmul(pooling, weighted).reshape(
            b, pooling.shape[0], self.k, dims
        )
        mass = torch.matmul(pooling, q)
        first = (first - mass[..., None] * self.means[:, :dims])
        first.mul_(self.inv_std[:, :dims])
        first.mul_(self.inv_prior[None, None, :, None].sqrt())
        return _normalize(_power(first).flatten(2))


class _Vocabulary:
    def __init__(self, size, sharpness):
        self.size = size
        self.sharpness = sharpness

    def fit(self, x, generator):
        z = _normalize(x)
        centers = _spherical_kmeans(z, self.size, generator, iterations=24)
        sample = z[:min(len(z), 16384)]
        top = (sample @ centers.T).topk(12, dim=1).values
        gap = (top[:, 0] - top[:, 7]).median()
        temperature = (gap / self.sharpness).clamp(0.012, 0.09)
        self.matrix = (centers.T / temperature).contiguous()
        return self

    def encode(self, x):
        return (_normalize(x) @ self.matrix).softmax(-1)


def _histogram(words, spatial, global_region=False):
    hist = torch.matmul(spatial, words)
    hist = _normalize(hist.clamp_min_(0).sqrt_())
    if global_region:
        hist[:, 0].mul_(1.35)
    return _normalize(hist.flatten(1))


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
            self.side = 29
            self.pool_width = 5
            self.pool_stride = 2

    def _gradients(self, x):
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
        return direction, magnitude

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
                dim=-1,
            )
            contrast = (variance.squeeze(3) + 0.0002).log() * 0.46
            return torch.cat(
                (residual.flatten(3), mean_color * 2.0, contrast), dim=-1
            )

        direction, magnitude = self._gradients(x)

        if self.mode == 2:
            signed = (direction @ self.signed_directions).clamp_min_(0)
            signed = signed.square().square().square()
            signed.div_(signed.sum(-1, keepdim=True).clamp_min_(1e-8))
            signed.mul_(magnitude)
            pixel = torch.cat((signed, opponent), dim=-1)
            patches = _windows(pixel, 4).reshape(len(x), 29, 29, 16, 11)
            grad = patches[..., :8]
            grad = grad / (grad.sum((3, 4), keepdim=True) + 0.06)
            grad = grad.clamp_min_(0).sqrt_().flatten(3)
            color = patches[..., 8:]
            mean = color.mean(3, keepdim=True)
            residual = color - mean
            variance = residual.square().mean(3, keepdim=True)
            residual = residual * torch.rsqrt(
                variance.mean(-1, keepdim=True) + 0.0015
            )
            residual = residual.flatten(3) * 0.098
            brightness = (mean[..., 0] - 0.86) * 0.39
            chroma = mean[..., 1:].squeeze(3) * 1.05
            contrast = (variance.squeeze(3) + 0.00055).log() * 0.048
            return torch.cat(
                (grad, residual, brightness, chroma, contrast), dim=-1
            )

        unsigned = (direction @ self.directions).square()
        unsigned = unsigned.square().square().square()
        unsigned.div_(unsigned.sum(-1, keepdim=True).clamp_min_(1e-8))
        signed = (direction @ self.signed_directions).clamp_min_(0)
        signed = signed.square().square()
        signed.div_(signed.sum(-1, keepdim=True).clamp_min_(1e-8))
        grad = torch.cat((unsigned, signed * 0.65), dim=-1) * magnitude
        pixel = torch.cat((grad, opponent, opponent.square()), dim=-1)
        cells = pixel.reshape(len(x), 16, 2, 16, 2, 22).mean((2, 4))
        patches = _windows(cells, 4).reshape(len(x), 13, 13, 16, 22)
        hog = patches[..., :16]
        hog = hog / (hog.sum((3, 4), keepdim=True) + 0.035)
        hog = _normalize(hog.clamp_min_(0).sqrt_().flatten(3))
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
        chroma = mean[..., 1:].squeeze(3) * 0.90
        contrast = (color_variance.squeeze(3) + 0.0008).log() * 0.047
        return torch.cat(
            (hog, variation, brightness, chroma, contrast), dim=-1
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
        self.base_hist_spatial = _spatial_matrix(side, 3, device, False, 0.49)
        self.pooling = _pool_matrix(
            side, self.descriptor.pool_width, self.descriptor.pool_stride, device
        )
        self.pooled_side = math.isqrt(self.pooling.shape[0])
        self.upper_side = self.pooled_side - 2
        self.upper_spatial = _spatial_matrix(self.upper_side, 2, device)
        self.upper_hist_spatial = _spatial_matrix(
            self.upper_side, 3, device, False, 0.52
        )
        self.upper_pooling = _pool_matrix(self.upper_side, 3, 1, device)
        self.second_pooled_side = self.upper_side - 2
        self.top_side = self.second_pooled_side - 2
        self.top_spatial = _spatial_matrix(self.top_side, 2, device, True, 0.56)

        self.base_pca = _PCA(40, (0.79, 0.60, 0.71)[mode], 0.055)
        self.base_fisher = _Fisher(48, 24, 1.34)
        self.base_vocab = _Vocabulary(1024, (3.30, 3.15, 3.55)[mode])
        self.pool_pca = _PCA(80, 0.57, 0.045)
        self.upper_pca = _PCA(64, 0.65, 0.055)
        self.upper_fisher = _Fisher(64, 16, 1.44)
        self.upper_vocab = _Vocabulary(1536, 3.40)
        self.second_pool_pca = _PCA(96, 0.54, 0.055)
        self.top_pca = _PCA(80, 0.62, 0.065)
        self.top_fisher = _Fisher(48, 0, 1.55)
        self.top_vocab = _Vocabulary(2048, 3.55)
        self.sample_batch = 48 if mode != 1 else 96
        self.batch = 4 if mode != 1 else 8
        self.dims = (
            48 * 64 * 5,
            1024 * 9,
            64 * 80 * 5,
            1536 * 9,
            48 * 80 * 5,
            2048 * 5,
        )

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
            selected = z.gather(1, indices[..., None].expand(-1, -1, z.shape[-1]))
            samples.append(selected.flatten(0, 1).contiguous())
        return torch.cat(samples, dim=0)[:count]

    def _base(self, images):
        raw = self.descriptor.raw(images)
        z = self.base_pca.transform(raw)
        return z.reshape(len(images), -1, z.shape[-1])

    def _pool_base(self, base, q, words):
        histogram = torch.matmul(self.pooling, words)
        histogram = _normalize(histogram.clamp_min_(0).sqrt_())
        local = self.base_fisher.local_statistics(base, q, self.pooling, 8)
        return torch.cat((histogram, local * 0.78), dim=-1)

    def _pooled(self, images):
        base = self._base(images)
        q = self.base_fisher.posterior(base)
        words = self.base_vocab.encode(base)
        return self._pool_base(base, q, words)

    def _upper_input_from_pool(self, pooled):
        z = self.pool_pca.transform(pooled)
        z = z.reshape(len(z), self.pooled_side, self.pooled_side, -1)
        return _windows(z, 3)

    def _upper_input(self, images):
        return self._upper_input_from_pool(self._pooled(images))

    def _upper(self, images):
        upper = self.upper_pca.transform(self._upper_input(images))
        return upper.reshape(len(images), -1, upper.shape[-1])

    def _pool_upper(self, upper, q, words):
        histogram = torch.matmul(self.upper_pooling, words)
        histogram = _normalize(histogram.clamp_min_(0).sqrt_())
        local = self.upper_fisher.local_statistics(
            upper, q, self.upper_pooling, 8
        )
        return torch.cat((histogram, local * 0.70), dim=-1)

    def _second_pooled(self, images):
        upper = self._upper(images)
        q = self.upper_fisher.posterior(upper)
        words = self.upper_vocab.encode(upper)
        return self._pool_upper(upper, q, words)

    def _top_input_from_pool(self, pooled):
        z = self.second_pool_pca.transform(pooled)
        z = z.reshape(
            len(z), self.second_pooled_side, self.second_pooled_side, -1
        )
        return _windows(z, 3)

    def _top_input(self, images):
        return self._top_input_from_pool(self._second_pooled(images))

    def fit(self, images):
        raw = self._sample(images, self.descriptor.raw, 168000, 28)
        self.base_pca.fit(raw)
        base_sample = self.base_pca.transform(raw)
        del raw
        self.base_fisher.fit(base_sample, self.generator)
        self.base_vocab.fit(base_sample, self.generator)
        del base_sample

        pooled = self._sample(images, self._pooled, 112000, 20)
        self.pool_pca.fit(pooled)
        del pooled

        upper_input = self._sample(images, self._upper_input, 154000, 22)
        self.upper_pca.fit(upper_input)
        upper_sample = self.upper_pca.transform(upper_input)
        del upper_input
        self.upper_fisher.fit(upper_sample, self.generator)
        self.upper_vocab.fit(upper_sample, self.generator)
        del upper_sample

        second_pooled = self._sample(
            images, self._second_pooled, 104000, 16
        )
        self.second_pool_pca.fit(second_pooled)
        del second_pooled

        top_input = self._sample(images, self._top_input, 126000, 14)
        self.top_pca.fit(top_input)
        top_sample = self.top_pca.transform(top_input)
        del top_input
        self.top_fisher.fit(top_sample, self.generator)
        self.top_vocab.fit(top_sample, self.generator)
        del top_sample
        return self

    def encode_views(self, images, n):
        base = self._base(images)
        q = self.base_fisher.posterior(base)
        base_fv = self.views.aggregate(
            self.base_fisher.encode(base, self.base_spatial, q), n
        )
        words = self.base_vocab.encode(base)
        base_hist = self.views.aggregate(
            _histogram(words, self.base_hist_spatial), n
        )
        pooled = self._pool_base(base, q, words)
        del words, q, base

        upper_input = self._upper_input_from_pool(pooled)
        del pooled
        upper = self.upper_pca.transform(upper_input)
        del upper_input
        upper = upper.reshape(len(images), -1, upper.shape[-1])
        q = self.upper_fisher.posterior(upper)
        upper_fv = self.views.aggregate(
            self.upper_fisher.encode(upper, self.upper_spatial, q), n
        )
        words = self.upper_vocab.encode(upper)
        upper_hist = self.views.aggregate(
            _histogram(words, self.upper_hist_spatial), n
        )
        second_pooled = self._pool_upper(upper, q, words)
        del words, q, upper

        top_input = self._top_input_from_pool(second_pooled)
        del second_pooled
        top = self.top_pca.transform(top_input)
        del top_input
        top = top.reshape(len(images), -1, top.shape[-1])
        top_fv = self.views.aggregate(
            self.top_fisher.encode(top, self.top_spatial), n
        )
        top_words = self.top_vocab.encode(top)
        top_hist = self.views.aggregate(
            _histogram(top_words, self.top_spatial, True), n
        )
        return base_fv, base_hist, upper_fv, upper_hist, top_fv, top_hist

    def encode(self, images):
        return self.encode_views(self.views.apply(images), len(images))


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

    def _gram_add(self, gram, bank, weight):
        n = bank.shape[0]
        block = 1536 if self.cuda else 256
        if self.cuda:
            transposed = bank.T
            for start in range(0, n, block):
                end = min(n, start + block)
                values = torch.mm(
                    bank[start:end], transposed, out_dtype=torch.float32
                )
                gram[start:end].add_(values, alpha=weight)
                del values
        else:
            for start in range(0, n, block):
                end = min(n, start + block)
                gram[start:end].addmm_(bank[start:end], bank.T, alpha=weight)

    def _kernel(self, x):
        return x * (0.68 + x * (0.26 + 0.06 * x))

    def _solve(self, gram, targets):
        n = len(gram)
        for start in range(0, n, 768):
            part = gram[start:start + 768]
            part.copy_(self._kernel(part))
        gram.diagonal().add_(0.085)
        if self.cuda:
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.25)
            factor = torch.linalg.cholesky(gram)
        intermediate = torch.linalg.solve_triangular(
            factor, targets, upper=False
        )
        result = torch.linalg.solve_triangular(
            factor.T, intermediate, upper=True
        )
        return result.contiguous()

    def _encode_training(self, pipeline, images, banks):
        n = len(images)
        batch = pipeline.batch
        if self.cuda and n >= batch * 4:
            static_input = images[:batch].clone()
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    warm = pipeline.encode(static_input)
                    del warm
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                static_features = pipeline.encode(static_input)
            complete = n - n % batch
            for start in range(0, complete, batch):
                static_input.copy_(images[start:start + batch])
                graph.replay()
                for bank, z in zip(banks, static_features):
                    bank[start:start + batch].copy_(z)
            if complete < n:
                features = pipeline.encode(images[complete:])
                for bank, z in zip(banks, features):
                    bank[complete:].copy_(z)
            torch.cuda.current_stream().synchronize()
            del graph, static_features, static_input
        else:
            for start in range(0, n, batch):
                end = min(n, start + batch)
                features = pipeline.encode(images[start:end])
                for bank, z in zip(banks, features):
                    bank[start:end].copy_(z)

    def _prepare_inference(self):
        self.graph = None
        if not self.cuda:
            return
        self.static_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                warm = self._scores(self.static_input).argmax(1)
                del warm
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.static_result = self._scores(self.static_input).argmax(1)
        self.graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.graph = None
        self.pipelines = []
        self.banks = []
        self.means = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        torch.set_num_threads(1)
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.cuda.empty_cache()
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.n = len(labels)
        n = self.n
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        indices = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, indices[:, None], 1.0)
        self.class_mean = targets.mean(0)
        targets.sub_(self.class_mean)
        del indices

        self.views = _Views(self.device)
        self.storage_dtype = torch.float16 if self.cuda else torch.float32
        self.weights = (
            (0.071, 0.042, 0.092, 0.053, 0.054, 0.038),
            (0.073, 0.043, 0.096, 0.055, 0.055, 0.038),
            (0.054, 0.034, 0.076, 0.045, 0.048, 0.033),
        )
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)

        for mode in range(3):
            pipeline = _Pipeline(mode, self.device, self.generator, self.views)
            pipeline.fit(images)
            self.pipelines.append(pipeline)
            if self.cuda:
                torch.cuda.empty_cache()
            banks = [
                torch.empty(
                    (n, d), device=self.device, dtype=self.storage_dtype
                )
                for d in pipeline.dims
            ]
            self._encode_training(pipeline, images, banks)
            if self.cuda:
                torch.cuda.empty_cache()
            means = []
            for bank, weight in zip(banks, self.weights[mode]):
                means.append(self._center_bank(bank))
                self._gram_add(gram, bank, weight)
            self.banks.append(banks)
            self.means.append(means)
            del banks, bank, means
            if self.cuda:
                torch.cuda.empty_cache()

        del images
        displaced = None
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            reserve = max(4 * 1024 ** 3, int(total_bytes * 0.10))
            solve_bytes = n * n * 4 + 2 * 1024 ** 3
            if free_bytes < reserve + solve_bytes:
                displaced = [bank.cpu() for bank in self.banks[-1]]
                self.banks[-1] = []
                torch.cuda.empty_cache()

        self.alpha = self._solve(gram, targets)
        del gram, targets
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        if displaced is not None:
            self.banks[-1] = [bank.to(self.device) for bank in displaced]
            del displaced
        self._prepare_inference()
        return self

    def _scores(self, images):
        b = len(images)
        similarities = torch.zeros(
            (b, self.n), device=self.device, dtype=torch.float32
        )
        views = self.views.apply(images)
        for pipeline, banks, means, weights in zip(
            self.pipelines, self.banks, self.means, self.weights
        ):
            blocks = pipeline.encode_views(views, b)
            for z, bank, mean, weight in zip(blocks, banks, means, weights):
                z = _normalize(z - mean).to(self.storage_dtype)
                if self.cuda:
                    if b == 1:
                        z = z.expand(8, -1).contiguous()
                        values = torch.mm(
                            z, bank.T, out_dtype=torch.float32
                        )[:1]
                    else:
                        values = torch.mm(z, bank.T, out_dtype=torch.float32)
                    similarities.add_(values, alpha=weight)
                else:
                    similarities.addmm_(z, bank.T, alpha=weight)
            del blocks
        return self._kernel(similarities) @ self.alpha + self.class_mean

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
                self.static_input.copy_(images)
                self.graph.replay()
                return self.classes[self.static_result.cpu().numpy()]
            results = torch.empty(
                len(images), device=self.device, dtype=torch.long
            )
            for i in range(len(images)):
                self.static_input.copy_(images[i:i + 1])
                self.graph.replay()
                results[i:i + 1].copy_(self.static_result)
            return self.classes[results.cpu().numpy()]

        results = []
        for i in range(len(images)):
            results.append(self._scores(images[i:i + 1]).argmax(1))
        return self.classes[torch.cat(results).cpu().numpy()]
