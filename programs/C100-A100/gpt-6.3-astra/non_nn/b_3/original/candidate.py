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
    weights = torch.exp(-0.5 * (delta / (width * 0.39)).square())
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


def _resize_matrix(device, crop):
    source = torch.arange(32, device=device, dtype=torch.float32)
    target = (source + 0.5) * (crop / 32.0) + (32.0 - crop) * 0.5 - 0.5
    x = (target[:, None] - source[None, :]).abs()
    a = -0.65
    inner = (a + 2.0) * x.pow(3) - (a + 3.0) * x.square() + 1.0
    outer = a * x.pow(3) - 5.0 * a * x.square() + 8.0 * a * x - 4.0 * a
    matrix = torch.where(
        x <= 1.0, inner, torch.where(x < 2.0, outer, torch.zeros_like(x))
    )
    return (matrix / matrix.sum(1, keepdim=True)).contiguous()


def _zoom(images, matrix):
    b = len(images)
    x = images.float().permute(0, 3, 1, 2).reshape(-1, 32, 32)
    x = torch.matmul(matrix, x)
    x = torch.matmul(x, matrix.T)
    return x.reshape(b, 3, 32, 32).permute(0, 2, 3, 1).clamp_(0.0, 255.0)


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
        for start in range(0, len(x), 4096):
            z = x[start:start + 4096] - self.mean
            cov.addmm_(z.T, z)
        cov.div_(max(1, len(x) - 1))
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0)[:self.dims].clamp_min(1e-9)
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
    x = _normalize(x)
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
        replacements = x[
            torch.randint(n, (k,), generator=generator, device=device)
        ]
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
        linear = self.means * inv
        quadratic = -0.5 * inv
        offset = self.prior.log() - 0.5 * (
            self.means.square() * inv + self.variance.log()
        ).sum(1)
        self.inv_std = inv.sqrt()
        self.inv_prior = self.prior.rsqrt()
        self.logit_matrix = (
            torch.cat((linear, quadratic), dim=1).T / self.temperature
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
        centers = _spherical_kmeans(x, self.k, generator, iterations=16)
        self.means = centers * (math.sqrt(self.d) * 0.68)
        global_var = x.var(0, unbiased=False).clamp_min(0.03)
        self.variance = global_var[None, :].expand(self.k, -1).clone() * 0.70
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)
        final_temperature = self.temperature
        for iteration in range(21):
            self.temperature = final_temperature * (
                1.0 + 0.16 * max(0.0, 1.0 - iteration / 8.0)
            )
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
            variance = torch.maximum(
                variance, 0.085 * global_var[None, :] + 0.012
            )
            empty = counts < max(3.0, n / self.k * 0.007)
            replacements = x[
                torch.randint(n, (self.k,), generator=generator, device=device)
            ]
            self.means = torch.where(empty[:, None], replacements * 0.75, means)
            self.variance = torch.where(
                empty[:, None], global_var[None, :] * 0.70, variance
            )
            self.prior = counts + 0.003 * n / self.k
            self.prior = self.prior / self.prior.sum()
        self.temperature = final_temperature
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
        zero = (mass - self.prior[None, None, :, None]) * 1.45
        fv = torch.cat((zero, first, second * 0.7071067811865476), dim=-1)
        fv = _power(fv * self.inv_prior[None, None, :, None])
        fv = fv * torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.035)
        fv = _normalize(fv.flatten(2))
        if regions == 5:
            fv[:, 0].mul_(1.32)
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


class _Vocabulary:
    def __init__(self, size, sharpness=3.25):
        self.size = size
        self.sharpness = sharpness

    def fit(self, x, generator):
        z = _normalize(x)
        centers = _spherical_kmeans(z, self.size, generator, iterations=24)
        sample = z[:min(len(z), 16384)]
        top = (sample @ centers.T).topk(12, dim=1).values
        gap = (top[:, 0] - top[:, 7]).median()
        temperature = (gap / self.sharpness).clamp(0.012, 0.085)
        self.matrix = (centers.T / temperature).contiguous()
        return self

    def encode(self, x):
        return (_normalize(x) @ self.matrix).softmax(-1)


def _histogram(words, spatial):
    hist = torch.matmul(spatial, words)
    hist = _normalize(hist.clamp_min_(0).sqrt_())
    if spatial.shape[0] == 5:
        hist[:, 0].mul_(1.30)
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
        signed_angles = (
            torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 4)
        )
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
            self.side = 29
            self.pool_width = 5
            self.pool_stride = 2

    def _raw_color(self, opponent):
        size = 6 if self.mode == 0 else 4
        patches = _windows(opponent, size)
        patches = patches.reshape(
            len(opponent), self.side, self.side, size * size, 3
        )
        means = patches.mean(3, keepdim=True)
        residual = patches - means
        variance = residual.square().mean((3, 4), keepdim=True)
        residual = residual * torch.rsqrt(
            variance + (0.0014 if self.mode == 0 else 0.0009)
        )
        mean_color = means.squeeze(3)
        mean_color = torch.cat(
            (
                (mean_color[..., :1] - 0.86) * 2.2,
                mean_color[..., 1:] * 5.5,
            ),
            dim=-1,
        )
        contrast = (variance.squeeze(3) + 0.0002).log() * 0.46
        if self.mode == 0:
            return torch.cat(
                (residual.flatten(3), mean_color * 2.0, contrast), dim=-1
            )
        channel_contrast = (
            (patches - means).square().mean(3) + 0.0003
        ).log() * 0.34
        return torch.cat(
            (
                residual.flatten(3),
                mean_color * 1.25,
                contrast,
                channel_contrast,
            ),
            dim=-1,
        )

    def raw(self, images):
        x = images.float() * (1.0 / 255.0)
        opponent = x @ self.opponent
        if self.mode == 0 or self.mode == 3:
            return self._raw_color(opponent)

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
        if self.mode == 1:
            grad = torch.cat((unsigned, signed * 0.65), dim=-1) * magnitude
        else:
            grad = torch.cat((unsigned, signed * 0.85), dim=-1) * (
                magnitude * torch.rsqrt(magnitude + 0.045)
            )
        pixel = torch.cat((grad, opponent, opponent.square()), dim=-1)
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
            (hog, variation * 1.3, brightness * 1.35, chroma * 1.35, contrast),
            dim=-1,
        )


class _Pipeline:
    def __init__(self, mode, device, generator):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.descriptor = _Descriptor(mode, device)
        side = self.descriptor.side
        self.base_spatial = _spatial_matrix(side, 2, device)
        self.hist_spatial = _spatial_matrix(
            side, 3, device, include_global=False, sigma=0.55
        )
        self.pooling = _pool_matrix(
            side, self.descriptor.pool_width, self.descriptor.pool_stride, device
        )
        self.pooled_side = math.isqrt(self.pooling.shape[0])
        self.upper_side = self.pooled_side - 2
        self.upper_spatial = _spatial_matrix(self.upper_side, 2, device)
        self.upper_pooling = _pool_matrix(self.upper_side, 3, 1, device)
        self.second_side = self.upper_side - 2
        self.final_side = self.second_side - 2
        self.final_spatial = _spatial_matrix(
            self.final_side, 2, device, sigma=0.61
        )
        self.zoom_matrix = _resize_matrix(
            device, (28.5, 28.0, 27.0, 29.0)[mode]
        )

        base_dims = 40 if mode != 3 else 32
        whitening = (0.78, 0.60, 0.63, 0.83)[mode]
        self.base_pca = _PCA(base_dims, whitening, 0.055)
        self.base_fisher = _Fisher(64, 15, 1.32)
        self.vocabulary = _Vocabulary(1024, 3.30)
        self.pool_pca = _PCA(88, 0.57, 0.045)
        self.upper_pca = _PCA(64, 0.65, 0.055)
        self.upper_fisher = _Fisher(96, 7, 1.38)
        self.upper_vocabulary = _Vocabulary(2560, 3.55)
        self.second_pca = _PCA(96, 0.52, 0.055)
        self.final_pca = _PCA(64, 0.58, 0.060)
        self.final_fisher = _Fisher(64, 7, 1.43)
        self.final_vocabulary = _Vocabulary(2048, 3.65)
        self.sample_batch = 32 if mode in (0, 3) else 64
        self.batch = 16 if mode in (0, 3) else 32
        self.zoom_weight = (0.63, 0.66, 0.57, 0.60)[mode]

    def _sample(self, images, transform, count, per_image):
        n = min(len(images), (count + per_image - 1) // per_image)
        permutation = torch.randperm(
            len(images), generator=self.generator, device=self.device
        )[:n]
        samples = []
        for start in range(0, n, self.sample_batch):
            batch = images[permutation[start:start + self.sample_batch]]
            choices = torch.rand(
                len(batch), 2, generator=self.generator, device=self.device
            )
            flip = choices[:, 0, None, None, None] < 0.5
            zoom = choices[:, 1, None, None, None] < 0.32
            batch = torch.where(flip, batch.flip(2), batch)
            batch = torch.where(zoom, _zoom(batch, self.zoom_matrix), batch.float())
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
        return torch.cat((histogram, local * 0.78), dim=-1)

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

    def _second_from_upper(self, upper, q, words):
        histogram = torch.matmul(self.upper_pooling, words)
        histogram = _normalize(histogram.clamp_min_(0).sqrt_())
        local = self.upper_fisher.local_statistics(
            upper, q, self.upper_pooling, 8
        )
        return torch.cat((histogram, local * 0.67), dim=-1)

    def _second(self, images):
        upper = self._upper(images)
        q = self.upper_fisher.posterior(upper)
        words = self.upper_vocabulary.encode(upper)
        return self._second_from_upper(upper, q, words)

    def _final_input_from_second(self, second):
        z = self.second_pca.transform(second)
        z = z.reshape(len(z), self.second_side, self.second_side, -1)
        return _windows(z, 3)

    def _final_input(self, images):
        return self._final_input_from_second(self._second(images))

    def fit(self, images):
        raw = self._sample(images, self.descriptor.raw, 168000, 28)
        self.base_pca.fit(raw)
        base_sample = self.base_pca.transform(raw)
        del raw
        self.base_fisher.fit(base_sample, self.generator)
        self.vocabulary.fit(base_sample, self.generator)
        del base_sample

        pooled = self._sample(images, self._pooled, 120000, 24)
        self.pool_pca.fit(pooled)
        del pooled

        upper = self._sample(images, self._upper_input, 156000, 24)
        self.upper_pca.fit(upper)
        upper_sample = self.upper_pca.transform(upper)
        del upper
        self.upper_fisher.fit(upper_sample, self.generator)
        self.upper_vocabulary.fit(upper_sample, self.generator)
        del upper_sample

        second = self._sample(images, self._second, 88000, 16)
        self.second_pca.fit(second)
        del second

        final = self._sample(images, self._final_input, 112000, 16)
        self.final_pca.fit(final)
        final_sample = self.final_pca.transform(final)
        del final
        self.final_fisher.fit(final_sample, self.generator)
        self.final_vocabulary.fit(final_sample, self.generator)
        del final_sample

        self.dims = (
            self.base_fisher.output_dims * 5,
            self.vocabulary.size * 9,
            self.upper_fisher.output_dims * 5,
            self.upper_vocabulary.size * 5,
            self.final_fisher.output_dims * 5,
            self.final_vocabulary.size * 5,
        )
        return self

    def _encode_views(self, images):
        base = self._base(images)
        q = self.base_fisher.posterior(base)
        first = self.base_fisher.encode(base, self.base_spatial, q)
        words = self.vocabulary.encode(base)
        hist = _histogram(words, self.hist_spatial)
        pooled = self._pooled_from_base(base, q, words)
        del words, q, base

        upper_input = self._upper_input_from_pool(pooled)
        del pooled
        upper = self.upper_pca.transform(upper_input)
        del upper_input
        upper = upper.reshape(len(images), -1, upper.shape[-1])
        q = self.upper_fisher.posterior(upper)
        second = self.upper_fisher.encode(upper, self.upper_spatial, q)
        words = self.upper_vocabulary.encode(upper)
        upper_hist = _histogram(words, self.upper_spatial)
        pooled = self._second_from_upper(upper, q, words)
        del words, q, upper

        final_input = self._final_input_from_second(pooled)
        del pooled
        final = self.final_pca.transform(final_input)
        del final_input
        final = final.reshape(len(images), -1, final.shape[-1])
        third = self.final_fisher.encode(final, self.final_spatial)
        final_hist = _histogram(
            self.final_vocabulary.encode(final), self.final_spatial
        )
        return first, hist, second, upper_hist, third, final_hist

    def encode(self, images):
        n = len(images)
        original = images.float()
        zoomed = _zoom(original, self.zoom_matrix)
        views = torch.cat(
            (original, original.flip(2), zoomed, zoomed.flip(2)), dim=0
        )
        blocks = self._encode_views(views)
        result = []
        for x in blocks:
            native = _normalize(x[:n] + x[n:2 * n])
            enlarged = _normalize(x[2 * n:3 * n] + x[3 * n:])
            result.append(_normalize(native + self.zoom_weight * enlarged))
        return tuple(result)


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
            mean.add_(bank[start:start + 512].float().sum(0))
        mean.div_(n)
        for start in range(0, n, 512):
            z = bank[start:start + 512].float()
            bank[start:start + 512].copy_(_normalize(z - mean))
        return mean

    def _gram_add(self, gram, bank, weight):
        n = bank.shape[0]
        block = 1024 if self.cuda else 256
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

    def _nonlinear(self, s):
        return s.square() * (0.245 + 0.065 * s)

    def _solve(self, gram, targets):
        n = len(gram)
        gram.diagonal().add_(0.085)
        if not self.cuda or n <= 8192:
            factor = torch.linalg.cholesky(gram)
            return torch.cholesky_solve(targets, factor).contiguous()

        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            block = 4096
            rhs = targets.clone()
            for start in range(0, n, block):
                end = min(n, start + block)
                diagonal = gram[start:end, start:end]
                factor = torch.linalg.cholesky(diagonal)
                diagonal.copy_(factor)
                rhs[start:end].copy_(
                    torch.linalg.solve_triangular(
                        factor, rhs[start:end], upper=False
                    )
                )
                if end < n:
                    panel = gram[end:, start:end]
                    solved = torch.linalg.solve_triangular(
                        factor, panel.T, upper=False
                    ).T.contiguous()
                    panel.copy_(solved)
                    rhs[end:].addmm_(solved, rhs[start:end], alpha=-1.0)
                    for row in range(end, n, block):
                        row_end = min(n, row + block)
                        gram[row:row_end, end:row_end].addmm_(
                            solved[row - end:row_end - end],
                            solved[:row_end - end].T,
                            alpha=-1.0,
                        )
                    del solved
                del factor
            for start in reversed(range(0, n, block)):
                end = min(n, start + block)
                if end < n:
                    rhs[start:end].addmm_(
                        gram[end:, start:end].T, rhs[end:], alpha=-1.0
                    )
                rhs[start:end].copy_(
                    torch.linalg.solve_triangular(
                        gram[start:end, start:end].T,
                        rhs[start:end],
                        upper=True,
                    )
                )
            return rhs.contiguous()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32

    def _primal_weights(self, bank, alpha, weight):
        d = bank.shape[1]
        output = torch.zeros(
            (d, alpha.shape[1]), device=self.device, dtype=torch.float32
        )
        for start in range(0, len(bank), 1024):
            end = min(len(bank), start + 1024)
            z = bank[start:end].to(device=self.device, dtype=torch.float32)
            output.addmm_(z.T, alpha[start:end], alpha=weight)
        return output.contiguous()

    def _prepare_graph(self, images):
        self.graph = None
        if not self.cuda:
            return
        self.graph_input = images[:1].clone()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                warmup = self._scores(self.graph_input)
            del warmup
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.graph_result = self._scores(self.graph_input).argmax(1)
        self.graph = graph
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.graph = None
        self.pipelines = []
        self.banks = []
        self.means = []
        self.primal = []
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
        n = len(labels)
        self.n = n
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
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        self.storage_dtype = torch.float16 if self.cuda else torch.float32

        self.mode_weights = (0.285, 0.285, 0.240, 0.190)
        self.linear_weights = (0.205, 0.110, 0.295, 0.165, 0.140, 0.085)
        self.kernel_weights = (0.0, 0.175, 0.420, 0.255, 0.0, 0.150)
        self.linear_scale = 0.690
        self.dual_indices = (1, 2, 3, 5)
        self.primal_indices = (0, 4)
        host_banks = []

        for mode, mode_weight in enumerate(self.mode_weights):
            pipeline = _Pipeline(mode, self.device, self.generator)
            pipeline.fit(images)
            self.pipelines.append(pipeline)
            banks = [
                torch.empty((n, d), device=self.device, dtype=self.storage_dtype)
                for d in pipeline.dims
            ]
            for start in range(0, n, pipeline.batch):
                end = min(n, start + pipeline.batch)
                features = pipeline.encode(images[start:end])
                for j in range(len(banks)):
                    banks[j][start:end].copy_(features[j])
                del features

            means = []
            host = {}
            for j in range(len(banks)):
                means.append(self._center_bank(banks[j]))
                if j in self.dual_indices:
                    self._gram_add(
                        gram, banks[j], mode_weight * self.kernel_weights[j]
                    )
                else:
                    host[j] = banks[j].cpu()
                    banks[j] = None
            self.means.append(means)
            self.banks.append(banks)
            host_banks.append(host)
            if self.cuda:
                torch.cuda.empty_cache()

        for start in range(0, n, 1024):
            part = gram[start:start + 1024]
            part.copy_(self._nonlinear(part))
        del part

        for mode, mode_weight in enumerate(self.mode_weights):
            for j in range(6):
                weight = self.linear_scale * mode_weight * self.linear_weights[j]
                if j in self.dual_indices:
                    self._gram_add(gram, self.banks[mode][j], weight)
                else:
                    temporary = host_banks[mode][j].to(self.device)
                    self._gram_add(gram, temporary, weight)
                    del temporary

        if self.cuda:
            torch.cuda.empty_cache()
        self.alpha = self._solve(gram, targets)
        del gram, targets
        if self.cuda:
            torch.cuda.empty_cache()

        for mode, mode_weight in enumerate(self.mode_weights):
            primal = {}
            for j in self.primal_indices:
                weight = self.linear_scale * mode_weight * self.linear_weights[j]
                primal[j] = self._primal_weights(
                    host_banks[mode].pop(j), self.alpha, weight
                )
            self.primal.append(primal)
        del host_banks

        if self.cuda:
            torch.cuda.empty_cache()
        self._prepare_graph(images)
        del images
        if self.cuda:
            torch.cuda.synchronize(self.device)
        return self

    def _scores(self, images):
        b = len(images)
        similarities = torch.zeros(
            (b, self.n), device=self.device, dtype=torch.float32
        )
        linear = torch.zeros_like(similarities)
        scores = torch.zeros(
            (b, len(self.classes)), device=self.device, dtype=torch.float32
        )
        for mode, pipeline in enumerate(self.pipelines):
            blocks = pipeline.encode(images)
            mode_weight = self.mode_weights[mode]
            for j in range(6):
                z = _normalize(blocks[j] - self.means[mode][j])
                if j in self.primal_indices:
                    scores.addmm_(z, self.primal[mode][j])
                else:
                    z = z.to(self.storage_dtype)
                    bank = self.banks[mode][j]
                    if self.cuda:
                        values = torch.mm(z, bank.T, out_dtype=torch.float32)
                    else:
                        values = z @ bank.T
                    similarities.add_(
                        values, alpha=mode_weight * self.kernel_weights[j]
                    )
                    linear.add_(
                        values,
                        alpha=self.linear_scale * mode_weight * self.linear_weights[j],
                    )
                    del values
            del blocks
        linear.add_(self._nonlinear(similarities))
        scores.addmm_(linear, self.alpha)
        return scores + self.class_mean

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
                return self.classes[self.graph_result.cpu().numpy()]
            result = torch.empty(len(images), device=self.device, dtype=torch.long)
            for i in range(len(images)):
                self.graph_input.copy_(images[i:i + 1])
                self.graph.replay()
                result[i:i + 1].copy_(self.graph_result)
            return self.classes[result.cpu().numpy()]

        result = []
        for i in range(len(images)):
            result.append(self._scores(images[i:i + 1]).argmax(1))
        return self.classes[torch.cat(result).cpu().numpy()]
