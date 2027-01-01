import math
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min(eps))


def _root(x):
    return x.sign() * x.abs().sqrt()


def _windows(x, size, stride=1, dilation=1):
    b, h, w, c = x.shape
    extent = (size - 1) * dilation + 1
    z = x.unfold(1, extent, stride).unfold(2, extent, stride)
    if dilation != 1:
        z = z[..., ::dilation, ::dilation]
    return z.permute(0, 1, 2, 4, 5, 3).reshape(
        b, z.shape[1], z.shape[2], size * size * c
    )


def _pool_matrix(side, width, stride, device):
    coords = torch.arange(side, device=device, dtype=torch.float32)
    centers = torch.arange(
        0, side - width + 1, stride, device=device, dtype=torch.float32
    ) + (width - 1) * 0.5
    delta = coords[None, :] - centers[:, None]
    weights = torch.exp(-0.5 * (delta / (width * 0.37)).square())
    weights.mul_(delta.abs() <= (width - 1) * 0.5)
    weights.div_(weights.sum(1, keepdim=True))
    return torch.einsum("ai,bj->abij", weights, weights).reshape(
        len(centers) ** 2, side ** 2
    ).contiguous()


def _spatial_matrix(side, grid, device, global_region=True, sigma=0.54):
    coords = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    delta = (coords[None, :] - centers[:, None]) * grid
    weights = torch.exp(-0.5 * (delta / sigma).square())
    weights.div_(weights.sum(0, keepdim=True))
    matrix = torch.einsum("ai,bj->abij", weights, weights).reshape(
        grid * grid, side * side
    )
    if global_region:
        matrix = torch.cat((torch.ones_like(matrix[:1]), matrix), dim=0)
    return (matrix / matrix.sum(1, keepdim=True)).contiguous()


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
        cov.div_(max(len(x) - 1, 1))
        values, vectors = torch.linalg.eigh((cov + cov.T) * 0.5)
        values = values.flip(0)[:self.dims].clamp_min(1e-10)
        vectors = vectors.flip(1)[:, :self.dims]
        regularizer = values.mean() * self.floor
        scale = (values + regularizer).pow(-0.5 * self.whitening)
        self.matrix = (vectors * scale[None, :]).contiguous()
        self.bias = -(self.mean @ self.matrix)
        self.dims = self.matrix.shape[1]
        self.multiplier = math.sqrt(self.dims)
        return self

    def transform(self, x):
        shape = x.shape
        z = torch.addmm(
            self.bias, x.reshape(-1, shape[-1]), self.matrix
        )
        z = _unit(z) * self.multiplier
        return z.reshape(*shape[:-1], self.dims)


def _spherical_kmeans(x, k, generator, iterations=22):
    x = _unit(x)
    device = x.device
    n, d = x.shape
    if n >= k:
        indices = torch.randperm(n, generator=generator, device=device)[:k]
    else:
        indices = torch.randint(n, (k,), generator=generator, device=device)
    centers = x[indices].clone()
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device)
        transposed = centers.T.contiguous()
        for start in range(0, n, 8192):
            batch = x[start:start + 8192]
            labels = (batch @ transposed).argmax(1)
            sums.index_add_(0, labels, batch)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=x.dtype))
        replacements = x[
            torch.randint(n, (k,), generator=generator, device=device)
        ]
        centers = torch.where(
            (counts > 1)[:, None], _unit(sums), replacements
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
        linear = self.means * inv
        quadratic = -0.5 * inv
        offset = self.prior.log() - 0.5 * (
            self.means.square() * inv + self.variance.log()
        ).sum(1)
        self.logit_matrix = (
            torch.cat((linear, quadratic), dim=1).T / self.temperature
        ).contiguous()
        self.logit_bias = offset / self.temperature

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        zz = torch.cat((z, z.square()), dim=1)
        logits = torch.addmm(self.logit_bias, zz, self.logit_matrix)
        return logits.softmax(-1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        self.d = x.shape[1]
        self.second_dims = min(self.second_dims, self.d)
        n = len(x)
        device = x.device
        centers = _spherical_kmeans(x, self.k, generator, 18)
        self.means = centers * (math.sqrt(self.d) * 0.66)
        global_var = x.var(0, unbiased=False).clamp_min(0.025)
        self.variance = global_var[None, :].expand(self.k, -1).clone() * 0.72
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)
        shrinkage = 0.13 if self.d <= 64 else 0.19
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
            denominator = counts[:, None].clamp_min(1e-5)
            means = sums / denominator
            variance = squares / denominator - means.square()
            variance = (
                (1.0 - shrinkage) * variance
                + shrinkage * global_var[None, :]
            )
            variance = torch.maximum(
                variance, 0.085 * global_var[None, :] + 0.012
            )
            empty = counts < max(3.0, n / self.k * 0.009)
            replacements = x[
                torch.randint(n, (self.k,), generator=generator, device=device)
            ]
            self.means = torch.where(empty[:, None], replacements * 0.70, means)
            self.variance = torch.where(
                empty[:, None], global_var[None, :] * 0.72, variance
            )
            self.prior = counts + 0.01 * n / self.k
            self.prior.div_(self.prior.sum())
        self._prepare()
        self.output_dims = self.k * (1 + self.d + self.second_dims)
        return self

    def encode(self, x, spatial, q):
        b, length, d = x.shape
        regions = spatial.shape[0]
        weighted = q.transpose(1, 2)[:, None, :, :] * spatial[None, :, None, :]
        weighted = weighted.reshape(b, regions * self.k, length)
        sd = self.second_dims
        moments = torch.cat((x, x[..., :sd].square()), dim=-1)
        stats = torch.bmm(weighted, moments).reshape(
            b, regions, self.k, d + sd
        )
        mass = weighted.sum(-1).reshape(b, regions, self.k, 1)
        first_raw = stats[..., :d]
        first = (first_raw - mass * self.means) * self.inv_std
        second = (
            stats[..., d:]
            - 2.0 * first_raw[..., :sd] * self.means[:, :sd]
            + mass * self.means[:, :sd].square()
        ) / self.variance[:, :sd] - mass
        zero = (mass - self.prior[None, None, :, None]) * 1.4
        fv = torch.cat(
            (zero, first, second * 0.7071067811865476), dim=-1
        )
        fv = _root(fv * self.inv_prior[None, None, :, None])
        fv = fv * torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.028)
        fv = _unit(fv.flatten(2))
        fv[:, 0].mul_(1.27)
        return _unit(fv.flatten(1))

    def local_statistics(self, x, q, pooling, dims):
        b, length, d = x.shape
        z = x[..., :dims]
        weighted = q[..., None] * z[:, :, None, :]
        weighted = weighted.reshape(b, length, self.k * dims)
        first = torch.matmul(pooling, weighted).reshape(
            b, pooling.shape[0], self.k, dims
        )
        mass = torch.matmul(pooling, q)
        first = (
            first - mass[..., None] * self.means[:, :dims]
        ) * self.inv_std[:, :dims]
        first = first * self.inv_prior[None, None, :, None].sqrt()
        return _unit(_root(first).flatten(2))


class _Vocabulary:
    def __init__(self, size, softness):
        self.size = size
        self.softness = softness

    def fit(self, x, generator):
        z = _unit(x)
        centers = _spherical_kmeans(z, self.size, generator, 25)
        sample = z[:min(len(z), 16384)]
        top = (sample @ centers.T).topk(12, dim=1).values
        gap = (top[:, 0] - top[:, 9]).median()
        temperature = (gap / self.softness).clamp(0.011, 0.085)
        self.matrix = (centers.T / temperature).contiguous()
        return self

    def encode(self, x):
        shape = x.shape
        z = _unit(x.reshape(-1, shape[-1]))
        return (z @ self.matrix).softmax(-1).reshape(
            *shape[:-1], self.size
        )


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
            device=device,
            dtype=torch.float32,
        )
        angles = torch.arange(8, device=device, dtype=torch.float32)
        unsigned = angles * (math.pi / 8)
        signed = angles * (math.pi / 4)
        self.unsigned_dirs = torch.stack(
            (unsigned.cos(), unsigned.sin()), dim=0
        )
        self.signed_dirs = torch.stack(
            (signed.cos(), signed.sin()), dim=0
        )
        self.side = (27, 25, 29, 21)[mode]

    def _raw_color(self, x):
        size = 6 if self.mode == 0 else 4
        patches = _windows(x, size).reshape(
            len(x), self.side, self.side, size * size, 3
        )
        means = patches.mean(3, keepdim=True)
        residual = patches - means
        variance = residual.square().mean((3, 4), keepdim=True)
        if self.mode == 0:
            residual = residual * torch.rsqrt(variance + 0.0013)
            brightness_scale = 3.9
            chroma_scale = 9.5
            contrast_scale = 0.46
        else:
            channel_variance = residual.square().mean(3, keepdim=True)
            residual = residual * torch.rsqrt(
                0.65 * variance + 0.35 * channel_variance + 0.0010
            )
            brightness_scale = 2.0
            chroma_scale = 5.7
            contrast_scale = 0.32
        mean_color = means.squeeze(3)
        brightness = (mean_color[..., :1] - 0.86) * brightness_scale
        chroma = mean_color[..., 1:] * chroma_scale
        contrast = (variance.squeeze(3) + 0.0002).log() * contrast_scale
        return torch.cat(
            (residual.flatten(3), brightness, chroma, contrast), dim=-1
        )

    def _gradient(self, x, opponent):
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
        if self.mode == 3:
            gx = 0.55 * gx + 0.45 * dx.mean(-1, keepdim=True)
            gy = 0.55 * gy + 0.45 * dy.mean(-1, keepdim=True)
        magnitude = (gx.square() + gy.square() + 1e-10).sqrt()
        direction = torch.cat((gx, gy), dim=-1) / magnitude
        unsigned = (direction @ self.unsigned_dirs).square()
        unsigned = unsigned.square().square().square()
        unsigned = unsigned / unsigned.sum(-1, keepdim=True).clamp_min(1e-8)
        signed = (direction @ self.signed_dirs).clamp_min_(0)
        signed = signed.square().square()
        signed = signed / signed.sum(-1, keepdim=True).clamp_min(1e-8)
        grad = torch.cat((unsigned, signed * 0.72), dim=-1) * magnitude
        pixel = torch.cat((grad, opponent, opponent.square()), dim=-1)
        cell_size = 2 if self.mode == 1 else 3
        cells = pixel.unfold(1, cell_size, 1).unfold(2, cell_size, 1)
        cells = cells.mean((-1, -2))
        patches = _windows(cells, 4, dilation=cell_size).reshape(
            len(x), self.side, self.side, 16, 22
        )
        hog = patches[..., :16]
        hog = hog / (hog.sum((3, 4), keepdim=True) + 0.035)
        hog = _unit(hog.clamp_min_(0).sqrt_().flatten(3))
        color = patches[..., 16:19]
        mean = color.mean(3, keepdim=True)
        color_var = (
            patches[..., 19:22].mean(3, keepdim=True) - mean.square()
        ).clamp_min_(0)
        variation = (color - mean) * torch.rsqrt(
            color_var.mean(-1, keepdim=True) + 0.0023
        )
        variation = variation.flatten(3)
        brightness = mean[..., 0] - 0.86
        chroma = mean[..., 1:].squeeze(3)
        contrast = (color_var.squeeze(3) + 0.0007).log()
        if self.mode == 1:
            return torch.cat(
                (
                    hog,
                    variation * 0.054,
                    brightness * 0.33,
                    chroma * 0.75,
                    contrast * 0.040,
                ),
                dim=-1,
            )
        return torch.cat(
            (
                hog,
                variation * 0.088,
                brightness * 0.54,
                chroma * 1.15,
                contrast * 0.052,
            ),
            dim=-1,
        )

    def raw(self, images):
        x = images.float().mul_(1.0 / 255.0)
        opponent = x @ self.opponent
        if self.mode in (0, 2):
            return self._raw_color(opponent)
        return self._gradient(x, opponent)


class _Covariance:
    def __init__(self, dims, spatial, device):
        self.dims = dims
        self.spatial = spatial
        indices = torch.triu_indices(dims, dims, device=device)
        self.i = indices[0]
        self.j = indices[1]
        self.scale = torch.where(
            self.i == self.j,
            torch.ones_like(self.i, dtype=torch.float32),
            torch.full_like(self.i, math.sqrt(2.0), dtype=torch.float32),
        )
        self.output_dims = len(self.i) * spatial.shape[0]

    def encode(self, x):
        b, length, _ = x.shape
        z = x[..., :self.dims]
        regions = self.spatial.shape[0]
        weighted = z[:, None, :, :] * self.spatial[None, :, :, None]
        weighted = weighted.permute(0, 1, 3, 2).reshape(
            b, regions * self.dims, length
        )
        covariance = torch.bmm(weighted, z).reshape(
            b, regions, self.dims, self.dims
        )
        values = covariance[:, :, self.i, self.j] * self.scale
        values = _unit(_root(values))
        values[:, 0].mul_(1.20)
        return _unit(values.flatten(1))


class _Pipeline:
    def __init__(self, mode, device, generator):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.descriptor = _Descriptor(mode, device)
        side = self.descriptor.side
        self.pool1 = _pool_matrix(side, 5, 2, device)
        self.side1 = math.isqrt(self.pool1.shape[0])
        self.side2 = self.side1 - 2
        self.pool2 = _pool_matrix(self.side2, 3, 1, device)
        self.side3 = math.isqrt(self.pool2.shape[0])
        self.side4 = self.side3 - 1

        self.spatial0 = _spatial_matrix(side, 2, device)
        self.spatial1 = _spatial_matrix(self.side2, 2, device)
        self.spatial2 = _spatial_matrix(self.side4, 2, device)
        self.hist0 = _spatial_matrix(side, 3, device, False, 0.50)
        self.hist1 = _spatial_matrix(self.side2, 3, device, False, 0.54)
        self.hist2 = _spatial_matrix(self.side4, 2, device, False, 0.58)

        base_dims = (48, 48, 40, 48)[mode]
        base_whitening = (0.80, 0.63, 0.84, 0.57)[mode]
        self.base_pca = _PCA(base_dims, base_whitening, 0.05)
        self.base_fisher = _Fisher(96, 32, 1.29)
        self.base_vocab = _Vocabulary(1024, 3.35)

        self.pool_pca = _PCA(128, 0.45, 0.060)
        self.middle_pca = _PCA(96, 0.62, 0.060)
        self.middle_fisher = _Fisher(128, 32, 1.42)
        self.middle_vocab = _Vocabulary(1536, 3.70)

        self.pool2_pca = _PCA(128, 0.43, 0.065)
        self.top_pca = _PCA(112, 0.56, 0.070)
        self.top_fisher = _Fisher(96, 16, 1.48)
        self.top_vocab = _Vocabulary(1536, 3.90)

        self.cov0 = _Covariance(
            64, _spatial_matrix(self.side1, 2, device), device
        )
        self.cov1 = _Covariance(
            64, _spatial_matrix(self.side3, 2, device), device
        )
        self.cov2 = _Covariance(64, self.spatial2, device)
        self.sample_batch = (48, 32, 48, 40)[mode]
        self.batch = (32, 28, 32, 32)[mode]
        if device.type != "cuda":
            self.sample_batch = 12
            self.batch = 8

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
                generator=self.generator,
                device=self.device,
            )
            sample = z.gather(
                1, indices[..., None].expand(-1, -1, z.shape[-1])
            )
            samples.append(sample.flatten(0, 1).contiguous())
        return torch.cat(samples, dim=0)[:count]

    def _base(self, images):
        raw = self.descriptor.raw(images)
        z = self.base_pca.transform(raw)
        return z.reshape(len(images), -1, z.shape[-1])

    def _pool_features(self, x, q, words, fisher, pooling, local_dims):
        histogram = torch.matmul(pooling, words)
        histogram = _unit(histogram.clamp_min_(0).sqrt_())
        local = fisher.local_statistics(x, q, pooling, local_dims)
        average = _unit(torch.matmul(pooling, x))
        return torch.cat(
            (histogram, local * 0.76, average * 0.45), dim=-1
        )

    def _first_pool(self, images):
        z = self._base(images)
        q = self.base_fisher.posterior(z)
        words = self.base_vocab.encode(z)
        return self._pool_features(
            z, q, words, self.base_fisher, self.pool1, 8
        )

    def _middle_input(self, images):
        pooled = self.pool_pca.transform(self._first_pool(images))
        return _windows(
            pooled.reshape(len(images), self.side1, self.side1, -1), 3
        )

    def _middle(self, images):
        z = self.middle_pca.transform(self._middle_input(images))
        return z.reshape(len(images), -1, z.shape[-1])

    def _second_pool(self, images):
        z = self._middle(images)
        q = self.middle_fisher.posterior(z)
        words = self.middle_vocab.encode(z)
        return self._pool_features(
            z, q, words, self.middle_fisher, self.pool2, 8
        )

    def _top_input(self, images):
        pooled = self.pool2_pca.transform(self._second_pool(images))
        return _windows(
            pooled.reshape(len(images), self.side3, self.side3, -1), 2
        )

    def fit(self, images):
        raw = self._sample(images, self.descriptor.raw, 180000, 30)
        self.base_pca.fit(raw)
        base = self.base_pca.transform(raw)
        del raw
        self.base_fisher.fit(base, self.generator)
        self.base_vocab.fit(base, self.generator)
        del base

        pooled = self._sample(images, self._first_pool, 125000, 25)
        self.pool_pca.fit(pooled)
        del pooled

        middle_input = self._sample(images, self._middle_input, 150000, 25)
        self.middle_pca.fit(middle_input)
        middle = self.middle_pca.transform(middle_input)
        del middle_input
        self.middle_fisher.fit(middle, self.generator)
        self.middle_vocab.fit(middle, self.generator)
        del middle

        second_pool = self._sample(images, self._second_pool, 105000, 21)
        self.pool2_pca.fit(second_pool)
        del second_pool

        top_input = self._sample(images, self._top_input, 120000, 20)
        self.top_pca.fit(top_input)
        top = self.top_pca.transform(top_input)
        del top_input
        self.top_fisher.fit(top, self.generator)
        self.top_vocab.fit(top, self.generator)
        del top

        self.dims = (
            self.base_fisher.output_dims * 5,
            self.cov0.output_dims,
            self.middle_fisher.output_dims * 5,
            self.cov1.output_dims,
            self.top_fisher.output_dims * 5,
            self.cov2.output_dims,
        )
        self.hist_shapes = (
            (9, self.base_vocab.size),
            (9, self.middle_vocab.size),
            (4, self.top_vocab.size),
        )
        return self

    def _histogram(self, spatial, words):
        hist = torch.matmul(spatial, words)
        return _unit(hist.clamp_min_(0).sqrt_())

    def _encode_views(self, images):
        b = len(images)
        base = self._base(images)
        q = self.base_fisher.posterior(base)
        first = self.base_fisher.encode(base, self.spatial0, q)
        words = self.base_vocab.encode(base)
        hist0 = self._histogram(self.hist0, words)
        pooled = self._pool_features(
            base, q, words, self.base_fisher, self.pool1, 8
        )
        del base, q, words
        pooled = self.pool_pca.transform(pooled)
        cov0 = self.cov0.encode(pooled)
        middle_input = _windows(
            pooled.reshape(b, self.side1, self.side1, -1), 3
        )
        del pooled
        middle = self.middle_pca.transform(middle_input)
        middle = middle.reshape(b, -1, middle.shape[-1])
        del middle_input

        q = self.middle_fisher.posterior(middle)
        second = self.middle_fisher.encode(middle, self.spatial1, q)
        words = self.middle_vocab.encode(middle)
        hist1 = self._histogram(self.hist1, words)
        pooled = self._pool_features(
            middle, q, words, self.middle_fisher, self.pool2, 8
        )
        del middle, q, words
        pooled = self.pool2_pca.transform(pooled)
        cov1 = self.cov1.encode(pooled)
        top_input = _windows(
            pooled.reshape(b, self.side3, self.side3, -1), 2
        )
        del pooled
        top = self.top_pca.transform(top_input)
        top = top.reshape(b, -1, top.shape[-1])
        del top_input

        q = self.top_fisher.posterior(top)
        third = self.top_fisher.encode(top, self.spatial2, q)
        words = self.top_vocab.encode(top)
        hist2 = self._histogram(self.hist2, words)
        cov2 = self.cov2.encode(top)
        return (first, cov0, second, cov1, third, cov2), (hist0, hist1, hist2)

    def encode(self, images):
        n = len(images)
        views = torch.cat((images, images.flip(2)), dim=0)
        linear, hist = self._encode_views(views)
        linear = tuple(_unit(z[:n] + z[n:]) for z in linear)
        hist = tuple(_unit(z[:n] + z[n:]) for z in hist)
        return linear, hist


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.linear_means = []
        self.hist_means = []
        self.primal = []
        self.hist_banks = []
        self.graph = None

    def _center_linear(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, dtype=torch.float32, device=self.device)
        for start in range(0, n, 512):
            mean.add_(bank[start:start + 512].float().sum(0))
        mean.div_(n)
        for start in range(0, n, 512):
            chunk = bank[start:start + 512]
            chunk.copy_(_unit(chunk.float() - mean))
        return mean

    def _center_hist(self, bank):
        regions, n, d = bank.shape
        mean = torch.zeros((regions, d), device=self.device)
        for start in range(0, n, 512):
            mean.add_(bank[:, start:start + 512].float().sum(1))
        mean.div_(n)
        for start in range(0, n, 512):
            chunk = bank[:, start:start + 512]
            chunk.copy_(_unit(chunk.float() - mean[:, None, :]))
        return mean

    def _product(self, a, b):
        if self.device.type == "cuda":
            return torch.mm(a, b, out_dtype=torch.float32)
        return torch.mm(a, b)

    def _gram_linear(self, gram, bank, weight):
        n = len(bank)
        block = 2048 if self.device.type == "cuda" else 256
        transposed = bank.T
        for start in range(0, n, block):
            end = min(start + block, n)
            values = self._product(bank[start:end], transposed)
            gram[start:end].add_(values, alpha=weight)
            del values

    def _hist_kernel(self, values):
        return values * (0.57 + values * (0.32 + 0.11 * values))

    def _gram_hist(self, gram, bank, weight):
        regions, n, d = bank.shape
        block = 1536 if self.device.type == "cuda" else 256
        coefficient = weight / regions
        for region in range(regions):
            data = bank[region]
            transposed = data.T
            for start in range(0, n, block):
                end = min(start + block, n)
                values = self._product(data[start:end], transposed)
                gram[start:end].add_(
                    self._hist_kernel(values), alpha=coefficient
                )
                del values

    def _fit_gram_pipeline(self, pipeline, images, gram, linear_weights, hist_weights):
        n = len(images)
        linear_banks = [
            torch.empty(
                (n, d), device=self.device, dtype=self.storage_dtype
            )
            for d in pipeline.dims
        ]
        hist_banks = [
            torch.empty(
                (regions, n, d),
                device=self.device,
                dtype=self.storage_dtype,
            )
            for regions, d in pipeline.hist_shapes
        ]
        for start in range(0, n, pipeline.batch):
            end = min(start + pipeline.batch, n)
            linear, hist = pipeline.encode(images[start:end])
            for bank, z in zip(linear_banks, linear):
                bank[start:end].copy_(z)
            for bank, z in zip(hist_banks, hist):
                bank[:, start:end].copy_(z.transpose(0, 1))
            del linear, hist, z, bank

        linear_means = []
        hist_means = []
        for i, weight in enumerate(linear_weights):
            bank = linear_banks[i]
            linear_means.append(self._center_linear(bank))
            self._gram_linear(gram, bank, weight)
            linear_banks[i] = None
            del bank
        for i, weight in enumerate(hist_weights):
            bank = hist_banks[i]
            hist_means.append(self._center_hist(bank))
            self._gram_hist(gram, bank, weight)
            hist_banks[i] = None
            del bank
        return linear_means, hist_means

    def _solve(self, gram, targets):
        n = len(gram)
        block = 1024
        for start in range(0, n, block):
            end = min(n, start + block)
            for j in range(0, start, block):
                j_end = min(j + block, n)
                a = gram[start:end, j:j_end]
                b = gram[j:j_end, start:end]
                avg = (a + b.T) * 0.5
                a.copy_(avg)
                b.copy_(avg.T)
            diagonal = gram[start:end, start:end]
            diagonal.copy_((diagonal + diagonal.T) * 0.5)
        gram.diagonal().add_(0.145)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.30)
            factor = torch.linalg.cholesky(gram)
        result = torch.cholesky_solve(targets, factor)
        del factor
        return result.contiguous()

    def _make_prediction_model(
        self, pipeline, images, linear_means, hist_means, linear_weights
    ):
        n = len(images)
        classes = self.alpha.shape[1]
        primal = [
            torch.zeros((d, classes), device=self.device, dtype=torch.float32)
            for d in pipeline.dims
        ]
        hist_banks = [
            torch.empty(
                (regions, n, d),
                device=self.device,
                dtype=self.storage_dtype,
            )
            for regions, d in pipeline.hist_shapes
        ]
        for start in range(0, n, pipeline.batch):
            end = min(start + pipeline.batch, n)
            linear, hist = pipeline.encode(images[start:end])
            alpha = self.alpha[start:end]
            for z, mean, coefficients, weight in zip(
                linear, linear_means, primal, linear_weights
            ):
                z = z.to(self.storage_dtype).float()
                z = _unit(z - mean).to(self.storage_dtype).float()
                coefficients.addmm_(z.T, alpha, alpha=weight)
            for z, mean, bank in zip(hist, hist_means, hist_banks):
                z = z.to(self.storage_dtype).float()
                z = _unit(z - mean)
                bank[:, start:end].copy_(z.transpose(0, 1))
            del linear, hist, alpha, z
        return primal, hist_banks

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.graph = None
        self.pipelines = []
        self.linear_means = []
        self.hist_means = []
        self.primal = []
        self.hist_banks = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        if cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.cuda.empty_cache()
        self.storage_dtype = torch.float16 if cuda else torch.float32
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.n = len(labels)
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            device=self.device,
            dtype=torch.uint8,
        )
        indices = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.zeros(
            (self.n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, indices[:, None], 1.0)
        self.class_mean = targets.mean(0)
        targets.sub_(self.class_mean)

        gram = torch.zeros(
            (self.n, self.n), device=self.device, dtype=torch.float32
        )
        stream_weights = (0.285, 0.285, 0.205, 0.225)
        linear_relative = (
            (0.145, 0.066, 0.237, 0.075, 0.121, 0.056),
            (0.143, 0.062, 0.245, 0.075, 0.120, 0.055),
            (0.135, 0.070, 0.235, 0.080, 0.120, 0.060),
            (0.145, 0.065, 0.240, 0.075, 0.120, 0.055),
        )
        hist_relative = (0.090, 0.135, 0.075)
        self.linear_weights = []
        self.hist_weights = []

        for mode, stream_weight in enumerate(stream_weights):
            pipeline = _Pipeline(mode, self.device, self.generator)
            pipeline.fit(images)
            self.pipelines.append(pipeline)
            linear_weights = tuple(
                stream_weight * weight for weight in linear_relative[mode]
            )
            hist_weights = tuple(
                stream_weight * weight for weight in hist_relative
            )
            self.linear_weights.append(linear_weights)
            self.hist_weights.append(hist_weights)
            if cuda:
                torch.cuda.empty_cache()
            linear_means, hist_means = self._fit_gram_pipeline(
                pipeline, images, gram, linear_weights, hist_weights
            )
            self.linear_means.append(linear_means)
            self.hist_means.append(hist_means)
            if cuda:
                torch.cuda.empty_cache()

        self.alpha = self._solve(gram, targets)
        del gram, targets, indices
        if cuda:
            torch.cuda.empty_cache()

        for pipeline, linear_means, hist_means, linear_weights in zip(
            self.pipelines,
            self.linear_means,
            self.hist_means,
            self.linear_weights,
        ):
            primal, banks = self._make_prediction_model(
                pipeline, images, linear_means, hist_means, linear_weights
            )
            self.primal.append(primal)
            self.hist_banks.append(banks)
            if cuda:
                torch.cuda.empty_cache()

        del images
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self._capture_prediction()
        return self

    def _scores(self, images):
        b = len(images)
        output = self.class_mean[None, :].expand(b, -1).clone()
        similarities = torch.zeros(
            (b, self.n), device=self.device, dtype=torch.float32
        )
        for pipeline, linear_means, hist_means, primal, banks, weights in zip(
            self.pipelines,
            self.linear_means,
            self.hist_means,
            self.primal,
            self.hist_banks,
            self.hist_weights,
        ):
            linear, hist = pipeline.encode(images)
            for z, mean, coefficients in zip(linear, linear_means, primal):
                z = z.to(self.storage_dtype).float()
                z = _unit(z - mean).to(self.storage_dtype).float()
                output.addmm_(z, coefficients)
            for z, mean, bank, weight in zip(hist, hist_means, banks, weights):
                z = z.to(self.storage_dtype).float()
                z = _unit(z - mean).to(self.storage_dtype)
                z = z.transpose(0, 1).contiguous()
                if self.device.type == "cuda":
                    values = torch.bmm(
                        z, bank.transpose(1, 2), out_dtype=torch.float32
                    )
                else:
                    values = torch.bmm(z, bank.transpose(1, 2))
                similarities.add_(
                    self._hist_kernel(values).sum(0),
                    alpha=weight / bank.shape[0],
                )
            del linear, hist
        output.addmm_(similarities, self.alpha)
        return output

    def _capture_prediction(self):
        self.static_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self.static_input).argmax(1)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.static_output = self._scores(self.static_input).argmax(1)
        self.graph.replay()
        torch.cuda.synchronize()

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
                return self.classes[self.static_output.cpu().numpy()]
            indices = torch.empty(
                len(images), device=self.device, dtype=torch.long
            )
            for i in range(len(images)):
                self.static_input.copy_(images[i:i + 1])
                self.graph.replay()
                indices[i:i + 1].copy_(self.static_output)
            return self.classes[indices.cpu().numpy()]
        results = [
            self._scores(images[i:i + 1]).argmax(1)
            for i in range(len(images))
        ]
        return self.classes[torch.cat(results).cpu().numpy()]
