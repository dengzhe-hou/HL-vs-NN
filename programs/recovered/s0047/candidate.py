import math
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim, keepdim=True).clamp_min_(eps))


def _root(x):
    return x.sign() * x.abs().sqrt()


def _windows(x, width, stride=1):
    b, h, w, c = x.shape
    z = x.unfold(1, width, stride).unfold(2, width, stride)
    return z.permute(0, 1, 2, 4, 5, 3).reshape(
        b, z.shape[1], z.shape[2], width * width * c
    )


def _separable(w):
    return torch.einsum("ai,bj->abij", w, w).reshape(
        w.shape[0] ** 2, w.shape[1] ** 2
    ).contiguous()


def _pool(side, output_side, sigma, device):
    x = torch.arange(side, dtype=torch.float32, device=device)
    centers = (
        (torch.arange(output_side, dtype=torch.float32, device=device) + 0.5)
        * (side / output_side) - 0.5
    )
    distance = (x[None, :] - centers[:, None]) / sigma
    w = torch.exp(-0.5 * distance.square())
    w = w * (distance.abs() <= 2.35)
    return _separable(w / w.sum(1, keepdim=True))


def _regions(side, grid, device, global_region=True, sigma=0.53):
    x = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (
        torch.arange(grid, device=device, dtype=torch.float32) + 0.5
    ) / grid
    distance = (x[None, :] - centers[:, None]) * grid
    w = torch.exp(-0.5 * (distance / sigma).square())
    w = w / w.sum(0, keepdim=True)
    p = _separable(w)
    if global_region:
        p = torch.cat((torch.ones_like(p[:1]), p), 0)
    return (p / p.sum(1, keepdim=True)).contiguous()


def _mm_float(a, b):
    if a.dtype == torch.float16 and a.is_cuda:
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.mm(a, b)


class _PCA:
    def __init__(self, dims, whitening, floor):
        self.dims = dims
        self.whitening = whitening
        self.floor = floor

    def fit(self, x):
        x = x.reshape(-1, x.shape[-1])
        n, d = x.shape
        self.mean = x.mean(0)
        covariance = torch.zeros(
            d, d, device=x.device, dtype=torch.float32
        )
        for start in range(0, n, 4096):
            z = x[start:start + 4096] - self.mean
            covariance.addmm_(z.T, z)
        covariance.div_(max(1, n - 1))
        covariance = (covariance + covariance.T) * 0.5
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dims = min(self.dims, d)
        values = eigenvalues[-dims:].flip(0).clamp_min_(1e-9)
        vectors = eigenvectors[:, -dims:].flip(1)
        regularizer = values.mean() * self.floor
        scale = (values + regularizer).pow(-0.5 * self.whitening)
        self.matrix = (vectors * scale[None]).contiguous()
        self.bias = -(self.mean @ self.matrix)
        self.scale = math.sqrt(dims)
        return self

    def transform(self, x):
        shape = x.shape
        y = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        y = _unit(y) * self.scale
        return y.reshape(*shape[:-1], -1)


def _spherical_kmeans(x, k, generator, iterations):
    x = _unit(x)
    n, d = x.shape
    device = x.device
    if n >= k:
        indices = torch.randperm(n, device=device, generator=generator)[:k]
    else:
        indices = torch.randint(n, (k,), device=device, generator=generator)
    centers = x[indices].clone()
    chunk = 8192 if k <= 2048 else 4096
    for iteration in range(iterations):
        total = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device)
        matrix = centers.T.contiguous()
        for start in range(0, n, chunk):
            z = x[start:start + chunk]
            assignments = (z @ matrix).argmax(1)
            total.index_add_(0, assignments, z)
            counts.index_add_(
                0, assignments, torch.ones_like(assignments, dtype=x.dtype)
            )
        replacements = x[
            torch.randint(n, (k,), device=device, generator=generator)
        ]
        centers = torch.where(
            (counts > 0)[:, None], _unit(total), replacements
        )
    return centers.contiguous()


class _Vocabulary:
    def __init__(self, size, sharpness, iterations):
        self.size = size
        self.sharpness = sharpness
        self.iterations = iterations

    def fit(self, x, generator):
        x = _unit(x)
        centers = _spherical_kmeans(
            x, self.size, generator, self.iterations
        )
        sample = x[:min(len(x), 12288)]
        gaps = []
        for start in range(0, len(sample), 2048):
            similarities = sample[start:start + 2048] @ centers.T
            top = similarities.topk(12, dim=1).values
            gaps.append(top[:, 0] - top[:, 8])
        gap = torch.cat(gaps).median()
        temperature = (gap / self.sharpness).clamp(0.009, 0.090)
        self.matrix = (
            centers.T / (temperature * math.sqrt(x.shape[1]))
        ).contiguous()
        return self

    def encode(self, x):
        b, length, d = x.shape
        scores = x.reshape(-1, d) @ self.matrix
        return scores.softmax(-1).reshape(b, length, self.size)


class _Fisher:
    def __init__(self, components, dims, second_dims, temperature):
        self.k = components
        self.d = dims
        self.sd = second_dims
        self.temperature = temperature
        self.output_dims = components * (1 + dims + second_dims)

    def project(self, x):
        return _unit(x[..., :self.d]) * math.sqrt(self.d)

    def _prepare(self):
        inv = self.variance.reciprocal()
        self.inv_std = inv.sqrt()
        self.inv_prior = self.prior.rsqrt()
        self.logit_matrix = torch.cat(
            ((self.means * inv).T, (-0.5 * inv).T), dim=0
        ).contiguous() / self.temperature
        self.logit_bias = (
            self.prior.log()
            - 0.5 * (
                self.means.square() * inv + self.variance.log()
            ).sum(1)
        ) / self.temperature

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        statistics = torch.cat((z, z.square()), 1)
        logits = torch.addmm(
            self.logit_bias, statistics, self.logit_matrix
        )
        return logits.softmax(1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = self.project(x).reshape(-1, self.d).contiguous()
        n = len(x)
        device = x.device
        centers = _spherical_kmeans(x, self.k, generator, 17)
        self.means = centers * (math.sqrt(self.d) * 0.68)
        global_variance = x.var(0, unbiased=False).clamp_min_(0.035)
        self.variance = (
            global_variance[None].expand(self.k, -1).clone() * 0.73
        )
        self.prior = torch.full(
            (self.k,), 1.0 / self.k, device=device
        )
        for iteration in range(22):
            self._prepare()
            counts = torch.zeros(self.k, device=device)
            sums = torch.zeros_like(self.means)
            squares = torch.zeros_like(self.means)
            for start in range(0, n, 8192):
                z = x[start:start + 8192]
                q = self.posterior(z)
                counts.add_(q.sum(0))
                sums.addmm_(q.T, z)
                squares.addmm_(q.T, z.square())
            denom = counts[:, None].clamp_min(1e-6)
            means = sums / denom
            variance = squares / denom - means.square()
            variance = 0.87 * variance + 0.13 * global_variance[None]
            variance = torch.maximum(
                variance, global_variance[None] * 0.085 + 0.015
            )
            empty = counts < max(3.0, 0.009 * n / self.k)
            replacements = x[
                torch.randint(n, (self.k,), device=device, generator=generator)
            ]
            self.means = torch.where(
                empty[:, None], replacements * 0.73, means
            )
            self.variance = torch.where(
                empty[:, None], global_variance[None] * 0.73, variance
            )
            self.prior = counts + 0.003 * n / self.k
            self.prior.div_(self.prior.sum())
        self._prepare()
        return self

    def encode(self, x, spatial, q):
        b, length, d = x.shape
        regions = len(spatial)
        weights = (
            q.transpose(1, 2)[:, None] * spatial[None, :, None]
        ).reshape(b, regions * self.k, length)
        moments = torch.cat((x, x[..., :self.sd].square()), 2)
        stats = torch.bmm(weights, moments).reshape(
            b, regions, self.k, self.d + self.sd
        )
        mass = weights.sum(2).reshape(b, regions, self.k, 1)
        raw = stats[..., :self.d]
        first = (raw - mass * self.means) * self.inv_std
        mean = self.means[:, :self.sd]
        second = (
            stats[..., self.d:]
            - 2.0 * raw[..., :self.sd] * mean
            + mass * mean.square()
        ) / self.variance[:, :self.sd] - mass
        zero = (mass - self.prior[None, None, :, None]) * 1.45
        fv = torch.cat((zero, first, second * 0.7071067811865476), -1)
        fv = _root(fv * self.inv_prior[None, None, :, None])
        fv = fv * torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.035)
        fv = _unit(fv.flatten(2))
        fv[:, 0].mul_(1.30)
        return _unit(fv.flatten(1))

    def local(self, x, q, pooling, dims):
        b, length, d = x.shape
        residuals = (
            q[..., None] * x[:, :, None, :dims]
        ).reshape(b, length, self.k * dims)
        first = torch.matmul(pooling, residuals).reshape(
            b, len(pooling), self.k, dims
        )
        mass = torch.matmul(pooling, q)
        first = (
            first - mass[..., None] * self.means[:, :dims]
        ) * self.inv_std[:, :dims]
        first = first * self.inv_prior.sqrt()[None, None, :, None]
        return _unit(_root(first).flatten(2))


class _ImageDescriptor:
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
        angles = torch.arange(8, device=device, dtype=torch.float32)
        a = angles * (math.pi / 8)
        self.directions = torch.stack((a.cos(), a.sin()), 0)
        a = angles * (math.pi / 4)
        self.signed_directions = torch.stack((a.cos(), a.sin()), 0)
        self.side = (27, 13, 29)[mode]
        self.width = (6, 0, 4)[mode]

    def _gradients(self, x):
        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        dx[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        dx[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        dy[:, 1:-1] = x[:, 2:] - x[:, :-2]
        dy[:, 0] = x[:, 1] - x[:, 0]
        dy[:, -1] = x[:, -1] - x[:, -2]
        return dx, dy

    def raw(self, images):
        x = images.float().mul_(1.0 / 255.0)
        opponent = x @ self.opponent
        if self.mode != 1:
            width = self.width
            patches = _windows(opponent, width).reshape(
                len(x), self.side, self.side, width * width, 3
            )
            mean = patches.mean(3, keepdim=True)
            residual = patches - mean
            variance = residual.square().mean((3, 4), keepdim=True)
            residual = residual * torch.rsqrt(
                variance + (0.0014 if self.mode == 0 else 0.00085)
            )
            mean_color = mean.squeeze(3)
            brightness = (mean_color[..., :1] - 0.86) * 4.0
            chroma = mean_color[..., 1:] * 9.0
            contrast = (variance.squeeze(3) + 0.0002).log() * 0.43
            if self.mode == 0:
                return torch.cat(
                    (residual.flatten(3), brightness, chroma, contrast), -1
                )
            dx, dy = self._gradients(opponent[..., :1])
            gradients = _windows(torch.cat((dx, dy), -1), width)
            gradients = gradients * torch.rsqrt(
                variance.squeeze(3) + 0.0012
            )
            return torch.cat(
                (
                    residual.flatten(3),
                    gradients * 0.37,
                    brightness * 0.72,
                    chroma * 0.80,
                    contrast,
                ),
                -1,
            )

        dx, dy = self._gradients(x)
        strongest = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, strongest)
        gy = dy.gather(-1, strongest)
        gx = 0.75 * gx + 0.25 * dx.mean(-1, keepdim=True)
        gy = 0.75 * gy + 0.25 * dy.mean(-1, keepdim=True)
        magnitude = (gx.square() + gy.square() + 1e-10).sqrt()
        direction = torch.cat((gx, gy), -1) / magnitude
        unsigned = (direction @ self.directions).square()
        unsigned = unsigned.square().square().square()
        unsigned = unsigned / unsigned.sum(-1, keepdim=True).clamp_min_(1e-8)
        signed = (direction @ self.signed_directions).clamp_min_(0)
        signed = signed.square().square()
        signed = signed / signed.sum(-1, keepdim=True).clamp_min_(1e-8)
        orientation = torch.cat((unsigned, signed * 0.72), -1) * magnitude
        pixels = torch.cat((orientation, opponent, opponent.square()), -1)
        cells = pixels.reshape(len(x), 16, 2, 16, 2, 22).mean((2, 4))
        patches = _windows(cells, 4).reshape(len(x), 13, 13, 16, 22)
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
        brightness = (mean[..., 0] - 0.86) * 0.39
        chroma = mean[..., 1:].squeeze(3) * 0.85
        contrast = (variance.squeeze(3) + 0.0008).log() * 0.046
        return torch.cat(
            (hog, variation.flatten(3) * 0.065, brightness, chroma, contrast),
            -1,
        )


class _Stage:
    def __init__(
        self, side, words, fisher_k, fisher_d, second_d,
        sharpness, temperature, device, level
    ):
        self.side = side
        self.level = level
        self.fisher = _Fisher(
            fisher_k, fisher_d, second_d, temperature
        )
        self.vocabulary = _Vocabulary(
            words, sharpness, (23, 21, 19)[level]
        )
        self.fisher_spatial = _regions(side, 2, device)
        if level == 2:
            self.word_spatial = _regions(
                side, 2, device, global_region=True, sigma=0.51
            )
        else:
            self.word_spatial = _regions(
                side, 3, device, global_region=False, sigma=0.51
            )
        self.fv_dims = self.fisher.output_dims * 5
        self.word_dims = len(self.word_spatial) * words
        self.word_regions = len(self.word_spatial)

    def fit(self, sample, generator):
        self.fisher.fit(sample, generator)
        self.vocabulary.fit(sample, generator)
        return self

    def statistics(self, x):
        f = self.fisher.project(x)
        q = self.fisher.posterior(f)
        words = self.vocabulary.encode(x)
        return f, q, words

    def histogram(self, words):
        h = torch.matmul(self.word_spatial, words)
        h = _unit(h.clamp_min_(0).sqrt_())
        if self.level == 2:
            h[:, 0].mul_(1.22)
        return _unit(h.flatten(1))

    def pooled(self, f, q, words, pooling, residual_dims, residual_weight):
        histogram = torch.matmul(pooling, words)
        histogram = _unit(histogram.clamp_min_(0).sqrt_())
        residual = self.fisher.local(f, q, pooling, residual_dims)
        return torch.cat((histogram, residual * residual_weight), -1)


class _Pipeline:
    def __init__(self, mode, device, generator):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.descriptor = _ImageDescriptor(mode, device)
        self.side0 = self.descriptor.side
        self.pooled0 = (13, 12, 14)[mode]
        self.side1 = self.pooled0 - 2
        self.pooled1 = 6
        self.side2 = 4
        self.pool0 = _pool(
            self.side0, self.pooled0, (1.63, 0.91, 1.55)[mode], device
        )
        self.pool1 = _pool(
            self.side1, self.pooled1, (1.29, 1.18, 1.33)[mode], device
        )
        self.pca0 = _PCA(
            (56, 72, 56)[mode],
            (0.82, 0.64, 0.79)[mode],
            (0.045, 0.055, 0.045)[mode],
        )
        self.stage0 = _Stage(
            self.side0, 1536, 64, 40, 24,
            (3.85, 3.55, 3.90)[mode], 1.32, device, 0
        )
        self.pool_pca0 = _PCA(128, 0.54, 0.055)
        self.pca1 = _PCA(192, 0.64, 0.055)
        self.stage1 = _Stage(
            self.side1, 3072, 96, 48, 16,
            (3.85, 3.65, 3.85)[mode], 1.42, device, 1
        )
        self.pool_pca1 = _PCA(160, 0.49, 0.06)
        self.pca2 = _PCA(256, 0.57, 0.065)
        self.stage2 = _Stage(
            self.side2, 6144, 96, 48, 16,
            (3.75, 3.65, 3.80)[mode], 1.48, device, 2
        )
        self.linear_dims = (
            self.stage0.fv_dims,
            self.stage0.word_dims,
            self.stage1.fv_dims,
            self.stage2.fv_dims,
        )
        self.kernel_dims = (
            self.stage1.word_dims,
            self.stage2.word_dims,
        )
        self.sample_batch = 32 if mode != 1 else 64
        self.batch = 12 if mode != 1 else 24
        axis = torch.arange(32, device=device)
        shifts = ((0, 0), (-1, -1), (1, 1), (-1, 1), (1, -1))
        indices = []
        for dy, dx in shifts:
            iy = (axis + dy).abs()
            ix = (axis + dx).abs()
            iy = torch.where(iy > 31, 62 - iy, iy)
            ix = torch.where(ix > 31, 62 - ix, ix)
            indices.append((iy[:, None] * 32 + ix[None]).flatten())
        self.view_indices = torch.stack(indices)
        self.view_weights = torch.tensor(
            [0.40, 0.15, 0.15, 0.15, 0.15],
            device=device, dtype=torch.float32,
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
                (len(batch), 1, 1, 1),
                generator=self.generator, device=self.device
            ) < 0.5
            batch = torch.where(flip, batch.flip(2), batch)
            z = transform(batch)
            z = z.reshape(len(batch), -1, z.shape[-1])
            indices = torch.randint(
                z.shape[1], (len(batch), per_image),
                device=self.device, generator=self.generator
            )
            samples.append(
                z.gather(
                    1, indices[..., None].expand(-1, -1, z.shape[-1])
                ).flatten(0, 1).contiguous()
            )
        return torch.cat(samples, 0)[:count]

    def _base(self, images):
        z = self.pca0.transform(self.descriptor.raw(images))
        return z.reshape(len(images), -1, z.shape[-1])

    def _pool_zero(self, images):
        z = self._base(images)
        f, q, words = self.stage0.statistics(z)
        return self.stage0.pooled(
            f, q, words, self.pool0, 8, 0.65
        )

    def _middle_input_from_pool(self, pooled):
        z = self.pool_pca0.transform(pooled)
        z = z.reshape(len(z), self.pooled0, self.pooled0, -1)
        return _windows(z, 3)

    def _middle_input(self, images):
        return self._middle_input_from_pool(self._pool_zero(images))

    def _middle(self, images):
        z = self.pca1.transform(self._middle_input(images))
        return z.reshape(len(images), -1, z.shape[-1])

    def _pool_one(self, images):
        z = self._middle(images)
        f, q, words = self.stage1.statistics(z)
        return self.stage1.pooled(
            f, q, words, self.pool1, 6, 0.52
        )

    def _upper_input_from_pool(self, pooled):
        z = self.pool_pca1.transform(pooled)
        z = z.reshape(len(z), self.pooled1, self.pooled1, -1)
        return _windows(z, 3)

    def _upper_input(self, images):
        return self._upper_input_from_pool(self._pool_one(images))

    def fit(self, images):
        raw = self._sample(images, self.descriptor.raw, 180000, 24)
        self.pca0.fit(raw)
        sample = self.pca0.transform(raw)
        del raw
        self.stage0.fit(sample, self.generator)
        del sample

        pooled = self._sample(images, self._pool_zero, 108000, 18)
        self.pool_pca0.fit(pooled)
        del pooled

        middle = self._sample(images, self._middle_input, 150000, 20)
        self.pca1.fit(middle)
        sample = self.pca1.transform(middle)
        del middle
        self.stage1.fit(sample, self.generator)
        del sample

        pooled = self._sample(images, self._pool_one, 90000, 12)
        self.pool_pca1.fit(pooled)
        del pooled

        upper = self._sample(images, self._upper_input, 144000, 12)
        self.pca2.fit(upper)
        sample = self.pca2.transform(upper)
        del upper
        self.stage2.fit(sample, self.generator)
        del sample
        return self

    def _encode_views(self, images, need_kernel):
        z = self._base(images)
        f, q, words = self.stage0.statistics(z)
        fv0 = self.stage0.fisher.encode(
            f, self.stage0.fisher_spatial, q
        )
        hist0 = self.stage0.histogram(words)
        pooled = self.stage0.pooled(
            f, q, words, self.pool0, 8, 0.65
        )
        del z, f, q, words

        middle = self._middle_input_from_pool(pooled)
        del pooled
        z = self.pca1.transform(middle)
        z = z.reshape(len(images), -1, z.shape[-1])
        del middle
        f, q, words = self.stage1.statistics(z)
        fv1 = self.stage1.fisher.encode(
            f, self.stage1.fisher_spatial, q
        )
        hist1 = self.stage1.histogram(words) if need_kernel else None
        pooled = self.stage1.pooled(
            f, q, words, self.pool1, 6, 0.52
        )
        del z, f, q, words

        upper = self._upper_input_from_pool(pooled)
        del pooled
        z = self.pca2.transform(upper)
        z = z.reshape(len(images), -1, z.shape[-1])
        del upper
        f = self.stage2.fisher.project(z)
        q = self.stage2.fisher.posterior(f)
        fv2 = self.stage2.fisher.encode(
            f, self.stage2.fisher_spatial, q
        )
        if need_kernel:
            words = self.stage2.vocabulary.encode(z)
            hist2 = self.stage2.histogram(words)
            return fv0, hist0, fv1, fv2, hist1, hist2
        return fv0, hist0, fv1, fv2

    def encode(self, images, need_kernel=True):
        n = len(images)
        shifted = images.reshape(n, 1024, 3)[:, self.view_indices]
        shifted = shifted.reshape(n, 5, 32, 32, 3)
        views = torch.cat((shifted, shifted.flip(3)), 1)
        views = views.reshape(n * 10, 32, 32, 3)
        features = self._encode_views(views, need_kernel)
        output = []
        for z in features:
            z = z.reshape(n, 10, -1)
            z = z[:, :5] + z[:, 5:]
            z = (z * self.view_weights[None, :, None]).sum(1)
            output.append(_unit(z))
        return tuple(output)


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.kernel_banks = []
        self.kernel_means = []
        self.linear_means = []
        self.linear_weights = []

    def _center_linear(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        for start in range(0, n, 512):
            mean.add_(bank[start:start + 512].float().sum(0))
        mean.div_(n)
        for start in range(0, n, 512):
            part = bank[start:start + 512]
            part.copy_(_unit(part.float() - mean))
        return mean

    def _center_kernel(self, bank, regions):
        n, d = bank.shape
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        for start in range(0, n, 512):
            mean.add_(bank[start:start + 512].float().sum(0))
        mean.div_(n)
        mean = mean.reshape(regions, -1)
        for start in range(0, n, 512):
            part = bank[start:start + 512]
            z = part.float().reshape(len(part), regions, -1)
            part.copy_(_unit(z - mean).flatten(1))
        return mean

    def _linear_gram(self, gram, bank, weight):
        n = len(bank)
        block = 1024 if self.cuda else 256
        for start in range(0, n, block):
            end = min(n, start + block)
            values = _mm_float(bank[start:end], bank.T)
            gram[start:end].add_(values, alpha=weight)
            del values

    def _kernel_function(self, similarities):
        return similarities * (
            0.53 + similarities * (0.35 + 0.12 * similarities)
        )

    def _region_weights(self, regions):
        if regions == 5:
            return (0.30, 0.175, 0.175, 0.175, 0.175)
        return (
            0.095, 0.115, 0.095,
            0.115, 0.160, 0.115,
            0.095, 0.115, 0.095,
        )

    def _kernel_gram(self, gram, bank, regions, weight):
        n = len(bank)
        bank = bank.reshape(n, regions, -1)
        block = 1024 if self.cuda else 256
        region_weights = self._region_weights(regions)
        for region, region_weight in enumerate(region_weights):
            z = bank[:, region].contiguous()
            for start in range(0, n, block):
                end = min(n, start + block)
                similarities = _mm_float(z[start:end], z.T)
                values = self._kernel_function(similarities)
                gram[start:end].add_(
                    values, alpha=weight * region_weight
                )
                del similarities, values
            del z

    def _solve(self, gram, targets):
        gram.diagonal().add_(0.085)
        if self.cuda:
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(
            gram, check_errors=False
        )
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.24)
            if self.cuda:
                torch.cuda.empty_cache()
            factor = torch.linalg.cholesky(gram)
        intermediate = torch.linalg.solve_triangular(
            factor, targets, upper=False
        )
        alpha = torch.linalg.solve_triangular(
            factor.T, intermediate, upper=True
        )
        return alpha.contiguous()

    def _primal_from_host(self, banks, weights):
        result = []
        for bank, weight in zip(banks, weights):
            coefficient = torch.zeros(
                bank.shape[1], self.alpha.shape[1],
                device=self.device, dtype=torch.float32
            )
            for start in range(0, self.n, 1024):
                end = min(self.n, start + 1024)
                z = bank[start:end].to(self.device).float()
                coefficient.addmm_(
                    z.T, self.alpha[start:end], alpha=weight
                )
            result.append(coefficient.contiguous())
        return result

    def _primal_recompute(self, pipeline, images, means, weights):
        result = [
            torch.zeros(
                d, self.alpha.shape[1],
                device=self.device, dtype=torch.float32
            )
            for d in pipeline.linear_dims
        ]
        for start in range(0, self.n, pipeline.batch):
            end = min(self.n, start + pipeline.batch)
            blocks = pipeline.encode(
                images[start:end], need_kernel=False
            )
            for coefficient, z, mean, weight in zip(
                result, blocks, means, weights
            ):
                z = z.to(self.storage_dtype).float()
                z = _unit(z - mean).to(self.storage_dtype).float()
                coefficient.addmm_(
                    z.T, self.alpha[start:end], alpha=weight
                )
            del blocks
        return result

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.storage_dtype = torch.float16 if self.cuda else torch.float32
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))

        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.n = len(labels)
        n = self.n
        self.constant = len(self.classes) == 1
        self.pipelines = []
        self.kernel_banks = []
        self.kernel_means = []
        self.linear_means = []
        self.linear_weights = []
        if self.constant:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            device=self.device, dtype=torch.uint8
        )
        indices = torch.as_tensor(
            encoded, device=self.device, dtype=torch.long
        )
        targets = torch.zeros(
            n, len(self.classes), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, indices[:, None], 1.0)
        self.class_mean = targets.mean(0)
        targets.sub_(self.class_mean)

        self.branch_weights = (0.365, 0.345, 0.290)
        self.feature_weights = (
            (0.115, 0.085, 0.145, 0.105, 0.265, 0.285),
            (0.125, 0.080, 0.145, 0.105, 0.260, 0.285),
            (0.105, 0.080, 0.145, 0.105, 0.275, 0.290),
        )
        gram = torch.zeros(
            n, n, device=self.device, dtype=torch.float32
        )
        host_cache = []
        for mode in range(3):
            pipeline = _Pipeline(mode, self.device, self.generator)
            pipeline.fit(images)
            self.pipelines.append(pipeline)
            if self.cuda:
                torch.cuda.empty_cache()

            linear_banks = [
                torch.empty(
                    n, d, device=self.device, dtype=self.storage_dtype
                )
                for d in pipeline.linear_dims
            ]
            kernel_banks = [
                torch.empty(
                    n, d, device=self.device, dtype=self.storage_dtype
                )
                for d in pipeline.kernel_dims
            ]
            all_banks = linear_banks + kernel_banks
            for start in range(0, n, pipeline.batch):
                end = min(n, start + pipeline.batch)
                features = pipeline.encode(images[start:end])
                for bank, feature in zip(all_banks, features):
                    bank[start:end].copy_(feature)
                del features, feature, bank
            del all_banks

            weights = tuple(
                self.branch_weights[mode] * w
                for w in self.feature_weights[mode]
            )
            linear_means = []
            cached = []
            for j in range(len(linear_banks)):
                bank = linear_banks[j]
                linear_means.append(self._center_linear(bank))
                self._linear_gram(gram, bank, weights[j])
                if mode < 2:
                    cached.append(bank.cpu())
                linear_banks[j] = None
                del bank
            del linear_banks
            self.linear_means.append(linear_means)
            host_cache.append(cached)

            kernel_means = []
            for j, regions in enumerate((9, 5)):
                bank = kernel_banks[j]
                kernel_means.append(self._center_kernel(bank, regions))
                self._kernel_gram(gram, bank, regions, weights[4 + j])
                del bank
            self.kernel_banks.append(kernel_banks)
            self.kernel_means.append(kernel_means)
            del kernel_banks, cached
            if self.cuda:
                torch.cuda.empty_cache()

        self.alpha = self._solve(gram, targets)
        del gram, targets, indices
        if self.cuda:
            torch.cuda.empty_cache()

        for mode, pipeline in enumerate(self.pipelines):
            weights = tuple(
                self.branch_weights[mode] * w
                for w in self.feature_weights[mode][:4]
            )
            if host_cache[mode]:
                coefficients = self._primal_from_host(
                    host_cache[mode], weights
                )
                host_cache[mode] = None
            else:
                coefficients = self._primal_recompute(
                    pipeline, images, self.linear_means[mode], weights
                )
            self.linear_weights.append(coefficients)
        del images, host_cache

        self._region_weight_tensors = {
            regions: torch.tensor(
                self._region_weights(regions),
                device=self.device, dtype=torch.float32
            )
            for regions in (9, 5)
        }
        if self.cuda:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        return self

    def _kernel_query(self, z, bank, mean, regions):
        b = len(z)
        z = z.to(self.storage_dtype).float().reshape(b, regions, -1)
        z = _unit(z - mean).to(self.storage_dtype)
        bank = bank.reshape(self.n, regions, -1)
        query = z.permute(1, 0, 2)
        database = bank.permute(1, 2, 0)
        if self.cuda:
            similarities = torch.bmm(
                query, database, out_dtype=torch.float32
            )
        else:
            similarities = torch.bmm(query, database)
        similarities = self._kernel_function(similarities)
        weights = self._region_weight_tensors[regions]
        return (similarities * weights[:, None, None]).sum(0)

    def _scores(self, images):
        b = len(images)
        scores = torch.zeros(
            b, len(self.classes), device=self.device, dtype=torch.float32
        )
        kernel = torch.zeros(
            b, self.n, device=self.device, dtype=torch.float32
        )
        for mode, pipeline in enumerate(self.pipelines):
            features = pipeline.encode(images)
            for j in range(4):
                z = features[j].to(self.storage_dtype).float()
                z = _unit(z - self.linear_means[mode][j])
                z = z.to(self.storage_dtype).float()
                scores.addmm_(z, self.linear_weights[mode][j])
            for j, regions in enumerate((9, 5)):
                values = self._kernel_query(
                    features[4 + j],
                    self.kernel_banks[mode][j],
                    self.kernel_means[mode][j],
                    regions,
                )
                kernel.add_(
                    values,
                    alpha=(
                        self.branch_weights[mode]
                        * self.feature_weights[mode][4 + j]
                    ),
                )
            del features
        scores.addmm_(kernel, self.alpha)
        return scores + self.class_mean

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(
                len(X), self.classes[0], dtype=self.classes.dtype
            )
        images = torch.as_tensor(
            np.ascontiguousarray(X), device=self.device, dtype=torch.uint8
        )
        if len(images) == 1:
            indices = self._scores(images).argmax(1).cpu().numpy()
        else:
            results = [
                self._scores(images[i:i + 1]).argmax(1)
                for i in range(len(images))
            ]
            indices = torch.cat(results).cpu().numpy()
        return self.classes[indices]
