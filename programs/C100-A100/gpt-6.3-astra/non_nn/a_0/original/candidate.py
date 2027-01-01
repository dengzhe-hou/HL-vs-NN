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
    weights = torch.exp(-0.5 * (distance / sigma).square())
    weights.div_(weights.sum(0, keepdim=True))
    p = torch.einsum("ai,bj->abij", weights, weights).reshape(
        grid * grid, side * side
    )
    if include_global:
        p = torch.cat((torch.ones_like(p[:1]), p), dim=0)
    return (p / p.sum(1, keepdim=True)).contiguous()


def _histogram(words, spatial, global_weight=1.0):
    hist = torch.matmul(spatial, words).clamp_min_(0).sqrt_()
    hist = _normalize(hist)
    if global_weight != 1.0:
        hist[:, 0].mul_(global_weight)
    return _normalize(hist.flatten(1))


def _resize_matrix(size, crop, device):
    t = torch.arange(size, dtype=torch.float32, device=device)
    source = (t + 0.5) * (crop / size) - 0.5 + (size - crop) * 0.5
    distance = (source[:, None] - t[None, :]).abs()
    a = -0.65
    near = ((a + 2.0) * distance - (a + 3.0)) * distance.square() + 1.0
    far = (
        ((a * distance - 5.0 * a) * distance + 8.0 * a) * distance
        - 4.0 * a
    )
    weights = torch.where(
        distance <= 1.0, near, torch.where(distance < 2.0, far, 0.0)
    )
    return (weights / weights.sum(1, keepdim=True)).contiguous()


class _Views:
    def __init__(self, device):
        self.device = device
        self.zoom = _resize_matrix(32, 28, device)
        self.small_zoom = _resize_matrix(32, 30, device)
        axis = torch.arange(32, device=device)
        self.indices = {}
        for delta in (-2, -1, 0, 1, 2):
            values = axis + delta
            values = torch.where(values < 0, -values, values)
            values = torch.where(values > 31, 62 - values, values)
            self.indices[delta] = values.long()
        self.weights = torch.tensor(
            [3.2, 1.0, 1.0, 1.0, 1.0, 1.7],
            device=device,
            dtype=torch.float32,
        )
        self.weights.div_(self.weights.sum())

    def _scale(self, x, matrix):
        b = len(x)
        y = torch.matmul(matrix, x.reshape(b, 32, 96))
        y = y.reshape(b, 32, 32, 3).transpose(1, 2)
        y = torch.matmul(matrix, y.reshape(b, 32, 96))
        return y.reshape(b, 32, 32, 3).transpose(1, 2).clamp_(0, 255)

    def _shift(self, x, dy, dx):
        if dy:
            x = x.index_select(1, self.indices[dy])
        if dx:
            x = x.index_select(2, self.indices[dx])
        return x

    def make(self, images, mode):
        x = images.float()
        if mode == 0:
            shifts = ((-2, 0), (2, 0), (0, -2), (0, 2))
        elif mode == 1:
            shifts = ((-1, -1), (-1, 1), (1, -1), (1, 1))
        else:
            shifts = ((-1, 0), (1, 0), (0, -1), (0, 1))
        views = [x]
        for dy, dx in shifts:
            views.append(self._shift(x, dy, dx))
        views.append(self._scale(x, self.zoom))
        stacked = torch.cat(views, dim=0)
        return torch.cat((stacked, stacked.flip(2)), dim=0)

    def aggregate(self, x, n):
        x = x.reshape(2, 6, n, -1)
        x = x[0] + x[1]
        x = _normalize(x)
        return _normalize((x * self.weights[:, None, None]).sum(0))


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
        keep = min(self.dims, d)
        values = values[-keep:].flip(0).clamp_min(1e-10)
        vectors = vectors[:, -keep:].flip(1)
        regularizer = values.mean() * self.floor
        scale = (values + regularizer).pow(-0.5 * self.whitening)
        self.matrix = (vectors * scale[None, :]).contiguous()
        self.bias = -(self.mean @ self.matrix)
        self.multiplier = math.sqrt(keep)
        return self

    def transform(self, x):
        shape = x.shape
        z = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        z = _normalize(z) * self.multiplier
        return z.reshape(*shape[:-1], -1)


def _spherical_kmeans(x, k, generator, iterations=24):
    x = _normalize(x)
    n, d = x.shape
    device = x.device
    if n >= k:
        ids = torch.randperm(n, generator=generator, device=device)[:k]
    else:
        ids = torch.randint(n, (k,), generator=generator, device=device)
    centers = x[ids].clone()
    batch_size = 8192 if k <= 1536 else 4096
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device)
        transposed = centers.T.contiguous()
        for start in range(0, n, batch_size):
            batch = x[start:start + batch_size]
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
    def __init__(self, components, second_dims, temperature=1.30):
        self.k = components
        self.second_dims = second_dims
        self.temperature = temperature

    def _prepare(self, temperature=None):
        if temperature is None:
            temperature = self.temperature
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
        centers = _spherical_kmeans(x, self.k, generator, iterations=19)
        self.means = centers * (math.sqrt(self.d) * 0.68)
        global_var = x.var(0, unbiased=False).clamp_min(0.03)
        self.variance = global_var[None, :].expand(self.k, -1).clone() * 0.70
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)
        for iteration in range(24):
            temperature = 1.10 + 0.16 * max(0.0, 1.0 - iteration / 12.0)
            self._prepare(temperature)
            counts = torch.zeros(self.k, device=device)
            sums = torch.zeros_like(self.means)
            squares = torch.zeros_like(self.means)
            for start in range(0, n, 16384):
                batch = x[start:start + 16384]
                q = self.posterior(batch)
                counts.add_(q.sum(0))
                sums.addmm_(q.T, batch)
                squares.addmm_(q.T, batch.square())
            denom = counts[:, None].clamp_min(1e-5)
            means = sums / denom
            variance = squares / denom - means.square()
            variance = 0.88 * variance + 0.12 * global_var[None, :]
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
        fv.mul_(self.inv_prior[None, None, :, None])
        fv = _power(fv)
        fv.mul_(torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.025))
        fv = _normalize(fv.flatten(2))
        if regions == 5:
            fv[:, 0].mul_(1.30)
        return _normalize(fv.flatten(1))

    def local_statistics(self, x, q, pooling, dims=12):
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
        first.mul_(self.inv_prior[None, None, :, None].sqrt())
        return _normalize(_power(first).flatten(2))


class _VisualVocabulary:
    def __init__(self, size, sharpness=3.25, iterations=26):
        self.size = size
        self.sharpness = sharpness
        self.iterations = iterations

    def fit(self, x, generator):
        z = _normalize(x.reshape(-1, x.shape[-1]))
        centers = _spherical_kmeans(
            z, self.size, generator, iterations=self.iterations
        )
        gaps = []
        for start in range(0, min(len(z), 24576), 4096):
            sample = z[start:min(start + 4096, 24576)]
            top = (sample @ centers.T).topk(12, dim=1).values
            gaps.append(top[:, 0] - top[:, 7])
        gap = torch.cat(gaps).median()
        self.temperature = (gap / self.sharpness).clamp(0.010, 0.085)
        self.matrix = (centers.T / self.temperature).contiguous()
        return self

    def encode(self, x):
        return (_normalize(x) @ self.matrix).softmax(-1)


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
        unsigned.div_(unsigned.sum(-1, keepdim=True).clamp_min(1e-8))
        signed = (direction @ self.signed_directions).clamp_min_(0)
        signed = signed.square().square()
        signed.div_(signed.sum(-1, keepdim=True).clamp_min(1e-8))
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
        hog = hog.clamp_min_(0).sqrt_()
        hog = _normalize(hog.flatten(3))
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
            side, 3, device, include_global=False, sigma=0.49
        )
        self.pooling = _pool_matrix(
            side, self.descriptor.pool_width, self.descriptor.pool_stride, device
        )
        self.pooled_side = math.isqrt(self.pooling.shape[0])
        self.upper_side = self.pooled_side - 2
        self.upper_spatial = _spatial_matrix(self.upper_side, 2, device)
        self.upper_hist_spatial = _spatial_matrix(
            self.upper_side, 3, device, include_global=False, sigma=0.52
        )
        self.upper_pooling = _pool_matrix(self.upper_side, 3, 1, device)
        self.context_side = self.upper_side - 2
        self.context_spatial = _spatial_matrix(
            self.context_side - 2, 2, device, sigma=0.58
        )
        self.base_pca = _PCA(40, 0.78 if mode == 0 else 0.60, 0.055)
        self.base_fisher = _Fisher(48, 40, 1.29)
        self.vocabulary = _VisualVocabulary(1280, 3.25, 28)
        self.pool_pca = _PCA(96, 0.56, 0.045)
        self.upper_pca = _PCA(112, 0.60, 0.055)
        self.upper_fisher = _Fisher(80, 16, 1.34)
        self.upper_vocabulary = _VisualVocabulary(2304, 3.05, 27)
        self.context_pool_pca = _PCA(80, 0.48, 0.06)
        self.context_pca = _PCA(112, 0.56, 0.065)
        self.context_vocabulary = _VisualVocabulary(3072, 2.90, 25)
        self.sample_batch = 40 if mode == 0 else 64
        self.batch = 6 if mode == 0 else 10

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
            if (start // self.sample_batch) % 5 == 4:
                batch = self.views._scale(batch.float(), self.views.small_zoom)
            z = transform(batch)
            z = z.reshape(len(batch), -1, z.shape[-1])
            ids = torch.randint(
                z.shape[1],
                (len(batch), per_image),
                device=self.device,
                generator=self.generator,
            )
            selected = z.gather(1, ids[..., None].expand(-1, -1, z.shape[-1]))
            samples.append(selected.flatten(0, 1).contiguous())
            del z, selected
        return torch.cat(samples, dim=0)[:count]

    def _base(self, images):
        raw = self.descriptor.raw(images)
        z = self.base_pca.transform(raw)
        return z.reshape(len(images), -1, z.shape[-1])

    def _pooled_from_base(self, base, q, words):
        histogram = torch.matmul(self.pooling, words)
        histogram = _normalize(histogram.clamp_min_(0).sqrt_())
        local = self.base_fisher.local_statistics(base, q, self.pooling, 12)
        return torch.cat((histogram, local * 0.82), dim=-1)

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

    def _context_pool_from_words(self, words):
        z = torch.matmul(self.upper_pooling, words)
        return _normalize(z.clamp_min_(0).sqrt_())

    def _context_pool(self, images):
        upper = self._upper(images)
        words = self.upper_vocabulary.encode(upper)
        return self._context_pool_from_words(words)

    def _context_input_from_pool(self, pooled):
        z = self.context_pool_pca.transform(pooled)
        z = z.reshape(len(z), self.context_side, self.context_side, -1)
        return _windows(z, 3)

    def _context_input(self, images):
        return self._context_input_from_pool(self._context_pool(images))

    def fit(self, images):
        raw = self._sample(images, self.descriptor.raw, 192000, 24)
        self.base_pca.fit(raw)
        base_sample = self.base_pca.transform(raw)
        del raw
        self.base_fisher.fit(base_sample, self.generator)
        self.vocabulary.fit(base_sample, self.generator)
        del base_sample

        pooled = self._sample(images, self._pooled, 128000, 20)
        self.pool_pca.fit(pooled)
        del pooled

        upper = self._sample(images, self._upper_input, 176000, 22)
        self.upper_pca.fit(upper)
        upper_sample = self.upper_pca.transform(upper)
        del upper
        fisher_sample = _normalize(upper_sample[:, :64]) * 8.0
        self.upper_fisher.fit(fisher_sample, self.generator)
        del fisher_sample
        self.upper_vocabulary.fit(upper_sample, self.generator)
        del upper_sample

        context_pool = self._sample(images, self._context_pool, 88000, 16)
        self.context_pool_pca.fit(context_pool)
        del context_pool

        context = self._sample(images, self._context_input, 144000, 16)
        self.context_pca.fit(context)
        context_sample = self.context_pca.transform(context)
        del context
        self.context_vocabulary.fit(context_sample, self.generator)
        del context_sample

        self.dims = (
            self.base_fisher.output_dims * 5,
            self.vocabulary.size * 9,
            self.upper_fisher.output_dims * 5,
            self.upper_vocabulary.size * 9,
            self.context_vocabulary.size * 5,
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
        fisher_upper = _normalize(upper[..., :64]) * 8.0
        second = self.upper_fisher.encode(fisher_upper, self.upper_spatial)
        del fisher_upper
        upper_words = self.upper_vocabulary.encode(upper)
        del upper
        upper_hist = _histogram(upper_words, self.upper_hist_spatial)
        context_pool = self._context_pool_from_words(upper_words)
        del upper_words

        context_input = self._context_input_from_pool(context_pool)
        del context_pool
        context = self.context_pca.transform(context_input)
        del context_input
        context = context.reshape(len(images), -1, context.shape[-1])
        context_words = self.context_vocabulary.encode(context)
        context_hist = _histogram(context_words, self.context_spatial, 1.40)
        return first, hist, second, upper_hist, context_hist

    def encode(self, images):
        n = len(images)
        views = self.views.make(images, self.mode)
        blocks = self._encode_views(views)
        return tuple(self.views.aggregate(x, n) for x in blocks)


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.banks = []
        self.means = []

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
        block = 1024 if self.device.type == "cuda" else 256
        transposed = bank.T
        for start in range(0, n, block):
            end = min(n, start + block)
            if self.device.type == "cuda":
                values = torch.mm(
                    bank[start:end], transposed, out_dtype=torch.float32
                )
                gram[start:end].add_(values, alpha=weight)
                del values
            else:
                gram[start:end].addmm_(bank[start:end], transposed, alpha=weight)

    def _kernel(self, x):
        return x * (0.59 + x * (0.30 + x * (0.085 + 0.025 * x)))

    def _blocked_solve(self, gram, targets):
        n = len(gram)
        block = 3072
        rhs = targets.clone()
        boundaries = list(range(0, n, block))
        for start in boundaries:
            end = min(start + block, n)
            diagonal = gram[start:end, start:end].contiguous()
            diagonal = (diagonal + diagonal.T) * 0.5
            factor = torch.linalg.cholesky(diagonal)
            gram[start:end, start:end].copy_(factor)
            solved = torch.linalg.solve_triangular(
                factor, rhs[start:end], upper=False
            )
            rhs[start:end].copy_(solved)
            if end < n:
                panel = torch.linalg.solve_triangular(
                    factor,
                    gram[end:, start:end].T.contiguous(),
                    upper=False,
                ).T.contiguous()
                gram[end:, start:end].copy_(panel)
                rhs[end:].addmm_(panel, solved, alpha=-1.0)
                for row in range(end, n, block):
                    row_end = min(row + block, n)
                    left = panel[row - end:row_end - end]
                    right = panel[:row_end - end]
                    gram[row:row_end, end:row_end].addmm_(
                        left, right.T, alpha=-1.0
                    )
                del panel
            del diagonal, factor, solved

        for start in reversed(boundaries):
            end = min(start + block, n)
            diagonal = gram[start:end, start:end].contiguous()
            solved = torch.linalg.solve_triangular(
                diagonal.T, rhs[start:end], upper=True
            )
            rhs[start:end].copy_(solved)
            if start:
                rhs[:start].addmm_(
                    gram[start:end, :start].T, solved, alpha=-1.0
                )
            del diagonal, solved
        return rhs.contiguous()

    def _solve(self, gram, targets):
        n = len(gram)
        for start in range(0, n, 768):
            part = gram[start:start + 768]
            part.copy_(self._kernel(part))
        gram.diagonal().add_(0.105)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            previous_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                result = self._blocked_solve(gram, targets)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            return result
        factor = torch.linalg.cholesky(gram)
        return torch.cholesky_solve(targets, factor).contiguous()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(1)
        self.pipelines = []
        self.banks = []
        self.means = []
        self.alpha = None
        if self.device.type == "cuda":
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
        self.storage_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self.views = _Views(self.device)

        self.weights = (
            (0.080, 0.042, 0.112, 0.070, 0.036),
            (0.078, 0.043, 0.119, 0.080, 0.040),
            (0.065, 0.036, 0.099, 0.066, 0.034),
        )

        for mode in range(3):
            pipeline = _Pipeline(mode, self.device, self.generator, self.views)
            pipeline.fit(images)
            self.pipelines.append(pipeline)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        for pipeline in self.pipelines:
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
            means = [self._center_bank(bank) for bank in banks]
            self.banks.append(banks)
            self.means.append(means)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        del images, indices
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        for banks, weights in zip(self.banks, self.weights):
            for bank, weight in zip(banks, weights):
                self._gram_add(gram, bank, weight)
        self.alpha = self._solve(gram, targets)
        del gram, targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        return self

    def _scores(self, images):
        similarities = torch.zeros(
            (len(images), self.n), device=self.device, dtype=torch.float32
        )
        for pipeline, banks, means, weights in zip(
            self.pipelines, self.banks, self.means, self.weights
        ):
            blocks = pipeline.encode(images)
            for z, bank, mean, weight in zip(blocks, banks, means, weights):
                z = _normalize(z - mean).to(self.storage_dtype)
                if self.device.type == "cuda":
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
        results = []
        for i in range(len(images)):
            results.append(self._scores(images[i:i + 1]).argmax(1))
        indices = torch.cat(results).cpu().numpy()
        return self.classes[indices]
