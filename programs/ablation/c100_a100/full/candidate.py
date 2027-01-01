import math
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min(eps))


def _signed_root(x):
    return x.sign() * x.abs().sqrt()


def _windows(x, size, stride=1):
    b, h, w, c = x.shape
    z = x.unfold(1, size, stride).unfold(2, size, stride)
    return z.permute(0, 1, 2, 4, 5, 3).reshape(
        b, z.shape[1], z.shape[2], size * size * c
    )


def _pool_matrix(side, width, stride, device, sigma=0.39):
    axis = torch.arange(side, device=device, dtype=torch.float32)
    centers = torch.arange(
        0, side - width + 1, stride, device=device, dtype=torch.float32
    ) + (width - 1) * 0.5
    distance = axis[None, :] - centers[:, None]
    weights = torch.exp(-0.5 * (distance / (width * sigma)).square())
    weights.mul_(distance.abs() <= (width - 1) * 0.5)
    weights.div_(weights.sum(1, keepdim=True))
    return torch.einsum("ai,bj->abij", weights, weights).reshape(
        len(centers) ** 2, side ** 2
    ).contiguous()


def _spatial_matrix(side, grid, device, global_region=True, sigma=0.53):
    axis = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    distance = (axis[None, :] - centers[:, None]) * grid
    weights = torch.exp(-0.5 * (distance / sigma).square())
    weights.div_(weights.sum(0, keepdim=True))
    p = torch.einsum("ai,bj->abij", weights, weights).reshape(
        grid * grid, side * side
    )
    if global_region:
        p = torch.cat((torch.ones_like(p[:1]), p), dim=0)
    return (p / p.sum(1, keepdim=True)).contiguous()


def _resize_matrix(device, extent):
    source = torch.arange(32, device=device, dtype=torch.float32)
    position = (source - 15.5) * (extent / 32.0) + 15.5
    distance = (position[:, None] - source[None, :]).abs()
    a = -0.65
    near = ((a + 2.0) * distance - (a + 3.0)) * distance.square() + 1.0
    far = a * (((distance - 5.0) * distance + 8.0) * distance - 4.0)
    weights = torch.where(
        distance <= 1.0, near, torch.where(distance < 2.0, far, 0.0)
    )
    return (weights / weights.sum(1, keepdim=True)).contiguous()


def _resize(images, matrix):
    x = images.float().permute(0, 3, 1, 2)
    x = torch.matmul(matrix, x)
    x = torch.matmul(x, matrix.T)
    return x.permute(0, 2, 3, 1).contiguous().clamp_(0.0, 255.0)


class _PCA:
    def __init__(self, dims, whitening, floor):
        self.dims = dims
        self.whitening = whitening
        self.floor = floor

    def fit(self, x):
        x = x.reshape(-1, x.shape[-1])
        n, d = x.shape
        self.mean = x.mean(0)
        cov = torch.zeros((d, d), dtype=torch.float32, device=x.device)
        for start in range(0, n, 4096):
            z = x[start:start + 4096] - self.mean
            cov.addmm_(z.T, z)
        cov.div_(max(n - 1, 1))
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0)[:self.dims].clamp_min(1e-9)
        vectors = vectors.flip(1)[:, :self.dims]
        floor = values.mean() * self.floor
        scale = (values + floor).pow(-0.5 * self.whitening)
        self.matrix = (vectors * scale[None, :]).contiguous()
        self.bias = -(self.mean @ self.matrix)
        self.scale = math.sqrt(self.matrix.shape[1])
        return self

    def transform(self, x):
        shape = x.shape
        z = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        z = _unit(z) * self.scale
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
    batch_size = 8192 if k <= 1024 else 4096
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device)
        matrix = centers.T.contiguous()
        for start in range(0, n, batch_size):
            z = x[start:start + batch_size]
            similarity = z @ matrix
            labels = similarity.argmax(1)
            sums.index_add_(0, labels, z)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=x.dtype))
        replacements = x[torch.randint(
            n, (k,), generator=generator, device=device
        )]
        centers = torch.where(
            (counts > 1)[:, None], _unit(sums), replacements
        )
    return centers.contiguous()


class _Vocabulary:
    def __init__(self, size, sharpness=3.35):
        self.size = size
        self.sharpness = sharpness

    def fit(self, x, generator):
        z = _unit(x.reshape(-1, x.shape[-1]))
        centers = _spherical_kmeans(
            z, self.size, generator, 23 if self.size <= 1024 else 21
        )
        sample = z[:min(len(z), 16384)]
        top = (sample @ centers.T).topk(min(12, self.size), dim=1).values
        gap = (top[:, 0] - top[:, min(7, self.size - 1)]).median()
        temperature = (gap / self.sharpness).clamp(0.010, 0.080)
        self.matrix = (centers.T / temperature).contiguous()
        return self

    def encode(self, x):
        shape = x.shape
        z = _unit(x.reshape(-1, shape[-1]))
        return (z @ self.matrix).softmax(-1).reshape(
            *shape[:-1], self.size
        )


class _Fisher:
    def __init__(self, components, second_dims, temperature=1.32):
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
        xx = torch.cat((z, z.square()), dim=1)
        logits = torch.addmm(self.logit_bias, xx, self.logit_matrix)
        return logits.softmax(-1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        n, self.d = x.shape
        self.second_dims = min(self.second_dims, self.d)
        centers = _spherical_kmeans(x, self.k, generator, 16)
        self.means = centers * (math.sqrt(self.d) * 0.68)
        global_var = x.var(0, unbiased=False).clamp_min(0.03)
        self.variance = global_var[None, :].expand(self.k, -1).clone() * 0.70
        self.prior = torch.full((self.k,), 1.0 / self.k, device=x.device)
        for iteration in range(20):
            self._prepare()
            counts = torch.zeros(self.k, device=x.device)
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
                variance, 0.09 * global_var[None, :] + 0.012
            )
            empty = counts < max(3.0, n / self.k * 0.006)
            replacements = x[torch.randint(
                n, (self.k,), generator=generator, device=x.device
            )]
            self.means = torch.where(empty[:, None], replacements * 0.75, means)
            self.variance = torch.where(
                empty[:, None], global_var[None, :] * 0.70, variance
            )
            self.prior = counts + 0.003 * n / self.k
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
            + mass * self.means[:, :sd].square()
        ) / self.variance[:, :sd] - mass
        zero = (mass - self.prior[None, None, :, None]) * 1.45
        fv = torch.cat((zero, first, second * 0.7071067811865476), dim=-1)
        fv.mul_(self.inv_prior[None, None, :, None])
        fv = _signed_root(fv)
        fv.mul_(torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.035))
        fv = _unit(fv.flatten(2))
        if regions == 5:
            fv[:, 0].mul_(1.30)
        return _unit(fv.flatten(1))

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
        first.mul_(self.inv_prior[None, None, :, None].sqrt())
        return _unit(_signed_root(first).flatten(2))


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
        self.directions = torch.stack((angles.cos(), angles.sin()), dim=0)
        angles = torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 4)
        self.signed_directions = torch.stack((angles.cos(), angles.sin()), dim=0)
        if mode == 0:
            self.side, self.pool_width, self.pool_stride = 27, 5, 2
        elif mode == 1:
            self.side, self.pool_width, self.pool_stride = 13, 3, 1
        elif mode == 2:
            self.side, self.pool_width, self.pool_stride = 12, 3, 1
        else:
            self.side, self.pool_width, self.pool_stride = 29, 5, 2

    def raw(self, images):
        x = images.float() * (1.0 / 255.0)
        opponent = x @ self.opponent
        if self.mode in (0, 3):
            size = 6 if self.mode == 0 else 4
            patches = _windows(opponent, size)
            patches = patches.reshape(
                len(x), self.side, self.side, size * size, 3
            )
            means = patches.mean(3, keepdim=True)
            residual = patches - means
            channel_var = residual.square().mean(3, keepdim=True)
            variance = channel_var.mean(4, keepdim=True)
            if self.mode == 0:
                residual = residual * torch.rsqrt(variance + 0.0014)
            else:
                residual = residual * torch.rsqrt(
                    0.55 * variance + 0.45 * channel_var + 0.00075
                )
            mean_color = means.squeeze(3)
            mean_color = torch.cat(
                (
                    (mean_color[..., :1] - 0.86) * 2.2,
                    mean_color[..., 1:] * 5.5,
                ),
                dim=-1,
            )
            if self.mode == 0:
                contrast = (variance.squeeze(3) + 0.0002).log() * 0.46
                return torch.cat(
                    (residual.flatten(3), mean_color * 2.0, contrast), dim=-1
                )
            contrast = (channel_var.squeeze(3) + 0.00015).log() * 0.32
            return torch.cat(
                (residual.flatten(3), mean_color * 1.15, contrast), dim=-1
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
        if self.mode == 2:
            variation = variation * 1.25
            brightness = brightness * 1.3
            chroma = chroma * 1.3
        return torch.cat(
            (hog, variation, brightness, chroma, contrast), dim=-1
        )


class _Pipeline:
    def __init__(self, mode, device, generator):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.descriptor = _Descriptor(mode, device)
        side = self.descriptor.side
        self.resize = _resize_matrix(device, 28.5)
        self.base_spatial = _spatial_matrix(side, 2, device)
        self.hist_spatial = _spatial_matrix(side, 3, device, False, 0.49)
        self.pooling = _pool_matrix(
            side, self.descriptor.pool_width, self.descriptor.pool_stride, device
        )
        self.pooled_side = math.isqrt(self.pooling.shape[0])
        self.upper_side = self.pooled_side - 2
        self.upper_spatial = _spatial_matrix(self.upper_side, 2, device)
        self.upper_hist_spatial = _spatial_matrix(
            self.upper_side, 3, device, False, 0.54
        )
        self.top_pooling = _pool_matrix(self.upper_side, 3, 1, device, 0.43)
        self.top_pooled_side = self.upper_side - 2
        self.top_side = self.top_pooled_side - 2
        self.top_spatial = _spatial_matrix(self.top_side, 2, device, True, 0.62)

        base_dims = 32 if mode == 3 else 40
        self.base_pca = _PCA(
            base_dims, (0.78, 0.60, 0.57, 0.86)[mode], 0.050
        )
        self.base_fisher = _Fisher(64, base_dims, 1.32)
        self.vocabulary = _Vocabulary(1024, 3.45)
        self.pool_pca = _PCA(112, 0.53, 0.045)
        self.upper_pca = _PCA(80, 0.63, 0.050)
        self.upper_fisher = _Fisher(96, 23, 1.38)
        self.upper_vocabulary = _Vocabulary(3072, 3.25)
        self.top_pool_pca = _PCA(112, 0.47, 0.060)
        self.top_pca = _PCA(64, 0.57, 0.060)
        self.top_fisher = _Fisher(96, 15, 1.40)
        self.sample_batch = 32 if mode in (0, 3) else 64
        self.batch = 24 if mode in (0, 3) else 44
        self.view_weight = (0.58, 0.63, 0.60, 0.50)[mode]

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
            zoom = torch.rand(
                len(batch), 1, 1, 1, generator=self.generator, device=self.device
            ) < 0.32
            batch = torch.where(zoom, _resize(batch, self.resize), batch.float())
            z = transform(batch)
            z = z.reshape(len(batch), -1, z.shape[-1])
            ids = torch.randint(
                z.shape[1], (len(batch), per_image),
                generator=self.generator, device=self.device
            )
            selected = z.gather(1, ids[..., None].expand(-1, -1, z.shape[-1]))
            samples.append(selected.flatten(0, 1).contiguous())
        return torch.cat(samples, dim=0)[:count]

    def _base(self, images):
        raw = self.descriptor.raw(images)
        z = self.base_pca.transform(raw)
        return z.reshape(len(images), -1, z.shape[-1])

    def _pooled_from_base(self, base, q, words):
        histogram = torch.matmul(self.pooling, words)
        histogram = _unit(histogram.clamp_min_(0).sqrt_())
        local = self.base_fisher.local_statistics(base, q, self.pooling, 8)
        return torch.cat((histogram, local * 0.79), dim=-1)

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

    def _top_pool_from_upper(self, upper, words):
        histogram = torch.matmul(self.top_pooling, words)
        histogram = _unit(histogram.clamp_min_(0).sqrt_())
        context = _unit(torch.matmul(self.top_pooling, upper))
        return torch.cat((histogram, context * 0.52), dim=-1)

    def _top_pool(self, images):
        upper = self._upper(images)
        words = self.upper_vocabulary.encode(upper)
        return self._top_pool_from_upper(upper, words)

    def _top_input_from_pool(self, pooled):
        z = self.top_pool_pca.transform(pooled)
        z = z.reshape(len(z), self.top_pooled_side, self.top_pooled_side, -1)
        return _windows(z, 3)

    def _top_input(self, images):
        return self._top_input_from_pool(self._top_pool(images))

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

        upper_input = self._sample(images, self._upper_input, 180000, 24)
        self.upper_pca.fit(upper_input)
        upper = self.upper_pca.transform(upper_input)
        del upper_input
        self.upper_fisher.fit(upper, self.generator)
        self.upper_vocabulary.fit(upper, self.generator)
        del upper

        top_pool = self._sample(images, self._top_pool, 88000, 16)
        self.top_pool_pca.fit(top_pool)
        del top_pool

        top_input = self._sample(images, self._top_input, 116000, 16)
        self.top_pca.fit(top_input)
        top = self.top_pca.transform(top_input)
        del top_input
        self.top_fisher.fit(top, self.generator)
        del top

        self.dims = (
            self.base_fisher.output_dims * 5,
            self.vocabulary.size * 9,
            self.upper_fisher.output_dims * 5,
            self.upper_vocabulary.size * 9,
            self.top_fisher.output_dims * 5,
        )
        return self

    def _histogram(self, spatial, words):
        hist = torch.matmul(spatial, words)
        hist = _unit(hist.clamp_min_(0).sqrt_())
        return _unit(hist.flatten(1))

    def _encode_views(self, images, linear_only=False):
        base = self._base(images)
        q = self.base_fisher.posterior(base)
        first = self.base_fisher.encode(base, self.base_spatial, q)
        words = self.vocabulary.encode(base)
        hist = None
        if not linear_only:
            hist = self._histogram(self.hist_spatial, words)
        pooled = self._pooled_from_base(base, q, words)
        del base, q, words
        upper_input = self._upper_input_from_pool(pooled)
        del pooled
        upper = self.upper_pca.transform(upper_input)
        del upper_input
        upper = upper.reshape(len(images), -1, upper.shape[-1])
        second = self.upper_fisher.encode(upper, self.upper_spatial)
        upper_words = self.upper_vocabulary.encode(upper)
        upper_hist = None
        if not linear_only:
            upper_hist = self._histogram(self.upper_hist_spatial, upper_words)
        top_pool = self._top_pool_from_upper(upper, upper_words)
        del upper, upper_words
        top_input = self._top_input_from_pool(top_pool)
        del top_pool
        top = self.top_pca.transform(top_input)
        del top_input
        top = top.reshape(len(images), -1, top.shape[-1])
        third = self.top_fisher.encode(top, self.top_spatial)
        if linear_only:
            return first, second, third
        return first, hist, second, upper_hist, third

    def encode(self, images, linear_only=False):
        n = len(images)
        original = images.float()
        zoom = _resize(original, self.resize)
        views = torch.cat(
            (original, original.flip(2), zoom, zoom.flip(2)), dim=0
        )
        blocks = self._encode_views(views, linear_only)
        output = []
        for x in blocks:
            native = _unit(x[:n] + x[n:2 * n])
            enlarged = _unit(x[2 * n:3 * n] + x[3 * n:])
            output.append(_unit(native + self.view_weight * enlarged))
        return tuple(output)


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.hist_banks = []
        self.means = []
        self.linear_models = []

    def _center_bank(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, dtype=torch.float32, device=self.device)
        for start in range(0, n, 512):
            mean.add_(bank[start:start + 512].float().sum(0))
        mean.div_(n)
        for start in range(0, n, 512):
            z = bank[start:start + 512].float()
            bank[start:start + 512].copy_(_unit(z - mean))
        return mean

    def _hist_kernel(self, x):
        return x * (0.50 + x * (0.35 + 0.15 * x))

    def _gram_add(self, gram, bank, weight, nonlinear):
        n = len(bank)
        block = 1536 if self.cuda else 256
        transposed = bank.T
        for start in range(0, n, block):
            end = min(n, start + block)
            if self.cuda:
                values = torch.mm(
                    bank[start:end], transposed, out_dtype=torch.float32
                )
            else:
                values = bank[start:end] @ transposed
            if nonlinear:
                values = self._hist_kernel(values)
            gram[start:end].add_(values, alpha=weight)
            del values

    def _solve(self, gram, targets):
        gram.diagonal().add_(0.16)
        if self.cuda:
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.35)
            factor = torch.linalg.cholesky(gram)
        intermediate = torch.linalg.solve_triangular(
            factor, targets, upper=False
        )
        result = torch.linalg.solve_triangular(
            factor.T, intermediate, upper=True
        )
        return result.contiguous()

    def _fit_pipeline(self, pipeline, images, gram, weights):
        pipeline.fit(images)
        if self.cuda:
            torch.cuda.empty_cache()
        banks = [
            torch.empty(
                (self.n, d), device=self.device, dtype=self.storage_dtype
            )
            for d in pipeline.dims
        ]
        for start in range(0, self.n, pipeline.batch):
            end = min(self.n, start + pipeline.batch)
            blocks = pipeline.encode(images[start:end])
            for bank, z in zip(banks, blocks):
                bank[start:end].copy_(z)
            del blocks, z
        means = []
        for index in (0, 2, 4, 1, 3):
            bank = banks[index]
            mean = self._center_bank(bank)
            means.append((index, mean))
            self._gram_add(
                gram, bank, weights[index], index in (1, 3)
            )
            if index in (0, 2, 4):
                banks[index] = None
            del bank
        self.means.append([m for _, m in sorted(means, key=lambda pair: pair[0])])
        self.hist_banks.append((banks[1], banks[3]))
        self.pipelines.append(pipeline)

    def _project_linear(self, pipeline, images, means, weights):
        indices = (0, 2, 4)
        models = [
            torch.zeros(
                (pipeline.dims[j], self.alpha.shape[1]),
                device=self.device, dtype=torch.float32
            )
            for j in indices
        ]
        chunk = pipeline.batch * 12
        buffers = [
            torch.empty(
                (min(chunk, self.n), pipeline.dims[j]),
                device=self.device, dtype=self.storage_dtype
            )
            for j in indices
        ]
        for start in range(0, self.n, chunk):
            end = min(self.n, start + chunk)
            for pos in range(start, end, pipeline.batch):
                stop = min(end, pos + pipeline.batch)
                blocks = pipeline.encode(images[pos:stop], linear_only=True)
                for j, z, buffer in zip(indices, blocks, buffers):
                    z = z.to(self.storage_dtype).float()
                    buffer[pos - start:stop - start].copy_(_unit(z - means[j]))
                del blocks, z
            coefficients = self.alpha[start:end]
            for j, model, buffer in zip(indices, models, buffers):
                features = buffer[:end - start].float()
                model.addmm_(features.T, coefficients, alpha=weights[j])
                del features
        return tuple(model.contiguous() for model in models)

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
        self.pipelines = []
        self.hist_banks = []
        self.means = []
        self.linear_models = []
        self._graph = None
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.n = len(labels)
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        ids = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.zeros(
            (self.n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, ids[:, None], 1.0)
        self.class_mean = targets.mean(0)
        targets.sub_(self.class_mean)
        gram = torch.zeros(
            (self.n, self.n), device=self.device, dtype=torch.float32
        )

        self.weights = (
            (0.055, 0.032, 0.087, 0.068, 0.048),
            (0.059, 0.034, 0.091, 0.071, 0.050),
            (0.046, 0.026, 0.074, 0.058, 0.041),
            (0.031, 0.019, 0.047, 0.037, 0.026),
        )
        for mode, weights in enumerate(self.weights):
            pipeline = _Pipeline(mode, self.device, self.generator)
            self._fit_pipeline(pipeline, images, gram, weights)
            if self.cuda:
                torch.cuda.empty_cache()

        self.alpha = self._solve(gram, targets)
        del gram, targets, ids
        if self.cuda:
            torch.cuda.empty_cache()

        for pipeline, means, weights in zip(
            self.pipelines, self.means, self.weights
        ):
            models = self._project_linear(pipeline, images, means, weights)
            self.linear_models.append(models)
            if self.cuda:
                torch.cuda.empty_cache()

        if self.cuda:
            self._prepare_graph(images[:1])
            torch.cuda.synchronize()
        return self

    def _scores(self, images):
        scores = self.class_mean.expand(len(images), -1).clone()
        similarities = torch.zeros(
            (len(images), self.n), device=self.device, dtype=torch.float32
        )
        for pipeline, banks, means, weights, models in zip(
            self.pipelines, self.hist_banks, self.means,
            self.weights, self.linear_models
        ):
            blocks = pipeline.encode(images)
            for j, model in zip((0, 2, 4), models):
                z = blocks[j].to(self.storage_dtype).float()
                z = _unit(z - means[j]).to(self.storage_dtype).float()
                scores.addmm_(z, model)
            for j, bank in zip((1, 3), banks):
                z = blocks[j].to(self.storage_dtype).float()
                z = _unit(z - means[j]).to(self.storage_dtype)
                if self.cuda:
                    values = torch.mm(z, bank.T, out_dtype=torch.float32)
                else:
                    values = z @ bank.T
                similarities.add_(self._hist_kernel(values), alpha=weights[j])
            del blocks
        scores.addmm_(similarities, self.alpha)
        return scores

    def _prepare_graph(self, example):
        self._graph_input = example.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                result = self._scores(self._graph_input).argmax(1)
            del result
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._graph_output = self._scores(self._graph_input).argmax(1)
        self._graph = graph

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
        if self._graph is not None:
            if len(images) == 1:
                self._graph_input.copy_(images)
                self._graph.replay()
                return self.classes[self._graph_output.cpu().numpy()]
            indices = torch.empty(len(images), device=self.device, dtype=torch.long)
            for i in range(len(images)):
                self._graph_input.copy_(images[i:i + 1])
                self._graph.replay()
                indices[i:i + 1].copy_(self._graph_output)
            return self.classes[indices.cpu().numpy()]
        results = [
            self._scores(images[i:i + 1]).argmax(1)
            for i in range(len(images))
        ]
        return self.classes[torch.cat(results).cpu().numpy()]
