import math
import numpy as np
import torch


def _norm(x, dim=-1, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min_(eps))


def _power(x, exponent=0.5):
    if exponent == 0.5:
        return x.sign() * x.abs().sqrt()
    return x.sign() * x.abs().pow(exponent)


def _windows(x, size, stride=1):
    z = x.unfold(1, size, stride).unfold(2, size, stride)
    return z.permute(0, 1, 2, 4, 5, 3).reshape(
        x.shape[0], z.shape[1], z.shape[2], size * size * x.shape[-1]
    )


def _pool_matrix(side, width, stride, device, sigma=0.38):
    coords = torch.arange(side, dtype=torch.float32, device=device)
    centers = torch.arange(
        0, side - width + 1, stride, dtype=torch.float32, device=device
    ) + (width - 1) * 0.5
    delta = coords[None, :] - centers[:, None]
    w = torch.exp(-0.5 * (delta / (width * sigma)).square())
    w.mul_(delta.abs() <= (width - 1) * 0.5)
    w.div_(w.sum(1, keepdim=True))
    return torch.einsum("ai,bj->abij", w, w).reshape(
        centers.numel() ** 2, side * side
    ).contiguous()


def _spatial(side, grid, device, global_region=True, sigma=0.53):
    x = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    c = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    delta = (x[None, :] - c[:, None]) * grid
    w = torch.exp(-0.5 * (delta / sigma).square())
    w.div_(w.sum(0, keepdim=True))
    p = torch.einsum("ai,bj->abij", w, w).reshape(grid * grid, side * side)
    if global_region:
        p = torch.cat((torch.ones_like(p[:1]), p), 0)
    return (p / p.sum(1, keepdim=True)).contiguous()


def _histogram(words, spatial, global_weight=1.0, exponent=0.5):
    h = torch.matmul(spatial, words).clamp_min_(0)
    if exponent == 0.5:
        h.sqrt_()
    else:
        h.pow_(exponent)
    h = _norm(h)
    if global_weight != 1.0:
        h[:, 0].mul_(global_weight)
    return _norm(h.flatten(1))


class _Views:
    def __init__(self, device):
        self.device = device
        specifications = (
            (1.0, 0.0, 0.0, 0.32),
            (1.0, -1.0, 0.0, 0.095),
            (1.0, 1.0, 0.0, 0.095),
            (1.0, 0.0, -1.0, 0.095),
            (1.0, 0.0, 1.0, 0.095),
            (0.875, 0.0, 0.0, 0.18),
            (1.09375, 0.0, 0.0, 0.12),
        )
        self.count = len(specifications)
        self.weights = torch.tensor(
            [v[3] for v in specifications], device=device, dtype=torch.float32
        )
        self.weights.div_(self.weights.sum())
        self.weights = self.weights.reshape(1, self.count, 1)
        axis = torch.arange(32, device=device, dtype=torch.float32)
        matrices = []
        for scale, dy, dx, weight in specifications:
            pair = []
            for offset in (dy, dx):
                position = (axis - 15.5) * scale + 15.5 + offset
                position = 31.0 - (position.abs() - 31.0).abs()
                dist = (position[:, None] - axis[None, :]).abs()
                matrix = (1.0 - dist / max(1.0, scale)).clamp_min_(0)
                pair.append(matrix / matrix.sum(1, keepdim=True))
            matrices.append(pair)
        self.vertical = torch.stack([m[0] for m in matrices])
        self.horizontal = torch.stack([m[1].T for m in matrices])

    def make(self, images):
        x = images.float().mul_(1.0 / 255.0)
        b = len(x)
        x = x.permute(0, 3, 1, 2).unsqueeze(1)
        z = torch.matmul(self.vertical[None, :, None], x)
        z = torch.matmul(z, self.horizontal[None, :, None])
        z = z.permute(0, 1, 3, 4, 2).reshape(b * self.count, 32, 32, 3)
        return torch.cat((z, z.flip(2)), 0)

    def reduce(self, features, b):
        m = b * self.count
        z = features[:m] + features[m:]
        z = z.reshape(b, self.count, -1)
        return _norm((z * self.weights).sum(1))


class _PCA:
    def __init__(self, dims, whitening=0.65, floor=0.05):
        self.dims = dims
        self.whitening = whitening
        self.floor = floor

    def fit(self, x):
        x = x.reshape(-1, x.shape[-1])
        n, d = x.shape
        self.mean = x.mean(0)
        cov = torch.zeros((d, d), device=x.device, dtype=torch.float32)
        for start in range(0, n, 8192):
            z = x[start:start + 8192] - self.mean
            cov.addmm_(z.T, z)
        cov.div_(max(1, n - 1))
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        k = min(d, self.dims)
        values = values[-k:].flip(0).clamp_min_(1e-10)
        vectors = vectors[:, -k:].flip(1)
        scale = (values + self.floor * values.mean()).pow(-0.5 * self.whitening)
        self.matrix = (vectors * scale[None]).contiguous()
        self.bias = -(self.mean @ self.matrix)
        self.multiplier = math.sqrt(k)
        return self

    def transform(self, x, normalize=True):
        shape = x.shape
        z = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        if normalize:
            z = _norm(z) * self.multiplier
        return z.reshape(*shape[:-1], -1)


def _kmeans(x, k, generator, iterations=22):
    x = _norm(x.reshape(-1, x.shape[-1]))
    n, d = x.shape
    device = x.device
    if n >= k:
        ids = torch.randperm(n, generator=generator, device=device)[:k]
    else:
        ids = torch.randint(n, (k,), generator=generator, device=device)
    centers = x[ids].clone()
    step = min(16384, max(2048, 33554432 // k))
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device)
        ct = centers.T.contiguous()
        for start in range(0, n, step):
            batch = x[start:start + step]
            assignment = (batch @ ct).argmax(1)
            sums.index_add_(0, assignment, batch)
            counts.index_add_(
                0, assignment, torch.ones_like(assignment, dtype=x.dtype)
            )
        replacements = x[
            torch.randint(n, (k,), device=device, generator=generator)
        ]
        centers = torch.where((counts > 1)[:, None], _norm(sums), replacements)
    return centers.contiguous()


class _Fisher:
    def __init__(self, components, second_dims, temperature=1.27):
        self.k = components
        self.second_dims = second_dims
        self.temperature = temperature

    def _prepare(self):
        inv = self.variance.reciprocal()
        linear = (self.means * inv).T
        quadratic = -0.5 * inv.T
        offset = self.prior.log() - 0.5 * (
            self.means.square() * inv + self.variance.log()
        ).sum(1)
        self.inv_std = inv.sqrt()
        self.inv_prior = self.prior.rsqrt()
        self.logit_matrix = (
            torch.cat((linear, quadratic), 0) / self.temperature
        ).contiguous()
        self.logit_bias = offset / self.temperature

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        xx = torch.cat((z, z.square()), 1)
        return torch.addmm(
            self.logit_bias, xx, self.logit_matrix
        ).softmax(-1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        n, self.d = x.shape
        self.second_dims = min(self.second_dims, self.d)
        device = x.device
        centers = _kmeans(x, self.k, generator, 18)
        self.means = centers * (math.sqrt(self.d) * 0.68)
        global_var = x.var(0, unbiased=False).clamp_min_(0.03)
        self.variance = global_var[None].expand(self.k, -1).clone() * 0.72
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)
        final_temperature = self.temperature
        for iteration in range(24):
            self.temperature = 1.08 + (final_temperature - 1.08) * min(
                1.0, iteration / 14.0
            )
            self._prepare()
            counts = torch.zeros(self.k, device=device)
            sums = torch.zeros_like(self.means)
            squares = torch.zeros_like(self.means)
            for start in range(0, n, 16384):
                batch = x[start:start + 16384]
                q = self.posterior(batch)
                counts.add_(q.sum(0))
                sums.addmm_(q.T, batch)
                squares.addmm_(q.T, batch.square())
            denom = counts[:, None].clamp_min(1e-6)
            means = sums / denom
            variance = squares / denom - means.square()
            variance = 0.89 * variance + 0.11 * global_var[None]
            variance = torch.maximum(variance, 0.09 * global_var[None] + 0.012)
            empty = counts < max(3.0, n / self.k * 0.006)
            replacements = x[
                torch.randint(n, (self.k,), generator=generator, device=device)
            ]
            self.means = torch.where(empty[:, None], replacements * 0.75, means)
            self.variance = torch.where(
                empty[:, None], global_var[None] * 0.72, variance
            )
            self.prior = counts + 0.003 * n / self.k
            self.prior.div_(self.prior.sum())
        self.temperature = final_temperature
        self._prepare()
        self.output_dims = self.k * (1 + self.d + self.second_dims)
        return self

    def encode(self, x, spatial, q=None):
        b, length, d = x.shape
        if q is None:
            q = self.posterior(x)
        regions = spatial.shape[0]
        weights = (
            q.transpose(1, 2)[:, None] * spatial[None, :, None, :]
        ).reshape(b, regions * self.k, length)
        sd = self.second_dims
        moments = torch.cat((x, x[..., :sd].square()), 2)
        stats = torch.bmm(weights, moments).reshape(
            b, regions, self.k, d + sd
        )
        mass = weights.sum(2).reshape(b, regions, self.k, 1)
        first_raw = stats[..., :d]
        first = (first_raw - mass * self.means) * self.inv_std
        second = (
            stats[..., d:]
            - 2.0 * first_raw[..., :sd] * self.means[:, :sd]
            + mass * self.means[:, :sd].square()
        ) / self.variance[:, :sd] - mass
        zero = (mass - self.prior[None, None, :, None]) * 1.4
        fv = torch.cat((zero, first, second * 0.7071067811865476), -1)
        fv = _power(fv * self.inv_prior[None, None, :, None])
        fv = fv * torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.035)
        fv = _norm(fv.flatten(2))
        fv[:, 0].mul_(1.38)
        return _norm(fv.flatten(1))

    def local_statistics(self, x, q, pooling, dims=8):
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
        return _norm(_power(first).flatten(2))


class _Vocabulary:
    def __init__(self, size, rank=8, sharpness=3.2, iterations=24):
        self.size = size
        self.rank = rank
        self.sharpness = sharpness
        self.iterations = iterations

    def fit(self, x, generator):
        z = _norm(x.reshape(-1, x.shape[-1]))
        centers = _kmeans(z, self.size, generator, self.iterations)
        sample = z[:min(12288, len(z))]
        gaps = []
        for start in range(0, len(sample), 2048):
            similarities = sample[start:start + 2048] @ centers.T
            top = similarities.topk(self.rank, dim=1).values
            gaps.append(top[:, 0] - top[:, -1])
        gap = torch.cat(gaps).median()
        self.temperature = float(
            (gap / self.sharpness).clamp(0.009, 0.12).item()
        )
        self.matrix = (centers.T / self.temperature).contiguous()
        return self

    def encode(self, x):
        return (_norm(x) @ self.matrix).softmax(-1)

    def kernel_map(self, x):
        scores = _norm(x) @ self.matrix
        scores.sub_(scores.amax(-1, keepdim=True))
        return _norm(scores.exp_())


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
        angles = torch.arange(8, device=device, dtype=torch.float32) * (
            math.pi / 8.0
        )
        self.directions = torch.stack((angles.cos(), angles.sin()), 0)
        angles = torch.arange(8, device=device, dtype=torch.float32) * (
            math.pi / 4.0
        )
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
        opponent = x @ self.opponent
        b = len(x)
        if self.mode == 0:
            patches = _windows(opponent, 6).reshape(b, 27, 27, 36, 3)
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
            return torch.cat((residual.flatten(3), mean_color * 2.0, contrast), -1)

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
        orientation = torch.cat((unsigned, signed * 0.65), -1) * magnitude
        pixel = torch.cat((orientation, opponent, opponent.square()), -1)
        if self.mode == 1:
            cells = pixel.reshape(b, 16, 2, 16, 2, 22).mean((2, 4))
        else:
            cells = pixel.unfold(1, 4, 2).unfold(2, 4, 2).mean((-1, -2))
        patches = _windows(cells, 4).reshape(b, self.side, self.side, 16, 22)
        hog = patches[..., :16]
        hog = hog / (hog.sum((3, 4), keepdim=True) + 0.035)
        hog = _norm(hog.clamp_min_(0).sqrt_().flatten(3))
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
        return torch.cat((hog, variation, brightness, chroma, contrast), -1)


class _Sampling:
    def _sample(self, images, transform, count, per_image, batch_size=None):
        if batch_size is None:
            batch_size = self.sample_batch
        n = min(len(images), (count + per_image - 1) // per_image)
        permutation = torch.randperm(
            len(images), generator=self.generator, device=self.device
        )[:n]
        output = None
        offset = 0
        for start in range(0, n, batch_size):
            batch = images[permutation[start:start + batch_size]]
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
                generator=self.generator,
                device=self.device,
            )
            selected = z.gather(
                1, indices[..., None].expand(-1, -1, z.shape[-1])
            ).flatten(0, 1)
            if output is None:
                output = torch.empty(
                    (min(count, n * per_image), selected.shape[-1]),
                    device=self.device,
                    dtype=selected.dtype,
                )
            m = min(len(selected), len(output) - offset)
            output[offset:offset + m].copy_(selected[:m])
            offset += m
            del selected, z
        return output

    def encode(self, images):
        b = len(images)
        views = self.views.make(images)
        blocks = self._encode_views(views)
        return tuple(self.views.reduce(block, b) for block in blocks)


class _FisherPipeline(_Sampling):
    def __init__(self, mode, device, generator, views):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.views = views
        self.descriptor = _Descriptor(mode, device)
        side = self.descriptor.side
        self.base_spatial = _spatial(side, 2, device)
        self.hist_spatial = _spatial(side, 3, device, False, 0.48)
        self.pooling = _pool_matrix(
            side, self.descriptor.pool_width, self.descriptor.pool_stride, device
        )
        self.pooled_side = math.isqrt(self.pooling.shape[0])
        self.upper_side = self.pooled_side - 2
        self.upper_spatial = _spatial(self.upper_side, 2, device, True, 0.51)
        self.base_pca = _PCA(40, 0.78 if mode == 0 else 0.60, 0.055)
        self.base_fisher = _Fisher(64, 24, 1.29)
        self.vocabulary = _Vocabulary(1024, 8, 3.25, 26)
        self.pool_pca = _PCA(88, 0.58, 0.045)
        self.upper_pca = _PCA(56, 0.67, 0.055)
        self.upper_fisher = _Fisher(96, 16, 1.34)
        self.upper_vocabulary = _Vocabulary(2048, 12, 3.55, 25)
        self.sample_batch = 48 if mode == 0 else 96
        self.batch = 5 if mode == 0 else 12

    def _base(self, images):
        z = self.base_pca.transform(self.descriptor.raw(images))
        return z.reshape(len(images), -1, z.shape[-1])

    def _pooled_from_base(self, base, q, words):
        histogram = torch.matmul(self.pooling, words)
        histogram = _norm(histogram.clamp_min_(0).sqrt_())
        local = self.base_fisher.local_statistics(base, q, self.pooling, 8)
        return torch.cat((histogram, local * 0.82), -1)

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

    def fit(self, images):
        raw = self._sample(images, self.descriptor.raw, 192000, 24)
        self.base_pca.fit(raw)
        base = self.base_pca.transform(raw)
        del raw
        self.base_fisher.fit(base, self.generator)
        self.vocabulary.fit(base, self.generator)
        del base
        pooled = self._sample(images, self._pooled, 144000, 20)
        self.pool_pca.fit(pooled)
        del pooled
        upper = self._sample(images, self._upper_input, 176000, 22)
        self.upper_pca.fit(upper)
        upper = self.upper_pca.transform(upper)
        self.upper_fisher.fit(upper, self.generator)
        self.upper_vocabulary.fit(upper, self.generator)
        self.dims = (
            self.base_fisher.output_dims * 5,
            self.vocabulary.size * 9,
            self.upper_fisher.output_dims * 5,
            self.upper_vocabulary.size * 5,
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
        upper = upper.reshape(len(images), -1, upper.shape[-1])
        second = self.upper_fisher.encode(upper, self.upper_spatial)
        upper_words = self.upper_vocabulary.encode(upper)
        upper_hist = _histogram(upper_words, self.upper_spatial, 1.45, 0.55)
        return first, hist, second, upper_hist


class _KernelPipeline(_Sampling):
    def __init__(self, device, generator, views):
        self.device = device
        self.generator = generator
        self.views = views
        self.sample_batch = 48
        self.batch = 6
        self.opponent = torch.tensor(
            [
                [0.5773502692, 0.7071067812, 0.4082482905],
                [0.5773502692, -0.7071067812, 0.4082482905],
                [0.5773502692, 0.0, -0.8164965809],
            ],
            device=device,
            dtype=torch.float32,
        )
        self.pca0 = _PCA(30, 0.88, 0.034)
        self.code0 = _Vocabulary(384, 20, 2.5, 25)
        self.pool0 = _pool_matrix(30, 4, 2, device, 0.34)
        self.reduce0 = _PCA(112, 0.48, 0.045)
        self.pca1 = _PCA(224, 0.62, 0.05)
        self.code1 = _Vocabulary(2048, 28, 2.95, 25)
        self.pool1 = _pool_matrix(12, 4, 1, device, 0.35)
        self.spatial1 = _spatial(12, 3, device, False, 0.47)
        self.reduce1 = _PCA(160, 0.48, 0.05)
        self.pca2 = _PCA(288, 0.58, 0.055)
        self.code2 = _Vocabulary(6144, 36, 3.10, 22)
        self.spatial2 = _spatial(7, 3, device, True, 0.52)
        self.pool2 = _pool_matrix(7, 3, 1, device, 0.37)
        self.reduce2 = _PCA(176, 0.48, 0.060)
        self.pca3 = _PCA(320, 0.54, 0.062)
        self.code3 = _Vocabulary(4096, 32, 3.15, 21)
        self.spatial3 = _spatial(3, 2, device, True, 0.55)
        self.dims = (2048 * 9, 6144 * 10, 4096 * 5)

    def _raw(self, images):
        x = images @ self.opponent
        patches = _windows(x, 3).reshape(len(x), 30, 30, 9, 3)
        mean = patches.mean(3, keepdim=True)
        residual = patches - mean
        variance = residual.square().mean((3, 4), keepdim=True)
        residual = residual * torch.rsqrt(variance + 0.001)
        color = mean.squeeze(3)
        color = torch.cat(
            ((color[..., :1] - 0.86) * 1.35, color[..., 1:] * 3.0), -1
        )
        return torch.cat((residual.flatten(3), color), -1)

    @staticmethod
    def _local_pool(z, pooling):
        z = torch.matmul(pooling, z.square()).clamp_min_(0).sqrt_()
        return _norm(z)

    def _level0(self, images):
        z = self.pca0.transform(self._raw(images))
        z = self.code0.kernel_map(z.reshape(len(images), 900, -1))
        return self._local_pool(z, self.pool0)

    def _input1_from_pool(self, z):
        z = self.reduce0.transform(z).reshape(len(z), 14, 14, -1)
        return _windows(z, 3)

    def _input1(self, images):
        return self._input1_from_pool(self._level0(images))

    def _level1(self, images):
        z = self.pca1.transform(self._input1(images))
        z = self.code1.kernel_map(z.reshape(len(images), 144, -1))
        return self._local_pool(z, self.pool1)

    def _input2_from_pool(self, z):
        z = self.reduce1.transform(z).reshape(len(z), 9, 9, -1)
        return _windows(z, 3)

    def _input2(self, images):
        return self._input2_from_pool(self._level1(images))

    def _level2(self, images):
        z = self.pca2.transform(self._input2(images))
        z = self.code2.kernel_map(z.reshape(len(images), 49, -1))
        return self._local_pool(z[..., :2048], self.pool2)

    def _input3_from_pool(self, z):
        z = self.reduce2.transform(z).reshape(len(z), 5, 5, -1)
        return _windows(z, 3)

    def _input3(self, images):
        return self._input3_from_pool(self._level2(images))

    def fit(self, images):
        raw = self._sample(images, self._raw, 192000, 32, 96)
        self.pca0.fit(raw)
        self.code0.fit(self.pca0.transform(raw), self.generator)
        del raw
        pooled = self._sample(images, self._level0, 136000, 24, 64)
        self.reduce0.fit(pooled)
        del pooled
        raw = self._sample(images, self._input1, 160000, 24, 48)
        self.pca1.fit(raw)
        self.code1.fit(self.pca1.transform(raw), self.generator)
        del raw
        pooled = self._sample(images, self._level1, 112000, 20, 40)
        self.reduce1.fit(pooled)
        del pooled
        raw = self._sample(images, self._input2, 156000, 20, 40)
        self.pca2.fit(raw)
        self.code2.fit(self.pca2.transform(raw), self.generator)
        del raw
        pooled = self._sample(images, self._level2, 92000, 16, 32)
        self.reduce2.fit(pooled)
        del pooled
        raw = self._sample(images, self._input3, 104000, 8, 32)
        self.pca3.fit(raw)
        self.code3.fit(self.pca3.transform(raw), self.generator)
        return self

    def _encode_views(self, images):
        b = len(images)
        pool0 = self._level0(images)
        z1 = self.pca1.transform(self._input1_from_pool(pool0))
        del pool0
        code1 = self.code1.kernel_map(z1.reshape(b, 144, -1))
        first = _histogram(code1, self.spatial1, 1.0, 0.72)
        pool1 = self._local_pool(code1, self.pool1)
        del code1, z1
        z2 = self.pca2.transform(self._input2_from_pool(pool1))
        del pool1
        code2 = self.code2.kernel_map(z2.reshape(b, 49, -1))
        second = _histogram(code2, self.spatial2, 1.65, 0.75)
        pool2 = self._local_pool(code2[..., :2048], self.pool2)
        del code2, z2
        z3 = self.pca3.transform(self._input3_from_pool(pool2))
        del pool2
        code3 = self.code3.kernel_map(z3.reshape(b, 9, -1))
        third = _histogram(code3, self.spatial3, 1.55, 0.80)
        return first, second, third


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.banks = []
        self.means = []
        self._predict_graph = None

    def _center_bank(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        for start in range(0, n, 512):
            mean.add_(bank[start:start + 512].float().sum(0))
        mean.div_(n)
        for start in range(0, n, 512):
            part = bank[start:start + 512]
            part.copy_(_norm(part.float() - mean))
        return mean

    def _gram_add(self, gram, bank, weight):
        n = len(bank)
        if self.cuda:
            for start in range(0, n, 2048):
                end = min(n, start + 2048)
                values = torch.mm(
                    bank[start:end], bank.T, out_dtype=torch.float32
                )
                gram[start:end].add_(values, alpha=weight)
                del values
        else:
            for start in range(0, n, 256):
                end = min(n, start + 256)
                gram[start:end].addmm_(bank[start:end], bank.T, alpha=weight)

    def _fill_banks(self, pipeline, images, banks):
        n = len(images)
        batch = min(pipeline.batch, n)
        if not self.cuda or n < batch * 4:
            for start in range(0, n, batch):
                end = min(n, start + batch)
                blocks = pipeline.encode(images[start:end])
                for bank, block in zip(banks, blocks):
                    bank[start:end].copy_(block)
            return

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            static_images = images[:batch].clone()
            for _ in range(3):
                blocks = pipeline.encode(static_images)
                del blocks
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            static_blocks = pipeline.encode(static_images)

        for start in range(0, n, batch):
            end = min(n, start + batch)
            length = end - start
            static_images[:length].copy_(images[start:end])
            graph.replay()
            for bank, block in zip(banks, static_blocks):
                bank[start:end].copy_(block[:length])
        torch.cuda.synchronize()
        del static_blocks, static_images, graph, stream

    @staticmethod
    def _kernel(x, quadratic, cubic):
        return x * (1.0 + x * (quadratic + cubic * x))

    def _factor_solve(self, matrix, target):
        factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
        if int(info.item()) != 0:
            del factor
            matrix.diagonal().add_(0.25)
            factor = torch.linalg.cholesky(matrix)
        result = torch.linalg.solve_triangular(factor, target, upper=False)
        result = torch.linalg.solve_triangular(factor.T, result, upper=True)
        return result.contiguous()

    def _select_kernel(self, gram, targets, indices):
        n = len(gram)
        default = (0.42, 0.11, 0.105)
        if n < 6000:
            return default
        train_size = min(26000, int(n * 0.79))
        valid_size = min(6000, n - train_size)
        permutation = torch.randperm(
            n, generator=self.generator, device=self.device
        )
        train = permutation[:train_size]
        valid = permutation[train_size:train_size + valid_size]
        training = torch.empty(
            (train_size, train_size), device=self.device, dtype=torch.float32
        )
        cross = torch.empty(
            (valid_size, train_size), device=self.device, dtype=torch.float32
        )
        for start in range(0, train_size, 1024):
            ix = train[start:start + 1024]
            training[start:start + len(ix)].copy_(gram[ix[:, None], train[None]])
        for start in range(0, valid_size, 1024):
            ix = valid[start:start + 1024]
            cross[start:start + len(ix)].copy_(gram[ix[:, None], train[None]])
        y = targets[train]
        truth = indices[valid]
        candidates = (
            (0.42, 0.11, 0.105),
            (0.22, 0.04, 0.055),
            (0.10, 0.02, 0.025),
            (0.62, 0.16, 0.12),
            (0.85, 0.25, 0.15),
        )
        best = default
        best_score = -1.0
        for quadratic, cubic, ridge in candidates:
            matrix = torch.empty_like(training)
            for start in range(0, train_size, 1024):
                part = training[start:start + 1024]
                matrix[start:start + len(part)].copy_(
                    self._kernel(part, quadratic, cubic)
                )
            matrix.diagonal().add_(ridge)
            alpha = self._factor_solve(matrix, y)
            del matrix
            scores = torch.empty(
                (valid_size, y.shape[1]), device=self.device, dtype=torch.float32
            )
            for start in range(0, valid_size, 1024):
                part = cross[start:start + 1024]
                scores[start:start + len(part)].copy_(
                    self._kernel(part, quadratic, cubic) @ alpha + self.class_mean
                )
            correct = float((scores.argmax(1) == truth).float().mean().item())
            if correct > best_score + 0.0005:
                best_score = correct
                best = (quadratic, cubic, ridge)
            del alpha, scores
        return best

    def _solve(self, gram, targets, indices):
        self.quadratic, self.cubic, self.ridge = self._select_kernel(
            gram, targets, indices
        )
        if self.cuda:
            torch.cuda.empty_cache()
        for start in range(0, len(gram), 1024):
            part = gram[start:start + 1024]
            part.copy_(self._kernel(part, self.quadratic, self.cubic))
        gram.diagonal().add_(self.ridge)
        return self._factor_solve(gram, targets)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        torch.set_num_threads(1)
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self._predict_graph = None
        self._static_image = None
        self._static_scores = None
        self.pipelines = []
        self.banks = []
        self.means = []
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
        indices = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.zeros(
            (self.n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, indices[:, None], 1.0)
        self.class_mean = targets.mean(0)
        targets.sub_(self.class_mean)
        self.storage_dtype = torch.float16 if self.cuda else torch.float32
        self.views = _Views(self.device)
        self.weights = (
            (0.076, 0.045, 0.108, 0.056),
            (0.079, 0.045, 0.115, 0.061),
            (0.064, 0.035, 0.094, 0.047),
            (0.040, 0.083, 0.052),
        )
        gram = torch.zeros(
            (self.n, self.n), device=self.device, dtype=torch.float32
        )
        for mode in range(4):
            if mode < 3:
                pipeline = _FisherPipeline(
                    mode, self.device, self.generator, self.views
                )
            else:
                pipeline = _KernelPipeline(
                    self.device, self.generator, self.views
                )
            pipeline.fit(images)
            self.pipelines.append(pipeline)
            if self.cuda:
                torch.cuda.empty_cache()
            banks = [
                torch.empty(
                    (self.n, d), device=self.device, dtype=self.storage_dtype
                )
                for d in pipeline.dims
            ]
            self._fill_banks(pipeline, images, banks)
            means = []
            for bank, weight in zip(banks, self.weights[mode]):
                means.append(self._center_bank(bank))
                self._gram_add(gram, bank, weight)
            del bank
            if self.cuda and mode < 2:
                stored = []
                for j in range(len(banks)):
                    stored.append(banks[j].cpu())
                    banks[j] = None
                self.banks.append(stored)
                del stored
            else:
                self.banks.append(banks)
            self.means.append(means)
            del banks
            if self.cuda:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        del images
        self.alpha = self._solve(gram, targets, indices)
        del gram, targets, indices
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            for banks in self.banks:
                for j in range(len(banks)):
                    if banks[j].device.type == "cpu":
                        banks[j] = banks[j].to(self.device)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self._prepare_prediction()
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
                z = _norm(z - mean).to(self.storage_dtype)
                if self.cuda:
                    similarities.add_(
                        torch.mm(z, bank.T, out_dtype=torch.float32), alpha=weight
                    )
                else:
                    similarities.addmm_(z, bank.T, alpha=weight)
            del blocks
        return (
            self._kernel(similarities, self.quadratic, self.cubic) @ self.alpha
            + self.class_mean
        )

    def _prepare_prediction(self):
        self._static_image = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                scores = self._scores(self._static_image)
                del scores
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self._predict_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._predict_graph, stream=stream):
            self._static_scores = self._scores(self._static_image)
        torch.cuda.synchronize()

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
        results = torch.empty(len(images), device=self.device, dtype=torch.long)
        if self._predict_graph is not None:
            for i in range(len(images)):
                self._static_image.copy_(images[i:i + 1])
                self._predict_graph.replay()
                results[i:i + 1].copy_(self._static_scores.argmax(1))
        else:
            for i in range(len(images)):
                results[i:i + 1].copy_(self._scores(images[i:i + 1]).argmax(1))
        return self.classes[results.cpu().numpy()]
