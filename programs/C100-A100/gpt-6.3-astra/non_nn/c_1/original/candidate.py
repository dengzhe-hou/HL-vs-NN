import math
import numpy as np
import torch


def _normalize(x, dim=-1, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min(eps))


def _power(x):
    return x.sign() * x.abs().sqrt()


def _windows(x, size, stride=1):
    z = x.unfold(1, size, stride).unfold(2, size, stride)
    return z.permute(0, 1, 2, 4, 5, 3).reshape(
        x.shape[0], z.shape[1], z.shape[2], size * size * x.shape[3]
    )


def _separable_matrix(weights):
    return torch.einsum("ai,bj->abij", weights, weights).reshape(
        weights.shape[0] ** 2, weights.shape[1] ** 2
    ).contiguous()


def _pool_matrix(side, output_side, sigma, device):
    coords = torch.arange(side, device=device, dtype=torch.float32)
    centers = (
        torch.arange(output_side, device=device, dtype=torch.float32) + 0.5
    ) * (side / output_side) - 0.5
    distance = coords[None, :] - centers[:, None]
    weights = torch.exp(-0.5 * (distance / sigma).square())
    weights.mul_(distance.abs() <= 2.65 * sigma)
    weights.div_(weights.sum(1, keepdim=True))
    return _separable_matrix(weights)


def _spatial_matrix(side, grid, device, include_global=True, sigma=0.49):
    coords = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    delta = (coords[None, :] - centers[:, None]) * grid
    weights = torch.exp(-0.5 * (delta / sigma).square())
    weights.div_(weights.sum(0, keepdim=True))
    spatial = _separable_matrix(weights)
    if include_global:
        spatial = torch.cat((torch.ones_like(spatial[:1]), spatial), dim=0)
    return (spatial / spatial.sum(1, keepdim=True)).contiguous()


def _mm_float(a, b):
    if a.is_cuda and a.dtype == torch.float16:
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.mm(a, b)


class _Views:
    def __init__(self, device):
        transforms = [
            (32.0, 0.0, 0.0, 0.40),
            (28.0, 0.15, 0.15, 0.105),
            (28.0, 0.15, 0.85, 0.105),
            (28.0, 0.85, 0.15, 0.105),
            (28.0, 0.85, 0.85, 0.105),
            (35.0, 0.50, 0.50, 0.18),
        ]
        axis = torch.arange(32, dtype=torch.float32, device=device)
        matrices_y = []
        matrices_x = []
        weights = []
        for size, y, x, weight in transforms:
            for offset, matrices in ((y, matrices_y), (x, matrices_x)):
                coords = (axis + 0.5) * (size / 32.0) - 0.5
                coords = coords + (32.0 - size) * offset
                coords = torch.where(coords < 0, -coords, coords)
                coords = torch.where(coords > 31, 62.0 - coords, coords)
                matrix = (1.0 - (coords[:, None] - axis[None, :]).abs()).clamp_min(0)
                matrices.append(matrix)
            weights.extend((weight * 0.5, weight * 0.5))
        self.my = torch.stack(matrices_y)
        self.mx = torch.stack(matrices_x).transpose(1, 2).contiguous()
        self.weights = torch.tensor(weights, device=device, dtype=torch.float32)
        self.count = len(weights)

    def transform(self, images):
        n = len(images)
        x = images.float() * (1.0 / 255.0)
        x = x.permute(0, 3, 1, 2).unsqueeze(1)
        y = torch.matmul(self.my[None, :, None], x)
        y = torch.matmul(y, self.mx[None, :, None])
        y = y.permute(0, 1, 3, 4, 2)
        y = torch.stack((y, y.flip(3)), dim=2)
        return y.reshape(n * self.count, 32, 32, 3).contiguous()

    def combine(self, x, n):
        x = x.reshape(n, self.count, -1)
        return _normalize((x * self.weights[None, :, None]).sum(1))


class _PCA:
    def __init__(self, dims, whitening, floor):
        self.dims = dims
        self.whitening = whitening
        self.floor = floor

    def fit(self, samples):
        x = samples.reshape(-1, samples.shape[-1])
        mean = x.mean(0)
        d = x.shape[1]
        cov = torch.zeros((d, d), device=x.device, dtype=torch.float32)
        for start in range(0, len(x), 8192):
            z = x[start:start + 8192] - mean
            cov.addmm_(z.T, z)
        cov.div_(max(1, len(x) - 1))
        cov = (cov + cov.T) * 0.5
        eigenvalues, eigenvectors = torch.linalg.eigh(cov)
        values = eigenvalues.flip(0)[:self.dims].clamp_min(1e-9)
        vectors = eigenvectors.flip(1)[:, :self.dims]
        regularizer = values.mean() * self.floor
        scale = (values + regularizer).pow(-0.5 * self.whitening)
        self.matrix = (vectors * scale[None, :]).contiguous()
        self.bias = -(mean @ self.matrix)
        self.multiplier = math.sqrt(self.matrix.shape[1])
        return self

    def transform(self, x):
        shape = x.shape
        y = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        y = _normalize(y) * self.multiplier
        return y.reshape(*shape[:-1], self.matrix.shape[1])


def _spherical_kmeans(x, k, generator, iterations):
    x = _normalize(x)
    n, d = x.shape
    device = x.device
    if n >= k:
        indices = torch.randperm(n, device=device, generator=generator)[:k]
    else:
        indices = torch.randint(n, (k,), device=device, generator=generator)
    centers = x[indices].clone()
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device, dtype=torch.float32)
        transpose = centers.T.contiguous()
        for start in range(0, n, 8192):
            batch = x[start:start + 8192]
            labels = (batch @ transpose).argmax(1)
            sums.index_add_(0, labels, batch)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=x.dtype))
        replacements = x[
            torch.randint(n, (k,), device=device, generator=generator)
        ]
        centers = torch.where((counts > 1)[:, None], _normalize(sums), replacements)
    return centers.contiguous()


class _Vocabulary:
    def __init__(self, size, sharpness):
        self.size = size
        self.sharpness = sharpness

    def fit(self, samples, generator):
        x = _normalize(samples.reshape(-1, samples.shape[-1]))
        centers = _spherical_kmeans(x, self.size, generator, 24)
        similarities = x[:min(len(x), 16384)] @ centers.T
        best = similarities.topk(10, dim=1).values
        gap = (best[:, 0] - best[:, 7]).median()
        temperature = (gap / self.sharpness).clamp(0.012, 0.095)
        self.matrix = (centers.T / temperature).contiguous()
        return self

    def encode(self, x):
        return (_normalize(x) @ self.matrix).softmax(-1)


class _Fisher:
    def __init__(self, components, second_dims, temperature):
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
        self.matrix = (
            torch.cat((linear, quadratic), dim=1).T / self.temperature
        ).contiguous()
        self.bias = offset / self.temperature
        self.inv_std = inv.sqrt()
        self.inv_prior = self.prior.rsqrt()

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        xx = torch.cat((z, z.square()), dim=1)
        logits = torch.addmm(self.bias, xx, self.matrix)
        return logits.softmax(1).reshape(*shape[:-1], self.k)

    def fit(self, samples, generator):
        x = samples.reshape(-1, samples.shape[-1]).contiguous()
        n, self.d = x.shape
        self.second_dims = min(self.d, self.second_dims)
        device = x.device
        centers = _spherical_kmeans(x, self.k, generator, 17)
        global_var = x.var(0, unbiased=False).clamp_min(0.035)
        self.means = centers * (math.sqrt(self.d) * 0.67)
        self.variance = global_var[None, :].expand(self.k, -1).clone() * 0.72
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
            denominator = counts[:, None].clamp_min(1e-5)
            means = sums / denominator
            variance = squares / denominator - means.square()
            variance = 0.88 * variance + 0.12 * global_var[None, :]
            variance = torch.maximum(variance, 0.09 * global_var[None, :] + 0.012)
            empty = counts < max(3.0, n * 0.007 / self.k)
            replacements = x[
                torch.randint(n, (self.k,), device=device, generator=generator)
            ]
            self.means = torch.where(empty[:, None], replacements * 0.72, means)
            self.variance = torch.where(
                empty[:, None], global_var[None, :] * 0.72, variance
            )
            prior = counts + 0.004 * n / self.k
            self.prior = prior / prior.sum()
        self._prepare()
        self.output_dims = self.k * (1 + self.d + self.second_dims)
        return self

    def encode(self, x, spatial, q=None):
        b, length, d = x.shape
        if q is None:
            q = self.posterior(x)
        regions = spatial.shape[0]
        sd = self.second_dims
        weighted = q.transpose(1, 2)[:, None] * spatial[None, :, None, :]
        weighted = weighted.reshape(b, regions * self.k, length)
        mass = weighted.sum(2).reshape(b, regions, self.k, 1)
        if sd:
            moments = torch.cat((x, x[:, :, :sd].square()), dim=2)
        else:
            moments = x
        stats = torch.bmm(weighted, moments).reshape(
            b, regions, self.k, d + sd
        )
        raw = stats[..., :d]
        first = (raw - mass * self.means) * self.inv_std
        zero = (mass - self.prior[None, None, :, None]) * 1.65
        if sd:
            second = (
                stats[..., d:]
                - 2.0 * raw[..., :sd] * self.means[:, :sd]
                + mass * self.means[:, :sd].square()
            ) / self.variance[:, :sd] - mass
            fv = torch.cat((zero, first, second * 0.7071067811865476), dim=-1)
        else:
            fv = torch.cat((zero, first), dim=-1)
        fv = _power(fv * self.inv_prior[None, None, :, None])
        fv = fv * torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.045)
        fv = _normalize(fv.flatten(2))
        if regions == 5:
            fv[:, 0].mul_(1.32)
        return _normalize(fv.flatten(1))

    def local_statistics(self, x, q, pooling, dims):
        b, length, d = x.shape
        weighted = q[..., None] * x[:, :, None, :dims]
        weighted = weighted.reshape(b, length, self.k * dims)
        first = torch.matmul(pooling, weighted)
        first = first.reshape(b, pooling.shape[0], self.k, dims)
        mass = torch.matmul(pooling, q)
        first = (first - mass[..., None] * self.means[:, :dims])
        first = first * self.inv_std[:, :dims]
        first = first * self.inv_prior[None, None, :, None].sqrt()
        return _normalize(_power(first).flatten(2))


class _Descriptor:
    def __init__(self, mode, device):
        self.mode = mode
        self.side = (28, 25, 25)[mode]
        self.opponent = torch.tensor(
            [
                [0.5773502692, 0.7071067812, 0.4082482905],
                [0.5773502692, -0.7071067812, 0.4082482905],
                [0.5773502692, 0.0, -0.8164965809],
            ],
            device=device,
            dtype=torch.float32,
        )
        angles = torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 8)
        self.directions = torch.stack((angles.cos(), angles.sin()), dim=0)
        angles = torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 4)
        self.signed_directions = torch.stack((angles.cos(), angles.sin()), dim=0)

    def _gradients(self, x):
        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        dx[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        dx[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        dy[:, 1:-1] = x[:, 2:] - x[:, :-2]
        dy[:, 0] = x[:, 1] - x[:, 0]
        dy[:, -1] = x[:, -1] - x[:, -2]
        index = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, index)
        gy = dy.gather(-1, index)
        if self.mode == 2:
            gx = gx * 0.50 + dx.mean(-1, keepdim=True) * 0.50
            gy = gy * 0.50 + dy.mean(-1, keepdim=True) * 0.50
        magnitude = (gx.square() + gy.square() + 1e-10).sqrt()
        direction = torch.cat((gx, gy), dim=-1) / magnitude
        unsigned = (direction @ self.directions).square()
        unsigned = unsigned.square().square().square()
        unsigned = unsigned / unsigned.sum(-1, keepdim=True).clamp_min(1e-8)
        signed = (direction @ self.signed_directions).clamp_min_(0)
        signed = signed.square().square()
        signed = signed / signed.sum(-1, keepdim=True).clamp_min(1e-8)
        return torch.cat((unsigned, signed * 0.72), dim=-1) * magnitude

    def _raw_patches(self, opponent, size):
        n = len(opponent)
        patches = _windows(opponent, size).reshape(
            n, self.side, self.side, size * size, 3
        )
        means = patches.mean(3, keepdim=True)
        residual = patches - means
        variance = residual.square().mean((3, 4), keepdim=True)
        residual = residual * torch.rsqrt(variance + 0.0014)
        color = means.squeeze(3)
        color = torch.cat(
            ((color[..., :1] - 0.86) * 2.2, color[..., 1:] * 5.5), dim=-1
        )
        contrast = (variance.squeeze(3) + 0.0002).log() * 0.50
        return residual.flatten(3), color, contrast

    def _cells(self, pixel):
        cells = pixel.unfold(1, 2, 1).unfold(2, 2, 1).mean((-1, -2))
        z = cells.unfold(1, 7, 1).unfold(2, 7, 1)
        z = z[..., ::2, ::2]
        return z.permute(0, 1, 2, 4, 5, 3).reshape(
            len(pixel), self.side, self.side, 16, pixel.shape[-1]
        )

    def raw(self, x):
        opponent = x @ self.opponent
        if self.mode == 0:
            residual, color, contrast = self._raw_patches(opponent, 5)
            return torch.cat((residual, color * 1.65, contrast), dim=-1)

        gradient = self._gradients(x)
        if self.mode == 1:
            pixel = torch.cat((gradient, opponent, opponent.square()), dim=-1)
            patches = self._cells(pixel)
            hog = patches[..., :16]
            hog = hog / (hog.sum((3, 4), keepdim=True) + 0.035)
            hog = _normalize(hog.clamp_min_(0).sqrt_().flatten(3))
            colors = patches[..., 16:19]
            mean = colors.mean(3, keepdim=True)
            variance = (
                patches[..., 19:22].mean(3, keepdim=True) - mean.square()
            ).clamp_min_(0)
            variation = (colors - mean) * torch.rsqrt(
                variance.mean(-1, keepdim=True) + 0.0025
            )
            brightness = (mean[..., 0] - 0.86) * 0.40
            chroma = mean[..., 1:].squeeze(3) * 0.95
            contrast = (variance.squeeze(3) + 0.0008).log() * 0.046
            return torch.cat(
                (
                    hog,
                    variation.flatten(3) * 0.066,
                    brightness,
                    chroma,
                    contrast,
                ),
                dim=-1,
            )

        residual, color, contrast = self._raw_patches(opponent, 8)
        hog = self._cells(gradient[..., :8])
        hog = hog / (hog.sum((3, 4), keepdim=True) + 0.025)
        hog = _normalize(hog.clamp_min_(0).sqrt_().flatten(3))
        return torch.cat(
            (residual * 0.078, hog * 1.15, color * 0.245, contrast * 0.115),
            dim=-1,
        )


def _histogram(words, spatial):
    hist = torch.matmul(spatial, words)
    hist = _normalize(hist.clamp_min_(0).sqrt_())
    if spatial.shape[0] == 5:
        hist[:, 0].mul_(1.30)
    return _normalize(hist.flatten(1))


class _Pipeline:
    def __init__(self, mode, device, generator, views):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.views = views
        self.descriptor = _Descriptor(mode, device)
        side = self.descriptor.side
        self.pooled_side = (14, 13, 13)[mode]
        self.upper_side = self.pooled_side - 2
        self.final_pooled_side = 8
        self.top_side = self.final_pooled_side - 2

        self.base_spatial = _spatial_matrix(side, 2, device)
        self.base_hist_spatial = _spatial_matrix(side, 3, device, False, 0.47)
        self.pooling = _pool_matrix(
            side, self.pooled_side, (1.62, 1.55, 1.72)[mode], device
        )
        self.upper_spatial = _spatial_matrix(self.upper_side, 2, device)
        self.upper_hist_spatial = _spatial_matrix(
            self.upper_side, 3, device, False, 0.50
        )
        self.second_pooling = _pool_matrix(
            self.upper_side, self.final_pooled_side, 1.23, device
        )
        self.top_spatial = _spatial_matrix(self.top_side, 2, device)
        self.top_global = torch.full(
            (1, self.top_side ** 2),
            1.0 / (self.top_side ** 2),
            device=device,
        )

        self.base_pca = _PCA(40, (0.83, 0.65, 0.74)[mode], 0.052)
        self.base_fisher = _Fisher(48, 24, 1.30)
        self.base_vocab = _Vocabulary(1024, (3.45, 3.10, 3.30)[mode])
        self.pool_pca = _PCA(144, 0.53, 0.055)
        self.upper_pca = _PCA(80, 0.62, 0.055)
        self.upper_fisher = _Fisher(64, 16, 1.43)
        self.upper_vocab = _Vocabulary(2048, 3.35)
        self.second_pool_pca = _PCA(144, 0.48, 0.065)
        self.top_pca = _PCA(112, 0.56, 0.060)
        self.top_fisher = _Fisher(64, 0, 1.58)
        self.top_vocab = _Vocabulary(2048, 3.15)

        self.sample_batch = 32 if mode == 0 else 24
        self.batch = 8 if mode == 0 else 6

    def _sample(self, images, transform, count, per_image):
        n = min(len(images), (count + per_image - 1) // per_image)
        permutation = torch.randperm(
            len(images), device=self.device, generator=self.generator
        )[:n]
        samples = []
        for start in range(0, n, self.sample_batch):
            batch = images[permutation[start:start + self.sample_batch]]
            flip = torch.rand(
                (len(batch), 1, 1, 1),
                generator=self.generator,
                device=self.device,
            ) < 0.5
            batch = torch.where(flip, batch.flip(2), batch)
            batch = batch.float().mul_(1.0 / 255.0)
            z = transform(batch)
            z = z.reshape(len(batch), -1, z.shape[-1])
            ids = torch.randint(
                z.shape[1],
                (len(batch), per_image),
                generator=self.generator,
                device=self.device,
            )
            selected = z.gather(1, ids[..., None].expand(-1, -1, z.shape[-1]))
            samples.append(selected.flatten(0, 1).contiguous())
        return torch.cat(samples, dim=0)[:count]

    def _base(self, images):
        raw = self.descriptor.raw(images)
        x = self.base_pca.transform(raw)
        return x.reshape(len(images), -1, x.shape[-1])

    def _pool_base(self, base, q, words):
        histogram = torch.matmul(self.pooling, words)
        histogram = _normalize(histogram.clamp_min_(0).sqrt_())
        local = self.base_fisher.local_statistics(base, q, self.pooling, 8)
        mean = torch.matmul(self.pooling, base)
        mean = _normalize(mean)
        return torch.cat((histogram, local * 0.74, mean * 0.24), dim=-1)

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
        x = self.upper_pca.transform(self._upper_input(images))
        return x.reshape(len(images), -1, x.shape[-1])

    def _pool_upper(self, upper, q, words):
        histogram = torch.matmul(self.second_pooling, words)
        histogram = _normalize(histogram.clamp_min_(0).sqrt_())
        local = self.upper_fisher.local_statistics(
            upper, q, self.second_pooling, 8
        )
        mean = _normalize(torch.matmul(self.second_pooling, upper))
        return torch.cat((histogram, local * 0.63, mean * 0.32), dim=-1)

    def _second_pooled(self, images):
        upper = self._upper(images)
        q = self.upper_fisher.posterior(upper)
        words = self.upper_vocab.encode(upper)
        return self._pool_upper(upper, q, words)

    def _top_input_from_pool(self, pooled):
        z = self.second_pool_pca.transform(pooled)
        z = z.reshape(len(z), self.final_pooled_side, self.final_pooled_side, -1)
        return _windows(z, 3)

    def _top_input(self, images):
        return self._top_input_from_pool(self._second_pooled(images))

    def fit(self, images):
        raw = self._sample(images, self.descriptor.raw, 168000, 28)
        self.base_pca.fit(raw)
        base = self.base_pca.transform(raw)
        del raw
        self.base_fisher.fit(base, self.generator)
        self.base_vocab.fit(base, self.generator)
        del base

        pooled = self._sample(images, self._pooled, 104000, 20)
        self.pool_pca.fit(pooled)
        del pooled

        upper_input = self._sample(images, self._upper_input, 144000, 24)
        self.upper_pca.fit(upper_input)
        upper = self.upper_pca.transform(upper_input)
        del upper_input
        self.upper_fisher.fit(upper, self.generator)
        self.upper_vocab.fit(upper, self.generator)
        del upper

        pooled = self._sample(images, self._second_pooled, 96000, 16)
        self.second_pool_pca.fit(pooled)
        del pooled

        top_input = self._sample(images, self._top_input, 128000, 16)
        self.top_pca.fit(top_input)
        top = self.top_pca.transform(top_input)
        del top_input
        self.top_fisher.fit(top, self.generator)
        self.top_vocab.fit(top, self.generator)
        del top

        self.dims = (
            5 * self.base_fisher.output_dims,
            9 * self.base_vocab.size,
            5 * self.upper_fisher.output_dims,
            9 * self.upper_vocab.size,
            self.top_fisher.output_dims,
            5 * self.top_vocab.size,
        )
        return self

    def _encode_views(self, images):
        base = self._base(images)
        q = self.base_fisher.posterior(base)
        first = self.base_fisher.encode(base, self.base_spatial, q)
        words = self.base_vocab.encode(base)
        first_hist = _histogram(words, self.base_hist_spatial)
        pooled = self._pool_base(base, q, words)
        del words, q, base

        upper_input = self._upper_input_from_pool(pooled)
        del pooled
        upper = self.upper_pca.transform(upper_input)
        del upper_input
        upper = upper.reshape(len(images), -1, upper.shape[-1])
        q = self.upper_fisher.posterior(upper)
        second = self.upper_fisher.encode(upper, self.upper_spatial, q)
        words = self.upper_vocab.encode(upper)
        second_hist = _histogram(words, self.upper_hist_spatial)
        pooled = self._pool_upper(upper, q, words)
        del upper, q, words

        top_input = self._top_input_from_pool(pooled)
        del pooled
        top = self.top_pca.transform(top_input)
        del top_input
        top = top.reshape(len(images), -1, top.shape[-1])
        third = self.top_fisher.encode(top, self.top_global)
        top_words = self.top_vocab.encode(top)
        third_hist = _histogram(top_words, self.top_spatial)
        return first, first_hist, second, second_hist, third, third_hist

    def encode(self, images):
        n = len(images)
        views = self.views.transform(images)
        blocks = self._encode_views(views)
        return tuple(self.views.combine(x, n) for x in blocks)


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.banks = []
        self.means = []
        self.graph = None

    def _center_bank(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        for start in range(0, n, 512):
            mean.add_(bank[start:start + 512].float().sum(0))
        mean.div_(n)
        for start in range(0, n, 512):
            part = bank[start:start + 512]
            z = part.float() - mean
            part.copy_(_normalize(z))
        return mean

    def _gram_add(self, gram, bank, weight):
        n = len(bank)
        block = 1536 if self.device.type == "cuda" else 256
        transpose = bank.T
        for start in range(0, n, block):
            end = min(n, start + block)
            values = _mm_float(bank[start:end], transpose)
            gram[start:end].add_(values, alpha=weight)
            del values

    def _kernel(self, x):
        return x * (0.725 + x * (0.225 + 0.050 * x))

    def _solve(self, gram, targets):
        n = len(gram)
        for start in range(0, n, 768):
            part = gram[start:start + 768]
            part.copy_(self._kernel(part))
        gram.diagonal().add_(0.075)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.30)
            factor = torch.linalg.cholesky(gram)
        intermediate = torch.linalg.solve_triangular(
            factor, targets, upper=False
        )
        result = torch.linalg.solve_triangular(
            factor.T, intermediate, upper=True
        )
        return result.contiguous()

    def _fit_pipeline(self, mode, images, gram):
        pipeline = _Pipeline(mode, self.device, self.generator, self.views)
        pipeline.fit(images)
        banks = [
            torch.empty(
                (self.n, d), dtype=self.storage_dtype, device=self.device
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
        for bank, weight in zip(banks, self.weights[mode]):
            means.append(self._center_bank(bank))
            self._gram_add(gram, bank, weight)
        self.pipelines.append(pipeline)
        self.banks.append(banks)
        self.means.append(means)

    def _scores(self, images):
        similarities = torch.zeros(
            (len(images), self.n), device=self.device, dtype=torch.float32
        )
        for pipeline, banks, means, weights in zip(
            self.pipelines, self.banks, self.means, self.weights
        ):
            blocks = pipeline.encode(images)
            for z, bank, mean, weight in zip(blocks, banks, means, weights):
                query = _normalize(z - mean).to(self.storage_dtype)
                values = _mm_float(query, bank.T)
                similarities.add_(values, alpha=weight)
            del blocks
        return self._kernel(similarities) @ self.alpha + self.class_mean

    def _prepare_inference(self, example):
        self.graph = None
        if self.device.type != "cuda":
            return
        self.static_input = example[:1].clone()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self.static_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.static_prediction = self._scores(self.static_input).argmax(1)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.graph = None
        self.pipelines = []
        self.banks = []
        self.means = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(1)
        if self.device.type == "cuda":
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

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        indices = torch.as_tensor(
            encoded, device=self.device, dtype=torch.long
        )
        targets = torch.zeros(
            (self.n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, indices[:, None], 1.0)
        self.class_mean = targets.mean(0)
        targets.sub_(self.class_mean)
        self.storage_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self.views = _Views(self.device)
        self.weights = (
            (0.052, 0.050, 0.083, 0.073, 0.031, 0.051),
            (0.055, 0.046, 0.085, 0.077, 0.033, 0.054),
            (0.042, 0.040, 0.076, 0.070, 0.030, 0.052),
        )
        gram = torch.zeros(
            (self.n, self.n), device=self.device, dtype=torch.float32
        )
        for mode in range(3):
            self._fit_pipeline(mode, images, gram)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        example = images[:1].clone()
        del images, indices
        self.alpha = self._solve(gram, targets)
        del gram, targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize(self.device)
        self._prepare_inference(example)
        return self

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None, ...]
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(len(x), self.classes[0], dtype=self.classes.dtype)

        images = torch.as_tensor(
            np.ascontiguousarray(x), device=self.device, dtype=torch.uint8
        )
        if self.graph is not None:
            if len(images) == 1:
                self.static_input.copy_(images)
                self.graph.replay()
                return self.classes[self.static_prediction.cpu().numpy()]
            predictions = torch.empty(
                len(images), dtype=torch.long, device=self.device
            )
            for i in range(len(images)):
                self.static_input.copy_(images[i:i + 1])
                self.graph.replay()
                predictions[i:i + 1].copy_(self.static_prediction)
        else:
            predictions = torch.cat(
                [
                    self._scores(images[i:i + 1]).argmax(1)
                    for i in range(len(images))
                ]
            )
        return self.classes[predictions.cpu().numpy()]
