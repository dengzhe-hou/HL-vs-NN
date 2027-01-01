import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min(1e-12))


def _power(x):
    return x.sign() * x.abs().sqrt()


def _windows(x, size, stride=1):
    z = x.unfold(1, size, stride).unfold(2, size, stride)
    return z.permute(0, 1, 2, 4, 5, 3).reshape(
        len(x), z.shape[1], z.shape[2], size * size * x.shape[-1]
    )


def _separable(w):
    return (w[:, None, :, None] * w[None, :, None, :]).reshape(
        w.shape[0] ** 2, w.shape[1] ** 2
    ).contiguous()


def _pool(side, width, stride, device):
    centers = torch.arange(
        0, side - width + 1, stride, device=device, dtype=torch.float32
    ) + (width - 1) * 0.5
    coord = torch.arange(side, device=device, dtype=torch.float32)
    delta = coord[None, :] - centers[:, None]
    w = torch.exp(-0.5 * (delta / (0.36 * width)).square())
    w.mul_(delta.abs() <= (width - 1) * 0.5)
    return _separable(w / w.sum(1, keepdim=True))


def _spatial(side, grid, device, global_region=False):
    coord = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    delta = (coord[None, :] - centers[:, None]) * grid
    w = torch.exp(-0.5 * (delta / 0.545).square())
    w.div_(w.sum(0, keepdim=True))
    p = _separable(w)
    if global_region:
        p = torch.cat((torch.ones_like(p[:1]), p), 0)
    return (p / p.sum(1, keepdim=True)).contiguous()


def _resize_matrix(scale, device):
    coord = torch.arange(32, device=device, dtype=torch.float32)
    src = (coord - 15.5) * scale + 15.5
    src = torch.where(src < 0, -src, src)
    src = torch.where(src > 31, 62 - src, src)
    dist = (src[:, None] - coord[None, :]).abs()
    w = (1.0 - dist / max(1.0, scale)).clamp_min_(0)
    return (w / w.sum(1, keepdim=True)).contiguous()


class _Views:
    def __init__(self, device):
        self.zoom = _resize_matrix(0.875, device)
        self.wide = _resize_matrix(1.09375, device)
        self.weights = (1.0, 0.63, 0.35)

    def resize(self, x, matrix):
        z = x.permute(0, 3, 1, 2)
        z = torch.matmul(matrix, z)
        z = torch.matmul(z, matrix.T)
        return z.permute(0, 2, 3, 1).contiguous()

    def make(self, images):
        x = images.float().mul_(1.0 / 255.0)
        a = self.resize(x, self.zoom)
        b = self.resize(x, self.wide)
        views = torch.cat((x, a, b), 0)
        return torch.cat((views, views.flip(2)), 0)

    def combine(self, z, n):
        z = z.reshape(2, 3, n, -1)
        z = z[0] + z[1]
        return _unit(z[0] + self.weights[1] * z[1] + self.weights[2] * z[2])


class _PCA:
    def __init__(self, dims, whitening, floor):
        self.dims = dims
        self.whitening = whitening
        self.floor = floor

    def fit(self, x):
        x = x.reshape(-1, x.shape[-1])
        d = x.shape[1]
        self.mean = x.mean(0)
        cov = torch.zeros((d, d), dtype=torch.float32, device=x.device)
        for start in range(0, len(x), 4096):
            z = x[start:start + 4096] - self.mean
            cov.addmm_(z.T, z)
        cov.div_(max(1, len(x) - 1))
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0)[:self.dims].clamp_min(1e-10)
        vectors = vectors.flip(1)[:, :self.dims]
        regularizer = values.mean() * self.floor + 1e-10
        scales = (values + regularizer).pow(-0.5 * self.whitening)
        self.matrix = (vectors * scales[None, :]).contiguous()
        self.bias = -(self.mean @ self.matrix)
        self.multiplier = math.sqrt(self.matrix.shape[1])
        return self

    def transform(self, x):
        shape = x.shape
        z = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        return (_unit(z) * self.multiplier).reshape(*shape[:-1], -1)


class _LocalProjection:
    def __init__(self, dims, supervised_strength):
        self.pca = _PCA(dims, 0.56, 0.055)
        self.strength = supervised_strength

    def fit(self, local, image_means, labels):
        self.pca.fit(local)
        d = image_means.shape[1]
        mean = image_means.mean(0)
        cov = torch.zeros((d, d), device=local.device, dtype=torch.float32)
        rhs = torch.zeros(
            (d, labels.shape[1]), device=local.device, dtype=torch.float32
        )
        for start in range(0, len(image_means), 2048):
            x = image_means[start:start + 2048] - mean
            cov.addmm_(x.T, x)
            rhs.addmm_(x.T, labels[start:start + 2048])
        reg = cov.diagonal().mean() * 3.5 + 1e-6
        cov.diagonal().add_(reg)
        factor = torch.linalg.cholesky(cov)
        projection = torch.cholesky_solve(rhs, factor)
        del cov, factor, rhs
        projection = projection.contiguous()
        projected = torch.empty(
            (len(local), projection.shape[1]), device=local.device
        )
        for start in range(0, len(local), 4096):
            z = local[start:start + 4096] - self.pca.mean
            projected[start:start + len(z)] = z @ projection
        scale = projected.square().mean(0).clamp_min(1e-9).rsqrt()
        projection = projection * scale[None, :]
        self.unsupervised_dims = self.pca.matrix.shape[1]
        self.matrix = torch.cat((self.pca.matrix, projection), 1).contiguous()
        self.bias = -(self.pca.mean @ self.matrix)
        return self

    def transform(self, x):
        shape = x.shape
        z = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        d = self.unsupervised_dims
        a = _unit(z[:, :d])
        b = _unit(z[:, d:])
        z = torch.cat((a, b * self.strength), 1)
        return z.reshape(*shape[:-1], -1)


def _kmeans(x, k, generator, iterations):
    x = _unit(x)
    n, d = x.shape
    device = x.device
    if n >= k:
        ids = torch.randperm(n, device=device, generator=generator)[:k]
    else:
        ids = torch.randint(n, (k,), device=device, generator=generator)
    centers = x[ids].clone()
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device)
        matrix = centers.T.contiguous()
        for start in range(0, n, 8192):
            batch = x[start:start + 8192]
            labels = (batch @ matrix).argmax(1)
            sums.index_add_(0, labels, batch)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=x.dtype))
        ids = torch.randint(n, (k,), device=device, generator=generator)
        centers = torch.where(
            (counts > 1)[:, None], _unit(sums), x[ids]
        )
    return centers.contiguous()


class _Vocabulary:
    def __init__(self, size, sharpness):
        self.size = size
        self.sharpness = sharpness

    def fit(self, x, generator):
        x = _unit(x)
        centers = _kmeans(x, self.size, generator, 22)
        sample = x[:min(12288, len(x))]
        top = (sample @ centers.T).topk(min(12, self.size), dim=1).values
        gap = (top[:, 0] - top[:, -1]).median()
        temperature = (gap / self.sharpness).clamp(0.010, 0.095)
        self.matrix = (centers.T / temperature).contiguous()
        return self

    def encode(self, x):
        return (_unit(x) @ self.matrix).softmax(-1)


class _Fisher:
    def __init__(self, components, second_dims, temperature):
        self.k = components
        self.second_dims = second_dims
        self.temperature = temperature

    def _prepare(self):
        inv = self.variance.reciprocal()
        linear = self.means * inv
        quadratic = -0.5 * inv
        self.logit_matrix = (
            torch.cat((linear, quadratic), 1).T / self.temperature
        ).contiguous()
        self.logit_bias = (
            self.prior.log()
            - 0.5 * (self.means.square() * inv + self.variance.log()).sum(1)
        ) / self.temperature
        self.inv_std = inv.sqrt()
        self.inv_prior = self.prior.rsqrt()

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        moments = torch.cat((z, z.square()), 1)
        logits = torch.addmm(self.logit_bias, moments, self.logit_matrix)
        return logits.softmax(1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        n, self.d = x.shape
        self.second_dims = min(self.second_dims, self.d)
        device = x.device
        centers = _kmeans(x, self.k, generator, 17)
        self.means = centers * (math.sqrt(self.d) * 0.66)
        global_var = x.var(0, unbiased=False).clamp_min(0.035)
        self.variance = global_var[None].expand(self.k, -1).clone() * 0.72
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)
        for iteration in range(21):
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
            variance = 0.87 * variance + 0.13 * global_var[None]
            variance = torch.maximum(variance, 0.105 * global_var[None] + 0.012)
            empty = counts < max(2.0, 0.006 * n / self.k)
            ids = torch.randint(n, (self.k,), device=device, generator=generator)
            self.means = torch.where(empty[:, None], x[ids] * 0.72, means)
            self.variance = torch.where(
                empty[:, None], global_var[None] * 0.72, variance
            )
            self.prior = counts + 0.003 * n / self.k
            self.prior.div_(self.prior.sum())
        self._prepare()
        self.output_dims = self.k * (1 + self.d + self.second_dims)
        return self

    def encode(self, x, q, spatial):
        b, length, d = x.shape
        r = spatial.shape[0]
        sd = self.second_dims
        weighted = (q.transpose(1, 2)[:, None] * spatial[None, :, None]).reshape(
            b, r * self.k, length
        )
        moments = torch.cat((x, x[..., :sd].square()), -1)
        stats = torch.bmm(weighted, moments).reshape(b, r, self.k, d + sd)
        mass = weighted.sum(2).reshape(b, r, self.k, 1)
        raw = stats[..., :d]
        first = (raw - mass * self.means) * self.inv_std
        second = (
            stats[..., d:]
            - 2.0 * raw[..., :sd] * self.means[:, :sd]
            + mass * self.means[:, :sd].square()
        ) / self.variance[:, :sd] - mass
        zero = (mass - self.prior[None, None, :, None]) * 1.65
        fv = torch.cat((zero, first, second * 0.7071067811865476), -1)
        fv.mul_(self.inv_prior[None, None, :, None])
        fv = _power(fv)
        fv.mul_(torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.095))
        fv = _unit(fv.flatten(2))
        fv[:, 0].mul_(1.25)
        return _unit(fv.flatten(1))

    def local(self, x, q, pooling, dims=8):
        b, length, d = x.shape
        z = x[..., :dims]
        weighted = (q[..., None] * z[:, :, None]).reshape(
            b, length, self.k * dims
        )
        first = torch.matmul(pooling, weighted).reshape(
            b, pooling.shape[0], self.k, dims
        )
        mass = torch.matmul(pooling, q)
        first = (first - mass[..., None] * self.means[:, :dims]) * self.inv_std[:, :dims]
        first.mul_(self.inv_prior[None, None, :, None].sqrt())
        return _unit(_power(first).flatten(2))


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
        self.unsigned = torch.stack((angles.cos(), angles.sin()), 0)
        angles = torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 4)
        self.signed = torch.stack((angles.cos(), angles.sin()), 0)
        self.side = (27, 25, 21)[mode]
        if mode:
            cell_size = 2 if mode == 1 else 3
            axis = torch.arange(32, device=device, dtype=torch.float32)
            centers = torch.arange(
                32 - cell_size + 1, device=device, dtype=torch.float32
            ) + (cell_size - 1) * 0.5
            dist = axis[None] - centers[:, None]
            weights = (1.0 - dist.abs() / cell_size).clamp_min_(0)
            self.cell_matrix = (weights / weights.sum(1, keepdim=True)).contiguous()
            self.cell_size = cell_size
            indices = torch.arange(self.side, device=device)[:, None]
            indices = indices + torch.arange(4, device=device)[None] * cell_size
            self.row_indices = indices.reshape(-1)

    def _gradient(self, x):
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
            gx = 0.48 * gx + 0.52 * dx.mean(-1, keepdim=True)
            gy = 0.48 * gy + 0.52 * dy.mean(-1, keepdim=True)
        mag = (gx.square() + gy.square() + 1e-10).sqrt()
        direction = torch.cat((gx, gy), -1) / mag
        unsigned = (direction @ self.unsigned).square()
        unsigned = unsigned.square().square().square()
        unsigned.div_(unsigned.sum(-1, keepdim=True).clamp_min_(1e-8))
        signed = (direction @ self.signed).clamp_min_(0)
        signed = signed.square().square()
        signed.div_(signed.sum(-1, keepdim=True).clamp_min_(1e-8))
        return torch.cat((unsigned, signed * 0.72), -1) * mag

    def _cells(self, pixel):
        x = pixel.permute(0, 3, 1, 2)
        x = torch.matmul(self.cell_matrix, x)
        x = torch.matmul(x, self.cell_matrix.T)
        x = x.permute(0, 2, 3, 1)
        x = x.index_select(1, self.row_indices)
        x = x.index_select(2, self.row_indices)
        return x.reshape(
            len(x), self.side, 4, self.side, 4, pixel.shape[-1]
        ).permute(0, 1, 3, 2, 4, 5).reshape(
            len(x), self.side, self.side, 16, pixel.shape[-1]
        )

    def raw(self, x):
        opponent = x @ self.opponent
        if self.mode == 0:
            patches = _windows(opponent, 6).reshape(len(x), 27, 27, 36, 3)
            means = patches.mean(3, keepdim=True)
            residual = patches - means
            variance = residual.square().mean((3, 4), keepdim=True)
            residual = residual * torch.rsqrt(variance + 0.00135)
            means = means.squeeze(3)
            color = torch.cat(
                ((means[..., :1] - 0.86) * 4.05, means[..., 1:] * 10.25), -1
            )
            contrast = (variance.squeeze(3) + 0.00022).log() * 0.61
            return torch.cat((residual.flatten(3), color, contrast), -1)
        gradients = self._gradient(x)
        pixel = torch.cat((gradients, opponent, opponent.square()), -1)
        cells = self._cells(pixel)
        hog = cells[..., :16]
        hog = hog / (hog.sum((3, 4), keepdim=True) + 0.025)
        hog = _unit(hog.clamp_min_(0).sqrt_().flatten(3))
        colors = cells[..., 16:19]
        mean = colors.mean(3, keepdim=True)
        var = (cells[..., 19:22].mean(3, keepdim=True) - mean.square()).clamp_min_(0)
        variation = (colors - mean) * torch.rsqrt(
            var.mean(-1, keepdim=True) + 0.0022
        )
        color_weight = 1.0 if self.mode == 1 else 1.28
        variation = variation.flatten(3) * (0.063 * color_weight)
        brightness = (mean[..., 0] - 0.86) * (0.38 * color_weight)
        chroma = mean[..., 1:].squeeze(3) * (0.93 * color_weight)
        contrast = (var.squeeze(3) + 0.00075).log() * 0.047
        return torch.cat((hog, variation, brightness, chroma, contrast), -1)


class _Stage:
    def __init__(
        self, side, dims, components, second_dims, words, grid,
        pooling, supervised_strength, device, level
    ):
        self.side = side
        self.level = level
        self.dims = dims
        self.fisher = _Fisher(components, second_dims, (1.30, 1.42, 1.45)[level])
        self.vocabulary = _Vocabulary(words, (3.65, 3.35, 3.15)[level])
        self.fisher_spatial = _spatial(side, 2, device, True)
        self.hist_spatial = _spatial(side, grid, device, grid == 2)
        self.hist_dims = self.hist_spatial.shape[0] * words
        self.pooling = pooling
        if pooling is not None:
            self.pooled_side = math.isqrt(pooling.shape[0])
            self.projection = _LocalProjection(
                128 if level == 0 else 144, supervised_strength
            )
            self.next_side = self.pooled_side - 2
            self.next_pca = _PCA(
                80 if level == 0 else 80,
                0.65 if level == 0 else 0.62,
                0.065,
            )

    def fit_dictionary(self, sample, generator):
        self.fisher.fit(sample, generator)
        self.vocabulary.fit(sample, generator)
        self.fisher_dims = self.fisher.output_dims * 5

    def local_features(self, x, q=None, words=None):
        if q is None:
            q = self.fisher.posterior(x)
        if words is None:
            words = self.vocabulary.encode(x)
        hist = torch.matmul(self.pooling, words)
        hist = _unit(hist.clamp_min_(0).sqrt_())
        residual = self.fisher.local(x, q, self.pooling, 8)
        return torch.cat((hist, residual * (0.68 if self.level == 0 else 0.55)), -1)

    def next_input(self, pooled):
        z = self.projection.transform(pooled)
        z = z.reshape(len(z), self.pooled_side, self.pooled_side, -1)
        return _windows(z, 3)

    def next_features(self, pooled):
        z = self.next_pca.transform(self.next_input(pooled))
        return z.reshape(len(z), -1, z.shape[-1])

    def encode(self, x):
        q = self.fisher.posterior(x)
        words = self.vocabulary.encode(x)
        fisher = self.fisher.encode(x, q, self.fisher_spatial)
        hist = torch.matmul(self.hist_spatial, words)
        hist = _unit(hist.clamp_min_(0).sqrt_())
        if self.hist_spatial.shape[0] == 5:
            hist[:, 0].mul_(1.22)
        hist = _unit(hist.flatten(1))
        if self.pooling is None:
            return fisher, hist, None
        pooled = self.local_features(x, q, words)
        return fisher, hist, self.next_features(pooled)


class _Pipeline:
    def __init__(self, mode, device, generator, views):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.views = views
        self.descriptor = _Descriptor(mode, device)
        self.base_pca = _PCA(48, (0.81, 0.64, 0.62)[mode], 0.052)
        side = self.descriptor.side
        pool0 = _pool(side, 5, 2, device)
        stage0 = _Stage(
            side, 48, 64, 16, 1536, 3, pool0, 0.46, device, 0
        )
        side = stage0.next_side
        pool1 = _pool(side, 3, 1, device)
        stage1 = _Stage(
            side, 80, 96, 16, 3072, 3, pool1, 0.40, device, 1
        )
        stage2 = _Stage(
            stage1.next_side, 80, 80, 16, 2048, 2, None, 0.0, device, 2
        )
        self.stages = (stage0, stage1, stage2)
        self.sample_batch = 48 if mode == 0 else 56
        self.batch = 12 if mode == 0 else 14

    def _random_images(self, images):
        x = images.float().mul_(1.0 / 255.0)
        flip = torch.rand(
            (len(x), 1, 1, 1), device=self.device, generator=self.generator
        ) < 0.5
        return torch.where(flip, x.flip(2), x)

    def _sample(self, images, transform, count, per_image):
        n = min(len(images), (count + per_image - 1) // per_image)
        permutation = torch.randperm(
            len(images), device=self.device, generator=self.generator
        )[:n]
        output = None
        cursor = 0
        for start in range(0, n, self.sample_batch):
            ids = permutation[start:start + self.sample_batch]
            batch = self._random_images(images[ids])
            z = transform(batch)
            z = z.reshape(len(batch), -1, z.shape[-1])
            indices = torch.randint(
                z.shape[1], (len(batch), per_image),
                device=self.device, generator=self.generator
            )
            selected = z.gather(1, indices[..., None].expand(-1, -1, z.shape[-1]))
            selected = selected.flatten(0, 1)
            if output is None:
                output = torch.empty(
                    (min(count, n * per_image), z.shape[-1]),
                    device=self.device, dtype=torch.float32
                )
            take = min(len(selected), len(output) - cursor)
            output[cursor:cursor + take].copy_(selected[:take])
            cursor += take
        return output

    def _base(self, images):
        raw = self.descriptor.raw(images)
        z = self.base_pca.transform(raw)
        return z.reshape(len(images), -1, z.shape[-1])

    def _at_level(self, images, level):
        z = self._base(images)
        for i in range(level):
            stage = self.stages[i]
            pooled = stage.local_features(z)
            z = stage.next_features(pooled)
        return z

    def _fit_projection(self, images, targets, level):
        stage = self.stages[level]
        n = len(images)
        d = stage.vocabulary.size + stage.fisher.k * 8
        means = torch.empty((n, d), device=self.device, dtype=torch.float32)
        per_image = max(2, min(16, 70000 // max(n, 1)))
        local = torch.empty(
            (min(n * per_image, 80000), d),
            device=self.device, dtype=torch.float32
        )
        permutation = torch.randperm(n, device=self.device, generator=self.generator)
        cursor = 0
        for start in range(0, n, self.sample_batch):
            ids = permutation[start:start + self.sample_batch]
            batch = self._random_images(images[ids])
            x = self._at_level(batch, level)
            pooled = stage.local_features(x)
            means[ids] = pooled.mean(1)
            if cursor < len(local):
                positions = torch.randint(
                    pooled.shape[1], (len(batch), per_image),
                    device=self.device, generator=self.generator
                )
                chosen = pooled.gather(
                    1, positions[..., None].expand(-1, -1, d)
                ).flatten(0, 1)
                take = min(len(chosen), len(local) - cursor)
                local[cursor:cursor + take].copy_(chosen[:take])
                cursor += take
        stage.projection.fit(local, means, targets)
        del local, means

    def fit(self, images, targets):
        raw = self._sample(images, self.descriptor.raw, 168000, 24)
        self.base_pca.fit(raw)
        sample = self.base_pca.transform(raw)
        del raw
        for level, stage in enumerate(self.stages):
            stage.fit_dictionary(sample, self.generator)
            del sample
            if stage.pooling is None:
                break
            self._fit_projection(images, targets, level)

            def next_input(batch, current=stage, current_level=level):
                features = self._at_level(batch, current_level)
                pooled = current.local_features(features)
                return current.next_input(pooled)

            raw = self._sample(images, next_input, 120000, 20)
            stage.next_pca.fit(raw)
            sample = stage.next_pca.transform(raw)
            del raw
        self.hist_dims = [stage.hist_dims for stage in self.stages]
        self.fisher_dims = [stage.fisher_dims for stage in self.stages]
        return self

    def encode(self, images):
        n = len(images)
        x = self._base(self.views.make(images))
        fisher_blocks = []
        hist_blocks = []
        for stage in self.stages:
            fisher, hist, x = stage.encode(x)
            fisher_blocks.append(self.views.combine(fisher, n))
            hist_blocks.append(self.views.combine(hist, n))
        return fisher_blocks, hist_blocks


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.hist_banks = []
        self.hist_means = []
        self.fisher_means = []
        self.primal = []
        self.graph = None

    def _center(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        for start in range(0, n, 512):
            mean.add_(bank[start:start + 512].float().sum(0))
        mean.div_(n)
        for start in range(0, n, 512):
            part = bank[start:start + 512]
            part.copy_(_unit(part.float() - mean))
        return mean

    def _dot(self, x, bank):
        if self.device.type == "cuda":
            return torch.mm(x, bank.T, out_dtype=torch.float32)
        return x @ bank.T

    def _hist_kernel(self, s):
        return s * (0.59 + s * (0.32 + 0.09 * s))

    def _accumulate(self, gram, bank, weight, nonlinear):
        block = 1024 if self.device.type == "cuda" else 256
        for start in range(0, len(bank), block):
            part = bank[start:start + block]
            values = self._dot(part, bank)
            if nonlinear:
                values = self._hist_kernel(values)
            gram[start:start + len(part)].add_(values, alpha=weight)
            del values

    def _compress(self, bank):
        n, d = bank.shape
        data = torch.empty((n, d), dtype=torch.int8, device="cpu")
        scales = torch.empty(n, device=self.device, dtype=torch.float32)
        for start in range(0, n, 512):
            z = bank[start:start + 512].float()
            scale = z.abs().amax(1).clamp_min_(1e-10) / 127.0
            quantized = (z / scale[:, None]).round_().clamp_(-127, 127).to(torch.int8)
            data[start:start + len(z)].copy_(quantized)
            scales[start:start + len(z)].copy_(scale)
        return data, scales

    def _primal_weights(self, compressed, weight):
        data, scales = compressed
        result = torch.zeros(
            (data.shape[1], self.alpha.shape[1]),
            device=self.device, dtype=torch.float32
        )
        for start in range(0, len(data), 1024):
            z = data[start:start + 1024].to(self.device, dtype=torch.float32)
            target = self.alpha[start:start + len(z)]
            target = target * scales[start:start + len(z), None]
            result.addmm_(z.T, target, alpha=weight)
        return result.contiguous()

    def _solve(self, gram, targets):
        gram.diagonal().add_(0.095)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.26)
            factor = torch.linalg.cholesky(gram)
        alpha = torch.cholesky_solve(targets, factor)
        return alpha.contiguous()

    def _fit_pipeline(self, mode, images, targets, gram):
        pipeline = _Pipeline(mode, self.device, self.generator, self.views)
        pipeline.fit(images, targets)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        n = len(images)
        fisher_banks = [
            torch.empty((n, d), device=self.device, dtype=self.storage_dtype)
            for d in pipeline.fisher_dims
        ]
        hist_banks = [
            torch.empty((n, d), device=self.device, dtype=self.storage_dtype)
            for d in pipeline.hist_dims
        ]
        for start in range(0, n, pipeline.batch):
            end = min(n, start + pipeline.batch)
            fisher, hist = pipeline.encode(images[start:end])
            for bank, z in zip(fisher_banks, fisher):
                bank[start:end].copy_(z)
            for bank, z in zip(hist_banks, hist):
                bank[start:end].copy_(z)
            del fisher, hist, z
        fisher_means = []
        hist_means = []
        compressed = []
        for level in range(3):
            bank = fisher_banks[level]
            fisher_means.append(self._center(bank))
            self._accumulate(gram, bank, self.fisher_weights[mode][level], False)
            compressed.append(self._compress(bank))
            fisher_banks[level] = None
            del bank
        for level, bank in enumerate(hist_banks):
            hist_means.append(self._center(bank))
            self._accumulate(gram, bank, self.hist_weights[mode][level], True)
        self.pipelines.append(pipeline)
        self.hist_banks.append(hist_banks)
        self.hist_means.append(hist_means)
        self.fisher_means.append(fisher_means)
        return compressed

    def _scores(self, images):
        scores = self.class_mean[None].expand(len(images), -1).clone()
        kernel = torch.zeros(
            (len(images), self.n), device=self.device, dtype=torch.float32
        )
        for mode, pipeline in enumerate(self.pipelines):
            fisher, hist = pipeline.encode(images)
            for level in range(3):
                z = _unit(fisher[level] - self.fisher_means[mode][level])
                scores.addmm_(z, self.primal[mode][level])
                z = _unit(hist[level] - self.hist_means[mode][level])
                z = z.to(self.storage_dtype)
                sim = self._dot(z, self.hist_banks[mode][level])
                kernel.add_(
                    self._hist_kernel(sim), alpha=self.hist_weights[mode][level]
                )
            del fisher, hist
        scores.addmm_(kernel, self.alpha)
        return scores

    def _capture(self, example):
        self.graph = None
        self.graph_input = example[:1].clone()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self.graph_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.graph_output = self._scores(self.graph_input).argmax(1)
        self.graph = graph
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.graph = None
        self.pipelines = []
        self.hist_banks = []
        self.hist_means = []
        self.fisher_means = []
        self.primal = []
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
        self.storage_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self.views = _Views(self.device)
        self.fisher_weights = (
            (0.038, 0.060, 0.047),
            (0.040, 0.069, 0.052),
            (0.031, 0.055, 0.043),
        )
        self.hist_weights = (
            (0.043, 0.084, 0.057),
            (0.047, 0.099, 0.067),
            (0.036, 0.079, 0.053),
        )
        gram = torch.zeros(
            (self.n, self.n), device=self.device, dtype=torch.float32
        )
        cached = []
        for mode in range(3):
            cached.append(self._fit_pipeline(mode, images, targets, gram))
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        example = images[:1].clone()
        del images, indices
        self.alpha = self._solve(gram, targets)
        del gram, targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        for mode in range(3):
            matrices = []
            for level in range(3):
                matrices.append(
                    self._primal_weights(
                        cached[mode][level], self.fisher_weights[mode][level]
                    )
                )
                cached[mode][level] = None
            self.primal.append(matrices)
        del cached
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize(self.device)
            self._capture(example)
        return self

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
        if self.graph is not None:
            if len(images) == 1:
                self.graph_input.copy_(images)
                self.graph.replay()
                return self.classes[self.graph_output.cpu().numpy()]
            indices = torch.empty(len(images), device=self.device, dtype=torch.long)
            for i in range(len(images)):
                self.graph_input.copy_(images[i:i + 1])
                self.graph.replay()
                indices[i:i + 1].copy_(self.graph_output)
            return self.classes[indices.cpu().numpy()]
        indices = torch.cat(
            [self._scores(images[i:i + 1]).argmax(1) for i in range(len(images))]
        )
        return self.classes[indices.cpu().numpy()]
