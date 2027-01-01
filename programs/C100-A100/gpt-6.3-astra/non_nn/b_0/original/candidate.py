import math
import time
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim, keepdim=True).clamp_min(eps))


def _signed_root(x):
    return x.sign() * x.abs().sqrt()


def _windows(x, size, stride=1):
    b, h, w, c = x.shape
    z = x.unfold(1, size, stride).unfold(2, size, stride)
    return z.permute(0, 1, 2, 4, 5, 3).reshape(
        b, z.shape[1], z.shape[2], size * size * c
    )


def _pooling(side, width, stride, device):
    count = (side - width) // stride + 1
    centers = torch.linspace(
        (width - 1) * 0.5,
        side - 1 - (width - 1) * 0.5,
        count,
        device=device,
    )
    axis = torch.arange(side, device=device, dtype=torch.float32)
    delta = axis[None, :] - centers[:, None]
    weights = torch.exp(-0.5 * (delta / (width * 0.365)).square())
    weights = weights * (delta.abs() <= width * 0.5)
    weights = weights / weights.sum(1, keepdim=True)
    return (
        weights[:, None, :, None] * weights[None, :, None, :]
    ).reshape(count * count, side * side).contiguous()


def _spatial(side, grid, device, global_region=True, sigma=0.53):
    axis = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    distance = (axis[None, :] - centers[:, None]) * grid
    weights = torch.exp(-0.5 * (distance / sigma).square())
    weights = weights / weights.sum(0, keepdim=True)
    p = (
        weights[:, None, :, None] * weights[None, :, None, :]
    ).reshape(grid * grid, side * side)
    if global_region:
        p = torch.cat((torch.ones_like(p[:1]), p), 0)
    return (p / p.sum(1, keepdim=True)).contiguous()


def _cross(a, b):
    if a.dtype == torch.float16:
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.mm(a, b)


class _Views:
    def __init__(self, device, mode):
        self.device = device
        direction = 1.0 if mode % 2 == 0 else -1.0
        if mode in (0, 3):
            specs = [
                (1.0, 0.0, 0.0, 0.32),
                (1.0, -1.0, -direction, 0.12),
                (1.0, 1.0, direction, 0.12),
                (0.855, -1.15, 1.15 * direction, 0.155),
                (0.855, 1.15, -1.15 * direction, 0.155),
                (1.095, 0.0, 0.0, 0.13),
            ]
        elif mode in (1, 4):
            specs = [
                (1.0, 0.0, 0.0, 0.32),
                (1.0, -1.0, 1.0, 0.12),
                (1.0, 1.0, -1.0, 0.12),
                (0.895, -0.85, -0.85, 0.15),
                (0.895, 0.85, 0.85, 0.15),
                (1.12, 0.0, 0.0, 0.14),
            ]
        else:
            specs = [
                (1.0, 0.0, 0.0, 0.32),
                (1.0, -1.0, 0.0, 0.12),
                (1.0, 1.0, 0.0, 0.12),
                (0.83, 0.0, -1.3, 0.15),
                (0.83, 0.0, 1.3, 0.15),
                (1.08, 0.0, 0.0, 0.14),
            ]
        axis = torch.arange(32, device=device, dtype=torch.float32)

        def matrix(scale, offset):
            coords = (axis - 15.5) * scale + 15.5 + offset
            coords = torch.where(coords < 0, -coords, coords)
            coords = torch.where(coords > 31, 62 - coords, coords)
            radius = max(1.0, scale)
            weights = (1.0 - (coords[:, None] - axis[None, :]).abs() / radius)
            weights = weights.clamp_min_(0)
            return weights / weights.sum(1, keepdim=True)

        self.y = torch.stack([matrix(s, y) for s, y, x, w in specs])
        self.x = torch.stack([matrix(s, x) for s, y, x, w in specs])
        self.y = self.y[:, None, :, :].contiguous()
        self.x = self.x[:, None, :, :].transpose(-1, -2).contiguous()
        self.weights = torch.tensor(
            [w * 0.5 for s, y, x, w in specs] * 2,
            device=device,
            dtype=torch.float32,
        )
        self.count = 2 * len(specs)

    def make(self, images):
        b = len(images)
        x = images.float().mul_(1.0 / 255.0)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = torch.matmul(self.y[None], x[:, None])
        x = torch.matmul(x, self.x[None])
        x = torch.cat((x, x.flip(-1)), dim=1)
        return x.permute(0, 1, 3, 4, 2).reshape(b * self.count, 32, 32, 3)

    def combine(self, x, b):
        x = x.reshape(b, self.count, -1)
        return _unit(torch.matmul(self.weights, x))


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
        cov = 0.5 * (cov + cov.T)
        values, vectors = torch.linalg.eigh(cov)
        count = min(self.dims, d)
        values = values[-count:].flip(0).clamp_min_(1e-9)
        vectors = vectors[:, -count:].flip(1)
        scale = (values + values.mean() * self.floor).pow(-0.5 * self.whitening)
        self.matrix = (vectors * scale[None, :]).contiguous()
        self.bias = -(self.mean @ self.matrix)
        self.multiplier = math.sqrt(count)
        return self

    def transform(self, x):
        shape = x.shape
        z = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        z = _unit(z) * self.multiplier
        return z.reshape(*shape[:-1], -1)


def _kmeans(x, k, generator, iterations):
    x = _unit(x)
    n, d = x.shape
    ids = torch.randperm(n, device=x.device, generator=generator)[:k]
    if len(ids) < k:
        ids = torch.randint(n, (k,), device=x.device, generator=generator)
    centers = x[ids].clone()
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=x.device)
        transposed = centers.T.contiguous()
        for start in range(0, n, 16384):
            batch = x[start:start + 16384]
            labels = (batch @ transposed).argmax(1)
            sums.index_add_(0, labels, batch)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=x.dtype))
        replacements = x[
            torch.randint(n, (k,), device=x.device, generator=generator)
        ]
        centers = torch.where(
            (counts > 1)[:, None], _unit(sums), replacements
        )
    return centers.contiguous()


class _Fisher:
    def __init__(self, components, second_dims, temperature, spherical=False):
        self.k = components
        self.second_dims = second_dims
        self.temperature = temperature
        self.spherical = spherical

    def _prepare(self):
        inv = self.variance.reciprocal()
        self.inv_std = inv.sqrt()
        self.inv_prior = self.prior.rsqrt()
        if self.spherical:
            self.logit_matrix = (
                _unit(self.means).T / (math.sqrt(self.d) * self.softness)
            ).contiguous()
            self.logit_bias = 0.20 * self.prior.log()
        else:
            linear = (self.means * inv).T
            quadratic = (-0.5 * inv).T
            offset = self.prior.log() - 0.5 * (
                self.means.square() * inv + self.variance.log()
            ).sum(1)
            self.logit_matrix = (
                torch.cat((linear, quadratic), 0) / self.temperature
            ).contiguous()
            self.logit_bias = offset / self.temperature

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        if not self.spherical:
            z = torch.cat((z, z.square()), 1)
        logits = torch.addmm(self.logit_bias, z, self.logit_matrix)
        return logits.softmax(-1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        n, self.d = x.shape
        self.second_dims = min(self.second_dims, self.d)
        centers = _kmeans(x, self.k, generator, 17)
        self.means = centers * (math.sqrt(self.d) * 0.68)
        global_var = x.var(0, unbiased=False).clamp_min_(0.035)
        self.variance = global_var[None].expand(self.k, -1).clone() * 0.72
        self.prior = torch.full((self.k,), 1.0 / self.k, device=x.device)
        if self.spherical:
            similarities = _unit(x[:16384]) @ centers.T
            top = similarities.topk(6, dim=1).values
            self.softness = float(
                ((top[:, 0] - top[:, 4]).median() / 3.45)
                .clamp(0.018, 0.09).item()
            )
        iterations = 5 if self.spherical else 18
        for iteration in range(iterations):
            self._prepare()
            counts = torch.zeros(self.k, device=x.device)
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
            shrinkage = 0.18 if self.spherical else 0.115
            variance = (1.0 - shrinkage) * variance + shrinkage * global_var[None]
            variance = torch.maximum(variance, 0.085 * global_var[None] + 0.012)
            empty = counts < max(3.0, n / self.k * 0.006)
            replacements = x[
                torch.randint(n, (self.k,), device=x.device, generator=generator)
            ]
            self.means = torch.where(empty[:, None], replacements * 0.72, means)
            self.variance = torch.where(
                empty[:, None], global_var[None] * 0.72, variance
            )
            self.prior = counts + 0.004 * n / self.k
            self.prior.div_(self.prior.sum())
        self._prepare()
        self.output_dims = self.k * (1 + self.d + self.second_dims)
        return self

    def encode(self, x, spatial, q=None):
        b, length, d = x.shape
        if q is None:
            q = self.posterior(x)
        r = spatial.shape[0]
        sd = self.second_dims
        weighted = q.transpose(1, 2)[:, None] * spatial[None, :, None, :]
        weighted = weighted.reshape(b, r * self.k, length)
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
        zero = (mass - self.prior[None, None, :, None]) * 1.25
        fv = torch.cat((zero, first, second * 0.66), -1)
        fv = fv * self.inv_prior[None, None, :, None]
        fv = _signed_root(fv)
        fv = fv * torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.035)
        fv = _unit(fv.flatten(2))
        fv[:, 0].mul_(1.22)
        return _unit(fv.flatten(1))

    def local(self, x, q, pooling, dims=8):
        b, length, d = x.shape
        weighted = q[:, :, :, None] * x[:, :, None, :dims]
        weighted = weighted.reshape(b, length, self.k * dims)
        first = torch.matmul(pooling, weighted).reshape(
            b, pooling.shape[0], self.k, dims
        )
        mass = torch.matmul(pooling, q)
        first = (first - mass[..., None] * self.means[:, :dims])
        first = first * self.inv_std[:, :dims]
        first = first * self.inv_prior[None, None, :, None].sqrt()
        return _unit(_signed_root(first).flatten(2))


class _Vocabulary:
    def __init__(self, count, kernel=False, gamma=5.0):
        self.count = count
        self.kernel = kernel
        self.gamma = gamma

    def fit(self, x, generator):
        x = _unit(x.reshape(-1, x.shape[-1]))
        centers = _kmeans(x, self.count, generator, 21)
        sample = x[:min(16384, len(x))]
        top = (sample @ centers.T).topk(10, 1).values
        gap = (top[:, 0] - top[:, 7]).median()
        self.temperature = float((gap / 3.45).clamp(0.012, 0.085).item())
        self.centers = centers.T.contiguous()
        self.word_matrix = (self.centers / self.temperature).contiguous()
        if self.kernel:
            gram = ((centers @ centers.T - 1.0) * self.gamma).exp_()
            gram = 0.5 * (gram + gram.T)
            values, vectors = torch.linalg.eigh(gram)
            keep = min(448, self.count)
            values = values[-keep:].clamp_min_(0.0)
            vectors = vectors[:, -keep:]
            self.inverse_root = (
                vectors * (values + 0.022).rsqrt()[None]
            ).contiguous()
        return self

    def words(self, x):
        return (_unit(x) @ self.word_matrix).softmax(-1)

    def pooled_kernel(self, x, pooling):
        x = _unit(x)
        kernels = x @ self.centers
        kernels.sub_(1.0).mul_(self.gamma).exp_()
        pooled = torch.matmul(pooling, kernels)
        return _unit(pooled @ self.inverse_root)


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
        angles = torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 8)
        self.directions = torch.stack((angles.cos(), angles.sin()), 0)
        signed = torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 4)
        self.signed_directions = torch.stack((signed.cos(), signed.sin()), 0)
        specifications = {
            0: (27, 5, 2),
            1: (13, 3, 1),
            2: (12, 3, 1),
            3: (29, 5, 2),
            4: (26, 6, 2),
            5: (14, 3, 1),
        }
        self.side, self.pool_width, self.pool_stride = specifications[mode]

    def _pixels(self, x, opponent):
        size = {0: 6, 3: 4, 4: 7}[self.mode]
        patches = _windows(opponent, size)
        patches = patches.reshape(
            len(x), self.side, self.side, size * size, 3
        )
        means = patches.mean(3, keepdim=True)
        residual = patches - means
        variance = residual.square().mean((3, 4), keepdim=True)
        if self.mode == 3:
            channel_var = residual.square().mean(3, keepdim=True)
            residual = residual * torch.rsqrt(
                0.65 * variance + 0.35 * channel_var + 0.0015
            )
            color_scale = 1.3
        elif self.mode == 4:
            channel_var = residual.square().mean(3, keepdim=True)
            residual = residual * torch.rsqrt(
                0.48 * variance + 0.52 * channel_var + 0.0019
            )
            color_scale = 2.35
        else:
            residual = residual * torch.rsqrt(variance + 0.0014)
            color_scale = 2.0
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
            (residual.flatten(3), mean_color * color_scale, contrast), -1
        )

    def raw(self, x):
        opponent = x @ self.opponent
        if self.mode in (0, 3, 4):
            return self._pixels(x, opponent)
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
        elif self.mode == 5:
            gx = 0.78 * gx + 0.22 * dx.mean(-1, keepdim=True)
            gy = 0.78 * gy + 0.22 * dy.mean(-1, keepdim=True)
        magnitude = (gx.square() + gy.square() + 1e-10).sqrt()
        direction = torch.cat((gx, gy), -1) / magnitude
        unsigned = (direction @ self.directions).square()
        unsigned = unsigned.square().square().square()
        unsigned = unsigned / unsigned.sum(-1, keepdim=True).clamp_min(1e-8)
        signed = (direction @ self.signed_directions).clamp_min_(0)
        signed = signed.square().square()
        signed = signed / signed.sum(-1, keepdim=True).clamp_min(1e-8)
        grad = torch.cat((unsigned, signed * 0.65), -1) * magnitude
        pixel = torch.cat((grad, opponent, opponent.square()), -1)
        if self.mode == 2:
            cells = pixel.unfold(1, 4, 2).unfold(2, 4, 2).mean((-1, -2))
            size = 4
        else:
            cells = pixel.reshape(len(x), 16, 2, 16, 2, 22).mean((2, 4))
            size = 3 if self.mode == 5 else 4
        patches = _windows(cells, size)
        patches = patches.reshape(len(x), self.side, self.side, size * size, 22)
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
        variation = variation.flatten(3) * (0.085 if self.mode == 5 else 0.069)
        brightness = (mean[..., 0] - 0.86) * 0.42
        chroma = mean[..., 1:].squeeze(3) * 0.90
        contrast = (variance.squeeze(3) + 0.0008).log() * 0.047
        if self.mode == 2:
            variation = variation * 1.25
            brightness = brightness * 1.30
            chroma = chroma * 1.30
        return torch.cat((hog, variation, brightness, chroma, contrast), -1)


class _Pipeline:
    def __init__(self, mode, device, generator):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.kernel = mode >= 3
        self.descriptor = _Descriptor(mode, device)
        self.views = _Views(device, mode)
        self.base_side = self.descriptor.side
        self.pool0 = _pooling(
            self.base_side,
            self.descriptor.pool_width,
            self.descriptor.pool_stride,
            device,
        )
        self.pool0_side = math.isqrt(self.pool0.shape[0])
        self.mid_side = self.pool0_side - 2
        self.pool1 = _pooling(self.mid_side, 3, 1, device)
        self.pool1_side = math.isqrt(self.pool1.shape[0])
        self.top_side = self.pool1_side - 2
        self.spatial = [
            _spatial(s, 2, device, True, 0.515)
            for s in (self.base_side, self.mid_side, self.top_side)
        ]
        self.hist_spatial = [
            _spatial(self.base_side, 3, device, False, 0.49),
            _spatial(self.mid_side, 3, device, False, 0.51),
            _spatial(self.top_side, 2, device, True, 0.54),
        ]
        base_dims = 40 if mode in (0, 3) else 48
        whitening = {0: 0.78, 1: 0.60, 2: 0.60, 3: 0.88, 4: 0.80, 5: 0.68}
        self.pca0 = _PCA(base_dims, whitening[mode], 0.052)
        self.pca_pool0 = _PCA(104 if self.kernel else 80, 0.58, 0.045)
        self.pca1 = _PCA(80, 0.67, 0.05)
        self.pca_pool1 = _PCA(96, 0.58, 0.05)
        self.pca2 = _PCA(80, 0.64, 0.055)
        self.f0 = _Fisher(64, 24, 1.26, self.kernel)
        self.f1 = _Fisher(128, 24, 1.26, self.kernel)
        self.f2 = _Fisher(96, 16, 1.24, self.kernel)
        self.v0 = _Vocabulary(768, self.kernel, 5.3 if mode == 3 else 4.7)
        self.v1 = _Vocabulary(1280, self.kernel, 4.35)
        self.v2 = _Vocabulary(1536)
        self.sample_batch = 40 if self.base_side > 20 else 80
        self.batch = 6 if self.base_side > 20 else 12
        if device.type != "cuda":
            self.batch = 1
            self.sample_batch = 12
        if mode in (0, 1, 2):
            self.linear_fractions = (0.245, 0.445, 0.310)
            self.hist_fractions = (0.245, 0.425, 0.330)
        else:
            self.linear_fractions = (0.205, 0.455, 0.340)
            self.hist_fractions = (0.205, 0.435, 0.360)
        self.hist_dims = (768 * 9, 1280 * 9, 1536 * 5)
        self.hist_dim = sum(self.hist_dims)

    def _sample(self, images, transform, count, per_image):
        n = min(len(images), (count + per_image - 1) // per_image)
        ids = torch.randperm(
            len(images), device=self.device, generator=self.generator
        )[:n]
        result = []
        for start in range(0, n, self.sample_batch):
            batch = images[ids[start:start + self.sample_batch]]
            flip = torch.rand(
                len(batch), 1, 1, 1, device=self.device, generator=self.generator
            ) < 0.5
            batch = torch.where(flip, batch.flip(2), batch)
            batch = batch.float().mul_(1.0 / 255.0)
            z = transform(batch)
            z = z.reshape(len(batch), -1, z.shape[-1])
            positions = torch.randint(
                z.shape[1],
                (len(batch), per_image),
                device=self.device,
                generator=self.generator,
            )
            selected = z.gather(
                1, positions[..., None].expand(-1, -1, z.shape[-1])
            )
            result.append(selected.flatten(0, 1).contiguous())
        return torch.cat(result, 0)[:count]

    def _base(self, images):
        z = self.pca0.transform(self.descriptor.raw(images))
        return z.reshape(len(images), -1, z.shape[-1])

    def _pool(self, x, q, words, pooling, fisher, vocabulary):
        histogram = torch.matmul(pooling, words)
        histogram = _unit(histogram.clamp_min_(0).sqrt_())
        if self.kernel:
            kernel = vocabulary.pooled_kernel(x, pooling)
            return torch.cat((kernel, histogram * 0.59), -1)
        local = fisher.local(x, q, pooling, 8)
        return torch.cat((histogram, local * 0.80), -1)

    def _pooled0(self, images):
        x = self._base(images)
        q = None if self.kernel else self.f0.posterior(x)
        words = self.v0.words(x)
        return self._pool(x, q, words, self.pool0, self.f0, self.v0)

    def _window_input(self, pooled, pca, side):
        z = pca.transform(pooled)
        z = z.reshape(len(z), side, side, -1)
        return _windows(z, 3)

    def _input1(self, images):
        return self._window_input(
            self._pooled0(images), self.pca_pool0, self.pool0_side
        )

    def _middle(self, images):
        z = self.pca1.transform(self._input1(images))
        return z.reshape(len(images), -1, z.shape[-1])

    def _pooled1(self, images):
        x = self._middle(images)
        q = None if self.kernel else self.f1.posterior(x)
        words = self.v1.words(x)
        return self._pool(x, q, words, self.pool1, self.f1, self.v1)

    def _input2(self, images):
        return self._window_input(
            self._pooled1(images), self.pca_pool1, self.pool1_side
        )

    def fit(self, images):
        sample_size = min(152000, max(4096, len(images) * 24))
        raw = self._sample(images, self.descriptor.raw, sample_size, 24)
        self.pca0.fit(raw)
        base = self.pca0.transform(raw)
        del raw
        self.f0.fit(base, self.generator)
        self.v0.fit(base, self.generator)
        del base
        pooled = self._sample(images, self._pooled0, min(112000, sample_size), 20)
        self.pca_pool0.fit(pooled)
        del pooled
        middle = self._sample(images, self._input1, min(144000, sample_size), 22)
        self.pca1.fit(middle)
        middle = self.pca1.transform(middle)
        self.f1.fit(middle, self.generator)
        self.v1.fit(middle, self.generator)
        del middle
        pooled = self._sample(images, self._pooled1, min(96000, sample_size), 16)
        self.pca_pool1.fit(pooled)
        del pooled
        top = self._sample(images, self._input2, min(128000, sample_size), 16)
        self.pca2.fit(top)
        top = self.pca2.transform(top)
        self.f2.fit(top, self.generator)
        self.v2.fit(top, self.generator)
        del top
        self.linear_dims = (
            5 * self.f0.output_dims,
            5 * self.f1.output_dims,
            5 * self.f2.output_dims,
        )
        return self

    def _hist(self, words, level):
        h = torch.matmul(self.hist_spatial[level], words)
        h = _unit(h.clamp_min_(0).sqrt_())
        if level == 2:
            h[:, 0].mul_(1.22)
        return _unit(h.flatten(1))

    def encode(self, images, need_hist=True):
        b = len(images)
        views = self.views.make(images)
        base = self._base(views)
        del views
        q = self.f0.posterior(base)
        fv0 = self.views.combine(self.f0.encode(base, self.spatial[0], q), b)
        words = self.v0.words(base)
        if need_hist:
            h0 = self.views.combine(self._hist(words, 0), b)
        pooled = self._pool(base, q, words, self.pool0, self.f0, self.v0)
        del base, q, words

        middle = self._window_input(pooled, self.pca_pool0, self.pool0_side)
        del pooled
        middle = self.pca1.transform(middle)
        middle = middle.reshape(b * self.views.count, -1, middle.shape[-1])
        q = self.f1.posterior(middle)
        fv1 = self.views.combine(self.f1.encode(middle, self.spatial[1], q), b)
        words = self.v1.words(middle)
        if need_hist:
            h1 = self.views.combine(self._hist(words, 1), b)
        pooled = self._pool(middle, q, words, self.pool1, self.f1, self.v1)
        del middle, q, words

        top = self._window_input(pooled, self.pca_pool1, self.pool1_side)
        del pooled
        top = self.pca2.transform(top)
        top = top.reshape(b * self.views.count, -1, top.shape[-1])
        fv2 = self.views.combine(self.f2.encode(top, self.spatial[2]), b)
        if need_hist:
            h2 = self.views.combine(self._hist(self.v2.words(top), 2), b)
            return (fv0, fv1, fv2), (h0, h1, h2)
        return (fv0, fv1, fv2), None


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.hist_banks = []
        self.graph = None

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _clear(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _center(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        for start in range(0, n, 512):
            mean.add_(bank[start:start + 512].float().sum(0))
        mean.div_(n)
        for start in range(0, n, 384):
            block = bank[start:start + 384]
            block.copy_(_unit(block.float() - mean))
        return mean

    def _add_linear(self, gram, bank, weight):
        n = len(bank)
        block = 1024 if self.device.type == "cuda" else 128
        for start in range(0, n, block):
            end = min(n, start + block)
            values = _cross(bank[start:end], bank.T)
            gram[start:end].add_(values, alpha=weight)
            del values

    def _hist_kernel(self, x):
        return x * (0.36 + x * (0.235 + 0.065 * x))

    def _add_hist(self, gram, bank, weight):
        n = len(bank)
        block = 1024 if self.device.type == "cuda" else 128
        for start in range(0, n, block):
            end = min(n, start + block)
            values = _cross(bank[start:end], bank.T)
            gram[start:end].add_(self._hist_kernel(values), alpha=weight)
            del values

    def _build_bank(self, pipeline, images, gram, weight):
        n = self.n
        linear = [
            torch.empty((n, d), device=self.device, dtype=self.storage_dtype)
            for d in pipeline.linear_dims
        ]
        hist = torch.empty(
            (n, pipeline.hist_dim), device=self.device, dtype=self.storage_dtype
        )
        for start in range(0, n, pipeline.batch):
            end = min(n, start + pipeline.batch)
            features, histograms = pipeline.encode(images[start:end])
            for bank, feature in zip(linear, features):
                bank[start:end].copy_(feature)
            hist[start:end].copy_(torch.cat(histograms, -1))
            del features, histograms, feature, bank

        pipeline.linear_means = []
        for bank, fraction in zip(linear, pipeline.linear_fractions):
            pipeline.linear_means.append(self._center(bank))
            self._add_linear(gram, bank, weight * 0.64 * fraction)
        del bank, linear
        self._clear()

        pipeline.hist_means = []
        offset = 0
        for d, fraction in zip(pipeline.hist_dims, pipeline.hist_fractions):
            bank = hist[:, offset:offset + d]
            pipeline.hist_means.append(self._center(bank))
            bank.mul_(math.sqrt(fraction))
            offset += d
        del bank
        self._add_hist(gram, hist, weight)
        return hist

    def _solve(self, gram, targets, total_weight):
        gram.div_(total_weight)
        gram.diagonal().add_(0.145)
        self._clear()
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            self._clear()
            gram.diagonal().add_(0.35)
            factor = torch.linalg.cholesky(gram)
        y = torch.linalg.solve_triangular(factor, targets, upper=False)
        alpha = torch.linalg.solve_triangular(factor.T, y, upper=True)
        del factor, y
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        return alpha.contiguous()

    def _make_primal(self, pipeline, images, weight):
        dimensions = pipeline.linear_dims
        classes = len(self.classes)
        matrices = [
            torch.zeros((d, classes), device=self.device, dtype=torch.float32)
            for d in dimensions
        ]
        chunk = pipeline.batch * 48
        chunk = min(chunk, self.n)
        buffers = [
            torch.empty(
                (chunk, d), device=self.device, dtype=self.storage_dtype
            )
            for d in dimensions
        ]
        for start in range(0, self.n, chunk):
            end = min(self.n, start + chunk)
            for pos in range(start, end, pipeline.batch):
                stop = min(end, pos + pipeline.batch)
                features, _ = pipeline.encode(images[pos:stop], need_hist=False)
                for buffer, feature, mean in zip(
                    buffers, features, pipeline.linear_means
                ):
                    buffer[pos - start:stop - start].copy_(_unit(feature - mean))
                del features, feature
            coefficients = self.alpha[start:end].to(self.storage_dtype)
            for matrix, buffer in zip(matrices, buffers):
                matrix.add_(_cross(buffer[:end - start].T, coefficients))
            del coefficients
        pipeline.primal = []
        for matrix, fraction in zip(matrices, pipeline.linear_fractions):
            matrix.mul_(weight * 0.64 * fraction)
            pipeline.primal.append(matrix.contiguous())
        del buffers, matrices

    def _can_add(self, mode):
        if self.device.type != "cuda":
            return True
        free, total = torch.cuda.mem_get_info()
        reserve = max(4 * 1024 ** 3, int(total * 0.10))
        available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        linear_dims = (23360 + 67200 + 46560)
        hist_dims = 26112
        needed = self.n * (linear_dims + hist_dims) * 2
        needed += 2300 * 1024 ** 2
        solve_needed = self.n * self.n * 4 + self.n * hist_dims * 2
        solve_needed += 1900 * 1024 ** 2
        return available - max(needed, solve_needed) >= reserve

    def _prepare_graph(self):
        if self.device.type != "cuda":
            return
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self.graph_input)
        torch.cuda.current_stream().wait_stream(stream)
        self._sync()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.graph_output = self._scores(self.graph_input).argmax(1)
        self._sync()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        start_time = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.storage_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.n = len(labels)
        self.pipelines = []
        self.hist_banks = []
        self.branch_weights = []
        self.graph = None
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
        gram = torch.zeros(
            (self.n, self.n), device=self.device, dtype=torch.float32
        )
        specifications = [
            (0, 1.04),
            (1, 1.14),
            (3, 1.09),
            (2, 0.92),
            (4, 1.04),
            (5, 1.02),
        ]
        elapsed_branches = []
        for mode, weight in specifications:
            self._sync()
            self._clear()
            if self.pipelines:
                elapsed = time.monotonic() - start_time
                estimate = max(elapsed_branches)
                if mode in (1, 2, 5):
                    estimate *= 0.85
                if 1.95 * (elapsed + estimate) + 230.0 > 4120.0:
                    break
                if not self._can_add(mode):
                    break
            branch_start = time.monotonic()
            pipeline = _Pipeline(mode, self.device, self.generator)
            pipeline.fit(images)
            self._clear()
            hist = self._build_bank(pipeline, images, gram, weight)
            self.pipelines.append(pipeline)
            self.hist_banks.append(hist)
            self.branch_weights.append(weight)
            del hist, pipeline
            self._sync()
            elapsed_branches.append(time.monotonic() - branch_start)
            self._clear()

        total_weight = sum(self.branch_weights)
        self.branch_weights = [w / total_weight for w in self.branch_weights]
        self.alpha = self._solve(gram, targets, total_weight)
        del gram, targets, indices
        self._clear()

        for pipeline, weight in zip(self.pipelines, self.branch_weights):
            self._make_primal(pipeline, images, weight)
            self._sync()
            self._clear()

        del images
        self._clear()
        self._prepare_graph()
        self._sync()
        return self

    def _scores(self, images):
        b = len(images)
        scores = self.class_mean[None].expand(b, -1).clone()
        kernel = torch.zeros(
            (b, self.n), device=self.device, dtype=torch.float32
        )
        for pipeline, bank, weight in zip(
            self.pipelines, self.hist_banks, self.branch_weights
        ):
            features, histograms = pipeline.encode(images)
            for feature, mean, matrix in zip(
                features, pipeline.linear_means, pipeline.primal
            ):
                z = _unit(feature - mean)
                scores.addmm_(z, matrix)
            hist = torch.cat(
                [
                    _unit(h - mean) * math.sqrt(fraction)
                    for h, mean, fraction in zip(
                        histograms, pipeline.hist_means, pipeline.hist_fractions
                    )
                ],
                -1,
            ).to(self.storage_dtype)
            similarities = _cross(hist, bank.T)
            kernel.add_(self._hist_kernel(similarities), alpha=weight)
            del features, histograms, hist, similarities
        scores.addmm_(kernel, self.alpha)
        return scores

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
            indices = torch.empty(
                len(images), device=self.device, dtype=torch.long
            )
            for i in range(len(images)):
                self.graph_input.copy_(images[i:i + 1])
                self.graph.replay()
                indices[i:i + 1].copy_(self.graph_output)
            return self.classes[indices.cpu().numpy()]
        results = [
            self._scores(images[i:i + 1]).argmax(1)
            for i in range(len(images))
        ]
        return self.classes[torch.cat(results).cpu().numpy()]
