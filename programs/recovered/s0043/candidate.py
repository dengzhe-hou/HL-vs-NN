import math
import numpy as np
import torch


def _normalize(x, dim=-1, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min(eps))


def _power(x):
    return x.sign() * x.abs().sqrt()


def _windows(x, size, stride=1, dilation=1):
    b, h, w, c = x.shape
    width = (size - 1) * dilation + 1
    z = x.unfold(1, width, stride).unfold(2, width, stride)
    if dilation != 1:
        z = z[..., ::dilation, ::dilation]
    return z.permute(0, 1, 2, 4, 5, 3).reshape(
        b, z.shape[1], z.shape[2], size * size * c
    )


def _pool_matrix(side, width, stride, device):
    centers = torch.arange(
        0, side - width + 1, stride, device=device, dtype=torch.float32
    ) + (width - 1) * 0.5
    coords = torch.arange(side, device=device, dtype=torch.float32)
    delta = coords[None, :] - centers[:, None]
    weights = torch.exp(-0.5 * (delta / (width * 0.38)) ** 2)
    weights.mul_(delta.abs() <= (width - 1) * 0.5)
    weights.div_(weights.sum(1, keepdim=True))
    return torch.einsum("ai,bj->abij", weights, weights).reshape(
        centers.numel() ** 2, side ** 2
    ).contiguous()


def _spatial_matrix(side, grid, device, global_region=False, sigma=0.53):
    axis = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    distance = (axis[None, :] - centers[:, None]) * grid
    w = torch.exp(-0.5 * (distance / sigma) ** 2)
    w.div_(w.sum(0, keepdim=True))
    p = torch.einsum("ai,bj->abij", w, w).reshape(grid * grid, side * side)
    if global_region:
        p = torch.cat((torch.ones_like(p[:1]), p), 0)
    return (p / p.sum(1, keepdim=True)).contiguous()


class _PCA:
    def __init__(self, dims, whitening, floor):
        self.dims = dims
        self.whitening = whitening
        self.floor = floor

    def fit(self, x):
        x = x.reshape(-1, x.shape[-1])
        mean = x.mean(0)
        d = x.shape[1]
        cov = torch.zeros((d, d), device=x.device, dtype=torch.float32)
        for start in range(0, len(x), 8192):
            z = x[start:start + 8192] - mean
            cov.addmm_(z.T, z)
        cov.div_(max(1, len(x) - 1))
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0)[:self.dims].clamp_min(1e-10)
        vectors = vectors.flip(1)[:, :self.dims]
        scale = (values + values.mean() * self.floor).pow(
            -0.5 * self.whitening
        )
        self.matrix = (vectors * scale[None, :]).contiguous()
        self.bias = -(mean @ self.matrix)
        self.multiplier = math.sqrt(self.matrix.shape[1])
        return self

    def transform(self, x):
        shape = x.shape
        z = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        z = _normalize(z) * self.multiplier
        return z.reshape(*shape[:-1], -1)


def _spherical_kmeans(x, k, generator, iterations):
    x = _normalize(x)
    n = len(x)
    device = x.device
    k = min(k, n)
    indices = torch.randperm(n, device=device, generator=generator)[:k]
    centers = x[indices].contiguous()
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device)
        matrix = centers.T.contiguous()
        for start in range(0, n, 8192):
            batch = x[start:start + 8192]
            labels = (batch @ matrix).argmax(1)
            sums.index_add_(0, labels, batch)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=x.dtype))
        replacement = x[
            torch.randint(n, (k,), device=device, generator=generator)
        ]
        centers = torch.where(
            (counts > 0)[:, None], _normalize(sums), replacement
        )
    return centers.contiguous()


class _Vocabulary:
    def __init__(self, size, sharpness):
        self.size = size
        self.sharpness = sharpness

    def fit(self, x, generator):
        x = _normalize(x)
        centers = _spherical_kmeans(x, self.size, generator, 24)
        self.size = len(centers)
        sample = x[:min(24576, len(x))]
        k = min(10, self.size)
        nearest = (sample @ centers.T).topk(k, dim=1).values
        gap = (nearest[:, 0] - nearest[:, min(7, k - 1)]).median()
        temperature = (gap / self.sharpness).clamp(0.012, 0.085)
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
        linear = (self.means * inv).T
        quadratic = (-0.5 * inv).T
        self.logit_matrix = (
            torch.cat((linear, quadratic), 0) / self.temperature
        ).contiguous()
        self.logit_bias = (
            self.prior.log()
            - 0.5 * (self.means.square() * inv + self.variance.log()).sum(1)
        ) / self.temperature
        self.inv_std = inv.sqrt()
        self.inv_prior = self.prior.rsqrt()
        self.local_scale = self.inv_prior.sqrt()

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        xx = torch.cat((z, z.square()), 1)
        logits = torch.addmm(self.logit_bias, xx, self.logit_matrix)
        return logits.softmax(-1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        n, self.d = x.shape
        self.k = min(self.k, n)
        self.second_dims = min(self.d, self.second_dims)
        device = x.device
        centers = _spherical_kmeans(x, self.k, generator, 17)
        self.means = centers * (math.sqrt(self.d) * 0.68)
        global_var = x.var(0, unbiased=False).clamp_min(0.03)
        self.variance = global_var[None, :].expand(self.k, -1).clone() * 0.70
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)
        for iteration in range(21):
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
            variance = 0.88 * variance + 0.12 * global_var[None, :]
            variance = torch.maximum(
                variance, global_var[None, :] * 0.095 + 0.012
            )
            empty = counts < max(3.0, n / self.k * 0.007)
            replacements = x[
                torch.randint(n, (self.k,), device=device, generator=generator)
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

    def encode(self, x, spatial, q):
        b, length, d = x.shape
        regions = spatial.shape[0]
        weighted = q.transpose(1, 2)[:, None] * spatial[None, :, None, :]
        weighted = weighted.reshape(b, regions * self.k, length)
        sd = self.second_dims
        moments = torch.cat((x, x[:, :, :sd].square()), 2)
        stats = torch.bmm(weighted, moments).reshape(
            b, regions, self.k, d + sd
        )
        mass = weighted.sum(2).reshape(b, regions, self.k, 1)
        first_raw = stats[..., :d]
        first = (first_raw - mass * self.means) * self.inv_std
        second = (
            stats[..., d:]
            - 2.0 * first_raw[..., :sd] * self.means[:, :sd]
            + mass * self.means[:, :sd].square()
        ) / self.variance[:, :sd] - mass
        zero = (mass - self.prior[None, None, :, None]) * 1.5
        fv = torch.cat((zero, first, second * 0.7071067811865476), -1)
        fv.mul_(self.inv_prior[None, None, :, None])
        fv = _power(fv)
        fv.mul_(torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.025))
        fv = _normalize(fv.flatten(2))
        fv[:, 0].mul_(1.28)
        return _normalize(fv.flatten(1))

    def local_statistics(self, x, q, pooling, dims):
        b, length, d = x.shape
        dims = min(dims, d)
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
        first.mul_(self.local_scale[None, None, :, None])
        return _normalize(_power(first).flatten(2))


class _Descriptor:
    def __init__(self, mode, device):
        self.mode = mode
        self.opponent = torch.tensor(
            [
                [0.5773502692, 0.7071067812, 0.4082482905],
                [0.5773502692, -0.7071067812, 0.4082482905],
                [0.5773502692, 0.0, -0.8164965809],
            ],
            device=device,
            dtype=torch.float32,
        )
        a = torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 8)
        self.directions = torch.stack((a.cos(), a.sin()), 0)
        a = a * 2
        self.signed_directions = torch.stack((a.cos(), a.sin()), 0)
        self.side = (27, 13, 12, 29, 27)[mode]
        self.pool_width = (5, 3, 3, 5, 5)[mode]
        self.pool_stride = (2, 1, 1, 2, 2)[mode]

    def _raw_patches(self, opponent):
        size = 6 if self.mode == 0 else 4
        p = _windows(opponent, size)
        p = p.reshape(len(p), self.side, self.side, size * size, 3)
        means = p.mean(3, keepdim=True)
        residual = p - means
        variance = residual.square().mean((3, 4), keepdim=True)
        if self.mode == 0:
            residual.mul_(torch.rsqrt(variance + 0.0014))
            color_scale = 2.0
        else:
            channel_variance = residual.square().mean(3, keepdim=True)
            residual.mul_(
                torch.rsqrt(0.65 * variance + 0.35 * channel_variance + 0.001)
            )
            color_scale = 1.25
        color = means.squeeze(3)
        color = torch.cat(
            ((color[..., :1] - 0.86) * 2.2, color[..., 1:] * 5.5), -1
        )
        contrast = (variance.squeeze(3) + 0.0002).log() * 0.46
        return torch.cat(
            (residual.flatten(3), color * color_scale, contrast), -1
        )

    def raw(self, images):
        x = images.float().mul_(1.0 / 255.0)
        opponent = x @ self.opponent
        if self.mode in (0, 3):
            return self._raw_patches(opponent)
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
        elif self.mode == 4:
            gx = 0.25 * gx + 0.75 * dx.mean(-1, keepdim=True)
            gy = 0.25 * gy + 0.75 * dy.mean(-1, keepdim=True)
        magnitude = (gx.square() + gy.square() + 1e-10).sqrt()
        direction = torch.cat((gx, gy), -1) / magnitude
        unsigned = (direction @ self.directions).square()
        unsigned = unsigned.square().square().square()
        unsigned.div_(unsigned.sum(-1, keepdim=True).clamp_min(1e-8))
        signed = (direction @ self.signed_directions).clamp_min_(0)
        signed = signed.square().square()
        signed.div_(signed.sum(-1, keepdim=True).clamp_min(1e-8))
        signed_scale = 0.85 if self.mode == 4 else 0.65
        orientation = torch.cat((unsigned, signed * signed_scale), -1)
        orientation.mul_(magnitude)
        pixel = torch.cat((orientation, opponent, opponent.square()), -1)
        if self.mode == 1:
            cells = pixel.reshape(len(x), 16, 2, 16, 2, 22).mean((2, 4))
            patches = _windows(cells, 4)
            count = 16
        elif self.mode == 2:
            cells = pixel.unfold(1, 4, 2).unfold(2, 4, 2).mean((-1, -2))
            patches = _windows(cells, 4)
            count = 16
        else:
            cells = pixel.unfold(1, 2, 1).unfold(2, 2, 1).mean((-1, -2))
            patches = _windows(cells, 3, dilation=2)
            count = 9
        patches = patches.reshape(len(x), self.side, self.side, count, 22)
        hog = patches[..., :16]
        hog = hog / (hog.sum((3, 4), keepdim=True) + 0.035)
        hog = _normalize(hog.clamp_min_(0).sqrt_().flatten(3))
        color = patches[..., 16:19]
        mean = color.mean(3, keepdim=True)
        variance = (
            patches[..., 19:22].mean(3, keepdim=True) - mean.square()
        ).clamp_min_(0)
        variation = (color - mean) * torch.rsqrt(
            variance.mean(-1, keepdim=True) + 0.0025
        )
        variation = variation.flatten(3) * (0.069 * math.sqrt(16.0 / count))
        brightness = (mean[..., 0] - 0.86) * 0.42
        chroma = mean[..., 1:].squeeze(3) * 0.9
        contrast = (variance.squeeze(3) + 0.0008).log() * 0.047
        if self.mode == 2:
            variation = variation * 1.25
            brightness = brightness * 1.3
            chroma = chroma * 1.3
        elif self.mode == 4:
            variation = variation * 0.78
            brightness = brightness * 0.7
            chroma = chroma * 0.8
        return torch.cat(
            (hog, variation, brightness, chroma, contrast), -1
        )


class _Level:
    def __init__(
        self, side, components, second_dims, words, temperature,
        sharpness, device, pool_width=None, pool_stride=None
    ):
        self.side = side
        self.fisher = _Fisher(components, second_dims, temperature)
        self.vocabulary = _Vocabulary(words, sharpness)
        self.spatial = _spatial_matrix(side, 2, device, True)
        self.hist_spatial = _spatial_matrix(side, 3, device, False, 0.49)
        self.pooling = None
        if pool_width is not None:
            self.pooling = _pool_matrix(side, pool_width, pool_stride, device)
            self.pooled_side = math.isqrt(self.pooling.shape[0])

    def fit(self, x, generator):
        self.fisher.fit(x, generator)
        self.vocabulary.fit(x, generator)
        return self

    def pool(self, x, q, words, residual_dims, residual_weight):
        hist = torch.matmul(self.pooling, words)
        hist = _normalize(hist.clamp_min_(0).sqrt_())
        first = self.fisher.local_statistics(
            x, q, self.pooling, residual_dims
        )
        return torch.cat((hist, first * residual_weight), -1)

    def histogram(self, words):
        hist = torch.matmul(self.hist_spatial, words)
        hist = _normalize(hist.clamp_min_(0).sqrt_())
        return _normalize(hist.flatten(1))


class _Pipeline:
    def __init__(self, mode, device, generator):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.descriptor = _Descriptor(mode, device)
        dense = mode in (0, 3, 4)
        base_dims = (40, 48, 48, 36, 40)[mode]
        whitening = (0.78, 0.61, 0.57, 0.83, 0.69)[mode]
        self.base_pca = _PCA(base_dims, whitening, 0.055)
        self.level0 = _Level(
            self.descriptor.side, 64, min(base_dims, 40), 1024,
            1.32, 3.65, device,
            self.descriptor.pool_width, self.descriptor.pool_stride
        )
        self.pool_pca0 = _PCA(88, 0.57, 0.045)
        self.upper_pca = _PCA(64, 0.65, 0.055)
        self.level1 = _Level(
            self.level0.pooled_side - 2, 96, 24, 1536,
            1.38, 3.85, device, 3, 1
        )
        self.pool_pca1 = _PCA(96, 0.53, 0.055)
        self.top_pca = _PCA(64, 0.61, 0.065)
        self.level2 = _Level(
            self.level1.pooled_side - 2, 96, 16, 1280,
            1.42, 3.65, device
        )
        self.sample_batch = 40 if dense else 80
        self.batch = 32 if dense else 64

    def _sample(self, images, transform, count, per_image):
        n = min(len(images), (count + per_image - 1) // per_image)
        order = torch.randperm(
            len(images), device=self.device, generator=self.generator
        )[:n]
        samples = []
        for start in range(0, n, self.sample_batch):
            batch = images[order[start:start + self.sample_batch]]
            flip = torch.rand(
                (len(batch), 1, 1, 1),
                device=self.device,
                generator=self.generator,
            ) < 0.5
            batch = torch.where(flip, batch.flip(2), batch)
            z = transform(batch)
            z = z.reshape(len(batch), -1, z.shape[-1])
            ids = torch.randint(
                z.shape[1], (len(batch), per_image),
                device=self.device, generator=self.generator
            )
            selected = z.gather(1, ids[..., None].expand(-1, -1, z.shape[-1]))
            samples.append(selected.flatten(0, 1).contiguous())
        return torch.cat(samples, 0)[:count]

    def _base(self, images):
        raw = self.descriptor.raw(images)
        z = self.base_pca.transform(raw)
        return z.reshape(len(images), -1, z.shape[-1])

    def _pool0(self, images):
        x = self._base(images)
        q = self.level0.fisher.posterior(x)
        words = self.level0.vocabulary.encode(x)
        return self.level0.pool(x, q, words, 8, 0.80)

    def _upper_input_from_pool(self, pooled):
        z = self.pool_pca0.transform(pooled)
        side = self.level0.pooled_side
        z = z.reshape(len(z), side, side, -1)
        return _windows(z, 3)

    def _upper_input(self, images):
        return self._upper_input_from_pool(self._pool0(images))

    def _upper(self, images):
        z = self.upper_pca.transform(self._upper_input(images))
        return z.reshape(len(images), -1, z.shape[-1])

    def _pool1(self, images):
        x = self._upper(images)
        q = self.level1.fisher.posterior(x)
        words = self.level1.vocabulary.encode(x)
        return self.level1.pool(x, q, words, 8, 0.72)

    def _top_input_from_pool(self, pooled):
        z = self.pool_pca1.transform(pooled)
        side = self.level1.pooled_side
        z = z.reshape(len(z), side, side, -1)
        return _windows(z, 3)

    def _top_input(self, images):
        return self._top_input_from_pool(self._pool1(images))

    def fit(self, images):
        raw = self._sample(images, self.descriptor.raw, 168000, 28)
        self.base_pca.fit(raw)
        sample = self.base_pca.transform(raw)
        del raw
        self.level0.fit(sample, self.generator)
        del sample

        pooled = self._sample(images, self._pool0, 120000, 24)
        self.pool_pca0.fit(pooled)
        del pooled

        upper = self._sample(images, self._upper_input, 156000, 24)
        self.upper_pca.fit(upper)
        sample = self.upper_pca.transform(upper)
        del upper
        self.level1.fit(sample, self.generator)
        del sample

        pooled = self._sample(images, self._pool1, 112000, 20)
        self.pool_pca1.fit(pooled)
        del pooled

        top = self._sample(images, self._top_input, 144000, 20)
        self.top_pca.fit(top)
        sample = self.top_pca.transform(top)
        del top
        self.level2.fit(sample, self.generator)
        del sample

        levels = (self.level0, self.level1, self.level2)
        self.fisher_dims = tuple(v.fisher.output_dims * 5 for v in levels)
        self.hist_dims = tuple(v.vocabulary.size * 9 for v in levels)
        return self

    def _encode_views(self, images, need_hist):
        fisher_blocks = []
        hist_blocks = []

        x = self._base(images)
        q = self.level0.fisher.posterior(x)
        fisher_blocks.append(
            self.level0.fisher.encode(x, self.level0.spatial, q)
        )
        words = self.level0.vocabulary.encode(x)
        if need_hist:
            hist_blocks.append(self.level0.histogram(words))
        pooled = self.level0.pool(x, q, words, 8, 0.80)
        del x, q, words

        upper = self._upper_input_from_pool(pooled)
        del pooled
        x = self.upper_pca.transform(upper)
        del upper
        x = x.reshape(len(images), -1, x.shape[-1])
        q = self.level1.fisher.posterior(x)
        fisher_blocks.append(
            self.level1.fisher.encode(x, self.level1.spatial, q)
        )
        words = self.level1.vocabulary.encode(x)
        if need_hist:
            hist_blocks.append(self.level1.histogram(words))
        pooled = self.level1.pool(x, q, words, 8, 0.72)
        del x, q, words

        top = self._top_input_from_pool(pooled)
        del pooled
        x = self.top_pca.transform(top)
        del top
        x = x.reshape(len(images), -1, x.shape[-1])
        q = self.level2.fisher.posterior(x)
        fisher_blocks.append(
            self.level2.fisher.encode(x, self.level2.spatial, q)
        )
        if need_hist:
            words = self.level2.vocabulary.encode(x)
            hist_blocks.append(self.level2.histogram(words))
        return fisher_blocks, hist_blocks

    def encode(self, images, need_hist=True):
        n = len(images)
        views = torch.cat((images, images.flip(2)), 0)
        fv, hist = self._encode_views(views, need_hist)
        return (
            tuple(_normalize(z[:n] + z[n:]) for z in fv),
            tuple(_normalize(z[:n] + z[n:]) for z in hist),
        )


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.hist_banks = []
        self.fisher_means = []
        self.hist_means = []
        self.primal = []
        self._graph = None

    def _center_bank(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        for start in range(0, n, 512):
            mean.add_(bank[start:start + 512].float().sum(0))
        mean.div_(n)
        for start in range(0, n, 512):
            part = bank[start:start + 512]
            part.copy_(_normalize(part.float() - mean))
        return mean

    def _gram_add(self, gram, bank, weight):
        n = len(bank)
        block = 1536 if self.cuda else 256
        transposed = bank.T
        for start in range(0, n, block):
            end = min(n, start + block)
            if self.cuda:
                z = torch.mm(
                    bank[start:end], transposed, out_dtype=torch.float32
                )
                gram[start:end].add_(z, alpha=weight)
                del z
            else:
                gram[start:end].addmm_(
                    bank[start:end], transposed, alpha=weight
                )

    def _feature_banks(self, pipeline, images):
        n = len(images)
        fisher = [
            torch.empty((n, d), dtype=self.storage_dtype, device=self.device)
            for d in pipeline.fisher_dims
        ]
        hist = [
            torch.empty((n, d), dtype=self.storage_dtype, device=self.device)
            for d in pipeline.hist_dims
        ]
        for start in range(0, n, pipeline.batch):
            end = min(n, start + pipeline.batch)
            fv, hv = pipeline.encode(images[start:end])
            for bank, z in zip(fisher, fv):
                bank[start:end].copy_(z)
            for bank, z in zip(hist, hv):
                bank[start:end].copy_(z)
            del fv, hv, z
        return fisher, hist

    def _kernel_hist(self, x):
        return x * (0.52 + x * (0.36 + 0.12 * x))

    def _solve(self, gram, targets, ridge):
        gram.diagonal().add_(ridge)
        if self.cuda:
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.30)
            factor = torch.linalg.cholesky(gram)
        y = torch.linalg.solve_triangular(
            factor, targets, upper=False
        )
        result = torch.linalg.solve_triangular(
            factor.T, y, upper=True
        )
        return result.contiguous()

    def _select_kernel(self, fisher_gram, hist_gram, targets):
        n = len(targets)
        if n < 5000 or not self.cuda:
            return 0.43, 0.10

        train_n = min(16000, int(n * 0.74))
        valid_n = min(5000, n - train_n)
        permutation = torch.randperm(
            n, device=self.device, generator=self.generator
        )
        tr = permutation[:train_n]
        va = permutation[train_n:train_n + valid_n]

        def submatrix(matrix, rows, cols):
            result = torch.empty(
                (len(rows), len(cols)), device=self.device, dtype=torch.float32
            )
            for start in range(0, len(rows), 512):
                idx = rows[start:start + 512]
                result[start:start + len(idx)].copy_(
                    matrix[idx[:, None], cols[None, :]]
                )
            return result

        ftr = submatrix(fisher_gram, tr, tr)
        htr = submatrix(hist_gram, tr, tr)
        fva = submatrix(fisher_gram, va, tr)
        hva = submatrix(hist_gram, va, tr)
        train_y = targets[tr]
        train_y = train_y - train_y.mean(0, keepdim=True)
        valid_y = targets[va]
        correct = valid_y.argmax(1)

        candidates = []
        for hist_weight in (0.23, 0.40, 0.57, 0.74):
            gram = ftr * (1.0 - hist_weight)
            gram.add_(htr, alpha=hist_weight)
            cross = fva * (1.0 - hist_weight)
            cross.add_(hva, alpha=hist_weight)
            for ridge in (0.025, 0.13, 0.40):
                work = gram.clone()
                alpha = self._solve(work, train_y, ridge)
                del work
                scores = cross @ alpha
                scores = scores - scores.mean(1, keepdim=True)
                scaled = scores * torch.rsqrt(
                    scores.square().mean(1, keepdim=True).clamp_min(1e-10)
                )
                true_score = scaled.gather(1, correct[:, None]).squeeze(1)
                margin = (
                    true_score * 1.5 - torch.logsumexp(scaled * 1.5, 1)
                ).mean()
                accuracy = (scores.argmax(1) == correct).float().mean()
                quality = accuracy + 0.082 * margin
                candidates.append((float(quality.item()), hist_weight, ridge))
                del scores, scaled, alpha
            del gram, cross

        candidates.sort(reverse=True)
        best = candidates[0][0]
        nearby = [c for c in candidates if c[0] >= best - 0.004]
        weights = [math.exp((c[0] - best) / 0.0025) for c in nearby]
        total = sum(weights)
        hist_weight = sum(
            w * c[1] for w, c in zip(weights, nearby)
        ) / total
        ridge = math.exp(sum(
            w * math.log(c[2]) for w, c in zip(weights, nearby)
        ) / total)
        return hist_weight, ridge

    def _fit_primal(self, images):
        self.primal = []
        n = len(images)
        for i, pipeline in enumerate(self.pipelines):
            matrices = [
                torch.zeros(
                    (d, len(self.classes)), device=self.device,
                    dtype=torch.float32
                )
                for d in pipeline.fisher_dims
            ]
            means = self.fisher_means[i]
            step = pipeline.batch
            for start in range(0, n, step):
                end = min(n, start + step)
                fv, _ = pipeline.encode(images[start:end], need_hist=False)
                coefficients = self.alpha[start:end]
                for j, z in enumerate(fv):
                    z = _normalize(z.to(self.storage_dtype).float() - means[j])
                    z = z.to(self.storage_dtype).float()
                    matrices[j].addmm_(z.T, coefficients)
                del fv, z
            for j, matrix in enumerate(matrices):
                matrix.mul_(
                    self.fisher_weights[i][j] * (1.0 - self.hist_weight)
                )
            self.primal.append(tuple(matrices))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self._graph = None
        self._static_input = None
        self._static_result = None
        self.pipelines = []
        self.hist_banks = []
        self.fisher_means = []
        self.hist_means = []
        self.primal = []
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.storage_dtype = torch.float16 if self.cuda else torch.float32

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

        branch_weights = (0.225, 0.235, 0.185, 0.165, 0.190)
        fisher_levels = (
            (0.29, 0.42, 0.29),
            (0.31, 0.41, 0.28),
            (0.32, 0.41, 0.27),
            (0.22, 0.43, 0.35),
            (0.25, 0.42, 0.33),
        )
        hist_levels = (
            (0.25, 0.41, 0.34),
            (0.28, 0.41, 0.31),
            (0.29, 0.41, 0.30),
            (0.20, 0.42, 0.38),
            (0.22, 0.42, 0.36),
        )
        self.fisher_weights = tuple(
            tuple(branch_weights[i] * v for v in fisher_levels[i])
            for i in range(5)
        )
        self.hist_weights = tuple(
            tuple(branch_weights[i] * v for v in hist_levels[i])
            for i in range(5)
        )

        fisher_gram = torch.zeros(
            (self.n, self.n), device=self.device, dtype=torch.float32
        )
        for mode in range(5):
            pipeline = _Pipeline(mode, self.device, self.generator)
            pipeline.fit(images)
            self.pipelines.append(pipeline)
            if self.cuda:
                torch.cuda.empty_cache()
            fisher, hist = self._feature_banks(pipeline, images)

            fmeans = []
            for bank, weight in zip(fisher, self.fisher_weights[mode]):
                fmeans.append(self._center_bank(bank))
                self._gram_add(fisher_gram, bank, weight)
            self.fisher_means.append(tuple(fmeans))
            del fisher, bank

            hmeans = []
            for bank in hist:
                hmeans.append(self._center_bank(bank))
            self.hist_means.append(tuple(hmeans))
            self.hist_banks.append(tuple(hist))
            del hist, bank
            if self.cuda:
                torch.cuda.empty_cache()

        hist_gram = torch.zeros_like(fisher_gram)
        for banks, weights in zip(self.hist_banks, self.hist_weights):
            for bank, weight in zip(banks, weights):
                self._gram_add(hist_gram, bank, weight)

        for start in range(0, self.n, 1024):
            part = hist_gram[start:start + 1024]
            part.copy_(self._kernel_hist(part))
        del part

        if self.cuda:
            torch.cuda.empty_cache()
        self.hist_weight, self.ridge = self._select_kernel(
            fisher_gram, hist_gram, targets
        )
        fisher_gram.mul_(1.0 - self.hist_weight)
        fisher_gram.add_(hist_gram, alpha=self.hist_weight)
        del hist_gram

        self.alpha = self._solve(fisher_gram, targets, self.ridge)
        del fisher_gram, targets
        if self.cuda:
            torch.cuda.empty_cache()

        self._fit_primal(images)
        del images

        if self.cuda:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            self._prepare_inference()
        return self

    def _scores(self, images):
        b = len(images)
        scores = torch.zeros(
            (b, len(self.classes)), device=self.device, dtype=torch.float32
        )
        similarities = torch.zeros(
            (b, self.n), device=self.device, dtype=torch.float32
        )
        for i, pipeline in enumerate(self.pipelines):
            fv, hist = pipeline.encode(images)
            for z, mean, weights in zip(
                fv, self.fisher_means[i], self.primal[i]
            ):
                z = _normalize(z.to(self.storage_dtype).float() - mean)
                z = z.to(self.storage_dtype).float()
                scores.addmm_(z, weights)
            for z, mean, bank, weight in zip(
                hist, self.hist_means[i], self.hist_banks[i],
                self.hist_weights[i]
            ):
                z = _normalize(z.to(self.storage_dtype).float() - mean)
                z = z.to(self.storage_dtype)
                if self.cuda:
                    values = torch.mm(z, bank.T, out_dtype=torch.float32)
                    similarities.add_(values, alpha=weight)
                else:
                    similarities.addmm_(z, bank.T, alpha=weight)
            del fv, hist
        scores.addmm_(
            self._kernel_hist(similarities), self.alpha,
            alpha=self.hist_weight
        )
        return scores + self.class_mean

    def _prepare_inference(self):
        self._static_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self._static_input).argmax(1)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = self._scores(self._static_input).argmax(1)
        self._graph = graph
        self._static_result = result
        self._graph.replay()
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
        if self._graph is not None:
            if len(images) == 1:
                self._static_input.copy_(images)
                self._graph.replay()
                indices = self._static_result.cpu().numpy()
            else:
                results = torch.empty(
                    len(images), device=self.device, dtype=torch.long
                )
                for i in range(len(images)):
                    self._static_input.copy_(images[i:i + 1])
                    self._graph.replay()
                    results[i:i + 1].copy_(self._static_result)
                indices = results.cpu().numpy()
        else:
            results = [
                self._scores(images[i:i + 1]).argmax(1)
                for i in range(len(images))
            ]
            indices = torch.cat(results).cpu().numpy()
        return self.classes[indices]
