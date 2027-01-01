import math
import time
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-10):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min_(eps))


def _signed_root(x):
    return x.sign() * x.abs().sqrt_()


def _windows(x, size, dilation=1):
    b, h, w, c = x.shape
    span = (size - 1) * dilation + 1
    v = x.unfold(1, span, 1).unfold(2, span, 1)
    if dilation != 1:
        v = v[..., ::dilation, ::dilation]
    return v.permute(0, 1, 2, 4, 5, 3).reshape(
        b, h - span + 1, w - span + 1, size * size * c
    )


def _spatial(side, grid, device, global_region=True):
    a = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    delta = (a[None, :] - centers[:, None]) * grid
    weights = torch.exp(-0.5 * (delta / 0.49).square())
    weights.div_(weights.sum(0, keepdim=True))
    p = torch.einsum("ai,bj->abij", weights, weights).reshape(
        grid * grid, side * side
    )
    if global_region:
        p = torch.cat((torch.ones_like(p[:1]), p), 0)
    return (p / p.sum(1, keepdim=True)).contiguous()


def _pooling(side, out_side, sigma, device):
    coords = torch.arange(side, device=device, dtype=torch.float32)
    centers = (
        (torch.arange(out_side, device=device, dtype=torch.float32) + 0.5)
        * (side / out_side) - 0.5
    )
    delta = coords[None, :] - centers[:, None]
    weights = torch.exp(-0.5 * (delta / sigma).square())
    weights.mul_(delta.abs() <= 2.25 * sigma)
    weights.div_(weights.sum(1, keepdim=True))
    return torch.einsum("ai,bj->abij", weights, weights).reshape(
        out_side * out_side, side * side
    ).contiguous()


class _Views:
    def __init__(self, device, variant, compact=False):
        self.device = device
        if variant == 0:
            configs = [
                (1.0, 0.0, 0.0, 3.0),
                (1.0, -2.0, -2.0, 1.0),
                (1.0, 2.0, -2.0, 1.0),
                (1.0, -2.0, 2.0, 1.0),
                (1.0, 2.0, 2.0, 1.0),
                (0.875, 0.0, 0.0, 1.5),
                (1.125, 0.0, 0.0, 1.0),
            ]
        else:
            configs = [
                (1.0, 0.0, 0.0, 3.0),
                (1.0, -2.5, 0.0, 1.0),
                (1.0, 2.5, 0.0, 1.0),
                (1.0, 0.0, -2.5, 1.0),
                (1.0, 0.0, 2.5, 1.0),
                (0.83, 0.0, 0.0, 1.4),
                (1.095, 0.0, 0.0, 1.0),
            ]
        if compact:
            configs = [configs[0], configs[1], configs[4], configs[5]]
        axis = torch.arange(32, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        indices = []
        weights = []
        view_weights = []

        for scale, tx, ty, weight in configs:
            x = (xx - 15.5) * scale + 15.5 + tx
            y = (yy - 15.5) * scale + 15.5 + ty
            x = 31.0 - (x.abs() - 31.0).abs()
            y = 31.0 - (y.abs() - 31.0).abs()
            x0 = x.floor().long()
            y0 = y.floor().long()
            x1 = (x0 + 1).clamp_max_(31)
            y1 = (y0 + 1).clamp_max_(31)
            fx = x - x0
            fy = y - y0
            indices.append(torch.stack((
                y0 * 32 + x0, y0 * 32 + x1,
                y1 * 32 + x0, y1 * 32 + x1
            ), -1))
            weights.append(torch.stack((
                (1.0 - fx) * (1.0 - fy),
                fx * (1.0 - fy),
                (1.0 - fx) * fy,
                fx * fy,
            ), -1))
            view_weights.append(weight)

        self.count = len(configs)
        self.indices = torch.stack(indices).reshape(-1)
        self.weights = torch.stack(weights).reshape(1, self.count, 1024, 4, 1)
        self.view_weights = torch.tensor(
            view_weights, dtype=torch.float32, device=device
        )
        self.view_weights.div_(self.view_weights.sum())

    def transform(self, images):
        b = len(images)
        pixels = images.reshape(b, 1024, 3).float().mul_(1.0 / 255.0)
        sampled = pixels.index_select(1, self.indices).reshape(
            b, self.count, 1024, 4, 3
        )
        views = (sampled * self.weights).sum(3).reshape(
            b * self.count, 32, 32, 3
        )
        return torch.cat((views, views.flip(2)), 0)

    def aggregate(self, features, b):
        n = b * self.count
        z = features[:n] + features[n:]
        z = z.reshape(b, self.count, -1)
        return _unit((z * self.view_weights[None, :, None]).sum(1))


class _PCA:
    def __init__(self, dims, whitening=0.65, floor=0.04):
        self.dims = dims
        self.whitening = whitening
        self.floor = floor

    def fit(self, x):
        x = x.reshape(-1, x.shape[-1])
        self.mean = x.mean(0)
        d = x.shape[-1]
        cov = torch.zeros((d, d), device=x.device, dtype=torch.float32)
        for start in range(0, len(x), 8192):
            z = x[start:start + 8192] - self.mean
            cov.addmm_(z.T, z)
        cov.mul_(1.0 / max(1, len(x) - 1))
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0)[:self.dims].clamp_min_(1e-9)
        vectors = vectors.flip(1)[:, :self.dims]
        scale = (values + values.mean() * self.floor).pow(
            -0.5 * self.whitening
        )
        self.matrix = (vectors * scale[None, :]).contiguous()
        self.bias = -(self.mean @ self.matrix)
        self.dims = self.matrix.shape[1]
        self.multiplier = math.sqrt(self.dims)
        return self

    def transform(self, x):
        shape = x.shape
        z = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        z = _unit(z) * self.multiplier
        return z.reshape(*shape[:-1], self.dims)


def _spherical_kmeans(x, k, generator, iterations):
    x = _unit(x.contiguous())
    n, d = x.shape
    device = x.device
    if n >= k:
        ids = torch.randperm(n, device=device, generator=generator)[:k]
    else:
        ids = torch.randint(n, (k,), device=device, generator=generator)
    centers = x[ids].clone()
    chunk = 8192 if k <= 1024 else 4096
    for _ in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device)
        ct = centers.T.contiguous()
        for start in range(0, n, chunk):
            batch = x[start:start + chunk]
            labels = (batch @ ct).argmax(1)
            sums.index_add_(0, labels, batch)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=x.dtype))
        replacements = x[torch.randint(
            n, (k,), device=device, generator=generator
        )]
        centers = torch.where(
            (counts > 1.0)[:, None], _unit(sums), replacements
        )
    return centers.contiguous()


class _Vocabulary:
    def __init__(self, size, sharpness):
        self.size = size
        self.sharpness = sharpness

    def fit(self, x, generator):
        z = _unit(x)
        centers = _spherical_kmeans(
            z, self.size, generator, 21 if self.size <= 1024 else 17
        )
        sample = z[:min(len(z), 12288)]
        top = (sample @ centers.T).topk(12, dim=1).values
        gap = (top[:, 0] - top[:, 9]).median()
        beta = (self.sharpness / gap.clamp_min(0.025)).clamp(8.0, 42.0)
        self.matrix = (centers.T * beta).contiguous()
        return self

    def encode(self, x):
        z = _unit(x) @ self.matrix
        z.sub_(z.amax(-1, keepdim=True))
        z.exp_()
        return _unit(z)


class _Fisher:
    def __init__(self, components, second_dims, temperature):
        self.k = components
        self.second_dims = second_dims
        self.temperature = temperature

    def _prepare(self, temperature):
        inv = self.variance.reciprocal()
        self.matrix = torch.cat((
            (self.means * inv).T, (-0.5 * inv).T
        ), 0).contiguous() / temperature
        self.bias = (
            self.prior.log()
            - 0.5 * (self.means.square() * inv + self.variance.log()).sum(1)
        ) / temperature
        self.inv_std = inv.sqrt()
        self.inv_prior = self.prior.rsqrt()

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        moments = torch.cat((z, z.square()), 1)
        return torch.addmm(
            self.bias, moments, self.matrix
        ).softmax(-1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        n, self.d = x.shape
        self.second_dims = min(self.second_dims, self.d)
        device = x.device
        centers = _spherical_kmeans(x, self.k, generator, 15)
        self.means = centers * (math.sqrt(self.d) * 0.65)
        global_var = x.var(0, unbiased=False).clamp_min_(0.035)
        self.variance = global_var.expand(self.k, -1).clone() * 0.75
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)
        for iteration in range(18):
            self._prepare(1.1 if iteration < 6 else 1.0)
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
            variance = 0.87 * variance + 0.13 * global_var
            variance = torch.maximum(variance, 0.10 * global_var + 0.012)
            empty = counts < max(3.0, n / self.k * 0.008)
            replacements = x[torch.randint(
                n, (self.k,), device=device, generator=generator
            )]
            self.means = torch.where(empty[:, None], replacements * 0.7, means)
            self.variance = torch.where(
                empty[:, None], global_var[None, :] * 0.75, variance
            )
            self.prior = counts + 0.005 * n / self.k
            self.prior.div_(self.prior.sum())
        self._prepare(self.temperature)
        self.output_dims = self.k * (self.d + self.second_dims)
        return self

    def encode(self, x, q, spatial):
        b, length, d = x.shape
        regions = spatial.shape[0]
        sd = self.second_dims
        weighted = q.transpose(1, 2)[:, None] * spatial[None, :, None, :]
        weighted = weighted.reshape(b, regions * self.k, length)
        moments = torch.cat((x, x[..., :sd].square()), -1)
        stats = torch.bmm(weighted, moments).reshape(
            b, regions, self.k, d + sd
        )
        mass = weighted.sum(-1).reshape(b, regions, self.k, 1)
        raw = stats[..., :d]
        first = (raw - mass * self.means) * self.inv_std
        second = (
            stats[..., d:]
            - 2.0 * raw[..., :sd] * self.means[:, :sd]
            + mass * self.means[:, :sd].square()
        ) / self.variance[:, :sd] - mass
        fv = torch.cat((first, second * 0.7071067811865476), -1)
        fv.mul_(self.inv_prior[None, None, :, None])
        fv = _signed_root(fv)
        fv.mul_(torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.08))
        fv = _unit(fv.flatten(2))
        if regions > 1:
            fv[:, 0].mul_(1.35)
        return _unit(fv.flatten(1))

    def local(self, x, q, pool, dims=8):
        b, length, d = x.shape
        weighted = q[..., None] * x[:, :, None, :dims]
        weighted = weighted.reshape(b, length, self.k * dims)
        first = torch.matmul(pool, weighted).reshape(
            b, pool.shape[0], self.k, dims
        )
        mass = torch.matmul(pool, q)
        first = (
            first - mass[..., None] * self.means[:, :dims]
        ) * self.inv_std[:, :dims]
        first.mul_(self.inv_prior[None, None, :, None].sqrt())
        return _unit(_signed_root(first).flatten(2))


class _Descriptor:
    def __init__(self, mode, device):
        self.mode = mode
        self.device = device
        self.opponent = torch.tensor([
            [0.5773502692, 0.7071067812, 0.4082482905],
            [0.5773502692, -0.7071067812, 0.4082482905],
            [0.5773502692, 0.0, -0.8164965809],
        ], device=device, dtype=torch.float32)
        angles = torch.arange(8, device=device, dtype=torch.float32)
        self.unsigned = torch.stack((
            (angles * (math.pi / 8)).cos(),
            (angles * (math.pi / 8)).sin(),
        ))
        self.signed = torch.stack((
            (angles * (math.pi / 4)).cos(),
            (angles * (math.pi / 4)).sin(),
        ))
        self.side = (28, 24, 30, 26)[mode]

    def _pixels(self, x, opponent):
        size = 5 if self.mode == 0 else 3
        patches = _windows(opponent, size).reshape(
            len(x), self.side, self.side, size * size, 3
        )
        mean = patches.mean(3, keepdim=True)
        residual = patches - mean
        variance = residual.square().mean((3, 4), keepdim=True)
        residual.mul_(torch.rsqrt(variance + 0.0015))
        mean = mean.squeeze(3)
        if self.mode == 0:
            brightness = (mean[..., :1] - 0.86) * 3.2
            chroma = mean[..., 1:] * 8.3
            contrast = (variance.squeeze(3) + 0.0003).log() * 0.48
            return torch.cat((
                residual.flatten(3), brightness, chroma, contrast
            ), -1)

        center = opponent[:, 1:-1, 1:-1]
        difference = (center - mean) * 5.0
        brightness = (mean[..., :1] - 0.86) * 1.75
        chroma = mean[..., 1:] * 5.0
        contrast = (variance.squeeze(3) + 0.0003).log() * 0.32
        return torch.cat((
            residual.flatten(3), brightness, chroma, contrast, difference
        ), -1)

    def raw(self, x):
        opponent = x @ self.opponent
        if self.mode in (0, 2):
            return self._pixels(x, opponent)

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
        if self.mode == 3:
            gx = gx * 0.45 + dx.mean(-1, keepdim=True) * 0.55
            gy = gy * 0.45 + dy.mean(-1, keepdim=True) * 0.55
        magnitude = (gx.square() + gy.square() + 1e-10).sqrt()
        direction = torch.cat((gx, gy), -1) / magnitude
        unsigned = (direction @ self.unsigned).square()
        unsigned = unsigned.square().square().square()
        unsigned.div_(unsigned.sum(-1, keepdim=True).clamp_min_(1e-8))
        signed = (direction @ self.signed).clamp_min_(0).square().square()
        signed.div_(signed.sum(-1, keepdim=True).clamp_min_(1e-8))
        gradients = torch.cat((unsigned, signed * 0.72), -1) * magnitude
        pixel = torch.cat((gradients, opponent, opponent.square()), -1)
        cells = pixel.unfold(1, 3, 1).unfold(2, 3, 1).mean((-1, -2))
        size = 4 if self.mode == 1 else 3
        count = size * size
        patches = _windows(cells, size, 2).reshape(
            len(x), self.side, self.side, count, 22
        )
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
        variation = variation.flatten(3)
        brightness = (mean[..., 0] - 0.86) * 0.37
        chroma = mean[..., 1:].squeeze(3) * 0.86
        contrast = (variance.squeeze(3) + 0.0008).log() * 0.045
        if self.mode == 1:
            return torch.cat((
                hog, variation * 0.062, brightness, chroma, contrast
            ), -1)
        return torch.cat((
            hog, variation * 0.103, brightness * 1.3,
            chroma * 1.4, contrast * 1.15
        ), -1)


class _Pipeline:
    def __init__(self, mode, device, generator, compact=False):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.compact = compact
        self.descriptor = _Descriptor(mode, device)
        self.views = _Views(device, mode // 2, compact)
        self.sides = [self.descriptor.side, 11, 9, 7]
        self.pool_sides = [13, 11, 9]
        self.pools = [
            _pooling(self.sides[0], 13, 1.55, device),
            _pooling(11, 11, 0.92, device),
            _pooling(9, 9, 0.92, device),
        ]
        self.fisher_spatial = [
            _spatial(self.sides[0], 2, device),
            _spatial(11, 2, device),
            _spatial(9, 1, device, False),
            _spatial(7, 1, device, False),
        ]
        self.hist_spatial = [
            _spatial(self.sides[0], 3, device, False),
            _spatial(11, 3, device, False),
            _spatial(9, 2, device),
            _spatial(7, 1, device, False),
        ]
        first_dims = 32 if mode == 2 else 48
        self.pcas = [
            _PCA(first_dims, 0.80 if mode in (0, 2) else 0.63, 0.055),
            _PCA(64, 0.69, 0.044),
            _PCA(80, 0.68, 0.045),
            _PCA(96, 0.65, 0.05),
        ]
        self.fishers = [
            _Fisher(64, 16, 1.32),
            _Fisher(96, 16, 1.40),
            _Fisher(160, 24, 1.47),
            _Fisher(176, 16, 1.53),
        ]
        self.vocabs = [
            _Vocabulary(768, 2.05),
            _Vocabulary(1536, 2.10),
            _Vocabulary(2048, 2.20),
            _Vocabulary(2560, 2.30),
        ]
        self.pool_pcas = [
            _PCA(96, 0.55, 0.05),
            _PCA(144, 0.55, 0.045),
            _PCA(160, 0.54, 0.05),
        ]
        self.sample_batch = 24 if mode in (1, 3) else 36
        self.batch = 8 if mode in (1, 3) else 12
        if compact:
            self.batch = 12 if mode in (1, 3) else 16
        if device.type != "cuda":
            self.sample_batch = 4
            self.batch = 1
        self.block_weights = (
            0.095, 0.045,
            0.188, 0.083,
            0.155, 0.100,
            0.148, 0.066,
            0.120,
        )
        self.tri = torch.triu_indices(160, 160, device=device)
        self.cov_scale = torch.where(
            self.tri[0] == self.tri[1], 1.0, math.sqrt(2.0)
        ).float()

    def _sample(self, images, transform, count, per_image):
        n = min(len(images), (count + per_image - 1) // per_image)
        ids = torch.randperm(
            len(images), device=self.device, generator=self.generator
        )[:n]
        parts = []
        for start in range(0, n, self.sample_batch):
            batch = images[ids[start:start + self.sample_batch]]
            batch = batch.float().mul_(1.0 / 255.0)
            flip = torch.rand(
                len(batch), 1, 1, 1, device=self.device,
                generator=self.generator
            ) < 0.5
            batch = torch.where(flip, batch.flip(2), batch)
            z = transform(batch)
            z = z.reshape(len(batch), -1, z.shape[-1])
            idx = torch.randint(
                z.shape[1], (len(batch), per_image),
                device=self.device, generator=self.generator
            )
            parts.append(z.gather(
                1, idx[..., None].expand(-1, -1, z.shape[-1])
            ).flatten(0, 1).contiguous())
        return torch.cat(parts, 0)[:count]

    def _pooled(self, z, stage, q=None, words=None):
        if words is None:
            words = self.vocabs[stage].encode(z)
        histogram = torch.matmul(self.pools[stage], words)
        histogram = _unit(histogram.clamp_min_(0).sqrt_())
        if stage == 0:
            if q is None:
                q = self.fishers[0].posterior(z)
            local = self.fishers[0].local(z, q, self.pools[0])
            histogram = torch.cat((histogram, local * 0.72), -1)
        return histogram

    def _next_input(self, pooled, stage):
        side = self.pool_sides[stage]
        z = self.pool_pcas[stage].transform(pooled)
        return _windows(z.reshape(len(z), side, side, -1), 3)

    def _stage_input(self, images, stage):
        raw = self.descriptor.raw(images)
        for j in range(stage):
            z = self.pcas[j].transform(raw)
            z = z.reshape(len(images), -1, z.shape[-1])
            pooled = self._pooled(z, j)
            raw = self._next_input(pooled, j)
        return raw

    def _stage_pool(self, images, stage):
        raw = self._stage_input(images, stage)
        z = self.pcas[stage].transform(raw)
        z = z.reshape(len(images), -1, z.shape[-1])
        return self._pooled(z, stage)

    def fit(self, images):
        counts = (144000, 122880, 110592, 98304)
        for j in range(4):
            count = counts[j]
            raw = self._sample(
                images, lambda x, j=j: self._stage_input(x, j),
                count, 28 if j == 0 else 24
            )
            self.pcas[j].fit(raw)
            z = self.pcas[j].transform(raw)
            del raw
            self.fishers[j].fit(z, self.generator)
            self.vocabs[j].fit(z, self.generator)
            del z
            if j < 3:
                pooled = self._sample(
                    images, lambda x, j=j: self._stage_pool(x, j),
                    90112 if j < 2 else 73728, 22
                )
                self.pool_pcas[j].fit(pooled)
                del pooled

        dims = []
        for j in range(4):
            dims.append(
                self.fishers[j].output_dims * self.fisher_spatial[j].shape[0]
            )
            dims.append(self.vocabs[j].size * self.hist_spatial[j].shape[0])
        dims.append(self.tri.shape[1])
        self.dims = tuple(dims)
        self.total_dims = sum(self.dims)
        self.scales = [
            math.sqrt(w * 0.5) for w in self.block_weights
        ]
        self.mean = None
        self.coef = None
        return self

    def _histogram(self, words, stage):
        hist = torch.matmul(self.hist_spatial[stage], words)
        hist = _unit(hist.clamp_min_(0).sqrt_())
        if stage == 2:
            hist[:, 0].mul_(1.30)
        return _unit(hist.flatten(1))

    def _covariance(self, z):
        z = z - z.mean(1, keepdim=True)
        cov = torch.bmm(z.transpose(1, 2), z)
        cov = cov[:, self.tri[0], self.tri[1]]
        cov = _signed_root(cov) * self.cov_scale
        return _unit(cov)

    def encode(self, images):
        b = len(images)
        views = self.views.transform(images)
        raw = self.descriptor.raw(views)
        n = len(views)
        del views
        blocks = []
        covariance = None
        for j in range(4):
            z = self.pcas[j].transform(raw)
            del raw
            z = z.reshape(n, -1, z.shape[-1])
            q = self.fishers[j].posterior(z)
            fv = self.fishers[j].encode(z, q, self.fisher_spatial[j])
            blocks.append(self.views.aggregate(fv, b))
            del fv
            words = self.vocabs[j].encode(z)
            hist = self._histogram(words, j)
            blocks.append(self.views.aggregate(hist, b))
            del hist
            if j < 3:
                pooled = self._pooled(z, j, q, words)
                del words, q, z
                mapped = self.pool_pcas[j].transform(pooled)
                del pooled
                if j == 2:
                    covariance = self.views.aggregate(
                        self._covariance(mapped), b
                    )
                side = self.pool_sides[j]
                raw = _windows(mapped.reshape(n, side, side, -1), 3)
                del mapped
            else:
                del words, q, z
        blocks.append(covariance)
        return torch.cat(blocks, 1)

    def center(self, features):
        diff = features - self.mean
        blocks = diff.split(self.dims, dim=1)
        return torch.cat([
            _unit(z) * scale for z, scale in zip(blocks, self.scales)
        ], 1)

    def scores(self, images):
        features = self.center(self.encode(images))
        return features @ self.coef


class Classifier:
    def __init__(self):
        self.models = []
        self.graph = None
        self.graph_input = None
        self.graph_output = None

    def _make_bank(self, pipeline, images):
        n = len(images)
        bank = torch.empty(
            (n, pipeline.total_dims),
            dtype=self.storage_dtype, device=self.device
        )
        for start in range(0, n, pipeline.batch):
            end = min(start + pipeline.batch, n)
            bank[start:end].copy_(pipeline.encode(images[start:end]))

        mean = torch.zeros(
            pipeline.total_dims, dtype=torch.float32, device=self.device
        )
        for start in range(0, n, 384):
            mean.add_(bank[start:start + 384].float().sum(0))
        pipeline.mean = mean / n
        for start in range(0, n, 256):
            part = bank[start:start + 256]
            part.copy_(pipeline.center(part.float()))
        return bank

    def _gram_add(self, gram, bank):
        n = len(bank)
        if self.device.type == "cuda":
            rows = 1024
            for start in range(0, n, rows):
                stop = min(start + rows, n)
                part = torch.mm(
                    bank[start:stop], bank.T, out_dtype=torch.float32
                )
                gram[start:stop].add_(part)
                del part
        else:
            for start in range(0, n, 128):
                gram[start:start + 128].addmm_(
                    bank[start:start + 128], bank.T
                )

    def _solve(self, gram, targets, ridge):
        n = len(gram)
        gram.diagonal().add_(ridge)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.55)
            factor = torch.linalg.cholesky(gram)
        rhs = torch.linalg.solve_triangular(
            factor, targets, upper=False
        )
        alpha = torch.linalg.solve_triangular(
            factor.T, rhs, upper=True
        ).contiguous()
        del factor, rhs
        return alpha

    def _primal(self, bank, alpha):
        d = bank.shape[1]
        classes = alpha.shape[1]
        coef = torch.zeros(
            (d, classes), dtype=torch.float32, device=self.device
        )
        chunk = 512 if self.device.type == "cuda" else 128
        for start in range(0, len(bank), chunk):
            stop = min(len(bank), start + chunk)
            x = bank[start:stop].to(
                device=self.device, dtype=torch.float32
            )
            coef.addmm_(x.T, alpha[start:stop])
            del x
        return coef.contiguous()

    def _fit_pair(self, images, targets, modes, compact):
        n = len(images)
        gram = torch.zeros(
            (n, n), dtype=torch.float32, device=self.device
        )
        pipelines = []
        saved_bank = None
        bank = None
        for position, mode in enumerate(modes):
            pipeline = _Pipeline(
                mode, self.device, self.generator, compact
            )
            pipeline.fit(images)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            bank = self._make_bank(pipeline, images)
            self._gram_add(gram, bank)
            pipelines.append(pipeline)
            if position == 0:
                saved_bank = bank.cpu()
                del bank
                bank = None
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

        ridge = 0.34 if modes[0] == 0 else 0.39
        alpha = self._solve(gram, targets, ridge)
        del gram
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        pipelines[1].coef = self._primal(bank, alpha)
        del bank
        pipelines[0].coef = self._primal(saved_bank, alpha)
        del saved_bank, alpha
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        self.models.append(tuple(pipelines))

    def _scores(self, images):
        result = None
        for pair in self.models:
            scores = pair[0].scores(images) + pair[1].scores(images)
            if result is None:
                result = scores
            else:
                result = result + scores
        return result * (1.0 / len(self.models)) + self.class_mean

    def _prepare_graph(self, sample):
        self.graph_input = sample[:1].clone()
        current = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self.graph_input)
        current.wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.graph_output = self._scores(self.graph_input).argmax(1)
        self.graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() else torch.device("cpu")
        )
        self.models = []
        self.graph = None
        self.graph_input = None
        self.graph_output = None
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.storage_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.cuda.empty_cache()
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                min(0.87, (total - reserve - 768 * 1024 ** 2) / total),
                self.device
            )

        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8, device=self.device
        )
        indices = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )
        targets = torch.zeros(
            (len(labels), len(self.classes)),
            dtype=torch.float32, device=self.device
        )
        targets.scatter_(1, indices[:, None], 1.0)
        self.class_mean = targets.mean(0)
        targets.sub_(self.class_mean)

        self._fit_pair(images, targets, (0, 1), False)
        elapsed = time.monotonic() - started
        if elapsed < 1760.0:
            self._fit_pair(images, targets, (2, 3), False)
        elif elapsed < 2180.0:
            self._fit_pair(images, targets, (2, 3), True)

        del targets, indices
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            self._prepare_graph(images)
        del images
        return self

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
            np.ascontiguousarray(X),
            dtype=torch.uint8, device=self.device
        )
        if self.graph is not None:
            if len(images) == 1:
                self.graph_input.copy_(images)
                self.graph.replay()
                return self.classes[self.graph_output.cpu().numpy()]
            output = torch.empty(
                len(images), device=self.device, dtype=torch.long
            )
            for i in range(len(images)):
                self.graph_input.copy_(images[i:i + 1])
                self.graph.replay()
                output[i:i + 1].copy_(self.graph_output)
            return self.classes[output.cpu().numpy()]

        predictions = [
            self._scores(images[i:i + 1]).argmax(1)
            for i in range(len(images))
        ]
        return self.classes[torch.cat(predictions).cpu().numpy()]
