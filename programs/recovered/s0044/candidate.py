import math
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min(eps))


def _root(x):
    return x.sign() * x.abs().sqrt()


def _windows(x, width, dilation=1):
    extent = (width - 1) * dilation + 1
    z = x.unfold(1, extent, 1).unfold(2, extent, 1)
    z = z[..., ::dilation, ::dilation]
    return z.permute(0, 1, 2, 4, 5, 3).reshape(
        x.shape[0], z.shape[1], z.shape[2], width * width * x.shape[-1]
    )


def _separable_matrix(weights):
    return torch.einsum("ai,bj->abij", weights, weights).reshape(
        weights.shape[0] ** 2, weights.shape[1] ** 2
    ).contiguous()


def _pool_matrix(side, output_side, sigma, margin, device):
    positions = torch.arange(side, dtype=torch.float32, device=device)
    centers = torch.linspace(
        margin, side - 1 - margin, output_side, device=device, dtype=torch.float32
    )
    delta = positions[None, :] - centers[:, None]
    weights = torch.exp(-0.5 * (delta / sigma).square())
    weights.mul_(delta.abs() <= 2.7 * sigma)
    weights.div_(weights.sum(1, keepdim=True))
    return _separable_matrix(weights)


def _spatial_matrix(side, grid, device, global_region):
    axis = (torch.arange(side, dtype=torch.float32, device=device) + 0.5) / side
    centers = (torch.arange(grid, dtype=torch.float32, device=device) + 0.5) / grid
    distance = (axis[None, :] - centers[:, None]) * grid
    weights = torch.exp(-0.5 * (distance / 0.53).square())
    weights.div_(weights.sum(0, keepdim=True))
    matrix = _separable_matrix(weights)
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
        n, d = x.shape
        mean = x.mean(0)
        covariance = torch.zeros((d, d), device=x.device, dtype=torch.float32)
        for start in range(0, n, 4096):
            z = x[start:start + 4096] - mean
            covariance.addmm_(z.T, z)
        covariance.div_(max(n - 1, 1))
        covariance = (covariance + covariance.T) * 0.5
        values, vectors = torch.linalg.eigh(covariance.double())
        values = values.flip(0)[:self.dims].float().clamp_min_(1e-10)
        vectors = vectors.flip(1)[:, :self.dims].float()
        regularizer = values.mean() * self.floor + 1e-10
        scale = (values + regularizer).pow(-0.5 * self.whitening)
        self.matrix = (vectors * scale[None, :]).contiguous()
        self.bias = -(mean @ self.matrix)
        self.multiplier = math.sqrt(self.matrix.shape[1])
        return self

    def transform(self, x):
        shape = x.shape
        z = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        z = _unit(z) * self.multiplier
        return z.reshape(*shape[:-1], self.matrix.shape[1])


def _spherical_kmeans(x, k, generator, iterations):
    x = _unit(x)
    n, d = x.shape
    device = x.device
    if n >= k:
        ids = torch.randperm(n, device=device, generator=generator)[:k]
    else:
        ids = torch.randint(n, (k,), device=device, generator=generator)
    centers = x[ids].clone()
    ones = torch.ones(n, device=device, dtype=x.dtype)
    chunk = min(16384, max(2048, 16777216 // k))
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device, dtype=x.dtype)
        matrix = centers.T.contiguous()
        for start in range(0, n, chunk):
            z = x[start:start + chunk]
            labels = (z @ matrix).argmax(1)
            sums.index_add_(0, labels, z)
            counts.index_add_(0, labels, ones[:len(z)])
        replacements = x[
            torch.randint(n, (k,), generator=generator, device=device)
        ]
        centers = torch.where(
            (counts > 0)[:, None], _unit(sums), replacements
        )
    return centers.contiguous()


class _Vocabulary:
    def __init__(self, size, sharpness):
        self.size = size
        self.sharpness = sharpness

    def fit(self, x, generator):
        z = _unit(x)
        centers = _spherical_kmeans(z, self.size, generator, 23)
        sample = z[:min(len(z), 24576)]
        gaps = []
        for start in range(0, len(sample), 4096):
            similarities = sample[start:start + 4096] @ centers.T
            top = similarities.topk(10, dim=1).values
            gaps.append(top[:, 0] - top[:, 7])
        temperature = (
            torch.cat(gaps).median() / self.sharpness
        ).clamp(0.012, 0.095)
        self.matrix = (
            centers.T / (temperature * math.sqrt(x.shape[1]))
        ).contiguous()
        self.bias = torch.zeros(self.size, device=x.device)
        for iteration in range(3):
            frequencies = torch.zeros_like(self.bias)
            for start in range(0, len(sample), 4096):
                batch = x[start:start + 4096]
                q = torch.addmm(self.bias, batch, self.matrix).softmax(1)
                frequencies.add_(q.sum(0))
            frequencies.mul_(self.size / len(sample))
            correction = (frequencies + 0.16).log()
            correction.sub_(correction.mean())
            self.bias.sub_(correction * 0.22)
            self.bias.clamp_(-1.4, 1.4)
        return self

    def encode(self, x):
        b, length, d = x.shape
        logits = torch.addmm(self.bias, x.reshape(-1, d), self.matrix)
        return logits.softmax(1).reshape(b, length, self.size)


class _Fisher:
    def __init__(self, components, second_dims, temperature):
        self.k = components
        self.second_dims = second_dims
        self.temperature = temperature

    def _prepare(self):
        inv = self.variance.reciprocal()
        self.inv_std = inv.sqrt()
        self.inv_prior = self.prior.rsqrt()
        self.logit_matrix = torch.cat(
            (self.means * inv, -0.5 * inv), dim=1
        ).T.contiguous()
        self.logit_matrix.div_(self.temperature)
        self.logit_bias = (
            self.prior.log()
            - 0.5 * (self.means.square() * inv + self.variance.log()).sum(1)
        ) / self.temperature

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        xx = torch.cat((z, z.square()), dim=1)
        logits = torch.addmm(self.logit_bias, xx, self.logit_matrix)
        return logits.softmax(1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        n, self.d = x.shape
        self.second_dims = min(self.second_dims, self.d)
        device = x.device
        centers = _spherical_kmeans(x, self.k, generator, 17)
        self.means = centers * (math.sqrt(self.d) * 0.64)
        global_var = x.var(0, unbiased=False).clamp_min(0.035)
        self.variance = global_var[None, :].expand(self.k, -1).clone() * 0.72
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)
        for iteration in range(22):
            self._prepare()
            counts = torch.zeros(self.k, device=device)
            sums = torch.zeros_like(self.means)
            squares = torch.zeros_like(self.means)
            for start in range(0, n, 16384):
                z = x[start:start + 16384]
                q = self.posterior(z)
                counts.add_(q.sum(0))
                sums.addmm_(q.T, z)
                squares.addmm_(q.T, z.square())
            denom = counts[:, None].clamp_min(1e-5)
            means = sums / denom
            variance = squares / denom - means.square()
            variance = 0.86 * variance + 0.14 * global_var[None, :]
            variance = torch.maximum(
                variance, 0.085 * global_var[None, :] + 0.015
            )
            empty = counts < max(1.0, n / self.k * 0.009)
            replacements = x[
                torch.randint(n, (self.k,), device=device, generator=generator)
            ]
            self.means = torch.where(empty[:, None], replacements * 0.72, means)
            self.variance = torch.where(
                empty[:, None], global_var[None, :] * 0.72, variance
            )
            self.prior = counts + 0.012 * n / self.k
            self.prior.div_(self.prior.sum())
        self._prepare()
        self.output_dims = self.k * (1 + self.d + self.second_dims)
        return self

    def encode(self, x, q, spatial):
        b, length, d = x.shape
        regions = spatial.shape[0]
        weighted = (
            q.transpose(1, 2)[:, None, :, :] * spatial[None, :, None, :]
        ).reshape(b, regions * self.k, length)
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
        zero = (mass - self.prior[None, None, :, None]) * 1.65
        fv = torch.cat((zero, first, second * 0.7071067811865476), dim=-1)
        fv.mul_(self.inv_prior[None, None, :, None])
        fv = _root(fv)
        fv.mul_(torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.055))
        fv = _unit(fv.flatten(2))
        fv[:, 0].mul_(1.38)
        return _unit(fv.flatten(1))

    def local_statistics(self, x, q, pooling, dims):
        b, length, d = x.shape
        z = x[..., :dims]
        weighted = (q[..., None] * z[:, :, None, :]).reshape(
            b, length, self.k * dims
        )
        first = torch.matmul(pooling, weighted).reshape(
            b, pooling.shape[0], self.k, dims
        )
        mass = torch.matmul(pooling, q)
        first = (
            first - mass[..., None] * self.means[:, :dims]
        ) * self.inv_std[:, :dims]
        first.mul_(self.inv_prior[None, None, :, None].sqrt())
        return _unit(_root(first).flatten(2))


class _Descriptor:
    def __init__(self, mode, device):
        self.mode = mode
        self.side = 26 if mode == 2 else 28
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
        idx = torch.arange(32, device=device)
        distance = idx[:, None] - idx[None, :]
        blur = torch.exp(-0.5 * (distance.float() / 0.83).square())
        blur.mul_(distance.abs() <= 2)
        self.blur = (blur / blur.sum(1, keepdim=True)).contiguous()

    def _gradients(self, x):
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
            gx = gx * 0.55 + dx.mean(-1, keepdim=True) * 0.45
            gy = gy * 0.55 + dy.mean(-1, keepdim=True) * 0.45
        magnitude = (gx.square() + gy.square() + 1e-10).sqrt()
        direction = torch.cat((gx, gy), dim=-1) / magnitude
        unsigned = (direction @ self.directions).square()
        unsigned = unsigned.square().square().square()
        unsigned.div_(unsigned.sum(-1, keepdim=True).clamp_min(1e-8))
        if self.mode == 2:
            return unsigned * magnitude
        signed = (direction @ self.signed_directions).clamp_min_(0)
        signed = signed.square().square()
        signed.div_(signed.sum(-1, keepdim=True).clamp_min(1e-8))
        return torch.cat((unsigned, signed * 0.72), dim=-1) * magnitude

    def _smooth(self, x):
        b, h, w, c = x.shape
        z = torch.matmul(self.blur, x.reshape(b, h, w * c))
        z = z.reshape(b * h, w, c)
        z = torch.matmul(self.blur, z)
        return z.reshape(b, h, w, c)

    def _color_patch(self, opponent, width):
        b = len(opponent)
        side = 33 - width
        patch = _windows(opponent, width).reshape(
            b, side, side, width * width, 3
        )
        mean = patch.mean(3, keepdim=True)
        residual = patch - mean
        variance = residual.square().mean(3, keepdim=True)
        energy = variance.mean(-1, keepdim=True)
        if self.mode == 0:
            residual.mul_(torch.rsqrt(energy + 0.00125))
        else:
            residual.mul_(
                torch.rsqrt(0.64 * energy + 0.36 * variance + 0.0018)
            )
        mean = mean.squeeze(3)
        color = torch.cat(
            ((mean[..., :1] - 0.86) * 2.4, mean[..., 1:] * 6.0), dim=-1
        )
        contrast = (variance.squeeze(3) + 0.0007).log() * 0.44
        return residual.flatten(3), color, contrast

    def raw(self, images):
        x = images.float() * (1.0 / 255.0)
        opponent = x @ self.opponent
        if self.mode == 0:
            residual, color, contrast = self._color_patch(opponent, 5)
            return torch.cat((residual, color * 1.45, contrast), dim=-1)

        gradients = self._gradients(x)
        if self.mode == 1:
            pixel = torch.cat((gradients, opponent, opponent.square()), dim=-1)
            smooth = self._smooth(pixel)
            patches = _windows(smooth, 3, 2).reshape(len(x), 28, 28, 9, 22)
            hog = patches[..., :16].clamp_min(0)
            hog = hog / (hog.sum((3, 4), keepdim=True) + 0.035)
            hog = _unit(hog.sqrt().flatten(3))
            color = patches[..., 16:19]
            mean = color.mean(3, keepdim=True)
            variance = (
                patches[..., 19:22].mean(3, keepdim=True) - mean.square()
            ).clamp_min_(0)
            residual = (color - mean) * torch.rsqrt(
                variance.mean(-1, keepdim=True) + 0.002
            )
            brightness = (mean[..., 0] - 0.86) * 0.34
            chroma = mean[..., 1:].squeeze(3) * 0.83
            contrast = (variance.squeeze(3) + 0.0008).log() * 0.042
            return torch.cat(
                (hog, residual.flatten(3) * 0.083, brightness, chroma, contrast),
                dim=-1,
            )

        residual, color, contrast = self._color_patch(opponent, 7)
        smooth = self._smooth(gradients)
        hog = _windows(smooth[:, 1:-1, 1:-1], 3, 2)
        hog = _unit(hog.clamp_min_(0).sqrt_())
        return torch.cat(
            (residual * 0.72, color * 2.3, contrast * 1.35, hog * 10.0),
            dim=-1,
        )


class _Level:
    def __init__(
        self, side, level, mode, device, components, dims, vocab_size,
        output_side=None
    ):
        self.side = side
        self.level = level
        self.output_side = output_side
        self.device = device
        if level == 0:
            whitening = (0.86, 0.64, 0.75)[mode]
            floor = (0.040, 0.060, 0.050)[mode]
            temperature = 1.31
            sharpness = 3.05
        elif level == 1:
            whitening = 0.62
            floor = 0.055
            temperature = 1.42
            sharpness = 2.75
        else:
            whitening = 0.57
            floor = 0.060
            temperature = 1.48
            sharpness = 2.58
        self.pca = _PCA(dims, whitening, floor)
        self.fisher = _Fisher(components, 31, temperature)
        self.vocabulary = _Vocabulary(vocab_size, sharpness)
        self.fisher_spatial = _spatial_matrix(side, 2, device, True)
        self.hist_spatial = _spatial_matrix(
            side, 3 if level < 2 else 2, device, level == 2
        )
        self.hist_dims = self.hist_spatial.shape[0] * vocab_size
        if output_side is not None:
            if level == 0:
                self.pooling = _pool_matrix(side, output_side, 1.32, 0.5, device)
                self.local_dims = 12
                self.pool_pca = _PCA(128, 0.43, 0.055)
                self.local_weight = 0.72
            else:
                self.pooling = _pool_matrix(side, output_side, 1.17, 1.0, device)
                self.local_dims = 10
                self.pool_pca = _PCA(160, 0.40, 0.060)
                self.local_weight = 0.64

    def fit(self, raw, generator):
        self.pca.fit(raw)
        x = self.pca.transform(raw)
        self.fisher.fit(x, generator)
        self.vocabulary.fit(x, generator)
        self.fisher_dims = self.fisher.output_dims * 5

    def transform(self, raw):
        z = self.pca.transform(raw)
        return z.reshape(len(z), -1, z.shape[-1])

    def pooled(self, z, q, words):
        histogram = torch.matmul(self.pooling, words)
        histogram = _unit(histogram.clamp_min_(0).sqrt_())
        residual = self.fisher.local_statistics(
            z, q, self.pooling, self.local_dims
        )
        local_mean = _unit(torch.matmul(self.pooling, z))
        return torch.cat(
            (histogram, residual * self.local_weight, local_mean * 0.27),
            dim=-1,
        )

    def next_raw(self, pooled):
        z = self.pool_pca.transform(pooled)
        z = z.reshape(len(z), self.output_side, self.output_side, -1)
        return _windows(z, 3, 1 if self.level == 0 else 2)

    def histogram(self, words):
        hist = torch.matmul(self.hist_spatial, words)
        hist = _unit(hist.clamp_min_(0).sqrt_())
        if self.level == 2:
            hist[:, 0].mul_(1.32)
        return _unit(hist.flatten(1))


class _Views:
    def __init__(self, device):
        axis = torch.arange(32, dtype=torch.float32, device=device)
        transforms = (
            (1.0, 0.0, 0.0),
            (0.895, -1.15, -0.90),
            (0.895, 1.15, 0.90),
            (1.075, 0.0, 0.0),
        )
        horizontal = []
        vertical = []
        for scale, dx, dy in transforms:
            for offset, destination in ((dx, horizontal), (dy, vertical)):
                coord = (axis - 15.5) * scale + 15.5 + offset
                coord = torch.where(coord < 0, -coord, coord)
                coord = torch.where(coord > 31, 62 - coord, coord)
                matrix = (1.0 - (coord[:, None] - axis[None, :]).abs()).clamp_min(0)
                destination.append(matrix)
        self.horizontal = torch.stack(horizontal).contiguous()
        self.vertical = torch.stack(vertical).contiguous()
        self.weights = torch.tensor(
            [0.44, 0.17, 0.17, 0.22], dtype=torch.float32, device=device
        )
        self.count = 8

    def make(self, images):
        b = len(images)
        x = images.float()
        x = torch.stack((x, x.flip(2)), dim=1).reshape(b * 2, 32, 96)
        z = torch.matmul(self.vertical[None, :, :, :], x[:, None, :, :])
        z = z.reshape(b * 2, 4, 32, 32, 3)
        z = torch.matmul(
            self.horizontal[None, :, None, :, :], z
        )
        return z.reshape(b * self.count, 32, 32, 3)

    def combine(self, features, n):
        z = features.reshape(n, 2, 4, -1)
        z = z[:, 0] + z[:, 1]
        return _unit((z * self.weights[None, :, None]).sum(1))


class _Pipeline:
    def __init__(self, mode, device, generator, views):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.views = views
        self.descriptor = _Descriptor(mode, device)
        side = self.descriptor.side
        middle = side // 2 - 2
        upper = middle - 6
        self.levels = [
            _Level(side, 0, mode, device, 64, 48, 1024, side // 2),
            _Level(middle, 1, mode, device, 96, 80, 2048, middle - 2),
            _Level(upper, 2, mode, device, 96, 96, 4096),
        ]
        self.batch = 16 if device.type == "cuda" else 2
        self.sample_batch = 40 if device.type == "cuda" else 4

    def _sample(self, images, transform, count, per_image):
        n = min(len(images), (count + per_image - 1) // per_image)
        order = torch.randperm(
            len(images), generator=self.generator, device=self.device
        )[:n]
        samples = []
        for start in range(0, n, self.sample_batch):
            batch = images[order[start:start + self.sample_batch]]
            flip = torch.rand(
                len(batch), 1, 1, 1, generator=self.generator, device=self.device
            ) < 0.5
            batch = torch.where(flip, batch.flip(2), batch)
            z = transform(batch)
            z = z.reshape(len(batch), -1, z.shape[-1])
            ids = torch.randint(
                z.shape[1], (len(batch), per_image),
                generator=self.generator, device=self.device
            )
            samples.append(
                z.gather(1, ids[..., None].expand(-1, -1, z.shape[-1]))
                .flatten(0, 1).contiguous()
            )
            del z
        return torch.cat(samples, dim=0)[:count]

    def _raw_at(self, images, level_index):
        raw = self.descriptor.raw(images)
        for level in self.levels[:level_index]:
            z = level.transform(raw)
            del raw
            q = level.fisher.posterior(z)
            words = level.vocabulary.encode(z)
            pooled = level.pooled(z, q, words)
            del z, q, words
            raw = level.next_raw(pooled)
            del pooled
        return raw

    def _pooled_at(self, images, level_index):
        level = self.levels[level_index]
        raw = self._raw_at(images, level_index)
        z = level.transform(raw)
        del raw
        q = level.fisher.posterior(z)
        words = level.vocabulary.encode(z)
        return level.pooled(z, q, words)

    def fit(self, images):
        for i, level in enumerate(self.levels):
            count = (180000, 165000, 160000)[i]
            per_image = (30, 25, 16)[i]
            raw = self._sample(
                images, lambda batch: self._raw_at(batch, i), count, per_image
            )
            level.fit(raw, self.generator)
            del raw
            if level.output_side is not None:
                pooled = self._sample(
                    images, lambda batch: self._pooled_at(batch, i),
                    (96000, 80000)[i], 20
                )
                level.pool_pca.fit(pooled)
                del pooled
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        self.fisher_dims = tuple(level.fisher_dims for level in self.levels)
        self.hist_dims = tuple(level.hist_dims for level in self.levels)
        return self

    def encode(self, images, need_hist=True):
        n = len(images)
        views = self.views.make(images)
        raw = self.descriptor.raw(views)
        del views
        fishers = []
        histograms = []
        for level in self.levels:
            z = level.transform(raw)
            del raw
            q = level.fisher.posterior(z)
            fv = level.fisher.encode(z, q, level.fisher_spatial)
            fishers.append(self.views.combine(fv, n))
            del fv
            if need_hist or level.output_side is not None:
                words = level.vocabulary.encode(z)
                if need_hist:
                    hist = level.histogram(words)
                    histograms.append(self.views.combine(hist, n))
                    del hist
                if level.output_side is not None:
                    pooled = level.pooled(z, q, words)
                    raw = level.next_raw(pooled)
                    del pooled
                del words
            del z, q
        return fishers, histograms


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.hist_banks = []
        self.fisher_means = []
        self.hist_means = []
        self.fisher_weights = []
        self.graph = None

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

    def _hist_kernel(self, x, level):
        if level == 0:
            return x * (0.53 + x * (0.32 + x * 0.15))
        if level == 1:
            return x * (0.61 + x * (0.28 + x * 0.11))
        return x * (0.70 + x * (0.23 + x * 0.07))

    def _gram_add(self, gram, bank, weight, level=None):
        n = len(bank)
        block = 1024 if self.device.type == "cuda" else 128
        transposed = bank.T
        for start in range(0, n, block):
            end = min(n, start + block)
            if self.device.type == "cuda":
                values = torch.mm(
                    bank[start:end], transposed, out_dtype=torch.float32
                )
            else:
                values = bank[start:end] @ transposed
            if level is not None:
                values = self._hist_kernel(values, level)
            gram[start:end].add_(values, alpha=weight)
            del values

    def _solve(self, gram, targets):
        gram.diagonal().add_(0.105)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.24)
            factor = torch.linalg.cholesky(gram)
        ones = torch.ones(
            (len(targets), 1), dtype=torch.float32, device=self.device
        )
        rhs = torch.cat((targets, ones), dim=1)
        solution = torch.cholesky_solve(rhs, factor)
        coefficients = solution[:, :-1]
        constant = solution[:, -1:]
        intercept = coefficients.sum(0) / constant.sum().clamp_min(1e-12)
        alpha = coefficients - constant * intercept[None, :]
        return alpha.contiguous(), intercept.contiguous()

    def _fit_pipeline(self, images, gram, mode):
        pipeline = _Pipeline(mode, self.device, self.generator, self.views)
        pipeline.fit(images)
        self.pipelines.append(pipeline)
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
            fishers, histograms = pipeline.encode(images[start:end])
            for i in range(3):
                fisher_banks[i][start:end].copy_(fishers[i])
                hist_banks[i][start:end].copy_(histograms[i])
            del fishers, histograms

        fisher_means = []
        hist_means = []
        for i in range(3):
            bank = fisher_banks[i]
            fisher_means.append(self._center_bank(bank))
            self._gram_add(gram, bank, self.linear_mix[mode][i])
            fisher_banks[i] = None
            del bank
        del fisher_banks
        for i in range(3):
            bank = hist_banks[i]
            hist_means.append(self._center_bank(bank))
            self._gram_add(gram, bank, self.hist_mix[mode][i], i)

        self.hist_banks.append(hist_banks)
        self.fisher_means.append(fisher_means)
        self.hist_means.append(hist_means)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _project_fisher(self, images, mode):
        pipeline = self.pipelines[mode]
        n = len(images)
        c = self.alpha.shape[1]
        weights = [
            torch.zeros((d, c), dtype=torch.float32, device=self.device)
            for d in pipeline.fisher_dims
        ]
        chunk = 512 if self.device.type == "cuda" else 64
        buffers = [
            torch.empty((chunk, d), dtype=self.storage_dtype, device=self.device)
            for d in pipeline.fisher_dims
        ]
        for outer in range(0, n, chunk):
            stop = min(n, outer + chunk)
            for start in range(outer, stop, pipeline.batch):
                end = min(stop, start + pipeline.batch)
                fishers, _ = pipeline.encode(images[start:end], need_hist=False)
                for i in range(3):
                    buffers[i][start - outer:end - outer].copy_(fishers[i])
                del fishers
            count = stop - outer
            alpha = self.alpha[outer:stop]
            for i in range(3):
                z = buffers[i][:count].float()
                z = _unit(z - self.fisher_means[mode][i])
                if self.device.type == "cuda":
                    z = z.half().float()
                weights[i].addmm_(z.T, alpha, alpha=self.linear_mix[mode][i])
                del z
        self.fisher_weights.append(weights)

    def _scores(self, images):
        b = len(images)
        kernel = torch.zeros(
            (b, self.n), device=self.device, dtype=torch.float32
        )
        scores = self.intercept[None, :].expand(b, -1).clone()
        for mode, pipeline in enumerate(self.pipelines):
            fishers, histograms = pipeline.encode(images)
            for i in range(3):
                fv = _unit(fishers[i] - self.fisher_means[mode][i])
                scores.addmm_(fv, self.fisher_weights[mode][i])
                hist = _unit(
                    histograms[i] - self.hist_means[mode][i]
                ).to(self.storage_dtype)
                bank = self.hist_banks[mode][i]
                if self.device.type == "cuda":
                    values = torch.mm(hist, bank.T, out_dtype=torch.float32)
                else:
                    values = hist @ bank.T
                kernel.add_(
                    self._hist_kernel(values, i), alpha=self.hist_mix[mode][i]
                )
            del fishers, histograms
        scores.addmm_(kernel, self.alpha)
        return scores

    def _prepare_inference(self, image):
        self.graph = None
        if self.device.type != "cuda":
            return
        torch.cuda.empty_cache()
        self.static_image = image.clone()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self.static_image).argmax(1)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.static_prediction = self._scores(self.static_image).argmax(1)
        self.graph = graph
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.__init__()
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
        self.storage_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        indices = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        targets = torch.zeros(
            (self.n, len(self.classes)), dtype=torch.float32, device=self.device
        )
        targets.scatter_(1, indices[:, None], 1.0)
        self.views = _Views(self.device)
        mode_mix = (0.34, 0.36, 0.30)
        self.linear_mix = tuple(
            tuple(m * w for w in (0.100, 0.178, 0.162)) for m in mode_mix
        )
        self.hist_mix = tuple(
            tuple(m * w for w in (0.095, 0.220, 0.245)) for m in mode_mix
        )
        gram = torch.zeros(
            (self.n, self.n), dtype=torch.float32, device=self.device
        )
        for mode in range(3):
            self._fit_pipeline(images, gram, mode)
        self.alpha, self.intercept = self._solve(gram, targets)
        del gram, targets, indices
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        for mode in range(3):
            self._project_fisher(images, mode)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        sample = images[:1].clone()
        del images
        self._prepare_inference(sample)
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
            np.ascontiguousarray(X), dtype=torch.uint8, device=self.device
        )
        if self.graph is not None:
            if len(images) == 1:
                self.static_image.copy_(images)
                self.graph.replay()
                index = int(self.static_prediction.item())
                return self.classes[index:index + 1].copy()
            result = torch.empty(
                len(images), device=self.device, dtype=torch.long
            )
            for i in range(len(images)):
                self.static_image.copy_(images[i:i + 1])
                self.graph.replay()
                result[i:i + 1].copy_(self.static_prediction)
            return self.classes[result.cpu().numpy()]
        results = [
            self._scores(images[i:i + 1]).argmax(1)
            for i in range(len(images))
        ]
        return self.classes[torch.cat(results).cpu().numpy()]
