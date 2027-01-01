import math
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min_(eps))


def _signed_root(x):
    return x.sign() * x.abs().sqrt_()


def _windows(x, size, stride=1, dilation=1):
    b, h, w, c = x.shape
    extent = (size - 1) * dilation + 1
    z = x.unfold(1, extent, stride).unfold(2, extent, stride)
    if dilation != 1:
        z = z[..., ::dilation, ::dilation]
    return z.permute(0, 1, 2, 4, 5, 3).reshape(
        b, z.shape[1], z.shape[2], size * size * c
    )


def _pool_matrix(side, width, stride, device):
    coordinates = torch.arange(side, device=device, dtype=torch.float32)
    centers = torch.arange(
        0, side - width + 1, stride, device=device, dtype=torch.float32
    )
    centers = centers + (width - 1) * 0.5
    delta = coordinates[None, :] - centers[:, None]
    weights = torch.exp(-0.5 * (delta / (width * 0.37)).square())
    weights.mul_(delta.abs() <= (width - 1) * 0.5)
    weights.div_(weights.sum(1, keepdim=True))
    return torch.einsum("ai,bj->abij", weights, weights).reshape(
        len(centers) ** 2, side ** 2
    ).contiguous()


def _spatial_matrix(side, grid, device, global_region=False, sigma=0.50):
    axis = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    delta = (axis[None, :] - centers[:, None]) * grid
    weights = torch.exp(-0.5 * (delta / sigma).square())
    weights.div_(weights.sum(0, keepdim=True))
    matrix = torch.einsum("ai,bj->abij", weights, weights).reshape(
        grid * grid, side * side
    )
    if global_region:
        matrix = torch.cat((torch.ones_like(matrix[:1]), matrix), dim=0)
    return (matrix / matrix.sum(1, keepdim=True)).contiguous()


def _random_indices(n, count, generator, device):
    return torch.randint(n, (count,), generator=generator, device=device)


class _PCA:
    def __init__(self, dimensions, whitening=0.65, floor=0.055):
        self.dimensions = dimensions
        self.whitening = whitening
        self.floor = floor

    def fit(self, x):
        x = x.reshape(-1, x.shape[-1])
        n, d = x.shape
        mean = x.mean(0)
        cov = torch.zeros((d, d), device=x.device, dtype=torch.float32)
        for start in range(0, n, 4096):
            z = x[start:start + 4096] - mean
            cov.addmm_(z.T, z)
        cov.div_(max(n - 1, 1))
        cov = (cov + cov.T) * 0.5
        values, basis = torch.linalg.eigh(cov)
        values = values.flip(0)[:self.dimensions].clamp_min_(1e-10)
        basis = basis.flip(1)[:, :self.dimensions]
        regularizer = values.mean() * self.floor
        scale = (values + regularizer).pow(-0.5 * self.whitening)
        self.matrix = (basis * scale[None, :]).contiguous()
        self.bias = -(mean @ self.matrix)
        self.scale = math.sqrt(self.matrix.shape[1])
        return self

    def transform(self, x):
        shape = x.shape
        z = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        z = _unit(z) * self.scale
        return z.reshape(*shape[:-1], -1)


def _spherical_kmeans(x, size, generator, iterations):
    x = _unit(x)
    n, d = x.shape
    device = x.device
    if n >= size:
        initial = torch.randperm(n, device=device, generator=generator)[:size]
    else:
        initial = _random_indices(n, size, generator, device)
    centers = x[initial].clone()
    batch_size = 8192 if size <= 1024 else 4096

    for iteration in range(iterations):
        totals = torch.zeros_like(centers)
        counts = torch.zeros(size, device=device)
        matrix = centers.T.contiguous()
        for start in range(0, n, batch_size):
            z = x[start:start + batch_size]
            assignment = (z @ matrix).argmax(1)
            totals.index_add_(0, assignment, z)
            counts.index_add_(
                0, assignment, torch.ones_like(assignment, dtype=x.dtype)
            )
        replacement = x[_random_indices(n, size, generator, device)]
        centers = torch.where(
            (counts >= 2)[:, None], _unit(totals), replacement
        )
    return centers.contiguous()


class _Vocabulary:
    def __init__(self, size, gap_scale=3.5):
        self.size = size
        self.gap_scale = gap_scale

    def fit(self, x, generator):
        z = _unit(x)
        centers = _spherical_kmeans(z, self.size, generator, 24)
        sample = z[:min(12288, len(z))]
        similarities = sample @ centers.T
        top = similarities.topk(min(12, self.size), dim=1).values
        gap = (top[:, 0] - top[:, min(7, self.size - 1)]).median()
        temperature = (gap / self.gap_scale).clamp(0.014, 0.082)
        self.matrix = (centers.T / temperature).contiguous()
        return self

    def encode(self, x):
        return (_unit(x) @ self.matrix).softmax(-1)


class _Fisher:
    def __init__(self, components, second_dims=15, temperature=1.45):
        self.k = components
        self.second_dims = second_dims
        self.temperature = temperature

    def _prepare(self):
        precision = self.variance.reciprocal()
        matrix = torch.cat(
            ((self.means * precision).T, (-0.5 * precision).T), dim=0
        )
        offset = self.prior.log() - 0.5 * (
            self.means.square() * precision + self.variance.log()
        ).sum(1)
        self.logit_matrix = (matrix / self.temperature).contiguous()
        self.logit_bias = (offset / self.temperature).contiguous()
        self.inv_std = precision.sqrt()
        self.inv_prior = self.prior.rsqrt()
        self.local_scale = self.inv_prior.sqrt()
        self.second_mean = self.means[:, :self.second_dims].contiguous()
        self.second_precision = precision[:, :self.second_dims].contiguous()

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        moments = torch.cat((z, z.square()), dim=1)
        logits = torch.addmm(self.logit_bias, moments, self.logit_matrix)
        return logits.softmax(-1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        n, self.d = x.shape
        device = x.device
        self.second_dims = min(self.d, self.second_dims)
        centers = _spherical_kmeans(x, self.k, generator, 17)
        global_variance = x.var(0, unbiased=False).clamp_min_(0.035)
        self.means = centers * (math.sqrt(self.d) * 0.70)
        self.variance = global_variance[None, :].expand(self.k, -1).clone() * 0.75
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)

        for iteration in range(19):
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

            denominator = counts[:, None].clamp_min(1e-5)
            means = sums / denominator
            variance = squares / denominator - means.square()
            variance = 0.86 * variance + 0.14 * global_variance[None, :]
            variance = torch.maximum(
                variance, 0.105 * global_variance[None, :] + 0.012
            )
            empty = counts < max(3.0, 0.008 * n / self.k)
            replacements = x[_random_indices(n, self.k, generator, device)]
            self.means = torch.where(empty[:, None], replacements * 0.72, means)
            self.variance = torch.where(
                empty[:, None], global_variance[None, :] * 0.75, variance
            )
            self.prior = counts + 0.005 * n / self.k
            self.prior.div_(self.prior.sum())

        self._prepare()
        self.output_dims = self.k * (1 + self.d + self.second_dims)
        return self

    def encode(self, x, spatial, q):
        b, length, d = x.shape
        regions = spatial.shape[0]
        weighted = q.transpose(1, 2)[:, None, :, :] * spatial[None, :, None, :]
        weighted = weighted.reshape(b, regions * self.k, length)
        sd = self.second_dims
        moments = torch.cat((x, x[..., :sd].square()), dim=-1)
        stats = torch.bmm(weighted, moments).reshape(b, regions, self.k, d + sd)
        mass = weighted.sum(-1).reshape(b, regions, self.k, 1)
        raw = stats[..., :d]
        first = (raw - mass * self.means) * self.inv_std
        second = (
            stats[..., d:]
            - 2.0 * raw[..., :sd] * self.second_mean
            + mass * self.second_mean.square()
        ) * self.second_precision - mass
        zero = (mass - self.prior[None, None, :, None]) * 2.0
        fv = torch.cat((zero, first, second * 0.7071067811865476), dim=-1)
        fv.mul_(self.inv_prior[None, None, :, None])
        fv = _signed_root(fv)
        fv.mul_(torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.045))
        fv = _unit(fv.flatten(2))
        fv[:, 0].mul_(1.25)
        return _unit(fv.flatten(1))

    def local(self, x, q, pool, dimensions):
        b, length, d = x.shape
        z = x[..., :dimensions]
        weighted = (q[..., None] * z[:, :, None, :]).reshape(
            b, length, self.k * dimensions
        )
        raw = torch.matmul(pool, weighted).reshape(
            b, pool.shape[0], self.k, dimensions
        )
        mass = torch.matmul(pool, q)
        residual = (raw - mass[..., None] * self.means[:, :dimensions])
        residual.mul_(self.inv_std[:, :dimensions])
        residual.mul_(self.local_scale[None, None, :, None])
        return _unit(_signed_root(residual).flatten(2))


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
        angles = torch.arange(8, device=device, dtype=torch.float32)
        unsigned = angles * (math.pi / 8)
        signed = angles * (math.pi / 4)
        self.unsigned = torch.stack((unsigned.cos(), unsigned.sin()), dim=0)
        self.signed = torch.stack((signed.cos(), signed.sin()), dim=0)
        if mode == 0:
            self.side = 27
            self.width = 5
        elif mode == 1:
            self.side = 24
            self.width = 4
        else:
            self.side = 29
            self.width = 3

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
        gx = gx * 0.72 + dx.mean(-1, keepdim=True) * 0.28
        gy = gy * 0.72 + dy.mean(-1, keepdim=True) * 0.28
        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        direction = torch.cat((gx, gy), dim=-1) / magnitude

        unsigned = (direction @ self.unsigned).square()
        unsigned = unsigned.square().square().square()
        unsigned.div_(unsigned.sum(-1, keepdim=True).clamp_min_(1e-8))
        signed = (direction @ self.signed).clamp_min_(0)
        signed = signed.square().square()
        signed.div_(signed.sum(-1, keepdim=True).clamp_min_(1e-8))
        return torch.cat((unsigned, signed * 0.72), dim=-1) * magnitude

    def _raw_color(self, opponent):
        patches = _windows(opponent, 6).reshape(len(opponent), 27, 27, 36, 3)
        mean = patches.mean(3, keepdim=True)
        residual = patches - mean
        variance = residual.square().mean((3, 4), keepdim=True)
        residual.mul_(torch.rsqrt(variance + 0.0012))
        color = mean.squeeze(3)
        brightness = (color[..., :1] - 0.86) * 3.6
        chroma = color[..., 1:] * 9.0
        contrast = (variance.squeeze(3) + 0.00025).log() * 0.48
        return torch.cat(
            (residual.flatten(3), brightness, chroma, contrast), dim=-1
        )

    def _hog(self, x, opponent):
        gradient = self._gradients(x)
        pixel = torch.cat((gradient, opponent, opponent.square()), dim=-1)
        cells = pixel.unfold(1, 3, 1).unfold(2, 3, 1).mean((-1, -2))
        patches = _windows(cells, 4, dilation=2)
        patches = patches.reshape(len(x), 24, 24, 16, 22)
        hog = patches[..., :16]
        hog = hog / (hog.sum((3, 4), keepdim=True) + 0.03)
        hog = _unit(hog.clamp_min_(0).sqrt_().flatten(3))
        color = patches[..., 16:19]
        mean = color.mean(3, keepdim=True)
        variance = (
            patches[..., 19:22].mean(3, keepdim=True) - mean.square()
        ).clamp_min_(0)
        variation = (color - mean) * torch.rsqrt(
            variance.mean(-1, keepdim=True) + 0.002
        )
        brightness = (mean[..., 0] - 0.86) * 0.35
        chroma = mean[..., 1:].squeeze(3) * 0.83
        contrast = (variance.squeeze(3) + 0.0007).log() * 0.043
        return torch.cat(
            (hog, variation.flatten(3) * 0.065, brightness, chroma, contrast),
            dim=-1,
        )

    def _fine(self, x, opponent):
        patches = _windows(opponent, 4).reshape(len(x), 29, 29, 16, 3)
        mean = patches.mean(3, keepdim=True)
        residual = patches - mean
        variance = residual.square().mean(3, keepdim=True)
        joint = variance.mean(-1, keepdim=True)
        residual.mul_(torch.rsqrt(0.65 * joint + 0.35 * variance + 0.0013))
        gradients = self._gradients(x)[..., :8]
        cells = gradients.unfold(1, 2, 1).unfold(2, 2, 1).mean((-1, -2))
        hog = _windows(cells, 2, dilation=2)
        hog = _unit(hog.clamp_min_(0).sqrt_())
        color = mean.squeeze(3)
        brightness = (color[..., :1] - 0.86) * 2.1
        chroma = color[..., 1:] * 6.7
        contrast = (variance.squeeze(3) + 0.0005).log() * 0.31
        return torch.cat(
            (residual.flatten(3), hog * 4.2, brightness, chroma, contrast),
            dim=-1,
        )

    def raw(self, images):
        x = images.float() * (1.0 / 255.0)
        opponent = x @ self.opponent
        if self.mode == 0:
            return self._raw_color(opponent)
        if self.mode == 1:
            return self._hog(x, opponent)
        return self._fine(x, opponent)


class _Level:
    def __init__(
        self, side, dimensions, whitening, components, words, temperature,
        grid, device, pool_width=None, pool_stride=1, local_dims=8,
        pool_dimensions=112, gap_scale=3.5
    ):
        self.side = side
        self.pca = _PCA(dimensions, whitening, 0.06)
        self.fisher = _Fisher(components, 15, temperature)
        self.vocabulary = _Vocabulary(words, gap_scale)
        self.spatial = _spatial_matrix(side, 2, device, True, 0.53)
        self.hist_spatial = _spatial_matrix(
            side, grid, device, grid == 2, 0.47
        )
        self.hist_regions = self.hist_spatial.shape[0]
        self.local_dims = local_dims
        self.pool = None
        if pool_width is not None:
            self.pool = _pool_matrix(side, pool_width, pool_stride, device)
            self.pool_side = math.isqrt(self.pool.shape[0])
            self.pool_pca = _PCA(pool_dimensions, 0.58, 0.065)
            self.combined_pool = torch.cat((self.hist_spatial, self.pool), dim=0)
        else:
            self.combined_pool = self.hist_spatial

    def fit(self, samples, generator):
        self.pca.fit(samples)
        z = self.pca.transform(samples)
        self.fisher.fit(z, generator)
        self.vocabulary.fit(z, generator)
        self.fisher_dims = self.fisher.output_dims * self.spatial.shape[0]
        self.hist_dims = self.vocabulary.size * self.hist_regions

    def transform(self, x):
        z = self.pca.transform(x)
        return z.reshape(len(z), -1, z.shape[-1])

    def _local_input(self, z, q, histogram):
        histogram = _unit(histogram.clamp_min_(0).sqrt_())
        residual = self.fisher.local(z, q, self.pool, self.local_dims)
        return torch.cat((histogram, residual * 0.72), dim=-1)

    def pooled_input(self, x):
        z = self.transform(x)
        q = self.fisher.posterior(z)
        words = self.vocabulary.encode(z)
        histogram = torch.matmul(self.pool, words)
        return self._local_input(z, q, histogram)

    def next_input(self, pooled):
        reduced = self.pool_pca.transform(pooled)
        reduced = reduced.reshape(len(reduced), self.pool_side, self.pool_side, -1)
        return _windows(reduced, 3)

    def forward(self, x):
        z = self.transform(x)
        q = self.fisher.posterior(z)
        fisher = self.fisher.encode(z, self.spatial, q)
        words = self.vocabulary.encode(z)
        histograms = torch.matmul(self.combined_pool, words)
        del words
        histogram = histograms[:, :self.hist_regions]
        histogram = _unit(histogram.clamp_min(0).sqrt())
        if self.hist_regions == 5:
            histogram[:, 0].mul_(1.2)
        histogram = _unit(histogram.flatten(1))
        if self.pool is None:
            return fisher, histogram, None
        pooled = self._local_input(z, q, histograms[:, self.hist_regions:])
        return fisher, histogram, self.next_input(pooled)


class _Pipeline:
    def __init__(self, mode, device, generator):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.descriptor = _Descriptor(mode, device)
        first = _Level(
            self.descriptor.side, 48, (0.80, 0.61, 0.76)[mode],
            64, 1024, 1.38, 4, device,
            pool_width=self.descriptor.width, pool_stride=2,
            local_dims=8, pool_dimensions=112, gap_scale=3.65,
        )
        second = _Level(
            first.pool_side - 2, 96, 0.67,
            128, 2048, 1.68, 3, device,
            pool_width=3, pool_stride=1,
            local_dims=8, pool_dimensions=144, gap_scale=3.45,
        )
        third = _Level(
            second.pool_side - 2, 112, 0.63,
            128, 3072, 1.78, 2, device, gap_scale=3.3,
        )
        self.levels = [first, second, third]
        self.sample_batch = (36, 28, 32)[mode]
        self.batch = (12, 10, 10)[mode]
        self.view_weights = torch.tensor(
            [2.5, 1.0, 1.0, 1.0, 1.0] * 2,
            dtype=torch.float32, device=device
        )
        self.view_weights.div_(self.view_weights.sum())
        offsets = ((0, 0), (2, 1), (-2, -1), (1, -2), (-1, 2))
        coordinates = torch.arange(32, device=device)
        rows = []
        columns = []
        for dy, dx in offsets:
            yy = coordinates + dy
            xx = coordinates + dx
            yy = torch.where(yy < 0, -yy, yy)
            xx = torch.where(xx < 0, -xx, xx)
            yy = torch.where(yy >= 32, 62 - yy, yy)
            xx = torch.where(xx >= 32, 62 - xx, xx)
            rows.append(yy)
            columns.append(xx)
        self.rows = torch.stack(rows)[:, :, None]
        self.columns = torch.stack(columns)[:, None, :]

    def _sample(self, images, transform, count, per_image):
        n = min(len(images), (count + per_image - 1) // per_image)
        permutation = torch.randperm(
            len(images), generator=self.generator, device=self.device
        )[:n]
        samples = []
        for start in range(0, n, self.sample_batch):
            batch = images[permutation[start:start + self.sample_batch]]
            flip = torch.rand(
                (len(batch), 1, 1, 1), generator=self.generator, device=self.device
            ) < 0.5
            batch = torch.where(flip, batch.flip(2), batch)
            z = transform(batch)
            z = z.reshape(len(batch), -1, z.shape[-1])
            indices = torch.randint(
                z.shape[1], (len(batch), per_image),
                generator=self.generator, device=self.device
            )
            selected = z.gather(1, indices[..., None].expand(-1, -1, z.shape[-1]))
            samples.append(selected.flatten(0, 1).contiguous())
        return torch.cat(samples, dim=0)[:count]

    def _level_input(self, images, index):
        x = self.descriptor.raw(images)
        for level in self.levels[:index]:
            x = level.next_input(level.pooled_input(x))
        return x

    def _level_pool(self, images, index):
        x = self._level_input(images, index)
        return self.levels[index].pooled_input(x)

    def fit(self, images):
        dims = []
        sample_sizes = (156000, 128000, 112000)
        per_image = (30, 24, 20)
        for index, level in enumerate(self.levels):
            samples = self._sample(
                images,
                lambda batch, i=index: self._level_input(batch, i),
                sample_sizes[index], per_image[index]
            )
            level.fit(samples, self.generator)
            del samples
            dims.extend((level.fisher_dims, level.hist_dims))
            if level.pool is not None:
                pooled = self._sample(
                    images,
                    lambda batch, i=index: self._level_pool(batch, i),
                    76000 if index == 0 else 64000,
                    20 if index == 0 else 16
                )
                level.pool_pca.fit(pooled)
                del pooled
        self.dims = tuple(dims)
        return self

    def _views(self, images):
        views = images[:, self.rows, self.columns, :]
        views = views.permute(1, 0, 2, 3, 4)
        views = torch.cat((views, views.flip(3)), dim=0)
        return views.reshape(-1, 32, 32, 3).contiguous()

    def _average(self, x, n):
        views = x.reshape(10, n, -1)
        pooled = (views * self.view_weights[:, None, None]).sum(0)
        return _unit(pooled)

    def encode(self, images):
        n = len(images)
        views = self._views(images)
        x = self.descriptor.raw(views)
        del views
        blocks = []
        for level in self.levels:
            fisher, hist, x = level.forward(x)
            blocks.append(self._average(fisher, n))
            blocks.append(self._average(hist, n))
            del fisher, hist
        return blocks


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.means = []
        self.linear = []
        self.kernel_banks = []

    def _center(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        for start in range(0, n, 512):
            mean.add_(bank[start:start + 512].float().sum(0))
        mean.div_(n)
        for start in range(0, n, 512):
            z = bank[start:start + 512].float()
            bank[start:start + 512].copy_(_unit(z - mean))
        return mean

    def _product(self, a, b):
        if self.device.type == "cuda":
            return torch.mm(a, b, out_dtype=torch.float32)
        return torch.mm(a, b)

    def _add_gram(self, gram, banks, weights, nonlinear_weight):
        n = len(gram)
        block = 1536 if self.device.type == "cuda" else 256
        for start in range(0, n, block):
            end = min(n, start + block)
            destination = gram[start:end]
            hist_similarity = torch.zeros(
                (end - start, n), device=self.device, dtype=torch.float32
            )
            for index, (bank, weight) in enumerate(zip(banks, weights)):
                values = self._product(bank[start:end], bank.T)
                destination.add_(values, alpha=weight)
                if index == 3:
                    hist_similarity.add_(values, alpha=0.53)
                elif index == 5:
                    hist_similarity.add_(values, alpha=0.47)
                del values
            hist_similarity.square_()
            destination.add_(hist_similarity, alpha=nonlinear_weight)
            del hist_similarity

    def _solve(self, gram, targets):
        gram.diagonal().add_(0.075)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.30)
            factor = torch.linalg.cholesky(gram)
        y = torch.linalg.solve_triangular(factor, targets, upper=False)
        return torch.linalg.solve_triangular(
            factor.T, y, upper=True
        ).contiguous()

    def _make_banks(self, images, pipeline):
        banks = [
            torch.empty(
                (len(images), d), device=self.device, dtype=self.storage_dtype
            )
            for d in pipeline.dims
        ]
        for start in range(0, len(images), pipeline.batch):
            end = min(len(images), start + pipeline.batch)
            features = pipeline.encode(images[start:end])
            for bank, z in zip(banks, features):
                bank[start:end].copy_(z)
            del features, z
        return banks

    def _compress(self, images, pipeline, means, weights):
        n = len(images)
        classes = self.alpha.shape[1]
        coefficients = [
            torch.zeros(
                (d, classes), dtype=torch.float32, device=self.device
            )
            for d in pipeline.dims
        ]
        kernel_banks = [
            torch.empty(
                (n, pipeline.dims[i]), device=self.device, dtype=self.storage_dtype
            )
            for i in (3, 5)
        ]
        chunk_size = pipeline.batch * 16
        feature_buffers = [
            torch.empty(
                (chunk_size, d), device=self.device, dtype=self.storage_dtype
            )
            for d in pipeline.dims
        ]
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            for pos in range(start, end, pipeline.batch):
                stop = min(end, pos + pipeline.batch)
                blocks = pipeline.encode(images[pos:stop])
                for index, (z, mean, buffer) in enumerate(
                    zip(blocks, means, feature_buffers)
                ):
                    z = z.to(self.storage_dtype).float()
                    normalized = _unit(z - mean)
                    buffer[pos - start:stop - start].copy_(normalized)
                del blocks, z, normalized

            alpha = self.alpha[start:end]
            for index, (buffer, coefficient, weight) in enumerate(
                zip(feature_buffers, coefficients, weights)
            ):
                features = buffer[:end - start]
                coefficient.addmm_(features.float().T, alpha, alpha=weight)
                if index == 3:
                    kernel_banks[0][start:end].copy_(features)
                elif index == 5:
                    kernel_banks[1][start:end].copy_(features)
        return coefficients, kernel_banks

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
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
        self.pipelines = []
        self.means = []
        self.linear = []
        self.kernel_banks = []
        self.alpha = None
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
        self.mode_weights = (0.36, 0.35, 0.29)
        block_weights = (
            (0.105, 0.075, 0.225, 0.165, 0.265, 0.165),
            (0.115, 0.075, 0.235, 0.165, 0.250, 0.160),
            (0.090, 0.070, 0.235, 0.170, 0.270, 0.165),
        )
        self.weights = [
            tuple(0.86 * mode_weight * w for w in block)
            for mode_weight, block in zip(self.mode_weights, block_weights)
        ]
        self.nonlinear_weights = tuple(0.14 * w for w in self.mode_weights)

        gram = torch.zeros(
            (self.n, self.n), device=self.device, dtype=torch.float32
        )
        for mode in range(3):
            pipeline = _Pipeline(mode, self.device, self.generator)
            pipeline.fit(images)
            self.pipelines.append(pipeline)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            banks = self._make_banks(images, pipeline)
            means = [self._center(bank) for bank in banks]
            self.means.append(means)
            self._add_gram(
                gram, banks, self.weights[mode], self.nonlinear_weights[mode]
            )
            del banks
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        self.alpha = self._solve(gram, targets)
        del gram, targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        for pipeline, means, weights in zip(
            self.pipelines, self.means, self.weights
        ):
            coefficients, banks = self._compress(images, pipeline, means, weights)
            self.linear.append(coefficients)
            self.kernel_banks.append(banks)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        del images
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    def _scores(self, images):
        b = len(images)
        scores = self.class_mean.expand(b, -1).clone()
        similarity = torch.zeros(
            (b, self.n), device=self.device, dtype=torch.float32
        )
        for pipeline, means, coefficients, banks, weight in zip(
            self.pipelines,
            self.means,
            self.linear,
            self.kernel_banks,
            self.nonlinear_weights,
        ):
            blocks = pipeline.encode(images)
            local_similarity = None
            for index, (z, mean, coefficient) in enumerate(
                zip(blocks, means, coefficients)
            ):
                z = z.to(self.storage_dtype).float()
                z = _unit(z - mean).to(self.storage_dtype)
                scores.addmm_(z.float(), coefficient)
                if index == 3:
                    local_similarity = self._product(z, banks[0].T)
                    local_similarity.mul_(0.53)
                elif index == 5:
                    local_similarity.add_(self._product(z, banks[1].T), alpha=0.47)
            similarity.add_(local_similarity.square_(), alpha=weight)
            del blocks, local_similarity
        scores.addmm_(similarity, self.alpha)
        return scores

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
        if len(images) == 1:
            indices = self._scores(images).argmax(1).cpu().numpy()
        else:
            indices = torch.cat(
                [self._scores(images[i:i + 1]).argmax(1) for i in range(len(images))]
            ).cpu().numpy()
        return self.classes[indices]
