import math
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min(eps))


def _signed_root(x):
    return x.sign() * x.abs().sqrt()


def _windows(x, size, stride=1):
    b, h, w, c = x.shape
    y = x.unfold(1, size, stride).unfold(2, size, stride)
    return y.permute(0, 1, 2, 4, 5, 3).reshape(
        b, y.shape[1], y.shape[2], size * size * c
    )


def _pool_matrix(side, width, stride, device):
    coords = torch.arange(side, device=device, dtype=torch.float32)
    centers = torch.arange(
        0, side - width + 1, stride, device=device, dtype=torch.float32
    ) + (width - 1) * 0.5
    delta = coords[None, :] - centers[:, None]
    weights = torch.exp(-0.5 * (delta / (0.40 * width)) ** 2)
    weights.mul_(delta.abs() <= (width - 1) * 0.5)
    weights.div_(weights.sum(1, keepdim=True))
    return torch.einsum("ai,bj->abij", weights, weights).reshape(
        len(centers) ** 2, side ** 2
    ).contiguous()


def _spatial_matrix(side, grid, device, global_region=False):
    axis = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (
        torch.arange(grid, device=device, dtype=torch.float32) + 0.5
    ) / grid
    distance = (axis[None, :] - centers[:, None]) * grid
    weights = torch.exp(-0.5 * (distance / 0.55) ** 2)
    weights.div_(weights.sum(0, keepdim=True))
    spatial = torch.einsum("ai,bj->abij", weights, weights).reshape(
        grid * grid, side * side
    )
    if global_region:
        spatial = torch.cat((torch.ones_like(spatial[:1]), spatial), 0)
    return (spatial / spatial.sum(1, keepdim=True)).contiguous()


def _resize_matrix(device):
    positions = torch.arange(32, device=device, dtype=torch.float32)
    source = (positions - 15.5) * (27.5 / 32.0) + 15.5
    matrix = (1.0 - (source[:, None] - positions[None, :]).abs()).clamp_min_(0)
    return (matrix / matrix.sum(1, keepdim=True)).contiguous()


def _zoom(x, matrix):
    b = len(x)
    z = x.permute(0, 3, 1, 2).reshape(b * 3, 32, 32)
    z = torch.matmul(matrix, z)
    z = torch.matmul(z, matrix.T)
    return z.reshape(b, 3, 32, 32).permute(0, 2, 3, 1).contiguous()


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
        for start in range(0, n, 8192):
            z = x[start:start + 8192] - mean
            covariance.addmm_(z.T, z)
        covariance.div_(max(n - 1, 1))
        covariance = (covariance + covariance.T) * 0.5
        values, vectors = torch.linalg.eigh(covariance)
        values = values.flip(0)[:self.dims].clamp_min_(1e-10)
        vectors = vectors.flip(1)[:, :self.dims]
        regularizer = values.mean() * self.floor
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


def _spherical_kmeans(x, k, generator, iterations=20):
    x = _unit(x.reshape(-1, x.shape[-1])).contiguous()
    n, d = x.shape
    device = x.device
    if n >= k:
        initial = torch.randperm(n, generator=generator, device=device)[:k]
    else:
        initial = torch.randint(n, (k,), generator=generator, device=device)
    centers = x[initial].clone()
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, device=device, dtype=x.dtype)
        matrix = centers.T.contiguous()
        for start in range(0, n, 8192):
            batch = x[start:start + 8192]
            scores = batch @ matrix
            labels = scores.argmax(1)
            sums.index_add_(0, labels, batch)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=x.dtype))
        replacements = x[
            torch.randint(n, (k,), generator=generator, device=device)
        ]
        centers = torch.where(
            (counts > 0)[:, None], _unit(sums), replacements
        )
    return centers.contiguous()


class _Fisher:
    def __init__(self, components, second_dims, temperature):
        self.k = components
        self.second_dims = second_dims
        self.temperature = temperature

    def _prepare(self, temperature):
        inverse = self.variance.reciprocal()
        linear = self.means * inverse
        quadratic = -0.5 * inverse
        offset = self.prior.log() - 0.5 * (
            self.means.square() * inverse + self.variance.log()
        ).sum(1)
        self.matrix = (
            torch.cat((linear, quadratic), 1).T / temperature
        ).contiguous()
        self.bias = (offset / temperature).contiguous()
        self.inv_std = inverse.sqrt()
        self.inv_prior = self.prior.rsqrt()
        self.local_scale = self.inv_prior.sqrt()
        self.second_inverse = inverse[:, :self.second_dims].contiguous()
        self.second_mean = self.means[:, :self.second_dims].contiguous()
        self.second_mean_sq = self.second_mean.square()

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        expanded = torch.cat((z, z.square()), 1)
        logits = torch.addmm(self.bias, expanded, self.matrix)
        return logits.softmax(1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        n, self.d = x.shape
        self.second_dims = min(self.second_dims, self.d)
        device = x.device
        centers = _spherical_kmeans(x, self.k, generator, 17)
        self.means = centers * (0.72 * math.sqrt(self.d))
        global_var = x.var(0, unbiased=False).clamp_min_(0.035)
        self.variance = global_var[None, :].expand(self.k, -1).clone() * 0.65
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)
        for iteration in range(21):
            temperature = 1.12 if iteration < 5 else 1.035
            self._prepare(temperature)
            counts = torch.zeros(self.k, device=device)
            sums = torch.zeros_like(self.means)
            squares = torch.zeros_like(self.means)
            for start in range(0, n, 8192):
                batch = x[start:start + 8192]
                q = self.posterior(batch)
                counts.add_(q.sum(0))
                sums.addmm_(q.T, batch)
                squares.addmm_(q.T, batch.square())
            denom = counts[:, None].clamp_min(1e-6)
            means = sums / denom
            variance = squares / denom - means.square()
            variance = 0.90 * variance + 0.10 * global_var[None, :]
            variance = torch.maximum(
                variance, 0.075 * global_var[None, :] + 0.012
            )
            empty = counts < max(2.0, 0.006 * n / self.k)
            replacements = x[
                torch.randint(n, (self.k,), device=device, generator=generator)
            ]
            self.means = torch.where(
                empty[:, None], replacements * 0.78, means
            )
            self.variance = torch.where(
                empty[:, None], global_var[None, :] * 0.68, variance
            )
            self.prior = counts + 0.006 * n / self.k
            self.prior.div_(self.prior.sum())
        self._prepare(self.temperature)
        self.output_dims = self.k * (1 + self.d + self.second_dims)
        return self

    def encode(self, x, spatial, q=None):
        b, length, d = x.shape
        if q is None:
            q = self.posterior(x)
        regions = spatial.shape[0]
        weighted = q.transpose(1, 2)[:, None, :, :] * spatial[None, :, None, :]
        weighted = weighted.reshape(b, regions * self.k, length)
        moments = torch.cat(
            (x, x[:, :, :self.second_dims].square()), dim=2
        )
        statistics = torch.bmm(weighted, moments).reshape(
            b, regions, self.k, d + self.second_dims
        )
        mass = weighted.sum(2).reshape(b, regions, self.k, 1)
        raw = statistics[..., :d]
        first = (raw - mass * self.means) * self.inv_std
        second = (
            statistics[..., d:]
            - 2.0 * raw[..., :self.second_dims] * self.second_mean
            + mass * self.second_mean_sq
        ) * self.second_inverse - mass
        zero = (mass - self.prior[None, None, :, None]) * 1.35
        fv = torch.cat((zero, first, second * 0.7071067811865476), -1)
        fv.mul_(self.inv_prior[None, None, :, None])
        fv = _signed_root(fv)
        fv = fv * torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.18)
        fv = _unit(fv.flatten(2))
        if regions == 5:
            fv[:, 0].mul_(1.32)
        return _unit(fv.flatten(1))

    def local_statistics(self, x, q, pooling, dims):
        b, length, d = x.shape
        z = x[:, :, :dims]
        products = q[:, :, :, None] * z[:, :, None, :]
        products = products.reshape(b, length, self.k * dims)
        first = torch.matmul(pooling, products).reshape(
            b, pooling.shape[0], self.k, dims
        )
        mass = torch.matmul(pooling, q)
        first = (
            first - mass[..., None] * self.means[:, :dims]
        ) * self.inv_std[:, :dims]
        first.mul_(self.local_scale[None, None, :, None])
        return _unit(_signed_root(first).flatten(2))


class _Vocabulary:
    def __init__(self, size, entropy):
        self.size = size
        self.entropy = entropy

    def fit(self, x, generator):
        z = _unit(x.reshape(-1, x.shape[-1]))
        centers = _spherical_kmeans(z, self.size, generator, 23)
        sample = z[:min(len(z), 8192)]
        similarities = sample @ centers.T
        top = similarities.topk(min(64, self.size), dim=1).values
        top = top - top[:, :1]
        low = 0.005
        high = 0.16
        for iteration in range(13):
            midpoint = (low + high) * 0.5
            logits = top / midpoint
            logp = logits.log_softmax(1)
            entropy = -(logp.exp() * logp).sum(1).mean().item()
            if entropy < self.entropy:
                low = midpoint
            else:
                high = midpoint
        self.temperature = (low + high) * 0.5
        self.matrix = (centers.T / self.temperature).contiguous()
        return self

    def encode(self, x):
        return (_unit(x) @ self.matrix).softmax(-1)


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
            math.pi / 8
        )
        self.directions = torch.stack((angles.cos(), angles.sin()), 0)
        angles = torch.arange(8, device=device, dtype=torch.float32) * (
            math.pi / 4
        )
        self.signed_directions = torch.stack((angles.cos(), angles.sin()), 0)
        self.side = (27, 25, 21)[mode]
        self.pool_width = 5
        self.pool_stride = 2

    def _gradient_pixels(self, x, opponent):
        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        dx[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        dx[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        dy[:, 1:-1] = x[:, 2:] - x[:, :-2]
        dy[:, 0] = x[:, 1] - x[:, 0]
        dy[:, -1] = x[:, -1] - x[:, -2]
        strength = dx.square() + dy.square()
        strongest = strength.argmax(-1, keepdim=True)
        gx = dx.gather(-1, strongest)
        gy = dy.gather(-1, strongest)
        if self.mode == 2:
            gx = 0.40 * gx + 0.60 * dx.mean(-1, keepdim=True)
            gy = 0.40 * gy + 0.60 * dy.mean(-1, keepdim=True)
        magnitude = (gx.square() + gy.square() + 1e-10).sqrt()
        direction = torch.cat((gx, gy), -1) / magnitude
        unsigned = (direction @ self.directions).square()
        unsigned = unsigned.square().square().square()
        unsigned.div_(unsigned.sum(-1, keepdim=True).clamp_min(1e-8))
        signed = (direction @ self.signed_directions).clamp_min_(0)
        signed = signed.square().square()
        signed.div_(signed.sum(-1, keepdim=True).clamp_min(1e-8))
        gradients = torch.cat((unsigned, signed * 0.65), -1) * magnitude
        return torch.cat((gradients, opponent, opponent.square()), -1)

    def raw(self, x):
        opponent = x @ self.opponent
        b = len(x)
        if self.mode == 0:
            patches = _windows(opponent, 6).reshape(b, 27, 27, 36, 3)
            means = patches.mean(3, keepdim=True)
            residual = patches - means
            variance = residual.square().mean((3, 4), keepdim=True)
            residual = residual * torch.rsqrt(variance + 0.0015)
            colors = means.squeeze(3)
            colors = torch.cat(
                (
                    (colors[..., :1] - 0.86) * 4.0,
                    colors[..., 1:] * 10.5,
                ),
                -1,
            )
            contrast = (variance.squeeze(3) + 0.00025).log() * 0.65
            return torch.cat((residual.flatten(3), colors, contrast), -1)

        pixel = self._gradient_pixels(x, opponent)
        cell = 2 if self.mode == 1 else 3
        cells = pixel.unfold(1, cell, 1).unfold(2, cell, 1).mean((-1, -2))
        span = 3 * cell + 1
        patches = cells.unfold(1, span, 1).unfold(2, span, 1)
        patches = patches[..., ::cell, ::cell]
        patches = patches.permute(0, 1, 2, 4, 5, 3).reshape(
            b, self.side, self.side, 16, 22
        )
        hog = patches[..., :16]
        hog = hog / (hog.sum((3, 4), keepdim=True) + 0.045)
        hog = _unit(hog.clamp_min_(0).sqrt_().flatten(3))
        color = patches[..., 16:19]
        mean = color.mean(3, keepdim=True)
        variance = (
            patches[..., 19:22].mean(3, keepdim=True) - mean.square()
        ).clamp_min_(0)
        variation = (color - mean) * torch.rsqrt(
            variance.mean(-1, keepdim=True) + 0.0022
        )
        variation = variation.flatten(3)
        brightness = mean[..., 0] - 0.86
        chroma = mean[..., 1:].squeeze(3)
        contrast = (variance.squeeze(3) + 0.0007).log()
        if self.mode == 1:
            return torch.cat(
                (
                    hog,
                    variation * 0.065,
                    brightness * 0.38,
                    chroma * 0.91,
                    contrast * 0.047,
                ),
                -1,
            )
        return torch.cat(
            (
                hog,
                variation * 0.047,
                brightness * 0.22,
                chroma * 0.58,
                contrast * 0.038,
            ),
            -1,
        )


class _Level:
    def __init__(
        self,
        side,
        dims,
        components,
        second_dims,
        vocab_size,
        grid,
        device,
        whitening,
        temperature,
        entropy,
        local_dims,
        pool_width,
        pool_stride,
        pooled_dims,
        window,
    ):
        self.side = side
        self.pca = _PCA(dims, whitening, 0.052)
        self.fisher = _Fisher(components, second_dims, temperature)
        self.vocab = _Vocabulary(vocab_size, entropy)
        self.fisher_spatial = _spatial_matrix(side, 2, device, True)
        self.hist_spatial = _spatial_matrix(side, grid, device, grid == 2)
        self.hist_dims = self.hist_spatial.shape[0] * vocab_size
        self.local_dims = local_dims
        self.window = window
        if window:
            self.pooling = _pool_matrix(side, pool_width, pool_stride, device)
            self.pooled_side = math.isqrt(self.pooling.shape[0])
            self.pool_pca = _PCA(pooled_dims, 0.60, 0.045)
            self.next_side = self.pooled_side - window + 1

    def fit(self, sample, generator):
        self.pca.fit(sample)
        x = self.pca.transform(sample)
        self.fisher.fit(x, generator)
        self.vocab.fit(x, generator)
        self.fisher_dims = self.fisher.output_dims * 5

    def transform(self, x):
        z = self.pca.transform(x)
        return z.reshape(len(z), -1, z.shape[-1])

    def pooled(self, x, q, words):
        hist = torch.matmul(self.pooling, words)
        hist = _unit(hist.clamp_min_(0).sqrt_())
        local = self.fisher.local_statistics(
            x, q, self.pooling, self.local_dims
        )
        return torch.cat((hist, local * 0.76), -1)

    def next_input(self, pooled):
        z = self.pool_pca.transform(pooled)
        z = z.reshape(len(z), self.pooled_side, self.pooled_side, -1)
        return _windows(z, self.window)

    def histogram(self, words):
        hist = torch.matmul(self.hist_spatial, words)
        hist = _unit(hist.clamp_min_(0).sqrt_())
        if self.hist_spatial.shape[0] == 5:
            hist[:, 0].mul_(1.25)
        return _unit(hist.flatten(1))


class _Pipeline:
    def __init__(self, mode, device, generator, resize):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.resize = resize
        self.descriptor = _Descriptor(mode, device)
        first = _Level(
            self.descriptor.side,
            48,
            96,
            31,
            1536,
            3,
            device,
            (0.80, 0.64, 0.62)[mode],
            1.34,
            2.55,
            8,
            5,
            2,
            112,
            3,
        )
        second = _Level(
            first.next_side,
            80,
            128,
            31,
            2048,
            3,
            device,
            0.66,
            1.48,
            2.65,
            8,
            3,
            1,
            112,
            2,
        )
        third = _Level(
            second.next_side,
            80,
            64,
            15,
            2048,
            2,
            device,
            0.62,
            1.52,
            2.75,
            0,
            0,
            0,
            0,
            0,
        )
        self.levels = (first, second, third)
        self.batch = (16, 16, 20)[mode]
        self.sample_batch = 32
        self.view_weights = (1.0, 0.80)

    def _random_views(self, batch):
        batch = batch.float().mul_(1.0 / 255.0)
        flip = torch.rand(
            len(batch), 1, 1, 1, device=self.device, generator=self.generator
        ) < 0.5
        batch = torch.where(flip, batch.flip(2), batch)
        zoom = torch.rand(
            len(batch), 1, 1, 1, device=self.device, generator=self.generator
        ) < 0.40
        return torch.where(zoom, _zoom(batch, self.resize), batch)

    def _sample(self, images, stage, pooled, count, per_image):
        n = min(len(images), (count + per_image - 1) // per_image)
        indices = torch.randperm(
            len(images), device=self.device, generator=self.generator
        )[:n]
        samples = []
        for start in range(0, n, self.sample_batch):
            batch = self._random_views(
                images[indices[start:start + self.sample_batch]]
            )
            z = self.descriptor.raw(batch)
            for level_index in range(stage + int(pooled)):
                level = self.levels[level_index]
                z = level.transform(z)
                q = level.fisher.posterior(z)
                words = level.vocab.encode(z)
                z = level.pooled(z, q, words)
                del q, words
                if level_index < stage:
                    z = level.next_input(z)
            z = z.reshape(len(batch), -1, z.shape[-1])
            locations = torch.randint(
                z.shape[1],
                (len(batch), per_image),
                generator=self.generator,
                device=self.device,
            )
            selected = z.gather(
                1, locations[..., None].expand(-1, -1, z.shape[-1])
            )
            samples.append(selected.flatten(0, 1).contiguous())
        return torch.cat(samples, 0)[:count]

    def fit(self, images):
        for stage, level in enumerate(self.levels):
            count = (160000, 144000, 112000)[stage]
            per_image = (32, 24, 16)[stage]
            sample = self._sample(images, stage, False, count, per_image)
            level.fit(sample, self.generator)
            del sample
            if level.window:
                sample = self._sample(
                    images, stage, True, 96000, 24 if stage == 0 else 16
                )
                level.pool_pca.fit(sample)
                del sample
        self.linear_dims = tuple(level.fisher_dims for level in self.levels)
        self.hist_dims = tuple(level.hist_dims for level in self.levels)
        return self

    def _encode_views(self, images, include_hist):
        z = self.descriptor.raw(images)
        linear = []
        histograms = []
        for level in self.levels:
            z = level.transform(z)
            q = level.fisher.posterior(z)
            linear.append(level.fisher.encode(z, level.fisher_spatial, q))
            if include_hist or level.window:
                words = level.vocab.encode(z)
                if include_hist:
                    histograms.append(level.histogram(words))
                if level.window:
                    pooled = level.pooled(z, q, words)
                    z = level.next_input(pooled)
                    del pooled
                del words
            del q
        return linear, histograms

    def encode(self, images, include_hist=True):
        n = len(images)
        x = images.float().mul_(1.0 / 255.0)
        zoomed = _zoom(x, self.resize)
        views = torch.cat((x, x.flip(2), zoomed, zoomed.flip(2)), 0)
        linear, histograms = self._encode_views(views, include_hist)
        weight = self.view_weights[1]

        def combine(block):
            original = _unit(block[:n] + block[n:2 * n])
            enlarged = _unit(block[2 * n:3 * n] + block[3 * n:])
            return _unit(original + weight * enlarged)

        return tuple(combine(z) for z in linear), tuple(
            combine(z) for z in histograms
        )


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.hist_banks = []
        self.linear_models = []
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

    def _mm(self, a, b):
        if self.is_cuda:
            return torch.mm(a, b, out_dtype=torch.float32)
        return a @ b

    def _hist_kernel(self, x):
        return x * (0.565 + x * (0.355 + 0.080 * x))

    def _add_gram(self, gram, bank, weight, nonlinear):
        n = len(bank)
        block = 1024 if self.is_cuda else 256
        transposed = bank.T
        for start in range(0, n, block):
            end = min(start + block, n)
            values = self._mm(bank[start:end], transposed)
            if nonlinear:
                values = self._hist_kernel(values)
            gram[start:end].add_(values, alpha=weight)
            del values

    def _solve(self, gram, targets):
        gram.diagonal().add_(0.075)
        if self.is_cuda:
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.25)
            factor = torch.linalg.cholesky(gram)
        intermediate = torch.linalg.solve_triangular(
            factor, targets, upper=False
        )
        alpha = torch.linalg.solve_triangular(
            factor.T, intermediate, upper=True
        )
        return alpha.contiguous()

    def _collect(self, pipeline, images, linear_banks, hist_banks):
        n = len(images)
        step = pipeline.batch
        for start in range(0, n, step):
            end = min(n, start + step)
            linear, hist = pipeline.encode(
                images[start:end], include_hist=hist_banks is not None
            )
            for bank, z in zip(linear_banks, linear):
                bank[start:end].copy_(z)
            if hist_banks is not None:
                for bank, z in zip(hist_banks, hist):
                    bank[start:end].copy_(z)
            del linear, hist

    def _primal_weights(self, bank, alpha, weight):
        dims = bank.shape[1]
        result = torch.zeros(
            dims, alpha.shape[1], device=self.device, dtype=torch.float32
        )
        for start in range(0, len(bank), 2048):
            end = min(len(bank), start + 2048)
            part = bank[start:end].float()
            result.addmm_(part.T, alpha[start:end], alpha=weight)
        return result.contiguous()

    def _allocate_linear(self, pipeline, rows):
        return [
            torch.empty(
                (rows, d), device=self.device, dtype=self.storage_dtype
            )
            for d in pipeline.linear_dims
        ]

    def _fit_primal(self, pipeline, images, means, weights):
        n = len(images)
        block = min(n, 1024)
        temporary = self._allocate_linear(pipeline, block)
        models = [
            torch.zeros(
                d, self.alpha.shape[1], device=self.device, dtype=torch.float32
            )
            for d in pipeline.linear_dims
        ]
        for start in range(0, n, block):
            end = min(n, start + block)
            length = end - start
            banks = [bank[:length] for bank in temporary]
            self._collect(pipeline, images[start:end], banks, None)
            for bank, mean, model, weight in zip(
                banks, means, models, weights
            ):
                bank.copy_(_unit(bank.float() - mean))
                model.addmm_(
                    bank.float().T, self.alpha[start:end], alpha=weight
                )
        return tuple(models)

    def _scores(self, images):
        scores = self.class_mean.expand(len(images), -1).clone()
        for pipeline, banks, hist_means, linear_means, models, hist_weights in zip(
            self.pipelines,
            self.hist_banks,
            self.hist_means,
            self.linear_means,
            self.linear_models,
            self.hist_weights,
        ):
            linear, histograms = pipeline.encode(images, True)
            for z, mean, model in zip(linear, linear_means, models):
                z = _unit(z - mean)
                scores.addmm_(z, model)
            for z, bank, mean, weight in zip(
                histograms, banks, hist_means, hist_weights
            ):
                z = _unit(z - mean).to(self.storage_dtype)
                similarities = self._mm(z, bank.T)
                similarities = self._hist_kernel(similarities)
                scores.addmm_(similarities, self.alpha, alpha=weight)
            del linear, histograms
        return scores

    def _capture(self, example):
        self.graph_input = example.clone()
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for iteration in range(3):
                self.graph_output = self._scores(self.graph_input).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        with torch.cuda.graph(self.graph, stream=stream):
            self.graph_output = self._scores(self.graph_input).argmax(1)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.graph = None
        self.pipelines = []
        self.hist_banks = []
        self.hist_means = []
        self.linear_means = []
        self.linear_models = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_cuda = self.device.type == "cuda"
        torch.set_num_threads(1)
        if self.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.storage_dtype = torch.float16 if self.is_cuda else torch.float32
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        n = len(labels)
        self.n = n
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            device=self.device,
            dtype=torch.uint8,
        )
        indices = torch.as_tensor(
            encoded, device=self.device, dtype=torch.long
        )
        targets = torch.zeros(
            n, len(self.classes), dtype=torch.float32, device=self.device
        )
        targets.scatter_(1, indices[:, None], 1.0)
        self.class_mean = targets.mean(0)
        targets.sub_(self.class_mean)
        self.resize = _resize_matrix(self.device)
        self.linear_weights = (
            (0.054, 0.084, 0.041),
            (0.055, 0.088, 0.044),
            (0.040, 0.065, 0.029),
        )
        self.hist_weights = (
            (0.046, 0.086, 0.047),
            (0.046, 0.090, 0.049),
            (0.035, 0.066, 0.031),
        )
        total_weight = sum(
            sum(row) for row in self.linear_weights + self.hist_weights
        )
        self.linear_weights = tuple(
            tuple(v / total_weight for v in row) for row in self.linear_weights
        )
        self.hist_weights = tuple(
            tuple(v / total_weight for v in row) for row in self.hist_weights
        )

        gram = torch.zeros(
            (n, n), dtype=torch.float32, device=self.device
        )
        for mode in range(3):
            pipeline = _Pipeline(
                mode, self.device, self.generator, self.resize
            ).fit(images)
            self.pipelines.append(pipeline)
            if self.is_cuda:
                torch.cuda.empty_cache()
            linear_banks = self._allocate_linear(pipeline, n)
            hist_banks = [
                torch.empty(
                    (n, d), device=self.device, dtype=self.storage_dtype
                )
                for d in pipeline.hist_dims
            ]
            self._collect(pipeline, images, linear_banks, hist_banks)
            linear_means = []
            for bank, weight in zip(linear_banks, self.linear_weights[mode]):
                linear_means.append(self._center(bank))
                self._add_gram(gram, bank, weight, False)
            self.linear_means.append(tuple(linear_means))
            del bank, linear_banks
            hist_means = []
            for bank, weight in zip(hist_banks, self.hist_weights[mode]):
                hist_means.append(self._center(bank))
                self._add_gram(gram, bank, weight, True)
            self.hist_banks.append(tuple(hist_banks))
            self.hist_means.append(tuple(hist_means))
            del bank, hist_banks
            if self.is_cuda:
                torch.cuda.empty_cache()

        self.alpha = self._solve(gram, targets)
        del gram, targets
        if self.is_cuda:
            torch.cuda.empty_cache()

        for mode, pipeline in enumerate(self.pipelines):
            models = self._fit_primal(
                pipeline,
                images,
                self.linear_means[mode],
                self.linear_weights[mode],
            )
            self.linear_models.append(models)
            if self.is_cuda:
                torch.cuda.empty_cache()

        if self.is_cuda:
            torch.cuda.synchronize(self.device)
            self._capture(images[:1])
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
            np.ascontiguousarray(X), device=self.device, dtype=torch.uint8
        )
        if self.graph is not None:
            indices = torch.empty(
                len(images), device=self.device, dtype=torch.long
            )
            for i in range(len(images)):
                self.graph_input.copy_(images[i:i + 1])
                self.graph.replay()
                indices[i:i + 1].copy_(self.graph_output)
            return self.classes[indices.cpu().numpy()]

        results = []
        for i in range(len(images)):
            results.append(self._scores(images[i:i + 1]).argmax(1))
        return self.classes[torch.cat(results).cpu().numpy()]
