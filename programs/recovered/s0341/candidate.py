import math
import numpy as np
import torch


def _unit(x, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True).clamp_min_(eps))


def _power(x):
    return x.sign() * x.abs().sqrt_()


def _normalize(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.065)


def _pca(x, dimensions, exponent, regularization):
    x = x.reshape(-1, x.shape[-1]).float().contiguous()
    mean = x.mean(0)
    x = x - mean
    covariance = x.T @ x
    covariance.div_(max(1, x.shape[0] - 1))
    values, vectors = torch.linalg.eigh(covariance)
    dimensions = min(dimensions, x.shape[1])
    values = values[-dimensions:].flip(0).clamp_min_(0)
    vectors = vectors[:, -dimensions:].flip(1).contiguous()
    floor = values.mean().clamp_min(1e-8) * regularization
    projection = vectors * (values + floor).pow(-exponent)
    projection.mul_(
        (values * (values + floor).pow(-2.0 * exponent))
        .mean().clamp_min(1e-10).rsqrt()
    )
    return mean, projection


def _project(x, pca):
    return (x - pca[0]) @ pca[1]


def _discriminant_pca(x, labels, dimensions, classes):
    b, locations, d = x.shape
    retained = min(d, max(dimensions, 448))
    mean, projection = _pca(x, retained, 0.25, 0.10)
    if retained <= dimensions or b < 512 or classes < 3:
        return mean, projection[:, :dimensions].contiguous()

    pooled = (x.mean(1) - mean) @ projection
    pooled.sub_(pooled.mean(0))
    membership = torch.zeros(
        (b, classes), device=x.device, dtype=torch.float32
    )
    membership.scatter_(1, labels[:, None], 1.0)
    counts = membership.sum(0).clamp_min_(1.0)
    centroids = (membership.T @ pooled) / counts[:, None]
    centroids.mul_(counts.sqrt()[:, None])
    between = centroids.T @ centroids
    total = pooled.T @ pooled
    total.diagonal().add_(total.diagonal().mean().clamp_min(1e-8) * 0.35)
    factor = torch.linalg.cholesky(total)
    whitened = torch.linalg.solve_triangular(factor, between, upper=False)
    whitened = torch.linalg.solve_triangular(
        factor, whitened.T, upper=False
    ).T
    whitened = 0.5 * (whitened + whitened.T)
    _, directions = torch.linalg.eigh(whitened)
    extra = min(dimensions // 4, classes - 1, retained - dimensions)
    selected = torch.linalg.solve_triangular(
        factor.T, directions[:, -extra:].flip(1), upper=True
    )
    selected = _unit(selected.T).T

    principal = dimensions - extra
    selected[:principal].mul_(0.35)
    selected = _unit(selected.T).T
    local = (x.reshape(-1, d)[:32768] - mean) @ projection
    discriminant = local @ selected
    scale = local[:, :principal].square().mean().clamp_min(1e-8).sqrt()
    scale = scale * discriminant.square().mean(0).clamp_min(1e-8).rsqrt()
    selected.mul_(scale[None, :] * 0.93)
    projection = torch.cat(
        (projection[:, :principal], projection @ selected), dim=1
    )
    return mean, projection.contiguous()


def _fit_mixture(x, components, generator, target_peak):
    x = x.reshape(-1, x.shape[-1]).float().contiguous()
    n, d = x.shape
    k = min(components, n)
    device = x.device
    x2 = x.square()
    indices = torch.randperm(n, device=device, generator=generator)[:k]
    means = x.index_select(0, indices)
    variance = torch.ones_like(means)
    weights = torch.full((k,), 1.0 / k, device=device)

    for iteration in range(16):
        scores = x @ means.T
        scores.sub_(0.5 * means.square().sum(1))
        temperature = 1.15 if iteration < 3 else 0.68
        q = torch.softmax(scores / temperature, dim=1)
        counts = q.sum(0).clamp_min_(1e-5)
        means = (q.T @ x) / counts[:, None]
        weights = counts / counts.sum()

    for iteration in range(8):
        precision = variance.reciprocal()
        linear = means * precision
        constant = (
            weights.clamp_min(1e-8).log()
            - 0.5 * (means.square() * precision + variance.log()).sum(1)
        )
        logits = x @ linear.T
        logits.addmm_(x2, precision.T, alpha=-0.5)
        logits.add_(constant)
        temperature = 1.35 if iteration < 3 else 1.12
        q = torch.softmax(logits / temperature, dim=1)
        counts = q.sum(0).clamp_min_(1e-5)
        means = (q.T @ x) / counts[:, None]
        second = (q.T @ x2) / counts[:, None]
        variance = (second - means.square()).clamp_min_(0.04)
        variance.mul_(0.72).add_(0.28)
        weights = counts / counts.sum()
        weights.mul_(0.93).add_(0.07 / k)

    precision = variance.reciprocal()
    linear = means * precision
    constant = (
        weights.clamp_min(1e-8).log()
        - 0.5 * (means.square() * precision + variance.log()).sum(1)
    )
    logits = x[:24576] @ linear.T
    logits.addmm_(x2[:24576], precision.T, alpha=-0.5)
    logits.add_(constant)

    low, high = 0.24, 5.0
    for _ in range(10):
        temperature = (low + high) * 0.5
        peak = torch.softmax(logits / temperature, 1).amax(1).mean().item()
        if peak > target_peak:
            low = temperature
        else:
            high = temperature

    temperature = (low + high) * 0.5
    inv_std = variance.rsqrt()
    mixing_scale = (weights * k).clamp_min(0.12).rsqrt()
    return (
        (linear.T / temperature).contiguous(),
        (-0.5 * precision.T / temperature).contiguous(),
        (constant / temperature).contiguous(),
        means.contiguous(),
        inv_std.contiguous(),
        mixing_scale.contiguous(),
    )


def _posterior(x, mixture):
    linear, quadratic, constant = mixture[:3]
    flat = x.reshape(-1, x.shape[-1])
    logits = flat @ linear
    logits.addmm_(flat.square(), quadratic)
    logits.add_(constant)
    return torch.softmax(logits, -1).reshape(*x.shape[:-1], -1)


def _fisher_statistics(moments, mixture):
    means, inv_std, mixing_scale = mixture[3:]
    d = means.shape[1]
    mass = moments[..., :1]
    first_raw = moments[..., 1:d + 1]
    second_raw = moments[..., d + 1:]
    first = first_raw - mass * means
    second = second_raw - 2.0 * means * first_raw + mass * means.square()
    second.mul_(inv_std.square()).sub_(mass)
    first.mul_(inv_std)
    first.mul_(mixing_scale[:, None])
    second.mul_(mixing_scale[:, None] * 0.7071067811865476)
    return torch.cat((first, second), -1).flatten(-2)


def _reflect(indices, size):
    period = 2 * (size - 1)
    indices = indices.remainder(period)
    return torch.minimum(indices, period - indices)


def _neighborhood_indices(size, radius, spacing, device):
    center = torch.arange(size, device=device)
    shifts = torch.arange(-radius, radius + 1, device=device) * spacing
    axis = _reflect(center[:, None] + shifts[None, :], size)
    y = axis[:, None, :, None]
    x = axis[None, :, None, :]
    return (y * size + x).reshape(size * size, -1).contiguous()


def _pool_indices(size, device):
    centers = torch.arange(size // 2, device=device) * 2
    offsets = torch.arange(-1, 3, device=device)
    axis = _reflect(centers[:, None] + offsets[None, :], size)
    indices = (
        axis[:, None, :, None] * size + axis[None, :, None, :]
    ).reshape(-1, 16)
    w = torch.tensor([1.0, 3.0, 3.0, 1.0], device=device)
    weights = (w[:, None] * w[None, :]).reshape(1, 1, 16, 1)
    return indices.contiguous(), (weights / weights.sum()).contiguous()


def _spatial_weights(size, bins, device, width):
    axis = torch.arange(size, device=device, dtype=torch.float32) + 0.5
    centers = torch.arange(bins, device=device, dtype=torch.float32) + 0.5
    centers.mul_(size / bins)
    sigma = width * size / bins
    basis = torch.exp(-0.5 * ((axis[None, :] - centers[:, None]) / sigma).square())
    basis = basis / basis.sum(1, keepdim=True)
    weights = (
        basis[:, None, :, None] * basis[None, :, None, :]
    ).reshape(bins * bins, size * size)
    return weights.contiguous()


def _gather(x, indices):
    b, _, d = x.shape
    return x.index_select(1, indices.reshape(-1)).reshape(
        b, indices.shape[0], indices.shape[1] * d
    )


def _moments(x):
    return torch.cat((torch.ones_like(x[..., :1]), x, x.square()), -1)


def _local_fisher(x, q, mixture, pool):
    indices, weights = pool
    b, _, d = x.shape
    k = q.shape[-1]
    locations = indices.shape[0]
    flat_indices = indices.reshape(-1)
    q_local = q.index_select(1, flat_indices).reshape(b, locations, 16, k)
    q_local.mul_(weights)
    z = _moments(x).index_select(1, flat_indices)
    z = z.reshape(b * locations, 16, 2 * d + 1)
    q_local = q_local.reshape(b * locations, 16, k)
    moments = torch.bmm(q_local.transpose(1, 2), z)
    moments = moments.reshape(b, locations, k, 2 * d + 1)
    fv = _fisher_statistics(moments, mixture)
    return _unit(_power(fv))


def _spatial_fisher(x, q, mixture, spatial):
    b, locations, d = x.shape
    k = q.shape[-1]
    bins = spatial.shape[0]
    z = _moments(x)
    weighted = q[:, None, :, :] * spatial[None, :, :, None]
    weighted = weighted.permute(0, 1, 3, 2).reshape(b, bins * k, locations)
    moments = torch.bmm(weighted, z)
    moments = moments.reshape(b, bins, k, 2 * d + 1)
    fv = _fisher_statistics(moments, mixture)
    fv = _unit(_power(fv))
    return _unit(fv.flatten(1))


class _FisherPyramid:
    def __init__(self, mode, device, generator):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.sizes = (32, 16, 8, 4)
        if mode == 2:
            self.dimensions = (24, 48, 64, 80)
            self.components = (32, 32, 48, 48)
            self.bins = (3, 3, 3, 2)
            self.local_dimensions = (192, 256, 288)
            self.peaks = (0.54, 0.56, 0.59, 0.62)
            widths = (0.60, 0.55, 0.48, 0.48)
        else:
            self.dimensions = (24, 40, 56, 64)
            self.components = (32, 32, 56, 48)
            self.bins = (3, 4, 3, 2)
            self.local_dimensions = (160, 224, 256)
            self.peaks = (0.62, 0.62, 0.62, 0.62)
            widths = (0.55, 0.53, 0.51, 0.51)
        self.levels = []
        self.neighbors = [
            _neighborhood_indices(s, 1, 1, device) for s in self.sizes
        ]
        self.raw_neighbors = _neighborhood_indices(32, 2, 1, device)
        self.hog_neighbors = _neighborhood_indices(32, 1, 2, device)
        self.pools = [_pool_indices(s, device) for s in self.sizes[:-1]]
        self.spatial = [
            _spatial_weights(s, bins, device, width)
            for s, bins, width in zip(self.sizes, self.bins, widths)
        ]
        angles = torch.arange(12, device=device, dtype=torch.float32)
        angles.mul_(math.pi / 6.0)
        self.directions = torch.stack((angles.cos(), angles.sin()), dim=0)
        axis = torch.arange(32, device=device)
        self.minus = _reflect(axis - 1, 32)
        self.plus = _reflect(axis + 1, 32)
        self.opponent = torch.tensor(
            [
                [0.57735027, 0.70710678, 0.40824829],
                [0.57735027, -0.70710678, 0.40824829],
                [0.57735027, 0.0, -0.81649658],
            ],
            device=device,
            dtype=torch.float32,
        )

    def _smooth(self, x):
        x = (
            x.index_select(1, self.minus)
            + 2.0 * x
            + x.index_select(1, self.plus)
        ) * 0.25
        return (
            x.index_select(2, self.minus)
            + 2.0 * x
            + x.index_select(2, self.plus)
        ) * 0.25

    def _raw(self, images):
        rgb = images.float() * (1.0 / 255.0)
        b = rgb.shape[0]
        image_mean = rgb.mean((1, 2), keepdim=True)
        centered = rgb - image_mean
        image_scale = torch.rsqrt(
            centered.square().mean((1, 2, 3), keepdim=True) + 0.012
        )
        relative = centered * image_scale

        if self.mode == 0:
            patches = _gather(
                rgb.reshape(b, 1024, 3), self.raw_neighbors
            ).reshape(b, 1024, 25, 3)
            local_mean = patches.mean(2, keepdim=True)
            contrast = patches - local_mean
            scale = torch.rsqrt(
                contrast.square().mean((2, 3), keepdim=True) + 0.0025
            )
            contrast.mul_(scale)
            local_color = local_mean.squeeze(2)
            global_color = image_mean.reshape(b, 1, 3)
            color = torch.cat(
                (
                    1.6 * (local_color - 0.48),
                    0.65 * (local_color - global_color)
                    * image_scale.reshape(b, 1, 1),
                    0.30 * torch.log(scale.reshape(b, 1024, 1)),
                ),
                -1,
            )
            return torch.cat((contrast.flatten(2), color), -1)

        if self.mode == 2:
            opponent = relative @ self.opponent
            smooth = self._smooth(opponent)
            residual = opponent - smooth
            dx = smooth.index_select(2, self.plus) - smooth.index_select(2, self.minus)
            dy = smooth.index_select(1, self.plus) - smooth.index_select(1, self.minus)
            energy = self._smooth(
                (dx.square() + dy.square()).mean(-1, keepdim=True)
            )
            scale = torch.rsqrt(energy + 0.045)
            dx = dx * scale
            dy = dy * scale
            gradient = torch.cat((dx[..., :1], dy[..., :1]), -1)
            magnitude = (gradient.square().sum(-1, keepdim=True) + 1e-5).sqrt()
            orientations = (gradient @ self.directions).clamp_min_(0)
            orientations = (orientations / magnitude).square_().square_()
            orientations.mul_(magnitude.sqrt())
            unsigned = orientations[..., :6] + orientations[..., 6:]
            field = torch.cat(
                (
                    dx,
                    dy,
                    residual * scale * 2.2,
                    unsigned * 0.85,
                    smooth * 0.27,
                    energy.add(0.025).log() * 0.18,
                ),
                -1,
            )
            near = _gather(field.reshape(b, 1024, -1), self.neighbors[0])
            wide = _gather(
                self._smooth(unsigned).reshape(b, 1024, 6), self.hog_neighbors
            )
            absolute = (rgb.reshape(b, 1024, 3) - 0.48) * 2.0
            return torch.cat((near, wide * 1.15, absolute), -1)

        dx = relative.index_select(2, self.plus) - relative.index_select(2, self.minus)
        dy = relative.index_select(1, self.plus) - relative.index_select(1, self.minus)
        channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        dx = dx.gather(-1, channel)
        dy = dy.gather(-1, channel)
        magnitude = (dx.square() + dy.square() + 1e-6).sqrt()
        gradient = torch.cat((dx, dy), dim=-1)
        orientations = (gradient @ self.directions).clamp_min_(0)
        orientations = (orientations / magnitude).square_().square_()
        orientations.mul_(magnitude.sqrt())
        orientations = self._smooth(orientations)
        unsigned = orientations[..., :6] + orientations[..., 6:]
        color = self._smooth(relative) * 0.24
        field = torch.cat(
            (orientations, unsigned * 0.70, color, self._smooth(magnitude) * 0.35),
            -1,
        )
        patches = _gather(field.reshape(b, 1024, -1), self.hog_neighbors)
        patches.mul_(torch.rsqrt(patches.square().mean(-1, keepdim=True) + 0.012))
        absolute = (rgb.reshape(b, 1024, 3) - 0.48) * 1.3
        return torch.cat((patches, absolute), -1)

    def _descriptor(self, field, level):
        raw = field if level == 0 else _gather(field, self.neighbors[level])
        projected = _project(raw, self.levels[level]["pca"])
        return _normalize(projected)

    def _advance(self, descriptor, q, level):
        info = self.levels[level]
        fv = _local_fisher(descriptor, q, info["mixture"], self.pools[level])
        return _normalize(_project(fv, info["local_pca"]))

    def _sample(self, x, count):
        b, locations, d = x.shape
        if count >= locations:
            return x.contiguous()
        indices = torch.randint(
            locations, (b, count), device=self.device, generator=self.generator
        )
        return x.gather(1, indices[..., None].expand(-1, -1, d))

    def fit(self, images, labels, classes):
        cuda = self.device.type == "cuda"
        batch = 24 if cuda else 4
        sample_count = 110592 if cuda else 16384
        local_count = 65536 if cuda else 8192
        fields = []
        for start in range(0, len(images), batch):
            raw = self._raw(images[start:start + batch])
            fields.append(raw.half() if cuda else raw)
        for level in range(4):
            locations = self.sizes[level] ** 2
            count = min(locations, max(1, math.ceil(sample_count / len(images))))
            samples = []
            for field in fields:
                field = field.float()
                raw = field if level == 0 else _gather(field, self.neighbors[level])
                samples.append(self._sample(raw, count).reshape(-1, raw.shape[-1]))
            sample = torch.cat(samples)
            del samples, raw, field
            exponent = 0.38 if level == 0 else 0.32
            if self.mode == 2:
                exponent = 0.43 if level == 0 else 0.36
            pca = _pca(sample, self.dimensions[level], exponent, 0.055)
            projected = _normalize(_project(sample, pca))
            del sample
            mixture = _fit_mixture(
                projected, self.components[level], self.generator, self.peaks[level]
            )
            del projected
            self.levels.append({"pca": pca, "mixture": mixture})
            if level == 3:
                break

            next_locations = self.sizes[level + 1] ** 2
            count = min(
                next_locations, max(1, math.ceil(local_count / len(images)))
            )
            samples = []
            for field in fields:
                descriptor = self._descriptor(field.float(), level)
                q = _posterior(descriptor, mixture)
                local = _local_fisher(descriptor, q, mixture, self.pools[level])
                samples.append(self._sample(local, count))
            del descriptor, q, local, field
            sample = torch.cat(samples)
            del samples
            if self.mode == 2:
                local_pca = _discriminant_pca(
                    sample, labels, self.local_dimensions[level], classes
                )
            else:
                local_pca = _pca(
                    sample, self.local_dimensions[level], 0.24, 0.10
                )
            self.levels[level]["local_pca"] = local_pca
            del sample

            next_fields = []
            for field in fields:
                descriptor = self._descriptor(field.float(), level)
                q = _posterior(descriptor, mixture)
                advanced = self._advance(descriptor, q, level)
                next_fields.append(advanced.half() if cuda else advanced)
            del descriptor, q, advanced, field, fields
            fields = next_fields
        return self

    def feature_dimensions(self):
        return [
            self.bins[i] ** 2
            * self.levels[i]["mixture"][3].shape[0]
            * self.levels[i]["mixture"][3].shape[1]
            * 2
            for i in range(4)
        ]

    def encode(self, images):
        field = self._raw(images)
        outputs = []
        for level, info in enumerate(self.levels):
            descriptor = self._descriptor(field, level)
            q = _posterior(descriptor, info["mixture"])
            outputs.append(
                _spatial_fisher(descriptor, q, info["mixture"], self.spatial[level])
            )
            if level < 3:
                field = self._advance(descriptor, q, level)
        return outputs


class _FeatureBank:
    def __init__(self, n, dimension, device, dtype, block_size):
        self.n = n
        self.dimension = dimension
        self.device = device
        self.dtype = dtype
        self.block_size = block_size
        self.blocks = [
            torch.empty(
                (min(block_size, n - start), dimension),
                device=device, dtype=dtype,
            )
            for start in range(0, n, block_size)
        ]
        self.mean = None

    def write(self, start, features):
        offset = 0
        while offset < len(features):
            index, pos = divmod(start + offset, self.block_size)
            block = self.blocks[index]
            count = min(len(block) - pos, len(features) - offset)
            block[pos:pos + count].copy_(features[offset:offset + count])
            offset += count

    def center(self):
        total = torch.zeros(self.dimension, device=self.device, dtype=torch.float32)
        for block in self.blocks:
            total.add_(block.sum(0, dtype=torch.float32))
        self.mean = total / self.n
        for block in self.blocks:
            for start in range(0, len(block), 256):
                part = block[start:start + 256]
                part.copy_(_unit(part.float() - self.mean))

    def move(self, device):
        for i in range(len(self.blocks)):
            self.blocks[i] = self.blocks[i].to(device)

    def add_kernel(self, gram, weight, coefficients):
        linear, quadratic, cubic = coefficients
        for i, left in enumerate(self.blocks):
            row = i * self.block_size
            for j in range(i + 1):
                right = self.blocks[j]
                col = j * self.block_size
                dot = (left @ right.T).float().clamp_(-1.0, 1.0)
                kernel = dot * (linear + dot * (quadratic + cubic * dot))
                gram[row:row + len(left), col:col + len(right)].add_(
                    kernel, alpha=weight
                )
                del dot, kernel

    def similarity(self, features, coefficients):
        test = _unit(features - self.mean).to(self.dtype)
        if test.shape[0] == 1:
            vector = test[0]
            dot = torch.cat(
                [torch.mv(block, vector) for block in self.blocks]
            ).float().unsqueeze(0)
        else:
            dot = torch.cat([test @ block.T for block in self.blocks], 1).float()
        dot.clamp_(-1.0, 1.0)
        linear, quadratic, cubic = coefficients
        return dot * (linear + dot * (quadratic + cubic * dot))


def _factorize(gram, regularization, block_size):
    n = gram.shape[0]
    gram.diagonal().add_(regularization)
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        diagonal = gram[start:stop, start:stop]
        factor = torch.linalg.cholesky(diagonal)
        diagonal.copy_(factor)
        if stop < n:
            panel = gram[stop:, start:stop]
            solved = torch.linalg.solve_triangular(
                factor, panel.T, upper=False
            ).T.contiguous()
            panel.copy_(solved)
            for row in range(stop, n, block_size):
                end = min(row + block_size, n)
                a = solved[row - stop:end - stop]
                target = gram[row:end, stop:end]
                target.addmm_(
                    a, solved[:end - stop].T, beta=1.0, alpha=-1.0
                )
            del panel, solved
        del factor


def _solve_factored(gram, targets, block_size):
    n = gram.shape[0]
    result = targets.clone()
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        rhs = result[start:stop]
        if start:
            rhs.addmm_(gram[start:stop, :start], result[:start], alpha=-1.0)
        rhs.copy_(
            torch.linalg.solve_triangular(
                gram[start:stop, start:stop], rhs, upper=False
            )
        )

    for start in reversed(range(0, n, block_size)):
        stop = min(start + block_size, n)
        rhs = result[start:stop]
        if stop < n:
            rhs.addmm_(gram[stop:, start:stop].T, result[stop:], alpha=-1.0)
        rhs.copy_(
            torch.linalg.solve_triangular(
                gram[start:stop, start:stop].T, rhs, upper=True
            )
        )
    return result.contiguous()


def _inverse_diagonal(gram, block_size):
    n = gram.shape[0]
    diagonal = torch.empty(n, device=gram.device, dtype=gram.dtype)
    for col in range(0, n, block_size):
        col_end = min(n, col + block_size)
        width = col_end - col
        panel = torch.empty(
            (n - col, width), device=gram.device, dtype=gram.dtype
        )
        panel[:width].zero_()
        panel[:width].diagonal().fill_(1.0)
        for row in range(col, n, block_size):
            end = min(row + block_size, n)
            rhs = panel[row - col:end - col]
            if row > col:
                torch.mm(
                    gram[row:end, col:row], panel[:row - col], out=rhs
                )
                rhs.neg_()
            rhs.copy_(
                torch.linalg.solve_triangular(
                    gram[row:end, row:end], rhs, upper=False
                )
            )
        diagonal[col:col_end] = panel.square().sum(0)
        del panel
    return diagonal


def _calibration_statistics(scores, targets):
    n, classes = scores.shape
    counts = targets.sum(0).clamp_min(1.0)
    negative_counts = (n - counts).clamp_min(1.0)
    negative_sum = scores.sum(0) - (scores * targets).sum(0)
    negative_mean = negative_sum / negative_counts
    negative_sq = scores.square().sum(0) - (scores.square() * targets).sum(0)
    variance = (negative_sq / negative_counts - negative_mean.square()).clamp_min(1e-8)
    variance = 0.85 * variance + 0.15 * variance.mean()
    relative_std = (variance / variance.mean()).sqrt()
    centered = scores - scores.mean(0, keepdim=True)
    covariance = centered.T @ centered / max(n - 1, 1)
    scale = covariance.diagonal().mean().clamp_min(1e-8)
    covariance.div_(scale)
    covariance.diagonal().add_(0.65)
    values, vectors = torch.linalg.eigh(covariance)
    values = values.clamp_min(0.2)
    return negative_mean, relative_std, values, vectors


def _calibration_matrix(statistics, power, exponent):
    negative_mean, relative_std, values, vectors = statistics
    transform = (vectors * values.pow(-power)) @ vectors.T
    transform.div_(transform.diagonal().mean().clamp_min(1e-8))
    transform.mul_(relative_std.pow(-exponent)[None, :])
    return transform


def _calibrate(scores, targets, labels, generator):
    n, classes = scores.shape
    identity = torch.eye(classes, device=scores.device, dtype=scores.dtype)
    zero = torch.zeros((1, classes), device=scores.device, dtype=scores.dtype)
    if n < max(1500, classes * 12) or classes < 3:
        return identity, zero

    permutation = torch.randperm(n, device=scores.device, generator=generator)
    folds = (permutation[::2], permutation[1::2])
    candidates = [
        (p, e, m)
        for p in (0.0, 0.12, 0.24, 0.36)
        for e in (0.0, 0.25, 0.50, 0.75)
        for m in (0.0, 0.5, 1.0)
    ]
    quality = torch.zeros(len(candidates), device=scores.device)
    for i in range(2):
        train = folds[i]
        test = folds[1 - i]
        stats = _calibration_statistics(scores[train], targets[train])
        held = scores[test]
        truth = labels[test]
        for j, (power, exponent, subtraction) in enumerate(candidates):
            matrix = _calibration_matrix(stats, power, exponent)
            corrected = (held - subtraction * stats[0]) @ matrix
            correct = (corrected.argmax(1) == truth).float().sum()
            top = corrected.topk(2, 1)
            other = torch.where(
                top.indices[:, 0] == truth, top.values[:, 1], top.values[:, 0]
            )
            margin = corrected.gather(1, truth[:, None]).flatten() - other
            smooth = torch.sigmoid(margin * 85.0).sum()
            quality[j] += 0.72 * correct + 0.28 * smooth
    choice = int(quality.argmax().item())
    if (quality[choice] - quality[0]).item() < 0.00075 * n:
        return identity, zero
    power, exponent, subtraction = candidates[choice]
    stats = _calibration_statistics(scores, targets)
    matrix = _calibration_matrix(stats, power, exponent)
    offset = -(subtraction * stats[0][None, :]) @ matrix
    return matrix, offset


class Classifier:
    def __init__(self):
        self.pyramids = []
        self.banks = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _make_views(self):
        device = self.device
        axis = torch.arange(32, device=device)
        indices = []
        weights = []
        offsets = (
            (0, 0, 0.175),
            (-2, -2, 0.060),
            (-2, 2, 0.060),
            (2, -2, 0.060),
            (2, 2, 0.060),
            (-1, 1, 0.0425),
            (1, -1, 0.0425),
        )
        for dy, dx, weight in offsets:
            y = _reflect(axis + dy, 32)
            x = _reflect(axis + dx, 32)
            grid = y[:, None] * 32 + x[None, :]
            indices.append(grid.reshape(-1))
            indices.append(grid.flip(1).reshape(-1))
            weights.extend((weight, weight))
        self.view_indices = torch.stack(indices).reshape(-1).contiguous()
        self.view_weights = torch.tensor(
            weights, device=device, dtype=torch.float32
        ).reshape(1, -1, 1)
        self.view_count = len(weights)

    def _augment(self, images):
        b = images.shape[0]
        return images.reshape(b, 1024, 3).index_select(
            1, self.view_indices
        ).reshape(b * self.view_count, 32, 32, 3)

    def _encode_views(self, pyramid, images):
        b = images.shape[0]
        encoded = pyramid.encode(self._augment(images))
        return [
            _unit(
                (features.reshape(b, self.view_count, -1)
                 * self.view_weights).sum(1)
            )
            for features in encoded
        ]

    def _scores(self, images):
        kernel = None
        for pyramid, banks, weights in zip(
            self.pyramids, self.banks, self.kernel_weights
        ):
            encoded = self._encode_views(pyramid, images)
            for level, (features, bank, weight) in enumerate(
                zip(encoded, banks, weights)
            ):
                similarity = bank.similarity(features, self.coefficients[level])
                if kernel is None:
                    kernel = similarity * weight
                else:
                    kernel.add_(similarity, alpha=weight)
        return kernel @ self.alpha + self.bias

    def _prepare_graph(self):
        if self.device.type != "cuda":
            return
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self._graph_input).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = self._scores(self._graph_input).argmax(1)
        self._graph = graph
        self._graph_output = output
        graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self.pyramids = []
        self.banks = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(1)
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        labels = np.asarray(y_train).reshape(-1)
        self.classes, inverse = np.unique(labels, return_inverse=True)
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        x = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        inverse = torch.as_tensor(
            inverse, device=self.device, dtype=torch.long
        )
        self._make_views()

        self.kernel_weights = (
            (0.035, 0.085, 0.125, 0.095),
            (0.030, 0.085, 0.130, 0.105),
            (0.025, 0.065, 0.120, 0.100),
        )
        self.coefficients = (
            (0.51, 0.37, 0.12),
            (0.59, 0.32, 0.09),
            (0.68, 0.26, 0.06),
            (0.72, 0.23, 0.05),
        )

        for mode in range(3):
            sample_size = min(n, (4096 if mode < 2 else 6144) if cuda else 256)
            selection = torch.randperm(
                n, device=self.device, generator=generator
            )[:sample_size]
            sample = x.index_select(0, selection)
            sample[1::2] = sample[1::2].flip(2)
            sample_labels = inverse.index_select(0, selection)
            pyramid = _FisherPyramid(mode, self.device, generator)
            pyramid.fit(sample, sample_labels, len(self.classes))
            self.pyramids.append(pyramid)
            del sample, selection, sample_labels
            if cuda:
                torch.cuda.empty_cache()

        dtype = torch.float16 if cuda else torch.float32
        block_size = 4000 if cuda else 512
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        batch_size = 8 if cuda else 1
        offload = cuda and n >= 20000

        for mode, pyramid in enumerate(self.pyramids):
            banks = [
                _FeatureBank(n, d, self.device, dtype, block_size)
                for d in pyramid.feature_dimensions()
            ]
            self.banks.append(banks)
            for start in range(0, n, batch_size):
                encoded = self._encode_views(
                    pyramid, x[start:start + batch_size]
                )
                for bank, features in zip(banks, encoded):
                    bank.write(start, features)
                del encoded, features
            for level, bank in enumerate(banks):
                bank.center()
                bank.add_kernel(
                    gram, self.kernel_weights[mode][level], self.coefficients[level]
                )
            if offload and mode == 0:
                for bank in banks:
                    bank.move(torch.device("cpu"))
            if cuda:
                torch.cuda.empty_cache()

        del x
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, inverse[:, None], 1.0)
        prior = targets.mean(0, keepdim=True)
        centered_targets = targets - prior

        if cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.cuda.empty_cache()

        solve_block = block_size
        _factorize(gram, 0.065, solve_block)
        alpha = _solve_factored(gram, centered_targets, solve_block)

        if n >= max(1500, len(self.classes) * 12) and len(self.classes) >= 3:
            inverse_diagonal = _inverse_diagonal(gram, solve_block)
            loo = targets - alpha / inverse_diagonal[:, None].clamp_min(1e-8)
            matrix, offset = _calibrate(loo, targets, inverse, generator)
            self.alpha = (alpha @ matrix).contiguous()
            self.bias = prior @ matrix + offset
            del inverse_diagonal, loo, matrix, offset
        else:
            self.alpha = alpha.contiguous()
            self.bias = prior

        del gram, alpha, targets, centered_targets, inverse
        if cuda:
            torch.cuda.empty_cache()
            if offload:
                for bank in self.banks[0]:
                    bank.move(self.device)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.cuda.empty_cache()
            self._prepare_graph()
        return self

    @torch.inference_mode()
    def predict(self, X):
        array = np.asarray(X)
        if array.ndim == 3:
            array = array[None, ...]
        n = len(array)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if self._graph is not None:
            if n == 1:
                source = torch.from_numpy(np.ascontiguousarray(array))
                self._graph_input.copy_(source)
                self._graph.replay()
                index = self._graph_output.item()
                return self.classes[index:index + 1].copy()

            inputs = torch.as_tensor(
                np.ascontiguousarray(array), device=self.device, dtype=torch.uint8
            )
            predictions = torch.empty(n, device=self.device, dtype=torch.long)
            for i in range(n):
                self._graph_input.copy_(inputs[i:i + 1])
                self._graph.replay()
                predictions[i:i + 1].copy_(self._graph_output)
            return self.classes[predictions.cpu().numpy()]

        results = []
        for i in range(n):
            image = torch.as_tensor(
                np.ascontiguousarray(array[i:i + 1]),
                device=self.device,
                dtype=torch.uint8,
            )
            results.append(self._scores(image).argmax(1).item())
        return self.classes[np.asarray(results, dtype=np.int64)]
