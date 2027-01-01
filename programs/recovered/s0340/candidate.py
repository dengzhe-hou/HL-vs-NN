import math
import numpy as np
import torch


def _unit(x):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True).clamp_min_(1e-12))


def _power(x):
    return x.sign() * x.abs().sqrt_()


def _normalize(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.065)


def _pca(x, dimensions, exponent, regularization):
    x = x.reshape(-1, x.shape[-1]).float().contiguous()
    mean = x.mean(0)
    centered = x - mean
    covariance = centered.T @ centered
    covariance.div_(max(1, len(x) - 1))
    values, vectors = torch.linalg.eigh(covariance)
    dimensions = min(dimensions, x.shape[1])
    values = values[-dimensions:].flip(0).clamp_min_(0)
    vectors = vectors[:, -dimensions:].flip(1).contiguous()
    floor = values.mean().clamp_min(1e-8) * regularization
    multiplier = (values + floor).pow(-exponent)
    scale = (values * multiplier.square()).mean().clamp_min(1e-10).rsqrt()
    projection = vectors * (multiplier * scale)
    return mean, projection.contiguous()


def _project(x, pca):
    mean, projection = pca
    return (x - mean) @ projection


def _fit_mixture(x, components, generator, target_peak):
    x = x.reshape(-1, x.shape[-1]).float().contiguous()
    n, d = x.shape
    k = min(n, components)
    device = x.device
    x2 = x.square()
    indices = torch.randperm(n, device=device, generator=generator)[:k]
    means = x.index_select(0, indices)
    variance = torch.ones_like(means)
    weights = torch.full((k,), 1.0 / k, device=device)

    for iteration in range(17):
        logits = x @ means.T
        logits.sub_(0.5 * means.square().sum(1))
        temperature = 1.25 if iteration < 4 else 0.72
        q = torch.softmax(logits / temperature, dim=1)
        counts = q.sum(0).clamp_min_(1e-5)
        means = (q.T @ x) / counts[:, None]
        weights = counts / counts.sum()

    for iteration in range(9):
        precision = variance.reciprocal()
        linear = means * precision
        constant = (
            weights.clamp_min(1e-8).log()
            - 0.5 * (means.square() * precision + variance.log()).sum(1)
        )
        logits = x @ linear.T
        logits.addmm_(x2, precision.T, alpha=-0.5)
        logits.add_(constant)
        temperature = 1.40 if iteration < 3 else 1.12
        q = torch.softmax(logits / temperature, dim=1)
        counts = q.sum(0).clamp_min_(1e-5)
        means = (q.T @ x) / counts[:, None]
        second = (q.T @ x2) / counts[:, None]
        variance = (second - means.square()).clamp_min_(0.045)
        variance.mul_(0.74).add_(0.26)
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

    low, high = 0.28, 4.5
    for _ in range(11):
        temperature = 0.5 * (low + high)
        peak = torch.softmax(logits / temperature, dim=1).amax(1).mean().item()
        if peak > target_peak:
            low = temperature
        else:
            high = temperature

    temperature = 0.5 * (low + high)
    inv_std = variance.rsqrt()
    scale = (weights * k).clamp_min(0.12).rsqrt()

    return (
        (linear.T / temperature).contiguous(),
        (-0.5 * precision.T / temperature).contiguous(),
        (constant / temperature).contiguous(),
        means.contiguous(),
        inv_std.contiguous(),
        scale.contiguous(),
    )


def _posterior(x, mixture):
    linear, quadratic, constant = mixture[:3]
    flat = x.reshape(-1, x.shape[-1])
    logits = flat @ linear
    logits.addmm_(flat.square(), quadratic)
    logits.add_(constant)
    return torch.softmax(logits, -1).reshape(*x.shape[:-1], -1)


def _moments(x):
    return torch.cat((torch.ones_like(x[..., :1]), x, x.square()), dim=-1)


def _fisher(moments, mixture):
    means, inv_std, scale = mixture[3:]
    d = means.shape[-1]
    mass = moments[..., :1]
    raw_first = moments[..., 1:d + 1]
    raw_second = moments[..., d + 1:]
    first = raw_first - mass * means
    second = raw_second - 2.0 * means * raw_first + mass * means.square()
    first.mul_(inv_std)
    second.mul_(inv_std.square()).sub_(mass)
    first.mul_(scale[:, None])
    second.mul_(scale[:, None] * 0.7071067811865476)
    return torch.cat((first, second), -1).flatten(-2)


def _reflect(indices, size):
    if size == 1:
        return torch.zeros_like(indices)
    period = 2 * (size - 1)
    indices = indices.remainder(period)
    return torch.minimum(indices, period - indices)


def _neighbors(size, radius, spacing, device):
    axis = torch.arange(size, device=device)
    shifts = torch.arange(-radius, radius + 1, device=device) * spacing
    positions = _reflect(axis[:, None] + shifts[None, :], size)
    return (
        positions[:, None, :, None] * size + positions[None, :, None, :]
    ).reshape(size * size, -1).contiguous()


def _gather(x, positions):
    return x.index_select(1, positions.reshape(-1)).reshape(
        x.shape[0], positions.shape[0], positions.shape[1] * x.shape[-1]
    )


def _pool_indices(size, device):
    centers = torch.arange(size // 2, device=device) * 2
    offsets = torch.arange(-1, 3, device=device)
    axis = _reflect(centers[:, None] + offsets, size)
    indices = (
        axis[:, None, :, None] * size + axis[None, :, None, :]
    ).reshape(-1, 16)
    w = torch.tensor([1.0, 3.0, 3.0, 1.0], device=device)
    weights = (w[:, None] * w[None, :]).reshape(1, 1, 16, 1)
    return indices.contiguous(), (weights / weights.sum()).contiguous()


def _spatial_weights(size, bins, width, device):
    axis = torch.arange(size, dtype=torch.float32, device=device) + 0.5
    centers = (
        torch.arange(bins, dtype=torch.float32, device=device) + 0.5
    ) * (size / bins)
    sigma = width * size / bins
    basis = torch.exp(-0.5 * ((axis[None, :] - centers[:, None]) / sigma).square())
    basis = basis / basis.sum(1, keepdim=True)
    return (
        basis[:, None, :, None] * basis[None, :, None, :]
    ).reshape(bins * bins, size * size).contiguous()


def _local_fisher(x, q, mixture, pool):
    indices, weights = pool
    b, _, d = x.shape
    k = q.shape[-1]
    locations = indices.shape[0]
    positions = indices.reshape(-1)
    local_q = q.index_select(1, positions).reshape(b, locations, 16, k)
    local_q = (local_q * weights).reshape(b * locations, 16, k)
    z = _moments(x).index_select(1, positions)
    z = z.reshape(b * locations, 16, 2 * d + 1)
    pooled = torch.bmm(local_q.transpose(1, 2), z)
    pooled = pooled.reshape(b, locations, k, 2 * d + 1)
    fv = _unit(_power(_fisher(pooled, mixture)))
    mass = pooled[..., 0]
    return fv, mass


def _spatial_fisher(x, q, mixture, spatial):
    b, locations, d = x.shape
    k = q.shape[-1]
    bins = spatial.shape[0]
    z = _moments(x)
    weighted = q[:, None] * spatial[None, :, :, None]
    weighted = weighted.permute(0, 1, 3, 2).reshape(b, bins * k, locations)
    pooled = torch.bmm(weighted, z).reshape(b, bins, k, 2 * d + 1)
    return _unit(_power(_fisher(pooled, mixture)))


class _FisherPyramid:
    def __init__(self, mode, device, generator):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.sizes = (32, 16, 8, 4)
        self.dimensions = (24, 40, 48, 64)
        self.components = (24, 40, 48, 48)
        self.bins = (3, 3, 3, 2)
        self.local_dimensions = (160, 224, 256)
        self.compact_bins = (4, 4, 3)
        self.levels = []
        self.neighbors = [
            _neighbors(size, 1, 1, device) for size in self.sizes
        ]
        self.raw_neighbors = _neighbors(32, 2, 1, device)
        self.hog_neighbors = _neighbors(32, 1, 2, device)
        self.small_neighbors = _neighbors(32, 1, 1, device)
        self.pools = [_pool_indices(size, device) for size in self.sizes[:-1]]
        self.spatial = [
            _spatial_weights(size, bins, width, device)
            for size, bins, width in zip(
                self.sizes, self.bins, (0.52, 0.49, 0.49, 0.53)
            )
        ]
        self.compact_spatial = [
            _spatial_weights(size // 2, bins, 0.48, device)
            for size, bins in zip(self.sizes[:-1], self.compact_bins)
        ]
        angles = torch.arange(12, device=device, dtype=torch.float32)
        angles = angles * (math.pi / 6.0)
        self.directions = torch.stack((angles.cos(), angles.sin()), 0)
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
            contrast = contrast * scale
            local_color = local_mean.squeeze(2)
            color = torch.cat(
                (
                    1.7 * (local_color - 0.48),
                    0.65 * (local_color - image_mean.reshape(b, 1, 3))
                    * image_scale.reshape(b, 1, 1),
                    0.30 * torch.log(scale.reshape(b, 1024, 1)),
                ),
                -1,
            )
            return torch.cat((contrast.flatten(2), color), -1)

        if self.mode == 1:
            dx = relative.index_select(2, self.plus) - relative.index_select(
                2, self.minus
            )
            dy = relative.index_select(1, self.plus) - relative.index_select(
                1, self.minus
            )
            channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
            dx = dx.gather(-1, channel)
            dy = dy.gather(-1, channel)
            magnitude = (dx.square() + dy.square() + 1e-6).sqrt()
            gradient = torch.cat((dx, dy), -1)
            orientations = (gradient @ self.directions).clamp_min_(0)
            orientations = (orientations / magnitude).square_().square_()
            orientations.mul_(magnitude.sqrt())
            orientations = self._smooth(orientations)
            unsigned = orientations[..., :6] + orientations[..., 6:]
            field = torch.cat(
                (
                    orientations,
                    unsigned * 0.70,
                    self._smooth(relative) * 0.24,
                    self._smooth(magnitude) * 0.35,
                ),
                -1,
            )
            patches = _gather(
                field.reshape(b, 1024, -1), self.hog_neighbors
            )
            patches = patches * torch.rsqrt(
                patches.square().mean(-1, keepdim=True) + 0.012
            )
            absolute = (rgb.reshape(b, 1024, 3) - 0.48) * 1.4
            return torch.cat((patches, absolute), -1)

        opponent = (rgb - 0.48) @ self.opponent
        smooth = self._smooth(opponent)
        low = self._smooth(self._smooth(smooth))
        fine = opponent - smooth
        coarse = smooth - low
        energy = self._smooth(
            fine.square() + 0.65 * coarse.square()
        )
        scale = torch.rsqrt(energy + 0.00065)
        fine = fine * scale
        coarse = coarse * scale
        luminance = opponent[..., :1]
        dx = luminance.index_select(2, self.plus) - luminance.index_select(
            2, self.minus
        )
        dy = luminance.index_select(1, self.plus) - luminance.index_select(
            1, self.minus
        )
        magnitude = (dx.square() + dy.square() + 0.0001).sqrt()
        directions = torch.cat((dx, dy), -1) @ self.directions[:, :6]
        edge = (directions / magnitude).square_().square_()
        edge = edge * magnitude.sqrt()
        field = torch.cat(
            (
                fine * 0.72,
                coarse * 0.88,
                edge * 1.25,
                (relative @ self.opponent) * 0.23,
            ),
            -1,
        )
        patches = _gather(field.reshape(b, 1024, -1), self.small_neighbors)
        patches = patches * torch.rsqrt(
            patches.square().mean(-1, keepdim=True) + 0.045
        )
        color = torch.cat(
            (
                2.1 * low,
                0.24 * scale.log(),
                0.45 * (relative @ self.opponent),
            ),
            -1,
        ).reshape(b, 1024, -1)
        return torch.cat((patches, color), -1)

    def _raw_level(self, field, level):
        if level == 0:
            return field
        return _gather(field, self.neighbors[level])

    def _descriptor(self, field, level):
        raw = self._raw_level(field, level)
        return _normalize(_project(raw, self.levels[level]["pca"]))

    def _advance(self, x, q, level):
        info = self.levels[level]
        fv, mass = _local_fisher(x, q, info["mixture"], self.pools[level])
        projected = _normalize(_project(fv, info["local_pca"]))
        if self.mode == 0:
            return projected, projected
        indices, weights = self.pools[level]
        pooled_x = x.index_select(1, indices.reshape(-1))
        pooled_x = pooled_x.reshape(x.shape[0], indices.shape[0], 16, -1)
        pooled_x = (pooled_x * weights).sum(2)
        occupancy = (
            mass.clamp_min(0).sqrt() - info["mass_mean"]
        ) * math.sqrt(mass.shape[-1])
        if self.mode == 1:
            field = torch.cat(
                (projected, 0.57 * _normalize(pooled_x), 0.43 * occupancy), -1
            )
        else:
            field = torch.cat(
                (projected, 0.78 * _normalize(pooled_x), 0.64 * occupancy), -1
            )
        return field, projected

    def _sample(self, x, count):
        b, locations, d = x.shape
        if count >= locations:
            return x.reshape(-1, d).contiguous()
        indices = torch.randint(
            locations, (b, count), device=self.device, generator=self.generator
        )
        return x.gather(
            1, indices[..., None].expand(-1, -1, d)
        ).reshape(-1, d)

    def fit(self, images):
        batch = 32 if self.device.type == "cuda" else 8
        n = len(images)
        fields = None
        for level in range(4):
            size = self.sizes[level]
            count = min(size * size, max(1, math.ceil(98304 / n)))
            samples = []
            for start in range(0, n, batch):
                if level == 0:
                    field = self._raw(images[start:start + batch])
                else:
                    field = fields[start:start + batch].float()
                raw = self._raw_level(field, level)
                samples.append(self._sample(raw, count))
                del field, raw
            sample = torch.cat(samples)
            del samples
            exponent = (0.39, 0.33, 0.32, 0.30)[level]
            if self.mode == 2:
                exponent += 0.035
            pca = _pca(
                sample, self.dimensions[level], exponent, 0.052
            )
            projected = _normalize(_project(sample, pca))
            del sample
            target_peak = (0.60, 0.62, 0.63, 0.64)[level]
            if self.mode == 2:
                target_peak -= 0.085
            mixture = _fit_mixture(
                projected, self.components[level], self.generator, target_peak
            )
            del projected
            info = {"pca": pca, "mixture": mixture}
            self.levels.append(info)
            if level == 3:
                del fields
                break

            locations = (size // 2) ** 2
            count = min(locations, max(1, math.ceil(57344 / n)))
            local_samples = []
            mass_sum = torch.zeros(
                mixture[3].shape[0], device=self.device, dtype=torch.float32
            )
            for start in range(0, n, batch):
                if level == 0:
                    field = self._raw(images[start:start + batch])
                else:
                    field = fields[start:start + batch].float()
                descriptor = self._descriptor(field, level)
                q = _posterior(descriptor, mixture)
                local, mass = _local_fisher(
                    descriptor, q, mixture, self.pools[level]
                )
                mass_sum.add_(mass.clamp_min(0).sqrt().sum((0, 1)))
                local_samples.append(self._sample(local, count))
                del field, descriptor, q, local, mass
            local = torch.cat(local_samples)
            del local_samples
            info["mass_mean"] = mass_sum / (n * locations)
            info["local_pca"] = _pca(
                local, self.local_dimensions[level], 0.245, 0.095
            )
            del local

            next_fields = []
            for start in range(0, n, batch):
                if level == 0:
                    field = self._raw(images[start:start + batch])
                else:
                    field = fields[start:start + batch].float()
                descriptor = self._descriptor(field, level)
                q = _posterior(descriptor, mixture)
                next_field, compact = self._advance(descriptor, q, level)
                if self.device.type == "cuda":
                    next_field = next_field.half()
                next_fields.append(next_field)
                del field, descriptor, q, next_field, compact
            del fields
            fields = torch.cat(next_fields, 0)
            del next_fields
        return self

    def specifications(self):
        specs = []
        for level, info in enumerate(self.levels):
            k, d = info["mixture"][3].shape
            specs.append((self.bins[level] ** 2, 2 * k * d, False))
            if level < 3:
                width = info["local_pca"][1].shape[1]
                specs.append((self.compact_bins[level] ** 2, width, True))
        return specs

    def encode(self, images):
        field = self._raw(images)
        outputs = []
        for level, info in enumerate(self.levels):
            descriptor = self._descriptor(field, level)
            q = _posterior(descriptor, info["mixture"])
            outputs.append(
                _spatial_fisher(
                    descriptor, q, info["mixture"], self.spatial[level]
                )
            )
            if level < 3:
                field, compact = self._advance(descriptor, q, level)
                pooled = self.compact_spatial[level] @ compact
                outputs.append(_unit(pooled))
        return outputs


class _FeatureBank:
    def __init__(self, n, bins, width, compact, device, dtype):
        self.n = n
        self.bins = bins
        self.width = width
        self.compact = compact
        self.device = device
        self.dtype = dtype
        self.data = torch.empty(
            (bins, n, width), dtype=dtype, device=device
        )
        self.mean = None
        if compact:
            self.linear = 0.18
            self.quadratic = 0.54
            self.cubic = 0.28
        else:
            self.linear = 0.68
            self.quadratic = 0.25
            self.cubic = 0.07

    def write(self, start, features):
        self.data[:, start:start + len(features)].copy_(
            features.transpose(0, 1)
        )

    def center(self):
        self.mean = self.data.mean(1, dtype=torch.float32)
        for start in range(0, self.n, 256):
            part = self.data[:, start:start + 256]
            centered = part.float() - self.mean[:, None, :]
            part.copy_(_unit(centered))

    def _kernel(self, dot):
        dot.clamp_(-1.0, 1.0)
        result = dot * (
            self.linear + dot * (self.quadratic + self.cubic * dot)
        )
        return result.mean(0)

    def add_kernel(self, gram, weight):
        block = 1536 if self.device.type == "cuda" else 512
        for row in range(0, self.n, block):
            left = self.data[:, row:row + block]
            nr = left.shape[1]
            for col in range(0, row + 1, block):
                right = self.data[:, col:col + block]
                nc = right.shape[1]
                dot = torch.bmm(left, right.transpose(1, 2)).float()
                kernel = self._kernel(dot)
                gram[row:row + nr, col:col + nc].add_(kernel, alpha=weight)
                if row != col:
                    gram[col:col + nc, row:row + nr].add_(
                        kernel.T, alpha=weight
                    )
                del dot, kernel

    def similarity(self, features):
        test = _unit(features - self.mean).to(self.dtype)
        dot = torch.bmm(
            self.data, test.permute(1, 2, 0).contiguous()
        ).float()
        return self._kernel(dot).T


def _ridge_factor(gram, regularization, block_size=4096):
    n = gram.shape[0]
    gram.diagonal().add_(regularization)
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        diagonal = gram[start:stop, start:stop]
        factor, info = torch.linalg.cholesky_ex(diagonal)
        if info.item() != 0:
            diagonal.diagonal().add_(0.20)
            factor = torch.linalg.cholesky(diagonal)
        diagonal.copy_(factor)
        if stop < n:
            panel = gram[stop:, start:stop]
            solved = torch.linalg.solve_triangular(
                factor, panel.T, upper=False
            ).T.contiguous()
            panel.copy_(solved)
            for row in range(stop, n, block_size):
                row_stop = min(row + block_size, n)
                target = gram[row:row_stop, stop:row_stop]
                target.addmm_(
                    solved[row - stop:row_stop - stop],
                    solved[:row_stop - stop].T,
                    alpha=-1.0,
                )
            del panel, solved
        del factor
    return gram


def _ridge_solve(factor, targets, block_size=4096):
    n = factor.shape[0]
    result = targets.clone()

    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        rhs = result[start:stop]
        if start:
            rhs.addmm_(
                factor[start:stop, :start], result[:start], alpha=-1.0
            )
        rhs.copy_(
            torch.linalg.solve_triangular(
                factor[start:stop, start:stop], rhs, upper=False
            )
        )

    for start in reversed(range(0, n, block_size)):
        stop = min(start + block_size, n)
        rhs = result[start:stop]
        if stop < n:
            rhs.addmm_(
                factor[stop:, start:stop].T, result[stop:], alpha=-1.0
            )
        rhs.copy_(
            torch.linalg.solve_triangular(
                factor[start:stop, start:stop].T, rhs, upper=True
            )
        )
    return result.contiguous()


def _calibrate(factor, alpha, targets, bias):
    n, classes = targets.shape
    device = targets.device
    if n < 1500 or classes < 2:
        return torch.ones_like(bias), torch.zeros_like(bias)

    count = min(6144, n // 2)
    lower = factor[-count:, -count:]
    diagonal = torch.empty(count, device=device)
    for start in range(0, count, 512):
        stop = min(start + 512, count)
        rhs = torch.zeros(
            (count - start, stop - start), device=device, dtype=torch.float32
        )
        rhs[:stop - start].diagonal().fill_(1.0)
        inverse_columns = torch.linalg.solve_triangular(
            lower[start:, start:], rhs, upper=False
        )
        diagonal[start:stop] = inverse_columns.square().sum(0)
        del rhs, inverse_columns

    scores = (
        targets[-count:] + bias
        - alpha[-count:] / diagonal[:, None].clamp_min(1e-8)
    )
    truth = targets[-count:].argmax(1)
    labels = targets[-count:] + bias
    negatives = 1.0 - labels
    negative_count = negatives.sum(0).clamp_min(1.0)
    negative_mean = (scores * negatives).sum(0) / negative_count
    variance = (
        (scores - negative_mean).square() * negatives
    ).sum(0) / negative_count
    standard = variance.clamp_min(1e-8).sqrt()
    relative = (standard / standard.mean()).clamp(0.65, 1.55)
    shift = negative_mean - negative_mean.mean()

    best_value = -1.0
    best_scale = torch.ones_like(standard)
    best_shift = torch.zeros_like(standard)
    for exponent in (0.0, 0.15, 0.30, 0.45, 0.60):
        scale = relative.pow(-exponent)
        for correction in (0.0, 0.35, 0.70):
            offset = -correction * shift
            adjusted = (scores + offset) * scale
            accuracy = (adjusted.argmax(1) == truth).float().mean().item()
            value = accuracy - 0.0020 * exponent - 0.0010 * correction
            if value > best_value:
                best_value = value
                best_scale = scale
                best_shift = offset

    return best_scale[None, :], best_shift[None, :]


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
        offsets = ((0, 0), (-2, -2), (-2, 2), (2, -2), (2, 2))
        for dy, dx in offsets:
            y = _reflect(axis + dy, 32)
            x = _reflect(axis + dx, 32)
            grid = y[:, None] * 32 + x[None, :]
            indices.append(grid.reshape(-1))
            indices.append(grid.flip(1).reshape(-1))
            weight = 0.16 if dy == 0 and dx == 0 else 0.06
            weights.extend((weight, weight))

        self.view_indices = torch.stack(indices).reshape(-1).contiguous()
        self.zoom_matrices = []
        for extent in (28.0, 35.0):
            position = (axis.float() - 15.5) * (extent / 32.0) + 15.5
            lower = position.floor().long()
            fraction = position - lower.float()
            left = _reflect(lower, 32)
            right = _reflect(lower + 1, 32)
            matrix = torch.zeros((32, 32), device=device)
            matrix.scatter_add_(1, left[:, None], (1.0 - fraction)[:, None])
            matrix.scatter_add_(1, right[:, None], fraction[:, None])
            self.zoom_matrices.append(matrix)
            weights.extend((0.055, 0.055) if extent < 32 else (0.045, 0.045))

        self.view_weights = torch.tensor(
            weights, device=device, dtype=torch.float32
        ).reshape(1, -1, 1, 1)
        self.view_weights.div_(self.view_weights.sum())
        self.view_count = len(weights)

    def _augment(self, images):
        b = images.shape[0]
        translated = images.reshape(b, 1024, 3).index_select(
            1, self.view_indices
        ).reshape(b, 10, 32, 32, 3)
        original = images.float().permute(0, 3, 1, 2)
        outputs = [translated.float()]
        for matrix in self.zoom_matrices:
            zoom = (matrix @ original) @ matrix.T
            zoom = zoom.permute(0, 2, 3, 1)
            outputs.append(zoom[:, None])
            outputs.append(zoom.flip(2)[:, None])
        return torch.cat(outputs, 1).reshape(
            b * self.view_count, 32, 32, 3
        )

    def _encode_views(self, pyramid, images):
        b = images.shape[0]
        views = self._augment(images)
        outputs = pyramid.encode(views)
        aggregated = []
        for feature in outputs:
            bins, width = feature.shape[1:]
            feature = feature.reshape(b, self.view_count, bins, width)
            aggregated.append(_unit((feature * self.view_weights).sum(1)))
        return aggregated

    def _scores(self, images):
        kernel = None
        for pyramid, banks, weights in zip(
            self.pyramids, self.banks, self.kernel_weights
        ):
            features = self._encode_views(pyramid, images)
            for feature, bank, weight in zip(features, banks, weights):
                similarity = bank.similarity(feature)
                if kernel is None:
                    kernel = similarity * weight
                else:
                    kernel.add_(similarity, alpha=weight)
        return (
            kernel @ self.alpha + self.bias + self.score_shift
        ) * self.score_scale

    def _prepare_graph(self):
        if self.device.type != "cuda":
            return
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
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
            np.ascontiguousarray(X_train),
            device=self.device,
            dtype=torch.uint8,
        )
        inverse = torch.as_tensor(
            inverse, device=self.device, dtype=torch.long
        )
        order = torch.randperm(n, device=self.device, generator=generator)
        x = x.index_select(0, order)
        inverse = inverse.index_select(0, order)
        del order

        self._make_views()
        mode_weights = (0.36, 0.36, 0.28)
        level_weights = (
            (0.085, 0.040, 0.207, 0.060, 0.293, 0.075, 0.240),
            (0.065, 0.040, 0.205, 0.065, 0.300, 0.080, 0.245),
            (0.075, 0.045, 0.205, 0.065, 0.295, 0.080, 0.235),
        )

        sample_size = min(n, 3072 if cuda else 384)
        for mode in range(3):
            selection = torch.randperm(
                n, device=self.device, generator=generator
            )[:sample_size]
            sample = x.index_select(0, selection)
            sample[1::2] = sample[1::2].flip(2)
            pyramid = _FisherPyramid(mode, self.device, generator)
            pyramid.fit(sample)
            self.pyramids.append(pyramid)
            del sample, selection
            if cuda:
                torch.cuda.empty_cache()

        self.kernel_weights = [
            tuple(mode_weight * value for value in weights)
            for mode_weight, weights in zip(mode_weights, level_weights)
        ]

        dtype = torch.float16 if cuda else torch.float32
        gram = torch.zeros(
            (n, n), device=self.device, dtype=torch.float32
        )

        for pyramid in self.pyramids:
            banks = [
                _FeatureBank(
                    n, bins, width, compact, self.device, dtype
                )
                for bins, width, compact in pyramid.specifications()
            ]
            self.banks.append(banks)

        batch_size = 8 if cuda else 1
        for pyramid, banks in zip(self.pyramids, self.banks):
            for start in range(0, n, batch_size):
                encoded = self._encode_views(
                    pyramid, x[start:start + batch_size]
                )
                for bank, features in zip(banks, encoded):
                    bank.write(start, features)
                del encoded, features
            for bank in banks:
                bank.center()
            if cuda:
                torch.cuda.empty_cache()

        del x
        if cuda:
            torch.cuda.empty_cache()

        for banks, weights in zip(self.banks, self.kernel_weights):
            for bank, weight in zip(banks, weights):
                bank.add_kernel(gram, weight)

        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, inverse[:, None], 1.0)
        self.bias = targets.mean(0, keepdim=True)
        targets.sub_(self.bias)

        if cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False

        factor = _ridge_factor(gram, 0.065)
        self.alpha = _ridge_solve(factor, targets)
        self.score_scale, self.score_shift = _calibrate(
            factor, self.alpha, targets, self.bias
        )
        del gram, factor, targets, inverse

        if cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True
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
                np.ascontiguousarray(array),
                device=self.device,
                dtype=torch.uint8,
            )
            predictions = torch.empty(
                n, device=self.device, dtype=torch.long
            )
            for i in range(n):
                self._graph_input.copy_(inputs[i:i + 1])
                self._graph.replay()
                predictions[i:i + 1].copy_(self._graph_output)
            return self.classes[predictions.cpu().numpy()]

        predictions = np.empty(n, dtype=np.int64)
        for i in range(n):
            image = torch.as_tensor(
                np.ascontiguousarray(array[i:i + 1]),
                device=self.device,
                dtype=torch.uint8,
            )
            predictions[i] = self._scores(image).argmax(1).item()
        return self.classes[predictions]
