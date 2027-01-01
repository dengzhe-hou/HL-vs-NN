import math
import numpy as np
import torch


def _unit(x, eps=1e-12):
    return x * x.square().sum(-1, keepdim=True).clamp_min_(eps).rsqrt_()


def _power(x):
    return x.sign() * x.abs().sqrt_()


def _normalize(x):
    return x * (x.square().mean(-1, keepdim=True) + 0.065).rsqrt_()


def _project(x, transform):
    mean, projection = transform
    return (x - mean) @ projection


def _pca(x, dimensions, exponent, regularization, supervised=None):
    x = x.reshape(-1, x.shape[-1]).float().contiguous()
    mean = x.mean(0)
    x = x - mean
    covariance = x.T @ x
    covariance.div_(max(1, len(x) - 1))
    values, vectors = torch.linalg.eigh(covariance)
    values = values.flip(0).clamp_min_(0)
    vectors = vectors.flip(1).contiguous()
    dimensions = min(dimensions, len(values))
    retained = values[:dimensions]
    floor = retained.mean().clamp_min(1e-8) * regularization

    if supervised is None:
        projection = vectors[:, :dimensions] * (retained + floor).pow(-exponent)
        scale = ((retained * (retained + floor).pow(-2.0 * exponent)).mean()
                 .clamp_min(1e-10).rsqrt())
        return mean, (projection * scale).contiguous()

    count = min(dimensions // 2, supervised.shape[0] - 1)
    if count < 1:
        projection = vectors[:, :dimensions] * (retained + floor).pow(-exponent)
        scale = (x @ projection).square().mean().clamp_min(1e-10).rsqrt()
        return mean, (projection * scale).contiguous()

    base_count = dimensions - count
    base_values = values[:base_count]
    base = vectors[:, :base_count] * (base_values + floor).pow(-exponent)
    base.mul_(
        (base_values * (base_values + floor).pow(-2.0 * exponent))
        .mean().clamp_min(1e-10).rsqrt()
    )

    regularizer = retained.mean().clamp_min(1e-8) * 0.38
    whitening = (values + regularizer).rsqrt()
    between = (supervised @ vectors) * whitening
    small = between @ between.T
    eigenvalues, eigenvectors = torch.linalg.eigh(small)
    eigenvalues = eigenvalues[-count:].flip(0).clamp_min_(1e-12)
    eigenvectors = eigenvectors[:, -count:].flip(1)
    directions = between.T @ eigenvectors
    directions.mul_(eigenvalues.rsqrt()[None, :])
    directions.mul_(whitening[:, None])
    variance = (directions.square() * values[:, None]).sum(0)
    directions.mul_(variance.clamp_min(1e-8).rsqrt()[None, :])
    importance = (eigenvalues / eigenvalues.mean().clamp_min(1e-10))
    importance = importance.clamp(0.12, 5.0).pow(0.13)
    directions.mul_(importance[None, :] * 1.12)
    discriminative = vectors @ directions
    projection = torch.cat((base, discriminative), 1)
    return mean, projection.contiguous()


def _fit_mixture(x, components, generator, peak):
    x = x.reshape(-1, x.shape[-1]).float().contiguous()
    n, d = x.shape
    device = x.device
    k = min(components, n)
    x2 = x.square()
    indices = torch.randperm(n, device=device, generator=generator)[:k]
    means = x.index_select(0, indices).clone()
    variance = torch.ones_like(means)
    weights = torch.full((k,), 1.0 / k, device=device)

    for iteration in range(16):
        logits = x @ means.T
        logits.sub_(0.5 * means.square().sum(1))
        temperature = 1.20 if iteration < 4 else 0.66
        q = torch.softmax(logits / temperature, 1)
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
        temperature = 1.35 if iteration < 3 else 1.10
        q = torch.softmax(logits / temperature, 1)
        counts = q.sum(0).clamp_min_(1e-5)
        means = (q.T @ x) / counts[:, None]
        second = (q.T @ x2) / counts[:, None]
        variance = (second - means.square()).clamp_min_(0.04)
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

    low, high = 0.30, 5.0
    for _ in range(10):
        temperature = 0.5 * (low + high)
        observed = torch.softmax(logits / temperature, 1).amax(1).mean().item()
        if observed > peak:
            low = temperature
        else:
            high = temperature

    temperature = 0.5 * (low + high)
    return (
        (linear.T / temperature).contiguous(),
        (-0.5 * precision.T / temperature).contiguous(),
        (constant / temperature).contiguous(),
        means.contiguous(),
        variance.rsqrt().contiguous(),
        (weights * k).clamp_min(0.12).rsqrt().contiguous(),
        weights.contiguous(),
    )


def _posterior(x, mixture):
    linear, quadratic, constant = mixture[:3]
    flat = x.reshape(-1, x.shape[-1])
    logits = flat @ linear
    logits.addmm_(flat.square(), quadratic)
    logits.add_(constant)
    return torch.softmax(logits, -1).reshape(*x.shape[:-1], -1)


def _statistics(moments, mixture, occupancy):
    means, inv_std, mixing_scale, weights = mixture[3:]
    d = means.shape[1]
    mass = moments[..., :1]
    raw = moments[..., 1:d + 1]
    first = raw - mass * means
    second = moments[..., d + 1:] - 2.0 * means * raw
    second.add_(mass * means.square())
    second.mul_(inv_std.square()).sub_(mass)
    first.mul_(inv_std).mul_(mixing_scale[:, None])
    second.mul_(mixing_scale[:, None] * 0.7071067811865476)
    if occupancy:
        zero = (mass - weights[:, None]) * mixing_scale[:, None]
        zero.mul_(math.sqrt(d) * 0.85)
        return torch.cat((first, second, zero), -1).flatten(-2)
    return torch.cat((first, second), -1).flatten(-2)


def _reflect(indices, size):
    if size <= 1:
        return torch.zeros_like(indices)
    period = 2 * (size - 1)
    indices = indices.remainder(period)
    return torch.minimum(indices, period - indices)


def _neighbors(size, radius, spacing, device):
    axis = torch.arange(size, device=device)
    offsets = torch.arange(-radius, radius + 1, device=device) * spacing
    positions = _reflect(axis[:, None] + offsets[None, :], size)
    return (
        positions[:, None, :, None] * size + positions[None, :, None, :]
    ).reshape(size * size, -1).contiguous()


def _pool(size, device):
    centers = torch.arange(size // 2, device=device) * 2
    offsets = torch.arange(-1, 3, device=device)
    positions = _reflect(centers[:, None] + offsets[None, :], size)
    indices = (
        positions[:, None, :, None] * size + positions[None, :, None, :]
    ).reshape(-1, 16)
    w = torch.tensor([1.0, 3.0, 3.0, 1.0], device=device)
    weights = (w[:, None] * w[None, :]).reshape(1, 1, 16, 1)
    return indices.contiguous(), (weights / weights.sum()).contiguous()


def _spatial(size, bins, device, width=0.53):
    axis = torch.arange(size, device=device, dtype=torch.float32) + 0.5
    centers = torch.arange(bins, device=device, dtype=torch.float32) + 0.5
    centers.mul_(size / bins)
    sigma = width * size / bins
    basis = torch.exp(-0.5 * ((axis[None, :] - centers[:, None]) / sigma).square())
    basis.div_(basis.sum(1, keepdim=True))
    return (
        basis[:, None, :, None] * basis[None, :, None, :]
    ).reshape(bins * bins, size * size).contiguous()


def _spatial_basis(bins, count, device):
    axis = torch.arange(bins, device=device, dtype=torch.float32) + 0.5
    frequencies = torch.arange(bins, device=device, dtype=torch.float32)
    basis = torch.cos((math.pi / bins) * frequencies[:, None] * axis[None, :])
    basis = _unit(basis)
    pairs = sorted(
        ((a, b) for a in range(bins) for b in range(bins)),
        key=lambda p: (p[0] * p[0] + p[1] * p[1], p[0] + p[1], p[1])
    )
    rows = []
    for a, b in pairs[:count]:
        row = basis[a, :, None] * basis[b, None, :]
        if a + b == 0:
            row = row * 0.88
        elif a * a + b * b >= 4:
            row = row * 1.12
        rows.append(row.reshape(-1))
    return torch.stack(rows).contiguous()


def _gather(x, indices):
    b, _, d = x.shape
    return x.index_select(1, indices.reshape(-1)).reshape(
        b, indices.shape[0], indices.shape[1] * d
    )


def _moments(x):
    return torch.cat((torch.ones_like(x[..., :1]), x, x.square()), -1)


def _local_fisher(x, q, mixture, pool, occupancy):
    indices, weights = pool
    b, _, d = x.shape
    k = q.shape[-1]
    locations = len(indices)
    flat = indices.reshape(-1)
    local_q = q.index_select(1, flat).reshape(b, locations, 16, k)
    local_q.mul_(weights)
    z = _moments(x).index_select(1, flat)
    z = z.reshape(b * locations, 16, 2 * d + 1)
    local_q = local_q.reshape(b * locations, 16, k)
    moments = torch.bmm(local_q.transpose(1, 2), z)
    moments = moments.reshape(b, locations, k, 2 * d + 1)
    return _unit(_power(_statistics(moments, mixture, occupancy)))


def _spatial_fisher(x, q, mixture, spatial, basis, occupancy):
    b, locations, d = x.shape
    k = q.shape[-1]
    bins = len(spatial)
    weighted = q[:, None, :, :] * spatial[None, :, :, None]
    weighted = weighted.permute(0, 1, 3, 2).reshape(b, bins * k, locations)
    moments = torch.bmm(weighted, _moments(x))
    moments = moments.reshape(b, bins, k, 2 * d + 1)
    features = _unit(_power(_statistics(moments, mixture, occupancy)))
    compressed = torch.matmul(basis, features)
    return _unit(compressed.flatten(1))


class _Pyramid:
    def __init__(self, mode, supervised, device, generator):
        self.mode = mode
        self.supervised = supervised
        self.device = device
        self.generator = generator
        self.sizes = (32, 16, 8, 4)
        self.dimensions = (24, 40, 56, 64)
        self.components = (32, 32, 48 if supervised else 56, 48)
        self.bins = (3, 4, 3, 2)
        self.keep = (0, 6, 5, 3) if supervised else (6, 8, 6, 3)
        self.local_dimensions = (160, 224, 256)
        self.levels = []
        self.neighbors = [_neighbors(s, 1, 1, device) for s in self.sizes]
        self.raw_neighbors = _neighbors(32, 2, 1, device)
        self.hog_neighbors = _neighbors(32, 1, 2, device)
        self.pools = [_pool(s, device) for s in self.sizes[:-1]]
        self.spatial = [
            _spatial(s, bins, device, 0.48 if supervised else 0.53)
            for s, bins in zip(self.sizes, self.bins)
        ]
        self.basis = [
            _spatial_basis(bins, keep, device) if keep else None
            for bins, keep in zip(self.bins, self.keep)
        ]
        self.regions = [
            _spatial(s // 2, 2, device, 0.55) for s in self.sizes[:-1]
        ]
        self.local_spatial = (
            _spatial(8, 4, device, 0.55),
            _spatial(4, 3, device, 0.58),
        )
        angles = torch.arange(12, device=device, dtype=torch.float32)
        angles.mul_(math.pi / 6.0)
        self.directions = torch.stack((angles.cos(), angles.sin()), 0)
        axis = torch.arange(32, device=device)
        self.minus = _reflect(axis - 1, 32)
        self.plus = _reflect(axis + 1, 32)

    def _smooth(self, x):
        x = (
            x.index_select(1, self.minus) + 2.0 * x
            + x.index_select(1, self.plus)
        ) * 0.25
        return (
            x.index_select(2, self.minus) + 2.0 * x
            + x.index_select(2, self.plus)
        ) * 0.25

    def _raw(self, images):
        rgb = images.float() * (1.0 / 255.0)
        b = len(rgb)
        image_mean = rgb.mean((1, 2), keepdim=True)
        centered = rgb - image_mean
        image_scale = (
            centered.square().mean((1, 2, 3), keepdim=True) + 0.012
        ).rsqrt()
        relative = centered * image_scale

        if self.mode == 0:
            patches = _gather(
                rgb.reshape(b, 1024, 3), self.raw_neighbors
            ).reshape(b, 1024, 25, 3)
            local_mean = patches.mean(2, keepdim=True)
            contrast = patches - local_mean
            scale = (
                contrast.square().mean((2, 3), keepdim=True) + 0.0025
            ).rsqrt()
            contrast.mul_(scale)
            local_color = local_mean.squeeze(2)
            color = torch.cat((
                1.6 * (local_color - 0.48),
                0.65 * (local_color - image_mean.reshape(b, 1, 3))
                * image_scale.reshape(b, 1, 1),
                0.30 * scale.reshape(b, 1024, 1).log(),
            ), -1)
            return torch.cat((contrast.flatten(2), color), -1)

        dx = relative.index_select(2, self.plus) - relative.index_select(2, self.minus)
        dy = relative.index_select(1, self.plus) - relative.index_select(1, self.minus)
        channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        dx = dx.gather(-1, channel)
        dy = dy.gather(-1, channel)
        magnitude = (dx.square() + dy.square() + 1e-6).sqrt()
        gradient = torch.cat((dx, dy), -1)
        orientation = (gradient @ self.directions).clamp_min_(0)
        orientation.div_(magnitude).square_().square_()
        orientation.mul_(magnitude.sqrt())
        orientation = self._smooth(orientation)
        unsigned = orientation[..., :6] + orientation[..., 6:]
        field = torch.cat((
            orientation,
            unsigned * 0.70,
            self._smooth(relative) * 0.24,
            self._smooth(magnitude) * 0.35,
        ), -1)
        patches = _gather(field.reshape(b, 1024, -1), self.hog_neighbors)
        patches.mul_((patches.square().mean(-1, keepdim=True) + 0.012).rsqrt())
        absolute = (rgb.reshape(b, 1024, 3) - 0.48) * 1.3
        return torch.cat((patches, absolute), -1)

    def _descriptor(self, field, level):
        raw = field if level == 0 else _gather(field, self.neighbors[level])
        return _normalize(_project(raw, self.levels[level]["pca"]))

    def _local(self, descriptor, q, level):
        return _local_fisher(
            descriptor, q, self.levels[level]["mixture"],
            self.pools[level], self.supervised
        )

    def _advance(self, descriptor, q, level):
        local = self._local(descriptor, q, level)
        return _normalize(_project(local, self.levels[level]["local_pca"]))

    def _field_at(self, images, level):
        field = self._raw(images)
        for i in range(level):
            descriptor = self._descriptor(field, i)
            q = _posterior(descriptor, self.levels[i]["mixture"])
            field = self._advance(descriptor, q, i)
        return field

    def _sample_rows(self, x, count):
        b, locations, d = x.shape
        if count >= locations:
            return x.reshape(-1, d).contiguous()
        indices = torch.randint(
            locations, (b, count), device=self.device, generator=self.generator
        )
        return x.gather(1, indices[..., None].expand(-1, -1, d)).reshape(-1, d)

    def _sample_descriptors(self, images, level):
        size = self.sizes[level]
        count = min(size * size, math.ceil(98304 / len(images)))
        batch = 48 if self.device.type == "cuda" else 8
        chunks = []
        for start in range(0, len(images), batch):
            field = self._field_at(images[start:start + batch], level)
            raw = field if level == 0 else _gather(field, self.neighbors[level])
            chunks.append(self._sample_rows(raw, count))
        return torch.cat(chunks, 0)

    def _sample_local(self, images, level):
        size = self.sizes[level] // 2
        count = min(size * size, math.ceil(65536 / len(images)))
        batch = 48 if self.device.type == "cuda" else 8
        chunks = []
        for start in range(0, len(images), batch):
            field = self._field_at(images[start:start + batch], level)
            descriptor = self._descriptor(field, level)
            q = _posterior(descriptor, self.levels[level]["mixture"])
            local = self._local(descriptor, q, level)
            chunks.append(self._sample_rows(local, count))
        return torch.cat(chunks, 0)

    def _class_statistics(self, images, labels, classes, level):
        mixture = self.levels[level]["mixture"]
        d = mixture[3].shape[0] * (2 * mixture[3].shape[1] + 1)
        sums = torch.zeros((classes, 4 * d), device=self.device)
        counts = torch.bincount(labels, minlength=classes).float()
        batch = 64 if self.device.type == "cuda" else 8
        region_weights = self.regions[level]

        for start in range(0, len(images), batch):
            batch_images = images[start:start + batch]
            field = self._field_at(batch_images, level)
            descriptor = self._descriptor(field, level)
            q = _posterior(descriptor, mixture)
            local = self._local(descriptor, q, level)
            pooled = torch.matmul(region_weights, local).flatten(1)
            category = labels[start:start + batch]
            indicator = torch.zeros(
                (len(category), classes), device=self.device, dtype=torch.float32
            )
            indicator.scatter_(1, category[:, None], 1.0)
            sums.addmm_(indicator.T, pooled)

        means = sums / counts.clamp_min(1)[:, None]
        overall = sums.sum(0, keepdim=True) / len(images)
        means.sub_(overall)
        means.mul_((counts / counts.mean().clamp_min(1)).sqrt()[:, None])
        means = means.reshape(classes, 4, d)
        global_mean = means.mean(1, keepdim=True)
        residual = means - global_mean
        return torch.cat((
            1.7 * global_mean,
            0.80 * residual,
        ), 1).reshape(-1, d).contiguous()

    def fit(self, sample, images, labels, classes, initial=None):
        for level in range(4):
            if level == 0 and initial is not None:
                pca = initial.levels[0]["pca"]
                mixture = initial.levels[0]["mixture"]
            else:
                training = self._sample_descriptors(sample, level)
                exponent = 0.38 if level == 0 else (
                    0.29 if self.supervised else 0.32
                )
                pca = _pca(training, self.dimensions[level], exponent, 0.055)
                projected = _normalize(_project(training, pca))
                del training
                peak = 0.52 if self.supervised else 0.62
                mixture = _fit_mixture(
                    projected, self.components[level], self.generator, peak
                )
                del projected

            self.levels.append({"pca": pca, "mixture": mixture})

            if level < 3:
                between = None
                if self.supervised:
                    between = self._class_statistics(
                        images, labels, classes, level
                    )
                local = self._sample_local(sample, level)
                projection = _pca(
                    local, self.local_dimensions[level], 0.24, 0.10,
                    supervised=between
                )
                self.levels[level]["local_pca"] = projection
                del local, between
        return self

    def dimensions_out(self):
        result = []
        for i, info in enumerate(self.levels):
            if self.keep[i]:
                k, d = info["mixture"][3].shape
                result.append(self.keep[i] * k * (2 * d + int(self.supervised)))
        return result

    def encode_from_first(self, descriptor, q):
        outputs = []
        local_outputs = []
        for level, info in enumerate(self.levels):
            if level > 0:
                descriptor = self._descriptor(field, level)
                q = _posterior(descriptor, info["mixture"])
            if self.keep[level]:
                outputs.append(_spatial_fisher(
                    descriptor, q, info["mixture"], self.spatial[level],
                    self.basis[level], self.supervised
                ))
            if level < 3:
                field = self._advance(descriptor, q, level)
                if level >= 1:
                    pooled = torch.matmul(self.local_spatial[level - 1], field)
                    local_outputs.append(_unit(pooled))
        return outputs, local_outputs


def _polynomial(dot, linear, quadratic):
    cubic = 1.0 - linear - quadratic
    dot.clamp_(-1.0, 1.0)
    return dot * (linear + dot * (quadratic + cubic * dot))


class _Bank:
    def __init__(self, n, dimension, device, dtype, block_size, polynomial):
        self.n = n
        self.dimension = dimension
        self.device = device
        self.dtype = dtype
        self.block_size = block_size
        self.polynomial = polynomial
        self.blocks = [
            torch.empty(
                (min(block_size, n - start), dimension),
                device=device, dtype=dtype
            )
            for start in range(0, n, block_size)
        ]
        self.mean = None

    def write(self, start, features):
        offset = 0
        while offset < len(features):
            i, position = divmod(start + offset, self.block_size)
            block = self.blocks[i]
            count = min(len(block) - position, len(features) - offset)
            block[position:position + count].copy_(features[offset:offset + count])
            offset += count

    def center(self):
        total = torch.zeros(self.dimension, device=self.device)
        for block in self.blocks:
            total.add_(block.sum(0, dtype=torch.float32))
        self.mean = total / self.n
        for block in self.blocks:
            for start in range(0, len(block), 256):
                part = block[start:start + 256]
                part.copy_(_unit(part.float() - self.mean))

    def add_kernel(self, gram, weight):
        for i, left in enumerate(self.blocks):
            row = i * self.block_size
            for j in range(i + 1):
                right = self.blocks[j]
                col = j * self.block_size
                dot = (left @ right.T).float()
                kernel = _polynomial(dot, *self.polynomial)
                gram[row:row + len(left), col:col + len(right)].add_(
                    kernel, alpha=weight
                )
                if i != j:
                    gram[col:col + len(right), row:row + len(left)].add_(
                        kernel.T, alpha=weight
                    )
                del dot, kernel

    def similarity(self, features):
        test = _unit(features - self.mean).to(self.dtype)
        if len(test) == 1:
            values = [torch.mv(block, test[0]) for block in self.blocks]
            dot = torch.cat(values).float().unsqueeze(0)
        else:
            dot = torch.cat([test @ block.T for block in self.blocks], 1).float()
        return _polynomial(dot, *self.polynomial)


class _LocalBank:
    def __init__(self, n, locations, dimension, device, dtype):
        self.n = n
        self.locations = locations
        self.dimension = dimension
        self.device = device
        self.dtype = dtype
        self.data = torch.empty(
            (locations, n, dimension), device=device, dtype=dtype
        )
        self.mean = None

    def write(self, start, features):
        self.data[:, start:start + len(features)].copy_(features.transpose(0, 1))

    def center(self):
        mean = self.data.mean(1, dtype=torch.float32)
        self.mean = mean.unsqueeze(0)
        for start in range(0, self.n, 512):
            part = self.data[:, start:start + 512]
            part.copy_(_unit(part.float() - mean[:, None, :]))

    def add_kernel(self, gram, weight):
        block_size = 2048
        for start in range(0, self.n, block_size):
            stop = min(start + block_size, self.n)
            for col in range(0, start + 1, block_size):
                end = min(col + block_size, self.n)
                output = torch.zeros(
                    (stop - start, end - col), device=self.device
                )
                for k in range(0, self.locations, 4):
                    left = self.data[k:k + 4, start:stop]
                    right = self.data[k:k + 4, col:end]
                    dot = torch.bmm(left, right.transpose(1, 2)).float()
                    kernel = _polynomial(dot, 0.18, 0.54)
                    output.add_(kernel.sum(0))
                    del dot, kernel
                gram[start:stop, col:end].add_(
                    output, alpha=weight / self.locations
                )
                if start != col:
                    gram[col:end, start:stop].add_(
                        output.T, alpha=weight / self.locations
                    )

    def similarity(self, features):
        test = _unit(features - self.mean).to(self.dtype)
        dot = torch.bmm(
            self.data, test.permute(1, 2, 0)
        ).float()
        return _polynomial(dot, 0.18, 0.54).mean(0).T


def _ridge_solve(gram, targets, regularization, block_size=4096):
    n = len(gram)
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
                    alpha=-1.0
                )
            del solved, panel
        del factor

    result = targets.clone()
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        rhs = result[start:stop]
        if start:
            rhs.addmm_(gram[start:stop, :start], result[:start], alpha=-1.0)
        rhs.copy_(torch.linalg.solve_triangular(
            gram[start:stop, start:stop], rhs, upper=False
        ))

    for start in reversed(range(0, n, block_size)):
        stop = min(start + block_size, n)
        rhs = result[start:stop]
        if stop < n:
            rhs.addmm_(gram[stop:, start:stop].T, result[stop:], alpha=-1.0)
        rhs.copy_(torch.linalg.solve_triangular(
            gram[start:stop, start:stop].T, rhs, upper=True
        ))
    return result.contiguous()


class Classifier:
    def __init__(self):
        self.groups = []
        self.banks = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _make_views(self):
        device = self.device
        axis = torch.arange(32, device=device)
        offsets = (
            (0, 0, 0.30),
            (-2, -2, 0.105),
            (-2, 2, 0.105),
            (2, -2, 0.105),
            (2, 2, 0.105),
            (-3, 0, 0.07),
            (3, 0, 0.07),
            (0, -3, 0.07),
            (0, 3, 0.07),
        )
        indices = []
        weights = []
        for dy, dx, weight in offsets:
            y = _reflect(axis + dy, 32)
            x = _reflect(axis + dx, 32)
            grid = y[:, None] * 32 + x[None, :]
            indices.extend((grid.reshape(-1), grid.flip(1).reshape(-1)))
            weights.extend((0.5 * weight, 0.5 * weight))
        self.view_indices = torch.stack(indices).reshape(-1).contiguous()
        self.view_count = len(weights)
        self.view_weights = torch.tensor(
            weights, device=device, dtype=torch.float32
        ).reshape(1, -1, 1)

    def _augment(self, images):
        b = len(images)
        return images.reshape(b, 1024, 3).index_select(
            1, self.view_indices
        ).reshape(b * self.view_count, 32, 32, 3)

    def _average(self, features, batch):
        features = features.reshape(batch, self.view_count, -1)
        return _unit((features * self.view_weights).sum(1))

    def _average_local(self, features, batch):
        locations, d = features.shape[-2:]
        features = features.reshape(batch, self.view_count, locations, d)
        return _unit((features * self.view_weights[..., None]).sum(1))

    def _encode_group(self, group, images):
        batch = len(images)
        views = self._augment(images)
        first = group[0]
        raw = first._raw(views)
        descriptor = first._descriptor(raw, 0)
        del raw
        q = _posterior(descriptor, first.levels[0]["mixture"])
        result = []
        for pyramid in group:
            features, local = pyramid.encode_from_first(descriptor, q)
            averaged = [self._average(f, batch) for f in features]
            averaged.extend(self._average_local(f, batch) for f in local)
            result.append(averaged)
            del features, local
        return result

    def _make_banks(self, pyramid, n, dtype, block_size):
        if pyramid.supervised:
            weights = (0.047, 0.091, 0.077, 0.016, 0.019)
            polynomials = ((0.56, 0.33), (0.64, 0.29), (0.69, 0.25))
        else:
            weights = (0.025, 0.054, 0.077, 0.060, 0.015, 0.019)
            polynomials = (
                (0.40, 0.41), (0.49, 0.36),
                (0.58, 0.32), (0.65, 0.28)
            )

        banks = [
            _Bank(n, d, self.device, dtype, block_size, polynomial)
            for d, polynomial in zip(pyramid.dimensions_out(), polynomials)
        ]
        banks.append(_LocalBank(n, 16, 224, self.device, dtype))
        banks.append(_LocalBank(n, 9, 256, self.device, dtype))
        return list(zip(banks, weights))

    def _scores(self, images):
        kernel = None
        for group, bank_group in zip(self.groups, self.banks):
            encoded = self._encode_group(group, images)
            for outputs, banks in zip(encoded, bank_group):
                for features, (bank, weight) in zip(outputs, banks):
                    similarity = bank.similarity(features)
                    if kernel is None:
                        kernel = similarity * weight
                    else:
                        kernel.add_(similarity, alpha=weight)
            del encoded
        return kernel @ self.alpha + self.bias

    def _prepare_graph(self):
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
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
        self.groups = []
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
            raise ValueError("Training requires at least one image.")

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        inverse = torch.as_tensor(
            inverse, device=self.device, dtype=torch.long
        )
        self._make_views()

        sample_size = min(n, 3072 if cuda else 384)
        permutation = torch.randperm(n, device=self.device, generator=generator)
        sample = images.index_select(0, permutation[:sample_size])
        sample[1::2] = sample[1::2].flip(2)

        supervised_images = images.index_select(0, permutation)
        supervised_images[1::2] = supervised_images[1::2].flip(2)
        supervised_labels = inverse.index_select(0, permutation)

        for mode in range(2):
            standard = _Pyramid(mode, False, self.device, generator)
            standard.fit(
                sample, supervised_images, supervised_labels, len(self.classes)
            )
            supervised = _Pyramid(mode, True, self.device, generator)
            supervised.fit(
                sample, supervised_images, supervised_labels,
                len(self.classes), initial=standard
            )
            self.groups.append((standard, supervised))
            if cuda:
                torch.cuda.empty_cache()

        del sample, permutation, supervised_images, supervised_labels

        dtype = torch.float16 if cuda else torch.float32
        block_size = 4000 if cuda else 1024
        batch_size = 6 if cuda else 1

        for group in self.groups:
            bank_group = [
                self._make_banks(pyramid, n, dtype, block_size)
                for pyramid in group
            ]
            self.banks.append(bank_group)

            for start in range(0, n, batch_size):
                encoded = self._encode_group(
                    group, images[start:start + batch_size]
                )
                for outputs, banks in zip(encoded, bank_group):
                    for features, (bank, weight) in zip(outputs, banks):
                        bank.write(start, features)
                del encoded, outputs, features

            for banks in bank_group:
                for bank, weight in banks:
                    bank.center()

            if cuda:
                torch.cuda.empty_cache()

        del images
        if cuda:
            torch.cuda.empty_cache()

        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        for bank_group in self.banks:
            for banks in bank_group:
                for bank, weight in banks:
                    bank.add_kernel(gram, weight)

        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, inverse[:, None], 1.0)
        self.bias = targets.mean(0, keepdim=True)
        targets.sub_(self.bias)

        if cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.cuda.empty_cache()

        self.alpha = _ridge_solve(gram, targets, 0.065)
        del gram, targets, inverse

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
                np.ascontiguousarray(array), device=self.device, dtype=torch.uint8
            )
            predictions = torch.empty(n, device=self.device, dtype=torch.long)
            for i in range(n):
                self._graph_input.copy_(inputs[i:i + 1])
                self._graph.replay()
                predictions[i:i + 1].copy_(self._graph_output)
            return self.classes[predictions.cpu().numpy()]

        predictions = np.empty(n, dtype=np.int64)
        for i in range(n):
            image = torch.as_tensor(
                np.ascontiguousarray(array[i:i + 1]),
                device=self.device, dtype=torch.uint8
            )
            predictions[i] = self._scores(image).argmax(1).item()
        return self.classes[predictions]
