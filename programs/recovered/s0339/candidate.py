import math
import numpy as np
import torch


def _unit(x, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True).clamp_min_(eps))


def _power(x):
    return x.sign() * x.abs().sqrt_()


def _normalize_descriptor(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.065)


def _pca(x, dimensions, exponent, regularization):
    x = x.reshape(-1, x.shape[-1]).float().contiguous()
    mean = x.mean(0)
    x = x - mean
    n, d = x.shape
    dimensions = min(dimensions, d, max(1, n - 1))

    if n < d:
        covariance = (x @ x.T) / max(1, n - 1)
        values, vectors = torch.linalg.eigh(covariance)
        values = values[-dimensions:].flip(0).clamp_min_(0)
        vectors = vectors[:, -dimensions:].flip(1).contiguous()
        vectors = x.T @ vectors
        vectors = _unit(vectors.T).T.contiguous()
    else:
        covariance = (x.T @ x) / max(1, n - 1)
        values, vectors = torch.linalg.eigh(covariance)
        values = values[-dimensions:].flip(0).clamp_min_(0)
        vectors = vectors[:, -dimensions:].flip(1).contiguous()

    floor = values.mean().clamp_min(1e-8) * regularization
    projection = vectors * (values + floor).pow(-exponent)
    scale = (values * (values + floor).pow(-2.0 * exponent)).mean()
    projection.mul_(scale.clamp_min(1e-10).rsqrt())
    return mean, projection.contiguous()


def _project(x, pca):
    return (x - pca[0]) @ pca[1]


def _fit_mixture(x, components, generator, target_peak=0.62):
    x = x.reshape(-1, x.shape[-1]).float().contiguous()
    n, d = x.shape
    k = min(components, n)
    device = x.device
    x2 = x.square()

    indices = torch.randperm(n, device=device, generator=generator)[:k]
    means = x.index_select(0, indices).clone()
    variance = torch.ones_like(means)
    weights = torch.full((k,), 1.0 / k, device=device)

    for iteration in range(16):
        scores = x @ means.T
        scores.sub_(0.5 * means.square().sum(1))
        temperature = 1.2 if iteration < 4 else 0.67
        q = torch.softmax(scores / temperature, 1)
        counts = q.sum(0).clamp_min_(1e-5)
        means = (q.T @ x) / counts[:, None]
        weights = counts / counts.sum()

    for iteration in range(8):
        precision = variance.reciprocal()
        linear = means * precision
        constant = weights.clamp_min(1e-8).log() - 0.5 * (
            means.square() * precision + variance.log()
        ).sum(1)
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
    constant = weights.clamp_min(1e-8).log() - 0.5 * (
        means.square() * precision + variance.log()
    ).sum(1)

    logits = x[:24576] @ linear.T
    logits.addmm_(x2[:24576], precision.T, alpha=-0.5)
    logits.add_(constant)

    low, high = 0.28, 4.5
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
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    logits = flat @ linear
    logits.addmm_(flat.square(), quadratic)
    logits.add_(constant)
    return torch.softmax(logits, -1).reshape(*shape[:-1], -1)


def _fisher_statistics(moments, mixture):
    means, inv_std, mixing_scale = mixture[3:]
    d = means.shape[1]
    mass = moments[..., :1]
    raw_first = moments[..., 1:d + 1]
    raw_second = moments[..., d + 1:]

    first = raw_first - mass * means
    second = raw_second - (2.0 * means) * raw_first
    second.add_(mass * means.square())
    second.mul_(inv_std.square()).sub_(mass)
    first.mul_(inv_std)
    first.mul_(mixing_scale[:, None])
    second.mul_(mixing_scale[:, None] * 0.7071067811865476)
    return torch.cat((first, second), -1).flatten(-2)


def _reflect(indices, size):
    if size <= 1:
        return torch.zeros_like(indices)
    period = 2 * (size - 1)
    indices = indices.remainder(period)
    return torch.minimum(indices, period - indices)


def _neighborhood_indices(size, radius, spacing, device):
    center = torch.arange(size, device=device)
    shifts = torch.arange(-radius, radius + 1, device=device) * spacing
    axis = _reflect(center[:, None] + shifts[None, :], size)
    return (
        axis[:, None, :, None] * size + axis[None, :, None, :]
    ).reshape(size * size, -1).contiguous()


def _pool_indices(size, device, broad=False):
    centers = torch.arange(size // 2, device=device) * 2
    offsets = torch.arange(-1, 3, device=device)
    axis = _reflect(centers[:, None] + offsets[None, :], size)
    indices = (
        axis[:, None, :, None] * size + axis[None, :, None, :]
    ).reshape(-1, 16)
    if broad:
        w = torch.tensor([1.0, 2.0, 2.0, 1.0], device=device)
    else:
        w = torch.tensor([1.0, 3.0, 3.0, 1.0], device=device)
    weights = (w[:, None] * w[None, :]).reshape(1, 1, 16, 1)
    return indices.contiguous(), (weights / weights.sum()).contiguous()


def _spatial_weights(size, bins, device, width):
    axis = torch.arange(size, device=device, dtype=torch.float32) + 0.5
    centers = torch.arange(bins, device=device, dtype=torch.float32) + 0.5
    centers = centers * (size / bins)
    sigma = width * size / bins
    basis = torch.exp(-0.5 * ((axis[None, :] - centers[:, None]) / sigma).square())
    basis = basis / basis.sum(1, keepdim=True)
    return (
        basis[:, None, :, None] * basis[None, :, None, :]
    ).reshape(bins * bins, size * size).contiguous()


def _gather_neighborhood(x, indices):
    b, _, d = x.shape
    return x.index_select(1, indices.reshape(-1)).reshape(
        b, indices.shape[0], indices.shape[1] * d
    )


def _moment_input(x):
    return torch.cat((torch.ones_like(x[..., :1]), x, x.square()), -1)


def _local_fisher(x, q, mixture, pool):
    indices, weights = pool
    b, _, d = x.shape
    k = q.shape[-1]
    locations = indices.shape[0]
    flat_indices = indices.reshape(-1)

    q_local = q.index_select(1, flat_indices).reshape(b, locations, 16, k)
    q_local = (q_local * weights).reshape(b * locations, 16, k)
    z = _moment_input(x).index_select(1, flat_indices)
    z = z.reshape(b * locations, 16, 2 * d + 1)
    moments = torch.bmm(q_local.transpose(1, 2), z)
    moments = moments.reshape(b, locations, k, 2 * d + 1)
    return _unit(_power(_fisher_statistics(moments, mixture)))


def _spatial_fisher(x, q, mixture, spatial, intra):
    b, locations, d = x.shape
    k = q.shape[-1]
    bins = spatial.shape[0]

    z = _moment_input(x)
    weighted = q[:, None, :, :] * spatial[None, :, :, None]
    weighted = weighted.permute(0, 1, 3, 2).reshape(b, bins * k, locations)
    moments = torch.bmm(weighted, z).reshape(b, bins, k, 2 * d + 1)
    fv = _power(_fisher_statistics(moments, mixture))

    if intra:
        fv = fv.reshape(b, bins, k, 2 * d)
        energy = fv.square().sum(-1, keepdim=True)
        floor = energy.mean(-2, keepdim=True) * 0.12 + 1e-10
        fv = fv * (energy + floor).pow(-0.22)
        fv = fv.flatten(-2)

    return _unit(_unit(fv).flatten(1))


def _discriminant_projection(local, image_features, labels, class_count, pca, strength):
    mean, projection = pca
    n = image_features.shape[0]
    d = image_features.shape[1]
    if class_count < 2 or n < 4:
        return pca

    feature_mean = image_features.mean(0)
    centered = image_features - feature_mean
    covariance = (centered.T @ centered) / n
    counts = torch.bincount(labels, minlength=class_count).float().clamp_min_(1)
    sums = torch.zeros(
        (class_count, d), device=local.device, dtype=torch.float32
    )
    sums.index_add_(0, labels, centered)
    between = sums.T / (counts * n).sqrt()[None, :]

    local_centered = local - mean
    local_covariance = (local_centered.T @ local_centered) / len(local_centered)
    image_energy = covariance.diagonal().mean().clamp_min(1e-12)
    local_energy = local_covariance.diagonal().mean().clamp_min(1e-12)
    covariance.add_(
        local_covariance,
        alpha=0.30 * (image_energy / local_energy).item(),
    )
    covariance.diagonal().add_(image_energy * 0.42)

    factor = torch.linalg.cholesky(covariance)
    whitened = torch.linalg.solve_triangular(factor, between, upper=False)
    small = whitened.T @ whitened
    small = 0.5 * (small + small.T)
    values, vectors = torch.linalg.eigh(small)
    rank = min(96, class_count - 1, d)
    values = values[-rank:].flip(0).clamp_min_(1e-10)
    vectors = vectors[:, -rank:].flip(1).contiguous()

    directions = torch.linalg.solve_triangular(
        factor.T, whitened @ vectors, upper=True
    )
    variance = (directions * (local_covariance @ directions)).sum(0)
    directions = directions * variance.clamp_min(1e-10).rsqrt()
    reliability = (values / values.mean().clamp_min(1e-10)).pow(0.18)
    reliability.clamp_(0.45, 1.65)
    directions.mul_(reliability * strength)

    return mean, torch.cat((projection, directions), 1).contiguous()


class _FisherPyramid:
    def __init__(self, mode, device, generator):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.sizes = (32, 16, 8, 4)

        if mode == 0:
            self.dimensions = (24, 40, 56, 64)
            self.components = (32, 32, 56, 48)
            self.bins = (3, 3, 3, 2)
            self.local_dimensions = (160, 224, 256)
            widths = (0.54, 0.48, 0.53, 0.55)
        elif mode == 1:
            self.dimensions = (24, 40, 56, 64)
            self.components = (32, 32, 56, 48)
            self.bins = (3, 3, 3, 2)
            self.local_dimensions = (160, 224, 256)
            widths = (0.54, 0.47, 0.51, 0.53)
        else:
            self.dimensions = (24, 40, 56, 64)
            self.components = (24, 32, 40, 48)
            self.bins = (2, 3, 3, 2)
            self.local_dimensions = (160, 208, 240)
            widths = (0.51, 0.55, 0.56, 0.60)

        self.levels = []
        self.neighbors = [
            _neighborhood_indices(s, 1, 1, device) for s in self.sizes
        ]
        self.raw_neighbors = _neighborhood_indices(32, 2, 1, device)
        self.hog_neighbors = _neighborhood_indices(32, 1, 2, device)
        self.pools = [
            _pool_indices(s, device, mode == 2) for s in self.sizes[:-1]
        ]
        self.spatial = [
            _spatial_weights(s, bins, device, width)
            for s, bins, width in zip(self.sizes, self.bins, widths)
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

    def _gradients(self, relative):
        dx = relative.index_select(2, self.plus) - relative.index_select(2, self.minus)
        dy = relative.index_select(1, self.plus) - relative.index_select(1, self.minus)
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
        return orientations, unsigned, magnitude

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
            patches = _gather_neighborhood(
                rgb.reshape(b, 1024, 3), self.raw_neighbors
            ).reshape(b, 1024, 25, 3)
            local_mean = patches.mean(2, keepdim=True)
            contrast = patches - local_mean
            scale = torch.rsqrt(
                contrast.square().mean((2, 3), keepdim=True) + 0.0025
            )
            contrast = contrast * scale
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

        orientations, unsigned, magnitude = self._gradients(relative)

        if self.mode == 1:
            color = self._smooth(relative) * 0.24
            field = torch.cat(
                (
                    orientations,
                    unsigned * 0.70,
                    color,
                    self._smooth(magnitude) * 0.35,
                ),
                -1,
            )
            patches = _gather_neighborhood(
                field.reshape(b, 1024, -1), self.hog_neighbors
            )
            local_scale = torch.rsqrt(patches.square().mean(-1, keepdim=True) + 0.012)
            patches = patches * local_scale
            absolute = (rgb.reshape(b, 1024, 3) - 0.48) * 1.3
            return torch.cat((patches, absolute), -1)

        opponent = (rgb - 0.48) @ self.opponent
        patches = _gather_neighborhood(
            opponent.reshape(b, 1024, 3), self.raw_neighbors
        ).reshape(b, 1024, 25, 3)
        local_mean = patches.mean(2, keepdim=True)
        contrast = patches - local_mean
        channel_scale = torch.rsqrt(contrast.square().mean(2, keepdim=True) + 0.0036)
        contrast = (contrast * channel_scale).flatten(2)
        gradient_field = torch.cat(
            (
                unsigned,
                0.3 * orientations,
                0.4 * self._smooth(magnitude),
            ),
            -1,
        )
        gradient_patches = _gather_neighborhood(
            gradient_field.reshape(b, 1024, -1), self.hog_neighbors
        )
        gradient_patches = gradient_patches * torch.rsqrt(
            gradient_patches.square().mean(-1, keepdim=True) + 0.014
        )
        color = torch.cat(
            (
                2.1 * local_mean.squeeze(2),
                0.75 * self._smooth(relative).reshape(b, 1024, 3),
                0.32 * channel_scale.squeeze(2).log(),
            ),
            -1,
        )
        return torch.cat((contrast, 0.60 * gradient_patches, color), -1)

    def _descriptor(self, field, level):
        raw = field if level == 0 else _gather_neighborhood(
            field, self.neighbors[level]
        )
        return _normalize_descriptor(_project(raw, self.levels[level]["pca"]))

    def _advance(self, descriptor, q, level):
        info = self.levels[level]
        local = _local_fisher(descriptor, q, info["mixture"], self.pools[level])
        return _normalize_descriptor(_project(local, info["local_pca"]))

    def _field_at(self, images, level):
        field = self._raw(images)
        for index in range(level):
            descriptor = self._descriptor(field, index)
            q = _posterior(descriptor, self.levels[index]["mixture"])
            field = self._advance(descriptor, q, index)
        return field

    def _sample_rows(self, x, count):
        b, locations, d = x.shape
        if count >= locations:
            return x.reshape(-1, d).contiguous()
        indices = torch.randint(
            locations, (b, count), device=self.device, generator=self.generator
        )
        return x.gather(1, indices[..., None].expand(-1, -1, d)).reshape(-1, d)

    def _training_descriptors(self, images, level):
        size = self.sizes[level]
        limit = 98304 if self.device.type == "cuda" else 12288
        count = min(size * size, max(1, math.ceil(limit / len(images))))
        chunks = []
        batch = 40 if self.device.type == "cuda" else 4
        for start in range(0, len(images), batch):
            field = self._field_at(images[start:start + batch], level)
            raw = field if level == 0 else _gather_neighborhood(
                field, self.neighbors[level]
            )
            chunks.append(self._sample_rows(raw, count))
        return torch.cat(chunks, 0)

    def _training_local(self, images, level):
        size = self.sizes[level] // 2
        limit = 65536 if self.device.type == "cuda" else 8192
        count = min(size * size, max(1, math.ceil(limit / len(images))))
        chunks = []
        batch = 40 if self.device.type == "cuda" else 4
        mixture = self.levels[level]["mixture"]
        for start in range(0, len(images), batch):
            field = self._field_at(images[start:start + batch], level)
            descriptor = self._descriptor(field, level)
            q = _posterior(descriptor, mixture)
            local = _local_fisher(descriptor, q, mixture, self.pools[level])
            chunks.append(self._sample_rows(local, count))
        return torch.cat(chunks, 0)

    def _image_local_means(self, images, level):
        mixture = self.levels[level]["mixture"]
        d = 2 * mixture[3].numel()
        result = torch.empty(
            (len(images), d), device=self.device, dtype=torch.float32
        )
        batch = 48 if self.device.type == "cuda" else 4
        for start in range(0, len(images), batch):
            x = images[start:start + batch]
            both = torch.cat((x, x.flip(2)), 0)
            field = self._field_at(both, level)
            descriptor = self._descriptor(field, level)
            q = _posterior(descriptor, mixture)
            local = _local_fisher(descriptor, q, mixture, self.pools[level])
            means = local.mean(1)
            result[start:start + len(x)] = (
                means[:len(x)] + means[len(x):]
            ) * 0.5
        return result

    def fit(self, sample, images, labels, class_count):
        for level in range(4):
            raw = self._training_descriptors(sample, level)
            exponent = 0.38 if level == 0 else 0.32
            if self.mode == 2:
                exponent = 0.36 if level == 0 else 0.28
            pca = _pca(raw, self.dimensions[level], exponent, 0.055)
            projected = _normalize_descriptor(_project(raw, pca))
            del raw

            peak = 0.62 if self.mode != 2 else 0.56
            mixture = _fit_mixture(
                projected, self.components[level], self.generator, peak
            )
            del projected
            self.levels.append({"pca": pca, "mixture": mixture})

            if level < 3:
                local = self._training_local(sample, level)
                local_pca = _pca(
                    local, self.local_dimensions[level], 0.24, 0.10
                )
                if self.mode == 2 and len(images) >= 256:
                    image_means = self._image_local_means(images, level)
                    strength = (0.72, 0.90, 1.00)[level]
                    local_pca = _discriminant_projection(
                        local,
                        image_means,
                        labels,
                        class_count,
                        local_pca,
                        strength,
                    )
                    del image_means
                self.levels[level]["local_pca"] = local_pca
                del local

        return self

    def feature_dimensions(self):
        return [
            self.bins[i] ** 2 * self.levels[i]["mixture"][3].numel() * 2
            for i in range(4)
        ]

    def encode(self, images):
        field = self._raw(images)
        outputs = []
        for level, info in enumerate(self.levels):
            descriptor = self._descriptor(field, level)
            q = _posterior(descriptor, info["mixture"])
            outputs.append(
                _spatial_fisher(
                    descriptor,
                    q,
                    info["mixture"],
                    self.spatial[level],
                    self.mode == 2,
                )
            )
            if level < 3:
                field = self._advance(descriptor, q, level)
        return outputs


def _kernel_transform(dot):
    dot.clamp_(-1.0, 1.0)
    return dot * (0.62 + dot * (0.29 + 0.09 * dot))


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
                device=device,
                dtype=dtype,
            )
            for start in range(0, n, block_size)
        ]
        self.mean = None
        self.scale = None

    def write(self, start, features):
        offset = 0
        while offset < len(features):
            block_index, position = divmod(start + offset, self.block_size)
            block = self.blocks[block_index]
            count = min(len(block) - position, len(features) - offset)
            block[position:position + count].copy_(
                features[offset:offset + count]
            )
            offset += count

    def center(self):
        total = torch.zeros(self.dimension, device=self.device, dtype=torch.float32)
        second = torch.zeros_like(total)
        for block in self.blocks:
            for start in range(0, len(block), 512):
                x = block[start:start + 512].float()
                total.add_(x.sum(0))
                second.add_(x.square().sum(0))

        self.mean = total / self.n
        variance = (second / self.n - self.mean.square()).clamp_min_(0)
        floor = variance.mean().clamp_min(1e-12)
        self.scale = (variance / floor + 0.60).pow(-0.10)

        for block in self.blocks:
            for start in range(0, len(block), 384):
                part = block[start:start + 384]
                normalized = _unit((part.float() - self.mean) * self.scale)
                part.copy_(normalized)

    def add_kernel(self, gram, weight):
        for i, left in enumerate(self.blocks):
            row = i * self.block_size
            for j in range(i + 1):
                right = self.blocks[j]
                col = j * self.block_size
                dot = (left @ right.T).float()
                kernel = _kernel_transform(dot)
                gram[row:row + len(left), col:col + len(right)].add_(
                    kernel, alpha=weight
                )
                if i != j:
                    gram[col:col + len(right), row:row + len(left)].add_(
                        kernel.T, alpha=weight
                    )
                del dot, kernel

    def similarity(self, features):
        test = _unit((features - self.mean) * self.scale).to(self.dtype)
        if test.shape[0] == 1:
            if self.device.type == "cuda":
                expanded = test.expand(8, -1).contiguous()
                parts = [(block @ expanded.T)[:, 0] for block in self.blocks]
                dot = torch.cat(parts).float().unsqueeze(0)
            else:
                parts = [torch.mv(block, test[0]) for block in self.blocks]
                dot = torch.cat(parts).float().unsqueeze(0)
        else:
            dot = torch.cat([test @ block.T for block in self.blocks], 1).float()
        return _kernel_transform(dot)


def _ridge_solve(gram, targets, regularization, block_size=3072):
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
                left = solved[row - stop:row_stop - stop]
                target = gram[row:row_stop, stop:row_stop]
                target.addmm_(
                    left,
                    solved[:row_stop - stop].T,
                    beta=1.0,
                    alpha=-1.0,
                )
            del left, target, panel, solved
        del factor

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
            (0, 0, 0.165),
            (-2, -2, 0.0475),
            (-2, 2, 0.0475),
            (2, -2, 0.0475),
            (2, 2, 0.0475),
            (-2, 0, 0.0275),
            (2, 0, 0.0275),
            (0, -2, 0.0275),
            (0, 2, 0.0275),
        )

        for dy, dx, weight in offsets:
            y = _reflect(axis + dy, 32)
            x = _reflect(axis + dx, 32)
            grid = y[:, None] * 32 + x[None, :]
            indices.append(grid.reshape(-1))
            indices.append(grid.flip(1).reshape(-1))
            weights.extend((weight, weight))

        self.view_indices = torch.stack(indices).reshape(-1).contiguous()
        self.translation_count = len(weights)

        coordinate = torch.arange(32, device=device, dtype=torch.float32)
        coordinate = (coordinate - 15.5) * 0.875 + 15.5
        base = coordinate.floor().long()
        fraction = coordinate - base.float()
        low = _reflect(base, 32)
        high = _reflect(base + 1, 32)

        self.zoom_indices = torch.stack(
            (
                low[:, None] * 32 + low[None, :],
                low[:, None] * 32 + high[None, :],
                high[:, None] * 32 + low[None, :],
                high[:, None] * 32 + high[None, :],
            ),
            0,
        ).reshape(-1).contiguous()

        self.zoom_weights = torch.stack(
            (
                (1 - fraction[:, None]) * (1 - fraction[None, :]),
                (1 - fraction[:, None]) * fraction[None, :],
                fraction[:, None] * (1 - fraction[None, :]),
                fraction[:, None] * fraction[None, :],
            ),
            0,
        ).reshape(1, 4, 1024, 1).contiguous()

        weights.extend((0.035, 0.035))
        self.view_count = len(weights)
        self.view_weights = torch.tensor(
            weights, device=device, dtype=torch.float32
        ).reshape(1, -1, 1)
        self.view_weights.div_(self.view_weights.sum())

    def _augment(self, x):
        b = len(x)
        flat = x.reshape(b, 1024, 3)
        translated = flat.index_select(1, self.view_indices)
        translated = translated.reshape(b, self.translation_count, 32, 32, 3)
        zoom = flat.index_select(1, self.zoom_indices)
        zoom = zoom.reshape(b, 4, 1024, 3).float()
        zoom = (zoom * self.zoom_weights).sum(1)
        zoom = zoom.reshape(b, 1, 32, 32, 3)
        views = torch.cat(
            (translated.float(), zoom, zoom.flip(3)), 1
        )
        return views.reshape(b * self.view_count, 32, 32, 3)

    def _encode_views(self, pyramid, images):
        batch = len(images)
        views = self._augment(images)
        encoded = pyramid.encode(views)
        return [
            _unit(
                (
                    features.reshape(batch, self.view_count, -1)
                    * self.view_weights
                ).sum(1)
            )
            for features in encoded
        ]

    def _scores(self, x):
        kernel = None
        for pyramid, banks, weights in zip(
            self.pyramids, self.banks, self.kernel_weights
        ):
            encoded = self._encode_views(pyramid, x)
            for features, bank, weight in zip(encoded, banks, weights):
                similarity = bank.similarity(features)
                if kernel is None:
                    kernel = similarity * weight
                else:
                    kernel.add_(similarity, alpha=weight)
            del encoded

        return kernel @ self.alpha + self.bias

    def _prepare_graph(self):
        if self.device.type != "cuda":
            return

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
        self.pyramids = []
        self.banks = []
        self.alpha = None

        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

        self._make_views()

        self.kernel_weights = (
            (0.036, 0.085, 0.133, 0.091),
            (0.030, 0.084, 0.132, 0.099),
            (0.016, 0.064, 0.125, 0.105),
        )

        sample_size = min(n, 3072 if cuda else 256)

        for mode in range(3):
            selection = torch.randperm(
                n, device=self.device, generator=generator
            )[:sample_size]
            sample = x.index_select(0, selection)
            sample[1::2] = sample[1::2].flip(2)

            pyramid = _FisherPyramid(mode, self.device, generator)
            pyramid.fit(sample, x, inverse, len(self.classes))
            self.pyramids.append(pyramid)
            del sample, selection

            if cuda:
                torch.cuda.empty_cache()

        dtype = torch.float16 if cuda else torch.float32
        block_size = 4000 if cuda else 512
        batch_size = 6 if cuda else 1

        for pyramid in self.pyramids:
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

            for bank in banks:
                bank.center()

            if cuda:
                torch.cuda.empty_cache()

        del x
        if cuda:
            torch.cuda.empty_cache()

        gram = torch.zeros(
            (n, n), device=self.device, dtype=torch.float32
        )

        for banks, weights in zip(self.banks, self.kernel_weights):
            for bank, weight in zip(banks, weights):
                bank.add_kernel(gram, weight)

        targets = torch.zeros(
            (n, len(self.classes) + 1),
            device=self.device,
            dtype=torch.float32,
        )
        targets.scatter_(1, inverse[:, None], 1.0)
        targets[:, -1] = 1.0

        if cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.cuda.empty_cache()

        solution = _ridge_solve(gram, targets, 0.085)
        del gram, targets, inverse

        intercept_solution = solution[:, -1:]
        class_solution = solution[:, :-1]
        self.bias = (
            class_solution.sum(0, keepdim=True)
            / intercept_solution.sum().clamp_min(1e-10)
        )
        self.alpha = (class_solution - intercept_solution * self.bias).contiguous()
        del solution, intercept_solution, class_solution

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
