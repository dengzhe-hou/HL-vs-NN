import math
import numpy as np
import torch


def _unit(x, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True).clamp_min_(eps))


def _power(x):
    return x.sign() * x.abs().sqrt_()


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
    projected = x @ projection
    scale = projected.square().mean().clamp_min(1e-10).rsqrt()
    projection.mul_(scale)
    return mean, projection


def _project(x, pca):
    mean, projection = pca
    return (x - mean) @ projection


def _normalize_descriptor(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.065)


def _fit_mixture(x, components, generator):
    x = x.reshape(-1, x.shape[-1]).float().contiguous()
    n, d = x.shape
    device = x.device
    k = min(components, n)
    x2 = x.square()
    indices = torch.randperm(n, device=device, generator=generator)[:k]
    means = x.index_select(0, indices).clone()
    variance = torch.ones_like(means)
    weights = torch.full((k,), 1.0 / k, device=device)

    for iteration in range(13):
        scores = x @ means.T
        scores.sub_(0.5 * means.square().sum(1))
        temperature = 1.15 if iteration < 3 else 0.68
        q = torch.softmax(scores / temperature, dim=1)
        counts = q.sum(0).clamp_min_(1e-5)
        means = (q.T @ x) / counts[:, None]
        weights = counts / counts.sum()

    for iteration in range(6):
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
    logits = x[:16384] @ linear.T
    logits.addmm_(x2[:16384], precision.T, alpha=-0.5)
    logits.add_(constant)

    low, high = 0.30, 4.0
    for _ in range(9):
        temperature = (low + high) * 0.5
        peak = torch.softmax(logits / temperature, 1).amax(1).mean().item()
        if peak > 0.62:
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
    q = torch.softmax(logits, dim=-1)
    return q.reshape(*shape[:-1], -1)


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
    result = torch.cat((first, second), dim=-1)
    return result.flatten(-2)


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
    weights = weights / weights.sum()
    return indices.contiguous(), weights.contiguous()


def _spatial_weights(size, bins, device):
    axis = torch.arange(size, device=device, dtype=torch.float32) + 0.5
    centers = (torch.arange(bins, device=device, dtype=torch.float32) + 0.5)
    centers = centers * (size / bins)
    sigma = 0.53 * size / bins
    basis = torch.exp(-0.5 * ((axis[None, :] - centers[:, None]) / sigma).square())
    basis = basis / basis.sum(1, keepdim=True)
    weights = (
        basis[:, None, :, None] * basis[None, :, None, :]
    ).reshape(bins * bins, size * size)
    return weights.contiguous()


def _gather_neighborhood(x, indices):
    b, _, d = x.shape
    return x.index_select(1, indices.reshape(-1)).reshape(
        b, indices.shape[0], indices.shape[1] * d
    )


def _moment_input(x):
    return torch.cat((torch.ones_like(x[..., :1]), x, x.square()), dim=-1)


def _local_fisher(x, q, mixture, pool):
    indices, weights = pool
    b, _, d = x.shape
    k = q.shape[-1]
    locations = indices.shape[0]
    flat_indices = indices.reshape(-1)
    q_local = q.index_select(1, flat_indices).reshape(b, locations, 16, k)
    q_local = q_local * weights
    z = _moment_input(x).index_select(1, flat_indices)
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
    z = _moment_input(x)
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
        self.dimensions = (24, 40, 56, 64)
        self.components = (32, 32, 56, 48)
        self.bins = (3, 4, 3, 2)
        self.local_dimensions = (160, 224, 256)
        self.levels = []
        self.neighbors = [
            _neighborhood_indices(s, 1, 1, device) for s in self.sizes
        ]
        self.raw_neighbors = _neighborhood_indices(32, 2, 1, device)
        self.hog_neighbors = _neighborhood_indices(32, 1, 2, device)
        self.pools = [_pool_indices(s, device) for s in self.sizes[:-1]]
        self.spatial = [
            _spatial_weights(s, bins, device)
            for s, bins in zip(self.sizes, self.bins)
        ]
        angles = torch.arange(12, device=device, dtype=torch.float32)
        angles = angles * (math.pi / 6.0)
        self.directions = torch.stack((angles.cos(), angles.sin()), dim=0)
        axis = torch.arange(32, device=device)
        self.minus = _reflect(axis - 1, 32)
        self.plus = _reflect(axis + 1, 32)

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
                dim=-1,
            )
            return torch.cat((contrast.flatten(2), color), dim=-1)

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
            dim=-1,
        )
        patches = _gather_neighborhood(
            field.reshape(b, 1024, -1), self.hog_neighbors
        )
        local_scale = torch.rsqrt(patches.square().mean(-1, keepdim=True) + 0.012)
        patches = patches * local_scale
        absolute = (rgb.reshape(b, 1024, 3) - 0.48) * 1.3
        return torch.cat((patches, absolute), dim=-1)

    def _descriptor(self, field, level):
        if level == 0:
            raw = field
        else:
            raw = _gather_neighborhood(field, self.neighbors[level])
        projected = _project(raw, self.levels[level]["pca"])
        return _normalize_descriptor(projected)

    def _advance(self, descriptor, q, level):
        info = self.levels[level]
        fv = _local_fisher(descriptor, q, info["mixture"], self.pools[level])
        field = _project(fv, info["local_pca"])
        return _normalize_descriptor(field)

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
        count = min(size * size, max(1, math.ceil(73728 / len(images))))
        chunks = []
        batch = 32 if self.device.type == "cuda" else 8
        for start in range(0, len(images), batch):
            field = self._field_at(images[start:start + batch], level)
            if level == 0:
                raw = field
            else:
                raw = _gather_neighborhood(field, self.neighbors[level])
            chunks.append(self._sample_rows(raw, count))
        return torch.cat(chunks, dim=0)

    def _training_local(self, images, level):
        size = self.sizes[level] // 2
        count = min(size * size, max(1, math.ceil(49152 / len(images))))
        chunks = []
        batch = 32 if self.device.type == "cuda" else 8
        for start in range(0, len(images), batch):
            field = self._field_at(images[start:start + batch], level)
            descriptor = self._descriptor(field, level)
            mixture = self.levels[level]["mixture"]
            q = _posterior(descriptor, mixture)
            local = _local_fisher(descriptor, q, mixture, self.pools[level])
            chunks.append(self._sample_rows(local, count))
        return torch.cat(chunks, dim=0)

    def fit(self, images):
        for level in range(4):
            sample = self._training_descriptors(images, level)
            exponent = 0.38 if level == 0 else 0.32
            pca = _pca(sample, self.dimensions[level], exponent, 0.055)
            projected = _normalize_descriptor(_project(sample, pca))
            del sample
            mixture = _fit_mixture(
                projected, self.components[level], self.generator
            )
            del projected
            self.levels.append({"pca": pca, "mixture": mixture})
            if level < 3:
                local = self._training_local(images, level)
                local_pca = _pca(
                    local, self.local_dimensions[level], 0.24, 0.10
                )
                self.levels[level]["local_pca"] = local_pca
                del local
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
                device=device,
                dtype=dtype,
            )
            for start in range(0, n, block_size)
        ]
        self.mean = None

    def write(self, start, features):
        offset = 0
        while offset < features.shape[0]:
            block_index, position = divmod(start + offset, self.block_size)
            block = self.blocks[block_index]
            count = min(len(block) - position, len(features) - offset)
            block[position:position + count].copy_(features[offset:offset + count])
            offset += count

    def center(self):
        total = torch.zeros(self.dimension, device=self.device, dtype=torch.float32)
        for block in self.blocks:
            total.add_(block.sum(0, dtype=torch.float32))
        self.mean = total / self.n
        for block in self.blocks:
            for start in range(0, len(block), 256):
                part = block[start:start + 256]
                normalized = _unit(part.float() - self.mean)
                part.copy_(normalized)

    def add_kernel(self, gram, weight):
        for i, left in enumerate(self.blocks):
            row = i * self.block_size
            for j in range(i + 1):
                right = self.blocks[j]
                col = j * self.block_size
                dot = (left @ right.T).float()
                dot.clamp_(-1.0, 1.0)
                kernel = dot * (0.65 + dot * (0.28 + 0.07 * dot))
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
        if test.shape[0] == 1:
            vector = test[0]
            values = [torch.mv(block, vector) for block in self.blocks]
            dot = torch.cat(values, dim=0).float().unsqueeze(0)
        else:
            dot = torch.cat([test @ block.T for block in self.blocks], dim=1).float()
        dot.clamp_(-1.0, 1.0)
        return dot * (0.65 + dot * (0.28 + 0.07 * dot))


def _ridge_solve(gram, targets, regularization, block_size=4096):
    n = gram.shape[0]
    gram.diagonal().add_(regularization)
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        diagonal = gram[start:stop, start:stop]
        factor, info = torch.linalg.cholesky_ex(diagonal)
        if info.item() != 0:
            diagonal.diagonal().add_(0.15)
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
                a = solved[row - stop:row_stop - stop]
                target = gram[row:row_stop, stop:row_stop]
                target.addmm_(
                    a,
                    solved[:row_stop - stop].T,
                    beta=1.0,
                    alpha=-1.0,
                )
            del panel, solved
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
        offsets = ((0, 0), (-2, -2), (-2, 2), (2, -2), (2, 2))
        for dy, dx in offsets:
            y = _reflect(axis + dy, 32)
            x = _reflect(axis + dx, 32)
            grid = y[:, None] * 32 + x[None, :]
            indices.append(grid.reshape(-1))
            indices.append(grid.flip(1).reshape(-1))
            weight = 0.20 if dy == 0 and dx == 0 else 0.075
            weights.extend((weight, weight))
        self.view_indices = torch.stack(indices).reshape(-1).contiguous()
        self.view_weights = torch.tensor(
            weights, device=device, dtype=torch.float32
        ).reshape(1, -1, 1)
        self.view_count = len(weights)

    def _augment(self, x):
        b = x.shape[0]
        return x.reshape(b, 1024, 3).index_select(
            1, self.view_indices
        ).reshape(b * self.view_count, 32, 32, 3)

    def _encode_views(self, pyramid, images):
        batch = images.shape[0]
        views = self._augment(images)
        encoded = pyramid.encode(views)
        return [
            _unit(
                (features.reshape(batch, self.view_count, -1)
                 * self.view_weights).sum(1)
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
            (0.055, 0.130, 0.185, 0.130),
            (0.045, 0.125, 0.185, 0.145),
        )

        sample_size = min(n, 2304 if cuda else 384)
        selection = torch.randperm(
            n, device=self.device, generator=generator
        )[:sample_size]
        sample = x.index_select(0, selection).clone()
        sample[1::2] = sample[1::2].flip(2)

        for mode in range(2):
            pyramid = _FisherPyramid(mode, self.device, generator)
            pyramid.fit(sample)
            self.pyramids.append(pyramid)
            if cuda:
                torch.cuda.empty_cache()

        del sample, selection

        dtype = torch.float16 if cuda else torch.float32
        block_size = 5000 if cuda else 1024
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        for pyramid in self.pyramids:
            banks = [
                _FeatureBank(n, d, self.device, dtype, block_size)
                for d in pyramid.feature_dimensions()
            ]
            self.banks.append(banks)

        batch_size = 12 if cuda else 2
        for pyramid, banks in zip(self.pyramids, self.banks):
            for start in range(0, n, batch_size):
                encoded = self._encode_views(
                    pyramid, x[start:start + batch_size]
                )
                for bank, features in zip(banks, encoded):
                    bank.write(start, features)
                del encoded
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
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.cuda.empty_cache()

        self.alpha = _ridge_solve(gram, targets, 0.075)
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

        results = []
        for i in range(n):
            image = torch.as_tensor(
                np.ascontiguousarray(array[i:i + 1]),
                device=self.device,
                dtype=torch.uint8,
            )
            results.append(self._scores(image).argmax(1).item())
        return self.classes[np.asarray(results, dtype=np.int64)]
