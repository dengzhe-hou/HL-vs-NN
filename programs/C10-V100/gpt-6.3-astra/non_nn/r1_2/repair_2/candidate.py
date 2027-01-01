import math
import time
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-7):
    return x / torch.linalg.vector_norm(x, dim=dim, keepdim=True).clamp_min_(eps)


def _power(x):
    return x.sign() * x.abs().sqrt_()


def _sample_rows(x, count, generator):
    x = x.reshape(-1, x.shape[-1])
    if len(x) <= count:
        return x
    indices = torch.randint(len(x), (count,), generator=generator, device=x.device)
    return x.index_select(0, indices)


def _pca(x, dims, exponent, regularization):
    x = x.reshape(-1, x.shape[-1]).float()
    mean = x.mean(0)
    covariance = x.T @ x
    covariance.div_(len(x))
    covariance.add_(torch.outer(mean, mean), alpha=-1.0)
    covariance = (covariance + covariance.T) * 0.5
    values, vectors = torch.linalg.eigh(covariance)
    dims = min(dims, len(values))
    values = values[-dims:].flip(0).clamp_min_(0)
    vectors = vectors[:, -dims:].flip(1).contiguous()
    floor = values[0].clamp_min(1e-8) * regularization + 1e-9
    if exponent:
        vectors.mul_((values + floor).pow(-exponent).unsqueeze(0))
    return mean, vectors


def _spherical_kmeans(x, count, steps, generator):
    x = _unit(x.float())
    n, d = x.shape
    if n >= count:
        indices = torch.randperm(n, generator=generator, device=x.device)[:count]
    else:
        indices = torch.randint(n, (count,), generator=generator, device=x.device)
    centers = x.index_select(0, indices).clone()
    half = x.device.type == "cuda"
    samples = x.half() if half else x
    for iteration in range(steps):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(count, device=x.device)
        dictionary = centers.half().T if half else centers.T
        for begin in range(0, n, 8192):
            end = min(begin + 8192, n)
            assignment = (samples[begin:end] @ dictionary).argmax(1)
            sums.index_add_(0, assignment, x[begin:end])
            counts.index_add_(0, assignment, torch.ones_like(assignment, dtype=x.dtype))
        replacement = torch.randint(n, (count,), generator=generator, device=x.device)
        centers = torch.where(
            (counts > 0).unsqueeze(1),
            _unit(sums),
            x.index_select(0, replacement),
        )
    return centers.contiguous()


def _spatial_pool(side, grid, sigma, device, global_cell=False):
    points = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    distances = (centers[:, None] - points[None, :]) * grid
    weights = torch.exp(-0.5 * (distances / sigma).square())
    weights.div_(weights.sum(1, keepdim=True))
    pooling = (weights[:, None, :, None] * weights[None, :, None, :]).reshape(
        grid * grid, side * side
    )
    if global_cell:
        pooling = torch.cat(
            (pooling, torch.full((1, side * side), 1.0 / (side * side), device=device)),
            dim=0,
        )
    return pooling.contiguous()


def _block_indices(side, width, padding, device):
    out = side + 2 * padding - width + 1
    base = torch.arange(out, device=device)[:, None] + torch.arange(width, device=device)
    base = base - padding
    if padding:
        base = torch.where(base < 0, -base, base)
        base = torch.where(base >= side, 2 * side - 2 - base, base)
        base = base.clamp(0, side - 1)
    indices = (
        base[:, None, :, None] * side + base[None, :, None, :]
    ).reshape(out * out, width * width)
    return indices.contiguous(), out


class _DiagonalMixture:
    def __init__(self, count, dims, temperature):
        self.count = count
        self.dims = dims
        self.temperature = temperature

    def _parameters(self):
        self.inverse = self.variance.reciprocal()
        self.linear = self.mean * self.inverse
        self.quadratic = -0.5 * self.inverse
        self.bias = (
            self.prior.log()
            - 0.5 * (self.mean.square() * self.inverse + self.variance.log()).sum(1)
        )
        self.coefficients = torch.cat((self.linear, self.quadratic), dim=1).T.contiguous()

    def fit(self, descriptors, generator):
        x = descriptors[:, :self.dims].float().contiguous()
        self.dims = x.shape[1]
        self.offset = x.mean(0)
        self.scale = x.std(0, unbiased=False).clamp_min_(1e-4).reciprocal_()
        x = ((x - self.offset) * self.scale).clamp_(-6, 6)
        n, d = x.shape
        initial = _spherical_kmeans(x, self.count, 9, generator)
        assignment = (x @ initial.T).argmax(1)
        sums = torch.zeros(self.count, d, device=x.device)
        second = torch.zeros_like(sums)
        counts = torch.zeros(self.count, device=x.device)
        sums.index_add_(0, assignment, x)
        second.index_add_(0, assignment, x.square())
        counts.index_add_(0, assignment, torch.ones(n, device=x.device))
        denominator = counts.clamp_min(1).unsqueeze(1)
        self.mean = sums / denominator
        self.variance = (second / denominator - self.mean.square()).clamp_(0.22, 5.0)
        self.prior = (counts + 10.0) / (n + 10.0 * self.count)
        paired = torch.cat((x, x.square()), dim=1)
        for iteration in range(14):
            self._parameters()
            totals = torch.zeros(self.count, 2 * d, device=x.device)
            counts.zero_()
            temperature = 0.65 if iteration < 3 else (0.85 if iteration < 6 else 1.0)
            for begin in range(0, n, 16384):
                batch = paired[begin:begin + 16384]
                likelihood = torch.addmm(self.bias, batch, self.coefficients)
                responsibilities = (likelihood * temperature).softmax(1)
                totals.addmm_(responsibilities.T, batch)
                counts.add_(responsibilities.sum(0))
            denominator = counts.clamp_min(1.0).unsqueeze(1)
            mean = totals[:, :d] / denominator
            variance = totals[:, d:] / denominator - mean.square()
            self.mean = torch.where((counts > 2)[:, None], mean, self.mean)
            self.variance = torch.where(
                (counts > 2)[:, None],
                (0.97 * variance + 0.03).clamp_(0.18, 6.0),
                self.variance,
            )
            self.prior = (counts + 5.0) / (n + 5.0 * self.count)
        self._parameters()
        self.inv_std = self.variance.rsqrt()
        self.mass_scale = self.prior.pow(-0.35)
        self.mass_scale.div_(self.mass_scale.mean())
        return self

    def encode(self, x, pool):
        b, positions, _ = x.shape
        d = self.dims
        k = self.count
        regions = pool.shape[0]
        z = ((x[:, :, :d] - self.offset) * self.scale).clamp_(-6, 6)
        paired = torch.cat((z, z.square()), dim=2)
        logits = torch.addmm(
            self.bias, paired.reshape(-1, 2 * d), self.coefficients
        )
        q = (logits * self.temperature).softmax(1).reshape(b, positions, k)
        weighted = q.transpose(1, 2).unsqueeze(1) * pool[None, :, None, :]
        mass = weighted.sum(-1, keepdim=True)
        weighted = weighted.reshape(b, regions * k, positions)
        if x.is_cuda:
            moments = torch.bmm(weighted.half(), paired.half()).float()
        else:
            moments = torch.bmm(weighted, paired)
        moments = moments.reshape(b, regions, k, 2 * d)
        first = moments[..., :d]
        second = moments[..., d:]
        residual = first - mass * self.mean
        variance = (
            second
            - 2.0 * first * self.mean
            + mass * (self.mean.square() - self.variance)
        )
        first = residual * self.inv_std
        second = variance * self.inverse * 0.65
        fv = torch.cat((first, second), dim=-1)
        fv.mul_(self.mass_scale[None, None, :, None])
        fv = _power(fv).reshape(b, regions, -1)
        fv = _unit(fv)
        fv[:, -1].mul_(1.35)
        return _unit(fv.flatten(1))


class _FisherStage:
    def __init__(self, level, side, input_dim, device):
        self.level = level
        self.side = side
        self.device = device
        self.input_dim = input_dim
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.word_count = (1024, 2048, 2048)[level]
        self.output_dims = (96, 128, 0)[level]
        self.compact_dims = (192, 512, 2048)[level]
        self.likelihood_scale = (7.5, 9.5, 11.0)[level]
        self.hist_grid = (4, 3, 2)[level]
        self.fisher_grid = (3, 3, 2)[level]
        self.fisher_pool = _spatial_pool(
            side, self.fisher_grid, (0.59, 0.65, 0.72)[level], device, True
        )
        self.hist_pool = _spatial_pool(
            side, self.hist_grid, (0.63, 0.65, 0.70)[level], device
        ).to(self.dtype)
        if level < 2:
            self.next_side = max(4, (side + 1) // 2)
            self.local_pool = _spatial_pool(
                side, self.next_side, (0.62, 0.65)[level], device
            ).to(self.dtype)
            self.neighborhood, _ = _block_indices(self.next_side, 3, 1, device)
        self.gmm = _DiagonalMixture(
            (48, 64, 64)[level],
            (48, 64, 64)[level],
            (0.62, 0.60, 0.58)[level],
        )

    def transform(self, x):
        b, p, d = x.shape
        flat = x.reshape(-1, d).float()
        if self.device.type == "cuda" and d >= 256:
            result = ((flat - self.mean).half() @ self.projection_half).float()
        else:
            result = (flat - self.mean) @ self.projection
        return _unit(result).reshape(b, p, -1)

    def words(self, x):
        b, p, d = x.shape
        response = x.reshape(-1, d).to(self.dtype) @ self.dictionary
        response = response.float()
        response.sub_(response.amax(1, keepdim=True))
        response.mul_(self.likelihood_scale).exp_()
        response = _unit(response)
        return response.reshape(b, p, self.word_count).to(self.dtype)

    def histograms(self, words):
        pooled = torch.matmul(self.hist_pool, words).float()
        pooled.clamp_min_(0).sqrt_()
        return _unit(pooled)

    def local_histograms(self, words):
        local = torch.matmul(self.local_pool, words).float()
        local.clamp_min_(0).sqrt_()
        return _unit(local)

    def next_descriptors(self, words):
        hist = self.local_histograms(words)
        b, p, k = hist.shape
        centered = hist.reshape(-1, k) - self.local_mean
        projected = (centered.to(self.dtype) @ self.local_projection).float()
        projected = projected.reshape(b, p, self.output_dims)
        neighborhoods = projected.index_select(1, self.neighborhood.flatten())
        neighborhoods = neighborhoods.reshape(b, p, 9 * self.output_dims)
        return _unit(neighborhoods)

    def fit_projection(self, raw, generator):
        raw = _sample_rows(raw, 155000, generator).float()
        if self.level == 0:
            dims = min(raw.shape[1], 128)
            exponent = 0.42
            regularization = 0.015
        else:
            dims = (0, 192, 256)[self.level]
            exponent = 0.32
            regularization = 0.012
        self.mean, self.projection = _pca(raw, dims, exponent, regularization)
        self.projection_half = self.projection.to(self.dtype)
        projected = self.transform(raw.unsqueeze(0)).squeeze(0)
        dictionary_samples = _sample_rows(projected, 115000, generator)
        dictionary = _spherical_kmeans(
            dictionary_samples, self.word_count, 13, generator
        )
        self.dictionary = dictionary.T.contiguous().to(self.dtype)
        self.gmm.fit(_sample_rows(projected, 140000, generator), generator)

    def fit_histograms(self, histogram_samples, local_samples):
        self.hist_mean = histogram_samples.mean(0, keepdim=True)
        if self.level < 2:
            local_samples = local_samples.float()
            self.local_mean, basis = _pca(
                local_samples, self.compact_dims, 0.0, 0.0
            )
            self.local_projection = basis[:, :self.output_dims].contiguous().to(self.dtype)
            self.compact_projection = basis.to(self.dtype)
        else:
            self.compact_projection = None

    def encode(self, raw):
        descriptors = self.transform(raw)
        words = self.words(descriptors)
        fisher = self.gmm.encode(descriptors, self.fisher_pool)
        hist = self.histograms(words)
        centered = hist - self.hist_mean
        histogram = _unit(_unit(centered).flatten(1))
        if self.compact_projection is not None:
            compact = (centered.to(self.dtype) @ self.compact_projection).float()
            compact = _unit(_unit(compact).flatten(1))
        else:
            compact = histogram
        if self.level < 2:
            next_raw = self.next_descriptors(words)
        else:
            next_raw = None
        return fisher, histogram, compact, next_raw


class _FisherBranch:
    def __init__(self, kind, device):
        self.kind = kind
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.stages = []
        self.color_matrix = torch.tensor(
            [
                [0.57735027, 0.70710678, 0.40824829],
                [0.57735027, -0.70710678, 0.40824829],
                [0.57735027, 0.0, -0.81649658],
            ],
            device=device,
            dtype=torch.float32,
        )
        if kind == 0:
            self.width = 6
            self.patch_index, self.side = _block_indices(32, 6, 0, device)
        elif kind == 1:
            self.width = 4
            self.patch_index, self.side = _block_indices(32, 4, 0, device)
        else:
            self.width = 4
            self.patch_index, self.side = _block_indices(16, 4, 0, device)
            self.cell_pool = _spatial_pool(32, 16, 0.62, device)
            angles = torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 8)
            self.cosines = angles.cos()
            self.sines = angles.sin()
        self.fisher_weights = (0.145, 0.205, 0.160)
        self.histogram_weights = (0.055, 0.085, 0.080)
        self.compact_weights = (0.25, 0.38, 0.37)

    def _color_patches(self, images):
        b = len(images)
        rgb = images.float().mul_(1.0 / 255.0).sub_(0.5)
        opponent = rgb.reshape(b, 1024, 3) @ self.color_matrix
        patch = opponent.index_select(1, self.patch_index.flatten())
        patch = patch.reshape(b, self.side * self.side, self.width * self.width, 3)
        mean = patch.mean(2, keepdim=True)
        centered = patch - mean
        variance = centered.square().mean((2, 3), keepdim=True)
        if self.kind == 0:
            centered = centered / (variance + 0.0012).sqrt()
            centered = centered + mean * 0.75
        else:
            centered = centered / (variance + 0.00055).sqrt()
            centered = centered + mean * 0.36
        return centered.flatten(2)

    def _gradient_patches(self, images):
        b = len(images)
        rgb = images.float().mul_(1.0 / 255.0)
        x = torch.cat((rgb[:, :, 1:], rgb[:, :, -1:]), 2)
        x.sub_(torch.cat((rgb[:, :, :1], rgb[:, :, :-1]), 2))
        y = torch.cat((rgb[:, 1:], rgb[:, -1:]), 1)
        y.sub_(torch.cat((rgb[:, :1], rgb[:, :-1]), 1))
        strength = x.square() + y.square()
        channel = strength.argmax(-1, keepdim=True)
        dx = x.gather(-1, channel)
        dy = y.gather(-1, channel)
        magnitude = (dx.square() + dy.square() + 1e-8).sqrt()
        orientation = (dx * self.cosines + dy * self.sines).abs()
        orientation.div_(magnitude).clamp_(0, 1).pow_(9)
        orientation.div_(orientation.sum(-1, keepdim=True).clamp_min_(1e-6))
        orientation.mul_(magnitude)
        gradient = torch.matmul(self.cell_pool, orientation.reshape(b, 1024, 8))
        color = torch.matmul(
            self.cell_pool, (rgb.reshape(b, 1024, 3) - 0.5) @ self.color_matrix
        )
        indices = self.patch_index.flatten()
        gradient = gradient.index_select(1, indices).reshape(b, self.side ** 2, 128)
        gradient = gradient / (gradient.square().sum(-1, keepdim=True) + 0.002).sqrt()
        gradient.clamp_max_(0.25)
        gradient = _unit(gradient)
        color = color.index_select(1, indices).reshape(b, self.side ** 2, 16, 3)
        mean = color.mean(2, keepdim=True)
        color = color - mean
        color = color / (color.square().mean((2, 3), keepdim=True) + 0.0025).sqrt()
        color = (color + 0.65 * mean).flatten(2) * 0.065
        return torch.cat((gradient, color), dim=-1)

    def raw(self, images):
        if self.kind == 2:
            return self._gradient_patches(images)
        return self._color_patches(images)

    def _previous(self, images):
        raw = self.raw(images)
        for stage in self.stages:
            descriptors = stage.transform(raw)
            words = stage.words(descriptors)
            raw = stage.next_descriptors(words)
        return raw

    def fit(self, images, generator):
        side = self.side
        batch_size = 24 if self.device.type == "cuda" else 8
        for level in range(3):
            samples = []
            target = (150000, 125000, 95000)[level]
            per_image = max(1, math.ceil(target / len(images)))
            for begin in range(0, len(images), batch_size):
                batch = images[begin:begin + batch_size]
                raw = self._previous(batch)
                b, p, d = raw.shape
                selected = min(per_image, p)
                if selected < p:
                    idx = torch.randint(
                        p, (b, selected), generator=generator, device=self.device
                    )
                    raw = raw.gather(1, idx[..., None].expand(-1, -1, d))
                samples.append(raw.reshape(-1, d).to(self.dtype))
            samples = torch.cat(samples, 0)
            stage = _FisherStage(level, side, samples.shape[1], self.device)
            stage.fit_projection(samples, generator)
            del samples
            hist_samples = []
            local_samples = []
            fit_count = min(len(images), 1200)
            for begin in range(0, fit_count, batch_size):
                batch = images[begin:min(begin + batch_size, fit_count)]
                raw = self._previous(batch)
                desc = stage.transform(raw)
                words = stage.words(desc)
                hist_samples.append(stage.histograms(words).to(self.dtype))
                if level < 2:
                    local = stage.local_histograms(words)
                    b, p, d = local.shape
                    selected = min(p, 64)
                    if selected < p:
                        idx = torch.randint(
                            p, (b, selected), generator=generator, device=self.device
                        )
                        local = local.gather(1, idx[..., None].expand(-1, -1, d))
                    local_samples.append(local.reshape(-1, d).to(self.dtype))
            hist_samples = torch.cat(hist_samples, 0).float()
            local_samples = torch.cat(local_samples, 0) if level < 2 else None
            stage.fit_histograms(hist_samples, local_samples)
            del hist_samples, local_samples, words, raw, desc
            self.stages.append(stage)
            if level < 2:
                side = stage.next_side
        return self

    def encode(self, images):
        n = len(images)
        views = torch.cat((images, images.flip(2)), dim=0)
        raw = self.raw(views)
        linear = []
        compact = []
        for i, stage in enumerate(self.stages):
            fv, hist, small, raw = stage.encode(raw)
            fv = _unit(fv[:n] + fv[n:]) * math.sqrt(self.fisher_weights[i])
            hist = _unit(hist[:n] + hist[n:]) * math.sqrt(self.histogram_weights[i])
            linear.append(fv.to(self.dtype))
            linear.append(hist.to(self.dtype))
            compact.append(small * math.sqrt(self.compact_weights[i]))
        compact = torch.cat(compact, dim=1)
        return linear, compact.to(self.dtype)


def _kernel_polynomial(x):
    return x * (0.21 + x * (0.52 + 0.27 * x))


def _blocked_cholesky_solve(matrix, rhs):
    n = len(matrix)
    width = 2048 if matrix.is_cuda else 512
    for start in range(0, n, width):
        end = min(start + width, n)
        diagonal = matrix[start:end, start:end].contiguous()
        diagonal = (diagonal + diagonal.T) * 0.5
        factor = torch.linalg.cholesky(diagonal)
        matrix[start:end, start:end].copy_(factor)
        if end < n:
            block = matrix[end:, start:end]
            solution = torch.linalg.solve_triangular(
                factor, block.T, upper=False
            ).T.contiguous()
            block.copy_(solution)
            for row in range(end, n, 4096):
                stop = min(row + 4096, n)
                matrix[row:stop, end:].addmm_(
                    solution[row - end:stop - end], solution.T, alpha=-1.0
                )
            del solution
    result = rhs.clone()
    for start in range(0, n, width):
        end = min(start + width, n)
        block = result[start:end]
        if start:
            block.addmm_(matrix[start:end, :start], result[:start], alpha=-1.0)
        block.copy_(
            torch.linalg.solve_triangular(
                matrix[start:end, start:end], block, upper=False
            )
        )
    for start in reversed(range(0, n, width)):
        end = min(start + width, n)
        block = result[start:end]
        if end < n:
            block.addmm_(matrix[end:, start:end].T, result[end:], alpha=-1.0)
        block.copy_(
            torch.linalg.solve_triangular(
                matrix[start:end, start:end].T, block, upper=True
            )
        )
    return result


class Classifier:
    def __init__(self, components=64, dims=64, ridge=0.045):
        self.components = components
        self.dims = dims
        self.ridge = ridge

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _extract_bank(self, branch, images):
        n = len(images)
        banks = None
        compact = None
        batch_size = self.batch_size
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            linear, small = branch.encode(images[start:end])
            if banks is None:
                banks = [
                    torch.empty((n, features.shape[1]), dtype=self.dtype, device="cpu")
                    for features in linear
                ]
                compact = torch.empty(
                    (2 * n, small.shape[1]), dtype=self.dtype, device="cpu"
                )
            count = end - start
            for destination, features in zip(banks, linear):
                destination[start:end].copy_(features)
            compact[start:end].copy_(small[:count])
            compact[n + start:n + end].copy_(small[count:])
        return banks, compact

    def _add_linear_gram(self, gram, banks):
        n = len(gram)
        row_step = 3072 if self.device.type == "cuda" else 512
        column_step = 8192
        for bank in banks:
            for column in range(0, bank.shape[1], column_step):
                end = min(column + column_step, bank.shape[1])
                features = bank[:, column:end].contiguous().to(self.device)
                for row in range(0, n, row_step):
                    stop = min(row + row_step, n)
                    product = features[row:stop] @ features.T
                    gram[row:stop].add_(product)
                    del product
                del features

    def _add_compact_gram(self, gram, compact):
        n = len(gram)
        row_step = 1536 if self.device.type == "cuda" else 256
        for orientation in range(2):
            reference = compact[orientation * n:(orientation + 1) * n].to(self.device)
            for query_orientation in range(2):
                offset = query_orientation * n
                for start in range(0, n, row_step):
                    end = min(start + row_step, n)
                    if query_orientation == orientation:
                        query = reference[start:end]
                    else:
                        query = compact[offset + start:offset + end].to(self.device)
                    similarity = (query @ reference.T).float()
                    similarity.clamp_(-1.0, 1.0)
                    kernel = _kernel_polynomial(similarity)
                    gram[start:end].add_(kernel, alpha=0.27 / 4.0)
                    del similarity, kernel, query
            del reference

    def _project_bank(self, banks, alpha):
        weights = []
        for bank in banks:
            weight = torch.empty(
                (bank.shape[1], alpha.shape[1]), device=self.device
            )
            for column in range(0, bank.shape[1], 4096):
                end = min(column + 4096, bank.shape[1])
                block = bank[:, column:end].contiguous().to(self.device).float()
                weight[column:end].copy_(block.T @ alpha)
                del block
            weights.append(weight)
        return weights

    def _project_again(self, branch, images, alpha):
        weights = None
        for start in range(0, len(images), self.batch_size):
            end = min(start + self.batch_size, len(images))
            features, _ = branch.encode(images[start:end])
            if weights is None:
                weights = [
                    torch.zeros((x.shape[1], alpha.shape[1]), device=self.device)
                    for x in features
                ]
            for weight, x in zip(weights, features):
                weight.addmm_(x.float().T, alpha[start:end])
        return weights

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.perf_counter()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.batch_size = 32 if self.device.type == "cuda" else 4
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.cuda.empty_cache()
        y_train = np.asarray(y_train, dtype=np.int64).reshape(-1)
        self.classes, labels = np.unique(y_train, return_inverse=True)
        self.classes = self.classes.reshape(-1)
        labels = np.array(labels, dtype=np.int64, order="C", copy=True).reshape(-1)
        n = len(labels)
        self.n_train = n
        self.n_classes = len(self.classes)
        self.branches = []
        self.weights = []
        self.references = []
        if self.n_classes == 1:
            return self
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        images = torch.from_numpy(
            np.array(X_train, dtype=np.uint8, order="C", copy=True).reshape(
                n, 32, 32, 3
            )
        ).to(self.device)
        labels = torch.from_numpy(labels).to(self.device)
        sample_count = min(n, 1800)
        sample_indices = torch.randperm(n, generator=generator, device=self.device)[:sample_count]
        sample = images.index_select(0, sample_indices)
        flipped = torch.rand(
            sample_count, generator=generator, device=self.device
        ) < 0.5
        sample = torch.where(flipped[:, None, None, None], sample.flip(2), sample)
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        compact_banks = []
        extraction_times = []
        branch_times = []
        last_bank = None
        for kind in (0, 1, 2):
            self._synchronize()
            elapsed = time.perf_counter() - started
            if branch_times:
                estimated_branch = max(branch_times) * (1.13 if kind == 1 else 1.02)
                estimated_replay = sum(extraction_times) * 1.18
                if elapsed + estimated_branch + estimated_replay + 170.0 > 4030.0:
                    break
                del last_bank
                last_bank = None
            branch_started = time.perf_counter()
            branch = _FisherBranch(kind, self.device)
            branch.fit(sample, generator)
            self._synchronize()
            extraction_started = time.perf_counter()
            last_bank, compact = self._extract_bank(branch, images)
            self._synchronize()
            extraction_times.append(time.perf_counter() - extraction_started)
            self._add_linear_gram(gram, last_bank)
            self._add_compact_gram(gram, compact)
            self.branches.append(branch)
            compact_banks.append(compact)
            self._synchronize()
            branch_times.append(time.perf_counter() - branch_started)
            if self.device.type == "cpu":
                break
        del sample
        branch_count = len(self.branches)
        gram.diagonal().add_(self.ridge * branch_count)
        rhs = torch.zeros((n, self.n_classes + 1), device=self.device)
        rhs.scatter_(1, labels[:, None], 1.0)
        rhs[:, -1] = 1.0
        solution = _blocked_cholesky_solve(gram, rhs)
        del gram, rhs
        denominator = solution[:, -1].sum()
        self.intercept = solution[:, :-1].sum(0) / denominator
        self.alpha = (
            solution[:, :-1] - solution[:, -1:] * self.intercept[None, :]
        ).contiguous()
        del solution
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.weights = [None] * branch_count
        self.weights[-1] = self._project_bank(last_bank, self.alpha)
        del last_bank
        for index in range(branch_count - 1):
            self.weights[index] = self._project_again(
                self.branches[index], images, self.alpha
            )
        del images
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.references = [
            bank.to(self.device).contiguous() for bank in compact_banks
        ]
        del compact_banks
        self.kernel_alpha = torch.cat((self.alpha, self.alpha), 0).contiguous()
        self._synchronize()
        return self

    def _scores(self, images):
        count = len(images)
        scores = self.intercept.unsqueeze(0).expand(count, -1).clone()
        for branch, weights, reference in zip(
            self.branches, self.weights, self.references
        ):
            features, compact = branch.encode(images)
            for x, weight in zip(features, weights):
                scores.addmm_(x.float(), weight)
            similarity = (compact @ reference.T).float()
            similarity.clamp_(-1.0, 1.0)
            kernel = _kernel_polynomial(similarity)
            scores.addmm_(
                kernel[:count] + kernel[count:],
                self.kernel_alpha,
                alpha=0.27 / 4.0,
            )
        return scores

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        if self.n_classes == 1:
            return np.full(n, self.classes[0], dtype=np.int64)
        images = torch.from_numpy(
            np.array(X, dtype=np.uint8, order="C", copy=True)
        ).to(self.device)
        predictions = torch.empty(n, dtype=torch.int64, device=self.device)
        for i in range(n):
            predictions[i:i + 1].copy_(self._scores(images[i:i + 1]).argmax(1))
        indices = predictions.cpu().numpy()
        return np.asarray(self.classes[indices], dtype=np.int64).reshape(-1)
