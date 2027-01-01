import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min_(1e-12))


def _power(x, exponent=0.5):
    if exponent == 0.5:
        return x * torch.rsqrt(x.abs().add_(1e-8))
    return x * x.abs().add_(1e-8).pow_(exponent - 1.0)


def _pca(x, dimensions, whitening):
    n, d = x.shape
    mean = x.sum(0, dtype=torch.float32) / n
    covariance = torch.zeros((d, d), device=x.device, dtype=torch.float32)
    for i in range(0, n, 8192):
        a = x[i:i + 8192].float() - mean
        covariance.addmm_(a.T, a)
    covariance.div_(n)
    values, vectors = torch.linalg.eigh(covariance.double())
    values = values[-dimensions:].flip(0).float()
    vectors = vectors[:, -dimensions:].flip(1).float()
    floor = values[0].clamp_min(1e-8) * 0.002
    scale = (values.clamp_min(0) + floor).pow(-0.5 * whitening)
    transform = (vectors * scale).contiguous()
    return mean, transform


def _project(x, pca):
    mean, transform = pca
    a = (x - mean) @ transform
    energy = a.square().mean(-1, keepdim=True)
    return a * torch.rsqrt(energy + 0.035)


class _Mixture:
    def __init__(self, components, temperature):
        self.k = components
        self.temperature = temperature

    def fit(self, x, generator):
        device = x.device
        n, d = x.shape
        k = self.k
        self.d = d
        indices = torch.randint(n, (k,), generator=generator, device=device)
        means = x[indices].clone()

        for iteration in range(18):
            if n > 65536:
                indices = torch.randint(
                    n, (65536,), generator=generator, device=device
                )
                a = x[indices]
            else:
                a = x
            distances = a @ means.T
            distances.mul_(2).sub_(means.square().sum(1))
            assignment = distances.argmax(1)
            count = torch.bincount(assignment, minlength=k).float()
            total = torch.zeros_like(means)
            total.index_add_(0, assignment, a)
            replacement = a[
                torch.randint(len(a), (k,), generator=generator, device=device)
            ]
            means = torch.where(
                (count > 2)[:, None],
                total / count.clamp_min(1)[:, None],
                replacement,
            )

        global_variance = x.var(0, unbiased=False).clamp_min_(0.01)
        variance = global_variance[None].expand(k, -1).clone() * 0.75
        weights = torch.full((k,), 1.0 / k, device=device)
        x2 = x.square()

        for iteration in range(16):
            precision = variance.reciprocal()
            linear = (means * precision).T.contiguous()
            quadratic = (-0.5 * precision).T.contiguous()
            bias = weights.log() - 0.5 * (
                means.square() * precision + variance.log()
            ).sum(1)
            count = torch.zeros(k, device=device)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            temperature = 1.18 if iteration < 6 else 1.0
            for start in range(0, n, 32768):
                a = x[start:start + 32768]
                b = x2[start:start + 32768]
                logits = a @ linear
                logits.addmm_(b, quadratic)
                logits.add_(bias).div_(temperature)
                q = torch.softmax(logits, dim=1)
                count.add_(q.sum(0))
                first.addmm_(q.T, a)
                second.addmm_(q.T, b)
            denom = count.clamp_min(1e-6)[:, None]
            means = first / denom
            variance = (second / denom - means.square()).clamp_min_(0)
            variance.mul_(0.92).add_(global_variance, alpha=0.08)
            variance = torch.maximum(variance, global_variance * 0.065)
            weights = (count + 2.0) / (n + 2.0 * k)

        precision = variance.reciprocal()
        self.means = means
        self.inverse_std = torch.rsqrt(variance)
        self.precision = precision
        self.linear = (means * precision).T.contiguous()
        self.quadratic = (-0.5 * precision).T.contiguous()
        self.bias = weights.log() - 0.5 * (
            means.square() * precision + variance.log()
        ).sum(1)
        self.weight_scale = torch.rsqrt(weights + 0.15 / k)
        return self

    def posterior(self, x):
        d = x.shape[-1]
        a = x.reshape(-1, d)
        scores = a @ self.linear
        scores.addmm_(a.square(), self.quadratic)
        scores.add_(self.bias).div_(self.temperature)
        return torch.softmax(scores, dim=-1).reshape(*x.shape[:-1], self.k)

    def pool(self, x, windows):
        batch, points, d = x.shape
        regions = windows.shape[0]
        q = self.posterior(x)
        moments = torch.cat(
            (torch.ones_like(x[:, :, :1]), x, x.square()), dim=2
        )
        weights = (
            q.transpose(1, 2)[:, None, :, :] * windows[None, :, None, :]
        ).reshape(batch, regions * self.k, points)
        stats = torch.bmm(weights, moments).reshape(
            batch, regions, self.k, 2 * d + 1
        )
        mass = stats[..., :1]
        first = stats[..., 1:d + 1]
        second = stats[..., d + 1:]
        centered = first - mass * self.means
        residual = centered * self.inverse_std
        variance = (
            second - 2.0 * first * self.means + mass * self.means.square()
        ) * self.precision - mass
        fv = torch.cat((mass * 2.0, residual, variance * 0.7071067811865476), -1)
        fv.mul_(self.weight_scale[None, None, :, None])
        return _unit(_power(fv.flatten(2)))


class _Descriptor:
    def __init__(self, kind, size, device):
        self.kind = kind
        self.size = size
        self.device = device

        if kind == "raw":
            side = 33 - size
            starts = torch.arange(side, device=device)
            row, col = torch.meshgrid(starts, starts, indexing="ij")
            offsets = torch.arange(size, device=device)
            oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
            self.indices = (
                (row.flatten()[:, None] + oy.flatten()[None, :]) * 32
                + col.flatten()[:, None]
                + ox.flatten()[None, :]
            )
            coordinates = starts.float() + (size - 1) * 0.5
        else:
            step = size // 4
            margin = size // 2
            centers = torch.arange(margin, 33 - margin, device=device)
            coordinates = centers.float() - 0.5
            grid = torch.arange(33, device=device).float() - 0.5
            pixels = torch.arange(32, device=device).float()
            smoothing = (1.0 - (grid[:, None] - pixels[None, :]).abs() / step)
            smoothing = smoothing.clamp_min_(0)
            self.smoothing = smoothing / smoothing.sum(1, keepdim=True)
            offsets = (torch.arange(4, device=device).float() - 1.5) * step
            cell_centers = centers[:, None].float() + offsets[None, :]
            lower = cell_centers.floor().long().clamp(0, 32)
            upper = (lower + 1).clamp(0, 32)
            fraction = cell_centers - lower.float()
            rows = (
                self.smoothing[lower] * (1.0 - fraction[..., None])
                + self.smoothing[upper] * fraction[..., None]
            )
            self.cell_filter = rows.reshape(-1, 32).contiguous()
            angles = torch.arange(8, device=device) * (math.pi / 4.0)
            self.orientations = torch.stack((angles.cos(), angles.sin()), dim=0)
            self.side = len(centers)

        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        self.positions = torch.stack((yy.flatten(), xx.flatten()), dim=1)

        centers = torch.linspace(3.5, 27.5, 7, device=device)
        gy, gx = torch.meshgrid(centers, centers, indexing="ij")
        self.region_positions = torch.stack((gy.flatten(), gx.flatten()), 1)
        distance = (
            self.region_positions[:, None, :] - self.positions[None, :, :]
        ).square().sum(2)
        sigma = 2.25 if size <= 6 else 2.6
        local_windows = torch.exp(-distance / (2.0 * sigma * sigma))
        local_windows.div_(local_windows.sum(1, keepdim=True))
        self.windows = torch.cat(
            (self._spatial_windows(self.positions), local_windows), dim=0
        ).contiguous()
        self.upper_windows = self._spatial_windows(self.region_positions)
        self.spatial_scale = torch.tensor(
            [math.sqrt(0.36)] + [math.sqrt(0.16)] * 4,
            device=device,
        )[None, :, None]

    def _spatial_windows(self, positions):
        centers = torch.tensor(
            [[7.5, 7.5], [7.5, 23.5], [23.5, 7.5], [23.5, 23.5]],
            device=self.device,
        )
        distance = (positions[None] - centers[:, None]).square().sum(2)
        windows = torch.exp(-distance / (2.0 * 7.3 ** 2))
        windows = torch.cat((torch.ones_like(windows[:1]), windows), 0)
        return (windows / windows.sum(1, keepdim=True)).contiguous()

    def _raw(self, rgb):
        b = rgb.shape[0]
        patches = rgb.reshape(b, 1024, 3)[:, self.indices]
        mean = patches.mean(2, keepdim=True)
        centered = patches - mean
        energy = centered.square().mean((2, 3), keepdim=True)
        normalized = centered * torch.rsqrt(energy + 0.0016)
        color = (mean.squeeze(2) - 0.48) * (self.size * 1.25)
        contrast = (energy.squeeze(2) + 0.0016).log() * 0.65
        return torch.cat((normalized.flatten(2), color, contrast), dim=-1)

    def _sift(self, rgb):
        b = rgb.shape[0]
        gx = torch.empty_like(rgb)
        gy = torch.empty_like(rgb)
        gx[:, :, 1:-1] = rgb[:, :, 2:] - rgb[:, :, :-2]
        gx[:, :, 0] = rgb[:, :, 1] - rgb[:, :, 0]
        gx[:, :, -1] = rgb[:, :, -1] - rgb[:, :, -2]
        gy[:, 1:-1] = rgb[:, 2:] - rgb[:, :-2]
        gy[:, 0] = rgb[:, 1] - rgb[:, 0]
        gy[:, -1] = rgb[:, -1] - rgb[:, -2]
        magnitude2 = gx.square() + gy.square()
        channel = magnitude2.argmax(-1, keepdim=True)
        dx = gx.gather(-1, channel)
        dy = gy.gather(-1, channel)
        magnitude = torch.sqrt(dx.square() + dy.square() + 1e-9)
        orientation = torch.cat((dx, dy), dim=-1) @ self.orientations
        orientation.div_(magnitude).clamp_min_(0)
        orientation = orientation.square().square().square()
        orientation.mul_(magnitude / orientation.sum(-1, keepdim=True).clamp_min_(1e-7))
        maps = torch.cat((orientation, rgb), dim=-1).permute(0, 3, 1, 2)
        f = self.cell_filter
        pooled = (f @ maps) @ f.T
        s = self.side
        pooled = pooled.reshape(b, 11, s, 4, s, 4).permute(0, 2, 4, 3, 5, 1)
        pooled = pooled.reshape(b, s * s, 16, 11)
        hist = pooled[..., :8].clamp_min(0)
        strength = hist.sum((2, 3), keepdim=True)
        hist = torch.sqrt(hist / (strength + 0.12) + 1e-8)
        color = pooled[..., 8:]
        mean = color.mean(2, keepdim=True)
        deviation = color - mean
        deviation = deviation * torch.rsqrt(
            deviation.square().mean((2, 3), keepdim=True) + 0.0036
        )
        unsigned = hist[..., :4] + hist[..., 4:]
        return torch.cat(
            (
                hist.flatten(2),
                unsigned.flatten(2) * 0.55,
                deviation.flatten(2) * 0.07,
                (mean.squeeze(2) - 0.48) * 0.65,
                (strength.squeeze(2) + 0.12).log() * 0.075,
            ),
            dim=-1,
        )

    def __call__(self, rgb):
        if self.kind == "raw":
            return self._raw(rgb)
        return self._sift(rgb)


class _FisherPyramid:
    def __init__(self, kind, size, device):
        self.descriptor = _Descriptor(kind, size, device)
        self.kind = kind
        self.size = size
        self.device = device
        self.local_dim = 32
        self.region_dim = 64
        self.cov_dim = 128
        self.local_mix = _Mixture(48, 1.65 if kind == "raw" else 1.85)
        self.region_mix = _Mixture(48, 2.15)
        self.triangle = torch.triu_indices(128, 128, device=device)
        self.small_triangle = torch.triu_indices(64, 64, device=device)
        self.dimensions = (15600, 30960, 16576)
        self.means = []

    def _sample_local(self, images, generator):
        n = min(len(images), 4096)
        ids = torch.randperm(
            len(images), device=self.device, generator=generator
        )[:n]
        samples = []
        for start in range(0, n, 64):
            rgb = images[ids[start:start + 64]].float().mul_(1.0 / 255.0)
            a = self.descriptor(rgb)
            count = min(64, a.shape[1])
            indices = torch.randint(
                a.shape[1], (len(a), count), device=self.device,
                generator=generator
            )
            row = torch.arange(len(a), device=self.device)[:, None]
            samples.append(a[row, indices].reshape(-1, a.shape[-1]))
        return torch.cat(samples, dim=0)

    def _base(self, rgb):
        x = self.descriptor(rgb)
        local = _project(x, self.local_pca)
        return self.local_mix.pool(local, self.descriptor.windows)

    def fit(self, images, generator):
        samples = self._sample_local(images, generator)
        self.local_pca = _pca(
            samples, self.local_dim, 0.85 if self.kind == "raw" else 0.73
        )
        projected = _project(samples, self.local_pca)
        self.local_mix.fit(projected, generator)
        del projected, samples

        n = min(len(images), 4096)
        ids = torch.randperm(
            len(images), device=self.device, generator=generator
        )[:n]
        sample_count = 32
        regional = torch.empty(
            (n * sample_count, 48 * 65),
            device=self.device,
            dtype=torch.float16,
        )
        for start in range(0, n, 48):
            rgb = images[ids[start:start + 48]].float().mul_(1.0 / 255.0)
            a = self._base(rgb)[:, 5:]
            indices = torch.randint(
                49, (len(a), sample_count), device=self.device,
                generator=generator
            )
            rows = torch.arange(len(a), device=self.device)[:, None]
            regional[start * sample_count:(start + len(a)) * sample_count] = (
                a[rows, indices].reshape(-1, a.shape[-1])
            )

        self.region_pca = _pca(regional, self.cov_dim, 0.62)
        projected = []
        for start in range(0, len(regional), 8192):
            a = regional[start:start + 8192].float()
            p = (a - self.region_pca[0]) @ self.region_pca[1][:, :64]
            projected.append(_unit(p) * 8.0)
        projected = torch.cat(projected)
        del regional
        self.region_mix.fit(projected, generator)
        return self

    def _covariance(self, region):
        b = len(region)
        region = _unit(region)
        matrix = torch.bmm(region.transpose(1, 2), region) / 49.0
        full = matrix[:, self.triangle[0], self.triangle[1]]
        full = _unit(_power(full, 0.65))

        a = _unit(region[..., :64])
        windows = self.descriptor.upper_windows[1:]
        weighted = a[:, None] * windows[None, :, :, None]
        spatial = torch.matmul(weighted.transpose(-1, -2), a[:, None])
        spatial = spatial[:, :, self.small_triangle[0], self.small_triangle[1]]
        spatial = _unit(_power(spatial, 0.65))
        return torch.cat(
            (full * math.sqrt(0.52), spatial.reshape(b, -1) * math.sqrt(0.12)),
            dim=1,
        )

    def encode(self, rgb):
        b = len(rgb)
        rgb = torch.cat((rgb, rgb.flip(2)), dim=0)
        base = self._base(rgb)
        spatial = self.descriptor.spatial_scale
        first = (base[:, :5] * spatial).flatten(1)
        regional = (base[:, 5:] - self.region_pca[0]) @ self.region_pca[1]
        local = _unit(regional[..., :64]) * 8.0
        upper = self.region_mix.pool(local, self.descriptor.upper_windows)
        second = (upper * spatial).flatten(1)
        covariance = self._covariance(regional)
        return tuple(
            _unit(a[:b] + a[b:]) for a in (first, second, covariance)
        )

    def normalize_training(self, banks):
        self.means = []
        for bank in banks:
            mean = bank.sum(0, dtype=torch.float32) / len(bank)
            self.means.append(mean)
            for start in range(0, len(bank), 1024):
                a = bank[start:start + 1024]
                a.copy_(_unit(a.float() - mean))

    def features(self, rgb):
        return tuple(
            _unit(a - mean).half()
            for a, mean in zip(self.encode(rgb), self.means)
        )


def _kernel_transform(similarity, quadratic, cubic):
    similarity = similarity.float()
    return similarity * (1.0 + similarity * (quadratic + cubic * similarity))


def _solve_kernel(matrix, targets, block=4096):
    n = len(matrix)
    rhs = targets.clone()
    for start in range(0, n, block):
        stop = min(start + block, n)
        diagonal = matrix[start:stop, start:stop]
        factor = torch.linalg.cholesky(diagonal.contiguous())
        diagonal.copy_(factor)
        z = torch.linalg.solve_triangular(
            factor, rhs[start:stop], upper=False
        )
        rhs[start:stop].copy_(z)
        if stop < n:
            panel = matrix[stop:, start:stop]
            solved = torch.linalg.solve_triangular(
                factor, panel.T, upper=False
            ).T.contiguous()
            panel.copy_(solved)
            rhs[stop:].addmm_(solved, z, alpha=-1.0)
            for row in range(stop, n, block):
                end = min(row + block, n)
                matrix[row:end, stop:end].addmm_(
                    solved[row - stop:end - stop],
                    solved[:end - stop].T,
                    alpha=-1.0,
                )
            del solved
    last = ((n - 1) // block) * block
    for start in range(last, -1, -block):
        stop = min(start + block, n)
        if stop < n:
            rhs[start:stop].addmm_(
                matrix[stop:, start:stop].T, rhs[stop:], alpha=-1.0
            )
        result = torch.linalg.solve_triangular(
            matrix[start:stop, start:stop].T.contiguous(),
            rhs[start:stop],
            upper=True,
        )
        rhs[start:stop].copy_(result)
    return rhs


class Classifier:
    def __init__(self):
        self.models = []
        self.banks = []
        self.kernel_parameters = (
            (0.31, 0.50, 0.16),
            (0.44, 0.32, 0.10),
            (0.25, 0.85, 0.30),
        )

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)
        n = len(encoded)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        targets = torch.zeros(
            (n, len(self.classes)), dtype=torch.float32, device=self.device
        )
        targets.scatter_(1, labels[:, None], 1.0)
        self.prior = targets.mean(0, keepdim=True)
        targets.sub_(self.prior)

        self.models = []
        self.banks = []
        specifications = (
            ("raw", 6, 0.27),
            ("sift", 8, 0.28),
            ("raw", 4, 0.20),
            ("sift", 12, 0.25),
        )
        self.model_weights = tuple(a[2] for a in specifications)
        for kind, size, weight in specifications:
            model = _FisherPyramid(kind, size, self.device)
            model.fit(images, generator)
            banks = tuple(
                torch.empty((n, d), dtype=torch.float16, device=self.device)
                for d in model.dimensions
            )
            batch = 32 if kind == "raw" else 40
            for start in range(0, n, batch):
                rgb = images[start:start + batch].float().mul_(1.0 / 255.0)
                features = model.encode(rgb)
                for bank, feature in zip(banks, features):
                    bank[start:start + len(rgb)].copy_(feature)
            del features, rgb
            model.normalize_training(banks)
            self.models.append(model)
            self.banks.append(banks)

        del images
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        block = 2048
        for model_weight, banks in zip(self.model_weights, self.banks):
            for bank, parameters in zip(banks, self.kernel_parameters):
                weight, quadratic, cubic = parameters
                coefficient = model_weight * weight
                for start in range(0, n, block):
                    stop = min(start + block, n)
                    similarity = bank[start:stop] @ bank.T
                    transformed = _kernel_transform(similarity, quadratic, cubic)
                    gram[start:stop].add_(transformed, alpha=coefficient)
                    del similarity, transformed

        gram.diagonal().add_(0.12)
        self.alpha = _solve_kernel(gram, targets)
        del gram, targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        self._input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self._similarity = torch.empty(
            (n, 1), dtype=torch.float16, device=self.device
        )
        self._kernel = torch.empty(
            (1, n), dtype=torch.float32, device=self.device
        )
        self._input.copy_(
            torch.as_tensor(np.ascontiguousarray(X_train[:1]), dtype=torch.uint8)
        )
        self._predict_one()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def _predict_one(self):
        rgb = self._input.float().mul_(1.0 / 255.0)
        kernel = self._kernel
        kernel.zero_()
        for model, banks, model_weight in zip(
            self.models, self.banks, self.model_weights
        ):
            features = model.features(rgb)
            for bank, feature, parameters in zip(
                banks, features, self.kernel_parameters
            ):
                weight, quadratic, cubic = parameters
                torch.mm(bank, feature.T, out=self._similarity)
                transformed = _kernel_transform(
                    self._similarity.T, quadratic, cubic
                )
                kernel.add_(transformed, alpha=model_weight * weight)
        scores = kernel @ self.alpha
        scores.add_(self.prior)
        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        n = len(images)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        indices = torch.empty(n, device=self.device, dtype=torch.long)
        for i in range(n):
            image = torch.from_numpy(np.ascontiguousarray(images[i:i + 1]))
            self._input.copy_(image)
            indices[i:i + 1].copy_(self._predict_one())
        return self.classes[indices.cpu().numpy()]
