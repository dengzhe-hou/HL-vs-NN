import numpy as np
import torch
from collections import OrderedDict


class Classifier:
    def __init__(self, components=64, dims=40, ridge=2.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _images(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).to(torch.float32).mul_(1.0 / 255.0)

    def _normalize(self, x, dim=-1):
        return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-8)

    def _local(self, rgb):
        b = rgb.shape[0]
        dx = torch.empty_like(rgb)
        dy = torch.empty_like(rgb)
        dx[:, :, 1:-1] = 0.5 * (rgb[:, :, 2:] - rgb[:, :, :-2])
        dx[:, :, 0] = rgb[:, :, 1] - rgb[:, :, 0]
        dx[:, :, -1] = rgb[:, :, -1] - rgb[:, :, -2]
        dy[:, 1:-1] = 0.5 * (rgb[:, 2:] - rgb[:, :-2])
        dy[:, 0] = rgb[:, 1] - rgb[:, 0]
        dy[:, -1] = rgb[:, -1] - rgb[:, -2]

        strongest = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, strongest).squeeze(-1)
        gy = dy.gather(-1, strongest).squeeze(-1)
        magnitude = (gx.square() + gy.square()).clamp_min(1e-12).sqrt()
        angle = torch.remainder(torch.atan2(gy, gx), np.pi) * (8.0 / np.pi)
        lower = angle.floor().long()
        fraction = angle - lower

        histogram = rgb.new_zeros((b, 32, 32, 8))
        histogram.scatter_add_(
            -1, (lower % 8)[..., None],
            (magnitude * (1.0 - fraction))[..., None]
        )
        histogram.scatter_add_(
            -1, ((lower + 1) % 8)[..., None],
            (magnitude * fraction)[..., None]
        )
        maps = torch.cat((histogram, rgb), dim=-1)
        integral = rgb.new_zeros((b, 33, 33, 11))
        integral[:, 1:, 1:] = maps.cumsum(1).cumsum(2)
        descriptors = []

        for cell in (2, 4):
            pooled = (
                integral[:, cell:, cell:]
                - integral[:, :-cell, cell:]
                - integral[:, cell:, :-cell]
                + integral[:, :-cell, :-cell]
            )[:, ::2, ::2] / float(cell * cell)

            spacing = cell // 2
            span = 3 * spacing + 1
            blocks = pooled.unfold(1, span, 1).unfold(2, span, 1)
            blocks = blocks[..., ::spacing, ::spacing]
            positions = blocks.shape[1] * blocks.shape[2]

            gradient = blocks[:, :, :, :8].reshape(b, positions, 8, 16)
            gradient = gradient.clamp_min(0) * self.window
            gradient = gradient.flatten(-2)
            gradient = (
                gradient / gradient.sum(-1, keepdim=True).clamp_min(1e-8)
            ).sqrt()
            gradient = self._normalize(gradient.clamp_max(0.28))

            color = blocks[:, :, :, 8:].reshape(b, positions, 3, 16)
            color_mean = color.mean(-1)
            color_detail = (color - color_mean[..., None]).flatten(-2)
            descriptors.append(torch.cat(
                (
                    gradient,
                    color_detail * 0.8,
                    (color_mean - 0.5) * 1.5,
                ),
                dim=-1
            ))
        return torch.cat(descriptors, dim=1)

    def _make_regions(self):
        coordinate = torch.arange(4, device=self.device).float() - 1.5
        yy, xx = torch.meshgrid(coordinate, coordinate, indexing="ij")
        self.window = torch.exp(-(xx.square() + yy.square()) / 4.5).reshape(1, 1, 1, 16)

        regions = []
        for cell in (2, 4):
            side = (32 - 4 * cell) // 2 + 1
            centers = (
                torch.arange(side, device=self.device).float() * 2
                + 2 * cell
            )
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            regions.append(torch.stack(
                (
                    torch.ones_like(xx),
                    ((yy < 16) & (xx < 16)).float(),
                    ((yy < 16) & (xx >= 16)).float(),
                    ((yy >= 16) & (xx < 16)).float(),
                    ((yy >= 16) & (xx >= 16)).float(),
                ),
                dim=0
            ))
        self.regions = torch.cat(regions, dim=1)
        self.region_counts = self.regions.sum(-1).clamp_min(1)

    def _project(self, local):
        return ((local - self.pca_mean) @ self.projection).clamp(-8, 8)

    def _fit_dictionary(self, data, generator):
        n, d = data.shape
        k = min(self.components, n)
        centers = data[
            torch.randperm(n, device=self.device, generator=generator)[:k]
        ].clone()
        norm = data.square().sum(1, keepdim=True)

        for iteration in range(28):
            distance = norm + centers.square().sum(1)[None] - 2 * data @ centers.T
            minimum, assignment = distance.min(1)
            counts = torch.bincount(assignment, minlength=k).float()
            sums = data.new_zeros((k, d))
            sums.index_add_(0, assignment, data)
            updated = sums / counts.clamp_min(1)[:, None]
            empty = counts == 0
            empty_count = int(empty.sum().item())
            if empty_count:
                updated[empty] = data[minimum.topk(empty_count).indices]
            centers = updated

        sums2 = data.new_zeros((k, d))
        sums2.index_add_(0, assignment, data.square())
        covariance = (
            sums2 / counts.clamp_min(1)[:, None] - centers.square()
        ).clamp_min(0.08)
        mixing = counts.clamp_min(1) / counts.clamp_min(1).sum()
        squared = data.square()

        for _ in range(24):
            inverse = covariance.reciprocal()
            constant = (
                mixing.log()
                - 0.5 * covariance.log().sum(1)
                - 0.5 * (centers.square() * inverse).sum(1)
            )
            posterior = torch.softmax(
                -0.5 * squared @ inverse.T
                + data @ (centers * inverse).T + constant,
                dim=1
            )
            mass = posterior.sum(0).clamp_min(1e-5)
            centers = posterior.T @ data / mass[:, None]
            second = posterior.T @ squared / mass[:, None]
            covariance = (second - centers.square()).clamp_min(0.05)
            mixing = mass / mass.sum()

        self.means = centers
        self.covariance = covariance
        self.mixing = mixing
        self.inverse = covariance.reciprocal()
        self.scaled_means = centers * self.inverse
        self.posterior_constant = (
            mixing.log()
            - 0.5 * covariance.log().sum(1)
            - 0.5 * (centers.square() * self.inverse).sum(1)
        )
        self.first_scale = covariance.rsqrt() / mixing.sqrt()[:, None]
        self.second_scale = self.inverse / (2 * mixing).sqrt()[:, None]

    def _color(self, rgb):
        b = len(rgb)
        parts = []
        for grid in (2, 4, 8):
            cell = 32 // grid
            tiles = rgb.reshape(b, grid, cell, grid, cell, 3)
            mean = tiles.mean((2, 4))
            std = (
                tiles.square().mean((2, 4)) - mean.square()
            ).clamp_min(0).sqrt()
            part = torch.cat(((mean - 0.5).flatten(1), std.flatten(1)), dim=1)
            parts.append(self._normalize(part))
        return self._normalize(torch.cat(parts, dim=1))

    def _encode_tensor(self, rgb):
        local = self._project(self._local(rgb))
        b, count, d = local.shape
        k = len(self.means)
        squared = local.square()
        posterior = torch.softmax(
            -0.5 * squared @ self.inverse.T
            + local @ self.scaled_means.T
            + self.posterior_constant,
            dim=-1
        )
        weighted = (
            posterior.transpose(1, 2)[:, None]
            * self.regions[None, :, None, :]
        ).reshape(b, 5 * k, count)

        mass = weighted.sum(-1).reshape(b, 5, k, 1)
        first_moment = torch.bmm(weighted, local).reshape(b, 5, k, d)
        second_moment = torch.bmm(weighted, squared).reshape(b, 5, k, d)
        first = (first_moment - mass * self.means) * self.first_scale
        second = (
            second_moment
            - 2 * self.means * first_moment
            + mass * (self.means.square() - self.covariance)
        ) * self.second_scale

        fisher = torch.cat((first, second), dim=-1).flatten(2)
        fisher = fisher / self.region_counts[None, :, None]
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher = self._normalize(fisher)
        fisher[:, 0] *= 1.4
        fisher = self._normalize(fisher.flatten(1))
        return self._normalize(
            torch.cat((fisher, 0.45 * self._color(rgb)), dim=1)
        )

    def _augment(self, rgb, offsets, flips):
        b = len(rgb)
        base = torch.arange(32, device=self.device)[None]
        row = base + offsets[:, 0, None]
        col = base + offsets[:, 1, None]
        row = torch.where(row < 0, -row, row)
        col = torch.where(col < 0, -col, col)
        row = torch.where(row > 31, 62 - row, row)
        col = torch.where(col > 31, 62 - col, col)
        col = torch.where(flips[:, None], 31 - col, col)
        batch = torch.arange(b, device=self.device)[:, None, None]
        return rgb[batch, row[:, :, None], col[:, None, :]]

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        labels = np.asarray(y_train).reshape(-1)
        self.classes, label_ids = np.unique(labels, return_inverse=True)
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must not be empty.")
        if self.components < 1 or self.dims < 1 or self.ridge <= 0:
            raise ValueError("components, dims and ridge must be positive.")

        rng = np.random.default_rng(int(seed))
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self._make_regions()

        sample_ids = rng.permutation(n)[:min(n, 2048)]
        samples = []
        for start in range(0, len(sample_ids), 32):
            ids = sample_ids[start:start + 32]
            rgb = self._images(X_train[ids])
            flip = torch.as_tensor(
                rng.integers(0, 2, len(ids)), device=self.device, dtype=torch.bool
            )
            rgb = torch.where(flip[:, None, None, None], rgb.flip(2), rgb)
            local = self._local(rgb)
            indices = torch.randint(
                local.shape[1], (len(ids), 64),
                device=self.device, generator=generator
            )
            samples.append(local.gather(
                1, indices[..., None].expand(-1, -1, local.shape[-1])
            ).reshape(-1, local.shape[-1]))
        samples = torch.cat(samples)

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, samples.shape[1])
        values = eigenvalues[-dimensions:].flip(0).clamp_min(1e-8)
        vectors = eigenvectors[:, -dimensions:].flip(1)
        self.projection = vectors / (
            values + values[0] * 0.005
        ).sqrt()[None]
        projected = self._project(samples)
        del samples, centered, covariance, eigenvalues, eigenvectors
        self._fit_dictionary(projected, generator)
        del projected

        feature_dim = 10 * len(self.means) * dimensions + 504
        views = 3
        total = views * n
        storage_device = self.device
        if self.device.type == "cuda":
            free, capacity = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, int(0.1 * capacity))
            workspace = 3 * feature_dim * feature_dim * 4 + 2 * 1024**3
            if workspace > free - reserve:
                raise MemoryError("Insufficient GPU memory for the requested dictionary.")
            if total * feature_dim * 2 + workspace > free - reserve:
                storage_device = torch.device("cpu")

        features = torch.empty(
            (total, feature_dim), device=storage_device, dtype=torch.float16
        )
        offsets = torch.as_tensor(
            rng.integers(-3, 4, size=(n, 2)),
            device=self.device, dtype=torch.long
        )
        flips = torch.as_tensor(
            rng.integers(0, 2, size=n), device=self.device, dtype=torch.bool
        )
        batch_size = 48 if self.device.type == "cuda" else 12
        for start in range(0, n, batch_size):
            stop = min(n, start + batch_size)
            rgb = self._images(X_train[start:stop])
            features[start:stop].copy_(self._encode_tensor(rgb))
            features[n + start:n + stop].copy_(
                self._encode_tensor(rgb.flip(2))
            )
            shifted = self._augment(rgb, offsets[start:stop], flips[start:stop])
            features[2 * n + start:2 * n + stop].copy_(
                self._encode_tensor(shifted)
            )
        del offsets, flips, shifted, rgb

        targets = torch.as_tensor(
            np.tile(label_ids, views), device=self.device, dtype=torch.long
        )
        num_classes = len(self.classes)
        gram = torch.zeros(
            (feature_dim, feature_dim), device=self.device, dtype=torch.float32
        )
        rhs_transposed = torch.zeros(
            (num_classes, feature_dim), device=self.device
        )
        feature_sum = torch.zeros(feature_dim, device=self.device)
        target_mean = torch.bincount(
            targets, minlength=num_classes
        ).float() / total

        for start in range(0, total, 1536):
            stop = min(total, start + 1536)
            block = features[start:stop].to(
                device=self.device, dtype=torch.float32
            )
            gram.addmm_(block.T, block)
            rhs_transposed.index_add_(0, targets[start:stop], block)
            feature_sum.add_(block.sum(0))
        del features, block, targets

        feature_mean = feature_sum / total
        gram.addmm_(
            feature_sum[:, None], feature_sum[None, :],
            alpha=-1.0 / total
        )
        gram.diagonal().add_(views * self.ridge + 1e-5)
        rhs = (
            rhs_transposed.T - feature_sum[:, None] * target_mean[None]
        ).contiguous()
        del rhs_transposed

        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(views * self.ridge)
            factor = torch.linalg.cholesky(gram)
        self.weights = torch.cholesky_solve(rhs, factor)
        self.intercept = target_mean - feature_mean @ self.weights
        del gram, factor, rhs

        self._cache = OrderedDict()
        self._prediction_batch = 24 if self.device.type == "cuda" else 8
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        warmup = self._images(X_train[:1])
        self._scores(warmup)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return self

    def _scores(self, rgb):
        b = len(rgb)
        paired = torch.cat((rgb, rgb.flip(2)), dim=0)
        features = self._encode_tensor(paired)
        scores = features @ self.weights
        return (scores[:b] + scores[b:]) * 0.5 + self.intercept

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if len(images) == 1:
            key = images[0].tobytes()
            if key in self._cache:
                label = self._cache[key]
                self._cache.move_to_end(key)
                return np.asarray([label], dtype=self.classes.dtype)
            scores = self._scores(self._images(images))
            label = self.classes[int(scores.argmax(1).item())]
            self._cache[key] = label
            if len(self._cache) > 512:
                self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), self._prediction_batch):
            stop = min(len(images), start + self._prediction_batch)
            scores = self._scores(self._images(images[start:stop]))
            result[start:stop] = self.classes[scores.argmax(1).cpu().numpy()]
        return result
