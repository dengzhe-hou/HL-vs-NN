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

    def _local(self, rgb):
        b = rgb.shape[0]
        dx = torch.empty_like(rgb)
        dy = torch.empty_like(rgb)
        dx[:, :, 1:-1] = (rgb[:, :, 2:] - rgb[:, :, :-2]) * 0.5
        dx[:, :, 0] = rgb[:, :, 1] - rgb[:, :, 0]
        dx[:, :, -1] = rgb[:, :, -1] - rgb[:, :, -2]
        dy[:, 1:-1] = (rgb[:, 2:] - rgb[:, :-2]) * 0.5
        dy[:, 0] = rgb[:, 1] - rgb[:, 0]
        dy[:, -1] = rgb[:, -1] - rgb[:, -2]

        channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, channel).squeeze(-1)
        gy = dy.gather(-1, channel).squeeze(-1)
        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.remainder(torch.atan2(gy, gx), np.pi) * (8.0 / np.pi)
        lower = angle.floor().long()
        fraction = angle - lower

        hist = torch.zeros((b, 32, 32, 8), device=self.device)
        hist.scatter_add_(
            -1, (lower % 8).unsqueeze(-1),
            (magnitude * (1.0 - fraction)).unsqueeze(-1)
        )
        hist.scatter_add_(
            -1, ((lower + 1) % 8).unsqueeze(-1),
            (magnitude * fraction).unsqueeze(-1)
        )

        maps = torch.cat((hist, rgb), -1)
        integral = torch.zeros((b, 33, 33, 11), device=self.device)
        integral[:, 1:, 1:] = maps.cumsum(1).cumsum(2)
        descriptors = []

        for cell in (2, 4):
            pooled = (
                integral[:, cell:, cell:]
                - integral[:, :-cell, cell:]
                - integral[:, cell:, :-cell]
                + integral[:, :-cell, :-cell]
            )[:, ::2, ::2] / float(cell * cell)
            blocks = pooled.unfold(1, 4, 1).unfold(2, 4, 1)
            h, w = blocks.shape[1:3]

            gradient = blocks[:, :, :, :8].reshape(b, h * w, 128)
            gradient = gradient.clamp_min(0)
            gradient = (
                gradient / gradient.sum(-1, keepdim=True).clamp_min(1e-8)
            ).sqrt()
            gradient = gradient.clamp_max(0.3)
            gradient = gradient / gradient.norm(
                dim=-1, keepdim=True
            ).clamp_min(1e-8)

            color = blocks[:, :, :, 8:].reshape(b, h * w, 3, 16)
            color_mean = color.mean(-1)
            color_detail = (color - color_mean.unsqueeze(-1)).flatten(-2)
            descriptors.append(torch.cat(
                (
                    gradient,
                    color_detail * 0.7,
                    (color_mean - 0.5) * 1.4,
                ),
                -1,
            ))

        return torch.cat(descriptors, 1)

    def _make_regions(self):
        regions = []
        for cell in (2, 4):
            side = (32 - cell) // 2 - 2
            centers = (
                torch.arange(side, device=self.device, dtype=torch.float32)
                * 2.0 + 3.0 + cell * 0.5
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
                0,
            ))
        self.regions = torch.cat(regions, 1)
        self.region_counts = self.regions.sum(-1).clamp_min(1)

    def _project(self, local):
        return ((local - self.pca_mean) @ self.projection).clamp(-8, 8)

    def _fit_dictionary(self, data, generator):
        n, d = data.shape
        k = min(self.components, n)
        centers = data[
            torch.randperm(n, device=self.device, generator=generator)[:k]
        ].clone()
        squared = data.square()
        norm = squared.sum(1, keepdim=True)

        for _ in range(25):
            distance = norm + centers.square().sum(1)[None] - 2 * data @ centers.T
            assignments = distance.argmin(1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros((k, d), device=self.device)
            sums.index_add_(0, assignments, data)
            centers = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None],
                centers,
            )

        sums_squared = torch.zeros((k, d), device=self.device)
        sums_squared.index_add_(0, assignments, squared)
        global_variance = data.var(0, unbiased=False).clamp_min(0.05)
        covariance = (
            sums_squared / counts.clamp_min(1)[:, None] - centers.square()
        ).clamp_min(0.05)
        covariance = torch.where(
            (counts > 1)[:, None], covariance, global_variance[None]
        )
        mixing = counts.clamp_min(1)
        mixing /= mixing.sum()

        for _ in range(25):
            inverse = covariance.reciprocal()
            constant = (
                mixing.clamp_min(1e-8).log()
                - 0.5 * covariance.log().sum(1)
                - 0.5 * (centers.square() * inverse).sum(1)
            )
            posterior = torch.softmax(
                -0.5 * squared @ inverse.T
                + data @ (centers * inverse).T
                + constant,
                1,
            )
            mass = posterior.sum(0).clamp_min(1e-4)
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
        self.second_offset = centers.square() - covariance

    def _color(self, rgb):
        b = rgb.shape[0]
        parts = []
        for grid in (4, 8):
            cell = 32 // grid
            tiles = rgb.reshape(b, grid, cell, grid, cell, 3)
            mean = tiles.mean((2, 4))
            variance = (
                tiles.square().mean((2, 4)) - mean.square()
            ).clamp_min(0)
            parts.append((mean - 0.5).flatten(1))
            parts.append(variance.sqrt().flatten(1))
        result = torch.cat(parts, 1)
        return result / result.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _encode_views(self, rgb):
        local = self._project(self._local(rgb))
        b, count, d = local.shape
        k = self.means.shape[0]
        squared = local.square()
        posterior = torch.softmax(
            -0.5 * squared @ self.inverse.T
            + local @ self.scaled_means.T
            + self.posterior_constant,
            -1,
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
            + mass * self.second_offset
        ) * self.second_scale

        fisher = torch.cat((first, second), -1).flatten(2)
        fisher = fisher / self.region_counts[None, :, None]
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher = fisher / fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fisher[:, 0] *= 1.35
        fisher = fisher.flatten(1)
        fisher = fisher / fisher.norm(dim=1, keepdim=True).clamp_min(1e-8)
        result = torch.cat((fisher, self._color(rgb) * 0.35), 1)
        return result / result.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _encode_tensor(self, rgb):
        # The same reflection-invariant representation is used in fit and predict.
        b = len(rgb)
        views = self._encode_views(torch.cat((rgb, rgb.flip(2)), 0))
        features = (views[:b] + views[b:]) * 0.5
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded_labels = np.unique(labels, return_inverse=True)
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must not be empty.")
        if self.components < 1 or self.dims < 1 or self.ridge <= 0:
            raise ValueError("components, dims, and ridge must be positive.")

        rng = np.random.default_rng(int(seed))
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self._make_regions()

        sample_ids = rng.permutation(n)[:min(n, 1536)]
        samples = []
        for start in range(0, len(sample_ids), 32):
            ids = sample_ids[start:start + 32]
            rgb = self._images(X_train[ids])
            flip = torch.as_tensor(
                rng.integers(0, 2, len(ids)).astype(bool), device=self.device
            )
            rgb = torch.where(flip[:, None, None, None], rgb.flip(2), rgb)
            local = self._local(rgb)
            indices = torch.randint(
                local.shape[1], (len(ids), 80),
                generator=generator, device=self.device,
            )
            chosen = local.gather(
                1, indices[..., None].expand(-1, -1, local.shape[-1])
            )
            samples.append(chosen.reshape(-1, local.shape[-1]))
        samples = torch.cat(samples, 0)

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, samples.shape[1])
        values = eigenvalues[-dimensions:].flip(0).clamp_min(1e-8)
        vectors = eigenvectors[:, -dimensions:].flip(1)
        self.projection = vectors / (values + values[0] * 0.005).sqrt()[None]
        projected = self._project(samples)
        del samples, centered, covariance, eigenvectors, eigenvalues
        self._fit_dictionary(projected, generator)
        del projected, local, chosen, rgb

        feature_dim = 10 * self.means.shape[0] * dimensions + 480
        storage_device = self.device
        if self.device.type == "cuda":
            free, capacity = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, int(0.10 * capacity))
            solve_bytes = 3 * feature_dim * feature_dim * 4 + 2 * 1024**3
            if solve_bytes > free - reserve:
                raise MemoryError("Insufficient GPU memory for the requested dictionary.")
            if n * feature_dim * 2 + solve_bytes > free - reserve:
                storage_device = torch.device("cpu")

        features = torch.empty(
            (n, feature_dim), dtype=torch.float16, device=storage_device
        )
        batch_size = 32 if self.device.type == "cuda" else 8
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            features[start:stop].copy_(
                self._encode_tensor(self._images(X_train[start:stop]))
            )

        targets = torch.as_tensor(
            encoded_labels, dtype=torch.long, device=self.device
        )
        classes = len(self.classes)
        gram = torch.zeros((feature_dim, feature_dim), device=self.device)
        rhs_transposed = torch.zeros((classes, feature_dim), device=self.device)
        feature_sum = torch.zeros(feature_dim, device=self.device)
        class_count = torch.bincount(targets, minlength=classes).float()

        for start in range(0, n, 2048):
            stop = min(start + 2048, n)
            block = features[start:stop].to(
                device=self.device, dtype=torch.float32
            )
            gram.addmm_(block.T, block)
            rhs_transposed.index_add_(0, targets[start:stop], block)
            feature_sum.add_(block.sum(0))

        del features, block
        feature_mean = feature_sum / n
        target_mean = class_count / n
        gram.addmm_(
            feature_sum[:, None], feature_sum[None, :], alpha=-1.0 / n
        )
        gram.diagonal().add_(self.ridge + 1e-5)
        rhs = (
            rhs_transposed.T - feature_sum[:, None] * target_mean[None]
        ).contiguous()
        del rhs_transposed, targets

        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(max(0.1, self.ridge))
            factor = torch.linalg.cholesky(gram)
        self.weights = torch.cholesky_solve(rhs, factor)
        self.intercept = target_mean - feature_mean @ self.weights
        del gram, factor, rhs

        self._cache = OrderedDict()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        # Warm up the exact single-image inference path.
        self._predict_indices(np.asarray(X_train[:1]))
        return self

    def _predict_indices(self, images):
        features = self._encode_tensor(self._images(images))
        return (
            features @ self.weights + self.intercept
        ).argmax(1).cpu().numpy()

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
            index = self._predict_indices(images)[0]
            label = self.classes[index]
            self._cache[key] = label
            if len(self._cache) > 2048:
                self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        output = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 32):
            stop = min(start + 32, len(images))
            output[start:stop] = self.classes[
                self._predict_indices(images[start:stop])
            ]
        return output
