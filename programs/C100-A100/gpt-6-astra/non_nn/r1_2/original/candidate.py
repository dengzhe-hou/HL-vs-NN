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
        ).float().mul_(1.0 / 255.0)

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

        channel = (dx.square() + dy.square()).argmax(dim=-1, keepdim=True)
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

        maps = torch.cat((hist, rgb), dim=-1)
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
            descriptor = torch.cat(
                (
                    gradient,
                    color_detail * 0.7,
                    (color_mean - 0.5) * 1.4,
                ),
                dim=-1,
            )
            descriptors.append(descriptor)

        return torch.cat(descriptors, dim=1)

    def _make_regions(self):
        regions = []
        for cell in (2, 4):
            grid = (32 - cell) // 2 + 1
            side = grid - 3
            centers = torch.arange(
                side, device=self.device, dtype=torch.float32
            ) * 2.0 + 3.0 + cell * 0.5
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            yy = yy.flatten()
            xx = xx.flatten()
            region = torch.stack(
                (
                    torch.ones_like(xx),
                    ((yy < 16) & (xx < 16)).float(),
                    ((yy < 16) & (xx >= 16)).float(),
                    ((yy >= 16) & (xx < 16)).float(),
                    ((yy >= 16) & (xx >= 16)).float(),
                ),
                dim=0,
            )
            regions.append(region)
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

        for _ in range(25):
            distance = norm + centers.square().sum(1)[None] - 2 * data @ centers.T
            assignments = distance.argmin(1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros((k, d), device=self.device)
            sums.index_add_(0, assignments, data)
            new_centers = sums / counts.clamp_min(1)[:, None]
            empty = counts == 0
            new_centers[empty] = centers[empty]
            centers = new_centers

        variance = data.var(0, unbiased=False).clamp_min(0.05)
        covariance = variance[None].repeat(k, 1)
        mixing = torch.full((k,), 1.0 / k, device=self.device)

        for _ in range(22):
            inverse = covariance.reciprocal()
            constant = (
                mixing.clamp_min(1e-8).log()
                - 0.5 * covariance.log().sum(1)
                - 0.5 * (centers.square() * inverse).sum(1)
            )
            posterior = torch.softmax(
                -0.5 * data.square() @ inverse.T
                + data @ (centers * inverse).T
                + constant,
                dim=1,
            )
            mass = posterior.sum(0).clamp_min(1e-4)
            centers = (posterior.T @ data) / mass[:, None]
            second = (posterior.T @ data.square()) / mass[:, None]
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
        b = rgb.shape[0]
        parts = []
        for grid in (4, 8):
            cell = 32 // grid
            tiles = rgb.reshape(b, grid, cell, grid, cell, 3)
            mean = tiles.mean(dim=(2, 4))
            variance = (
                tiles.square().mean(dim=(2, 4)) - mean.square()
            ).clamp_min(0)
            parts.append((mean - 0.5).flatten(1))
            parts.append(variance.sqrt().flatten(1))
        result = torch.cat(parts, dim=1)
        return result / result.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _encode_tensor(self, rgb):
        local = self._project(self._local(rgb))
        b, count, d = local.shape
        k = self.means.shape[0]

        posterior = torch.softmax(
            -0.5 * local.square() @ self.inverse.T
            + local @ self.scaled_means.T
            + self.posterior_constant,
            dim=-1,
        )
        weighted = (
            posterior.transpose(1, 2)[:, None]
            * self.regions[None, :, None, :]
        ).reshape(b, 5 * k, count)

        mass = weighted.sum(-1).reshape(b, 5, k, 1)
        first_moment = torch.bmm(weighted, local).reshape(b, 5, k, d)
        second_moment = torch.bmm(weighted, local.square()).reshape(b, 5, k, d)

        first = (
            first_moment - mass * self.means
        ) * self.first_scale
        second = (
            second_moment
            - 2 * self.means * first_moment
            + mass * (self.means.square() - self.covariance)
        ) * self.second_scale

        fisher = torch.cat((first, second), dim=-1).flatten(2)
        fisher = fisher / self.region_counts[None, :, None]
        fisher = fisher.sign() * fisher.abs().clamp_min(1e-12).sqrt()
        fisher = fisher / fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fisher[:, 0] *= 1.35
        fisher = fisher.flatten(1)
        fisher = fisher / fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        features = torch.cat((fisher, self._color(rgb) * 0.35), dim=1)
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

        rng = np.random.default_rng(int(seed))
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self._make_regions()

        sample_ids = rng.permutation(n)[:min(n, 1536)]
        samples = []
        for start in range(0, len(sample_ids), 32):
            ids = sample_ids[start:start + 32]
            local = self._local(self._images(X_train[ids]))
            indices = torch.randint(
                local.shape[1], (len(ids), 80),
                generator=generator, device=self.device
            )
            chosen = local.gather(
                1, indices[..., None].expand(-1, -1, local.shape[-1])
            )
            samples.append(chosen.reshape(-1, local.shape[-1]))
        samples = torch.cat(samples, dim=0)

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, samples.shape[1])
        values = eigenvalues[-dimensions:].flip(0).clamp_min(1e-8)
        vectors = eigenvectors[:, -dimensions:].flip(1)
        regularizer = values[0] * 0.005
        self.projection = vectors / (values + regularizer).sqrt()[None]
        projected = self._project(samples)
        del samples, centered, covariance, eigenvectors, eigenvalues
        self._fit_dictionary(projected, generator)
        del projected

        feature_dim = 10 * self.means.shape[0] * dimensions + 480
        total = 2 * n
        storage_device = self.device
        if self.device.type == "cuda":
            free, capacity = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, int(0.10 * capacity))
            estimated = (
                total * feature_dim * 2
                + 3 * feature_dim * feature_dim * 4
                + 2 * 1024**3
            )
            if estimated > free - reserve:
                storage_device = torch.device("cpu")

        features = torch.empty(
            (total, feature_dim), dtype=torch.float16, device=storage_device
        )
        batch_size = 48 if self.device.type == "cuda" else 16
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            rgb = self._images(X_train[start:stop])
            features[start:stop].copy_(self._encode_tensor(rgb))
            features[n + start:n + stop].copy_(
                self._encode_tensor(rgb.flip(2))
            )

        targets = torch.as_tensor(
            np.concatenate((encoded_labels, encoded_labels)),
            dtype=torch.long, device=self.device
        )
        classes = len(self.classes)
        gram = torch.zeros(
            (feature_dim, feature_dim), device=self.device, dtype=torch.float32
        )
        rhs_transposed = torch.zeros(
            (classes, feature_dim), device=self.device
        )
        feature_sum = torch.zeros(feature_dim, device=self.device)
        class_count = torch.bincount(targets, minlength=classes).float()

        for start in range(0, total, 2048):
            stop = min(start + 2048, total)
            block = features[start:stop].to(
                device=self.device, dtype=torch.float32
            )
            gram.addmm_(block.T, block)
            rhs_transposed.index_add_(0, targets[start:stop], block)
            feature_sum.add_(block.sum(0))

        del features, block
        feature_mean = feature_sum / total
        target_mean = class_count / total
        gram.addmm_(
            feature_sum[:, None], feature_sum[None, :],
            alpha=-1.0 / total
        )
        gram.diagonal().add_(2.0 * self.ridge + 1e-5)
        rhs = (
            rhs_transposed.T - feature_sum[:, None] * target_mean[None]
        ).contiguous()
        del rhs_transposed, targets

        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            gram.diagonal().add_(max(0.1, 2.0 * self.ridge))
            factor = torch.linalg.cholesky(gram)
        self.weights = torch.cholesky_solve(rhs, factor)
        self.intercept = target_mean - feature_mean @ self.weights
        del gram, factor, rhs
        self._cache = OrderedDict()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if len(images) == 1:
            key = images[0].tobytes()
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return np.asarray([cached], dtype=self.classes.dtype)
            features = self._encode_tensor(self._images(images))
            scores = features @ self.weights + self.intercept
            label = self.classes[int(scores.argmax(1).item())]
            self._cache[key] = label
            if len(self._cache) > 256:
                self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        outputs = []
        for start in range(0, len(images), 48):
            features = self._encode_tensor(self._images(images[start:start + 48]))
            indices = (
                features @ self.weights + self.intercept
            ).argmax(1).cpu().numpy()
            outputs.append(self.classes[indices])
        return np.concatenate(outputs)
