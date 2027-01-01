import numpy as np
import torch
from collections import OrderedDict


class Classifier:
    def __init__(self, components=64, dims=48, ridge=1.0):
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
        dx[:, :, 1:-1] = 0.5 * (rgb[:, :, 2:] - rgb[:, :, :-2])
        dx[:, :, 0] = rgb[:, :, 1] - rgb[:, :, 0]
        dx[:, :, -1] = rgb[:, :, -1] - rgb[:, :, -2]
        dy[:, 1:-1] = 0.5 * (rgb[:, 2:] - rgb[:, :-2])
        dy[:, 0] = rgb[:, 1] - rgb[:, 0]
        dy[:, -1] = rgb[:, -1] - rgb[:, -2]

        channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, channel).squeeze(-1)
        gy = dy.gather(-1, channel).squeeze(-1)
        magnitude = (gx.square() + gy.square()).clamp_min(1e-16).sqrt()
        orientation = torch.atan2(gy, gx)

        histograms = []
        for period in (np.pi, 2.0 * np.pi):
            angle = torch.remainder(orientation, period) * (8.0 / period)
            lower = angle.floor().long()
            fraction = angle - lower
            histogram = torch.zeros(
                (b, 32, 32, 8), dtype=rgb.dtype, device=self.device
            )
            histogram.scatter_add_(
                -1, (lower % 8).unsqueeze(-1),
                (magnitude * (1.0 - fraction)).unsqueeze(-1)
            )
            histogram.scatter_add_(
                -1, ((lower + 1) % 8).unsqueeze(-1),
                (magnitude * fraction).unsqueeze(-1)
            )
            histograms.append(histogram)

        maps = torch.cat((*histograms, rgb), -1)
        integral = torch.zeros(
            (b, 33, 33, 19), dtype=rgb.dtype, device=self.device
        )
        integral[:, 1:, 1:] = maps.cumsum(1).cumsum(2)
        descriptors = []

        for cell in self.cells:
            pooled = (
                integral[:, cell:, cell:]
                - integral[:, :-cell, cell:]
                - integral[:, cell:, :-cell]
                + integral[:, :-cell, :-cell]
            )[:, ::2, ::2] / float(cell * cell)
            blocks = pooled.unfold(1, 4, 1).unfold(2, 4, 1)
            count = blocks.shape[1] * blocks.shape[2]

            gradient_parts = []
            for start, scale in ((0, 1.0), (8, 0.65)):
                gradient = blocks[:, :, :, start:start + 8].reshape(
                    b, count, 128
                ).clamp_min(0)
                gradient = (
                    gradient / gradient.sum(-1, keepdim=True).clamp_min(1e-8)
                ).sqrt()
                gradient = gradient.clamp_max(0.3)
                gradient = gradient / gradient.norm(
                    dim=-1, keepdim=True
                ).clamp_min(1e-8)
                gradient_parts.append(gradient * scale)

            color = blocks[:, :, :, 16:].reshape(b, count, 3, 16)
            color_mean = color.mean(-1)
            color_detail = (color - color_mean.unsqueeze(-1)).flatten(-2)
            descriptors.append(torch.cat(
                (
                    *gradient_parts,
                    color_detail * 0.7,
                    (color_mean - 0.5) * 1.4,
                ), -1
            ))
        return torch.cat(descriptors, 1)

    def _make_regions(self):
        regions = []
        for cell in self.cells:
            side = (32 - cell) // 2 - 2
            centers = torch.arange(
                side, device=self.device, dtype=torch.float32
            ) * 2.0 + 3.0 + cell * 0.5
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            regions.append(torch.stack((
                torch.ones_like(xx),
                ((yy < 16) & (xx < 16)).float(),
                ((yy < 16) & (xx >= 16)).float(),
                ((yy >= 16) & (xx < 16)).float(),
                ((yy >= 16) & (xx >= 16)).float(),
            )))
        self.regions = torch.cat(regions, 1)
        self.region_counts = self.regions.sum(-1).clamp_min(1)

    def _project(self, local):
        return ((local - self.pca_mean) @ self.projection).clamp(-8, 8)

    def _fit_dictionary(self, data, generator):
        n, d = data.shape
        k = min(self.components, n)
        centers = data[torch.randperm(
            n, device=self.device, generator=generator
        )[:k]].clone()
        data_squared = data.square()
        norm = data_squared.sum(1, keepdim=True)

        for _ in range(30):
            distance = norm + centers.square().sum(1)[None] - 2 * data @ centers.T
            assignments = distance.argmin(1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros((k, d), device=self.device)
            sums.index_add_(0, assignments, data)
            updated = sums / counts.clamp_min(1)[:, None]
            empty = counts == 0
            updated[empty] = centers[empty]
            centers = updated

        residual = data - centers[assignments]
        variances = torch.zeros((k, d), device=self.device)
        variances.index_add_(0, assignments, residual.square())
        covariance = (
            variances / counts.clamp_min(1)[:, None]
        ).clamp_min(0.06)
        covariance[counts == 0] = data.var(0, unbiased=False).clamp_min(0.06)
        mixing = counts.clamp_min(1)
        mixing /= mixing.sum()

        for _ in range(30):
            inverse = covariance.reciprocal()
            constant = (
                mixing.clamp_min(1e-9).log()
                - 0.5 * covariance.log().sum(1)
                - 0.5 * (centers.square() * inverse).sum(1)
            )
            posterior = torch.softmax(
                -0.5 * data_squared @ inverse.T
                + data @ (centers * inverse).T + constant, 1
            )
            mass = posterior.sum(0).clamp_min(1e-5)
            centers = posterior.T @ data / mass[:, None]
            covariance = (
                posterior.T @ data_squared / mass[:, None] - centers.square()
            ).clamp_min(0.06)
            mixing = mass / mass.sum()

        self.means = centers
        self.covariance = covariance
        self.inverse = covariance.reciprocal()
        self.scaled_means = centers * self.inverse
        self.posterior_constant = (
            mixing.log() - 0.5 * covariance.log().sum(1)
            - 0.5 * (centers.square() * self.inverse).sum(1)
        )
        self.first_scale = covariance.rsqrt() / mixing.sqrt()[:, None]
        self.second_scale = self.inverse / (2 * mixing).sqrt()[:, None]
        self.second_offset = centers.square() - covariance

    def _color(self, rgb):
        b = len(rgb)
        parts = []
        for grid in (2, 4, 8):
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

    def _encode_tensor(self, rgb):
        local = self._project(self._local(rgb))
        b, count, d = local.shape
        k = len(self.means)
        local_squared = local.square()
        posterior = torch.softmax(
            -0.5 * local_squared @ self.inverse.T
            + local @ self.scaled_means.T + self.posterior_constant, -1
        )
        weighted = (
            posterior.transpose(1, 2)[:, None]
            * self.regions[None, :, None, :]
        ).reshape(b, 5 * k, count)
        mass = weighted.sum(-1).reshape(b, 5, k, 1)
        first_moment = torch.bmm(weighted, local).reshape(b, 5, k, d)
        second_moment = torch.bmm(weighted, local_squared).reshape(b, 5, k, d)
        first = (first_moment - mass * self.means) * self.first_scale
        second = (
            second_moment - 2 * self.means * first_moment
            + mass * self.second_offset
        ) * self.second_scale

        fisher = torch.cat((first, second), -1).flatten(2)
        fisher /= self.region_counts[None, :, None]
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher /= fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fisher[:, 0] *= 1.35
        fisher = fisher.flatten(1)
        fisher /= fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        features = torch.cat((fisher, 0.4 * self._color(rgb)), 1)
        return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        if self.components < 1 or self.dims < 1 or self.ridge <= 0:
            raise ValueError("components, dims and ridge must be positive.")

        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded_labels = np.unique(labels, return_inverse=True)
        n = len(labels)
        if not n or len(X_train) != n:
            raise ValueError("Training images and labels must have equal nonzero length.")

        self.cells = (2, 4, 8)
        self._make_regions()
        rng = np.random.default_rng(int(seed))
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        sample_ids = rng.permutation(n)[:min(n, 2048)]
        samples = []
        for start in range(0, len(sample_ids), 24):
            ids = sample_ids[start:start + 24]
            rgb = self._images(X_train[ids])
            flip = torch.as_tensor(
                rng.random(len(ids)) < 0.5, device=self.device
            )
            rgb[flip] = rgb[flip].flip(2)
            local = self._local(rgb)
            indices = torch.randint(
                local.shape[1], (len(ids), 72),
                generator=generator, device=self.device
            )
            samples.append(local.gather(
                1, indices[..., None].expand(-1, -1, local.shape[-1])
            ).reshape(-1, local.shape[-1]))
        samples = torch.cat(samples)
        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, samples.shape[1])
        values = values[-dimensions:].flip(0).clamp_min(1e-8)
        vectors = vectors[:, -dimensions:].flip(1)
        self.projection = vectors / (values + values[0] * 0.005).sqrt()[None]
        projected = self._project(samples)
        del samples, centered, covariance, values, vectors
        self._fit_dictionary(projected, generator)
        del projected

        feature_dim = 10 * len(self.means) * dimensions + 504
        total = 2 * n
        storage_device = self.device
        if self.device.type == "cuda":
            free, capacity = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, int(capacity * 0.10))
            matrix_bytes = feature_dim * feature_dim * 4
            workspace_bytes = 2 * matrix_bytes + 2 * 1024**3
            if workspace_bytes > free - reserve:
                raise MemoryError("Insufficient GPU memory for the ridge solve and reserve.")
            if total * feature_dim * 2 + workspace_bytes > free - reserve:
                storage_device = torch.device("cpu")

        features = torch.empty(
            (total, feature_dim), dtype=torch.float16, device=storage_device
        )
        batch_size = 32 if self.device.type == "cuda" else 8
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            rgb = self._images(X_train[start:stop])
            features[start:stop].copy_(self._encode_tensor(rgb))
            features[n + start:n + stop].copy_(self._encode_tensor(rgb.flip(2)))

        targets = torch.as_tensor(
            np.tile(encoded_labels, 2), device=self.device, dtype=torch.long
        )
        classes = len(self.classes)
        gram = torch.zeros((feature_dim, feature_dim), device=self.device)
        rhs_transposed = torch.zeros((classes, feature_dim), device=self.device)
        feature_sum = torch.zeros(feature_dim, device=self.device)
        target_mean = torch.bincount(targets, minlength=classes).float() / total

        for start in range(0, total, 1024):
            stop = min(start + 1024, total)
            block = features[start:stop].to(self.device, dtype=torch.float32)
            gram.addmm_(block.T, block)
            rhs_transposed.index_add_(0, targets[start:stop], block)
            feature_sum += block.sum(0)
        del features, block, targets
        feature_mean = feature_sum / total
        gram.addmm_(
            feature_sum[:, None], feature_sum[None], alpha=-1.0 / total
        )
        gram.diagonal().add_(2.0 * self.ridge + 1e-5)
        rhs = (
            rhs_transposed.T - feature_sum[:, None] * target_mean[None]
        ).contiguous()
        del rhs_transposed

        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(max(0.1, 2 * self.ridge))
            factor = torch.linalg.cholesky(gram)
        del gram
        self.weights = torch.cholesky_solve(rhs, factor)
        self.intercept = target_mean - feature_mean @ self.weights
        del factor, rhs

        self._cache = OrderedDict()
        self._graph = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            self._static_images = torch.zeros(
                (2, 32, 32, 3), device=self.device, dtype=torch.float32
            )
            warmup_stream = torch.cuda.Stream()
            warmup_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup_stream):
                for _ in range(3):
                    warm_scores = (
                        self._encode_tensor(self._static_images) @ self.weights
                    ).mean(0) + self.intercept
            torch.cuda.current_stream().wait_stream(warmup_stream)
            torch.cuda.synchronize()
            del warm_scores
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._static_scores = (
                    self._encode_tensor(self._static_images) @ self.weights
                ).mean(0) + self.intercept
                self._static_prediction = self._static_scores.argmax()
            torch.cuda.synchronize()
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
            if key in self._cache:
                self._cache.move_to_end(key)
                return np.asarray([self._cache[key]], dtype=self.classes.dtype)
            rgb = self._images(images)
            if self._graph is not None:
                self._static_images[0].copy_(rgb[0])
                self._static_images[1].copy_(rgb[0].flip(1))
                self._graph.replay()
                index = int(self._static_prediction.item())
            else:
                augmented = torch.cat((rgb, rgb.flip(2)), 0)
                scores = (
                    self._encode_tensor(augmented) @ self.weights
                ).mean(0) + self.intercept
                index = int(scores.argmax().item())
            label = self.classes[index]
            self._cache[key] = label
            if len(self._cache) > 1024:
                self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        outputs = []
        for start in range(0, len(images), 16):
            rgb = self._images(images[start:start + 16])
            scores = self._encode_tensor(rgb) @ self.weights
            scores += self._encode_tensor(rgb.flip(2)) @ self.weights
            scores.mul_(0.5).add_(self.intercept)
            outputs.append(self.classes[scores.argmax(1).cpu().numpy()])
        return np.concatenate(outputs)
