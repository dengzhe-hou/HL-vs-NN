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

        strongest = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, strongest).squeeze(-1)
        gy = dy.gather(-1, strongest).squeeze(-1)
        magnitude = (gx.square() + gy.square()).clamp_min_(1e-12).sqrt_()
        angle = torch.remainder(torch.atan2(gy, gx), np.pi) * (8.0 / np.pi)
        lower = angle.long()
        fraction = angle - lower

        histogram = torch.zeros((b, 32, 32, 8), device=self.device)
        histogram.scatter_add_(
            -1, (lower % 8).unsqueeze(-1),
            (magnitude * (1.0 - fraction)).unsqueeze(-1)
        )
        histogram.scatter_add_(
            -1, ((lower + 1) % 8).unsqueeze(-1),
            (magnitude * fraction).unsqueeze(-1)
        )

        maps = torch.cat((histogram, rgb), dim=-1)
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

            spacing = cell // 2
            window = 3 * spacing + 1
            blocks = pooled.unfold(1, window, 1).unfold(2, window, 1)
            blocks = blocks[..., ::spacing, ::spacing]
            count = blocks.shape[1] * blocks.shape[2]

            gradient = blocks[:, :, :, :8].reshape(b, count, 128)
            gradient = gradient.clamp_min(0)
            gradient = gradient / gradient.norm(
                dim=-1, keepdim=True
            ).clamp_min(1e-8)
            gradient = gradient.clamp_max(0.2)
            gradient = (
                gradient / gradient.sum(-1, keepdim=True).clamp_min(1e-8)
            ).sqrt()

            color = blocks[:, :, :, 8:].reshape(b, count, 3, 16)
            color_mean = color.mean(-1)
            detail = (color - color_mean.unsqueeze(-1)).flatten(-2)
            descriptors.append(torch.cat(
                (gradient, detail * 0.7, (color_mean - 0.5) * 1.4),
                dim=-1
            ))

        return torch.cat(descriptors, dim=1)

    def _make_regions(self):
        pieces = []
        for cell in (2, 4):
            side = (32 - 4 * cell) // 2 + 1
            centers = (
                torch.arange(side, device=self.device, dtype=torch.float32)
                * 2.0 + 2.0 * cell
            )
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            pieces.append(torch.stack((
                torch.ones_like(xx),
                ((yy < 16) & (xx < 16)).float(),
                ((yy < 16) & (xx >= 16)).float(),
                ((yy >= 16) & (xx < 16)).float(),
                ((yy >= 16) & (xx >= 16)).float(),
            )))
        self.regions = torch.cat(pieces, dim=1)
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

        for _ in range(30):
            distance = norm + centers.square().sum(1)[None] - 2 * data @ centers.T
            assignments = distance.argmin(1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros((k, d), device=self.device)
            sums.index_add_(0, assignments, data)
            updated = sums / counts.clamp_min(1)[:, None]
            centers = torch.where((counts > 0)[:, None], updated, centers)

        covariance = data.var(0, unbiased=False).clamp_min(0.05)[None].repeat(k, 1)
        mixing = torch.full((k,), 1.0 / k, device=self.device)

        for _ in range(30):
            inverse = covariance.reciprocal()
            constant = (
                mixing.clamp_min(1e-9).log()
                - 0.5 * covariance.log().sum(1)
                - 0.5 * (centers.square() * inverse).sum(1)
            )
            posterior = torch.softmax(
                -0.5 * squared @ inverse.T
                + data @ (centers * inverse).T + constant,
                dim=1
            )
            mass = posterior.sum(0).clamp_min(1e-5)
            centers = (posterior.T @ data) / mass[:, None]
            second = (posterior.T @ squared) / mass[:, None]
            covariance = (second - centers.square()).clamp_min(0.05)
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
        b = rgb.shape[0]
        parts = []
        for grid in (4, 8):
            cell = 32 // grid
            tiles = rgb.reshape(b, grid, cell, grid, cell, 3)
            mean = tiles.mean(dim=(2, 4))
            variance = (
                tiles.square().mean(dim=(2, 4)) - mean.square()
            ).clamp_min(0)
            parts.extend(((mean - 0.5).flatten(1), variance.sqrt().flatten(1)))
        moments = torch.cat(parts, dim=1)
        moments = moments / moments.norm(dim=1, keepdim=True).clamp_min(1e-8)

        tiles = rgb.reshape(b, 2, 16, 2, 16, 3)
        tiles = tiles.permute(0, 1, 3, 5, 2, 4).reshape(b, 4, 3, 256)
        bins = (tiles * 7.999).long()
        histogram = torch.zeros((b, 4, 3, 8), device=self.device)
        histogram.scatter_add_(-1, bins, torch.ones_like(tiles))
        histogram = (histogram / 256.0).sqrt().flatten(1)
        histogram = histogram / histogram.norm(
            dim=1, keepdim=True
        ).clamp_min(1e-8)
        return torch.cat((moments * 0.35, histogram * 0.2), dim=1)

    def _encode_tensor(self, rgb):
        local = self._project(self._local(rgb))
        b, count, d = local.shape
        k = self.means.shape[0]
        local_squared = local.square()
        posterior = torch.softmax(
            -0.5 * local_squared @ self.inverse.T
            + local @ self.scaled_means.T + self.posterior_constant,
            dim=-1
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
        fisher = torch.cat((first, second), dim=-1).flatten(2)
        fisher = fisher / self.region_counts[None, :, None]
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher = fisher / fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fisher[:, 0] *= 1.35
        fisher = fisher.flatten(1)
        fisher = fisher / fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        features = torch.cat((fisher, self._color(rgb)), dim=1)
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _invariant(self, rgb):
        b = rgb.shape[0]
        features = self._encode_tensor(torch.cat((rgb, rgb.flip(2)), dim=0))
        features = (features[:b] + features[b:]) * 0.5
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _translate(self, rgb, generator):
        b = len(rgb)
        shifts = torch.randint(
            -2, 3, (b, 2), device=self.device, generator=generator
        )
        base = torch.arange(32, device=self.device)[None]
        yy = (base + shifts[:, :1]).abs()
        xx = (base + shifts[:, 1:]).abs()
        yy = torch.where(yy > 31, 62 - yy, yy)
        xx = torch.where(xx > 31, 62 - xx, xx)
        ids = torch.arange(b, device=self.device)[:, None, None]
        return rgb[ids, yy[:, :, None], xx[:, None, :]]

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._graph = None
        self._cache = OrderedDict()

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

        sample_ids = rng.permutation(n)[:min(n, 2048)]
        samples = []
        for start in range(0, len(sample_ids), 32):
            ids = sample_ids[start:start + 32]
            rgb = self._images(X_train[ids])
            if (start // 32) % 2:
                rgb = rgb.flip(2)
            local = self._local(rgb)
            indices = torch.randint(
                local.shape[1], (len(ids), 64),
                generator=generator, device=self.device
            )
            selected = local.gather(
                1, indices[..., None].expand(-1, -1, local.shape[-1])
            )
            samples.append(selected.reshape(-1, local.shape[-1]))
        samples = torch.cat(samples, dim=0)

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
        del samples, centered, covariance, eigenvectors, eigenvalues
        self._fit_dictionary(projected, generator)
        del projected, local, selected, rgb

        feature_dim = 10 * self.means.shape[0] * dimensions + 576
        total = 2 * n
        storage_device = self.device
        if self.device.type == "cuda":
            free, capacity = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, int(0.1 * capacity))
            required = (
                total * feature_dim * 2
                + 3 * feature_dim * feature_dim * 4
                + 3 * 1024**3
            )
            if required > free - reserve:
                storage_device = torch.device("cpu")
            solver_required = 3 * feature_dim * feature_dim * 4 + 3 * 1024**3
            if solver_required > free - reserve:
                raise MemoryError("Insufficient GPU memory for the requested dictionary.")

        features = torch.empty(
            (total, feature_dim), device=storage_device, dtype=torch.float16
        )
        batch_size = 32 if self.device.type == "cuda" else 8
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            rgb = self._images(X_train[start:stop])
            features[start:stop].copy_(self._invariant(rgb))
            translated = self._translate(rgb, generator)
            features[n + start:n + stop].copy_(self._invariant(translated))
        del rgb, translated

        targets = torch.as_tensor(
            np.tile(encoded_labels, 2), device=self.device, dtype=torch.long
        )
        classes = len(self.classes)
        gram = torch.zeros(
            (feature_dim, feature_dim), device=self.device, dtype=torch.float32
        )
        rhs_transposed = torch.zeros((classes, feature_dim), device=self.device)
        feature_sum = torch.zeros(feature_dim, device=self.device)
        class_count = torch.bincount(targets, minlength=classes).float()

        for start in range(0, total, 1024):
            stop = min(start + 1024, total)
            block = features[start:stop].to(
                device=self.device, dtype=torch.float32
            )
            gram.addmm_(block.T, block)
            rhs_transposed.index_add_(0, targets[start:stop], block)
            feature_sum.add_(block.sum(0))
        del features, block, targets

        feature_mean = feature_sum / total
        target_mean = class_count / total
        gram.addmm_(
            feature_sum[:, None], feature_sum[None, :],
            alpha=-1.0 / total
        )
        gram.diagonal().add_(2.0 * self.ridge + 1e-4)
        rhs = (
            rhs_transposed.T - feature_sum[:, None] * target_mean[None]
        ).contiguous()
        del rhs_transposed
        factor = torch.linalg.cholesky(gram)
        self.weights = torch.cholesky_solve(rhs, factor)
        self.intercept = target_mean - feature_mean @ self.weights
        del gram, factor, rhs

        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self._single_input = torch.zeros(
                (1, 32, 32, 3), device=self.device, dtype=torch.uint8
            )
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    rgb = self._single_input.float() * (1.0 / 255.0)
                    warmup = self._invariant(rgb) @ self.weights + self.intercept
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize()
            del warmup, rgb
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                rgb = self._single_input.float() * (1.0 / 255.0)
                scores = self._invariant(rgb) @ self.weights + self.intercept
                self._single_result = scores.argmax(1)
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
                label = self._cache[key]
                self._cache.move_to_end(key)
                return np.asarray([label], dtype=self.classes.dtype)
            if self._graph is not None:
                self._single_input.copy_(
                    torch.from_numpy(np.ascontiguousarray(images))
                )
                self._graph.replay()
                index = int(self._single_result.item())
            else:
                features = self._invariant(self._images(images))
                index = int((features @ self.weights + self.intercept).argmax(1).item())
            label = self.classes[index]
            self._cache[key] = label
            if len(self._cache) > 1024:
                self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        output = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 32):
            stop = min(start + 32, len(images))
            features = self._invariant(self._images(images[start:stop]))
            indices = (
                features @ self.weights + self.intercept
            ).argmax(1).cpu().numpy()
            output[start:stop] = self.classes[indices]
        return output
