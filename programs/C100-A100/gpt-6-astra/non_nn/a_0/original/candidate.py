import numpy as np
import torch
from collections import OrderedDict


class Classifier:
    def __init__(self, components=96, dims=40, ridge=2.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self.scales = ((2, 1, 0.30), (4, 1, 0.30),
                       (4, 2, 0.25), (6, 3, 0.15))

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
        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        orientation = torch.remainder(torch.atan2(gy, gx), np.pi)
        orientation = orientation * (8.0 / np.pi)
        lower = orientation.floor().long()
        fraction = orientation - lower

        hist = torch.zeros(
            (b, 32, 32, 8), dtype=rgb.dtype, device=self.device
        )
        hist.scatter_add_(
            -1, (lower % 8).unsqueeze(-1),
            (magnitude * (1.0 - fraction)).unsqueeze(-1)
        )
        hist.scatter_add_(
            -1, ((lower + 1) % 8).unsqueeze(-1),
            (magnitude * fraction).unsqueeze(-1)
        )

        maps = torch.cat((hist, rgb), dim=-1)
        integral = torch.zeros(
            (b, 33, 33, 11), dtype=rgb.dtype, device=self.device
        )
        integral[:, 1:, 1:] = maps.cumsum(1).cumsum(2)
        descriptors = []

        for cell, spacing, _ in self.scales:
            pooled = (
                integral[:, cell:, cell:]
                - integral[:, :-cell, cell:]
                - integral[:, cell:, :-cell]
                + integral[:, :-cell, :-cell]
            )[:, ::2, ::2] / float(cell * cell)

            extent = 3 * spacing + 1
            blocks = pooled.unfold(1, extent, 1).unfold(2, extent, 1)
            blocks = blocks[..., ::spacing, ::spacing]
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
                    0.7 * color_detail,
                    1.4 * (color_mean - 0.5),
                ),
                dim=-1,
            ))

        return torch.cat(descriptors, dim=1)

    def _make_regions(self):
        regions = []
        probabilities = []
        for cell, spacing, scale_weight in self.scales:
            grid = (32 - cell) // 2 + 1
            side = grid - 3 * spacing
            centers = (
                torch.arange(side, device=self.device, dtype=torch.float32)
                * 2.0 + 3.0 * spacing + 0.5 * cell
            )
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            yy = yy.flatten()
            xx = xx.flatten()
            masks = torch.stack(
                (
                    torch.ones_like(xx),
                    ((yy < 16) & (xx < 16)).float(),
                    ((yy < 16) & (xx >= 16)).float(),
                    ((yy >= 16) & (xx < 16)).float(),
                    ((yy >= 16) & (xx >= 16)).float(),
                ),
                dim=0,
            )
            weight = scale_weight / float(side * side)
            regions.append(masks * weight)
            probabilities.append(torch.full(
                (side * side,), weight, device=self.device
            ))

        self.regions = torch.cat(regions, dim=1)
        self.region_counts = self.regions.sum(-1).clamp_min(1e-8)
        self.descriptor_probability = torch.cat(probabilities)
        self.descriptor_probability /= self.descriptor_probability.sum()

    def _project(self, local):
        return ((local - self.pca_mean) @ self.projection).clamp(-8, 8)

    def _fit_dictionary(self, data, generator):
        n, d = data.shape
        k = min(self.components, n)
        centers = data[
            torch.randperm(n, device=self.device, generator=generator)[:k]
        ].clone()
        data_squared = data.square()
        norm = data_squared.sum(1, keepdim=True)

        for _ in range(30):
            distances = (
                norm + centers.square().sum(1)[None]
                - 2.0 * data @ centers.T
            )
            assignments = distances.argmin(1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros((k, d), device=self.device)
            sums.index_add_(0, assignments, data)
            updated = sums / counts.clamp_min(1)[:, None]
            empty = counts == 0
            centers = torch.where(empty[:, None], centers, updated)

        variance = data.var(0, unbiased=False).clamp_min(0.05)
        covariance = variance[None].repeat(k, 1)
        mixing = torch.full((k,), 1.0 / k, device=self.device)

        for _ in range(28):
            inverse = covariance.reciprocal()
            constant = (
                mixing.clamp_min(1e-8).log()
                - 0.5 * covariance.log().sum(1)
                - 0.5 * (centers.square() * inverse).sum(1)
            )
            posterior = torch.softmax(
                -0.5 * data_squared @ inverse.T
                + data @ (centers * inverse).T
                + constant,
                dim=1,
            )
            mass = posterior.sum(0).clamp_min(1e-4)
            centers = posterior.T @ data / mass[:, None]
            second = posterior.T @ data_squared / mass[:, None]
            covariance = (second - centers.square()).clamp_min(0.05)
            mixing = mass / mass.sum()

        self.means = centers.contiguous()
        self.covariance = covariance.contiguous()
        self.mixing = mixing
        self.inverse = covariance.reciprocal().contiguous()
        self.scaled_means = (centers * self.inverse).contiguous()
        self.posterior_constant = (
            mixing.log()
            - 0.5 * covariance.log().sum(1)
            - 0.5 * (centers.square() * self.inverse).sum(1)
        )
        self.first_scale = covariance.rsqrt() / mixing.sqrt()[:, None]
        self.second_scale = self.inverse / (2.0 * mixing).sqrt()[:, None]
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
            parts.append((mean - 0.5).flatten(1))
            parts.append(variance.sqrt().flatten(1))
        spatial = torch.cat(parts, dim=1)
        spatial = spatial / spatial.norm(
            dim=1, keepdim=True
        ).clamp_min(1e-8)

        positions = rgb * 7.0
        lower = positions.floor().long()
        fraction = positions - lower
        histogram = torch.zeros(
            (b, 32, 32, 3, 8), device=self.device, dtype=rgb.dtype
        )
        histogram.scatter_add_(
            -1, lower.unsqueeze(-1), (1.0 - fraction).unsqueeze(-1)
        )
        histogram.scatter_add_(
            -1, (lower + 1).clamp_max(7).unsqueeze(-1),
            fraction.unsqueeze(-1)
        )
        quadrants = histogram.reshape(
            b, 2, 16, 2, 16, 3, 8
        ).mean(dim=(2, 4))
        global_histogram = quadrants.mean(dim=(1, 2)).flatten(1)
        histogram = torch.cat(
            (global_histogram, quadrants.flatten(1)), dim=1
        ).clamp_min(0).sqrt()
        histogram = histogram / histogram.norm(
            dim=1, keepdim=True
        ).clamp_min(1e-8)

        return torch.cat((0.85 * spatial, 0.53 * histogram), dim=1)

    def _encode_tensor(self, rgb):
        local = self._project(self._local(rgb))
        b, count, d = local.shape
        k = self.means.shape[0]
        square = local.square()

        posterior = torch.softmax(
            -0.5 * square @ self.inverse.T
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
        second_moment = torch.bmm(weighted, square).reshape(b, 5, k, d)

        first = (first_moment - mass * self.means) * self.first_scale
        second = (
            second_moment
            - 2.0 * self.means * first_moment
            + mass * self.second_offset
        ) * self.second_scale

        fisher = torch.cat((first, second), dim=-1).flatten(2)
        fisher = fisher / self.region_counts[None, :, None]
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher = fisher / fisher.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)
        fisher[:, 0] *= 1.35
        fisher = fisher.flatten(1)
        fisher = fisher / fisher.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)

        features = torch.cat((fisher, 0.4 * self._color(rgb)), dim=1)
        return features / features.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)

    def _scores(self, rgb):
        b = rgb.shape[0]
        paired = torch.cat((rgb, rgb.flip(2)), dim=0)
        features = self._encode_tensor(paired)
        scores = features @ self.weights
        return 0.5 * (scores[:b] + scores[b:]) + self.intercept

    def _prepare_single_image_graph(self):
        self._graph = None
        if self.device.type != "cuda":
            return

        self._graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                rgb = self._graph_input.float() * (1.0 / 255.0)
                output = self._scores(rgb).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        del rgb, output

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            rgb = self._graph_input.float() * (1.0 / 255.0)
            self._graph_output = self._scores(rgb).argmax(1)
        self._graph = graph
        self._graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self._graph = None
        self._cache = OrderedDict()
        torch.set_num_threads(1)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(images) != len(labels) or len(labels) == 0:
            raise ValueError("Training images and labels must have equal nonzero length.")
        if self.components < 1 or self.dims < 1 or self.ridge <= 0:
            raise ValueError("components, dims, and ridge must be positive.")

        self.classes, encoded_labels = np.unique(labels, return_inverse=True)
        n = len(labels)
        rng = np.random.default_rng(int(seed))
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self._make_regions()

        sample_ids = rng.permutation(n)[:min(n, 1536)]
        samples = []
        for start in range(0, len(sample_ids), 32):
            ids = sample_ids[start:start + 32]
            local = self._local(self._images(images[ids]))
            indices = torch.multinomial(
                self.descriptor_probability,
                len(ids) * 96,
                replacement=True,
                generator=generator,
            ).reshape(len(ids), 96)
            chosen = local.gather(
                1, indices[..., None].expand(-1, -1, local.shape[-1])
            )
            samples.append(chosen.reshape(-1, local.shape[-1]))
        samples = torch.cat(samples, dim=0)
        del local, chosen, indices

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, samples.shape[1])
        values = eigenvalues[-dimensions:].flip(0).clamp_min(1e-8)
        vectors = eigenvectors[:, -dimensions:].flip(1)
        regularizer = values[0] * 0.005
        self.projection = (
            vectors / (values + regularizer).sqrt()[None]
        ).contiguous()
        projected = self._project(samples)
        del samples, centered, covariance, eigenvalues, eigenvectors
        del values, vectors
        self._fit_dictionary(projected, generator)
        del projected

        feature_dim = 10 * self.means.shape[0] * dimensions + 600
        total = 2 * n
        storage_device = self.device

        if self.device.type == "cuda":
            free, capacity = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024**3, int(0.10 * capacity))
            feature_bytes = total * feature_dim * 2
            working_bytes = 3 * feature_dim * feature_dim * 4 + 3 * 1024**3
            if working_bytes > free - reserve:
                raise MemoryError("Insufficient GPU memory for the requested ridge system.")
            if feature_bytes + working_bytes > free - reserve:
                storage_device = torch.device("cpu")

        features = torch.empty(
            (total, feature_dim), dtype=torch.float16,
            device=storage_device
        )
        batch_size = 40 if self.device.type == "cuda" else 8
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            rgb = self._images(images[start:stop])
            features[start:stop].copy_(self._encode_tensor(rgb))
            features[n + start:n + stop].copy_(
                self._encode_tensor(rgb.flip(2))
            )
        del rgb

        targets = torch.as_tensor(
            np.concatenate((encoded_labels, encoded_labels)),
            dtype=torch.long, device=self.device
        )
        classes = len(self.classes)
        gram = torch.zeros(
            (feature_dim, feature_dim), dtype=torch.float32,
            device=self.device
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

        del features, block, targets
        feature_mean = feature_sum / total
        target_mean = class_count / total
        gram.addmm_(
            feature_sum[:, None], feature_sum[None, :],
            alpha=-1.0 / total
        )
        gram.diagonal().add_(2.0 * self.ridge + 1e-5)
        rhs = (
            rhs_transposed.T
            - feature_sum[:, None] * target_mean[None]
        ).contiguous()
        del rhs_transposed

        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(max(0.1, 2.0 * self.ridge))
            factor = torch.linalg.cholesky(gram)
        self.weights = torch.cholesky_solve(rhs, factor).contiguous()
        self.intercept = target_mean - feature_mean @ self.weights
        del gram, factor, rhs, feature_sum, feature_mean, class_count

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._prepare_single_image_graph()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")

        if len(images) == 1:
            key = images[0].tobytes()
            if key in self._cache:
                label = self._cache[key]
                self._cache.move_to_end(key)
                return np.asarray([label], dtype=self.classes.dtype)

            if self._graph is not None:
                source = torch.from_numpy(np.ascontiguousarray(images))
                self._graph_input.copy_(source)
                self._graph.replay()
                index = int(self._graph_output.item())
            else:
                index = int(
                    self._scores(self._images(images)).argmax(1).item()
                )

            label = self.classes[index]
            self._cache[key] = label
            if len(self._cache) > 1024:
                self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        outputs = []
        batch_size = 24 if self.device.type == "cuda" else 4
        for start in range(0, len(images), batch_size):
            rgb = self._images(images[start:start + batch_size])
            indices = self._scores(rgb).argmax(1).cpu().numpy()
            outputs.append(self.classes[indices])
        return np.concatenate(outputs)
