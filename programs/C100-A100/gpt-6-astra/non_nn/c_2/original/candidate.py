import numpy as np
import torch
from collections import OrderedDict


class Classifier:
    def __init__(self, components=64, dims=40, ridge=2.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self.cell_sizes = (2, 4, 6)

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
        magnitude = (gx.square() + gy.square()).clamp_min(1e-16).sqrt()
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
        for cell in self.cell_sizes:
            pooled = (
                integral[:, cell:, cell:]
                - integral[:, :-cell, cell:]
                - integral[:, cell:, :-cell]
                + integral[:, :-cell, :-cell]
            ) / float(cell * cell)

            span = 3 * cell + 1
            blocks = pooled.unfold(1, span, 2).unfold(2, span, 2)
            blocks = blocks[..., ::cell, ::cell]
            count = blocks.shape[1] * blocks.shape[2]

            gradient = blocks[:, :, :, :8].reshape(b, count, 128)
            gradient = gradient.clamp_min(0)
            gradient = (
                gradient / gradient.sum(-1, keepdim=True).clamp_min(1e-8)
            ).sqrt()
            gradient = gradient.clamp_max(0.3)
            gradient = gradient / gradient.norm(
                dim=-1, keepdim=True
            ).clamp_min(1e-8)

            color = blocks[:, :, :, 8:].reshape(b, count, 3, 16)
            color_mean = color.mean(-1)
            color_detail = (color - color_mean.unsqueeze(-1)).flatten(-2)
            descriptors.append(torch.cat(
                (
                    gradient,
                    color_detail * 0.7,
                    (color_mean - 0.5) * 1.4,
                ), -1
            ))
        return torch.cat(descriptors, 1)

    def _make_regions(self):
        regions = []
        for cell in self.cell_sizes:
            side = (32 - 4 * cell) // 2 + 1
            centers = (
                torch.arange(side, device=self.device, dtype=torch.float32)
                * 2.0 + 2.0 * cell
            )
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            left = ((24.0 - xx.flatten()) / 16.0).clamp(0, 1)
            top = ((24.0 - yy.flatten()) / 16.0).clamp(0, 1)
            regions.append(torch.stack(
                (
                    torch.ones_like(left),
                    top * left,
                    top * (1.0 - left),
                    (1.0 - top) * left,
                    (1.0 - top) * (1.0 - left),
                ), 0
            ))
        self.regions = torch.cat(regions, 1).contiguous()
        self.region_counts = self.regions.sum(-1).clamp_min(1)
        self.region_weights = torch.tensor(
            [1.35, 1.0, 1.0, 1.0, 1.0], device=self.device
        )[None, :, None]

    def _project(self, local):
        return ((local - self.pca_mean) @ self.projection).clamp(-8, 8)

    def _fit_dictionary(self, data, generator):
        n, d = data.shape
        k = min(self.components, n)
        subset = data[
            torch.randperm(n, device=self.device, generator=generator)[
                :min(n, 8192)
            ]
        ]
        centers = torch.empty((k, d), device=self.device)
        first = torch.randint(
            len(subset), (1,), device=self.device, generator=generator
        )
        centers[0] = subset[first].squeeze(0)
        nearest = (subset - centers[0]).square().sum(-1)
        for j in range(1, k):
            probabilities = nearest.clamp_min(1e-8)
            index = torch.multinomial(
                probabilities, 1, generator=generator
            )
            centers[j] = subset[index].squeeze(0)
            nearest = torch.minimum(
                nearest, (subset - centers[j]).square().sum(-1)
            )

        norm = data.square().sum(1, keepdim=True)
        for _ in range(25):
            distance = norm + centers.square().sum(1)[None] - 2 * data @ centers.T
            assignments = distance.argmin(1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros((k, d), device=self.device)
            sums.index_add_(0, assignments, data)
            new_centers = sums / counts.clamp_min(1)[:, None]
            centers = torch.where((counts > 0)[:, None], new_centers, centers)

        squared = data.square()
        sums2 = torch.zeros((k, d), device=self.device)
        sums2.index_add_(0, assignments, squared)
        global_variance = data.var(0, unbiased=False).clamp_min(0.05)
        covariance = (
            sums2 / counts.clamp_min(1)[:, None] - centers.square()
        ).clamp_min(0.05)
        covariance = torch.where(
            (counts > 1)[:, None], covariance, global_variance[None]
        )
        mixing = counts.clamp_min(1)
        mixing = mixing / mixing.sum()

        for _ in range(30):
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
                dim=1,
            )
            mass = posterior.sum(0).clamp_min(1e-4)
            updated = (posterior.T @ data) / mass[:, None]
            second = (posterior.T @ squared) / mass[:, None]
            covariance = (second - updated.square()).clamp_min(0.05)
            centers = updated
            mixing = mass.clamp_min(1e-3)
            mixing = mixing / mixing.sum()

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
        self.zero_scale = mixing.rsqrt()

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
        moments = torch.cat(parts, 1)
        moments = moments / moments.norm(
            dim=1, keepdim=True
        ).clamp_min(1e-8)

        position = rgb * 15.0
        lower = position.floor().long()
        fraction = position - lower
        histogram = torch.zeros((b, 32, 32, 3, 16), device=self.device)
        histogram.scatter_add_(
            -1, lower.unsqueeze(-1), (1.0 - fraction).unsqueeze(-1)
        )
        histogram.scatter_add_(
            -1, (lower + 1).clamp_max(15).unsqueeze(-1),
            fraction.unsqueeze(-1)
        )
        hist_parts = []
        for grid in (1, 2):
            cell = 32 // grid
            pooled = histogram.reshape(
                b, grid, cell, grid, cell, 3, 16
            ).mean(dim=(2, 4))
            hist_parts.append(pooled.clamp_min(0).sqrt().flatten(1))
        hist_features = torch.cat(hist_parts, 1)
        hist_features = hist_features / hist_features.norm(
            dim=1, keepdim=True
        ).clamp_min(1e-8)
        return torch.cat((moments * 0.35, hist_features * 0.2), 1)

    def _encode_tensor(self, rgb):
        local = self._project(self._local(rgb))
        b, count, d = local.shape
        k = self.means.shape[0]
        local_squared = local.square()
        posterior = torch.softmax(
            -0.5 * local_squared @ self.inverse.T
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
        second_moment = torch.bmm(
            weighted, local_squared
        ).reshape(b, 5, k, d)

        first = (first_moment - mass * self.means) * self.first_scale
        second = (
            second_moment - 2 * self.means * first_moment
            + mass * self.second_offset
        ) * self.second_scale
        zero = (
            mass.squeeze(-1)
            - self.region_counts[None, :, None] * self.mixing
        ) * self.zero_scale

        fisher = torch.cat(
            (zero.unsqueeze(-1) * 0.5, first, second), -1
        ).flatten(2)
        fisher = fisher / self.region_counts[None, :, None]
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher = fisher / fisher.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)
        fisher = (fisher * self.region_weights).flatten(1)
        fisher = fisher / fisher.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-8)

        features = torch.cat((fisher, self._color(rgb)), 1)
        return features / features.norm(
            dim=1, keepdim=True
        ).clamp_min(1e-8)

    def _paired_scores(self, rgb):
        b = rgb.shape[0]
        paired = torch.cat((rgb, rgb.flip(2)), 0)
        scores = self._encode_tensor(paired) @ self.weights
        return (scores[:b] + scores[b:]) * 0.5 + self.intercept

    def _prepare_single_inference(self):
        self._graph = None
        if self.device.type != "cuda":
            return
        self._single_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                rgb = self._single_input.float().mul_(1.0 / 255.0)
                self._single_output = self._paired_scores(rgb).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rgb = self._single_input.float().mul_(1.0 / 255.0)
            self._single_output = self._paired_scores(rgb).argmax(1)
        self._graph = graph

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self._graph = None
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        X_train = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        if len(labels) == 0:
            raise ValueError("Training data must not be empty.")
        if X_train.shape != (len(labels), 32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if self.components < 1 or self.dims < 1 or self.ridge <= 0:
            raise ValueError("components, dims, and ridge must be positive.")

        self.classes, encoded_labels = np.unique(labels, return_inverse=True)
        n = len(labels)
        self._cache = OrderedDict()
        if len(self.classes) == 1:
            return self

        rng = np.random.default_rng(int(seed))
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self._make_regions()

        sample_ids = rng.permutation(n)[:min(n, 2048)]
        samples = []
        for start in range(0, len(sample_ids), 32):
            ids = sample_ids[start:start + 32]
            rgb = self._images(X_train[ids])
            flip_mask = torch.rand(
                (len(ids), 1, 1, 1), device=self.device, generator=generator
            ) < 0.5
            rgb = torch.where(flip_mask, rgb.flip(2), rgb)
            local = self._local(rgb)
            indices = torch.randint(
                local.shape[1], (len(ids), 64),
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
        self.projection = (
            vectors / (values + values[0] * 0.005).sqrt()[None]
        ).contiguous()
        projected = self._project(samples)
        del samples, centered, covariance, eigenvalues, eigenvectors
        self._fit_dictionary(projected, generator)
        del projected, local, chosen, rgb

        feature_dim = 5 * self.means.shape[0] * (2 * dimensions + 1) + 720
        total = 2 * n
        storage_device = self.device
        if self.device.type == "cuda":
            free, capacity = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, int(capacity * 0.10))
            estimated = (
                total * feature_dim * 2
                + 3 * feature_dim * feature_dim * 4
                + 3 * 1024**3
            )
            if estimated > free - reserve:
                storage_device = torch.device("cpu")

        features = torch.empty(
            (total, feature_dim), device=storage_device, dtype=torch.float16
        )
        batch_size = 48 if self.device.type == "cuda" else 8
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            rgb = self._images(X_train[start:stop])
            features[start:stop].copy_(self._encode_tensor(rgb))
            features[n + start:n + stop].copy_(
                self._encode_tensor(rgb.flip(2))
            )

        targets = torch.as_tensor(
            np.concatenate((encoded_labels, encoded_labels)),
            dtype=torch.long, device=self.device,
        )
        class_count = len(self.classes)
        gram = torch.zeros(
            (feature_dim, feature_dim), device=self.device
        )
        rhs_transposed = torch.zeros(
            (class_count, feature_dim), device=self.device
        )
        feature_sum = torch.zeros(feature_dim, device=self.device)
        target_mean = (
            torch.bincount(targets, minlength=class_count).float() / total
        )

        for start in range(0, total, 1024):
            stop = min(start + 1024, total)
            block = features[start:stop].to(
                device=self.device, dtype=torch.float32
            )
            gram.addmm_(block.T, block)
            rhs_transposed.index_add_(0, targets[start:stop], block)
            feature_sum.add_(block.sum(0))
        del features, block, targets, rgb

        feature_mean = feature_sum / total
        gram.addmm_(
            feature_sum[:, None], feature_sum[None, :],
            alpha=-1.0 / total,
        )
        gram.diagonal().add_(2.0 * self.ridge + 1e-5)
        rhs = (
            rhs_transposed.T - feature_sum[:, None] * target_mean[None]
        ).contiguous()
        del rhs_transposed

        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(max(0.1, 2.0 * self.ridge))
            factor = torch.linalg.cholesky(gram)
        self.weights = torch.cholesky_solve(rhs, factor).contiguous()
        self.intercept = target_mean - feature_mean @ self.weights
        del gram, factor, rhs, feature_sum, feature_mean

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._prepare_single_inference()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(self.classes) == 1:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)

        if len(images) == 1:
            key = images[0].tobytes()
            if key in self._cache:
                label = self._cache[key]
                self._cache.move_to_end(key)
            else:
                if self._graph is not None:
                    self._single_input.copy_(
                        torch.from_numpy(np.ascontiguousarray(images))
                    )
                    self._graph.replay()
                    index = int(self._single_output.item())
                else:
                    scores = self._paired_scores(self._images(images))
                    index = int(scores.argmax(1).item())
                label = self.classes[index]
                self._cache[key] = label
                if len(self._cache) > 1024:
                    self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        batch_size = 24 if self.device.type == "cuda" else 4
        for start in range(0, len(images), batch_size):
            stop = min(start + batch_size, len(images))
            scores = self._paired_scores(self._images(images[start:stop]))
            indices = scores.argmax(1).cpu().numpy()
            result[start:stop] = self.classes[indices]
        return result
