import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=40, ridge=None):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = ridge

    @staticmethod
    def _normalize(x, dim=-1):
        return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-8)

    def _pixel_maps(self, images):
        rgb = images.permute(0, 3, 1, 2).float() / 255.0
        gx = torch.empty_like(rgb)
        gy = torch.empty_like(rgb)
        gx[:, :, :, 1:-1] = rgb[:, :, :, 2:] - rgb[:, :, :, :-2]
        gx[:, :, :, 0] = rgb[:, :, :, 1] - rgb[:, :, :, 0]
        gx[:, :, :, -1] = rgb[:, :, :, -1] - rgb[:, :, :, -2]
        gy[:, :, 1:-1] = rgb[:, :, 2:] - rgb[:, :, :-2]
        gy[:, :, 0] = rgb[:, :, 1] - rgb[:, :, 0]
        gy[:, :, -1] = rgb[:, :, -1] - rgb[:, :, -2]

        channel = (gx.square() + gy.square()).argmax(1, keepdim=True)
        dx = gx.gather(1, channel)
        dy = gy.gather(1, channel)
        magnitude = (dx.square() + dy.square()).sqrt()
        orientation = torch.remainder(
            torch.atan2(dy, dx) * (8.0 / math.pi), 8.0
        )
        lower = orientation.floor().long()
        fraction = orientation - lower
        hog = torch.zeros(
            (len(images), 8, 32, 32), device=self.device
        )
        hog.scatter_add_(1, lower, magnitude * (1.0 - fraction))
        hog.scatter_add_(1, (lower + 1) % 8, magnitude * fraction)
        return rgb, hog

    def _descriptors(self, images, auxiliary=False):
        rgb, hog = self._pixel_maps(images)
        maps = torch.cat((hog, rgb), 1)
        integral = torch.zeros(
            (len(images), 11, 33, 33), device=self.device
        )
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        descriptors = []
        for cell in (2, 3, 4):
            pooled = (
                integral[:, :, cell:, cell:]
                - integral[:, :, :-cell, cell:]
                - integral[:, :, cell:, :-cell]
                + integral[:, :, :-cell, :-cell]
            ) / float(cell * cell)
            extent = 33 - 4 * cell
            cells = torch.stack(
                [
                    pooled[
                        :, :,
                        iy * cell:iy * cell + extent:2,
                        ix * cell:ix * cell + extent:2,
                    ]
                    for iy in range(4)
                    for ix in range(4)
                ],
                -1,
            )
            cells = cells.permute(0, 2, 3, 4, 1).reshape(
                len(images), -1, 16, 11
            )
            hist = cells[..., :8].reshape(
                len(images), -1, 128
            ).clamp_min(0)
            hist = self._normalize(hist).clamp_max(0.2)
            hist = (
                hist / hist.sum(-1, keepdim=True).clamp_min(1e-8)
            ).sqrt()
            color = cells[..., 8:]
            relative = color - color.mean(2, keepdim=True)
            descriptors.append(
                torch.cat(
                    (
                        hist,
                        (color - 0.5).flatten(2) * 0.20,
                        relative.flatten(2) * 0.35,
                    ),
                    -1,
                )
            )
        local = torch.cat(descriptors, 1)
        if not auxiliary:
            return local

        color8 = rgb.reshape(-1, 3, 8, 4, 8, 4).mean((3, 5))
        hist8 = hog.reshape(-1, 8, 8, 4, 8, 4).mean((3, 5))
        auxiliary_features = torch.cat(
            (
                self._normalize((color8 - 0.5).flatten(1)) * 0.25,
                self._normalize(
                    (color8 - color8.mean((2, 3), keepdim=True)).flatten(1)
                ) * 0.20,
                self._normalize(hist8.clamp_min(0).sqrt().flatten(1)) * 0.15,
            ),
            1,
        )
        return local, auxiliary_features

    def _prepare_geometry(self):
        positions = []
        for cell in (2, 3, 4):
            axis = torch.arange(
                0, 33 - 4 * cell, 2, device=self.device
            ).float() + (4 * cell - 1) / 2.0
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            positions.append(torch.stack((yy.flatten(), xx.flatten()), 1))
        positions = torch.cat(positions)
        masks = [torch.ones(len(positions), device=self.device)]
        for iy in range(2):
            for ix in range(2):
                masks.append(
                    (
                        ((positions[:, 0] >= 16) == bool(iy))
                        & ((positions[:, 1] >= 16) == bool(ix))
                    ).float()
                )
        self.spatial_masks = torch.stack(masks)
        self.region_weights = torch.tensor(
            [1.0, 0.65, 0.65, 0.65, 0.65], device=self.device
        ).reshape(1, 5, 1)

    def _refresh_mixture(self):
        self.inv_variance = self.variances.reciprocal()
        self.mean_precision = self.means * self.inv_variance
        self.log_constants = self.mixture_weights.log() - 0.5 * (
            self.means.square() * self.inv_variance
            + self.variances.log()
        ).sum(1)
        self.inv_std = self.variances.rsqrt()
        self.inv_weight = self.mixture_weights.rsqrt().reshape(1, 1, -1, 1)

    def _responsibilities(self, x):
        return (
            x @ self.mean_precision.T
            - 0.5 * (x.square() @ self.inv_variance.T)
            + self.log_constants
        ).softmax(-1)

    def _fit_mixture(self, data, generator):
        count, dimension = data.shape
        k = min(self.components, count)
        self.components = k
        means = data[
            torch.randperm(count, generator=generator, device=self.device)[:k]
        ].clone()
        variance_floor = data.var(0, unbiased=False).clamp_min(1e-6) * 0.035
        squared_norm = data.square().sum(1, keepdim=True)

        for _ in range(20):
            distances = (
                squared_norm + means.square().sum(1)[None] - 2 * data @ means.T
            )
            labels = distances.argmin(1)
            counts = torch.bincount(labels, minlength=k).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, labels, data)
            replacements = torch.randint(
                count, (k,), generator=generator, device=self.device
            )
            means = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None],
                data[replacements],
            )

        labels = (
            squared_norm + means.square().sum(1)[None] - 2 * data @ means.T
        ).argmin(1)
        counts = torch.bincount(labels, minlength=k).float()
        sums = torch.zeros_like(means)
        sums2 = torch.zeros_like(means)
        sums.index_add_(0, labels, data)
        sums2.index_add_(0, labels, data.square())
        self.means = torch.where(
            (counts > 0)[:, None],
            sums / counts.clamp_min(1)[:, None],
            means,
        )
        self.variances = torch.maximum(
            sums2 / counts.clamp_min(1)[:, None] - self.means.square(),
            variance_floor,
        )
        self.mixture_weights = counts.clamp_min(1)
        self.mixture_weights /= self.mixture_weights.sum()

        for _ in range(30):
            self._refresh_mixture()
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, dimension), device=self.device)
            sums2 = torch.zeros_like(sums)
            for start in range(0, count, 16384):
                block = data[start:start + 16384]
                q = self._responsibilities(block)
                counts += q.sum(0)
                sums += q.T @ block
                sums2 += q.T @ block.square()
            mass = counts.clamp_min(1e-6)
            self.means = sums / mass[:, None]
            self.variances = torch.maximum(
                sums2 / mass[:, None] - self.means.square(), variance_floor
            )
            self.mixture_weights = counts.clamp_min(count * 1e-5)
            self.mixture_weights /= self.mixture_weights.sum()
        self._refresh_mixture()

    def _view_features(self, images):
        local, auxiliary = self._descriptors(images, auxiliary=True)
        projected = (local - self.pca_mean) @ self.projection
        q = self._responsibilities(projected)
        regional = q[:, None] * self.spatial_masks[None, :, :, None]
        mass = regional.sum(2)[..., None]
        first_moment = regional.transpose(-1, -2) @ projected[:, None]
        second_moment = (
            regional.transpose(-1, -2) @ projected.square()[:, None]
        )
        mean = self.means[None, None]
        first = (first_moment - mass * mean) * self.inv_std[None, None]
        second = (
            second_moment - 2 * mean * first_moment + mass * mean.square()
        ) * self.inv_variance[None, None] - mass
        first = first * self.inv_weight
        second = second * self.inv_weight / math.sqrt(2.0)
        fisher = torch.cat((first, second), -1).flatten(2)
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher = self._normalize(fisher) * self.region_weights
        fisher = self._normalize(fisher.flatten(1))
        return self._normalize(torch.cat((fisher, auxiliary), 1))

    def _features_gpu(self, images):
        batch = len(images)
        features = self._view_features(torch.cat((images, images.flip(2)), 0))
        return self._normalize((features[:batch] + features[batch:]) * 0.5)

    def _features(self, images):
        tensor = torch.as_tensor(
            np.ascontiguousarray(images), dtype=torch.uint8, device=self.device
        )
        return self._features_gpu(tensor)

    @staticmethod
    def _solve(gram, rhs, regularization):
        matrix = (gram + gram.T) * 0.5
        matrix.diagonal().add_(float(regularization))
        factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, factor)

    @staticmethod
    def _quality(scores, labels, targets):
        accuracy = (scores.argmax(1) == labels).float().mean().item()
        loss = (scores - targets).square().mean().item()
        return accuracy, -loss

    def _fit_heads(self, features, targets, labels, nv, rng):
        n, width = features.shape
        nt = n - nv
        train = features[nv:]
        train_targets = targets[nv:]
        mean = train.mean(0)
        prior = train_targets.mean(0)
        gram = train.T @ train - nt * torch.outer(mean, mean)
        rhs = train.T @ train_targets - nt * mean[:, None] * prior[None]
        scale = max(nt / 36000.0, 0.02)
        candidates = (
            [0.5 * scale, 2 * scale, 8 * scale, 0.1 * scale, 32 * scale]
            if self.ridge is None else [max(float(self.ridge), 1e-5)]
        )
        if not nv:
            candidates = candidates[:1]

        best_quality = (-1.0, -float("inf"))
        best_regularization = candidates[0]
        linear_validation = None
        for regularization in candidates:
            weights = self._solve(gram, rhs, regularization)
            bias = prior - mean @ weights
            if nv:
                scores = features[:nv] @ weights + bias
                quality = self._quality(scores, labels[:nv], targets[:nv])
            else:
                scores = None
                quality = (0.0, 0.0)
            if quality > best_quality:
                best_quality = quality
                best_regularization = regularization
                linear_validation = scores
            del weights
            if time.monotonic() - self.started > 2700:
                break

        full_mean = features.mean(0)
        full_prior = targets.mean(0)
        if nv:
            validation = features[:nv]
            gram += validation.T @ validation
        gram += nt * torch.outer(mean, mean)
        gram -= n * torch.outer(full_mean, full_mean)
        rhs = features.T @ targets - n * full_mean[:, None] * full_prior[None]
        final_regularization = best_regularization * n / nt
        self.weights = self._solve(gram, rhs, final_regularization)
        self.bias = full_prior - full_mean @ self.weights
        self.selected_ridge = float(final_regularization)
        self.validation_accuracy = best_quality[0]
        self.kernel_mix = 0.0
        del gram, rhs, train, train_targets

        if not nv or nt < 64 or time.monotonic() - self.started > 3100:
            return

        landmark_count = min(2048, nt)
        landmark_indices = rng.choice(
            np.arange(nv, n), size=landmark_count, replace=False
        )
        anchors = features[
            torch.as_tensor(landmark_indices, device=self.device)
        ].clone()
        similarities = torch.empty(
            (n, landmark_count), device=self.device
        )
        for start in range(0, n, 1024):
            similarities[start:start + 1024] = features[start:start + 1024] @ anchors.T
        distances = (2.0 - 2.0 * similarities).clamp_min_(0)
        del similarities
        anchor_distances = (2.0 - 2.0 * (anchors @ anchors.T)).clamp_min_(0)
        anchor_distances.diagonal().zero_()
        median_distance = float(
            anchor_distances.flatten()[::max(1, landmark_count // 4)].median()
            .clamp_min(0.05).item()
        )

        best_kernel = None
        for multiplier in (1.0, 0.5, 2.0):
            if time.monotonic() - self.started > 3400:
                break
            gamma = 1.0 / (median_distance * multiplier)
            kernel_mm = torch.exp(-gamma * anchor_distances)
            eigenvalues, eigenvectors = torch.linalg.eigh(
                ((kernel_mm + kernel_mm.T) * 0.5).double()
            )
            transform = (
                eigenvectors.float()
                * eigenvalues.float().clamp_min(1e-5).rsqrt()[None]
            )
            del kernel_mm, eigenvalues, eigenvectors
            z = torch.empty((n, landmark_count), device=self.device)
            for start in range(0, n, 2048):
                z[start:start + 2048] = (
                    torch.exp(-gamma * distances[start:start + 2048]) @ transform
                )

            z_mean = z[nv:].mean(0)
            z_gram = z[nv:].T @ z[nv:] - nt * torch.outer(z_mean, z_mean)
            z_rhs = z[nv:].T @ targets[nv:] - nt * z_mean[:, None] * prior[None]
            for regularization in (0.1 * scale, 1.0 * scale, 10.0 * scale):
                kernel_weights = self._solve(z_gram, z_rhs, regularization)
                kernel_scores = (z[:nv] - z_mean) @ kernel_weights + prior
                for mixing in (0.25, 0.5, 0.75, 1.0):
                    scores = (
                        (1.0 - mixing) * linear_validation + mixing * kernel_scores
                    )
                    quality = self._quality(scores, labels[:nv], targets[:nv])
                    if quality > best_quality:
                        best_quality = quality
                        best_kernel = (
                            z, transform, gamma, regularization, mixing
                        )
                del kernel_weights
            del z_gram, z_rhs, z

        del distances, anchor_distances
        if best_kernel is None:
            return

        z, transform, gamma, regularization, mixing = best_kernel
        z_mean = z.mean(0)
        gram = z.T @ z - n * torch.outer(z_mean, z_mean)
        rhs = z.T @ targets - n * z_mean[:, None] * full_prior[None]
        kernel_weights = self._solve(gram, rhs, regularization * n / nt)
        self.anchors = anchors
        self.kernel_gamma = gamma
        self.kernel_coefficients = transform @ kernel_weights
        self.kernel_bias = full_prior - z_mean @ kernel_weights
        self.kernel_mix = mixing
        self.validation_accuracy = best_quality[0]

    def _scores_gpu(self, images):
        features = self._features_gpu(images)
        scores = features @ self.weights + self.bias
        if self.kernel_mix:
            distances = (2.0 - 2.0 * (features @ self.anchors.T)).clamp_min(0)
            kernel_scores = (
                torch.exp(-self.kernel_gamma * distances)
                @ self.kernel_coefficients
                + self.kernel_bias
            )
            scores = (
                scores * (1.0 - self.kernel_mix)
                + kernel_scores * self.kernel_mix
            )
        return scores

    def _prepare_single_image_graph(self):
        self.graph = None
        if self.device.type != "cuda":
            return
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores_gpu(self.graph_input).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.graph_output = self._scores_gpu(self.graph_input).argmax(1)
        self.host_input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.host_input_numpy = self.host_input.numpy()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self.started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True

        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        if len(labels) == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(images) != len(labels):
            raise ValueError("Image and label counts do not match.")

        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.cache = OrderedDict()
        self.graph = None
        self.constant_label = self.classes[0] if len(self.classes) == 1 else None
        if self.constant_label is not None:
            self.fit_seconds = time.monotonic() - self.started
            return self

        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self._prepare_geometry()
        sample_indices = rng.permutation(len(images))[:min(len(images), 2000)]
        samples = []
        for start in range(0, len(sample_indices), 32):
            batch = torch.as_tensor(
                np.ascontiguousarray(images[sample_indices[start:start + 32]]),
                dtype=torch.uint8, device=self.device,
            )
            local = self._descriptors(batch)
            indices = torch.randint(
                local.shape[1], (len(batch), 96),
                generator=generator, device=self.device,
            )
            samples.append(
                local.gather(
                    1, indices[..., None].expand(-1, -1, local.shape[-1])
                ).reshape(-1, local.shape[-1])
            )
        data = torch.cat(samples)
        del samples, local, batch
        self.pca_mean = data.mean(0)
        data -= self.pca_mean
        covariance = (data.T @ data).double() / max(len(data) - 1, 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimension = min(self.dims, data.shape[1], len(data))
        self.dims = dimension
        eigenvalues = eigenvalues[-dimension:].flip(0).float()
        eigenvectors = eigenvectors[:, -dimension:].flip(1).float()
        floor = eigenvalues[0].clamp_min(1e-8) * 1e-4
        self.projection = eigenvectors * eigenvalues.clamp_min(floor).pow(-0.25)
        projected = data @ self.projection
        del data, covariance, eigenvalues, eigenvectors
        self._fit_mixture(projected, generator)
        del projected

        validation_indices = []
        training_indices = []
        for cls in range(len(self.classes)):
            indices = np.flatnonzero(encoded == cls)
            rng.shuffle(indices)
            nv = max(1, round(0.1 * len(indices))) if len(indices) > 1 else 0
            validation_indices.extend(indices[:nv])
            training_indices.extend(indices[nv:])
        validation_indices = np.asarray(validation_indices, dtype=np.int64)
        training_indices = np.asarray(training_indices, dtype=np.int64)
        rng.shuffle(validation_indices)
        rng.shuffle(training_indices)
        order = np.concatenate((validation_indices, training_indices))
        n = len(order)
        nv = len(validation_indices)
        label_tensor = torch.as_tensor(
            encoded[order], dtype=torch.long, device=self.device
        )
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, label_tensor[:, None], 1.0)

        probe = self._features(images[order[:1]])
        width = probe.shape[1]
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            free_memory, total_memory = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, int(total_memory * 0.1))
            estimated = 4 * n * width + 20 * width * width + 2 * 1024**3
            if free_memory - reserve < estimated:
                raise RuntimeError(
                    "Insufficient GPU memory with the required memory reserve."
                )
        features = torch.empty((n, width), device=self.device)
        features[0] = probe[0]
        del probe
        for start in range(1, n, 48):
            stop = min(start + 48, n)
            features[start:stop] = self._features(images[order[start:stop]])

        self._fit_heads(features, targets, label_tensor, nv, rng)
        del features, targets, label_tensor
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._prepare_single_image_graph()
        self.fit_seconds = time.monotonic() - self.started
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant_label is not None:
            return np.full(
                len(images), self.constant_label, dtype=self.classes.dtype
            )

        results = np.empty(len(images), dtype=self.classes.dtype)
        for i, image in enumerate(images):
            key = image.tobytes()
            if key in self.cache:
                results[i] = self.cache[key]
                self.cache.move_to_end(key)
                continue

            if self.graph is not None:
                np.copyto(self.host_input_numpy[0], image)
                self.graph_input.copy_(self.host_input, non_blocking=True)
                self.graph.replay()
                index = int(self.graph_output.item())
            else:
                tensor = torch.as_tensor(
                    np.ascontiguousarray(image[None]),
                    dtype=torch.uint8, device=self.device,
                )
                index = int(self._scores_gpu(tensor).argmax(1).item())

            result = self.classes[index]
            results[i] = result
            self.cache[key] = result
            if len(self.cache) > 4096:
                self.cache.popitem(last=False)
        return results
