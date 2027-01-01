import math
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=32, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _tensor_images(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).float().div_(255.0)

    def _pool(self, x, size):
        b, h, w, c = x.shape
        return x.reshape(
            b, h // size, size, w // size, size, c
        ).mean(dim=(2, 4))

    def _descriptors(self, rgb):
        gray = (
            0.299 * rgb[..., 0]
            + 0.587 * rgb[..., 1]
            + 0.114 * rgb[..., 2]
        )
        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = 0.5 * (gray[:, :, 2:] - gray[:, :, :-2])
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = 0.5 * (gray[:, 2:] - gray[:, :-2])
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = torch.sqrt(dx.square() + dy.square())
        angle = torch.atan2(dy, dx) * (4.0 / math.pi)
        lower = torch.floor(angle)
        fraction = angle - lower
        lower = lower.long().remainder_(8)

        hist = torch.zeros(
            (*gray.shape, 8), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(
            -1, lower.unsqueeze(-1),
            (magnitude * (1.0 - fraction)).unsqueeze(-1)
        )
        hist.scatter_add_(
            -1, ((lower + 1) % 8).unsqueeze(-1),
            (magnitude * fraction).unsqueeze(-1)
        )

        descriptors = []
        for size in (2, 4):
            cells = self._pool(hist, size)
            colors = self._pool(rgb, size)
            b = rgb.shape[0]

            h = cells.unfold(1, 4, 1).unfold(2, 4, 1)
            h = h.permute(0, 1, 2, 4, 5, 3).reshape(b, -1, 128)
            strength = h.sum(dim=-1, keepdim=True)

            h = h / h.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-7)
            h = h.clamp_max(0.2)
            h = torch.sqrt(
                h / h.sum(-1, keepdim=True).clamp_min(1e-7)
            )

            c = colors.unfold(1, 4, 1).unfold(2, 4, 1)
            c = c.permute(0, 1, 2, 4, 5, 3).reshape(b, -1, 48)
            c = (c - 0.5) * 0.35
            contrast = torch.log1p(strength * 4.0) * 0.12
            descriptors.append(torch.cat((h, c, contrast), dim=-1))

        return torch.cat(descriptors, dim=1)

    def _make_regions(self):
        regions = []
        for cell_size in (2, 4):
            grid = 32 // cell_size - 3
            coordinate = (
                torch.arange(grid, device=self.device).float() + 2.0
            ) * (cell_size / 32.0)
            side = ((coordinate - 0.25) * 2.0).clamp(0.0, 1.0)
            yy, xx = torch.meshgrid(side, side, indexing="ij")
            r = torch.stack((
                torch.ones_like(xx),
                (1.0 - yy) * (1.0 - xx),
                (1.0 - yy) * xx,
                yy * (1.0 - xx),
                yy * xx,
            ), dim=0).reshape(5, -1)
            r = r / r.sum(dim=1, keepdim=True)
            regions.append(r * 0.5)
        self.regions = torch.cat(regions, dim=1)

    def _project(self, descriptors):
        return (
            (descriptors - self.pca_mean) @ self.pca_matrix
        ).clamp_(-6.0, 6.0)

    def _refresh_gmm(self):
        self.inverse_variances = self.variances.reciprocal()
        self.scaled_means = self.means * self.inverse_variances
        self.gmm_bias = (
            self.mixture_weights.log()
            - 0.5 * self.variances.log().sum(dim=1)
            - 0.5 * (self.means * self.scaled_means).sum(dim=1)
        )

    def _responsibilities(self, x):
        logits = (
            x @ self.scaled_means.T
            - 0.5 * (x.square() @ self.inverse_variances.T)
            + self.gmm_bias
        )
        return torch.softmax(logits, dim=-1)

    def _fit_dictionary(self, local):
        self.pca_mean = local.mean(dim=0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, local.shape[1])
        values = values[-dimensions:].clamp_min(1e-5)
        self.pca_matrix = vectors[:, -dimensions:] / values.sqrt()
        x = self._project(local)
        del centered, covariance, local

        n, d = x.shape
        k = min(self.components, n)
        centers = torch.empty((k, d), device=self.device)
        first = int(self.rng.integers(n))
        centers[0] = x[first]
        closest = (x - centers[0]).square().sum(dim=1)
        for j in range(1, k):
            probabilities = closest.clamp_min(1e-12)
            index = torch.multinomial(
                probabilities, 1, generator=self.generator
            )
            centers[j] = x[index[0]]
            distance = (x - centers[j]).square().sum(dim=1)
            closest = torch.minimum(closest, distance)

        x_squared = x.square().sum(dim=1, keepdim=True)
        for _ in range(18):
            distance = (
                x_squared + centers.square().sum(dim=1)[None]
                - 2.0 * x @ centers.T
            )
            assignment = distance.argmin(dim=1)
            counts = torch.bincount(assignment, minlength=k).float()
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignment, x)
            updated = sums / counts.clamp_min(1.0)[:, None]
            empty = counts == 0
            updated[empty] = centers[empty]
            centers = updated

        self.means = centers
        self.variances = torch.ones_like(centers)
        self.mixture_weights = torch.full(
            (k,), 1.0 / k, device=self.device
        )
        previous = None

        for iteration in range(40):
            self._refresh_gmm()
            counts = torch.zeros(k, device=self.device)
            first_moments = torch.zeros_like(centers)
            second_moments = torch.zeros_like(centers)
            likelihood = torch.zeros((), device=self.device)

            for start in range(0, n, 16384):
                z = x[start:start + 16384]
                logits = (
                    z @ self.scaled_means.T
                    - 0.5 * z.square() @ self.inverse_variances.T
                    + self.gmm_bias
                )
                log_normalizer = torch.logsumexp(logits, dim=1)
                q = torch.exp(logits - log_normalizer[:, None])
                counts += q.sum(dim=0)
                first_moments.addmm_(q.T, z)
                second_moments.addmm_(q.T, z.square())
                likelihood += log_normalizer.sum()

            denominator = counts.clamp_min(1e-6)[:, None]
            new_means = first_moments / denominator
            new_variances = (
                second_moments / denominator - new_means.square()
            ).clamp_min_(0.04)
            alive = counts > 1.0
            self.means = torch.where(
                alive[:, None], new_means, self.means
            )
            self.variances = torch.where(
                alive[:, None], new_variances, self.variances
            )
            self.mixture_weights = counts.clamp_min(1.0)
            self.mixture_weights /= self.mixture_weights.sum()

            current = float(likelihood) / n
            if iteration >= 12 and previous is not None:
                if abs(current - previous) < 1e-4:
                    break
            previous = current

        self._refresh_gmm()
        self.sqrt_variances = self.variances.sqrt()
        self.sqrt_weights = self.mixture_weights.sqrt()
        self._make_regions()

    def _encode_rgb(self, rgb):
        descriptors = self._project(self._descriptors(rgb))
        b, length, dimension = descriptors.shape
        q = self._responsibilities(
            descriptors.reshape(-1, dimension)
        ).reshape(b, length, -1)

        squared = descriptors.square()
        parts = []
        for region in self.regions:
            weighted = q * region[None, :, None]
            occupancy = weighted.sum(dim=1)[..., None]
            first = torch.bmm(weighted.transpose(1, 2), descriptors)
            second = torch.bmm(weighted.transpose(1, 2), squared)

            first_residual = (
                (first - occupancy * self.means)
                / self.sqrt_variances
                / self.sqrt_weights[None, :, None]
            )
            second_residual = (
                (
                    second - 2.0 * self.means * first
                    + occupancy * self.means.square()
                ) / self.variances - occupancy
            ) / (math.sqrt(2.0) * self.sqrt_weights[None, :, None])

            vector = torch.cat(
                (first_residual, second_residual), dim=-1
            ).flatten(1)
            vector = vector.sign() * vector.abs().sqrt()
            vector = vector / vector.norm(
                dim=1, keepdim=True
            ).clamp_min(1e-8)
            parts.append(vector * (1.0 / math.sqrt(5.0)))

        color = (
            self._pool(rgb, 4).flatten(1) - 0.5
        ) * (2.0 / math.sqrt(192.0))
        fourier = torch.cos(
            color @ self.color_projection + self.color_phase
        ) * (0.6 * math.sqrt(2.0 / self.fourier_dimensions))
        parts.extend((color * 0.7, fourier))
        return torch.cat(parts, dim=1)

    def _augment(self, rgb):
        b = len(rgb)
        flip = torch.as_tensor(
            self.rng.random(b) < 0.5, device=self.device
        )
        rgb = torch.where(
            flip[:, None, None, None], rgb.flip(2), rgb
        )
        offsets = torch.as_tensor(
            self.rng.integers(-2, 3, size=(b, 2)),
            device=self.device,
            dtype=torch.long,
        )
        coordinates = torch.arange(32, device=self.device)
        rows = (coordinates[None] + offsets[:, :1]).clamp(0, 31)
        columns = (coordinates[None] + offsets[:, 1:]).clamp(0, 31)
        batches = torch.arange(b, device=self.device)[:, None, None]
        return rgb[
            batches, rows[:, :, None], columns[:, None, :]
        ]

    def _accumulate(self, features, indices, gram, rhs, total):
        for start in range(0, len(indices), 1024):
            selected = indices[start:start + 1024]
            f = features.index_select(0, selected).float()
            targets = self.training_targets.index_select(
                0, selected.remainder(self.training_count)
            )
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, targets)
            total += f.sum(dim=0)

    def _solve(self, gram, rhs, total, target_total, count, regularization):
        mean = total / count
        target_mean = target_total / count
        centered = gram.clone()
        centered.addr_(total, total, alpha=-1.0 / count)
        centered.diagonal().add_(regularization)
        factor, info = torch.linalg.cholesky_ex(centered)
        if int(info.item()) != 0:
            raise RuntimeError(
                "Ridge covariance was not positive definite."
            )
        del centered
        centered_rhs = rhs - total[:, None] * target_mean[None]
        weights = torch.cholesky_solve(centered_rhs, factor)
        intercept = target_mean - mean @ weights
        return weights, intercept

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        if self.device.type == "cuda":
            properties = torch.cuda.get_device_properties(self.device)
            reserve = 4 * 1024 ** 3
            fraction = (properties.total_memory - reserve) / properties.total_memory
            if fraction <= 0:
                raise RuntimeError("Insufficient GPU memory.")
            torch.cuda.set_per_process_memory_fraction(
                min(fraction, 1.0), self.device
            )

        self.rng = np.random.default_rng(int(seed))
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded_labels = np.unique(
            labels, return_inverse=True
        )
        self.training_count = n = len(labels)
        if n == 0:
            raise ValueError("Training data must not be empty.")

        sample = self.rng.permutation(n)[:min(n, 1024)]
        local_blocks = []
        for start in range(0, len(sample), 64):
            rgb = self._tensor_images(
                X_train[sample[start:start + 64]]
            )
            local_blocks.append(self._descriptors(rgb).flatten(0, 1))
        local = torch.cat(local_blocks, dim=0)
        del local_blocks
        if len(local) > 98304:
            selected = torch.randperm(
                len(local), device=self.device, generator=self.generator
            )[:98304]
            local = local[selected]
        self._fit_dictionary(local)
        del local

        self.fourier_dimensions = 768
        self.color_projection = torch.randn(
            (192, self.fourier_dimensions),
            device=self.device, generator=self.generator
        )
        self.color_projection[:, :384] *= 1.5
        self.color_projection[:, 384:] *= 3.0
        self.color_phase = torch.rand(
            self.fourier_dimensions,
            device=self.device, generator=self.generator
        ) * (2.0 * math.pi)

        first_features = self._encode_rgb(
            self._tensor_images(X_train[:1])
        )
        dimension = first_features.shape[1]
        del first_features

        views = 3
        storage_dtype = (
            torch.float16 if self.device.type == "cuda"
            else torch.float32
        )
        features = torch.empty(
            (views * n, dimension),
            device=self.device, dtype=storage_dtype
        )
        for start in range(0, n, 64):
            end = min(start + 64, n)
            rgb = self._tensor_images(X_train[start:end])
            features[start:end] = self._encode_rgb(rgb)
            features[n + start:n + end] = self._encode_rgb(rgb.flip(2))
            features[2 * n + start:2 * n + end] = self._encode_rgb(
                self._augment(rgb)
            )

        validation_parts = []
        for class_index in range(len(self.classes)):
            members = np.flatnonzero(encoded_labels == class_index)
            self.rng.shuffle(members)
            amount = min(
                max(1, int(round(len(members) * 0.1))),
                max(0, len(members) - 1)
            )
            validation_parts.append(members[:amount])
        validation = np.concatenate(validation_parts).astype(np.int64)
        mask = np.ones(n, dtype=bool)
        mask[validation] = False
        training = np.flatnonzero(mask)

        train_indices = torch.as_tensor(
            np.concatenate([training + v * n for v in range(views)]),
            device=self.device, dtype=torch.long
        )
        validation_indices = torch.as_tensor(
            validation, device=self.device, dtype=torch.long
        )
        self.training_targets = torch.zeros(
            (n, len(self.classes)), device=self.device
        )
        label_tensor = torch.as_tensor(
            encoded_labels, device=self.device, dtype=torch.long
        )
        self.training_targets.scatter_(1, label_tensor[:, None], 1.0)

        gram = torch.zeros(
            (dimension, dimension), device=self.device
        )
        rhs = torch.zeros(
            (dimension, len(self.classes)), device=self.device
        )
        total = torch.zeros(dimension, device=self.device)
        self._accumulate(
            features, train_indices, gram, rhs, total
        )
        training_base = torch.as_tensor(
            training, device=self.device, dtype=torch.long
        )
        target_total = (
            self.training_targets.index_select(0, training_base).sum(0)
            * views
        )
        train_count = len(training) * views

        best_regularization = max(self.ridge, 1e-3)
        best_key = None
        if len(validation):
            validation_features = (
                features.index_select(0, validation_indices).float()
                + features.index_select(0, validation_indices + n).float()
            ) * 0.5
            validation_labels = label_tensor[validation_indices]
            validation_targets = self.training_targets[validation_indices]

            for multiplier in (0.1, 1.0, 10.0, 100.0):
                regularization = max(self.ridge * multiplier, 1e-3)
                weights, intercept = self._solve(
                    gram, rhs, total, target_total,
                    train_count, regularization
                )
                scores = validation_features @ weights + intercept
                accuracy = float(
                    (scores.argmax(1) == validation_labels).float().mean()
                )
                error = float(
                    (scores - validation_targets).square().mean()
                )
                key = (accuracy, -error)
                if best_key is None or key > best_key:
                    best_key = key
                    best_regularization = regularization
                del weights, intercept, scores

            del validation_features, validation_targets
            all_validation_indices = torch.cat([
                validation_indices + v * n for v in range(views)
            ])
            self._accumulate(
                features, all_validation_indices, gram, rhs, total
            )

        del features, train_indices
        target_total = self.training_targets.sum(0) * views
        full_count = n * views
        final_regularization = (
            best_regularization * full_count / max(train_count, 1)
        )
        self.weights, self.intercept = self._solve(
            gram, rhs, total, target_total,
            full_count, final_regularization
        )
        self.selected_ridge = final_regularization
        del gram, rhs, total, self.training_targets
        self.cache = OrderedDict()
        self.cache_capacity = 2048

        if self.device.type == "cuda":
            warmup = self._encode_rgb(
                self._tensor_images(X_train[:1])
            )
            (warmup @ self.weights + self.intercept).cpu()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        result = np.empty(len(images), dtype=self.classes.dtype)
        pending = OrderedDict()

        for index, image in enumerate(images):
            key = image.tobytes()
            if key in self.cache:
                result[index] = self.cache[key]
                self.cache.move_to_end(key)
            elif key in pending:
                pending[key].append(index)
            else:
                pending[key] = [index]

        keys = list(pending)
        for start in range(0, len(keys), 32):
            batch_keys = keys[start:start + 32]
            indices = [pending[key][0] for key in batch_keys]
            rgb = self._tensor_images(images[indices])
            paired = torch.cat((rgb, rgb.flip(2)), dim=0)
            features = self._encode_rgb(paired)
            count = len(indices)
            averaged = (features[:count] + features[count:]) * 0.5
            scores = averaged @ self.weights + self.intercept
            predictions = self.classes[
                scores.argmax(dim=1).cpu().numpy()
            ]
            for key, prediction in zip(batch_keys, predictions):
                for index in pending[key]:
                    result[index] = prediction
                self.cache[key] = prediction
                self.cache.move_to_end(key)
                if len(self.cache) > self.cache_capacity:
                    self.cache.popitem(last=False)

        return result
