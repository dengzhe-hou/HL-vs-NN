import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=32, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self._cache = OrderedDict()

    def _prepare_geometry(self):
        device = self.device
        self.geometry = []
        locations = []

        for cell in (4, 6, 8):
            starts = torch.arange(0, 33 - 2 * cell, 4, device=device)
            yy, xx = torch.meshgrid(starts, starts, indexing="ij")
            yy = yy.reshape(-1)
            xx = xx.reshape(-1)
            rectangles = []
            for oy, ox in ((0, 0), (0, cell), (cell, 0), (cell, cell)):
                y0 = yy + oy
                x0 = xx + ox
                rectangles.append((
                    y0 * 33 + x0,
                    (y0 + cell) * 33 + x0,
                    y0 * 33 + x0 + cell,
                    (y0 + cell) * 33 + x0 + cell,
                ))
            self.geometry.append((cell, rectangles))
            locations.append(torch.stack((yy + cell, xx + cell), dim=1))

        locations = torch.cat(locations, dim=0)
        regions = [torch.ones(len(locations), device=device)]
        for bottom, right in ((False, False), (False, True),
                              (True, False), (True, True)):
            membership = (
                ((locations[:, 0] >= 16) == bottom)
                & ((locations[:, 1] >= 16) == right)
            )
            regions.append(membership.float())
        self.regions = torch.stack(regions, dim=0)
        self.regions /= self.regions.sum(dim=1, keepdim=True)

    def _pixels(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _descriptors(self, rgb):
        gray = (
            rgb[:, 0] * 0.299
            + rgb[:, 1] * 0.587
            + rgb[:, 2] * 0.114
        )
        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
        gx[:, :, 1:-1] = (gray[:, :, 2:] - gray[:, :, :-2]) * 0.5
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = torch.sqrt(gx.square() + gy.square() + 1e-12)
        orientation = torch.remainder(torch.atan2(gy, gx), math.pi)
        orientation *= 8.0 / math.pi
        lower = orientation.floor().long()
        fraction = orientation - lower
        hog = torch.zeros(
            (len(rgb), 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hog.scatter_add_(
            1, (lower % 8).unsqueeze(1),
            (magnitude * (1.0 - fraction)).unsqueeze(1)
        )
        hog.scatter_add_(
            1, ((lower + 1) % 8).unsqueeze(1),
            (magnitude * fraction).unsqueeze(1)
        )

        maps = torch.cat((hog, rgb, rgb.square()), dim=1)
        integral = torch.zeros(
            (len(rgb), 14, 33, 33), device=self.device
        )
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        integral = integral.flatten(2)

        output = []
        for cell, rectangles in self.geometry:
            cells = []
            for a, b, c, d in rectangles:
                pooled = (
                    integral[:, :, d] - integral[:, :, b]
                    - integral[:, :, c] + integral[:, :, a]
                ) / float(cell * cell)
                cells.append(pooled.transpose(1, 2))
            cells = torch.stack(cells, dim=2)
            h = cells[..., :8].flatten(2)
            h = h / torch.sqrt(h.square().sum(2, keepdim=True) + 1e-8)
            h = h.clamp(max=0.2)
            h = h / torch.sqrt(h.square().sum(2, keepdim=True) + 1e-8)
            h = torch.sqrt(h.clamp_min(0) + 1e-8)

            color = cells[..., 8:11]
            std = torch.sqrt(
                (cells[..., 11:14] - color.square()).clamp_min(0) + 1e-5
            )
            output.append(torch.cat((
                h,
                (color - 0.5).flatten(2) * 2.0,
                std.flatten(2) * 2.0,
            ), dim=2))
        return torch.cat(output, dim=1)

    def _project(self, descriptors):
        return (descriptors - self.pca_mean) @ self.pca_projection

    def _refresh_gmm(self):
        self.inverse_variances = self.variances.reciprocal()
        self.mean_inverse_variances = self.means * self.inverse_variances
        self.log_constants = (
            self.mixture_weights.log()
            - 0.5 * self.variances.log().sum(1)
            - 0.5 * (self.means.square() * self.inverse_variances).sum(1)
        )
        self.sqrt_variances = self.variances.sqrt()
        self.sqrt_weights = self.mixture_weights.sqrt()

    def _responsibilities(self, x):
        logits = (
            x @ self.mean_inverse_variances.T
            - 0.5 * (x.square() @ self.inverse_variances.T)
            + self.log_constants
        )
        return torch.softmax(logits, dim=-1)

    def _fit_dictionary(self, X, rng):
        count = min(len(X), 2200)
        indices = rng.choice(len(X), count, replace=False)
        samples = []
        for start in range(0, count, 64):
            rgb = self._pixels(X[indices[start:start + 64]])
            local = self._descriptors(rgb).reshape(-1, 56)
            take = min(len(local), 3600)
            selected = torch.randperm(
                len(local), device=self.device, generator=self.generator
            )[:take]
            samples.append(local[selected])

        samples = torch.cat(samples, dim=0)
        if len(samples) > 110000:
            selected = torch.randperm(
                len(samples), device=self.device, generator=self.generator
            )[:110000]
            samples = samples[selected]

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.dims = min(self.dims, samples.shape[1])
        eigenvalues = eigenvalues[-self.dims:].clamp_min(1e-5)
        self.pca_projection = (
            eigenvectors[:, -self.dims:] / eigenvalues.sqrt()
        )
        local = self._project(samples).contiguous()
        del samples, centered

        k = min(self.components, len(local))
        self.components = k
        selected = torch.randperm(
            len(local), device=self.device, generator=self.generator
        )[:k]
        means = local[selected].clone()
        local_squared = local.square().sum(1, keepdim=True)

        for _ in range(15):
            distances = (
                local_squared + means.square().sum(1)[None]
                - 2.0 * (local @ means.T)
            )
            labels = distances.argmin(1)
            sums = torch.zeros_like(means)
            sums.index_add_(0, labels, local)
            counts = torch.bincount(labels, minlength=k).float()
            means = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None],
                means,
            )

        self.means = means
        self.variances = torch.ones_like(means)
        self.mixture_weights = torch.full(
            (k,), 1.0 / k, device=self.device
        )

        for iteration in range(32):
            self._refresh_gmm()
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(means)
            squares = torch.zeros_like(means)
            for start in range(0, len(local), 16384):
                x = local[start:start + 16384]
                q = self._responsibilities(x)
                counts += q.sum(0)
                sums += q.T @ x
                squares += q.T @ x.square()

            safe_counts = counts.clamp_min(1.0)
            updated_means = sums / safe_counts[:, None]
            updated_variances = (
                squares / safe_counts[:, None] - updated_means.square()
            ).clamp_min(0.045)
            active = counts > 1
            self.means = torch.where(
                active[:, None], updated_means, self.means
            )
            self.variances = torch.where(
                active[:, None], updated_variances, self.variances
            )
            self.mixture_weights = counts.clamp_min(1)
            self.mixture_weights /= self.mixture_weights.sum()

        self._refresh_gmm()

    def _encode_orientation(self, rgb):
        x = self._project(self._descriptors(rgb))
        q = self._responsibilities(x)
        weighted_q = q[:, None] * self.regions[None, :, :, None]
        count = weighted_q.sum(2)
        first_moment = torch.einsum("brlk,bld->brkd", weighted_q, x)
        second_moment = torch.einsum(
            "brlk,bld->brkd", weighted_q, x.square()
        )

        first = (
            first_moment - count[..., None] * self.means
        ) / (self.sqrt_variances * self.sqrt_weights[:, None])
        second = (
            second_moment
            - 2.0 * first_moment * self.means
            + count[..., None] * self.means.square()
        ) * self.inverse_variances
        second = (
            second - count[..., None]
        ) / (math.sqrt(2.0) * self.sqrt_weights[:, None])

        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = fv.sign() * torch.sqrt(fv.abs() + 1e-12)
        fv /= torch.sqrt(fv.square().sum(2, keepdim=True) + 1e-12)
        fv = fv.flatten(1) / math.sqrt(5.0)

        color_features = []
        for grid in (4, 8):
            cell = 32 // grid
            pooled = rgb.reshape(
                len(rgb), 3, grid, cell, grid, cell
            ).mean((3, 5))
            color_features.append((pooled - 0.5).flatten(1))
        color = torch.cat(color_features, dim=1)
        color *= 2.0 / math.sqrt(color.shape[1])
        features = torch.cat((fv, color), dim=1)
        return features / torch.sqrt(
            features.square().sum(1, keepdim=True) + 1e-12
        )

    def _encode(self, images):
        rgb = self._pixels(images)
        paired = torch.cat((rgb, rgb.flip(3)), dim=0)
        features = self._encode_orientation(paired)
        features = (features[:len(rgb)] + features[len(rgb):]) * 0.5
        return features / torch.sqrt(
            features.square().sum(1, keepdim=True) + 1e-12
        )

    def _solve(self, matrix, rhs):
        matrix = (matrix + matrix.T) * 0.5
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) == 0:
            return torch.cholesky_solve(rhs, factor)

        if not bool(torch.isfinite(matrix).all().item()):
            raise ValueError("Ridge system contains non-finite matrix entries.")

        scale = matrix.diagonal().abs().mean().clamp_min(1)
        jitter = scale * 1e-4
        previous_jitter = 0.0
        for _ in range(8):
            matrix.diagonal().add_(jitter - previous_jitter)
            del factor
            factor, info = torch.linalg.cholesky_ex(matrix)
            if int(info.item()) == 0:
                return torch.cholesky_solve(rhs, factor)
            previous_jitter = jitter
            jitter = jitter * 10.0

        raise RuntimeError(
            "Ridge Cholesky factorization failed after adaptive diagonal loading."
        )

    def _kernel(self, features):
        similarity = features @ self.anchors.T
        distance = (
            features.square().sum(1, keepdim=True)
            + self.anchor_norms[None] - 2.0 * similarity
        ).clamp_min_(0)
        base = torch.exp(-distance * self.kernel_gamma)
        return 0.5 * base + 0.5 * base.square() + 0.2 * similarity

    def _accuracy(self, scores, labels):
        return float((scores.argmax(1) == labels).float().mean().item())

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.85)
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.classes, encoded_labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self._cache.clear()
        self.kernel_beta = None
        self.kernel_blend = 0.0

        n = len(encoded_labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(self.classes) == 1:
            self.constant_label = self.classes[0]
            return self
        self.constant_label = None

        X_train = np.asarray(X_train)
        self._prepare_geometry()
        self._fit_dictionary(X_train, rng)

        first = self._encode(X_train[:min(96, n)])
        dimension = first.shape[1]
        features = torch.empty(
            (n, dimension), device=self.device, dtype=torch.float32
        )
        features[:len(first)] = first
        for start in range(len(first), n, 96):
            features[start:start + 96] = self._encode(
                X_train[start:start + 96]
            )
        del first

        labels = torch.as_tensor(
            encoded_labels, device=self.device, dtype=torch.long
        )
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device
        )
        targets.scatter_(1, labels[:, None], 1.0)

        validation_indices = []
        for class_index in range(len(self.classes)):
            members = np.flatnonzero(encoded_labels == class_index)
            rng.shuffle(members)
            count = min(max(1, len(members) // 10), 400)
            if len(members) > 1:
                validation_indices.extend(members[:count].tolist())
        if not validation_indices:
            validation_indices = [0]
        validation_indices = torch.as_tensor(
            validation_indices, device=self.device, dtype=torch.long
        )
        nv = len(validation_indices)
        nt = n - nv
        if nt < 1:
            raise ValueError("At least two training images are required.")

        validation_features = features[validation_indices]
        validation_targets = targets[validation_indices]
        validation_labels = labels[validation_indices]

        total_sum = features.sum(0)
        total_target_sum = targets.sum(0)
        train_mean = (
            total_sum - validation_features.sum(0)
        ) / nt
        train_target_mean = (
            total_target_sum - validation_targets.sum(0)
        ) / nt

        gram = features.T @ features
        rhs = features.T @ targets
        train_gram = gram - validation_features.T @ validation_features
        train_gram -= nt * torch.outer(train_mean, train_mean)
        train_rhs = rhs - validation_features.T @ validation_targets
        train_rhs -= nt * torch.outer(train_mean, train_target_mean)

        linear_candidates = [
            max(0.03, self.ridge * 0.25),
            max(0.1, self.ridge * 2.0),
        ]
        best_accuracy = -1.0
        best_alpha = linear_candidates[0]
        best_validation_scores = None

        for alpha in linear_candidates:
            regularized = train_gram.clone()
            regularized.diagonal().add_(alpha)
            weights = self._solve(regularized, train_rhs)
            scores = (
                (validation_features - train_mean) @ weights
                + train_target_mean
            )
            accuracy = self._accuracy(scores, validation_labels)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_alpha = alpha
                best_validation_scores = scores.clone()
            del regularized, weights

        del train_gram, train_rhs

        self.feature_mean = total_sum / n
        self.target_mean = total_target_sum / n
        gram -= n * torch.outer(self.feature_mean, self.feature_mean)
        rhs -= n * torch.outer(self.feature_mean, self.target_mean)
        gram.diagonal().add_(best_alpha * n / nt)
        self.linear_weights = self._solve(gram, rhs)
        self.linear_bias = (
            self.target_mean - self.feature_mean @ self.linear_weights
        )
        del gram, rhs

        remaining = 4200.0 - (time.monotonic() - started)
        if remaining > 750 and n >= 1000:
            anchor_count = min(4096, nt)
            if self.device.type != "cuda":
                anchor_count = min(anchor_count, 1024)

            eligible = np.ones(n, dtype=bool)
            eligible[validation_indices.cpu().numpy()] = False
            eligible = np.flatnonzero(eligible)
            chosen = rng.choice(
                eligible, size=anchor_count, replace=False
            )
            chosen_tensor = torch.as_tensor(
                chosen, device=self.device, dtype=torch.long
            )
            self.anchors = features[chosen_tensor].clone()
            self.anchor_norms = self.anchors.square().sum(1)

            pairs = min(n, 2048)
            pair_a = rng.integers(0, n, size=pairs)
            pair_b = rng.integers(0, n, size=pairs)
            distances = (
                features[torch.as_tensor(pair_a, device=self.device)]
                - features[torch.as_tensor(pair_b, device=self.device)]
            ).square().sum(1)
            self.kernel_gamma = float(
                1.0 / distances.median().clamp_min(0.05).item()
            )

            kernel_features = torch.empty(
                (n, anchor_count), device=self.device
            )
            for start in range(0, n, 512):
                kernel_features[start:start + 512] = self._kernel(
                    features[start:start + 512]
                )
            anchor_kernel = self._kernel(self.anchors)
            anchor_kernel = (anchor_kernel + anchor_kernel.T) * 0.5
            anchor_kernel.diagonal().add_(1e-4)

            validation_kernel = kernel_features[validation_indices]
            kernel_sum = kernel_features.sum(0)
            train_kernel_mean = (
                kernel_sum - validation_kernel.sum(0)
            ) / nt
            kernel_gram = kernel_features.T @ kernel_features
            kernel_rhs = kernel_features.T @ targets
            training_kernel_gram = (
                kernel_gram - validation_kernel.T @ validation_kernel
                - nt * torch.outer(train_kernel_mean, train_kernel_mean)
            )
            training_kernel_rhs = (
                kernel_rhs - validation_kernel.T @ validation_targets
                - nt * torch.outer(train_kernel_mean, train_target_mean)
            )

            selected_kernel_alpha = 0.1
            selected_blend = 0.0
            selected_accuracy = best_accuracy
            for alpha in (0.01, 0.1, 1.0):
                regularized = training_kernel_gram + alpha * anchor_kernel
                regularized.diagonal().add_(1e-4)
                beta = self._solve(regularized, training_kernel_rhs)
                kernel_scores = (
                    (validation_kernel - train_kernel_mean) @ beta
                    + train_target_mean
                )
                for blend in (0.25, 0.5, 0.75, 1.0):
                    scores = (
                        (1.0 - blend) * best_validation_scores
                        + blend * kernel_scores
                    )
                    accuracy = self._accuracy(scores, validation_labels)
                    if accuracy > selected_accuracy + 1e-7:
                        selected_accuracy = accuracy
                        selected_kernel_alpha = alpha
                        selected_blend = blend
                del regularized, beta
                if time.monotonic() - started > 3650:
                    break

            if selected_blend > 0:
                self.kernel_mean = kernel_sum / n
                kernel_gram -= n * torch.outer(
                    self.kernel_mean, self.kernel_mean
                )
                kernel_rhs -= n * torch.outer(
                    self.kernel_mean, self.target_mean
                )
                kernel_gram += (
                    selected_kernel_alpha * n / nt
                ) * anchor_kernel
                kernel_gram.diagonal().add_(1e-4)
                self.kernel_beta = self._solve(kernel_gram, kernel_rhs)
                self.kernel_bias = (
                    self.target_mean - self.kernel_mean @ self.kernel_beta
                )
                self.kernel_blend = selected_blend

            del kernel_features, kernel_gram, kernel_rhs
            del training_kernel_gram, training_kernel_rhs, anchor_kernel
            if self.kernel_beta is None:
                del self.anchors, self.anchor_norms

        del features, targets, validation_features
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant_label is not None:
            return np.full(
                len(X), self.constant_label, dtype=self.classes.dtype
            )

        if len(X) == 1:
            key = X[0].tobytes()
            if key in self._cache:
                value = self._cache[key]
                self._cache.move_to_end(key)
                return np.asarray([value], dtype=self.classes.dtype)

        results = []
        for start in range(0, len(X), 64):
            features = self._encode(X[start:start + 64])
            scores = features @ self.linear_weights + self.linear_bias
            if self.kernel_beta is not None:
                kernel_scores = (
                    self._kernel(features) @ self.kernel_beta
                    + self.kernel_bias
                )
                scores = (
                    (1.0 - self.kernel_blend) * scores
                    + self.kernel_blend * kernel_scores
                )
            indices = scores.argmax(1).cpu().numpy()
            results.append(self.classes[indices])
        predictions = np.concatenate(results)

        if len(X) == 1:
            self._cache[key] = predictions[0]
            if len(self._cache) > 1024:
                self._cache.popitem(last=False)
        return predictions
