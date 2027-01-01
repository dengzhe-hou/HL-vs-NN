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
        corners = [[], [], [], []]
        centers = []
        areas = []
        for cell in (2, 3, 4):
            starts = np.arange(0, 33 - 4 * cell, 4)
            for y in starts:
                for x in starts:
                    centers.append((y + 2 * cell, x + 2 * cell))
                    areas.append(float(cell * cell))
                    for cy in range(4):
                        for cx in range(4):
                            y0 = int(y + cy * cell)
                            x0 = int(x + cx * cell)
                            corners[0].append(y0 * 33 + x0)
                            corners[1].append((y0 + cell) * 33 + x0)
                            corners[2].append(y0 * 33 + x0 + cell)
                            corners[3].append((y0 + cell) * 33 + x0 + cell)

        self.corners = [
            torch.tensor(v, device=self.device, dtype=torch.long)
            for v in corners
        ]
        self.patch_count = len(centers)
        self.areas = torch.tensor(
            areas, device=self.device, dtype=torch.float32
        )[None, None, :, None]
        centers = torch.tensor(
            centers, device=self.device, dtype=torch.float32
        )
        vertical = ((centers[:, 0] - 8.0) / 16.0).clamp(0, 1)
        horizontal = ((centers[:, 1] - 8.0) / 16.0).clamp(0, 1)
        regions = torch.stack((
            torch.ones_like(vertical),
            (1 - vertical) * (1 - horizontal),
            (1 - vertical) * horizontal,
            vertical * (1 - horizontal),
            vertical * horizontal,
        ))
        self.regions = regions / regions.sum(1, keepdim=True)

    def _pixels(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _descriptors(self, rgb):
        gray = rgb[:, 0] * 0.299 + rgb[:, 1] * 0.587 + rgb[:, 2] * 0.114
        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
        gx[:, :, 1:-1] = (gray[:, :, 2:] - gray[:, :, :-2]) * 0.5
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.remainder(torch.atan2(gy, gx), 2 * math.pi)
        angle = angle * (4.0 / math.pi)
        lower = angle.floor().long()
        fraction = angle - lower

        hog = torch.zeros(
            (len(rgb), 8, 32, 32), device=self.device
        )
        hog.scatter_add_(
            1, (lower % 8)[:, None],
            (magnitude * (1 - fraction))[:, None]
        )
        hog.scatter_add_(
            1, ((lower + 1) % 8)[:, None],
            (magnitude * fraction)[:, None]
        )

        maps = torch.cat((hog, rgb, rgb.square()), dim=1)
        integral = torch.zeros(
            (len(rgb), 14, 33, 33), device=self.device
        )
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        integral = integral.flatten(2)
        a, b, c, d = self.corners
        cells = (
            integral[:, :, d] - integral[:, :, b]
            - integral[:, :, c] + integral[:, :, a]
        ).reshape(len(rgb), 14, self.patch_count, 16)
        cells = (cells / self.areas).permute(0, 2, 3, 1)

        # Integral-image subtraction can round nonnegative HOG sums below zero.
        # Clamp before normalization and square root to keep PCA inputs finite.
        h = cells[..., :8].clamp_min(0).flatten(2)
        h = h / (h.square().sum(2, keepdim=True) + 1e-8).sqrt()
        h = h.clamp(max=0.2)
        h = (h / (h.sum(2, keepdim=True) + 1e-8)).sqrt()

        color_cells = cells[..., 8:].reshape(
            len(rgb), self.patch_count, 2, 2, 2, 2, 6
        ).mean((3, 5))
        color = color_cells[..., :3]
        std = (
            (color_cells[..., 3:] - color.square()).clamp_min(0)
            + 1e-5
        ).sqrt()
        return torch.cat((
            h,
            (color - 0.5).flatten(2) * 0.65,
            std.flatten(2) * 0.65,
        ), dim=2)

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
        self.first_scale = (
            self.variances.sqrt() * self.mixture_weights.sqrt()[:, None]
        ).reciprocal()
        self.second_scale = (
            math.sqrt(2.0) * self.mixture_weights.sqrt()[:, None]
        ).reciprocal()

    def _responsibilities(self, x):
        return torch.softmax(
            x @ self.mean_inverse_variances.T
            - 0.5 * (x.square() @ self.inverse_variances.T)
            + self.log_constants,
            dim=-1,
        )

    def _fit_dictionary(self, X, rng):
        selected_images = rng.choice(
            len(X), min(len(X), 3000), replace=False
        )
        samples = []
        for start in range(0, len(selected_images), 64):
            rgb = self._pixels(X[selected_images[start:start + 64]])
            local = self._descriptors(rgb).reshape(-1, 152)
            selection = torch.randperm(
                len(local), device=self.device, generator=self.generator
            )[:3200]
            samples.append(local[selection])
        samples = torch.cat(samples)
        if len(samples) > 140000:
            selection = torch.randperm(
                len(samples), device=self.device, generator=self.generator
            )[:140000]
            samples = samples[selection]

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(samples) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.dims = min(max(1, self.dims), samples.shape[1])
        values = eigenvalues[-self.dims:].clamp_min(1e-6)
        floor = values.mean() * 0.015
        self.pca_projection = (
            eigenvectors[:, -self.dims:] / (values + floor).sqrt()
        )
        local = self._project(samples).contiguous()
        del centered, samples

        k = min(max(1, self.components), len(local))
        self.components = k
        means = torch.empty((k, self.dims), device=self.device)
        index = int(rng.integers(len(local)))
        means[0] = local[index]
        nearest = (local - means[0]).square().sum(1)
        for j in range(1, k):
            probabilities = nearest.clamp_min(1e-12)
            index = torch.multinomial(
                probabilities, 1, generator=self.generator
            )
            means[j] = local[index[0]]
            nearest = torch.minimum(
                nearest, (local - means[j]).square().sum(1)
            )

        local_squared = local.square().sum(1, keepdim=True)
        for _ in range(20):
            assignment = (
                local_squared + means.square().sum(1)[None]
                - 2 * (local @ means.T)
            ).argmin(1)
            counts = torch.bincount(assignment, minlength=k).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignment, local)
            means = torch.where(
                counts[:, None] > 0,
                sums / counts.clamp_min(1)[:, None],
                means,
            )

        self.means = means
        self.variances = torch.ones_like(means)
        self.mixture_weights = torch.full(
            (k,), 1.0 / k, device=self.device
        )
        for _ in range(40):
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
            denominator = counts.clamp_min(1)[:, None]
            new_means = sums / denominator
            new_variances = (
                squares / denominator - new_means.square()
            ).clamp_min(0.035)
            active = counts[:, None] > 1
            self.means = torch.where(active, new_means, self.means)
            self.variances = torch.where(
                active, new_variances, self.variances
            )
            self.mixture_weights = counts.clamp_min(1)
            self.mixture_weights /= self.mixture_weights.sum()
        self._refresh_gmm()

    def _encode_orientation(self, rgb):
        x = self._project(self._descriptors(rgb))
        q = self._responsibilities(x)
        weighted = q[:, None] * self.regions[None, :, :, None]
        count = weighted.sum(2)
        moments = torch.matmul(
            weighted.transpose(2, 3),
            torch.cat((x, x.square()), dim=2)[:, None],
        )
        first_moment = moments[..., :self.dims]
        second_moment = moments[..., self.dims:]
        first = (
            first_moment - count[..., None] * self.means
        ) * self.first_scale
        second = (
            (
                second_moment - 2 * first_moment * self.means
                + count[..., None] * self.means.square()
            ) * self.inverse_variances - count[..., None]
        ) * self.second_scale
        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = fv.sign() * fv.abs().clamp_min(1e-12).sqrt()
        fv = fv / (fv.square().sum(2, keepdim=True) + 1e-12).sqrt()
        fv = fv.flatten(1) / math.sqrt(5.0)

        color_features = []
        for grid in (2, 4, 8):
            cell = 32 // grid
            pooled = rgb.reshape(
                len(rgb), 3, grid, cell, grid, cell
            ).mean((3, 5))
            color_features.append(
                (pooled - 0.5).flatten(1) / math.sqrt(3 * grid * grid)
            )
        color = torch.cat(color_features, dim=1) * 0.8
        features = torch.cat((fv, color), dim=1)
        return features / (
            features.square().sum(1, keepdim=True) + 1e-12
        ).sqrt()

    def _encode(self, images):
        rgb = self._pixels(images)
        paired = torch.cat((rgb, rgb.flip(3)))
        features = self._encode_orientation(paired)
        features = features[:len(rgb)] + features[len(rgb):]
        return features / (
            features.square().sum(1, keepdim=True) + 1e-12
        ).sqrt()

    def _solve(self, matrix, rhs):
        matrix = (matrix + matrix.T) * 0.5
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) == 0:
            return torch.cholesky_solve(rhs, factor)

        if not bool(torch.isfinite(matrix).all().item()):
            raise ValueError("Non-finite ridge system.")

        # Rounded Gram products and centering can make the system indefinite.
        # Increase the diagonal shift until Cholesky actually succeeds.
        diagonal = matrix.diagonal()
        jitter = float(diagonal.abs().mean().clamp_min(1).item()) * 1e-4
        previous_jitter = 0.0
        for _ in range(8):
            diagonal.add_(jitter - previous_jitter)
            del factor
            factor, info = torch.linalg.cholesky_ex(matrix)
            if int(info.item()) == 0:
                return torch.cholesky_solve(rhs, factor)
            previous_jitter = jitter
            jitter *= 10.0

        raise RuntimeError(
            "Ridge Cholesky factorization failed after adaptive diagonal regularization."
        )

    def _kernel(self, features):
        similarity = features @ self.anchors.T
        distance = (
            features.square().sum(1, keepdim=True)
            + self.anchor_norms[None] - 2 * similarity
        ).clamp_min_(0)
        base = (-self.kernel_gamma * distance).exp()
        return 0.5 * base + 0.5 * base.square() + 0.15 * similarity

    @staticmethod
    def _accuracy(scores, labels):
        return float((scores.argmax(1) == labels).float().mean().item())

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            fraction = min(0.85, (total - reserve) / total)
            torch.cuda.set_per_process_memory_fraction(fraction)
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        X_train = np.asarray(X_train)
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded)
        if n == 0 or len(X_train) != n:
            raise ValueError("Training images and labels must have equal nonzero length.")
        self._cache.clear()
        self.kernel_beta = None
        self.kernel_blend = 0.0
        self.constant_label = None
        if len(self.classes) == 1:
            self.constant_label = self.classes[0]
            self.fit_seconds_ = time.monotonic() - started
            return self

        self._prepare_geometry()
        self._fit_dictionary(X_train, rng)
        first = self._encode(X_train[:min(n, 64)])
        features = torch.empty(
            (n, first.shape[1]), device=self.device
        )
        features[:len(first)] = first
        for start in range(len(first), n, 64):
            features[start:start + 64] = self._encode(X_train[start:start + 64])
        del first

        labels = torch.tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, labels[:, None], 1)

        validation = []
        for c in range(len(self.classes)):
            members = np.flatnonzero(encoded == c)
            rng.shuffle(members)
            if len(members) > 1:
                count = min(400, max(1, len(members) // 10))
                validation.extend(members[:count])
        if not validation:
            validation = [int(rng.integers(n))]
        validation_np = np.asarray(validation, dtype=np.int64)
        vi = torch.tensor(validation_np, device=self.device)
        nt = n - len(validation_np)
        vf = features[vi]
        vt = targets[vi]
        vl = labels[vi]
        feature_sum = features.sum(0)
        target_sum = targets.sum(0)
        train_mean = (feature_sum - vf.sum(0)) / nt
        train_target_mean = (target_sum - vt.sum(0)) / nt
        full_mean = feature_sum / n
        full_target_mean = target_sum / n

        gram = features.T @ features
        rhs = features.T @ targets
        train_gram = (
            gram - vf.T @ vf - nt * torch.outer(train_mean, train_mean)
        )
        train_rhs = (
            rhs - vf.T @ vt
            - nt * torch.outer(train_mean, train_target_mean)
        )
        best_accuracy = -1.0
        best_alpha = max(0.02, self.ridge * 0.2)
        best_scores = None
        for alpha in (
            max(0.02, self.ridge * 0.2),
            max(0.1, self.ridge),
            max(0.5, self.ridge * 5),
        ):
            regularized = train_gram.clone()
            regularized.diagonal().add_(alpha)
            weights = self._solve(regularized, train_rhs)
            scores = (vf - train_mean) @ weights + train_target_mean
            accuracy = self._accuracy(scores, vl)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_alpha = alpha
                best_scores = scores.clone()
            del regularized, weights
        del train_gram, train_rhs

        gram -= n * torch.outer(full_mean, full_mean)
        rhs -= n * torch.outer(full_mean, full_target_mean)
        gram.diagonal().add_(best_alpha * n / nt)
        self.linear_weights = self._solve(gram, rhs)
        self.linear_bias = full_target_mean - full_mean @ self.linear_weights
        del gram, rhs

        if n >= 1000 and time.monotonic() - started < 3000:
            eligible = np.ones(n, dtype=bool)
            eligible[validation_np] = False
            eligible = np.flatnonzero(eligible)
            anchor_count = min(
                4096 if self.device.type == "cuda" else 1024, len(eligible)
            )
            chosen = rng.choice(eligible, anchor_count, replace=False)
            self.anchors = features[
                torch.tensor(chosen, device=self.device)
            ].clone()
            self.anchor_norms = self.anchors.square().sum(1)
            pa = torch.tensor(
                rng.integers(n, size=min(n, 2048)), device=self.device
            )
            pb = torch.tensor(
                rng.integers(n, size=len(pa)), device=self.device
            )
            distances = (features[pa] - features[pb]).square().sum(1)
            self.kernel_gamma = float(
                1.5 / distances.median().clamp_min(0.05).item()
            )
            kernel_features = torch.empty(
                (n, anchor_count), device=self.device
            )
            for start in range(0, n, 256):
                kernel_features[start:start + 256] = self._kernel(
                    features[start:start + 256]
                )
            anchor_kernel = self._kernel(self.anchors)
            anchor_kernel = (anchor_kernel + anchor_kernel.T) * 0.5
            anchor_kernel.diagonal().add_(1e-3)
            vk = kernel_features[vi]
            kernel_sum = kernel_features.sum(0)
            train_kernel_mean = (kernel_sum - vk.sum(0)) / nt
            kg = kernel_features.T @ kernel_features
            kr = kernel_features.T @ targets
            tg = kg - vk.T @ vk - nt * torch.outer(
                train_kernel_mean, train_kernel_mean
            )
            tr = kr - vk.T @ vt - nt * torch.outer(
                train_kernel_mean, train_target_mean
            )
            chosen_alpha = 0.1
            chosen_blend = 0.0
            selected_accuracy = best_accuracy
            for alpha in (0.01, 0.1, 1.0):
                regularized = tg + alpha * anchor_kernel
                regularized.diagonal().add_(1e-3)
                beta = self._solve(regularized, tr)
                kernel_scores = (
                    (vk - train_kernel_mean) @ beta + train_target_mean
                )
                for blend in (0.25, 0.5, 0.75, 1.0):
                    scores = (
                        (1 - blend) * best_scores + blend * kernel_scores
                    )
                    accuracy = self._accuracy(scores, vl)
                    if accuracy > selected_accuracy + 1e-7:
                        selected_accuracy = accuracy
                        chosen_alpha = alpha
                        chosen_blend = blend
                del regularized, beta
                if time.monotonic() - started > 3750:
                    break

            if chosen_blend:
                mean = kernel_sum / n
                kg -= n * torch.outer(mean, mean)
                kr -= n * torch.outer(mean, full_target_mean)
                kg += (chosen_alpha * n / nt) * anchor_kernel
                kg.diagonal().add_(1e-3)
                self.kernel_beta = self._solve(kg, kr)
                self.kernel_bias = full_target_mean - mean @ self.kernel_beta
                self.kernel_blend = chosen_blend
            else:
                del self.anchors, self.anchor_norms
            del kernel_features, kg, kr, tg, tr, anchor_kernel, vk

        self.linear_weights = self.linear_weights.contiguous()
        if self.kernel_beta is not None:
            self.anchors = self.anchors.contiguous()
            self.kernel_beta = self.kernel_beta.contiguous()
        del features, targets, vf, vt
        self._predict_scores(X_train[:1])
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.fit_seconds_ = time.monotonic() - started
        return self

    def _predict_scores(self, images):
        features = self._encode(images)
        scores = features @ self.linear_weights + self.linear_bias
        if self.kernel_beta is not None:
            kernel_scores = (
                self._kernel(features) @ self.kernel_beta + self.kernel_bias
            )
            scores = (
                (1 - self.kernel_blend) * scores
                + self.kernel_blend * kernel_scores
            )
        return scores

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant_label is not None:
            return np.full(len(X), self.constant_label, dtype=self.classes.dtype)
        if len(X) == 1:
            key = X[0].tobytes()
            if key in self._cache:
                self._cache.move_to_end(key)
                return np.asarray([self._cache[key]], dtype=self.classes.dtype)

        predictions = []
        for start in range(0, len(X), 64):
            indices = self._predict_scores(
                X[start:start + 64]
            ).argmax(1).cpu().numpy()
            predictions.append(self.classes[indices])
        predictions = np.concatenate(predictions)
        if len(X) == 1:
            self._cache[key] = predictions[0]
            if len(self._cache) > 2048:
                self._cache.popitem(last=False)
        return predictions
