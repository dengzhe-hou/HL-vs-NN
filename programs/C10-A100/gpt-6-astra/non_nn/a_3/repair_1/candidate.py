import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=40, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self._cache = OrderedDict()

    def _prepare_geometry(self):
        self.geometry = []
        locations = []
        for cell in (2, 3, 4):
            starts = torch.arange(
                0, 33 - 4 * cell, 4, device=self.device
            )
            yy, xx = torch.meshgrid(starts, starts, indexing="ij")
            yy = yy.flatten()
            xx = xx.flatten()
            oy, ox = torch.meshgrid(
                torch.arange(4, device=self.device) * cell,
                torch.arange(4, device=self.device) * cell,
                indexing="ij",
            )
            y0 = yy[:, None] + oy.flatten()[None]
            x0 = xx[:, None] + ox.flatten()[None]
            indices = (
                (y0 * 33 + x0).flatten(),
                ((y0 + cell) * 33 + x0).flatten(),
                (y0 * 33 + x0 + cell).flatten(),
                ((y0 + cell) * 33 + x0 + cell).flatten(),
            )
            self.geometry.append((cell, len(yy), indices))
            locations.append(
                torch.stack((yy + 2 * cell, xx + 2 * cell), 1)
            )
        locations = torch.cat(locations)
        regions = [torch.ones(len(locations), device=self.device)]
        for bottom, right in (
            (False, False), (False, True), (True, False), (True, True)
        ):
            regions.append(
                (
                    ((locations[:, 0] >= 16) == bottom)
                    & ((locations[:, 1] >= 16) == right)
                ).float()
            )
        self.regions = torch.stack(regions)
        self.regions /= self.regions.sum(1, keepdim=True).clamp_min(1)

    def _pixels(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _descriptors(self, rgb):
        b = len(rgb)
        gray = (
            0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        )
        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
        gx[:, :, 1:-1] = (gray[:, :, 2:] - gray[:, :, :-2]) * 0.5
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.remainder(torch.atan2(gy, gx), math.pi)
        angle *= 8.0 / math.pi
        lower = angle.floor().long()
        fraction = angle - lower
        hog = torch.zeros((b, 8, 32, 32), device=self.device)
        hog.scatter_add_(
            1, (lower % 8)[:, None],
            (magnitude * (1.0 - fraction))[:, None],
        )
        hog.scatter_add_(
            1, ((lower + 1) % 8)[:, None],
            (magnitude * fraction)[:, None],
        )

        maps = torch.cat((hog, rgb, rgb.square()), 1)
        integral = torch.zeros((b, 14, 33, 33), device=self.device)
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        integral = integral.flatten(2)

        output = []
        for cell, count, indices in self.geometry:
            a, c, d, e = indices
            pooled = (
                integral[:, :, e] - integral[:, :, c]
                - integral[:, :, d] + integral[:, :, a]
            ) / float(cell * cell)
            pooled = pooled.reshape(b, 14, count, 4, 4)
            pooled = pooled.permute(0, 2, 3, 4, 1)

            h = pooled[..., :8].reshape(b, count, 128).clamp_min(0)
            h /= (h.square().sum(2, keepdim=True) + 1e-10).sqrt()
            h = h.clamp(max=0.2)
            h /= h.sum(2, keepdim=True).clamp_min(1e-8)
            h = h.sqrt() * 2.0

            coarse = pooled[..., 8:].reshape(
                b, count, 2, 2, 2, 2, 6
            ).mean((3, 5))
            color = coarse[..., :3]
            deviation = (
                (coarse[..., 3:] - color.square()).clamp_min(0) + 1e-5
            ).sqrt()
            output.append(torch.cat((
                h,
                (color - 0.5).reshape(b, count, 12) * 2.0,
                deviation.reshape(b, count, 12) * 2.0,
            ), 2))
        return torch.cat(output, 1)

    def _project(self, x):
        return (x - self.pca_mean) @ self.pca_projection

    def _refresh_gmm(self):
        self.inv_var = self.variances.reciprocal()
        self.mean_inv_var = self.means * self.inv_var
        self.log_constants = (
            self.mixture_weights.log()
            - 0.5 * self.variances.log().sum(1)
            - 0.5 * (self.means.square() * self.inv_var).sum(1)
        )
        self.first_scale = (
            self.variances * self.mixture_weights[:, None]
        ).rsqrt()
        self.second_scale = (
            2.0 * self.mixture_weights[:, None]
        ).rsqrt()

    def _responsibilities(self, x):
        return torch.softmax(
            x @ self.mean_inv_var.T
            - 0.5 * (x.square() @ self.inv_var.T)
            + self.log_constants,
            dim=-1,
        )

    def _fit_dictionary(self, X, rng):
        count = min(len(X), 2600)
        indices = rng.choice(len(X), count, replace=False)
        samples = []
        for start in range(0, count, 64):
            local = self._descriptors(
                self._pixels(X[indices[start:start + 64]])
            ).reshape(-1, 152)
            selected = torch.randperm(
                len(local), device=self.device, generator=self.generator
            )[:min(3600, len(local))]
            samples.append(local[selected])
        samples = torch.cat(samples)
        if len(samples) > 125000:
            selected = torch.randperm(
                len(samples), device=self.device, generator=self.generator
            )[:125000]
            samples = samples[selected]

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.dims = min(max(1, self.dims), samples.shape[1])
        values = eigenvalues[-self.dims:].clamp_min(1e-5)
        self.pca_projection = (
            eigenvectors[:, -self.dims:] / values.sqrt()
        )
        local = self._project(samples).contiguous()
        del samples, centered, covariance

        k = min(max(1, self.components), len(local))
        self.components = k
        # K-means++ initialization followed by ordinary Lloyd updates.
        means = torch.empty((k, self.dims), device=self.device)
        initial = int(rng.integers(len(local)))
        means[0] = local[initial]
        nearest = (local - means[0]).square().sum(1)
        for j in range(1, k):
            probabilities = nearest.clamp_min(1e-12)
            index = torch.multinomial(
                probabilities, 1, generator=self.generator
            )
            means[j] = local[index[0]]
            nearest.minimum_(
                (local - means[j]).square().sum(1)
            ) if hasattr(nearest, "minimum_") else None
            nearest = torch.minimum(
                nearest, (local - means[j]).square().sum(1)
            )

        local_squared = local.square().sum(1, keepdim=True)
        for _ in range(20):
            distances = (
                local_squared + means.square().sum(1)[None]
                - 2.0 * (local @ means.T)
            )
            assignment = distances.argmin(1)
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignment, local)
            counts = torch.bincount(assignment, minlength=k).float()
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
            safe = counts.clamp_min(1)
            updated_means = sums / safe[:, None]
            updated_variances = (
                squares / safe[:, None] - updated_means.square()
            ).clamp_min(0.05)
            active = (counts > 1)[:, None]
            self.means = torch.where(active, updated_means, self.means)
            self.variances = torch.where(
                active, updated_variances, self.variances
            )
            self.mixture_weights = safe / safe.sum()
        self._refresh_gmm()

    def _encode_orientation(self, rgb):
        x = self._project(self._descriptors(rgb))
        q = self._responsibilities(x)
        weighted = q[:, None] * self.regions[None, :, :, None]
        count = weighted.sum(2)
        first_moment = torch.einsum("brlk,bld->brkd", weighted, x)
        second_moment = torch.einsum(
            "brlk,bld->brkd", weighted, x.square()
        )
        first = (
            first_moment - count[..., None] * self.means
        ) * self.first_scale
        second = (
            (
                second_moment - 2.0 * first_moment * self.means
                + count[..., None] * self.means.square()
            ) * self.inv_var - count[..., None]
        ) * self.second_scale

        fv = torch.cat((first, second), -1).flatten(2)
        fv = fv.sign() * fv.abs().clamp_min(1e-16).sqrt()
        fv /= fv.square().sum(2, keepdim=True).clamp_min(1e-12).sqrt()
        fv = fv.flatten(1) / math.sqrt(5.0)

        colors = []
        for grid in (4, 8):
            cell = 32 // grid
            blocks = rgb.reshape(
                len(rgb), 3, grid, cell, grid, cell
            )
            mean = blocks.mean((3, 5))
            std = (
                (blocks.square().mean((3, 5)) - mean.square())
                .clamp_min(0) + 1e-5
            ).sqrt()
            colors.append((mean - 0.5).flatten(1))
            colors.append(std.flatten(1) * 0.5)
        color = torch.cat(colors, 1)
        color *= 2.0 / math.sqrt(color.shape[1])
        features = torch.cat((fv, color), 1)
        return features / features.square().sum(
            1, keepdim=True
        ).clamp_min(1e-12).sqrt()

    def _encode(self, images):
        rgb = self._pixels(images)
        paired = torch.cat((rgb, rgb.flip(3)), 0)
        encoded = self._encode_orientation(paired)
        features = (encoded[:len(rgb)] + encoded[len(rgb):]) * 0.5
        return features / features.square().sum(
            1, keepdim=True
        ).clamp_min(1e-12).sqrt()

    def _solve(self, matrix, rhs):
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            raise RuntimeError("Regularized covariance is not positive definite.")
        return torch.cholesky_solve(rhs, factor)

    def _kernel(self, features):
        similarity = features @ self.anchors.T
        distance = (
            features.square().sum(1, keepdim=True)
            + self.anchor_norms[None] - 2.0 * similarity
        ).clamp_min_(0)
        base = (-self.kernel_gamma * distance).exp()
        squared = base.square()
        return (
            0.25 * base + 0.5 * squared
            + 0.25 * squared.square() + 0.1 * similarity
        )

    def _accuracy(self, scores, labels):
        return float((scores.argmax(1) == labels).float().mean().item())

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device(
            f"cuda:{torch.cuda.current_device()}"
            if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.85, self.device)
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)

        X_train = np.asarray(X_train)
        self.classes, encoded_labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded_labels)
        if n == 0 or len(X_train) != n:
            raise ValueError("Expected nonempty images and matching labels.")
        self._cache.clear()
        self.constant_label = None
        self.kernel_beta = None
        self.kernel_blend = 0.0
        if len(self.classes) == 1:
            self.constant_label = self.classes[0]
            self.fit_seconds_ = time.monotonic() - started
            return self

        self._prepare_geometry()
        self._fit_dictionary(X_train, rng)
        first = self._encode(X_train[:min(64, n)])
        dimension = first.shape[1]
        features = torch.empty(
            (n, dimension), device=self.device, dtype=torch.float32
        )
        features[:len(first)] = first
        for start in range(len(first), n, 64):
            features[start:start + 64] = self._encode(
                X_train[start:start + 64]
            )
        del first

        labels = torch.as_tensor(
            encoded_labels, device=self.device, dtype=torch.long
        )
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device
        )
        targets.scatter_(1, labels[:, None], 1.0)

        held_out = []
        for c in range(len(self.classes)):
            members = np.flatnonzero(encoded_labels == c)
            rng.shuffle(members)
            if len(members) > 1:
                count = min(350, max(1, len(members) // 10))
                held_out.extend(members[:count].tolist())
        if not held_out:
            held_out = [0]
        held_out_np = np.asarray(held_out, dtype=np.int64)
        validation_indices = torch.as_tensor(
            held_out_np, device=self.device
        )
        nv = len(held_out)
        nt = n - nv
        if nt < 1:
            raise ValueError("Insufficient training examples.")

        vf = features[validation_indices]
        vt = targets[validation_indices]
        vl = labels[validation_indices]
        feature_sum = features.sum(0)
        target_sum = targets.sum(0)
        train_mean = (feature_sum - vf.sum(0)) / nt
        train_target_mean = (target_sum - vt.sum(0)) / nt
        feature_mean = feature_sum / n
        target_mean = target_sum / n

        # Full-precision products avoid TF32 perturbations of ridge systems.
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        gram = features.T @ features
        rhs = features.T @ targets
        train_gram = gram - vf.T @ vf
        train_gram -= nt * torch.outer(train_mean, train_mean)
        train_rhs = rhs - vf.T @ vt
        train_rhs -= nt * torch.outer(train_mean, train_target_mean)

        best_accuracy = -1.0
        best_alpha = max(0.1, self.ridge)
        best_scores = None
        linear_candidates = (
            max(0.04, self.ridge * 0.15),
            max(0.2, self.ridge),
            max(1.0, self.ridge * 5.0),
        )
        for alpha in linear_candidates:
            matrix = train_gram.clone()
            matrix.diagonal().add_(alpha)
            weights = self._solve(matrix, train_rhs)
            scores = (vf - train_mean) @ weights + train_target_mean
            accuracy = self._accuracy(scores, vl)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_alpha = alpha
                best_scores = scores.clone()
            del matrix, weights
            self._synchronize()
            if time.monotonic() - started > 2900:
                break

        del train_gram, train_rhs
        gram -= n * torch.outer(feature_mean, feature_mean)
        rhs -= n * torch.outer(feature_mean, target_mean)
        gram.diagonal().add_(best_alpha * n / nt)
        self.linear_weights = self._solve(gram, rhs)
        self.linear_bias = target_mean - feature_mean @ self.linear_weights
        del gram, rhs

        self._synchronize()
        remaining = 4200.0 - (time.monotonic() - started)
        if remaining > 700 and n >= 1000:
            eligible = np.ones(n, dtype=bool)
            eligible[held_out_np] = False
            eligible = np.flatnonzero(eligible)
            anchor_count = min(
                6144 if self.device.type == "cuda" else 1024, nt
            )
            if remaining < 1300:
                anchor_count = min(anchor_count, 4096)
            chosen = rng.choice(eligible, anchor_count, replace=False)
            self.anchors = features[
                torch.as_tensor(chosen, device=self.device)
            ].clone()
            self.anchor_norms = self.anchors.square().sum(1)

            pair_a = torch.as_tensor(
                rng.integers(0, n, 2048), device=self.device
            )
            pair_b = torch.as_tensor(
                rng.integers(0, n, 2048), device=self.device
            )
            distances = (
                features[pair_a] - features[pair_b]
            ).square().sum(1)
            self.kernel_gamma = float(
                distances.median().clamp_min(0.05).reciprocal().item()
            )

            # Whiten the landmark basis so ridge regularization operates
            # in the approximate kernel's feature space.
            anchor_kernel = self._kernel(self.anchors)
            anchor_kernel = (anchor_kernel + anchor_kernel.T) * 0.5
            anchor_kernel.diagonal().add_(0.001)
            landmark_factor = torch.linalg.cholesky(anchor_kernel)
            del anchor_kernel

            kernel_features = torch.empty(
                (n, anchor_count), device=self.device
            )
            for start in range(0, n, 512):
                raw = self._kernel(features[start:start + 512])
                kernel_features[start:start + 512] = (
                    torch.linalg.solve_triangular(
                        landmark_factor, raw.T, upper=False
                    ).T
                )

            vk = kernel_features[validation_indices]
            kernel_sum = kernel_features.sum(0)
            train_kernel_mean = (kernel_sum - vk.sum(0)) / nt
            kernel_gram = kernel_features.T @ kernel_features
            kernel_rhs = kernel_features.T @ targets
            training_gram = (
                kernel_gram - vk.T @ vk
                - nt * torch.outer(train_kernel_mean, train_kernel_mean)
            )
            training_rhs = (
                kernel_rhs - vk.T @ vt
                - nt * torch.outer(train_kernel_mean, train_target_mean)
            )

            selected_accuracy = best_accuracy
            selected_alpha = 0.1
            selected_blend = 0.0
            for alpha in (0.03, 0.15, 0.75, 3.0):
                matrix = training_gram.clone()
                matrix.diagonal().add_(alpha)
                beta = self._solve(matrix, training_rhs)
                kernel_scores = (
                    (vk - train_kernel_mean) @ beta + train_target_mean
                )
                for blend in (0.25, 0.5, 0.75, 1.0):
                    scores = (
                        (1.0 - blend) * best_scores + blend * kernel_scores
                    )
                    accuracy = self._accuracy(scores, vl)
                    if accuracy > selected_accuracy + 1e-7:
                        selected_accuracy = accuracy
                        selected_alpha = alpha
                        selected_blend = blend
                del matrix, beta
                self._synchronize()
                if time.monotonic() - started > 3800:
                    break

            if selected_blend > 0:
                kernel_mean = kernel_sum / n
                kernel_gram -= n * torch.outer(kernel_mean, kernel_mean)
                kernel_rhs -= n * torch.outer(kernel_mean, target_mean)
                kernel_gram.diagonal().add_(selected_alpha * n / nt)
                whitened_beta = self._solve(kernel_gram, kernel_rhs)
                self.kernel_bias = (
                    target_mean - kernel_mean @ whitened_beta
                )
                self.kernel_beta = torch.linalg.solve_triangular(
                    landmark_factor.T, whitened_beta, upper=True
                )
                self.kernel_blend = selected_blend
                self.validation_accuracy_ = selected_accuracy
            else:
                self.validation_accuracy_ = best_accuracy
                del self.anchors, self.anchor_norms

            del kernel_features, kernel_gram, kernel_rhs
            del training_gram, training_rhs, landmark_factor, vk
        else:
            self.validation_accuracy_ = best_accuracy

        # Fold the ensemble coefficients into the prediction weights.
        self.linear_weights *= 1.0 - self.kernel_blend
        self.linear_bias *= 1.0 - self.kernel_blend
        if self.kernel_beta is not None:
            self.kernel_beta *= self.kernel_blend
            self.linear_bias += self.kernel_blend * self.kernel_bias

        del features, targets, vf, vt
        self._synchronize()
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
        for start in range(0, len(X), 32):
            features = self._encode(X[start:start + 32])
            scores = features @ self.linear_weights + self.linear_bias
            if self.kernel_beta is not None:
                scores += self._kernel(features) @ self.kernel_beta
            results.append(
                self.classes[scores.argmax(1).cpu().numpy()]
            )
        predictions = np.concatenate(results)
        if len(X) == 1:
            self._cache[key] = predictions[0]
            if len(self._cache) > 2048:
                self._cache.popitem(last=False)
        return predictions
