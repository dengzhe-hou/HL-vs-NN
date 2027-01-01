import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=64, dims=32, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self._cache = OrderedDict()

    def _prepare_geometry(self):
        corners = [[], [], [], []]
        areas = []
        positions = []
        for cell in (4, 6, 8):
            for y in range(0, 33 - 2 * cell, 4):
                for x in range(0, 33 - 2 * cell, 4):
                    positions.append((y + cell, x + cell))
                    areas.append(1.0 / (cell * cell))
                    for oy, ox in ((0, 0), (0, cell),
                                   (cell, 0), (cell, cell)):
                        a, b = y + oy, x + ox
                        corners[0].append(a * 33 + b)
                        corners[1].append((a + cell) * 33 + b)
                        corners[2].append(a * 33 + b + cell)
                        corners[3].append((a + cell) * 33 + b + cell)

        self.corners = [
            torch.tensor(v, dtype=torch.long, device=self.device)
            for v in corners
        ]
        self.areas = torch.tensor(
            areas, device=self.device, dtype=torch.float32
        )[None, :, None, None]
        self.patch_count = len(positions)
        positions = torch.tensor(positions, device=self.device)
        regions = [torch.ones(self.patch_count, device=self.device)]
        for bottom, right in ((False, False), (False, True),
                              (True, False), (True, True)):
            regions.append((
                ((positions[:, 0] >= 16) == bottom)
                & ((positions[:, 1] >= 16) == right)
            ).float())
        self.regions = torch.stack(regions)
        self.regions /= self.regions.sum(1, keepdim=True)

    def _pixels(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2).to(torch.float32).mul_(1.0 / 255.0)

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
        angle = torch.remainder(torch.atan2(gy, gx), math.pi)
        angle *= 8.0 / math.pi
        lower = angle.floor().long()
        fraction = angle - lower
        hog = torch.zeros(
            (len(rgb), 8, 32, 32), device=self.device
        )
        hog.scatter_add_(
            1, (lower % 8).unsqueeze(1),
            (magnitude * (1.0 - fraction)).unsqueeze(1)
        )
        hog.scatter_add_(
            1, ((lower + 1) % 8).unsqueeze(1),
            (magnitude * fraction).unsqueeze(1)
        )

        maps = torch.cat((hog, rgb, rgb.square()), 1)
        integral = torch.zeros(
            (len(rgb), 14, 33, 33), device=self.device
        )
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        integral = integral.flatten(2)
        a, b, c, d = self.corners
        cells = (
            integral[:, :, d] - integral[:, :, b]
            - integral[:, :, c] + integral[:, :, a]
        ).transpose(1, 2).reshape(len(rgb), self.patch_count, 4, 14)
        cells *= self.areas

        h = cells[..., :8].flatten(2)
        h = h / (h.square().sum(2, keepdim=True) + 1e-8).sqrt()
        h = h.clamp(max=0.2)
        h = h / (h.square().sum(2, keepdim=True) + 1e-8).sqrt()
        h = (h.clamp_min(0) + 1e-8).sqrt()

        color = cells[..., 8:11]
        std = (
            (cells[..., 11:14] - color.square()).clamp_min(0) + 1e-5
        ).sqrt()
        return torch.cat((
            h, (color - 0.5).flatten(2) * 2.0,
            std.flatten(2) * 2.0
        ), 2)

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
            + self.log_constants, dim=-1
        )

    def _fit_dictionary(self, X, rng):
        count = min(len(X), 3000)
        indices = rng.choice(len(X), count, replace=False)
        samples = []
        for start in range(0, count, 64):
            local = self._descriptors(
                self._pixels(X[indices[start:start + 64]])
            ).reshape(-1, 56)
            chosen = torch.randperm(
                len(local), device=self.device, generator=self.generator
            )[:min(3600, len(local))]
            samples.append(local[chosen])
        samples = torch.cat(samples)
        if len(samples) > 150000:
            chosen = torch.randperm(
                len(samples), device=self.device, generator=self.generator
            )[:150000]
            samples = samples[chosen]

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(samples) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.actual_dims = min(max(1, self.dims), 56)
        self.pca_projection = (
            eigenvectors[:, -self.actual_dims:]
            / eigenvalues[-self.actual_dims:].clamp_min(1e-5).sqrt()
        )
        local = self._project(samples).contiguous()
        del samples, centered, covariance

        k = min(max(1, self.components), len(local))
        self.actual_components = k
        initialization = local[torch.randperm(
            len(local), device=self.device, generator=self.generator
        )[:min(len(local), 24000)]]
        means = torch.empty(
            (k, self.actual_dims), device=self.device
        )
        means[0] = initialization[0]
        closest = (initialization - means[0]).square().sum(1)
        for j in range(1, k):
            selection = torch.multinomial(
                closest.clamp_min(1e-8), 1, generator=self.generator
            )
            means[j] = initialization[selection[0]]
            closest = torch.minimum(
                closest, (initialization - means[j]).square().sum(1)
            )
        del initialization, closest

        squared_norms = local.square().sum(1, keepdim=True)
        for _ in range(22):
            labels = (
                squared_norms + means.square().sum(1)[None]
                - 2.0 * local @ means.T
            ).argmin(1)
            sums = torch.zeros_like(means)
            sums.index_add_(0, labels, local)
            counts = torch.bincount(labels, minlength=k).float()
            means = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None], means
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
            updated_means = sums / denominator
            updated_variances = (
                squares / denominator - updated_means.square()
            ).clamp_min(0.04)
            active = (counts > 1)[:, None]
            self.means = torch.where(active, updated_means, self.means)
            self.variances = torch.where(
                active, updated_variances, self.variances
            )
            self.mixture_weights = counts.clamp_min(1)
            self.mixture_weights /= self.mixture_weights.sum()
        self._refresh_gmm()

    def _encode_orientation(self, rgb):
        x = self._project(self._descriptors(rgb))
        q = self._responsibilities(x)
        weighted_q = q[:, None] * self.regions[None, :, :, None]
        counts = weighted_q.sum(2)[..., None]
        first_moment = torch.einsum("brlk,bld->brkd", weighted_q, x)
        second_moment = torch.einsum(
            "brlk,bld->brkd", weighted_q, x.square()
        )
        first = (first_moment - counts * self.means) * self.first_scale
        second = (
            (
                second_moment - 2.0 * first_moment * self.means
                + counts * self.means.square()
            ) * self.inverse_variances - counts
        ) * self.second_scale
        fv = torch.cat((first, second), -1).flatten(2)
        fv = fv.sign() * (fv.abs() + 1e-12).sqrt()
        fv /= (fv.square().sum(2, keepdim=True) + 1e-12).sqrt()
        fv = fv.flatten(1) / math.sqrt(5.0)

        color_features = []
        for grid in (2, 4, 8):
            cell = 32 // grid
            pooled = rgb.reshape(
                len(rgb), 3, grid, cell, grid, cell
            ).mean((3, 5))
            color_features.append((pooled - 0.5).flatten(1))
        color = torch.cat(color_features, 1)
        color *= 2.0 / math.sqrt(color.shape[1])
        features = torch.cat((fv, color), 1)
        return features / (
            features.square().sum(1, keepdim=True) + 1e-12
        ).sqrt()

    def _encode(self, images):
        rgb = self._pixels(images)
        paired = torch.cat((rgb, rgb.flip(3)), 0)
        features = self._encode_orientation(paired)
        features = features[:len(rgb)] + features[len(rgb):]
        return features / (
            features.square().sum(1, keepdim=True) + 1e-12
        ).sqrt()

    def _solve(self, matrix, rhs):
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            del factor
            matrix64 = (matrix.double() + matrix.T.double()) * 0.5
            factor, info = torch.linalg.cholesky_ex(matrix64)
            if int(info.item()) != 0:
                raise RuntimeError("The regularized ridge system is not positive definite.")
            return torch.cholesky_solve(rhs.double(), factor).to(rhs.dtype)
        return torch.cholesky_solve(rhs, factor)

    def _kernel(self, features, radial_only=False):
        similarity = features @ self.anchors.T
        distance = (
            features.square().sum(1, keepdim=True)
            + self.anchor_norms[None] - 2.0 * similarity
        ).clamp_min_(0)
        base = (-distance * self.kernel_gamma).exp_()
        radial = 0.5 * base + 0.5 * base.square()
        if radial_only:
            return radial
        return radial + 0.2 * similarity

    @staticmethod
    def _accuracy(scores, labels):
        return float((scores.argmax(1) == labels).float().mean().item())

    def _linear_fit(self, features, targets, labels, validation):
        n, dimension = features.shape
        nv = len(validation)
        nt = n - nv
        vf = features[validation]
        vt = targets[validation]
        vl = labels[validation]
        feature_sum = features.sum(0)
        target_sum = targets.sum(0)
        train_mean = (feature_sum - vf.sum(0)) / nt
        train_target_mean = (target_sum - vt.sum(0)) / nt
        candidates = sorted(set(
            max(1e-3, self.ridge * scale) for scale in (0.25, 2.0, 16.0)
        ))
        best_accuracy = -1.0
        best_scores = None
        best_alpha = candidates[0]

        if nt < dimension:
            keep = torch.ones(n, dtype=torch.bool, device=self.device)
            keep[validation] = False
            train = features[keep] - train_mean
            train_targets = targets[keep] - train_target_mean
            gram = train @ train.T
            for alpha in candidates:
                regularized = gram.clone()
                regularized.diagonal().add_(alpha)
                dual = self._solve(regularized, train_targets)
                weights = train.T @ dual
                scores = (vf - train_mean) @ weights + train_target_mean
                accuracy = self._accuracy(scores, vl)
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_alpha = alpha
                    best_scores = scores.clone()
                del regularized, dual, weights
            del train, train_targets, gram

            mean = feature_sum / n
            target_mean = target_sum / n
            centered = features - mean
            centered_targets = targets - target_mean
            if n <= dimension:
                gram = centered @ centered.T
                gram.diagonal().add_(best_alpha * n / nt)
                dual = self._solve(gram, centered_targets)
                weights = centered.T @ dual
            else:
                gram = centered.T @ centered
                gram.diagonal().add_(best_alpha * n / nt)
                weights = self._solve(gram, centered.T @ centered_targets)
        else:
            gram = features.T @ features
            rhs = features.T @ targets
            training_gram = gram - vf.T @ vf
            training_gram -= nt * torch.outer(train_mean, train_mean)
            training_rhs = (
                rhs - vf.T @ vt
                - nt * torch.outer(train_mean, train_target_mean)
            )
            for alpha in candidates:
                regularized = training_gram.clone()
                regularized.diagonal().add_(alpha)
                weights = self._solve(regularized, training_rhs)
                scores = (vf - train_mean) @ weights + train_target_mean
                accuracy = self._accuracy(scores, vl)
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_alpha = alpha
                    best_scores = scores.clone()
                del regularized, weights
            del training_gram, training_rhs

            mean = feature_sum / n
            target_mean = target_sum / n
            gram -= n * torch.outer(mean, mean)
            rhs -= n * torch.outer(mean, target_mean)
            gram.diagonal().add_(best_alpha * n / nt)
            weights = self._solve(gram, rhs)

        self.linear_weights = weights
        self.linear_bias = target_mean - mean @ weights
        self.target_mean = target_mean
        self.linear_alpha_ = best_alpha
        return best_accuracy, best_scores, train_target_mean

    def _fit_kernel(self, features, targets, labels, validation,
                    baseline_accuracy, baseline_scores,
                    train_target_mean, rng, started):
        n = len(features)
        nt = n - len(validation)
        eligible = np.ones(n, dtype=bool)
        eligible[validation.cpu().numpy()] = False
        eligible = np.flatnonzero(eligible)
        anchor_count = min(8192, nt)
        if self.device.type != "cuda":
            anchor_count = min(anchor_count, 1024)
        chosen = rng.choice(eligible, anchor_count, replace=False)
        chosen = torch.as_tensor(chosen, device=self.device)
        self.anchors = features[chosen].contiguous()
        self.anchor_norms = self.anchors.square().sum(1)

        pair_count = min(n, 4096)
        a = torch.as_tensor(
            rng.integers(n, size=pair_count), device=self.device
        )
        b = torch.as_tensor(
            rng.integers(n, size=pair_count), device=self.device
        )
        distances = (features[a] - features[b]).square().sum(1)
        self.kernel_gamma = float(
            distances.median().clamp_min(0.05).reciprocal().item()
        )

        kernel_features = torch.empty(
            (n, anchor_count), device=self.device
        )
        for start in range(0, n, 256):
            kernel_features[start:start + 256] = self._kernel(
                features[start:start + 256]
            )

        anchor_kernel = self._kernel(self.anchors).double()
        anchor_kernel = (anchor_kernel + anchor_kernel.T) * 0.5
        anchor_kernel.diagonal().add_(1e-5)
        validation_kernel = kernel_features[validation].double()
        validation_targets = targets[validation].double()
        validation_labels = labels[validation]
        kernel_sum = kernel_features.sum(0, dtype=torch.float64)
        train_kernel_mean = (
            kernel_sum - validation_kernel.sum(0)
        ) / nt

        kernel_gram = torch.zeros(
            (anchor_count, anchor_count),
            device=self.device, dtype=torch.float64
        )
        kernel_rhs = torch.zeros(
            (anchor_count, targets.shape[1]),
            device=self.device, dtype=torch.float64
        )
        for start in range(0, n, 2048):
            block = kernel_features[start:start + 2048].double()
            kernel_gram.addmm_(block.T, block)
            kernel_rhs.addmm_(
                block.T, targets[start:start + 2048].double()
            )
        del block

        training_gram = (
            kernel_gram - validation_kernel.T @ validation_kernel
            - nt * torch.outer(train_kernel_mean, train_kernel_mean)
        )
        training_rhs = (
            kernel_rhs - validation_kernel.T @ validation_targets
            - nt * torch.outer(
                train_kernel_mean, train_target_mean.double()
            )
        )
        centered_validation = validation_kernel - train_kernel_mean
        selected_alpha = 0.1
        selected_blend = 0.0
        selected_accuracy = baseline_accuracy

        for alpha in (0.01, 0.1, 1.0):
            regularized = training_gram + alpha * anchor_kernel
            regularized.diagonal().add_(1e-6)
            beta = self._solve(regularized, training_rhs)
            scores = (
                centered_validation @ beta + train_target_mean.double()
            ).float()
            for blend in (0.25, 0.5, 0.75, 1.0):
                blended = (
                    (1.0 - blend) * baseline_scores + blend * scores
                )
                accuracy = self._accuracy(blended, validation_labels)
                if accuracy > selected_accuracy + 1e-7:
                    selected_accuracy = accuracy
                    selected_alpha = alpha
                    selected_blend = blend
            del regularized, beta
            if time.monotonic() - started > 3550:
                break

        del training_gram, training_rhs, centered_validation
        if selected_blend > 0:
            mean = kernel_sum / n
            kernel_gram -= n * torch.outer(mean, mean)
            kernel_rhs -= n * torch.outer(mean, self.target_mean.double())
            kernel_gram += selected_alpha * n / nt * anchor_kernel
            kernel_gram.diagonal().add_(1e-6)
            beta = self._solve(kernel_gram, kernel_rhs)
            bias = self.target_mean.double() - mean @ beta
            beta = beta.float()
            blend = selected_blend

            self.linear_weights = (
                (1.0 - blend) * self.linear_weights
                + (0.2 * blend) * (self.anchors.T @ beta)
            )
            self.linear_bias = (
                (1.0 - blend) * self.linear_bias + blend * bias.float()
            )
            self.kernel_beta = beta * blend
            self.kernel_alpha_ = selected_alpha
            self.kernel_blend_ = blend
        else:
            del self.anchors, self.anchor_norms
        self.validation_accuracy_ = selected_accuracy

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() else torch.device("cpu")
        )
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.85, self.device)
        torch.set_float32_matmul_precision("highest")

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train).reshape(-1)
        if len(X_train) != len(y_train) or len(y_train) == 0:
            raise ValueError("Images and labels must have the same nonzero length.")
        if X_train.ndim != 4 or X_train.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")

        self.classes, encoded_labels = np.unique(
            y_train, return_inverse=True
        )
        self._cache.clear()
        self.kernel_beta = None
        self.kernel_blend_ = 0.0
        self.constant_label = None
        if len(self.classes) == 1:
            self.constant_label = self.classes[0]
            self.fit_seconds_ = time.monotonic() - started
            return self

        self._prepare_geometry()
        self._fit_dictionary(X_train, rng)
        n = len(X_train)
        first = self._encode(X_train[:min(n, 64)])
        features = torch.empty(
            (n, first.shape[1]), device=self.device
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

        validation = []
        for class_index in range(len(self.classes)):
            members = np.flatnonzero(encoded_labels == class_index)
            rng.shuffle(members)
            if len(members) > 1:
                count = min(max(1, len(members) // 10), 400)
                validation.extend(members[:count].tolist())
        if not validation:
            validation = [int(rng.integers(n))]
        validation = torch.as_tensor(
            validation, device=self.device, dtype=torch.long
        )

        accuracy, scores, train_target_mean = self._linear_fit(
            features, targets, labels, validation
        )
        self.validation_accuracy_ = accuracy
        if n >= 1000 and time.monotonic() - started < 2850:
            self._fit_kernel(
                features, targets, labels, validation,
                accuracy, scores, train_target_mean, rng, started
            )

        del features, targets, labels, scores
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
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

        key = None
        if len(X) == 1:
            key = X[0].tobytes()
            if key in self._cache:
                value = self._cache[key]
                self._cache.move_to_end(key)
                return np.asarray([value], dtype=self.classes.dtype)

        predictions = []
        for start in range(0, len(X), 64):
            features = self._encode(X[start:start + 64])
            scores = features @ self.linear_weights + self.linear_bias
            if self.kernel_beta is not None:
                scores += (
                    self._kernel(features, radial_only=True)
                    @ self.kernel_beta
                )
            predictions.append(
                self.classes[scores.argmax(1).cpu().numpy()]
            )
        result = np.concatenate(predictions)

        if key is not None:
            self._cache[key] = result[0]
            if len(self._cache) > 2048:
                self._cache.popitem(last=False)
        return result
