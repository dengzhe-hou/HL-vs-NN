import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=40, ridge=None):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = ridge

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
        orientation = torch.remainder(torch.atan2(dy, dx) * (8.0 / math.pi), 8)
        lower = orientation.floor().long()
        fraction = orientation - lower
        hog = torch.zeros(
            (len(images), 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hog.scatter_add_(1, lower, magnitude * (1 - fraction))
        hog.scatter_add_(1, (lower + 1) % 8, magnitude * fraction)
        return rgb, hog

    def _descriptors(self, images, auxiliary=False):
        rgb, hog = self._pixel_maps(images)
        maps = torch.cat((hog, rgb), 1)
        integral = torch.zeros((len(images), 11, 33, 33), device=self.device)
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        descriptors = []
        for cell in (2, 3, 4):
            pooled = (
                integral[:, :, cell:, cell:]
                - integral[:, :, :-cell, cell:]
                - integral[:, :, cell:, :-cell]
                + integral[:, :, :-cell, :-cell]
            ) / (cell * cell)
            extent = 33 - 4 * cell
            pieces = [
                pooled[
                    :,
                    :,
                    iy * cell:iy * cell + extent:2,
                    ix * cell:ix * cell + extent:2,
                ]
                for iy in range(4)
                for ix in range(4)
            ]
            cells = torch.stack(pieces, -1)
            cells = cells.permute(0, 2, 3, 4, 1).reshape(len(images), -1, 16, 11)
            hist = cells[..., :8].reshape(len(images), -1, 128).clamp_min(0)
            hist = hist / hist.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            hist = hist.clamp_max(0.2)
            hist = (hist / hist.sum(-1, keepdim=True).clamp_min(1e-8)).sqrt()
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
        parts = []
        for value, weight in (
            ((color8 - 0.5).flatten(1), 0.25),
            ((color8 - color8.mean((2, 3), keepdim=True)).flatten(1), 0.20),
            (hist8.clamp_min(0).sqrt().flatten(1), 0.15),
        ):
            parts.append(
                value / value.norm(dim=1, keepdim=True).clamp_min(1e-8) * weight
            )
        return local, torch.cat(parts, 1)

    def _prepare_geometry(self):
        locations = []
        for cell in (2, 3, 4):
            axis = torch.arange(
                0, 33 - 4 * cell, 2, device=self.device
            ).float() + (4 * cell - 1) / 2
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            locations.append(torch.stack((yy.flatten(), xx.flatten()), 1))
        positions = torch.cat(locations)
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
            self.means.square() * self.inv_variance + self.variances.log()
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
        indices = torch.randperm(count, generator=generator, device=self.device)[:k]
        means = data[indices].clone()
        variance_floor = data.var(0, unbiased=False).clamp_min(1e-6) * 0.035
        squared_norm = data.square().sum(1, keepdim=True)
        for _ in range(20):
            distances = squared_norm + means.square().sum(1)[None] - 2 * data @ means.T
            labels = distances.argmin(1)
            counts = torch.bincount(labels, minlength=k).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, labels, data)
            replacement = torch.randint(
                count, (k,), generator=generator, device=self.device
            )
            means = torch.where(
                (counts == 0)[:, None],
                data[replacement],
                sums / counts.clamp_min(1)[:, None],
            )
        labels = (
            squared_norm + means.square().sum(1)[None] - 2 * data @ means.T
        ).argmin(1)
        counts = torch.bincount(labels, minlength=k).float()
        sums = torch.zeros_like(means)
        sums2 = torch.zeros_like(means)
        sums.index_add_(0, labels, data)
        sums2.index_add_(0, labels, data.square())
        means = torch.where(
            (counts > 0)[:, None],
            sums / counts.clamp_min(1)[:, None],
            means,
        )
        self.means = means
        self.variances = torch.maximum(
            sums2 / counts.clamp_min(1)[:, None] - means.square(), variance_floor
        )
        self.mixture_weights = counts.clamp_min(1)
        self.mixture_weights /= self.mixture_weights.sum()
        for iteration in range(30):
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
            if iteration >= 14 and time.monotonic() - self.started > 650:
                break
        self._refresh_mixture()

    def _view_features(self, images):
        local, auxiliary = self._descriptors(images, auxiliary=True)
        projected = (local - self.pca_mean) @ self.projection
        q = self._responsibilities(projected)
        regional = q[:, None] * self.spatial_masks[None, :, :, None]
        mass = regional.sum(2)[..., None]
        first_moment = regional.transpose(-1, -2) @ projected[:, None]
        second_moment = regional.transpose(-1, -2) @ projected.square()[:, None]
        mean = self.means[None, None]
        first = (first_moment - mass * mean) * self.inv_std[None, None]
        second = (
            second_moment - 2 * mean * first_moment + mass * mean.square()
        ) * self.inv_variance[None, None] - mass
        first *= self.inv_weight
        second *= self.inv_weight / math.sqrt(2)
        fisher = torch.cat((first, second), -1).flatten(2)
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher /= fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fisher *= self.region_weights
        fisher = fisher.flatten(1)
        fisher /= fisher.norm(dim=1, keepdim=True).clamp_min(1e-8)
        features = torch.cat((fisher, auxiliary), 1)
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _features(self, images):
        images = torch.as_tensor(
            np.ascontiguousarray(images), dtype=torch.uint8, device=self.device
        )
        n = len(images)
        features = self._view_features(torch.cat((images, images.flip(2)), 0))
        features = (features[:n] + features[n:]) * 0.5
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        matrix.diagonal().add_(float(regularization))
        return torch.cholesky_solve(rhs, torch.linalg.cholesky(matrix))

    def _distances(self, features, anchors):
        result = torch.empty(
            (len(features), len(anchors)), device=self.device, dtype=torch.float32
        )
        anchor_norm = anchors.square().sum(1)
        for start in range(0, len(features), 1024):
            x = features[start:start + 1024]
            result[start:start + len(x)] = (
                x.square().sum(1, keepdim=True)
                + anchor_norm[None]
                - 2 * x @ anchors.T
            ).clamp_min(0)
        return result

    def _kernel_statistics(self, kernel, targets):
        count = len(kernel)
        mean = kernel.mean(0)
        prior = targets.mean(0)
        gram = kernel.T @ kernel - count * torch.outer(mean, mean)
        rhs = kernel.T @ targets - count * mean[:, None] * prior[None]
        return gram, rhs, mean, prior

    def _kernel_solve(self, gram, rhs, landmark_kernel, regularization):
        matrix = gram + float(regularization) * landmark_kernel
        matrix.diagonal().add_(1e-6)
        return torch.cholesky_solve(rhs, torch.linalg.cholesky(matrix))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self.started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True

        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        self.cache = OrderedDict()
        self.kernel_mix = 0.0
        self.constant_label = self.classes[0] if len(self.classes) == 1 else None
        if self.constant_label is not None:
            self.fit_seconds = time.monotonic() - self.started
            return self

        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self._prepare_geometry()
        sample_indices = rng.permutation(n)[:min(n, 1600)]
        samples = []
        for start in range(0, len(sample_indices), 32):
            batch = torch.as_tensor(
                np.ascontiguousarray(images[sample_indices[start:start + 32]]),
                device=self.device,
                dtype=torch.uint8,
            )
            local = self._descriptors(batch)
            indices = torch.randint(
                local.shape[1],
                (len(batch), 96),
                generator=generator,
                device=self.device,
            )
            samples.append(
                local.gather(
                    1, indices[..., None].expand(-1, -1, local.shape[-1])
                ).reshape(-1, local.shape[-1])
            )
        data = torch.cat(samples)
        del samples
        self.pca_mean = data.mean(0)
        data -= self.pca_mean
        covariance = (data.T @ data).double() / max(len(data) - 1, 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.dims = min(self.dims, data.shape[1], len(data))
        eigenvalues = eigenvalues[-self.dims:].flip(0).float()
        eigenvectors = eigenvectors[:, -self.dims:].flip(1).float()
        floor = eigenvalues[0].clamp_min(1e-8) * 1e-4
        self.projection = eigenvectors * eigenvalues.clamp_min(floor).pow(-0.25)
        projected = data @ self.projection
        del data, covariance, eigenvalues, eigenvectors, local, batch
        self._fit_mixture(projected, generator)
        del projected

        validation_indices = []
        training_indices = []
        for cls in range(len(self.classes)):
            indices = np.flatnonzero(encoded == cls)
            rng.shuffle(indices)
            nv = max(1, int(round(0.1 * len(indices)))) if len(indices) > 1 else 0
            validation_indices.extend(indices[:nv])
            training_indices.extend(indices[nv:])
        validation_indices = np.asarray(validation_indices, dtype=np.int64)
        training_indices = np.asarray(training_indices, dtype=np.int64)
        rng.shuffle(validation_indices)
        rng.shuffle(training_indices)
        order = np.concatenate((validation_indices, training_indices))
        nv = len(validation_indices)
        nt = n - nv
        targets = torch.as_tensor(encoded[order], device=self.device, dtype=torch.long)
        target_matrix = torch.zeros((n, len(self.classes)), device=self.device)
        target_matrix.scatter_(1, targets[:, None], 1)

        probe = self._features(images[order[:1]])
        width = probe.shape[1]
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, int(0.1 * total))
            estimate = 4 * n * width + 20 * width * width + 2 * 1024**3
            if free - reserve < estimate:
                raise RuntimeError("Insufficient GPU memory while preserving the reserve.")
        features = torch.empty((n, width), device=self.device)
        features[:1] = probe
        del probe
        for start in range(1, n, 48):
            stop = min(n, start + 48)
            features[start:stop] = self._features(images[order[start:stop]])

        # Retain uncentered features for the nonlinear kernel branch.
        train = features[nv:]
        train_targets = target_matrix[nv:]
        mean = train.mean(0)
        prior = train_targets.mean(0)
        gram = train.T @ train
        gram -= nt * torch.outer(mean, mean)
        rhs = train.T @ train_targets - nt * mean[:, None] * prior[None]
        scale = max(nt / 36000.0, 0.02)
        candidates = (
            [0.5 * scale, 2 * scale, 8 * scale, 0.1 * scale, 32 * scale]
            if self.ridge is None
            else [max(float(self.ridge), 1e-6)]
        )
        if not nv:
            candidates = candidates[:1]
        best_key = (-1.0, -float("inf"))
        best_regularization = candidates[0]
        linear_validation = None
        for regularization in candidates:
            weights = self._solve(gram, rhs, regularization)
            if nv:
                scores = features[:nv] @ weights + prior - mean @ weights
                accuracy = (scores.argmax(1) == targets[:nv]).float().mean().item()
                loss = (scores - target_matrix[:nv]).square().mean().item()
            else:
                scores = None
                accuracy, loss = 0.0, 0.0
            key = (accuracy, -loss)
            if key > best_key:
                best_key = key
                best_regularization = regularization
                linear_validation = scores.clone() if scores is not None else None
            del weights
            if time.monotonic() - self.started > 3100:
                break

        full_mean = features.mean(0)
        full_prior = target_matrix.mean(0)
        # Restore the uncentered training Gram before adding validation.
        gram += nt * torch.outer(mean, mean)
        if nv:
            gram += features[:nv].T @ features[:nv]
        gram -= n * torch.outer(full_mean, full_mean)
        rhs = features.T @ target_matrix - n * full_mean[:, None] * full_prior[None]
        final_regularization = best_regularization * n / max(nt, 1)
        self.weights = self._solve(gram, rhs, final_regularization)
        self.bias = full_prior - full_mean @ self.weights
        self.selected_ridge = float(final_regularization)
        self.validation_accuracy = best_key[0]
        del gram, rhs, train, train_targets

        # A Nyström RBF model adds nonlinear decision boundaries to Fisher
        # features. All hyperparameters and the blend use the internal split.
        if nv and nt >= 32 and time.monotonic() - self.started < 2900:
            landmark_count = min(2048, nt)
            selected = []
            per_class = max(1, landmark_count // len(self.classes))
            train_labels = encoded[order[nv:]]
            for cls in range(len(self.classes)):
                candidates_idx = np.flatnonzero(train_labels == cls)
                rng.shuffle(candidates_idx)
                selected.extend(candidates_idx[:per_class].tolist())
            selected = np.asarray(selected, dtype=np.int64)
            if len(selected) < landmark_count:
                available = np.ones(nt, dtype=bool)
                available[selected] = False
                extra = np.flatnonzero(available)
                rng.shuffle(extra)
                selected = np.concatenate(
                    (selected, extra[:landmark_count - len(selected)])
                )
            selected = selected[:landmark_count]
            anchor_indices = torch.as_tensor(selected + nv, device=self.device)
            anchors = features[anchor_indices].clone()

            # Disable TF32 for distances between highly correlated unit vectors.
            if self.device.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = False
            distances = self._distances(features, anchors)
            anchor_distances = self._distances(anchors, anchors).double()
            anchor_distances = (anchor_distances + anchor_distances.T) * 0.5
            anchor_distances.diagonal().zero_()
            targets64 = target_matrix.double()
            best_kernel = None
            for gamma in (2.0, 5.0, 10.0):
                kernel = torch.exp(-gamma * distances).double()
                landmark_kernel = torch.exp(-gamma * anchor_distances)
                kg, kr, km, kp = self._kernel_statistics(
                    kernel[nv:], targets64[nv:]
                )
                for regularization in (0.03, 0.3, 3.0):
                    coefficients = self._kernel_solve(
                        kg, kr, landmark_kernel, regularization
                    )
                    kernel_scores = (
                        kernel[:nv] @ coefficients + kp - km @ coefficients
                    ).float()
                    for mix in (0.25, 0.5, 0.75, 1.0):
                        scores = (
                            (1 - mix) * linear_validation + mix * kernel_scores
                        )
                        accuracy = (
                            scores.argmax(1) == targets[:nv]
                        ).float().mean().item()
                        loss = (
                            scores - target_matrix[:nv]
                        ).square().mean().item()
                        key = (accuracy, -loss)
                        if key > best_key:
                            best_key = key
                            best_kernel = (gamma, regularization, mix)
                    del coefficients
                    if time.monotonic() - self.started > 3650:
                        break
                del kernel, landmark_kernel, kg, kr, km, kp
                if time.monotonic() - self.started > 3650:
                    break

            if best_kernel is not None:
                gamma, regularization, mix = best_kernel
                kernel = torch.exp(-gamma * distances).double()
                landmark_kernel = torch.exp(-gamma * anchor_distances)
                kg, kr, km, kp = self._kernel_statistics(kernel, targets64)
                coefficients = self._kernel_solve(
                    kg, kr, landmark_kernel, regularization * n / nt
                )
                self.kernel_anchors = anchors
                self.kernel_anchor_norm = anchors.square().sum(1)
                self.kernel_coefficients = coefficients.float()
                self.kernel_bias = (kp - km @ coefficients).float()
                self.kernel_gamma = gamma
                self.kernel_mix = mix
                self.selected_kernel_ridge = regularization * n / nt
                self.validation_accuracy = best_key[0]
                del kernel, landmark_kernel, kg, kr, km, kp, coefficients
            del distances, anchor_distances, targets64

        del features, target_matrix
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.fit_seconds = time.monotonic() - self.started
        return self

    def _scores(self, features):
        scores = features @ self.weights + self.bias
        if self.kernel_mix:
            distances = (
                features.square().sum(1, keepdim=True)
                + self.kernel_anchor_norm[None]
                - 2 * features @ self.kernel_anchors.T
            ).clamp_min(0)
            kernel_scores = (
                torch.exp(-self.kernel_gamma * distances)
                @ self.kernel_coefficients
                + self.kernel_bias
            )
            scores = (
                (1 - self.kernel_mix) * scores
                + self.kernel_mix * kernel_scores
            )
        return scores

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if not len(images):
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant_label is not None:
            return np.full(len(images), self.constant_label, dtype=self.classes.dtype)
        if len(images) == 1:
            key = images.tobytes()
            if key in self.cache:
                result = self.cache[key]
                self.cache.move_to_end(key)
                return np.asarray([result], dtype=self.classes.dtype)
            scores = self._scores(self._features(images))
            result = self.classes[scores.argmax(1).item()]
            self.cache[key] = result
            if len(self.cache) > 2048:
                self.cache.popitem(last=False)
            return np.asarray([result], dtype=self.classes.dtype)
        predictions = []
        for start in range(0, len(images), 48):
            scores = self._scores(self._features(images[start:start + 48]))
            predictions.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(predictions)]
