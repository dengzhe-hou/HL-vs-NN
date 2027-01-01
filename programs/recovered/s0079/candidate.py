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
        orientation = torch.remainder(
            torch.atan2(dy, dx) * (8.0 / math.pi), 8.0
        )
        lower = orientation.floor().long()
        fraction = orientation - lower
        hog = torch.zeros(
            (len(images), 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hog.scatter_add_(1, lower, magnitude * (1.0 - fraction))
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
            ) / float(cell * cell)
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
            cells = cells.permute(0, 2, 3, 4, 1).reshape(
                len(images), -1, 16, 11
            )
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
            (
                (color8 - color8.mean((2, 3), keepdim=True)).flatten(1),
                0.20,
            ),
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
            ).float() + (4 * cell - 1) / 2.0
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
        selection = torch.randperm(
            count, generator=generator, device=self.device
        )[:k]
        means = data[selection].clone()
        floor = data.var(0, unbiased=False).clamp_min(1e-6) * 0.035
        squared_norm = data.square().sum(1, keepdim=True)
        for _ in range(20):
            distances = (
                squared_norm + means.square().sum(1)[None] - 2 * data @ means.T
            )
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
        self.means = torch.where(
            (counts > 0)[:, None],
            sums / counts.clamp_min(1)[:, None],
            means,
        )
        self.variances = torch.maximum(
            sums2 / counts.clamp_min(1)[:, None] - self.means.square(), floor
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
                sums2 / mass[:, None] - self.means.square(), floor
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
            np.ascontiguousarray(images), device=self.device, dtype=torch.uint8
        )
        batch = len(images)
        features = self._view_features(torch.cat((images, images.flip(2)), 0))
        features = (features[:batch] + features[batch:]) * 0.5
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        matrix.diagonal().add_(float(regularization))
        factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, factor)

    def _kernel(self, x, anchors):
        similarity = (x @ anchors.T).clamp(-1.0, 1.0) - 1.0
        return 0.5 * torch.exp(2.0 * similarity) + 0.5 * torch.exp(
            5.0 * similarity
        )

    def _fit_nonlinear(self, features, target_matrix, targets, nv, rng):
        n = len(features)
        nt = n - nv
        nc = target_matrix.shape[1]
        m = min(4096, nt)
        # All landmarks come from the internal training partition.
        selected = rng.choice(nt, size=m, replace=False) + nv
        anchors = features[
            torch.as_tensor(selected, device=self.device, dtype=torch.long)
        ].clone()
        landmark_kernel = self._kernel(anchors, anchors)
        landmark_kernel = (landmark_kernel + landmark_kernel.T) * 0.5
        landmark_kernel.diagonal().add_(0.002)
        factor = torch.linalg.cholesky(landmark_kernel)
        del landmark_kernel
        mapped = torch.empty((n, m), device=self.device)
        for start in range(0, n, 512):
            cross = self._kernel(features[start:start + 512], anchors)
            mapped[start:start + len(cross)] = torch.linalg.solve_triangular(
                factor, cross.T.contiguous(), upper=False
            ).T
        mean = mapped[nv:].mean(0)
        mapped -= mean
        prior = target_matrix[nv:].mean(0)
        gram = mapped[nv:].T @ mapped[nv:]
        rhs = mapped[nv:].T @ (target_matrix[nv:] - prior)
        scale = max(nt / 36000.0, 0.02)
        best = None
        for regularization in (0.01, 0.05, 0.2, 0.8, 3.2):
            reg = regularization * scale
            weights = self._solve(gram, rhs, reg)
            nonlinear = mapped[:nv] @ weights + prior
            for blend in (0.15, 0.30, 0.50, 0.75, 1.0):
                scores = self._validation_scores * (1 - blend) + nonlinear * blend
                correct = int((scores.argmax(1) == targets[:nv]).sum().item())
                loss = float((scores - target_matrix[:nv]).square().mean().item())
                key = (correct, -loss)
                if best is None or key > best[0]:
                    best = (key, reg, blend)
            del weights
        baseline = (
            int((self._validation_scores.argmax(1) == targets[:nv]).sum().item()),
            -float(
                (self._validation_scores - target_matrix[:nv])
                .square().mean().item()
            ),
        )
        if best[0] <= baseline:
            return None

        regularization, blend = best[1], best[2]
        gram += mapped[:nv].T @ mapped[:nv]
        shift = mapped.mean(0)
        full_prior = target_matrix.mean(0)
        gram -= n * torch.outer(shift, shift)
        rhs = mapped.T @ target_matrix
        rhs -= n * shift[:, None] * full_prior[None]
        weights = self._solve(gram, rhs, regularization * n / nt)
        bias = full_prior - (mean + shift) @ weights
        # Collapse the whitening map into the output coefficients.
        alpha = torch.linalg.solve_triangular(
            factor.T, weights, upper=True
        )
        return anchors, alpha, bias, blend, best[0][0] / nv

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self.started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            free, total = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, int(0.1 * total))
            torch.cuda.set_per_process_memory_fraction(
                max(0.01, (total - reserve) / total)
            )

        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        if len(labels) == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(images) != len(labels):
            raise ValueError("Image and label counts must match.")
        self.classes, encoded = np.unique(labels, return_inverse=True)
        n = len(labels)
        self.cache = OrderedDict()
        self.constant_label = self.classes[0] if len(self.classes) == 1 else None
        self.kernel_blend = 0.0
        if self.constant_label is not None:
            self.fit_seconds = time.monotonic() - self.started
            return self

        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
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
        del samples, local, batch
        self.pca_mean = data.mean(0)
        data -= self.pca_mean
        covariance = (data.T @ data).double() / max(len(data) - 1, 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimension = min(self.dims, data.shape[1], len(data))
        self.dims = dimension
        values = eigenvalues[-dimension:].flip(0).float()
        vectors = eigenvectors[:, -dimension:].flip(1).float()
        floor = values[0].clamp_min(1e-8) * 1e-4
        self.projection = vectors * values.clamp_min(floor).pow(-0.25)
        projected = data @ self.projection
        del data, covariance, eigenvalues, eigenvectors, values, vectors
        self._fit_mixture(projected, generator)
        del projected

        validation, training = [], []
        for cls in range(len(self.classes)):
            indices = np.flatnonzero(encoded == cls)
            rng.shuffle(indices)
            nv_cls = max(1, round(0.1 * len(indices))) if len(indices) > 1 else 0
            validation.extend(indices[:nv_cls])
            training.extend(indices[nv_cls:])
        validation = np.asarray(validation, dtype=np.int64)
        training = np.asarray(training, dtype=np.int64)
        rng.shuffle(validation)
        rng.shuffle(training)
        order = np.concatenate((validation, training))
        nv = len(validation)
        nt = n - nv
        targets = torch.as_tensor(encoded[order], device=self.device)
        probe = self._features(images[order[:1]])
        width = probe.shape[1]

        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, int(0.1 * total))
            estimated = 4 * n * width + 16 * width * width + 2 * 1024**3
            if free - reserve < estimated:
                raise RuntimeError(
                    "Insufficient GPU memory while preserving the required reserve."
                )

        features = torch.empty((n, width), device=self.device)
        features[:1] = probe
        del probe
        for start in range(1, n, 48):
            stop = min(n, start + 48)
            features[start:stop] = self._features(images[order[start:stop]])
        target_matrix = torch.zeros((n, len(self.classes)), device=self.device)
        target_matrix.scatter_(1, targets[:, None], 1.0)

        mean = features[nv:].mean(0)
        prior = target_matrix[nv:].mean(0)
        # Center through rank-one corrections without modifying stored features.
        gram = features[nv:].T @ features[nv:]
        gram -= nt * torch.outer(mean, mean)
        rhs = features[nv:].T @ target_matrix[nv:]
        rhs -= nt * mean[:, None] * prior[None]
        scale = max(nt / 36000.0, 0.02)
        candidates = (
            [0.5 * scale, 2.0 * scale, 8.0 * scale, 0.1 * scale, 32.0 * scale]
            if self.ridge is None
            else [max(float(self.ridge), 1e-6)]
        )
        if nv == 0:
            candidates = candidates[:1]
        best_key = None
        best_regularization = candidates[0]
        for regularization in candidates:
            weights = self._solve(gram, rhs, regularization)
            if nv:
                scores = features[:nv] @ weights + prior - mean @ weights
                key = (
                    int((scores.argmax(1) == targets[:nv]).sum().item()),
                    -float((scores - target_matrix[:nv]).square().mean().item()),
                )
            else:
                scores = None
                key = (0, 0.0)
            if best_key is None or key > best_key:
                best_key = key
                best_regularization = regularization
                self._validation_scores = scores.clone() if nv else None
            del weights
            if time.monotonic() - self.started > 3100:
                break

        full_mean = features.mean(0)
        full_prior = target_matrix.mean(0)
        gram += nt * torch.outer(mean, mean)
        if nv:
            gram += features[:nv].T @ features[:nv]
        gram -= n * torch.outer(full_mean, full_mean)
        rhs = features.T @ target_matrix
        rhs -= n * full_mean[:, None] * full_prior[None]
        final_regularization = best_regularization * n / nt
        self.weights = self._solve(gram, rhs, final_regularization)
        self.bias = full_prior - full_mean @ self.weights
        self.selected_ridge = float(final_regularization)
        self.validation_accuracy = best_key[0] / nv if nv else None
        del gram, rhs

        # A validation-selected nonlinear kernel complements the linear FV model.
        if nv and nt >= 64 and time.monotonic() - self.started < 2900:
            result = self._fit_nonlinear(
                features, target_matrix, targets, nv, rng
            )
            if result is not None:
                (
                    self.anchors,
                    self.kernel_alpha,
                    self.kernel_bias,
                    self.kernel_blend,
                    self.validation_accuracy,
                ) = result
                self.weights *= 1.0 - self.kernel_blend
                self.bias *= 1.0 - self.kernel_blend
                self.kernel_alpha *= self.kernel_blend
                self.bias += self.kernel_blend * self.kernel_bias
                self.anchors_t = self.anchors.T.contiguous()
                del self.anchors, self.kernel_bias

        del features, target_matrix, targets, self._validation_scores
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.fit_seconds = time.monotonic() - self.started
        return self

    def _scores(self, images):
        features = self._features(images)
        scores = features @ self.weights + self.bias
        if self.kernel_blend:
            similarity = (features @ self.anchors_t).clamp(-1.0, 1.0) - 1.0
            kernel = (
                torch.exp(2.0 * similarity) + torch.exp(5.0 * similarity)
            ) * 0.5
            scores += kernel @ self.kernel_alpha
        return scores

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant_label is not None:
            return np.full(len(images), self.constant_label, dtype=self.classes.dtype)
        if len(images) == 1:
            key = images.tobytes()
            if key in self.cache:
                value = self.cache[key]
                self.cache.move_to_end(key)
                return np.asarray([value], dtype=self.classes.dtype)
            index = self._scores(images).argmax(1).item()
            value = self.classes[index]
            self.cache[key] = value
            if len(self.cache) > 1024:
                self.cache.popitem(last=False)
            return np.asarray([value], dtype=self.classes.dtype)
        output = []
        for start in range(0, len(images), 48):
            indices = self._scores(images[start:start + 48]).argmax(1)
            output.append(indices.cpu().numpy())
        return self.classes[np.concatenate(output)]
