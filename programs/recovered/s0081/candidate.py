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
        self.landmark_count = 3072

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
        orientation = torch.remainder(torch.atan2(dy, dx) * (8.0 / math.pi), 8.0)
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
                    :, :,
                    iy * cell:iy * cell + extent:2,
                    ix * cell:ix * cell + extent:2,
                ]
                for iy in range(4)
                for ix in range(4)
            ]
            cells = torch.stack(pieces, -1).permute(0, 2, 3, 4, 1)
            cells = cells.reshape(len(images), -1, 16, 11)
            hist = cells[..., :8].reshape(len(images), -1, 128).clamp_min(0)
            hist = hist / hist.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            hist = hist.clamp_max(0.2)
            hist = (hist / hist.sum(-1, keepdim=True).clamp_min(1e-8)).sqrt()
            color = cells[..., 8:]
            relative = color - color.mean(2, keepdim=True)
            descriptors.append(torch.cat((
                hist,
                (color - 0.5).flatten(2) * 0.20,
                relative.flatten(2) * 0.35,
            ), -1))
        local = torch.cat(descriptors, 1)
        if not auxiliary:
            return local
        color8 = rgb.reshape(-1, 3, 8, 4, 8, 4).mean((3, 5))
        absolute = (color8 - 0.5).flatten(1)
        relative = (color8 - color8.mean((2, 3), keepdim=True)).flatten(1)
        hist8 = hog.reshape(-1, 8, 8, 4, 8, 4).mean((3, 5))
        hist8 = hist8.clamp_min(0).sqrt().flatten(1)
        parts = []
        for value, weight in ((absolute, 0.25), (relative, 0.20), (hist8, 0.15)):
            parts.append(
                value / value.norm(dim=1, keepdim=True).clamp_min(1e-8) * weight
            )
        return local, torch.cat(parts, 1)

    def _prepare_geometry(self):
        positions = []
        for cell in (2, 3, 4):
            axis = torch.arange(0, 33 - 4 * cell, 2, device=self.device).float()
            axis += (4 * cell - 1) / 2.0
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            positions.append(torch.stack((yy.flatten(), xx.flatten()), 1))
        positions = torch.cat(positions)
        masks = [torch.ones(len(positions), device=self.device)]
        for iy in range(2):
            for ix in range(2):
                masks.append((
                    ((positions[:, 0] >= 16) == bool(iy))
                    & ((positions[:, 1] >= 16) == bool(ix))
                ).float())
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
        selection = torch.randperm(count, generator=generator, device=self.device)[:k]
        means = data[selection].clone()
        variance_floor = data.var(0, unbiased=False).clamp_min(1e-6) * 0.035
        squared_norm = data.square().sum(1, keepdim=True)
        for _ in range(20):
            distances = squared_norm + means.square().sum(1)[None] - 2 * data @ means.T
            labels = distances.argmin(1)
            counts = torch.bincount(labels, minlength=k).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, labels, data)
            replacements = torch.randint(count, (k,), generator=generator, device=self.device)
            means = torch.where(
                (counts == 0)[:, None],
                data[replacements],
                sums / counts.clamp_min(1)[:, None],
            )
        distances = squared_norm + means.square().sum(1)[None] - 2 * data @ means.T
        labels = distances.argmin(1)
        counts = torch.bincount(labels, minlength=k).float()
        sums = torch.zeros_like(means)
        sums2 = torch.zeros_like(means)
        sums.index_add_(0, labels, data)
        sums2.index_add_(0, labels, data.square())
        self.means = torch.where(
            (counts > 0)[:, None], sums / counts.clamp_min(1)[:, None], means
        )
        self.variances = torch.maximum(
            sums2 / counts.clamp_min(1)[:, None] - self.means.square(), variance_floor
        )
        self.mixture_weights = counts.clamp_min(1) / counts.clamp_min(1).sum()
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
        local, auxiliary = self._descriptors(images, True)
        projected = (local - self.pca_mean) @ self.projection
        q = self._responsibilities(projected)
        regional_q = q[:, None] * self.spatial_masks[None, :, :, None]
        mass = regional_q.sum(2)[..., None]
        first_moment = regional_q.transpose(-1, -2) @ projected[:, None]
        second_moment = regional_q.transpose(-1, -2) @ projected.square()[:, None]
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
        fisher = (fisher * self.region_weights).flatten(1)
        fisher /= fisher.norm(dim=1, keepdim=True).clamp_min(1e-8)
        features = torch.cat((fisher, auxiliary), 1)
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _features(self, images):
        images = torch.as_tensor(
            np.ascontiguousarray(images), device=self.device, dtype=torch.uint8
        )
        n = len(images)
        features = self._view_features(torch.cat((images, images.flip(2)), 0))
        features = (features[:n] + features[n:]) * 0.5
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _solve(self, gram, rhs, regularization):
        matrix = (gram + gram.T) * 0.5
        matrix.diagonal().add_(float(regularization))
        factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, factor)

    def _kernel(self, features):
        similarity = (features @ self.landmarks.T).clamp(-1.0, 1.0)
        # A positive definite multiscale Gaussian kernel on normalized FVs.
        similarity = (similarity - 1.0).mul_(3.0).exp_()
        return 0.5 * (similarity + similarity.square())

    def _quality(self, scores, targets, onehot):
        correct = int((scores.argmax(1) == targets).sum().item())
        loss = float((scores - onehot).square().mean().item())
        return correct, -loss

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self.started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            free, total = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, int(0.1 * total))
            budget = min(total - reserve, free - reserve)
            if budget <= 0:
                raise RuntimeError("Insufficient GPU memory after the required reserve.")
            torch.cuda.set_per_process_memory_fraction(budget / total)
        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.cache = OrderedDict()
        self.kernel_alpha = 0.0
        self.constant_label = self.classes[0] if len(self.classes) == 1 else None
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
                device=self.device, dtype=torch.uint8,
            )
            local = self._descriptors(batch)
            indices = torch.randint(
                local.shape[1], (len(batch), 96),
                generator=generator, device=self.device,
            )
            samples.append(local.gather(
                1, indices[..., None].expand(-1, -1, local.shape[-1])
            ).reshape(-1, local.shape[-1]))
        data = torch.cat(samples)
        del samples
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
        validation_indices, training_indices = [], []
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
        nv = len(validation_indices)
        nt = n - nv
        targets = torch.as_tensor(encoded[order], device=self.device, dtype=torch.long)
        onehot = torch.zeros((n, len(self.classes)), device=self.device)
        onehot.scatter_(1, targets[:, None], 1)
        probe = self._features(images[order[:1]])
        width = probe.shape[1]
        features = torch.empty((n, width), device=self.device)
        features[:1] = probe
        del probe
        for start in range(1, n, 48):
            stop = min(n, start + 48)
            features[start:stop] = self._features(images[order[start:stop]])

        kernel_features = None
        whitening = None
        if nv and time.monotonic() - self.started < 2500:
            m = min(self.landmark_count, nt)
            chosen = rng.choice(nt, size=m, replace=False) + nv
            self.landmarks = features[
                torch.as_tensor(chosen, device=self.device)
            ].clone()
            landmark_kernel = self._kernel(self.landmarks)
            landmark_kernel = (landmark_kernel + landmark_kernel.T) * 0.5
            vals, vecs = torch.linalg.eigh(landmark_kernel.double())
            keep = vals > max(float(vals[-1].item()) * 1e-7, 1e-7)
            whitening = (
                vecs[:, keep] * vals[keep].rsqrt()[None]
            ).float()
            del vals, vecs, landmark_kernel
            kernel_features = torch.empty(
                (n, whitening.shape[1]), device=self.device
            )
            for start in range(0, n, 512):
                stop = min(n, start + 512)
                kernel_features[start:stop] = self._kernel(features[start:stop]) @ whitening

        mean = features[nv:].mean(0)
        features -= mean
        prior = onehot[nv:].mean(0)
        gram = features[nv:].T @ features[nv:]
        rhs = features[nv:].T @ (onehot[nv:] - prior)
        scale = max(nt / 36000.0, 0.02)
        candidates = (
            [0.5 * scale, 2 * scale, 8 * scale, 0.1 * scale, 32 * scale]
            if self.ridge is None else [max(float(self.ridge), 1e-6)]
        )
        if nv == 0:
            candidates = candidates[:1]
        best_quality = (-1, -float("inf"))
        best_ridge = candidates[0]
        validation_scores = None
        for regularization in candidates:
            weights = self._solve(gram, rhs, regularization)
            scores = features[:nv] @ weights + prior if nv else None
            quality = self._quality(scores, targets[:nv], onehot[:nv]) if nv else (0, 0)
            if quality > best_quality:
                best_quality = quality
                best_ridge = regularization
                validation_scores = scores.clone() if nv else None
            del weights
            if time.monotonic() - self.started > 3250:
                break
        if nv:
            gram.add_(features[:nv].T @ features[:nv])
        full_prior = onehot.mean(0)
        shift = features.mean(0)
        gram -= n * torch.outer(shift, shift)
        rhs = features.T @ onehot - n * shift[:, None] * full_prior[None]
        self.selected_ridge = float(best_ridge * n / max(nt, 1))
        self.weights = self._solve(gram, rhs, self.selected_ridge)
        self.bias = full_prior - (mean + shift) @ self.weights
        del features, gram, rhs

        if kernel_features is not None and time.monotonic() - self.started < 3650:
            kernel_mean = kernel_features[nv:].mean(0)
            kernel_features -= kernel_mean
            gram = kernel_features[nv:].T @ kernel_features[nv:]
            rhs = kernel_features[nv:].T @ (onehot[nv:] - prior)
            best_kernel_ridge = None
            selected_quality = best_quality
            for regularization in (0.01, 0.1, 1.0, 0.001, 10.0):
                regularization *= scale
                weights = self._solve(gram, rhs, regularization)
                scores = kernel_features[:nv] @ weights + prior
                for alpha in (0.15, 0.30, 0.50, 0.70, 1.0):
                    blended = validation_scores * (1 - alpha) + scores * alpha
                    quality = self._quality(blended, targets[:nv], onehot[:nv])
                    if quality > selected_quality:
                        selected_quality = quality
                        best_kernel_ridge = regularization
                        self.kernel_alpha = alpha
                del weights
                if time.monotonic() - self.started > 3850:
                    break
            if best_kernel_ridge is not None:
                gram += kernel_features[:nv].T @ kernel_features[:nv]
                shift = kernel_features.mean(0)
                gram -= n * torch.outer(shift, shift)
                rhs = kernel_features.T @ onehot - n * shift[:, None] * full_prior[None]
                weights = self._solve(gram, rhs, best_kernel_ridge * n / max(nt, 1))
                self.kernel_bias = full_prior - (kernel_mean + shift) @ weights
                # Fold the Nyström transform into the classifier for inference.
                self.kernel_weights = whitening @ weights
                self.selected_kernel_ridge = float(best_kernel_ridge * n / max(nt, 1))
                best_quality = selected_quality
                del weights
            del gram, rhs
        del kernel_features, whitening
        if self.kernel_alpha == 0 and hasattr(self, "landmarks"):
            del self.landmarks
        self.validation_accuracy = best_quality[0] / nv if nv else 0.0
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.fit_seconds = time.monotonic() - self.started
        return self

    def _scores(self, features):
        scores = features @ self.weights + self.bias
        if self.kernel_alpha:
            kernel_scores = self._kernel(features) @ self.kernel_weights + self.kernel_bias
            scores = scores * (1 - self.kernel_alpha) + kernel_scores * self.kernel_alpha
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
                result = self.cache[key]
                self.cache.move_to_end(key)
            else:
                features = self._features(images)
                index = self._scores(features).argmax(1).item()
                result = self.classes[index]
                self.cache[key] = result
                if len(self.cache) > 1024:
                    self.cache.popitem(last=False)
            return np.asarray([result], dtype=self.classes.dtype)
        predictions = []
        for start in range(0, len(images), 48):
            features = self._features(images[start:start + 48])
            predictions.append(self._scores(features).argmax(1).cpu().numpy())
        return self.classes[np.concatenate(predictions)]
