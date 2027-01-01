import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=32, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self._cache = OrderedDict()

    def _images(self, images):
        a = np.ascontiguousarray(images)
        return torch.as_tensor(a, device=self.device).permute(0, 3, 1, 2).float().div_(255.0)

    def _prepare_geometry(self):
        grids = []
        centers = []
        for cell in (2, 3, 4):
            pos = torch.arange(0, 33 - 4 * cell, 4, device=self.device)
            yy, xx = torch.meshgrid(pos, pos, indexing="ij")
            yy = yy.reshape(-1)
            xx = xx.reshape(-1)
            offsets = torch.arange(4, device=self.device) * cell
            oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
            y0 = yy[:, None] + oy.reshape(1, -1)
            x0 = xx[:, None] + ox.reshape(1, -1)
            grids.append((cell, y0, x0))
            centers.append(torch.stack((yy + 2 * cell, xx + 2 * cell), dim=1))
        self._grids = grids
        centers = torch.cat(centers)
        masks = [torch.ones(len(centers), device=self.device)]
        for row in range(2):
            for col in range(2):
                masks.append(
                    (
                        ((centers[:, 0] >= 16) == bool(row))
                        & ((centers[:, 1] >= 16) == bool(col))
                    ).float()
                )
        self._region_masks = torch.stack(masks)
        self._orientation_ids = torch.arange(8, device=self.device).view(1, 8, 1, 1)

    def _descriptors(self, images):
        rgb = self._images(images)
        gray = (
            0.299 * rgb[:, 0]
            + 0.587 * rgb[:, 1]
            + 0.114 * rgb[:, 2]
        )
        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = (gray[:, :, 2:] - gray[:, :, :-2]) * 0.5
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = torch.sqrt(dx.square() + dy.square() + 1e-12)
        angle = torch.remainder(torch.atan2(dy, dx) * (8.0 / math.pi), 8.0)
        lower = torch.floor(angle)
        fraction = angle - lower
        lower = lower.long()
        upper = (lower + 1) % 8
        hist = magnitude[:, None] * (
            (self._orientation_ids == lower[:, None]).float()
            * (1.0 - fraction[:, None])
            + (self._orientation_ids == upper[:, None]).float()
            * fraction[:, None]
        )
        maps = torch.cat((hist, rgb), dim=1)
        integral = torch.zeros(
            (len(images), 11, 33, 33), device=self.device, dtype=torch.float32
        )
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        descriptors = []
        for cell, y0, x0 in self._grids:
            y1 = y0 + cell
            x1 = x0 + cell
            values = (
                integral[:, :, y1, x1]
                - integral[:, :, y0, x1]
                - integral[:, :, y1, x0]
                + integral[:, :, y0, x0]
            ) / float(cell * cell)
            values = values.permute(0, 2, 3, 1)
            h = values[..., :8].clamp_min(0).reshape(len(images), -1, 128)
            h = torch.sqrt(h / h.sum(-1, keepdim=True).clamp_min(1e-8))
            color = values[..., 8:].reshape(len(images), -1, 48)
            color = (color - 0.5) * 0.65
            descriptors.append(torch.cat((h, color), dim=-1))
        return torch.cat(descriptors, dim=1), rgb

    def _project(self, descriptors):
        return (descriptors - self.pca_mean) @ self.pca_projection

    def _refresh_gmm(self):
        self._inverse_variance = self.variances.reciprocal()
        self._mean_precision = self.means * self._inverse_variance
        self._gmm_bias = (
            self.proportions.log()
            - 0.5 * self.variances.log().sum(1)
            - 0.5 * (self.means.square() * self._inverse_variance).sum(1)
        )
        self._first_scale = (
            self.variances.rsqrt() / self.proportions.sqrt()[:, None]
        )
        self._second_scale = (
            self._inverse_variance
            / (2.0 * self.proportions).sqrt()[:, None]
        )

    def _responsibilities(self, x):
        logits = (
            x @ self._mean_precision.T
            - 0.5 * x.square() @ self._inverse_variance.T
            + self._gmm_bias
        )
        return logits.softmax(dim=-1)

    def _fit_gmm(self, x, generator, deadline):
        n, d = x.shape
        k = self.components
        indices = torch.randperm(n, generator=generator, device=self.device)[:k]
        means = x[indices].clone()
        x2 = x.square().sum(1, keepdim=True)
        for iteration in range(16):
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            for start in range(0, n, 8192):
                z = x[start:start + 8192]
                distance = (
                    x2[start:start + 8192]
                    + means.square().sum(1)[None]
                    - 2.0 * z @ means.T
                )
                assignment = distance.argmin(1)
                counts.index_add_(0, assignment, torch.ones(len(z), device=self.device))
                sums.index_add_(0, assignment, z)
            updated = sums / counts.clamp_min(1)[:, None]
            means = torch.where((counts > 0)[:, None], updated, means)

        global_variance = x.var(0, unbiased=False).clamp_min(1e-4)
        self.means = means
        self.variances = global_variance[None].repeat(k, 1)
        self.proportions = torch.full((k,), 1.0 / k, device=self.device)
        variance_floor = global_variance * 0.025 + 1e-5
        for iteration in range(28):
            self._refresh_gmm()
            mass = torch.zeros(k, device=self.device)
            first = torch.zeros((k, d), device=self.device)
            second = torch.zeros_like(first)
            for start in range(0, n, 8192):
                z = x[start:start + 8192]
                q = self._responsibilities(z)
                mass += q.sum(0)
                first += q.T @ z
                second += q.T @ z.square()
            safe_mass = mass.clamp_min(1e-5)
            means = first / safe_mass[:, None]
            variances = second / safe_mass[:, None] - means.square()
            active = mass > 1.0
            self.means = torch.where(active[:, None], means, self.means)
            self.variances = torch.where(
                active[:, None],
                torch.maximum(variances, variance_floor[None]),
                self.variances,
            )
            self.proportions = mass.clamp_min(1.0)
            self.proportions /= self.proportions.sum()
            if iteration >= 12 and time.monotonic() > deadline:
                break
        self._refresh_gmm()

    def _encode(self, images):
        descriptors, rgb = self._descriptors(images)
        z = self._project(descriptors)
        b, length, d = z.shape
        q = self._responsibilities(z.reshape(-1, d)).reshape(b, length, -1)
        means = self.means[None]
        variance = self.variances[None]
        blocks = []
        for mask in self._region_masks:
            weighted = (q * mask[None, :, None]).transpose(1, 2)
            mass = weighted.sum(-1, keepdim=True)
            first_moment = torch.bmm(weighted, z)
            second_moment = torch.bmm(weighted, z.square())
            first = (first_moment - mass * means) * self._first_scale[None]
            second = (
                second_moment
                - 2.0 * means * first_moment
                + mass * (means.square() - variance)
            ) * self._second_scale[None]
            block = torch.cat((first, second), dim=-1).reshape(b, -1)
            block = block.sign() * block.abs().sqrt()
            block /= block.norm(dim=1, keepdim=True).clamp_min(1e-8)
            blocks.append(block)
        fisher = torch.cat(blocks, dim=1) / math.sqrt(5.0)

        color_blocks = []
        for grid in (4, 8):
            cell = 32 // grid
            color = rgb.reshape(b, 3, grid, cell, grid, cell).mean((3, 5))
            color = (color - 0.5).reshape(b, -1)
            color /= color.norm(dim=1, keepdim=True).clamp_min(1e-8)
            color_blocks.append(color * 0.2)
        return torch.cat((fisher, *color_blocks), dim=1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.classes, encoded_y = np.unique(np.asarray(y_train), return_inverse=True)
        n = len(encoded_y)
        if n == 0:
            raise ValueError("Training data must not be empty.")
        if len(X_train) != n:
            raise ValueError("Images and labels must have equal lengths.")
        self._cache.clear()
        self._prepare_geometry()
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))

        sample_indices = rng.permutation(n)[:min(n, 3072)]
        samples = []
        for start in range(0, len(sample_indices), 64):
            descriptors, _ = self._descriptors(
                X_train[sample_indices[start:start + 64]]
            )
            descriptors = descriptors.reshape(-1, descriptors.shape[-1])
            take = torch.randperm(
                len(descriptors), generator=generator, device=self.device
            )[:min(3072, len(descriptors))]
            samples.append(descriptors[take])
        local = torch.cat(samples)
        del samples
        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(len(centered) - 1, 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, local.shape[1])
        values = eigenvalues[-dimensions:].clamp_min(1e-6)
        self.pca_projection = eigenvectors[:, -dimensions:] * values.rsqrt()[None]
        projected = centered @ self.pca_projection
        del local, centered, covariance, eigenvalues, eigenvectors
        self.components = min(self.components, len(projected))
        self._fit_gmm(projected, generator, started + 600.0)
        del projected

        feature_dim = 5 * 2 * self.components * dimensions + 240
        features = torch.empty(
            (2 * n, feature_dim), device=self.device, dtype=torch.float32
        )
        for start in range(0, n, 64):
            stop = min(start + 64, n)
            images = np.asarray(X_train[start:stop])
            augmented = np.concatenate((images, images[:, :, ::-1, :]), axis=0)
            f = self._encode(augmented)
            count = stop - start
            features[start:stop] = f[:count]
            features[n + start:n + stop] = f[count:]
        del f

        targets = torch.zeros(
            (2 * n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        labels = torch.as_tensor(
            np.concatenate((encoded_y, encoded_y)), device=self.device
        )
        targets.scatter_(1, labels[:, None], 1.0)

        gram = torch.zeros(
            (feature_dim, feature_dim), device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros(
            (feature_dim, len(self.classes)), device=self.device
        )
        for start in range(0, 2 * n, 2048):
            block = features[start:start + 2048]
            gram.addmm_(block.T, block)
            rhs.addmm_(block.T, targets[start:start + 2048])
        feature_sum = features.sum(0)
        target_sum = targets.sum(0)

        validation_indices = []
        for cls in range(len(self.classes)):
            candidates = np.flatnonzero(encoded_y == cls)
            rng.shuffle(candidates)
            count = min(max(len(candidates) // 20, 1), max(len(candidates) - 1, 0))
            validation_indices.extend(candidates[:count].tolist())
        validation_indices = np.asarray(validation_indices, dtype=np.int64)

        chosen_ridge = max(self.ridge, 1e-3)
        if len(validation_indices) >= 20 and time.monotonic() - started < 2700.0:
            val_idx = torch.as_tensor(validation_indices, device=self.device)
            both_idx = torch.cat((val_idx, val_idx + n))
            validation = features[both_idx]
            validation_targets = targets[both_idx]
            train_count = 2 * n - len(both_idx)
            train_mean = (feature_sum - validation.sum(0)) / train_count
            target_mean = (target_sum - validation_targets.sum(0)) / train_count
            train_rhs = (
                rhs
                - validation.T @ validation_targets
                - train_count * train_mean[:, None] * target_mean[None]
            )
            train_gram = gram.clone()
            train_gram.addmm_(validation.T, validation, beta=1.0, alpha=-1.0)
            train_gram.addr_(train_mean, train_mean, alpha=-float(train_count))
            validation_centered = (
                validation[:len(val_idx)] + validation[len(val_idx):]
            ) * 0.5 - train_mean
            val_labels = torch.as_tensor(encoded_y[validation_indices], device=self.device)
            best_accuracy = -1.0
            candidates = sorted(set((0.1, chosen_ridge, 10.0)))
            for strength in candidates:
                regularized = train_gram.clone()
                regularized.diagonal().add_(strength)
                factor = torch.linalg.cholesky(regularized)
                del regularized
                weights = torch.cholesky_solve(train_rhs, factor)
                del factor
                scores = validation_centered @ weights + target_mean
                accuracy = (scores.argmax(1) == val_labels).float().mean().item()
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    chosen_ridge = strength
                del weights, scores
                if time.monotonic() - started > 3400.0:
                    break
            del train_gram, train_rhs, validation, validation_targets
            del validation_centered

        feature_mean = feature_sum / (2 * n)
        target_mean = target_sum / (2 * n)
        gram.addr_(feature_mean, feature_mean, alpha=-float(2 * n))
        rhs -= (2 * n) * feature_mean[:, None] * target_mean[None]
        gram.diagonal().add_(chosen_ridge)
        del features, targets
        factor = torch.linalg.cholesky(gram)
        del gram
        self.weights = torch.cholesky_solve(rhs, factor)
        self.intercept = target_mean - feature_mean @ self.weights
        self.selected_ridge = chosen_ridge
        del factor, rhs
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        key = None
        if len(images) == 1:
            key = images[0].tobytes()
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return np.asarray([cached], dtype=self.classes.dtype)

        result = []
        for start in range(0, len(images), 64):
            batch = images[start:start + 64]
            count = len(batch)
            augmented = np.concatenate((batch, batch[:, :, ::-1, :]), axis=0)
            features = self._encode(augmented)
            scores = features @ self.weights
            scores = (scores[:count] + scores[count:]) * 0.5 + self.intercept
            indices = scores.argmax(1).cpu().numpy()
            result.append(self.classes[indices])
        result = np.concatenate(result)
        if key is not None:
            self._cache[key] = result[0]
            if len(self._cache) > 1024:
                self._cache.popitem(last=False)
        return result
