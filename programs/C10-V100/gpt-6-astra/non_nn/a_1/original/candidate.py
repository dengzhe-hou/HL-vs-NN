import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=24, ridge=3.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self.dictionary_size = 256
        self.cache = OrderedDict()

    @staticmethod
    def _normalize(x, dim=-1):
        return x / x.square().sum(dim=dim, keepdim=True).clamp_min(1e-12).sqrt()

    @staticmethod
    def _windows(x, size, stride):
        return (
            x.unfold(2, size, stride)
            .unfold(3, size, stride)
            .permute(0, 2, 3, 1, 4, 5)
            .contiguous()
        )

    @staticmethod
    def _pool(x, size):
        b, c, h, w = x.shape
        return x.reshape(b, c, size, h // size, size, w // size).mean((3, 5))

    def _images(self, x):
        return (
            torch.as_tensor(np.ascontiguousarray(x), device=self.device)
            .permute(0, 3, 1, 2)
            .float()
            .mul_(1.0 / 255.0)
        )

    def _local(self, rgb):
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

        magnitude = (dx.square() + dy.square() + 1e-12).sqrt()
        angle = torch.remainder(torch.atan2(dy, dx), math.pi) * (8.0 / math.pi)
        lower = angle.floor().long()
        fraction = angle - lower
        hist = torch.zeros(
            len(rgb), 8, 32, 32, device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(
            1,
            (lower % 8).unsqueeze(1),
            (magnitude * (1.0 - fraction)).unsqueeze(1),
        )
        hist.scatter_add_(
            1,
            ((lower + 1) % 8).unsqueeze(1),
            (magnitude * fraction).unsqueeze(1),
        )
        cells = hist.reshape(len(rgb), 8, 16, 2, 16, 2).mean((3, 5))
        hog = self._windows(cells, 4, 1).reshape(len(rgb), 169, 128)
        hog = self._normalize(self._normalize(hog).clamp_max(0.2))
        color_cells = rgb.reshape(len(rgb), 3, 16, 2, 16, 2).mean((3, 5))
        color = self._windows(color_cells, 4, 1).reshape(len(rgb), 169, 48)
        return torch.cat((hog, (color - 0.5) * 0.5), dim=-1)

    def _raw_patches(self, rgb, size):
        side = (32 - size) // 2 + 1
        patches = self._windows(rgb, size, 2).reshape(
            len(rgb), side * side, 3 * size * size
        )
        patches = patches - patches.mean(dim=-1, keepdim=True)
        return patches / (
            patches.square().mean(dim=-1, keepdim=True) + 0.01
        ).sqrt()

    @staticmethod
    def _distances(x, centers):
        return (
            x.square().sum(1, keepdim=True)
            + centers.square().sum(1).unsqueeze(0)
            - 2.0 * (x @ centers.T)
        ).clamp_min_(0)

    def _kmeans(self, x, count, iterations, spherical=False):
        ids = torch.randperm(
            len(x), device=self.device, generator=self.generator
        )[:count]
        centers = x[ids].clone()
        if spherical:
            centers = self._normalize(centers)
        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            masses = torch.zeros(count, device=self.device)
            for start in range(0, len(x), 4096):
                z = x[start:start + 4096]
                if spherical:
                    assignment = (z @ centers.T).argmax(1)
                else:
                    assignment = self._distances(z, centers).argmin(1)
                sums.index_add_(0, assignment, z)
                masses.index_add_(
                    0, assignment, torch.ones(len(z), device=self.device)
                )
            updated = sums / masses.clamp_min(1).unsqueeze(1)
            empty = masses < 1
            updated[empty] = centers[empty]
            centers = self._normalize(updated) if spherical else updated
        return centers

    def _set_gmm(self, means, variances, weights):
        self.g_means = means
        self.g_variances = variances
        self.g_weights = weights
        self.g_inv = variances.reciprocal()
        self.g_mean_inv = means * self.g_inv
        self.g_constant = (
            weights.log()
            - 0.5 * variances.log().sum(1)
            - 0.5 * (means.square() * self.g_inv).sum(1)
        )
        self.g_std = variances.sqrt()
        self.g_first_scale = weights.rsqrt()[:, None] / self.g_std
        self.g_second_scale = (2.0 * weights).rsqrt()[:, None]

    def _responsibilities(self, x):
        return (
            -0.5 * (x.square() @ self.g_inv.T)
            + x @ self.g_mean_inv.T
            + self.g_constant
        ).softmax(dim=-1)

    def _region_masks(self, side, grids):
        coordinates = torch.arange(side, device=self.device)
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        regions = []
        for grid in grids:
            for row in range(grid):
                for col in range(grid):
                    regions.append(
                        (
                            (yy * grid // side == row)
                            & (xx * grid // side == col)
                        ).flatten()
                    )
        return torch.stack(regions)

    def _learn(self, X, rng):
        sample_ids = rng.choice(len(X), min(1600, len(X)), replace=False)
        local_samples = []
        patch_samples = {6: [], 10: []}
        for start in range(0, len(sample_ids), 64):
            rgb = self._images(X[sample_ids[start:start + 64]])
            local = self._local(rgb).reshape(-1, 176)
            ids = torch.randperm(
                len(local), device=self.device, generator=self.generator
            )[:4096]
            local_samples.append(local[ids])
            for size in (6, 10):
                raw = self._raw_patches(rgb, size).reshape(-1, 3 * size * size)
                ids = torch.randperm(
                    len(raw), device=self.device, generator=self.generator
                )[:3072]
                patch_samples[size].append(raw[ids])

        local = torch.cat(local_samples)
        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(len(centered) - 1, 1)
        values, vectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, local.shape[1], max(1, len(local) - 1))
        self.pca_matrix = vectors[:, -dimensions:] / (
            values[-dimensions:].clamp_min(1e-7) + 0.002
        ).sqrt()
        projected = (centered @ self.pca_matrix)[:65000].contiguous()
        count = min(self.components, len(projected))
        means = self._kmeans(projected, count, 14)
        variance = projected.var(0, unbiased=False).clamp_min(0.05)
        variances = variance.expand(count, -1).clone()
        weights = torch.full((count,), 1.0 / count, device=self.device)
        self._set_gmm(means, variances, weights)
        for _ in range(26):
            mass = torch.zeros(count, device=self.device)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for start in range(0, len(projected), 8192):
                z = projected[start:start + 8192]
                q = self._responsibilities(z)
                mass += q.sum(0)
                first.addmm_(q.T, z)
                second.addmm_(q.T, z.square())
            mass.clamp_min_(1e-4)
            means = first / mass[:, None]
            variances = (
                second / mass[:, None] - means.square()
            ).clamp_min(0.03)
            weights = mass / mass.sum()
            self._set_gmm(means, variances, weights)

        self.patch_models = []
        for size in (6, 10):
            raw = torch.cat(patch_samples[size])
            mean = raw.mean(0)
            raw = raw - mean
            covariance = raw.T @ raw / max(len(raw) - 1, 1)
            values, vectors = torch.linalg.eigh(covariance)
            zca = (
                vectors * (values.clamp_min(0) + 0.08).rsqrt()
            ) @ vectors.T
            whitened = self._normalize(raw @ zca)
            dictionary = self._kmeans(
                whitened,
                min(self.dictionary_size, len(whitened)),
                25,
                spherical=True,
            ).T.contiguous()
            side = (32 - size) // 2 + 1
            mean_regions = self._region_masks(side, (4,)).float()
            mean_regions /= mean_regions.sum(1, keepdim=True)
            max_regions = self._region_masks(side, (2,))
            self.patch_models.append(
                {
                    "size": size,
                    "mean": mean,
                    "zca": zca,
                    "dictionary": dictionary,
                    "mean_regions": mean_regions,
                    "max_regions": max_regions,
                }
            )

        self.fisher_masks = self._region_masks(13, (1, 2)).float()
        self.fisher_masks /= self.fisher_masks.sum(1, keepdim=True)

    def _fisher(self, rgb):
        b = len(rgb)
        local = (self._local(rgb) - self.pca_mean) @ self.pca_matrix
        q = self._responsibilities(local)
        k = q.shape[-1]
        r = len(self.fisher_masks)
        responsibilities = (
            q.transpose(1, 2)[:, None, :, :]
            * self.fisher_masks[None, :, None, :]
        ).reshape(b, r * k, 169)
        mass = responsibilities.sum(-1).reshape(b, r, k, 1)
        first_moment = (responsibilities @ local).reshape(b, r, k, -1)
        second_moment = (responsibilities @ local.square()).reshape(
            b, r, k, -1
        )
        first = (
            first_moment - mass * self.g_means
        ) * self.g_first_scale
        second = (
            (
                second_moment
                - 2.0 * first_moment * self.g_means
                + mass * self.g_means.square()
            ) * self.g_inv - mass
        ) * self.g_second_scale
        feature = torch.cat((first, second), dim=-1).reshape(b, r, -1)
        feature = feature.sign() * feature.abs().sqrt()
        return self._normalize(self._normalize(feature).reshape(b, -1))

    def _dictionary_features(self, rgb, model):
        raw = self._raw_patches(rgb, model["size"])
        whitened = self._normalize((raw - model["mean"]) @ model["zca"])
        activation = (
            whitened @ model["dictionary"] - 0.18
        ).clamp_min_(0)
        average = model["mean_regions"].unsqueeze(0) @ activation
        maxima = torch.stack(
            [
                activation[:, region].amax(1)
                for region in model["max_regions"]
            ],
            dim=1,
        )
        feature = torch.cat((average, maxima * 0.5), dim=1)
        feature = feature.flatten(1).clamp_min_(0).sqrt_()
        return self._normalize(feature)

    def _encode_tensor(self, rgb):
        fisher = self._fisher(rgb)
        dictionaries = [
            self._dictionary_features(rgb, model) * (1.0 / math.sqrt(2.0))
            for model in self.patch_models
        ]
        mean4 = self._pool(rgb, 4)
        std4 = (
            self._pool(rgb.square(), 4) - mean4.square()
        ).clamp_min(1e-8).sqrt()
        colors = torch.cat(
            (
                (mean4 - 0.5).flatten(1),
                (self._pool(rgb, 8) - 0.5).flatten(1) * 0.5,
                std4.flatten(1) * 0.5,
            ),
            dim=1,
        )
        colors = self._normalize(colors) * 0.35
        return torch.cat([fisher] + dictionaries + [colors], dim=1)

    def _encode(self, X):
        rgb = self._images(X)
        b = len(rgb)
        combined = torch.cat((rgb, rgb.flip(-1)), dim=0)
        features = self._encode_tensor(combined)
        return (features[:b] + features[b:]) * 0.5

    def _statistics(self, features, labels, indices):
        dimension = features.shape[1]
        gram = torch.zeros(dimension, dimension, device=self.device)
        rhs = torch.zeros(dimension, len(self.classes), device=self.device)
        total = torch.zeros(dimension, device=self.device)
        counts = torch.zeros(len(self.classes), device=self.device)
        for start in range(0, len(indices), 512):
            ids = indices[start:start + 512]
            z = features[ids].to(self.device, dtype=torch.float32)
            target = torch.as_tensor(labels[ids], device=self.device)
            one_hot = torch.zeros(
                len(ids), len(self.classes), device=self.device
            )
            one_hot.scatter_(1, target[:, None], 1.0)
            gram.addmm_(z.T, z)
            rhs.addmm_(z.T, one_hot)
            total += z.sum(0)
            counts += one_hot.sum(0)
        return gram, rhs, total, counts

    def _solve(self, gram, rhs, total, counts, ridge):
        n = counts.sum()
        center = total / n
        regularized = gram.clone()
        regularized.addmm_(
            total[:, None], center[None, :], alpha=-1.0
        )
        regularized.diagonal().add_(max(float(ridge), 1e-4))
        centered_rhs = rhs - center[:, None] * counts[None, :]
        factor, info = torch.linalg.cholesky_ex(regularized)
        del regularized
        if int(info.item()) != 0:
            raise RuntimeError("Ridge system is not positive definite.")
        weights = torch.cholesky_solve(centered_rhs, factor)
        intercept = counts / n - center @ weights
        return weights, intercept

    def _validation_score(self, features, labels, ids, weights, intercept):
        correct = 0
        for start in range(0, len(ids), 512):
            selected = ids[start:start + 512]
            z = features[selected].to(self.device, dtype=torch.float32)
            prediction = (z @ weights + intercept).argmax(1).cpu().numpy()
            correct += int(np.sum(prediction == labels[selected]))
        return correct / max(len(ids), 1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.72)
            torch.backends.cuda.matmul.allow_tf32 = False
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train).reshape(-1)
        if len(X_train) != len(y_train) or len(y_train) == 0:
            raise ValueError("Training images and labels must have equal nonzero length.")
        self.classes, labels = np.unique(y_train, return_inverse=True)
        self.cache.clear()
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        self._learn(X_train, rng)
        n = len(X_train)
        batch_size = 32
        first = self._encode(X_train[:min(batch_size, n)])
        dimension = first.shape[1]
        features = torch.empty(
            (n, dimension), dtype=torch.float32, device="cpu"
        )
        features[:len(first)] = first.cpu()
        for start in range(len(first), n, batch_size):
            features[start:start + batch_size] = self._encode(
                X_train[start:start + batch_size]
            ).cpu()
        del first

        validation_parts = []
        training_parts = []
        for c in range(len(self.classes)):
            ids = np.flatnonzero(labels == c)
            rng.shuffle(ids)
            count = min(max(1, len(ids) // 10), max(0, len(ids) - 1))
            validation_parts.append(ids[:count])
            training_parts.append(ids[count:])
        validation_ids = np.concatenate(validation_parts)
        training_ids = np.concatenate(training_parts)
        rng.shuffle(training_ids)

        gram, rhs, total, counts = self._statistics(
            features, labels, training_ids
        )
        selected_ridge = max(self.ridge, 1e-4)
        best_accuracy = -1.0
        candidates = [
            max(self.ridge, 1e-4),
            max(self.ridge / 3.0, 1e-4),
            max(self.ridge * 3.0, 1e-4),
        ]
        if not len(validation_ids):
            candidates = candidates[:1]
        for candidate in candidates:
            if best_accuracy >= 0 and time.monotonic() - started > 2900:
                break
            weights, intercept = self._solve(
                gram, rhs, total, counts, candidate
            )
            accuracy = self._validation_score(
                features, labels, validation_ids, weights, intercept
            )
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                selected_ridge = candidate
            del weights, intercept

        for start in range(0, len(validation_ids), 512):
            ids = validation_ids[start:start + 512]
            z = features[ids].to(self.device, dtype=torch.float32)
            target = torch.as_tensor(labels[ids], device=self.device)
            one_hot = torch.zeros(
                len(ids), len(self.classes), device=self.device
            )
            one_hot.scatter_(1, target[:, None], 1.0)
            gram.addmm_(z.T, z)
            rhs.addmm_(z.T, one_hot)
            total += z.sum(0)
            counts += one_hot.sum(0)

        self.weights, self.intercept = self._solve(
            gram,
            rhs,
            total,
            counts,
            selected_ridge * n / max(len(training_ids), 1),
        )
        self.selected_ridge = selected_ridge
        self.validation_accuracy = best_accuracy
        del features, gram, rhs, total, counts
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.fit_seconds = time.monotonic() - started
        return self

    def _remember(self, key, label):
        self.cache[key] = label
        self.cache.move_to_end(key)
        if len(self.cache) > 12000:
            self.cache.popitem(last=False)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(len(X), self.classes[0], dtype=self.classes.dtype)

        result = np.empty(len(X), dtype=self.classes.dtype)
        missing_ids = []
        missing_keys = []
        for i in range(len(X)):
            key = X[i].tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                missing_ids.append(i)
                missing_keys.append(key)

        for start in range(0, len(missing_ids), 32):
            ids = missing_ids[start:start + 32]
            features = self._encode(X[ids])
            indices = (
                features @ self.weights + self.intercept
            ).argmax(1).cpu().numpy()
            labels = self.classes[indices]
            result[ids] = labels
            for j, label in enumerate(labels):
                self._remember(missing_keys[start + j], label)
        return result
