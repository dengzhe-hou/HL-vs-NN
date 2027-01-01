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
    def _pool(x, size):
        b, c, h, w = x.shape
        return x.reshape(b, c, size, h // size, size, w // size).mean((3, 5))

    @staticmethod
    def _windows(x, size, stride):
        return (
            x.unfold(2, size, stride)
            .unfold(3, size, stride)
            .permute(0, 2, 3, 1, 4, 5)
            .contiguous()
        )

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
            (len(rgb), 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(
            1, (lower % 8).unsqueeze(1),
            (magnitude * (1.0 - fraction)).unsqueeze(1)
        )
        hist.scatter_add_(
            1, ((lower + 1) % 8).unsqueeze(1),
            (magnitude * fraction).unsqueeze(1)
        )
        cells = hist.reshape(len(rgb), 8, 16, 2, 16, 2).mean((3, 5))
        hog = self._windows(cells, 4, 1).reshape(len(rgb), 169, 128)
        hog = self._normalize(hog).clamp_max(0.2)
        hog = self._normalize(hog)

        color_cells = rgb.reshape(len(rgb), 3, 16, 2, 16, 2).mean((3, 5))
        color = self._windows(color_cells, 4, 1).reshape(len(rgb), 169, 48)
        return torch.cat((hog, (color - 0.5) * 0.5), dim=-1)

    def _raw_patches(self, rgb):
        p = self._windows(rgb, 6, 2).reshape(len(rgb), 196, 108)
        p = p - p.mean(dim=-1, keepdim=True)
        return p / (p.square().mean(dim=-1, keepdim=True) + 0.01).sqrt()

    def _squared_distances(self, x, centers):
        return (
            x.square().sum(1, keepdim=True)
            + centers.square().sum(1).unsqueeze(0)
            - 2.0 * (x @ centers.T)
        ).clamp_min_(0)

    def _kmeans(self, x, count, iterations, spherical=False):
        indices = torch.randperm(len(x), generator=self.generator, device=self.device)
        centers = x[indices[:count]].clone()
        if spherical:
            centers = self._normalize(centers)
        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            masses = torch.zeros(count, device=self.device)
            for start in range(0, len(x), 4096):
                z = x[start:start + 4096]
                if spherical:
                    labels = (z @ centers.T).argmax(1)
                else:
                    labels = self._squared_distances(z, centers).argmin(1)
                sums.index_add_(0, labels, z)
                masses.index_add_(0, labels, torch.ones(len(z), device=self.device))
            updated = sums / masses.clamp_min(1).unsqueeze(1)
            empty = masses < 1
            updated[empty] = centers[empty]
            centers = self._normalize(updated) if spherical else updated
        return centers

    def _responsibilities(self, x):
        logp = (
            -0.5 * (x.square() @ self.g_inv.T)
            + x @ self.g_mean_inv.T
            + self.g_constant
        )
        return logp.softmax(dim=-1)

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

    def _learn(self, X, rng):
        sample_ids = rng.choice(len(X), min(1400, len(X)), replace=False)
        hog_samples = []
        patch_samples = []
        for start in range(0, len(sample_ids), 64):
            rgb = self._images(X[sample_ids[start:start + 64]])
            local = self._local(rgb).reshape(-1, 176)
            raw = self._raw_patches(rgb).reshape(-1, 108)
            pick = torch.randperm(
                len(local), generator=self.generator, device=self.device
            )[:min(4096, len(local))]
            pick_raw = torch.randperm(
                len(raw), generator=self.generator, device=self.device
            )[:min(4096, len(raw))]
            hog_samples.append(local[pick])
            patch_samples.append(raw[pick_raw])

        local = torch.cat(hog_samples)
        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(len(centered) - 1, 1)
        values, vectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, local.shape[1], len(local) - 1)
        self.pca_matrix = vectors[:, -dimensions:] / (
            values[-dimensions:].clamp_min(1e-7) + 0.002
        ).sqrt()
        projected = centered @ self.pca_matrix
        projected = projected[:60000].contiguous()

        count = min(self.components, len(projected))
        means = self._kmeans(projected, count, 12)
        global_variance = projected.var(0, unbiased=False).clamp_min(0.05)
        variances = global_variance.expand(count, -1).clone()
        weights = torch.full((count,), 1.0 / count, device=self.device)
        self._set_gmm(means, variances, weights)

        for _ in range(24):
            mass = torch.zeros(count, device=self.device)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for start in range(0, len(projected), 8192):
                z = projected[start:start + 8192]
                q = self._responsibilities(z)
                mass += q.sum(0)
                first += q.T @ z
                second += q.T @ z.square()
            mass = mass.clamp_min(1e-4)
            means = first / mass[:, None]
            variances = (
                second / mass[:, None] - means.square()
            ).clamp_min(0.03)
            weights = mass / mass.sum()
            self._set_gmm(means, variances, weights)

        raw = torch.cat(patch_samples)
        self.patch_mean = raw.mean(0)
        raw = raw - self.patch_mean
        covariance = raw.T @ raw / max(len(raw) - 1, 1)
        values, vectors = torch.linalg.eigh(covariance)
        self.zca = (
            vectors * (values.clamp_min(0) + 0.08).rsqrt()
        ) @ vectors.T
        whitened = self._normalize(raw @ self.zca)
        self.dictionary = self._kmeans(
            whitened[:70000],
            min(self.dictionary_size, len(whitened)),
            22,
            spherical=True
        ).T.contiguous()

        regions = [torch.ones(13, 13, device=self.device)]
        coordinates = torch.arange(13, device=self.device)
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        for row in range(2):
            for col in range(2):
                regions.append(
                    ((yy * 2 // 13 == row) & (xx * 2 // 13 == col)).float()
                )
        self.fisher_regions = [r.reshape(1, 169, 1) for r in regions]

        self.dictionary_regions = []
        coordinates = torch.arange(14, device=self.device)
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        for size in (4, 2):
            for row in range(size):
                for col in range(size):
                    region = (
                        (yy * size // 14 == row)
                        & (xx * size // 14 == col)
                    ).flatten()
                    self.dictionary_regions.append(region)

    def _encode_tensor(self, rgb):
        b = len(rgb)
        local = (self._local(rgb) - self.pca_mean) @ self.pca_matrix
        q = self._responsibilities(local)
        squared = local.square()
        fisher = []
        for mask in self.fisher_regions:
            responsibility = q * mask
            mass = responsibility.sum(1)
            first_moment = responsibility.transpose(1, 2) @ local
            second_moment = responsibility.transpose(1, 2) @ squared
            first = (
                first_moment - mass.unsqueeze(-1) * self.g_means
            ) / self.g_std
            second = (
                second_moment
                - 2.0 * first_moment * self.g_means
                + mass.unsqueeze(-1) * self.g_means.square()
            ) / self.g_variances - mass.unsqueeze(-1)
            first = first / self.g_weights.sqrt()[None, :, None]
            second = second / (2.0 * self.g_weights).sqrt()[None, :, None]
            feature = torch.cat((first, second), dim=-1).reshape(b, -1)
            feature = feature.sign() * feature.abs().sqrt()
            fisher.append(self._normalize(feature))
        fisher = self._normalize(torch.cat(fisher, dim=1))

        raw = self._raw_patches(rgb)
        whitened = self._normalize((raw - self.patch_mean) @ self.zca)
        activation = (whitened @ self.dictionary - 0.18).clamp_min_(0)
        pooled = []
        for i, region in enumerate(self.dictionary_regions):
            selected = activation[:, region]
            if i < 16:
                pooled.append(selected.mean(1))
            else:
                pooled.append(selected.amax(1) * 0.5)
        dictionary_features = torch.cat(pooled, 1).clamp_min_(0).sqrt_()
        dictionary_features = self._normalize(dictionary_features)

        colors = torch.cat(
            [
                (self._pool(rgb, 4) - 0.5).flatten(1),
                (self._pool(rgb, 8) - 0.5).flatten(1) * 0.5,
            ],
            dim=1,
        )
        colors = self._normalize(colors)
        return torch.cat((fisher, dictionary_features, colors * 0.35), 1)

    def _encode(self, X):
        rgb = self._images(X)
        features = self._encode_tensor(rgb)
        features += self._encode_tensor(rgb.flip(-1))
        return features.mul_(0.5)

    def _statistics(self, features, labels, indices, center):
        dimension = features.shape[1]
        gram = torch.zeros(
            dimension, dimension, device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros(
            dimension, len(self.classes), device=self.device, dtype=torch.float32
        )
        for start in range(0, len(indices), 768):
            ids = indices[start:start + 768]
            z = features[ids].to(self.device, dtype=torch.float32) - center
            target = torch.as_tensor(labels[ids], device=self.device)
            one_hot = torch.zeros(
                len(ids), len(self.classes), device=self.device
            )
            one_hot.scatter_(1, target[:, None], 1.0)
            gram.addmm_(z.T, z)
            rhs.addmm_(z.T, one_hot)
        return gram, rhs

    def _solve(self, gram, rhs, ridge):
        regularized = gram.clone()
        regularized.diagonal().add_(ridge)
        factor, info = torch.linalg.cholesky_ex(regularized)
        if int(info.item()) != 0:
            regularized.diagonal().add_(max(0.01, ridge))
            factor = torch.linalg.cholesky(regularized)
        return torch.cholesky_solve(rhs, factor)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.72)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train).reshape(-1)
        self.classes, labels = np.unique(y_train, return_inverse=True)
        self.cache.clear()
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        self._learn(X_train, rng)
        n = len(X_train)
        first = self._encode(X_train[:min(48, n)])
        dimension = first.shape[1]
        features = torch.empty((n, dimension), dtype=torch.float32, device="cpu")
        features[:len(first)] = first.cpu()
        for start in range(len(first), n, 48):
            features[start:start + 48] = self._encode(
                X_train[start:start + 48]
            ).cpu()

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

        center = torch.zeros(dimension, device=self.device)
        for start in range(0, len(training_ids), 1024):
            ids = training_ids[start:start + 1024]
            center += features[ids].to(self.device).sum(0)
        center /= max(len(training_ids), 1)

        gram, rhs = self._statistics(features, labels, training_ids, center)
        prior = torch.as_tensor(
            np.bincount(labels[training_ids], minlength=len(self.classes))
            / max(len(training_ids), 1),
            dtype=torch.float32,
            device=self.device,
        )

        best_ridge = self.ridge
        best_accuracy = -1.0
        candidates = sorted(set([self.ridge / 10.0, self.ridge, self.ridge * 10.0]))
        for ridge in candidates:
            if best_accuracy >= 0 and time.monotonic() - started > 3200:
                break
            weights = self._solve(gram, rhs, max(ridge, 1e-4))
            correct = 0
            for start in range(0, len(validation_ids), 512):
                ids = validation_ids[start:start + 512]
                z = features[ids].to(self.device) - center
                prediction = (z @ weights + prior).argmax(1).cpu().numpy()
                correct += int(np.sum(prediction == labels[ids]))
            accuracy = correct / max(len(validation_ids), 1)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_ridge = ridge
            del weights

        total_sum = center * len(training_ids)
        for start in range(0, len(validation_ids), 768):
            ids = validation_ids[start:start + 768]
            raw = features[ids].to(self.device)
            total_sum += raw.sum(0)
            z = raw - center
            target = torch.as_tensor(labels[ids], device=self.device)
            one_hot = torch.zeros(
                len(ids), len(self.classes), device=self.device
            )
            one_hot.scatter_(1, target[:, None], 1.0)
            gram.addmm_(z.T, z)
            rhs.addmm_(z.T, one_hot)

        full_center = total_sum / n
        displacement = full_center - center
        counts = torch.as_tensor(
            np.bincount(labels, minlength=len(self.classes)),
            device=self.device,
            dtype=torch.float32,
        )
        gram.addmm_(
            displacement[:, None], displacement[None, :], alpha=-float(n)
        )
        rhs -= displacement[:, None] * counts[None, :]
        self.weights = self._solve(
            gram, rhs, max(best_ridge * n / max(len(training_ids), 1), 1e-4)
        )
        self.intercept = counts / n - full_center @ self.weights
        self.selected_ridge = best_ridge
        del features, gram, rhs
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(len(X), self.classes[0], dtype=self.classes.dtype)

        if len(X) == 1:
            key = X.tobytes()
            if key in self.cache:
                result = self.cache[key]
                self.cache.move_to_end(key)
                return np.asarray([result], dtype=self.classes.dtype)
            feature = self._encode(X)
            index = int((feature @ self.weights + self.intercept).argmax(1).item())
            result = self.classes[index]
            self.cache[key] = result
            if len(self.cache) > 2048:
                self.cache.popitem(last=False)
            return np.asarray([result], dtype=self.classes.dtype)

        predictions = []
        for start in range(0, len(X), 48):
            features = self._encode(X[start:start + 48])
            indices = (
                features @ self.weights + self.intercept
            ).argmax(1).cpu().numpy()
            predictions.append(self.classes[indices])
        return np.concatenate(predictions)
