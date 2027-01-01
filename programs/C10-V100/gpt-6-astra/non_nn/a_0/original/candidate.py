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
        return x / x.square().sum(dim, keepdim=True).clamp_min(1e-12).sqrt()

    @staticmethod
    def _windows(x, size, stride):
        return x.unfold(2, size, stride).unfold(
            3, size, stride
        ).permute(0, 2, 3, 1, 4, 5).contiguous()

    @staticmethod
    def _pool(x, size):
        b, c, h, w = x.shape
        return x.reshape(b, c, size, h // size, size, w // size).mean((3, 5))

    def _images(self, x):
        return torch.as_tensor(
            np.ascontiguousarray(x), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _local(self, rgb):
        gray = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = (gray[:, :, 2:] - gray[:, :, :-2]) * 0.5
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]
        magnitude = (dx.square() + dy.square() + 1e-12).sqrt()
        angle = torch.remainder(torch.atan2(dy, dx), math.pi) * (8 / math.pi)
        lower = angle.floor().long()
        fraction = angle - lower
        hist = torch.zeros(
            len(rgb), 8, 32, 32, device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(
            1, (lower % 8).unsqueeze(1),
            (magnitude * (1 - fraction)).unsqueeze(1)
        )
        hist.scatter_add_(
            1, ((lower + 1) % 8).unsqueeze(1),
            (magnitude * fraction).unsqueeze(1)
        )
        cells = hist.reshape(len(rgb), 8, 16, 2, 16, 2).mean((3, 5))
        hog = self._windows(cells, 4, 1).reshape(len(rgb), 169, 128)
        hog = self._normalize(self._normalize(hog).clamp_max(0.2))
        cells = rgb.reshape(len(rgb), 3, 16, 2, 16, 2).mean((3, 5))
        color = self._windows(cells, 4, 1).reshape(len(rgb), 169, 48)
        return torch.cat((hog, (color - 0.5) * 0.5), -1)

    def _raw(self, rgb, size):
        p = self._windows(rgb, size, 2).reshape(
            len(rgb), -1, 3 * size * size
        )
        p = p - p.mean(-1, keepdim=True)
        return p / (p.square().mean(-1, keepdim=True) + 0.01).sqrt()

    def _kmeans(self, x, count, iterations, spherical=False):
        ids = torch.randperm(
            len(x), generator=self.generator, device=self.device
        )[:count]
        centers = x[ids].clone()
        if spherical:
            centers = self._normalize(centers)
        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            mass = torch.zeros(count, device=self.device)
            norms = centers.square().sum(1)
            for start in range(0, len(x), 4096):
                z = x[start:start + 4096]
                similarity = z @ centers.T
                if spherical:
                    labels = similarity.argmax(1)
                else:
                    labels = (norms[None] - 2 * similarity).argmin(1)
                sums.index_add_(0, labels, z)
                mass.index_add_(0, labels, torch.ones(len(z), device=self.device))
            updated = sums / mass.clamp_min(1)[:, None]
            updated = torch.where((mass > 0)[:, None], updated, centers)
            centers = self._normalize(updated) if spherical else updated
        return centers

    def _set_gmm(self, means, variances, weights):
        self.g_means = means
        self.g_variances = variances
        self.g_weights = weights
        self.g_inv = variances.reciprocal()
        self.g_mean_inv = means * self.g_inv
        self.g_constant = (
            weights.log() - 0.5 * variances.log().sum(1)
            - 0.5 * (means.square() * self.g_inv).sum(1)
        )
        self.g_std = variances.sqrt()
        self.g_scale1 = weights.rsqrt()[None, None, :, None]
        self.g_scale2 = (2 * weights).rsqrt()[None, None, :, None]

    def _responsibilities(self, x):
        return (
            -0.5 * (x.square() @ self.g_inv.T)
            + x @ self.g_mean_inv.T + self.g_constant
        ).softmax(-1)

    def _regions(self, side, size):
        coordinate = torch.arange(side, device=self.device)
        yy, xx = torch.meshgrid(coordinate, coordinate, indexing="ij")
        return torch.stack([
            ((yy * size // side == row) & (xx * size // side == col)).flatten()
            for row in range(size) for col in range(size)
        ])

    def _learn(self, X, rng):
        ids = rng.choice(len(X), min(1600, len(X)), replace=False)
        local_samples = []
        raw_samples = {6: [], 8: []}
        for start in range(0, len(ids), 48):
            rgb = self._images(X[ids[start:start + 48]])
            local = self._local(rgb).reshape(-1, 176)
            pick = torch.randperm(
                len(local), generator=self.generator, device=self.device
            )[:3072]
            local_samples.append(local[pick])
            for size in (6, 8):
                raw = self._raw(rgb, size).reshape(-1, 3 * size * size)
                pick = torch.randperm(
                    len(raw), generator=self.generator, device=self.device
                )[:3072]
                raw_samples[size].append(raw[pick])

        local = torch.cat(local_samples)
        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(len(centered) - 1, 1)
        values, vectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, local.shape[1], len(local) - 1)
        self.pca_matrix = vectors[:, -dimensions:] / (
            values[-dimensions:].clamp_min(1e-7) + 0.002
        ).sqrt()
        projected = (centered @ self.pca_matrix)[:75000].contiguous()
        count = min(self.components, len(projected))
        means = self._kmeans(projected, count, 14)
        variances = projected.var(0, unbiased=False).clamp_min(0.05)
        variances = variances.expand(count, -1).clone()
        weights = torch.full((count,), 1 / count, device=self.device)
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
            variances = (second / mass[:, None] - means.square()).clamp_min(0.03)
            self._set_gmm(means, variances, mass / mass.sum())

        self.fisher_masks = torch.cat((
            torch.ones(1, 169, device=self.device),
            self._regions(13, 2).float()
        ), 0)
        self.patch_models = []
        for size in (6, 8):
            raw = torch.cat(raw_samples[size])
            mean = raw.mean(0)
            raw -= mean
            covariance = raw.T @ raw / max(len(raw) - 1, 1)
            values, vectors = torch.linalg.eigh(covariance)
            zca = (vectors * (values.clamp_min(0) + 0.08).rsqrt()) @ vectors.T
            white = self._normalize(raw @ zca)
            dictionary = self._kmeans(
                white[:85000], min(self.dictionary_size, len(white)),
                25, spherical=True
            ).T.contiguous()
            side = (32 - size) // 2 + 1
            regions = self._regions(side, 4).float()
            regions /= regions.sum(1, keepdim=True)
            quadrants = self._regions(side, 2)
            self.patch_models.append((size, mean, zca, dictionary, regions, quadrants))

    def _encode_tensor(self, rgb):
        b = len(rgb)
        local = (self._local(rgb) - self.pca_mean) @ self.pca_matrix
        q = self._responsibilities(local)
        responsibility = q[:, None] * self.fisher_masks[None, :, :, None]
        mass = responsibility.sum(2).unsqueeze(-1)
        first = responsibility.transpose(-1, -2) @ local[:, None]
        second = responsibility.transpose(-1, -2) @ local.square()[:, None]
        f1 = (first - mass * self.g_means) / self.g_std
        f2 = (
            second - 2 * first * self.g_means + mass * self.g_means.square()
        ) / self.g_variances - mass
        fisher = torch.cat((f1 * self.g_scale1, f2 * self.g_scale2), -1)
        fisher = fisher.reshape(b, 5, -1)
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher = self._normalize(self._normalize(fisher).flatten(1))

        dictionary_features = []
        for size, mean, zca, dictionary, regions, quadrants in self.patch_models:
            raw = self._raw(rgb, size)
            white = self._normalize((raw - mean) @ zca)
            activation = (white @ dictionary - 0.18).clamp_min_(0)
            means = torch.matmul(regions, activation).flatten(1)
            maxima = torch.cat([
                activation[:, region].amax(1) * 0.5 for region in quadrants
            ], 1)
            pooled = torch.cat((means, maxima), 1).clamp_min_(0).sqrt_()
            dictionary_features.append(self._normalize(pooled) * math.sqrt(0.65))

        colors = torch.cat((
            (self._pool(rgb, 4) - 0.5).flatten(1),
            (self._pool(rgb, 8) - 0.5).flatten(1) * 0.5
        ), 1)
        return torch.cat(
            [fisher] + dictionary_features + [self._normalize(colors) * 0.35],
            1
        )

    def _encode(self, X):
        rgb = self._images(X)
        b = len(rgb)
        feature = self._encode_tensor(torch.cat((rgb, rgb.flip(-1)), 0))
        return (feature[:b] + feature[b:]) * 0.5

    def _solve(self, gram, rhs, ridge):
        regularized = gram.clone()
        regularized.diagonal().add_(ridge)
        factor, info = torch.linalg.cholesky_ex(regularized)
        if int(info.item()) != 0:
            regularized.diagonal().add_(max(0.01, ridge))
            factor = torch.linalg.cholesky(regularized)
        return torch.cholesky_solve(rhs, factor)

    def _statistics(self, features, labels, ids, center, gram, rhs):
        sums = torch.zeros_like(center)
        for start in range(0, len(ids), 512):
            selected = ids[start:start + 512]
            raw = features[selected].to(self.device)
            sums += raw.sum(0)
            z = raw - center
            targets = torch.as_tensor(labels[selected], device=self.device)
            one_hot = torch.zeros(len(selected), len(self.classes), device=self.device)
            one_hot.scatter_(1, targets[:, None], 1)
            gram.addmm_(z.T, z)
            rhs.addmm_(z.T, one_hot)
        return sums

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
        rng = np.random.default_rng(seed)
        X_train = np.asarray(X_train)
        labels_input = np.asarray(y_train).reshape(-1)
        self.classes, labels = np.unique(labels_input, return_inverse=True)
        self.cache.clear()
        self.constant = len(self.classes) == 1
        if len(self.classes) == 0:
            raise ValueError("Training data must contain at least one image.")
        if self.constant:
            return self

        self._learn(X_train, rng)
        n = len(X_train)
        batch = 24
        first = self._encode(X_train[:min(batch, n)])
        dimension = first.shape[1]
        features = torch.empty(n, dimension, dtype=torch.float32)
        features[:len(first)] = first.cpu()
        for start in range(len(first), n, batch):
            features[start:start + batch] = self._encode(
                X_train[start:start + batch]
            ).cpu()
        del first

        train_parts = []
        validation_parts = []
        for c in range(len(self.classes)):
            ids = np.flatnonzero(labels == c)
            rng.shuffle(ids)
            count = min(max(1, len(ids) // 10), max(0, len(ids) - 1))
            validation_parts.append(ids[:count])
            train_parts.append(ids[count:])
        training_ids = np.concatenate(train_parts)
        validation_ids = np.concatenate(validation_parts)
        rng.shuffle(training_ids)

        center = torch.zeros(dimension, device=self.device)
        for start in range(0, len(training_ids), 768):
            center += features[training_ids[start:start + 768]].to(self.device).sum(0)
        center /= len(training_ids)

        gram = torch.zeros(dimension, dimension, device=self.device)
        rhs = torch.zeros(dimension, len(self.classes), device=self.device)
        self._statistics(features, labels, training_ids, center, gram, rhs)
        counts_train = torch.as_tensor(
            np.bincount(labels[training_ids], minlength=len(self.classes)),
            device=self.device, dtype=torch.float32
        )
        prior = counts_train / len(training_ids)
        best_ridge = max(self.ridge, 1e-4)
        best_correct = -1
        best_loss = float("inf")
        if len(validation_ids):
            candidates = [
                max(self.ridge, 1e-4),
                max(self.ridge / 10, 1e-4),
                max(self.ridge * 10, 1e-4)
            ]
            for candidate in dict.fromkeys(candidates):
                if best_correct >= 0 and time.monotonic() - started > 3200:
                    break
                weights = self._solve(gram, rhs, candidate)
                correct = 0
                loss = 0.0
                for start in range(0, len(validation_ids), 512):
                    ids = validation_ids[start:start + 512]
                    z = features[ids].to(self.device) - center
                    scores = z @ weights + prior
                    target = torch.as_tensor(labels[ids], device=self.device)
                    correct += int((scores.argmax(1) == target).sum().item())
                    target_scores = scores.gather(1, target[:, None]).flatten()
                    loss += float((scores.square().sum(1) - 2 * target_scores).sum().item())
                if correct > best_correct or (correct == best_correct and loss < best_loss):
                    best_correct = correct
                    best_loss = loss
                    best_ridge = candidate
                del weights

        total_sum = center * len(training_ids)
        total_sum += self._statistics(
            features, labels, validation_ids, center, gram, rhs
        )
        full_center = total_sum / n
        displacement = full_center - center
        counts = torch.as_tensor(
            np.bincount(labels, minlength=len(self.classes)),
            device=self.device, dtype=torch.float32
        )
        gram.addmm_(displacement[:, None], displacement[None], alpha=-float(n))
        rhs -= displacement[:, None] * counts[None]
        self.weights = self._solve(
            gram, rhs, best_ridge * n / len(training_ids)
        )
        self.intercept = counts / n - full_center @ self.weights
        self.selected_ridge = best_ridge
        del features, gram, rhs
        if self.device.type == "cuda":
            torch.cuda.synchronize()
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
            else:
                scores = self._encode(X) @ self.weights + self.intercept
                result = self.classes[int(scores.argmax(1).item())]
                self.cache[key] = result
                if len(self.cache) > 8192:
                    self.cache.popitem(last=False)
            return np.asarray([result], dtype=self.classes.dtype)

        output = np.empty(len(X), dtype=self.classes.dtype)
        for start in range(0, len(X), 24):
            batch = X[start:start + 24]
            indices = (
                self._encode(batch) @ self.weights + self.intercept
            ).argmax(1).cpu().numpy()
            output[start:start + len(batch)] = self.classes[indices]
        return output
