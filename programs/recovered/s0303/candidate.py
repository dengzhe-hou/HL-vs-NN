import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=24, dims=32, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self.dictionary_size = 1024

    def _images(self, images):
        a = np.asarray(images)
        return torch.as_tensor(
            np.ascontiguousarray(a), device=self.device
        ).permute(0, 3, 1, 2).float().div_(255.0)

    def _rgb_patches(self, x):
        p = x.unfold(2, 6, 2).unfold(3, 6, 2)
        p = p.permute(0, 2, 3, 1, 4, 5).reshape(x.shape[0], 196, 108)
        p = p - p.mean(dim=-1, keepdim=True)
        return p * torch.rsqrt(p.square().mean(dim=-1, keepdim=True) + 0.001)

    def _sift_patches(self, x):
        gray = (
            0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        )
        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = (gray[:, :, 2:] - gray[:, :, :-2]) * 0.5
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]

        mag = torch.sqrt(dx.square() + dy.square() + 1e-12)
        angle = torch.remainder(torch.atan2(dy, dx), math.pi) * (8.0 / math.pi)
        distance = torch.abs(angle[:, None] - self.orientation_bins)
        distance = torch.minimum(distance, 8.0 - distance)
        hog = (1.0 - distance).clamp_min_(0.0) * mag[:, None]

        maps = torch.cat((hog, x), dim=1)
        blocks = maps.unfold(2, 8, 4).unfold(3, 8, 4)
        blocks = blocks.reshape(x.shape[0], 11, 7, 7, 4, 2, 4, 2)
        blocks = blocks.mean(dim=(5, 7))
        blocks = blocks.permute(0, 2, 3, 1, 4, 5).reshape(
            x.shape[0], 49, 11, 16
        )
        h = blocks[:, :, :8].reshape(x.shape[0], 49, 128)
        h = h * torch.rsqrt(h.square().sum(dim=-1, keepdim=True) + 1e-8)
        h = h.clamp_max(0.2)
        h = h * torch.rsqrt(h.square().sum(dim=-1, keepdim=True) + 1e-8)
        color = blocks[:, :, 8:].reshape(x.shape[0], 49, 48)
        return torch.cat((h, color * 0.5), dim=-1)

    def _pca(self, samples, dimensions, regularization):
        mean = samples.mean(dim=0)
        centered = samples - mean
        covariance = centered.T @ centered / max(1, samples.shape[0] - 1)
        values, vectors = torch.linalg.eigh(covariance.double())
        dimensions = min(dimensions, samples.shape[1])
        values = values[-dimensions:].flip(0).float().clamp_min_(1e-8)
        vectors = vectors[:, -dimensions:].flip(1).float()
        floor = regularization * values.mean() + 1e-6
        projection = vectors * torch.rsqrt(values + floor)[None]
        return mean, projection

    def _normalize(self, x):
        return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + 1e-10)

    def _kmeans(self, x, count, iterations, spherical):
        count = min(count, len(x))
        ids = torch.randperm(len(x), device=self.device)[:count]
        centers = x[ids].clone()
        if spherical:
            centers = self._normalize(centers)

        for iteration in range(iterations):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(count, device=self.device)
            center_norm = centers.square().sum(dim=1)
            for start in range(0, len(x), 4096):
                batch = x[start:start + 4096]
                similarity = batch @ centers.T
                if not spherical:
                    similarity = similarity * 2.0 - center_norm[None]
                assignment = similarity.argmax(dim=1)
                sums.index_add_(0, assignment, batch)
                counts.index_add_(
                    0, assignment,
                    torch.ones(len(batch), device=self.device)
                )
            centers = sums / counts.clamp_min(1.0)[:, None]
            empty = counts < 0.5
            if bool(empty.any()):
                replacements = torch.randint(
                    len(x), (int(empty.sum().item()),), device=self.device
                )
                centers[empty] = x[replacements]
            if spherical:
                centers = self._normalize(centers)
            if iteration >= 8 and time.monotonic() > self._dictionary_deadline:
                break
        return centers

    def _fit_gmm(self, x):
        means = self._kmeans(x, self.components, 12, False)
        count = len(means)
        variance = x.var(dim=0, unbiased=False).clamp_min(0.05)
        variances = variance[None].repeat(count, 1)
        weights = torch.full((count,), 1.0 / count, device=self.device)

        for iteration in range(28):
            inv = variances.reciprocal()
            linear = means * inv
            constant = (
                weights.log()
                - 0.5 * (means.square() * inv + variances.log()).sum(dim=1)
            )
            mass = torch.zeros(count, device=self.device)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for start in range(0, len(x), 4096):
                z = x[start:start + 4096]
                logp = z @ linear.T - 0.5 * z.square() @ inv.T
                q = torch.softmax(logp + constant, dim=1)
                mass += q.sum(dim=0)
                first += q.T @ z
                second += q.T @ z.square()
            safe_mass = mass.clamp_min(1e-5)
            means = first / safe_mass[:, None]
            variances = (
                second / safe_mass[:, None] - means.square()
            ).clamp_min(0.035)
            weights = mass.clamp_min(1.0)
            weights /= weights.sum()
            if iteration >= 12 and time.monotonic() > self._dictionary_deadline:
                break

        self.gmm_means = means
        self.gmm_variances = variances
        self.gmm_weights = weights
        self.gmm_inv = variances.reciprocal()
        self.gmm_linear = means * self.gmm_inv
        self.gmm_constant = (
            weights.log()
            - 0.5 * (
                means.square() * self.gmm_inv + variances.log()
            ).sum(dim=1)
        )

    def _regions(self, side):
        axis = (torch.arange(side, device=self.device).float() + 0.5) / side
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        # Center positions contribute symmetrically to both spatial halves.
        left = (xx < 0.5).float() + 0.5 * (xx == 0.5).float()
        top = (yy < 0.5).float() + 0.5 * (yy == 0.5).float()
        regions = torch.stack((
            torch.ones_like(xx),
            top * left,
            top * (1.0 - left),
            (1.0 - top) * left,
            (1.0 - top) * (1.0 - left),
        )).reshape(5, -1)
        return regions / regions.sum(dim=1, keepdim=True)

    def _fisher_features(self, x):
        local = (
            self._sift_patches(x) - self.sift_mean
        ) @ self.sift_projection
        b, p, d = local.shape
        logp = (
            local @ self.gmm_linear.T
            - 0.5 * local.square() @ self.gmm_inv.T
            + self.gmm_constant
        )
        q = torch.softmax(logp, dim=-1)
        spatial_q = (
            q.transpose(1, 2)[:, None] * self.sift_regions[None, :, None]
        )
        mass = spatial_q.sum(dim=-1)[..., None]
        moments = spatial_q @ torch.cat(
            (local, local.square()), dim=-1
        )[:, None]
        first_moment = moments[..., :d]
        second_moment = moments[..., d:]

        mu = self.gmm_means[None, None]
        var = self.gmm_variances[None, None]
        weight = self.gmm_weights[None, None, :, None]
        first = (first_moment - mass * mu) * torch.rsqrt(var * weight)
        second = (
            second_moment - 2.0 * mu * first_moment
            + mass * (mu.square() - var)
        ) / (var * torch.sqrt(2.0 * weight))

        features = torch.cat((first, second), dim=-1).reshape(b, 5, -1)
        features = features.sign() * torch.sqrt(features.abs() + 1e-12)
        features = self._normalize(features)
        features[:, 0] *= 0.8
        return self._normalize(features.reshape(b, -1))

    def _patch_features(self, x):
        patches = (
            self._rgb_patches(x) - self.rgb_mean
        ) @ self.rgb_projection
        patches = self._normalize(patches)
        activations = (patches @ self.dictionary.T - 0.15).clamp_min_(0.0)
        pooled = self.rgb_regions[None] @ activations
        pooled = torch.sqrt(pooled + 1e-10)
        pooled = self._normalize(pooled)
        pooled[:, 0] *= 0.8
        return self._normalize(pooled.reshape(len(x), -1))

    def _features(self, x):
        return self._fisher_features(x), self._patch_features(x)

    def _statistics(self, features, labels):
        d = features.shape[-1]
        c = len(self.classes)
        gram = torch.zeros((d, d), device=self.device)
        rhs = torch.zeros((d, c), device=self.device)
        total = torch.zeros(d, device=self.device)
        target_total = torch.zeros(c, device=self.device)
        for start in range(0, len(features), 256):
            stop = min(start + 256, len(features))
            f = features[start:stop].reshape(-1, d).float()
            y = labels[start:stop].repeat_interleave(2)
            target = torch.zeros((len(f), c), device=self.device)
            target.scatter_(1, y[:, None], 1.0)
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, target)
            total += f.sum(dim=0)
            target_total += target.sum(dim=0)
        return gram, rhs, total, target_total, 2 * len(features)

    def _solve(self, stats, alpha):
        gram, rhs, total, target_total, count = stats
        mean = total.double() / count
        target_mean = target_total.double() / count
        matrix = gram.double()
        matrix -= count * mean[:, None] * mean[None]
        matrix.diagonal().add_(alpha)
        centered_rhs = rhs.double() - count * mean[:, None] * target_mean[None]
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            matrix.diagonal().add_(max(1.0, alpha * 10.0))
            factor = torch.linalg.cholesky(matrix)
        weights = torch.cholesky_solve(centered_rhs, factor).float()
        intercept = (target_mean - mean @ weights.double()).float()
        return weights, intercept

    def _validation_scores(self, features, weights, intercept):
        outputs = []
        for start in range(0, len(features), 256):
            f = features[start:start + 256].float()
            scores = (f @ weights).mean(dim=1) + intercept
            outputs.append(scores.cpu().numpy())
        return np.concatenate(outputs, axis=0)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        self._dictionary_deadline = started + 1000.0
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        labels_numpy = np.asarray(y_train).reshape(-1)
        self.classes, encoded_labels = np.unique(labels_numpy, return_inverse=True)
        self._cache = OrderedDict()
        self._constant = len(self.classes) == 1
        if self._constant:
            return self

        n = len(labels_numpy)
        self.orientation_bins = torch.arange(
            8, device=self.device, dtype=torch.float32
        )[None, :, None, None]
        self.sift_regions = self._regions(7)
        self.rgb_regions = self._regions(14)

        sample_indices = rng.permutation(n)[:min(1536, n)]
        sift_samples = []
        rgb_samples = []
        for start in range(0, len(sample_indices), 64):
            indices = sample_indices[start:start + 64]
            x = self._images(X_train[indices])
            sift_samples.append(self._sift_patches(x).reshape(-1, 176))
            patches = self._rgb_patches(x).reshape(-1, 108)
            keep = torch.randperm(len(patches), device=self.device)[
                :min(4096, len(patches))
            ]
            rgb_samples.append(patches[keep])

        sift_samples = torch.cat(sift_samples, dim=0)
        rgb_samples = torch.cat(rgb_samples, dim=0)
        self.sift_mean, self.sift_projection = self._pca(
            sift_samples, self.dims, 0.025
        )
        sift_whitened = (
            sift_samples - self.sift_mean
        ) @ self.sift_projection
        self._fit_gmm(sift_whitened)
        del sift_samples, sift_whitened

        self.rgb_mean, self.rgb_projection = self._pca(rgb_samples, 64, 0.06)
        rgb_whitened = self._normalize(
            (rgb_samples - self.rgb_mean) @ self.rgb_projection
        )
        self.dictionary = self._kmeans(
            rgb_whitened, self.dictionary_size, 28, True
        )
        del rgb_samples, rgb_whitened

        fisher_dim = 5 * 2 * len(self.gmm_weights) * self.sift_projection.shape[1]
        patch_dim = 5 * len(self.dictionary)
        fisher = torch.empty(
            (n, 2, fisher_dim), dtype=torch.float16, device=self.device
        )
        patch = torch.empty(
            (n, 2, patch_dim), dtype=torch.float16, device=self.device
        )
        for start in range(0, n, 96):
            stop = min(start + 96, n)
            original = self._images(X_train[start:stop])
            views = torch.stack((original, original.flip(-1)), dim=1)
            views = views.reshape(-1, 3, 32, 32)
            f, p = self._features(views)
            fisher[start:stop] = f.reshape(stop - start, 2, -1)
            patch[start:stop] = p.reshape(stop - start, 2, -1)

        labels = torch.as_tensor(encoded_labels, device=self.device, dtype=torch.long)
        validation_indices = []
        for cls in range(len(self.classes)):
            ids = np.flatnonzero(encoded_labels == cls)
            rng.shuffle(ids)
            if len(ids) >= 5:
                validation_indices.extend(ids[:max(1, int(round(0.1 * len(ids))))])
        validation_indices = np.asarray(validation_indices, dtype=np.int64)
        can_validate = len(validation_indices) > 0
        if can_validate:
            val_index = torch.as_tensor(validation_indices, device=self.device)
            val_labels = labels[val_index]
            truth = encoded_labels[validation_indices]

        candidates = np.asarray([0.1, 1.0, 10.0, 100.0]) * max(self.ridge, 1e-4)
        all_stats = []
        validation_predictions = []

        for features in (fisher, patch):
            full_stats = self._statistics(features, labels)
            all_stats.append(full_stats)
            if can_validate:
                validation_features = features[val_index]
                val_stats = self._statistics(validation_features, val_labels)
                train_stats = tuple(
                    a - b for a, b in zip(full_stats, val_stats)
                )
                predictions = []
                for alpha in candidates:
                    weights, intercept = self._solve(train_stats, float(alpha))
                    predictions.append(self._validation_scores(
                        validation_features, weights, intercept
                    ))
                validation_predictions.append(predictions)
                del validation_features, val_stats, train_stats

        best_i = 1
        best_j = 1
        self.fisher_weight = 0.4
        if can_validate:
            best_accuracy = -1.0
            for i, fs in enumerate(validation_predictions[0]):
                for j, ps in enumerate(validation_predictions[1]):
                    for blend in (0.2, 0.35, 0.5, 0.65, 0.8):
                        scores = blend * fs + (1.0 - blend) * ps
                        accuracy = np.mean(scores.argmax(axis=1) == truth)
                        if accuracy > best_accuracy:
                            best_accuracy = accuracy
                            best_i, best_j = i, j
                            self.fisher_weight = blend
            self.validation_accuracy_ = float(best_accuracy)

        self.fisher_weights, self.fisher_intercept = self._solve(
            all_stats[0], float(candidates[best_i])
        )
        self.patch_weights, self.patch_intercept = self._solve(
            all_stats[1], float(candidates[best_j])
        )
        self.ridge_parameters_ = (
            float(candidates[best_i]), float(candidates[best_j])
        )
        del fisher, patch, all_stats, validation_predictions
        self.fit_seconds_ = time.monotonic() - started

        # Warm up the exact single-image inference path.
        self.predict(np.asarray(X_train[:1]))
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self._constant:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)

        key = None
        if len(images) == 1:
            key = images[0].tobytes()
            if key in self._cache:
                result = self._cache.pop(key)
                self._cache[key] = result
                return np.asarray([result], dtype=self.classes.dtype)

        results = []
        for start in range(0, len(images), 64):
            original = self._images(images[start:start + 64])
            b = len(original)
            views = torch.stack((original, original.flip(-1)), dim=1)
            f, p = self._features(views.reshape(-1, 3, 32, 32))
            fisher_scores = (
                (f @ self.fisher_weights).reshape(b, 2, -1).mean(dim=1)
                + self.fisher_intercept
            )
            patch_scores = (
                (p @ self.patch_weights).reshape(b, 2, -1).mean(dim=1)
                + self.patch_intercept
            )
            scores = (
                self.fisher_weight * fisher_scores
                + (1.0 - self.fisher_weight) * patch_scores
            )
            results.append(scores.argmax(dim=1).cpu().numpy())

        predictions = self.classes[np.concatenate(results)]
        if key is not None:
            self._cache[key] = predictions[0]
            if len(self._cache) > 128:
                self._cache.popitem(last=False)
        return predictions
