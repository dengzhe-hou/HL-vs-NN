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
        self.dictionary_size = 512
        self.cache = OrderedDict()

    @staticmethod
    def _normalize(x, dim=-1):
        return x / x.square().sum(dim, keepdim=True).clamp_min(1e-12).sqrt()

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

    def _images(self, images):
        return (
            torch.as_tensor(np.ascontiguousarray(images), device=self.device)
            .permute(0, 3, 1, 2)
            .float()
            .mul_(1.0 / 255.0)
        )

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
        angle = torch.remainder(torch.atan2(dy, dx), math.pi) * (8.0 / math.pi)
        lower = angle.floor().long()
        fraction = angle - lower

        hist = torch.zeros(
            len(rgb), 8, 32, 32, dtype=torch.float32, device=self.device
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

    def _raw_patches(self, rgb):
        patches = self._windows(rgb, 6, 2).reshape(len(rgb), 196, 108)
        patches = patches - patches.mean(-1, keepdim=True)
        return patches / (patches.square().mean(-1, keepdim=True) + 0.01).sqrt()

    def _kmeans(self, x, count, iterations, spherical=False):
        ids = torch.randperm(
            len(x), generator=self.generator, device=self.device
        )[:count]
        centers = x[ids].clone()
        if spherical:
            centers = self._normalize(centers)

        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            masses = torch.zeros(count, device=self.device)
            norms = centers.square().sum(1)
            for start in range(0, len(x), 4096):
                z = x[start:start + 4096]
                similarities = z @ centers.T
                if spherical:
                    labels = similarities.argmax(1)
                else:
                    labels = (norms[None] - 2.0 * similarities).argmin(1)
                sums.index_add_(0, labels, z)
                masses.index_add_(
                    0, labels, torch.ones(len(z), device=self.device)
                )
            updated = sums / masses.clamp_min(1)[:, None]
            updated = torch.where((masses > 0)[:, None], updated, centers)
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
        self.g_first_scale = (
            self.g_std * weights.sqrt()[:, None]
        ).reciprocal()
        self.g_second_scale = (2.0 * weights).rsqrt()[:, None]

    def _responsibilities(self, x):
        return (
            -0.5 * (x.square() @ self.g_inv.T)
            + x @ self.g_mean_inv.T
            + self.g_constant
        ).softmax(-1)

    def _make_regions(self):
        coordinates = torch.arange(13, device=self.device)
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        regions = [torch.ones(13, 13, device=self.device)]
        for row in range(2):
            for col in range(2):
                regions.append(
                    ((yy * 2 // 13 == row) & (xx * 2 // 13 == col)).float()
                )
        self.fisher_masks = torch.stack(regions).reshape(5, 169)

        coordinates = torch.arange(14, device=self.device)
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        masks = []
        coarse_indices = []
        for size in (4, 2):
            for row in range(size):
                for col in range(size):
                    mask = (
                        (yy * size // 14 == row)
                        & (xx * size // 14 == col)
                    ).flatten()
                    masks.append(mask.float() / mask.sum())
                    if size == 2:
                        coarse_indices.append(torch.where(mask)[0])
        self.dictionary_pool = torch.stack(masks[:16])
        self.coarse_indices = coarse_indices

    def _learn(self, X, rng):
        ids = rng.choice(len(X), min(1800, len(X)), replace=False)
        local_samples = []
        raw_samples = []
        for start in range(0, len(ids), 64):
            rgb = self._images(X[ids[start:start + 64]])
            local = self._local(rgb).reshape(-1, 176)
            raw = self._raw_patches(rgb).reshape(-1, 108)
            lp = torch.randperm(
                len(local), generator=self.generator, device=self.device
            )[:min(4096, len(local))]
            rp = torch.randperm(
                len(raw), generator=self.generator, device=self.device
            )[:min(4096, len(raw))]
            local_samples.append(local[lp])
            raw_samples.append(raw[rp])

        local = torch.cat(local_samples)
        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(len(centered) - 1, 1)
        values, vectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, 176, max(1, len(local) - 1))
        self.pca_matrix = vectors[:, -dimensions:] / (
            values[-dimensions:].clamp_min(1e-7) + 0.002
        ).sqrt()
        projected = (centered @ self.pca_matrix)[:80000].contiguous()

        count = min(self.components, len(projected))
        means = self._kmeans(projected, count, 14)
        variance = projected.var(0, unbiased=False).clamp_min(0.05)
        variances = variance.expand(count, -1).clone()
        weights = torch.full((count,), 1.0 / count, device=self.device)
        self._set_gmm(means, variances, weights)

        for _ in range(28):
            mass = torch.zeros(count, device=self.device)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for start in range(0, len(projected), 8192):
                z = projected[start:start + 8192]
                q = self._responsibilities(z)
                mass += q.sum(0)
                first.addmm_(q.T, z)
                second.addmm_(q.T, z.square())
            mass = mass.clamp_min(1e-4)
            means = first / mass[:, None]
            variances = (second / mass[:, None] - means.square()).clamp_min(0.03)
            weights = mass / mass.sum()
            self._set_gmm(means, variances, weights)

        raw = torch.cat(raw_samples)
        self.patch_mean = raw.mean(0)
        centered_raw = raw - self.patch_mean
        covariance = centered_raw.T @ centered_raw / max(len(raw) - 1, 1)
        values, vectors = torch.linalg.eigh(covariance)
        self.zca = (vectors * (values.clamp_min(0) + 0.08).rsqrt()) @ vectors.T
        whitened = self._normalize(centered_raw @ self.zca)
        self.dictionary = self._kmeans(
            whitened[:100000],
            min(self.dictionary_size, len(whitened)),
            26,
            spherical=True,
        ).T.contiguous()
        self._make_regions()

    def _encode_tensor(self, rgb):
        b = len(rgb)
        local = (self._local(rgb) - self.pca_mean) @ self.pca_matrix
        q = self._responsibilities(local)
        k = q.shape[-1]

        weighted = (
            q[:, None] * self.fisher_masks[None, :, :, None]
        ).permute(0, 1, 3, 2).reshape(b, 5 * k, 169)
        mass = weighted.sum(-1).reshape(b, 5, k, 1)
        first_moment = (weighted @ local).reshape(b, 5, k, -1)
        second_moment = (weighted @ local.square()).reshape(b, 5, k, -1)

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
        fisher = torch.cat((first, second), -1).reshape(b, 5, -1)
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher = self._normalize(self._normalize(fisher).flatten(1))

        raw = self._raw_patches(rgb)
        whitened = self._normalize((raw - self.patch_mean) @ self.zca)
        activation = (whitened @ self.dictionary - 0.18).clamp_min_(0)
        fine = (self.dictionary_pool @ activation).flatten(1)
        coarse = torch.stack(
            [activation[:, ids].amax(1) for ids in self.coarse_indices], 1
        ).flatten(1)
        dictionary_features = torch.cat((fine, 0.5 * coarse), 1).sqrt_()
        dictionary_features = self._normalize(dictionary_features)

        mean4 = self._pool(rgb, 4)
        mean8 = self._pool(rgb, 8)
        variance4 = (self._pool(rgb.square(), 4) - mean4.square()).clamp_min_(0)
        colors = torch.cat(
            (
                (mean4 - 0.5).flatten(1),
                (mean8 - 0.5).flatten(1) * 0.5,
                variance4.sqrt().flatten(1) * 0.5,
            ),
            1,
        )
        colors = self._normalize(colors)
        return torch.cat((fisher, dictionary_features, colors * 0.35), 1)

    def _encode(self, images):
        rgb = self._images(images)
        b = len(rgb)
        both = self._encode_tensor(torch.cat((rgb, rgb.flip(-1)), 0))
        return (both[:b] + both[b:]) * 0.5

    def _accumulate(self, features, labels, ids, gram, rhs, sums):
        for start in range(0, len(ids), 512):
            selected = ids[start:start + 512]
            z = features[selected].to(self.device, dtype=torch.float32)
            target = torch.as_tensor(labels[selected], device=self.device)
            one_hot = torch.zeros(
                len(selected), len(self.classes), device=self.device
            )
            one_hot.scatter_(1, target[:, None], 1.0)
            gram.addmm_(z.T, z)
            rhs.addmm_(z.T, one_hot)
            sums += z.sum(0)

    def _solve(self, gram, rhs, ridge):
        matrix = gram.clone()
        matrix.diagonal().add_(ridge)
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            matrix.diagonal().add_(max(ridge, 0.01))
            factor = torch.linalg.cholesky(matrix)
        del matrix
        return torch.cholesky_solve(rhs, factor)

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
        features = torch.empty((n, dimension), dtype=torch.float32, device="cpu")
        features[:len(first)].copy_(first.cpu())
        for start in range(len(first), n, batch_size):
            features[start:start + batch_size].copy_(
                self._encode(X_train[start:start + batch_size]).cpu()
            )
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

        gram = torch.zeros(
            dimension, dimension, device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros(
            dimension, len(self.classes), device=self.device, dtype=torch.float32
        )
        sums = torch.zeros(dimension, device=self.device)
        self._accumulate(features, labels, training_ids, gram, rhs, sums)

        train_n = len(training_ids)
        center = sums / train_n
        counts = torch.as_tensor(
            np.bincount(labels[training_ids], minlength=len(self.classes)),
            device=self.device,
            dtype=torch.float32,
        )
        gram.addmm_(center[:, None], center[None], alpha=-float(train_n))
        rhs -= center[:, None] * counts[None]
        prior = counts / train_n

        if len(validation_ids):
            validation = features[validation_ids].to(self.device) - center
            validation_labels = torch.as_tensor(
                labels[validation_ids], device=self.device
            )
        else:
            validation = None

        best_ridge = max(self.ridge, 1e-4)
        best_correct = -1
        candidates = [
            max(self.ridge, 1e-4),
            max(self.ridge / 10.0, 1e-4),
            max(self.ridge * 10.0, 1e-4),
        ]
        if validation is not None:
            for ridge in dict.fromkeys(candidates):
                if best_correct >= 0 and time.monotonic() - started > 3050:
                    break
                weights = self._solve(gram, rhs, ridge)
                scores = validation @ weights + prior
                correct = int(
                    (scores.argmax(1) == validation_labels).sum().item()
                )
                if correct > best_correct:
                    best_correct = correct
                    best_ridge = ridge
                del weights, scores
            del validation, validation_labels

        gram.addmm_(center[:, None], center[None], alpha=float(train_n))
        rhs += center[:, None] * counts[None]
        self._accumulate(
            features, labels, validation_ids, gram, rhs, sums
        )
        full_center = sums / n
        full_counts = torch.as_tensor(
            np.bincount(labels, minlength=len(self.classes)),
            device=self.device,
            dtype=torch.float32,
        )
        gram.addmm_(
            full_center[:, None], full_center[None], alpha=-float(n)
        )
        rhs -= full_center[:, None] * full_counts[None]
        self.weights = self._solve(
            gram, rhs, max(best_ridge * n / train_n, 1e-4)
        )
        self.intercept = full_counts / n - full_center @ self.weights
        self.selected_ridge = best_ridge
        del features, gram, rhs, sums
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        self._encode(X_train[:1]) @ self.weights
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
            scores = self._encode(X) @ self.weights + self.intercept
            result = self.classes[int(scores.argmax(1).item())]
            self.cache[key] = result
            if len(self.cache) > 12000:
                self.cache.popitem(last=False)
            return np.asarray([result], dtype=self.classes.dtype)

        output = np.empty(len(X), dtype=self.classes.dtype)
        for start in range(0, len(X), 32):
            batch = X[start:start + 32]
            scores = self._encode(batch) @ self.weights + self.intercept
            indices = scores.argmax(1).cpu().numpy()
            output[start:start + len(batch)] = self.classes[indices]
        return output
