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
        self.dictionary_size = 384
        self.landmark_count = 2048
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

    def _images(self, x):
        return (
            torch.as_tensor(np.ascontiguousarray(x), device=self.device)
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
            len(rgb), 8, 32, 32, device=self.device, dtype=torch.float32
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
        hog = self._normalize(self._normalize(hog).clamp_max(0.2))
        cells = rgb.reshape(len(rgb), 3, 16, 2, 16, 2).mean((3, 5))
        color = self._windows(cells, 4, 1).reshape(len(rgb), 169, 48)
        return torch.cat((hog, (color - 0.5) * 0.5), -1)

    def _raw_patches(self, rgb):
        p = self._windows(rgb, 6, 2).reshape(len(rgb), 196, 108)
        p = p - p.mean(-1, keepdim=True)
        return p / (p.square().mean(-1, keepdim=True) + 0.01).sqrt()

    @staticmethod
    def _distances(x, centers):
        return (
            x.square().sum(1, keepdim=True)
            + centers.square().sum(1).unsqueeze(0)
            - 2.0 * (x @ centers.T)
        ).clamp_min_(0)

    def _kmeans(self, x, count, iterations, spherical=False):
        ids = torch.randperm(
            len(x), generator=self.generator, device=self.device
        )
        centers = x[ids[:count]].clone()
        if spherical:
            centers = self._normalize(centers)
        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            mass = torch.zeros(count, device=self.device)
            for start in range(0, len(x), 4096):
                z = x[start:start + 4096]
                if spherical:
                    labels = (z @ centers.T).argmax(1)
                else:
                    labels = self._distances(z, centers).argmin(1)
                sums.index_add_(0, labels, z)
                mass.index_add_(0, labels, torch.ones(len(z), device=self.device))
            updated = sums / mass.clamp_min(1).unsqueeze(1)
            updated[mass < 1] = centers[mass < 1]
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

    def _responsibilities(self, x):
        return (
            -0.5 * (x.square() @ self.g_inv.T)
            + x @ self.g_mean_inv.T
            + self.g_constant
        ).softmax(-1)

    def _learn(self, X, rng):
        ids = rng.choice(len(X), min(1600, len(X)), replace=False)
        local_samples = []
        raw_samples = []
        for start in range(0, len(ids), 64):
            rgb = self._images(X[ids[start:start + 64]])
            local = self._local(rgb).reshape(-1, 176)
            raw = self._raw_patches(rgb).reshape(-1, 108)
            a = torch.randperm(
                len(local), generator=self.generator, device=self.device
            )[:4096]
            b = torch.randperm(
                len(raw), generator=self.generator, device=self.device
            )[:4096]
            local_samples.append(local[a])
            raw_samples.append(raw[b])

        local = torch.cat(local_samples)
        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(len(centered) - 1, 1)
        values, vectors = torch.linalg.eigh(covariance)
        d = min(self.dims, local.shape[1], len(local) - 1)
        self.pca_matrix = vectors[:, -d:] / (
            values[-d:].clamp_min(1e-7) + 0.002
        ).sqrt()
        projected = (centered @ self.pca_matrix)[:70000].contiguous()
        count = min(self.components, len(projected))
        means = self._kmeans(projected, count, 12)
        variances = (
            projected.var(0, unbiased=False).clamp_min(0.05)
            .expand(count, -1).clone()
        )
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
            mass.clamp_min_(1e-4)
            means = first / mass[:, None]
            variances = (second / mass[:, None] - means.square()).clamp_min(0.03)
            self._set_gmm(means, variances, mass / mass.sum())

        raw = torch.cat(raw_samples)
        self.patch_mean = raw.mean(0)
        raw = raw - self.patch_mean
        covariance = raw.T @ raw / max(len(raw) - 1, 1)
        values, vectors = torch.linalg.eigh(covariance)
        self.zca = (vectors * (values.clamp_min(0) + 0.08).rsqrt()) @ vectors.T
        whitened = self._normalize(raw @ self.zca)
        self.dictionary = self._kmeans(
            whitened[:90000],
            min(self.dictionary_size, len(whitened)),
            25,
            spherical=True
        ).T.contiguous()

        coordinates = torch.arange(13, device=self.device)
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        masks = [torch.ones(13, 13, device=self.device)]
        for row in range(2):
            for col in range(2):
                masks.append(
                    ((yy * 2 // 13 == row) & (xx * 2 // 13 == col)).float()
                )
        self.fisher_masks = torch.stack(masks).reshape(5, 169)
        coordinates = torch.arange(14, device=self.device)
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        means = []
        for row in range(4):
            for col in range(4):
                mask = (
                    (yy * 4 // 14 == row) & (xx * 4 // 14 == col)
                ).float().flatten()
                means.append(mask / mask.sum())
        self.pool_matrix = torch.stack(means)
        self.max_regions = []
        for row in range(2):
            for col in range(2):
                self.max_regions.append(
                    ((yy * 2 // 14 == row) & (xx * 2 // 14 == col)).flatten()
                )

    def _encode_tensor(self, rgb):
        b = len(rgb)
        local = (self._local(rgb) - self.pca_mean) @ self.pca_matrix
        q = self._responsibilities(local)
        weighted = q[:, None] * self.fisher_masks[None, :, :, None]
        mass = weighted.sum(2).unsqueeze(-1)
        first_moment = weighted.transpose(2, 3) @ local[:, None]
        second_moment = weighted.transpose(2, 3) @ local.square()[:, None]
        first = (first_moment - mass * self.g_means) / self.g_std
        second = (
            second_moment
            - 2.0 * first_moment * self.g_means
            + mass * self.g_means.square()
        ) / self.g_variances - mass
        first = first / self.g_weights.sqrt()[None, None, :, None]
        second = second / (2.0 * self.g_weights).sqrt()[None, None, :, None]
        fisher = torch.cat((first, second), -1).reshape(b, 5, -1)
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher = self._normalize(self._normalize(fisher).flatten(1))

        raw = self._raw_patches(rgb)
        whitened = self._normalize((raw - self.patch_mean) @ self.zca)
        activation = (whitened @ self.dictionary - 0.18).clamp_min_(0)
        averages = (self.pool_matrix @ activation).flatten(1)
        maxima = torch.cat(
            [activation[:, region].amax(1) * 0.5 for region in self.max_regions],
            1
        )
        dictionary = self._normalize(
            torch.cat((averages, maxima), 1).clamp_min_(0).sqrt_()
        )
        colors = torch.cat(
            (
                (self._pool(rgb, 4) - 0.5).flatten(1),
                (self._pool(rgb, 8) - 0.5).flatten(1) * 0.5
            ), 1
        )
        return torch.cat((fisher, dictionary, self._normalize(colors) * 0.35), 1)

    def _encode(self, X):
        rgb = self._images(X)
        b = len(rgb)
        z = self._encode_tensor(torch.cat((rgb, rgb.flip(-1)), 0))
        return (z[:b] + z[b:]) * 0.5

    def _targets(self, labels):
        target = torch.zeros(len(labels), len(self.classes), device=self.device)
        indices = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        target.scatter_(1, indices[:, None], 1.0)
        return target

    def _statistics(self, features, labels, ids):
        d = features.shape[1]
        gram = torch.zeros(d, d, device=self.device)
        rhs = torch.zeros(d, len(self.classes), device=self.device)
        total = torch.zeros(d, device=self.device)
        for start in range(0, len(ids), 768):
            chosen = ids[start:start + 768]
            z = features[chosen].to(self.device, dtype=torch.float32)
            total += z.sum(0)
            gram.addmm_(z.T, z)
            rhs.addmm_(z.T, self._targets(labels[chosen]))
        return gram, rhs, total

    def _solve(self, gram, rhs, ridge):
        matrix = gram.clone()
        matrix.diagonal().add_(ridge)
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            matrix.diagonal().add_(max(ridge, 0.05))
            factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, factor)

    def _linear_scores(self, features, ids, weights, intercept):
        outputs = []
        for start in range(0, len(ids), 512):
            z = features[ids[start:start + 512]].to(self.device)
            outputs.append((z @ weights + intercept).cpu())
        return torch.cat(outputs).numpy()

    def _kernel(self, x):
        x = self._normalize(x)
        distance = (
            x.square().sum(1, keepdim=True)
            + self.landmark_norm[None]
            - 2.0 * (x @ self.landmarks.T)
        ).clamp_min_(0)
        scaled = distance * self.kernel_scale
        return 0.5 * torch.exp(-scaled) + 0.5 * torch.exp(-2.0 * scaled)

    def _fit_kernel(self, features, labels, training_ids, validation_ids, rng,
                    linear_validation, started):
        self.kernel_mix = 0.0
        if len(validation_ids) == 0 or time.monotonic() - started > 2800:
            return

        count = min(self.landmark_count, len(training_ids))
        landmark_ids = rng.choice(training_ids, count, replace=False)
        self.landmarks = self._normalize(
            features[landmark_ids].to(self.device)
        ).contiguous()
        self.landmark_norm = self.landmarks.square().sum(1)
        distances = self._distances(self.landmarks[:512], self.landmarks)
        positive = distances[distances > 1e-5]
        median = positive.median() if positive.numel() else distances.new_tensor(1.0)
        self.kernel_scale = 1.0 / max(float(median.item()), 1e-3)
        del distances, positive

        kmm = self._kernel(self.landmarks)
        kmm = (kmm + kmm.T) * 0.5
        kmm.diagonal().add_(0.001)
        chol = torch.linalg.cholesky(kmm)
        del kmm

        mapped = torch.empty(len(features), count, dtype=torch.float32)
        for start in range(0, len(features), 256):
            z = features[start:start + 256].to(self.device)
            kernel = self._kernel(z)
            mapped[start:start + len(z)] = torch.linalg.solve_triangular(
                chol, kernel.T, upper=False
            ).T.cpu()

        gram, rhs, total = self._statistics(mapped, labels, training_ids)
        ntrain = len(training_ids)
        counts = torch.as_tensor(
            np.bincount(labels[training_ids], minlength=len(self.classes)),
            device=self.device, dtype=torch.float32
        )
        center = total / ntrain
        gram.addmm_(total[:, None], total[None], alpha=-1.0 / ntrain)
        rhs -= center[:, None] * counts[None]
        prior = counts / ntrain
        truth = labels[validation_ids]
        baseline_correct = int((linear_validation.argmax(1) == truth).sum())
        best_correct = baseline_correct
        best_loss = float("inf")
        best_ridge = 0.1
        best_mix = 0.0
        for ridge in (0.03, 0.1, 0.3, 1.0):
            weights = self._solve(gram, rhs, ridge)
            intercept = prior - center @ weights
            nonlinear = self._linear_scores(
                mapped, validation_ids, weights, intercept
            )
            for mix in (0.15, 0.3, 0.45, 0.6):
                scores = (1.0 - mix) * linear_validation + mix * nonlinear
                correct = int((scores.argmax(1) == truth).sum())
                residual = scores.copy()
                residual[np.arange(len(truth)), truth] -= 1.0
                loss = float(np.mean(residual * residual))
                if correct > best_correct or (
                    correct == best_correct and best_mix > 0.0 and loss < best_loss
                ):
                    best_correct = correct
                    best_loss = loss
                    best_ridge = ridge
                    best_mix = mix
            del weights

        if best_mix == 0.0:
            del self.landmarks, self.landmark_norm
            return

        # Restore raw moments, add validation rows, then center on all rows.
        gram.addmm_(total[:, None], total[None], alpha=1.0 / ntrain)
        rhs += center[:, None] * counts[None]
        for start in range(0, len(validation_ids), 512):
            ids = validation_ids[start:start + 512]
            z = mapped[ids].to(self.device)
            total += z.sum(0)
            gram.addmm_(z.T, z)
            rhs.addmm_(z.T, self._targets(labels[ids]))
        n = len(features)
        counts = torch.as_tensor(
            np.bincount(labels, minlength=len(self.classes)),
            device=self.device, dtype=torch.float32
        )
        center = total / n
        gram.addmm_(total[:, None], total[None], alpha=-1.0 / n)
        rhs -= center[:, None] * counts[None]
        weights = self._solve(gram, rhs, best_ridge * n / ntrain)
        self.kernel_intercept = counts / n - center @ weights
        # Collapse the Nystrom transform into the final class coefficients.
        self.kernel_weights = torch.linalg.solve_triangular(
            chol.T, weights, upper=True
        ).contiguous()
        self.kernel_mix = best_mix
        self.selected_kernel_ridge = best_ridge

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
        if len(X_train) == 0 or len(X_train) != len(y_train):
            raise ValueError("Training images and labels must have equal nonzero length.")
        if X_train.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")

        self.classes, labels = np.unique(y_train, return_inverse=True)
        self.cache.clear()
        self.constant = len(self.classes) == 1
        self.kernel_mix = 0.0
        if self.constant:
            return self

        self._learn(X_train, rng)
        n = len(X_train)
        first = self._encode(X_train[:min(32, n)])
        features = torch.empty(n, first.shape[1], dtype=torch.float32)
        features[:len(first)] = first.cpu()
        for start in range(len(first), n, 32):
            features[start:start + 32] = self._encode(
                X_train[start:start + 32]
            ).cpu()
        del first

        training_parts = []
        validation_parts = []
        for c in range(len(self.classes)):
            ids = np.flatnonzero(labels == c)
            rng.shuffle(ids)
            count = min(max(1, len(ids) // 10), max(0, len(ids) - 1))
            validation_parts.append(ids[:count])
            training_parts.append(ids[count:])
        training_ids = np.concatenate(training_parts)
        validation_ids = np.concatenate(validation_parts)
        rng.shuffle(training_ids)
        ntrain = len(training_ids)

        gram, rhs, total = self._statistics(features, labels, training_ids)
        counts = torch.as_tensor(
            np.bincount(labels[training_ids], minlength=len(self.classes)),
            device=self.device, dtype=torch.float32
        )
        center = total / ntrain
        gram.addmm_(total[:, None], total[None], alpha=-1.0 / ntrain)
        rhs -= center[:, None] * counts[None]
        prior = counts / ntrain

        best_correct = -1
        best_loss = float("inf")
        best_ridge = self.ridge
        best_validation = None
        candidates = [self.ridge, self.ridge / 10.0, self.ridge * 10.0]
        for ridge in candidates:
            if best_correct >= 0 and time.monotonic() - started > 2800:
                break
            ridge = max(ridge, 1e-4)
            weights = self._solve(gram, rhs, ridge)
            if len(validation_ids):
                scores = self._linear_scores(
                    features, validation_ids, weights, prior - center @ weights
                )
                correct = int(
                    (scores.argmax(1) == labels[validation_ids]).sum()
                )
                residual = scores.copy()
                residual[np.arange(len(scores)), labels[validation_ids]] -= 1.0
                loss = float(np.mean(residual * residual))
            else:
                scores = None
                correct = 0
                loss = 0.0
            if correct > best_correct or (
                correct == best_correct and loss < best_loss
            ):
                best_correct = correct
                best_loss = loss
                best_ridge = ridge
                best_validation = scores
            del weights
            if not len(validation_ids):
                break

        gram.addmm_(total[:, None], total[None], alpha=1.0 / ntrain)
        rhs += center[:, None] * counts[None]
        for start in range(0, len(validation_ids), 768):
            ids = validation_ids[start:start + 768]
            z = features[ids].to(self.device)
            total += z.sum(0)
            gram.addmm_(z.T, z)
            rhs.addmm_(z.T, self._targets(labels[ids]))

        counts = torch.as_tensor(
            np.bincount(labels, minlength=len(self.classes)),
            device=self.device, dtype=torch.float32
        )
        center = total / n
        gram.addmm_(total[:, None], total[None], alpha=-1.0 / n)
        rhs -= center[:, None] * counts[None]
        self.weights = self._solve(gram, rhs, best_ridge * n / ntrain)
        self.intercept = counts / n - center @ self.weights
        self.selected_ridge = best_ridge
        del gram, rhs, total, center

        self._fit_kernel(
            features, labels, training_ids, validation_ids, rng,
            best_validation, started
        )
        del features
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        # Warm the exact singleton inference path without retaining its prediction.
        self._scores(self._encode(X_train[:1])).argmax(1).cpu()
        self.fit_seconds = time.monotonic() - started
        return self

    def _scores(self, features):
        scores = features @ self.weights + self.intercept
        if self.kernel_mix > 0.0:
            nonlinear = (
                self._kernel(features) @ self.kernel_weights + self.kernel_intercept
            )
            scores = (
                (1.0 - self.kernel_mix) * scores
                + self.kernel_mix * nonlinear
            )
        return scores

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
                index = int(self._scores(self._encode(X)).argmax(1).item())
                result = self.classes[index]
                self.cache[key] = result
                if len(self.cache) > 12000:
                    self.cache.popitem(last=False)
            return np.asarray([result], dtype=self.classes.dtype)

        output = np.empty(len(X), dtype=self.classes.dtype)
        missing_ids = []
        missing_keys = []
        for i in range(len(X)):
            key = X[i].tobytes()
            if key in self.cache:
                output[i] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                missing_ids.append(i)
                missing_keys.append(key)
        for start in range(0, len(missing_ids), 32):
            ids = missing_ids[start:start + 32]
            features = self._encode(X[ids])
            indices = self._scores(features).argmax(1).cpu().numpy()
            values = self.classes[indices]
            output[ids] = values
            for key, value in zip(missing_keys[start:start + 32], values):
                self.cache[key] = value
                if len(self.cache) > 12000:
                    self.cache.popitem(last=False)
        return output
