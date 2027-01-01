import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=64, dims=24, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _pixels(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).to(torch.float32).div_(255.0)

    def _maps(self, images):
        rgb = self._pixels(images)
        gray = (
            0.299 * rgb[..., 0]
            + 0.587 * rgb[..., 1]
            + 0.114 * rgb[..., 2]
        )
        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
        gx[:, :, 1:-1] = 0.5 * (gray[:, :, 2:] - gray[:, :, :-2])
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = 0.5 * (gray[:, 2:] - gray[:, :-2])
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = torch.sqrt(gx.square() + gy.square() + 1e-12)
        orientation = torch.remainder(torch.atan2(gy, gx), math.pi)
        orientation = orientation * (8.0 / math.pi)
        lower = orientation.floor().long()
        fraction = orientation - lower
        hog = torch.zeros(
            (*gray.shape, 8), dtype=torch.float32, device=self.device
        )
        hog.scatter_add_(
            -1, (lower % 8).unsqueeze(-1),
            (magnitude * (1.0 - fraction)).unsqueeze(-1)
        )
        hog.scatter_add_(
            -1, ((lower + 1) % 8).unsqueeze(-1),
            (magnitude * fraction).unsqueeze(-1)
        )
        return rgb, hog

    @staticmethod
    def _pool(x, size):
        b, h, w, c = x.shape
        return x.reshape(
            b, h // size, size, w // size, size, c
        ).mean(dim=(2, 4))

    def _descriptors(self, images, auxiliary=False):
        rgb, hog = self._maps(images)
        descriptors = []
        for cell, step in ((2, 2), (4, 1)):
            cells = torch.cat(
                (self._pool(hog, cell), self._pool(rgb, cell)), dim=-1
            )
            blocks = cells.unfold(1, 4, step).unfold(2, 4, step)
            blocks = blocks.permute(0, 1, 2, 4, 5, 3).reshape(
                len(images), -1, 16, 11
            )
            h = blocks[..., :8].reshape(len(images), -1, 128)
            h = torch.sqrt(
                h / h.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            )
            c = blocks[..., 8:].reshape(len(images), -1, 48)
            descriptors.append(torch.cat((h, (c - 0.5) * 0.55), dim=-1))
        local = torch.cat(descriptors, dim=1)

        if not auxiliary:
            return local

        color8 = self._pool(rgb, 4).flatten(1) - 0.5
        color4 = self._pool(rgb, 8).flatten(1) - 0.5
        color = torch.cat((color8, color4), dim=1)
        color = color / color.norm(dim=1, keepdim=True).clamp_min(1e-8)

        global_hog = self._pool(hog, 4).flatten(1)
        global_hog = torch.sqrt(
            global_hog / global_hog.sum(dim=1, keepdim=True).clamp_min(1e-8)
        )
        return local, color, global_hog

    def _project(self, descriptors):
        return (descriptors - self.pca_mean) @ self.projection

    def _posterior(self, x):
        logits = (
            -0.5 * x.square() @ self.inverse_variance.T
            + x @ self.mean_precision.T
            + self.log_constant
        )
        return torch.softmax(logits, dim=-1)

    def _refresh_mixture(self):
        self.inverse_variance = self.variances.reciprocal()
        self.mean_precision = self.means * self.inverse_variance
        self.log_constant = (
            self.mixture_weights.log()
            - 0.5 * self.variances.log().sum(dim=1)
            - 0.5 * (self.means.square() * self.inverse_variance).sum(dim=1)
        )
        self.inverse_std = self.variances.rsqrt()
        self.inverse_weight = self.mixture_weights.rsqrt()

    def _fit_mixture(self, x, generator):
        n, d = x.shape
        k = min(self.components, n)
        self.components_ = k
        first = int(torch.randint(n, (1,), generator=generator).item())
        centers = [x[first]]
        nearest = (x - centers[0]).square().sum(dim=1)

        for _ in range(1, k):
            probabilities = nearest / nearest.sum().clamp_min(1e-12)
            index = int(torch.multinomial(probabilities, 1).item())
            centers.append(x[index])
            distance = (x - centers[-1]).square().sum(dim=1)
            nearest = torch.minimum(nearest, distance)

        centers = torch.stack(centers)
        x_squared = x.square()
        x_norm = x_squared.sum(dim=1, keepdim=True)

        for _ in range(16):
            distances = x_norm + centers.square().sum(dim=1) - 2 * x @ centers.T
            assignment = distances.argmin(dim=1)
            counts = torch.bincount(assignment, minlength=k).to(torch.float32)
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignment, x)
            updated = sums / counts.clamp_min(1).unsqueeze(1)
            centers = torch.where((counts > 0).unsqueeze(1), updated, centers)

        self.means = centers
        counts = torch.bincount(assignment, minlength=k).to(torch.float32)
        second = torch.zeros_like(centers)
        second.index_add_(0, assignment, x_squared)
        global_variance = x.var(dim=0, unbiased=False).clamp_min(0.05)
        variance = second / counts.clamp_min(1).unsqueeze(1) - centers.square()
        self.variances = torch.maximum(variance, 0.08 * global_variance)
        self.mixture_weights = (counts + 1.0) / (n + k)

        for _ in range(32):
            self._refresh_mixture()
            mass = torch.zeros(k, device=self.device)
            first_moment = torch.zeros_like(centers)
            second_moment = torch.zeros_like(centers)
            for start in range(0, n, 16384):
                z = x[start:start + 16384]
                q = self._posterior(z)
                mass += q.sum(dim=0)
                first_moment += q.T @ z
                second_moment += q.T @ z.square()
            denominator = mass.clamp_min(1e-6).unsqueeze(1)
            self.means = first_moment / denominator
            variance = second_moment / denominator - self.means.square()
            self.variances = torch.maximum(variance, 0.035 * global_variance)
            self.mixture_weights = (mass + 1.0) / (n + k)
        self._refresh_mixture()

    def _encode(self, images):
        descriptors, color, global_hog = self._descriptors(images, auxiliary=True)
        x = self._project(descriptors)
        b, length, d = x.shape
        q = self._posterior(x.reshape(-1, d)).reshape(
            b, length, self.components_
        )
        regional_q = (
            q[:, None] * self.regions[None, :, :, None]
        ).permute(0, 1, 3, 2).contiguous()

        mass = regional_q.sum(dim=-1)
        first = torch.matmul(regional_q, x[:, None])
        second = torch.matmul(regional_q, x.square()[:, None])

        first = (
            first - mass[..., None] * self.means
        ) * self.inverse_std
        second = (
            second
            - 2.0 * self.means * (
                first / self.inverse_std + mass[..., None] * self.means
            )
            + mass[..., None] * self.means.square()
        ) * self.inverse_variance - mass[..., None]

        first *= self.inverse_weight[:, None]
        second *= (self.inverse_weight / math.sqrt(2.0))[:, None]
        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = fv.sign() * fv.abs().clamp_min(1e-16).sqrt()
        fv = fv / fv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fv = fv * self.region_scale[None, :, None]
        fv = fv.flatten(1)
        fv = fv / fv.norm(dim=1, keepdim=True).clamp_min(1e-8)

        features = torch.cat(
            (0.88 * fv, 0.32 * color, 0.35 * global_hog), dim=1
        )
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _statistics(self, features, labels, indices):
        d = features.shape[1]
        c = len(self.classes)
        gram = torch.zeros((d, d), device=self.device)
        rhs = torch.zeros((d, c), device=self.device)
        total = torch.zeros(d, device=self.device)
        target_total = torch.zeros(c, device=self.device)
        count = 0

        for start in range(0, len(indices), 1024):
            ids = indices[start:start + 1024]
            f = features[ids].float()
            target = torch.zeros((len(ids), c), device=self.device)
            target.scatter_(1, labels[ids, None], 1.0)
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, target)
            total += f.sum(dim=0)
            target_total += target.sum(dim=0)
            count += len(ids)

        return gram, rhs, total, target_total, count

    @staticmethod
    def _solve(gram, rhs, total, target_total, count, regularization):
        mean = total / count
        prior = target_total / count
        matrix = gram.clone()
        matrix.addmm_(total[:, None], total[None, :], alpha=-1.0 / count)
        matrix.diagonal().add_(regularization)
        centered_rhs = rhs - total[:, None] * prior[None, :]
        factor = torch.linalg.cholesky(matrix)
        weights = torch.cholesky_solve(centered_rhs, factor)
        bias = prior - mean @ weights
        return weights, bias

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        if self.device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, 0.10 * total_memory)
            fraction = max(0.1, (total_memory - reserve) / total_memory - 0.015)
            torch.cuda.set_per_process_memory_fraction(fraction, self.device)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        images = np.asarray(X_train)
        labels_numpy = np.asarray(y_train).reshape(-1)
        self.classes, encoded_labels = np.unique(labels_numpy, return_inverse=True)
        n = len(images)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")

        rng = np.random.default_rng(seed)
        generator = torch.Generator().manual_seed(int(seed))
        sample_ids = rng.permutation(n)[:min(n, 4096)]
        local_parts = []
        for start in range(0, len(sample_ids), 128):
            local_parts.append(
                self._descriptors(images[sample_ids[start:start + 128]]).flatten(0, 1)
            )
        local = torch.cat(local_parts)
        del local_parts
        self.pca_mean = local.mean(dim=0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, local.shape[1])
        eigenvalues = eigenvalues[-dimensions:].flip(0).clamp_min(1e-7)
        eigenvectors = eigenvectors[:, -dimensions:].flip(1)
        self.projection = eigenvectors / torch.sqrt(
            eigenvalues + 0.015 * eigenvalues.mean()
        )[None, :]
        projected = centered @ self.projection
        del local, centered, covariance
        if len(projected) > 180000:
            selected = rng.choice(len(projected), 180000, replace=False)
            projected = projected[
                torch.as_tensor(selected, device=self.device)
            ].contiguous()
        self._fit_mixture(projected, generator)
        del projected

        coordinates = []
        for cell, step in ((2, 2), (4, 1)):
            size = 32 // cell
            starts = torch.arange(0, size - 3, step, device=self.device)
            centers = (starts.float() + 2.0) * cell / 32.0
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            coordinates.append(torch.stack((yy.flatten(), xx.flatten()), dim=1))
        coordinates = torch.cat(coordinates)
        yy, xx = coordinates[:, 0], coordinates[:, 1]
        regions = [torch.ones_like(yy)]
        for row in (0, 1):
            for column in (0, 1):
                vertical = yy < 0.5 if row == 0 else yy >= 0.5
                horizontal = xx < 0.5 if column == 0 else xx >= 0.5
                regions.append((vertical & horizontal).float())
        self.regions = torch.stack(regions)
        self.region_scale = torch.tensor(
            [1.0, 0.65, 0.65, 0.65, 0.65], device=self.device
        )

        example = self._encode(images[:1])
        feature_dim = example.shape[1]
        features = torch.empty(
            (2 * n, feature_dim), dtype=torch.float16, device=self.device
        )
        batch_size = 96 if self.device.type == "cuda" else 24
        for start in range(0, n, batch_size):
            stop = min(n, start + batch_size)
            batch = images[start:stop]
            features[start:stop] = self._encode(batch).half()
            features[n + start:n + stop] = self._encode(
                np.ascontiguousarray(batch[:, :, ::-1, :])
            ).half()

        labels = torch.as_tensor(
            np.tile(encoded_labels, 2), dtype=torch.long, device=self.device
        )
        validation_ids = []
        if n >= 1000:
            for category in range(len(self.classes)):
                ids = np.flatnonzero(encoded_labels == category)
                rng.shuffle(ids)
                amount = max(1, int(round(0.1 * len(ids))))
                if len(ids) > 1:
                    validation_ids.extend(ids[:min(amount, len(ids) - 1)].tolist())
        validation_ids = np.asarray(validation_ids, dtype=np.int64)
        mask = np.ones(n, dtype=bool)
        mask[validation_ids] = False
        fitting_ids = np.flatnonzero(mask)
        indices = torch.as_tensor(
            np.concatenate((fitting_ids, fitting_ids + n)), device=self.device
        )
        statistics = self._statistics(features, labels, indices)
        chosen_ridge = max(self.ridge, 0.01)

        if len(validation_ids):
            val = torch.as_tensor(validation_ids, device=self.device)
            validation_features = (
                features[val].float() + features[val + n].float()
            ) * 0.5
            validation_labels = labels[val]
            best_accuracy = -1.0
            candidates = [chosen_ridge, chosen_ridge * 0.2, chosen_ridge * 5.0]
            for regularization in candidates:
                if best_accuracy >= 0 and time.monotonic() - started > 3400:
                    break
                weights, bias = self._solve(*statistics, regularization)
                predicted = (validation_features @ weights + bias).argmax(dim=1)
                accuracy = (predicted == validation_labels).float().mean().item()
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    chosen_ridge = regularization
                del weights, bias
            del validation_features

            gram, rhs, total, target_total, count = statistics
            extra_indices = torch.cat((val, val + n))
            for start in range(0, len(extra_indices), 1024):
                ids = extra_indices[start:start + 1024]
                f = features[ids].float()
                target = torch.zeros(
                    (len(ids), len(self.classes)), device=self.device
                )
                target.scatter_(1, labels[ids, None], 1.0)
                gram.addmm_(f.T, f)
                rhs.addmm_(f.T, target)
                total += f.sum(dim=0)
                target_total += target.sum(dim=0)
                count += len(ids)
            statistics = gram, rhs, total, target_total, count

        self.weights, self.bias = self._solve(*statistics, chosen_ridge)
        self.selected_ridge_ = chosen_ridge
        self._cache = OrderedDict()
        del features, statistics, labels
        if len(validation_ids):
            del gram, rhs, total, target_total
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.predict(images[:1])
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if len(images) == 1:
            key = np.ascontiguousarray(images[0]).tobytes()
            if key in self._cache:
                label = self._cache.pop(key)
                self._cache[key] = label
                return np.asarray([label], dtype=self.classes.dtype)
            views = np.concatenate(
                (images, np.ascontiguousarray(images[:, :, ::-1, :])), axis=0
            )
            features = self._encode(views)
            scores = (features[0:1] + features[1:2]) @ self.weights
            scores = scores * 0.5 + self.bias
            label = self.classes[int(scores.argmax(dim=1).item())]
            self._cache[key] = label
            if len(self._cache) > 2048:
                self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        predictions = []
        for start in range(0, len(images), 96):
            batch = images[start:start + 96]
            features = self._encode(batch)
            flipped = self._encode(
                np.ascontiguousarray(batch[:, :, ::-1, :])
            )
            scores = ((features + flipped) * 0.5) @ self.weights + self.bias
            predictions.append(scores.argmax(dim=1).cpu().numpy())
        return self.classes[np.concatenate(predictions)]
