import math
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=32, ridge=None):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = ridge

    def _images(self, images):
        a = np.ascontiguousarray(images)
        return torch.as_tensor(a, device=self.device).float().div_(255.0)

    def _local(self, images):
        rgb = self._images(images)
        gray = rgb.mean(dim=3)
        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = (gray[:, :, 2:] - gray[:, :, :-2]) * 0.5
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = (dx.square() + dy.square() + 1e-12).sqrt()
        angle = torch.remainder(torch.atan2(dy, dx), 2.0 * math.pi)
        angle = angle * (4.0 / math.pi)
        lower = angle.long()
        fraction = angle - lower
        hist = torch.zeros(
            (*gray.shape, 8), dtype=torch.float32, device=self.device
        )
        hist.scatter_add_(
            3, (lower % 8).unsqueeze(-1),
            (magnitude * (1.0 - fraction)).unsqueeze(-1)
        )
        hist.scatter_add_(
            3, ((lower + 1) % 8).unsqueeze(-1),
            (magnitude * fraction).unsqueeze(-1)
        )

        opponent = torch.stack(
            (
                gray,
                (rgb[..., 0] - rgb[..., 1]) / math.sqrt(2.0),
                (rgb[..., 0] + rgb[..., 1] - 2.0 * rgb[..., 2])
                / math.sqrt(6.0),
            ),
            dim=-1,
        )
        maps = torch.cat((hist, opponent), dim=-1)
        integral = torch.zeros(
            (len(rgb), 33, 33, 11), device=self.device, dtype=torch.float32
        )
        integral[:, 1:, 1:] = maps.cumsum(1).cumsum(2)

        descriptors = []
        for cell, indices in self._layouts:
            pooled = (
                integral[:, cell:, cell:]
                - integral[:, :-cell, cell:]
                - integral[:, cell:, :-cell]
                + integral[:, :-cell, :-cell]
            ) / float(cell * cell)
            blocks = pooled.reshape(len(rgb), -1, 11)[:, indices]
            h = blocks[..., :8].reshape(len(rgb), len(indices), 128)
            # Integral-image subtraction can make nonnegative bins slightly
            # negative. Clamp before sqrt to prevent NaNs in the PCA covariance.
            h = h.clamp_min(0.0)
            h = h / h.sum(-1, keepdim=True).clamp_min(1e-8)
            h = h.sqrt()
            h = h.clamp_max(0.25)
            h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-8)

            color = blocks[..., 8:]
            local_mean = color.mean(dim=2, keepdim=True)
            centered = color - local_mean
            contrast = centered.square().mean(
                dim=(2, 3), keepdim=True
            ).add(0.01).sqrt()
            color = (
                0.12 * centered / contrast + 0.25 * local_mean
            ).reshape(len(rgb), len(indices), 48)
            descriptors.append(torch.cat((h, color), dim=-1))
        return torch.cat(descriptors, dim=1), rgb

    def _prepare_layouts(self):
        self._layouts = []
        locations = []
        for cell in (2, 3, 4):
            width = 33 - cell
            starts = torch.arange(
                0, 33 - 4 * cell, 4, device=self.device
            )
            yy, xx = torch.meshgrid(starts, starts, indexing="ij")
            offsets = torch.arange(4, device=self.device) * cell
            oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
            indices = (
                (yy.reshape(-1, 1) + oy.reshape(1, -1)) * width
                + xx.reshape(-1, 1) + ox.reshape(1, -1)
            ).long()
            self._layouts.append((cell, indices))
            locations.append(
                torch.stack(
                    (
                        (yy.flatten().float() + 2 * cell) / 32.0,
                        (xx.flatten().float() + 2 * cell) / 32.0,
                    ),
                    dim=1,
                )
            )
        locations = torch.cat(locations)
        masks = [torch.ones(len(locations), device=self.device)]
        for row in range(2):
            for col in range(2):
                masks.append(
                    (
                        (locations[:, 0] >= row * 0.5)
                        & (locations[:, 0] < (row + 1) * 0.5)
                        & (locations[:, 1] >= col * 0.5)
                        & (locations[:, 1] < (col + 1) * 0.5)
                    ).float()
                )
        self._masks = torch.stack(masks)

    def _project(self, local):
        return (local - self._pca_mean) @ self._pca_projection

    def _posterior(self, x):
        logits = (
            -0.5 * (x.square() @ self._inverse_variance.T)
            + x @ self._mean_precision.T
            + self._log_constant
        )
        return logits.softmax(dim=-1)

    def _refresh_gmm(self):
        self._inverse_variance = self._variance.reciprocal()
        self._mean_precision = self._means * self._inverse_variance
        self._log_constant = (
            self._mixture.clamp_min(1e-12).log()
            - 0.5 * self._variance.log().sum(dim=1)
            - 0.5 * (self._means.square() * self._inverse_variance).sum(dim=1)
        )

    def _fit_gmm(self, x, generator):
        n, d = x.shape
        k = min(self.components, n)
        self._means = x[
            torch.randperm(n, generator=generator, device=self.device)[:k]
        ].clone()

        for _ in range(18):
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros(k, d, device=self.device)
            for start in range(0, n, 8192):
                z = x[start:start + 8192]
                distances = (
                    z.square().sum(1, keepdim=True)
                    + self._means.square().sum(1)[None]
                    - 2.0 * z @ self._means.T
                )
                labels = distances.argmin(1)
                counts.index_add_(0, labels, torch.ones(len(z), device=self.device))
                sums.index_add_(0, labels, z)
            updated = sums / counts.clamp_min(1)[:, None]
            self._means = torch.where(
                (counts > 0)[:, None], updated, self._means
            )

        global_variance = x.var(dim=0, unbiased=False).clamp_min(0.01)
        self._variance = global_variance[None].repeat(k, 1)
        self._mixture = counts.clamp_min(1) / counts.clamp_min(1).sum()
        floor = global_variance * 0.025 + 1e-4

        for _ in range(24):
            self._refresh_gmm()
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros(k, d, device=self.device)
            squares = torch.zeros_like(sums)
            for start in range(0, n, 8192):
                z = x[start:start + 8192]
                q = self._posterior(z)
                counts += q.sum(0)
                sums += q.T @ z
                squares += q.T @ z.square()
            denominator = counts.clamp_min(1e-5)[:, None]
            means = sums / denominator
            variance = squares / denominator - means.square()
            self._means = means
            self._variance = torch.maximum(variance, floor[None])
            self._mixture = counts.clamp_min(1e-3)
            self._mixture /= self._mixture.sum()
        self._refresh_gmm()

    def _encode_orientation(self, images):
        local, rgb = self._local(images)
        x = self._project(local)
        q = self._posterior(x)
        b, p, d = x.shape
        k = self._means.shape[0]

        weighted_q = (
            q[:, None, :, :] * self._masks[None, :, :, None]
        ).permute(0, 1, 3, 2)
        sums = torch.matmul(weighted_q, x[:, None])
        squares = torch.matmul(weighted_q, x.square()[:, None])
        counts = weighted_q.sum(dim=-1, keepdim=True)

        means = self._means[None, None]
        variance = self._variance[None, None]
        mixture = self._mixture[None, None, :, None]
        first = (sums - counts * means) / (
            variance.sqrt() * mixture.sqrt()
        )
        second = (
            squares - 2.0 * means * sums
            + counts * (means.square() - variance)
        ) / (variance * (2.0 * mixture).sqrt())

        fisher = torch.cat((first, second), dim=-1)
        fisher = fisher.sign() * fisher.abs().clamp_min(1e-12).sqrt()
        fisher = fisher.reshape(b, 5, k * 2 * d)
        fisher = fisher / fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fisher = fisher.reshape(b, -1) / math.sqrt(5.0)

        color_parts = []
        for size in (4, 8):
            block = 32 // size
            tiled = rgb.reshape(b, size, block, size, block, 3)
            mean = tiled.mean(dim=(2, 4))
            variance_color = (
                tiled.square().mean(dim=(2, 4)) - mean.square()
            ).clamp_min(0).sqrt()
            color_parts.append((mean - 0.5).reshape(b, -1))
            color_parts.append(variance_color.reshape(b, -1))
        color = torch.cat(color_parts, dim=1)
        color = color / color.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return torch.cat((fisher, 0.6 * color), dim=1)

    def _encode(self, images):
        a = np.ascontiguousarray(images)
        both = np.concatenate((a, a[:, :, ::-1, :]), axis=0)
        features = self._encode_orientation(both)
        n = len(a)
        features = (features[:n] + features[n:]) * 0.5
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        X_train = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        if len(X_train) != len(labels) or len(labels) == 0:
            raise ValueError("Training images and labels must have equal, nonzero length.")
        if X_train.ndim != 4 or X_train.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")

        self.classes, encoded_labels = np.unique(labels, return_inverse=True)
        self._cache = OrderedDict()
        self._prepare_layouts()
        rng = np.random.default_rng(int(seed))
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))

        n = len(X_train)
        sample_ids = rng.permutation(n)[:min(n, 3072)]
        samples = []
        for start in range(0, len(sample_ids), 64):
            a = X_train[sample_ids[start:start + 64]].copy()
            flip = rng.random(len(a)) < 0.5
            a[flip] = a[flip, :, ::-1, :]
            local, _ = self._local(a)
            flat = local.reshape(-1, local.shape[-1])
            selection = torch.randperm(
                len(flat), generator=generator, device=self.device
            )[:min(len(flat), 4096)]
            samples.append(flat[selection])
        local_sample = torch.cat(samples)
        del samples

        self._pca_mean = local_sample.mean(dim=0)
        centered = (local_sample - self._pca_mean).double()
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        d = min(self.dims, local_sample.shape[1])
        values = eigenvalues[-d:].flip(0).float().clamp_min(1e-7)
        vectors = eigenvectors[:, -d:].flip(1).float()
        self._pca_projection = vectors / (values + values[0] * 0.005).sqrt()[None]
        del covariance, centered, eigenvalues, eigenvectors
        projected = self._project(local_sample)
        del local_sample
        self._fit_gmm(projected, generator)
        del projected

        batch_size = 64 if self.device.type == "cuda" else 16
        first = self._encode(X_train[:min(batch_size, n)])
        feature_count = first.shape[1]
        features = torch.empty(
            (n, feature_count), device=self.device, dtype=torch.float32
        )
        features[:len(first)] = first
        for start in range(len(first), n, batch_size):
            features[start:start + batch_size] = self._encode(
                X_train[start:start + batch_size]
            )
        del first

        variance = features.var(dim=0, unbiased=False)
        reference = variance.mean().clamp_min(1e-12)
        self._feature_scale = (
            reference / variance.clamp_min(reference * 0.04)
        ).pow(0.25).clamp(0.35, 3.0)
        features *= self._feature_scale
        features /= features.norm(dim=1, keepdim=True).clamp_min(1e-8)

        c = len(self.classes)
        targets = torch.zeros(n, c, device=self.device, dtype=torch.float64)
        target_indices = torch.as_tensor(
            encoded_labels, device=self.device, dtype=torch.long
        )
        targets.scatter_(1, target_indices[:, None], 1.0)

        gram = torch.zeros(
            feature_count, feature_count,
            device=self.device, dtype=torch.float64
        )
        rhs = torch.zeros(
            feature_count, c, device=self.device, dtype=torch.float64
        )
        feature_sum = torch.zeros(
            feature_count, device=self.device, dtype=torch.float64
        )
        for start in range(0, n, 1024):
            f = features[start:start + 1024].double()
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, targets[start:start + 1024])
            feature_sum += f.sum(dim=0)
        target_sum = targets.sum(dim=0)

        if self.ridge is None and n >= 100:
            validation_ids = []
            for label in range(c):
                ids = np.flatnonzero(encoded_labels == label)
                ids = rng.permutation(ids)
                count = min(max(1, int(round(len(ids) * 0.075))), max(0, len(ids) - 1))
                validation_ids.extend(ids[:count].tolist())
            validation_ids = torch.as_tensor(
                validation_ids, device=self.device, dtype=torch.long
            )
            vf = features[validation_ids].double()
            vy = targets[validation_ids]
            training_count = n - len(validation_ids)
            training_sum = feature_sum - vf.sum(dim=0)
            training_target_sum = target_sum - vy.sum(dim=0)
            training_mean = training_sum / training_count
            training_prior = training_target_sum / training_count
            training_gram = gram - vf.T @ vf
            training_gram -= torch.outer(training_sum, training_sum) / training_count
            training_rhs = rhs - vf.T @ vy
            training_rhs -= torch.outer(training_sum, training_target_sum) / training_count

            base = training_gram.diagonal().mean().clamp_min(1e-6).item()
            best_accuracy = -1.0
            best_regularization = base
            validation_truth = target_indices[validation_ids]
            for multiplier in (0.01, 0.1, 1.0, 10.0):
                regularization = max(1e-5, base * multiplier)
                regularized_gram = training_gram.clone()
                regularized_gram.diagonal().add_(regularization)
                factor = torch.linalg.cholesky(regularized_gram)
                weights = torch.cholesky_solve(training_rhs, factor)
                scores = (vf - training_mean) @ weights + training_prior
                accuracy = (
                    scores.argmax(dim=1) == validation_truth
                ).double().mean().item()
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_regularization = regularization
                del regularized_gram, factor, weights, scores
            regularization = best_regularization * n / training_count
            del vf, vy, training_gram, training_rhs
        else:
            regularization = (
                float(self.ridge) if self.ridge is not None
                else max(1e-5, gram.diagonal().mean().item() * 0.1)
            )

        mean = feature_sum / n
        prior = target_sum / n
        gram -= torch.outer(feature_sum, feature_sum) / n
        rhs -= torch.outer(feature_sum, target_sum) / n
        gram.diagonal().add_(max(regularization, 1e-6))
        factor = torch.linalg.cholesky(gram)
        weights = torch.cholesky_solve(rhs, factor)
        self._weights = weights.float()
        self._bias = (prior - mean @ weights).float()
        self.regularization_ = regularization
        del features, targets, gram, rhs, factor, weights
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        missing = []
        keys = []
        for i in range(len(images)):
            key = images[i].tobytes()
            if key in self._cache:
                result[i] = self._cache[key]
                self._cache.move_to_end(key)
            else:
                missing.append(i)
                keys.append(key)

        batch_size = 64 if self.device.type == "cuda" else 16
        for start in range(0, len(missing), batch_size):
            indices = missing[start:start + batch_size]
            features = self._encode(images[indices])
            features *= self._feature_scale
            features /= features.norm(dim=1, keepdim=True).clamp_min(1e-8)
            prediction = (
                features @ self._weights + self._bias
            ).argmax(dim=1).cpu().numpy()
            predicted_labels = self.classes[prediction]
            for offset, index in enumerate(indices):
                label = predicted_labels[offset]
                result[index] = label
                self._cache[keys[start + offset]] = label
            while len(self._cache) > 4096:
                self._cache.popitem(last=False)
        return result
