import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=32, ridge=None):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = ridge
        self._cache = OrderedDict()
        self._cache_size = 20000

    def _tensor(self, images):
        a = np.ascontiguousarray(images)
        return torch.as_tensor(a, device=self.device).float().div_(255.0)

    def _local(self, images):
        rgb = self._tensor(images)
        gray = (
            0.299 * rgb[..., 0]
            + 0.587 * rgb[..., 1]
            + 0.114 * rgb[..., 2]
        )

        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = 0.5 * (gray[:, :, 2:] - gray[:, :, :-2])
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = 0.5 * (gray[:, 2:] - gray[:, :-2])
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = torch.sqrt(dx.square() + dy.square() + 1e-12)
        angle = torch.atan2(dy, dx) * (4.0 / math.pi)
        lower = torch.floor(angle)
        fraction = angle - lower
        index = lower.long().remainder_(8)
        hog = torch.zeros(
            (*gray.shape, 8), device=self.device, dtype=torch.float32
        )
        hog.scatter_add_(
            3, index.unsqueeze(-1),
            (magnitude * (1.0 - fraction)).unsqueeze(-1)
        )
        hog.scatter_add_(
            3, ((index + 1) % 8).unsqueeze(-1),
            (magnitude * fraction).unsqueeze(-1)
        )

        opponent = torch.stack(
            (
                (rgb[..., 0] + rgb[..., 1] + rgb[..., 2]) / 3.0,
                (rgb[..., 0] - rgb[..., 1]) / math.sqrt(2.0),
                (rgb[..., 0] + rgb[..., 1] - 2.0 * rgb[..., 2])
                / math.sqrt(6.0),
            ),
            dim=-1,
        )

        descriptors = []
        batch = len(images)
        for cell in (2, 4):
            side = 32 // cell
            h = hog.reshape(batch, side, cell, side, cell, 8).mean((2, 4))
            c = opponent.reshape(
                batch, side, cell, side, cell, 3
            ).mean((2, 4))

            h = h.unfold(1, 4, 1).unfold(2, 4, 1)
            h = h.permute(0, 1, 2, 4, 5, 3).contiguous()
            h = h * self._window
            h = h.reshape(batch, -1, 128)
            h = h / h.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
            h = h.clamp_max(0.2)
            h = torch.sqrt(
                h / h.sum(-1, keepdim=True).clamp_min(1e-8)
            )

            c = c.unfold(1, 4, 1).unfold(2, 4, 1)
            c = c.permute(0, 1, 2, 4, 5, 3).contiguous()
            c = c.reshape(batch, -1, 16, 3)
            mean = c.mean(2)
            centered = c - mean.unsqueeze(2)
            std = centered.square().mean(2).add(1e-6).sqrt()
            color = centered.reshape(batch, -1, 48) * 0.65

            descriptors.append(
                torch.cat((h, color, mean * 0.8, std * 0.8), dim=-1)
            )

        auxiliary = []
        for side in (1, 2, 4, 8):
            cell = 32 // side
            r = rgb.reshape(batch, side, cell, side, cell, 3)
            mean = r.mean((2, 4))
            variance = r.square().mean((2, 4)) - mean.square()
            pooled_hog = hog.reshape(
                batch, side, cell, side, cell, 8
            ).mean((2, 4))
            auxiliary.extend(
                (
                    mean.reshape(batch, -1),
                    variance.clamp_min(0).add(1e-6).sqrt().reshape(batch, -1),
                    pooled_hog.sqrt().reshape(batch, -1),
                )
            )
        return torch.cat(descriptors, dim=1), torch.cat(auxiliary, dim=1)

    def _prepare_geometry(self):
        axis = torch.arange(4, device=self.device, dtype=torch.float32) - 1.5
        window = torch.exp(
            -(axis[:, None].square() + axis[None, :].square()) / 5.0
        )
        self._window = window.reshape(1, 1, 1, 4, 4, 1)

        masks = []
        for cell in (2, 4):
            side = 32 // cell - 3
            centers = (
                torch.arange(side, device=self.device, dtype=torch.float32)
                + 2.0
            ) * cell
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            regions = [
                torch.ones_like(xx),
                ((yy < 16) & (xx < 16)).float(),
                ((yy < 16) & (xx >= 16)).float(),
                ((yy >= 16) & (xx < 16)).float(),
                ((yy >= 16) & (xx >= 16)).float(),
            ]
            mask = torch.stack(regions).reshape(5, -1)
            mask /= mask.sum(1, keepdim=True).clamp_min(1)
            masks.append(mask * 0.5)
        self._regions = torch.cat(masks, dim=1)

    def _fit_distribution(self, local, rng):
        self._pca_mean = local.mean(0)
        centered = local - self._pca_mean
        covariance = centered.T @ centered / max(1, len(local) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimension = min(self.dims, local.shape[1])
        values = eigenvalues[-dimension:].clamp_min(1e-5)
        self._projection = eigenvectors[:, -dimension:] / values.sqrt()
        x = centered @ self._projection
        del centered, local, covariance

        count, dimension = x.shape
        components = min(self.components, count)
        means = torch.empty(
            (components, dimension), device=self.device, dtype=torch.float32
        )
        means[0] = x[int(rng.integers(count))]
        nearest = (x - means[0]).square().sum(1)
        for k in range(1, components):
            probabilities = nearest.clamp_min(1e-12)
            selected = torch.multinomial(
                probabilities, 1, generator=self._generator
            )
            means[k] = x[selected[0]]
            distance = (x - means[k]).square().sum(1)
            nearest = torch.minimum(nearest, distance)

        x2 = x.square()
        for _ in range(18):
            distance = (
                x2.sum(1, keepdim=True)
                + means.square().sum(1).unsqueeze(0)
                - 2.0 * (x @ means.T)
            )
            assignment = distance.argmin(1)
            counts = torch.bincount(
                assignment, minlength=components
            ).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignment, x)
            updated = sums / counts.clamp_min(1).unsqueeze(1)
            means = torch.where((counts > 0).unsqueeze(1), updated, means)

        sums2 = torch.zeros_like(means)
        sums2.index_add_(0, assignment, x2)
        variances = (
            sums2 / counts.clamp_min(1).unsqueeze(1) - means.square()
        ).clamp_min(0.08)
        mixture = counts.clamp_min(1)
        mixture /= mixture.sum()

        for _ in range(28):
            inverse = variances.reciprocal()
            offset = (
                mixture.log()
                - 0.5 * variances.log().sum(1)
                - 0.5 * (means.square() * inverse).sum(1)
            )
            logits = (
                x @ (means * inverse).T
                - 0.5 * (x2 @ inverse.T)
                + offset
            )
            q = torch.softmax(logits, dim=1)
            mass = q.sum(0).clamp_min(1e-5)
            new_means = (q.T @ x) / mass.unsqueeze(1)
            new_variances = (
                (q.T @ x2) / mass.unsqueeze(1) - new_means.square()
            ).clamp_min(0.05)
            alive = mass > 2.0
            means = torch.where(alive.unsqueeze(1), new_means, means)
            variances = torch.where(
                alive.unsqueeze(1), new_variances, variances
            )
            mixture = mass.clamp_min(2.0)
            mixture /= mixture.sum()

        self._means = means
        self._variances = variances
        self._inverse = variances.reciprocal()
        self._mean_inverse = means * self._inverse
        self._offset = (
            mixture.log()
            - 0.5 * variances.log().sum(1)
            - 0.5 * (means.square() * self._inverse).sum(1)
        )
        self._first_scale = (
            variances.rsqrt() / mixture.sqrt().unsqueeze(1)
        )
        self._second_scale = (
            self._inverse / (2.0 * mixture).sqrt().unsqueeze(1)
        )
        self._fisher_dimension = 5 * components * dimension * 2

    def _encode_views(self, images):
        local, auxiliary = self._local(images)
        x = (local - self._pca_mean) @ self._projection
        x2 = x.square()
        logits = (
            x @ self._mean_inverse.T
            - 0.5 * (x2 @ self._inverse.T)
            + self._offset
        )
        posterior = torch.softmax(logits, dim=-1)
        batch, count, dimension = x.shape
        components = self._means.shape[0]

        weighted = (
            posterior.unsqueeze(1)
            * self._regions.reshape(1, 5, count, 1)
        )
        mass = weighted.sum(2).unsqueeze(-1)
        weighted = weighted.permute(0, 1, 3, 2).reshape(
            batch * 5, components, count
        )
        expanded_x = x.unsqueeze(1).expand(
            -1, 5, -1, -1
        ).reshape(batch * 5, count, dimension)
        expanded_x2 = x2.unsqueeze(1).expand(
            -1, 5, -1, -1
        ).reshape(batch * 5, count, dimension)

        sums = torch.bmm(weighted, expanded_x).reshape(
            batch, 5, components, dimension
        )
        sums2 = torch.bmm(weighted, expanded_x2).reshape(
            batch, 5, components, dimension
        )
        first = (sums - mass * self._means) * self._first_scale
        second = (
            sums2
            - 2.0 * sums * self._means
            + mass * (self._means.square() - self._variances)
        ) * self._second_scale

        fv = torch.cat((first, second), dim=-1).reshape(batch, 5, -1)
        fv = fv.sign() * fv.abs().sqrt()
        fv /= fv.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
        fv = fv.reshape(batch, -1) / math.sqrt(5.0)
        return fv, auxiliary

    def _raw_features(self, images):
        original = np.ascontiguousarray(images)
        mirrored = np.ascontiguousarray(original[:, :, ::-1, :])
        both = np.concatenate((original, mirrored), axis=0)
        fv, auxiliary = self._encode_views(both)
        n = len(original)
        fv = 0.5 * (fv[:n] + fv[n:])
        fv /= fv.square().sum(1, keepdim=True).sqrt().clamp_min(1e-8)
        auxiliary = 0.5 * (auxiliary[:n] + auxiliary[n:])
        return torch.cat((fv, auxiliary), dim=1)

    def _normalize_features(self, features):
        aux = features[:, self._fisher_dimension:]
        aux.sub_(self._aux_mean).mul_(self._aux_scale).clamp_(-5.0, 5.0)
        aux *= self._aux_weight
        features /= features.square().sum(
            1, keepdim=True
        ).sqrt().clamp_min(1e-8)
        return features

    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        matrix.diagonal().add_(float(regularization))
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            matrix = gram.double()
            matrix.diagonal().add_(float(regularization))
            factor = torch.linalg.cholesky(matrix)
            return torch.cholesky_solve(
                rhs.double(), factor
            ).float()
        return torch.cholesky_solve(rhs, factor)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            free, total = torch.cuda.mem_get_info()
            reserve = max(4 * 1024 ** 3, int(total * 0.1))
            available = free - reserve
            if available <= 0:
                raise RuntimeError("Insufficient GPU memory after reservation.")
            torch.cuda.set_per_process_memory_fraction(
                min(0.9, available / total)
            )

        rng = np.random.default_rng(int(seed))
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(int(seed))
        self._cache.clear()

        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        if images.shape != (len(labels), 32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if not len(labels):
            raise ValueError("Training data must be nonempty.")

        self.classes, target = np.unique(labels, return_inverse=True)
        self._constant = len(self.classes) == 1
        if self._constant:
            return self

        self._prepare_geometry()
        selected = rng.permutation(len(images))[:min(1536, len(images))]
        samples = []
        for start in range(0, len(selected), 64):
            subset = images[selected[start:start + 64]]
            descriptors, _ = self._local(subset)
            positions = torch.randint(
                descriptors.shape[1],
                (len(subset), 64),
                device=self.device,
                generator=self._generator,
            )
            rows = torch.arange(len(subset), device=self.device).unsqueeze(1)
            samples.append(descriptors[rows, positions].reshape(-1, 182))
        local = torch.cat(samples, dim=0)
        del samples, descriptors
        self._fit_distribution(local, rng)
        del local

        n = len(images)
        batch_size = 64
        first = self._raw_features(images[:min(batch_size, n)])
        dimension = first.shape[1]
        features = torch.empty(
            (n, dimension), device=self.device, dtype=torch.float32
        )
        features[:len(first)] = first
        del first

        for start in range(batch_size, n, batch_size):
            stop = min(start + batch_size, n)
            features[start:stop] = self._raw_features(images[start:stop])

        auxiliary = features[:, self._fisher_dimension:]
        self._aux_mean = auxiliary.mean(0)
        self._aux_scale = (
            auxiliary.var(0, unbiased=False).add(0.0025).rsqrt()
        )
        self._aux_weight = 0.55 / math.sqrt(auxiliary.shape[1])
        del auxiliary
        for start in range(0, n, 1024):
            self._normalize_features(features[start:start + 1024])

        targets = torch.as_tensor(
            target, device=self.device, dtype=torch.long
        )
        class_count = len(self.classes)
        one_hot = torch.zeros(
            (n, class_count), device=self.device, dtype=torch.float32
        )
        one_hot.scatter_(1, targets.unsqueeze(1), 1.0)

        full_sum = features.sum(0)
        label_sum = one_hot.sum(0)
        full_rhs = features.T @ one_hot
        full_gram = features.T @ features
        full_gram = (full_gram + full_gram.T) * 0.5

        selected_ridge = float(self.ridge) if self.ridge is not None else 1.0
        if (
            self.ridge is None
            and n >= 1000
            and time.monotonic() - started < 3000
        ):
            validation_indices = []
            for c in range(class_count):
                indices = np.flatnonzero(target == c)
                rng.shuffle(indices)
                size = min(len(indices) - 1, max(1, len(indices) // 10))
                if size > 0:
                    validation_indices.extend(indices[:size].tolist())

            if validation_indices:
                vi = torch.as_tensor(
                    validation_indices, device=self.device, dtype=torch.long
                )
                validation = features[vi]
                validation_labels = targets[vi]
                validation_one_hot = one_hot[vi]
                train_n = n - len(vi)

                train_sum = full_sum - validation.sum(0)
                train_labels = label_sum - validation_one_hot.sum(0)
                train_mean = train_sum / train_n
                train_prior = train_labels / train_n
                train_rhs = (
                    full_rhs
                    - validation.T @ validation_one_hot
                    - train_sum.unsqueeze(1) * train_prior.unsqueeze(0)
                )
                train_gram = full_gram - validation.T @ validation
                train_gram -= (
                    train_sum.unsqueeze(1) * train_mean.unsqueeze(0)
                )
                train_gram = (train_gram + train_gram.T) * 0.5
                centered_validation = validation - train_mean
                best_accuracy = -1.0

                for regularization in (1.0, 0.1, 10.0, 0.3, 3.0):
                    if time.monotonic() - started > 3500:
                        break
                    weights = self._solve(
                        train_gram, train_rhs, regularization
                    )
                    scores = centered_validation @ weights + train_prior
                    accuracy = float(
                        (scores.argmax(1) == validation_labels).float().mean()
                    )
                    if accuracy > best_accuracy:
                        best_accuracy = accuracy
                        selected_ridge = regularization
                    del weights, scores

                del train_gram, train_rhs, validation, validation_one_hot
                del centered_validation

        self.selected_ridge_ = selected_ridge
        feature_mean = full_sum / n
        class_prior = label_sum / n
        full_gram -= full_sum.unsqueeze(1) * feature_mean.unsqueeze(0)
        full_rhs -= full_sum.unsqueeze(1) * class_prior.unsqueeze(0)
        del features, one_hot

        self.weights = self._solve(full_gram, full_rhs, selected_ridge)
        self.bias = class_prior - feature_mean @ self.weights
        del full_gram, full_rhs

        warm = self._normalize_features(self._raw_features(images[:1]))
        _ = (warm @ self.weights + self.bias).argmax(1).cpu().numpy()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.fit_seconds_ = time.monotonic() - started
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
        if self._constant:
            return np.full(
                len(images), self.classes[0], dtype=self.classes.dtype
            )

        result = np.empty(len(images), dtype=self.classes.dtype)
        pending = {}
        for i in range(len(images)):
            key = images[i].tobytes()
            if key in self._cache:
                result[i] = self._cache[key]
                self._cache.move_to_end(key)
            else:
                if key not in pending:
                    pending[key] = [i]
                else:
                    pending[key].append(i)

        keys = list(pending)
        for start in range(0, len(keys), 64):
            current_keys = keys[start:start + 64]
            indices = [pending[key][0] for key in current_keys]
            features = self._normalize_features(
                self._raw_features(images[indices])
            )
            predictions = (
                (features @ self.weights + self.bias)
                .argmax(1)
                .cpu()
                .numpy()
            )
            for key, prediction in zip(current_keys, predictions):
                label = self.classes[prediction]
                for i in pending[key]:
                    result[i] = label
                self._cache[key] = label
                self._cache.move_to_end(key)
                if len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        return result
