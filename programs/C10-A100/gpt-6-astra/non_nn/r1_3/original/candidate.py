import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=32, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _cells(self, x, size):
        b, h, w, c = x.shape
        return x.reshape(b, h // size, size, w // size, size, c).mean((2, 4))

    def _normalize(self, x):
        return x / x.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)

    def _descriptors(self, images):
        rgb = images.float().mul_(1.0 / 255.0)
        gray = (
            0.299 * rgb[..., 0]
            + 0.587 * rgb[..., 1]
            + 0.114 * rgb[..., 2]
        ).clamp_min(0).sqrt()

        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = (dx.square() + dy.square() + 1e-12).sqrt()
        angle = torch.atan2(dy, dx).mul(4.0 / math.pi)
        lower = angle.floor()
        fraction = angle - lower
        index = lower.long().remainder(8)
        hist = torch.zeros(
            (*gray.shape, 8), dtype=torch.float32, device=self.device
        )
        hist.scatter_add_(
            -1, index[..., None], (magnitude * (1.0 - fraction))[..., None]
        )
        hist.scatter_add_(
            -1, ((index + 1) % 8)[..., None],
            (magnitude * fraction)[..., None]
        )

        local = []
        for size, stride in ((2, 2), (4, 1)):
            hc = self._cells(hist, size)
            cc = self._cells(rgb, size)
            hp = hc.unfold(1, 4, stride).unfold(2, 4, stride)
            cp = cc.unfold(1, 4, stride).unfold(2, 4, stride)
            hp = hp.permute(0, 1, 2, 4, 5, 3).reshape(len(rgb), -1, 128)
            cp = cp.permute(0, 1, 2, 4, 5, 3).reshape(len(rgb), -1, 48)

            hp = (hp / hp.sum(-1, keepdim=True).clamp_min(1e-8)).sqrt()
            hp = self._normalize(hp.clamp_max(0.25))
            local.append(torch.cat((hp, 0.4 * (cp - 0.5)), dim=-1))

        auxiliary = []
        for size, weight in ((8, 0.25), (4, 0.35), (2, 0.40)):
            c = self._cells(rgb, size)
            r, g, b = c.unbind(-1)
            opponent = torch.stack(
                ((r + g + b) / 3.0 - 0.5, (r - g) * 0.7,
                 (r + g - 2.0 * b) * 0.4),
                dim=-1,
            )
            auxiliary.append(
                weight * self._normalize(opponent.reshape(len(rgb), -1))
            )

        global_hog = self._cells(hist, 4).reshape(len(rgb), -1)
        global_hog = (
            global_hog / global_hog.sum(-1, keepdim=True).clamp_min(1e-8)
        ).sqrt()
        auxiliary.append(0.35 * self._normalize(global_hog))
        return torch.cat(local, dim=1), torch.cat(auxiliary, dim=1)

    def _make_spatial(self):
        coordinates = []
        for size, stride in ((2, 2), (4, 1)):
            count = (32 // size - 4) // stride + 1
            center = (
                torch.arange(count, device=self.device, dtype=torch.float32)
                * stride * size + 2 * size
            )
            yy, xx = torch.meshgrid(center, center, indexing="ij")
            coordinates.append(torch.stack((yy.flatten(), xx.flatten()), 1))
        coordinates = torch.cat(coordinates)
        yy, xx = coordinates.unbind(1)
        bins = [torch.ones_like(xx)]
        for row in range(2):
            for col in range(2):
                bins.append(
                    (((yy >= 16) == bool(row))
                     & ((xx >= 16) == bool(col))).float()
                )
        self.spatial = torch.stack(bins)
        self.spatial_weights = torch.tensor(
            [1.0, 0.5, 0.5, 0.5, 0.5], device=self.device
        ).reshape(1, 5, 1)

    def _project(self, descriptors):
        return ((descriptors - self.pca_mean) @ self.pca_matrix).clamp(-6, 6)

    def _prepare_gmm(self):
        self.inverse_var = self.variances.reciprocal()
        self.mean_precision = self.means * self.inverse_var
        self.log_constant = (
            self.proportions.log()
            - 0.5 * self.variances.log().sum(1)
            - 0.5 * (self.means.square() * self.inverse_var).sum(1)
        )
        self.inverse_std = self.variances.rsqrt()
        self.first_scale = self.proportions.rsqrt()[:, None]
        self.second_scale = (2.0 * self.proportions).rsqrt()[:, None]

    def _responsibilities(self, x):
        logits = (
            -0.5 * (x.square() @ self.inverse_var.T)
            + x @ self.mean_precision.T
            + self.log_constant
        )
        return logits.softmax(-1)

    def _encode_tensor(self, images):
        descriptors, auxiliary = self._descriptors(images)
        x = self._project(descriptors)
        q = self._responsibilities(x)
        weighted_q = (
            q[:, None] * self.spatial[None, :, :, None]
        ).transpose(-1, -2)

        count = weighted_q.sum(-1)[..., None]
        moment1 = weighted_q @ x[:, None]
        moment2 = weighted_q @ x.square()[:, None]

        first = (
            (moment1 - count * self.means)
            * self.inverse_std * self.first_scale
        )
        second = (
            (
                moment2 - 2.0 * moment1 * self.means
                + count * self.means.square()
            ) * self.inverse_var - count
        ) * self.second_scale

        features = torch.cat((first, second), dim=-1).flatten(2)
        features = features.sign() * features.abs().clamp_min(1e-16).sqrt()
        features = self._normalize(features) * self.spatial_weights
        features = self._normalize(features.flatten(1))
        bias = torch.full(
            (len(images), 1), 0.1, dtype=torch.float32, device=self.device
        )
        return torch.cat((features, auxiliary, bias), dim=1)

    def _fit_dictionary(self, samples, rng, start_time):
        mean = samples.mean(0)
        centered = samples - mean
        covariance = centered.T @ centered / len(samples)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, samples.shape[1])
        eigenvalues = eigenvalues[-dimensions:].clamp_min(1e-5)
        self.pca_mean = mean
        self.pca_matrix = (
            eigenvectors[:, -dimensions:] * eigenvalues.rsqrt()[None]
        )
        x = self._project(samples)
        del centered, covariance, samples

        k = min(self.components, len(x))
        selected = rng.choice(len(x), size=k, replace=False)
        self.means = x[torch.as_tensor(selected, device=self.device)].clone()
        norm = x.square().sum(1, keepdim=True)

        for _ in range(18):
            distances = (
                norm + self.means.square().sum(1)[None]
                - 2.0 * x @ self.means.T
            )
            assignments = distances.argmin(1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros_like(self.means)
            sums.index_add_(0, assignments, x)
            updated = sums / counts.clamp_min(1)[:, None]
            self.means = torch.where(
                (counts > 0)[:, None], updated, self.means
            )

        residual = x - self.means[assignments]
        variances = torch.zeros_like(self.means)
        variances.index_add_(0, assignments, residual.square())
        self.variances = (
            variances / counts.clamp_min(1)[:, None]
        ).clamp_min(0.05)
        self.proportions = counts.clamp_min(1)
        self.proportions /= self.proportions.sum()

        for iteration in range(30):
            self._prepare_gmm()
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(self.means)
            squares = torch.zeros_like(self.means)
            for offset in range(0, len(x), 16384):
                chunk = x[offset:offset + 16384]
                q = self._responsibilities(chunk)
                counts += q.sum(0)
                sums += q.T @ chunk
                squares += q.T @ chunk.square()
            counts = counts.clamp_min(1e-4)
            self.means = sums / counts[:, None]
            self.variances = (
                squares / counts[:, None] - self.means.square()
            ).clamp_min(0.025)
            self.proportions = counts / counts.sum()
            if iteration >= 9 and time.monotonic() - start_time > 500:
                break
        self._prepare_gmm()

    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        matrix.diagonal().add_(regularization)
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            raise RuntimeError("Ridge covariance is not positive definite.")
        return torch.cholesky_solve(rhs, factor)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        start_time = time.monotonic()
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True

        rng = np.random.default_rng(seed)
        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded_labels = np.unique(labels, return_inverse=True)
        self.cache = OrderedDict()
        self._make_spatial()

        sample_ids = rng.choice(
            len(images), size=min(2048, len(images)), replace=False
        )
        descriptor_chunks = []
        for offset in range(0, len(sample_ids), 128):
            ids = sample_ids[offset:offset + 128]
            batch = torch.as_tensor(
                np.ascontiguousarray(images[ids]), device=self.device
            )
            descriptors, _ = self._descriptors(batch)
            descriptor_chunks.append(descriptors.flatten(0, 1))
        samples = torch.cat(descriptor_chunks)
        del descriptor_chunks
        self._fit_dictionary(samples, rng, start_time)
        del samples

        n = len(images)
        dimension = 5 * 2 * len(self.means) * self.means.shape[1] + 1521
        features = np.empty((2, n, dimension), dtype=np.float32)

        for offset in range(0, n, 128):
            end = min(offset + 128, n)
            batch = torch.as_tensor(
                np.ascontiguousarray(images[offset:end]), device=self.device
            )
            features[0, offset:end] = self._encode_tensor(batch).cpu().numpy()
            features[1, offset:end] = self._encode_tensor(
                batch.flip(2)
            ).cpu().numpy()

        validation = []
        for category in range(len(self.classes)):
            ids = np.flatnonzero(encoded_labels == category)
            rng.shuffle(ids)
            amount = min(max(1, len(ids) // 12), max(0, len(ids) - 1))
            validation.extend(ids[:amount].tolist())
        validation = np.asarray(validation, dtype=np.int64)
        is_validation = np.zeros(n, dtype=bool)
        is_validation[validation] = True
        training = np.flatnonzero(~is_validation)

        targets = torch.as_tensor(
            encoded_labels, dtype=torch.long, device=self.device
        )
        onehot = torch.eye(len(self.classes), device=self.device)[targets]
        gram = torch.zeros(
            (dimension, dimension), dtype=torch.float32, device=self.device
        )
        rhs = torch.zeros(
            (dimension, len(self.classes)), dtype=torch.float32,
            device=self.device
        )

        for route in range(2):
            for offset in range(0, len(training), 1024):
                ids = training[offset:offset + 1024]
                f = torch.as_tensor(
                    features[route, ids], device=self.device
                )
                index = torch.as_tensor(ids, device=self.device)
                gram.addmm_(f.T, f, alpha=0.5)
                rhs.addmm_(f.T, onehot[index], alpha=0.5)

        best_regularization = max(self.ridge, 1e-3)
        best_accuracy = -1.0
        best_loss = float("inf")
        candidates = [
            max(self.ridge, 1e-3),
            max(self.ridge * 0.1, 1e-3),
            max(self.ridge * 10.0, 1e-3),
        ]

        if len(validation):
            validation_features = torch.as_tensor(
                (features[0, validation] + features[1, validation]) * 0.5,
                device=self.device,
            )
            validation_labels = targets[
                torch.as_tensor(validation, device=self.device)
            ]
            for regularization in candidates:
                weights = self._solve(gram, rhs, regularization)
                scores = validation_features @ weights
                accuracy = (
                    scores.argmax(1) == validation_labels
                ).float().mean().item()
                loss = (
                    scores - torch.eye(
                        len(self.classes), device=self.device
                    )[validation_labels]
                ).square().mean().item()
                if (
                    accuracy > best_accuracy
                    or (accuracy == best_accuracy and loss < best_loss)
                ):
                    best_accuracy = accuracy
                    best_loss = loss
                    best_regularization = regularization
                del weights
                if time.monotonic() - start_time > 3100:
                    break
            del validation_features

            for route in range(2):
                for offset in range(0, len(validation), 1024):
                    ids = validation[offset:offset + 1024]
                    f = torch.as_tensor(
                        features[route, ids], device=self.device
                    )
                    index = torch.as_tensor(ids, device=self.device)
                    gram.addmm_(f.T, f, alpha=0.5)
                    rhs.addmm_(f.T, onehot[index], alpha=0.5)

        self.weights = self._solve(gram, rhs, best_regularization)
        self.selected_ridge = best_regularization
        del features, gram, rhs, onehot
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        warmup = np.ascontiguousarray(images[:1])
        self.predict(warmup)
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        output = np.empty(len(images), dtype=self.classes.dtype)
        missing_indices = []
        missing_keys = []

        for index in range(len(images)):
            key = images[index].tobytes()
            if key in self.cache:
                output[index] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                missing_indices.append(index)
                missing_keys.append(key)

        for offset in range(0, len(missing_indices), 64):
            indices = missing_indices[offset:offset + 64]
            batch = torch.as_tensor(
                np.ascontiguousarray(images[indices]), device=self.device
            )
            augmented = torch.cat((batch, batch.flip(2)), dim=0)
            scores = self._encode_tensor(augmented) @ self.weights
            count = len(indices)
            predictions = (
                scores[:count] + scores[count:]
            ).argmax(1).cpu().numpy()
            labels = self.classes[predictions]

            for j, index in enumerate(indices):
                label = labels[j]
                output[index] = label
                key = missing_keys[offset + j]
                self.cache[key] = label
                self.cache.move_to_end(key)
                if len(self.cache) > 16384:
                    self.cache.popitem(last=False)

        return output
