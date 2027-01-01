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

    def _images(self, images):
        array = np.ascontiguousarray(images)
        return (
            torch.as_tensor(array, device=self.device)
            .permute(0, 3, 1, 2)
            .to(torch.float32)
            .mul_(1.0 / 255.0)
        )

    def _descriptors(self, rgb):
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

        magnitude = torch.sqrt(dx.square() + dy.square() + 1e-12)
        angle = torch.atan2(dy, dx) * (4.0 / math.pi)
        lower = torch.floor(angle)
        fraction = angle - lower
        lower = lower.to(torch.int64).remainder_(8)

        histogram = torch.zeros(
            (len(rgb), 8, 32, 32),
            dtype=torch.float32,
            device=self.device,
        )
        histogram.scatter_add_(
            1, lower[:, None], (magnitude * (1.0 - fraction))[:, None]
        )
        histogram.scatter_add_(
            1, ((lower + 1) % 8)[:, None], (magnitude * fraction)[:, None]
        )

        descriptors = []
        for cell, stride in ((2, 2), (4, 1)):
            size = 32 // cell
            h = histogram.reshape(
                len(rgb), 8, size, cell, size, cell
            ).mean(dim=(3, 5))
            c = rgb.reshape(
                len(rgb), 3, size, cell, size, cell
            ).mean(dim=(3, 5))

            h = h.unfold(2, 4, stride).unfold(3, 4, stride)
            c = c.unfold(2, 4, stride).unfold(3, 4, stride)
            h = h.permute(0, 2, 3, 1, 4, 5).reshape(len(rgb), -1, 128)
            c = c.permute(0, 2, 3, 1, 4, 5).reshape(len(rgb), -1, 48)

            h = h / torch.sqrt(h.square().sum(-1, keepdim=True) + 1e-10)
            h = h.clamp_max(0.2)
            h = torch.sqrt(h / (h.sum(-1, keepdim=True) + 1e-8))
            descriptors.append(torch.cat((h, (c - 0.5) * 0.35), dim=-1))

        return torch.cat(descriptors, dim=1)

    def _project(self, descriptors):
        projected = (descriptors - self.pca_mean) @ self.pca_matrix
        return projected.clamp_(-6.0, 6.0)

    def _responsibilities(self, x):
        scores = (
            x @ self.gmm_linear.T
            - 0.5 * (x.square() @ self.gmm_precision.T)
            + self.gmm_constant
        )
        return torch.softmax(scores, dim=-1)

    def _refresh_gmm(self):
        self.gmm_precision = self.gmm_variance.reciprocal()
        self.gmm_linear = self.gmm_mean * self.gmm_precision
        self.gmm_constant = (
            self.gmm_weight.log()
            - 0.5 * self.gmm_variance.log().sum(-1)
            - 0.5 * (self.gmm_mean.square() * self.gmm_precision).sum(-1)
        )

    def _fit_gmm(self, x, generator):
        n, d = x.shape
        k = self.components
        centers = torch.empty((k, d), device=self.device)
        first = torch.randint(n, (1,), generator=generator, device=self.device)
        centers[0] = x[first[0]]
        nearest = (x - centers[0]).square().sum(-1)

        for j in range(1, k):
            index = torch.multinomial(
                nearest + 1e-8, 1, generator=generator
            )
            centers[j] = x[index[0]]
            nearest = torch.minimum(
                nearest, (x - centers[j]).square().sum(-1)
            )

        for _ in range(15):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(k, device=self.device)
            for begin in range(0, n, 8192):
                batch = x[begin:begin + 8192]
                distance = (
                    centers.square().sum(-1)[None]
                    - 2.0 * batch @ centers.T
                )
                labels = distance.argmin(-1)
                sums.index_add_(0, labels, batch)
                counts += torch.bincount(labels, minlength=k)
            updated = sums / counts.clamp_min(1.0)[:, None]
            centers = torch.where((counts > 0)[:, None], updated, centers)

        self.gmm_mean = centers
        self.gmm_variance = torch.ones_like(centers)
        self.gmm_weight = counts.clamp_min(1.0)
        self.gmm_weight /= self.gmm_weight.sum()
        self._refresh_gmm()

        previous = None
        for iteration in range(40):
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            squares = torch.zeros_like(sums)
            likelihood = torch.zeros((), device=self.device)

            for begin in range(0, n, 8192):
                batch = x[begin:begin + 8192]
                scores = (
                    batch @ self.gmm_linear.T
                    - 0.5 * batch.square() @ self.gmm_precision.T
                    + self.gmm_constant
                )
                q = torch.softmax(scores, -1)
                counts += q.sum(0)
                sums.addmm_(q.T, batch)
                squares.addmm_(q.T, batch.square())
                likelihood += torch.logsumexp(scores, -1).sum()

            counts = counts.clamp_min(1e-5)
            self.gmm_mean = sums / counts[:, None]
            self.gmm_variance = (
                squares / counts[:, None] - self.gmm_mean.square()
            ).clamp_min_(0.04)
            self.gmm_weight = counts / counts.sum()
            self._refresh_gmm()

            current = float(likelihood) / n
            if (
                iteration >= 12
                and previous is not None
                and abs(current - previous) < 2e-4
            ):
                break
            previous = current

        self.fisher_first_scale = (
            self.gmm_variance.rsqrt()
            / self.gmm_weight.sqrt()[:, None]
        )
        self.fisher_second_scale = (
            1.0 / (2.0 * self.gmm_weight).sqrt()
        )[:, None]

    def _make_regions(self):
        coordinates = []
        for cell, stride in ((2, 2), (4, 1)):
            centers = (
                torch.arange(0, 32 // cell - 3, stride, device=self.device)
                + 2.0
            ) * cell
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            coordinates.append(torch.stack((yy.flatten(), xx.flatten()), -1))

        coordinates = torch.cat(coordinates)
        y, x = coordinates[:, 0], coordinates[:, 1]
        regions = [torch.ones_like(y)]
        for top in (True, False):
            for left in (True, False):
                row = y < 16 if top else y >= 16
                column = x < 16 if left else x >= 16
                regions.append((row & column).float())

        self.regions = torch.stack(regions)
        self.regions /= self.regions.sum(-1, keepdim=True)
        self.region_weights = torch.tensor(
            [1.0, 0.5, 0.5, 0.5, 0.5], device=self.device
        )

    def _encode_rgb(self, rgb):
        x = self._project(self._descriptors(rgb))
        q = self._responsibilities(x)
        b, p, d = x.shape
        k = self.components
        weighted = (
            q.transpose(1, 2)[:, None]
            * self.regions[None, :, None, :]
        )
        mass = weighted.sum(-1)
        weighted = weighted.reshape(b, 5 * k, p)
        first_moment = torch.bmm(weighted, x).reshape(b, 5, k, d)
        second_moment = torch.bmm(weighted, x.square()).reshape(b, 5, k, d)

        means = self.gmm_mean[None, None]
        first = (
            first_moment - mass[..., None] * means
        ) * self.fisher_first_scale[None, None]

        second = (
            (
                second_moment
                - 2.0 * means * first_moment
                + means.square() * mass[..., None]
            )
            / self.gmm_variance[None, None]
            - mass[..., None]
        ) * self.fisher_second_scale[None, None]

        features = torch.cat((first, second), dim=-1).reshape(b, 5, -1)
        features = features.sign() * features.abs().clamp_min(1e-12).sqrt()
        features /= features.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        features *= self.region_weights[None, :, None]
        features = features.flatten(1) / math.sqrt(2.0)

        color = []
        for size in (8, 4, 2, 1):
            cell = 32 // size
            pooled = rgb.reshape(
                b, 3, size, cell, size, cell
            ).mean(dim=(3, 5))
            block = (pooled - 0.5).flatten(1)
            block /= block.square().sum(-1, keepdim=True).clamp_min(1e-8).sqrt()
            color.append(block * 0.2)

        return torch.cat((features, *color), dim=1)

    def _accumulate(self, features, labels, indices, gram, rhs, sums, sign=1.0):
        for begin in range(0, len(indices), 192):
            selected = indices[begin:begin + 192]
            batch = features[selected].reshape(-1, features.shape[-1]).float()
            target_labels = labels[selected].repeat_interleave(2)
            targets = torch.zeros(
                (len(batch), len(self.classes)), device=self.device
            )
            targets.scatter_(1, target_labels[:, None], 1.0)
            gram.addmm_(batch.T, batch, alpha=sign)
            rhs.addmm_(batch.T, targets, alpha=sign)
            sums.add_(batch.sum(0), alpha=sign)

    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        matrix.diagonal().add_(float(regularization))
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.max()) != 0:
            matrix.diagonal().add_(max(float(regularization), 0.1))
            factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, factor)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self.classes, encoded = np.unique(np.asarray(y_train), return_inverse=True)
        n = len(encoded)
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        self._cache.clear()

        sample_indices = rng.choice(n, min(n, 2400), replace=False)
        local_parts = []
        for begin in range(0, len(sample_indices), 96):
            rgb = self._images(X_train[sample_indices[begin:begin + 96]])
            local_parts.append(self._descriptors(rgb).reshape(-1, 176))
        local = torch.cat(local_parts)
        del local_parts

        if len(local) > 120000:
            selection = torch.as_tensor(
                rng.choice(len(local), 120000, replace=False),
                device=self.device,
            )
            local = local[selection]

        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(len(local) - 1, 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dims = min(self.dims, 176)
        self.dims = dims
        retained = eigenvalues[-dims:].flip(0)
        regularizer = eigenvalues.clamp_min(0).mean() * 0.02 + 1e-6
        self.pca_matrix = (
            eigenvectors[:, -dims:].flip(1)
            / (retained + regularizer).sqrt()[None]
        )
        projected = self._project(local)
        del local, centered, covariance

        if len(projected) > 65000:
            selection = torch.as_tensor(
                rng.choice(len(projected), 65000, replace=False),
                device=self.device,
            )
            projected = projected[selection]
        self.components = min(self.components, len(projected))
        self._fit_gmm(projected, generator)
        del projected
        self._make_regions()

        dimension = 5 * 2 * self.components * self.dims + 255
        storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        features = torch.empty(
            (n, 2, dimension), dtype=storage_dtype, device=self.device
        )
        for begin in range(0, n, 96):
            end = min(begin + 96, n)
            rgb = self._images(X_train[begin:end])
            paired = torch.cat((rgb, rgb.flip(-1)), dim=0)
            result = self._encode_rgb(paired)
            count = end - begin
            features[begin:end, 0] = result[:count]
            features[begin:end, 1] = result[count:]
        del rgb, paired, result

        gram = torch.zeros((dimension, dimension), device=self.device)
        rhs = torch.zeros((dimension, len(self.classes)), device=self.device)
        sums = torch.zeros(dimension, device=self.device)
        all_indices = torch.arange(n, device=self.device)
        self._accumulate(features, labels, all_indices, gram, rhs, sums)

        counts = torch.bincount(labels, minlength=len(self.classes)).float() * 2.0
        total = float(2 * n)
        best_ridge = float(self.ridge) if self.ridge is not None else 1.0

        if self.ridge is None and n >= 1000 and time.monotonic() - started < 3000:
            validation_parts = []
            for category in range(len(self.classes)):
                category_indices = np.flatnonzero(encoded == category)
                rng.shuffle(category_indices)
                take = min(
                    max(1, int(round(len(category_indices) * 0.1))),
                    max(len(category_indices) - 1, 0),
                )
                validation_parts.append(category_indices[:take])
            validation_numpy = np.concatenate(validation_parts)
            validation_indices = torch.as_tensor(
                validation_numpy, dtype=torch.long, device=self.device
            )

            train_gram = gram.clone()
            train_rhs = rhs.clone()
            train_sums = sums.clone()
            self._accumulate(
                features, labels, validation_indices,
                train_gram, train_rhs, train_sums, sign=-1.0
            )
            train_counts = counts - 2.0 * torch.bincount(
                labels[validation_indices], minlength=len(self.classes)
            ).float()
            train_total = float(2 * (n - len(validation_numpy)))
            train_mean = train_sums / train_total
            train_prior = train_counts / train_total
            train_gram.addmm_(
                train_sums[:, None], train_sums[None, :],
                alpha=-1.0 / train_total,
            )
            train_rhs -= train_sums[:, None] * train_prior[None]
            validation_features = features[validation_indices].float().mean(1)
            validation_labels = labels[validation_indices]

            best_correct = -1
            best_loss = float("inf")
            for regularization in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
                if time.monotonic() - started > 3500 and best_correct >= 0:
                    break
                weights = self._solve(train_gram, train_rhs, regularization)
                bias = train_prior - train_mean @ weights
                scores = validation_features @ weights + bias
                correct = int((scores.argmax(-1) == validation_labels).sum())
                targets = torch.zeros_like(scores)
                targets.scatter_(1, validation_labels[:, None], 1.0)
                loss = float((scores - targets).square().mean())
                if correct > best_correct or (
                    correct == best_correct and loss < best_loss
                ):
                    best_correct = correct
                    best_loss = loss
                    best_ridge = regularization

            del train_gram, train_rhs, train_sums
            del validation_features, weights, scores, targets

        self.selected_ridge_ = best_ridge
        mean = sums / total
        prior = counts / total
        gram.addmm_(sums[:, None], sums[None, :], alpha=-1.0 / total)
        rhs -= sums[:, None] * prior[None]
        self.weights = self._solve(gram, rhs, best_ridge)
        self.bias = prior - mean @ self.weights

        del features, gram, rhs, sums
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        self._encode_rgb(self._images(X_train[:1])) @ self.weights
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        output = np.empty(len(X), dtype=self.classes.dtype)
        pending = []
        keys = []
        for index in range(len(X)):
            key = X[index].tobytes()
            if key in self._cache:
                output[index] = self._cache[key]
                self._cache.move_to_end(key)
            else:
                pending.append(index)
                keys.append(key)

        for begin in range(0, len(pending), 64):
            indices = pending[begin:begin + 64]
            rgb = self._images(X[indices])
            paired = torch.cat((rgb, rgb.flip(-1)), dim=0)
            features = self._encode_rgb(paired)
            count = len(indices)
            averaged = (features[:count] + features[count:]) * 0.5
            scores = averaged @ self.weights + self.bias
            predictions = self.classes[scores.argmax(-1).cpu().numpy()]
            for offset, (index, prediction) in enumerate(zip(indices, predictions)):
                output[index] = prediction
                key = keys[begin + offset]
                self._cache[key] = prediction
                self._cache.move_to_end(key)
                if len(self._cache) > 512:
                    self._cache.popitem(last=False)

        return output
