import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=24, ridge=None):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = ridge
        self._cache = OrderedDict()

    def _images(self, X):
        return torch.as_tensor(
            np.ascontiguousarray(X), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _descriptors(self, images):
        gray = (
            0.299 * images[:, 0]
            + 0.587 * images[:, 1]
            + 0.114 * images[:, 2]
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
        orientation = torch.remainder(
            torch.atan2(dy, dx) * (4.0 / math.pi), 8.0
        )
        lower = orientation.floor().long()
        fraction = orientation - lower
        histogram = torch.zeros(
            (images.shape[0], 8, 32, 32),
            device=self.device,
            dtype=torch.float32,
        )
        histogram.scatter_add_(
            1, lower[:, None], (magnitude * (1.0 - fraction))[:, None]
        )
        histogram.scatter_add_(
            1, ((lower + 1) % 8)[:, None], (magnitude * fraction)[:, None]
        )

        channels = torch.cat((histogram, images), dim=1)
        descriptors = []
        for cell_size in (2, 4):
            cells = channels.unfold(
                2, cell_size, cell_size
            ).unfold(3, cell_size, cell_size).mean(dim=(-1, -2))
            blocks = cells.unfold(2, 4, 1).unfold(3, 4, 1)
            blocks = blocks.permute(0, 2, 3, 1, 4, 5).contiguous()
            blocks = blocks.reshape(images.shape[0], -1, 11, 16)

            hog = blocks[:, :, :8].flatten(2)
            hog = hog / torch.sqrt(
                hog.square().sum(-1, keepdim=True) + 1e-8
            )
            hog = hog.clamp(max=0.2)
            hog = hog / torch.sqrt(
                hog.square().sum(-1, keepdim=True) + 1e-8
            )
            hog = torch.sqrt(hog.clamp_min(0.0) + 1e-10)
            hog = hog / torch.sqrt(
                hog.square().sum(-1, keepdim=True) + 1e-8
            )

            rgb = blocks[:, :, 8:]
            means = rgb.mean(-1)
            centered = rgb - means[..., None]
            deviation = torch.sqrt(centered.square().mean(-1) + 1e-4)
            contrast = centered / torch.sqrt(
                centered.square().mean((-1, -2), keepdim=True) + 0.01
            )
            descriptor = torch.cat(
                (
                    hog,
                    (rgb - 0.5).flatten(2) * 0.25,
                    contrast.flatten(2) * 0.10,
                    (means - 0.5) * 0.5,
                    deviation * 0.5,
                ),
                dim=-1,
            )
            descriptors.append(descriptor)
        return torch.cat(descriptors, dim=1)

    def _make_spatial_weights(self):
        coordinates = []
        scale_weights = []
        for cell_size in (2, 4):
            grid = 32 // cell_size - 3
            centers = (
                torch.arange(grid, device=self.device).float() * cell_size
                + 2.0 * cell_size
            ) / 32.0
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            coordinates.append(torch.stack((yy.flatten(), xx.flatten()), -1))
            scale_weights.append(
                torch.full(
                    (grid * grid,),
                    1.0 / (grid * grid),
                    device=self.device,
                )
            )
        coordinates = torch.cat(coordinates)
        scale_weights = torch.cat(scale_weights)
        masks = [torch.ones_like(scale_weights)]
        for row in range(2):
            for col in range(2):
                masks.append(
                    (
                        ((coordinates[:, 0] >= 0.5).long() == row)
                        & ((coordinates[:, 1] >= 0.5).long() == col)
                    ).float()
                )
        weights = torch.stack(masks) * scale_weights
        self.spatial_weights = weights / weights.sum(1, keepdim=True)

    def _project(self, descriptors):
        return ((descriptors - self.pca_mean) @ self.pca_projection).clamp(
            -6.0, 6.0
        )

    def _fit_dictionary(self, X, rng, started):
        chosen = rng.choice(len(X), size=min(3072, len(X)), replace=False)
        samples = []
        for start in range(0, len(chosen), 64):
            images = self._images(X[chosen[start:start + 64]])
            local = self._descriptors(images).reshape(-1, 230)
            count = min(len(local), 2560)
            indices = rng.choice(len(local), size=count, replace=False)
            samples.append(
                local[torch.as_tensor(indices, device=self.device)]
            )
        local = torch.cat(samples)
        del samples
        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(1, len(local) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        d = min(self.dims, local.shape[1])
        values = values[-d:].clamp_min(1e-8)
        vectors = vectors[:, -d:]
        floor = values.max() * 0.025
        self.pca_projection = vectors / torch.sqrt(values + floor)[None]
        x = self._project(local)
        del local, centered, covariance

        k = min(self.components, len(x))
        self.k = k
        self.d = d
        subset = x[:min(30000, len(x))]
        centers = [subset[int(rng.integers(len(subset)))]]
        distances = (subset - centers[0]).square().sum(1)
        for _ in range(1, k):
            probabilities = distances / distances.sum().clamp_min(1e-12)
            index = int(torch.multinomial(probabilities, 1).item())
            center = subset[index]
            centers.append(center)
            distances = torch.minimum(
                distances, (subset - center).square().sum(1)
            )
        means = torch.stack(centers)

        for _ in range(12):
            sums = torch.zeros_like(means)
            counts = torch.zeros(k, device=self.device)
            for start in range(0, len(x), 16384):
                xb = x[start:start + 16384]
                distance = (
                    xb.square().sum(1, keepdim=True)
                    - 2.0 * xb @ means.T
                    + means.square().sum(1)[None]
                )
                assignments = distance.argmin(1)
                sums.index_add_(0, assignments, xb)
                counts.index_add_(0, assignments, torch.ones_like(xb[:, 0]))
            updated = sums / counts.clamp_min(1.0)[:, None]
            means = torch.where((counts > 0)[:, None], updated, means)

        variance = x.var(0, unbiased=False).clamp_min(0.1)
        variances = variance[None].expand(k, -1).clone()
        mixing = torch.full((k,), 1.0 / k, device=self.device)
        previous = None

        for iteration in range(35):
            inverse = variances.reciprocal()
            linear = means * inverse
            constant = (
                mixing.clamp_min(1e-8).log()
                - 0.5 * (variances.log() + means.square() * inverse).sum(1)
            )
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(means)
            squares = torch.zeros_like(means)
            likelihood = torch.zeros((), device=self.device)
            for start in range(0, len(x), 8192):
                xb = x[start:start + 8192]
                logits = (
                    -0.5 * xb.square() @ inverse.T
                    + xb @ linear.T
                    + constant
                )
                posterior = logits.softmax(1)
                counts += posterior.sum(0)
                sums += posterior.T @ xb
                squares += posterior.T @ xb.square()
                likelihood += torch.logsumexp(logits, 1).sum()
            counts = counts.clamp_min(1e-4)
            means = sums / counts[:, None]
            variances = (
                squares / counts[:, None] - means.square()
            ).clamp_min(0.06)
            mixing = counts / counts.sum()
            objective = float(likelihood.item()) / len(x)
            if previous is not None and abs(objective - previous) < 2e-4:
                break
            previous = objective
            if iteration >= 8 and time.monotonic() - started > 500:
                break

        self.gmm_means = means
        self.gmm_variances = variances
        self.gmm_weights = mixing
        self.gmm_inverse = variances.reciprocal()
        self.gmm_linear = means * self.gmm_inverse
        self.gmm_constant = (
            mixing.clamp_min(1e-8).log()
            - 0.5
            * (variances.log() + means.square() * self.gmm_inverse).sum(1)
        )
        self._make_spatial_weights()

    def _encode_tensor(self, images):
        x = self._project(self._descriptors(images))
        logits = (
            -0.5 * x.square() @ self.gmm_inverse.T
            + x @ self.gmm_linear.T
            + self.gmm_constant
        )
        posterior = logits.softmax(-1)
        weighted = (
            posterior[:, None]
            * self.spatial_weights[None, :, :, None]
        ).transpose(-1, -2)

        counts = weighted.sum(-1)[..., None]
        sums = weighted @ x[:, None]
        squares = weighted @ x.square()[:, None]
        means = self.gmm_means[None, None]
        variances = self.gmm_variances[None, None]
        mixing = self.gmm_weights[None, None, :, None]

        first = (sums - counts * means) / torch.sqrt(variances * mixing)
        second = (
            squares - 2.0 * means * sums
            + counts * (means.square() - variances)
        ) / (variances * torch.sqrt(2.0 * mixing))

        fv = torch.cat((first, second), dim=-1)
        fv = fv.sign() * torch.sqrt(fv.abs() + 1e-12)
        fv = fv.flatten(2)
        fv = fv / torch.sqrt(fv.square().sum(-1, keepdim=True) + 1e-10)
        fv = fv.flatten(1) / math.sqrt(5.0)

        colors = []
        for size in (4, 8):
            cell = 32 // size
            pooled = images.unfold(2, cell, cell).unfold(
                3, cell, cell
            ).mean((-1, -2))
            colors.append((pooled - 0.5).flatten(1))
        color = torch.cat(colors, dim=1)
        color = color / torch.sqrt(
            color.square().sum(1, keepdim=True) + 1e-6
        )
        return torch.cat((fv, 0.35 * color), dim=1)

    def _features(self, images):
        original = self._encode_tensor(images)
        mirrored = self._encode_tensor(images.flip(-1))
        features = 0.5 * (original + mirrored)
        return features / torch.sqrt(
            features.square().sum(1, keepdim=True) + 1e-10
        )

    def _augment(self, images, rng):
        n = images.shape[0]
        shifts = rng.integers(-3, 4, size=(n, 2))
        shift = torch.as_tensor(shifts, device=self.device)
        base = torch.arange(32, device=self.device)
        rows = base[None] + shift[:, 0, None]
        cols = base[None] + shift[:, 1, None]
        rows = torch.where(rows < 0, -rows, rows)
        cols = torch.where(cols < 0, -cols, cols)
        rows = torch.where(rows > 31, 62 - rows, rows)
        cols = torch.where(cols > 31, 62 - cols, cols)
        nhwc = images.permute(0, 2, 3, 1)
        cropped = nhwc[
            torch.arange(n, device=self.device)[:, None, None],
            rows[:, :, None],
            cols[:, None, :],
        ].permute(0, 3, 1, 2).contiguous()
        return cropped

    def _statistics(self, features, labels, indices=None):
        d = features.shape[1]
        c = len(self.classes)
        gram = torch.zeros((d, d), device=self.device)
        rhs = torch.zeros((d, c), device=self.device)
        total = torch.zeros(d, device=self.device)
        class_counts = torch.zeros(c, device=self.device)
        count = len(features) if indices is None else len(indices)
        for start in range(0, count, 2048):
            if indices is None:
                f = features[start:start + 2048].float()
                y = labels[start:start + 2048]
            else:
                ix = indices[start:start + 2048]
                f = features[ix].float()
                y = labels[ix]
            gram.addmm_(f.T, f)
            target = torch.zeros((len(f), c), device=self.device)
            target.scatter_(1, y[:, None], 1.0)
            rhs.addmm_(f.T, target)
            total += f.sum(0)
            class_counts += target.sum(0)
        return gram, rhs, total, class_counts, count

    def _solve(self, gram, rhs, total, counts, n, penalty):
        mean = total / n
        prior = counts / n
        matrix = gram.clone()
        matrix.addmm_(total[:, None], total[None], alpha=-1.0 / n)
        matrix.diagonal().add_(float(penalty))
        target = rhs - total[:, None] * prior[None]
        factor = torch.linalg.cholesky(matrix)
        weights = torch.cholesky_solve(target, factor)
        bias = prior - mean @ weights
        return weights, bias

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
        else:
            self.device = torch.device("cpu")

        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(y_train, return_inverse=True)
        self._cache.clear()
        if len(self.classes) == 1:
            self.constant = self.classes[0]
            return self
        self.constant = None
        rng = np.random.default_rng(int(seed))
        self._fit_dictionary(X_train, rng, started)

        n = len(X_train)
        dimension = 5 * 2 * self.k * self.d + 240
        features = torch.empty(
            (2 * n, dimension),
            dtype=torch.float16,
            device=self.device,
        )
        labels = torch.as_tensor(
            np.tile(encoded, 2), dtype=torch.long, device=self.device
        )
        batch_size = 64
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            images = self._images(X_train[start:end])
            features[start:end] = self._features(images).half()

        views = 1
        if time.monotonic() - started < 2400:
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                images = self._images(X_train[start:end])
                images = self._augment(images, rng)
                features[n + start:n + end] = self._features(images).half()
            views = 2
        features = features[:views * n]
        labels = labels[:views * n]

        full = self._statistics(features, labels)
        penalty = float(self.ridge) if self.ridge is not None else 3.0
        if (
            self.ridge is None
            and n >= 1000
            and time.monotonic() - started < 3100
        ):
            validation = []
            for cls in range(len(self.classes)):
                indices = np.flatnonzero(encoded == cls)
                rng.shuffle(indices)
                take = min(max(1, len(indices) // 10), len(indices) - 1)
                validation.extend(indices[:take].tolist())
            validation = np.asarray(validation, dtype=np.int64)
            validation_all = np.concatenate(
                [validation + view * n for view in range(views)]
            )
            vi = torch.as_tensor(validation_all, device=self.device)
            held = self._statistics(features, labels, vi)
            train = (
                full[0] - held[0],
                full[1] - held[1],
                full[2] - held[2],
                full[3] - held[3],
                full[4] - held[4],
            )
            del held
            val_indices = torch.as_tensor(validation, device=self.device)
            val_features = features[val_indices].float()
            val_labels = labels[val_indices]
            best = -1
            for candidate in (0.3, 3.0, 30.0):
                weights, bias = self._solve(*train, candidate)
                correct = int(
                    ((val_features @ weights + bias).argmax(1) == val_labels)
                    .sum()
                    .item()
                )
                if correct > best:
                    best = correct
                    penalty = candidate
                del weights, bias
                if time.monotonic() - started > 3650:
                    break
            del train, val_features, val_labels, vi, val_indices

        self.weights, self.bias = self._solve(*full, penalty)
        self.selected_ridge = penalty
        del features, labels, full
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self.fit_seconds = time.monotonic() - started
        self._features(self._images(X_train[:1]))
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant is not None:
            return np.full(len(X), self.constant, dtype=self.classes.dtype)

        result = np.empty(len(X), dtype=self.classes.dtype)
        missing = []
        keys = []
        for index in range(len(X)):
            key = X[index].tobytes()
            if key in self._cache:
                result[index] = self._cache[key]
                self._cache.move_to_end(key)
            else:
                missing.append(index)
                keys.append(key)

        for start in range(0, len(missing), 64):
            positions = missing[start:start + 64]
            images = self._images(X[positions])
            features = self._features(images)
            predictions = (
                (features @ self.weights + self.bias)
                .argmax(1)
                .cpu()
                .numpy()
            )
            labels = self.classes[predictions]
            for offset, position in enumerate(positions):
                label = labels[offset]
                result[position] = label
                self._cache[keys[start + offset]] = label
                if len(self._cache) > 2048:
                    self._cache.popitem(last=False)
        return result
