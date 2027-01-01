import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=32, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    @torch.inference_mode()
    def _descriptors(self, images):
        x = images.to(device=self.device, dtype=torch.float32)
        x = x.permute(0, 3, 1, 2).contiguous().div_(255.0)
        gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]

        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = (gray[:, :, 2:] - gray[:, :, :-2]) * 0.5
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = (dx.square() + dy.square() + 1e-12).sqrt()
        orientation = torch.atan2(dy, dx) * (4.0 / math.pi)
        lower = orientation.floor()
        fraction = orientation - lower
        lower = lower.long().remainder_(8)
        hist = torch.zeros(
            (len(x), 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(
            1, lower.unsqueeze(1), (magnitude * (1.0 - fraction)).unsqueeze(1)
        )
        hist.scatter_add_(
            1, ((lower + 1) % 8).unsqueeze(1),
            (magnitude * fraction).unsqueeze(1)
        )

        descriptors = []
        coordinates = []
        for cell in (2, 4):
            grid = 32 // cell
            h = hist.reshape(len(x), 8, grid, cell, grid, cell).mean((3, 5))
            c = x.reshape(len(x), 3, grid, cell, grid, cell).mean((3, 5))
            hp = h.unfold(2, 4, 1).unfold(3, 4, 1)
            cp = c.unfold(2, 4, 1).unfold(3, 4, 1)
            side = grid - 3
            hp = hp.permute(0, 2, 3, 1, 4, 5).reshape(len(x), side * side, 128)
            cp = cp.permute(0, 2, 3, 1, 4, 5).reshape(len(x), side * side, 48)

            hp = hp / hp.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-6)
            hp = hp.clamp_max(0.2)
            hp = (hp / hp.sum(-1, keepdim=True).clamp_min(1e-6)).sqrt()
            cp = (cp - 0.5) * 0.30
            descriptors.append(torch.cat((hp, cp), dim=-1))

            axis = (torch.arange(side, device=self.device) + 2.0) / grid
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            coordinates.append(torch.stack((yy.flatten(), xx.flatten()), dim=-1))

        rgb8 = x.reshape(len(x), 3, 8, 4, 8, 4).mean((3, 5)).flatten(1)
        rgb4 = x.reshape(len(x), 3, 4, 8, 4, 8).mean((3, 5)).flatten(1)
        rgb = torch.cat((rgb8 - 0.5, rgb4 - 0.5), dim=1)
        rgb = rgb / rgb.square().sum(1, keepdim=True).sqrt().clamp_min(1e-6)

        h8 = hist.reshape(len(x), 8, 8, 4, 8, 4).mean((3, 5)).flatten(1)
        h8 = (h8 / h8.sum(1, keepdim=True).clamp_min(1e-6)).sqrt()
        extra = torch.cat((0.55 * rgb, 0.35 * h8), dim=1)
        return torch.cat(descriptors, dim=1), torch.cat(coordinates), extra

    @torch.inference_mode()
    def _fit_dictionary(self, images, rng):
        count = min(len(images), 1000)
        chosen = rng.choice(len(images), size=count, replace=False)
        pieces = []
        for start in range(0, count, 40):
            batch = np.ascontiguousarray(images[chosen[start:start + 40]])
            local, coordinates, _ = self._descriptors(torch.from_numpy(batch))
            pieces.append(local.flatten(0, 1))
        local = torch.cat(pieces)
        del pieces

        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dims = min(self.dims, local.shape[1])
        eigenvalues = eigenvalues[-dims:].clamp_min(1e-7)
        self.projection = eigenvectors[:, -dims:] * eigenvalues.rsqrt()
        z = centered @ self.projection
        z = z.clamp(-8.0, 8.0).contiguous()
        del local, centered, covariance

        if len(z) > 100000:
            idx = torch.randperm(len(z), device=self.device)[:100000]
            z = z[idx]

        k = min(self.components, len(z))
        means = torch.empty((k, dims), device=self.device)
        means[0] = z[int(rng.integers(len(z)))]
        distances = (z - means[0]).square().sum(1)
        for j in range(1, k):
            if float(distances.sum()) > 0:
                index = torch.multinomial(distances, 1)[0]
            else:
                index = int(rng.integers(len(z)))
            means[j] = z[index]
            torch.minimum(distances, (z - means[j]).square().sum(1), out=distances)

        z2 = z.square()
        for _ in range(18):
            distance = (
                z2.sum(1, keepdim=True)
                + means.square().sum(1)[None]
                - 2.0 * (z @ means.T)
            )
            assignment = distance.argmin(1)
            counts = torch.bincount(assignment, minlength=k).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignment, z)
            new_means = sums / counts.clamp_min(1.0)[:, None]
            means = torch.where((counts > 0)[:, None], new_means, means)

        variances = torch.ones_like(means)
        mixture_weights = torch.full((k,), 1.0 / k, device=self.device)

        for _ in range(28):
            inverse = variances.reciprocal()
            offset = (
                mixture_weights.log()
                - 0.5 * (variances.log() + means.square() * inverse).sum(1)
            )
            logits = z @ (means * inverse).T - 0.5 * (z2 @ inverse.T) + offset
            responsibility = logits.softmax(1)
            counts = responsibility.sum(0).clamp_min(1e-5)
            means = responsibility.T @ z / counts[:, None]
            second = responsibility.T @ z2 / counts[:, None]
            variances = (second - means.square()).clamp_min(0.045)
            mixture_weights = counts / counts.sum()

        self.means = means
        self.variances = variances
        self.inverse = variances.reciprocal()
        self.mean_inverse = means * self.inverse
        self.log_offset = (
            mixture_weights.log()
            - 0.5 * (variances.log() + means.square() * self.inverse).sum(1)
        )
        self.first_scale = variances.rsqrt() / mixture_weights.sqrt()[:, None]
        self.second_scale = (
            self.inverse / (2.0 * mixture_weights).sqrt()[:, None]
        )

        yy, xx = coordinates[:, 0], coordinates[:, 1]
        self.region_masks = [torch.ones_like(yy)]
        for row in range(2):
            for col in range(2):
                self.region_masks.append(
                    (((yy >= 0.5) == bool(row)) &
                     ((xx >= 0.5) == bool(col))).float()
                )

    @torch.inference_mode()
    def _encode_tensor(self, images):
        local, _, extra = self._descriptors(images)
        z = ((local - self.pca_mean) @ self.projection).clamp(-8.0, 8.0)
        z2 = z.square()
        logits = (
            z @ self.mean_inverse.T
            - 0.5 * (z2 @ self.inverse.T)
            + self.log_offset
        )
        q = logits.softmax(-1)
        features = []
        for i, mask in enumerate(self.region_masks):
            weighted = q * mask[None, :, None]
            mass = weighted.sum(1)
            first_moment = weighted.transpose(1, 2) @ z
            second_moment = weighted.transpose(1, 2) @ z2
            first = (
                first_moment - mass[:, :, None] * self.means
            ) * self.first_scale
            second = (
                second_moment
                - 2.0 * first_moment * self.means
                + mass[:, :, None] * (self.means.square() - self.variances)
            ) * self.second_scale
            fv = torch.cat((first, second), dim=-1).flatten(1)
            fv = fv.sign() * fv.abs().sqrt()
            fv = fv / fv.square().sum(1, keepdim=True).sqrt().clamp_min(1e-8)
            features.append(fv * (1.0 if i == 0 else 0.5))
        return torch.cat(features + [extra], dim=1)

    @torch.inference_mode()
    def _accumulate(self, features, labels, selected, gram, rhs, total, counts):
        for start in range(0, len(selected), 768):
            indices = selected[start:start + 768]
            f = features[indices].float()
            target = labels[indices]
            gram.addmm_(f.T, f)
            rhs.T.index_add_(0, target, f)
            total.add_(f.sum(0))
            counts.add_(torch.bincount(target, minlength=len(self.classes)).float())

    @torch.inference_mode()
    def _solve(self, gram, rhs, total, counts, regularization):
        n = counts.sum()
        mean = total / n
        prior = counts / n
        matrix = gram - total[:, None] * mean[None, :]
        matrix = (matrix + matrix.T) * 0.5
        matrix.diagonal().add_(regularization)
        target = rhs - total[:, None] * prior[None, :]
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            matrix.diagonal().add_(max(0.1, regularization))
            factor = torch.linalg.cholesky(matrix)
        weights = torch.cholesky_solve(target, factor)
        intercept = prior - mean @ weights
        return weights, intercept

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        images = np.asarray(X_train)
        labels_array = np.asarray(y_train).reshape(-1)
        self.classes, encoded_labels = np.unique(labels_array, return_inverse=True)
        if len(images) != len(labels_array) or len(images) == 0:
            raise ValueError("Training images and labels must have equal nonzero length.")
        if images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        self.constant_label = self.classes[0] if len(self.classes) == 1 else None
        if self.constant_label is not None:
            return self

        rng = np.random.default_rng(int(seed))
        self._fit_dictionary(images, rng)

        n = len(images)
        feature_storage = None
        for start in range(0, n, 48):
            stop = min(start + 48, n)
            batch = torch.from_numpy(np.ascontiguousarray(images[start:stop]))
            batch = batch.to(self.device)
            views = torch.stack((batch, batch.flip(2)), dim=1).flatten(0, 1)
            encoded = self._encode_tensor(views)
            if feature_storage is None:
                dimension = encoded.shape[1]
                feature_storage = torch.empty(
                    (2 * n, dimension), device=self.device, dtype=torch.float16
                )
            feature_storage[2 * start:2 * stop] = encoded

        validation = []
        for c in range(len(self.classes)):
            indices = np.flatnonzero(encoded_labels == c)
            rng.shuffle(indices)
            count = min(max(1, int(round(0.1 * len(indices)))), len(indices) - 1)
            if count > 0:
                validation.extend(indices[:count].tolist())
        validation = np.asarray(sorted(validation), dtype=np.int64)
        train_mask = np.ones(n, dtype=bool)
        train_mask[validation] = False
        train_indices = np.flatnonzero(train_mask)
        train_rows = np.stack((2 * train_indices, 2 * train_indices + 1), 1).ravel()
        validation_rows = np.stack((2 * validation, 2 * validation + 1), 1).ravel()

        train_rows = torch.as_tensor(train_rows, device=self.device)
        validation_rows = torch.as_tensor(validation_rows, device=self.device)
        labels = torch.as_tensor(
            np.repeat(encoded_labels, 2), device=self.device, dtype=torch.long
        )
        dimension = feature_storage.shape[1]
        gram = torch.zeros((dimension, dimension), device=self.device)
        rhs = torch.zeros((dimension, len(self.classes)), device=self.device)
        total = torch.zeros(dimension, device=self.device)
        counts = torch.zeros(len(self.classes), device=self.device)

        self._accumulate(
            feature_storage, labels, train_rows, gram, rhs, total, counts
        )
        best_regularization = self.ridge
        best_accuracy = -1.0

        if len(validation):
            vi = torch.as_tensor(validation, device=self.device)
            validation_features = (
                feature_storage[2 * vi].float()
                + feature_storage[2 * vi + 1].float()
            ) * 0.5
            validation_targets = torch.as_tensor(
                encoded_labels[validation], device=self.device
            )
            candidates = sorted(set(
                max(0.01, self.ridge * value)
                for value in (0.1, 0.3, 1.0, 3.0, 10.0)
            ))
            for regularization in candidates:
                weights, intercept = self._solve(
                    gram, rhs, total, counts, regularization
                )
                prediction = (validation_features @ weights + intercept).argmax(1)
                accuracy = float((prediction == validation_targets).float().mean())
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_regularization = regularization
                del weights, intercept
                if time.monotonic() - started > 3150:
                    break
            del validation_features, validation_targets
            self._accumulate(
                feature_storage, labels, validation_rows, gram, rhs, total, counts
            )

        self.selected_ridge_ = best_regularization
        self.validation_accuracy_ = best_accuracy
        self.weights, self.intercept = self._solve(
            gram, rhs, total, counts, best_regularization
        )
        self.weights = self.weights.contiguous()
        del feature_storage, gram, rhs, total, counts, labels
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant_label is not None:
            return np.full(len(images), self.constant_label, dtype=self.classes.dtype)

        results = []
        for start in range(0, len(images), 32):
            batch = torch.from_numpy(np.ascontiguousarray(images[start:start + 32]))
            batch = batch.to(self.device)
            views = torch.stack((batch, batch.flip(2)), dim=1).flatten(0, 1)
            features = self._encode_tensor(views)
            scores = features @ self.weights
            scores = scores.reshape(len(batch), 2, -1).mean(1) + self.intercept
            results.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(results)]
