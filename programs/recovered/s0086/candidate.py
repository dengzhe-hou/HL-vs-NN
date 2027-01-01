import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=40, ridge=None):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = ridge

    def _pixel_maps(self, images):
        rgb = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        gx = torch.empty_like(rgb)
        gy = torch.empty_like(rgb)
        gx[:, :, :, 1:-1] = rgb[:, :, :, 2:] - rgb[:, :, :, :-2]
        gx[:, :, :, 0] = rgb[:, :, :, 1] - rgb[:, :, :, 0]
        gx[:, :, :, -1] = rgb[:, :, :, -1] - rgb[:, :, :, -2]
        gy[:, :, 1:-1, :] = rgb[:, :, 2:, :] - rgb[:, :, :-2, :]
        gy[:, :, 0, :] = rgb[:, :, 1, :] - rgb[:, :, 0, :]
        gy[:, :, -1, :] = rgb[:, :, -1, :] - rgb[:, :, -2, :]

        strength = gx.square() + gy.square()
        channel = strength.argmax(dim=1, keepdim=True)
        dx = gx.gather(1, channel)
        dy = gy.gather(1, channel)
        magnitude = (dx.square() + dy.square()).sqrt()
        orientation = torch.remainder(
            torch.atan2(dy, dx) * (8.0 / math.pi), 8.0
        )
        lower = orientation.floor().long()
        fraction = orientation - lower
        hog = torch.zeros(
            (len(images), 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hog.scatter_add_(1, lower, magnitude * (1.0 - fraction))
        hog.scatter_add_(1, (lower + 1) % 8, magnitude * fraction)
        return rgb, hog

    def _descriptors(self, images, auxiliary=False):
        rgb, hog = self._pixel_maps(images)
        maps = torch.cat((hog, rgb), dim=1)
        integral = torch.zeros(
            (len(images), 11, 33, 33), device=self.device
        )
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        descriptors = []

        for cell in (2, 3, 4):
            pooled = (
                integral[:, :, cell:, cell:]
                - integral[:, :, :-cell, cell:]
                - integral[:, :, cell:, :-cell]
                + integral[:, :, :-cell, :-cell]
            ) / float(cell * cell)
            extent = 33 - 4 * cell
            pieces = [
                pooled[
                    :,
                    :,
                    iy * cell:iy * cell + extent:2,
                    ix * cell:ix * cell + extent:2,
                ]
                for iy in range(4)
                for ix in range(4)
            ]
            cells = torch.stack(pieces, dim=-1)
            cells = cells.permute(0, 2, 3, 4, 1).reshape(
                len(images), -1, 16, 11
            )
            # Integral-image subtraction can produce tiny negative histogram
            # bins through roundoff. Clamp before RootSIFT's square root so
            # these cannot introduce NaNs into the PCA covariance.
            hist = cells[..., :8].reshape(len(images), -1, 128).clamp_min(0)
            hist = hist / hist.square().sum(-1, keepdim=True).sqrt().clamp_min(
                1e-8
            )
            hist = hist.clamp_max(0.2)
            hist = (hist / hist.sum(-1, keepdim=True).clamp_min(1e-8)).sqrt()

            color = cells[..., 8:]
            relative = color - color.mean(dim=2, keepdim=True)
            descriptor = torch.cat(
                (
                    hist,
                    (color - 0.5).flatten(2) * 0.20,
                    relative.flatten(2) * 0.35,
                ),
                dim=-1,
            )
            descriptors.append(descriptor)

        local = torch.cat(descriptors, dim=1)
        if not auxiliary:
            return local

        color8 = rgb.reshape(-1, 3, 8, 4, 8, 4).mean((3, 5))
        absolute = (color8 - 0.5).flatten(1)
        relative = (
            color8 - color8.mean(dim=(2, 3), keepdim=True)
        ).flatten(1)
        hist8 = hog.reshape(-1, 8, 8, 4, 8, 4).mean((3, 5))
        hist8 = hist8.clamp_min(0).sqrt().flatten(1)

        parts = []
        for value, weight in (
            (absolute, 0.25),
            (relative, 0.20),
            (hist8, 0.15),
        ):
            value = value / value.norm(dim=1, keepdim=True).clamp_min(1e-8)
            parts.append(value * weight)
        return local, torch.cat(parts, dim=1)

    def _prepare_geometry(self):
        locations = []
        for cell in (2, 3, 4):
            axis = torch.arange(
                0, 33 - 4 * cell, 2, device=self.device
            ).float() + (4 * cell - 1) / 2.0
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            locations.append(torch.stack((yy.flatten(), xx.flatten()), dim=1))
        positions = torch.cat(locations)
        masks = [torch.ones(len(positions), device=self.device)]
        for iy in range(2):
            for ix in range(2):
                mask = (
                    ((positions[:, 0] >= 16) == bool(iy))
                    & ((positions[:, 1] >= 16) == bool(ix))
                )
                masks.append(mask.float())
        self.spatial_masks = torch.stack(masks)
        self.region_weights = torch.tensor(
            [1.0, 0.65, 0.65, 0.65, 0.65], device=self.device
        ).reshape(1, 5, 1)

    def _refresh_mixture(self):
        self.inv_variance = self.variances.reciprocal()
        self.mean_precision = self.means * self.inv_variance
        self.log_constants = self.mixture_weights.log() - 0.5 * (
            self.means.square() * self.inv_variance
            + self.variances.log()
        ).sum(dim=1)
        self.inv_std = self.variances.rsqrt()
        self.inv_weight = self.mixture_weights.rsqrt().reshape(1, 1, -1, 1)

    def _responsibilities(self, x):
        logits = (
            x @ self.mean_precision.T
            - 0.5 * (x.square() @ self.inv_variance.T)
            + self.log_constants
        )
        return logits.softmax(dim=-1)

    def _fit_mixture(self, data, generator):
        count, dimension = data.shape
        k = min(self.components, count)
        self.components = k
        selection = torch.randperm(
            count, generator=generator, device=self.device
        )[:k]
        means = data[selection].clone()
        global_variance = data.var(dim=0, unbiased=False).clamp_min(1e-6)
        variance_floor = global_variance * 0.035
        squared_norm = data.square().sum(dim=1, keepdim=True)

        for _ in range(20):
            distances = (
                squared_norm
                + means.square().sum(dim=1)[None, :]
                - 2.0 * data @ means.T
            )
            labels = distances.argmin(dim=1)
            counts = torch.bincount(labels, minlength=k).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, labels, data)
            updated = sums / counts.clamp_min(1)[:, None]
            empty = counts == 0
            replacement = torch.randint(
                count, (k,), generator=generator, device=self.device
            )
            means = torch.where(empty[:, None], data[replacement], updated)

        distances = (
            squared_norm
            + means.square().sum(dim=1)[None, :]
            - 2.0 * data @ means.T
        )
        labels = distances.argmin(dim=1)
        counts = torch.bincount(labels, minlength=k).float()
        sums = torch.zeros_like(means)
        sums2 = torch.zeros_like(means)
        sums.index_add_(0, labels, data)
        sums2.index_add_(0, labels, data.square())
        means = torch.where(
            (counts > 0)[:, None],
            sums / counts.clamp_min(1)[:, None],
            means,
        )
        variances = (
            sums2 / counts.clamp_min(1)[:, None] - means.square()
        )
        variances = torch.maximum(variances, variance_floor)

        self.means = means
        self.variances = variances
        self.mixture_weights = counts.clamp_min(1) / counts.clamp_min(1).sum()

        for iteration in range(30):
            self._refresh_mixture()
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, dimension), device=self.device)
            sums2 = torch.zeros_like(sums)
            for start in range(0, count, 16384):
                block = data[start:start + 16384]
                q = self._responsibilities(block)
                counts += q.sum(dim=0)
                sums += q.T @ block
                sums2 += q.T @ block.square()
            mass = counts.clamp_min(1e-6)
            self.means = sums / mass[:, None]
            self.variances = torch.maximum(
                sums2 / mass[:, None] - self.means.square(), variance_floor
            )
            self.mixture_weights = counts.clamp_min(count * 1e-5)
            self.mixture_weights /= self.mixture_weights.sum()
            if iteration >= 14 and time.monotonic() - self.started > 650:
                break
        self._refresh_mixture()

    def _view_features(self, images):
        local, auxiliary = self._descriptors(images, auxiliary=True)
        projected = (local - self.pca_mean) @ self.projection
        q = self._responsibilities(projected)
        regional_q = (
            q[:, None, :, :] * self.spatial_masks[None, :, :, None]
        )
        mass = regional_q.sum(dim=2)[..., None]
        first_moment = regional_q.transpose(-1, -2) @ projected[:, None]
        second_moment = (
            regional_q.transpose(-1, -2) @ projected.square()[:, None]
        )

        mean = self.means[None, None]
        first = (first_moment - mass * mean) * self.inv_std[None, None]
        second = (
            second_moment - 2.0 * mean * first_moment + mass * mean.square()
        ) * self.inv_variance[None, None] - mass
        first *= self.inv_weight
        second *= self.inv_weight * (1.0 / math.sqrt(2.0))

        fisher = torch.cat((first, second), dim=-1).flatten(2)
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher /= fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fisher *= self.region_weights
        fisher = fisher.flatten(1)
        fisher /= fisher.norm(dim=1, keepdim=True).clamp_min(1e-8)

        features = torch.cat((fisher, auxiliary), dim=1)
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _features(self, images):
        images = torch.as_tensor(
            np.ascontiguousarray(images), device=self.device, dtype=torch.uint8
        )
        batch = len(images)
        views = torch.cat((images, images.flip(2)), dim=0)
        features = self._view_features(views)
        features = (features[:batch] + features[batch:]) * 0.5
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        matrix.diagonal().add_(float(regularization))
        factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, factor)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self.started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True

        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded_labels = np.unique(labels, return_inverse=True)
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        self.cache = OrderedDict()
        self.constant_label = self.classes[0] if len(self.classes) == 1 else None
        if self.constant_label is not None:
            return self

        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self._prepare_geometry()

        sample_indices = rng.permutation(n)[:min(n, 1600)]
        samples = []
        for start in range(0, len(sample_indices), 32):
            selected = sample_indices[start:start + 32]
            batch = torch.as_tensor(
                np.ascontiguousarray(images[selected]),
                device=self.device,
                dtype=torch.uint8,
            )
            local = self._descriptors(batch)
            indices = torch.randint(
                local.shape[1],
                (len(batch), 96),
                generator=generator,
                device=self.device,
            )
            selected_local = local.gather(
                1, indices[..., None].expand(-1, -1, local.shape[-1])
            )
            samples.append(selected_local.reshape(-1, local.shape[-1]))
        data = torch.cat(samples)
        del samples

        self.pca_mean = data.mean(dim=0)
        data -= self.pca_mean
        covariance = (data.T @ data).double() / max(len(data) - 1, 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimension = min(self.dims, data.shape[1], len(data))
        self.dims = dimension
        eigenvalues = eigenvalues[-dimension:].flip(0).float()
        eigenvectors = eigenvectors[:, -dimension:].flip(1).float()
        floor = eigenvalues[0].clamp_min(1e-8) * 1e-4
        self.projection = eigenvectors * eigenvalues.clamp_min(floor).pow(-0.25)
        projected = data @ self.projection
        del data, covariance, eigenvalues, eigenvectors
        self._fit_mixture(projected, generator)
        del projected

        validation_indices = []
        training_indices = []
        for cls in range(len(self.classes)):
            indices = np.flatnonzero(encoded_labels == cls)
            rng.shuffle(indices)
            nv = max(1, int(round(0.1 * len(indices)))) if len(indices) > 1 else 0
            validation_indices.extend(indices[:nv])
            training_indices.extend(indices[nv:])
        validation_indices = np.asarray(validation_indices, dtype=np.int64)
        training_indices = np.asarray(training_indices, dtype=np.int64)
        rng.shuffle(validation_indices)
        rng.shuffle(training_indices)
        order = np.concatenate((validation_indices, training_indices))
        n_validation = len(validation_indices)
        targets = torch.as_tensor(
            encoded_labels[order], device=self.device, dtype=torch.long
        )

        probe = self._features(images[order[:1]])
        width = probe.shape[1]
        if self.device.type == "cuda":
            free_memory, total_memory = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, int(0.1 * total_memory))
            estimated = 4 * n * width + 16 * width * width + 1024**3
            if free_memory - reserve < estimated:
                raise RuntimeError(
                    "Insufficient free GPU memory while preserving the required reserve."
                )

        features = torch.empty((n, width), device=self.device)
        features[:1] = probe
        del probe
        for start in range(1, n, 48):
            stop = min(start + 48, n)
            features[start:stop] = self._features(images[order[start:stop]])

        self.feature_mean = features[n_validation:].mean(dim=0)
        features -= self.feature_mean
        target_matrix = torch.zeros(
            (n, len(self.classes)), device=self.device
        )
        target_matrix.scatter_(1, targets[:, None], 1.0)
        training = features[n_validation:]
        training_targets = target_matrix[n_validation:]
        prior = training_targets.mean(dim=0)
        gram = training.T @ training
        rhs = training.T @ (training_targets - prior)

        scale = max(len(training) / 36000.0, 0.02)
        if self.ridge is None:
            candidates = [
                0.5 * scale, 2.0 * scale, 8.0 * scale,
                0.1 * scale, 32.0 * scale,
            ]
        else:
            candidates = [max(float(self.ridge), 1e-6)]
        if n_validation == 0:
            candidates = candidates[:1]

        best_accuracy = -1.0
        best_loss = float("inf")
        best_regularization = candidates[0]
        for regularization in candidates:
            weights = self._solve(gram, rhs, regularization)
            if n_validation:
                scores = features[:n_validation] @ weights + prior
                accuracy = (
                    scores.argmax(dim=1) == targets[:n_validation]
                ).float().mean().item()
                loss = (
                    scores - target_matrix[:n_validation]
                ).square().mean().item()
            else:
                accuracy, loss = 0.0, 0.0
            if accuracy > best_accuracy or (
                accuracy == best_accuracy and loss < best_loss
            ):
                best_accuracy = accuracy
                best_loss = loss
                best_regularization = regularization
            del weights
            if time.monotonic() - self.started > 3500:
                break

        if n_validation:
            gram += features[:n_validation].T @ features[:n_validation]
        full_prior = target_matrix.mean(dim=0)
        shift = features.mean(dim=0)
        gram -= n * torch.outer(shift, shift)
        rhs = features.T @ target_matrix - n * shift[:, None] * full_prior[None]
        self.feature_mean += shift
        final_regularization = best_regularization * n / max(len(training), 1)
        self.weights = self._solve(gram, rhs, final_regularization)
        self.bias = full_prior - self.feature_mean @ self.weights
        self.selected_ridge = float(final_regularization)
        self.validation_accuracy = best_accuracy

        del features, training, training_targets, target_matrix, gram, rhs
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.fit_seconds = time.monotonic() - self.started
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant_label is not None:
            return np.full(len(images), self.constant_label, dtype=self.classes.dtype)

        if len(images) == 1:
            key = images.tobytes()
            if key in self.cache:
                result = self.cache[key]
                self.cache.move_to_end(key)
                return np.asarray([result], dtype=self.classes.dtype)
            features = self._features(images)
            index = (features @ self.weights + self.bias).argmax(dim=1).item()
            result = self.classes[index]
            self.cache[key] = result
            if len(self.cache) > 512:
                self.cache.popitem(last=False)
            return np.asarray([result], dtype=self.classes.dtype)

        predictions = []
        for start in range(0, len(images), 48):
            features = self._features(images[start:start + 48])
            indices = (features @ self.weights + self.bias).argmax(dim=1)
            predictions.append(indices.cpu().numpy())
        return self.classes[np.concatenate(predictions)]
