import numpy as np
import torch
import time
from collections import OrderedDict


class Classifier:
    def __init__(self, components=40, dims=24, ridge=None):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = ridge
        self._cache = OrderedDict()

    def _images(self, images):
        return (
            torch.as_tensor(
                np.ascontiguousarray(images), device=self.device
            )
            .permute(0, 3, 1, 2)
            .float()
            .mul_(1.0 / 255.0)
        )

    def _local(self, rgb):
        gray = (
            0.299 * rgb[:, 0]
            + 0.587 * rgb[:, 1]
            + 0.114 * rgb[:, 2]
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
        angle = torch.remainder(torch.atan2(dy, dx), np.pi) * (8.0 / np.pi)
        distance = torch.abs(angle[:, None] - self._orientation_bins)
        distance = torch.minimum(distance, 8.0 - distance)
        hog = (1.0 - distance).clamp_min_(0.0) * magnitude[:, None]
        pixels = torch.cat((hog, rgb), dim=1)

        descriptors = []
        for cell_size in (2, 3):
            cells = (
                pixels.unfold(2, cell_size, cell_size)
                .unfold(3, cell_size, cell_size)
                .mean(dim=(-1, -2))
            )
            blocks = cells.unfold(2, 4, 1).unfold(3, 4, 1)
            blocks = (
                blocks.permute(0, 2, 3, 1, 4, 5)
                .reshape(rgb.shape[0], -1, 11, 16)
            )
            h = blocks[:, :, :8].flatten(2)
            h = torch.sqrt(
                h / h.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            )

            color = blocks[:, :, 8:]
            color_mean = color.mean(dim=-1, keepdim=True)
            centered = (color - color_mean).flatten(2)
            color_norm = torch.sqrt(
                centered.square().sum(dim=-1, keepdim=True) + 0.02
            )
            centered = 0.65 * centered / color_norm
            means = 0.7 * (color_mean.squeeze(-1) - 0.5)
            contrast = 0.3 * torch.log1p(5.0 * color_norm)
            descriptors.append(torch.cat((h, centered, means, contrast), dim=-1))

        return torch.cat(descriptors, dim=1)

    def _make_regions(self):
        pieces = []
        for cell_size in (2, 3):
            side = 32 // cell_size - 3
            coordinates = (
                torch.arange(side, device=self.device, dtype=torch.float32)
                + 2.0
            ) * (cell_size / 32.0)
            yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
            x_right = (2.0 * xx - 0.5).clamp(0.0, 1.0)
            y_bottom = (2.0 * yy - 0.5).clamp(0.0, 1.0)
            regions = torch.stack(
                (
                    torch.ones_like(xx),
                    (1.0 - x_right) * (1.0 - y_bottom),
                    x_right * (1.0 - y_bottom),
                    (1.0 - x_right) * y_bottom,
                    x_right * y_bottom,
                ),
                dim=0,
            )
            pieces.append(regions.flatten(1) / float(side * side))
        regions = torch.cat(pieces, dim=1)
        self._regions = regions / regions.sum(dim=1, keepdim=True)

    def _project(self, local):
        z = (local - self._pca_mean) @ self._pca_projection
        return z.clamp_(-7.0, 7.0)

    def _posterior(self, z):
        logits = (
            z @ self._mean_precision.T
            - 0.5 * z.square() @ self._precision.T
            + self._log_constant
        )
        return torch.softmax(logits, dim=-1)

    def _set_gmm(self, means, variances, mixture_weights):
        self._means = means
        self._variances = variances
        self._mixture_weights = mixture_weights
        self._precision = variances.reciprocal()
        self._mean_precision = means * self._precision
        self._log_constant = (
            mixture_weights.log()
            - 0.5 * variances.log().sum(dim=1)
            - 0.5 * (means.square() * self._precision).sum(dim=1)
        )

    def _fit_gmm(self, z, rng):
        count, dimensions = z.shape
        k = self._k
        subset_indices = rng.choice(count, min(count, 24000), replace=False)
        small = z[torch.as_tensor(subset_indices, device=self.device)]
        means = torch.empty((k, dimensions), device=self.device)
        means[0] = small[int(rng.integers(len(small)))]
        distances = (small - means[0]).square().sum(dim=1)

        for j in range(1, k):
            probabilities = distances / distances.sum().clamp_min(1e-12)
            index = torch.multinomial(
                probabilities, 1, generator=self._generator
            )
            means[j] = small[index[0]]
            distances = torch.minimum(
                distances, (small - means[j]).square().sum(dim=1)
            )

        for _ in range(14):
            distances = (
                small.square().sum(dim=1, keepdim=True)
                - 2.0 * small @ means.T
                + means.square().sum(dim=1)[None]
            )
            assignments = distances.argmin(dim=1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignments, small)
            occupied = counts > 0
            means[occupied] = sums[occupied] / counts[occupied, None]

        variance_floor = 0.025 * z.var(dim=0, unbiased=False).clamp_min(0.1)
        variances = z.var(dim=0, unbiased=False)[None].expand(k, -1).clone()
        mixture_weights = torch.full(
            (k,), 1.0 / k, device=self.device
        )
        self._set_gmm(means, variances, mixture_weights)

        previous_likelihood = None
        for iteration in range(35):
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, dimensions), device=self.device)
            square_sums = torch.zeros_like(sums)
            likelihood = torch.zeros((), device=self.device)

            for start in range(0, count, 16384):
                batch = z[start:start + 16384]
                logits = (
                    batch @ self._mean_precision.T
                    - 0.5 * batch.square() @ self._precision.T
                    + self._log_constant
                )
                likelihood += torch.logsumexp(logits, dim=1).sum()
                q = torch.softmax(logits, dim=1)
                counts += q.sum(dim=0)
                sums += q.T @ batch
                square_sums += q.T @ batch.square()

            safe_counts = counts.clamp_min(1e-5)
            updated_means = sums / safe_counts[:, None]
            updated_variances = (
                square_sums / safe_counts[:, None] - updated_means.square()
            )
            updated_variances = torch.maximum(
                updated_variances, variance_floor[None]
            )
            occupied = counts > 1.0
            means = torch.where(occupied[:, None], updated_means, self._means)
            variances = torch.where(
                occupied[:, None], updated_variances, self._variances
            )
            mixture_weights = counts.clamp_min(1.0)
            mixture_weights /= mixture_weights.sum()
            self._set_gmm(means, variances, mixture_weights)

            current_likelihood = float(likelihood.item()) / count
            if (
                iteration >= 12
                and previous_likelihood is not None
                and abs(current_likelihood - previous_likelihood) < 1e-4
            ):
                break
            previous_likelihood = current_likelihood

        self._inverse_first_scale = (
            self._variances.sqrt()
            * self._mixture_weights.sqrt()[:, None]
        ).reciprocal()
        self._inverse_second_scale = (
            self._variances
            * (2.0 * self._mixture_weights).sqrt()[:, None]
        ).reciprocal()

    def _encode_rgb(self, rgb):
        z = self._project(self._local(rgb))
        q = self._posterior(z)
        weighted_q = (
            q.transpose(1, 2)[:, None]
            * self._regions[None, :, None, :]
        )
        mass = weighted_q.sum(dim=-1)
        first_moment = torch.matmul(weighted_q, z[:, None])
        second_moment = torch.matmul(weighted_q, z.square()[:, None])

        means = self._means[None, None]
        first = (
            first_moment - mass[..., None] * means
        ) * self._inverse_first_scale[None, None]
        second = (
            second_moment
            - 2.0 * means * first_moment
            + mass[..., None]
            * (means.square() - self._variances[None, None])
        ) * self._inverse_second_scale[None, None]

        fisher = torch.cat((first, second), dim=-1).flatten(2)
        fisher = fisher.sign() * fisher.abs().clamp_min(1e-12).sqrt()
        fisher /= fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fisher = fisher.flatten(1)
        fisher /= fisher.norm(dim=1, keepdim=True).clamp_min(1e-8)

        color_parts = []
        for side in (2, 4, 8):
            block = 32 // side
            pooled = (
                rgb.reshape(len(rgb), 3, side, block, side, block)
                .mean(dim=(3, 5))
                .flatten(1)
            )
            color_parts.append((pooled - 0.5) / side)
        color = torch.cat(color_parts, dim=1)
        color /= color.norm(dim=1, keepdim=True).clamp_min(0.15)

        bias = torch.ones((len(rgb), 1), device=self.device)
        return torch.cat((fisher, 0.45 * color, 0.2 * bias), dim=1)

    def _accumulate(self, features, labels, indices, gram, rhs):
        for start in range(0, len(indices), 1536):
            selected = indices[start:start + 1536]
            f = features.index_select(0, selected)
            targets = labels.index_select(0, selected)
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, targets)

    def _solve(self, gram, rhs, regularization):
        matrix = gram.to(torch.float64)
        matrix.add_(matrix.T.clone()).mul_(0.5)
        matrix.diagonal().add_(regularization)
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            raise RuntimeError(
                "Ridge covariance factorization failed; increase ridge."
            )
        del matrix
        solution = torch.cholesky_solve(rhs.to(torch.float64), factor)
        return solution.float()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True

        rng = np.random.default_rng(seed)
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(int(seed))
        self.classes, encoded_labels = np.unique(
            np.asarray(y_train), return_inverse=True
        )
        n = len(encoded_labels)
        if n == 0:
            raise ValueError("Training data must not be empty.")
        if len(X_train) != n:
            raise ValueError("Images and labels must have equal lengths.")

        self._cache.clear()
        self._constant_label = (
            self.classes[0] if len(self.classes) == 1 else None
        )
        if self._constant_label is not None:
            return self

        self._orientation_bins = torch.arange(
            8, device=self.device, dtype=torch.float32
        ).reshape(1, 8, 1, 1)
        self._make_regions()
        self._k = self.components
        target_dims = self.dims
        if self.device.type == "cpu":
            self._k = min(self._k, 24)
            target_dims = min(target_dims, 20)

        sampled_images = rng.choice(n, min(n, 2400), replace=False)
        local_samples = []
        for start in range(0, len(sampled_images), 64):
            rgb = self._images(X_train[sampled_images[start:start + 64]])
            local = self._local(rgb)
            selection = torch.randint(
                local.shape[1],
                (len(rgb), 64),
                generator=self._generator,
                device=self.device,
            )
            chosen = local.gather(
                1, selection[..., None].expand(-1, -1, local.shape[-1])
            )
            local_samples.append(chosen.reshape(-1, local.shape[-1]))
        local = torch.cat(local_samples, dim=0)
        del local_samples

        self._pca_mean = local.mean(dim=0)
        centered = local - self._pca_mean
        covariance = (
            centered.double().T @ centered.double()
        ) / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(target_dims, local.shape[1], len(local) - 1)
        eigenvalues = eigenvalues[-dimensions:].flip(0).float()
        eigenvectors = eigenvectors[:, -dimensions:].flip(1).float()
        floor = max(float(eigenvalues[0].item()) * 0.002, 1e-7)
        self._pca_projection = eigenvectors / (
            eigenvalues.clamp_min(floor).sqrt()[None]
        )
        z = self._project(local)
        del local, centered, covariance, eigenvalues, eigenvectors
        self._k = min(self._k, len(z))
        self._fit_gmm(z, rng)
        del z

        validation_parts = []
        if n >= 100:
            for class_index in range(len(self.classes)):
                members = np.flatnonzero(encoded_labels == class_index)
                rng.shuffle(members)
                amount = min(max(1, len(members) // 10), len(members) - 1)
                if amount > 0:
                    validation_parts.append(members[:amount])
        validation_np = (
            np.concatenate(validation_parts)
            if validation_parts else np.empty(0, dtype=np.int64)
        )
        train_mask = np.ones(n, dtype=bool)
        train_mask[validation_np] = False
        train_np = np.flatnonzero(train_mask)

        views = 2
        probe = self._encode_rgb(self._images(X_train[:1]))
        feature_dim = probe.shape[1]
        features = torch.empty(
            (views * n, feature_dim),
            device=self.device,
            dtype=torch.float32,
        )
        del probe
        for start in range(0, n, 96):
            end = min(start + 96, n)
            rgb = self._images(X_train[start:end])
            features[start:end] = self._encode_rgb(rgb)
            features[n + start:n + end] = self._encode_rgb(rgb.flip(-1))

        label_indices = torch.as_tensor(
            encoded_labels, device=self.device, dtype=torch.long
        )
        base_targets = torch.zeros(
            (n, len(self.classes)), device=self.device
        )
        base_targets.scatter_(1, label_indices[:, None], 1.0)
        targets = base_targets.repeat(views, 1)
        train_indices = torch.as_tensor(
            np.concatenate((train_np, train_np + n)),
            device=self.device,
            dtype=torch.long,
        )
        validation_indices = torch.as_tensor(
            validation_np, device=self.device, dtype=torch.long
        )

        gram = torch.zeros(
            (feature_dim, feature_dim), device=self.device
        )
        rhs = torch.zeros(
            (feature_dim, len(self.classes)), device=self.device
        )
        self._accumulate(features, targets, train_indices, gram, rhs)

        if self.ridge is not None:
            regularizations = [float(self.ridge)]
        else:
            regularizations = [0.03, 0.3, 3.0, 30.0]
        if any(value <= 0 for value in regularizations):
            raise ValueError("Ridge regularization must be positive.")

        best_accuracy = -1.0
        best_regularization = regularizations[0]
        if len(validation_np):
            validation_features = 0.5 * (
                features.index_select(0, validation_indices)
                + features.index_select(0, validation_indices + n)
            )
            validation_labels = label_indices.index_select(
                0, validation_indices
            )
            for regularization in regularizations:
                weights = self._solve(gram, rhs, regularization)
                predictions = (validation_features @ weights).argmax(dim=1)
                accuracy = float(
                    (predictions == validation_labels).float().mean().item()
                )
                if accuracy >= best_accuracy:
                    best_accuracy = accuracy
                    best_regularization = regularization
                del weights
                if time.monotonic() - started > 3150:
                    break
            del validation_features, validation_labels

            heldout_indices = torch.cat(
                (validation_indices, validation_indices + n)
            )
            self._accumulate(features, targets, heldout_indices, gram, rhs)

        self.selected_ridge_ = best_regularization
        self.validation_accuracy_ = (
            best_accuracy if len(validation_np) else None
        )
        self._weights = self._solve(gram, rhs, best_regularization)
        del features, targets, gram, rhs, base_targets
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
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self._constant_label is not None:
            return np.full(
                len(images), self._constant_label, dtype=self.classes.dtype
            )

        if len(images) == 1:
            key = images[0].tobytes()
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return np.asarray([cached], dtype=self.classes.dtype)
            rgb = self._images(images)
            paired = torch.cat((rgb, rgb.flip(-1)), dim=0)
            features = self._encode_rgb(paired)
            scores = (features @ self._weights).mean(dim=0)
            label = self.classes[int(scores.argmax().item())]
            self._cache[key] = label
            if len(self._cache) > 2048:
                self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 64):
            end = min(start + 64, len(images))
            rgb = self._images(images[start:end])
            scores = self._encode_rgb(rgb) @ self._weights
            scores += self._encode_rgb(rgb.flip(-1)) @ self._weights
            indices = scores.argmax(dim=1).cpu().numpy()
            result[start:end] = self.classes[indices]
        return result
