import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=24, dictionary_size=1024):
        self.components = int(components)
        self.dims = int(dims)
        self.dictionary_size = int(dictionary_size)

    def _images(self, images):
        a = np.asarray(images)
        if a.ndim != 4 or a.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")
        return (
            torch.as_tensor(np.ascontiguousarray(a), device=self.device)
            .permute(0, 3, 1, 2)
            .to(torch.float32)
            .div_(255.0)
        )

    @staticmethod
    def _normalize(x):
        return x / x.square().sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()

    def _power_normalize(self, x):
        return self._normalize(x.sign() * x.abs().sqrt())

    @staticmethod
    def _cells(x):
        a = 0.25 * (
            x[:, :, :-1, :-1]
            + x[:, :, 1:, :-1]
            + x[:, :, :-1, 1:]
            + x[:, :, 1:, 1:]
        )
        a = a.unfold(2, 5, 1).unfold(3, 5, 1)
        a = a[..., ::2, ::2]
        return a.permute(0, 2, 3, 4, 5, 1).reshape(x.shape[0], 729, -1)

    def _locals(self, x):
        b = x.shape[0]
        raw = (
            x.unfold(2, 6, 1)
            .unfold(3, 6, 1)
            .permute(0, 2, 3, 1, 4, 5)
            .reshape(b, 729, 108)
        )
        raw = raw - raw.mean(dim=-1, keepdim=True)
        raw = raw / (raw.square().mean(dim=-1, keepdim=True) + 0.0015).sqrt()

        gray = x.mean(dim=1)
        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
        gx[:, :, 1:-1] = 0.5 * (gray[:, :, 2:] - gray[:, :, :-2])
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1, :] = 0.5 * (gray[:, 2:, :] - gray[:, :-2, :])
        gy[:, 0, :] = gray[:, 1, :] - gray[:, 0, :]
        gy[:, -1, :] = gray[:, -1, :] - gray[:, -2, :]

        magnitude = (gx.square() + gy.square()).sqrt()
        angle = torch.remainder(torch.atan2(gy, gx) * (8.0 / math.pi), 8.0)
        lower = angle.floor().long()
        fraction = angle - lower
        lower = lower.remainder(8)
        hist = torch.zeros(
            (b, 8, 32, 32), dtype=torch.float32, device=self.device
        )
        hist.scatter_add_(
            1, lower[:, None], (magnitude * (1.0 - fraction))[:, None]
        )
        hist.scatter_add_(
            1, ((lower + 1) % 8)[:, None], (magnitude * fraction)[:, None]
        )
        hog = self._normalize(self._cells(hist))
        hog = self._normalize(hog.clamp_max(0.2))
        colors = 0.4 * (self._cells(x) - 0.5)
        descriptor = torch.cat((hog, colors), dim=-1)
        return raw, descriptor

    def _kmeans(self, data, count, iterations):
        n = data.shape[0]
        count = min(count, n)
        ids = torch.randperm(n, device=self.device, generator=self.generator)[:count]
        centers = data[ids].clone()
        chunk = 4096

        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(count, device=self.device)
            norms = centers.square().sum(dim=1)
            for start in range(0, n, chunk):
                z = data[start:start + chunk]
                distances = norms[None, :] - 2.0 * (z @ centers.T)
                assignments = distances.argmin(dim=1)
                sums.index_add_(0, assignments, z)
                counts.index_add_(
                    0, assignments, torch.ones(z.shape[0], device=self.device)
                )
            updated = sums / counts.clamp_min(1.0)[:, None]
            empty = counts == 0
            replacements = torch.randint(
                n, (count,), device=self.device, generator=self.generator
            )
            centers = torch.where(empty[:, None], data[replacements], updated)
        return centers

    def _fit_gmm(self, data):
        means = self._kmeans(data, self.components, 12)
        k = means.shape[0]
        variance = data.var(dim=0, unbiased=False).clamp_min(0.05)
        variances = variance[None, :].expand(k, -1).clone()
        weights = torch.full((k,), 1.0 / k, device=self.device)
        n = data.shape[0]

        for _ in range(28):
            inverse = variances.reciprocal()
            linear = means * inverse
            constant = (
                weights.clamp_min(1e-12).log()
                - 0.5 * (variances.log() + means.square() * inverse).sum(dim=1)
            )
            mass = torch.zeros(k, device=self.device)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)

            for start in range(0, n, 8192):
                z = data[start:start + 8192]
                z2 = z.square()
                logp = z @ linear.T - 0.5 * (z2 @ inverse.T) + constant
                q = torch.softmax(logp, dim=1)
                mass += q.sum(dim=0)
                first.addmm_(q.T, z)
                second.addmm_(q.T, z2)

            denominator = mass.clamp_min(1e-6)[:, None]
            new_means = first / denominator
            new_variances = (second / denominator - new_means.square()).clamp_min(0.04)
            live = mass > 1.0
            means = torch.where(live[:, None], new_means, means)
            variances = torch.where(live[:, None], new_variances, variances)
            weights = (mass / n).clamp_min(1e-4)
            weights /= weights.sum()

        self.gmm_means = means
        self.gmm_variances = variances
        self.gmm_inverse = variances.reciprocal()
        self.gmm_invstd = variances.rsqrt()
        self.gmm_linear = means * self.gmm_inverse
        self.gmm_constant = (
            weights.log()
            - 0.5 * (variances.log() + means.square() * self.gmm_inverse).sum(dim=1)
        )
        self.gmm_first_scale = weights.rsqrt()[None, :, None]
        self.gmm_second_scale = (2.0 * weights).rsqrt()[None, :, None]

    def _encode(self, x):
        b = x.shape[0]
        raw, descriptor = self._locals(x)

        whitened = (raw.reshape(-1, 108) - self.raw_mean) @ self.zca
        distances = (
            whitened.square().sum(dim=1, keepdim=True)
            + self.dictionary_norms[None, :]
            - 2.0 * (whitened @ self.dictionary.T)
        ).clamp_min_(0.0).sqrt_()
        activations = (
            distances.mean(dim=1, keepdim=True) - distances
        ).clamp_min_(0.0)
        activations = activations.reshape(b, 729, -1)
        pooled = torch.einsum("bpk,pr->brk", activations, self.regions[:, 1:])
        triangle = self._normalize(
            self._power_normalize(pooled).reshape(b, -1)
        )
        del raw, whitened, distances, activations, pooled

        z = descriptor.reshape(-1, descriptor.shape[-1]) - self.desc_mean
        z = z @ self.desc_projection
        logp = (
            z @ self.gmm_linear.T
            - 0.5 * (z.square() @ self.gmm_inverse.T)
            + self.gmm_constant
        )
        q = torch.softmax(logp, dim=1).reshape(b, 729, -1)
        z = z.reshape(b, 729, -1)
        z2 = z.square()
        means = self.gmm_means[None]
        variances = self.gmm_variances[None]
        fisher_parts = []

        for region in range(5):
            qr = q * self.regions[None, :, region, None]
            mass = qr.sum(dim=1)[:, :, None]
            first_moment = torch.bmm(qr.transpose(1, 2), z)
            second_moment = torch.bmm(qr.transpose(1, 2), z2)
            first = (
                (first_moment - mass * means)
                * self.gmm_invstd[None]
                * self.gmm_first_scale
            )
            second = (
                second_moment
                - 2.0 * means * first_moment
                + mass * (means.square() - variances)
            )
            second = second * self.gmm_inverse[None] * self.gmm_second_scale
            fv = torch.cat((first, second), dim=-1).reshape(b, -1)
            fisher_parts.append(self._power_normalize(fv))

        fisher = self._normalize(torch.cat(fisher_parts, dim=1))
        color = x.reshape(b, 3, 8, 4, 8, 4).mean(dim=(3, 5)).reshape(b, -1)
        color = (color - 0.5) * (2.0 / math.sqrt(192.0))
        return torch.cat((fisher, 1.2 * triangle, color), dim=1)

    @staticmethod
    def _ridge_solve(gram, rhs, ridge):
        matrix = gram.to(torch.float64)
        matrix = 0.5 * (matrix + matrix.T)
        matrix.diagonal().add_(float(ridge))
        factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs.to(torch.float64), factor).to(rhs.dtype)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            # TF32 rounding in Gram products and centering can destroy positive
            # definiteness at the smaller ridge values.
            torch.backends.cuda.matmul.allow_tf32 = False
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        X_train = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        if len(X_train) != len(labels) or len(labels) == 0:
            raise ValueError("Training images and labels must have matching nonzero lengths.")
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Labels must be integers.")
        self.classes, encoded_labels = np.unique(labels, return_inverse=True)
        n = len(labels)
        classes = len(self.classes)
        self.constant_label = self.classes[0] if classes == 1 else None
        if classes == 1:
            return self

        order = rng.permutation(n)
        validation_count = min(3000, n // 10) if n >= 100 else 0
        validation_indices = order[:validation_count]
        fitting_indices = order[validation_count:]

        sampled_images = fitting_indices[:min(2048, len(fitting_indices))]
        raw_samples = []
        descriptor_samples = []
        for start in range(0, len(sampled_images), 32):
            indices = sampled_images[start:start + 32]
            images = self._images(X_train[indices])
            raw, descriptor = self._locals(images)
            positions = torch.randint(
                729,
                (len(indices), 40),
                device=self.device,
                generator=self.generator,
            )
            rows = torch.arange(len(indices), device=self.device)[:, None]
            raw_samples.append(raw[rows, positions].reshape(-1, 108))
            descriptor_samples.append(
                descriptor[rows, positions].reshape(-1, descriptor.shape[-1])
            )
        raw_samples = torch.cat(raw_samples, dim=0)
        descriptor_samples = torch.cat(descriptor_samples, dim=0)
        del raw, descriptor, images

        self.raw_mean = raw_samples.mean(dim=0)
        centered = raw_samples - self.raw_mean
        covariance = centered.T @ centered / centered.shape[0]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.zca = (
            eigenvectors * (eigenvalues.clamp_min(0.0) + 0.05).rsqrt()[None, :]
        ) @ eigenvectors.T
        whitened = centered @ self.zca
        self.dictionary = self._kmeans(
            whitened, self.dictionary_size, 24
        )
        self.dictionary_norms = self.dictionary.square().sum(dim=1)
        del raw_samples, centered, whitened, covariance

        self.desc_mean = descriptor_samples.mean(dim=0)
        centered = descriptor_samples - self.desc_mean
        covariance = centered.T @ centered / centered.shape[0]
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, descriptor_samples.shape[1])
        selected_values = eigenvalues[-dimensions:].clamp_min(1e-7)
        self.desc_projection = (
            eigenvectors[:, -dimensions:]
            * (selected_values + 0.001).rsqrt()[None, :]
        )
        projected = centered @ self.desc_projection
        self._fit_gmm(projected)
        del descriptor_samples, centered, projected, covariance

        coordinates = torch.arange(27, device=self.device)
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        masks = torch.stack(
            (
                torch.ones_like(xx, dtype=torch.bool),
                (yy < 13) & (xx < 13),
                (yy < 13) & (xx >= 13),
                (yy >= 13) & (xx < 13),
                (yy >= 13) & (xx >= 13),
            ),
            dim=-1,
        ).reshape(729, 5).float()
        self.regions = masks / masks.sum(dim=0, keepdim=True)

        feature_count = (
            10 * self.gmm_means.shape[0] * dimensions
            + 4 * self.dictionary.shape[0]
            + 192
        )
        features = torch.empty(
            (2 * n, feature_count), dtype=torch.float32, device=self.device
        )
        batch_size = 24 if self.device.type == "cuda" else 8
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            images = self._images(X_train[start:stop])
            augmented = torch.cat((images, images.flip(dims=(3,))), dim=0)
            encoded = self._encode(augmented)
            count = stop - start
            features[start:stop] = encoded[:count]
            features[n + start:n + stop] = encoded[count:]
        del images, augmented, encoded

        y = torch.as_tensor(encoded_labels, device=self.device, dtype=torch.long)
        targets = torch.eye(classes, device=self.device)[y].repeat(2, 1)
        feature_sum = features.sum(dim=0)
        target_sum = targets.sum(dim=0)
        rhs_all = features.T @ targets
        gram_all = torch.zeros(
            (feature_count, feature_count), device=self.device
        )
        for start in range(0, 2 * n, 2048):
            block = features[start:start + 2048]
            gram_all.addmm_(block.T, block)

        chosen_ridge = 2.0
        self.validation_accuracy_ = None
        if validation_count:
            vi = torch.as_tensor(
                validation_indices, device=self.device, dtype=torch.long
            )
            heldout = torch.cat((features[vi], features[n + vi]), dim=0)
            heldout_targets = torch.cat((targets[vi], targets[n + vi]), dim=0)
            train_count = 2 * (n - validation_count)
            train_mean = (feature_sum - heldout.sum(dim=0)) / train_count
            target_mean = (target_sum - heldout_targets.sum(dim=0)) / train_count

            gram = gram_all - heldout.T @ heldout
            gram.addmm_(
                train_mean[:, None],
                train_mean[None, :],
                beta=1.0,
                alpha=-float(train_count),
            )
            rhs = rhs_all - heldout.T @ heldout_targets
            rhs -= train_count * train_mean[:, None] * target_mean[None, :]
            validation_features = (
                0.5 * (heldout[:validation_count] + heldout[validation_count:])
                - train_mean
            )
            validation_labels = y[vi]
            best_accuracy = -1.0
            best_loss = float("inf")

            for ridge in (0.25, 1.0, 4.0, 16.0, 64.0):
                if time.monotonic() - started > 3450 and best_accuracy >= 0:
                    break
                coefficients = self._ridge_solve(gram, rhs, ridge)
                scores = validation_features @ coefficients + target_mean
                accuracy = (
                    (scores.argmax(dim=1) == validation_labels).float().mean().item()
                )
                loss = (
                    scores - heldout_targets[:validation_count]
                ).square().mean().item()
                if accuracy > best_accuracy or (
                    accuracy == best_accuracy and loss < best_loss
                ):
                    best_accuracy = accuracy
                    best_loss = loss
                    chosen_ridge = ridge
            self.validation_accuracy_ = best_accuracy
            chosen_ridge *= n / (n - validation_count)
            del heldout, heldout_targets, gram, rhs, validation_features
            del coefficients, scores

        mean = feature_sum / (2 * n)
        target_mean = target_sum / (2 * n)
        gram_all.addmm_(
            mean[:, None],
            mean[None, :],
            beta=1.0,
            alpha=-float(2 * n),
        )
        rhs_all -= (2 * n) * mean[:, None] * target_mean[None, :]
        self.weights = self._ridge_solve(gram_all, rhs_all, chosen_ridge)
        self.intercept = target_mean - mean @ self.weights
        self.ridge_ = chosen_ridge
        del features, targets, gram_all, rhs_all, block

        self.predict(X_train[:1])
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim != 4 or X.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant_label is not None:
            return np.full(n, self.constant_label, dtype=self.classes.dtype)

        predictions = []
        batch_size = 24 if self.device.type == "cuda" else 8
        for start in range(0, n, batch_size):
            images = self._images(X[start:start + batch_size])
            count = images.shape[0]
            augmented = torch.cat((images, images.flip(dims=(3,))), dim=0)
            features = self._encode(augmented)
            scores = features @ self.weights
            scores = 0.5 * (scores[:count] + scores[count:]) + self.intercept
            predictions.append(scores.argmax(dim=1).cpu().numpy())
        return self.classes[np.concatenate(predictions)]
