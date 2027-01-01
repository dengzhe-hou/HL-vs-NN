import time
import math
import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=32, ridge=3.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _images(self, images):
        if isinstance(images, torch.Tensor):
            x = images.to(device=self.device, dtype=torch.float32)
        else:
            x = torch.as_tensor(
                np.ascontiguousarray(images),
                device=self.device,
                dtype=torch.float32,
            )
        return x / 255.0

    def _cells(self, x, size):
        b, h, w, c = x.shape
        return x.reshape(
            b, h // size, size, w // size, size, c
        ).mean(dim=(2, 4))

    def _descriptors(self, rgb):
        gray = (
            rgb[..., 0] * 0.299
            + rgb[..., 1] * 0.587
            + rgb[..., 2] * 0.114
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
        index = lower.to(torch.int64).remainder(8)
        histogram = torch.zeros(
            (*gray.shape, 8), dtype=rgb.dtype, device=self.device
        )
        histogram.scatter_add_(
            -1, index.unsqueeze(-1),
            (magnitude * (1.0 - fraction)).unsqueeze(-1),
        )
        histogram.scatter_add_(
            -1, ((index + 1) % 8).unsqueeze(-1),
            (magnitude * fraction).unsqueeze(-1),
        )

        pixels = torch.cat((histogram, rgb), dim=-1)
        descriptors = []
        for size in (2, 4):
            cells = self._cells(pixels, size)
            blocks = cells.unfold(1, 4, 1).unfold(2, 4, 1)
            blocks = blocks.permute(0, 1, 2, 4, 5, 3)
            blocks = blocks.reshape(rgb.shape[0], -1, 16, 11)

            hog = blocks[..., :8].reshape(rgb.shape[0], -1, 128)
            hog = hog / torch.sqrt(
                hog.square().sum(-1, keepdim=True) + 1e-10
            )
            hog = hog.clamp(max=0.2)
            hog = torch.sqrt(
                hog / (hog.sum(-1, keepdim=True) + 1e-10)
            )

            colors = blocks[..., 8:]
            mean = colors.mean(dim=2, keepdim=True)
            centered = colors - mean
            deviation = torch.sqrt(
                centered.square().mean(dim=2) + 1e-6
            )
            descriptors.append(torch.cat((
                hog,
                centered.flatten(2) * 0.6,
                (mean.squeeze(2) - 0.5) * 0.8,
                deviation * 0.6,
            ), dim=-1))

        return torch.cat(descriptors, dim=1)

    def _make_regions(self):
        positions = []
        for size in (2, 4):
            n = 32 // size - 3
            axis = (
                torch.arange(n, device=self.device, dtype=torch.float32)
                + 2.0
            ) * size
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            positions.append(torch.stack((yy.flatten(), xx.flatten()), dim=1))
        positions = torch.cat(positions, dim=0)
        y, x = positions[:, 0], positions[:, 1]
        masks = [torch.ones_like(x)]
        for bottom in (False, True):
            for right in (False, True):
                ym = y >= 16 if bottom else y < 16
                xm = x >= 16 if right else x < 16
                masks.append((ym & xm).float())
        masks = torch.stack(masks)
        self.regions = masks / masks.sum(dim=1, keepdim=True)

    def _posterior(self, x):
        logits = (
            x @ self.gmm_linear.T
            - 0.5 * (x.square() @ self.gmm_precision.T)
            + self.gmm_constant
        )
        return torch.softmax(logits, dim=-1)

    def _update_gmm_constants(self):
        self.gmm_precision = self.variances.reciprocal()
        self.gmm_linear = self.means * self.gmm_precision
        self.gmm_constant = (
            self.mixture_weights.log()
            - 0.5 * self.variances.log().sum(dim=1)
            - 0.5 * (self.means.square() * self.gmm_precision).sum(dim=1)
        )

    def _fit_dictionary(self, local, generator):
        self.pca_mean = local.mean(dim=0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(1, local.shape[0] - 1)
        values, vectors = torch.linalg.eigh(covariance)
        d = min(self.dims, local.shape[1], local.shape[0] - 1)
        values = values[-d:].flip(0)
        vectors = vectors[:, -d:].flip(1)
        floor = values[0] * 0.015
        self.projection = vectors / torch.sqrt(values.clamp_min(floor))
        x = centered @ self.projection
        n, d = x.shape
        k = min(self.components, n)
        self.actual_components = k
        self.actual_dims = d

        subset = x[
            torch.randperm(n, generator=generator, device=self.device)[:24000]
        ]
        centers = [subset[0]]
        nearest = (subset - centers[0]).square().sum(dim=1)
        for _ in range(1, k):
            probabilities = nearest.clamp_min(1e-12)
            selected = torch.multinomial(
                probabilities, 1, generator=generator
            )[0]
            center = subset[selected]
            centers.append(center)
            nearest = torch.minimum(
                nearest, (subset - center).square().sum(dim=1)
            )
        means = torch.stack(centers)

        for _ in range(18):
            distances = (
                x.square().sum(dim=1, keepdim=True)
                + means.square().sum(dim=1).unsqueeze(0)
                - 2.0 * x @ means.T
            )
            assignments = distances.argmin(dim=1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignments, x)
            updated = sums / counts.clamp_min(1).unsqueeze(1)
            means = torch.where((counts > 0).unsqueeze(1), updated, means)

        self.means = means
        self.variances = torch.ones_like(means)
        self.mixture_weights = torch.full(
            (k,), 1.0 / k, device=self.device
        )
        previous = None
        for iteration in range(35):
            self._update_gmm_constants()
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(means)
            squares = torch.zeros_like(means)
            likelihood = torch.zeros((), device=self.device)
            for start in range(0, n, 16384):
                z = x[start:start + 16384]
                logits = (
                    z @ self.gmm_linear.T
                    - 0.5 * z.square() @ self.gmm_precision.T
                    + self.gmm_constant
                )
                q = torch.softmax(logits, dim=1)
                counts += q.sum(dim=0)
                sums.addmm_(q.T, z)
                squares.addmm_(q.T, z.square())
                likelihood += torch.logsumexp(logits, dim=1).sum()

            safe_counts = counts.clamp_min(1e-6)
            new_means = sums / safe_counts[:, None]
            new_variances = (
                squares / safe_counts[:, None] - new_means.square()
            ).clamp_min(0.04)
            live = counts > 1.0
            self.means = torch.where(
                live[:, None], new_means, self.means
            )
            self.variances = torch.where(
                live[:, None], new_variances, self.variances
            )
            self.mixture_weights = counts.clamp_min(1.0)
            self.mixture_weights /= self.mixture_weights.sum()
            current = float(likelihood.item()) / n
            if (
                iteration >= 12
                and previous is not None
                and abs(current - previous) < 2e-4
            ):
                break
            previous = current

        self._update_gmm_constants()
        self.inverse_std = torch.rsqrt(self.variances)
        self.inverse_weight = torch.rsqrt(self.mixture_weights)

    def _color_features(self, rgb):
        output = []
        for size in (32, 16, 8, 4):
            mean = self._cells(rgb, size)
            second = self._cells(rgb.square(), size)
            std = torch.sqrt((second - mean.square()).clamp_min(0) + 1e-6)
            output.append(torch.cat((
                (mean - 0.5) * 2.0,
                (std - 0.15) * 2.0,
            ), dim=-1).flatten(1))
        color = torch.cat(output, dim=1)
        return color * (0.8 / math.sqrt(color.shape[1]))

    def _features(self, rgb):
        descriptors = self._descriptors(rgb)
        x = (descriptors - self.pca_mean) @ self.projection
        q = self._posterior(x)
        b, p, d = x.shape
        weighted_q = (
            q[:, None, :, :] * self.regions[None, :, :, None]
        ).transpose(-1, -2)

        moments = torch.cat((
            x,
            x.square(),
            torch.ones((b, p, 1), device=self.device),
        ), dim=-1)
        statistics = weighted_q @ moments[:, None, :, :]
        first_moment = statistics[..., :d]
        second_moment = statistics[..., d:2 * d]
        occupancy = statistics[..., -1:]

        first = (
            first_moment - occupancy * self.means
        ) * self.inverse_std
        second = (
            second_moment
            - 2.0 * first_moment * self.means
            + occupancy * self.means.square()
        ) * self.gmm_precision - occupancy

        first = first * self.inverse_weight[None, None, :, None]
        second = second * (
            self.inverse_weight[None, None, :, None] / math.sqrt(2.0)
        )
        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = fv.sign() * torch.sqrt(fv.abs() + 1e-12)
        fv = fv / torch.sqrt(
            fv.square().sum(dim=-1, keepdim=True) + 1e-12
        )
        fv = fv.flatten(1) / math.sqrt(self.regions.shape[0])
        return torch.cat((fv, self._color_features(rgb)), dim=1)

    def _ridge_solution(self, gram, rhs, regularization):
        matrix = gram.clone()
        matrix.diagonal().add_(regularization)
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            matrix.diagonal().add_(max(regularization, 1e-2) * 10.0)
            factor = torch.linalg.cholesky(matrix)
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

        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))

        y = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(y, return_inverse=True)
        n = len(y)
        if n == 0:
            raise ValueError("Training data must not be empty.")
        if len(X_train) != n:
            raise ValueError("Training images and labels must have equal lengths.")
        if len(self.classes) == 1:
            self.constant_class = self.classes[0]
            return self
        self.constant_class = None

        sample_indices = rng.permutation(n)[:min(2048, n)]
        local_samples = []
        for start in range(0, len(sample_indices), 64):
            indices = sample_indices[start:start + 64]
            rgb = self._images(X_train[indices])
            descriptors = self._descriptors(rgb)
            count = min(48, descriptors.shape[1])
            selected = torch.randint(
                descriptors.shape[1],
                (descriptors.shape[0], count),
                generator=generator,
                device=self.device,
            )
            rows = torch.arange(
                descriptors.shape[0], device=self.device
            )[:, None]
            local_samples.append(descriptors[rows, selected].reshape(
                -1, descriptors.shape[-1]
            ))
        local = torch.cat(local_samples, dim=0)
        del local_samples
        self._fit_dictionary(local, generator)
        del local
        self._make_regions()

        feature_dim = (
            5 * 2 * self.actual_components * self.actual_dims + 510
        )
        features = torch.empty(
            (2 * n, feature_dim),
            device=self.device,
            dtype=torch.float32,
        )

        batch_size = 96 if self.device.type == "cuda" else 32
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            rgb = self._images(X_train[start:end])
            augmented = torch.cat((rgb, rgb.flip(2)), dim=0)
            batch_features = self._features(augmented)
            count = end - start
            features[2 * start:2 * end:2] = batch_features[:count]
            features[2 * start + 1:2 * end:2] = batch_features[count:]

        labels = torch.as_tensor(
            encoded, dtype=torch.int64, device=self.device
        )
        repeated_labels = labels.repeat_interleave(2)
        targets = torch.zeros(
            (2 * n, len(self.classes)), device=self.device
        )
        targets.scatter_(1, repeated_labels[:, None], 1.0)

        gram = features.T @ features
        rhs = features.T @ targets
        feature_sum = features.sum(dim=0)
        target_sum = targets.sum(dim=0)
        total = 2 * n

        chosen_ridge = max(self.ridge, 1e-5)
        if n >= 500 and time.monotonic() - started < 3000:
            validation_indices = []
            for category in range(len(self.classes)):
                indices = np.flatnonzero(encoded == category)
                indices = rng.permutation(indices)
                count = min(
                    max(1, int(round(len(indices) * 0.1))),
                    max(0, len(indices) - 1),
                )
                validation_indices.extend(indices[:count].tolist())
            validation_indices = np.asarray(
                validation_indices, dtype=np.int64
            )
            if len(validation_indices):
                vi = torch.as_tensor(
                    validation_indices, device=self.device
                )
                vr = torch.stack((2 * vi, 2 * vi + 1), dim=1).flatten()
                validation = features[vr]
                validation_targets = targets[vr]
                training_count = total - len(vr)
                training_sum = feature_sum - validation.sum(dim=0)
                training_target_sum = (
                    target_sum - validation_targets.sum(dim=0)
                )
                train_mean = training_sum / training_count
                train_prior = training_target_sum / training_count
                train_gram = gram - validation.T @ validation
                train_gram.addmm_(
                    training_sum[:, None],
                    training_sum[None, :],
                    beta=1.0,
                    alpha=-1.0 / training_count,
                )
                train_rhs = rhs - validation.T @ validation_targets
                train_rhs -= training_sum[:, None] * train_prior[None, :]

                validation_mean = validation.reshape(
                    -1, 2, feature_dim
                ).mean(dim=1)
                expected = labels[vi]
                best_accuracy = -1.0
                best_loss = float("inf")
                candidates = sorted(set((
                    max(self.ridge, 1e-5), 0.3, 3.0, 30.0
                )))
                for regularization in candidates:
                    if (
                        best_accuracy >= 0
                        and time.monotonic() - started > 3550
                    ):
                        break
                    weights = self._ridge_solution(
                        train_gram, train_rhs, regularization
                    )
                    scores = (
                        (validation_mean - train_mean) @ weights
                        + train_prior
                    )
                    accuracy = float(
                        (scores.argmax(dim=1) == expected).float().mean().item()
                    )
                    true_scores = scores.gather(
                        1, expected[:, None]
                    ).squeeze(1)
                    loss = float(
                        (torch.logsumexp(scores * 5.0, dim=1)
                         - true_scores * 5.0).mean().item()
                    )
                    if (
                        accuracy > best_accuracy
                        or (accuracy == best_accuracy and loss < best_loss)
                    ):
                        best_accuracy = accuracy
                        best_loss = loss
                        chosen_ridge = regularization
                del validation, validation_targets, validation_mean
                del train_gram, train_rhs, weights, scores

        self.selected_ridge = chosen_ridge
        mean = feature_sum / total
        prior = target_sum / total
        gram.addmm_(
            feature_sum[:, None],
            feature_sum[None, :],
            beta=1.0,
            alpha=-1.0 / total,
        )
        rhs -= feature_sum[:, None] * prior[None, :]
        del features, targets
        self.weights = self._ridge_solution(gram, rhs, chosen_ridge)
        self.intercept = prior - mean @ self.weights
        del gram, rhs

        self.fit_seconds = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant_class is not None:
            return np.full(n, self.constant_class, dtype=self.classes.dtype)

        predictions = np.empty(n, dtype=self.classes.dtype)
        for start in range(0, n, 96):
            end = min(start + 96, n)
            rgb = self._images(X[start:end])
            count = end - start
            augmented = torch.cat((rgb, rgb.flip(2)), dim=0)
            features = self._features(augmented)
            average = (features[:count] + features[count:]) * 0.5
            scores = average @ self.weights + self.intercept
            indices = scores.argmax(dim=1).cpu().numpy()
            predictions[start:end] = self.classes[indices]
        return predictions
