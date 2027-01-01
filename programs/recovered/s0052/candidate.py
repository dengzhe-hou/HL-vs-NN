import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=32, ridge=1.0, dictionary_size=1536):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self.dictionary_size = int(dictionary_size)

    def _tensor_images(self, images):
        return (
            torch.as_tensor(np.ascontiguousarray(images), device=self.device)
            .permute(0, 3, 1, 2)
            .to(torch.float32)
            .mul_(1.0 / 255.0)
        )

    @staticmethod
    def _normalize(x, dim=-1):
        return x / x.square().sum(dim=dim, keepdim=True).clamp_min_(1e-12).sqrt_()

    @staticmethod
    def _box_mean(x, size):
        integral = torch.zeros(
            (*x.shape[:2], x.shape[2] + 1, x.shape[3] + 1),
            dtype=x.dtype,
            device=x.device,
        )
        integral[:, :, 1:, 1:] = x.cumsum(2).cumsum(3)
        return (
            integral[:, :, size:, size:]
            - integral[:, :, :-size, size:]
            - integral[:, :, size:, :-size]
            + integral[:, :, :-size, :-size]
        ) / float(size * size)

    def _spatial_weights(self, height, width, patch_size, stride, global_bin):
        key = (height, width, patch_size, stride, global_bin)
        if key not in self._spatial_cache:
            yy = (
                torch.arange(height, device=self.device, dtype=torch.float32)
                * stride
                + patch_size / 2.0
            ) / 32.0
            xx = (
                torch.arange(width, device=self.device, dtype=torch.float32)
                * stride
                + patch_size / 2.0
            ) / 32.0
            left = (1.5 - 2.0 * xx).clamp(0.0, 1.0)
            top = (1.5 - 2.0 * yy).clamp(0.0, 1.0)
            masks = torch.stack(
                (
                    top[:, None] * left[None, :],
                    top[:, None] * (1.0 - left[None, :]),
                    (1.0 - top[:, None]) * left[None, :],
                    (1.0 - top[:, None]) * (1.0 - left[None, :]),
                ),
                dim=-1,
            ).reshape(-1, 4)
            if global_bin:
                masks = torch.cat((torch.ones_like(masks[:, :1]), masks), dim=1)
            self._spatial_cache[key] = masks.contiguous()
        return self._spatial_cache[key]

    @staticmethod
    def _raw_patches(rgb):
        patches = (
            rgb.unfold(2, 6, 2)
            .unfold(3, 6, 2)
            .permute(0, 2, 3, 1, 4, 5)
            .reshape(rgb.shape[0], -1, 108)
        )
        patches = patches - patches.mean(dim=-1, keepdim=True)
        return patches / (
            patches.square().mean(dim=-1, keepdim=True) + 10.0 / (255.0 ** 2)
        ).sqrt()

    def _sift_descriptors(self, rgb):
        gray = (
            0.299 * rgb[:, 0]
            + 0.587 * rgb[:, 1]
            + 0.114 * rgb[:, 2]
        )
        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
        gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1, :] = gray[:, 2:, :] - gray[:, :-2, :]
        gy[:, 0, :] = gray[:, 1, :] - gray[:, 0, :]
        gy[:, -1, :] = gray[:, -1, :] - gray[:, -2, :]

        magnitude = (gx.square() + gy.square()).sqrt()
        orientation = (torch.atan2(gy, gx) + math.pi) * (4.0 / math.pi)
        lower = orientation.floor()
        fraction = orientation - lower
        lower = lower.to(torch.int64).remainder_(8)

        batch = rgb.shape[0]
        histogram = torch.zeros(
            (batch, 8, 1024), device=self.device, dtype=torch.float32
        )
        histogram.scatter_add_(
            1,
            lower.reshape(batch, 1, -1),
            (magnitude * (1.0 - fraction)).reshape(batch, 1, -1),
        )
        histogram.scatter_add_(
            1,
            ((lower + 1) % 8).reshape(batch, 1, -1),
            (magnitude * fraction).reshape(batch, 1, -1),
        )
        histogram = histogram.reshape(batch, 8, 32, 32)

        result = []
        for cell_size in (2, 3):
            span = 3 * cell_size + 1
            cells = self._box_mean(histogram, cell_size)
            blocks = (
                cells.unfold(2, span, 2)
                .unfold(3, span, 2)[..., ::cell_size, ::cell_size]
            )
            height, width = blocks.shape[2:4]
            descriptors = (
                blocks.permute(0, 2, 3, 1, 4, 5)
                .reshape(batch, height * width, 128)
                .contiguous()
            )
            descriptors = self._normalize(descriptors).clamp_max_(0.2)
            descriptors = (
                descriptors
                / descriptors.sum(dim=-1, keepdim=True).clamp_min_(1e-10)
            ).sqrt_()

            color_cells = self._box_mean(rgb, cell_size)
            color = (
                color_cells.unfold(2, span, 2)
                .unfold(3, span, 2)[..., ::cell_size, ::cell_size]
                .permute(0, 2, 3, 1, 4, 5)
                .reshape(batch, height * width, 3, 16)
            )
            means = color.mean(dim=-1)
            color = 0.5 * (color - means[..., None]) + 0.2 * means[..., None]
            descriptors = torch.cat(
                (descriptors, color.flatten(-2), 0.5 * means), dim=-1
            )
            masks = self._spatial_weights(
                height, width, 4 * cell_size, 2, True
            )
            result.append((descriptors, masks))
        return result

    def _sample_locations(self, descriptors, count):
        batch, locations, dims = descriptors.shape
        indices = torch.randint(
            locations,
            (batch, count),
            device=self.device,
            generator=self._generator,
        )
        indices += torch.arange(batch, device=self.device)[:, None] * locations
        return descriptors.reshape(-1, dims)[indices.reshape(-1)]

    def _kmeans(self, data, clusters, iterations, deadline):
        count, dims = data.shape
        clusters = min(clusters, count)
        initial = torch.randperm(
            count, device=self.device, generator=self._generator
        )[:clusters]
        centers = data[initial].clone()

        for iteration in range(iterations):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(clusters, device=self.device)
            center_norm = centers.square().sum(dim=1)
            for start in range(0, count, 4096):
                x = data[start:start + 4096]
                distances = (
                    x.square().sum(dim=1, keepdim=True)
                    + center_norm[None, :]
                    - 2.0 * (x @ centers.T)
                )
                assignment = distances.argmin(dim=1)
                sums.index_add_(0, assignment, x)
                counts += torch.bincount(
                    assignment, minlength=clusters
                ).to(torch.float32)

            empty = counts == 0
            centers = sums / counts.clamp_min(1.0)[:, None]
            empty_count = int(empty.sum().item())
            if empty_count:
                replacement = torch.randint(
                    count,
                    (empty_count,),
                    device=self.device,
                    generator=self._generator,
                )
                centers[empty] = data[replacement]
            if iteration >= 7 and time.monotonic() >= deadline:
                break
        return centers

    def _fit_gmm(self, data, deadline):
        means = self._kmeans(data, self.components, 12, deadline)
        clusters, dims = means.shape
        variances = data.var(dim=0, unbiased=False).clamp_min(0.05)
        variances = variances[None, :].repeat(clusters, 1)
        weights = torch.full(
            (clusters,), 1.0 / clusters, device=self.device
        )

        for iteration in range(24):
            inverse = variances.reciprocal()
            linear = means * inverse
            constant = (
                weights.clamp_min(1e-8).log()
                - 0.5 * variances.log().sum(dim=1)
                - 0.5 * (means.square() * inverse).sum(dim=1)
            )
            counts = torch.zeros(clusters, device=self.device)
            sums = torch.zeros_like(means)
            squares = torch.zeros_like(means)

            for start in range(0, data.shape[0], 8192):
                x = data[start:start + 8192]
                x2 = x.square()
                log_probability = (
                    x @ linear.T - 0.5 * (x2 @ inverse.T) + constant
                )
                probability = log_probability.softmax(dim=1)
                counts += probability.sum(dim=0)
                sums.addmm_(probability.T, x)
                squares.addmm_(probability.T, x2)

            denominator = counts.clamp_min(1e-5)[:, None]
            means = sums / denominator
            variances = (
                squares / denominator - means.square()
            ).clamp_min_(0.035)
            weights = counts.clamp_min(1.0)
            weights /= weights.sum()
            if iteration >= 9 and time.monotonic() >= deadline:
                break

        self.gmm_mean = means
        self.gmm_inverse = variances.reciprocal()
        self.gmm_invstd = variances.rsqrt()
        self.gmm_linear = means * self.gmm_inverse
        self.gmm_constant = (
            weights.log()
            - 0.5 * variances.log().sum(dim=1)
            - 0.5 * (means.square() * self.gmm_inverse).sum(dim=1)
        )
        self.gmm_weight_scale = weights.rsqrt()
        self.components_ = clusters
        self.dims_ = dims

    def _fisher_features(self, rgb):
        batch = rgb.shape[0]
        counts = None
        first_moment = None
        second_moment = None
        mass = None

        for descriptors, spatial in self._sift_descriptors(rgb):
            x = (
                (descriptors - self.sift_mean) @ self.sift_projection
            ).clamp_(-5.0, 5.0)
            x2 = x.square()
            probability = (
                x @ self.gmm_linear.T
                - 0.5 * (x2 @ self.gmm_inverse.T)
                + self.gmm_constant
            ).softmax(dim=-1)

            weighted = (
                probability[..., None] * spatial[None, :, None, :]
            ).permute(0, 3, 2, 1).contiguous()
            weighted = weighted.reshape(
                batch, 5 * self.components_, x.shape[1]
            )
            c = weighted.sum(dim=-1).reshape(batch, 5, self.components_)
            m1 = torch.bmm(weighted, x).reshape(
                batch, 5, self.components_, self.dims_
            )
            m2 = torch.bmm(weighted, x2).reshape(
                batch, 5, self.components_, self.dims_
            )
            if counts is None:
                counts, first_moment, second_moment = c, m1, m2
                mass = spatial.sum(dim=0)
            else:
                counts += c
                first_moment += m1
                second_moment += m2
                mass += spatial.sum(dim=0)

        counts = counts[..., None]
        mean = self.gmm_mean[None, None, :, :]
        first = (first_moment - counts * mean) * self.gmm_invstd
        second = (
            second_moment
            - 2.0 * mean * first_moment
            + counts * mean.square()
        ) * self.gmm_inverse - counts

        scale = (
            self.gmm_weight_scale[None, None, :, None]
            / mass[None, :, None, None]
        )
        first *= scale
        second *= scale * (1.0 / math.sqrt(2.0))
        features = torch.cat((first, second), dim=-1).flatten(2)
        features = features.sign() * features.abs().sqrt()
        features = self._normalize(features)
        return features.flatten(1) / math.sqrt(5.0)

    def _dictionary_features(self, rgb):
        batch = rgb.shape[0]
        patches = self._raw_patches(rgb)
        patches = (patches - self.patch_mean) @ self.patch_whitening
        flat = patches.reshape(-1, patches.shape[-1])
        distances = flat @ self.centers.T
        distances.mul_(-2.0)
        distances += flat.square().sum(dim=1, keepdim=True)
        distances += self.center_norm[None, :]
        distances.clamp_min_(0.0).sqrt_()
        distances = (distances.mean(dim=1, keepdim=True) - distances).clamp_min_(0)
        activations = distances.reshape(batch, 196, -1)
        spatial = self._spatial_weights(14, 14, 6, 2, False)
        pooled = (activations.transpose(1, 2) @ spatial).transpose(1, 2)
        pooled /= spatial.sum(dim=0)[None, :, None]
        pooled = pooled.clamp_min_(0.0).sqrt_()
        pooled = self._normalize(pooled)
        return pooled.flatten(1) * 0.6

    def _color_features(self, rgb):
        batch = rgb.shape[0]
        coarse = rgb.reshape(batch, 3, 4, 8, 4, 8).mean(dim=(3, 5))
        fine = rgb.reshape(batch, 3, 8, 4, 8, 4).mean(dim=(3, 5))
        features = torch.cat((coarse.flatten(1), fine.flatten(1)), dim=1)
        return self._normalize(features) * 0.35

    def _features(self, rgb):
        return torch.cat(
            (
                self._fisher_features(rgb),
                self._dictionary_features(rgb),
                self._color_features(rgb),
            ),
            dim=1,
        )

    def _augmented_features(self, images):
        rgb = self._tensor_images(images)
        rgb = torch.stack((rgb, rgb.flip(-1)), dim=1).flatten(0, 1)
        return self._features(rgb)

    @staticmethod
    def _cg(gram, rhs, regularization, iterations=180, tolerance=2e-4):
        solution = torch.zeros_like(rhs)
        residual = rhs.clone()
        diagonal = (gram.diagonal() + regularization).clamp_min(1e-8)
        preconditioned = residual / diagonal[:, None]
        direction = preconditioned.clone()
        rz = (residual * preconditioned).sum(dim=0)
        initial_norm = rhs.square().sum(dim=0).clamp_min(1e-20)

        for iteration in range(iterations):
            product = gram @ direction + regularization * direction
            denominator = (direction * product).sum(dim=0).clamp_min(1e-25)
            alpha = rz / denominator
            solution += direction * alpha
            residual -= product * alpha

            if iteration % 12 == 11:
                relative = residual.square().sum(dim=0) / initial_norm
                if bool((relative.max() < tolerance * tolerance).item()):
                    break

            preconditioned = residual / diagonal[:, None]
            next_rz = (residual * preconditioned).sum(dim=0)
            beta = next_rz / rz.clamp_min(1e-25)
            direction = preconditioned + direction * beta
            rz = next_rz
        return solution

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train).reshape(-1)
        if y_train.dtype == np.dtype(object):
            y_train = np.asarray(y_train.tolist())
        if (
            X_train.ndim != 4
            or X_train.shape[1:] != (32, 32, 3)
            or X_train.dtype != np.uint8
            or len(X_train) != len(y_train)
            or len(y_train) == 0
        ):
            raise ValueError("Expected nonempty uint8 NHWC 32x32 RGB training images.")
        if not np.issubdtype(y_train.dtype, np.integer):
            if (
                not np.issubdtype(y_train.dtype, np.floating)
                or not np.all(np.isfinite(y_train))
                or not np.all(y_train == np.floor(y_train))
                or not np.all((y_train >= -(2 ** 63)) & (y_train < 2 ** 63))
            ):
                raise ValueError("Labels must be integers.")
            y_train = y_train.astype(np.int64)
        if self.ridge <= 0 or min(self.components, self.dims, self.dictionary_size) < 1:
            raise ValueError("Model dimensions and ridge must be positive.")

        self.classes = np.unique(y_train)
        self._prediction_cache = OrderedDict()
        self._spatial_cache = {}
        self._single_class = len(self.classes) == 1
        if self._single_class:
            return self

        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.73, self.device)
            torch.backends.cuda.matmul.allow_tf32 = False

        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        labels = np.searchsorted(self.classes, y_train).astype(np.int64)
        class_count = len(self.classes)

        validation_indices = []
        training_indices = []
        for label in range(class_count):
            indices = np.flatnonzero(labels == label)
            rng.shuffle(indices)
            held_out = min(max(1, int(round(0.05 * len(indices)))), len(indices) - 1)
            validation_indices.extend(indices[:held_out])
            training_indices.extend(indices[held_out:])
        training_indices = np.asarray(training_indices, dtype=np.int64)
        validation_indices = np.asarray(validation_indices, dtype=np.int64)
        rng.shuffle(training_indices)
        rng.shuffle(validation_indices)

        # Learn both unsupervised representations without validation images.
        sample_indices = rng.permutation(training_indices)[:3072]
        raw_samples = []
        sift_samples = []
        for start in range(0, len(sample_indices), 32):
            rgb = self._tensor_images(X_train[sample_indices[start:start + 32]])
            raw_samples.append(self._sample_locations(self._raw_patches(rgb), 32))
            for descriptors, _ in self._sift_descriptors(rgb):
                sift_samples.append(self._sample_locations(descriptors, 16))

        raw = torch.cat(raw_samples, dim=0)
        sift = torch.cat(sift_samples, dim=0)
        del raw_samples, sift_samples

        self.patch_mean = raw.mean(dim=0)
        raw -= self.patch_mean
        covariance = raw.T @ raw / raw.shape[0]
        values, vectors = torch.linalg.eigh(covariance)
        self.patch_whitening = (
            vectors * (values.clamp_min(0.0) + 0.1).rsqrt()[None, :]
        ) @ vectors.T
        raw = raw @ self.patch_whitening
        self.centers = self._kmeans(
            raw,
            self.dictionary_size,
            25,
            started + 1100.0,
        ).contiguous()
        self.center_norm = self.centers.square().sum(dim=1)
        del raw, covariance, values, vectors

        self.sift_mean = sift.mean(dim=0)
        sift -= self.sift_mean
        covariance = sift.T @ sift / sift.shape[0]
        values, vectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, sift.shape[1])
        values = values[-dimensions:].clamp_min(0.0)
        vectors = vectors[:, -dimensions:]
        floor = max(float(values[-1].item()) * 0.005, 1e-6)
        self.sift_projection = (
            vectors * (values + floor).rsqrt()[None, :]
        ).contiguous()
        sift = (sift @ self.sift_projection).clamp_(-5.0, 5.0)
        self._fit_gmm(sift, started + 1500.0)
        del sift, covariance, values, vectors

        feature_count = (
            10 * self.components_ * self.dims_
            + 4 * self.centers.shape[0]
            + 240
        )
        gram = torch.zeros(
            (feature_count, feature_count), device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros(
            (feature_count, class_count), device=self.device, dtype=torch.float32
        )
        feature_sum = torch.zeros(feature_count, device=self.device)
        target_sum = torch.zeros(class_count, device=self.device)
        eye = torch.eye(class_count, device=self.device)
        observations = 0

        for start in range(0, len(training_indices), 64):
            indices = training_indices[start:start + 64]
            features = self._augmented_features(X_train[indices])
            targets = eye[
                torch.as_tensor(labels[indices], device=self.device)
            ].repeat_interleave(2, dim=0)
            gram.addmm_(features.T, features)
            rhs.addmm_(features.T, targets)
            feature_sum += features.sum(dim=0)
            target_sum += targets.sum(dim=0)
            observations += features.shape[0]
        del features, targets

        validation_parts = []
        for start in range(0, len(validation_indices), 64):
            indices = validation_indices[start:start + 64]
            validation_parts.append(self._augmented_features(X_train[indices]))
        validation_features = (
            torch.cat(validation_parts, dim=0) if validation_parts else None
        )
        del validation_parts

        feature_mean = feature_sum / observations
        target_mean = target_sum / observations
        gram.addmm_(
            feature_sum[:, None],
            feature_sum[None, :],
            alpha=-1.0 / observations,
        )
        centered_rhs = rhs - feature_sum[:, None] * target_mean[None, :]

        selected_ridge = self.ridge
        if validation_features is not None:
            validation_mean_features = validation_features.reshape(
                -1, 2, feature_count
            ).mean(dim=1)
            validation_labels = torch.as_tensor(
                labels[validation_indices], device=self.device
            )
            centered_validation = validation_mean_features - feature_mean
            best_key = None

            for regularization in (
                self.ridge * 0.25,
                self.ridge,
                self.ridge * 4.0,
                self.ridge * 16.0,
            ):
                if time.monotonic() - started > 3450.0:
                    break
                trial_weights = self._cg(
                    gram, centered_rhs, regularization
                )
                scores = centered_validation @ trial_weights + target_mean
                correct = int(
                    (scores.argmax(dim=1) == validation_labels).sum().item()
                )
                targets = eye[validation_labels]
                error = float((scores - targets).square().mean().item())
                key = (correct, -error)
                if best_key is None or key > best_key:
                    best_key = key
                    selected_ridge = regularization
            del centered_validation, validation_mean_features

            # Restore the uncentered sufficient statistics and refit on all labels.
            gram.addmm_(
                feature_sum[:, None],
                feature_sum[None, :],
                alpha=1.0 / observations,
            )
            for start in range(0, validation_features.shape[0], 256):
                features = validation_features[start:start + 256]
                image_start = start // 2
                image_end = image_start + features.shape[0] // 2
                targets = eye[
                    validation_labels[image_start:image_end]
                ].repeat_interleave(2, dim=0)
                gram.addmm_(features.T, features)
                rhs.addmm_(features.T, targets)
                feature_sum += features.sum(dim=0)
                target_sum += targets.sum(dim=0)
                observations += features.shape[0]

            feature_mean = feature_sum / observations
            target_mean = target_sum / observations
            gram.addmm_(
                feature_sum[:, None],
                feature_sum[None, :],
                alpha=-1.0 / observations,
            )
            centered_rhs = rhs - feature_sum[:, None] * target_mean[None, :]

        self.selected_ridge_ = float(selected_ridge)
        gram.diagonal().add_(selected_ridge)
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            raise RuntimeError("Regularized covariance factorization failed.")
        self.weights = torch.cholesky_solve(centered_rhs, factor).contiguous()
        self.bias = target_mean - feature_mean @ self.weights

        del gram, factor, rhs, centered_rhs, validation_features
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

        # Warm the exact single-image inference path before returning.
        self._augmented_features(X_train[:1]) @ self.weights
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None, ...]
        if X.ndim != 4 or X.shape[1:] != (32, 32, 3) or X.dtype != np.uint8:
            raise ValueError("Expected uint8 NHWC 32x32 RGB images.")
        if self._single_class:
            return np.full(len(X), self.classes[0], dtype=self.classes.dtype)

        predictions = np.empty(len(X), dtype=self.classes.dtype)
        for index in range(len(X)):
            image = np.ascontiguousarray(X[index])
            key = image.tobytes()
            cached = self._prediction_cache.get(key)
            if cached is not None:
                predictions[index] = cached
                self._prediction_cache.move_to_end(key)
                continue

            features = self._augmented_features(image[None, ...])
            scores = features.mean(dim=0) @ self.weights + self.bias
            prediction = self.classes[int(scores.argmax().item())]
            predictions[index] = prediction
            self._prediction_cache[key] = prediction
            if len(self._prediction_cache) > 20000:
                self._prediction_cache.popitem(last=False)
        return predictions
