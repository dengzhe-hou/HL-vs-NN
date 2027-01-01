import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=40, ridge=10.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    @torch.inference_mode()
    def _descriptors(self, images):
        rgb = images.float().div_(255.0)
        gray = (
            0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        )
        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
        gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = torch.sqrt(gx.square() + gy.square() + 1e-12)
        angle = torch.remainder(torch.atan2(gy, gx), np.pi) * (8.0 / np.pi)
        lower = angle.long()
        fraction = angle - lower
        hist = torch.zeros(
            (len(images), 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(
            1, (lower % 8).unsqueeze(1),
            (magnitude * (1.0 - fraction)).unsqueeze(1)
        )
        hist.scatter_add_(
            1, ((lower + 1) % 8).unsqueeze(1),
            (magnitude * fraction).unsqueeze(1)
        )

        maps = torch.cat((hist, rgb), dim=1)
        descriptors = []
        for size in (8, 12, 16):
            cell = size // 4
            side = (32 - size) // 4 + 1
            blocks = maps.unfold(2, size, 4).unfold(3, size, 4)
            cells = blocks.reshape(
                len(images), 11, side * side, 4, cell, 4, cell
            ).mean(dim=(4, 6))
            cells = cells.permute(0, 2, 3, 4, 1)

            h = cells[..., :8].reshape(len(images), side * side, 128)
            energy = h.sum(-1, keepdim=True)
            h = torch.sqrt(h / energy.clamp_min(1e-8))
            h = h.clamp_max(0.25)
            h = h / torch.linalg.vector_norm(
                h, dim=-1, keepdim=True
            ).clamp_min(1e-8)

            color = cells[..., 8:]
            mean_color = color.mean(dim=(2, 3), keepdim=True)
            color_detail = (
                0.45 * (color - mean_color) + 0.20 * color
            ).reshape(len(images), side * side, 48)
            mean_color = mean_color.reshape(len(images), side * side, 3)
            contrast = 0.1 * torch.log1p(energy * 8.0)
            descriptors.append(torch.cat(
                (h, color_detail, 0.5 * mean_color, contrast), dim=-1
            ))

        auxiliary = []
        for side in (4, 8):
            cell = 32 // side
            blocks = rgb.reshape(len(images), 3, side, cell, side, cell)
            means = blocks.mean(dim=(3, 5))
            variances = (
                blocks.square().mean(dim=(3, 5)) - means.square()
            ).clamp_min(0)
            color_features = torch.cat(
                ((means - 0.5).flatten(1), variances.sqrt().flatten(1)), dim=1
            )
            color_features = color_features / torch.linalg.vector_norm(
                color_features, dim=1, keepdim=True
            ).clamp_min(1e-8)
            auxiliary.append(0.35 * color_features)

        spatial_hog = hist.reshape(len(images), 8, 8, 4, 8, 4).sum(dim=(3, 5))
        spatial_hog = spatial_hog.flatten(1)
        spatial_hog = torch.sqrt(
            spatial_hog / spatial_hog.sum(1, keepdim=True).clamp_min(1e-8)
        )
        auxiliary.append(0.25 * spatial_hog)
        return torch.cat(descriptors, dim=1), torch.cat(auxiliary, dim=1)

    @torch.inference_mode()
    def _initialize_regions(self):
        positions = []
        for size in (8, 12, 16):
            side = (32 - size) // 4 + 1
            centers = (
                torch.arange(side, device=self.device, dtype=torch.float32) * 4
                + size / 2
            ) / 32.0
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            positions.append(torch.stack((yy.flatten(), xx.flatten()), dim=1))
        positions = torch.cat(positions)
        masks = [torch.ones(len(positions), device=self.device)]
        for row in range(2):
            for col in range(2):
                masks.append((
                    (positions[:, 0] >= row * 0.5)
                    & (positions[:, 0] < (row + 1) * 0.5)
                    & (positions[:, 1] >= col * 0.5)
                    & (positions[:, 1] < (col + 1) * 0.5)
                ).float())
        masks = torch.stack(masks)
        self.region_masks = masks / masks.sum(1, keepdim=True)

    @torch.inference_mode()
    def _fit_dictionary(self, local, generator):
        self.patch_mean = local.mean(0)
        centered = local - self.patch_mean
        covariance = centered.double().T @ centered.double()
        covariance /= max(1, len(local) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, local.shape[1])
        eigenvalues = eigenvalues[-dimensions:].flip(0).float().clamp_min(1e-6)
        eigenvectors = eigenvectors[:, -dimensions:].flip(1).float()
        self.projection = eigenvectors * eigenvalues.pow(-0.25).unsqueeze(0)
        x = centered @ self.projection
        del covariance, centered, local

        count, dimensions = x.shape
        components = min(self.components, count)
        centers = torch.empty(
            (components, dimensions), device=self.device, dtype=torch.float32
        )
        index = torch.randint(count, (1,), generator=generator, device=self.device)
        centers[0] = x[index[0]]
        distances = (x - centers[0]).square().sum(1)
        for k in range(1, components):
            index = torch.multinomial(
                distances.clamp_min(1e-10), 1, generator=generator
            )
            centers[k] = x[index[0]]
            distances = torch.minimum(
                distances, (x - centers[k]).square().sum(1)
            )

        x_squared = x.square()
        norms = x_squared.sum(1, keepdim=True)
        for _ in range(18):
            distances = (
                norms + centers.square().sum(1).unsqueeze(0)
                - 2.0 * x @ centers.T
            )
            assignments = distances.argmin(1)
            counts = torch.bincount(
                assignments, minlength=components
            ).to(torch.float32)
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignments, x)
            updated = sums / counts.clamp_min(1).unsqueeze(1)
            centers = torch.where((counts > 0).unsqueeze(1), updated, centers)

        global_variance = x.var(0, unbiased=False).clamp_min(1e-5)
        variance_floor = 0.015 * global_variance + 1e-5
        variances = global_variance.unsqueeze(0).repeat(components, 1)
        weights = torch.full(
            (components,), 1.0 / components, device=self.device
        )

        for _ in range(35):
            inverse = variances.reciprocal()
            offset = (
                weights.clamp_min(1e-8).log()
                - 0.5 * variances.log().sum(1)
                - 0.5 * (centers.square() * inverse).sum(1)
            )
            logits = (
                x @ (centers * inverse).T
                - 0.5 * x_squared @ inverse.T
                + offset
            )
            responsibilities = torch.softmax(logits, dim=1)
            counts = responsibilities.sum(0).clamp_min(1e-5)
            new_centers = responsibilities.T @ x / counts.unsqueeze(1)
            variances = (
                responsibilities.T @ x_squared / counts.unsqueeze(1)
                - new_centers.square()
            )
            variances = torch.maximum(variances, variance_floor.unsqueeze(0))
            centers = new_centers
            weights = counts / counts.sum()

        self.means = centers
        self.variances = variances
        self.inverse_variances = variances.reciprocal()
        self.assignment_matrix = (centers * self.inverse_variances).T.contiguous()
        self.assignment_quadratic = self.inverse_variances.T.contiguous()
        self.assignment_offset = (
            weights.clamp_min(1e-8).log()
            - 0.5 * variances.log().sum(1)
            - 0.5 * (centers.square() * self.inverse_variances).sum(1)
        )
        self.first_scale = (
            variances.rsqrt() / weights.sqrt().unsqueeze(1)
        )
        self.second_scale = (
            self.inverse_variances / (2.0 * weights).sqrt().unsqueeze(1)
        )

    @torch.inference_mode()
    def _encode_tensor(self, images):
        local, auxiliary = self._descriptors(images)
        x = (local - self.patch_mean) @ self.projection
        squared = x.square()
        logits = (
            x @ self.assignment_matrix
            - 0.5 * squared @ self.assignment_quadratic
            + self.assignment_offset
        )
        q = torch.softmax(logits, dim=-1)
        regional = (
            q.unsqueeze(1) * self.region_masks[None, :, :, None]
        ).transpose(-1, -2)
        mass = regional.sum(-1, keepdim=True)
        first_moment = regional @ x.unsqueeze(1)
        second_moment = regional @ squared.unsqueeze(1)

        first = (first_moment - mass * self.means) * self.first_scale
        second = (
            second_moment
            - 2.0 * self.means * first_moment
            + mass * (self.means.square() - self.variances)
        ) * self.second_scale

        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = fv.sign() * fv.abs().sqrt()
        fv = fv / torch.linalg.vector_norm(
            fv, dim=-1, keepdim=True
        ).clamp_min(1e-8)
        fv = fv.flatten(1) / np.sqrt(5.0)
        bias = torch.ones((len(images), 1), device=self.device)
        return torch.cat((fv, auxiliary, bias), dim=1)

    @torch.inference_mode()
    def _image_tensor(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2).contiguous()

    @torch.inference_mode()
    def _paired_features(self, images):
        tensor = self._image_tensor(images)
        paired = torch.cat((tensor, tensor.flip(-1)), dim=0)
        return self._encode_tensor(paired)

    @torch.inference_mode()
    def _accumulate(self, images, labels, indices, gram, rhs):
        for start in range(0, len(indices), self.batch_size):
            chosen = indices[start:start + self.batch_size]
            features = self._paired_features(images[chosen])
            target_labels = torch.as_tensor(
                labels[chosen], device=self.device, dtype=torch.long
            ).repeat(2)
            targets = torch.zeros(
                (len(target_labels), len(self.classes)),
                device=self.device, dtype=torch.float32
            )
            targets.scatter_(1, target_labels[:, None], 1.0)
            gram.addmm_(features.T, features)
            rhs.addmm_(features.T, targets)

    @torch.inference_mode()
    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        diagonal = matrix.diagonal()
        diagonal.add_(regularization)
        diagonal[-1].sub_(regularization)
        diagonal[-1].add_(1e-5)
        jitter = 0.0
        for _ in range(6):
            factor, info = torch.linalg.cholesky_ex(matrix)
            if int(info.item()) == 0:
                return torch.cholesky_solve(rhs, factor)
            increment = max(0.01, 10.0 * jitter)
            diagonal.add_(increment)
            jitter = increment
        factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, factor)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.85)
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train).reshape(-1)
        if X_train.ndim != 4 or X_train.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(X_train) != len(y_train) or len(y_train) == 0:
            raise ValueError("Training images and labels must have equal nonzero length.")

        self.classes, encoded_labels = np.unique(y_train, return_inverse=True)
        self.cache = OrderedDict()
        self.batch_size = 96 if self.device.type == "cuda" else 24
        rng = np.random.default_rng(int(seed))
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self._initialize_regions()

        sample_indices = rng.permutation(len(X_train))[:min(1200, len(X_train))]
        descriptor_samples = []
        for start in range(0, len(sample_indices), self.batch_size):
            batch = X_train[sample_indices[start:start + self.batch_size]]
            tensor = self._image_tensor(batch)
            flip = torch.rand(
                len(tensor), device=self.device, generator=generator
            ) < 0.5
            tensor = torch.where(flip[:, None, None, None], tensor.flip(-1), tensor)
            local, _ = self._descriptors(tensor)
            descriptor_samples.append(local.reshape(-1, local.shape[-1]))
        local = torch.cat(descriptor_samples)
        del descriptor_samples
        if len(local) > 120000:
            selection = torch.randperm(
                len(local), generator=generator, device=self.device
            )[:120000]
            local = local[selection]
        self._fit_dictionary(local, generator)
        del local

        permutation = rng.permutation(len(X_train))
        validation_count = min(2000, len(X_train) // 10)
        if len(X_train) < 100:
            validation_count = 0
        validation_indices = permutation[:validation_count]
        training_indices = permutation[validation_count:]

        probe = self._paired_features(X_train[:1])
        feature_count = probe.shape[1]
        del probe
        gram = torch.zeros(
            (feature_count, feature_count),
            device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros(
            (feature_count, len(self.classes)),
            device=self.device, dtype=torch.float32
        )
        self._accumulate(
            X_train, encoded_labels, training_indices, gram, rhs
        )

        chosen_regularization = self.ridge
        self.validation_accuracy_ = None
        if validation_count:
            validation_features = []
            for start in range(0, validation_count, self.batch_size):
                chosen = validation_indices[start:start + self.batch_size]
                features = self._paired_features(X_train[chosen])
                n = len(chosen)
                validation_features.append(
                    0.5 * (features[:n] + features[n:])
                )
            validation_features = torch.cat(validation_features)
            validation_labels = torch.as_tensor(
                encoded_labels[validation_indices],
                device=self.device, dtype=torch.long
            )

            candidates = list(dict.fromkeys(
                [self.ridge, 1.0, 100.0, 0.1]
            ))
            best_accuracy = -1.0
            longest_solve = 0.0
            for index, regularization in enumerate(candidates):
                elapsed = time.monotonic() - started
                if index and elapsed + 3.0 * longest_solve + 180.0 > 4050.0:
                    break
                solve_started = time.monotonic()
                weights = self._solve(gram, rhs, regularization)
                predictions = (validation_features @ weights).argmax(1)
                accuracy = float(
                    (predictions == validation_labels).float().mean().item()
                )
                longest_solve = max(
                    longest_solve, time.monotonic() - solve_started
                )
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    chosen_regularization = regularization
                del weights
            self.validation_accuracy_ = best_accuracy
            del validation_features, validation_labels

            self._accumulate(
                X_train, encoded_labels, validation_indices, gram, rhs
            )

        self.regularization_ = chosen_regularization
        self.weights = self._solve(gram, rhs, chosen_regularization).contiguous()
        del gram, rhs
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim != 4 or X.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        output = np.empty(len(X), dtype=self.classes.dtype)
        missing_indices = []
        missing_keys = []
        for index in range(len(X)):
            key = X[index].tobytes()
            if key in self.cache:
                output[index] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                missing_indices.append(index)
                missing_keys.append(key)

        for start in range(0, len(missing_indices), 32):
            indices = missing_indices[start:start + 32]
            features = self._paired_features(X[indices])
            n = len(indices)
            scores = (
                0.5 * (features[:n] + features[n:])
            ) @ self.weights
            labels = self.classes[scores.argmax(1).cpu().numpy()]
            for offset, (index, label) in enumerate(zip(indices, labels)):
                output[index] = label
                key = missing_keys[start + offset]
                self.cache[key] = label
                self.cache.move_to_end(key)
                if len(self.cache) > 512:
                    self.cache.popitem(last=False)
        return output
