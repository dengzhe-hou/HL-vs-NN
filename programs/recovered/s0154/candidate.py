import collections
import math
import time

import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=40, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _prepare_geometry(self):
        device = self.device
        padding = 12
        coordinates = torch.arange(-padding, 32 + padding, device=device)
        coordinates = coordinates.remainder(62)
        self._reflection = torch.where(
            coordinates < 32, coordinates, 62 - coordinates
        ).long()

        centers = torch.arange(4, 29, 4, device=device)
        cy, cx = torch.meshgrid(centers, centers, indexing="ij")
        cy = cy.flatten()
        cx = cx.flatten()
        cell_y, cell_x = torch.meshgrid(
            torch.arange(4, device=device),
            torch.arange(4, device=device),
            indexing="ij",
        )
        cell_y = cell_y.flatten()
        cell_x = cell_x.flatten()

        rectangles = []
        areas = []
        integral_width = 57
        for cell_size in (2, 4, 6):
            top = cy[:, None] - 2 * cell_size + padding
            left = cx[:, None] - 2 * cell_size + padding
            y0 = top + cell_y[None, :] * cell_size
            x0 = left + cell_x[None, :] * cell_size
            y1 = y0 + cell_size
            x1 = x0 + cell_size
            rectangles.append(
                torch.stack(
                    (
                        y1 * integral_width + x1,
                        y0 * integral_width + x1,
                        y1 * integral_width + x0,
                        y0 * integral_width + x0,
                    ),
                    dim=-1,
                )
            )
            areas.append(
                torch.full(
                    (49, 16, 1),
                    float(cell_size * cell_size),
                    device=device,
                )
            )
        self._rectangles = torch.cat(rectangles, dim=0).long()
        self._areas = torch.cat(areas, dim=0)
        self._locations = 147

        spatial_x = cx.repeat(3)
        spatial_y = cy.repeat(3)
        spatial = [torch.ones(147, device=device)]
        for row in range(2):
            for column in range(2):
                spatial.append(
                    (
                        ((spatial_y >= 16) == bool(row))
                        & ((spatial_x >= 16) == bool(column))
                    ).float()
                )
        self._spatial = torch.stack(spatial)
        self._spatial /= self._spatial.sum(dim=1, keepdim=True)
        self._bin_weights = torch.tensor(
            [0.7, 1.0, 1.0, 1.0, 1.0], device=device
        ).reshape(1, 5, 1)

    def _descriptors(self, images):
        rgb = images.float().div_(255.0)
        dx = torch.empty_like(rgb)
        dy = torch.empty_like(rgb)
        dx[:, :, 1:-1] = 0.5 * (rgb[:, :, 2:] - rgb[:, :, :-2])
        dx[:, :, 0] = rgb[:, :, 1] - rgb[:, :, 0]
        dx[:, :, -1] = rgb[:, :, -1] - rgb[:, :, -2]
        dy[:, 1:-1] = 0.5 * (rgb[:, 2:] - rgb[:, :-2])
        dy[:, 0] = rgb[:, 1] - rgb[:, 0]
        dy[:, -1] = rgb[:, -1] - rgb[:, -2]

        strongest = (dx.square() + dy.square()).argmax(dim=-1, keepdim=True)
        gx = dx.gather(-1, strongest).squeeze(-1)
        gy = dy.gather(-1, strongest).squeeze(-1)
        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.atan2(gy, gx).mul_(8.0 / math.pi).remainder_(8.0)
        lower = angle.floor().long()
        fraction = angle - lower

        histograms = torch.zeros(
            (*angle.shape, 8), dtype=torch.float32, device=self.device
        )
        histograms.scatter_add_(
            -1, lower[..., None], (magnitude * (1.0 - fraction))[..., None]
        )
        histograms.scatter_add_(
            -1,
            ((lower + 1) % 8)[..., None],
            (magnitude * fraction)[..., None],
        )
        pixels = torch.cat((histograms, rgb), dim=-1)
        pixels = pixels.index_select(1, self._reflection)
        pixels = pixels.index_select(2, self._reflection)
        summed = pixels.cumsum(1).cumsum(2)
        integral = torch.zeros(
            (len(images), 57, 57, 11), device=self.device
        )
        integral[:, 1:, 1:] = summed
        integral = integral.reshape(len(images), -1, 11)

        corners = self._rectangles
        cells = (
            integral[:, corners[..., 0]]
            - integral[:, corners[..., 1]]
            - integral[:, corners[..., 2]]
            + integral[:, corners[..., 3]]
        )
        cells /= self._areas[None]

        shape = cells[..., :8].clamp_min_(0).reshape(len(images), 147, 128)
        shape /= shape.sum(dim=-1, keepdim=True).clamp_min_(1e-8)
        shape.sqrt_()

        colors = cells[..., 8:]
        color_mean = colors.mean(dim=2, keepdim=True)
        centered = colors - color_mean
        color_std = centered.square().mean(dim=2, keepdim=True).sqrt()
        contrast = centered / (color_std.square() + 0.01).sqrt()
        contrast = contrast.reshape(len(images), 147, 48) * 0.1
        mean_features = (color_mean.squeeze(2) - 0.5) * 0.8
        std_features = color_std.squeeze(2) * 0.8
        return torch.cat(
            (shape, contrast, mean_features, std_features), dim=-1
        )

    def _project(self, descriptors):
        projected = (descriptors - self._pca_mean) @ self._pca_matrix
        return projected.clamp_(-8.0, 8.0)

    def _refresh_gmm(self):
        self._precision = self._variance.reciprocal()
        self._mean_precision = self._means * self._precision
        self._log_constant = (
            self._mixing.log()
            - 0.5 * self._variance.log().sum(dim=1)
            - 0.5 * (self._means.square() * self._precision).sum(dim=1)
        )
        self._inverse_std = self._variance.rsqrt()
        self._inverse_weight = self._mixing.rsqrt()

    def _posterior(self, x):
        logits = (
            x @ self._mean_precision.T
            - 0.5 * (x.square() @ self._precision.T)
            + self._log_constant
        )
        return logits.softmax(dim=-1)

    def _fit_gmm(self, samples, generator):
        count, dimension = samples.shape
        components = min(self.components, count)
        self.components = components

        centers = torch.empty(
            (components, dimension), device=self.device
        )
        initial = torch.randint(count, (1,), generator=generator, device=self.device)
        centers[0] = samples[initial[0]]
        distances = (samples - centers[0]).square().sum(dim=1)
        for index in range(1, components):
            probabilities = distances.clamp_min(1e-10)
            chosen = torch.multinomial(probabilities, 1, generator=generator)
            centers[index] = samples[chosen[0]]
            distances.minimum_(
                (samples - centers[index]).square().sum(dim=1)
            ) if hasattr(distances, "minimum_") else None
            distances = torch.minimum(
                distances, (samples - centers[index]).square().sum(dim=1)
            )

        sample_norm = samples.square().sum(dim=1, keepdim=True)
        for _ in range(14):
            distance = (
                sample_norm
                + centers.square().sum(dim=1)[None]
                - 2.0 * samples @ centers.T
            )
            assignments = distance.argmin(dim=1)
            counts = torch.bincount(assignments, minlength=components).float()
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignments, samples)
            updated = sums / counts.clamp_min(1.0)[:, None]
            centers = torch.where(counts[:, None] > 0, updated, centers)

        sums2 = torch.zeros_like(centers)
        sums2.index_add_(0, assignments, samples.square())
        variance = sums2 / counts.clamp_min(1.0)[:, None] - centers.square()
        self._means = centers
        self._variance = variance.clamp_min_(0.08)
        self._mixing = counts.clamp_min(1.0)
        self._mixing /= self._mixing.sum()
        self._refresh_gmm()

        for _ in range(24):
            effective = torch.zeros(components, device=self.device)
            first = torch.zeros_like(centers)
            second = torch.zeros_like(centers)
            for start in range(0, count, 16384):
                chunk = samples[start:start + 16384]
                probabilities = self._posterior(chunk)
                effective += probabilities.sum(dim=0)
                first += probabilities.T @ chunk
                second += probabilities.T @ chunk.square()
            effective.clamp_min_(1e-5)
            self._means = first / effective[:, None]
            self._variance = (
                second / effective[:, None] - self._means.square()
            ).clamp_min_(0.035)
            self._mixing = effective.clamp_min(count * 1e-5)
            self._mixing /= self._mixing.sum()
            self._refresh_gmm()

    def _fisher(self, projected):
        batch, locations, dimension = projected.shape
        probabilities = self._posterior(projected)
        weighted = (
            probabilities[:, None, :, :]
            * self._spatial[None, :, :, None]
        )
        occupancy = weighted.sum(dim=2)
        weighted = weighted.permute(0, 1, 3, 2).reshape(
            batch * 5, self.components, locations
        )
        expanded = projected[:, None].expand(-1, 5, -1, -1).reshape(
            batch * 5, locations, dimension
        )
        first_moment = torch.bmm(weighted, expanded).reshape(
            batch, 5, self.components, dimension
        )
        second_moment = torch.bmm(weighted, expanded.square()).reshape(
            batch, 5, self.components, dimension
        )
        occupancy = occupancy[..., None]
        first = (
            (first_moment - occupancy * self._means)
            * self._inverse_std
            * self._inverse_weight[:, None]
        )
        second = (
            (
                second_moment
                - 2.0 * first_moment * self._means
                + occupancy * self._means.square()
            )
            * self._precision
            - occupancy
        ) * (self._inverse_weight[:, None] / math.sqrt(2.0))
        features = torch.cat((first, second), dim=-1)
        features = features.sign() * features.abs().sqrt()
        features = features.reshape(batch, 5, -1)
        features /= features.norm(dim=-1, keepdim=True).clamp_min_(1e-10)
        features *= self._bin_weights
        return features.reshape(batch, -1)

    def _encode(self, images):
        if isinstance(images, np.ndarray):
            images = torch.from_numpy(np.ascontiguousarray(images)).to(self.device)
        original = self._fisher(self._project(self._descriptors(images)))
        reflected = self._fisher(
            self._project(self._descriptors(images.flip(2)))
        )
        features = original + reflected
        features /= features.norm(dim=1, keepdim=True).clamp_min_(1e-10)
        return features

    def _statistics(self, features, labels, indices):
        dimension = features.shape[1]
        gram = torch.zeros(
            (dimension, dimension), device=self.device, dtype=torch.float32
        )
        cross = torch.zeros(
            (dimension, len(self.classes)), device=self.device
        )
        feature_sum = torch.zeros(dimension, device=self.device)
        label_sum = torch.zeros(len(self.classes), device=self.device)

        for start in range(0, len(indices), 1024):
            chosen = indices[start:start + 1024]
            batch = features[chosen]
            targets = torch.zeros(
                (len(chosen), len(self.classes)), device=self.device
            )
            targets.scatter_(1, labels[chosen, None], 1.0)
            gram.addmm_(batch.T, batch)
            cross.addmm_(batch.T, targets)
            feature_sum += batch.sum(dim=0)
            label_sum += targets.sum(dim=0)
        return gram, cross, feature_sum, label_sum

    def _solve(self, gram, cross, feature_sum, label_sum, count, regularization):
        mean_x = feature_sum / count
        mean_y = label_sum / count
        centered = gram.clone()
        centered.addr_(feature_sum, feature_sum, alpha=-1.0 / count)
        centered.diagonal().add_(regularization)
        rhs = cross - feature_sum[:, None] * mean_y[None]
        factor = torch.linalg.cholesky(centered)
        weights = torch.cholesky_solve(rhs, factor)
        bias = mean_y - mean_x @ weights
        return weights, bias

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        if self.device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(total_memory * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                (total_memory - reserve) / total_memory, self.device
            )
            torch.backends.cuda.matmul.allow_tf32 = False

        images = np.asarray(X_train)
        labels = np.asarray(y_train)
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if images.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")
        if labels.ndim != 1 or len(labels) != len(images) or len(labels) == 0:
            raise ValueError("Expected one integer label per training image.")
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Labels must be integers.")

        self.classes, encoded_labels = np.unique(labels, return_inverse=True)
        self._cache = collections.OrderedDict()
        self._constant = len(self.classes) == 1
        if self._constant:
            return self

        random = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self._prepare_geometry()

        selection = random.permutation(len(images))[:min(2048, len(images))]
        descriptor_batches = []
        for start in range(0, len(selection), 64):
            batch = np.ascontiguousarray(images[selection[start:start + 64]])
            tensor = torch.from_numpy(batch).to(self.device)
            flip_mask = torch.rand(
                len(tensor), generator=generator, device=self.device
            ) < 0.5
            tensor = torch.where(
                flip_mask[:, None, None, None], tensor.flip(2), tensor
            )
            descriptor_batches.append(self._descriptors(tensor).reshape(-1, 182))

        local = torch.cat(descriptor_batches)
        del descriptor_batches
        if len(local) > 240000:
            chosen = torch.randperm(
                len(local), generator=generator, device=self.device
            )[:240000]
            local = local[chosen]
        self._pca_mean = local.mean(dim=0)
        centered = local - self._pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        dimension = min(self.dims, local.shape[1], len(local))
        self.dims = dimension
        values = values[-dimension:].flip(0)
        vectors = vectors[:, -dimension:].flip(1)
        floor = values[0] * 0.002
        self._pca_matrix = vectors * values.clamp_min(floor).rsqrt()[None]
        projected = self._project(local)
        del local, centered, covariance, values, vectors

        if len(projected) > 100000:
            chosen = torch.randperm(
                len(projected), generator=generator, device=self.device
            )[:100000]
            projected = projected[chosen]
        self._fit_gmm(projected, generator)
        del projected

        feature_dimension = 10 * self.components * self.dims
        features = torch.empty(
            (len(images), feature_dimension),
            dtype=torch.float32,
            device=self.device,
        )
        for start in range(0, len(images), 64):
            features[start:start + 64] = self._encode(images[start:start + 64])

        targets = torch.as_tensor(
            encoded_labels, dtype=torch.long, device=self.device
        )
        validation_parts = []
        for label in range(len(self.classes)):
            members = np.flatnonzero(encoded_labels == label)
            random.shuffle(members)
            if len(members) >= 3:
                validation_parts.append(members[:max(1, len(members) // 10)])
        validation_np = (
            np.concatenate(validation_parts)
            if validation_parts else np.empty(0, dtype=np.int64)
        )
        training_mask = np.ones(len(images), dtype=bool)
        training_mask[validation_np] = False
        training_indices = torch.as_tensor(
            np.flatnonzero(training_mask), device=self.device
        )
        validation_indices = torch.as_tensor(validation_np, device=self.device)

        gram, cross, feature_sum, label_sum = self._statistics(
            features, targets, training_indices
        )
        selected_ridge = max(self.ridge, 1e-4)
        if len(validation_np):
            validation_features = features[validation_indices]
            validation_targets = targets[validation_indices]
            best_accuracy = -1.0
            candidates = [
                max(self.ridge, 1e-4),
                max(self.ridge * 0.1, 1e-4),
                max(self.ridge * 10.0, 1e-4),
            ]
            for index, regularization in enumerate(candidates):
                if index and time.monotonic() - started > 3000:
                    break
                weights, bias = self._solve(
                    gram, cross, feature_sum, label_sum,
                    len(training_indices), regularization,
                )
                predicted = (validation_features @ weights + bias).argmax(dim=1)
                accuracy = (predicted == validation_targets).float().mean().item()
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    selected_ridge = regularization
                del weights, bias, predicted

            for start in range(0, len(validation_indices), 1024):
                chosen = validation_indices[start:start + 1024]
                batch = features[chosen]
                one_hot = torch.zeros(
                    (len(chosen), len(self.classes)), device=self.device
                )
                one_hot.scatter_(1, targets[chosen, None], 1.0)
                gram.addmm_(batch.T, batch)
                cross.addmm_(batch.T, one_hot)
                feature_sum += batch.sum(dim=0)
                label_sum += one_hot.sum(dim=0)
            del validation_features, validation_targets

        self.weights, self.bias = self._solve(
            gram, cross, feature_sum, label_sum, len(images), selected_ridge
        )
        self.selected_ridge_ = selected_ridge
        del features, gram, cross, feature_sum, label_sum, targets

        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self._encode(images[:1]) @ self.weights + self.bias
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if images.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self._constant:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)

        if len(images) == 1:
            key = images.tobytes()
            if key in self._cache:
                result = self._cache[key]
                self._cache.move_to_end(key)
                return np.asarray([result], dtype=self.classes.dtype)
            scores = self._encode(images) @ self.weights + self.bias
            result = self.classes[int(scores.argmax(dim=1).item())]
            self._cache[key] = result
            if len(self._cache) > 2048:
                self._cache.popitem(last=False)
            return np.asarray([result], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 64):
            scores = self._encode(images[start:start + 64]) @ self.weights + self.bias
            indices = scores.argmax(dim=1).cpu().numpy()
            result[start:start + 64] = self.classes[indices]
        return result
