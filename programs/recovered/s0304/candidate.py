import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=32, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _descriptors(self, images):
        if isinstance(images, np.ndarray):
            images = torch.from_numpy(np.ascontiguousarray(images))
        x = images.to(device=self.device, dtype=torch.float32)
        x = x.permute(0, 3, 1, 2).contiguous() / 255.0

        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, :, 1:-1] = 0.5 * (x[:, :, :, 2:] - x[:, :, :, :-2])
        dx[:, :, :, 0] = x[:, :, :, 1] - x[:, :, :, 0]
        dx[:, :, :, -1] = x[:, :, :, -1] - x[:, :, :, -2]
        dy[:, :, 1:-1, :] = 0.5 * (x[:, :, 2:, :] - x[:, :, :-2, :])
        dy[:, :, 0, :] = x[:, :, 1, :] - x[:, :, 0, :]
        dy[:, :, -1, :] = x[:, :, -1, :] - x[:, :, -2, :]

        channel = (dx.square() + dy.square()).argmax(1, keepdim=True)
        gx = dx.gather(1, channel).squeeze(1)
        gy = dy.gather(1, channel).squeeze(1)
        magnitude = torch.sqrt(gx.square() + gy.square() + 1e-12)
        angle = torch.atan2(gy, gx) * (4.0 / math.pi)
        lower = torch.floor(angle)
        fraction = angle - lower
        lower = lower.to(torch.int64).remainder(8)

        histogram = torch.zeros(
            (len(x), 8, 32, 32), dtype=torch.float32, device=self.device
        )
        histogram.scatter_add_(
            1, lower[:, None], (magnitude * (1.0 - fraction))[:, None]
        )
        histogram.scatter_add_(
            1, ((lower + 1) % 8)[:, None], (magnitude * fraction)[:, None]
        )

        descriptors = []
        for cell in (2, 3, 4):
            grid = 32 // cell
            width = grid * cell
            offset = (32 - width) // 2
            h = histogram[:, :, offset:offset + width, offset:offset + width]
            c = x[:, :, offset:offset + width, offset:offset + width]
            h = h.reshape(len(x), 8, grid, cell, grid, cell).mean((3, 5))
            c = c.reshape(len(x), 3, grid, cell, grid, cell).mean((3, 5))

            h = h.unfold(2, 4, 1).unfold(3, 4, 1)
            h = h.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, 128)
            h = h / torch.sqrt(h.square().sum(-1, keepdim=True) + 1e-6)
            h = h.clamp_max(0.2)
            h = h / torch.sqrt(h.square().sum(-1, keepdim=True) + 1e-6)
            h = torch.sqrt(h / (h.sum(-1, keepdim=True) + 1e-6))

            c = c.unfold(2, 4, 1).unfold(3, 4, 1)
            c = c.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, 48)
            descriptors.append(torch.cat((h, 0.30 * (c - 0.5)), dim=-1))

        color = []
        for grid in (1, 2, 4, 8):
            cell = 32 // grid
            cells = x.reshape(len(x), 3, grid, cell, grid, cell)
            mean = cells.mean((3, 5))
            variance = (cells.square().mean((3, 5)) - mean.square()).clamp_min(0)
            color.append(mean.reshape(len(x), -1))
            color.append(torch.sqrt(variance + 1e-5).reshape(len(x), -1))
        return torch.cat(descriptors, dim=1), torch.cat(color, dim=1)

    def _make_regions(self):
        coordinates = []
        for cell in (2, 3, 4):
            grid = 32 // cell
            offset = (32 - grid * cell) // 2
            centers = (
                offset + (torch.arange(grid - 3, device=self.device) + 2) * cell
            ) / 32.0
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            coordinates.append(torch.stack((yy.flatten(), xx.flatten()), dim=1))
        coordinates = torch.cat(coordinates)
        y, x = coordinates[:, 0], coordinates[:, 1]
        masks = [torch.ones_like(x)]
        for iy in range(2):
            for ix in range(2):
                masks.append(
                    ((y >= iy * 0.5) & (y < (iy + 1) * 0.5)
                     & (x >= ix * 0.5) & (x < (ix + 1) * 0.5)).float()
                )
        masks = torch.stack(masks)
        self.region_masks = masks / masks.sum(1, keepdim=True)
        self.region_weights = torch.tensor(
            [1.0, 0.7, 0.7, 0.7, 0.7], device=self.device
        ).reshape(1, 5, 1)

    def _refresh_gmm(self):
        self.inverse_variance = self.variance.reciprocal()
        self.mean_precision = self.means * self.inverse_variance
        self.log_offset = (
            torch.log(self.mixture_weights)
            - 0.5 * (
                torch.log(self.variance).sum(1)
                + (self.means.square() * self.inverse_variance).sum(1)
            )
        )
        self.inverse_std = torch.rsqrt(self.variance)
        self.weight_normalizer = torch.rsqrt(self.mixture_weights)

    def _responsibilities(self, x):
        logits = (
            x @ self.mean_precision.T
            - 0.5 * (x.square() @ self.inverse_variance.T)
            + self.log_offset
        )
        return torch.softmax(logits, dim=-1)

    def _fit_dictionary(self, local, generator, deadline):
        mean = local.mean(0)
        centered = local - mean
        covariance = centered.T @ centered / max(len(local) - 1, 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, local.shape[1])
        eigenvalues = eigenvalues[-dimensions:].clamp_min(1e-6)
        projection = eigenvectors[:, -dimensions:] * eigenvalues.pow(-0.35)
        self.pca_mean = mean
        self.projection = projection
        z = centered @ projection
        del centered, covariance, local

        count, dimensions = z.shape
        components = min(self.components, count)
        self.actual_components = components
        self.actual_dims = dimensions
        indices = torch.randperm(count, generator=generator, device=self.device)
        self.means = z[indices[:components]].clone()

        for iteration in range(22):
            totals = torch.zeros_like(self.means)
            counts = torch.zeros(components, device=self.device)
            mean_norm = self.means.square().sum(1)
            for start in range(0, count, 8192):
                block = z[start:start + 8192]
                distance = (
                    block.square().sum(1, keepdim=True)
                    + mean_norm[None] - 2.0 * block @ self.means.T
                )
                assignment = distance.argmin(1)
                totals.index_add_(0, assignment, block)
                counts.index_add_(0, assignment, torch.ones_like(assignment, dtype=z.dtype))
            updated = totals / counts.clamp_min(1)[:, None]
            self.means = torch.where((counts > 0)[:, None], updated, self.means)
            if time.monotonic() > deadline:
                break

        global_variance = z.var(0, unbiased=False).clamp_min(1e-4)
        self.variance_floor = (global_variance * 0.025).clamp_min(1e-5)
        self.variance = global_variance[None].repeat(components, 1)
        self.mixture_weights = torch.full(
            (components,), 1.0 / components, device=self.device
        )

        for iteration in range(28):
            self._refresh_gmm()
            counts = torch.zeros(components, device=self.device)
            sums = torch.zeros_like(self.means)
            squares = torch.zeros_like(self.means)
            for start in range(0, count, 8192):
                block = z[start:start + 8192]
                q = self._responsibilities(block)
                counts += q.sum(0)
                sums += q.T @ block
                squares += q.T @ block.square()
            denominator = counts.clamp_min(1e-5)[:, None]
            means = sums / denominator
            variance = squares / denominator - means.square()
            live = counts > 0.1
            self.means = torch.where(live[:, None], means, self.means)
            self.variance = torch.where(
                live[:, None],
                torch.maximum(variance, self.variance_floor[None]),
                self.variance,
            )
            self.mixture_weights = counts.clamp_min(1.0)
            self.mixture_weights /= self.mixture_weights.sum()
            if time.monotonic() > deadline:
                break
        self._refresh_gmm()

    def _encode(self, images):
        local, color = self._descriptors(images)
        z = (local - self.pca_mean) @ self.projection
        q = self._responsibilities(z)
        weighted = (
            q.transpose(1, 2)[:, None]
            * self.region_masks[None, :, None, :]
        )
        mass = weighted.sum(-1)[..., None]
        first_moment = weighted @ z[:, None]
        second_moment = weighted @ z.square()[:, None]
        means = self.means[None, None]
        first = (first_moment - mass * means) * self.inverse_std[None, None]
        second = (
            second_moment - 2.0 * means * first_moment
            + mass * (means.square() - self.variance[None, None])
        ) * self.inverse_variance[None, None]
        first *= self.weight_normalizer[None, None, :, None]
        second *= self.weight_normalizer[None, None, :, None] / math.sqrt(2.0)

        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = torch.sign(fv) * torch.sqrt(torch.abs(fv) + 1e-12)
        fv /= torch.sqrt(fv.square().sum(-1, keepdim=True) + 1e-12)
        fv = (fv * self.region_weights).flatten(1)
        fv /= torch.sqrt(fv.square().sum(-1, keepdim=True) + 1e-12)

        color = (color - self.color_mean) / self.color_scale
        color = color.clamp(-5.0, 5.0)
        color /= torch.sqrt(color.square().sum(1, keepdim=True) + 1e-12)
        return torch.cat(
            (
                fv * math.sqrt(0.85),
                color * math.sqrt(0.15),
                torch.ones((len(fv), 1), device=self.device),
            ),
            dim=1,
        )

    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        diagonal = matrix.diagonal()
        diagonal.add_(regularization)
        diagonal[-1].sub_(regularization * 0.999)
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.max().item()) != 0:
            diagonal.add_(max(regularization, 0.05))
            factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, factor)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes, target = np.unique(np.asarray(y_train), return_inverse=True)
        self.classes = np.asarray(self.classes)
        count = len(target)
        if count == 0:
            raise ValueError("Training data must contain at least one image.")
        self.constant_class = len(self.classes) == 1
        if self.constant_class:
            return self

        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self._make_regions()

        sample_indices = rng.permutation(count)[:min(count, 2048)]
        local_samples = []
        color_samples = []
        for start in range(0, len(sample_indices), 64):
            selected = sample_indices[start:start + 64]
            local, color = self._descriptors(X_train[selected])
            positions = torch.randperm(
                local.shape[1], generator=generator, device=self.device
            )[:48]
            local_samples.append(local[:, positions].reshape(-1, local.shape[-1]))
            color_samples.append(color)
        local_samples = torch.cat(local_samples)
        color_samples = torch.cat(color_samples)
        self.color_mean = color_samples.mean(0)
        self.color_scale = color_samples.std(0, unbiased=False).clamp_min(0.035)
        del color_samples

        self._fit_dictionary(
            local_samples, generator, min(started + 500.0, started + 0.15 * 4200)
        )
        del local_samples

        dimensions = (
            5 * 2 * self.actual_components * self.actual_dims
            + self.color_mean.numel() + 1
        )
        features = np.empty((count, 2, dimensions), dtype=np.float16)
        batch_size = 96 if self.device.type == "cuda" else 24
        for start in range(0, count, batch_size):
            stop = min(start + batch_size, count)
            images = np.ascontiguousarray(X_train[start:stop])
            original = self._encode(images)
            features[start:stop, 0] = original.cpu().numpy().astype(np.float16)
            flipped = self._encode(np.ascontiguousarray(images[:, :, ::-1, :]))
            features[start:stop, 1] = flipped.cpu().numpy().astype(np.float16)
        del original, flipped

        classes = len(self.classes)
        gram = torch.zeros(
            (dimensions, dimensions), dtype=torch.float32, device=self.device
        )
        rhs = torch.zeros(
            (dimensions, classes), dtype=torch.float32, device=self.device
        )
        gram_batch = 1024 if self.device.type == "cuda" else 128

        for start in range(0, count, gram_batch):
            stop = min(start + gram_batch, count)
            f = torch.from_numpy(features[start:stop].reshape(-1, dimensions))
            f = f.to(device=self.device, dtype=torch.float32)
            labels = torch.as_tensor(
                np.repeat(target[start:stop], 2), device=self.device, dtype=torch.long
            )
            onehot = torch.zeros((len(f), classes), device=self.device)
            onehot.scatter_(1, labels[:, None], 1.0)
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, onehot)
        del f, labels, onehot

        best_alpha = max(self.ridge, 1e-4)
        validation_count = min(3000, count // 10)
        if (
            self.device.type == "cuda"
            and validation_count >= 100
            and time.monotonic() - started < 2700
        ):
            validation_indices = rng.permutation(count)[:validation_count]
            validation_gram = torch.zeros_like(gram)
            validation_rhs = torch.zeros_like(rhs)
            validation_features = []
            for start in range(0, validation_count, 512):
                selected = validation_indices[start:start + 512]
                f = torch.from_numpy(features[selected].reshape(-1, dimensions))
                f = f.to(device=self.device, dtype=torch.float32)
                labels = torch.as_tensor(
                    np.repeat(target[selected], 2), device=self.device, dtype=torch.long
                )
                onehot = torch.zeros((len(f), classes), device=self.device)
                onehot.scatter_(1, labels[:, None], 1.0)
                validation_gram.addmm_(f.T, f)
                validation_rhs.addmm_(f.T, onehot)
                validation_features.append(f.reshape(-1, 2, dimensions).mean(1))
            validation_features = torch.cat(validation_features)
            validation_targets = torch.as_tensor(
                target[validation_indices], device=self.device
            )
            training_gram = gram - validation_gram
            training_rhs = rhs - validation_rhs
            del validation_gram, validation_rhs, f, labels, onehot
            best_accuracy = -1.0
            for multiplier in (1.0, 0.25, 4.0):
                if time.monotonic() - started > 3500:
                    break
                alpha = max(self.ridge * multiplier, 1e-4)
                weights = self._solve(training_gram, training_rhs, alpha)
                prediction = (validation_features @ weights).argmax(1)
                accuracy = (prediction == validation_targets).float().mean().item()
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_alpha = alpha
                del weights
            del training_gram, training_rhs
            del validation_features, validation_targets

        self.weights = self._solve(gram, rhs, best_alpha)
        self.selected_ridge = best_alpha
        del gram, rhs, features
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        self._cache = {}
        self._cache_limit = 256
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected an NHWC array with shape (N, 32, 32, 3).")
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant_class:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)

        if len(images) == 1:
            key = images[0].tobytes()
            cached = self._cache.get(key)
            if cached is not None:
                return np.array([cached], dtype=self.classes.dtype)
            pair = np.concatenate(
                (images, np.ascontiguousarray(images[:, :, ::-1, :])), axis=0
            )
            features = self._encode(pair)
            scores = features.mean(0, keepdim=True) @ self.weights
            label = self.classes[int(scores.argmax(1).item())]
            if len(self._cache) >= self._cache_limit:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = label
            return np.array([label], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 64):
            stop = min(start + 64, len(images))
            block = np.ascontiguousarray(images[start:stop])
            pair = np.concatenate(
                (block, np.ascontiguousarray(block[:, :, ::-1, :])), axis=0
            )
            features = self._encode(pair)
            size = len(block)
            averaged = 0.5 * (features[:size] + features[size:])
            prediction = (averaged @ self.weights).argmax(1).cpu().numpy()
            result[start:stop] = self.classes[prediction]
        return result
