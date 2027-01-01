import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=32, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self._cache = OrderedDict()

    def _prepare_geometry(self):
        self.geometry = []
        locations = []
        for cell in (4, 6, 8):
            starts = torch.arange(0, 33 - 2 * cell, 4, device=self.device)
            yy, xx = torch.meshgrid(starts, starts, indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            corners = []
            for oy, ox in ((0, 0), (0, cell), (cell, 0), (cell, cell)):
                y, x = yy + oy, xx + ox
                corners.append(torch.stack((
                    y * 33 + x,
                    (y + cell) * 33 + x,
                    y * 33 + x + cell,
                    (y + cell) * 33 + x + cell,
                ), dim=0))
            self.geometry.append((cell, torch.stack(corners)))
            locations.append(torch.stack((yy + cell, xx + cell), dim=1))

        locations = torch.cat(locations)
        masks = [torch.ones(len(locations), device=self.device)]
        for bottom, right in ((False, False), (False, True),
                              (True, False), (True, True)):
            masks.append((
                ((locations[:, 0] >= 16) == bottom)
                & ((locations[:, 1] >= 16) == right)
            ).float())
        self.regions = torch.stack(masks)
        self.regions /= self.regions.sum(1, keepdim=True)

    def _pixels(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        )

    def _descriptors(self, rgb):
        gray = rgb[:, 0] * 0.299 + rgb[:, 1] * 0.587 + rgb[:, 2] * 0.114
        gx, gy = torch.empty_like(gray), torch.empty_like(gray)
        gx[:, :, 1:-1] = (gray[:, :, 2:] - gray[:, :, :-2]) * 0.5
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        orientation = torch.remainder(torch.atan2(gy, gx), math.pi)
        orientation = orientation * (8.0 / math.pi)
        lower = orientation.floor().long()
        fraction = orientation - lower
        hog = torch.zeros(
            (len(rgb), 8, 32, 32), device=self.device
        )
        hog.scatter_add_(
            1, (lower % 8).unsqueeze(1),
            (magnitude * (1 - fraction)).unsqueeze(1)
        )
        hog.scatter_add_(
            1, ((lower + 1) % 8).unsqueeze(1),
            (magnitude * fraction).unsqueeze(1)
        )

        maps = torch.cat((hog, rgb, rgb.square()), dim=1)
        integral = torch.zeros(
            (len(rgb), 14, 33, 33), device=self.device
        )
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        integral = integral.flatten(2)
        output = []
        for cell, corners in self.geometry:
            values = integral[:, :, corners]
            pooled = (
                values[:, :, :, 3] - values[:, :, :, 1]
                - values[:, :, :, 2] + values[:, :, :, 0]
            ) / float(cell * cell)
            cells = pooled.permute(0, 3, 2, 1).contiguous()
            h = cells[..., :8].flatten(2)
            h = h / (h.square().sum(2, keepdim=True) + 1e-8).sqrt()
            h = h.clamp(max=0.2)
            h = h / (h.square().sum(2, keepdim=True) + 1e-8).sqrt()
            h = (h.clamp_min(0) + 1e-8).sqrt()
            color = cells[..., 8:11]
            std = (
                (cells[..., 11:14] - color.square()).clamp_min(0) + 1e-5
            ).sqrt()
            output.append(torch.cat((
                h, (color - 0.5).flatten(2) * 2,
                std.flatten(2) * 2,
            ), dim=2))
        return torch.cat(output, dim=1)

    def _project(self, descriptors):
        return (descriptors - self.pca_mean) @ self.pca_projection

    def _refresh_gmm(self):
        self.inverse_variances = self.variances.reciprocal()
        self.mean_inverse_variances = self.means * self.inverse_variances
        self.log_constants = (
            self.mixture_weights.log()
            - 0.5 * self.variances.log().sum(1)
            - 0.5 * (self.means.square() * self.inverse_variances).sum(1)
        )
        self.first_scale = (
            self.variances.sqrt() * self.mixture_weights.sqrt()[:, None]
        ).reciprocal()
        self.second_scale = (
            math.sqrt(2.0) * self.mixture_weights.sqrt()[:, None]
        ).reciprocal()

    def _responsibilities(self, x):
        return torch.softmax(
            x @ self.mean_inverse_variances.T
            - 0.5 * (x.square() @ self.inverse_variances.T)
            + self.log_constants, dim=-1
        )

    def _fit_dictionary(self, X, rng):
        count = min(len(X), 2800)
        selected_images = rng.choice(len(X), count, replace=False)
        samples = []
        for start in range(0, count, 64):
            pixels = self._pixels(X[selected_images[start:start + 64]])
            rgb = pixels.permute(0, 3, 1, 2).float() / 255.0
            if start % 128 == 0:
                rgb = rgb.flip(3)
            local = self._descriptors(rgb).reshape(-1, 56)
            selected = torch.randperm(
                len(local), device=self.device, generator=self.generator
            )[:min(3200, len(local))]
            samples.append(local[selected])
        samples = torch.cat(samples)
        if len(samples) > 140000:
            selected = torch.randperm(
                len(samples), device=self.device, generator=self.generator
            )[:140000]
            samples = samples[selected]

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(samples) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        self.dims = min(max(1, self.dims), samples.shape[1])
        values = values[-self.dims:].clamp_min(1e-5)
        self.pca_projection = vectors[:, -self.dims:] / values.sqrt()
        local = self._project(samples).contiguous()

        k = min(max(1, self.components), len(local))
        self.components = k
        chosen = torch.randperm(
            len(local), device=self.device, generator=self.generator
        )[:k]
        means = local[chosen].clone()
        local_norms = local.square().sum(1, keepdim=True)
        for _ in range(22):
            distances = local_norms + means.square().sum(1)[None]
            distances -= 2 * (local @ means.T)
            labels = distances.argmin(1)
            counts = torch.bincount(labels, minlength=k).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, labels, local)
            means = torch.where(
                counts[:, None] > 0,
                sums / counts.clamp_min(1)[:, None], means
            )

        self.means = means
        self.variances = torch.ones_like(means)
        self.mixture_weights = torch.full(
            (k,), 1.0 / k, device=self.device
        )
        for _ in range(40):
            self._refresh_gmm()
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(means)
            squares = torch.zeros_like(means)
            for start in range(0, len(local), 16384):
                x = local[start:start + 16384]
                q = self._responsibilities(x)
                counts += q.sum(0)
                sums += q.T @ x
                squares += q.T @ x.square()
            safe = counts.clamp_min(1)[:, None]
            updated_means = sums / safe
            updated_variances = (
                squares / safe - updated_means.square()
            ).clamp_min(0.045)
            active = counts[:, None] > 1
            self.means = torch.where(active, updated_means, self.means)
            self.variances = torch.where(
                active, updated_variances, self.variances
            )
            self.mixture_weights = counts.clamp_min(1)
            self.mixture_weights /= self.mixture_weights.sum()
        self._refresh_gmm()

    def _encode_orientation(self, rgb):
        x = self._project(self._descriptors(rgb))
        q = self._responsibilities(x)
        weighted = q[:, None] * self.regions[None, :, :, None]
        counts = weighted.sum(2)
        first_moment = torch.einsum("brlk,bld->brkd", weighted, x)
        second_moment = torch.einsum("brlk,bld->brkd", weighted, x.square())
        first = (
            first_moment - counts[..., None] * self.means
        ) * self.first_scale
        second = (
            second_moment - 2 * first_moment * self.means
            + counts[..., None] * self.means.square()
        ) * self.inverse_variances
        second = (second - counts[..., None]) * self.second_scale

        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = fv.sign() * (fv.abs() + 1e-12).sqrt()
        fv /= (fv.square().sum(2, keepdim=True) + 1e-12).sqrt()
        fv = fv.flatten(1) / math.sqrt(5)

        color = []
        for grid in (2, 4, 8):
            cell = 32 // grid
            pooled = rgb.reshape(
                len(rgb), 3, grid, cell, grid, cell
            ).mean((3, 5))
            color.append((pooled - 0.5).flatten(1))
        color = torch.cat(color, dim=1)
        color *= 2.0 / math.sqrt(color.shape[1])
        features = torch.cat((fv, color), dim=1)
        return features / (
            features.square().sum(1, keepdim=True) + 1e-12
        ).sqrt()

    def _encode_tensor(self, pixels):
        rgb = pixels.permute(0, 3, 1, 2).float() * (1.0 / 255.0)
        paired = torch.cat((rgb, rgb.flip(3)))
        features = self._encode_orientation(paired)
        features = (features[:len(rgb)] + features[len(rgb):]) * 0.5
        return features / (
            features.square().sum(1, keepdim=True) + 1e-12
        ).sqrt()

    def _encode(self, images):
        return self._encode_tensor(self._pixels(images))

    def _factor(self, matrix):
        matrix = (matrix + matrix.T) * 0.5
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) == 0:
            return factor
        if not bool(torch.isfinite(matrix).all().item()):
            raise ValueError("Non-finite ridge matrix.")
        jitter = float(matrix.diagonal().abs().mean().item()) * 1e-6 + 1e-6
        for _ in range(5):
            matrix.diagonal().add_(jitter)
            factor, info = torch.linalg.cholesky_ex(matrix)
            if int(info.item()) == 0:
                return factor
            jitter *= 10
        raise RuntimeError("Unable to factor ridge matrix.")

    def _solve(self, matrix, rhs):
        return torch.cholesky_solve(rhs, self._factor(matrix))

    def _kernel(self, features):
        similarity = features @ self.anchors.T
        distance = (
            features.square().sum(1, keepdim=True)
            + self.anchor_norms[None] - 2 * similarity
        ).clamp_min(0)
        base = torch.exp(-distance * self.kernel_gamma)
        return 0.5 * base + 0.5 * base.square() + 0.2 * similarity

    def _accuracy(self, scores, labels):
        return float((scores.argmax(1) == labels).float().mean().item())

    def _train_heads(self, features, encoded_labels, rng, started):
        n, dimension = features.shape
        labels = torch.as_tensor(
            encoded_labels, device=self.device, dtype=torch.long
        )
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, labels[:, None], 1)

        validation = []
        for c in range(len(self.classes)):
            members = np.flatnonzero(encoded_labels == c)
            rng.shuffle(members)
            if len(members) > 1:
                count = min(400, max(1, len(members) // 10))
                validation.extend(members[:count])
        if not validation:
            validation = [0]
        vi = torch.as_tensor(validation, device=self.device, dtype=torch.long)
        nt = n - len(validation)
        if nt < 1:
            raise ValueError("Insufficient training images.")
        vf, vt, vl = features[vi], targets[vi], labels[vi]
        feature_sum, target_sum = features.sum(0), targets.sum(0)
        mean = (feature_sum - vf.sum(0)) / nt
        target_mean = (target_sum - vt.sum(0)) / nt

        gram = features.T @ features
        rhs = features.T @ targets
        train_gram = gram - vf.T @ vf
        train_gram -= nt * torch.outer(mean, mean)
        train_rhs = rhs - vf.T @ vt - nt * torch.outer(mean, target_mean)

        best_accuracy = -1.0
        best_alpha = max(0.01, self.ridge)
        best_scores = None
        for alpha in (
            max(0.025, self.ridge * 0.1),
            max(0.1, self.ridge),
            max(0.4, self.ridge * 8),
        ):
            regularized_gram = train_gram.clone()
            regularized_gram.diagonal().add_(alpha)
            weights = self._solve(regularized_gram, train_rhs)
            scores = (vf - mean) @ weights + target_mean
            accuracy = self._accuracy(scores, vl)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_alpha = alpha
                best_scores = scores.clone()
            del regularized_gram, weights
        del train_gram, train_rhs

        full_mean, full_target_mean = feature_sum / n, target_sum / n
        gram -= n * torch.outer(full_mean, full_mean)
        rhs -= n * torch.outer(full_mean, full_target_mean)
        gram.diagonal().add_(best_alpha * n / nt)
        self.linear_weights = self._solve(gram, rhs)
        self.linear_bias = full_target_mean - full_mean @ self.linear_weights
        del gram, rhs

        self.validation_accuracy_ = best_accuracy
        self.selected_ridge_ = best_alpha
        if n < 1000 or time.monotonic() - started > 2900:
            return

        eligible = np.ones(n, dtype=bool)
        eligible[np.asarray(validation)] = False
        eligible = np.flatnonzero(eligible)
        anchor_count = min(6144, len(eligible))
        if self.device.type != "cuda":
            anchor_count = min(anchor_count, 1024)
        chosen = rng.choice(eligible, anchor_count, replace=False)
        chosen = torch.as_tensor(chosen, device=self.device)
        self.anchors = features[chosen].clone()
        self.anchor_norms = self.anchors.square().sum(1)

        pair_a = torch.as_tensor(
            rng.integers(0, n, size=min(n, 4096)), device=self.device
        )
        pair_b = torch.as_tensor(
            rng.integers(0, n, size=len(pair_a)), device=self.device
        )
        distances = (features[pair_a] - features[pair_b]).square().sum(1)
        self.kernel_gamma = 1.0 / float(
            distances.median().clamp_min(0.05).item()
        )

        anchor_kernel = self._kernel(self.anchors)
        anchor_kernel = (anchor_kernel + anchor_kernel.T) * 0.5
        anchor_kernel.diagonal().add_(0.001)
        whitening = self._factor(anchor_kernel)
        del anchor_kernel

        kernel_features = torch.empty(
            (n, anchor_count), device=self.device
        )
        for start in range(0, n, 512):
            block = self._kernel(features[start:start + 512])
            kernel_features[start:start + 512] = torch.linalg.solve_triangular(
                whitening, block.T.contiguous(), upper=False
            ).T

        vk = kernel_features[vi]
        kernel_sum = kernel_features.sum(0)
        kernel_mean = (kernel_sum - vk.sum(0)) / nt
        gram = kernel_features.T @ kernel_features
        rhs = kernel_features.T @ targets
        train_gram = gram - vk.T @ vk
        train_gram -= nt * torch.outer(kernel_mean, kernel_mean)
        train_rhs = rhs - vk.T @ vt
        train_rhs -= nt * torch.outer(kernel_mean, target_mean)

        selected_blend = 0.0
        selected_alpha = 0.1
        selected_accuracy = best_accuracy
        for alpha in (0.01, 0.05, 0.25, 1.25):
            regularized_gram = train_gram.clone()
            regularized_gram.diagonal().add_(alpha)
            beta = self._solve(regularized_gram, train_rhs)
            kernel_scores = (vk - kernel_mean) @ beta + target_mean
            for blend in (0.25, 0.5, 0.75, 1.0):
                scores = best_scores * (1 - blend) + kernel_scores * blend
                accuracy = self._accuracy(scores, vl)
                if accuracy > selected_accuracy + 1e-7:
                    selected_accuracy = accuracy
                    selected_alpha = alpha
                    selected_blend = blend
            del regularized_gram, beta
            if time.monotonic() - started > 3800:
                break

        del train_gram, train_rhs, kernel_features
        if selected_blend > 0:
            full_kernel_mean = kernel_sum / n
            gram -= n * torch.outer(full_kernel_mean, full_kernel_mean)
            rhs -= n * torch.outer(full_kernel_mean, full_target_mean)
            gram.diagonal().add_(selected_alpha * n / nt)
            whitened_beta = self._solve(gram, rhs)
            self.kernel_bias = (
                full_target_mean - full_kernel_mean @ whitened_beta
            ) * selected_blend
            self.kernel_beta = torch.linalg.solve_triangular(
                whitening.T, whitened_beta, upper=True
            ).contiguous() * selected_blend
            self.linear_weights *= 1 - selected_blend
            self.linear_bias *= 1 - selected_blend
            self.validation_accuracy_ = selected_accuracy
            self.kernel_blend_ = selected_blend
            self.kernel_ridge_ = selected_alpha
        else:
            del self.anchors, self.anchor_norms

    def _scores_tensor(self, pixels):
        features = self._encode_tensor(pixels)
        scores = features @ self.linear_weights + self.linear_bias
        if self.kernel_beta is not None:
            scores += self._kernel(features) @ self.kernel_beta + self.kernel_bias
        return scores

    def _prepare_single_inference(self, image):
        self._graph_input = self._pixels(image).clone()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores_tensor(self._graph_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._graph_scores = self._scores_tensor(self._graph_input)
        self._graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() else torch.device("cpu")
        )
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.85, self.device)
            torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        X_train = np.asarray(X_train)
        self.classes, encoded_labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        if len(encoded_labels) != len(X_train):
            raise ValueError("Image and label counts differ.")
        if not len(X_train):
            raise ValueError("Training data is empty.")
        if X_train.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC 32x32 RGB images.")

        self._cache.clear()
        self._graph = None
        self.kernel_beta = None
        self.kernel_blend_ = 0.0
        self.constant_label = None
        if len(self.classes) == 1:
            self.constant_label = self.classes[0]
            self.fit_seconds_ = time.monotonic() - started
            return self

        self._prepare_geometry()
        self._fit_dictionary(X_train, rng)
        n = len(X_train)
        first = self._encode(X_train[:min(64, n)])
        features = torch.empty(
            (n, first.shape[1]), device=self.device, dtype=torch.float32
        )
        features[:len(first)] = first
        initial_count = len(first)
        del first
        for start in range(initial_count, n, 64):
            features[start:start + 64] = self._encode(
                X_train[start:start + 64]
            )

        self._train_heads(features, encoded_labels, rng, started)
        del features
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            self._prepare_single_inference(X_train[:1])
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant_label is not None:
            return np.full(
                len(X), self.constant_label, dtype=self.classes.dtype
            )

        if len(X) == 1:
            key = X[0].tobytes()
            if key in self._cache:
                self._cache.move_to_end(key)
                return np.asarray([self._cache[key]], dtype=self.classes.dtype)
            if self._graph is not None:
                pixels = torch.from_numpy(np.ascontiguousarray(X))
                self._graph_input.copy_(pixels)
                self._graph.replay()
                index = int(self._graph_scores.argmax(1).item())
            else:
                index = int(self._scores_tensor(self._pixels(X)).argmax(1).item())
            prediction = self.classes[index]
            self._cache[key] = prediction
            if len(self._cache) > 2048:
                self._cache.popitem(last=False)
            return np.asarray([prediction], dtype=self.classes.dtype)

        predictions = []
        for start in range(0, len(X), 64):
            pixels = self._pixels(X[start:start + 64])
            scores = self._scores_tensor(pixels)
            indices = scores.argmax(1).cpu().numpy()
            predictions.append(self.classes[indices])
        return np.concatenate(predictions)
