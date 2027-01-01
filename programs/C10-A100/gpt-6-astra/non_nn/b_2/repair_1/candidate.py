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
        corners = [[], [], [], []]
        locations = []
        areas = []
        for cell in (2, 3, 4):
            starts = torch.arange(0, 33 - 4 * cell, 4, device=self.device)
            yy, xx = torch.meshgrid(starts, starts, indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            oy, ox = torch.meshgrid(
                torch.arange(4, device=self.device),
                torch.arange(4, device=self.device),
                indexing="ij",
            )
            y = yy[:, None] + cell * oy.flatten()[None]
            x = xx[:, None] + cell * ox.flatten()[None]
            corners[0].append(y * 33 + x)
            corners[1].append((y + cell) * 33 + x)
            corners[2].append(y * 33 + x + cell)
            corners[3].append((y + cell) * 33 + x + cell)
            locations.append(torch.stack((yy + 2 * cell, xx + 2 * cell), 1))
            areas.append(torch.full(
                (len(yy), 1, 1), float(cell * cell), device=self.device
            ))

        self.corners = [torch.cat(items) for items in corners]
        self.areas = torch.cat(areas)[None]
        locations = torch.cat(locations)
        regions = [torch.ones(len(locations), device=self.device)]
        for bottom, right in ((False, False), (False, True),
                              (True, False), (True, True)):
            regions.append((
                ((locations[:, 0] >= 16) == bottom)
                & ((locations[:, 1] >= 16) == right)
            ).float())
        self.regions = torch.stack(regions)
        self.regions /= self.regions.sum(1, keepdim=True)

    def _pixels(self, images):
        images = torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        )
        return images.permute(0, 3, 1, 2).float() / 255.0

    def _descriptors(self, rgb):
        gray = rgb[:, 0] * 0.299 + rgb[:, 1] * 0.587 + rgb[:, 2] * 0.114
        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
        gx[:, :, 1:-1] = (gray[:, :, 2:] - gray[:, :, :-2]) * 0.5
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.remainder(torch.atan2(gy, gx), math.pi) * (8 / math.pi)
        lower = angle.floor().long()
        fraction = angle - lower
        hog = torch.zeros(
            (len(rgb), 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hog.scatter_add_(
            1, (lower % 8)[:, None],
            (magnitude * (1 - fraction))[:, None],
        )
        hog.scatter_add_(
            1, ((lower + 1) % 8)[:, None],
            (magnitude * fraction)[:, None],
        )

        maps = torch.cat((hog, rgb, rgb.square()), 1)
        integral = torch.zeros(
            (len(rgb), 14, 33, 33), device=self.device
        )
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        integral = integral.flatten(2)
        a, b, c, d = self.corners
        cells = (
            integral[:, :, d] - integral[:, :, b]
            - integral[:, :, c] + integral[:, :, a]
        ).permute(0, 2, 3, 1) / self.areas

        h = cells[..., :8].flatten(2).clamp_min(0)
        h = h / (h.square().sum(2, keepdim=True) + 1e-8).sqrt()
        h = h.clamp(max=0.2)
        h = (h / h.sum(2, keepdim=True).clamp_min(1e-8)).sqrt()

        coarse = cells[..., 8:].reshape(
            len(rgb), cells.shape[1], 2, 2, 2, 2, 6
        ).mean((3, 5)).flatten(2, 3)
        color = coarse[..., :3]
        std = (
            (coarse[..., 3:] - color.square()).clamp_min(0) + 1e-5
        ).sqrt()
        return torch.cat((
            h,
            (color - 0.5).flatten(2) * 1.5,
            std.flatten(2) * 1.5,
        ), 2)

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
            + self.log_constants,
            dim=-1,
        )

    def _fit_dictionary(self, X, rng):
        count = min(len(X), 3000)
        indices = rng.choice(len(X), count, replace=False)
        samples = []
        for start in range(0, count, 64):
            rgb = self._pixels(X[indices[start:start + 64]])
            local = self._descriptors(rgb).flatten(0, 1)
            selected = torch.randperm(
                len(local), generator=self.generator, device=self.device
            )[:4000]
            samples.append(local[selected])
        samples = torch.cat(samples)
        if len(samples) > 160000:
            samples = samples[torch.randperm(
                len(samples), generator=self.generator, device=self.device
            )[:160000]]

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(samples) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.dims = min(self.dims, samples.shape[1])
        eigenvalues = eigenvalues[-self.dims:]
        floor = eigenvalues[-1] * 0.005 + 1e-5
        self.pca_projection = (
            eigenvectors[:, -self.dims:] / eigenvalues.clamp_min(floor).sqrt()
        )
        local = self._project(samples).contiguous()
        del samples, centered

        k = min(self.components, len(local))
        self.components = k
        selected = torch.randperm(
            len(local), generator=self.generator, device=self.device
        )[:k]
        means = local[selected].clone()
        norms = local.square().sum(1, keepdim=True)
        for _ in range(22):
            assignments = (
                norms + means.square().sum(1)[None] - 2 * local @ means.T
            ).argmin(1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignments, local)
            means = torch.where(
                counts[:, None] > 0,
                sums / counts[:, None].clamp_min(1),
                means,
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
            safe_counts = counts.clamp_min(1)
            updated_means = sums / safe_counts[:, None]
            updated_variances = (
                squares / safe_counts[:, None] - updated_means.square()
            ).clamp_min(0.04)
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
        count = weighted.sum(2)
        first_moment = torch.einsum("brlk,bld->brkd", weighted, x)
        second_moment = torch.einsum(
            "brlk,bld->brkd", weighted, x.square()
        )
        first = (
            first_moment - count[..., None] * self.means
        ) * self.first_scale
        second = (
            second_moment - 2 * first_moment * self.means
            + count[..., None] * self.means.square()
        ) * self.inverse_variances - count[..., None]
        second *= self.second_scale

        fv = torch.cat((first, second), -1).flatten(2)
        fv = fv.sign() * (fv.abs() + 1e-12).sqrt()
        fv /= (fv.square().sum(2, keepdim=True) + 1e-12).sqrt()
        fv = fv.flatten(1) / math.sqrt(5)

        colors = []
        for grid in (4, 8):
            cell = 32 // grid
            pooled = rgb.reshape(
                len(rgb), 3, grid, cell, grid, cell
            ).mean((3, 5))
            colors.append((pooled - 0.5).flatten(1))
        color = torch.cat(colors, 1)
        color *= 2 / math.sqrt(color.shape[1])
        features = torch.cat((fv, color), 1)
        return features / (
            features.square().sum(1, keepdim=True) + 1e-12
        ).sqrt()

    def _encode_rgb(self, rgb):
        paired = torch.cat((rgb, rgb.flip(3)))
        features = self._encode_orientation(paired)
        features = (features[:len(rgb)] + features[len(rgb):]) * 0.5
        return features / (
            features.square().sum(1, keepdim=True) + 1e-12
        ).sqrt()

    def _encode(self, images):
        return self._encode_rgb(self._pixels(images))

    def _solve(self, matrix, rhs):
        matrix = (matrix + matrix.T) * 0.5
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            if not bool(torch.isfinite(matrix).all().item()):
                raise ValueError("Non-finite ridge system.")
            matrix.diagonal().add_(
                matrix.diagonal().abs().mean().clamp_min(1) * 1e-5
            )
            factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, factor)

    def _kernel(self, features):
        similarity = features @ self.anchors.T
        distance = (
            features.square().sum(1, keepdim=True)
            + self.anchor_norms[None] - 2 * similarity
        ).clamp_min(0)
        base = torch.exp(-self.kernel_gamma * distance)
        return 0.5 * base + 0.5 * base.square() + 0.2 * similarity

    def _scores_rgb(self, rgb):
        features = self._encode_rgb(rgb)
        scores = features @ self.linear_weights + self.linear_bias
        if self.kernel_beta is not None:
            scores += self._kernel(features) @ self.kernel_beta + self.kernel_bias
        return scores

    def _prepare_single_inference(self):
        self._graph = None
        if self.device.type != "cuda":
            return
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                rgb = self._graph_input.permute(0, 3, 1, 2).float() / 255.0
                self._scores_rgb(rgb)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            rgb = self._graph_input.permute(0, 3, 1, 2).float() / 255.0
            self._graph_prediction = self._scores_rgb(rgb).argmax(1)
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
        torch.set_float32_matmul_precision("highest")
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        X_train = np.asarray(X_train)
        self.classes, encoded_labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded_labels)
        if not n:
            raise ValueError("Empty training set.")
        self._cache.clear()
        self._graph = None
        self.kernel_beta = None
        self.kernel_blend = 0.0
        self.constant_label = None
        if len(self.classes) == 1:
            self.constant_label = self.classes[0]
            self.fit_seconds_ = time.monotonic() - started
            return self

        self._prepare_geometry()
        self._fit_dictionary(X_train, rng)
        first = self._encode(X_train[:min(n, 64)])
        features = torch.empty(
            (n, first.shape[1]), device=self.device, dtype=torch.float32
        )
        features[:len(first)] = first
        for start in range(len(first), n, 64):
            features[start:start + 64] = self._encode(
                X_train[start:start + 64]
            )
        del first

        labels = torch.as_tensor(
            encoded_labels, device=self.device, dtype=torch.long
        )
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, labels[:, None], 1)

        validation = []
        for label in range(len(self.classes)):
            members = np.flatnonzero(encoded_labels == label)
            rng.shuffle(members)
            if len(members) > 1:
                count = min(max(1, len(members) // 10), 350)
                validation.extend(members[:count].tolist())
        if not validation:
            validation = [0]
        vi = torch.as_tensor(validation, device=self.device, dtype=torch.long)
        nt = n - len(validation)
        if nt < 1:
            raise ValueError("Insufficient training images.")

        vf = features[vi]
        vt = targets[vi]
        vl = labels[vi]
        feature_sum = features.sum(0)
        target_sum = targets.sum(0)
        train_mean = (feature_sum - vf.sum(0)) / nt
        train_target_mean = (target_sum - vt.sum(0)) / nt
        full_mean = feature_sum / n
        full_target_mean = target_sum / n

        gram = features.T @ features
        rhs = features.T @ targets
        train_gram = gram - vf.T @ vf
        train_gram -= nt * torch.outer(train_mean, train_mean)
        train_rhs = rhs - vf.T @ vt
        train_rhs -= nt * torch.outer(train_mean, train_target_mean)

        best_correct = -1
        best_alpha = max(0.05, self.ridge * 0.1)
        best_scores = None
        for alpha in (
            max(0.05, self.ridge * 0.1),
            max(0.2, self.ridge * 0.5),
            max(1.0, self.ridge * 2.5),
        ):
            matrix = train_gram.clone()
            matrix.diagonal().add_(alpha)
            weights = self._solve(matrix, train_rhs)
            scores = (vf - train_mean) @ weights + train_target_mean
            correct = int((scores.argmax(1) == vl).sum().item())
            if correct > best_correct:
                best_correct = correct
                best_alpha = alpha
                best_scores = scores.clone()
            del matrix, weights
        del train_gram, train_rhs

        gram -= n * torch.outer(full_mean, full_mean)
        rhs -= n * torch.outer(full_mean, full_target_mean)
        gram.diagonal().add_(best_alpha * n / nt)
        self.linear_weights = self._solve(gram, rhs)
        self.linear_bias = full_target_mean - full_mean @ self.linear_weights
        self.validation_accuracy_ = best_correct / len(validation)
        del gram, rhs

        remaining = 4200 - (time.monotonic() - started)
        if remaining > 650 and n >= 1000:
            anchor_count = min(6144, nt)
            if self.device.type != "cuda":
                anchor_count = min(anchor_count, 1024)
            if remaining < 1200:
                anchor_count = min(anchor_count, 4096)

            eligible = np.ones(n, dtype=bool)
            eligible[np.asarray(validation)] = False
            chosen = rng.choice(
                np.flatnonzero(eligible), anchor_count, replace=False
            )
            self.anchors = features[torch.as_tensor(
                chosen, device=self.device, dtype=torch.long
            )].clone()
            self.anchor_norms = self.anchors.square().sum(1)
            pa = torch.as_tensor(
                rng.integers(n, size=min(n, 4096)), device=self.device
            )
            pb = torch.as_tensor(
                rng.integers(n, size=len(pa)), device=self.device
            )
            distances = (features[pa] - features[pb]).square().sum(1)
            self.kernel_gamma = float(
                1.0 / distances.median().clamp_min(0.05).item()
            )
            kernel_features = torch.empty(
                (n, anchor_count), device=self.device
            )
            for start in range(0, n, 256):
                kernel_features[start:start + 256] = self._kernel(
                    features[start:start + 256]
                )

            anchor_kernel = self._kernel(self.anchors).double()
            anchor_kernel = (anchor_kernel + anchor_kernel.T) * 0.5
            anchor_kernel.diagonal().add_(1e-3)

            kernel_sum = kernel_features.sum(0, dtype=torch.float64)
            vk = kernel_features[vi].double()
            train_kernel_mean = (kernel_sum - vk.sum(0)) / nt
            kernel_gram = torch.zeros(
                (anchor_count, anchor_count),
                device=self.device, dtype=torch.float64,
            )
            kernel_rhs = torch.zeros(
                (anchor_count, len(self.classes)),
                device=self.device, dtype=torch.float64,
            )
            for start in range(0, n, 2048):
                block = kernel_features[start:start + 2048].double()
                kernel_gram.addmm_(block.T, block)
                kernel_rhs.addmm_(block.T, targets[start:start + 2048].double())

            training_gram = kernel_gram - vk.T @ vk
            training_gram -= nt * torch.outer(
                train_kernel_mean, train_kernel_mean
            )
            training_rhs = kernel_rhs - vk.T @ vt.double()
            training_rhs -= nt * torch.outer(
                train_kernel_mean, train_target_mean.double()
            )

            selected_alpha = 0.1
            selected_blend = 0.0
            selected_correct = best_correct
            for alpha in (0.01, 0.1, 1.0):
                matrix = training_gram + alpha * anchor_kernel
                matrix.diagonal().add_(1e-6)
                beta = self._solve(matrix, training_rhs)
                scores = (
                    (vk - train_kernel_mean) @ beta
                    + train_target_mean.double()
                ).float()
                for blend in (0.25, 0.5, 0.75, 1.0):
                    combined = best_scores * (1 - blend) + scores * blend
                    correct = int((combined.argmax(1) == vl).sum().item())
                    if correct > selected_correct:
                        selected_correct = correct
                        selected_alpha = alpha
                        selected_blend = blend
                del matrix, beta
                if time.monotonic() - started > 3700:
                    break

            if selected_blend:
                kernel_mean = kernel_sum / n
                kernel_gram -= n * torch.outer(kernel_mean, kernel_mean)
                kernel_rhs -= n * torch.outer(
                    kernel_mean, full_target_mean.double()
                )
                kernel_gram += selected_alpha * n / nt * anchor_kernel
                kernel_gram.diagonal().add_(1e-6)
                beta = self._solve(kernel_gram, kernel_rhs)
                bias = full_target_mean.double() - kernel_mean @ beta
                self.kernel_beta = (beta * selected_blend).float()
                self.kernel_bias = (bias * selected_blend).float()
                self.linear_weights *= 1 - selected_blend
                self.linear_bias *= 1 - selected_blend
                self.kernel_blend = selected_blend
                self.validation_accuracy_ = selected_correct / len(validation)
            else:
                del self.anchors, self.anchor_norms

            del kernel_features, kernel_gram, kernel_rhs
            del training_gram, training_rhs, anchor_kernel, vk

        del features, targets, vf, vt
        self._prepare_single_inference()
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
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return np.asarray([cached], dtype=self.classes.dtype)
            if self._graph is not None:
                self._graph_input.copy_(torch.from_numpy(
                    np.ascontiguousarray(X)
                ))
                self._graph.replay()
                index = int(self._graph_prediction.item())
            else:
                index = int(self._scores_rgb(self._pixels(X)).argmax(1).item())
            label = self.classes[index]
            self._cache[key] = label
            if len(self._cache) > 12000:
                self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        result = []
        for start in range(0, len(X), 64):
            scores = self._scores_rgb(self._pixels(X[start:start + 64]))
            result.append(self.classes[scores.argmax(1).cpu().numpy()])
        return np.concatenate(result)
