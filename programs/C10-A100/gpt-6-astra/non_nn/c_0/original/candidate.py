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

    def _pixels(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _prepare_geometry(self):
        corners = [[], [], [], []]
        areas = []
        centers = []
        for cell in (2, 3, 4):
            starts = torch.arange(
                0, 33 - 4 * cell, 4, device=self.device
            )
            yy, xx = torch.meshgrid(starts, starts, indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            offsets = torch.arange(4, device=self.device) * cell
            oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
            y0 = yy[:, None] + oy.flatten()[None]
            x0 = xx[:, None] + ox.flatten()[None]
            corners[0].append(y0 * 33 + x0)
            corners[1].append((y0 + cell) * 33 + x0)
            corners[2].append(y0 * 33 + x0 + cell)
            corners[3].append((y0 + cell) * 33 + x0 + cell)
            areas.append(torch.full(
                (len(yy), 1), float(cell * cell), device=self.device
            ))
            centers.append(torch.stack(
                (yy + 2 * cell, xx + 2 * cell), dim=1
            ))
        self.corners = [
            torch.cat(parts, dim=0).flatten() for parts in corners
        ]
        self.areas = torch.cat(areas, dim=0)[None, :, :, None]
        locations = torch.cat(centers, dim=0)
        self.local_count = len(locations)
        regions = [torch.ones(self.local_count, device=self.device)]
        for bottom, right in ((False, False), (False, True),
                              (True, False), (True, True)):
            regions.append((
                ((locations[:, 0] >= 16) == bottom)
                & ((locations[:, 1] >= 16) == right)
            ).float())
        self.regions = torch.stack(regions)
        self.regions /= self.regions.sum(1, keepdim=True)

    def _descriptors(self, rgb):
        gray = (
            rgb[:, 0] * 0.299 + rgb[:, 1] * 0.587 + rgb[:, 2] * 0.114
        )
        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
        gx[:, :, 1:-1] = (gray[:, :, 2:] - gray[:, :, :-2]) * 0.5
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]
        magnitude = torch.sqrt(gx.square() + gy.square() + 1e-12)
        angle = torch.remainder(torch.atan2(gy, gx), 2.0 * math.pi)
        angle *= 4.0 / math.pi
        lower = angle.floor().long()
        fraction = angle - lower
        hog = torch.zeros(
            (len(rgb), 8, 32, 32), device=self.device
        )
        hog.scatter_add_(
            1, (lower % 8).unsqueeze(1),
            (magnitude * (1.0 - fraction)).unsqueeze(1)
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
        a, b, c, d = self.corners
        pooled = (
            integral[:, :, d] - integral[:, :, b]
            - integral[:, :, c] + integral[:, :, a]
        )
        pooled = pooled.transpose(1, 2).reshape(
            len(rgb), self.local_count, 16, 14
        ) / self.areas
        h = pooled[..., :8].flatten(2).clamp_min_(0)
        h /= torch.sqrt(h.square().sum(2, keepdim=True) + 1e-10)
        h = h.clamp(max=0.2)
        h /= h.sum(2, keepdim=True).clamp_min(1e-8)
        h = h.sqrt()
        color_cells = pooled[..., 8:].reshape(
            len(rgb), self.local_count, 2, 2, 2, 2, 6
        ).mean((3, 5)).reshape(len(rgb), self.local_count, 4, 6)
        color = color_cells[..., :3]
        std = (
            color_cells[..., 3:] - color.square()
        ).clamp_min(0).add_(1e-5).sqrt_()
        return torch.cat((
            h,
            (color - 0.5).flatten(2) * 0.65,
            std.flatten(2) * 0.65,
        ), dim=2)

    def _project(self, descriptors):
        return descriptors @ self.projection + self.projection_bias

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
        indices = rng.choice(len(X), min(len(X), 3000), replace=False)
        samples = []
        for start in range(0, len(indices), 64):
            rgb = self._pixels(X[indices[start:start + 64]])
            local = self._descriptors(rgb).reshape(-1, 152)
            selected = torch.randperm(
                len(local), generator=self.generator, device=self.device
            )[:min(len(local), 3000)]
            samples.append(local[selected])
        samples = torch.cat(samples)
        if len(samples) > 130000:
            selected = torch.randperm(
                len(samples), generator=self.generator, device=self.device
            )[:130000]
            samples = samples[selected]
        mean = samples.mean(0)
        centered = samples - mean
        covariance = centered.T @ centered / max(1, len(samples) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.dims = min(max(1, self.dims), samples.shape[1])
        values = eigenvalues[-self.dims:].clamp_min(1e-7)
        floor = values.mean() * 0.015
        self.projection = (
            eigenvectors[:, -self.dims:] / (values + floor).sqrt()
        ).contiguous()
        self.projection_bias = -mean @ self.projection
        local = self._project(samples).contiguous()
        del samples, centered

        k = min(max(1, self.components), len(local))
        self.components = k
        selection = torch.randperm(
            len(local), generator=self.generator, device=self.device
        )
        means = local[selection[:k]].clone()
        squared = local.square().sum(1, keepdim=True)
        for _ in range(24):
            assignment = (
                squared + means.square().sum(1)[None]
                - 2.0 * local @ means.T
            ).argmin(1)
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignment, local)
            counts = torch.bincount(assignment, minlength=k).float()
            means = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None],
                means,
            )
        residual = local - means[assignment]
        variances = torch.zeros_like(means)
        variances.index_add_(0, assignment, residual.square())
        self.means = means
        self.variances = (
            variances / counts.clamp_min(1)[:, None]
        ).clamp_min(0.06)
        self.mixture_weights = counts.clamp_min(1)
        self.mixture_weights /= self.mixture_weights.sum()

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
            updated = sums / safe
            variance = (squares / safe - updated.square()).clamp_min(0.04)
            active = counts[:, None] > 1
            self.means = torch.where(active, updated, self.means)
            self.variances = torch.where(active, variance, self.variances)
            self.mixture_weights = counts.clamp_min(1)
            self.mixture_weights /= self.mixture_weights.sum()
        self._refresh_gmm()

    def _encode_orientation(self, rgb):
        x = self._project(self._descriptors(rgb))
        q = self._responsibilities(x)
        weighted = (
            q[:, None] * self.regions[None, :, :, None]
        ).transpose(2, 3)
        count = weighted.sum(3)
        moments = torch.matmul(
            weighted, torch.cat((x, x.square()), dim=2)[:, None]
        )
        first_moment, second_moment = moments.split(self.dims, dim=-1)
        first = (
            first_moment - count[..., None] * self.means
        ) * self.first_scale
        second = (
            (
                second_moment - 2.0 * first_moment * self.means
                + count[..., None] * self.means.square()
            ) * self.inverse_variances - count[..., None]
        ) * self.second_scale
        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = fv.sign() * fv.abs().clamp_min(1e-15).sqrt()
        fv /= fv.square().sum(2, keepdim=True).clamp_min(1e-12).sqrt()
        fv = fv.flatten(1) / math.sqrt(5.0)
        colors = []
        for grid in (2, 4, 8):
            cell = 32 // grid
            pooled = rgb.reshape(
                len(rgb), 3, grid, cell, grid, cell
            ).mean((3, 5))
            colors.append(
                (pooled - 0.5).flatten(1) / math.sqrt(3 * grid * grid)
            )
        color = torch.cat(colors, dim=1) * 0.8
        features = torch.cat((fv, color), dim=1)
        return features / features.square().sum(
            1, keepdim=True
        ).clamp_min(1e-12).sqrt()

    def _encode(self, images):
        rgb = self._pixels(images)
        features = self._encode_orientation(
            torch.cat((rgb, rgb.flip(3)), dim=0)
        )
        features = (features[:len(rgb)] + features[len(rgb):]) * 0.5
        return features / features.square().sum(
            1, keepdim=True
        ).clamp_min(1e-12).sqrt()

    def _solve(self, matrix, rhs):
        matrix = (matrix + matrix.T) * 0.5
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            matrix.diagonal().add_(
                matrix.diagonal().abs().mean().clamp_min(1) * 1e-4
            )
            factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, factor)

    def _kernel(self, features):
        similarity = features @ self.anchors.T
        distance = (
            features.square().sum(1, keepdim=True)
            + self.anchor_norms[None] - 2.0 * similarity
        ).clamp_min_(0)
        base = torch.exp(-self.kernel_gamma * distance)
        return 0.5 * base + 0.5 * base.square() + 0.15 * similarity

    def _accuracy(self, scores, labels):
        return float((scores.argmax(1) == labels).float().mean().item())

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                min(0.85, (total - reserve) / total)
            )
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        X_train = np.asarray(X_train)
        self.classes, encoded_labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded_labels)
        if n == 0 or len(X_train) != n:
            raise ValueError("Training images and labels must have matching nonzero lengths.")
        self._cache.clear()
        self.kernel_beta = None
        self.kernel_blend = 0.0
        self.constant_label = None
        if len(self.classes) == 1:
            self.constant_label = self.classes[0]
            self.fit_seconds_ = time.monotonic() - started
            return self

        self._prepare_geometry()
        self._fit_dictionary(X_train, rng)
        first = self._encode(X_train[:min(64, n)])
        dimension = first.shape[1]
        features = torch.empty(
            (n, dimension), device=self.device, dtype=torch.float32
        )
        features[:len(first)] = first
        for start in range(len(first), n, 64):
            features[start:start + 64] = self._encode(
                X_train[start:start + 64]
            )
        del first

        labels = torch.as_tensor(
            encoded_labels, dtype=torch.long, device=self.device
        )
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device
        )
        targets.scatter_(1, labels[:, None], 1.0)
        validation = []
        for class_index in range(len(self.classes)):
            members = np.flatnonzero(encoded_labels == class_index)
            rng.shuffle(members)
            if len(members) > 1:
                count = min(350, max(1, len(members) // 10))
                validation.extend(members[:count].tolist())
        if not validation:
            validation = [0]
        validation_np = np.asarray(validation, dtype=np.int64)
        vi = torch.as_tensor(validation_np, device=self.device)
        nv = len(validation)
        nt = n - nv
        vf = features[vi]
        vy = targets[vi]
        vl = labels[vi]
        total_sum = features.sum(0)
        target_sum = targets.sum(0)
        train_mean = (total_sum - vf.sum(0)) / nt
        train_target_mean = (target_sum - vy.sum(0)) / nt
        gram = features.T @ features
        rhs = features.T @ targets
        train_gram = gram - vf.T @ vf
        train_gram -= nt * torch.outer(train_mean, train_mean)
        train_rhs = rhs - vf.T @ vy
        train_rhs -= nt * torch.outer(train_mean, train_target_mean)

        best_accuracy = -1.0
        best_alpha = max(0.01, self.ridge * 0.2)
        best_scores = None
        candidates = (
            max(0.01, self.ridge * 0.2),
            max(0.05, self.ridge),
            max(0.25, self.ridge * 5.0),
        )
        for alpha in candidates:
            matrix = train_gram.clone()
            matrix.diagonal().add_(alpha)
            weights = self._solve(matrix, train_rhs)
            scores = (vf - train_mean) @ weights + train_target_mean
            accuracy = self._accuracy(scores, vl)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_alpha = alpha
                best_scores = scores.clone()
            del matrix, weights
            if time.monotonic() - started > 2800:
                break
        del train_gram, train_rhs

        self.target_mean = target_sum / n
        feature_mean = total_sum / n
        gram -= n * torch.outer(feature_mean, feature_mean)
        rhs -= n * torch.outer(feature_mean, self.target_mean)
        gram.diagonal().add_(best_alpha * n / nt)
        self.linear_weights = self._solve(gram, rhs)
        self.linear_bias = self.target_mean - feature_mean @ self.linear_weights
        del gram, rhs, vf

        remaining = 4200 - (time.monotonic() - started)
        if remaining > 600 and n >= 1000:
            anchor_count = min(4096, nt)
            if self.device.type != "cuda":
                anchor_count = min(1024, anchor_count)
            eligible = np.ones(n, dtype=bool)
            eligible[validation_np] = False
            chosen = rng.choice(
                np.flatnonzero(eligible), anchor_count, replace=False
            )
            self.anchors = features[
                torch.as_tensor(chosen, device=self.device)
            ].clone()
            self.anchor_norms = self.anchors.square().sum(1)
            pair_a = torch.as_tensor(
                rng.integers(0, n, 2048), device=self.device
            )
            pair_b = torch.as_tensor(
                rng.integers(0, n, 2048), device=self.device
            )
            distances = (
                features[pair_a] - features[pair_b]
            ).square().sum(1)
            self.kernel_gamma = float(
                1.5 / distances.median().clamp_min(0.05).item()
            )

            anchor_kernel = self._kernel(self.anchors)
            anchor_kernel = (anchor_kernel + anchor_kernel.T) * 0.5
            eigenvalues, eigenvectors = torch.linalg.eigh(anchor_kernel)
            keep = eigenvalues > eigenvalues[-1] * 1e-7
            transform = (
                eigenvectors[:, keep]
                / eigenvalues[keep].clamp_min(1e-5).sqrt()[None]
            ).contiguous()
            del eigenvalues, eigenvectors, anchor_kernel
            kernel_features = torch.empty(
                (n, transform.shape[1]), device=self.device
            )
            for start in range(0, n, 512):
                kernel_features[start:start + 512] = (
                    self._kernel(features[start:start + 512]) @ transform
                )
            vk = kernel_features[vi]
            kernel_sum = kernel_features.sum(0)
            km = (kernel_sum - vk.sum(0)) / nt
            kg = kernel_features.T @ kernel_features
            kr = kernel_features.T @ targets
            tg = kg - vk.T @ vk - nt * torch.outer(km, km)
            tr = (
                kr - vk.T @ vy
                - nt * torch.outer(km, train_target_mean)
            )
            values, vectors = torch.linalg.eigh((tg + tg.T) * 0.5)
            values.clamp_min_(0)
            rotated_rhs = vectors.T @ tr
            rotated_validation = (vk - km) @ vectors
            selected_alpha = 0.1
            selected_blend = 0.0
            selected_accuracy = best_accuracy
            for alpha in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
                ks = (
                    rotated_validation
                    @ (rotated_rhs / (values[:, None] + alpha))
                    + train_target_mean
                )
                for blend in (0.25, 0.5, 0.75, 1.0):
                    scores = best_scores * (1.0 - blend) + ks * blend
                    accuracy = self._accuracy(scores, vl)
                    if accuracy > selected_accuracy + 1e-7:
                        selected_accuracy = accuracy
                        selected_alpha = alpha
                        selected_blend = blend
            del tg, tr, values, vectors, rotated_rhs, rotated_validation
            if selected_blend > 0:
                kernel_mean = kernel_sum / n
                kg -= n * torch.outer(kernel_mean, kernel_mean)
                kr -= n * torch.outer(kernel_mean, self.target_mean)
                kg.diagonal().add_(selected_alpha * n / nt)
                weights = self._solve(kg, kr)
                self.kernel_beta = (transform @ weights).contiguous()
                self.kernel_bias = self.target_mean - kernel_mean @ weights
                self.kernel_blend = selected_blend
                del weights
            else:
                del self.anchors, self.anchor_norms
            del kernel_features, kg, kr, transform, vk

        del features, targets
        self.linear_weights = self.linear_weights.contiguous()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.fit_seconds_ = time.monotonic() - started
        self.validation_accuracy_ = (
            selected_accuracy
            if self.kernel_beta is not None
            else best_accuracy
        )
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant_label is not None:
            return np.full(len(X), self.constant_label, dtype=self.classes.dtype)
        if len(X) == 1:
            key = X[0].tobytes()
            if key in self._cache:
                self._cache.move_to_end(key)
                return np.asarray([self._cache[key]], dtype=self.classes.dtype)
        result = []
        for start in range(0, len(X), 64):
            features = self._encode(X[start:start + 64])
            scores = features @ self.linear_weights + self.linear_bias
            if self.kernel_beta is not None:
                kernel_scores = (
                    self._kernel(features) @ self.kernel_beta + self.kernel_bias
                )
                scores = (
                    (1.0 - self.kernel_blend) * scores
                    + self.kernel_blend * kernel_scores
                )
            result.append(self.classes[scores.argmax(1).cpu().numpy()])
        predictions = np.concatenate(result)
        if len(X) == 1:
            self._cache[key] = predictions[0]
            if len(self._cache) > 4096:
                self._cache.popitem(last=False)
        return predictions
