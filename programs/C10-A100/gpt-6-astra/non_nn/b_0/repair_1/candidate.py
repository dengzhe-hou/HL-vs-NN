import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=40, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self._cache = OrderedDict()

    def _prepare_geometry(self):
        rectangles = [[], [], [], []]
        centers = []
        for cell in (2, 3, 4, 6):
            starts = torch.arange(
                0, 33 - 4 * cell, 4, device=self.device
            )
            yy, xx = torch.meshgrid(starts, starts, indexing="ij")
            yy = yy.flatten()
            xx = xx.flatten()
            offsets = torch.arange(4, device=self.device) * cell
            oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
            y0 = yy[:, None] + oy.flatten()[None]
            x0 = xx[:, None] + ox.flatten()[None]
            rectangles[0].append(y0 * 33 + x0)
            rectangles[1].append((y0 + cell) * 33 + x0)
            rectangles[2].append(y0 * 33 + x0 + cell)
            rectangles[3].append((y0 + cell) * 33 + x0 + cell)
            centers.append(torch.stack((yy + 2 * cell, xx + 2 * cell), 1))

        self.rectangles = [
            torch.cat(parts, 0).flatten() for parts in rectangles
        ]
        centers = torch.cat(centers, 0)
        self.local_count = len(centers)

        areas = []
        for cell in (2, 3, 4, 6):
            count = len(range(0, 33 - 4 * cell, 4)) ** 2
            areas.extend([float(cell * cell)] * count)
        self.cell_areas = torch.tensor(
            areas, device=self.device
        )[None, None, :, None]

        regions = [torch.ones(self.local_count, device=self.device)]
        for bottom, right in ((False, False), (False, True),
                              (True, False), (True, True)):
            regions.append((
                ((centers[:, 0] >= 16) == bottom)
                & ((centers[:, 1] >= 16) == right)
            ).float())
        self.regions = torch.stack(regions)
        self.regions /= self.regions.sum(1, keepdim=True)

    def _pixels(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _descriptors(self, rgb):
        gray = (
            0.299 * rgb[:, 0]
            + 0.587 * rgb[:, 1]
            + 0.114 * rgb[:, 2]
        )
        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
        gx[:, :, 1:-1] = 0.5 * (gray[:, :, 2:] - gray[:, :, :-2])
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = 0.5 * (gray[:, 2:] - gray[:, :-2])
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = torch.sqrt(gx.square() + gy.square() + 1e-12)
        angle = torch.remainder(torch.atan2(gy, gx), math.pi)
        angle = angle * (8.0 / math.pi)
        lower = angle.floor().long()
        fraction = angle - lower

        hog = torch.zeros(
            (len(rgb), 8, 32, 32), device=self.device
        )
        hog.scatter_add_(
            1, (lower % 8).unsqueeze(1),
            (magnitude * (1.0 - fraction)).unsqueeze(1),
        )
        hog.scatter_add_(
            1, ((lower + 1) % 8).unsqueeze(1),
            (magnitude * fraction).unsqueeze(1),
        )

        maps = torch.cat((hog, rgb, rgb.square()), 1)
        integral = torch.zeros(
            (len(rgb), 14, 33, 33), device=self.device
        )
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        integral = integral.flatten(2)
        a, b, c, d = self.rectangles
        cells = (
            integral.index_select(2, d)
            - integral.index_select(2, b)
            - integral.index_select(2, c)
            + integral.index_select(2, a)
        ).reshape(len(rgb), 14, self.local_count, 16)
        cells = cells / self.cell_areas

        h = cells[:, :8].permute(0, 2, 3, 1).flatten(2)
        h = h.clamp_min_(0)
        h = h / torch.sqrt(h.square().sum(2, keepdim=True) + 1e-10)
        h = h.clamp(max=0.2)
        h = torch.sqrt(
            h / h.sum(2, keepdim=True).clamp_min(1e-8) + 1e-10
        )

        color_cells = cells[:, 8:].reshape(
            len(rgb), 6, self.local_count, 2, 2, 2, 2
        ).mean((4, 6))
        color_cells = color_cells.permute(0, 2, 3, 4, 1).flatten(2, 3)
        mean = color_cells[..., :3]
        std = torch.sqrt(
            (color_cells[..., 3:] - mean.square()).clamp_min(0) + 1e-5
        )
        return torch.cat((
            2.0 * h,
            2.0 * (mean - 0.5).flatten(2),
            2.0 * std.flatten(2),
        ), 2)

    def _project(self, descriptors):
        return descriptors @ self.pca_projection + self.pca_bias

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
        logits = (
            x @ self.mean_inverse_variances.T
            - 0.5 * (x.square() @ self.inverse_variances.T)
            + self.log_constants
        )
        return logits.softmax(-1)

    def _fit_dictionary(self, images, rng):
        count = min(len(images), 3000)
        indices = rng.choice(len(images), count, replace=False)
        pieces = []
        for start in range(0, count, 64):
            rgb = self._pixels(images[indices[start:start + 64]])
            flip = torch.rand(
                len(rgb), device=self.device, generator=self.generator
            ) < 0.5
            rgb[flip] = rgb[flip].flip(3)
            descriptors = self._descriptors(rgb).reshape(-1, 152)
            selected = torch.randperm(
                len(descriptors), device=self.device,
                generator=self.generator,
            )[:min(3000, len(descriptors))]
            pieces.append(descriptors[selected])

        samples = torch.cat(pieces)
        if len(samples) > 130000:
            selected = torch.randperm(
                len(samples), device=self.device, generator=self.generator
            )[:130000]
            samples = samples[selected]
        del pieces

        mean = samples.mean(0)
        centered = samples - mean
        covariance = centered.T @ centered / max(1, len(samples) - 1)
        values, vectors = torch.linalg.eigh(covariance.double())
        self.actual_dims = min(max(1, self.dims), samples.shape[1])
        values = values[-self.actual_dims:].clamp_min(1e-5)
        self.pca_projection = (
            vectors[:, -self.actual_dims:] / values.sqrt()
        ).float()
        self.pca_bias = -mean @ self.pca_projection
        local = self._project(samples).contiguous()
        del samples, centered, covariance

        k = min(max(1, self.components), len(local))
        self.actual_components = k
        means = torch.empty(
            (k, self.actual_dims), device=self.device
        )
        first = int(rng.integers(len(local)))
        means[0] = local[first]
        minimum_distance = (local - means[0]).square().sum(1)
        for index in range(1, k):
            probabilities = minimum_distance.clamp_min(1e-8)
            chosen = torch.multinomial(
                probabilities, 1, generator=self.generator
            )
            means[index] = local[chosen[0]]
            torch.minimum(
                minimum_distance,
                (local - means[index]).square().sum(1),
                out=minimum_distance,
            )

        squared_norm = local.square().sum(1, keepdim=True)
        for iteration in range(20):
            distances = (
                squared_norm + means.square().sum(1)[None]
                - 2.0 * local @ means.T
            )
            assignments = distances.argmin(1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignments, local)
            means = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None],
                means,
            )

        squares = torch.zeros_like(means)
        squares.index_add_(0, assignments, local.square())
        variances = (
            squares / counts.clamp_min(1)[:, None] - means.square()
        ).clamp_min(0.06)
        self.means = means
        self.variances = torch.where(
            (counts > 1)[:, None], variances, torch.ones_like(variances)
        )
        self.mixture_weights = counts.clamp_min(1)
        self.mixture_weights /= self.mixture_weights.sum()

        for iteration in range(40):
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

            divisor = counts.clamp_min(1)[:, None]
            new_means = sums / divisor
            new_variances = (
                squares / divisor - new_means.square()
            ).clamp_min(0.04)
            active = (counts > 1)[:, None]
            self.means = torch.where(active, new_means, self.means)
            self.variances = torch.where(
                active, new_variances, self.variances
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
        second_moment = torch.einsum(
            "brlk,bld->brkd", weighted, x.square()
        )

        first = (
            first_moment - counts[..., None] * self.means
        ) * self.first_scale
        second = (
            second_moment - 2.0 * first_moment * self.means
            + counts[..., None] * self.means.square()
        ) * self.inverse_variances
        second = (
            second - counts[..., None]
        ) * self.second_scale

        fv = torch.cat((first, second), -1).flatten(2)
        fv = fv.sign() * fv.abs().clamp_min(1e-12).sqrt()
        fv = fv / fv.square().sum(2, keepdim=True).clamp_min(1e-12).sqrt()
        fv = fv.flatten(1) / math.sqrt(5.0)

        colors = []
        for grid in (4, 8):
            cell = 32 // grid
            pooled = rgb.reshape(
                len(rgb), 3, grid, cell, grid, cell
            ).mean((3, 5))
            colors.append((pooled - 0.5).flatten(1))
        color = torch.cat(colors, 1) * (2.0 / math.sqrt(240.0))

        coarse = rgb.reshape(len(rgb), 3, 4, 8, 4, 8)
        mean = coarse.mean((3, 5))
        variance = (
            coarse.square().mean((3, 5)) - mean.square()
        ).clamp_min(0)
        contrast = variance.add(1e-5).sqrt().flatten(1)
        contrast = contrast * (1.0 / math.sqrt(48.0))

        features = torch.cat((fv, color, contrast), 1)
        return features / features.square().sum(
            1, keepdim=True
        ).clamp_min(1e-12).sqrt()

    def _encode(self, images):
        rgb = self._pixels(images)
        paired = torch.cat((rgb, rgb.flip(3)), 0)
        encoded = self._encode_orientation(paired)
        result = 0.5 * (encoded[:len(rgb)] + encoded[len(rgb):])
        return result / result.square().sum(
            1, keepdim=True
        ).clamp_min(1e-12).sqrt()

    def _solve(self, matrix, rhs):
        matrix = matrix.double()
        matrix = 0.5 * (matrix + matrix.T)
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            scale = float(matrix.diagonal().abs().mean().item())
            matrix.diagonal().add_(max(1e-7, scale * 1e-7))
            factor, info = torch.linalg.cholesky_ex(matrix)
            if int(info.item()) != 0:
                raise RuntimeError("Regularized covariance is not positive definite.")
        return torch.cholesky_solve(rhs.double(), factor)

    def _accuracy(self, scores, labels):
        return float((scores.argmax(1) == labels).float().mean().item())

    def _kernel_from_similarity(self, similarity, norms, gamma):
        distances = (
            norms[:, None] + self.anchor_norms[None]
            - 2.0 * similarity
        ).clamp_min(0)
        base = torch.exp(-gamma * distances)
        return 0.5 * base + 0.5 * base.square() + 0.15 * similarity

    def _kernel(self, features):
        similarity = features @ self.anchors.T
        return self._kernel_from_similarity(
            similarity, features.square().sum(1), self.kernel_gamma
        )

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.85)
        torch.set_float32_matmul_precision("highest")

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
            (n, dimension), dtype=torch.float32, device=self.device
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
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device
        )
        targets.scatter_(1, labels[:, None], 1.0)

        validation = []
        for class_index in range(len(self.classes)):
            members = np.flatnonzero(encoded_labels == class_index)
            rng.shuffle(members)
            if len(members) > 1:
                count = min(400, max(1, len(members) // 10), len(members) - 1)
                validation.extend(members[:count].tolist())
        if not validation:
            validation = [0]
        validation_np = np.asarray(validation, dtype=np.int64)
        vi = torch.as_tensor(validation_np, device=self.device)
        nv = len(validation)
        nt = n - nv
        if nt < 1:
            raise ValueError("At least two training images are required.")

        vf = features[vi]
        vt = targets[vi]
        vl = labels[vi]
        total_sum = features.sum(0)
        target_sum = targets.sum(0)
        train_mean = (total_sum - vf.sum(0)) / nt
        train_target_mean = (target_sum - vt.sum(0)) / nt
        full_mean = total_sum / n
        full_target_mean = target_sum / n

        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        gram = features.T @ features
        rhs = features.T @ targets
        train_gram = gram - vf.T @ vf
        train_gram -= nt * torch.outer(train_mean, train_mean)
        train_rhs = rhs - vf.T @ vt
        train_rhs -= nt * torch.outer(train_mean, train_target_mean)

        best_accuracy = -1.0
        best_alpha = max(0.1, self.ridge)
        best_validation_scores = None
        candidates = (
            max(0.08, self.ridge * 0.25),
            max(0.3, self.ridge * 2.0),
            max(1.0, self.ridge * 16.0),
        )
        for alpha in candidates:
            regularized = train_gram.clone()
            regularized.diagonal().add_(alpha)
            weights = self._solve(regularized, train_rhs).float()
            scores = (vf - train_mean) @ weights + train_target_mean
            accuracy = self._accuracy(scores, vl)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_alpha = alpha
                best_validation_scores = scores.clone()
            del regularized, weights
            if time.monotonic() - started > 2850:
                break

        del train_gram, train_rhs
        gram -= n * torch.outer(full_mean, full_mean)
        rhs -= n * torch.outer(full_mean, full_target_mean)
        gram.diagonal().add_(best_alpha * n / nt)
        self.linear_weights = self._solve(gram, rhs).float()
        self.linear_bias = (
            full_target_mean - full_mean @ self.linear_weights
        )
        del gram, rhs, vf

        torch.set_float32_matmul_precision("highest")
        remaining = 4200.0 - (time.monotonic() - started)
        if n >= 1000 and remaining > 850:
            eligible_mask = np.ones(n, dtype=bool)
            eligible_mask[validation_np] = False
            eligible = np.flatnonzero(eligible_mask)
            anchor_count = min(6144, len(eligible))
            if self.device.type != "cuda":
                anchor_count = min(1024, anchor_count)

            selected = []
            quota = anchor_count // len(self.classes)
            for class_index in range(len(self.classes)):
                members = eligible[encoded_labels[eligible] == class_index]
                take = min(quota, len(members))
                selected.extend(rng.choice(
                    members, take, replace=False
                ).tolist())
            selected_mask = np.zeros(n, dtype=bool)
            selected_mask[selected] = True
            extra = eligible[~selected_mask[eligible]]
            if len(selected) < anchor_count:
                selected.extend(rng.choice(
                    extra, anchor_count - len(selected), replace=False
                ).tolist())
            chosen = torch.as_tensor(
                selected, device=self.device, dtype=torch.long
            )
            self.anchors = features[chosen].clone()
            self.anchor_norms = self.anchors.square().sum(1)
            norms = features.square().sum(1)

            pair_count = min(n, 4096)
            pa = torch.as_tensor(
                rng.integers(0, n, pair_count), device=self.device
            )
            pb = torch.as_tensor(
                rng.integers(0, n, pair_count), device=self.device
            )
            pair_distances = (
                features[pa] - features[pb]
            ).square().sum(1)
            inverse_median = float(
                pair_distances.median().clamp_min(0.05).reciprocal().item()
            )

            similarities = torch.empty(
                (n, anchor_count), device=self.device
            )
            for start in range(0, n, 256):
                similarities[start:start + 256] = (
                    features[start:start + 256] @ self.anchors.T
                )
            anchor_similarity = self.anchors @ self.anchors.T

            best_kernel = None
            selected_accuracy = best_accuracy
            target_double = targets.double()
            train_target_double = train_target_mean.double()
            full_target_double = full_target_mean.double()
            validation_target_double = vt.double()

            for multiplier in (1.0, 2.0, 0.5):
                if time.monotonic() - started > 3550:
                    break
                gamma = multiplier * inverse_median

                kernel_features = torch.empty(
                    (n, anchor_count), device=self.device,
                    dtype=torch.float64,
                )
                for start in range(0, n, 512):
                    kernel_features[start:start + 512] = (
                        self._kernel_from_similarity(
                            similarities[start:start + 512],
                            norms[start:start + 512],
                            gamma,
                        )
                    )

                anchor_kernel = self._kernel_from_similarity(
                    anchor_similarity, self.anchor_norms, gamma
                ).double()
                anchor_kernel = 0.5 * (anchor_kernel + anchor_kernel.T)
                anchor_kernel.diagonal().add_(2e-4)

                vk = kernel_features[vi]
                kernel_sum = kernel_features.sum(0)
                kernel_mean = kernel_sum / n
                train_kernel_mean = (kernel_sum - vk.sum(0)) / nt
                kg = kernel_features.T @ kernel_features
                kr = kernel_features.T @ target_double
                tg = kg - vk.T @ vk
                tg -= nt * torch.outer(train_kernel_mean, train_kernel_mean)
                tr = kr - vk.T @ validation_target_double
                tr -= nt * torch.outer(train_kernel_mean, train_target_double)
                centered_validation = vk - train_kernel_mean
                del kernel_features, vk

                improved = False
                winning_alpha = None
                winning_blend = None
                for alpha in (0.01, 0.1, 1.0, 10.0):
                    regularized = tg + alpha * anchor_kernel
                    regularized.diagonal().add_(1e-6)
                    beta = self._solve(regularized, tr)
                    kernel_scores = (
                        centered_validation @ beta + train_target_double
                    ).float()
                    for blend in (0.25, 0.5, 0.75, 1.0):
                        scores = (
                            (1.0 - blend) * best_validation_scores
                            + blend * kernel_scores
                        )
                        accuracy = self._accuracy(scores, vl)
                        if accuracy > selected_accuracy + 1e-7:
                            selected_accuracy = accuracy
                            winning_alpha = alpha
                            winning_blend = blend
                            improved = True
                    del regularized, beta
                    if time.monotonic() - started > 3800:
                        break

                if improved:
                    kg -= n * torch.outer(kernel_mean, kernel_mean)
                    kr -= n * torch.outer(kernel_mean, full_target_double)
                    best_kernel = (
                        kg, kr, kernel_mean, anchor_kernel,
                        winning_alpha, winning_blend, gamma,
                    )
                del tg, tr, centered_validation
                if not improved:
                    del kg, kr, anchor_kernel
                if time.monotonic() - started > 3700:
                    break

            if best_kernel is not None:
                kg, kr, kernel_mean, anchor_kernel, alpha, blend, gamma = best_kernel
                kg += (alpha * n / nt) * anchor_kernel
                kg.diagonal().add_(1e-6)
                beta = self._solve(kg, kr)
                self.kernel_beta = beta.float()
                self.kernel_bias = (
                    full_target_double - kernel_mean @ beta
                ).float()
                self.kernel_gamma = gamma
                self.kernel_blend = blend
                del kg, kr, anchor_kernel, beta, best_kernel
            else:
                del self.anchors, self.anchor_norms
            del similarities, anchor_similarity, target_double

        self.linear_weights = self.linear_weights.contiguous()
        if self.kernel_beta is not None:
            self.anchors = self.anchors.contiguous()
            self.kernel_beta = self.kernel_beta.contiguous()

        del features, targets, vt
        if self.device.type == "cuda":
            torch.cuda.synchronize()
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
                return np.asarray(
                    [self._cache[key]], dtype=self.classes.dtype
                )

        predictions = []
        for start in range(0, len(X), 64):
            features = self._encode(X[start:start + 64])
            scores = features @ self.linear_weights + self.linear_bias
            if self.kernel_beta is not None:
                kernel_scores = (
                    self._kernel(features) @ self.kernel_beta
                    + self.kernel_bias
                )
                scores = (
                    (1.0 - self.kernel_blend) * scores
                    + self.kernel_blend * kernel_scores
                )
            predictions.append(
                self.classes[scores.argmax(1).cpu().numpy()]
            )
        result = np.concatenate(predictions)

        if len(X) == 1:
            self._cache[key] = result[0]
            if len(self._cache) > 2048:
                self._cache.popitem(last=False)
        return result
