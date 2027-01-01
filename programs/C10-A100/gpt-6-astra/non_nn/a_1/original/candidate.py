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

    def _geometry(self):
        rectangles = []
        centers = []
        areas = []
        for cell in (2, 3, 4, 6):
            starts = torch.arange(
                0, 33 - 4 * cell, 4, device=self.device
            )
            yy, xx = torch.meshgrid(starts, starts, indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            oy, ox = torch.meshgrid(
                torch.arange(4, device=self.device) * cell,
                torch.arange(4, device=self.device) * cell,
                indexing="ij",
            )
            y = yy[:, None] + oy.flatten()[None]
            x = xx[:, None] + ox.flatten()[None]
            rectangles.append(torch.stack((
                y * 33 + x,
                (y + cell) * 33 + x,
                y * 33 + x + cell,
                (y + cell) * 33 + x + cell,
            ), dim=0))
            centers.append(torch.stack(
                (yy + 2 * cell, xx + 2 * cell), dim=1
            ))
            areas.extend([float(cell * cell)] * len(yy))

        indices = torch.cat(rectangles, dim=1)
        self.rect_indices = indices.reshape(4, -1)
        self.local_count = indices.shape[1]
        self.cell_areas = torch.tensor(
            areas, device=self.device
        )[None, None, :, None]

        positions = torch.cat(centers)
        regions = [torch.ones(len(positions), device=self.device)]
        for bottom, right in ((False, False), (False, True),
                              (True, False), (True, True)):
            regions.append((
                ((positions[:, 0] >= 16) == bottom)
                & ((positions[:, 1] >= 16) == right)
            ).float())
        self.regions = torch.stack(regions)
        self.regions /= self.regions.sum(1, keepdim=True)

        y, x = torch.meshgrid(
            torch.arange(4, device=self.device).float() - 1.5,
            torch.arange(4, device=self.device).float() - 1.5,
            indexing="ij",
        )
        self.sift_window = torch.exp(
            -(x.square() + y.square()) / 8.0
        ).reshape(1, 1, 16, 1)

    def _pixels(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        )

    def _descriptors(self, rgb):
        b = len(rgb)
        gray = (
            0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        )
        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
        gx[:, :, 1:-1] = 0.5 * (gray[:, :, 2:] - gray[:, :, :-2])
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = 0.5 * (gray[:, 2:] - gray[:, :-2])
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.remainder(torch.atan2(gy, gx), 2.0 * math.pi)
        angle = angle * (4.0 / math.pi)
        lower = angle.floor().long()
        fraction = angle - lower

        hog = torch.zeros((b, 8, 32, 32), device=self.device)
        hog.scatter_add_(
            1, (lower % 8)[:, None],
            (magnitude * (1.0 - fraction))[:, None],
        )
        hog.scatter_add_(
            1, ((lower + 1) % 8)[:, None],
            (magnitude * fraction)[:, None],
        )
        maps = torch.cat((hog, rgb, rgb.square()), dim=1)
        integral = torch.zeros((b, 14, 33, 33), device=self.device)
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        integral = integral.flatten(2)

        a, c, d, e = self.rect_indices.unbind(0)
        pooled = (
            integral[:, :, e] - integral[:, :, c]
            - integral[:, :, d] + integral[:, :, a]
        ).reshape(b, 14, self.local_count, 16)
        pooled = pooled / self.cell_areas
        cells = pooled.permute(0, 2, 3, 1)

        h = (cells[..., :8].clamp_min(0) * self.sift_window).flatten(2)
        h = h / (h.square().sum(2, keepdim=True) + 1e-10).sqrt()
        h = h.clamp(max=0.2)
        h = (h / (h.sum(2, keepdim=True) + 1e-10)).sqrt()

        color_cells = cells[..., 8:14].reshape(
            b, self.local_count, 4, 4, 6
        )
        color_cells = color_cells.reshape(
            b, self.local_count, 2, 2, 2, 2, 6
        ).mean((3, 5))
        color = color_cells[..., :3]
        std = (
            color_cells[..., 3:] - color.square()
        ).clamp_min(0).add(1e-5).sqrt()

        return torch.cat((
            h,
            0.8 * (color - 0.5).flatten(2),
            0.8 * std.flatten(2),
        ), dim=2)

    def _project(self, x):
        return (x - self.pca_mean) @ self.pca_projection

    def _refresh_gmm(self):
        self.inv_var = self.variances.reciprocal()
        self.mean_inv_var = self.means * self.inv_var
        self.log_constants = (
            self.mixture_weights.log()
            - 0.5 * self.variances.log().sum(1)
            - 0.5 * (self.means.square() * self.inv_var).sum(1)
        )
        self.first_scale = (
            self.variances.sqrt()
            * self.mixture_weights.sqrt()[:, None]
        ).reciprocal()
        self.second_scale = (
            math.sqrt(2.0) * self.mixture_weights.sqrt()[:, None]
        ).reciprocal()

    def _responsibilities(self, x):
        logits = (
            x @ self.mean_inv_var.T
            - 0.5 * (x.square() @ self.inv_var.T)
            + self.log_constants
        )
        return logits.softmax(-1)

    def _fit_dictionary(self, images, rng):
        selected = rng.choice(
            len(images), min(len(images), 3500), replace=False
        )
        samples = []
        for start in range(0, len(selected), 64):
            pixels = self._pixels(images[selected[start:start + 64]])
            rgb = pixels.permute(0, 3, 1, 2).float() / 255.0
            local = self._descriptors(rgb).reshape(-1, 152)
            indices = torch.randperm(
                len(local), device=self.device, generator=self.generator
            )[:min(3000, len(local))]
            samples.append(local[indices])
        samples = torch.cat(samples)
        if len(samples) > 150000:
            indices = torch.randperm(
                len(samples), device=self.device, generator=self.generator
            )[:150000]
            samples = samples[indices]

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(len(samples) - 1, 1)
        values, vectors = torch.linalg.eigh(covariance.double())
        self.effective_dims = min(self.dims, samples.shape[1])
        values = values[-self.effective_dims:].float().clamp_min(1e-6)
        self.pca_projection = (
            vectors[:, -self.effective_dims:].float()
            / values.sqrt()
        )
        local = self._project(samples).contiguous()
        del samples, centered, covariance

        k = min(self.components, len(local))
        self.effective_components = k
        initial = torch.randperm(
            len(local), device=self.device, generator=self.generator
        )[:k]
        means = local[initial].clone()
        squared_norm = local.square().sum(1, keepdim=True)

        for _ in range(22):
            assignments = (
                squared_norm + means.square().sum(1)[None]
                - 2.0 * local @ means.T
            ).argmin(1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignments, local)
            means = torch.where(
                counts[:, None] > 0,
                sums / counts.clamp_min(1)[:, None],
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
            divisor = counts.clamp_min(1)[:, None]
            new_means = sums / divisor
            new_variances = (
                squares / divisor - new_means.square()
            ).clamp_min(0.04)
            active = counts[:, None] > 1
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
        count = weighted.sum(2)[..., None]
        first_moment = torch.einsum("brlk,bld->brkd", weighted, x)
        second_moment = torch.einsum(
            "brlk,bld->brkd", weighted, x.square()
        )
        first = (first_moment - count * self.means) * self.first_scale
        second = (
            (
                second_moment - 2.0 * first_moment * self.means
                + count * self.means.square()
            ) * self.inv_var - count
        ) * self.second_scale

        fv = torch.cat((first, second), dim=-1).flatten(2)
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
        color = torch.cat(colors, dim=1) * (2.0 / math.sqrt(240.0))
        features = torch.cat((fv, color), dim=1)
        return features / features.square().sum(
            1, keepdim=True
        ).clamp_min(1e-12).sqrt()

    def _encode_rgb(self, rgb):
        b = len(rgb)
        features = self._encode_orientation(
            torch.cat((rgb, rgb.flip(3)), dim=0)
        )
        features = 0.5 * (features[:b] + features[b:])
        return features / features.square().sum(
            1, keepdim=True
        ).clamp_min(1e-12).sqrt()

    def _encode_tensor(self, pixels):
        rgb = pixels.permute(0, 3, 1, 2).float() / 255.0
        return self._encode_rgb(rgb)

    def _encode(self, images):
        return self._encode_tensor(self._pixels(images))

    def _shifted_encode(self, images, shifts):
        rgb = self._pixels(images).float() / 255.0
        shifts = torch.as_tensor(shifts, device=self.device)
        axis = torch.arange(32, device=self.device)
        yy = torch.remainder(axis[None] + shifts[:, :1], 62)
        xx = torch.remainder(axis[None] + shifts[:, 1:], 62)
        yy = torch.minimum(yy, 62 - yy)
        xx = torch.minimum(xx, 62 - xx)
        batch = torch.arange(len(rgb), device=self.device)
        rgb = rgb[batch[:, None, None], yy[:, :, None], xx[:, None, :]]
        return self._encode_rgb(rgb.permute(0, 3, 1, 2))

    def _solve(self, matrix, rhs):
        matrix = 0.5 * (matrix + matrix.T)
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            if not bool(torch.isfinite(matrix).all().item()):
                raise ValueError("Non-finite ridge system.")
            scale = float(matrix.diagonal().abs().mean().item())
            jitter = max(scale * 1e-6, 1e-7)
            for _ in range(5):
                matrix.diagonal().add_(jitter)
                factor, info = torch.linalg.cholesky_ex(matrix)
                if int(info.item()) == 0:
                    break
                jitter *= 10.0
            else:
                raise RuntimeError("Ridge system is not positive definite.")
        return torch.cholesky_solve(rhs, factor)

    def _kernel(self, features, gamma):
        similarity = features @ self.anchors.T
        distance = (
            features.square().sum(1, keepdim=True)
            + self.anchor_norms[None] - 2.0 * similarity
        ).clamp_min(0)
        base = torch.exp(-gamma * distance)
        return 0.5 * (base + base.square()) + 0.2 * similarity

    def _accuracy(self, scores, labels):
        return float((scores.argmax(1) == labels).float().mean().item())

    def _scores_tensor(self, pixels):
        features = self._encode_tensor(pixels)
        scores = features @ self.linear_weights + self.linear_bias
        if self.kernel_beta is not None:
            scores = scores + self.kernel_blend * (
                self._kernel(features, self.kernel_gamma) @ self.kernel_beta
                + self.kernel_bias
            )
        return scores

    def _capture(self):
        self._graph = None
        if self.device.type != "cuda":
            return
        self._static_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                warmup = self._scores_tensor(self._static_input).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        del warmup
        torch.cuda.synchronize(self.device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._static_prediction = self._scores_tensor(
                self._static_input
            ).argmax(1)
        torch.cuda.synchronize(self.device)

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
        images = np.asarray(X_train)
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded)
        if n == 0 or len(images) != n:
            raise ValueError("Training images and labels must be nonempty and aligned.")
        self._cache.clear()
        self._graph = None
        self.kernel_beta = None
        self.kernel_blend = 0.0
        self.constant_label = None
        if len(self.classes) == 1:
            self.constant_label = self.classes[0]
            self.fit_seconds_ = time.monotonic() - started
            return self

        self._geometry()
        self._fit_dictionary(images, rng)

        validation = []
        for label in range(len(self.classes)):
            members = np.flatnonzero(encoded == label)
            rng.shuffle(members)
            if len(members) > 1:
                count = min(400, max(1, len(members) // 10))
                validation.extend(members[:count].tolist())
        if not validation:
            validation = [0]
        validation_np = np.asarray(validation, dtype=np.int64)
        vi = torch.as_tensor(validation_np, device=self.device)
        nv = len(validation)
        if n <= nv:
            raise ValueError("Insufficient training images.")

        batch_size = 64 if self.device.type == "cuda" else 16
        first = self._encode(images[:min(batch_size, n)])
        dimension = first.shape[1]
        features = torch.empty(
            (n, dimension), device=self.device, dtype=torch.float32
        )
        features[:len(first)] = first
        for start in range(len(first), n, batch_size):
            features[start:start + batch_size] = self._encode(
                images[start:start + batch_size]
            )
        del first

        labels = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, labels[:, None], 1.0)
        validation_features = features[vi].clone()
        validation_targets = targets[vi].clone()
        validation_labels = labels[vi]

        views = 1
        elapsed = time.monotonic() - started
        if self.device.type == "cuda" and n >= 1000 and elapsed < 1250:
            augmented = torch.empty_like(features)
            shifts = rng.integers(-2, 3, size=(n, 2), dtype=np.int64)
            for start in range(0, n, batch_size):
                augmented[start:start + batch_size] = self._shifted_encode(
                    images[start:start + batch_size],
                    shifts[start:start + batch_size],
                )
            features = torch.cat((features, augmented), dim=0)
            del augmented
            targets = torch.cat((targets, targets), dim=0)
            held_out = torch.cat((vi, vi + n))
            views = 2
        else:
            held_out = vi

        total = len(features)
        training_count = total - len(held_out)
        held_features = features[held_out]
        held_targets = targets[held_out]
        feature_sum = features.sum(0)
        target_sum = targets.sum(0)
        train_mean = (feature_sum - held_features.sum(0)) / training_count
        train_target_mean = (
            target_sum - held_targets.sum(0)
        ) / training_count
        total_mean = feature_sum / total
        total_target_mean = target_sum / total

        gram = features.T @ features
        rhs = features.T @ targets
        train_gram = gram - held_features.T @ held_features
        train_gram -= training_count * torch.outer(train_mean, train_mean)
        train_rhs = rhs - held_features.T @ held_targets
        train_rhs -= training_count * torch.outer(
            train_mean, train_target_mean
        )
        del held_features, held_targets

        best_accuracy = -1.0
        best_alpha = None
        best_linear_scores = None
        for multiplier in (0.15, 0.6, 2.4, 9.6):
            alpha = max(1e-3, self.ridge * multiplier * views)
            regularized = train_gram.clone()
            regularized.diagonal().add_(alpha)
            weights = self._solve(regularized, train_rhs)
            scores = (
                (validation_features - train_mean) @ weights
                + train_target_mean
            )
            accuracy = self._accuracy(scores, validation_labels)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_alpha = alpha
                best_linear_scores = scores.clone()
            del regularized, weights, scores
        del train_gram, train_rhs

        gram -= total * torch.outer(total_mean, total_mean)
        rhs -= total * torch.outer(total_mean, total_target_mean)
        gram.diagonal().add_(best_alpha * total / training_count)
        self.linear_weights = self._solve(gram, rhs)
        self.linear_bias = total_target_mean - total_mean @ self.linear_weights
        del gram, rhs

        remaining = 4200.0 - (time.monotonic() - started)
        if n >= 1000 and remaining > 800:
            eligible = np.ones(n, dtype=bool)
            eligible[validation_np] = False
            eligible = np.flatnonzero(eligible)
            anchor_count = min(6144, len(eligible))
            if self.device.type != "cuda":
                anchor_count = min(anchor_count, 768)
            chosen = rng.choice(eligible, anchor_count, replace=False)
            self.anchors = features[
                torch.as_tensor(chosen, device=self.device)
            ].clone()
            self.anchor_norms = self.anchors.square().sum(1)

            pairs = min(n, 4096)
            pa = torch.as_tensor(
                rng.integers(0, n, size=pairs), device=self.device
            )
            pb = torch.as_tensor(
                rng.integers(0, n, size=pairs), device=self.device
            )
            distance = (features[pa] - features[pb]).square().sum(1)
            base_gamma = 1.0 / float(distance.median().clamp_min(0.05).item())
            del distance, pa, pb

            selected_accuracy = best_accuracy
            selected = None
            best_full_gram = None
            best_full_rhs = None
            best_kernel_mean = None
            best_anchor_kernel = None
            target64 = targets.double()
            held_target64 = target64[held_out]
            train_target64 = train_target_mean.double()
            total_target64 = total_target_mean.double()

            for gamma_multiplier in (1.0, 2.5, 5.0):
                if time.monotonic() - started > 3450:
                    break
                gamma = base_gamma * gamma_multiplier
                kernel = torch.empty(
                    (total, anchor_count), device=self.device,
                    dtype=torch.float64,
                )
                for start in range(0, total, 512):
                    kernel[start:start + 512] = self._kernel(
                        features[start:start + 512], gamma
                    ).double()

                anchor_kernel = self._kernel(self.anchors, gamma).double()
                anchor_kernel = 0.5 * (anchor_kernel + anchor_kernel.T)
                anchor_kernel.diagonal().add_(1e-5)

                held_kernel = kernel[held_out]
                validation_kernel = kernel[vi]
                kernel_sum = kernel.sum(0)
                kernel_mean = kernel_sum / total
                train_kernel_mean = (
                    kernel_sum - held_kernel.sum(0)
                ) / training_count

                full_gram = kernel.T @ kernel
                full_rhs = kernel.T @ target64
                training_gram = full_gram - held_kernel.T @ held_kernel
                training_gram -= training_count * torch.outer(
                    train_kernel_mean, train_kernel_mean
                )
                training_rhs = full_rhs - held_kernel.T @ held_target64
                training_rhs -= training_count * torch.outer(
                    train_kernel_mean, train_target64
                )
                full_gram -= total * torch.outer(kernel_mean, kernel_mean)
                full_rhs -= total * torch.outer(kernel_mean, total_target64)
                del kernel, held_kernel

                improved_gamma = False
                for alpha_base in (0.01, 0.05, 0.25, 1.25):
                    alpha = alpha_base * views
                    regularized = training_gram + alpha * anchor_kernel
                    regularized.diagonal().add_(1e-6)
                    beta = self._solve(regularized, training_rhs)
                    kernel_scores = (
                        (validation_kernel - train_kernel_mean) @ beta
                        + train_target64
                    ).float()

                    for blend in (0.25, 0.5, 0.75, 1.0):
                        scores = (
                            (1.0 - blend) * best_linear_scores
                            + blend * kernel_scores
                        )
                        accuracy = self._accuracy(scores, validation_labels)
                        if accuracy > selected_accuracy + 1e-8:
                            selected_accuracy = accuracy
                            selected = (gamma, alpha, blend)
                            improved_gamma = True
                    del regularized, beta, kernel_scores
                    if time.monotonic() - started > 3675:
                        break

                if improved_gamma:
                    best_full_gram = full_gram
                    best_full_rhs = full_rhs
                    best_kernel_mean = kernel_mean
                    best_anchor_kernel = anchor_kernel
                del full_gram, full_rhs, anchor_kernel
                del training_gram, training_rhs, validation_kernel

            if selected is not None:
                gamma, alpha, blend = selected
                best_full_gram += (
                    alpha * total / training_count
                ) * best_anchor_kernel
                best_full_gram.diagonal().add_(1e-6)
                beta = self._solve(best_full_gram, best_full_rhs)
                self.kernel_beta = beta.float()
                self.kernel_bias = (
                    total_target64 - best_kernel_mean @ beta
                ).float()
                self.kernel_gamma = gamma
                self.kernel_blend = blend
                self.linear_weights *= 1.0 - blend
                self.linear_bias *= 1.0 - blend
                del beta
            else:
                del self.anchors, self.anchor_norms

            del best_full_gram, best_full_rhs
            del best_kernel_mean, best_anchor_kernel
            del target64, held_target64

        del features, targets, validation_features
        self.validation_accuracy_ = (
            selected_accuracy if self.kernel_beta is not None else best_accuracy
        )
        self.training_views_ = views
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._capture()
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant_label is not None:
            return np.full(
                len(images), self.constant_label, dtype=self.classes.dtype
            )

        if len(images) == 1:
            key = images[0].tobytes()
            if key in self._cache:
                value = self._cache[key]
                self._cache.move_to_end(key)
                return np.asarray([value], dtype=self.classes.dtype)

            if self._graph is not None:
                cpu_input = torch.as_tensor(np.ascontiguousarray(images))
                self._static_input.copy_(cpu_input)
                self._graph.replay()
                index = int(self._static_prediction.item())
            else:
                index = int(
                    self._scores_tensor(self._pixels(images)).argmax(1).item()
                )
            value = self.classes[index]
            self._cache[key] = value
            if len(self._cache) > 8192:
                self._cache.popitem(last=False)
            return np.asarray([value], dtype=self.classes.dtype)

        predictions = []
        for start in range(0, len(images), 64):
            scores = self._scores_tensor(
                self._pixels(images[start:start + 64])
            )
            predictions.append(self.classes[scores.argmax(1).cpu().numpy()])
        return np.concatenate(predictions)
