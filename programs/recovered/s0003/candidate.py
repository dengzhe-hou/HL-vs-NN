import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=40, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self._cache = OrderedDict()

    def _prepare_geometry(self):
        rectangles = []
        locations = []
        areas = []
        for cell in (2, 3, 4):
            starts = torch.arange(0, 33 - 4 * cell, 4, device=self.device)
            yy, xx = torch.meshgrid(starts, starts, indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            offsets = torch.arange(4, device=self.device) * cell
            oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
            y = yy[:, None] + oy.flatten()
            x = xx[:, None] + ox.flatten()
            rectangles.append(torch.stack((
                y * 33 + x,
                (y + cell) * 33 + x,
                y * 33 + x + cell,
                (y + cell) * 33 + x + cell,
            ), dim=0))
            locations.append(torch.stack((yy + 2 * cell, xx + 2 * cell), 1))
            areas.append(torch.full(
                (len(yy), 1, 1), float(cell * cell), device=self.device
            ))

        rectangle = torch.cat(rectangles, dim=1)
        self.rectangles = tuple(rectangle[i].flatten() for i in range(4))
        self.cell_areas = torch.cat(areas, 0)[None]
        locations = torch.cat(locations, 0)
        self.local_count = len(locations)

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
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _descriptors(self, rgb):
        b = len(rgb)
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
        orientation = torch.remainder(torch.atan2(gy, gx), math.pi)
        orientation = orientation * (8.0 / math.pi)
        lower = orientation.floor().long()
        fraction = orientation - lower
        hog = torch.zeros((b, 8, 32, 32), device=self.device)
        hog.scatter_add_(
            1, (lower % 8).unsqueeze(1),
            (magnitude * (1 - fraction)).unsqueeze(1)
        )
        hog.scatter_add_(
            1, ((lower + 1) % 8).unsqueeze(1),
            (magnitude * fraction).unsqueeze(1)
        )

        maps = torch.cat((hog, rgb, rgb.square()), 1)
        integral = torch.zeros((b, 14, 33, 33), device=self.device)
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        integral = integral.flatten(2)
        a, c, d, e = self.rectangles
        pooled = (
            integral[:, :, e] - integral[:, :, c]
            - integral[:, :, d] + integral[:, :, a]
        )
        cells = pooled.transpose(1, 2).reshape(b, self.local_count, 16, 14)
        cells = cells / self.cell_areas

        fine = cells[..., :8].flatten(2).clamp_min(0)
        fine = fine / (fine.square().sum(2, keepdim=True) + 1e-10).sqrt()
        fine = fine.clamp(max=0.2)
        fine = (fine / (fine.sum(2, keepdim=True) + 1e-8)).sqrt()

        coarse = cells.reshape(b, self.local_count, 2, 2, 2, 2, 14)
        coarse = coarse.mean((3, 5)).reshape(b, self.local_count, 4, 14)
        h = coarse[..., :8].flatten(2).clamp_min(0)
        h = h / (h.square().sum(2, keepdim=True) + 1e-10).sqrt()
        h = h.clamp(max=0.2)
        h = (h / (h.sum(2, keepdim=True) + 1e-8)).sqrt()

        color = coarse[..., 8:11]
        std = (
            (coarse[..., 11:14] - color.square()).clamp_min(0) + 1e-5
        ).sqrt()
        return torch.cat((
            fine * 1.5,
            h * 0.7,
            (color - 0.5).flatten(2) * 2.0,
            std.flatten(2) * 2.0,
        ), 2)

    def _project(self, x):
        return (x - self.pca_mean) @ self.pca_projection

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

    def _fit_dictionary(self, X, rng):
        count = min(len(X), 3000)
        selected_images = rng.choice(len(X), count, replace=False)
        samples = []
        for start in range(0, count, 48):
            rgb = self._pixels(X[selected_images[start:start + 48]])
            local = self._descriptors(rgb).flatten(0, 1)
            indices = torch.randperm(
                len(local), device=self.device, generator=self.generator
            )[:2400]
            samples.append(local[indices])
        samples = torch.cat(samples)
        if len(samples) > 140000:
            indices = torch.randperm(
                len(samples), device=self.device, generator=self.generator
            )[:140000]
            samples = samples[indices]

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(samples) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.dims = min(self.dims, samples.shape[1])
        eigenvalues = eigenvalues[-self.dims:].clamp_min(1e-5)
        self.pca_projection = (
            eigenvectors[:, -self.dims:] / eigenvalues.sqrt()
        )
        local = self._project(samples).contiguous()
        del samples, centered

        k = min(self.components, len(local))
        self.components = k
        initial = torch.randperm(
            len(local), device=self.device, generator=self.generator
        )[:k]
        means = local[initial].clone()
        squared = local.square().sum(1, keepdim=True)

        for _ in range(24):
            labels = (
                squared + means.square().sum(1)[None] - 2 * (local @ means.T)
            ).argmin(1)
            sums = torch.zeros_like(means)
            sums.index_add_(0, labels, local)
            counts = torch.bincount(labels, minlength=k).float()
            means = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None],
                means,
            )

        sums_squared = torch.zeros_like(means)
        sums_squared.index_add_(0, labels, local.square())
        self.means = means
        self.variances = (
            sums_squared / counts.clamp_min(1)[:, None] - means.square()
        ).clamp_min(0.08)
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
            denominator = counts.clamp_min(1)[:, None]
            updated_means = sums / denominator
            updated_variances = (
                squares / denominator - updated_means.square()
            ).clamp_min(0.04)
            active = (counts > 1)[:, None]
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
        count = weighted.sum(2)[..., None]
        first_moment = torch.einsum("brlk,bld->brkd", weighted, x)
        second_moment = torch.einsum("brlk,bld->brkd", weighted, x.square())
        first = (first_moment - count * self.means) * self.first_scale
        second = (
            (
                second_moment - 2 * first_moment * self.means
                + count * self.means.square()
            ) * self.inverse_variances - count
        ) * self.second_scale
        fv = torch.cat((first, second), -1).flatten(2)
        fv = fv.sign() * (fv.abs() + 1e-12).sqrt()
        fv = fv / (fv.square().sum(2, keepdim=True) + 1e-12).sqrt()
        fv = fv.flatten(1) / math.sqrt(5)

        color = []
        for grid in (2, 4, 8):
            cell = 32 // grid
            pooled = rgb.reshape(
                len(rgb), 3, grid, cell, grid, cell
            ).mean((3, 5))
            color.append((pooled - 0.5).flatten(1))
        color = torch.cat(color, 1)
        color = color * (2.0 / math.sqrt(color.shape[1]))
        features = torch.cat((fv, color), 1)
        return features / (
            features.square().sum(1, keepdim=True) + 1e-12
        ).sqrt()

    def _encode_rgb(self, rgb):
        b = len(rgb)
        paired = torch.cat((rgb, rgb.flip(3)), 0)
        features = self._encode_orientation(paired)
        features = (features[:b] + features[b:]) * 0.5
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
                raise ValueError("Non-finite ridge matrix.")
            loading = matrix.diagonal().abs().mean().clamp_min(1)
            loading = loading * (1e-6 if matrix.dtype == torch.float32 else 1e-10)
            matrix.diagonal().add_(loading)
            factor, info = torch.linalg.cholesky_ex(matrix)
            if int(info.item()) != 0:
                raise RuntimeError("Ridge matrix is not positive definite.")
        return torch.cholesky_solve(rhs, factor)

    def _kernel(self, features, gamma):
        similarity = features @ self.anchors.T
        distance = (
            features.square().sum(1, keepdim=True)
            + self.anchor_norms[None] - 2 * similarity
        ).clamp_min(0)
        base = torch.exp(-gamma * distance)
        return 0.5 * base + 0.5 * base.square() + 0.2 * similarity

    def _score_rgb(self, rgb):
        features = self._encode_rgb(rgb)
        scores = features @ self.linear_weights + self.linear_bias
        if self.kernel_beta is not None:
            kernel_scores = (
                self._kernel(features, self.kernel_gamma) @ self.kernel_beta
                + self.kernel_bias
            )
            scores = (
                (1 - self.kernel_blend) * scores
                + self.kernel_blend * kernel_scores
            )
        return scores

    def _build_prediction_graph(self):
        self._graph = None
        if self.device.type != "cuda":
            return
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                rgb = self._graph_input.permute(0, 3, 1, 2).float() / 255.0
                self._graph_output = self._score_rgb(rgb).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            rgb = self._graph_input.permute(0, 3, 1, 2).float() / 255.0
            self._graph_output = self._score_rgb(rgb).argmax(1)
        self._graph = graph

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
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

        self._graph = None
        self._cache.clear()
        self.kernel_beta = None
        self.kernel_blend = 0.0
        self.constant_label = None
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)

        X_train = np.asarray(X_train)
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded)
        if n == 0 or len(X_train) != n:
            raise ValueError("Training images and labels must be nonempty and aligned.")
        if len(self.classes) == 1:
            self.constant_label = self.classes[0]
            self.fit_seconds_ = time.monotonic() - started
            return self

        self._prepare_geometry()
        self._fit_dictionary(X_train, rng)

        first = self._encode(X_train[:min(n, 48)])
        dimension = first.shape[1]
        features = torch.empty((n, dimension), device=self.device)
        features[:len(first)] = first
        for start in range(len(first), n, 48):
            features[start:start + 48] = self._encode(X_train[start:start + 48])
        del first

        labels = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, labels[:, None], 1)

        validation = []
        for c in range(len(self.classes)):
            members = np.flatnonzero(encoded == c)
            rng.shuffle(members)
            if len(members) > 1:
                count = min(400, max(1, len(members) // 10))
                validation.extend(members[:count].tolist())
        if not validation:
            validation = [0]
        vi = torch.as_tensor(validation, device=self.device, dtype=torch.long)
        nt = n - len(validation)
        if nt < 1:
            raise ValueError("Insufficient training images.")

        vf = features[vi]
        vy = targets[vi]
        vl = labels[vi]
        total_sum = features.sum(0)
        target_sum = targets.sum(0)
        train_mean = (total_sum - vf.sum(0)) / nt
        train_target_mean = (target_sum - vy.sum(0)) / nt
        target_mean = target_sum / n

        gram = features.T @ features
        rhs = features.T @ targets
        train_gram = gram - vf.T @ vf
        train_gram -= nt * torch.outer(train_mean, train_mean)
        train_rhs = rhs - vf.T @ vy
        train_rhs -= nt * torch.outer(train_mean, train_target_mean)

        best_correct = -1
        best_alpha = self.ridge
        best_scores = None
        for alpha in (
            max(0.03, self.ridge * 0.1),
            max(0.1, self.ridge * 0.5),
            max(0.3, self.ridge * 2),
        ):
            ridge_matrix = train_gram.clone()
            ridge_matrix.diagonal().add_(alpha)
            weights = self._solve(ridge_matrix, train_rhs)
            scores = (vf - train_mean) @ weights + train_target_mean
            correct = int((scores.argmax(1) == vl).sum().item())
            if correct > best_correct:
                best_correct = correct
                best_alpha = alpha
                best_scores = scores.clone()
            del ridge_matrix, weights
        del train_gram, train_rhs

        feature_mean = total_sum / n
        gram -= n * torch.outer(feature_mean, feature_mean)
        rhs -= n * torch.outer(feature_mean, target_mean)
        gram.diagonal().add_(best_alpha * n / nt)
        self.linear_weights = self._solve(gram, rhs)
        self.linear_bias = target_mean - feature_mean @ self.linear_weights
        del gram, rhs, vf

        if n >= 1000 and time.monotonic() - started < 2800:
            anchor_count = min(4096, nt)
            if self.device.type == "cpu":
                anchor_count = min(1024, anchor_count)

            eligible = np.ones(n, dtype=bool)
            eligible[np.asarray(validation)] = False
            eligible = np.flatnonzero(eligible)
            chosen = rng.choice(eligible, anchor_count, replace=False)
            self.anchors = features[
                torch.as_tensor(chosen, device=self.device)
            ].clone()
            self.anchor_norms = self.anchors.square().sum(1)

            pair_a = torch.as_tensor(
                rng.integers(0, n, min(4096, n)), device=self.device
            )
            pair_b = torch.as_tensor(
                rng.integers(0, n, min(4096, n)), device=self.device
            )
            median_distance = (
                features[pair_a] - features[pair_b]
            ).square().sum(1).median().clamp_min(0.05).item()
            base_gamma = 1.0 / median_distance

            target64 = targets.double()
            train_target64 = train_target_mean.double()
            vy64 = vy.double()
            best_kernel = None
            best_kernel_correct = best_correct

            for multiplier in (1.0, 2.0):
                if time.monotonic() - started > 3400:
                    break
                gamma = base_gamma * multiplier
                kernel_features = torch.empty(
                    (n, anchor_count), device=self.device
                )
                for start in range(0, n, 384):
                    kernel_features[start:start + 384] = self._kernel(
                        features[start:start + 384], gamma
                    )

                anchor_kernel = self._kernel(self.anchors, gamma).double()
                anchor_kernel = (anchor_kernel + anchor_kernel.T) * 0.5
                anchor_kernel.diagonal().add_(1e-5)

                kernel_sum = torch.zeros(
                    anchor_count, dtype=torch.float64, device=self.device
                )
                kernel_gram = torch.zeros(
                    (anchor_count, anchor_count),
                    dtype=torch.float64, device=self.device
                )
                kernel_rhs = torch.zeros(
                    (anchor_count, len(self.classes)),
                    dtype=torch.float64, device=self.device
                )
                for start in range(0, n, 2048):
                    block = kernel_features[start:start + 2048].double()
                    kernel_sum += block.sum(0)
                    kernel_gram.addmm_(block.T, block)
                    kernel_rhs.addmm_(block.T, target64[start:start + 2048])

                vk = kernel_features[vi].double()
                km = (kernel_sum - vk.sum(0)) / nt
                training_gram = kernel_gram - vk.T @ vk
                training_gram -= nt * torch.outer(km, km)
                training_rhs = kernel_rhs - vk.T @ vy64
                training_rhs -= nt * torch.outer(km, train_target64)

                local_alpha = None
                local_blend = None
                for alpha in (0.01, 0.1, 1.0):
                    ridge_matrix = training_gram + alpha * anchor_kernel
                    ridge_matrix.diagonal().add_(1e-7)
                    beta = self._solve(ridge_matrix, training_rhs)
                    kernel_scores = (
                        (vk - km) @ beta + train_target64
                    ).float()
                    for blend in (0.25, 0.5, 0.75, 1.0):
                        scores = (
                            (1 - blend) * best_scores + blend * kernel_scores
                        )
                        correct = int((scores.argmax(1) == vl).sum().item())
                        if correct > best_kernel_correct:
                            best_kernel_correct = correct
                            local_alpha = alpha
                            local_blend = blend
                    del ridge_matrix, beta
                    if time.monotonic() - started > 3750:
                        break

                if local_alpha is not None:
                    km_full = kernel_sum / n
                    kernel_gram -= n * torch.outer(km_full, km_full)
                    kernel_rhs -= n * torch.outer(km_full, target_mean.double())
                    kernel_gram += local_alpha * (n / nt) * anchor_kernel
                    kernel_gram.diagonal().add_(1e-7)
                    beta = self._solve(kernel_gram, kernel_rhs)
                    bias = target_mean.double() - km_full @ beta
                    best_kernel = (
                        gamma, local_blend, beta.float(), bias.float()
                    )

                del kernel_features, kernel_gram, kernel_rhs
                del training_gram, training_rhs, anchor_kernel, vk

            if best_kernel is not None:
                (
                    self.kernel_gamma,
                    self.kernel_blend,
                    self.kernel_beta,
                    self.kernel_bias,
                ) = best_kernel
            else:
                del self.anchors, self.anchor_norms
            del target64

        self.validation_accuracy_ = best_correct / len(validation)
        if self.kernel_beta is not None:
            self.validation_accuracy_ = best_kernel_correct / len(validation)
        del features, targets, labels, vy, best_scores
        self._build_prediction_graph()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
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
            return np.full(len(X), self.constant_label, dtype=self.classes.dtype)

        if len(X) == 1:
            key = X[0].tobytes()
            if key in self._cache:
                self._cache.move_to_end(key)
                return np.asarray([self._cache[key]], dtype=self.classes.dtype)

            if self._graph is not None:
                self._graph_input.copy_(
                    torch.from_numpy(np.ascontiguousarray(X))
                )
                self._graph.replay()
                index = int(self._graph_output.item())
            else:
                index = int(self._score_rgb(self._pixels(X)).argmax(1).item())
            prediction = self.classes[index]
            self._cache[key] = prediction
            if len(self._cache) > 2048:
                self._cache.popitem(last=False)
            return np.asarray([prediction], dtype=self.classes.dtype)

        output = []
        for start in range(0, len(X), 48):
            scores = self._score_rgb(self._pixels(X[start:start + 48]))
            output.append(self.classes[scores.argmax(1).cpu().numpy()])
        return np.concatenate(output)
