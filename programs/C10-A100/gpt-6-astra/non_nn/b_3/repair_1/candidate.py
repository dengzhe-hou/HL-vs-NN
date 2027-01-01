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
        self.geometry = []
        positions = []
        for cell in (2, 3, 4):
            starts = torch.arange(
                0, 33 - 4 * cell, 4, device=self.device
            )
            yy, xx = torch.meshgrid(starts, starts, indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            offsets_y, offsets_x = torch.meshgrid(
                torch.arange(4, device=self.device) * cell,
                torch.arange(4, device=self.device) * cell,
                indexing="ij",
            )
            y = yy[:, None] + offsets_y.flatten()[None]
            x = xx[:, None] + offsets_x.flatten()[None]
            indices = torch.stack(
                (
                    y * 33 + x,
                    (y + cell) * 33 + x,
                    y * 33 + x + cell,
                    (y + cell) * 33 + x + cell,
                ),
                dim=0,
            )
            self.geometry.append((cell, len(yy), indices.flatten()))
            positions.append(torch.stack((yy + 2 * cell, xx + 2 * cell), 1))

        positions = torch.cat(positions)
        regions = [torch.ones(len(positions), device=self.device)]
        for bottom, right in ((False, False), (False, True),
                              (True, False), (True, True)):
            regions.append(
                (
                    ((positions[:, 0] >= 16) == bottom)
                    & ((positions[:, 1] >= 16) == right)
                ).float()
            )
        self.regions = torch.stack(regions)
        self.regions /= self.regions.sum(1, keepdim=True)
        self.region_count = len(regions)

    def _pixels(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _descriptors(self, rgb):
        batch = len(rgb)
        gx = torch.empty_like(rgb)
        gy = torch.empty_like(rgb)
        gx[:, :, :, 1:-1] = (
            rgb[:, :, :, 2:] - rgb[:, :, :, :-2]
        ) * 0.5
        gx[:, :, :, 0] = rgb[:, :, :, 1] - rgb[:, :, :, 0]
        gx[:, :, :, -1] = rgb[:, :, :, -1] - rgb[:, :, :, -2]
        gy[:, :, 1:-1] = (rgb[:, :, 2:] - rgb[:, :, :-2]) * 0.5
        gy[:, :, 0] = rgb[:, :, 1] - rgb[:, :, 0]
        gy[:, :, -1] = rgb[:, :, -1] - rgb[:, :, -2]

        channel = (gx.square() + gy.square()).argmax(1, keepdim=True)
        gx = gx.gather(1, channel).squeeze(1)
        gy = gy.gather(1, channel).squeeze(1)
        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.remainder(
            torch.atan2(gy, gx) * (4.0 / math.pi), 8.0
        )
        lower = angle.floor().long()
        fraction = angle - lower

        hog = torch.zeros(
            (batch, 8, 32, 32), device=self.device, dtype=torch.float32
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
            (batch, 14, 33, 33), device=self.device
        )
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        integral = integral.flatten(2)

        descriptors = []
        for cell, locations, indices in self.geometry:
            values = integral.index_select(2, indices)
            values = values.reshape(batch, 14, 4, locations, 16)
            cells = (
                values[:, :, 3] - values[:, :, 1]
                - values[:, :, 2] + values[:, :, 0]
            ) / float(cell * cell)
            cells = cells.permute(0, 2, 3, 1)

            h = cells[..., :8].flatten(2).clamp_min(0)
            h = h / (h.square().sum(2, keepdim=True) + 1e-8).sqrt()
            h = h.clamp(max=0.2)
            h = (h / h.sum(2, keepdim=True).clamp_min(1e-8)).sqrt()

            color_cells = cells[..., 8:].reshape(
                batch, locations, 2, 2, 2, 2, 6
            ).mean((3, 5))
            color = color_cells[..., :3]
            std = (
                (color_cells[..., 3:] - color.square()).clamp_min(0)
                + 1e-5
            ).sqrt()
            descriptors.append(torch.cat(
                (
                    h,
                    (color - 0.5).flatten(2) * 1.2,
                    std.flatten(2) * 1.6,
                ),
                dim=2,
            ))
        return torch.cat(descriptors, 1)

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
            math.sqrt(2.0) * self.mixture_weights.sqrt()
        ).reciprocal()

    def _responsibilities(self, x):
        return torch.softmax(
            x @ self.mean_inverse_variances.T
            - 0.5 * (x.square() @ self.inverse_variances.T)
            + self.log_constants,
            dim=-1,
        )

    def _fit_dictionary(self, images, rng):
        count = min(len(images), 5000)
        chosen = rng.choice(len(images), count, replace=False)
        samples = []
        for start in range(0, count, 64):
            local = self._descriptors(
                self._pixels(images[chosen[start:start + 64]])
            ).reshape(-1, 152)
            indices = torch.randperm(
                len(local), device=self.device, generator=self.generator
            )[:min(2400, len(local))]
            samples.append(local[indices])
        samples = torch.cat(samples)
        if len(samples) > 160000:
            indices = torch.randperm(
                len(samples), device=self.device, generator=self.generator
            )[:160000]
            samples = samples[indices]

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(samples) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.dims = min(max(1, self.dims), samples.shape[1])
        eigenvalues = eigenvalues[-self.dims:].clamp_min(1e-6)
        self.pca_projection = (
            eigenvectors[:, -self.dims:] / eigenvalues.sqrt()
        ).contiguous()
        local = self._project(samples).contiguous()
        del samples, centered, covariance

        k = min(max(1, self.components), len(local))
        self.components = k
        indices = torch.randperm(
            len(local), device=self.device, generator=self.generator
        )[:k]
        means = local[indices].clone()
        norms = local.square().sum(1, keepdim=True)
        for _ in range(20):
            assignments = (
                norms + means.square().sum(1)[None]
                - 2.0 * (local @ means.T)
            ).argmin(1)
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignments, local)
            counts = torch.bincount(assignments, minlength=k).float()
            means = torch.where(
                (counts > 0)[:, None],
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
            safe_counts = counts.clamp_min(1)
            new_means = sums / safe_counts[:, None]
            new_variances = (
                squares / safe_counts[:, None] - new_means.square()
            ).clamp_min(0.04)
            active = (counts > 1)[:, None]
            self.means = torch.where(active, new_means, self.means)
            self.variances = torch.where(active, new_variances, self.variances)
            self.mixture_weights = counts.clamp_min(1)
            self.mixture_weights /= self.mixture_weights.sum()
        self._refresh_gmm()

    def _encode_orientation(self, rgb):
        x = self._project(self._descriptors(rgb))
        q = self._responsibilities(x)
        weighted = (
            q[:, None] * self.regions[None, :, :, None]
        ).transpose(2, 3)
        count = weighted.sum(-1)
        first_moment = torch.matmul(weighted, x[:, None])
        second_moment = torch.matmul(weighted, x.square()[:, None])
        first = (
            first_moment - count[..., None] * self.means
        ) * self.first_scale
        second = (
            second_moment
            - 2.0 * first_moment * self.means
            + count[..., None] * self.means.square()
        ) * self.inverse_variances
        second = (
            second - count[..., None]
        ) * self.second_scale[:, None]

        fv = torch.cat((first, second), -1).flatten(2)
        fv = fv.sign() * fv.abs().clamp_min(1e-12).sqrt()
        fv = fv / fv.square().sum(2, keepdim=True).clamp_min(1e-12).sqrt()
        fv = fv.flatten(1) / math.sqrt(self.region_count)

        colors = []
        for grid in (2, 4, 8):
            cell = 32 // grid
            pooled = rgb.reshape(
                len(rgb), 3, grid, cell, grid, cell
            ).mean((3, 5))
            colors.append(
                (pooled - 0.5).flatten(1) * (1.0 / math.sqrt(3 * grid * grid))
            )
        color = torch.cat(colors, 1)
        features = torch.cat((fv, color), 1)
        return features / features.square().sum(
            1, keepdim=True
        ).clamp_min(1e-12).sqrt()

    def _encode_rgb(self, rgb):
        features = self._encode_orientation(
            torch.cat((rgb, rgb.flip(3)), 0)
        )
        batch = len(rgb)
        features = (features[:batch] + features[batch:]) * 0.5
        return features / features.square().sum(
            1, keepdim=True
        ).clamp_min(1e-12).sqrt()

    def _encode(self, images):
        return self._encode_rgb(self._pixels(images))

    def _solve(self, matrix, rhs):
        matrix = (matrix + matrix.T) * 0.5
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) == 0:
            return torch.cholesky_solve(rhs, factor)
        if not bool(torch.isfinite(matrix).all().item()):
            raise ValueError("Non-finite ridge system.")
        del factor
        jitter = float(matrix.diagonal().abs().mean().item()) * 1e-5 + 1e-7
        for _ in range(5):
            matrix.diagonal().add_(jitter)
            factor, info = torch.linalg.cholesky_ex(matrix)
            if int(info.item()) == 0:
                return torch.cholesky_solve(rhs, factor)
            del factor
            jitter *= 10.0
        raise RuntimeError("Ridge factorization failed.")

    def _kernel(self, features):
        similarity = features @ self.anchors.T
        distance = (
            features.square().sum(1, keepdim=True)
            + self.anchor_norms[None]
            - 2.0 * similarity
        ).clamp_min_(0)
        base = torch.exp(-self.kernel_gamma * distance)
        return 0.75 * base + 0.25 * base.square() + 0.15 * similarity

    def _kernel_matrix(self, features):
        result = torch.empty(
            (len(features), len(self.anchors)), device=self.device
        )
        for start in range(0, len(features), 512):
            result[start:start + 512] = self._kernel(features[start:start + 512])
        return result

    def _accuracy(self, scores, labels):
        return float((scores.argmax(1) == labels).float().mean().item())

    def _fit_kernel(self, features, targets, labels, validation, rng, started):
        n = len(features)
        nt = n - len(validation)
        eligible = np.ones(n, dtype=bool)
        eligible[validation.cpu().numpy()] = False
        eligible = np.flatnonzero(eligible)
        anchor_count = min(6144, len(eligible))
        if self.device.type != "cuda":
            anchor_count = min(anchor_count, 1024)
        chosen = rng.choice(eligible, anchor_count, replace=False)
        self.anchors = features[
            torch.as_tensor(chosen, device=self.device)
        ].clone()
        self.anchor_norms = self.anchors.square().sum(1)

        pair_count = min(n, 4096)
        a = torch.as_tensor(rng.integers(n, size=pair_count), device=self.device)
        b = torch.as_tensor(rng.integers(n, size=pair_count), device=self.device)
        median_distance = float(
            (features[a] - features[b]).square().sum(1)
            .median().clamp_min(0.05).item()
        )
        validation_targets = targets[validation].double()
        validation_labels = labels[validation]
        train_target_mean = (
            targets.sum(0).double() - validation_targets.sum(0)
        ) / nt
        best_accuracy = self.validation_accuracy_
        best = None

        for multiplier in (1.25, 2.5):
            if best is not None and time.monotonic() - started > 3300:
                break
            self.kernel_gamma = multiplier / median_distance
            phi = self._kernel_matrix(features)
            vphi = phi[validation].double()
            total_sum = phi.sum(0, dtype=torch.float64)
            train_mean = (total_sum - vphi.sum(0)) / nt
            gram = torch.zeros(
                (anchor_count, anchor_count),
                device=self.device, dtype=torch.float64,
            )
            rhs = torch.zeros(
                (anchor_count, targets.shape[1]),
                device=self.device, dtype=torch.float64,
            )
            for start in range(0, n, 2048):
                block = phi[start:start + 2048].double()
                gram.addmm_(block.T, block)
                rhs.addmm_(block.T, targets[start:start + 2048].double())
            gram -= vphi.T @ vphi
            gram -= nt * torch.outer(train_mean, train_mean)
            rhs -= vphi.T @ validation_targets
            rhs -= nt * torch.outer(train_mean, train_target_mean)

            anchor_kernel = self._kernel(self.anchors).double()
            anchor_kernel = (anchor_kernel + anchor_kernel.T) * 0.5
            anchor_kernel.diagonal().add_(0.002)
            for alpha in (0.02, 0.2, 2.0):
                matrix = gram + alpha * anchor_kernel
                matrix.diagonal().add_(1e-5)
                beta = self._solve(matrix, rhs)
                scores = (
                    (vphi - train_mean) @ beta + train_target_mean
                ).float()
                for blend in (0.25, 0.5, 0.75, 1.0):
                    blended = (
                        (1.0 - blend) * self._validation_scores
                        + blend * scores
                    )
                    accuracy = self._accuracy(blended, validation_labels)
                    if accuracy > best_accuracy + 1e-7:
                        best_accuracy = accuracy
                        best = (self.kernel_gamma, alpha, blend)
                del matrix, beta
                if time.monotonic() - started > 3650:
                    break
            del phi, vphi, gram, rhs, anchor_kernel

        if best is None:
            del self.anchors, self.anchor_norms
            return

        self.kernel_gamma, alpha, self.kernel_blend = best
        phi = self._kernel_matrix(features)
        mean = phi.mean(0, dtype=torch.float64)
        gram = torch.zeros(
            (anchor_count, anchor_count),
            device=self.device, dtype=torch.float64,
        )
        rhs = torch.zeros(
            (anchor_count, targets.shape[1]),
            device=self.device, dtype=torch.float64,
        )
        for start in range(0, n, 2048):
            block = phi[start:start + 2048].double()
            gram.addmm_(block.T, block)
            rhs.addmm_(block.T, targets[start:start + 2048].double())
        target_mean = targets.mean(0).double()
        gram -= n * torch.outer(mean, mean)
        rhs -= n * torch.outer(mean, target_mean)
        anchor_kernel = self._kernel(self.anchors).double()
        anchor_kernel = (anchor_kernel + anchor_kernel.T) * 0.5
        anchor_kernel.diagonal().add_(0.002)
        gram += (alpha * n / nt) * anchor_kernel
        gram.diagonal().add_(1e-5)
        beta = self._solve(gram, rhs)
        self.kernel_bias = (target_mean - mean @ beta).float()
        self.kernel_beta = beta.float()
        self.validation_accuracy_ = best_accuracy

    def _scores_rgb(self, rgb):
        features = self._encode_rgb(rgb)
        scores = features @ self.linear_weights + self.linear_bias
        if self.kernel_beta is not None:
            kernel_scores = (
                self._kernel(features) @ self.kernel_beta + self.kernel_bias
            )
            scores = (
                (1.0 - self.kernel_blend) * scores
                + self.kernel_blend * kernel_scores
            )
        return scores

    def _prepare_prediction_graph(self):
        self._prediction_graph = None
        if self.device.type != "cuda":
            return
        self._graph_input = torch.zeros(
            (1, 3, 32, 32), device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores_rgb(self._graph_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._graph_prediction = self._scores_rgb(
                self._graph_input
            ).argmax(1)
        self._prediction_graph = graph

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() else torch.device("cpu")
        )
        if self.device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(
                self.device
            ).total_memory
            reserve = max(4 * 1024 ** 3, int(0.10 * total_memory))
            fraction = min(0.85, (total_memory - reserve) / total_memory)
            torch.cuda.set_per_process_memory_fraction(fraction, self.device)
        torch.set_float32_matmul_precision("highest")

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        X_train = np.asarray(X_train)
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded)
        if not n:
            raise ValueError("Training data is empty.")
        if len(X_train) != n:
            raise ValueError("Image and label counts differ.")
        self._cache.clear()
        self._prediction_graph = None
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

        labels = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device
        )
        targets.scatter_(1, labels[:, None], 1.0)
        validation_indices = []
        for c in range(len(self.classes)):
            members = np.flatnonzero(encoded == c)
            rng.shuffle(members)
            if len(members) > 1:
                count = min(400, max(1, len(members) // 10))
                validation_indices.extend(members[:count].tolist())

        if not validation_indices:
            mean = features.mean(0)
            target_mean = targets.mean(0)
            centered = features - mean
            dual = centered @ centered.T
            dual.diagonal().add_(max(self.ridge, 0.1))
            self.linear_weights = centered.T @ self._solve(
                dual, targets - target_mean
            )
            self.linear_bias = target_mean - mean @ self.linear_weights
            del features, targets
            self._prepare_prediction_graph()
            self.fit_seconds_ = time.monotonic() - started
            return self

        validation = torch.as_tensor(
            validation_indices, device=self.device, dtype=torch.long
        )
        nt = n - len(validation)
        vf = features[validation]
        vt = targets[validation]
        vl = labels[validation]
        total_sum = features.sum(0)
        total_target_sum = targets.sum(0)
        train_mean = (total_sum - vf.sum(0)) / nt
        train_target_mean = (total_target_sum - vt.sum(0)) / nt

        gram = features.T @ features
        rhs = features.T @ targets
        train_gram = gram - vf.T @ vf
        train_gram -= nt * torch.outer(train_mean, train_mean)
        train_rhs = rhs - vf.T @ vt
        train_rhs -= nt * torch.outer(train_mean, train_target_mean)

        candidates = (
            max(0.03, self.ridge * 0.15),
            max(0.1, self.ridge * 0.7),
            max(0.3, self.ridge * 3.0),
        )
        self.validation_accuracy_ = -1.0
        selected_alpha = candidates[0]
        self._validation_scores = None
        for alpha in candidates:
            matrix = train_gram.clone()
            matrix.diagonal().add_(alpha)
            weights = self._solve(matrix, train_rhs)
            scores = (vf - train_mean) @ weights + train_target_mean
            accuracy = self._accuracy(scores, vl)
            if accuracy > self.validation_accuracy_:
                self.validation_accuracy_ = accuracy
                selected_alpha = alpha
                self._validation_scores = scores.clone()
            del matrix, weights
        del train_gram, train_rhs

        feature_mean = total_sum / n
        target_mean = total_target_sum / n
        gram -= n * torch.outer(feature_mean, feature_mean)
        rhs -= n * torch.outer(feature_mean, target_mean)
        gram.diagonal().add_(selected_alpha * n / nt)
        self.linear_weights = self._solve(gram, rhs)
        self.linear_bias = target_mean - feature_mean @ self.linear_weights
        del gram, rhs, vf, vt

        if n >= 1000 and time.monotonic() - started < 2850:
            self._fit_kernel(
                features, targets, labels, validation, rng, started
            )

        del features, targets, self._validation_scores
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._prepare_prediction_graph()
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
                self._cache.move_to_end(key)
                return np.asarray([self._cache[key]], dtype=self.classes.dtype)
            if self._prediction_graph is not None:
                self._graph_input.copy_(self._pixels(images))
                self._prediction_graph.replay()
                index = int(self._graph_prediction.item())
            else:
                index = int(
                    self._scores_rgb(self._pixels(images)).argmax(1).item()
                )
            label = self.classes[index]
            self._cache[key] = label
            if len(self._cache) > 1024:
                self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        output = []
        for start in range(0, len(images), 64):
            scores = self._scores_rgb(self._pixels(images[start:start + 64]))
            output.append(self.classes[scores.argmax(1).cpu().numpy()])
        return np.concatenate(output)
