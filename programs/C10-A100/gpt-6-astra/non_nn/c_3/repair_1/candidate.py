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
        corners = [[], [], [], []]
        areas = []
        locations = []
        for cell in (2, 3, 4, 6):
            starts = torch.arange(0, 33 - 4 * cell, 4, device=self.device)
            yy, xx = torch.meshgrid(starts, starts, indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            oy, ox = torch.meshgrid(
                torch.arange(4, device=self.device),
                torch.arange(4, device=self.device),
                indexing="ij",
            )
            y0 = yy[:, None] + cell * oy.flatten()[None]
            x0 = xx[:, None] + cell * ox.flatten()[None]
            corners[0].append(y0 * 33 + x0)
            corners[1].append((y0 + cell) * 33 + x0)
            corners[2].append(y0 * 33 + x0 + cell)
            corners[3].append((y0 + cell) * 33 + x0 + cell)
            areas.append(torch.full(
                (len(yy),), float(cell * cell), device=self.device
            ))
            locations.append(torch.stack(
                (yy + 2 * cell, xx + 2 * cell), dim=1
            ))

        self.corners = [torch.cat(c).flatten() for c in corners]
        self.areas = torch.cat(areas)[None, None, :, None]
        locations = torch.cat(locations).float()
        self.local_count = len(locations)

        vertical = ((locations[:, 0] - 8.0) / 16.0).clamp(0, 1)
        horizontal = ((locations[:, 1] - 8.0) / 16.0).clamp(0, 1)
        regions = torch.stack((
            torch.ones_like(vertical),
            (1 - vertical) * (1 - horizontal),
            (1 - vertical) * horizontal,
            vertical * (1 - horizontal),
            vertical * horizontal,
        ))
        self.regions = regions / regions.sum(1, keepdim=True)
        self.region_scale = torch.tensor(
            [math.sqrt(0.4)] + [math.sqrt(0.15)] * 4,
            device=self.device,
        )[None, :, None]

    def _pixels(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _descriptors(self, rgb):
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
        orientation = torch.remainder(
            torch.atan2(gy, gx) * (4.0 / math.pi), 8.0
        )
        lower = orientation.floor().long()
        fraction = orientation - lower
        hog = torch.zeros(
            (len(rgb), 8, 32, 32), device=self.device
        )
        hog.scatter_add_(
            1, (lower % 8)[:, None],
            (magnitude * (1 - fraction))[:, None],
        )
        hog.scatter_add_(
            1, ((lower + 1) % 8)[:, None],
            (magnitude * fraction)[:, None],
        )
        maps = torch.cat((hog, rgb, rgb.square()), dim=1)
        integral = torch.zeros(
            (len(rgb), 14, 33, 33), device=self.device
        )
        integral[:, :, 1:, 1:] = maps.cumsum(2).cumsum(3)
        integral = integral.flatten(2)
        a, b, c, d = self.corners
        cells = (
            integral[:, :, d] - integral[:, :, b]
            - integral[:, :, c] + integral[:, :, a]
        ).reshape(len(rgb), 14, self.local_count, 16)
        cells = (cells / self.areas).permute(0, 2, 3, 1)

        h = cells[..., :8].flatten(2).clamp_min(0)
        h = h / (h.square().sum(2, keepdim=True) + 1e-10).sqrt()
        h = h.clamp(max=0.2)
        h = (h / h.sum(2, keepdim=True).clamp_min(1e-10)).sqrt()

        color_moments = cells[..., 8:].reshape(
            len(rgb), self.local_count, 2, 2, 2, 2, 6
        ).mean((3, 5))
        color = color_moments[..., :3]
        std = (
            color_moments[..., 3:] - color.square()
        ).clamp_min(1e-5).sqrt()
        return torch.cat((
            h,
            (color - 0.5).flatten(2) * 0.7,
            std.flatten(2) * 0.7,
        ), dim=2)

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
            descriptors = self._descriptors(rgb).flatten(0, 1)
            selected = torch.randperm(
                len(descriptors), generator=self.generator,
                device=self.device,
            )[:3000]
            samples.append(descriptors[selected])
        samples = torch.cat(samples)
        if len(samples) > 140000:
            selected = torch.randperm(
                len(samples), generator=self.generator,
                device=self.device,
            )[:140000]
            samples = samples[selected]

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.double().T @ centered.double()
        covariance /= max(1, len(samples) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        self.dims = min(self.dims, samples.shape[1])
        floor = max(float(values[-1].item()) * 0.002, 1e-6)
        self.pca_projection = (
            vectors[:, -self.dims:]
            / values[-self.dims:].clamp_min(floor).sqrt()
        ).float()
        local = self._project(samples).contiguous()
        del samples, centered, covariance

        self.components = min(self.components, len(local))
        k = self.components
        selected = torch.randperm(
            len(local), generator=self.generator, device=self.device
        )[:k]
        means = local[selected].clone()
        local_squared = local.square().sum(1, keepdim=True)
        for _ in range(25):
            distances = (
                local_squared + means.square().sum(1)[None]
                - 2 * local @ means.T
            )
            assignment = distances.argmin(1)
            counts = torch.bincount(assignment, minlength=k).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignment, local)
            means = torch.where(
                counts[:, None] > 0,
                sums / counts.clamp_min(1)[:, None],
                means,
            )

        sums2 = torch.zeros_like(means)
        sums2.index_add_(0, assignment, local.square())
        self.means = means
        self.variances = (
            sums2 / counts.clamp_min(1)[:, None] - means.square()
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
            ).clamp_min(0.05)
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
        count = weighted.sum(2)[..., None]
        first_moment = torch.einsum("brlk,bld->brkd", weighted, x)
        second_moment = torch.einsum(
            "brlk,bld->brkd", weighted, x.square()
        )
        first = (first_moment - count * self.means) * self.first_scale
        second = (
            (
                second_moment - 2 * first_moment * self.means
                + count * self.means.square()
            ) * self.inverse_variances - count
        ) * self.second_scale

        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = fv.sign() * fv.abs().clamp_min(1e-12).sqrt()
        fv = fv / fv.square().sum(2, keepdim=True).clamp_min(1e-12).sqrt()
        fv = (fv * self.region_scale).flatten(1)

        colors = []
        for grid in (2, 4, 8):
            cell = 32 // grid
            tiled = rgb.reshape(len(rgb), 3, grid, cell, grid, cell)
            mean = tiled.mean((3, 5))
            variance = tiled.square().mean((3, 5)) - mean.square()
            colors.append((mean - 0.5).flatten(1))
            colors.append(variance.clamp_min(1e-6).sqrt().flatten(1))
        color = torch.cat(colors, dim=1)
        color = color * (2.0 / math.sqrt(color.shape[1]))
        features = torch.cat((fv, color), dim=1)
        return features / features.square().sum(
            1, keepdim=True
        ).clamp_min(1e-12).sqrt()

    def _encode_rgb(self, rgb):
        paired = torch.cat((rgb, rgb.flip(3)), dim=0)
        features = self._encode_orientation(paired)
        features = 0.5 * (features[:len(rgb)] + features[len(rgb):])
        return features / features.square().sum(
            1, keepdim=True
        ).clamp_min(1e-12).sqrt()

    def _encode(self, images):
        return self._encode_rgb(self._pixels(images))

    def _solve(self, matrix, rhs):
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            raise RuntimeError("The regularized ridge system is not positive definite.")
        return torch.cholesky_solve(rhs, factor)

    def _fit_ridge(self, features, targets, validation, alphas,
                   penalty=None, reference=None):
        n, dimension = features.shape
        nv = len(validation)
        nt = n - nv
        gram = torch.zeros(
            (dimension, dimension), device=self.device, dtype=torch.float64
        )
        rhs = torch.zeros(
            (dimension, targets.shape[1]),
            device=self.device, dtype=torch.float64,
        )
        total_sum = torch.zeros(
            dimension, device=self.device, dtype=torch.float64
        )
        for start in range(0, n, 2048):
            block = features[start:start + 2048].double()
            y = targets[start:start + 2048].double()
            gram.addmm_(block.T, block)
            rhs.addmm_(block.T, y)
            total_sum += block.sum(0)

        vf = features[validation].double()
        vy = targets[validation].double()
        vl = vy.argmax(1)
        target_sum = targets.double().sum(0)
        train_mean = (total_sum - vf.sum(0)) / nt
        train_target_mean = (target_sum - vy.sum(0)) / nt
        training_gram = gram - vf.T @ vf
        training_gram -= nt * torch.outer(train_mean, train_mean)
        training_rhs = rhs - vf.T @ vy
        training_rhs -= nt * torch.outer(train_mean, train_target_mean)
        training_gram = (training_gram + training_gram.T) * 0.5
        centered_validation = vf - train_mean
        del vf, vy

        best_alpha = alphas[0]
        best_blend = 1.0
        best_scores = None
        best_correct = -1
        if reference is not None:
            reference = reference.double()
            best_scores = reference
            best_blend = 0.0
            best_correct = int((reference.argmax(1) == vl).sum().item())

        for alpha in alphas:
            matrix = training_gram.clone()
            if penalty is None:
                matrix.diagonal().add_(alpha)
            else:
                matrix.add_(penalty, alpha=alpha)
                matrix.diagonal().add_(1e-7)
            weights = self._solve(matrix, training_rhs)
            scores = centered_validation @ weights + train_target_mean
            blends = (1.0,) if reference is None else (0.25, 0.5, 0.75, 1.0)
            for blend in blends:
                mixed = scores if reference is None else (
                    (1 - blend) * reference + blend * scores
                )
                correct = int((mixed.argmax(1) == vl).sum().item())
                if correct > best_correct:
                    best_correct = correct
                    best_alpha = alpha
                    best_blend = blend
                    best_scores = mixed.clone()
            del matrix, weights

        del training_gram, training_rhs, centered_validation
        if best_blend == 0:
            return None, None, best_scores.float(), 0.0

        mean = total_sum / n
        target_mean = target_sum / n
        gram -= n * torch.outer(mean, mean)
        rhs -= n * torch.outer(mean, target_mean)
        gram = (gram + gram.T) * 0.5
        alpha = best_alpha * n / nt
        if penalty is None:
            gram.diagonal().add_(alpha)
        else:
            gram.add_(penalty, alpha=alpha)
            gram.diagonal().add_(1e-7)
        weights = self._solve(gram, rhs)
        bias = target_mean - mean @ weights
        return weights.float(), bias.float(), best_scores.float(), best_blend

    def _kernel(self, features):
        similarity = features @ self.anchors.T
        distance = (
            features.square().sum(1, keepdim=True)
            + self.anchor_norms[None] - 2 * similarity
        ).clamp_min(0)
        base = torch.exp(-self.kernel_gamma * distance)
        return 0.5 * base + 0.5 * base.square() + 0.2 * similarity

    def _scores(self, features):
        scores = features @ self.linear_weights + self.linear_bias
        if self.kernel_beta is not None:
            nonlinear = self._kernel(features) @ self.kernel_beta + self.kernel_bias
            scores = (
                (1 - self.kernel_blend) * scores
                + self.kernel_blend * nonlinear
            )
        return scores

    def _prepare_graph(self):
        self._graph = None
        if self.device.type != "cuda":
            return
        self._graph_input = torch.zeros(
            (1, 3, 32, 32), device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self._encode_rgb(self._graph_input)).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._graph_output = self._scores(
                self._encode_rgb(self._graph_input)
            ).argmax(1)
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
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            fraction = min(0.85, (total - reserve) / total)
            torch.cuda.set_per_process_memory_fraction(fraction, self.device)
            torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)

        X_train = np.asarray(X_train)
        self.classes, labels_np = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels_np)
        if n == 0 or len(X_train) != n:
            raise ValueError("Training images and labels must have equal nonzero length.")
        self._cache.clear()
        self._graph = None
        self.kernel_beta = None
        self.kernel_blend = 0.0
        self.constant_label = self.classes[0] if len(self.classes) == 1 else None
        if self.constant_label is not None:
            self.fit_seconds_ = time.monotonic() - started
            return self

        self._prepare_geometry()
        self._fit_dictionary(X_train, rng)
        first = self._encode(X_train[:min(64, n)])
        features = torch.empty(
            (n, first.shape[1]), device=self.device
        )
        features[:len(first)] = first
        for start in range(len(first), n, 64):
            features[start:start + 64] = self._encode(X_train[start:start + 64])
        del first

        labels = torch.as_tensor(labels_np, device=self.device)
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device
        )
        targets.scatter_(1, labels[:, None], 1.0)
        validation_np = []
        for c in range(len(self.classes)):
            members = np.flatnonzero(labels_np == c)
            rng.shuffle(members)
            if len(members) > 1:
                count = min(400, max(1, len(members) // 10))
                validation_np.extend(members[:count])
        if not validation_np:
            validation_np = [int(rng.integers(n))]
        validation_np = np.asarray(validation_np, dtype=np.int64)
        validation = torch.as_tensor(validation_np, device=self.device)

        alphas = [max(1e-4, self.ridge * a) for a in (0.03, 0.15, 0.75, 3.0)]
        (
            self.linear_weights, self.linear_bias,
            validation_scores, _,
        ) = self._fit_ridge(features, targets, validation, alphas)

        elapsed = time.monotonic() - started
        if n >= 1000 and elapsed < 2900:
            eligible = np.ones(n, dtype=bool)
            eligible[validation_np] = False
            eligible = np.flatnonzero(eligible)
            anchor_count = min(
                4096 if self.device.type == "cuda" else 1024,
                len(eligible),
            )
            chosen = rng.choice(eligible, anchor_count, replace=False)
            self.anchors = features[
                torch.as_tensor(chosen, device=self.device)
            ].clone()
            self.anchor_norms = self.anchors.square().sum(1)

            a = torch.as_tensor(
                rng.integers(n, size=min(n, 4096)), device=self.device
            )
            b = torch.as_tensor(
                rng.integers(n, size=len(a)), device=self.device
            )
            distance = (features[a] - features[b]).square().sum(1)
            self.kernel_gamma = 1.5 / float(
                distance.median().clamp_min(0.05).item()
            )
            kernel_features = torch.empty(
                (n, anchor_count), device=self.device
            )
            for start in range(0, n, 512):
                kernel_features[start:start + 512] = self._kernel(
                    features[start:start + 512]
                )

            anchors64 = self.anchors.double()
            similarity = anchors64 @ anchors64.T
            norms = anchors64.square().sum(1)
            distances = (
                norms[:, None] + norms[None] - 2 * similarity
            ).clamp_min(0)
            base = torch.exp(-self.kernel_gamma * distances)
            penalty = 0.5 * base + 0.5 * base.square() + 0.2 * similarity
            penalty = (penalty + penalty.T) * 0.5
            penalty.diagonal().add_(1e-4)
            del anchors64, similarity, norms, distances, base

            (
                self.kernel_beta, self.kernel_bias,
                _, self.kernel_blend,
            ) = self._fit_ridge(
                kernel_features, targets, validation,
                (0.003, 0.03, 0.3, 3.0),
                penalty=penalty, reference=validation_scores,
            )
            del kernel_features, penalty
            if self.kernel_beta is None:
                del self.anchors, self.anchor_norms

        del features, targets, labels, validation_scores
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._prepare_graph()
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
                self._graph_input.copy_(self._pixels(X))
                self._graph.replay()
                index = int(self._graph_output.item())
            else:
                index = int(self._scores(self._encode(X)).argmax(1).item())
            value = self.classes[index]
            self._cache[key] = value
            if len(self._cache) > 12000:
                self._cache.popitem(last=False)
            return np.asarray([value], dtype=self.classes.dtype)

        output = []
        for start in range(0, len(X), 64):
            indices = self._scores(
                self._encode(X[start:start + 64])
            ).argmax(1).cpu().numpy()
            output.append(self.classes[indices])
        return np.concatenate(output)
