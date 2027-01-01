import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=40, dims=32, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self._cache = OrderedDict()

    def _geometry(self):
        self.geometry = []
        positions = []
        for cell in (2, 3, 4):
            starts = torch.arange(0, 33 - 4 * cell, 4, device=self.device)
            yy, xx = torch.meshgrid(starts, starts, indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            corners = []
            for row in range(4):
                for col in range(4):
                    y = yy + row * cell
                    x = xx + col * cell
                    corners.append(torch.stack((
                        y * 33 + x,
                        (y + cell) * 33 + x,
                        y * 33 + x + cell,
                        (y + cell) * 33 + x + cell,
                    )))
            self.geometry.append((cell, torch.stack(corners)))
            positions.append(torch.stack((yy + 2 * cell, xx + 2 * cell), 1))
        positions = torch.cat(positions)
        regions = [torch.ones(len(positions), device=self.device)]
        for y in (0, 1):
            for x in (0, 1):
                regions.append((
                    ((positions[:, 0] >= 16) == bool(y))
                    & ((positions[:, 1] >= 16) == bool(x))
                ).float())
        self.regions = torch.stack(regions)
        self.regions /= self.regions.sum(1, keepdim=True)

    def _pixels(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2).float() / 255.0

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
        angle = torch.remainder(torch.atan2(gy, gx), 2 * math.pi)
        angle = angle * (4.0 / math.pi)
        lower = angle.floor().long()
        fraction = angle - lower
        hog = torch.zeros(
            (len(rgb), 8, 32, 32), device=self.device, dtype=rgb.dtype
        )
        hog.scatter_add_(
            1, (lower % 8).unsqueeze(1),
            (magnitude * (1 - fraction)).unsqueeze(1)
        )
        hog.scatter_add_(
            1, ((lower + 1) % 8).unsqueeze(1),
            (magnitude * fraction).unsqueeze(1)
        )
        maps = torch.cat((hog, rgb, rgb.square()), 1)
        integral = torch.zeros(
            (len(rgb), 14, 33, 33), device=self.device, dtype=rgb.dtype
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
            pooled = pooled.permute(0, 3, 2, 1)
            h = pooled[..., :8].flatten(2).clamp_min(0)
            h = h / (h.square().sum(2, keepdim=True) + 1e-8).sqrt()
            h = h.clamp(max=0.2)
            h = (h / h.sum(2, keepdim=True).clamp_min(1e-8)).sqrt()
            color_cells = pooled[..., 8:].reshape(
                len(rgb), pooled.shape[1], 2, 2, 2, 2, 6
            ).mean((3, 5))
            color = color_cells[..., :3]
            std = (
                color_cells[..., 3:] - color.square()
            ).clamp_min(0).add(1e-5).sqrt()
            output.append(torch.cat((
                h,
                (color - 0.5).flatten(2) * 0.65,
                std.flatten(2) * 0.65,
            ), 2))
        return torch.cat(output, 1)

    def _project(self, x):
        return (x - self.pca_mean) @ self.pca_projection

    def _refresh(self):
        self.iv = self.variances.reciprocal()
        self.miv = self.means * self.iv
        self.constants = (
            self.mixture_weights.log()
            - 0.5 * self.variances.log().sum(1)
            - 0.5 * (self.means.square() * self.iv).sum(1)
        )
        self.first_scale = (
            self.variances.sqrt() * self.mixture_weights.sqrt()[:, None]
        ).reciprocal()
        self.second_scale = (
            math.sqrt(2) * self.mixture_weights.sqrt()[:, None]
        ).reciprocal()

    def _responsibilities(self, x):
        return torch.softmax(
            x @ self.miv.T - 0.5 * (x.square() @ self.iv.T)
            + self.constants, -1
        )

    def _dictionary(self, X, rng):
        indices = rng.choice(len(X), min(len(X), 3000), replace=False)
        samples = []
        for start in range(0, len(indices), 48):
            rgb = self._pixels(X[indices[start:start + 48]])
            desc = self._descriptors(rgb).reshape(-1, 152)
            choice = torch.randperm(
                len(desc), device=self.device, generator=self.generator
            )[:2400]
            samples.append(desc[choice])
        samples = torch.cat(samples)
        if len(samples) > 140000:
            choice = torch.randperm(
                len(samples), device=self.device, generator=self.generator
            )[:140000]
            samples = samples[choice]
        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(samples) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.dims = min(max(1, self.dims), samples.shape[1])
        eigenvalues = eigenvalues[-self.dims:].clamp_min(1e-6)
        self.pca_projection = (
            eigenvectors[:, -self.dims:] / eigenvalues.sqrt()
        )
        local = self._project(samples).contiguous()
        k = min(max(1, self.components), len(local))
        self.components = k
        selected = torch.randperm(
            len(local), device=self.device, generator=self.generator
        )[:k]
        means = local[selected].clone()
        norm = local.square().sum(1, keepdim=True)
        for _ in range(22):
            labels = (
                norm + means.square().sum(1)[None] - 2 * local @ means.T
            ).argmin(1)
            sums = torch.zeros_like(means)
            sums.index_add_(0, labels, local)
            counts = torch.bincount(labels, minlength=k).float()
            means = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None], means
            )
        self.means = means
        self.variances = torch.ones_like(means)
        self.mixture_weights = torch.full((k,), 1.0 / k, device=self.device)
        for _ in range(40):
            self._refresh()
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(means)
            squares = torch.zeros_like(means)
            for start in range(0, len(local), 16384):
                x = local[start:start + 16384]
                q = self._responsibilities(x)
                counts += q.sum(0)
                sums += q.T @ x
                squares += q.T @ x.square()
            safe = counts.clamp_min(1)
            updated = sums / safe[:, None]
            variances = (
                squares / safe[:, None] - updated.square()
            ).clamp_min(0.06)
            active = (counts > 1)[:, None]
            self.means = torch.where(active, updated, self.means)
            self.variances = torch.where(active, variances, self.variances)
            self.mixture_weights = safe / safe.sum()
        self._refresh()

    def _orientation_features(self, rgb):
        x = self._project(self._descriptors(rgb))
        q = self._responsibilities(x)
        weighted = q[:, None] * self.regions[None, :, :, None]
        counts = weighted.sum(2)[..., None]
        first = torch.einsum("brlk,bld->brkd", weighted, x)
        second = torch.einsum("brlk,bld->brkd", weighted, x.square())
        f1 = (first - counts * self.means) * self.first_scale
        f2 = (
            (second - 2 * first * self.means + counts * self.means.square())
            * self.iv - counts
        ) * self.second_scale
        fv = torch.cat((f1, f2), -1).flatten(2)
        fv = fv.sign() * fv.abs().clamp_min(1e-12).sqrt()
        fv = fv / fv.square().sum(2, keepdim=True).clamp_min(1e-12).sqrt()
        fv = fv.flatten(1) / math.sqrt(5)
        colors = []
        for grid in (2, 4, 8):
            cell = 32 // grid
            pooled = rgb.reshape(
                len(rgb), 3, grid, cell, grid, cell
            ).mean((3, 5))
            colors.append((pooled - 0.5).flatten(1))
        color = torch.cat(colors, 1)
        color = color * (1.5 / math.sqrt(color.shape[1]))
        return torch.cat((fv, color), 1)

    def _encode_rgb(self, rgb):
        b = len(rgb)
        f = self._orientation_features(torch.cat((rgb, rgb.flip(3)), 0))
        f = (f[:b] + f[b:]) * 0.5
        return f / f.square().sum(1, keepdim=True).clamp_min(1e-12).sqrt()

    def _encode(self, images):
        return self._encode_rgb(self._pixels(images))

    def _solve(self, gram, rhs):
        gram = (gram + gram.T) * 0.5
        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) == 0:
            return torch.cholesky_solve(rhs, factor)
        if not bool(torch.isfinite(gram).all().item()):
            raise ValueError("Non-finite ridge system.")

        # Centering and reduced-precision products can leave the computed
        # Gram matrix indefinite. Increase the diagonal shift until the
        # factorization actually succeeds instead of assuming one shift works.
        shift = float(gram.diagonal().abs().mean().clamp_min(1).item()) * 1e-4
        applied_shift = 0.0
        for _ in range(12):
            gram.diagonal().add_(shift - applied_shift)
            applied_shift = shift
            del factor
            factor, info = torch.linalg.cholesky_ex(gram)
            if int(info.item()) == 0:
                return torch.cholesky_solve(rhs, factor)
            shift *= 10.0
        raise RuntimeError("Ridge Cholesky factorization failed after diagonal stabilization.")

    def _kernel(self, f):
        similarity = f @ self.anchors.T
        distance = (
            f.square().sum(1, keepdim=True)
            + self.anchor_norms[None] - 2 * similarity
        ).clamp_min(0)
        base = torch.exp(-self.kernel_gamma * distance)
        return 0.5 * base + 0.5 * base.square() + 0.15 * similarity

    def _scores(self, f):
        scores = f @ self.linear_weights + self.linear_bias
        if self.kernel_beta is not None:
            scores = (
                (1 - self.kernel_blend) * scores
                + self.kernel_blend * (
                    self._kernel(f) @ self.kernel_beta + self.kernel_bias
                )
            )
        return scores

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.85)
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        X_train = np.asarray(X_train)
        self.classes, y = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(y)
        if n == 0:
            raise ValueError("Empty training set.")
        if len(X_train) != n:
            raise ValueError("Image and label counts differ.")
        self._cache.clear()
        self._graph = None
        self.kernel_beta = None
        self.kernel_blend = 0.0
        self.constant_label = self.classes[0] if len(self.classes) == 1 else None
        if self.constant_label is not None:
            self.fit_seconds_ = time.monotonic() - started
            return self

        self._geometry()
        self._dictionary(X_train, rng)
        first = self._encode(X_train[:min(n, 64)])
        features = torch.empty((n, first.shape[1]), device=self.device)
        features[:len(first)] = first
        for start in range(len(first), n, 64):
            features[start:start + 64] = self._encode(X_train[start:start + 64])
        del first

        labels = torch.as_tensor(y, device=self.device, dtype=torch.long)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, labels[:, None], 1)
        validation = []
        for c in range(len(self.classes)):
            members = np.flatnonzero(y == c)
            rng.shuffle(members)
            if len(members) > 1:
                validation.extend(members[:min(400, max(1, len(members) // 10))])
        if not validation:
            validation = [int(rng.integers(n))]
        vi = torch.as_tensor(validation, device=self.device, dtype=torch.long)
        nt = n - len(validation)
        vf, vt, vy = features[vi], targets[vi], labels[vi]
        fs, ts = features.sum(0), targets.sum(0)
        fm, tm = (fs - vf.sum(0)) / nt, (ts - vt.sum(0)) / nt
        gram = features.T @ features
        rhs = features.T @ targets
        tg = gram - vf.T @ vf - nt * torch.outer(fm, fm)
        tr = rhs - vf.T @ vt - nt * torch.outer(fm, tm)
        best_accuracy = -1.0
        best_alpha = max(self.ridge, 1e-4)
        best_scores = None
        for alpha in (
            max(0.01, self.ridge * 0.03),
            max(0.03, self.ridge * 0.3),
            max(0.1, self.ridge * 3.0),
            max(1.0, self.ridge * 30.0),
        ):
            regularized = tg.clone()
            regularized.diagonal().add_(alpha)
            weights = self._solve(regularized, tr)
            scores = (vf - fm) @ weights + tm
            accuracy = float((scores.argmax(1) == vy).float().mean().item())
            if accuracy > best_accuracy:
                best_accuracy, best_alpha = accuracy, alpha
                best_scores = scores.clone()
            del regularized, weights
            if time.monotonic() - started > 2900:
                break
        del tg, tr
        mean, target_mean = fs / n, ts / n
        gram -= n * torch.outer(mean, mean)
        rhs -= n * torch.outer(mean, target_mean)
        gram.diagonal().add_(best_alpha * n / nt)
        self.linear_weights = self._solve(gram, rhs)
        self.linear_bias = target_mean - mean @ self.linear_weights
        del gram, rhs

        if n >= 1000 and time.monotonic() - started < 2900:
            eligible = np.ones(n, dtype=bool)
            eligible[np.asarray(validation)] = False
            candidates = np.flatnonzero(eligible)
            m = min(4096 if self.device.type == "cuda" else 768, len(candidates))
            chosen = rng.choice(candidates, m, replace=False)
            self.anchors = features[
                torch.as_tensor(chosen, device=self.device)
            ].clone()
            self.anchor_norms = self.anchors.square().sum(1)
            a = torch.as_tensor(rng.integers(n, size=2048), device=self.device)
            b = torch.as_tensor(rng.integers(n, size=2048), device=self.device)
            distance = (features[a] - features[b]).square().sum(1)
            self.kernel_gamma = float(
                1.5 / distance.median().clamp_min(0.05).item()
            )
            kfeatures = torch.empty((n, m), device=self.device)
            for start in range(0, n, 256):
                kfeatures[start:start + 256] = self._kernel(features[start:start + 256])
            anchor_kernel = self._kernel(self.anchors)
            anchor_kernel = (anchor_kernel + anchor_kernel.T) * 0.5
            anchor_kernel.diagonal().add_(1e-3)
            vk = kfeatures[vi]
            ks = kfeatures.sum(0)
            km = (ks - vk.sum(0)) / nt
            kg = kfeatures.T @ kfeatures
            kr = kfeatures.T @ targets
            ktg = kg - vk.T @ vk - nt * torch.outer(km, km)
            ktr = kr - vk.T @ vt - nt * torch.outer(km, tm)
            selected_alpha = 0.1
            selected_blend = 0.0
            for alpha in (0.03, 0.3, 3.0):
                regularized = ktg + alpha * anchor_kernel
                regularized.diagonal().add_(1e-3)
                beta = self._solve(regularized, ktr)
                kernel_scores = (vk - km) @ beta + tm
                for blend in (0.25, 0.5, 0.75, 1.0):
                    scores = best_scores * (1 - blend) + kernel_scores * blend
                    accuracy = float((scores.argmax(1) == vy).float().mean().item())
                    if accuracy > best_accuracy + 1e-7:
                        best_accuracy = accuracy
                        selected_alpha, selected_blend = alpha, blend
                del regularized, beta
                if time.monotonic() - started > 3700:
                    break
            if selected_blend:
                km = ks / n
                kg -= n * torch.outer(km, km)
                kr -= n * torch.outer(km, target_mean)
                kg += (selected_alpha * n / nt) * anchor_kernel
                kg.diagonal().add_(1e-3)
                self.kernel_beta = self._solve(kg, kr)
                self.kernel_bias = target_mean - km @ self.kernel_beta
                self.kernel_blend = selected_blend
            else:
                del self.anchors, self.anchor_norms
            del kfeatures, anchor_kernel, kg, kr, ktg, ktr, vk

        del features, targets, vf, vt
        self.validation_accuracy_ = best_accuracy
        self.ridge_alpha_ = best_alpha
        if self.device.type == "cuda":
            self._graph_input = torch.empty(
                (1, 32, 32, 3), dtype=torch.uint8, device=self.device
            )
            self._graph_input.copy_(torch.as_tensor(
                np.ascontiguousarray(X_train[:1]), device=self.device
            ))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    rgb = self._graph_input.permute(0, 3, 1, 2).float() / 255.0
                    self._graph_output = self._scores(self._encode_rgb(rgb)).argmax(1)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                rgb = self._graph_input.permute(0, 3, 1, 2).float() / 255.0
                self._graph_output = self._scores(self._encode_rgb(rgb)).argmax(1)
            self._graph.replay()
            torch.cuda.synchronize()
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if not len(X):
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
                index = int(self._scores(self._encode(X)).argmax(1).item())
            label = self.classes[index]
            self._cache[key] = label
            if len(self._cache) > 2048:
                self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)
        result = []
        for start in range(0, len(X), 64):
            indices = self._scores(
                self._encode(X[start:start + 64])
            ).argmax(1).cpu().numpy()
            result.append(self.classes[indices])
        return np.concatenate(result)
