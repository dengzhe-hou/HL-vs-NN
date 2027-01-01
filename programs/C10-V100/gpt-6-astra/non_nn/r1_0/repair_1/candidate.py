import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=32, ridge=None):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = ridge
        self._cache = OrderedDict()

    def _tensor(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _descriptors(self, rgb, appearance=False):
        b = rgb.shape[0]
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

        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.atan2(gy, gx).mul(4.0 / math.pi).remainder(8.0)
        lower = angle.floor()
        fraction = angle - lower
        lower = lower.long()

        hist = torch.zeros(
            (b, 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(
            1, lower[:, None], (magnitude * (1.0 - fraction))[:, None]
        )
        hist.scatter_add_(
            1, ((lower + 1) % 8)[:, None], (magnitude * fraction)[:, None]
        )

        descriptors = []
        appearance_parts = None
        for cell in (2, 4):
            side = 32 // cell
            hc = hist.reshape(b, 8, side, cell, side, cell).mean((3, 5))
            cc = rgb.reshape(b, 3, side, cell, side, cell).mean((3, 5))
            hp = hc.unfold(2, 4, 1).unfold(3, 4, 1)
            cp = cc.unfold(2, 4, 1).unfold(3, 4, 1)
            hp = hp.permute(0, 2, 3, 1, 4, 5).contiguous()
            cp = cp.permute(0, 2, 3, 1, 4, 5).contiguous()

            hp = (hp * self.window).reshape(b, -1, 128)
            hp = hp / hp.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
            hp = hp.clamp_max(0.2)
            hp = (hp / hp.sum(-1, keepdim=True).clamp_min(1e-8)).sqrt()

            cp = cp.reshape(b, -1, 3, 16)
            cm = cp.mean(-1)
            centered = cp - cm[..., None]
            contrast = centered.square().mean(
                (-1, -2), keepdim=True
            ).add(0.01).sqrt()
            color = (centered / contrast).flatten(-2).mul(0.12)
            means = (cm - 0.5).mul(0.7)
            descriptors.append(torch.cat((hp, color, means), dim=-1))

            if appearance and cell == 4:
                color_grid = (cc - 0.5).flatten(1)
                color_grid = color_grid / color_grid.norm(
                    dim=1, keepdim=True
                ).clamp_min(1e-6)
                color_energy = (cc - 0.5).square().flatten(1)
                color_energy = color_energy / color_energy.norm(
                    dim=1, keepdim=True
                ).clamp_min(1e-6)
                hg = hc.flatten(1).clamp_min(0).sqrt()
                hg = hg / hg.norm(dim=1, keepdim=True).clamp_min(1e-6)
                appearance_parts = torch.cat(
                    (0.4 * color_grid, 0.15 * color_energy, 0.3 * hg), dim=1
                )

        return torch.cat(descriptors, dim=1), appearance_parts

    def _project(self, descriptors):
        return ((descriptors - self.pca_mean) @ self.projection).clamp(-8, 8)

    def _posterior(self, x):
        logits = (
            x.square() @ self.gmm_inv.T
            - 2.0 * (x @ self.gmm_mean_inv.T)
            + self.gmm_constant
        )
        return torch.softmax(logits.mul_(-0.5), dim=-1)

    def _set_gmm_cache(self):
        self.gmm_inv = self.gmm_var.reciprocal()
        self.gmm_mean_inv = self.gmm_mean * self.gmm_inv
        self.gmm_constant = (
            (self.gmm_mean.square() * self.gmm_inv).sum(1)
            + self.gmm_var.log().sum(1)
            - 2.0 * self.gmm_weight.log()
        )
        self.gmm_std = self.gmm_var.sqrt()

    def _encode(self, rgb):
        raw, appearance = self._descriptors(rgb, appearance=True)
        x = self._project(raw)
        b, p, d = x.shape
        k = self.components
        q = self._posterior(x.reshape(-1, d)).reshape(b, p, k)

        weighted = (
            q[:, None] * self.regions[None, :, :, None]
        ).permute(0, 1, 3, 2).reshape(b, 5 * k, p)
        count = weighted.sum(-1).reshape(b, 5, k, 1)
        sums = torch.bmm(weighted, x).reshape(b, 5, k, d)
        squares = torch.bmm(weighted, x.square()).reshape(b, 5, k, d)

        means = self.gmm_mean[None, None]
        first = (sums - count * means) / self.gmm_std[None, None]
        second = (
            squares - 2.0 * means * sums + count * means.square()
        ) / self.gmm_var[None, None] - count

        scale = self.region_mass[None, :, None, None]
        probability = self.gmm_weight.sqrt()[None, None, :, None]
        first = first / (scale * probability)
        second = second / (scale * probability * math.sqrt(2.0))

        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = fv.sign() * fv.abs().clamp_min(1e-16).sqrt()
        fv = fv / fv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fv = (fv * self.region_scale[None, :, None]).flatten(1)
        bias = torch.ones((b, 1), device=self.device)
        return torch.cat((fv, appearance, bias), dim=1)

    def _initialize_geometry(self):
        axis = torch.arange(4, device=self.device).float() - 1.5
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.window = torch.exp(-(xx.square() + yy.square()) / 4.5)

        positions = []
        for cell in (2, 4):
            centers = (
                torch.arange(32 // cell - 3, device=self.device).float() + 2
            ) * (cell / 32.0)
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            positions.append(torch.stack((yy.flatten(), xx.flatten()), dim=1))
        pos = torch.cat(positions)
        top = ((0.75 - pos[:, 0]) * 2.0).clamp(0, 1)
        left = ((0.75 - pos[:, 1]) * 2.0).clamp(0, 1)
        self.regions = torch.stack(
            (
                torch.ones_like(top),
                top * left,
                top * (1.0 - left),
                (1.0 - top) * left,
                (1.0 - top) * (1.0 - left),
            )
        )
        self.region_mass = self.regions.sum(1).clamp_min(1e-6)
        self.region_scale = torch.tensor(
            [math.sqrt(0.4)] + [math.sqrt(0.15)] * 4,
            device=self.device,
        )

    def _fit_dictionary(self, X, rng):
        indices = rng.permutation(len(X))[:min(768, len(X))]
        samples = []
        for start in range(0, len(indices), 64):
            rgb = self._tensor(X[indices[start:start + 64]])
            local, _ = self._descriptors(rgb)
            samples.append(local.reshape(-1, local.shape[-1]))
        local = torch.cat(samples)
        if local.shape[0] > 120000:
            take = rng.choice(local.shape[0], 120000, replace=False)
            local = local[torch.as_tensor(take, device=self.device)]
        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(1, len(local) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        values = values[-self.dims:].clamp_min(1e-5)
        self.projection = vectors[:, -self.dims:] * values.pow(-0.5)[None]
        x = self._project(local)
        del local, centered, covariance, samples

        n, d = x.shape
        chosen = [int(rng.integers(n))]
        nearest = (x - x[chosen[0]]).square().sum(1)
        for _ in range(1, self.components):
            probabilities = nearest.double()
            total = probabilities.sum()
            if total.item() <= 1e-12:
                idx = int(rng.integers(n))
            else:
                cumulative = probabilities.cumsum(0)
                threshold = float(rng.random()) * total
                idx = int(torch.searchsorted(cumulative, threshold).clamp_max(n - 1))
            chosen.append(idx)
            nearest = torch.minimum(
                nearest, (x - x[idx]).square().sum(1)
            )

        means = x[torch.tensor(chosen, device=self.device)].clone()
        for _ in range(12):
            counts = torch.zeros(self.components, device=self.device)
            sums = torch.zeros_like(means)
            for start in range(0, n, 8192):
                xb = x[start:start + 8192]
                distances = (
                    xb.square().sum(1, keepdim=True)
                    + means.square().sum(1)[None]
                    - 2 * xb @ means.T
                )
                assignments = distances.argmin(1)
                counts.index_add_(0, assignments, torch.ones_like(assignments, dtype=x.dtype))
                sums.index_add_(0, assignments, xb)
            updated = sums / counts[:, None].clamp_min(1)
            means = torch.where((counts > 0)[:, None], updated, means)

        self.gmm_mean = means
        self.gmm_var = x.var(0, unbiased=False).clamp_min(0.05).expand(
            self.components, d
        ).clone()
        self.gmm_weight = torch.full(
            (self.components,), 1.0 / self.components, device=self.device
        )

        for _ in range(25):
            self._set_gmm_cache()
            count = torch.zeros(self.components, device=self.device)
            sums = torch.zeros_like(means)
            squares = torch.zeros_like(means)
            for start in range(0, n, 8192):
                xb = x[start:start + 8192]
                q = self._posterior(xb)
                count += q.sum(0)
                sums += q.T @ xb
                squares += q.T @ xb.square()
            safe_count = count.clamp_min(1e-5)
            new_mean = sums / safe_count[:, None]
            new_var = (
                squares / safe_count[:, None] - new_mean.square()
            ).clamp_min(0.04)
            active = count > 1.0
            self.gmm_mean = torch.where(
                active[:, None], new_mean, self.gmm_mean
            )
            self.gmm_var = torch.where(
                active[:, None], new_var, self.gmm_var
            )
            self.gmm_weight = count.clamp_min(1.0)
            self.gmm_weight /= self.gmm_weight.sum()
        self._set_gmm_cache()

    def _accumulate(self, features, labels, indices, gram, rhs):
        for start in range(0, len(indices), 512):
            ids = indices[start:start + 512]
            index = torch.as_tensor(ids, device=self.device, dtype=torch.long)
            f = features.index_select(0, index).reshape(-1, features.shape[-1]).float()
            target = labels.index_select(0, index).repeat_interleave(2)
            gram.addmm_(f.T, f)
            rhs.T.index_add_(0, target, f)

    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        matrix.diagonal().add_(regularization)
        matrix[-1, -1] -= regularization * 0.999
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            raise RuntimeError("Ridge system is not positive definite.")
        return torch.cholesky_solve(rhs, factor)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.72, torch.cuda.current_device())
            torch.backends.cuda.matmul.allow_tf32 = False
        rng = np.random.default_rng(seed)
        X = np.asarray(X_train)
        y = np.asarray(y_train)
        self.classes, encoded_labels = np.unique(y, return_inverse=True)
        self.classes_ = self.classes
        self._cache.clear()

        if X.ndim != 4 or X.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(X) != len(y) or len(X) == 0:
            raise ValueError("Training images and labels must have equal, positive length.")

        self._initialize_geometry()
        self._fit_dictionary(X, rng)

        n = len(X)
        labels = torch.as_tensor(encoded_labels, device=self.device, dtype=torch.long)
        features = None
        for start in range(0, n, 64):
            rgb = self._tensor(X[start:start + 64])
            paired = torch.stack((rgb, rgb.flip(-1)), dim=1).flatten(0, 1)
            f = self._encode(paired)
            if features is None:
                dimension = f.shape[1]
                features = torch.empty(
                    (n, 2, dimension), dtype=torch.float16, device=self.device
                )
            features[start:start + len(rgb)] = f.reshape(len(rgb), 2, -1)

        order = rng.permutation(n)
        validation_size = min(4000, max(1, n // 10)) if n >= 20 else 0
        validation = order[:validation_size]
        training = order[validation_size:]
        dimension = features.shape[-1]
        gram = torch.zeros((dimension, dimension), device=self.device)
        rhs = torch.zeros((dimension, len(self.classes)), device=self.device)
        self._accumulate(features, labels, training, gram, rhs)

        candidates = (
            [float(self.ridge)]
            if self.ridge is not None
            else [1.0, 0.1, 10.0, 100.0]
        )
        best_regularization = candidates[0]
        best_accuracy = -1.0
        if validation_size:
            val_ids = torch.as_tensor(validation, device=self.device)
            val_features = features.index_select(0, val_ids).float().mean(1)
            val_labels = labels.index_select(0, val_ids)
            for regularization in candidates:
                weights = self._solve(gram, rhs, regularization)
                accuracy = (
                    (val_features @ weights).argmax(1) == val_labels
                ).float().mean().item()
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_regularization = regularization
                del weights
                if time.monotonic() - started > 3450:
                    break
            del val_features, val_labels
            self._accumulate(features, labels, validation, gram, rhs)

        self.selected_ridge_ = best_regularization
        self.validation_accuracy_ = best_accuracy if validation_size else None
        self.weights = self._solve(
            gram, rhs, best_regularization * n / max(1, len(training))
        )
        del features, gram, rhs, labels
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        warmup = self._tensor(X[:1])
        self._encode(torch.cat((warmup, warmup.flip(-1)), dim=0)) @ self.weights
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if len(images) == 1:
            key = images[0].tobytes()
            if key in self._cache:
                label = self._cache[key]
                self._cache.move_to_end(key)
                return np.asarray([label], dtype=self.classes.dtype)
            rgb = self._tensor(images)
            paired = torch.cat((rgb, rgb.flip(-1)), dim=0)
            scores = (self._encode(paired) @ self.weights).mean(0)
            label = self.classes[int(scores.argmax().item())]
            self._cache[key] = label
            if len(self._cache) > 256:
                self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 32):
            rgb = self._tensor(images[start:start + 32])
            paired = torch.stack((rgb, rgb.flip(-1)), dim=1).flatten(0, 1)
            scores = (self._encode(paired) @ self.weights).reshape(
                len(rgb), 2, len(self.classes)
            ).mean(1)
            predictions = scores.argmax(1).cpu().numpy()
            result[start:start + len(rgb)] = self.classes[predictions]
        return result
