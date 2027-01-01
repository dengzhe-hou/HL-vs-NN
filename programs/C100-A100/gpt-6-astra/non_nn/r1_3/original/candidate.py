import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=40, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    @staticmethod
    def _normalize(x, dim=-1):
        return x / torch.linalg.vector_norm(
            x, dim=dim, keepdim=True
        ).clamp_min(1e-8)

    def _pixels(self, images):
        if isinstance(images, torch.Tensor):
            x = images.to(self.device)
        else:
            x = torch.as_tensor(
                np.ascontiguousarray(images), device=self.device
            )
        return x.float().mul_(1.0 / 255.0)

    def _descriptors(self, rgb):
        gray = (
            rgb[..., 0] * 0.299
            + rgb[..., 1] * 0.587
            + rgb[..., 2] * 0.114
        )
        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = (gray[:, :, 2:] - gray[:, :, :-2]) * 0.5
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = torch.sqrt(dx.square() + dy.square() + 1e-12)
        orientation = torch.atan2(dy, dx) * (4.0 / np.pi)
        lower = torch.floor(orientation)
        fraction = orientation - lower
        index = lower.long().remainder_(8)

        hist = torch.zeros(
            (*gray.shape, 8), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(
            -1, index.unsqueeze(-1),
            (magnitude * (1.0 - fraction)).unsqueeze(-1)
        )
        hist.scatter_add_(
            -1, ((index + 1) % 8).unsqueeze(-1),
            (magnitude * fraction).unsqueeze(-1)
        )

        channels = torch.cat((hist, rgb), dim=-1)
        descriptors = []
        for cell in (2, 3, 4):
            width = 4 * cell
            blocks = channels.unfold(1, width, 2).unfold(2, width, 2)
            n, h, w = blocks.shape[:3]
            pooled = blocks.reshape(
                n, h, w, 11, 4, cell, 4, cell
            ).mean(dim=(5, 7))
            pooled = pooled.permute(0, 1, 2, 4, 5, 3).contiguous()
            pooled = pooled.reshape(n, h * w, 16, 11)

            sift = pooled[..., :8].reshape(n, h * w, 128)
            sift = torch.sqrt(
                sift / sift.sum(-1, keepdim=True).clamp_min(1e-8)
            )
            sift = self._normalize(sift.clamp_max(0.25))

            color = pooled[..., 8:].reshape(n, h * w, 48)
            color = (color - 0.5) * 0.30
            descriptors.append(torch.cat((sift, color), dim=-1))

        local = torch.cat(descriptors, dim=1)

        color_cells = rgb.reshape(-1, 8, 4, 8, 4, 3).mean(dim=(2, 4))
        color_cells = (color_cells - 0.5).reshape(len(rgb), -1)
        coarse_color = rgb.reshape(-1, 4, 8, 4, 8, 3).mean(dim=(2, 4))
        coarse_color = (coarse_color - 0.5).reshape(len(rgb), -1)
        hog_cells = hist.reshape(-1, 8, 4, 8, 4, 8).sum(dim=(2, 4))
        hog_cells = hog_cells.reshape(len(rgb), -1)
        hog_cells = torch.sqrt(
            hog_cells / hog_cells.sum(-1, keepdim=True).clamp_min(1e-8)
        )
        low = torch.cat(
            (
                self._normalize(color_cells) * 0.55,
                self._normalize(coarse_color) * 0.35,
                self._normalize(hog_cells) * 0.40,
            ),
            dim=1,
        )
        return local, low

    def _make_regions(self):
        positions = []
        for cell in (2, 3, 4):
            width = 4 * cell
            centers = (
                torch.arange(
                    0, 33 - width, 2, device=self.device,
                    dtype=torch.float32
                ) + width * 0.5
            ) / 32.0
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            positions.append(torch.stack((yy.flatten(), xx.flatten()), -1))
        positions = torch.cat(positions, dim=0)
        y, x = positions[:, 0], positions[:, 1]
        left = (1.5 - 2.0 * x).clamp(0, 1)
        top = (1.5 - 2.0 * y).clamp(0, 1)
        self.regions = torch.stack(
            (
                torch.ones_like(x),
                top * left,
                top * (1.0 - left),
                (1.0 - top) * left,
                (1.0 - top) * (1.0 - left),
            ),
            dim=0,
        )

    def _posterior(self, x):
        logits = (
            x @ self.mean_precision.T
            - 0.5 * (x.square() @ self.precision.T)
            + self.log_constant
        )
        return torch.softmax(logits, dim=-1)

    def _update_gmm_constants(self):
        self.precision = self.variance.reciprocal()
        self.mean_precision = self.means * self.precision
        self.log_constant = (
            self.mixture_weights.log()
            - 0.5 * (
                self.variance.log().sum(-1)
                + (self.means.square() * self.precision).sum(-1)
            )
        )
        self.inv_std = torch.rsqrt(self.variance)
        self.inv_sqrt_weight = torch.rsqrt(self.mixture_weights)

    def _fit_gmm(self, x, rng):
        count, dimension = x.shape
        k = min(self.components, count)
        self.components = k
        indices = rng.choice(count, k, replace=False)
        means = x[torch.as_tensor(indices, device=self.device)].clone()
        x_squared = x.square()
        x_norm = x_squared.sum(-1, keepdim=True)

        for _ in range(18):
            distances = (
                x_norm + means.square().sum(-1)[None]
                - 2.0 * (x @ means.T)
            )
            labels = distances.argmin(-1)
            totals = torch.zeros(
                k, dimension, device=self.device, dtype=torch.float32
            )
            totals.index_add_(0, labels, x)
            masses = torch.bincount(labels, minlength=k).float()
            updated = totals / masses.clamp_min(1)[:, None]
            empty = masses < 1
            if bool(empty.any()):
                worst = distances.min(-1).values.topk(
                    int(empty.sum().item())
                ).indices
                updated[empty] = x[worst]
            means = updated

        distances = (
            x_norm + means.square().sum(-1)[None] - 2.0 * (x @ means.T)
        )
        labels = distances.argmin(-1)
        totals = torch.zeros_like(means)
        totals2 = torch.zeros_like(means)
        totals.index_add_(0, labels, x)
        totals2.index_add_(0, labels, x_squared)
        masses = torch.bincount(labels, minlength=k).float().clamp_min(1)
        self.means = totals / masses[:, None]
        self.variance = (
            totals2 / masses[:, None] - self.means.square()
        ).clamp_min(0.04)
        self.mixture_weights = masses / masses.sum()
        self._update_gmm_constants()

        for _ in range(32):
            masses = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(self.means)
            sums2 = torch.zeros_like(self.means)
            for start in range(0, count, 8192):
                z = x[start:start + 8192]
                q = self._posterior(z)
                masses += q.sum(0)
                sums += q.T @ z
                sums2 += q.T @ z.square()
            masses = masses.clamp_min(1e-3)
            self.means = sums / masses[:, None]
            self.variance = (
                sums2 / masses[:, None] - self.means.square()
            ).clamp_min(0.025)
            self.mixture_weights = masses / masses.sum()
            self._update_gmm_constants()

    def _encode_rgb(self, rgb):
        local, low = self._descriptors(rgb)
        x = ((local - self.pca_mean) @ self.pca_projection).clamp(-7, 7)
        q = self._posterior(x)
        n, length, _ = q.shape
        regional_q = (
            q.transpose(1, 2)[:, None] * self.regions[None, :, None, :]
        ).reshape(n, 5 * self.components, length)
        mass = regional_q.sum(-1).reshape(n, 5, self.components, 1)
        first_moment = torch.bmm(regional_q, x).reshape(
            n, 5, self.components, self.dims
        )
        second_moment = torch.bmm(regional_q, x.square()).reshape(
            n, 5, self.components, self.dims
        )

        first = (
            (first_moment - mass * self.means)
            * self.inv_std
            * self.inv_sqrt_weight[:, None]
        )
        second = (
            (
                second_moment
                - 2.0 * first_moment * self.means
                + mass * self.means.square()
            ) * self.precision - mass
        ) * (self.inv_sqrt_weight[:, None] * (2.0 ** -0.5))

        fisher = torch.cat((first, second), dim=-1).reshape(n, 5, -1)
        fisher = fisher.sign() * torch.sqrt(fisher.abs().clamp_min(1e-16))
        fisher = self._normalize(fisher)
        fisher = fisher * self.region_scale
        fisher = fisher.reshape(n, -1)
        return self._normalize(torch.cat((fisher, low), dim=-1))

    def _encode(self, images, shifts=None):
        rgb = self._pixels(images)
        if shifts is not None:
            shifts = torch.as_tensor(shifts, device=self.device)
            coordinates = torch.arange(32, device=self.device)
            iy = coordinates[None] + shifts[:, 0, None]
            ix = coordinates[None] + shifts[:, 1, None]
            iy = iy.abs()
            ix = ix.abs()
            iy = torch.where(iy > 31, 62 - iy, iy)
            ix = torch.where(ix > 31, 62 - ix, ix)
            batch = torch.arange(len(rgb), device=self.device)[:, None, None]
            rgb = rgb[batch, iy[:, :, None], ix[:, None, :]]

        n = len(rgb)
        both = torch.cat((rgb, rgb.flip(2)), dim=0)
        encoded = self._encode_rgb(both)
        return self._normalize(encoded[:n] + encoded[n:])

    def _statistics(self, features, labels, indices):
        dimension = features.shape[1]
        gram = torch.zeros(
            dimension, dimension, device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros(
            dimension, len(self.classes), device=self.device
        )
        total = torch.zeros(dimension, device=self.device)
        counts = torch.zeros(len(self.classes), device=self.device)
        for start in range(0, len(indices), 512):
            selected = indices[start:start + 512]
            z = features[selected]
            target = labels[selected]
            gram.addmm_(z.T, z)
            total += z.sum(0)
            rhs.index_add_(1, target, z.T)
            counts += torch.bincount(
                target, minlength=len(self.classes)
            ).float()
        return gram, rhs, total, counts, len(indices)

    def _ridge_solution(self, gram, rhs, total, counts, count, penalty):
        mean = total / float(count)
        prior = counts / float(count)
        centered = gram - total[:, None] * mean[None, :]
        centered.diagonal().add_(float(penalty))
        target = rhs - total[:, None] * prior[None, :]
        factor = torch.linalg.cholesky(centered)
        weights = torch.cholesky_solve(target, factor)
        intercept = prior - mean @ weights
        return weights, intercept

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        rng = np.random.default_rng(int(seed))
        labels_np = np.asarray(y_train).reshape(-1)
        self.classes, inverse = np.unique(labels_np, return_inverse=True)
        labels = torch.as_tensor(
            inverse, device=self.device, dtype=torch.long
        )
        count = len(labels_np)
        self._make_regions()
        self.region_scale = torch.tensor(
            [0.70710678, 0.35355339, 0.35355339, 0.35355339, 0.35355339],
            device=self.device,
        ).reshape(1, 5, 1)

        chosen = rng.permutation(count)[:min(count, 1024)]
        samples = []
        for start in range(0, len(chosen), 32):
            ids = chosen[start:start + 32]
            local, _ = self._descriptors(self._pixels(X_train[ids]))
            positions = rng.choice(
                local.shape[1], min(96, local.shape[1]), replace=False
            )
            positions = torch.as_tensor(positions, device=self.device)
            samples.append(local[:, positions].reshape(-1, local.shape[-1]))
        local = torch.cat(samples, dim=0)
        del samples
        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.dims = min(self.dims, local.shape[-1])
        eigenvalues = eigenvalues[-self.dims:].clamp_min(1e-5)
        self.pca_projection = (
            eigenvectors[:, -self.dims:] / eigenvalues.sqrt()[None]
        ).contiguous()
        projected = (centered @ self.pca_projection).clamp(-7, 7)
        if len(projected) > 65536:
            ids = rng.choice(len(projected), 65536, replace=False)
            projected = projected[
                torch.as_tensor(ids, device=self.device)
            ].contiguous()
        self._fit_gmm(projected, rng)
        del local, centered, covariance, projected

        first = self._encode(X_train[:1])
        dimension = first.shape[1]
        features = torch.empty(
            count, dimension, device=self.device, dtype=torch.float32
        )
        for start in range(0, count, 64):
            features[start:start + 64] = self._encode(
                X_train[start:start + 64]
            )

        validation_parts = []
        training_parts = []
        for label in range(len(self.classes)):
            ids = np.flatnonzero(inverse == label)
            rng.shuffle(ids)
            n_validation = max(1, int(len(ids) * 0.1)) if len(ids) > 2 else 0
            validation_parts.append(ids[:n_validation])
            training_parts.append(ids[n_validation:])
        training_np = np.concatenate(training_parts)
        validation_np = np.concatenate(validation_parts)
        rng.shuffle(training_np)
        train_ids = torch.as_tensor(training_np, device=self.device)
        val_ids = torch.as_tensor(validation_np, device=self.device)

        gram, rhs, total, counts, effective_count = self._statistics(
            features, labels, train_ids
        )

        shifted = torch.empty_like(features)
        shifts = rng.integers(-3, 4, size=(count, 2))
        for start in range(0, count, 64):
            shifted[start:start + 64] = self._encode(
                X_train[start:start + 64], shifts[start:start + 64]
            )

        for start in range(0, len(train_ids), 512):
            selected = train_ids[start:start + 512]
            z = shifted[selected]
            target = labels[selected]
            gram.addmm_(z.T, z)
            total += z.sum(0)
            rhs.index_add_(1, target, z.T)
            counts += torch.bincount(
                target, minlength=len(self.classes)
            ).float()
            effective_count += len(selected)

        best_penalty = self.ridge
        best_accuracy = -1.0
        if len(val_ids):
            validation_features = features[val_ids]
            validation_labels = labels[val_ids]
            for penalty in (
                max(self.ridge * 0.1, 0.01),
                max(self.ridge, 0.01),
                max(self.ridge * 10.0, 0.01),
            ):
                weights, intercept = self._ridge_solution(
                    gram, rhs, total, counts, effective_count, penalty
                )
                correct = 0
                for start in range(0, len(val_ids), 512):
                    scores = (
                        validation_features[start:start + 512] @ weights
                        + intercept
                    )
                    correct += int(
                        (
                            scores.argmax(-1)
                            == validation_labels[start:start + 512]
                        ).sum().item()
                    )
                accuracy = correct / len(val_ids)
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_penalty = penalty
                del weights, intercept
            del validation_features, validation_labels

        for source in (features, shifted):
            for start in range(0, len(val_ids), 512):
                selected = val_ids[start:start + 512]
                z = source[selected]
                target = labels[selected]
                gram.addmm_(z.T, z)
                total += z.sum(0)
                rhs.index_add_(1, target, z.T)
                counts += torch.bincount(
                    target, minlength=len(self.classes)
                ).float()
                effective_count += len(selected)

        self.selected_ridge_ = best_penalty
        self.validation_accuracy_ = best_accuracy
        self.weights, self.intercept = self._ridge_solution(
            gram, rhs, total, counts, effective_count,
            best_penalty * count / max(1, len(train_ids))
        )
        self.weights = self.weights.contiguous()
        del features, shifted, gram, rhs, total, counts
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        predictions = []
        for start in range(0, len(X), 32):
            features = self._encode(X[start:start + 32])
            scores = features @ self.weights + self.intercept
            predictions.append(scores.argmax(-1).cpu().numpy())
        return self.classes[np.concatenate(predictions)]
