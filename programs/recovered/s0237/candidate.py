import time
import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=32, ridge=None):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = ridge

    def _box_mean(self, x, width):
        b, h, w, c = x.shape
        integral = torch.zeros(
            (b, h + 1, w + 1, c), device=self.device, dtype=torch.float32
        )
        integral[:, 1:, 1:] = x.cumsum(1).cumsum(2)
        return (
            integral[:, width:, width:]
            - integral[:, :-width, width:]
            - integral[:, width:, :-width]
            + integral[:, :-width, :-width]
        ) / float(width * width)

    def _descriptors(self, rgb):
        dx = torch.cat(
            (
                rgb[:, :, 1:2] - rgb[:, :, :1],
                (rgb[:, :, 2:] - rgb[:, :, :-2]) * 0.5,
                rgb[:, :, -1:] - rgb[:, :, -2:-1],
            ),
            dim=2,
        )
        dy = torch.cat(
            (
                rgb[:, 1:2] - rgb[:, :1],
                (rgb[:, 2:] - rgb[:, :-2]) * 0.5,
                rgb[:, -1:] - rgb[:, -2:-1],
            ),
            dim=1,
        )
        strongest = (dx.square() + dy.square()).argmax(3, keepdim=True)
        gx = dx.gather(3, strongest).squeeze(3)
        gy = dy.gather(3, strongest).squeeze(3)
        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.remainder(torch.atan2(gy, gx) * (4.0 / np.pi), 8.0)
        lower = angle.floor().long()
        fraction = angle - lower
        hist = torch.zeros(
            (*rgb.shape[:3], 8), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(
            3, (lower % 8).unsqueeze(3),
            (magnitude * (1.0 - fraction)).unsqueeze(3)
        )
        hist.scatter_add_(
            3, ((lower + 1) % 8).unsqueeze(3),
            (magnitude * fraction).unsqueeze(3)
        )
        maps = torch.cat((hist, rgb), dim=3)
        descriptors = []
        for cell in (2, 3):
            pooled = self._box_mean(maps, cell)
            width = 3 * cell + 1
            blocks = pooled.unfold(1, width, 2).unfold(2, width, 2)
            blocks = blocks[..., ::cell, ::cell]
            b, gh, gw = blocks.shape[:3]
            gradient = blocks[:, :, :, :8].reshape(b, gh * gw, 128)
            gradient = gradient / (
                gradient.square().sum(2, keepdim=True) + 1e-8
            ).sqrt()
            gradient = gradient.clamp(max=0.2)
            gradient = gradient / (
                gradient.square().sum(2, keepdim=True) + 1e-8
            ).sqrt()
            color = blocks[:, :, :, 8:].reshape(b, gh * gw, 3, 16)
            color_mean = color.mean(3)
            color_contrast = (
                (color - color_mean.unsqueeze(3)) * 0.8
            ).flatten(2)
            descriptors.append(
                torch.cat((gradient, color_contrast, color_mean * 0.5), dim=2)
            )
        return torch.cat(descriptors, dim=1)

    def _project(self, descriptors):
        return ((descriptors - self.pca_mean) @ self.pca_matrix).clamp(-6.0, 6.0)

    def _set_gmm(self, means, variances, probabilities):
        self.means = means.contiguous()
        self.variances = variances.clamp(min=0.025).contiguous()
        self.probabilities = probabilities.clamp(min=1e-6)
        self.probabilities /= self.probabilities.sum()
        self.inv_variance = self.variances.reciprocal()
        self.inv_std = self.variances.rsqrt()
        self.gmm_linear = (self.means * self.inv_variance).T.contiguous()
        self.gmm_quadratic = (-0.5 * self.inv_variance).T.contiguous()
        self.gmm_bias = (
            self.probabilities.log()
            - 0.5 * (
                self.variances.log().sum(1)
                + (self.means.square() * self.inv_variance).sum(1)
            )
        )
        self.first_scale = self.probabilities.rsqrt()[None, :, None]
        self.second_scale = (2.0 * self.probabilities).rsqrt()[None, :, None]

    def _responsibilities(self, x):
        logits = x @ self.gmm_linear
        logits += x.square() @ self.gmm_quadratic
        logits += self.gmm_bias
        return torch.softmax(logits, dim=-1)

    def _fit_gmm(self, x, rng):
        n, d = x.shape
        k = min(self.components, n)
        selected = rng.choice(n, k, replace=False)
        means = x[torch.as_tensor(selected, device=self.device)].clone()
        subset = x[:min(n, 50000)]

        for _ in range(16):
            sums = torch.zeros((k, d), device=self.device)
            counts = torch.zeros(k, device=self.device)
            mean_norm = means.square().sum(1)
            for start in range(0, len(subset), 8192):
                z = subset[start:start + 8192]
                labels = (mean_norm[None] - 2.0 * (z @ means.T)).argmin(1)
                sums.index_add_(0, labels, z)
                counts.index_add_(0, labels, torch.ones(len(z), device=self.device))
            replacement = subset[
                torch.as_tensor(
                    rng.integers(0, len(subset), size=k), device=self.device
                )
            ]
            means = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp(min=1)[:, None],
                replacement,
            )

        counts = torch.zeros(k, device=self.device)
        squares = torch.zeros((k, d), device=self.device)
        sums = torch.zeros_like(squares)
        mean_norm = means.square().sum(1)
        for start in range(0, n, 8192):
            z = x[start:start + 8192]
            labels = (mean_norm[None] - 2.0 * (z @ means.T)).argmin(1)
            counts.index_add_(0, labels, torch.ones(len(z), device=self.device))
            sums.index_add_(0, labels, z)
            squares.index_add_(0, labels, z.square())
        safe_counts = counts.clamp(min=1)[:, None]
        new_means = sums / safe_counts
        variances = (squares / safe_counts - new_means.square()).clamp(min=0.08)
        means = torch.where((counts > 0)[:, None], new_means, means)
        self._set_gmm(means, variances, counts.clamp(min=1) / n)

        for _ in range(22):
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            squares = torch.zeros_like(sums)
            for start in range(0, n, 8192):
                z = x[start:start + 8192]
                q = self._responsibilities(z)
                counts += q.sum(0)
                sums += q.T @ z
                squares += q.T @ z.square()
            safe_counts = counts.clamp(min=1e-5)[:, None]
            means = sums / safe_counts
            variances = squares / safe_counts - means.square()
            self._set_gmm(means, variances, counts / counts.sum())

    def _make_regions(self):
        regions = []
        for side in (13, 11):
            coordinates = (torch.arange(side, device=self.device) + 0.5) / side
            yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
            masks = [torch.ones_like(xx)]
            for row in range(2):
                for column in range(2):
                    masks.append(
                        (
                            (yy >= row * 0.5)
                            & (yy < (row + 1) * 0.5)
                            & (xx >= column * 0.5)
                            & (xx < (column + 1) * 0.5)
                        ).float()
                    )
            regions.append(torch.stack(masks).flatten(1))
        self.region_masks = torch.cat(regions, dim=1)
        self.region_weights = torch.tensor(
            [1.0, 0.5, 0.5, 0.5, 0.5], device=self.device
        )[None, :, None]

    def _color_features(self, rgb):
        b = len(rgb)
        pieces = []
        for side in (1, 2, 4, 8):
            cell = 32 // side
            blocks = rgb.reshape(b, side, cell, side, cell, 3)
            mean = blocks.mean((2, 4))
            variance = (blocks.square().mean((2, 4)) - mean.square()).clamp(min=0)
            pieces.extend(
                ((mean - 0.5).flatten(1), (variance.sqrt() - 0.15).flatten(1))
            )
        color = torch.cat(pieces, dim=1)
        return color / color.norm(dim=1, keepdim=True).clamp(min=1e-8)

    def _encode_rgb(self, rgb):
        x = self._project(self._descriptors(rgb))
        b, p, d = x.shape
        k = len(self.means)
        q = self._responsibilities(x)
        weighted = (
            q[:, None, :, :] * self.region_masks[None, :, :, None]
        ).permute(0, 1, 3, 2).reshape(b * 5, k, p)
        expanded = x[:, None].expand(-1, 5, -1, -1).reshape(b * 5, p, d)
        occupancy = weighted.sum(2, keepdim=True)
        first_moment = torch.bmm(weighted, expanded)
        second_moment = torch.bmm(weighted, expanded.square())
        first = (
            (first_moment - occupancy * self.means)
            * self.inv_std * self.first_scale
        )
        second = (
            (
                second_moment
                - 2.0 * first_moment * self.means
                + occupancy * self.means.square()
            ) * self.inv_variance - occupancy
        ) * self.second_scale
        fv = torch.cat((first, second), dim=2).reshape(b, 5, -1)
        fv = fv.sign() * fv.abs().sqrt()
        fv = fv / fv.norm(dim=2, keepdim=True).clamp(min=1e-8)
        fv = (fv * self.region_weights).flatten(1)
        fv = fv / fv.norm(dim=1, keepdim=True).clamp(min=1e-8)
        color = self._color_features(rgb) * 0.4
        return torch.cat(
            (fv, color, torch.ones((b, 1), device=self.device)), dim=1
        )

    def _rgb(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).float().mul_(1.0 / 255.0)

    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        matrix.diagonal().add_(float(regularization))
        matrix[-1, -1] -= float(regularization) * 0.99
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            matrix.diagonal().add_(max(0.05, float(regularization) * 0.1))
            factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, factor)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        rng = np.random.default_rng(seed)
        torch.manual_seed(int(seed))
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train)
        if X_train.ndim != 4 or X_train.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images of shape (N, 32, 32, 3).")
        if len(X_train) != len(y_train) or len(y_train) == 0:
            raise ValueError("Training images and labels must have equal nonzero length.")
        self.classes, encoded_labels = np.unique(y_train, return_inverse=True)
        self._cache = {}
        if len(self.classes) == 1:
            self.weights = None
            return self

        n = len(X_train)
        sample_indices = rng.permutation(n)[:min(n, 1400)]
        samples = []
        for start in range(0, len(sample_indices), 64):
            indices = sample_indices[start:start + 64]
            rgb = self._rgb(X_train[indices])
            flip = torch.as_tensor(
                rng.integers(0, 2, size=len(indices)).astype(bool),
                device=self.device,
            )
            rgb[flip] = rgb[flip].flip(2)
            local = self._descriptors(rgb).reshape(-1, 179)
            take = min(len(local), 6000)
            choice = rng.choice(len(local), take, replace=False)
            samples.append(local[torch.as_tensor(choice, device=self.device)])
        local = torch.cat(samples)
        del samples

        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, local.shape[1])
        eigenvalues = eigenvalues[-dimensions:].flip(0).clamp(min=1e-8)
        eigenvectors = eigenvectors[:, -dimensions:].flip(1)
        smoothing = eigenvalues.mean() * 0.01
        self.pca_matrix = (
            eigenvectors * (eigenvalues + smoothing).rsqrt()[None]
        ).contiguous()
        projected = self._project(local)
        del local, centered, covariance
        self._fit_gmm(projected, rng)
        del projected
        self._make_regions()

        feature_dimension = 5 * 2 * len(self.means) * dimensions + 511
        feature_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        features = torch.empty(
            (2 * n, feature_dimension),
            device=self.device,
            dtype=feature_dtype,
        )
        for start in range(0, n, 96):
            stop = min(n, start + 96)
            rgb = self._rgb(X_train[start:stop])
            views = torch.cat((rgb, rgb.flip(2)), dim=0)
            encoded = self._encode_rgb(views)
            count = stop - start
            features[start:stop] = encoded[:count]
            features[n + start:n + stop] = encoded[count:]

        labels = torch.as_tensor(encoded_labels, device=self.device, dtype=torch.long)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, labels[:, None], 1.0)
        targets -= 1.0 / len(self.classes)

        gram = torch.zeros(
            (feature_dimension, feature_dimension),
            device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros(
            (feature_dimension, len(self.classes)), device=self.device
        )
        for start in range(0, 2 * n, 768):
            stop = min(2 * n, start + 768)
            f = features[start:stop].float()
            rows = torch.arange(start, stop, device=self.device) % n
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, targets[rows])
        del f

        chosen_ridge = float(self.ridge) if self.ridge is not None else 3.0
        if self.ridge is None and n >= 1000 and time.monotonic() - started < 2800:
            validation = []
            for label in range(len(self.classes)):
                indices = np.flatnonzero(encoded_labels == label)
                rng.shuffle(indices)
                count = max(1, int(round(len(indices) * 0.05)))
                validation.extend(indices[:count].tolist())
            validation = torch.as_tensor(
                validation, device=self.device, dtype=torch.long
            )
            val_original = features[validation].float()
            val_flipped = features[n + validation].float()
            validation_features = 0.5 * (val_original + val_flipped)
            validation_targets = targets[validation]
            training_gram = gram.clone()
            training_rhs = rhs.clone()
            training_gram.addmm_(val_original.T, val_original, alpha=-1.0)
            training_gram.addmm_(val_flipped.T, val_flipped, alpha=-1.0)
            training_rhs.addmm_(
                (val_original + val_flipped).T, validation_targets, alpha=-1.0
            )
            best_correct = -1
            for regularization in (3.0, 0.3, 10.0, 1.0):
                if time.monotonic() - started > 3450:
                    break
                candidate = self._solve(
                    training_gram, training_rhs, regularization
                )
                predictions = (validation_features @ candidate).argmax(1)
                correct = int((predictions == labels[validation]).sum().item())
                if correct > best_correct:
                    best_correct = correct
                    chosen_ridge = regularization
                del candidate
            del training_gram, training_rhs
            del val_original, val_flipped, validation_features, validation_targets

        self.selected_ridge_ = chosen_ridge
        self.weights = self._solve(gram, rhs, chosen_ridge).contiguous()
        del gram, rhs, features, targets, labels
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        self.predict(X_train[:1])
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images of shape (N, 32, 32, 3).")
        if not len(images):
            return np.empty(0, dtype=self.classes.dtype)
        if self.weights is None:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        missing = []
        keys = []
        for index, image in enumerate(images):
            key = image.tobytes()
            if key in self._cache:
                result[index] = self._cache[key]
            else:
                missing.append(index)
                keys.append(key)

        for start in range(0, len(missing), 64):
            indices = missing[start:start + 64]
            rgb = self._rgb(images[indices])
            encoded = self._encode_rgb(torch.cat((rgb, rgb.flip(2)), dim=0))
            count = len(indices)
            scores = (
                (encoded[:count] + encoded[count:]) * 0.5
            ) @ self.weights
            labels = self.classes[scores.argmax(1).cpu().numpy()]
            for offset, label in enumerate(labels):
                result[indices[offset]] = label
                if len(self._cache) >= 16000:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[keys[start + offset]] = label
        return result
