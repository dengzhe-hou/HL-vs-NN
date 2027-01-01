import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self, components=64, dims=40, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _images(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).to(torch.float32).div_(255.0)

    def _prepare_geometry(self):
        self.geometry = []
        positions = []
        for cell_size in (2, 3, 4):
            width = 4 * cell_size
            starts = torch.arange(0, 33 - width, 2, device=self.device)
            yy, xx = torch.meshgrid(starts, starts, indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            offsets = torch.arange(4, device=self.device) * cell_size
            oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
            indices = (
                (yy[:, None] + oy.reshape(1, -1)) * (33 - cell_size)
                + xx[:, None] + ox.reshape(1, -1)
            )
            self.geometry.append((cell_size, indices))
            positions.append(torch.stack(
                ((yy + width / 2) / 32, (xx + width / 2) / 32), dim=1
            ))

        positions = torch.cat(positions)
        masks = [torch.ones(len(positions), device=self.device)]
        for row in range(2):
            for col in range(2):
                masks.append((
                    ((positions[:, 0] >= 0.5).long() == row)
                    & ((positions[:, 1] >= 0.5).long() == col)
                ).float())
        masks = torch.stack(masks)
        self.region_masks = masks / masks.sum(dim=1, keepdim=True)
        self.region_weights = torch.tensor(
            [1.0, 0.5, 0.5, 0.5, 0.5], device=self.device
        )

        base = torch.arange(32, device=self.device)
        reflected = []
        for shift in range(-2, 3):
            index = base + shift
            index = torch.where(index < 0, -index, index)
            index = torch.where(index > 31, 62 - index, index)
            reflected.append(index)
        self.shift_indices = torch.stack(reflected)

    def _descriptors(self, rgb):
        b = len(rgb)
        gray = (
            0.299 * rgb[..., 0]
            + 0.587 * rgb[..., 1]
            + 0.114 * rgb[..., 2]
        )
        gx, gy = torch.empty_like(gray), torch.empty_like(gray)
        gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.remainder(torch.atan2(gy, gx), math.pi)
        angle = angle * (8.0 / math.pi)
        lower = angle.floor().long()
        fraction = angle - lower
        hog = torch.zeros(
            (b, 32, 32, 8), dtype=torch.float32, device=self.device
        )
        hog.scatter_add_(
            -1, (lower % 8).unsqueeze(-1),
            (magnitude * (1 - fraction)).unsqueeze(-1)
        )
        hog.scatter_add_(
            -1, ((lower + 1) % 8).unsqueeze(-1),
            (magnitude * fraction).unsqueeze(-1)
        )

        maps = torch.cat((hog, rgb), dim=-1)
        integral = torch.zeros((b, 33, 33, 11), device=self.device)
        integral[:, 1:, 1:] = maps.cumsum(1).cumsum(2)
        descriptors = []
        for c, indices in self.geometry:
            cells = (
                integral[:, c:, c:] - integral[:, :-c, c:]
                - integral[:, c:, :-c] + integral[:, :-c, :-c]
            ) / (c * c)
            cells = cells.reshape(b, -1, 11)[:, indices]

            hist = cells[..., :8].reshape(b, -1, 128)
            hist = hist / hist.square().sum(
                -1, keepdim=True
            ).sqrt().clamp_min(1e-6)
            hist = hist.clamp(0, 0.2)
            hist = (
                hist / hist.sum(-1, keepdim=True).clamp_min(1e-6)
            ).sqrt()

            colors = cells[..., 8:]
            centered = colors - colors.mean(dim=2, keepdim=True)
            contrast = centered.square().mean(
                dim=(2, 3), keepdim=True
            ).add(0.01).sqrt()
            relative = (centered / contrast).flatten(2) * 0.12
            absolute = (colors - 0.5).flatten(2) * 0.4
            descriptors.append(torch.cat(
                (hist, relative, absolute), dim=-1
            ))
        return torch.cat(descriptors, dim=1)

    def _refresh_gmm(self):
        self.inverse_variances = self.variances.reciprocal()
        self.mean_precision = self.means * self.inverse_variances
        self.log_constants = (
            self.mixture_weights.log()
            - 0.5 * self.variances.log().sum(dim=1)
            - 0.5 * (self.means * self.mean_precision).sum(dim=1)
        )
        self.inverse_std = self.variances.rsqrt()
        self.inverse_weight = self.mixture_weights.rsqrt()

    def _responsibilities(self, x):
        logits = (
            x @ self.mean_precision.T
            - 0.5 * (x.square() @ self.inverse_variances.T)
            + self.log_constants
        )
        return logits.softmax(dim=-1)

    def _fit_dictionary(self, x, generator):
        n, d = x.shape
        k = min(self.components, n)
        self.components_ = k

        pool_ids = torch.randperm(
            n, device=self.device, generator=generator
        )[:min(n, 32768)]
        pool = x[pool_ids]
        pool_norm = pool.square().sum(dim=1)
        centers = torch.empty((k, d), device=self.device)
        first = torch.randint(
            len(pool), (1,), device=self.device, generator=generator
        )
        centers[0] = pool[first[0]]
        distances = (
            pool_norm + centers[0].square().sum()
            - 2 * (pool @ centers[0])
        ).clamp_min(0)
        for j in range(1, k):
            probabilities = distances + 1e-8
            selected = torch.multinomial(
                probabilities, 1, generator=generator
            )
            centers[j] = pool[selected[0]]
            new_distances = (
                pool_norm + centers[j].square().sum()
                - 2 * (pool @ centers[j])
            ).clamp_min(0)
            distances = torch.minimum(distances, new_distances)
        del pool, pool_norm, distances

        xnorm = x.square().sum(dim=1, keepdim=True)
        for _ in range(22):
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            center_norm = centers.square().sum(dim=1)
            for start in range(0, n, 8192):
                xb = x[start:start + 8192]
                assignments = (
                    xnorm[start:start + 8192] + center_norm
                    - 2 * (xb @ centers.T)
                ).argmin(dim=1)
                counts += torch.bincount(assignments, minlength=k)
                sums.index_add_(0, assignments, xb)
            centers = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None],
                centers
            )

        counts = torch.zeros(k, device=self.device)
        squares = torch.zeros((k, d), device=self.device)
        for start in range(0, n, 8192):
            xb = x[start:start + 8192]
            assignments = (
                xnorm[start:start + 8192]
                + centers.square().sum(dim=1)
                - 2 * (xb @ centers.T)
            ).argmin(dim=1)
            counts += torch.bincount(assignments, minlength=k)
            squares.index_add_(0, assignments, (xb - centers[assignments]).square())

        floor = x.var(dim=0, unbiased=False).clamp_min(0.05) * 0.025
        self.means = centers
        self.variances = torch.maximum(
            squares / counts.clamp_min(1)[:, None], floor
        )
        self.mixture_weights = counts.clamp_min(1)
        self.mixture_weights /= self.mixture_weights.sum()

        for _ in range(32):
            self._refresh_gmm()
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            squares = torch.zeros((k, d), device=self.device)
            for start in range(0, n, 8192):
                xb = x[start:start + 8192]
                q = self._responsibilities(xb)
                counts += q.sum(dim=0)
                sums.addmm_(q.T, xb)
                squares.addmm_(q.T, xb.square())
            safe_counts = counts.clamp_min(1e-5)[:, None]
            updated_means = sums / safe_counts
            updated_variances = torch.maximum(
                squares / safe_counts - updated_means.square(), floor
            )
            active = (counts > 1e-3)[:, None]
            self.means = torch.where(active, updated_means, self.means)
            self.variances = torch.where(
                active, updated_variances, self.variances
            )
            self.mixture_weights = counts.clamp_min(1)
            self.mixture_weights /= self.mixture_weights.sum()
        self._refresh_gmm()

    def _encode_tensor(self, rgb):
        descriptors = self._descriptors(rgb)
        x = (descriptors - self.pca_mean) @ self.projection
        q = self._responsibilities(x)
        b, n, d = x.shape
        k = self.components_
        regional_q = (
            q[:, None] * self.region_masks[None, :, :, None]
        ).permute(0, 1, 3, 2).reshape(b, 5 * k, n)

        counts = regional_q.sum(dim=-1).reshape(b, 5, k)
        sums = torch.bmm(regional_q, x).reshape(b, 5, k, d)
        squares = torch.bmm(
            regional_q, x.square()
        ).reshape(b, 5, k, d)

        first = (
            sums - counts[..., None] * self.means
        ) * self.inverse_std * self.inverse_weight[:, None]
        second = (
            (
                squares - 2 * sums * self.means
                + counts[..., None] * self.means.square()
            ) * self.inverse_variances - counts[..., None]
        ) * (self.inverse_weight[:, None] / math.sqrt(2))

        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = fv.sign() * fv.abs().sqrt()
        fv = fv / fv.square().sum(
            dim=-1, keepdim=True
        ).sqrt().clamp_min(1e-8)
        fv = (fv * self.region_weights[None, :, None]).flatten(1)
        fv = fv / fv.square().sum(
            dim=1, keepdim=True
        ).sqrt().clamp_min(1e-8)

        color_features = []
        for size in (2, 4, 8):
            block = 32 // size
            pooled = rgb.reshape(
                b, size, block, size, block, 3
            ).mean(dim=(2, 4))
            absolute = (pooled - 0.5).flatten(1)
            relative = (
                pooled - pooled.mean(dim=(1, 2), keepdim=True)
            ).flatten(1)
            level = torch.cat((absolute, relative), dim=1)
            level = level / level.square().sum(
                dim=1, keepdim=True
            ).sqrt().clamp_min(1e-8)
            color_features.append(level)
        colors = torch.cat(color_features, dim=1) / math.sqrt(3)
        return torch.cat((fv, 0.5 * colors), dim=1)

    def _translate(self, rgb, generator):
        b = len(rgb)
        shifts = torch.randint(
            0, 5, (b, 2), device=self.device, generator=generator
        )
        rows = self.shift_indices[shifts[:, 0]]
        cols = self.shift_indices[shifts[:, 1]]
        batch = torch.arange(b, device=self.device)[:, None, None]
        return rgb[batch, rows[:, :, None], cols[:, None, :]]

    def _append_bias(self, features):
        return torch.cat((
            features,
            torch.ones((len(features), 1), device=self.device)
        ), dim=1)

    def _accumulate(self, X, ids, label_tensor, gram, rhs, generator):
        classes = len(self.classes)
        eye = torch.eye(classes, device=self.device)
        for start in range(0, len(ids), 256):
            chunk = ids[start:start + 256]
            feature_parts, target_parts = [], []
            for offset in range(0, len(chunk), 32):
                selected = chunk[offset:offset + 32]
                rgb = self._images(X[selected])
                selected_tensor = torch.as_tensor(
                    selected, device=self.device, dtype=torch.long
                )
                targets = eye[label_tensor[selected_tensor]]

                original = torch.cat((rgb, rgb.flip(2)), dim=0)
                features = self._append_bias(self._encode_tensor(original))
                feature_parts.append(features * math.sqrt(0.5))
                target_parts.append(
                    torch.cat((targets, targets), dim=0) * math.sqrt(0.5)
                )

                shifted = self._translate(rgb, generator)
                augmented = torch.cat((shifted, shifted.flip(2)), dim=0)
                features = self._append_bias(self._encode_tensor(augmented))
                feature_parts.append(features * math.sqrt(0.175))
                target_parts.append(
                    torch.cat((targets, targets), dim=0) * math.sqrt(0.175)
                )

            features = torch.cat(feature_parts)
            targets = torch.cat(target_parts)
            gram.addmm_(features.T, features)
            rhs.addmm_(features.T, targets)

    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        matrix.diagonal()[:-1].add_(regularization)
        matrix.diagonal()[-1].add_(1e-5)
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            del factor
            matrix.diagonal().add_(max(0.01, regularization * 0.1))
            factor, info = torch.linalg.cholesky_ex(matrix)
            if int(info.item()) != 0:
                raise RuntimeError("The regularized normal matrix is not positive definite.")
        return torch.cholesky_solve(rhs, factor)

    def _validation_features(self, X, ids):
        pieces = []
        for start in range(0, len(ids), 32):
            rgb = self._images(X[ids[start:start + 32]])
            views = self._encode_tensor(torch.cat((rgb, rgb.flip(2)), dim=0))
            b = len(rgb)
            pieces.append(self._append_bias((views[:b] + views[b:]) * 0.5))
        return torch.cat(pieces)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        if self.device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, int(total_memory * 0.1))
            torch.cuda.set_per_process_memory_fraction(
                (total_memory - reserve) / total_memory, self.device
            )
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")

        X_train = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if X_train.shape != (n, 32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if self.components < 1 or self.dims < 1 or self.ridge <= 0:
            raise ValueError("components, dims, and ridge must be positive.")

        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.classes_ = self.classes
        self.cache = {}
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self._prepare_geometry()

        train_parts, validation_parts = [], []
        for c in range(len(self.classes)):
            ids = np.flatnonzero(encoded == c)
            rng.shuffle(ids)
            nv = min(max(1, int(round(len(ids) * 0.05))), max(0, len(ids) - 2))
            validation_parts.append(ids[:nv])
            train_parts.append(ids[nv:])
        train_ids = np.concatenate(train_parts)
        validation_ids = np.concatenate(validation_parts)
        rng.shuffle(train_ids)
        rng.shuffle(validation_ids)

        sample_ids = rng.permutation(train_ids)[:min(len(train_ids), 3072)]
        sampled = []
        for start in range(0, len(sample_ids), 32):
            rgb = self._images(X_train[sample_ids[start:start + 32]])
            descriptors = self._descriptors(rgb)
            positions = torch.randperm(
                descriptors.shape[1], device=self.device, generator=generator
            )[:64]
            sampled.append(
                descriptors[:, positions].reshape(-1, descriptors.shape[-1])
            )
        local = torch.cat(sampled)
        del sampled
        self.pca_mean = local.mean(dim=0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        d = min(self.dims, local.shape[1])
        values = eigenvalues[-d:].flip(0).clamp_min(1e-5)
        self.projection = eigenvectors[:, -d:].flip(1) * values.rsqrt()
        projected = centered @ self.projection
        del local, centered, covariance, eigenvalues, eigenvectors
        self._fit_dictionary(projected, generator)
        del projected

        feature_count = 10 * self.components_ * d + 504 + 1
        gram = torch.zeros(
            (feature_count, feature_count), device=self.device
        )
        rhs = torch.zeros(
            (feature_count, len(self.classes)), device=self.device
        )
        label_tensor = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )

        self._accumulate(
            X_train, train_ids, label_tensor, gram, rhs, generator
        )
        selected_ridge = self.ridge
        self.validation_results_ = []
        if len(validation_ids):
            validation_features = self._validation_features(
                X_train, validation_ids
            )
            validation_labels = label_tensor[torch.as_tensor(
                validation_ids, device=self.device, dtype=torch.long
            )]
            best_correct = -1
            best_error = float("inf")
            target = torch.eye(
                len(self.classes), device=self.device
            )[validation_labels]

            for candidate in (
                self.ridge * 0.25, self.ridge, self.ridge * 4.0
            ):
                solution = self._solve(gram, rhs, candidate)
                scores = validation_features @ solution
                correct = int(
                    (scores.argmax(dim=1) == validation_labels).sum().item()
                )
                error = float((scores - target).square().mean().item())
                self.validation_results_.append(
                    (float(candidate), correct, len(validation_ids), error)
                )
                if (
                    correct > best_correct
                    or (correct == best_correct and error < best_error)
                ):
                    selected_ridge = candidate
                    best_correct, best_error = correct, error
                del solution, scores

            del validation_features, validation_labels, target
            self._accumulate(
                X_train, validation_ids, label_tensor, gram, rhs, generator
            )

        self.selected_ridge_ = float(selected_ridge)
        solution = self._solve(
            gram, rhs, selected_ridge * n / max(1, len(train_ids))
        )
        self.weights = solution[:-1].clone().contiguous()
        self.bias = solution[-1].clone().contiguous()
        self.training_rows_ = 4 * n
        del solution, gram, rhs, label_tensor
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        missing, keys = [], []
        for i in range(len(images)):
            key = images[i].tobytes()
            cached = self.cache.get(key)
            if cached is None:
                missing.append(i)
                keys.append(key)
            else:
                result[i] = cached

        for start in range(0, len(missing), 32):
            indices = missing[start:start + 32]
            rgb = self._images(images[indices])
            b = len(rgb)
            features = self._encode_tensor(
                torch.cat((rgb, rgb.flip(2)), dim=0)
            )
            scores = features @ self.weights
            scores = (scores[:b] + scores[b:]) * 0.5 + self.bias
            predictions = self.classes[scores.argmax(dim=1).cpu().numpy()]
            result[indices] = predictions
            for offset, label in enumerate(predictions):
                if len(self.cache) >= 20000:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[keys[start + offset]] = int(label)
        return result
