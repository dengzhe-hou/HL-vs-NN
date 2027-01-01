import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self, components=64, dims=40, ridge=0.5):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _images(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).to(torch.float32).mul_(1.0 / 255.0)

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
                (yy[:, None] + oy.flatten()[None]) * (33 - cell_size)
                + xx[:, None] + ox.flatten()[None]
            )
            self.geometry.append((cell_size, indices))
            positions.append(
                torch.stack(
                    ((yy + width / 2) / 32, (xx + width / 2) / 32), dim=1
                )
            )

        positions = torch.cat(positions)
        masks = [torch.ones(len(positions), device=self.device)]
        for row in range(2):
            for col in range(2):
                masks.append(
                    (
                        ((positions[:, 0] >= 0.5).long() == row)
                        & ((positions[:, 1] >= 0.5).long() == col)
                    ).float()
                )
        masks = torch.stack(masks)
        self.region_masks = masks / masks.sum(1, keepdim=True)
        self.region_weights = torch.tensor(
            [1.0, 0.5, 0.5, 0.5, 0.5], device=self.device
        )
        self.pixel_positions = torch.arange(32, device=self.device)

    def _descriptors(self, rgb):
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
            (*gray.shape, 8), dtype=torch.float32, device=self.device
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
        integral = torch.zeros(
            (len(rgb), 33, 33, 11), device=self.device
        )
        integral[:, 1:, 1:] = maps.cumsum(1).cumsum(2)

        result = []
        for c, indices in self.geometry:
            cells = (
                integral[:, c:, c:] - integral[:, :-c, c:]
                - integral[:, c:, :-c] + integral[:, :-c, :-c]
            ) / (c * c)
            cells = cells.reshape(len(rgb), -1, 11)[:, indices]
            hist = cells[..., :8].reshape(len(rgb), -1, 128)
            hist = hist / hist.square().sum(
                -1, keepdim=True
            ).sqrt().clamp_min(1e-6)
            hist = hist.clamp_max(0.2)
            hist = hist / hist.sum(-1, keepdim=True).clamp_min(1e-6)
            hist = hist.clamp_min(0).sqrt()

            colors = cells[..., 8:]
            centered = colors - colors.mean(2, keepdim=True)
            contrast = centered.square().mean(
                dim=(2, 3), keepdim=True
            ).add(0.01).sqrt()
            relative = (centered / contrast).flatten(2) * 0.12
            absolute = (colors - 0.5).flatten(2) * 0.4
            result.append(torch.cat((hist, relative, absolute), dim=-1))
        return torch.cat(result, dim=1)

    def _project(self, descriptors):
        return (descriptors - self.pca_mean) @ self.projection

    def _refresh_gmm(self):
        self.inverse_variances = self.variances.reciprocal()
        self.mean_precision = self.means * self.inverse_variances
        self.log_constants = (
            self.mixture_weights.log()
            - 0.5 * self.variances.log().sum(1)
            - 0.5 * (self.means * self.mean_precision).sum(1)
        )
        self.inverse_std = self.variances.rsqrt()
        self.inverse_weight = self.mixture_weights.rsqrt()

    def _responsibilities(self, x):
        return (
            x @ self.mean_precision.T
            - 0.5 * (x.square() @ self.inverse_variances.T)
            + self.log_constants
        ).softmax(-1)

    def _fit_dictionary(self, x, generator):
        n, d = x.shape
        k = min(self.components, n)
        self.components_ = k
        chosen = torch.randperm(
            n, generator=generator, device=self.device
        )[:k]
        centers = x[chosen].clone()
        xnorm = x.square().sum(1, keepdim=True)

        for _ in range(24):
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            cnorm = centers.square().sum(1)
            for start in range(0, n, 16384):
                xb = x[start:start + 16384]
                distance = (
                    xnorm[start:start + 16384] + cnorm
                    - 2 * (xb @ centers.T)
                )
                assignment = distance.argmin(1)
                counts += torch.bincount(assignment, minlength=k)
                sums.index_add_(0, assignment, xb)
            centers = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None],
                centers
            )

        self.means = centers
        self.variances = x.var(
            0, unbiased=False
        ).clamp_min(0.05).expand(k, -1).clone()
        self.mixture_weights = torch.full(
            (k,), 1.0 / k, device=self.device
        )
        floor = x.var(0, unbiased=False).clamp_min(0.05) * 0.025

        for _ in range(32):
            self._refresh_gmm()
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            squares = torch.zeros((k, d), device=self.device)
            for start in range(0, n, 8192):
                xb = x[start:start + 8192]
                q = self._responsibilities(xb)
                counts += q.sum(0)
                sums.addmm_(q.T, xb)
                squares.addmm_(q.T, xb.square())
            safe = counts.clamp_min(1e-6)[:, None]
            updated = sums / safe
            variance = torch.maximum(
                squares / safe - updated.square(), floor
            )
            occupied = (counts > 1e-3)[:, None]
            self.means = torch.where(occupied, updated, self.means)
            self.variances = torch.where(
                occupied, variance, self.variances
            )
            self.mixture_weights = counts.clamp_min(1)
            self.mixture_weights /= self.mixture_weights.sum()
        self._refresh_gmm()

    def _encode_tensor(self, rgb):
        x = self._project(self._descriptors(rgb))
        q = self._responsibilities(x)
        b, n, d = x.shape
        k = self.components_
        regional_q = (
            q[:, None] * self.region_masks[None, :, :, None]
        ).permute(0, 1, 3, 2).reshape(b, 5 * k, n)

        counts = regional_q.sum(-1).reshape(b, 5, k)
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

        fv = torch.cat((first, second), -1).flatten(2)
        fv = fv.sign() * fv.abs().sqrt()
        fv = fv / fv.square().sum(
            -1, keepdim=True
        ).sqrt().clamp_min(1e-8)
        fv = (fv * self.region_weights[None, :, None]).flatten(1)
        fv = fv / fv.square().sum(
            1, keepdim=True
        ).sqrt().clamp_min(1e-8)

        color_features = []
        for size in (4, 8):
            block = 32 // size
            pooled = rgb.reshape(
                b, size, block, size, block, 3
            ).mean((2, 4))
            color_features.append((pooled - 0.5).flatten(1))
            color_features.append(
                (pooled - pooled.mean((1, 2), keepdim=True)).flatten(1)
            )
        colors = torch.cat(color_features, 1)
        colors = colors / colors.square().sum(
            1, keepdim=True
        ).sqrt().clamp_min(1e-8)
        return torch.cat((fv, colors * 0.5), 1)

    def _translate(self, rgb, rng):
        shifts = torch.as_tensor(
            rng.integers(-2, 3, size=(len(rgb), 2)),
            device=self.device, dtype=torch.long
        )
        yy = self.pixel_positions[None] + shifts[:, :1]
        xx = self.pixel_positions[None] + shifts[:, 1:]
        yy = torch.where(yy < 0, -yy, yy)
        xx = torch.where(xx < 0, -xx, xx)
        yy = torch.where(yy > 31, 62 - yy, yy)
        xx = torch.where(xx > 31, 62 - xx, xx)
        batch = torch.arange(len(rgb), device=self.device)
        return rgb[batch[:, None, None], yy[:, :, None], xx[:, None, :]]

    def _accumulate(self, images, ids, labels, gram, rhs, rng):
        classes = len(self.classes)
        eye = torch.eye(classes, device=self.device)
        for start in range(0, len(ids), 256):
            selected = ids[start:start + 256]
            pieces, targets = [], []
            for offset in range(0, len(selected), 32):
                subset = selected[offset:offset + 32]
                rgb = self._images(images[subset])
                shifted = self._translate(rgb, rng)
                augmented = torch.cat(
                    (rgb, rgb.flip(2), shifted, shifted.flip(2)), dim=0
                )
                features = self._encode_tensor(augmented)
                pieces.append(features)
                index = torch.as_tensor(
                    subset, device=self.device, dtype=torch.long
                )
                targets.append(eye[labels[index]].repeat(4, 1))
            features = torch.cat(pieces)
            features = torch.cat(
                (
                    features,
                    torch.ones(
                        (len(features), 1), device=self.device
                    )
                ), dim=1
            )
            target = torch.cat(targets)
            gram.addmm_(features.T, features, alpha=0.25)
            rhs.addmm_(features.T, target, alpha=0.25)

    def _solve(self, gram, rhs, ridge):
        matrix = gram.clone()
        diagonal = matrix.diagonal()
        diagonal.add_(ridge)
        diagonal[-1] -= ridge
        diagonal[-1] += 1e-4
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            diagonal.add_(max(0.01, ridge))
            factor, info = torch.linalg.cholesky_ex(matrix)
            if int(info.item()) != 0:
                raise RuntimeError("Ridge matrix is not positive definite.")
        return torch.cholesky_solve(rhs, factor)

    def _average_features(self, rgb):
        b = len(rgb)
        features = self._encode_tensor(torch.cat((rgb, rgb.flip(2)), 0))
        return (features[:b] + features[b:]) * 0.5

    def _graph_forward(self):
        rgb = self._graph_input.float().mul_(1.0 / 255.0)
        features = self._average_features(rgb)
        return (features @ self.weights + self.bias).argmax(1)

    def _prepare_graph(self):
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
                self._graph_forward()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._graph_prediction = self._graph_forward()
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
            torch.cuda.set_per_process_memory_fraction(0.85, self.device)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        if images.shape != (len(labels), 32, 32, 3):
            raise ValueError("Expected NHWC 32x32 RGB training images.")
        if not len(labels):
            raise ValueError("Training data must not be empty.")
        if self.components < 1 or self.dims < 1 or self.ridge <= 0:
            raise ValueError("Components, dimensions and ridge must be positive.")

        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.classes_ = self.classes
        self.cache = {}
        self._graph = None
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        n = len(labels)
        self._prepare_geometry()

        order = rng.permutation(n)
        validation_count = min(2000, n // 10) if n >= 1000 else 0
        validation_ids = order[:validation_count]
        training_ids = order[validation_count:]

        sample_ids = rng.permutation(training_ids)[:3072]
        sampled = []
        for start in range(0, len(sample_ids), 32):
            rgb = self._images(images[sample_ids[start:start + 32]])
            descriptors = self._descriptors(rgb)
            indices = torch.randperm(
                descriptors.shape[1], device=self.device, generator=generator
            )[:64]
            sampled.append(
                descriptors[:, indices].reshape(-1, descriptors.shape[-1])
            )
        local = torch.cat(sampled)
        del sampled
        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        d = min(self.dims, local.shape[1])
        values = values[-d:].flip(0).clamp_min(1e-5)
        vectors = vectors[:, -d:].flip(1)
        self.projection = vectors * values.rsqrt()
        projected = centered @ self.projection
        del local, centered, covariance, values, vectors
        self._fit_dictionary(projected, generator)
        del projected

        feature_count = 10 * self.components_ * d + 480 + 1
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
            images, training_ids, label_tensor, gram, rhs, rng
        )

        selected_ridge = self.ridge
        self.validation_results_ = []
        if validation_count:
            validation_features = []
            for start in range(0, validation_count, 32):
                rgb = self._images(images[validation_ids[start:start + 32]])
                validation_features.append(self._average_features(rgb))
            validation_features = torch.cat(validation_features)
            validation_features = torch.cat(
                (
                    validation_features,
                    torch.ones((validation_count, 1), device=self.device)
                ), dim=1
            )
            validation_labels = label_tensor[
                torch.as_tensor(
                    validation_ids, device=self.device, dtype=torch.long
                )
            ]

            best_correct = -1
            for candidate in (
                self.ridge, self.ridge * 0.25, self.ridge * 4.0
            ):
                solution = self._solve(gram, rhs, candidate)
                scores = validation_features @ solution
                correct = int(
                    (scores.argmax(1) == validation_labels).sum().item()
                )
                self.validation_results_.append(
                    (float(candidate), correct, validation_count)
                )
                if correct > best_correct:
                    best_correct = correct
                    selected_ridge = candidate
                del solution, scores

            del validation_features, validation_labels
            self._accumulate(
                images, validation_ids, label_tensor, gram, rhs, rng
            )

        self.selected_ridge_ = float(selected_ridge)
        solution = self._solve(gram, rhs, selected_ridge)
        self.weights = solution[:-1].contiguous()
        self.bias = solution[-1].clone()
        self.training_rows_ = 4 * n
        del gram, rhs, solution, label_tensor

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._prepare_graph()
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if not len(images):
            return np.empty(0, dtype=self.classes.dtype)
        if images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC 32x32 RGB images.")

        result = np.empty(len(images), dtype=self.classes.dtype)
        missing, keys = [], []
        for i, image in enumerate(images):
            key = image.tobytes()
            cached = self.cache.get(key)
            if cached is None:
                missing.append(i)
                keys.append(key)
            else:
                result[i] = cached

        if len(missing) == 1 and self._graph is not None:
            i = missing[0]
            source = torch.from_numpy(np.ascontiguousarray(images[i:i + 1]))
            self._graph_input.copy_(source)
            self._graph.replay()
            label = self.classes[int(self._graph_prediction.item())]
            result[i] = label
            if len(self.cache) >= 20000:
                self.cache.pop(next(iter(self.cache)))
            self.cache[keys[0]] = int(label)
            return result

        for start in range(0, len(missing), 32):
            indices = missing[start:start + 32]
            features = self._average_features(self._images(images[indices]))
            scores = features @ self.weights + self.bias
            predictions = self.classes[scores.argmax(1).cpu().numpy()]
            result[indices] = predictions
            for offset, label in enumerate(predictions):
                if len(self.cache) >= 20000:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[keys[start + offset]] = int(label)
        return result
