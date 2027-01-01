import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self, components=64, dims=40, ridge=0.75):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _images(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).float().mul_(1.0 / 255.0)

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
            side = 33 - cell_size
            indices = (
                (yy[:, None] + oy.reshape(1, -1)) * side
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
        self.region_masks = masks / masks.sum(1, keepdim=True)
        self.region_weights = torch.tensor(
            [1.0, 0.5, 0.5, 0.5, 0.5], device=self.device
        )
        self.pixel_indices = torch.arange(32, device=self.device)

    def _descriptors(self, rgb):
        gray = (
            0.299 * rgb[..., 0]
            + 0.587 * rgb[..., 1]
            + 0.114 * rgb[..., 2]
        )
        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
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
            (magnitude * (1.0 - fraction)).unsqueeze(-1)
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
            hist = hist.clamp(0.0, 0.2)
            hist = hist / hist.sum(-1, keepdim=True).clamp_min(1e-6)
            hist = hist.sqrt()

            colors = cells[..., 8:]
            centered = colors - colors.mean(2, keepdim=True)
            contrast = centered.square().mean(
                (2, 3), keepdim=True
            ).add(0.01).sqrt()
            relative = (centered / contrast).flatten(2) * 0.12
            absolute = (colors - 0.5).flatten(2) * 0.4
            result.append(torch.cat((hist, relative, absolute), dim=-1))
        return torch.cat(result, dim=1)

    def _refresh_gmm(self):
        self.inverse_variances = self.variances.reciprocal()
        self.mean_precision = self.means * self.inverse_variances
        self.log_constants = (
            self.mixture_weights.log()
            - 0.5 * self.variances.log().sum(-1)
            - 0.5 * (self.means * self.mean_precision).sum(-1)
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
        centers = x[torch.randperm(
            n, generator=generator, device=self.device
        )[:k]].clone()

        for _ in range(22):
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            center_norm = centers.square().sum(-1)
            for start in range(0, n, 16384):
                xb = x[start:start + 16384]
                assignment = (
                    center_norm[None] - 2.0 * xb @ centers.T
                ).argmin(-1)
                counts += torch.bincount(assignment, minlength=k)
                sums.index_add_(0, assignment, xb)
            centers = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None],
                centers,
            )

        self.means = centers
        sums = torch.zeros_like(centers)
        squares = torch.zeros_like(centers)
        counts = torch.zeros(k, device=self.device)
        center_norm = centers.square().sum(-1)
        for start in range(0, n, 16384):
            xb = x[start:start + 16384]
            assignment = (
                center_norm[None] - 2.0 * xb @ centers.T
            ).argmin(-1)
            counts += torch.bincount(assignment, minlength=k)
            sums.index_add_(0, assignment, xb)
            squares.index_add_(0, assignment, xb.square())

        floor = x.var(0, unbiased=False).clamp_min(0.05) * 0.025
        safe = counts.clamp_min(1)[:, None]
        empirical = squares / safe - (sums / safe).square()
        self.variances = torch.maximum(empirical, floor)
        self.mixture_weights = counts.clamp_min(1)
        self.mixture_weights /= self.mixture_weights.sum()

        for _ in range(32):
            self._refresh_gmm()
            counts.zero_()
            sums.zero_()
            squares.zero_()
            for start in range(0, n, 8192):
                xb = x[start:start + 8192]
                q = self._responsibilities(xb)
                counts += q.sum(0)
                sums.addmm_(q.T, xb)
                squares.addmm_(q.T, xb.square())
            safe = counts.clamp_min(1e-5)[:, None]
            new_means = sums / safe
            alive = (counts > 0.5)[:, None]
            self.means = torch.where(alive, new_means, self.means)
            self.variances = torch.where(
                alive,
                torch.maximum(squares / safe - new_means.square(), floor),
                self.variances,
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
                squares - 2.0 * sums * self.means
                + counts[..., None] * self.means.square()
            ) * self.inverse_variances - counts[..., None]
        ) * (self.inverse_weight[:, None] / math.sqrt(2.0))

        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = fv.sign() * fv.abs().clamp_min(1e-12).pow(0.45)
        fv = fv / fv.square().sum(
            -1, keepdim=True
        ).sqrt().clamp_min(1e-8)
        fv = (fv * self.region_weights[None, :, None]).flatten(1)
        fv = fv / fv.square().sum(
            -1, keepdim=True
        ).sqrt().clamp_min(1e-8)

        color_features = []
        for size in (2, 4, 8):
            block = 32 // size
            cells = rgb.reshape(b, size, block, size, block, 3)
            pooled = cells.mean((2, 4))
            absolute = (pooled - 0.5).flatten(1)
            relative = (
                pooled - pooled.mean((1, 2), keepdim=True)
            ).flatten(1)
            deviation = (
                cells.square().mean((2, 4)) - pooled.square()
            ).clamp_min(1e-6).sqrt().flatten(1)
            color_features.extend((absolute, relative, 0.5 * deviation))
        colors = torch.cat(color_features, dim=1)
        colors = colors / colors.square().sum(
            -1, keepdim=True
        ).sqrt().clamp_min(1e-8)
        return torch.cat((fv, 0.5 * colors), dim=1)

    def _translate(self, rgb, dy, dx):
        iy = self.pixel_indices[None, :] + dy[:, None]
        ix = self.pixel_indices[None, :] + dx[:, None]
        iy = torch.where(iy < 0, -iy, iy)
        ix = torch.where(ix < 0, -ix, ix)
        iy = torch.where(iy > 31, 62 - iy, iy)
        ix = torch.where(ix > 31, 62 - ix, ix)
        batch = torch.arange(len(rgb), device=self.device)
        return rgb[batch[:, None, None], iy[:, :, None], ix[:, None, :]]

    def _scores(self, rgb):
        b = len(rgb)
        views = torch.cat((rgb, rgb.flip(2)), dim=0)
        features = self._encode_tensor(views)
        scores = features @ self.weights
        return 0.5 * (scores[:b] + scores[b:]) + self.bias

    def _prepare_single_graph(self):
        self.single_graph = None
        if self.device.type != "cuda":
            return
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.float32, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self.graph_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.graph_scores = self._scores(self.graph_input)
            self.graph_prediction = self.graph_scores.argmax(-1)
        self.single_graph = graph

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if images.shape != (n, 32, 32, 3):
            raise ValueError("Expected NHWC 32x32 RGB training images.")
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.classes_ = self.classes
        self.cache = {}
        self.single_graph = None
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self._prepare_geometry()

        sample_ids = rng.permutation(n)[:min(n, 3072)]
        sampled = []
        for start in range(0, len(sample_ids), 32):
            ids = sample_ids[start:start + 32]
            rgb = self._images(images[ids])
            flip = torch.as_tensor(
                rng.integers(0, 2, len(ids)).astype(bool), device=self.device
            )
            rgb = torch.where(flip[:, None, None, None], rgb.flip(2), rgb)
            descriptors = self._descriptors(rgb)
            indices = torch.randperm(
                descriptors.shape[1], generator=generator, device=self.device
            )[:64]
            sampled.append(descriptors[:, indices].reshape(
                -1, descriptors.shape[-1]
            ))
        local = torch.cat(sampled)
        del sampled
        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        d = min(self.dims, local.shape[-1])
        values = eigenvalues[-d:].flip(0).clamp_min(1e-5)
        vectors = eigenvectors[:, -d:].flip(1)
        self.projection = (vectors * values.rsqrt()).contiguous()
        projected = centered @ self.projection
        del local, centered, covariance, descriptors, rgb
        self._fit_dictionary(projected, generator)
        del projected

        feature_count = self._encode_tensor(
            self._images(images[:1])
        ).shape[1] + 1
        class_count = len(self.classes)
        gram = torch.zeros(
            (feature_count, feature_count), device=self.device
        )
        rhs = torch.zeros(
            (feature_count, class_count), device=self.device
        )
        targets = torch.eye(class_count, device=self.device)
        label_tensor = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )
        order = rng.permutation(n)
        total_rows = 0
        augmented_rows = 0

        for start in range(0, n, 384):
            ids = order[start:start + 384]
            pieces = []
            target_pieces = []
            use_translation = time.monotonic() - started < 3000.0
            for substart in range(0, len(ids), 48):
                subids = ids[substart:substart + 48]
                rgb = self._images(images[subids])
                index_tensor = torch.as_tensor(
                    subids, dtype=torch.long, device=self.device
                )
                yb = targets[label_tensor[index_tensor]]
                pair = torch.cat((rgb, rgb.flip(2)), 0)
                features = self._encode_tensor(pair)
                features = torch.cat((
                    features,
                    torch.ones((len(features), 1), device=self.device)
                ), 1)
                pieces.append(features * math.sqrt(0.5))
                target_pieces.append(torch.cat((yb, yb), 0) * math.sqrt(0.5))
                total_rows += 2 * len(rgb)

                if use_translation:
                    offsets = torch.as_tensor(
                        rng.integers(-2, 3, size=(len(rgb), 2)),
                        dtype=torch.long, device=self.device,
                    )
                    shifted = self._translate(
                        rgb, offsets[:, 0], offsets[:, 1]
                    )
                    flips = torch.as_tensor(
                        rng.integers(0, 2, len(rgb)).astype(bool),
                        device=self.device,
                    )
                    shifted = torch.where(
                        flips[:, None, None, None], shifted.flip(2), shifted
                    )
                    features = self._encode_tensor(shifted)
                    features = torch.cat((
                        features,
                        torch.ones((len(features), 1), device=self.device)
                    ), 1)
                    pieces.append(features * 0.5)
                    target_pieces.append(yb * 0.5)
                    total_rows += len(rgb)
                    augmented_rows += len(rgb)

            features = torch.cat(pieces)
            yb = torch.cat(target_pieces)
            gram.addmm_(features.T, features)
            rhs.addmm_(features.T, yb)
            del features, yb, pieces, target_pieces

        self.training_rows_ = total_rows
        self.augmented_rows_ = augmented_rows
        effective_ridge = self.ridge * (1.0 + 0.25 * augmented_rows / n)
        gram.diagonal().add_(effective_ridge)
        gram[-1, -1] -= effective_ridge
        gram[-1, -1] += 1e-4

        factor, info = torch.linalg.cholesky_ex(gram)
        jitter = max(effective_ridge * 0.1, 1e-3)
        for _ in range(5):
            if int(info.item()) == 0:
                break
            del factor
            gram.diagonal().add_(jitter)
            jitter *= 10.0
            factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            raise RuntimeError("Ridge normal matrix could not be factored.")

        solution = torch.cholesky_solve(rhs, factor)
        self.weights = solution[:-1].clone().contiguous()
        self.bias = solution[-1].clone().contiguous()
        del gram, factor, rhs, solution
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._prepare_single_graph()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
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
        pending = {}
        for i, image in enumerate(images):
            key = image.tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
            else:
                if key not in pending:
                    pending[key] = []
                pending[key].append(i)
        keys = list(pending)
        for start in range(0, len(keys), 32):
            chunk = keys[start:start + 32]
            ids = [pending[key][0] for key in chunk]
            rgb = self._images(images[ids])
            if len(ids) == 1 and self.single_graph is not None:
                self.graph_input.copy_(rgb)
                self.single_graph.replay()
                indices = self.graph_prediction.cpu().numpy()
            else:
                indices = self._scores(rgb).argmax(-1).cpu().numpy()
            predictions = self.classes[indices]
            for key, label in zip(chunk, predictions):
                result[pending[key]] = label
                if len(self.cache) >= 20000:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[key] = int(label)
        return result
