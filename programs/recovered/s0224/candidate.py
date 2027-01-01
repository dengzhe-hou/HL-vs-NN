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
        ).float().div_(255.0)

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
                (yy[:, None] + oy.flatten()) * (33 - cell_size)
                + xx[:, None] + ox.flatten()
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

    def _descriptors(self, rgb):
        gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
        gx, gy = torch.empty_like(gray), torch.empty_like(gray)
        gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]
        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.remainder(torch.atan2(gy, gx), math.pi) * (8 / math.pi)
        lower = angle.floor().long()
        fraction = angle - lower
        hog = torch.zeros((*gray.shape, 8), device=self.device)
        hog.scatter_add_(
            -1, (lower % 8)[..., None],
            (magnitude * (1 - fraction))[..., None]
        )
        hog.scatter_add_(
            -1, ((lower + 1) % 8)[..., None],
            (magnitude * fraction)[..., None]
        )
        maps = torch.cat((hog, rgb), dim=-1)
        integral = torch.zeros((len(rgb), 33, 33, 11), device=self.device)
        integral[:, 1:, 1:] = maps.cumsum(1).cumsum(2)
        result = []
        for c, indices in self.geometry:
            cells = (
                integral[:, c:, c:] - integral[:, :-c, c:]
                - integral[:, c:, :-c] + integral[:, :-c, :-c]
            ) / (c * c)
            cells = cells.reshape(len(rgb), -1, 11)[:, indices]
            hist = cells[..., :8].reshape(len(rgb), -1, 128)
            hist = hist / hist.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-6)
            hist = hist.clamp_max(0.2)
            hist = (
                hist / hist.sum(-1, keepdim=True).clamp_min(1e-6)
            ).clamp_min(0).sqrt()
            colors = cells[..., 8:]
            centered = colors - colors.mean(2, keepdim=True)
            contrast = centered.square().mean((2, 3), keepdim=True).add(0.01).sqrt()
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
        centers = x[
            torch.randperm(n, device=self.device, generator=generator)[:k]
        ].clone()
        xnorm = x.square().sum(1, keepdim=True)
        for _ in range(24):
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            for start in range(0, n, 16384):
                xb = x[start:start + 16384]
                assignments = (
                    xnorm[start:start + 16384]
                    + centers.square().sum(1)
                    - 2 * xb @ centers.T
                ).argmin(1)
                counts += torch.bincount(assignments, minlength=k)
                sums.index_add_(0, assignments, xb)
            centers = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None],
                centers,
            )
        self.means = centers
        self.variances = x.var(0, unbiased=False).clamp_min(0.05).expand(k, d).clone()
        self.mixture_weights = torch.full((k,), 1 / k, device=self.device)
        floor = x.var(0, unbiased=False).clamp_min(0.05) * 0.025
        for _ in range(32):
            self._refresh_gmm()
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            squares = torch.zeros_like(sums)
            for start in range(0, n, 8192):
                xb = x[start:start + 8192]
                q = self._responsibilities(xb)
                counts += q.sum(0)
                sums.addmm_(q.T, xb)
                squares.addmm_(q.T, xb.square())
            safe = counts.clamp_min(1e-6)[:, None]
            means = sums / safe
            variances = torch.maximum(squares / safe - means.square(), floor)
            alive = (counts >= 1)[:, None]
            self.means = torch.where(alive, means, self.means)
            self.variances = torch.where(alive, variances, self.variances)
            self.mixture_weights = counts.clamp_min(1)
            self.mixture_weights /= self.mixture_weights.sum()
        self._refresh_gmm()

    def _encode_tensor(self, rgb):
        x = self._project(self._descriptors(rgb))
        q = self._responsibilities(x)
        b, n, d = x.shape
        k = self.components_
        regional = (
            q[:, None] * self.region_masks[None, :, :, None]
        ).permute(0, 1, 3, 2).reshape(b, 5 * k, n)
        counts = regional.sum(-1).reshape(b, 5, k)
        sums = torch.bmm(regional, x).reshape(b, 5, k, d)
        squares = torch.bmm(regional, x.square()).reshape(b, 5, k, d)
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
        fv = fv / fv.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
        fv = (fv * self.region_weights[None, :, None]).flatten(1)
        fv = fv / fv.square().sum(1, keepdim=True).sqrt().clamp_min(1e-8)

        color_features = []
        for size in (4, 8):
            block = 32 // size
            pooled = rgb.reshape(b, size, block, size, block, 3).mean((2, 4))
            color_features.append((pooled - 0.5).flatten(1))
            color_features.append(
                (pooled - pooled.mean((1, 2), keepdim=True)).flatten(1)
            )
        colors = torch.cat(color_features, 1)
        colors = colors / colors.square().sum(1, keepdim=True).sqrt().clamp_min(1e-8)
        return torch.cat((fv, 0.5 * colors), 1)

    def _translate(self, rgb, offsets):
        base = torch.arange(32, device=self.device)
        yy = base[None] + offsets[:, 0, None]
        xx = base[None] + offsets[:, 1, None]
        yy = torch.where(yy < 0, -yy, yy)
        xx = torch.where(xx < 0, -xx, xx)
        yy = torch.where(yy > 31, 62 - yy, yy)
        xx = torch.where(xx > 31, 62 - xx, xx)
        batch = torch.arange(len(rgb), device=self.device)
        return rgb[batch[:, None, None], yy[:, :, None], xx[:, None, :]]

    def _single_scores(self, pixels):
        rgb = pixels.float().div(255)
        views = torch.cat((rgb, rgb.flip(2)), dim=0)
        features = self._encode_tensor(views)
        return (features @ self.weights).mean(0) + self.bias

    def _prepare_inference(self, example):
        self.graph = None
        if self.device.type != "cuda":
            return
        self.input_buffer = torch.empty(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        self.host_buffer = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.host_array = self.host_buffer.numpy()
        self.host_array[:] = example
        self.input_buffer.copy_(self.host_buffer)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._single_scores(self.input_buffer)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.graph_prediction = self._single_scores(self.input_buffer).argmax()
        self.graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.classes_ = self.classes
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        self.cache = {}
        self.graph = None
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self._prepare_geometry()

        sampled = []
        sample_ids = rng.permutation(n)[:min(n, 3072)]
        for start in range(0, len(sample_ids), 32):
            rgb = self._images(X_train[sample_ids[start:start + 32]])
            descriptors = self._descriptors(rgb)
            indices = torch.randperm(
                descriptors.shape[1], device=self.device, generator=generator
            )[:64]
            sampled.append(descriptors[:, indices].reshape(-1, descriptors.shape[-1]))
        local = torch.cat(sampled)
        del sampled, descriptors, rgb
        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        d = min(self.dims, local.shape[1], max(1, len(local) - 1))
        values = eigenvalues[-d:].flip(0).clamp_min(1e-5)
        self.projection = eigenvectors[:, -d:].flip(1) * values.rsqrt()
        projected = centered @ self.projection
        del local, centered, covariance
        self._fit_dictionary(projected, generator)
        del projected

        feature_count = 10 * self.components_ * d + 480
        class_count = len(self.classes)
        gram = torch.zeros(
            (feature_count, feature_count), device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros((feature_count, class_count), device=self.device)
        feature_sum = torch.zeros(feature_count, device=self.device)
        target_sum = torch.zeros(class_count, device=self.device)
        label_tensor = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.eye(class_count, device=self.device)
        total_weight = 0.0
        total_rows = 0

        for augmentation_pass in range(2):
            order = rng.permutation(n)
            pass_weight = 0.325 if augmentation_pass == 0 else 0.175
            for start in range(0, n, 256):
                ids = order[start:start + 256]
                pieces, batch_targets = [], []
                for substart in range(0, len(ids), 32):
                    subids = ids[substart:substart + 32]
                    rgb = self._images(X_train[subids])
                    if augmentation_pass:
                        offsets = torch.as_tensor(
                            rng.integers(-2, 3, size=(len(subids), 2)),
                            device=self.device, dtype=torch.long
                        )
                        rgb = self._translate(rgb, offsets)
                    views = torch.cat((rgb, rgb.flip(2)), 0)
                    pieces.append(self._encode_tensor(views))
                    index = torch.as_tensor(subids, device=self.device, dtype=torch.long)
                    yb = targets[label_tensor[index]]
                    batch_targets.append(torch.cat((yb, yb), 0))
                features = torch.cat(pieces)
                yb = torch.cat(batch_targets)
                gram.addmm_(features.T, features, alpha=pass_weight)
                rhs.addmm_(features.T, yb, alpha=pass_weight)
                feature_sum.add_(features.sum(0), alpha=pass_weight)
                target_sum.add_(yb.sum(0), alpha=pass_weight)
                total_weight += len(features) * pass_weight
                total_rows += len(features)
                del pieces, batch_targets, features, yb, views, rgb

        feature_mean = feature_sum / total_weight
        target_mean = target_sum / total_weight
        gram.addr_(feature_sum, feature_sum, alpha=-1 / total_weight)
        rhs.addmm_(
            feature_sum[:, None], target_sum[None, :], alpha=-1 / total_weight
        )
        gram.diagonal().add_(self.ridge)
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            gram.diagonal().add_(max(0.01, self.ridge))
            del factor
            factor, info = torch.linalg.cholesky_ex(gram)
            if int(info.item()) != 0:
                raise RuntimeError("Ridge matrix is not positive definite.")
        solution = torch.cholesky_solve(rhs, factor)
        self.weights = solution.contiguous()
        self.bias = target_mean - feature_mean @ solution
        del gram, factor, rhs, feature_sum, target_sum
        self.training_rows_ = total_rows
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self._prepare_inference(np.asarray(X_train[:1]))
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i, image in enumerate(images):
            key = image.tobytes()
            cached = self.cache.get(key)
            if cached is not None:
                result[i] = cached
                continue
            if self.graph is not None:
                self.host_array[0] = image
                self.input_buffer.copy_(self.host_buffer, non_blocking=True)
                self.graph.replay()
                index = int(self.graph_prediction.item())
            else:
                pixels = torch.as_tensor(
                    np.ascontiguousarray(image[None]), device=self.device
                )
                index = int(self._single_scores(pixels).argmax().item())
            label = self.classes[index]
            result[i] = label
            if len(self.cache) >= 20000:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = int(label)
        return result
