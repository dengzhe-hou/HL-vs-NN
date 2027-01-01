import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=32, ridge=0.5):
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
            starts = torch.arange(
                0, 33 - width, 2, device=self.device
            )
            yy, xx = torch.meshgrid(starts, starts, indexing="ij")
            yy = yy.reshape(-1)
            xx = xx.reshape(-1)
            offsets = torch.arange(4, device=self.device) * cell_size
            oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
            side = 33 - cell_size
            indices = (
                (yy[:, None] + oy.reshape(1, -1)) * side
                + xx[:, None]
                + ox.reshape(1, -1)
            )
            self.geometry.append((cell_size, indices))
            positions.append(
                torch.stack(
                    ((yy + width / 2) / 32, (xx + width / 2) / 32),
                    dim=1,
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
        self.region_masks = masks / masks.sum(dim=1, keepdim=True)
        self.region_weights = torch.tensor(
            [1.0, 0.5, 0.5, 0.5, 0.5], device=self.device
        )

    def _descriptors(self, rgb):
        gray = (
            rgb[..., 0] * 0.299
            + rgb[..., 1] * 0.587
            + rgb[..., 2] * 0.114
        )
        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
        gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = torch.sqrt(gx.square() + gy.square() + 1e-12)
        angle = torch.remainder(torch.atan2(gy, gx), math.pi)
        angle = angle * (8.0 / math.pi)
        lower = angle.floor().long()
        fraction = angle - lower
        hog = torch.zeros(
            (*gray.shape, 8), device=self.device, dtype=torch.float32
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
        for cell_size, indices in self.geometry:
            c = cell_size
            cells = (
                integral[:, c:, c:]
                - integral[:, :-c, c:]
                - integral[:, c:, :-c]
                + integral[:, :-c, :-c]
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
            centered = colors - colors.mean(dim=2, keepdim=True)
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
        chosen = torch.randperm(
            n, generator=generator, device=self.device
        )[:k]
        centers = x[chosen].clone()
        xnorm = x.square().sum(dim=1, keepdim=True)

        for _ in range(18):
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            for start in range(0, n, 16384):
                xb = x[start:start + 16384]
                distance = (
                    xnorm[start:start + 16384]
                    + centers.square().sum(dim=1)
                    - 2 * xb @ centers.T
                )
                assignments = distance.argmin(dim=1)
                counts += torch.bincount(assignments, minlength=k)
                sums.index_add_(0, assignments, xb)
            updated = sums / counts.clamp_min(1).unsqueeze(1)
            centers = torch.where(
                (counts > 0).unsqueeze(1), updated, centers
            )

        self.means = centers
        self.variances = torch.ones_like(centers)
        self.mixture_weights = torch.full(
            (k,), 1.0 / k, device=self.device
        )
        floor = x.var(dim=0, unbiased=False).clamp_min(0.05) * 0.025

        for _ in range(28):
            self._refresh_gmm()
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            squares = torch.zeros((k, d), device=self.device)
            for start in range(0, n, 8192):
                xb = x[start:start + 8192]
                q = self._responsibilities(xb)
                counts += q.sum(dim=0)
                sums += q.T @ xb
                squares += q.T @ xb.square()
            safe_counts = counts.clamp_min(1e-5).unsqueeze(1)
            self.means = sums / safe_counts
            self.variances = torch.maximum(
                squares / safe_counts - self.means.square(), floor
            )
            self.mixture_weights = counts.clamp_min(1.0)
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

        counts = regional_q.sum(dim=-1).reshape(b, 5, k)
        sums = torch.bmm(regional_q, x).reshape(b, 5, k, d)
        squares = torch.bmm(regional_q, x.square()).reshape(b, 5, k, d)

        first = (
            sums - counts[..., None] * self.means
        ) * self.inverse_std * self.inverse_weight[:, None]
        second = (
            (
                squares - 2 * sums * self.means
                + counts[..., None] * self.means.square()
            ) * self.inverse_variances
            - counts[..., None]
        ) * (self.inverse_weight[:, None] / math.sqrt(2))

        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = fv.sign() * fv.abs().clamp_min(1e-12).sqrt()
        fv = fv / fv.square().sum(
            dim=-1, keepdim=True
        ).sqrt().clamp_min(1e-8)
        fv = (fv * self.region_weights[None, :, None]).flatten(1)
        fv = fv / fv.square().sum(
            dim=1, keepdim=True
        ).sqrt().clamp_min(1e-8)

        color_features = []
        for size in (4, 8):
            block = 32 // size
            pooled = rgb.reshape(
                b, size, block, size, block, 3
            ).mean(dim=(2, 4))
            absolute = (pooled - 0.5).flatten(1)
            relative = (
                pooled - pooled.mean(dim=(1, 2), keepdim=True)
            ).flatten(1)
            color_features.extend((absolute, relative))
        colors = torch.cat(color_features, dim=1)
        colors = colors / colors.square().sum(
            dim=1, keepdim=True
        ).sqrt().clamp_min(1e-8)
        return torch.cat((fv, 0.5 * colors), dim=1)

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
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.classes_ = self.classes
        self.cache = {}
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        self._prepare_geometry()

        sample_ids = rng.permutation(n)[:min(n, 2048)]
        sampled = []
        for start in range(0, len(sample_ids), 32):
            rgb = self._images(X_train[sample_ids[start:start + 32]])
            descriptors = self._descriptors(rgb)
            indices = torch.randperm(
                descriptors.shape[1],
                device=self.device,
                generator=generator,
            )[:64]
            sampled.append(descriptors[:, indices].reshape(
                -1, descriptors.shape[-1]
            ))
        local = torch.cat(sampled)
        del sampled
        self.pca_mean = local.mean(dim=0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        d = min(self.dims, local.shape[1])
        values = eigenvalues[-d:].flip(0).clamp_min(1e-5)
        vectors = eigenvectors[:, -d:].flip(1)
        self.projection = vectors * values.rsqrt()
        projected = centered @ self.projection
        del local, centered, covariance
        self._fit_dictionary(projected, generator)
        del projected

        probe = self._encode_tensor(self._images(X_train[:1]))
        feature_count = probe.shape[1] + 1
        class_count = len(self.classes)
        del probe

        gram = torch.zeros(
            (feature_count, feature_count),
            device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros(
            (feature_count, class_count),
            device=self.device, dtype=torch.float32
        )
        label_tensor = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )
        targets = torch.eye(class_count, device=self.device)
        total_rows = 0
        order = rng.permutation(n)

        for start in range(0, n, 512):
            ids = order[start:start + 512]
            pieces = []
            for substart in range(0, len(ids), 64):
                subids = ids[substart:substart + 64]
                rgb = self._images(X_train[subids])
                pieces.append(self._encode_tensor(rgb))
                pieces.append(self._encode_tensor(rgb.flip(2)))
            features = torch.cat(pieces)
            features = torch.cat(
                (
                    features,
                    torch.ones((len(features), 1), device=self.device),
                ), dim=1
            )
            batch_labels = []
            for substart in range(0, len(ids), 64):
                subids = torch.as_tensor(
                    ids[substart:substart + 64],
                    device=self.device,
                    dtype=torch.long,
                )
                batch_labels.extend(
                    (label_tensor[subids], label_tensor[subids])
                )
            yb = targets[torch.cat(batch_labels)]
            gram.addmm_(features.T, features)
            rhs.addmm_(features.T, yb)
            total_rows += len(features)
            del features, pieces, yb

        gram.mul_(0.5)
        rhs.mul_(0.5)
        diagonal = gram.diagonal()
        diagonal.add_(self.ridge)
        diagonal[-1] -= self.ridge
        diagonal[-1] += 1e-5
        gram = (gram + gram.T) * 0.5

        factor, info = torch.linalg.cholesky_ex(gram)
        jitter = max(self.ridge * 0.1, 1e-3)
        attempts = 0
        while int(info.item()) != 0:
            diagonal = gram.diagonal()
            diagonal.add_(jitter)
            jitter *= 10
            attempts += 1
            if attempts > 5:
                raise RuntimeError("Ridge normal matrix could not be factored.")
            factor, info = torch.linalg.cholesky_ex(gram)
        solution = torch.cholesky_solve(rhs, factor)
        self.weights = solution[:-1].contiguous()
        self.bias = solution[-1].contiguous()
        self.fit_seconds_ = time.monotonic() - started
        self.training_rows_ = total_rows
        del gram, factor, rhs, solution
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        missing = []
        keys = []
        for i in range(len(images)):
            key = images[i].tobytes()
            cached = self.cache.get(key)
            if cached is None:
                missing.append(i)
                keys.append(key)
            else:
                result[i] = cached

        for start in range(0, len(missing), 64):
            indices = missing[start:start + 64]
            rgb = self._images(images[indices])
            features = self._encode_tensor(rgb)
            scores = features @ self.weights
            flipped = self._encode_tensor(rgb.flip(2))
            scores += flipped @ self.weights
            scores *= 0.5
            scores += self.bias
            predictions = self.classes[
                scores.argmax(dim=1).cpu().numpy()
            ]
            result[indices] = predictions
            for offset, label in enumerate(predictions):
                if len(self.cache) >= 20000:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[keys[start + offset]] = int(label)
        return result
