import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=40, ridge=3.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _images(self, images):
        a = np.ascontiguousarray(images)
        return torch.as_tensor(a, device=self.device).float().permute(0, 3, 1, 2) / 255.0

    def _integral(self, x):
        z = torch.zeros(
            (x.shape[0], x.shape[1], 33, 33),
            dtype=x.dtype,
            device=x.device,
        )
        z[:, :, 1:, 1:] = x.cumsum(2).cumsum(3)
        return z.flatten(2)

    def _rectangles(self, integral, indices, area):
        a, b, c, d = indices
        return (
            integral[:, :, a]
            - integral[:, :, b]
            - integral[:, :, c]
            + integral[:, :, d]
        ) / area

    def _make_geometry(self):
        self.geometry = []
        centers = []
        for size in (8, 12, 16, 24):
            step = 2 if size < 24 else 4
            yy, xx = np.meshgrid(
                np.arange(0, 33 - size, step),
                np.arange(0, 33 - size, step),
                indexing="ij",
            )
            y = yy.reshape(-1)
            x = xx.reshape(-1)
            cell = size // 4
            cy, cx = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
            y0 = y[:, None] + cy.reshape(1, -1) * cell
            x0 = x[:, None] + cx.reshape(1, -1) * cell
            y1, x1 = y0 + cell, x0 + cell
            indices = [
                torch.as_tensor(v.reshape(-1), device=self.device, dtype=torch.long)
                for v in (
                    y1 * 33 + x1,
                    y0 * 33 + x1,
                    y1 * 33 + x0,
                    y0 * 33 + x0,
                )
            ]
            self.geometry.append((len(y), indices, float(cell * cell)))
            centers.append(np.stack((y + size / 2, x + size / 2), axis=1))
        centers = np.concatenate(centers)
        masks = [np.ones(len(centers), np.float32)]
        for iy in range(2):
            for ix in range(2):
                masks.append(
                    (
                        (centers[:, 0] >= iy * 16)
                        & (centers[:, 0] < (iy + 1) * 16)
                        & (centers[:, 1] >= ix * 16)
                        & (centers[:, 1] < (ix + 1) * 16)
                    ).astype(np.float32)
                )
        self.spatial = torch.as_tensor(np.stack(masks), device=self.device)
        self.spatial_counts = self.spatial.sum(1).clamp_min(1)
        self.region_weights = torch.tensor(
            [1.0, 0.5, 0.5, 0.5, 0.5], device=self.device
        ).reshape(1, 5, 1)

    def _maps(self, rgb):
        gray = (
            rgb[:, 0] * 0.299
            + rgb[:, 1] * 0.587
            + rgb[:, 2] * 0.114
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
        angle = torch.atan2(dy, dx) * (4.0 / math.pi)
        base = torch.floor(angle)
        fraction = angle - base
        lower = base.long().remainder(8)
        hog = torch.zeros(
            (rgb.shape[0], 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hog.scatter_add_(1, lower[:, None], (magnitude * (1 - fraction))[:, None])
        hog.scatter_add_(
            1, ((lower + 1) % 8)[:, None], (magnitude * fraction)[:, None]
        )
        return hog

    def _local(self, rgb, hog):
        integral = self._integral(torch.cat((hog, rgb, rgb.square()), dim=1))
        parts = []
        for count, indices, area in self.geometry:
            pooled = self._rectangles(integral, indices, area)
            pooled = pooled.reshape(rgb.shape[0], 14, count, 16)
            h = pooled[:, :8].permute(0, 2, 3, 1).reshape(rgb.shape[0], count, 128)
            h = torch.sqrt(h.clamp_min(0) / h.sum(-1, keepdim=True).clamp_min(1e-7))
            color = pooled[:, 8:11].permute(0, 2, 3, 1)
            second = pooled[:, 11:14].permute(0, 2, 3, 1)
            mean = color.mean(2, keepdim=True)
            std = torch.sqrt((second.mean(2, keepdim=True) - mean.square()).clamp_min(0) + 0.01)
            relative = ((color - mean) / std).clamp(-3, 3)
            descriptor = torch.cat(
                (
                    h,
                    0.35 * relative.flatten(2),
                    0.65 * (color - 0.5).flatten(2),
                    mean.squeeze(2) - 0.5,
                    std.squeeze(2),
                ),
                dim=2,
            )
            parts.append(descriptor)
        return torch.cat(parts, dim=1)

    def _auxiliary(self, rgb, hog):
        pieces = []
        for grid in (1, 2, 4, 8):
            cell = 32 // grid
            pooled = rgb.reshape(-1, 3, grid, cell, grid, cell).mean((3, 5))
            second = rgb.square().reshape(-1, 3, grid, cell, grid, cell).mean((3, 5))
            std = torch.sqrt((second - pooled.square()).clamp_min(0) + 1e-5)
            pieces.extend(((pooled - 0.5).flatten(1), std.flatten(1)))
        color = torch.cat(pieces, dim=1)
        color = color / color.norm(dim=1, keepdim=True).clamp_min(1e-8)
        pieces = []
        for grid in (4, 8):
            cell = 32 // grid
            h = hog.reshape(-1, 8, grid, cell, grid, cell).mean((3, 5))
            h = torch.sqrt(h.clamp_min(0) + 1e-8).flatten(1)
            h = h / h.norm(dim=1, keepdim=True).clamp_min(1e-8)
            pieces.append(h)
        return torch.cat((0.65 * color, 0.25 * pieces[0], 0.35 * pieces[1]), dim=1)

    def _posterior(self, x):
        logits = (
            x @ self.precision_mean.T
            - 0.5 * x.square() @ self.precision.T
            + self.log_constant
        )
        return torch.softmax(logits, dim=-1)

    def _encode_view(self, rgb):
        hog = self._maps(rgb)
        raw = self._local(rgb, hog)
        x = (raw - self.pca_mean) @ self.projection
        del raw
        q = self._posterior(x)
        b, length, dim = x.shape
        weighted = (q[:, None] * self.spatial[None, :, :, None]).reshape(
            b * 5, length, self.components
        )
        xx = x[:, None].expand(-1, 5, -1, -1).reshape(b * 5, length, dim)
        counts = weighted.sum(1).reshape(b, 5, self.components)
        sums = torch.bmm(weighted.transpose(1, 2), xx).reshape(
            b, 5, self.components, dim
        )
        squares = torch.bmm(weighted.transpose(1, 2), xx.square()).reshape(
            b, 5, self.components, dim
        )
        first = (sums - counts[..., None] * self.means) * self.inv_std
        second = (
            squares
            - 2 * sums * self.means
            + counts[..., None] * self.means.square()
        ) * self.precision - counts[..., None]
        first = first * self.first_scale
        second = second * self.second_scale
        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = fv / self.spatial_counts[None, :, None]
        fv = fv.sign() * torch.sqrt(fv.abs() + 1e-12)
        fv = fv / fv.norm(dim=2, keepdim=True).clamp_min(1e-8)
        fv = (fv * self.region_weights).flatten(1)
        fv = fv / fv.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return torch.cat((fv, self._auxiliary(rgb, hog)), dim=1)

    def _encode(self, rgb):
        features = self._encode_view(rgb)
        features.add_(self._encode_view(rgb.flip(-1))).mul_(0.5)
        return features

    def _fit_dictionary(self, sample, generator):
        n, d = sample.shape
        mean = sample.mean(0)
        centered = sample - mean
        covariance = centered.T @ centered / max(1, n - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.dims = min(self.dims, d)
        values = eigenvalues[-self.dims:].clamp_min(1e-6)
        self.pca_mean = mean
        self.projection = eigenvectors[:, -self.dims:] * values.pow(-0.25)[None]
        x = centered @ self.projection
        del centered, sample
        n, d = x.shape
        k = min(self.components, n)
        self.components = k

        chosen = [int(torch.randint(n, (1,), generator=generator, device=self.device).item())]
        distance = (x - x[chosen[0]]).square().sum(1)
        for _ in range(1, k):
            probabilities = distance.clamp_min(1e-12)
            index = int(torch.multinomial(probabilities, 1, generator=generator).item())
            chosen.append(index)
            distance = torch.minimum(distance, (x - x[index]).square().sum(1))
        means = x[chosen].clone()

        for _ in range(18):
            sums = torch.zeros_like(means)
            counts = torch.zeros(k, device=self.device)
            for start in range(0, n, 16384):
                z = x[start:start + 16384]
                distance = z.square().sum(1, keepdim=True) - 2 * z @ means.T + means.square().sum(1)
                labels = distance.argmin(1)
                sums.index_add_(0, labels, z)
                counts.index_add_(0, labels, torch.ones(len(z), device=self.device))
            update = sums / counts.clamp_min(1)[:, None]
            means = torch.where((counts > 0)[:, None], update, means)

        global_variance = x.var(0, unbiased=False).clamp_min(1e-4)
        variance = global_variance[None].expand(k, -1).clone()
        weights = torch.full((k,), 1.0 / k, device=self.device)
        floor = global_variance * 0.025 + 1e-5

        for _ in range(24):
            inv = variance.reciprocal()
            constant = weights.clamp_min(1e-8).log() - 0.5 * (
                variance.log().sum(1) + (means.square() * inv).sum(1)
            )
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(means)
            squares = torch.zeros_like(means)
            for start in range(0, n, 16384):
                z = x[start:start + 16384]
                q = torch.softmax(z @ (means * inv).T - 0.5 * z.square() @ inv.T + constant, dim=1)
                counts.add_(q.sum(0))
                sums.add_(q.T @ z)
                squares.add_(q.T @ z.square())
            denominator = counts.clamp_min(1e-5)[:, None]
            means = sums / denominator
            variance = torch.maximum(squares / denominator - means.square(), floor)
            weights = counts.clamp_min(1.0)
            weights /= weights.sum()

        self.means = means
        self.precision = variance.reciprocal()
        self.inv_std = variance.rsqrt()
        self.precision_mean = means * self.precision
        self.log_constant = weights.log() - 0.5 * (
            variance.log().sum(1) + (means.square() * self.precision).sum(1)
        )
        self.first_scale = weights.rsqrt()[:, None]
        self.second_scale = (2 * weights).rsqrt()[:, None]

    def _solve(self, gram, rhs, feature_sum, target_sum, count, ridge):
        mean = feature_sum / count
        target_mean = target_sum / count
        matrix = gram.clone()
        matrix.add_(torch.outer(feature_sum, feature_sum), alpha=-1.0 / count)
        matrix.diagonal().add_(ridge)
        right = rhs - torch.outer(feature_sum, target_sum) / count
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            matrix.diagonal().add_(max(0.01, ridge * 0.1))
            factor = torch.linalg.cholesky(matrix)
        weights = torch.cholesky_solve(right, factor)
        bias = target_mean - mean @ weights
        return weights, bias

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self.classes, encoded_labels = np.unique(np.asarray(y_train), return_inverse=True)
        n = len(encoded_labels)
        if n == 0:
            raise ValueError("Training data must be nonempty.")
        self._make_geometry()

        sample_indices = rng.choice(n, size=min(n, 2400), replace=False)
        samples = []
        for start in range(0, len(sample_indices), 32):
            rgb = self._images(X_train[sample_indices[start:start + 32]])
            local = self._local(rgb, self._maps(rgb)).reshape(-1, 230)
            take = min(len(local), 3072)
            indices = torch.randperm(len(local), generator=generator, device=self.device)[:take]
            samples.append(local[indices])
        dictionary_sample = torch.cat(samples)
        del samples
        self._fit_dictionary(dictionary_sample, generator)
        del dictionary_sample

        probe = self._encode(self._images(X_train[:1]))
        dimension = probe.shape[1]
        self.feature_dimension = dimension
        labels = torch.as_tensor(encoded_labels, device=self.device, dtype=torch.long)
        number_classes = len(self.classes)
        targets = torch.zeros((n, number_classes), device=self.device)
        targets.scatter_(1, labels[:, None], 1.0)
        features = torch.empty((n, dimension), device=self.device)
        batch_size = 64 if self.device.type == "cuda" else 16
        for start in range(0, n, batch_size):
            stop = min(n, start + batch_size)
            features[start:stop] = self._encode(self._images(X_train[start:stop]))

        permutation = rng.permutation(n)
        validation_size = min(4000, n // 10) if n >= 1000 else 0
        selected_ridge = self.ridge

        if validation_size and time.monotonic() - started < 2400:
            valid_indices = torch.as_tensor(permutation[:validation_size], device=self.device)
            train_indices = torch.as_tensor(permutation[validation_size:], device=self.device)
            gram = torch.zeros((dimension, dimension), device=self.device)
            rhs = torch.zeros((dimension, number_classes), device=self.device)
            feature_sum = torch.zeros(dimension, device=self.device)
            target_sum = torch.zeros(number_classes, device=self.device)
            for start in range(0, len(train_indices), 2048):
                indices = train_indices[start:start + 2048]
                f = features[indices]
                t = targets[indices]
                gram.addmm_(f.T, f)
                rhs.addmm_(f.T, t)
                feature_sum.add_(f.sum(0))
                target_sum.add_(t.sum(0))
            best_correct = -1
            for ridge in (self.ridge * 0.1, self.ridge, self.ridge * 10):
                weights, bias = self._solve(
                    gram, rhs, feature_sum, target_sum, len(train_indices), ridge
                )
                correct = 0
                for start in range(0, validation_size, 512):
                    indices = valid_indices[start:start + 512]
                    predictions = (features[indices] @ weights + bias).argmax(1)
                    correct += int((predictions == labels[indices]).sum().item())
                if correct > best_correct:
                    best_correct = correct
                    selected_ridge = ridge * n / len(train_indices)
            del weights, bias
            for start in range(0, validation_size, 2048):
                indices = valid_indices[start:start + 2048]
                f = features[indices]
                t = targets[indices]
                gram.addmm_(f.T, f)
                rhs.addmm_(f.T, t)
                feature_sum.add_(f.sum(0))
                target_sum.add_(t.sum(0))
        else:
            gram = torch.zeros((dimension, dimension), device=self.device)
            rhs = torch.zeros((dimension, number_classes), device=self.device)
            feature_sum = features.sum(0)
            target_sum = targets.sum(0)
            for start in range(0, n, 2048):
                f = features[start:start + 2048]
                t = targets[start:start + 2048]
                gram.addmm_(f.T, f)
                rhs.addmm_(f.T, t)

        del features
        count = n
        augmentation_start = time.monotonic()
        if augmentation_start - started < 2850:
            base = torch.arange(32, device=self.device)
            augmented = torch.empty((min(1024, n), dimension), device=self.device)
            order = rng.permutation(n)
            for block in range(0, n, 1024):
                indices_np = order[block:block + 1024]
                length = len(indices_np)
                for start in range(0, length, batch_size):
                    selected = indices_np[start:start + batch_size]
                    rgb = self._images(X_train[selected])
                    offsets = torch.as_tensor(
                        rng.integers(-3, 4, size=(len(selected), 2)),
                        device=self.device,
                    )
                    ys = (base[None] + offsets[:, :1]).clamp(0, 31)
                    xs = (base[None] + offsets[:, 1:]).clamp(0, 31)
                    rgb = rgb.gather(2, ys[:, None, :, None].expand(-1, 3, -1, 32))
                    rgb = rgb.gather(3, xs[:, None, None, :].expand(-1, 3, 32, -1))
                    augmented[start:start + len(selected)] = self._encode(rgb)
                f = augmented[:length]
                indices = torch.as_tensor(indices_np, device=self.device)
                t = targets[indices]
                gram.addmm_(f.T, f)
                rhs.addmm_(f.T, t)
                feature_sum.add_(f.sum(0))
                target_sum.add_(t.sum(0))
                count += length
                if time.monotonic() - started > 3550:
                    break
            del augmented

        self.weights, self.bias = self._solve(
            gram,
            rhs,
            feature_sum,
            target_sum,
            count,
            selected_ridge * count / n,
        )
        self.selected_ridge_ = selected_ridge
        self.training_rows_ = count
        del gram, rhs, targets
        self._encode(self._images(X_train[:1])) @ self.weights
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        predictions = []
        for start in range(0, len(X), 32):
            rgb = self._images(X[start:start + 32])
            scores = self._encode(rgb) @ self.weights + self.bias
            predictions.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(predictions)]
