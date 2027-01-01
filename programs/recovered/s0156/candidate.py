import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=40, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _tensor(self, images):
        a = np.ascontiguousarray(images)
        return torch.as_tensor(a, device=self.device).permute(0, 3, 1, 2).float().div_(255.0)

    def _descriptors(self, x):
        gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
        gx[:, :, 1:-1] = 0.5 * (gray[:, :, 2:] - gray[:, :, :-2])
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = 0.5 * (gray[:, 2:] - gray[:, :-2])
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = torch.sqrt(gx.square() + gy.square() + 1e-12)
        angle = torch.remainder(torch.atan2(gy, gx), math.pi) * (8.0 / math.pi)
        lower = angle.floor().long()
        fraction = angle - lower
        hog = torch.zeros(
            (len(x), 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hog.scatter_add_(1, (lower % 8).unsqueeze(1),
                         (magnitude * (1.0 - fraction)).unsqueeze(1))
        hog.scatter_add_(1, ((lower + 1) % 8).unsqueeze(1),
                         (magnitude * fraction).unsqueeze(1))

        result = []
        for cell, stride in ((2, 2), (4, 1)):
            side = 32 // cell
            h = hog.reshape(len(x), 8, side, cell, side, cell).mean((3, 5))
            c = x.reshape(len(x), 3, side, cell, side, cell).mean((3, 5))

            h = h.unfold(2, 4, stride).unfold(3, 4, stride)
            c = c.unfold(2, 4, stride).unfold(3, 4, stride)
            h = h.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, 128)
            c = c.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, 3, 16)

            h = h / h.square().sum(-1, keepdim=True).add(1e-8).sqrt()
            h = h.clamp(max=0.2)
            h = torch.sqrt(h / h.sum(-1, keepdim=True).clamp_min(1e-8))

            cm = c.mean(-1)
            cs = c.var(-1, unbiased=False).add(1e-6).sqrt()
            centered_color = (c - cm.unsqueeze(-1)).flatten(-2)

            result.append(torch.cat(
                (h, centered_color * 1.5, cm * 0.8, cs * 1.5), dim=-1
            ))

        return torch.cat(result, dim=1)

    def _raw_color(self, x):
        small = x.reshape(len(x), 3, 8, 4, 8, 4).mean((3, 5))
        mean = x.mean((2, 3))
        std = x.var((2, 3), unbiased=False).add(1e-6).sqrt()
        centered = small - mean[:, :, None, None]
        local = x.reshape(len(x), 3, 4, 8, 4, 8)
        local_std = local.var((3, 5), unbiased=False).add(1e-6).sqrt()
        return torch.cat(
            (small.flatten(1), centered.flatten(1), local_std.flatten(1), mean, std),
            dim=1,
        )

    def _project(self, descriptors):
        return (descriptors - self.pca_mean) @ self.projection

    def _responsibilities(self, z):
        logits = (
            z.square() @ self.gmm_quadratic
            + z @ self.gmm_linear
            + self.gmm_constant
        )
        return torch.softmax(logits, dim=-1)

    def _make_spatial_masks(self):
        masks = []
        for cell, stride in ((2, 2), (4, 1)):
            positions = np.arange(0, 32 // cell - 3, stride)
            centers = (positions + 2.0) * cell / 32.0
            yy, xx = np.meshgrid(centers, centers, indexing="ij")
            xx, yy = xx.ravel(), yy.ravel()
            quadrant = (yy >= 0.5).astype(np.int64) * 2 + (xx >= 0.5)
            m = np.zeros((5, len(xx)), dtype=np.float32)
            m[0] = 1.0
            m[1 + quadrant, np.arange(len(xx))] = 1.0
            m /= np.maximum(m.sum(axis=1, keepdims=True), 1.0)
            masks.append(m * 0.5)
        self.spatial_masks = torch.as_tensor(
            np.concatenate(masks, axis=1), device=self.device
        )
        self.spatial_weights = torch.tensor(
            [0.8, 0.5, 0.5, 0.5, 0.5], device=self.device
        ).reshape(1, 5, 1)

    def _features(self, x):
        z = self._project(self._descriptors(x))
        q = self._responsibilities(z)
        weighted_q = q[:, None, :, :] * self.spatial_masks[None, :, :, None]
        counts = weighted_q.sum(2)
        first_moment = torch.matmul(
            weighted_q.transpose(-1, -2), z[:, None, :, :]
        )
        second_moment = torch.matmul(
            weighted_q.transpose(-1, -2), z.square()[:, None, :, :]
        )
        mu = self.gmm_means[None, None]
        variance = self.gmm_variances[None, None]
        count = counts.unsqueeze(-1)
        first = (first_moment - count * mu) * self.first_scale
        second = (
            second_moment - 2.0 * mu * first_moment
            + count * (mu.square() - variance)
        ) * self.second_scale
        fv = torch.cat((first, second), dim=-1)

        fv = fv.sign() * fv.abs().clamp_min(1e-16).sqrt()
        fv = fv / fv.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        fv = fv.flatten(2)
        fv = fv / fv.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        fv = (fv * self.spatial_weights).flatten(1)
        fv = fv / fv.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()

        color = (self._raw_color(x) - self.color_mean) / self.color_scale
        color = color.clamp(-5.0, 5.0)
        color = color * (0.4 / math.sqrt(color.shape[1]))
        return torch.cat((fv, color), dim=1)

    def _fit_gmm(self, samples, generator):
        n, d = samples.shape
        k = self.components
        centers = torch.empty((k, d), device=self.device)
        first = int(torch.randint(n, (1,), generator=generator, device=self.device))
        centers[0] = samples[first]
        closest = (samples - centers[0]).square().sum(1)

        for j in range(1, k):
            probabilities = closest.clamp_min(1e-12)
            selected = torch.multinomial(probabilities, 1, generator=generator)
            centers[j] = samples[selected[0]]
            distance = (samples - centers[j]).square().sum(1)
            closest = torch.minimum(closest, distance)

        ones = torch.ones(n, device=self.device)
        for _ in range(12):
            distance = (
                samples.square().sum(1, keepdim=True)
                + centers.square().sum(1)[None]
                - 2.0 * samples @ centers.T
            )
            assignment = distance.argmin(1)
            counts = torch.zeros(k, device=self.device)
            counts.index_add_(0, assignment, ones)
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignment, samples)
            occupied = counts > 0
            centers[occupied] = sums[occupied] / counts[occupied, None]

        variances = samples.var(0, unbiased=False).clamp_min(0.05).expand(k, d).clone()
        weights = torch.full((k,), 1.0 / k, device=self.device)
        variance_floor = samples.var(0, unbiased=False).clamp_min(0.01) * 0.015
        previous = None

        for iteration in range(32):
            inverse = variances.reciprocal()
            quadratic = -0.5 * inverse.T
            linear = (centers * inverse).T
            constant = weights.clamp_min(1e-8).log() - 0.5 * (
                variances.log().sum(1) + (centers.square() * inverse).sum(1)
            )
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(centers)
            sums2 = torch.zeros_like(centers)
            likelihood = torch.zeros((), device=self.device)

            for start in range(0, n, 8192):
                batch = samples[start:start + 8192]
                logits = batch.square() @ quadratic + batch @ linear + constant
                likelihood += torch.logsumexp(logits, dim=1).sum()
                q = torch.softmax(logits, dim=1)
                counts += q.sum(0)
                sums += q.T @ batch
                sums2 += q.T @ batch.square()

            counts = counts.clamp_min(1e-5)
            centers = sums / counts[:, None]
            variances = torch.maximum(
                sums2 / counts[:, None] - centers.square(), variance_floor
            )
            weights = counts / counts.sum()
            objective = float(likelihood) / n
            if previous is not None and iteration >= 10:
                if abs(objective - previous) < 2e-4:
                    break
            previous = objective

        self.gmm_means = centers
        self.gmm_variances = variances
        self.gmm_weights = weights
        inverse = variances.reciprocal()
        self.gmm_quadratic = (-0.5 * inverse.T).contiguous()
        self.gmm_linear = (centers * inverse).T.contiguous()
        self.gmm_constant = weights.clamp_min(1e-8).log() - 0.5 * (
            variances.log().sum(1) + (centers.square() * inverse).sum(1)
        )
        self.first_scale = (
            variances.rsqrt() / weights[:, None].sqrt()
        )[None, None]
        self.second_scale = (
            inverse / (2.0 * weights[:, None]).sqrt()
        )[None, None]

    def _accumulate(self, features, labels, lo, hi, gram, rhs, sums):
        n = len(labels)
        for offset in (0, n):
            for start in range(lo, hi, 1024):
                end = min(start + 1024, hi)
                f = features[offset + start:offset + end].float()
                target = torch.zeros(
                    (end - start, len(self.classes)),
                    device=self.device, dtype=torch.float32
                )
                target.scatter_(1, labels[start:end, None], 1.0)
                gram.addmm_(f.T, f)
                rhs.addmm_(f.T, target)
                sums.add_(f.sum(0))

    def _solve(self, centered_gram, centered_rhs, penalty):
        matrix = centered_gram.clone()
        matrix.diagonal().add_(penalty)
        factor = torch.linalg.cholesky(matrix)
        del matrix
        weights = torch.cholesky_solve(centered_rhs, factor)
        return weights

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() else torch.device("cpu")
        )
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.88, self.device)
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train).reshape(-1)
        if X_train.ndim != 4 or X_train.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(X_train) != len(y_train) or len(y_train) == 0:
            raise ValueError("Training images and labels must have equal nonzero length.")

        self.classes, encoded = np.unique(y_train, return_inverse=True)
        self.classes_ = self.classes
        if len(self.classes) == 1:
            self.constant_label = self.classes[0]
            return self
        self.constant_label = None

        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        n = len(y_train)
        permutation = rng.permutation(n)
        validation_count = min(2000, max(1, n // 10)) if n >= 20 else 0
        train_count = n - validation_count

        sample_indices = permutation[:min(train_count, 2400)]
        local_samples = []
        color_samples = []
        for start in range(0, len(sample_indices), 64):
            x = self._tensor(X_train[sample_indices[start:start + 64]])
            flip = torch.rand(
                (len(x), 1, 1, 1), device=self.device, generator=generator
            ) < 0.5
            x = torch.where(flip, x.flip(-1), x)
            local_samples.append(self._descriptors(x).reshape(-1, 182))
            color_samples.append(self._raw_color(x))

        local = torch.cat(local_samples)
        colors = torch.cat(color_samples)
        del local_samples, color_samples

        self.color_mean = colors.mean(0)
        self.color_scale = colors.std(0, unbiased=False).clamp_min(0.035)
        del colors

        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / max(len(centered) - 1, 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.dims = min(self.dims, local.shape[1])
        eigenvalues = eigenvalues[-self.dims:].clamp_min(1e-7)
        eigenvectors = eigenvectors[:, -self.dims:]
        whitening = (eigenvalues + 0.02 * eigenvalues.mean()).rsqrt()
        self.projection = (eigenvectors * whitening[None]).contiguous()
        projected = centered @ self.projection
        del local, centered, covariance

        if len(projected) > 140000:
            indices = rng.choice(len(projected), 140000, replace=False)
            projected = projected[torch.as_tensor(indices, device=self.device)]
        self.components = min(self.components, len(projected))
        self._fit_gmm(projected, generator)
        del projected
        self._make_spatial_masks()

        dimension = 10 * self.components * self.dims + len(self.color_mean)
        features = torch.empty(
            (2 * n, dimension), device=self.device, dtype=torch.float16
        )
        for start in range(0, n, 64):
            end = min(start + 64, n)
            x = self._tensor(X_train[permutation[start:end]])
            f = self._features(torch.cat((x, x.flip(-1)), dim=0))
            size = end - start
            features[start:end] = f[:size]
            features[n + start:n + end] = f[size:]
        del f, x

        labels = torch.as_tensor(encoded[permutation], device=self.device)
        gram = torch.zeros(
            (dimension, dimension), device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros(
            (dimension, len(self.classes)), device=self.device, dtype=torch.float32
        )
        sums = torch.zeros(dimension, device=self.device)
        self._accumulate(features, labels, 0, train_count, gram, rhs, sums)

        observations = float(2 * train_count)
        prior = torch.bincount(
            labels[:train_count], minlength=len(self.classes)
        ).float() / train_count
        feature_mean = sums / observations
        gram.addr_(sums, sums, alpha=-1.0 / observations)
        centered_rhs = rhs - sums[:, None] * prior[None]

        if validation_count:
            validation = (
                features[train_count:n].float()
                + features[n + train_count:2 * n].float()
            ) * 0.5
            validation_labels = labels[train_count:n]
            candidates = [self.ridge, self.ridge * 0.1, self.ridge * 10.0]
        else:
            candidates = [self.ridge]

        best_key = None
        chosen_penalty = max(self.ridge, 1e-3)
        best_weights = None
        self.validation_scores_ = []

        for index, penalty in enumerate(candidates):
            if index and time.monotonic() - started > 3000:
                break
            penalty = max(float(penalty), 1e-3)
            weights = self._solve(gram, centered_rhs, penalty)
            bias = prior - feature_mean @ weights

            if validation_count:
                scores = validation @ weights + bias
                correct = int((scores.argmax(1) == validation_labels).sum())
                true_scores = scores.gather(1, validation_labels[:, None]).squeeze(1)
                error = float(
                    (scores.square().sum(1) - 2.0 * true_scores + 1.0).mean()
                )
                key = (correct, -error)
                self.validation_scores_.append(
                    (penalty, correct / validation_count)
                )
            else:
                key = (0, 0.0)

            if best_key is None or key > best_key:
                best_key = key
                chosen_penalty = penalty
                best_weights = weights
            del weights

        if validation_count:
            del validation, scores, best_weights, centered_rhs
            gram.addr_(sums, sums, alpha=1.0 / observations)
            self._accumulate(features, labels, train_count, n, gram, rhs, sums)

            observations = float(2 * n)
            prior = torch.bincount(
                labels, minlength=len(self.classes)
            ).float() / n
            feature_mean = sums / observations
            gram.addr_(sums, sums, alpha=-1.0 / observations)
            centered_rhs = rhs - sums[:, None] * prior[None]
            final_penalty = chosen_penalty * n / train_count
            best_weights = self._solve(gram, centered_rhs, final_penalty)
        else:
            final_penalty = chosen_penalty

        self.weights = best_weights.contiguous()
        self.bias = (prior - feature_mean @ self.weights).contiguous()
        self.ridge_ = final_penalty
        del features, gram, rhs, sums, centered_rhs, labels

        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        warmup = self._tensor(X_train[:1])
        warmup_features = self._features(torch.cat((warmup, warmup.flip(-1)), 0))
        _ = warmup_features @ self.weights + self.bias
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if X.ndim != 4 or X.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant_label is not None:
            return np.full(len(X), self.constant_label, dtype=self.classes.dtype)

        predictions = []
        for start in range(0, len(X), 64):
            x = self._tensor(X[start:start + 64])
            size = len(x)
            features = self._features(torch.cat((x, x.flip(-1)), dim=0))
            scores = features @ self.weights
            scores = 0.5 * (scores[:size] + scores[size:]) + self.bias
            predictions.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(predictions)]
