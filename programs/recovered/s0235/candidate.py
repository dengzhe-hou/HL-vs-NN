import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=24, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self._cache = OrderedDict()

    def _images(self, images):
        x = torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).to(torch.float32)
        return x.permute(0, 3, 1, 2).contiguous().mul_(1.0 / 255.0)

    def _patches(self, images, size):
        p = images.unfold(2, size, 2).unfold(3, size, 2)
        b, c, h, w, _, _ = p.shape
        p = p.permute(0, 2, 3, 1, 4, 5).reshape(b, h * w, c, size * size)
        means = p.mean(-1)
        stds = p.var(-1, unbiased=False).add_(0.001).sqrt_()
        flat = p.flatten(2)
        mean = flat.mean(-1, keepdim=True)
        contrast = flat.var(-1, keepdim=True, unbiased=False).add_(0.01).sqrt_()
        normalized = (flat - mean) / contrast
        return torch.cat(
            (normalized, (means - 0.5) * 2.0, stds * 2.0), dim=-1
        )

    def _projection(self, descriptors, model):
        z = (descriptors - model["center"]) @ model["projection"]
        return z.clamp_(-6.0, 6.0)

    def _responsibilities(self, x, model):
        logp = (
            -0.5 * (x.square() @ model["inverse"].T)
            + x @ model["mean_inverse"].T
            + model["offset"]
        )
        return torch.softmax(logp, dim=-1)

    def _update_constants(self, model):
        inverse = model["variance"].reciprocal()
        mean = model["mean"]
        model["inverse"] = inverse
        model["mean_inverse"] = mean * inverse
        model["offset"] = (
            model["prior"].log()
            - 0.5 * model["variance"].log().sum(-1)
            - 0.5 * (mean.square() * inverse).sum(-1)
        )
        model["sigma"] = model["variance"].sqrt()

    def _learn_model(self, sample, size):
        descriptors = []
        for start in range(0, len(sample), 64):
            x = self._images(sample[start:start + 64])
            p = self._patches(x, size).flatten(0, 1)
            take = min(4096, len(p))
            idx = torch.randperm(
                len(p), device=self.device, generator=self.generator
            )[:take]
            descriptors.append(p[idx])

        x = torch.cat(descriptors)
        if len(x) > 100000:
            idx = torch.randperm(
                len(x), device=self.device, generator=self.generator
            )[:100000]
            x = x[idx]

        center = x.mean(0)
        centered = x - center
        covariance = centered.T @ centered / max(1, len(x) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        d = min(self.dims, x.shape[1])
        values = values[-d:].clamp_min(1e-6)
        floor = values.mean() * 0.025
        projection = vectors[:, -d:] / (values + floor).sqrt()[None, :]
        z = (centered @ projection).clamp_(-6.0, 6.0).contiguous()
        del x, centered, covariance, descriptors

        k = min(self.components, len(z))
        initial = int(
            torch.randint(
                len(z), (1,), device=self.device, generator=self.generator
            ).item()
        )
        centers = [z[initial].clone()]
        nearest = (z - centers[0]).square().sum(1)
        for _ in range(1, k):
            probabilities = nearest.clamp_min(1e-8)
            idx = int(
                torch.multinomial(
                    probabilities, 1, generator=self.generator
                ).item()
            )
            centers.append(z[idx].clone())
            torch.minimum(nearest, (z - centers[-1]).square().sum(1), out=nearest)

        mean = torch.stack(centers)
        ones = torch.ones(len(z), device=self.device)
        z2 = z.square().sum(1, keepdim=True)
        for _ in range(22):
            distance = z2 + mean.square().sum(1)[None, :] - 2.0 * z @ mean.T
            labels = distance.argmin(1)
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(mean)
            counts.index_add_(0, labels, ones)
            sums.index_add_(0, labels, z)
            updated = sums / counts.clamp_min(1.0)[:, None]
            empty = counts < 1
            updated[empty] = mean[empty]
            mean = updated

        model = {
            "center": center,
            "projection": projection,
            "mean": mean,
            "variance": torch.ones_like(mean),
            "prior": torch.full((k,), 1.0 / k, device=self.device),
            "size": size,
        }
        self._update_constants(model)

        for _ in range(22):
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(mean)
            squares = torch.zeros_like(mean)
            for start in range(0, len(z), 8192):
                batch = z[start:start + 8192]
                q = self._responsibilities(batch, model)
                counts += q.sum(0)
                sums += q.T @ batch
                squares += q.T @ batch.square()
            denominator = counts.clamp_min(1e-5)[:, None]
            new_mean = sums / denominator
            variance = (squares / denominator - new_mean.square()).clamp_(0.06, 12.0)
            model["mean"] = new_mean
            model["variance"] = variance
            prior = counts.clamp_min(1.0)
            model["prior"] = prior / prior.sum()
            self._update_constants(model)

        side = (32 - size) // 2 + 1
        coordinates = (
            torch.arange(side, device=self.device, dtype=torch.float32) * 2.0
            + (size - 1) * 0.5
        ) / 31.0
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
        xx = xx.flatten()
        yy = yy.flatten()
        regions = torch.stack(
            (
                torch.ones_like(xx),
                ((xx < 0.5) & (yy < 0.5)).float(),
                ((xx >= 0.5) & (yy < 0.5)).float(),
                ((xx < 0.5) & (yy >= 0.5)).float(),
                ((xx >= 0.5) & (yy >= 0.5)).float(),
            )
        )
        model["regions"] = regions / regions.sum(1, keepdim=True).clamp_min(1.0)
        model["dimension"] = 5 * 2 * k * d
        return model

    def _fisher(self, images, model):
        z = self._projection(self._patches(images, model["size"]), model)
        q = self._responsibilities(z, model)
        weighted = q[:, None, :, :] * model["regions"][None, :, :, None]
        weighted = weighted.transpose(-1, -2)

        counts = weighted.sum(-1)[..., None]
        first_raw = torch.matmul(weighted, z[:, None, :, :])
        second_raw = torch.matmul(weighted, z.square()[:, None, :, :])
        mean = model["mean"][None, None, :, :]
        variance = model["variance"][None, None, :, :]
        prior = model["prior"][None, None, :, None]

        first = (first_raw - counts * mean) / (
            model["sigma"][None, None, :, :] * prior.sqrt()
        )
        second = (
            (second_raw - 2.0 * mean * first_raw + counts * mean.square())
            / variance
            - counts
        ) / (2.0 * prior).sqrt()

        fv = torch.cat((first, second), dim=-1)
        fv = fv.sign() * fv.abs().clamp_min(1e-12).sqrt()
        fv = fv.flatten(2)
        fv = fv / fv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fv[:, 0] *= math.sqrt(2.0)
        return fv.flatten(1) / math.sqrt(6.0)

    def _color(self, images):
        features = []
        for side in (2, 4, 8):
            cell = 32 // side
            grid = images.reshape(len(images), 3, side, cell, side, cell)
            mean = grid.mean((3, 5))
            std = grid.var((3, 5), unbiased=False).add_(1e-4).sqrt_()
            v = torch.cat(((mean - 0.5).flatten(1), std.flatten(1)), 1)
            v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-8)
            features.append(v)
        return torch.cat(features, 1) / math.sqrt(3.0)

    def _encode_tensor(self, images):
        representations = [self._fisher(images, model) for model in self.models]
        representations.append(self._color(images) * 0.4)
        features = torch.cat(representations, 1)
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _encode(self, images):
        x = self._images(images)
        original = self._encode_tensor(x)
        reflected = self._encode_tensor(x.flip(-1))
        features = (original + reflected) * 0.5
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _solve(self, gram, rhs, regularization):
        diagonal = gram.diagonal()
        diagonal.add_(regularization)
        factor, info = torch.linalg.cholesky_ex(gram)
        diagonal.sub_(regularization)
        if int(info.max().item()) != 0:
            raise RuntimeError("The regularized covariance was not positive definite.")
        weights = torch.cholesky_solve(rhs, factor)
        del factor
        return weights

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
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, 0.10 * total)
            torch.cuda.set_per_process_memory_fraction(
                min(0.85, (total - reserve) / total), self.device
            )
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.rng = np.random.default_rng(seed)
        self._cache.clear()

        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train).reshape(-1)
        if X_train.ndim != 4 or X_train.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(X_train) != len(y_train) or len(y_train) == 0:
            raise ValueError("Training images and labels must have matching nonzero lengths.")

        self.classes, encoded = np.unique(y_train, return_inverse=True)
        n = len(y_train)
        c = len(self.classes)
        if c == 1:
            self.weights = None
            return self

        sample_indices = self.rng.permutation(n)[:min(n, 2048)]
        sample = X_train[sample_indices].copy()
        sample[1::2] = sample[1::2, :, ::-1, :]
        self.models = [self._learn_model(sample, size) for size in (6, 10)]
        del sample

        dimension = sum(model["dimension"] for model in self.models) + 504
        features = torch.empty(
            (n, dimension), device=self.device, dtype=torch.float32
        )
        batch_size = 64
        for start in range(0, n, batch_size):
            features[start:start + batch_size] = self._encode(
                X_train[start:start + batch_size]
            )

        labels = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.zeros((n, c), device=self.device)
        targets.scatter_(1, labels[:, None], 1.0)

        validation_indices = []
        training_indices = []
        for label in range(c):
            indices = np.flatnonzero(encoded == label)
            self.rng.shuffle(indices)
            count = max(1, int(round(0.10 * len(indices)))) if len(indices) > 2 else 0
            validation_indices.extend(indices[:count].tolist())
            training_indices.extend(indices[count:].tolist())

        train_idx = torch.as_tensor(
            training_indices, device=self.device, dtype=torch.long
        )
        val_idx = torch.as_tensor(
            validation_indices, device=self.device, dtype=torch.long
        )

        gram = torch.zeros(
            (dimension, dimension), device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros((dimension, c), device=self.device)
        feature_sum = torch.zeros(dimension, device=self.device)
        target_sum = torch.zeros(c, device=self.device)

        for start in range(0, len(train_idx), 1024):
            idx = train_idx[start:start + 1024]
            f = features[idx]
            t = targets[idx]
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, t)
            feature_sum += f.sum(0)
            target_sum += t.sum(0)

        train_count = len(train_idx)
        mean_feature = feature_sum / train_count
        mean_target = target_sum / train_count
        gram.addmm_(
            mean_feature[:, None], mean_feature[None, :], alpha=-train_count
        )
        rhs.addmm_(
            mean_feature[:, None], mean_target[None, :], alpha=-train_count
        )

        best_regularization = max(self.ridge, 0.05)
        best_accuracy = -1.0
        best_loss = float("inf")
        if len(val_idx):
            validation_features = features[val_idx]
            validation_labels = labels[val_idx]
            candidates = [
                max(self.ridge, 0.05),
                max(self.ridge * 0.1, 0.05),
                max(self.ridge * 10.0, 0.5),
            ]
            candidates = list(dict.fromkeys(candidates))
            for regularization in candidates:
                if best_accuracy >= 0 and time.monotonic() - started > 3000:
                    break
                weights = self._solve(gram, rhs, regularization)
                bias = mean_target - mean_feature @ weights
                scores = validation_features @ weights + bias
                accuracy = float(
                    (scores.argmax(1) == validation_labels).float().mean().item()
                )
                loss = float(
                    (scores - targets[val_idx]).square().mean().item()
                )
                if accuracy > best_accuracy or (
                    accuracy == best_accuracy and loss < best_loss
                ):
                    best_accuracy = accuracy
                    best_loss = loss
                    best_regularization = regularization
                del weights, scores
            del validation_features

        gram.addmm_(
            mean_feature[:, None], mean_feature[None, :], alpha=train_count
        )
        rhs.addmm_(
            mean_feature[:, None], mean_target[None, :], alpha=train_count
        )
        for start in range(0, len(val_idx), 1024):
            idx = val_idx[start:start + 1024]
            f = features[idx]
            t = targets[idx]
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, t)
            feature_sum += f.sum(0)
            target_sum += t.sum(0)

        mean_feature = feature_sum / n
        mean_target = target_sum / n
        gram.addmm_(mean_feature[:, None], mean_feature[None, :], alpha=-n)
        rhs.addmm_(mean_feature[:, None], mean_target[None, :], alpha=-n)

        final_regularization = best_regularization * n / train_count
        self.weights = self._solve(gram, rhs, final_regularization).contiguous()
        self.bias = (mean_target - mean_feature @ self.weights).contiguous()
        self.selected_ridge_ = final_regularization
        self.validation_accuracy_ = best_accuracy
        del features, targets, gram, rhs
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        self.fit_seconds_ = time.monotonic() - started
        self.predict(X_train[:1])
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None, ...]
        if X.ndim != 4 or X.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(self.classes) == 1:
            return np.full(len(X), self.classes[0], dtype=self.classes.dtype)

        result = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            key = X[i].tobytes()
            cached = self._cache.get(key)
            if cached is not None:
                result[i] = cached
                self._cache.move_to_end(key)
                continue
            features = self._encode(X[i:i + 1])
            scores = features @ self.weights + self.bias
            label = self.classes[int(scores.argmax(1).item())]
            result[i] = label
            self._cache[key] = label
            if len(self._cache) > 512:
                self._cache.popitem(last=False)
        return result
