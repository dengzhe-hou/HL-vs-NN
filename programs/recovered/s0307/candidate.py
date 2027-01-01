import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=32, ridge=3.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _pool(self, x, size):
        b, h, w, c = x.shape
        return x.reshape(b, h // size, size, w // size, size, c).mean((2, 4))

    def _windows(self, cells):
        w = cells.unfold(1, 4, 1).unfold(2, 4, 1)
        return w.permute(0, 1, 2, 4, 5, 3).contiguous().flatten(1, 2).flatten(2)

    def _descriptors(self, images):
        rgb = images.float().mul_(1.0 / 255.0)
        gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114

        gx = torch.empty_like(gray)
        gy = torch.empty_like(gray)
        gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.atan2(gy, gx).mul_(4.0 / math.pi)
        base = torch.floor(angle)
        fraction = angle - base
        index = base.long().remainder_(8)
        hist = torch.zeros(
            (*gray.shape, 8), dtype=torch.float32, device=self.device
        )
        hist.scatter_add_(-1, index[..., None], (magnitude * (1.0 - fraction))[..., None])
        hist.scatter_add_(
            -1, ((index + 1) % 8)[..., None], (magnitude * fraction)[..., None]
        )

        sift_parts = []
        color_parts = []
        for size in (2, 4):
            h = self._windows(self._pool(hist, size))
            h = h.reshape(len(images), -1, 16, 8)
            h = (h * self.patch_window).flatten(2)
            h = h / h.square().sum(-1, keepdim=True).sqrt().clamp_min_(1e-8)
            h = h.clamp_max_(0.2)
            h = h / h.sum(-1, keepdim=True).clamp_min_(1e-8)
            sift_parts.append(h.sqrt_())

            c = self._windows(self._pool(rgb, size))
            c = c.reshape(len(images), -1, 16, 3)
            mean = c.mean(2, keepdim=True)
            centered = c - mean
            contrast = centered.square().mean((2, 3), keepdim=True).add_(0.025).sqrt_()
            c = centered / contrast * 0.25 + mean
            color_parts.append(c.flatten(2))

        small = self._pool(rgb, 4).flatten(1)
        small = small - small.mean(1, keepdim=True)
        small = small / small.square().sum(1, keepdim=True).sqrt().clamp_min_(1e-6)
        return torch.cat(sift_parts, 1), torch.cat(color_parts, 1), small

    def _make_geometry(self):
        masks = []
        for size in (2, 4):
            side = 32 // size - 3
            p = (torch.arange(side, device=self.device).float() + 2.0) * size / 32.0
            yy, xx = torch.meshgrid(p, p, indexing="ij")
            x = xx.flatten()
            y = yy.flatten()
            regions = torch.stack(
                (
                    torch.ones_like(x),
                    ((x < 0.5) & (y < 0.5)).float(),
                    ((x >= 0.5) & (y < 0.5)).float(),
                    ((x < 0.5) & (y >= 0.5)).float(),
                    ((x >= 0.5) & (y >= 0.5)).float(),
                ),
                0,
            )
            masks.append(regions / float(side * side))
        self.region_masks = torch.cat(masks, 1)
        self.region_masks /= self.region_masks.sum(1, keepdim=True)

        p = torch.arange(4, device=self.device).float() - 1.5
        yy, xx = torch.meshgrid(p, p, indexing="ij")
        window = torch.exp(-(xx.square() + yy.square()) / 4.5)
        self.patch_window = window.reshape(1, 1, 16, 1)

    def _project(self, x, model):
        return (x - model["center"]) @ model["projection"]

    def _posterior(self, x, model):
        scores = (
            -0.5 * (x.square() @ model["inverse"].T)
            + x @ model["linear"].T
            + model["constant"]
        )
        return scores.softmax(-1)

    def _refresh_gaussian(self, model):
        means = model["means"]
        variances = model["variances"]
        inverse = variances.reciprocal()
        model["inverse"] = inverse
        model["linear"] = means * inverse
        model["constant"] = (
            model["priors"].log()
            - 0.5 * variances.log().sum(1)
            - 0.5 * (means.square() * inverse).sum(1)
        )

    def _fit_dictionary(self, raw, dimensions, components):
        center = raw.mean(0)
        centered = raw - center
        covariance = centered.T @ centered / max(1, len(raw) - 1)
        values, vectors = torch.linalg.eigh(covariance.double())
        dimensions = min(dimensions, raw.shape[1])
        values = values[-dimensions:].float().clamp_min_(1e-7)
        projection = vectors[:, -dimensions:].float() * values.pow(-0.25)[None]
        x = centered @ projection
        del centered

        if len(x) > 90000:
            indices = torch.randperm(len(x), device=self.device, generator=self.generator)[:90000]
            x = x[indices].contiguous()

        model = {"center": center, "projection": projection}
        n, d = x.shape
        k = min(components, n)
        initial = torch.randperm(n, device=self.device, generator=self.generator)[:min(n, 8192)]
        candidates = x[initial]
        means = torch.empty((k, d), device=self.device)
        means[0] = candidates[0]
        nearest = (candidates - means[0]).square().sum(1)
        for j in range(1, k):
            probabilities = nearest.clamp_min(1e-12)
            pick = torch.multinomial(probabilities, 1, generator=self.generator)
            means[j] = candidates[pick[0]]
            distance = (candidates - means[j]).square().sum(1)
            nearest = torch.minimum(nearest, distance)

        for _ in range(15):
            count = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            for start in range(0, n, 16384):
                a = x[start:start + 16384]
                distance = a.square().sum(1, keepdim=True) - 2.0 * a @ means.T
                distance += means.square().sum(1)[None]
                labels = distance.argmin(1)
                count += torch.bincount(labels, minlength=k)
                sums.index_add_(0, labels, a)
            updated = sums / count.clamp_min(1.0)[:, None]
            means = torch.where((count > 0)[:, None], updated, means)

        global_variance = x.var(0, unbiased=False).clamp_min_(1e-5)
        floor = global_variance * 0.025
        model["means"] = means
        model["variances"] = global_variance[None].expand(k, -1).clone()
        model["priors"] = torch.full((k,), 1.0 / k, device=self.device)

        for _ in range(25):
            self._refresh_gaussian(model)
            count = torch.zeros(k, device=self.device)
            first = torch.zeros((k, d), device=self.device)
            second = torch.zeros_like(first)
            for start in range(0, n, 16384):
                a = x[start:start + 16384]
                q = self._posterior(a, model)
                count += q.sum(0)
                first += q.T @ a
                second += q.T @ a.square()
            denominator = count.clamp_min(1e-5)[:, None]
            new_means = first / denominator
            new_variances = torch.maximum(second / denominator - new_means.square(), floor)
            alive = count > 1.0
            model["means"] = torch.where(alive[:, None], new_means, model["means"])
            model["variances"] = torch.where(
                alive[:, None], new_variances, model["variances"]
            )
            priors = count.clamp_min(1.0)
            model["priors"] = priors / priors.sum()

        self._refresh_gaussian(model)
        model["sd"] = model["variances"].sqrt()
        model["root_prior"] = model["priors"].sqrt()
        return model

    def _fisher(self, descriptors, model):
        z = self._project(descriptors, model)
        b, length, d = z.shape
        q = self._posterior(z.reshape(-1, d), model).reshape(b, length, -1)
        means = model["means"]
        variance = model["variances"]
        root_prior = model["root_prior"]
        encoded = []

        for mask in self.region_masks:
            weighted = q * mask[None, :, None]
            mass = weighted.sum(1)
            first_moment = weighted.transpose(1, 2) @ z
            second_moment = weighted.transpose(1, 2) @ z.square()

            first = (first_moment - mass[..., None] * means) / model["sd"]
            second = (
                second_moment
                - 2.0 * first_moment * means
                + mass[..., None] * (means.square() - variance)
            ) / variance

            first /= root_prior[None, :, None]
            second /= (math.sqrt(2.0) * root_prior)[None, :, None]
            f = torch.cat((first, second), -1).flatten(1)
            f = f.sign() * f.abs().sqrt()
            f /= f.square().sum(1, keepdim=True).sqrt().clamp_min_(1e-8)
            encoded.append(f)

        return torch.cat(encoded, 1) / math.sqrt(5.0)

    def _encode_once(self, images):
        sift, color, small = self._descriptors(images)
        a = self._fisher(sift, self.sift_model)
        b = self._fisher(color, self.color_model)
        return torch.cat((a, b * 0.8, small * 0.25), 1)

    def _encode(self, images):
        f = self._encode_once(images)
        f += self._encode_once(images.flip(2))
        f /= f.square().sum(1, keepdim=True).sqrt().clamp_min_(1e-8)
        return f

    def _translate(self, images):
        b = len(images)
        offsets = torch.randint(
            -2, 3, (b, 2), device=self.device, generator=self.generator
        )
        axis = torch.arange(32, device=self.device)[None]
        yy = axis + offsets[:, 0, None]
        xx = axis + offsets[:, 1, None]
        yy = torch.where(yy < 0, -yy, yy)
        xx = torch.where(xx < 0, -xx, xx)
        yy = torch.where(yy > 31, 62 - yy, yy)
        xx = torch.where(xx > 31, 62 - xx, xx)
        batch = torch.arange(b, device=self.device)[:, None, None]
        return images[batch, yy[:, :, None], xx[:, None, :]]

    def _accumulate(self, gram, rhs, features, labels, indices):
        for start in range(0, len(indices), 512):
            ids = indices[start:start + 512]
            f = features[ids]
            gram.addmm_(f.T, f)
            targets = torch.zeros(
                (len(ids), len(self.classes)), device=self.device
            )
            targets.scatter_(1, labels[ids, None], 1.0)
            rhs.addmm_(f.T, targets)

    def _solve(self, gram, rhs, regularization):
        a = gram.double()
        a.diagonal().add_(regularization)
        factor = torch.linalg.cholesky(a)
        return torch.cholesky_solve(rhs.double(), factor).float()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        y = np.asarray(y_train).reshape(-1)
        self.classes, encoded_y = np.unique(y, return_inverse=True)
        self.cache = OrderedDict()
        self._make_geometry()

        x_numpy = np.asarray(X_train)
        n = len(x_numpy)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if x_numpy.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")

        sample_ids = rng.permutation(n)[:min(n, 1536)]
        sift_samples = []
        color_samples = []
        for start in range(0, len(sample_ids), 96):
            ids = sample_ids[start:start + 96]
            images = torch.as_tensor(
                np.ascontiguousarray(x_numpy[ids]), device=self.device
            )
            sift, color, _ = self._descriptors(images)
            sift_samples.append(sift.reshape(-1, sift.shape[-1]))
            color_samples.append(color.reshape(-1, color.shape[-1]))

        raw_sift = torch.cat(sift_samples)
        raw_color = torch.cat(color_samples)
        del sift_samples, color_samples, sift, color, images
        self.sift_model = self._fit_dictionary(
            raw_sift, self.dims, self.components
        )
        del raw_sift
        self.color_model = self._fit_dictionary(
            raw_color, 20, self.components
        )
        del raw_color

        labels = torch.as_tensor(encoded_y, dtype=torch.long, device=self.device)
        base_features = None
        shifted_features = None
        for start in range(0, n, 96):
            stop = min(start + 96, n)
            images = torch.as_tensor(
                np.ascontiguousarray(x_numpy[start:stop]), device=self.device
            )
            f = self._encode(images)
            if base_features is None:
                dimension = f.shape[1]
                base_features = torch.empty(
                    (n, dimension), device=self.device, dtype=torch.float32
                )
                shifted_features = torch.empty_like(base_features)
            base_features[start:stop] = f
            shifted_features[start:stop] = self._encode(self._translate(images))
        del images, f

        validation = []
        if n >= 1000:
            for c in range(len(self.classes)):
                ids = np.flatnonzero(encoded_y == c)
                rng.shuffle(ids)
                count = min(max(1, int(round(0.05 * len(ids)))), max(0, len(ids) - 1))
                validation.extend(ids[:count].tolist())
        validation = np.asarray(validation, dtype=np.int64)
        train_mask = np.ones(n, dtype=bool)
        train_mask[validation] = False
        train_ids = torch.as_tensor(
            np.flatnonzero(train_mask), dtype=torch.long, device=self.device
        )
        val_ids = torch.as_tensor(validation, dtype=torch.long, device=self.device)

        gram = torch.zeros((dimension, dimension), device=self.device)
        rhs = torch.zeros((dimension, len(self.classes)), device=self.device)
        self._accumulate(gram, rhs, base_features, labels, train_ids)
        self._accumulate(gram, rhs, shifted_features, labels, train_ids)

        best_regularization = self.ridge
        best_score = -1.0
        candidates = [self.ridge]
        if len(validation) and time.monotonic() - started < 2700:
            candidates = [self.ridge * 0.1, self.ridge, self.ridge * 10.0]

        for regularization in candidates:
            weights = self._solve(gram, rhs, regularization)
            if len(validation):
                predictions = (base_features[val_ids] @ weights).argmax(1)
                score = (predictions == labels[val_ids]).float().mean().item()
                if score > best_score:
                    best_score = score
                    best_regularization = regularization
            else:
                best_regularization = regularization
            del weights
            if time.monotonic() - started > 3500:
                break

        if len(validation):
            self._accumulate(gram, rhs, base_features, labels, val_ids)
            self._accumulate(gram, rhs, shifted_features, labels, val_ids)

        self.weights = self._solve(gram, rhs, best_regularization)
        self.selected_ridge_ = best_regularization
        self.validation_accuracy_ = best_score if len(validation) else None
        del gram, rhs, base_features, shifted_features, labels, train_ids, val_ids
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None]
        if x.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if len(x) == 1:
            key = np.ascontiguousarray(x[0]).tobytes()
            if key in self.cache:
                label = self.cache[key]
                self.cache.move_to_end(key)
                return np.asarray([label], dtype=self.classes.dtype)

            images = torch.as_tensor(np.ascontiguousarray(x), device=self.device)
            index = int((self._encode(images) @ self.weights).argmax(1).item())
            label = self.classes[index]
            self.cache[key] = label
            if len(self.cache) > 512:
                self.cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        result = []
        for start in range(0, len(x), 96):
            images = torch.as_tensor(
                np.ascontiguousarray(x[start:start + 96]), device=self.device
            )
            indices = (self._encode(images) @ self.weights).argmax(1).cpu().numpy()
            result.append(self.classes[indices])
        return np.concatenate(result)
