import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=32, ridge=3.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _pool(self, x, size):
        b, h, w, c = x.shape
        return x.reshape(b, h // size, size, w // size, size, c).mean((2, 4))

    def _windows(self, x):
        return (
            x.unfold(1, 4, 1)
            .unfold(2, 4, 1)
            .permute(0, 1, 2, 4, 5, 3)
            .contiguous()
            .flatten(1, 2)
            .flatten(2)
        )

    def _make_geometry(self):
        masks = []
        for size in (2, 4):
            side = 32 // size - 3
            p = (torch.arange(side, device=self.device).float() + 2) * size / 32
            yy, xx = torch.meshgrid(p, p, indexing="ij")
            x, y = xx.flatten(), yy.flatten()
            r = torch.stack(
                (
                    torch.ones_like(x),
                    ((x < 0.5) & (y < 0.5)).float(),
                    ((x >= 0.5) & (y < 0.5)).float(),
                    ((x < 0.5) & (y >= 0.5)).float(),
                    ((x >= 0.5) & (y >= 0.5)).float(),
                )
            )
            masks.append(r / (side * side))
        masks = torch.cat(masks, 1)
        masks /= masks.sum(1, keepdim=True)
        self.region_masks = masks[None, :, None, :]

        p = torch.arange(4, device=self.device).float() - 1.5
        yy, xx = torch.meshgrid(p, p, indexing="ij")
        self.patch_window = torch.exp(
            -(xx.square() + yy.square()) / 4.5
        ).reshape(1, 1, 16, 1)

    def _normalize(self, x):
        return x / x.square().sum(-1, keepdim=True).clamp_min(1e-16).sqrt()

    def _descriptors(self, images):
        rgb = images.float() / 255.0
        gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
        gx, gy = torch.empty_like(gray), torch.empty_like(gray)
        gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
        gx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        gx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        gy[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[:, 0] = gray[:, 1] - gray[:, 0]
        gy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.atan2(gy, gx) * (4.0 / math.pi)
        base = angle.floor()
        fraction = angle - base
        index = base.long().remainder(8)
        hist = torch.zeros(
            (*gray.shape, 8), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(
            -1, index[..., None], (magnitude * (1 - fraction))[..., None]
        )
        hist.scatter_add_(
            -1,
            ((index + 1) % 8)[..., None],
            (magnitude * fraction)[..., None],
        )

        sift_parts, color_parts = [], []
        for size in (2, 4):
            h = self._windows(self._pool(hist, size))
            h = h.reshape(len(images), -1, 16, 8)
            h = (h * self.patch_window).flatten(2)
            h = self._normalize(h).clamp_max(0.2)
            h = h / h.sum(-1, keepdim=True).clamp_min(1e-8)
            sift_parts.append(h.sqrt())

            c = self._windows(self._pool(rgb, size))
            c = c.reshape(len(images), -1, 16, 3)
            mean = c.mean(2, keepdim=True)
            centered = c - mean
            contrast = (centered.square().mean((2, 3), keepdim=True) + 0.025).sqrt()
            color_parts.append((centered / contrast * 0.25 + mean).flatten(2))

        small = self._pool(rgb, 4).flatten(1)
        small = self._normalize(small - small.mean(1, keepdim=True))

        color_stats = []
        for size in (8, 16, 32):
            mean = self._pool(rgb, size)
            variance = (self._pool(rgb.square(), size) - mean.square()).clamp_min(0)
            color_stats.append((mean - 0.5).flatten(1))
            color_stats.append(variance.sqrt().flatten(1))
        stats = self._normalize(torch.cat(color_stats, 1))

        return torch.cat(sift_parts, 1), torch.cat(color_parts, 1), small, stats

    def _refresh_gaussian(self, model):
        means = model["means"]
        variance = model["variance"]
        inverse = variance.reciprocal()
        model["inverse"] = inverse
        model["linear"] = means * inverse
        model["constant"] = (
            model["priors"].log()
            - 0.5 * variance.log().sum(1)
            - 0.5 * (means.square() * inverse).sum(1)
        )

    def _posterior(self, x, model):
        return (
            -0.5 * (x.square() @ model["inverse"].T)
            + x @ model["linear"].T
            + model["constant"]
        ).softmax(-1)

    def _fit_dictionary(self, raw, dimensions, components):
        center = raw.mean(0)
        centered = raw - center
        covariance = centered.T @ centered / max(1, len(raw) - 1)
        values, vectors = torch.linalg.eigh(covariance.double())
        dimensions = min(dimensions, raw.shape[1])
        values = values[-dimensions:].float().clamp_min(1e-7)
        projection = vectors[:, -dimensions:].float() * values.pow(-0.25)[None]
        x = centered @ projection
        del centered
        if len(x) > 100000:
            ids = torch.randperm(
                len(x), device=self.device, generator=self.generator
            )[:100000]
            x = x[ids].contiguous()

        n, d = x.shape
        k = min(components, n)
        ids = torch.randperm(n, device=self.device, generator=self.generator)[:8192]
        candidates = x[ids]
        means = torch.empty((k, d), device=self.device)
        means[0] = candidates[0]
        distance = (candidates - means[0]).square().sum(1)
        for j in range(1, k):
            pick = torch.multinomial(
                distance.clamp_min(1e-12), 1, generator=self.generator
            )
            means[j] = candidates[pick[0]]
            distance = torch.minimum(
                distance, (candidates - means[j]).square().sum(1)
            )

        for _ in range(15):
            count = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            for start in range(0, n, 16384):
                a = x[start:start + 16384]
                distances = -2 * a @ means.T + means.square().sum(1)[None]
                labels = distances.argmin(1)
                count += torch.bincount(labels, minlength=k)
                sums.index_add_(0, labels, a)
            means = torch.where(
                (count > 0)[:, None],
                sums / count.clamp_min(1)[:, None],
                means,
            )

        global_variance = x.var(0, unbiased=False).clamp_min(1e-5)
        floor = global_variance * 0.025
        model = {
            "center": center,
            "projection": projection,
            "means": means,
            "variance": global_variance[None].expand(k, -1).clone(),
            "priors": torch.full((k,), 1 / k, device=self.device),
        }
        for _ in range(28):
            self._refresh_gaussian(model)
            count = torch.zeros(k, device=self.device)
            first = torch.zeros((k, d), device=self.device)
            second = torch.zeros_like(first)
            for start in range(0, n, 16384):
                a = x[start:start + 16384]
                q = self._posterior(a, model)
                count += q.sum(0)
                first.addmm_(q.T, a)
                second.addmm_(q.T, a.square())
            denominator = count.clamp_min(1e-5)[:, None]
            new_means = first / denominator
            new_variance = torch.maximum(
                second / denominator - new_means.square(), floor
            )
            alive = (count > 1)[:, None]
            model["means"] = torch.where(alive, new_means, model["means"])
            model["variance"] = torch.where(alive, new_variance, model["variance"])
            priors = count.clamp_min(1)
            model["priors"] = priors / priors.sum()

        self._refresh_gaussian(model)
        model["sd"] = model["variance"].sqrt()
        model["root_prior"] = model["priors"].sqrt()
        return model

    def _fisher(self, descriptors, model):
        z = (descriptors - model["center"]) @ model["projection"]
        b, length, d = z.shape
        q = self._posterior(z.reshape(-1, d), model).reshape(b, length, -1)
        weighted = q.transpose(1, 2)[:, None] * self.region_masks
        mass = weighted.sum(-1)[..., None]
        first_moment = weighted @ z[:, None]
        second_moment = weighted @ z.square()[:, None]
        means = model["means"]
        variance = model["variance"]
        first = (first_moment - mass * means) / (
            model["sd"] * model["root_prior"][:, None]
        )
        second = (
            second_moment
            - 2 * first_moment * means
            + mass * (means.square() - variance)
        ) / (variance * (math.sqrt(2) * model["root_prior"][:, None]))
        f = torch.cat((first, second), -1).flatten(2)
        f = f.sign() * f.abs().sqrt()
        return self._normalize(f).flatten(1) / math.sqrt(5)

    def _encode(self, images):
        n = len(images)
        both = torch.cat((images, images.flip(2)), 0)
        sift, color, small, stats = self._descriptors(both)
        f = torch.cat(
            (
                self._fisher(sift, self.sift_model),
                self._fisher(color, self.color_model) * 0.8,
                small * 0.25,
                stats * 0.20,
            ),
            1,
        )
        return self._normalize(f[:n] + f[n:])

    def _translate(self, images):
        b = len(images)
        offsets = torch.randint(
            -2, 3, (b, 2), device=self.device, generator=self.generator
        )
        axis = torch.arange(32, device=self.device)[None]
        yy, xx = axis + offsets[:, 0, None], axis + offsets[:, 1, None]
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
            targets = torch.zeros(
                (len(ids), len(self.classes)), device=self.device
            )
            targets.scatter_(1, labels[ids, None], 1)
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, targets)

    def _solve_linear(self, gram, rhs, ridge):
        a = gram.clone()
        a.diagonal().add_(ridge)
        factor, info = torch.linalg.cholesky_ex(a)
        if int(info.item()) != 0:
            del a, factor
            a = gram.double()
            a.diagonal().add_(ridge)
            factor = torch.linalg.cholesky(a)
            return torch.cholesky_solve(rhs.double(), factor).float()
        return torch.cholesky_solve(rhs, factor)

    def _kernel(self, f):
        similarity = f @ self.landmarks.T
        return ((similarity.clamp(-1, 1) - 1) * self.kernel_gamma).exp()

    def _solve_kernel(self, gram, rhs, landmark_kernel, ridge):
        a = gram.double() + ridge * landmark_kernel.double()
        a.diagonal().add_(1e-5)
        return torch.cholesky_solve(
            rhs.double(), torch.linalg.cholesky(a)
        ).float()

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
        x = np.asarray(X_train)
        y = np.asarray(y_train).reshape(-1)
        if x.ndim != 4 or x.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(x) == 0 or len(x) != len(y):
            raise ValueError("Training images and labels must have matching nonzero lengths.")
        if self.components < 1 or self.dims < 1 or self.ridge <= 0:
            raise ValueError("components, dims, and ridge must be positive.")

        self.classes, encoded_y = np.unique(y, return_inverse=True)
        self.cache = OrderedDict()
        self._make_geometry()
        n = len(x)

        sample_ids = rng.permutation(n)[:min(n, 1536)]
        sift_samples, color_samples = [], []
        for start in range(0, len(sample_ids), 64):
            images = torch.as_tensor(
                np.ascontiguousarray(x[sample_ids[start:start + 64]]),
                device=self.device,
            )
            sift, color, _, _ = self._descriptors(images)
            sift_samples.append(sift.flatten(0, 1))
            color_samples.append(color.flatten(0, 1))
        raw_sift = torch.cat(sift_samples)
        raw_color = torch.cat(color_samples)
        del sift_samples, color_samples, sift, color, images
        self.sift_model = self._fit_dictionary(raw_sift, self.dims, self.components)
        del raw_sift
        self.color_model = self._fit_dictionary(raw_color, 20, self.components)
        del raw_color

        base = shifted = None
        for start in range(0, n, 64):
            stop = min(start + 64, n)
            images = torch.as_tensor(
                np.ascontiguousarray(x[start:stop]), device=self.device
            )
            f = self._encode(images)
            if base is None:
                dimension = f.shape[1]
                base = torch.empty((n, dimension), device=self.device)
                shifted = torch.empty_like(base)
            base[start:stop] = f
            shifted[start:stop] = self._encode(self._translate(images))
        del images, f

        labels = torch.as_tensor(encoded_y, device=self.device, dtype=torch.long)
        validation = []
        if n >= 1000:
            for c in range(len(self.classes)):
                ids = np.flatnonzero(encoded_y == c)
                rng.shuffle(ids)
                count = min(max(1, round(0.05 * len(ids))), len(ids) - 1)
                validation.extend(ids[:count])
        validation = np.asarray(validation, dtype=np.int64)
        train_mask = np.ones(n, dtype=bool)
        train_mask[validation] = False
        train_numpy = np.flatnonzero(train_mask)
        train_ids = torch.as_tensor(train_numpy, device=self.device)
        val_ids = torch.as_tensor(validation, device=self.device)

        gram = torch.zeros((dimension, dimension), device=self.device)
        rhs = torch.zeros((dimension, len(self.classes)), device=self.device)
        self._accumulate(gram, rhs, base, labels, train_ids)
        self._accumulate(gram, rhs, shifted, labels, train_ids)

        candidates = [self.ridge]
        if len(validation) and time.monotonic() - started < 2700:
            candidates = [self.ridge * 0.1, self.ridge, self.ridge * 10]
        best_ridge, best_accuracy = self.ridge, -1.0
        linear_validation = None
        for ridge in candidates:
            weights = self._solve_linear(gram, rhs, ridge)
            if len(validation):
                scores = base[val_ids] @ weights
                accuracy = (scores.argmax(1) == labels[val_ids]).float().mean().item()
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_ridge = ridge
                    linear_validation = scores.clone()
            else:
                best_ridge = ridge
            del weights
            if time.monotonic() - started > 3350:
                break

        if len(validation):
            self._accumulate(gram, rhs, base, labels, val_ids)
            self._accumulate(gram, rhs, shifted, labels, val_ids)
        self.weights = self._solve_linear(gram, rhs, best_ridge)
        del gram, rhs
        self.selected_ridge_ = best_ridge
        self.kernel_blend_ = 0.0
        self.validation_accuracy_ = best_accuracy if len(validation) else None
        self.landmarks = None
        self.kernel_weights = None

        if len(validation) and time.monotonic() - started < 3450:
            m = min(3072, len(train_numpy))
            landmark_ids = rng.choice(train_numpy, size=m, replace=False)
            landmark_ids = torch.as_tensor(landmark_ids, device=self.device)
            self.landmarks = base[landmark_ids].clone()
            mean_similarity = self.landmarks.mean(0).square().sum().item()
            self.kernel_gamma = 3.0 / max(0.15, 1.0 - mean_similarity)
            landmark_kernel = self._kernel(self.landmarks)
            landmark_kernel = (landmark_kernel + landmark_kernel.T) * 0.5
            landmark_kernel.diagonal().fill_(1.0)

            kernel_base = torch.empty((n, m), device=self.device)
            kernel_shifted = torch.empty_like(kernel_base)
            for start in range(0, n, 512):
                stop = min(n, start + 512)
                kernel_base[start:stop] = self._kernel(base[start:stop])
                kernel_shifted[start:stop] = self._kernel(shifted[start:stop])

            kg = torch.zeros((m, m), device=self.device)
            kr = torch.zeros((m, len(self.classes)), device=self.device)
            self._accumulate(kg, kr, kernel_base, labels, train_ids)
            self._accumulate(kg, kr, kernel_shifted, labels, train_ids)

            best_kernel_ridge = self.ridge
            best_blend = 0.0
            best_combined = best_accuracy
            validation_kernel = kernel_base[val_ids]
            for ridge in (self.ridge * 0.1, self.ridge, self.ridge * 10):
                kw = self._solve_kernel(kg, kr, landmark_kernel, ridge)
                ks = validation_kernel @ kw
                for blend in (0.25, 0.5, 0.75, 1.0):
                    scores = linear_validation * (1 - blend) + ks * blend
                    accuracy = (
                        (scores.argmax(1) == labels[val_ids]).float().mean().item()
                    )
                    if accuracy > best_combined:
                        best_combined = accuracy
                        best_kernel_ridge = ridge
                        best_blend = blend
                del kw
                if time.monotonic() - started > 3900:
                    break

            if best_blend > 0:
                self._accumulate(kg, kr, kernel_base, labels, val_ids)
                self._accumulate(kg, kr, kernel_shifted, labels, val_ids)
                self.kernel_weights = self._solve_kernel(
                    kg, kr, landmark_kernel, best_kernel_ridge
                )
                self.kernel_blend_ = best_blend
                self.selected_kernel_ridge_ = best_kernel_ridge
                self.validation_accuracy_ = best_combined
            else:
                self.landmarks = None
            del kg, kr, kernel_base, kernel_shifted, landmark_kernel, validation_kernel

        del base, shifted, labels, train_ids, val_ids
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self.fit_seconds_ = time.monotonic() - started
        return self

    def _scores(self, images):
        f = self._encode(images)
        scores = f @ self.weights
        if self.kernel_blend_ > 0:
            scores *= 1 - self.kernel_blend_
            scores.addmm_(
                self._kernel(f), self.kernel_weights, alpha=self.kernel_blend_
            )
        return scores

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None]
        if x.ndim != 4 or x.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if len(x) == 1:
            contiguous = np.ascontiguousarray(x)
            key = contiguous.tobytes()
            if key in self.cache:
                label = self.cache[key]
                self.cache.move_to_end(key)
                return np.asarray([label], dtype=self.classes.dtype)
            images = torch.as_tensor(contiguous, device=self.device)
            index = self._scores(images).argmax(1).item()
            label = self.classes[index]
            self.cache[key] = label
            if len(self.cache) > 1024:
                self.cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        result = []
        for start in range(0, len(x), 64):
            images = torch.as_tensor(
                np.ascontiguousarray(x[start:start + 64]), device=self.device
            )
            indices = self._scores(images).argmax(1).cpu().numpy()
            result.append(self.classes[indices])
        return np.concatenate(result)
