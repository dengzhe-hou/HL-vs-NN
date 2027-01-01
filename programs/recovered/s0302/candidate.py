import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=64, dims=32, ridge=3.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _pool(self, x, size):
        b, h, w, c = x.shape
        return x.reshape(b, h // size, size, w // size, size, c).mean((2, 4))

    def _windows(self, x):
        x = x.unfold(1, 4, 1).unfold(2, 4, 1)
        return x.permute(0, 1, 2, 4, 5, 3).contiguous().flatten(1, 2).flatten(2)

    def _make_geometry(self):
        masks = []
        self.sides = (13, 5)
        for size, side in zip((2, 4), self.sides):
            p = (torch.arange(side, device=self.device).float() + 2) * size / 32
            yy, xx = torch.meshgrid(p, p, indexing="ij")
            x, y = xx.flatten(), yy.flatten()
            m = torch.stack((
                torch.ones_like(x),
                ((x < 0.5) & (y < 0.5)).float(),
                ((x >= 0.5) & (y < 0.5)).float(),
                ((x < 0.5) & (y >= 0.5)).float(),
                ((x >= 0.5) & (y >= 0.5)).float(),
            ))
            masks.append(m / (side * side))
        masks = torch.cat(masks, dim=1)
        self.region_masks = masks / masks.sum(1, keepdim=True)
        p = torch.arange(4, device=self.device).float() - 1.5
        yy, xx = torch.meshgrid(p, p, indexing="ij")
        self.patch_window = torch.exp(
            -(xx.square() + yy.square()) / 4.5
        ).reshape(1, 1, 16, 1)
        self.flip_bins = torch.tensor(
            [4, 3, 2, 1, 0, 7, 6, 5], device=self.device
        )

    def _descriptors(self, images):
        rgb = images.float() * (1.0 / 255.0)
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
        lower = angle.floor()
        fraction = angle - lower
        index = lower.long().remainder_(8)
        hist = torch.zeros(
            (*gray.shape, 8), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(
            -1, index[..., None], (magnitude * (1 - fraction))[..., None]
        )
        hist.scatter_add_(
            -1, ((index + 1) % 8)[..., None], (magnitude * fraction)[..., None]
        )

        sift, color = [], []
        for size in (2, 4):
            h = self._windows(self._pool(hist, size))
            h = h.reshape(len(images), -1, 16, 8)
            h = (h * self.patch_window).flatten(2)
            h = h / h.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
            h = h.clamp_max(0.2)
            h = h / h.sum(-1, keepdim=True).clamp_min(1e-8)
            sift.append(h.sqrt())

            c = self._windows(self._pool(rgb, size))
            c = c.reshape(len(images), -1, 16, 3)
            mean = c.mean(2, keepdim=True)
            centered = c - mean
            contrast = (
                centered.square().mean((2, 3), keepdim=True) + 0.025
            ).sqrt()
            color.append((centered / contrast * 0.25 + mean).flatten(2))

        small = self._pool(rgb, 4).flatten(1)
        small = small - small.mean(1, keepdim=True)
        small = small / small.square().sum(1, keepdim=True).sqrt().clamp_min(1e-8)
        return torch.cat(sift, 1), torch.cat(color, 1), small

    def _reflect_descriptors(self, sift, color, small):
        b = len(sift)
        reflected_sift, reflected_color = [], []
        offset = 0
        for side in self.sides:
            length = side * side
            h = sift[:, offset:offset + length].reshape(b, side, side, 4, 4, 8)
            h = h.flip((2, 4)).index_select(-1, self.flip_bins)
            reflected_sift.append(h.reshape(b, length, 128))
            c = color[:, offset:offset + length].reshape(b, side, side, 4, 4, 3)
            reflected_color.append(c.flip((2, 4)).reshape(b, length, 48))
            offset += length
        reflected_small = small.reshape(b, 8, 8, 3).flip(2).reshape(b, -1)
        return (
            torch.cat(reflected_sift, 1),
            torch.cat(reflected_color, 1),
            reflected_small,
        )

    def _project(self, x, model):
        return (x - model["center"]) @ model["projection"]

    def _refresh_gaussian(self, model):
        means, variances = model["means"], model["variances"]
        inverse = variances.reciprocal()
        model["inverse"] = inverse
        model["linear"] = means * inverse
        model["constant"] = (
            model["priors"].log()
            - 0.5 * variances.log().sum(1)
            - 0.5 * (means.square() * inverse).sum(1)
        )

    def _posterior(self, x, model):
        scores = (
            -0.5 * (x.square() @ model["inverse"].T)
            + x @ model["linear"].T
            + model["constant"]
        )
        return scores.softmax(-1)

    def _fit_dictionary(self, raw, dimensions, components):
        center = raw.mean(0)
        centered = raw - center
        covariance = centered.T @ centered / max(1, len(raw) - 1)
        values, vectors = torch.linalg.eigh(covariance.double())
        dimensions = min(int(dimensions), raw.shape[1])
        values = values[-dimensions:].float().clamp_min(1e-7)
        projection = vectors[:, -dimensions:].float() * values.pow(-0.25)[None]
        x = centered @ projection
        del centered

        if len(x) > 120000:
            ids = torch.randperm(
                len(x), device=self.device, generator=self.generator
            )[:120000]
            x = x[ids].contiguous()

        model = {"center": center, "projection": projection}
        n, d = x.shape
        k = min(int(components), n)
        ids = torch.randperm(
            n, device=self.device, generator=self.generator
        )[:min(n, 16384)]
        candidates = x[ids]
        means = torch.empty((k, d), device=self.device)
        means[0] = candidates[0]
        nearest = (candidates - means[0]).square().sum(1)
        for j in range(1, k):
            pick = torch.multinomial(
                nearest.clamp_min(1e-12), 1, generator=self.generator
            )
            means[j] = candidates[pick[0]]
            nearest = torch.minimum(
                nearest, (candidates - means[j]).square().sum(1)
            )

        for _ in range(18):
            count = torch.zeros(k, device=self.device)
            sums = torch.zeros((k, d), device=self.device)
            for start in range(0, n, 8192):
                a = x[start:start + 8192]
                distance = (
                    a.square().sum(1, keepdim=True)
                    - 2 * a @ means.T
                    + means.square().sum(1)[None]
                )
                labels = distance.argmin(1)
                count += torch.bincount(labels, minlength=k)
                sums.index_add_(0, labels, a)
            means = torch.where(
                (count > 0)[:, None],
                sums / count.clamp_min(1)[:, None],
                means,
            )

        global_variance = x.var(0, unbiased=False).clamp_min(1e-5)
        floor = global_variance * 0.025
        model["means"] = means
        model["variances"] = global_variance[None].expand(k, -1).clone()
        model["priors"] = torch.full((k,), 1.0 / k, device=self.device)

        for _ in range(30):
            self._refresh_gaussian(model)
            count = torch.zeros(k, device=self.device)
            first = torch.zeros((k, d), device=self.device)
            second = torch.zeros_like(first)
            for start in range(0, n, 8192):
                a = x[start:start + 8192]
                q = self._posterior(a, model)
                count += q.sum(0)
                first.addmm_(q.T, a)
                second.addmm_(q.T, a.square())

            denominator = count.clamp_min(1e-5)[:, None]
            new_means = first / denominator
            new_variances = torch.maximum(
                second / denominator - new_means.square(), floor
            )
            alive = (count > 1)[:, None]
            model["means"] = torch.where(alive, new_means, model["means"])
            model["variances"] = torch.where(
                alive, new_variances, model["variances"]
            )
            priors = count.clamp_min(1)
            model["priors"] = priors / priors.sum()

        self._refresh_gaussian(model)
        model["first_scale"] = (
            model["variances"].sqrt() * model["priors"].sqrt()[:, None]
        ).reciprocal()
        model["second_scale"] = (
            math.sqrt(2) * model["variances"] * model["priors"].sqrt()[:, None]
        ).reciprocal()
        return model

    def _fisher(self, descriptors, model):
        z = self._project(descriptors, model)
        b, length, d = z.shape
        q = self._posterior(z.reshape(-1, d), model).reshape(b, length, -1)
        weighted = (
            q.transpose(1, 2)[:, None]
            * self.region_masks[None, :, None, :]
        )
        mass = weighted.sum(-1)[..., None]
        first_moment = torch.matmul(weighted, z[:, None])
        second_moment = torch.matmul(weighted, z.square()[:, None])
        means = model["means"][None, None]
        variance = model["variances"][None, None]

        first = (
            first_moment - mass * means
        ) * model["first_scale"][None, None]
        second = (
            second_moment
            - 2 * first_moment * means
            + mass * (means.square() - variance)
        ) * model["second_scale"][None, None]

        f = torch.cat((first, second), dim=-1).flatten(2)
        f = f.sign() * f.abs().sqrt()
        f = f / f.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
        return f.flatten(1) / math.sqrt(5)

    def _encode(self, images):
        b = len(images)
        sift, color, small = self._descriptors(images)
        fs, fc, fm = self._reflect_descriptors(sift, color, small)
        a = self._fisher(torch.cat((sift, fs), 0), self.sift_model)
        c = self._fisher(torch.cat((color, fc), 0), self.color_model)
        f = torch.cat((
            a[:b] + a[b:],
            (c[:b] + c[b:]) * 0.8,
            (small + fm) * 0.25,
        ), 1)
        return f / f.square().sum(1, keepdim=True).sqrt().clamp_min(1e-8)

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

    def _accumulate(self, gram, rhs, feature_sum, target_sum, features, labels, ids):
        for start in range(0, len(ids), 384):
            batch_ids = ids[start:start + 384]
            f = features[batch_ids].float()
            targets = torch.zeros(
                (len(batch_ids), len(self.classes)), device=self.device
            )
            targets.scatter_(1, labels[batch_ids, None], 1)
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, targets)
            feature_sum += f.sum(0)
            target_sum += targets.sum(0)

    def _solve(self, gram, rhs, feature_sum, target_sum, count, regularization):
        mean_f = feature_sum / count
        mean_y = target_sum / count
        a = gram.clone()
        a.addr_(feature_sum, feature_sum, alpha=-1.0 / count)
        a.diagonal().add_(regularization)
        centered_rhs = rhs - feature_sum[:, None] * mean_y[None]
        factor, info = torch.linalg.cholesky_ex(a)
        if int(info.item()) != 0:
            del factor
            a.diagonal().add_(max(0.01, regularization * 0.01))
            factor = torch.linalg.cholesky(a)
        del a
        weights = torch.cholesky_solve(centered_rhs, factor)
        bias = mean_y - mean_f @ weights
        return weights, bias

    def _scores(self, images):
        return self._encode(images) @ self.weights + self.bias

    def _prepare_single_inference(self):
        self._graph = None
        if self.device.type != "cuda":
            return
        self._single_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        warmup = torch.cuda.Stream(device=self.device)
        warmup.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(warmup):
            for _ in range(3):
                self._scores(self._single_input).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(warmup)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._single_output = self._scores(self._single_input).argmax(1)
        self._graph = graph
        self._graph.replay()
        torch.cuda.synchronize(self.device)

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
            reserve = max(4 * 1024 ** 3, int(0.1 * total))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cuda.matmul.allow_tf32 = False

        self._graph = None
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        x = np.asarray(X_train)
        y = np.asarray(y_train).reshape(-1)
        if x.ndim != 4 or x.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")
        if len(x) == 0 or len(x) != len(y):
            raise ValueError("Training images and labels must have equal nonzero lengths.")
        if x.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")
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
            sift, color, small = self._descriptors(images)
            fs, fc, _ = self._reflect_descriptors(sift, color, small)
            sift = torch.cat((sift, fs), 1)
            color = torch.cat((color, fc), 1)
            length = sift.shape[1]
            # Sample patches uniformly from both orientations without retaining
            # the complete descriptor population.
            ids = torch.randperm(
                len(images) * length, device=self.device, generator=self.generator
            )[:min(8192, len(images) * length)]
            sift_samples.append(sift.reshape(-1, 128)[ids])
            color_samples.append(color.reshape(-1, 48)[ids])
        del images, sift, color, small, fs, fc

        raw = torch.cat(sift_samples)
        del sift_samples
        self.sift_model = self._fit_dictionary(raw, self.dims, self.components)
        del raw
        raw = torch.cat(color_samples)
        del color_samples
        self.color_model = self._fit_dictionary(
            raw, 24, max(16, self.components // 2)
        )
        del raw

        labels = torch.as_tensor(encoded_y, dtype=torch.long, device=self.device)
        base_features = None
        shifted_features = None
        storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        for start in range(0, n, 64):
            stop = min(start + 64, n)
            images = torch.as_tensor(
                np.ascontiguousarray(x[start:stop]), device=self.device
            )
            f = self._encode(images)
            if base_features is None:
                dimension = f.shape[1]
                base_features = torch.empty(
                    (n, dimension), device=self.device, dtype=storage_dtype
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
                count = min(
                    max(1, int(round(0.05 * len(ids)))),
                    max(0, len(ids) - 1),
                )
                validation.extend(ids[:count])
        validation = np.asarray(validation, dtype=np.int64)
        train_mask = np.ones(n, dtype=bool)
        train_mask[validation] = False
        train_ids = torch.as_tensor(
            np.flatnonzero(train_mask), device=self.device, dtype=torch.long
        )
        val_ids = torch.as_tensor(validation, device=self.device, dtype=torch.long)

        gram = torch.zeros((dimension, dimension), device=self.device)
        rhs = torch.zeros((dimension, len(self.classes)), device=self.device)
        feature_sum = torch.zeros(dimension, device=self.device)
        target_sum = torch.zeros(len(self.classes), device=self.device)
        for features in (base_features, shifted_features):
            self._accumulate(
                gram, rhs, feature_sum, target_sum, features, labels, train_ids
            )
        training_count = 2 * len(train_ids)

        candidates = [self.ridge]
        if len(validation) and time.monotonic() - started < 2800:
            candidates = [self.ridge, self.ridge * 0.25, self.ridge * 4]
        best_regularization = self.ridge
        best_accuracy = -1.0
        for regularization in candidates:
            weights, bias = self._solve(
                gram, rhs, feature_sum, target_sum,
                training_count, regularization,
            )
            if len(validation):
                correct = 0
                for start in range(0, len(val_ids), 256):
                    ids = val_ids[start:start + 256]
                    scores = base_features[ids].float() @ weights + bias
                    correct += int((scores.argmax(1) == labels[ids]).sum().item())
                accuracy = correct / len(validation)
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_regularization = regularization
            del weights, bias
            if time.monotonic() - started > 3450:
                break

        if len(validation):
            for features in (base_features, shifted_features):
                self._accumulate(
                    gram, rhs, feature_sum, target_sum,
                    features, labels, val_ids,
                )
        del base_features, shifted_features, features, labels, train_ids, val_ids

        self.weights, self.bias = self._solve(
            gram, rhs, feature_sum, target_sum, 2 * n, best_regularization
        )
        self.selected_ridge_ = best_regularization
        self.validation_accuracy_ = best_accuracy if len(validation) else None
        del gram, rhs, feature_sum, target_sum
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._prepare_single_inference()
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None]
        if x.ndim != 4 or x.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")
        if x.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if len(x) == 1:
            contiguous = np.ascontiguousarray(x)
            key = contiguous.tobytes()
            if key in self.cache:
                label = self.cache[key]
                self.cache.move_to_end(key)
                return np.asarray([label], dtype=self.classes.dtype)
            if self._graph is not None:
                self._single_input.copy_(torch.from_numpy(contiguous))
                self._graph.replay()
                index = int(self._single_output.item())
            else:
                images = torch.as_tensor(contiguous, device=self.device)
                index = int(self._scores(images).argmax(1).item())
            label = self.classes[index]
            self.cache[key] = label
            if len(self.cache) > 4096:
                self.cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        output = np.empty(len(x), dtype=self.classes.dtype)
        for start in range(0, len(x), 64):
            stop = min(start + 64, len(x))
            images = torch.as_tensor(
                np.ascontiguousarray(x[start:stop]), device=self.device
            )
            indices = self._scores(images).argmax(1).cpu().numpy()
            output[start:stop] = self.classes[indices]
        return output
