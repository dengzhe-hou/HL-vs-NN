import math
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
            regions = torch.stack(
                (
                    torch.ones_like(x),
                    ((x < 0.5) & (y < 0.5)).float(),
                    ((x >= 0.5) & (y < 0.5)).float(),
                    ((x < 0.5) & (y >= 0.5)).float(),
                    ((x >= 0.5) & (y >= 0.5)).float(),
                )
            )
            masks.append(regions / (side * side))
        self.region_masks = torch.cat(masks, 1)
        self.region_masks /= self.region_masks.sum(1, keepdim=True)
        p = torch.arange(4, device=self.device).float() - 1.5
        yy, xx = torch.meshgrid(p, p, indexing="ij")
        self.patch_window = torch.exp(
            -(xx.square() + yy.square()) / 4.5
        ).reshape(1, 1, 16, 1)

    def _normalize(self, x):
        return x / x.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)

    def _descriptors(self, images):
        rgb = images.float() * (1.0 / 255.0)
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
        angle = torch.atan2(gy, gx) * (4.0 / math.pi)
        base = angle.floor()
        fraction = angle - base
        index = base.long().remainder(8)
        hist = torch.zeros(
            (*gray.shape, 8), dtype=torch.float32, device=self.device
        )
        hist.scatter_add_(
            -1, index[..., None], (magnitude * (1 - fraction))[..., None]
        )
        hist.scatter_add_(
            -1, ((index + 1) % 8)[..., None], (magnitude * fraction)[..., None]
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
            contrast = (
                centered.square().mean((2, 3), keepdim=True) + 0.025
            ).sqrt()
            color_parts.append((centered / contrast * 0.25 + mean).flatten(2))

        small = self._pool(rgb, 4).flatten(1)
        small = self._normalize(small - small.mean(1, keepdim=True))

        bin_position = rgb * 7.0
        lower = bin_position.floor().long()
        fraction = bin_position - lower
        color_hist = torch.zeros(
            (*rgb.shape, 8), dtype=torch.float32, device=self.device
        )
        color_hist.scatter_add_(-1, lower[..., None], (1 - fraction)[..., None])
        color_hist.scatter_add_(
            -1, (lower + 1).clamp_max(7)[..., None], fraction[..., None]
        )
        color_hist = self._pool(color_hist.flatten(3), 8)
        color_hist = self._normalize(color_hist.flatten(1).sqrt())
        auxiliary = torch.cat((small * 0.25, color_hist * 0.35), 1)
        return torch.cat(sift_parts, 1), torch.cat(color_parts, 1), auxiliary

    def _project(self, x, model):
        return (x - model["center"]) @ model["projection"]

    def _refresh_gaussian(self, model):
        inverse = model["variances"].reciprocal()
        model["inverse"] = inverse
        model["linear"] = model["means"] * inverse
        model["constant"] = (
            model["priors"].log()
            - 0.5 * model["variances"].log().sum(1)
            - 0.5 * (model["means"].square() * inverse).sum(1)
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
        if len(x) > 110000:
            ids = torch.randperm(
                len(x), device=self.device, generator=self.generator
            )[:110000]
            x = x[ids].contiguous()
        del centered, covariance

        n, d = x.shape
        k = min(components, n)
        ids = torch.randperm(
            n, device=self.device, generator=self.generator
        )[:min(n, 12000)]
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
            for start in range(0, n, 16384):
                a = x[start:start + 16384]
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
        model = {
            "center": center,
            "projection": projection,
            "means": means,
            "variances": global_variance[None].expand(k, -1).clone(),
            "priors": torch.full((k,), 1.0 / k, device=self.device),
        }
        for _ in range(30):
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
        model["sd"] = model["variances"].sqrt()
        model["root_prior"] = model["priors"].sqrt()
        return model

    def _fisher(self, descriptors, model):
        z = self._project(descriptors, model)
        b, length, d = z.shape
        q = self._posterior(z.reshape(-1, d), model).reshape(b, length, -1)
        k = q.shape[-1]

        weighted = (
            q.transpose(1, 2)[:, None]
            * self.region_masks[None, :, None, :]
        ).reshape(b, 5 * k, length)
        mass = weighted.sum(-1).reshape(b, 5, k, 1)
        first_moment = torch.bmm(weighted, z).reshape(b, 5, k, d)
        second_moment = torch.bmm(weighted, z.square()).reshape(b, 5, k, d)
        means = model["means"][None, None]
        variance = model["variances"][None, None]
        root_prior = model["root_prior"][None, None, :, None]
        first = (first_moment - mass * means) / model["sd"][None, None]
        second = (
            second_moment
            - 2 * first_moment * means
            + mass * (means.square() - variance)
        ) / variance
        first = first / root_prior
        second = second / (math.sqrt(2) * root_prior)
        f = torch.cat((first, second), -1).flatten(2)
        f = f.sign() * f.abs().sqrt()
        return self._normalize(f).flatten(1) / math.sqrt(5)

    def _encode_once(self, images):
        sift, color, auxiliary = self._descriptors(images)
        a = self._fisher(sift, self.sift_model)
        b = self._fisher(color, self.color_model)
        return torch.cat((a, b * 0.8, auxiliary), 1)

    def _encode(self, images):
        count = len(images)
        both = torch.cat((images, images.flip(2)), 0)
        features = self._encode_once(both)
        return self._normalize(features[:count] + features[count:])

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

    def _accumulate(self, gram, rhs, sums, counts, features, labels, indices):
        for start in range(0, len(indices), 1024):
            ids = indices[start:start + 1024]
            f = features[ids].float()
            targets = torch.zeros(
                (len(ids), len(self.classes)), device=self.device
            )
            targets.scatter_(1, labels[ids, None], 1)
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, targets)
            sums.add_(f.sum(0).double())
            counts.add_(targets.sum(0).double())

    def _solve(self, gram, rhs, sums, counts, regularization):
        total = counts.sum()
        mean = sums / total
        target_mean = counts / total
        a = gram.double()
        a.addmm_(sums[:, None], sums[None, :], alpha=-1.0 / float(total))
        a.diagonal().add_(regularization)
        factor = torch.linalg.cholesky(a)
        del a
        centered_rhs = rhs.double() - sums[:, None] * target_mean[None]
        weights = torch.cholesky_solve(centered_rhs, factor).float()
        bias = (target_mean - mean @ weights.double()).float()
        return weights, bias

    def _scores(self, images):
        return self._encode(images) @ self.weights + self.bias

    def _capture_predictor(self):
        self.predict_graph = None
        if self.device.type != "cuda":
            return
        self.static_image = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self.static_image).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.static_prediction = self._scores(self.static_image).argmax(1)
        self.predict_graph = graph

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.88, self.device)
            torch.backends.cuda.matmul.allow_tf32 = False

        self.predict_graph = None
        self.cache = OrderedDict()
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        x_numpy = np.asarray(X_train)
        y = np.asarray(y_train).reshape(-1)
        if x_numpy.ndim != 4 or x_numpy.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(y) != len(x_numpy) or not len(y):
            raise ValueError("Training images and labels must have equal nonzero length.")
        self.classes, encoded_y = np.unique(y, return_inverse=True)
        n = len(y)
        self._make_geometry()

        sample_ids = rng.permutation(n)[:min(n, 2048)]
        sift_samples, color_samples = [], []
        for start in range(0, len(sample_ids), 64):
            ids = sample_ids[start:start + 64]
            images = torch.as_tensor(
                np.ascontiguousarray(x_numpy[ids]), device=self.device
            )
            sift, color, _ = self._descriptors(images)
            sift_samples.append(sift.reshape(-1, sift.shape[-1]))
            color_samples.append(color.reshape(-1, color.shape[-1]))
        raw_sift = torch.cat(sift_samples)
        raw_color = torch.cat(color_samples)
        del sift_samples, color_samples, sift, color, images
        self.sift_model = self._fit_dictionary(raw_sift, self.dims, self.components)
        del raw_sift
        self.color_model = self._fit_dictionary(
            raw_color, 20, max(16, self.components // 2)
        )
        del raw_color

        labels = torch.as_tensor(encoded_y, dtype=torch.long, device=self.device)
        base_features = None
        shifted_features = None
        for start in range(0, n, 64):
            stop = min(start + 64, n)
            images = torch.as_tensor(
                np.ascontiguousarray(x_numpy[start:stop]), device=self.device
            )
            f = self._encode(images)
            if base_features is None:
                dimension = f.shape[1]
                base_features = torch.empty(
                    (n, dimension), dtype=torch.float16, device=self.device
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
                    max(1, int(round(0.06 * len(ids)))), max(0, len(ids) - 1)
                )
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
        sums = torch.zeros(dimension, dtype=torch.float64, device=self.device)
        counts = torch.zeros(
            len(self.classes), dtype=torch.float64, device=self.device
        )

        self._accumulate(
            gram, rhs, sums, counts, base_features, labels, train_ids
        )
        self._accumulate(
            gram, rhs, sums, counts, shifted_features, labels, train_ids
        )

        best_regularization = self.ridge
        best_score = -1.0
        candidates = (
            [self.ridge * 0.1, self.ridge, self.ridge * 10]
            if len(validation) else [self.ridge]
        )
        for regularization in candidates:
            weights, bias = self._solve(
                gram, rhs, sums, counts, regularization
            )
            if len(validation):
                correct = 0
                for start in range(0, len(val_ids), 256):
                    ids = val_ids[start:start + 256]
                    scores = base_features[ids].float() @ weights + bias
                    correct += int((scores.argmax(1) == labels[ids]).sum().item())
                score = correct / len(validation)
                if score > best_score:
                    best_score = score
                    best_regularization = regularization
            del weights, bias

        if len(validation):
            self._accumulate(
                gram, rhs, sums, counts, base_features, labels, val_ids
            )
            self._accumulate(
                gram, rhs, sums, counts, shifted_features, labels, val_ids
            )

        del base_features, shifted_features, labels, train_ids, val_ids
        self.weights, self.bias = self._solve(
            gram, rhs, sums, counts, best_regularization
        )
        self.selected_ridge_ = best_regularization
        self.validation_accuracy_ = best_score if len(validation) else None
        del gram, rhs, sums, counts
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._capture_predictor()
        return self

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None]
        if x.ndim != 4 or x.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        result = np.empty(len(x), dtype=self.classes.dtype)
        for i in range(len(x)):
            image = np.ascontiguousarray(x[i:i + 1], dtype=np.uint8)
            key = image.tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
                continue
            if self.predict_graph is not None:
                self.static_image.copy_(torch.from_numpy(image))
                self.predict_graph.replay()
                index = int(self.static_prediction.item())
            else:
                images = torch.as_tensor(image, device=self.device)
                index = int(self._scores(images).argmax(1).item())
            label = self.classes[index]
            result[i] = label
            self.cache[key] = label
            if len(self.cache) > 12000:
                self.cache.popitem(last=False)
        return result
