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

    def _geometry(self):
        masks = []
        for size in (2, 4):
            side = 32 // size - 3
            centers = (torch.arange(side, device=self.device).float() + 2) * size / 32
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            xx, yy = xx.flatten(), yy.flatten()
            masks.append(torch.stack((
                torch.ones_like(xx),
                ((xx < 0.5) & (yy < 0.5)).float(),
                ((xx >= 0.5) & (yy < 0.5)).float(),
                ((xx < 0.5) & (yy >= 0.5)).float(),
                ((xx >= 0.5) & (yy >= 0.5)).float(),
            )) / (side * side))
        self.masks = torch.cat(masks, dim=1)
        self.masks /= self.masks.sum(1, keepdim=True)
        p = torch.arange(4, device=self.device).float() - 1.5
        yy, xx = torch.meshgrid(p, p, indexing="ij")
        self.window = torch.exp(-(xx.square() + yy.square()) / 4.5).reshape(1, 1, 16, 1)

    def _descriptors(self, images):
        rgb = images.float() / 255.0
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
        hist = torch.zeros((*gray.shape, 8), device=self.device)
        hist.scatter_add_(-1, index[..., None], (magnitude * (1 - fraction))[..., None])
        hist.scatter_add_(-1, ((index + 1) % 8)[..., None], (magnitude * fraction)[..., None])

        # Spatial interpolation makes cell boundaries less sensitive to translation.
        horizontal = hist * 0.5
        horizontal[:, :, 1:] += hist[:, :, :-1] * 0.25
        horizontal[:, :, :-1] += hist[:, :, 1:] * 0.25
        horizontal[:, :, 0] += hist[:, :, 0] * 0.25
        horizontal[:, :, -1] += hist[:, :, -1] * 0.25
        smooth = horizontal * 0.5
        smooth[:, 1:] += horizontal[:, :-1] * 0.25
        smooth[:, :-1] += horizontal[:, 1:] * 0.25
        smooth[:, 0] += horizontal[:, 0] * 0.25
        smooth[:, -1] += horizontal[:, -1] * 0.25

        sift_parts, color_parts = [], []
        for size in (2, 4):
            h = self._windows(self._pool(smooth, size))
            h = (h.reshape(len(images), -1, 16, 8) * self.window).flatten(2)
            h /= h.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-8)
            h = h.clamp_max(0.2)
            h /= h.sum(-1, keepdim=True).clamp_min(1e-8)
            sift_parts.append(h.sqrt())

            c = self._windows(self._pool(rgb, size)).reshape(len(images), -1, 16, 3)
            mean = c.mean(2, keepdim=True)
            centered = c - mean
            contrast = (centered.square().mean((2, 3), keepdim=True) + 0.025).sqrt()
            color_parts.append((centered / contrast * 0.25 + mean).flatten(2))

        small = self._pool(rgb, 4).flatten(1)
        small = small - small.mean(1, keepdim=True)
        small /= small.square().sum(1, keepdim=True).sqrt().clamp_min(1e-8)
        color_mean = rgb.mean((1, 2)) - 0.5
        small = torch.cat((small, color_mean * 0.5), dim=1)
        return torch.cat(sift_parts, dim=1), torch.cat(color_parts, dim=1), small

    def _refresh(self, model):
        means, variance = model["means"], model["variance"]
        inverse = variance.reciprocal()
        model["inverse"] = inverse
        model["linear"] = means * inverse
        model["constant"] = (
            model["prior"].log()
            - 0.5 * variance.log().sum(1)
            - 0.5 * (means.square() * inverse).sum(1)
        )

    def _posterior(self, x, model):
        return (
            -0.5 * (x.square() @ model["inverse"].T)
            + x @ model["linear"].T
            + model["constant"]
        ).softmax(-1)

    def _dictionary(self, raw, dimensions, components):
        center = raw.mean(0)
        centered = raw - center
        covariance = centered.T @ centered / max(1, len(raw) - 1)
        values, vectors = torch.linalg.eigh(covariance.double())
        dimensions = min(dimensions, raw.shape[1])
        values = values[-dimensions:].float().clamp_min(1e-7)
        projection = vectors[:, -dimensions:].float() * values.pow(-0.25)[None]
        x = centered @ projection
        if len(x) > 100000:
            indices = torch.randperm(len(x), generator=self.generator, device=self.device)[:100000]
            x = x[indices].contiguous()
        del centered
        n, d = x.shape
        k = min(components, n)
        model = {"center": center, "projection": projection}
        ids = torch.randperm(n, generator=self.generator, device=self.device)[:min(n, 12000)]
        candidates = x[ids]
        means = torch.empty((k, d), device=self.device)
        means[0] = candidates[0]
        nearest = (candidates - means[0]).square().sum(1)
        for j in range(1, k):
            pick = torch.multinomial(nearest.clamp_min(1e-12), 1, generator=self.generator)
            means[j] = candidates[pick[0]]
            nearest = torch.minimum(nearest, (candidates - means[j]).square().sum(1))

        for _ in range(18):
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(means)
            for start in range(0, n, 16384):
                a = x[start:start + 16384]
                distance = a.square().sum(1, keepdim=True) - 2 * a @ means.T
                distance += means.square().sum(1)[None]
                labels = distance.argmin(1)
                counts += torch.bincount(labels, minlength=k)
                sums.index_add_(0, labels, a)
            means = torch.where(
                (counts > 0)[:, None], sums / counts.clamp_min(1)[:, None], means
            )

        global_variance = x.var(0, unbiased=False).clamp_min(1e-5)
        floor = global_variance * 0.02
        model["means"] = means
        model["variance"] = global_variance[None].expand(k, -1).clone()
        model["prior"] = torch.full((k,), 1.0 / k, device=self.device)

        for _ in range(30):
            self._refresh(model)
            counts = torch.zeros(k, device=self.device)
            first = torch.zeros((k, d), device=self.device)
            second = torch.zeros_like(first)
            for start in range(0, n, 16384):
                a = x[start:start + 16384]
                q = self._posterior(a, model)
                counts += q.sum(0)
                first += q.T @ a
                second += q.T @ a.square()
            denominator = counts.clamp_min(1e-5)[:, None]
            new_means = first / denominator
            new_variance = torch.maximum(second / denominator - new_means.square(), floor)
            alive = (counts > 1)[:, None]
            model["means"] = torch.where(alive, new_means, model["means"])
            model["variance"] = torch.where(alive, new_variance, model["variance"])
            prior = counts.clamp_min(1)
            model["prior"] = prior / prior.sum()

        self._refresh(model)
        model["first_scale"] = (
            model["variance"].sqrt() * model["prior"].sqrt()[:, None]
        ).reciprocal()
        model["second_scale"] = (
            model["variance"] * (2 * model["prior"]).sqrt()[:, None]
        ).reciprocal()
        model["mean_square_minus_var"] = model["means"].square() - model["variance"]
        return model

    def _fisher(self, raw, model):
        z = (raw - model["center"]) @ model["projection"]
        b, length, d = z.shape
        q = self._posterior(z.reshape(-1, d), model).reshape(b, length, -1)
        z2 = z.square()
        means = model["means"]
        result = []
        for mask in self.masks:
            weighted = q * mask[None, :, None]
            mass = weighted.sum(1)[..., None]
            first_moment = weighted.transpose(1, 2) @ z
            second_moment = weighted.transpose(1, 2) @ z2
            first = (first_moment - mass * means) * model["first_scale"]
            second = (
                second_moment - 2 * first_moment * means
                + mass * model["mean_square_minus_var"]
            ) * model["second_scale"]
            f = torch.cat((first, second), dim=-1).flatten(1)
            f = f.sign() * f.abs().sqrt()
            f /= f.square().sum(1, keepdim=True).sqrt().clamp_min(1e-8)
            result.append(f)
        return torch.cat(result, dim=1) / math.sqrt(5)

    def _encode_once(self, images):
        sift, color, small = self._descriptors(images)
        return torch.cat((
            self._fisher(sift, self.sift_model),
            self._fisher(color, self.color_model) * 0.8,
            small * 0.25,
        ), dim=1)

    def _encode(self, images):
        b = len(images)
        features = self._encode_once(torch.cat((images, images.flip(2)), dim=0))
        features = features[:b] + features[b:]
        return features / features.square().sum(1, keepdim=True).sqrt().clamp_min(1e-8)

    def _translate(self, images):
        b = len(images)
        offsets = torch.randint(-2, 3, (b, 2), device=self.device, generator=self.generator)
        axis = torch.arange(32, device=self.device)[None]
        yy, xx = axis + offsets[:, 0, None], axis + offsets[:, 1, None]
        yy, xx = yy.abs(), xx.abs()
        yy = torch.where(yy > 31, 62 - yy, yy)
        xx = torch.where(xx > 31, 62 - xx, xx)
        batch = torch.arange(b, device=self.device)[:, None, None]
        return images[batch, yy[:, :, None], xx[:, None, :]]

    def _accumulate(self, gram, rhs, feature_sum, features, labels, indices):
        for start in range(0, len(indices), 512):
            ids = indices[start:start + 512]
            f = features[ids].float()
            gram.addmm_(f.T, f)
            targets = torch.zeros((len(ids), len(self.classes)), device=self.device)
            targets.scatter_(1, labels[ids, None], 1)
            rhs.addmm_(f.T, targets)
            feature_sum += f.sum(0)

    def _solve(self, gram, rhs, feature_sum, target_sum, count, regularization):
        # Centering supplies an unpenalized intercept without an extra feature.
        mean_x = feature_sum.double() / count
        mean_y = target_sum.double() / count
        a = gram.double()
        a.addmm_(mean_x[:, None], mean_x[None], beta=1, alpha=-float(count))
        a.diagonal().add_(regularization)
        b = rhs.double() - mean_x[:, None] * target_sum.double()[None]
        factor = torch.linalg.cholesky(a)
        weights = torch.cholesky_solve(b, factor)
        bias = mean_y - mean_x @ weights
        return weights.float(), bias.float()

    def _prepare_single_inference(self):
        self._graph = None
        if self.device.type != "cuda":
            return
        self._single_input = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
        current = torch.cuda.current_stream(self.device)
        warmup = torch.cuda.Stream(device=self.device)
        warmup.wait_stream(current)
        with torch.cuda.stream(warmup):
            for _ in range(3):
                self._single_scores = self._encode(self._single_input) @ self.weights + self.bias
        current.wait_stream(warmup)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._single_scores = self._encode(self._single_input) @ self.weights + self.bias
            self._single_index = self._single_scores.argmax(1)
        self._graph = graph

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() else torch.device("cpu")
        )
        if self.device.type == "cuda":
            properties = torch.cuda.get_device_properties(self.device)
            total = properties.total_memory
            reserve = max(4 * 1024 ** 3, int(0.1 * total))
            torch.cuda.set_per_process_memory_fraction((total - reserve) / total, self.device)
            torch.backends.cuda.matmul.allow_tf32 = False

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        x = np.asarray(X_train)
        y = np.asarray(y_train).reshape(-1)
        if x.ndim != 4 or x.shape[1:] != (32, 32, 3):
            raise ValueError("Expected uint8 NHWC images with shape (N, 32, 32, 3).")
        if len(x) == 0 or len(x) != len(y):
            raise ValueError("Training images and labels must have equal nonzero length.")
        if x.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")
        if self.components < 1 or self.dims < 1 or self.ridge <= 0:
            raise ValueError("components, dims and ridge must be positive.")

        self.classes, encoded_y = np.unique(y, return_inverse=True)
        self.cache = OrderedDict()
        self._graph = None
        self._geometry()
        n = len(x)

        sample_ids = rng.permutation(n)[:min(n, 2048)]
        sift_samples, color_samples = [], []
        for start in range(0, len(sample_ids), 64):
            images = torch.as_tensor(np.ascontiguousarray(x[sample_ids[start:start + 64]]),
                                     device=self.device)
            sift, color, _ = self._descriptors(images)
            sift_samples.append(sift.flatten(0, 1))
            color_samples.append(color.flatten(0, 1))
        raw_sift = torch.cat(sift_samples)
        raw_color = torch.cat(color_samples)
        del sift_samples, color_samples, sift, color, images
        self.sift_model = self._dictionary(raw_sift, self.dims, self.components)
        del raw_sift
        self.color_model = self._dictionary(raw_color, 24, min(32, self.components))
        del raw_color

        validation = []
        if n >= 1000:
            for c in range(len(self.classes)):
                ids = np.flatnonzero(encoded_y == c)
                rng.shuffle(ids)
                count = min(max(1, int(round(0.075 * len(ids)))), max(0, len(ids) - 1))
                validation.extend(ids[:count])
        validation = np.asarray(validation, dtype=np.int64)
        training_mask = np.ones(n, dtype=bool)
        training_mask[validation] = False
        train_ids = torch.as_tensor(np.flatnonzero(training_mask), device=self.device)
        val_ids = torch.as_tensor(validation, device=self.device)
        labels = torch.as_tensor(encoded_y, dtype=torch.long, device=self.device)

        base_features = shifted_features = None
        for start in range(0, n, 64):
            stop = min(start + 64, n)
            images = torch.as_tensor(np.ascontiguousarray(x[start:stop]), device=self.device)
            f = self._encode(images)
            if base_features is None:
                dimension = f.shape[1]
                # Half storage saves several GB; all fitting arithmetic is float32/64.
                base_features = torch.empty((n, dimension), dtype=torch.float16,
                                            device=self.device)
                shifted_features = torch.empty_like(base_features)
            base_features[start:stop] = f
            shifted_features[start:stop] = self._encode(self._translate(images))
        del images, f

        gram = torch.zeros((dimension, dimension), device=self.device)
        rhs = torch.zeros((dimension, len(self.classes)), device=self.device)
        feature_sum = torch.zeros(dimension, device=self.device)
        self._accumulate(gram, rhs, feature_sum, base_features, labels, train_ids)
        self._accumulate(gram, rhs, feature_sum, shifted_features, labels, train_ids)
        target_sum = torch.bincount(labels[train_ids], minlength=len(self.classes)).float() * 2
        count = 2 * len(train_ids)

        best_ridge = self.ridge
        best_score = -1.0
        best_loss = float("inf")
        candidates = [self.ridge]
        if len(validation) and time.monotonic() - started < 2700:
            candidates = [self.ridge, self.ridge * 0.1, self.ridge * 10]
        for regularization in candidates:
            weights, bias = self._solve(
                gram, rhs, feature_sum, target_sum, count, regularization
            )
            if len(validation):
                correct, squared_error = 0, 0.0
                for start in range(0, len(val_ids), 512):
                    ids = val_ids[start:start + 512]
                    scores = base_features[ids].float() @ weights + bias
                    correct += int((scores.argmax(1) == labels[ids]).sum().item())
                    target_scores = scores.gather(1, labels[ids, None]).sum()
                    squared_error += float((scores.square().sum() - 2 * target_scores).item())
                score = correct / len(validation)
                if score > best_score or (score == best_score and squared_error < best_loss):
                    best_score, best_loss = score, squared_error
                    best_ridge = regularization
            del weights, bias
            if time.monotonic() - started > 3500:
                break

        if len(validation):
            self._accumulate(gram, rhs, feature_sum, base_features, labels, val_ids)
            self._accumulate(gram, rhs, feature_sum, shifted_features, labels, val_ids)
        target_sum = torch.bincount(labels, minlength=len(self.classes)).float() * 2
        del base_features, shifted_features, train_ids, val_ids, labels
        # Preserve the selected average-loss regularization after restoring validation data.
        final_ridge = best_ridge * (2 * n / count)
        self.weights, self.bias = self._solve(
            gram, rhs, feature_sum, target_sum, 2 * n, final_ridge
        )
        self.selected_ridge_ = final_ridge
        self.validation_accuracy_ = best_score if len(validation) else None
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
            raise ValueError("Expected uint8 NHWC images with shape (N, 32, 32, 3).")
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
            else:
                if self._graph is not None:
                    self._single_input.copy_(torch.from_numpy(contiguous))
                    self._graph.replay()
                    index = int(self._single_index.item())
                else:
                    images = torch.as_tensor(contiguous, device=self.device)
                    index = int((self._encode(images) @ self.weights + self.bias).argmax(1).item())
                label = self.classes[index]
                self.cache[key] = label
                if len(self.cache) > 1024:
                    self.cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        result = []
        for start in range(0, len(x), 64):
            images = torch.as_tensor(np.ascontiguousarray(x[start:start + 64]),
                                     device=self.device)
            scores = self._encode(images) @ self.weights + self.bias
            result.append(self.classes[scores.argmax(1).cpu().numpy()])
        return np.concatenate(result)
