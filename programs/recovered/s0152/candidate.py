import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=32, ridge=None):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = ridge

    def _geometry(self):
        self.geometry = []
        for size, stride, spatial in ((8, 2, True), (16, 4, True),
                                      (24, 4, False)):
            positions = torch.arange(0, 33 - size, stride, device=self.device)
            yy, xx = torch.meshgrid(positions, positions, indexing="ij")
            y, x = yy.flatten(), xx.flatten()
            cell = size // 4
            cy, cx = torch.meshgrid(
                torch.arange(4, device=self.device),
                torch.arange(4, device=self.device),
                indexing="ij",
            )
            top = y[:, None] + cell * cy.flatten()[None, :]
            left = x[:, None] + cell * cx.flatten()[None, :]
            corners = (
                (top * 33 + left).flatten(),
                ((top + cell) * 33 + left).flatten(),
                (top * 33 + left + cell).flatten(),
                ((top + cell) * 33 + left + cell).flatten(),
            )
            masks = [torch.ones(len(y), device=self.device)]
            if spatial:
                vertical = ((y.float() + size / 2 - 8) / 16).clamp(0, 1)
                horizontal = ((x.float() + size / 2 - 8) / 16).clamp(0, 1)
                masks.extend([
                    (1 - vertical) * (1 - horizontal),
                    (1 - vertical) * horizontal,
                    vertical * (1 - horizontal),
                    vertical * horizontal,
                ])
            masks = torch.stack(masks)
            masks /= masks.sum(1, keepdim=True).clamp_min(1e-8)
            weights = torch.ones(len(masks), device=self.device)
            if spatial:
                weights[1:] = 0.6
            self.geometry.append(
                (*corners, cell, len(y), masks, weights)
            )

    def _pixels(self, images):
        if not isinstance(images, torch.Tensor):
            images = torch.as_tensor(
                np.ascontiguousarray(images), device=self.device
            )
        return images.permute(0, 3, 1, 2).float() * (1.0 / 255.0)

    def _integrals(self, rgb):
        gx, gy = torch.empty_like(rgb), torch.empty_like(rgb)
        gx[:, :, :, 1:-1] = (rgb[:, :, :, 2:] - rgb[:, :, :, :-2]) * 0.5
        gx[:, :, :, 0] = rgb[:, :, :, 1] - rgb[:, :, :, 0]
        gx[:, :, :, -1] = rgb[:, :, :, -1] - rgb[:, :, :, -2]
        gy[:, :, 1:-1, :] = (rgb[:, :, 2:, :] - rgb[:, :, :-2, :]) * 0.5
        gy[:, :, 0, :] = rgb[:, :, 1, :] - rgb[:, :, 0, :]
        gy[:, :, -1, :] = rgb[:, :, -1, :] - rgb[:, :, -2, :]
        channel = (gx.square() + gy.square()).argmax(1, keepdim=True)
        dx, dy = gx.gather(1, channel), gy.gather(1, channel)
        magnitude = (dx.square() + dy.square()).sqrt()
        angle = torch.atan2(dy, dx) * (4.0 / math.pi)
        lower = angle.floor()
        fraction = angle - lower
        index = lower.long().remainder(8)
        hist = torch.zeros(
            (len(rgb), 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(1, index, magnitude * (1 - fraction))
        hist.scatter_add_(1, (index + 1).remainder(8), magnitude * fraction)
        values = torch.cat((hist, rgb), 1)
        integral = torch.zeros(
            (len(rgb), 11, 33, 33), device=self.device, dtype=torch.float32
        )
        integral[:, :, 1:, 1:] = values.cumsum(2).cumsum(3)
        return integral.flatten(2)

    def _descriptors(self, integral, scale):
        a, b, c, d, cell, length, _, _ = self.geometry[scale]
        values = (
            integral.index_select(2, d)
            - integral.index_select(2, b)
            - integral.index_select(2, c)
            + integral.index_select(2, a)
        )
        values = values.transpose(1, 2).reshape(-1, length, 16, 11)
        hist = values[..., :8].reshape(-1, length, 128).clamp_min(0)
        hist = (hist / hist.sum(-1, keepdim=True).clamp_min(1e-8)).sqrt()
        color = values[..., 8:] / float(cell * cell)
        local_mean = color.mean(2, keepdim=True)
        color = 0.5 * (color - local_mean) + 0.25 * (local_mean - 0.5)
        return torch.cat((hist, color.flatten(2)), -1)

    def _prepare_gaussian(self, model):
        inverse = model["variance"].reciprocal()
        model["inverse"] = inverse
        model["mean_inverse"] = model["mean"] * inverse
        model["log_constant"] = (
            model["weight"].clamp_min(1e-12).log()
            - 0.5 * model["variance"].log().sum(1)
            - 0.5 * (model["mean"].square() * inverse).sum(1)
        )
        model["inverse_sigma"] = inverse.sqrt()
        model["inverse_weight"] = model["weight"].clamp_min(1e-12).rsqrt()

    def _posterior(self, x, model):
        return (
            x @ model["mean_inverse"].T
            - 0.5 * x.square() @ model["inverse"].T
            + model["log_constant"]
        ).softmax(-1)

    def _fit_dictionary(self, descriptors):
        center = descriptors.mean(0)
        centered = descriptors - center
        covariance = centered.T @ centered / max(len(centered) - 1, 1)
        values, vectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, descriptors.shape[1])
        values = values[-dimensions:].clamp_min(1e-9)
        projection = vectors[:, -dimensions:] * (
            values + 0.01 * values.mean()
        ).rsqrt()[None, :]
        x = (centered @ projection).clamp(-8, 8)
        count, dimensions = x.shape
        components = min(self.components, count)
        x2 = x.square()
        norms = x2.sum(1)

        means = torch.empty(
            (components, dimensions), device=self.device, dtype=x.dtype
        )
        first = torch.randint(
            count, (1,), device=self.device, generator=self.generator
        )
        means[0] = x[first[0]]
        distance = (x - means[0]).square().sum(1)
        for k in range(1, components):
            candidates = torch.multinomial(
                distance.clamp_min(1e-10), 4, replacement=True,
                generator=self.generator
            )
            proposed = x[candidates]
            candidate_distance = (
                norms[:, None] - 2 * x @ proposed.T
                + proposed.square().sum(1)[None, :]
            ).clamp_min(0)
            updated_distance = torch.minimum(
                distance[:, None], candidate_distance
            )
            best = updated_distance.sum(0).argmin()
            means[k] = proposed[best]
            distance = updated_distance[:, best]

        for _ in range(24):
            distances = (
                norms[:, None] - 2 * x @ means.T
                + means.square().sum(1)[None, :]
            )
            assignment = distances.argmin(1)
            counts = torch.bincount(assignment, minlength=components).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignment, x)
            updated = sums / counts[:, None].clamp_min(1)
            means = torch.where((counts > 0)[:, None], updated, means)

        assignment = (
            norms[:, None] - 2 * x @ means.T
            + means.square().sum(1)[None, :]
        ).argmin(1)
        counts = torch.bincount(assignment, minlength=components).float()
        sums = torch.zeros_like(means)
        sums2 = torch.zeros_like(means)
        sums.index_add_(0, assignment, x)
        sums2.index_add_(0, assignment, x2)
        means = torch.where(
            (counts > 0)[:, None],
            sums / counts[:, None].clamp_min(1),
            means,
        )
        variance = (
            sums2 / counts[:, None].clamp_min(1) - means.square()
        ).clamp_min(0.05)
        weights = counts.clamp_min(1)
        weights /= weights.sum()
        model = {
            "center": center,
            "projection": projection,
            "mean": means,
            "variance": variance,
            "weight": weights,
        }
        for iteration in range(40):
            self._prepare_gaussian(model)
            q = self._posterior(x, model)
            mass = q.sum(0).clamp_min(1e-5)
            new_mean = q.T @ x / mass[:, None]
            new_variance = (
                q.T @ x2 / mass[:, None] - new_mean.square()
            ).clamp_min(0.04)
            movement = (new_mean - model["mean"]).square().mean()
            model["mean"] = new_mean
            model["variance"] = new_variance
            model["weight"] = mass / mass.sum()
            if iteration >= 15 and float(movement) < 1e-5:
                break
        self._prepare_gaussian(model)
        return model

    def _fisher(self, descriptors, scale):
        model = self.models[scale]
        x = (
            (descriptors - model["center"]) @ model["projection"]
        ).clamp(-8, 8)
        batch, length, dimensions = x.shape
        components = len(model["weight"])
        q = self._posterior(x.reshape(-1, dimensions), model)
        q = q.reshape(batch, length, components)
        masks = self.geometry[scale][6]
        regional = q[:, None, :, :] * masks[None, :, :, None]
        mass = regional.sum(2)
        first_moment = regional.transpose(2, 3) @ x[:, None, :, :]
        second_moment = regional.transpose(2, 3) @ x.square()[:, None, :, :]
        mean = model["mean"][None, None, :, :]
        first = (
            first_moment - mass[..., None] * mean
        ) * model["inverse_sigma"][None, None, :, :]
        second = (
            second_moment - 2 * first_moment * mean
            + mass[..., None] * mean.square()
        ) * model["inverse"][None, None, :, :] - mass[..., None]
        first *= model["inverse_weight"][None, None, :, None]
        second *= model["inverse_weight"][None, None, :, None] / math.sqrt(2)
        occupancy = (
            (mass - model["weight"][None, None, :])
            * model["inverse_weight"][None, None, :]
        )
        features = torch.cat(
            (first.flatten(2), second.flatten(2), 0.5 * occupancy), dim=2
        )
        features = features.sign() * features.abs().sqrt()
        features /= features.norm(dim=2, keepdim=True).clamp_min(1e-8)
        features *= self.geometry[scale][7][None, :, None]
        return features.flatten(1)

    def _encode_pixels(self, rgb):
        integral = self._integrals(rgb)
        blocks = []
        for scale in range(3):
            features = self._fisher(self._descriptors(integral, scale), scale)
            blocks.append(features * (0.7 if scale == 2 else 1.0))
        pooled = rgb.reshape(-1, 3, 8, 4, 8, 4).mean((3, 5)).flatten(1)
        absolute = pooled - 0.5
        relative = pooled - pooled.mean(1, keepdim=True)
        absolute /= absolute.norm(dim=1, keepdim=True).clamp_min(1e-6)
        relative /= relative.norm(dim=1, keepdim=True).clamp_min(1e-6)
        blocks.append(torch.cat((absolute, relative), 1) * 0.3)
        features = torch.cat(blocks, 1)
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _encode(self, images):
        rgb = self._pixels(images)
        batch = len(rgb)
        features = self._encode_pixels(torch.cat((rgb, rgb.flip(-1)), 0))
        features = 0.5 * (features[:batch] + features[batch:])
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _select_ridge(self, features, labels):
        if self.ridge is not None:
            return max(float(self.ridge), 1e-5)
        n = len(features)
        if n < 512 or time.monotonic() - self.started > 2700:
            return 1.0
        permutation = torch.randperm(
            n, device=self.device, generator=self.generator
        )
        nt = min(8192, int(0.75 * n))
        nv = min(2048, n - nt)
        train = features[permutation[:nt]]
        valid = features[permutation[nt:nt + nv]]
        train_labels = labels[permutation[:nt]]
        valid_labels = labels[permutation[nt:nt + nv]]
        center = train.mean(0)
        train -= center
        valid -= center
        target = torch.zeros(
            (nt, len(self.classes)), device=self.device, dtype=torch.float32
        )
        target.scatter_(1, train_labels[:, None], 1)
        prior = target.mean(0)
        target -= prior
        kernel = train @ train.T
        values, vectors = torch.linalg.eigh(kernel)
        values.clamp_min_(0)
        projected = vectors.T @ target
        cross = (valid @ train.T) @ vectors
        best = None
        best_alpha = 1.0
        for alpha in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
            scores = cross @ (projected / (values[:, None] + alpha)) + prior
            correct = int((scores.argmax(1) == valid_labels).sum())
            residual = scores.clone()
            residual.scatter_add_(
                1, valid_labels[:, None],
                -torch.ones((nv, 1), device=self.device)
            )
            criterion = (correct, -float(residual.square().mean()))
            if best is None or criterion > best:
                best, best_alpha = criterion, alpha
        return max(0.03, best_alpha * math.sqrt(n / nt))

    def _capture_predictor(self):
        self.graph = None
        if self.device.type != "cuda":
            return
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                output = (
                    self._encode(self.graph_input) @ self.weights + self.bias
                ).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        del output
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.graph_output = (
                self._encode(self.graph_input) @ self.weights + self.bias
            ).argmax(1)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self.started = time.monotonic()
        torch.set_num_threads(1)
        self.graph = None
        self.cache = OrderedDict()
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available() else torch.device("cpu")
        )
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024 ** 3, int(total * 0.1))
            available = min(total - reserve, free - reserve)
            if available <= 0:
                raise RuntimeError("Insufficient free GPU memory.")
            torch.cuda.set_per_process_memory_fraction(
                available / total, self.device
            )
            torch.backends.cuda.matmul.allow_tf32 = False
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.rng = np.random.default_rng(seed)
        self.classes, encoded_labels = np.unique(
            np.asarray(y_train), return_inverse=True
        )
        if len(X_train) != len(encoded_labels) or not len(encoded_labels):
            raise ValueError("Images and labels must have equal nonzero length.")
        self.constant = len(self.classes) == 1
        if self.constant:
            return self
        self._geometry()

        sample_count = min(len(X_train), 1536)
        sample_indices = self.rng.choice(
            len(X_train), sample_count, replace=False
        )
        banks = [[], [], []]
        for start in range(0, sample_count, 32):
            images = np.array(
                X_train[sample_indices[start:start + 32]], copy=True
            )
            images[::2] = images[::2, :, ::-1, :]
            integral = self._integrals(self._pixels(images))
            for scale in range(3):
                local = self._descriptors(integral, scale).flatten(0, 1)
                if len(local) > 2048:
                    indices = torch.randperm(
                        len(local), device=self.device,
                        generator=self.generator
                    )[:2048]
                    local = local[indices]
                banks[scale].append(local)
        self.models = []
        for scale in range(3):
            local = torch.cat(banks[scale])
            banks[scale].clear()
            if len(local) > 65536:
                indices = torch.randperm(
                    len(local), device=self.device,
                    generator=self.generator
                )[:65536]
                local = local[indices]
            self.models.append(self._fit_dictionary(local))
        del banks, local, integral

        count = len(X_train)
        first = self._encode(X_train[:min(count, 32)])
        dimension = first.shape[1]
        features = torch.empty(
            (count, dimension), device=self.device, dtype=torch.float32
        )
        features[:len(first)] = first
        for start in range(len(first), count, 32):
            stop = min(start + 32, count)
            features[start:stop] = self._encode(X_train[start:stop])
        del first

        labels = torch.as_tensor(
            encoded_labels, device=self.device, dtype=torch.long
        )
        regularization = self._select_ridge(features, labels)
        self.selected_ridge = regularization
        center = features.mean(0)
        features -= center
        target = torch.zeros(
            (count, len(self.classes)), device=self.device, dtype=torch.float32
        )
        target.scatter_(1, labels[:, None], 1)
        prior = target.mean(0)
        target -= prior

        if count < dimension:
            gram = features @ features.T
            gram.diagonal().add_(regularization)
            factor, info = torch.linalg.cholesky_ex(gram)
            if int(info.item()):
                del factor
                gram.diagonal().add_(max(regularization, 0.1))
                factor = torch.linalg.cholesky(gram)
            dual = torch.cholesky_solve(target, factor)
            self.weights = features.T @ dual
            del dual, gram, factor
        else:
            gram = torch.zeros(
                (dimension, dimension), device=self.device,
                dtype=torch.float32
            )
            rhs = torch.zeros(
                (dimension, len(self.classes)), device=self.device,
                dtype=torch.float32
            )
            for start in range(0, count, 1024):
                block = features[start:start + 1024]
                gram.addmm_(block.T, block)
                rhs.addmm_(block.T, target[start:start + 1024])
            del block
            gram.diagonal().add_(regularization)
            del features, target
            factor, info = torch.linalg.cholesky_ex(gram)
            if int(info.item()):
                del factor
                gram.diagonal().add_(max(regularization, 0.1))
                factor = torch.linalg.cholesky(gram)
            self.weights = torch.cholesky_solve(rhs, factor)
            del gram, factor, rhs
            features = target = None

        self.bias = prior - center @ self.weights
        del features, target, center, labels
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._capture_predictor()
        self.fit_seconds = time.monotonic() - self.started
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None, ...]
        if not len(images):
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(
                len(images), self.classes[0], dtype=self.classes.dtype
            )
        if len(images) == 1:
            key = images.tobytes()
            if key in self.cache:
                label = self.cache[key]
                self.cache.move_to_end(key)
            else:
                if self.graph is not None:
                    self.graph_input.copy_(
                        torch.from_numpy(np.ascontiguousarray(images))
                    )
                    self.graph.replay()
                    index = int(self.graph_output.item())
                else:
                    index = int((
                        self._encode(images) @ self.weights + self.bias
                    ).argmax(1).item())
                label = self.classes[index]
                self.cache[key] = label
                if len(self.cache) > 4096:
                    self.cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 32):
            stop = min(start + 32, len(images))
            scores = self._encode(images[start:stop]) @ self.weights + self.bias
            result[start:stop] = self.classes[scores.argmax(1).cpu().numpy()]
        return result
