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
        for size, stride, spatial in ((8, 2, True), (16, 4, True), (24, 4, False)):
            positions = torch.arange(0, 33 - size, stride, device=self.device)
            yy, xx = torch.meshgrid(positions, positions, indexing="ij")
            y, x = yy.flatten(), xx.flatten()
            cell = size // 4
            cy, cx = torch.meshgrid(
                torch.arange(4, device=self.device),
                torch.arange(4, device=self.device),
                indexing="ij",
            )
            top = y[:, None] + cell * cy.reshape(1, -1)
            left = x[:, None] + cell * cx.reshape(1, -1)
            a = (top * 33 + left).flatten()
            b = ((top + cell) * 33 + left).flatten()
            c = (top * 33 + left + cell).flatten()
            d = ((top + cell) * 33 + left + cell).flatten()
            masks = [torch.ones_like(y, dtype=torch.float32)]
            if spatial:
                bottom = ((y.float() + size / 2 - 8) / 16).clamp(0, 1)
                right = ((x.float() + size / 2 - 8) / 16).clamp(0, 1)
                masks.extend([
                    (1 - bottom) * (1 - right),
                    (1 - bottom) * right,
                    bottom * (1 - right),
                    bottom * right,
                ])
            masks = torch.stack(masks)
            masks /= masks.sum(1, keepdim=True).clamp_min(1e-8)
            weights = torch.ones(len(masks), device=self.device)
            if spatial:
                weights[1:] = 0.5
            self.geometry.append((a, b, c, d, cell, len(y), masks, weights))

    def _pixels(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _integrals(self, rgb):
        gx, gy = torch.empty_like(rgb), torch.empty_like(rgb)
        gx[:, :, :, 1:-1] = (rgb[:, :, :, 2:] - rgb[:, :, :, :-2]) * 0.5
        gx[:, :, :, 0] = rgb[:, :, :, 1] - rgb[:, :, :, 0]
        gx[:, :, :, -1] = rgb[:, :, :, -1] - rgb[:, :, :, -2]
        gy[:, :, 1:-1] = (rgb[:, :, 2:] - rgb[:, :, :-2]) * 0.5
        gy[:, :, 0] = rgb[:, :, 1] - rgb[:, :, 0]
        gy[:, :, -1] = rgb[:, :, -1] - rgb[:, :, -2]
        channel = (gx.square() + gy.square()).argmax(1, keepdim=True)
        dx, dy = gx.gather(1, channel), gy.gather(1, channel)
        magnitude = (dx.square() + dy.square()).sqrt()
        angle = torch.atan2(dy, dx) * (4.0 / math.pi)
        lower = angle.floor()
        fraction = angle - lower
        index = lower.long().remainder_(8)
        hist = torch.zeros(
            (len(rgb), 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(1, index, magnitude * (1 - fraction))
        hist.scatter_add_(1, (index + 1).remainder_(8), magnitude * fraction)
        values = torch.cat((hist, rgb), dim=1)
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
        ).transpose(1, 2).reshape(-1, length, 16, 11)
        hist = values[..., :8].reshape(-1, length, 128).clamp_min_(0)
        hist = (hist / hist.sum(-1, keepdim=True).clamp_min(1e-8)).sqrt_()
        color = values[..., 8:] / float(cell * cell)
        local_mean = color.mean(2, keepdim=True)
        color = 0.5 * (color - local_mean) + 0.25 * (local_mean - 0.5)
        return torch.cat((hist, color.flatten(2)), dim=-1)

    def _project(self, descriptors, model):
        return ((descriptors - model["center"]) @ model["projection"]).clamp_(-8, 8)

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
            - 0.5 * (x.square() @ model["inverse"].T)
            + model["log_constant"]
        ).softmax(-1)

    def _fit_dictionary(self, descriptors):
        center = descriptors.mean(0)
        centered = descriptors - center
        covariance = centered.T @ centered / max(len(centered) - 1, 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, descriptors.shape[1])
        eigenvalues = eigenvalues[-dimensions:].clamp_min(1e-9)
        projection = eigenvectors[:, -dimensions:] * (
            eigenvalues + 0.01 * eigenvalues.mean()
        ).rsqrt()[None, :]
        x = (centered @ projection).clamp_(-8, 8)
        count = len(x)
        components = min(self.components, count)
        initial = torch.randperm(
            count, generator=self.generator, device=self.device
        )[:components]
        means = x[initial].clone()
        x2 = x.square()
        xnorm = x2.sum(1, keepdim=True)
        for _ in range(24):
            assignment = (
                xnorm - 2 * x @ means.T + means.square().sum(1)[None]
            ).argmin(1)
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignment, x)
            counts = torch.bincount(assignment, minlength=components).float()
            updated = sums / counts[:, None].clamp_min(1)
            means = torch.where((counts > 0)[:, None], updated, means)

        assignment = (
            xnorm - 2 * x @ means.T + means.square().sum(1)[None]
        ).argmin(1)
        counts = torch.bincount(assignment, minlength=components).float()
        sums, sums2 = torch.zeros_like(means), torch.zeros_like(means)
        sums.index_add_(0, assignment, x)
        sums2.index_add_(0, assignment, x2)
        means = torch.where(
            (counts > 0)[:, None], sums / counts[:, None].clamp_min(1), means
        )
        variance = (
            sums2 / counts[:, None].clamp_min(1) - means.square()
        ).clamp_min_(0.05)
        variance[counts == 0] = 1
        weights = counts.clamp_min(1)
        weights /= weights.sum()
        model = {
            "center": center,
            "projection": projection,
            "mean": means,
            "variance": variance,
            "weight": weights,
        }
        for _ in range(36):
            self._prepare_gaussian(model)
            q = self._posterior(x, model)
            mass = q.sum(0).clamp_min_(1e-4)
            new_means = q.T @ x / mass[:, None]
            new_variance = (
                q.T @ x2 / mass[:, None] - new_means.square()
            ).clamp_min_(0.04)
            movement = (new_means - model["mean"]).square().mean().item()
            model["mean"] = new_means
            model["variance"] = new_variance
            model["weight"] = mass / mass.sum()
            if movement < 1e-5:
                break
        self._prepare_gaussian(model)
        return model

    def _fisher(self, descriptors, scale):
        model = self.models[scale]
        x = self._project(descriptors, model)
        batch, length, dimensions = x.shape
        q = self._posterior(x.reshape(-1, dimensions), model)
        q = q.reshape(batch, length, -1)
        regional = q[:, None] * self.geometry[scale][6][None, :, :, None]
        mass = regional.sum(2)
        first_moment = regional.transpose(2, 3) @ x[:, None]
        second_moment = regional.transpose(2, 3) @ x.square()[:, None]
        mean = model["mean"][None, None]
        first = (
            first_moment - mass[..., None] * mean
        ) * model["inverse_sigma"][None, None]
        second = (
            second_moment - 2 * first_moment * mean
            + mass[..., None] * mean.square()
        ) * model["inverse"][None, None] - mass[..., None]
        first *= model["inverse_weight"][None, None, :, None]
        second *= model["inverse_weight"][None, None, :, None] / math.sqrt(2)
        occupancy = (
            (mass - model["weight"][None, None])
            * model["inverse_weight"][None, None] * 0.25
        )
        features = torch.cat(
            (occupancy[..., None], first, second), dim=-1
        ).flatten(2)
        features = features.sign() * features.abs().sqrt()
        features /= features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        features *= self.geometry[scale][7][None, :, None]
        return features.flatten(1)

    def _color(self, rgb):
        blocks = []
        for grid in (4, 8):
            cell = 32 // grid
            pooled = rgb.reshape(-1, 3, grid, cell, grid, cell).mean((3, 5))
            absolute = (pooled - 0.5).flatten(1)
            relative = (
                pooled - pooled.mean((2, 3), keepdim=True)
            ).flatten(1)
            absolute /= absolute.norm(dim=1, keepdim=True).clamp_min(1e-6)
            relative /= relative.norm(dim=1, keepdim=True).clamp_min(1e-6)
            blocks.extend((absolute * 0.25, relative * 0.25))

        pixels = rgb.reshape(-1, 3, 2, 16, 2, 16)
        pixels = pixels.permute(0, 2, 4, 1, 3, 5).reshape(-1, 4, 3, 256)
        value = pixels * 7
        lower = value.floor().long()
        fraction = value - lower
        histogram = torch.zeros(
            (len(rgb), 4, 3, 8), device=self.device, dtype=torch.float32
        )
        histogram.scatter_add_(-1, lower, 1 - fraction)
        histogram.scatter_add_(-1, (lower + 1).clamp_max(7), fraction)
        histogram = (histogram / 256).sqrt().flatten(1)
        histogram /= histogram.norm(dim=1, keepdim=True).clamp_min(1e-8)
        blocks.append(histogram * 0.4)
        return torch.cat(blocks, dim=1)

    def _encode_pixels(self, rgb):
        integral = self._integrals(rgb)
        blocks = []
        for scale in range(3):
            features = self._fisher(self._descriptors(integral, scale), scale)
            if scale == 2:
                features *= 0.7
            blocks.append(features)
        blocks.append(self._color(rgb))
        features = torch.cat(blocks, dim=1)
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _encode_rgb(self, rgb):
        batch = len(rgb)
        features = self._encode_pixels(torch.cat((rgb, rgb.flip(-1)), dim=0))
        features = (features[:batch] + features[batch:]) * 0.5
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _encode(self, images):
        return self._encode_rgb(self._pixels(images))

    def _select_ridge(self, features, labels):
        if self.ridge is not None:
            return max(float(self.ridge), 1e-5)
        n = len(features)
        if n < 512:
            return 1.0
        permutation = torch.randperm(
            n, generator=self.generator, device=self.device
        )
        nt = min(8192, int(n * 0.75))
        nv = min(3072, n - nt)
        train = features[permutation[:nt]].float()
        valid = features[permutation[nt:nt + nv]].float()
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
        cross = valid @ train.T
        del train, valid
        values, vectors = torch.linalg.eigh(kernel)
        del kernel
        values.clamp_min_(0)
        projected = vectors.T @ target
        cross = cross @ vectors
        best_alpha, best_accuracy = 1.0, -1
        for alpha in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
            scores = cross @ (projected / (values[:, None] + alpha)) + prior
            accuracy = int((scores.argmax(1) == valid_labels).sum().item())
            if accuracy > best_accuracy:
                best_accuracy, best_alpha = accuracy, alpha
        return max(0.03, best_alpha * math.sqrt(n / nt))

    def _build_graph(self):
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
                rgb = self.graph_input.permute(0, 3, 1, 2).float() / 255
                output = (self._encode_rgb(rgb) @ self.weights + self.bias).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        del rgb, output
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            rgb = self.graph_input.permute(0, 3, 1, 2).float() / 255
            self.graph_output = (
                self._encode_rgb(rgb) @ self.weights + self.bias
            ).argmax(1)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self.started = time.monotonic()
        torch.set_num_threads(1)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.graph = None
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024 ** 3, int(total * 0.1))
            budget = min(total - reserve, free - reserve)
            if budget <= 0:
                raise RuntimeError("Insufficient GPU memory after the required reserve.")
            torch.cuda.set_per_process_memory_fraction(budget / total, self.device)
            torch.backends.cuda.matmul.allow_tf32 = True

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.rng = np.random.default_rng(seed)
        self.classes, encoded_labels = np.unique(
            np.asarray(y_train), return_inverse=True
        )
        count = len(encoded_labels)
        if len(X_train) != count or count == 0:
            raise ValueError("Training images and labels must have equal nonzero length.")
        self.cache = OrderedDict()
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        self._geometry()
        sample_count = min(count, 2048)
        sample_indices = self.rng.choice(count, sample_count, replace=False)
        banks = [[], [], []]
        for start in range(0, sample_count, 32):
            images = np.array(X_train[sample_indices[start:start + 32]], copy=True)
            images[::2] = images[::2, :, ::-1, :].copy()
            integral = self._integrals(self._pixels(images))
            for scale in range(3):
                local = self._descriptors(integral, scale)
                take = min(local.shape[1], 40)
                indices = torch.randperm(
                    local.shape[1], device=self.device, generator=self.generator
                )[:take]
                banks[scale].append(local[:, indices].flatten(0, 1))
        self.models = []
        for scale in range(3):
            local = torch.cat(banks[scale])
            banks[scale].clear()
            if len(local) > 65536:
                indices = torch.randperm(
                    len(local), generator=self.generator, device=self.device
                )[:65536]
                local = local[indices]
            self.models.append(self._fit_dictionary(local))
        del banks, local, integral

        first = self._encode(X_train[:min(32, count)])
        dimension = first.shape[1]
        features = torch.empty(
            (count, dimension), device=self.device, dtype=torch.float32
        )
        features[:len(first)] = first
        for start in range(len(first), count, 48):
            stop = min(start + 48, count)
            features[start:stop] = self._encode(X_train[start:stop])
        del first
        labels = torch.as_tensor(encoded_labels, device=self.device, dtype=torch.long)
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

        if dimension <= count:
            gram = torch.zeros(
                (dimension, dimension), device=self.device, dtype=torch.float32
            )
            rhs = torch.zeros(
                (dimension, len(self.classes)),
                device=self.device, dtype=torch.float32,
            )
            for start in range(0, count, 2048):
                block = features[start:start + 2048]
                gram.addmm_(block.T, block)
                rhs.addmm_(block.T, target[start:start + 2048])
            del block, features, target
            gram.diagonal().add_(regularization)
            factor, info = torch.linalg.cholesky_ex(gram)
            if int(info.item()) != 0:
                del factor
                gram.diagonal().add_(max(regularization, 0.1))
                factor = torch.linalg.cholesky(gram)
            del gram
            self.weights = torch.cholesky_solve(rhs, factor)
            del factor, rhs
        else:
            kernel = features @ features.T
            kernel.diagonal().add_(regularization)
            factor, info = torch.linalg.cholesky_ex(kernel)
            if int(info.item()) != 0:
                del factor
                kernel.diagonal().add_(max(regularization, 0.1))
                factor = torch.linalg.cholesky(kernel)
            del kernel
            dual = torch.cholesky_solve(target, factor)
            self.weights = features.T @ dual
            del features, target, factor, dual

        self.bias = prior - center @ self.weights
        del center, labels
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        self._build_graph()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)
        if len(images) == 1:
            key = images.tobytes()
            if key in self.cache:
                self.cache.move_to_end(key)
                return np.asarray([self.cache[key]], dtype=self.classes.dtype)
            if self.graph is not None:
                self.graph_input.copy_(torch.from_numpy(np.ascontiguousarray(images)))
                self.graph.replay()
                index = int(self.graph_output.item())
            else:
                index = int(
                    (self._encode(images) @ self.weights + self.bias).argmax(1).item()
                )
            label = self.classes[index]
            self.cache[key] = label
            if len(self.cache) > 4096:
                self.cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 48):
            stop = min(start + 48, len(images))
            indices = (
                self._encode(images[start:stop]) @ self.weights + self.bias
            ).argmax(1).cpu().numpy()
            result[start:stop] = self.classes[indices]
        return result
