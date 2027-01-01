import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=32, ridge=None):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = ridge

    def _geometry(self):
        self.geometry = []
        for size, stride, spatial in ((8, 2, True), (16, 4, True), (24, 4, False)):
            positions = torch.arange(0, 33 - size, stride, device=self.device)
            yy, xx = torch.meshgrid(positions, positions, indexing="ij")
            y = yy.reshape(-1)
            x = xx.reshape(-1)
            cell = size // 4
            cy, cx = torch.meshgrid(
                torch.arange(4, device=self.device),
                torch.arange(4, device=self.device),
                indexing="ij",
            )
            top = y[:, None] + cell * cy.reshape(1, -1)
            left = x[:, None] + cell * cx.reshape(1, -1)
            a = (top * 33 + left).reshape(-1)
            b = ((top + cell) * 33 + left).reshape(-1)
            c = (top * 33 + left + cell).reshape(-1)
            d = ((top + cell) * 33 + left + cell).reshape(-1)
            masks = [torch.ones_like(y, dtype=torch.float32)]
            if spatial:
                center_y = y.float() + size / 2
                center_x = x.float() + size / 2
                for bottom, right in ((False, False), (False, True),
                                      (True, False), (True, True)):
                    my = center_y >= 16 if bottom else center_y < 16
                    mx = center_x >= 16 if right else center_x < 16
                    masks.append((my & mx).float())
            masks = torch.stack(masks)
            masks = masks / masks.sum(1, keepdim=True).clamp_min(1)
            weights = torch.ones(len(masks), device=self.device)
            if spatial:
                weights[1:] = 0.5
            self.geometry.append((a, b, c, d, cell, len(y), masks, weights))

    def _pixels(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _integrals(self, rgb):
        gx = torch.empty_like(rgb)
        gy = torch.empty_like(rgb)
        gx[:, :, :, 1:-1] = (rgb[:, :, :, 2:] - rgb[:, :, :, :-2]) * 0.5
        gx[:, :, :, 0] = rgb[:, :, :, 1] - rgb[:, :, :, 0]
        gx[:, :, :, -1] = rgb[:, :, :, -1] - rgb[:, :, :, -2]
        gy[:, :, 1:-1, :] = (rgb[:, :, 2:, :] - rgb[:, :, :-2, :]) * 0.5
        gy[:, :, 0, :] = rgb[:, :, 1, :] - rgb[:, :, 0, :]
        gy[:, :, -1, :] = rgb[:, :, -1, :] - rgb[:, :, -2, :]
        energy = gx.square() + gy.square()
        channel = energy.argmax(1, keepdim=True)
        dx = gx.gather(1, channel)
        dy = gy.gather(1, channel)
        magnitude = (dx.square() + dy.square()).sqrt()
        angle = torch.atan2(dy, dx) * (4.0 / math.pi)
        lower = angle.floor()
        fraction = angle - lower
        index = lower.long().remainder_(8)
        hist = torch.zeros(
            (len(rgb), 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(1, index, magnitude * (1.0 - fraction))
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
        )
        values = values.transpose(1, 2).reshape(-1, length, 16, 11)
        hist = values[..., :8].reshape(-1, length, 128).clamp_min_(0)
        hist = (
            hist / hist.sum(-1, keepdim=True).clamp_min(1e-8)
        ).sqrt_()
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
        logits = (
            x @ model["mean_inverse"].T
            - 0.5 * (x.square() @ model["inverse"].T)
            + model["log_constant"]
        )
        return logits.softmax(dim=-1)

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
        del centered, descriptors

        count, dimensions = x.shape
        components = min(self.components, count)
        initial = torch.randperm(
            count, device=self.device, generator=self.generator
        )[:components]
        means = x[initial].clone()
        x2 = x.square()
        xnorm = x2.sum(1, keepdim=True)

        for _ in range(16):
            distances = xnorm - 2 * (x @ means.T) + means.square().sum(1)[None, :]
            assignment = distances.argmin(1)
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignment, x)
            counts = torch.bincount(assignment, minlength=components).float()
            updated = sums / counts[:, None].clamp_min(1)
            means = torch.where((counts > 0)[:, None], updated, means)

        sums2 = torch.zeros_like(means)
        sums2.index_add_(0, assignment, x2)
        variance = (
            sums2 / counts[:, None].clamp_min(1) - means.square()
        ).clamp_min_(0.05)
        weights = counts.clamp_min(1)
        weights /= weights.sum()
        model = {
            "center": center,
            "projection": projection,
            "mean": means,
            "variance": variance,
            "weight": weights,
        }

        for _ in range(24):
            self._prepare_gaussian(model)
            q = self._posterior(x, model)
            mass = q.sum(0).clamp_min_(1e-4)
            new_means = q.T @ x / mass[:, None]
            new_variance = (q.T @ x2 / mass[:, None] - new_means.square()).clamp_min_(0.04)
            movement = (new_means - model["mean"]).square().mean()
            model["mean"] = new_means
            model["variance"] = new_variance
            model["weight"] = mass / mass.sum()
            if float(movement) < 2e-5:
                break
        self._prepare_gaussian(model)
        return model

    def _fisher(self, descriptors, scale):
        model = self.models[scale]
        x = self._project(descriptors, model)
        batch, length, dimensions = x.shape
        components = len(model["weight"])
        q = self._posterior(x.reshape(-1, dimensions), model)
        q = q.reshape(batch, length, components)
        masks = self.geometry[scale][6]
        regional = q[:, None, :, :] * masks[None, :, :, None]
        mass = regional.sum(2)
        first_moment = torch.matmul(regional.transpose(2, 3), x[:, None, :, :])
        second_moment = torch.matmul(
            regional.transpose(2, 3), x.square()[:, None, :, :]
        )
        mean = model["mean"][None, None, :, :]
        first = (
            first_moment - mass[..., None] * mean
        ) * model["inverse_sigma"][None, None, :, :]
        second = (
            second_moment
            - 2 * first_moment * mean
            + mass[..., None] * mean.square()
        ) * model["inverse"][None, None, :, :] - mass[..., None]
        first *= model["inverse_weight"][None, None, :, None]
        second *= model["inverse_weight"][None, None, :, None] / math.sqrt(2)
        features = torch.cat((first, second), dim=-1).flatten(2)
        features = features.sign() * features.abs().sqrt()
        features /= features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        features *= self.geometry[scale][7][None, :, None]
        return features.flatten(1)

    def _encode_pixels(self, rgb):
        integral = self._integrals(rgb)
        blocks = []
        for scale in range(3):
            descriptors = self._descriptors(integral, scale)
            features = self._fisher(descriptors, scale)
            if scale == 2:
                features *= 0.7
            blocks.append(features)
        pooled = rgb.reshape(-1, 3, 8, 4, 8, 4).mean((3, 5)).flatten(1)
        absolute = pooled - 0.5
        relative = pooled - pooled.mean(1, keepdim=True)
        absolute /= absolute.norm(dim=1, keepdim=True).clamp_min(1e-6)
        relative /= relative.norm(dim=1, keepdim=True).clamp_min(1e-6)
        blocks.append(torch.cat((absolute, relative), dim=1) * 0.3)
        features = torch.cat(blocks, dim=1)
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _encode(self, images):
        rgb = self._pixels(images)
        batch = len(rgb)
        both = torch.cat((rgb, rgb.flip(-1)), dim=0)
        features = self._encode_pixels(both)
        features = (features[:batch] + features[batch:]) * 0.5
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _select_ridge(self, features, labels):
        n = len(features)
        if self.ridge is not None:
            return max(float(self.ridge), 1e-5)
        if n < 512 or time.monotonic() - self.started > 2800:
            return 1.0
        permutation = torch.randperm(
            n, generator=self.generator, device=self.device
        )
        nt = min(4096, int(n * 0.65))
        nv = min(2048, n - nt)
        train = features[permutation[:nt]]
        valid = features[permutation[nt:nt + nv]]
        train_labels = labels[permutation[:nt]]
        valid_labels = labels[permutation[nt:nt + nv]]
        center = train.mean(0)
        train = train - center
        valid = valid - center
        target = torch.zeros(
            (nt, len(self.classes)), device=self.device, dtype=torch.float32
        )
        target.scatter_(1, train_labels[:, None], 1.0)
        prior = target.mean(0)
        target -= prior
        kernel = train @ train.T
        values, vectors = torch.linalg.eigh(kernel)
        values.clamp_min_(0)
        projected_target = vectors.T @ target
        cross = (valid @ train.T) @ vectors
        best_error = float("inf")
        best_alpha = 1.0
        for alpha in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
            scores = cross @ (projected_target / (values[:, None] + alpha)) + prior
            error = float((scores.argmax(1) != valid_labels).float().mean())
            target_score = scores.gather(1, valid_labels[:, None]).mean()
            criterion = error - 1e-5 * float(target_score)
            if criterion < best_error:
                best_error = criterion
                best_alpha = alpha
        return max(0.03, best_alpha * math.sqrt(n / nt))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self.started = time.monotonic()
        torch.set_num_threads(1)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        if self.device.type == "cuda":
            _, total = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024 ** 3, int(total * 0.1))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.rng = np.random.default_rng(seed)
        self.classes, encoded_labels = np.unique(
            np.asarray(y_train), return_inverse=True
        )
        if len(X_train) != len(encoded_labels) or not len(encoded_labels):
            raise ValueError("Training images and labels must have equal nonzero length.")
        self.cache = OrderedDict()
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        self._geometry()
        sample_count = min(len(X_train), 1024)
        sample_indices = self.rng.choice(len(X_train), sample_count, replace=False)
        banks = [[], [], []]
        for start in range(0, sample_count, 32):
            images = np.array(X_train[sample_indices[start:start + 32]], copy=True)
            images[::2] = images[::2, :, ::-1, :]
            integral = self._integrals(self._pixels(images))
            for scale in range(3):
                local = self._descriptors(integral, scale).flatten(0, 1)
                banks[scale].append(local)
        self.models = []
        for scale in range(3):
            local = torch.cat(banks[scale], dim=0)
            banks[scale].clear()
            if len(local) > 65536:
                selection = torch.randperm(
                    len(local), generator=self.generator, device=self.device
                )[:65536]
                local = local[selection]
            self.models.append(self._fit_dictionary(local))
        del banks, local, integral

        count = len(X_train)
        first = self._encode(X_train[:min(32, count)])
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
        features.sub_(center)
        target = torch.zeros(
            (count, len(self.classes)), device=self.device, dtype=torch.float32
        )
        target.scatter_(1, labels[:, None], 1.0)
        prior = target.mean(0)
        target.sub_(prior)

        gram = torch.zeros(
            (dimension, dimension), device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros(
            (dimension, len(self.classes)),
            device=self.device,
            dtype=torch.float32,
        )
        for start in range(0, count, 2048):
            block = features[start:start + 2048]
            gram.addmm_(block.T, block)
            rhs.addmm_(block.T, target[start:start + 2048])
        del features, target

        gram.diagonal().add_(regularization)
        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(max(regularization, 0.1))
            factor = torch.linalg.cholesky(gram)
        self.weights = torch.cholesky_solve(rhs, factor)
        self.bias = prior - center @ self.weights
        del gram, factor, rhs, center, labels
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None, ...]
        if not len(images):
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)
        if len(images) == 1:
            key = images.tobytes()
            if key in self.cache:
                label = self.cache[key]
                self.cache.move_to_end(key)
                return np.asarray([label], dtype=self.classes.dtype)
            features = self._encode(images)
            index = int((features @ self.weights + self.bias).argmax(1).item())
            label = self.classes[index]
            self.cache[key] = label
            if len(self.cache) > 2048:
                self.cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 32):
            stop = min(start + 32, len(images))
            features = self._encode(images[start:stop])
            indices = (
                (features @ self.weights + self.bias).argmax(1).cpu().numpy()
            )
            result[start:stop] = self.classes[indices]
        return result
