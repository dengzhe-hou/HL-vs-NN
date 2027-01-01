import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=48, dims=32, ridge=None, landmarks=8192):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = ridge
        self.landmarks = int(landmarks)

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
            top = y[:, None] + cell * cy.flatten()[None]
            left = x[:, None] + cell * cx.flatten()[None]
            a = (top * 33 + left).flatten()
            b = ((top + cell) * 33 + left).flatten()
            c = (top * 33 + left + cell).flatten()
            d = ((top + cell) * 33 + left + cell).flatten()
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
            masks /= masks.sum(1, keepdim=True).clamp_min(1)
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
        ).transpose(1, 2).reshape(-1, length, 16, 11)
        hist = values[..., :8].reshape(-1, length, 128).clamp_min_(0)
        hist = (hist / hist.sum(-1, keepdim=True).clamp_min(1e-8)).sqrt_()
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
            - 0.5 * (x.square() @ model["inverse"].T)
            + model["log_constant"]
        ).softmax(-1)

    def _fit_dictionary(self, descriptors):
        center = descriptors.mean(0)
        centered = descriptors - center
        covariance = centered.T @ centered / max(len(centered) - 1, 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, descriptors.shape[1], len(descriptors))
        eigenvalues = eigenvalues[-dimensions:].clamp_min(1e-9)
        projection = eigenvectors[:, -dimensions:] * (
            eigenvalues + 0.01 * eigenvalues.mean()
        ).rsqrt()[None]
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
            distance = xnorm - 2 * (x @ means.T) + means.square().sum(1)[None]
            assignment = distance.argmin(1)
            counts = torch.bincount(assignment, minlength=components).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignment, x)
            updated = sums / counts[:, None].clamp_min(1)
            means = torch.where((counts > 0)[:, None], updated, means)

        distance = xnorm - 2 * (x @ means.T) + means.square().sum(1)[None]
        assignment = distance.argmin(1)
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
        ).clamp_min_(0.05)
        variance[counts == 0] = 1.0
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
            movement = float((new_means - model["mean"]).square().mean())
            model["mean"] = new_means
            model["variance"] = new_variance
            model["weight"] = mass / mass.sum()
            if movement < 1e-5:
                break
        self._prepare_gaussian(model)
        return model

    def _fisher(self, descriptors, scale):
        model = self.models[scale]
        x = ((descriptors - model["center"]) @ model["projection"]).clamp_(-8, 8)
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
        features = torch.cat((first, second), -1).flatten(2)
        features = features.sign() * features.abs().sqrt()
        features /= features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        features *= self.geometry[scale][7][None, :, None]
        return features.flatten(1)

    def _encode_pixels(self, rgb):
        integral = self._integrals(rgb)
        blocks = []
        for scale in range(3):
            features = self._fisher(self._descriptors(integral, scale), scale)
            if scale == 2:
                features *= 0.7
            blocks.append(features)
        pooled = rgb.reshape(-1, 3, 8, 4, 8, 4).mean((3, 5)).flatten(1)
        absolute = pooled - 0.5
        relative = pooled - pooled.mean(1, keepdim=True)
        absolute /= absolute.norm(dim=1, keepdim=True).clamp_min(1e-6)
        relative /= relative.norm(dim=1, keepdim=True).clamp_min(1e-6)
        blocks.append(torch.cat((absolute, relative), 1) * 0.3)
        features = torch.cat(blocks, 1)
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _encode_rgb(self, rgb):
        batch = len(rgb)
        both = self._encode_pixels(torch.cat((rgb, rgb.flip(-1)), 0))
        features = (both[:batch] + both[batch:]) * 0.5
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _encode(self, images):
        return self._encode_rgb(self._pixels(images))

    def _kernel(self, x, anchors=None):
        if anchors is None:
            anchors = self.anchors
        similarity = (x @ anchors.T).clamp(-1, 1)
        distance = (1 - similarity).clamp_min_(0)
        return (
            0.5 * similarity
            + 0.5 * torch.exp(-4.0 * distance)
            + 0.5 * torch.exp(-10.0 * distance)
        )

    def _split(self, labels):
        train, valid = [], []
        for label in range(len(self.classes)):
            indices = np.flatnonzero(labels == label)
            self.rng.shuffle(indices)
            nv = min(max(1, int(round(len(indices) * 0.125))),
                     max(0, len(indices) - 2))
            valid.extend(indices[:nv])
            train.extend(indices[nv:])
        train = np.asarray(train, dtype=np.int64)
        valid = np.asarray(valid, dtype=np.int64)
        self.rng.shuffle(train)
        self.rng.shuffle(valid)
        return train, valid

    def _statistics(self, features, labels, indices):
        dimension = features.shape[1]
        gram = torch.zeros(
            (dimension, dimension), device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros(
            (dimension, len(self.classes)), device=self.device, dtype=torch.float32
        )
        total = torch.zeros(dimension, device=self.device)
        counts = torch.zeros(len(self.classes), device=self.device)
        for start in range(0, len(indices), 1024):
            idx = torch.as_tensor(indices[start:start + 1024], device=self.device)
            block = features[idx]
            y = labels[idx]
            gram.addmm_(block.T, block)
            target = torch.zeros(
                (len(idx), len(self.classes)), device=self.device
            )
            target.scatter_(1, y[:, None], 1)
            rhs.addmm_(block.T, target)
            total += block.sum(0)
            counts += target.sum(0)
        return gram, rhs, total, counts

    def _solve(self, gram, rhs, total, counts, alpha):
        n = counts.sum()
        center = total / n
        prior = counts / n
        matrix = gram - total[:, None] * center[None]
        matrix = (matrix + matrix.T) * 0.5
        matrix.diagonal().add_(alpha)
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            del factor
            matrix.diagonal().add_(max(alpha, 0.1))
            factor = torch.linalg.cholesky(matrix)
        weights = torch.cholesky_solve(
            rhs - total[:, None] * prior[None], factor
        )
        bias = prior - center @ weights
        return weights, bias

    def _capture(self):
        self.graph = None
        if self.device.type != "cuda":
            return
        self.graph_input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.graph_input.zero_()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                rgb = self.graph_input.permute(0, 3, 1, 2).float() / 255.0
                result = self._kernel(self._encode_rgb(rgb)) @ self.weights + self.bias
                self.graph_output = result.argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            rgb = self.graph_input.permute(0, 3, 1, 2).float() / 255.0
            result = self._kernel(self._encode_rgb(rgb)) @ self.weights + self.bias
            self.graph_output = result.argmax(1)
        self.graph = graph

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self.started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            reserve = max(4 * 1024 ** 3, int(total * 0.1))
            available = min(total - reserve, free - reserve)
            if available <= 0:
                raise RuntimeError("Insufficient GPU memory after the required reserve.")
            torch.cuda.set_per_process_memory_fraction(available / total)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.classes, encoded_labels = np.unique(
            np.asarray(y_train), return_inverse=True
        )
        count = len(encoded_labels)
        if count == 0 or len(X_train) != count:
            raise ValueError("Training images and labels must have equal nonzero length.")
        self.cache = OrderedDict()
        self.constant = len(self.classes) == 1
        self.graph = None
        if self.constant:
            return self
        self._geometry()

        sample_count = min(count, 1536)
        selection = self.rng.choice(count, sample_count, replace=False)
        banks = [[], [], []]
        for start in range(0, sample_count, 32):
            images = np.array(X_train[selection[start:start + 32]], copy=True)
            images[::2] = images[::2, :, ::-1, :]
            integral = self._integrals(self._pixels(images))
            for scale in range(3):
                local = self._descriptors(integral, scale).flatten(0, 1)
                if len(local) > 2048:
                    idx = torch.randperm(
                        len(local), device=self.device, generator=self.generator
                    )[:2048]
                    local = local[idx]
                banks[scale].append(local)

        self.models = []
        for scale in range(3):
            local = torch.cat(banks[scale])
            banks[scale].clear()
            if len(local) > 98304:
                idx = torch.randperm(
                    len(local), device=self.device, generator=self.generator
                )[:98304]
                local = local[idx]
            self.models.append(self._fit_dictionary(local))
        del banks, local, integral

        train_indices, valid_indices = self._split(encoded_labels)
        anchor_count = min(self.landmarks, len(train_indices))
        if self.device.type == "cpu":
            anchor_count = min(anchor_count, 2048)
        anchor_indices = train_indices[:anchor_count]
        first = self._encode(X_train[anchor_indices[:min(32, anchor_count)]])
        self.anchors = torch.empty(
            (anchor_count, first.shape[1]),
            device=self.device, dtype=torch.float32,
        )
        self.anchors[:len(first)] = first
        for start in range(len(first), anchor_count, 32):
            indices = anchor_indices[start:start + 32]
            self.anchors[start:start + len(indices)] = self._encode(X_train[indices])
        del first

        kernel_mm = self._kernel(self.anchors)
        kernel_mm = (kernel_mm + kernel_mm.T) * 0.5
        kernel_mm.diagonal().add_(0.003)
        factor = torch.linalg.cholesky(kernel_mm)
        del kernel_mm

        mapped = torch.empty(
            (count, anchor_count), device=self.device, dtype=torch.float32
        )
        for start in range(0, count, 64):
            stop = min(start + 64, count)
            fisher = self._encode(X_train[start:stop])
            cross = self._kernel(fisher)
            mapped[start:stop] = torch.linalg.solve_triangular(
                factor, cross.T, upper=False
            ).T
        del fisher, cross

        labels = torch.as_tensor(
            encoded_labels, device=self.device, dtype=torch.long
        )
        gram, rhs, total, counts = self._statistics(mapped, labels, train_indices)

        if self.ridge is None and len(valid_indices):
            vi = torch.as_tensor(valid_indices, device=self.device)
            validation = mapped[vi]
            validation_labels = labels[vi]
            best = None
            selected = 1.0
            for alpha in (0.1, 0.3, 1.0, 3.0, 10.0):
                weights, bias = self._solve(gram, rhs, total, counts, alpha)
                scores = validation @ weights + bias
                accuracy = int((scores.argmax(1) == validation_labels).sum())
                mse = float(
                    scores.square().sum(1).mean()
                    - 2 * scores.gather(1, validation_labels[:, None]).mean()
                )
                criterion = (accuracy, -mse)
                if best is None or criterion > best:
                    best = criterion
                    selected = alpha
                del weights, bias, scores
                if time.monotonic() - self.started > 3400:
                    break
            del validation, validation_labels, vi
        else:
            selected = 1.0 if self.ridge is None else max(float(self.ridge), 1e-5)

        if len(valid_indices):
            for start in range(0, len(valid_indices), 1024):
                idx = torch.as_tensor(
                    valid_indices[start:start + 1024], device=self.device
                )
                block = mapped[idx]
                target = torch.zeros(
                    (len(idx), len(self.classes)), device=self.device
                )
                target.scatter_(1, labels[idx, None], 1)
                gram.addmm_(block.T, block)
                rhs.addmm_(block.T, target)
                total += block.sum(0)
                counts += target.sum(0)
            del block, target, idx

        self.selected_ridge = selected * count / max(len(train_indices), 1)
        weights, self.bias = self._solve(
            gram, rhs, total, counts, self.selected_ridge
        )
        self.weights = torch.linalg.solve_triangular(
            factor.T, weights, upper=True
        ).contiguous()
        del mapped, labels, gram, rhs, total, counts, weights, factor
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self._capture()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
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
                label = self.cache[key]
                self.cache.move_to_end(key)
                return np.asarray([label], dtype=self.classes.dtype)
            if self.graph is not None:
                self.graph_input.copy_(torch.from_numpy(np.ascontiguousarray(images)))
                self.graph.replay()
                index = int(self.graph_output.item())
            else:
                scores = self._kernel(self._encode(images)) @ self.weights + self.bias
                index = int(scores.argmax(1).item())
            label = self.classes[index]
            self.cache[key] = label
            if len(self.cache) > 2048:
                self.cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 32):
            stop = min(start + 32, len(images))
            scores = (
                self._kernel(self._encode(images[start:stop])) @ self.weights
                + self.bias
            )
            indices = scores.argmax(1).cpu().numpy()
            result[start:stop] = self.classes[indices]
        return result
