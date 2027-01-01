import math
import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=24, ridge=10.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _images(self, images):
        a = np.ascontiguousarray(images)
        return torch.as_tensor(a, device=self.device).permute(0, 3, 1, 2).float().div_(255.0)

    def _maps(self, images):
        x = self._images(images)
        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, :, 1:-1] = (x[:, :, :, 2:] - x[:, :, :, :-2]) * 0.5
        dx[:, :, :, 0] = x[:, :, :, 1] - x[:, :, :, 0]
        dx[:, :, :, -1] = x[:, :, :, -1] - x[:, :, :, -2]
        dy[:, :, 1:-1] = (x[:, :, 2:] - x[:, :, :-2]) * 0.5
        dy[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        dy[:, :, -1] = x[:, :, -1] - x[:, :, -2]

        channel = (dx.square() + dy.square()).argmax(1, keepdim=True)
        gx = dx.gather(1, channel).squeeze(1)
        gy = dy.gather(1, channel).squeeze(1)
        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        orientation = torch.remainder(torch.atan2(gy, gx), math.pi) * (8.0 / math.pi)
        lower = orientation.floor().long()
        fraction = orientation - lower
        hist = torch.zeros(
            (len(x), 8, 32, 32), dtype=torch.float32, device=self.device
        )
        hist.scatter_add_(
            1, (lower % 8).unsqueeze(1), (magnitude * (1.0 - fraction)).unsqueeze(1)
        )
        hist.scatter_add_(
            1, ((lower + 1) % 8).unsqueeze(1), (magnitude * fraction).unsqueeze(1)
        )
        return x, hist

    def _local(self, rgb, hist, cell):
        b = len(rgb)
        size = 32 // cell
        h = hist.reshape(b, 8, size, cell, size, cell).mean((3, 5))
        c = rgb.reshape(b, 3, size, cell, size, cell).mean((3, 5))
        h = h.unfold(2, 4, 1).unfold(3, 4, 1)
        c = c.unfold(2, 4, 1).unfold(3, 4, 1)
        h = h.permute(0, 2, 3, 4, 5, 1).reshape(b, -1, 128)
        c = c.permute(0, 2, 3, 4, 5, 1).reshape(b, -1, 16, 3)

        h = h / h.square().sum(-1, keepdim=True).add(1e-7).sqrt()
        h = h.clamp_max(0.2)
        h = h / h.square().sum(-1, keepdim=True).add(1e-7).sqrt()

        means = c.mean(2)
        centered = c - c.mean((2, 3), keepdim=True)
        contrast = centered.square().mean((2, 3), keepdim=True).add(0.01).sqrt()
        color = (centered / contrast).flatten(2) * 0.12
        return torch.cat((h, color, (means - 0.5) * 0.5), dim=-1)

    def _project(self, local, model):
        z = (local - model["center"]) @ model["projection"]
        return z.clamp(-6.0, 6.0)

    def _responsibilities(self, z, model):
        flat = z.reshape(-1, z.shape[-1])
        logits = (
            flat @ model["linear"].T
            - 0.5 * flat.square() @ model["precision"].T
            + model["constant"]
        )
        return logits.softmax(-1).reshape(*z.shape[:-1], -1)

    def _refresh_gmm(self, model):
        variance = model["variance"]
        mean = model["mean"]
        precision = variance.reciprocal()
        model["precision"] = precision
        model["linear"] = mean * precision
        model["constant"] = (
            model["weight"].log()
            - 0.5 * variance.log().sum(1)
            - 0.5 * (mean.square() * precision).sum(1)
        )

    def _fit_dictionary(self, samples, generator):
        center = samples.mean(0)
        centered = samples - center
        covariance = centered.T @ centered / max(len(samples) - 1, 1)
        values, vectors = torch.linalg.eigh(covariance)
        dim = min(self.dims, samples.shape[1])
        values = values[-dim:].clamp_min(1e-5)
        projection = vectors[:, -dim:] * values.rsqrt().unsqueeze(0)
        model = {"center": center, "projection": projection}
        z = self._project(samples, model)
        count = len(z)
        k = min(self.components, count)
        selected = torch.randperm(count, generator=generator, device=self.device)[:k]
        means = z[selected].clone()

        for _ in range(15):
            distance = (
                z.square().sum(1, keepdim=True)
                + means.square().sum(1).unsqueeze(0)
                - 2.0 * z @ means.T
            )
            assignments = distance.argmin(1)
            membership = torch.zeros((count, k), device=self.device)
            membership.scatter_(1, assignments[:, None], 1.0)
            mass = membership.sum(0)
            updated = membership.T @ z / mass.clamp_min(1.0)[:, None]
            means = torch.where((mass > 0)[:, None], updated, means)

        model["mean"] = means
        model["variance"] = torch.ones_like(means)
        model["weight"] = torch.full((k,), 1.0 / k, device=self.device)
        self._refresh_gmm(model)

        for _ in range(30):
            q = self._responsibilities(z, model)
            mass = q.sum(0).clamp_min(1e-3)
            mean = q.T @ z / mass[:, None]
            variance = q.T @ z.square() / mass[:, None] - mean.square()
            model["mean"] = mean
            model["variance"] = variance.clamp_min(0.04)
            model["weight"] = mass / mass.sum()
            self._refresh_gmm(model)

        model["inverse_std"] = model["variance"].rsqrt()
        model["inverse_weight"] = model["weight"].rsqrt()
        return model

    def _spatial_masks(self, cell):
        side = 32 // cell - 3
        positions = (torch.arange(side, device=self.device).float() + 2.0) * cell
        yy, xx = torch.meshgrid(positions, positions, indexing="ij")
        xx = xx.flatten()
        yy = yy.flatten()
        masks = [
            torch.ones_like(xx),
            ((yy < 16) & (xx < 16)).float(),
            ((yy < 16) & (xx >= 16)).float(),
            ((yy >= 16) & (xx < 16)).float(),
            ((yy >= 16) & (xx >= 16)).float(),
        ]
        return torch.stack(masks, dim=0)

    def _fisher(self, local, model):
        z = self._project(local, model)
        q = self._responsibilities(z, model)
        weighted = q[:, None] * model["masks"][None, :, :, None]
        mass = weighted.sum(2)
        transposed = weighted.transpose(2, 3)
        first_moment = torch.matmul(transposed, z[:, None])
        second_moment = torch.matmul(transposed, z.square()[:, None])

        mean = model["mean"][None, None]
        variance = model["variance"][None, None]
        first = (
            (first_moment - mass[..., None] * mean)
            * model["inverse_std"][None, None]
            * model["inverse_weight"][None, None, :, None]
        )
        second = (
            (
                second_moment
                - 2.0 * mean * first_moment
                + mass[..., None] * (mean.square() - variance)
            )
            / variance
            * model["inverse_weight"][None, None, :, None]
            * (1.0 / math.sqrt(2.0))
        )
        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = fv.sign() * fv.abs().sqrt()
        fv = fv / fv.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        fv = fv * self.region_weights
        return fv.flatten(1)

    def _color_features(self, rgb):
        features = []
        for side in (2, 4, 8):
            step = 32 // side
            pooled = rgb.reshape(len(rgb), 3, side, step, side, step).mean((3, 5))
            features.append((pooled.flatten(1) - 0.5) / math.sqrt(3 * side * side))
        feature = torch.cat(features, dim=1)
        return feature * 1.5

    def _encode(self, images):
        rgb, hist = self._maps(images)
        parts = [
            self._fisher(self._local(rgb, hist, cell), model)
            for cell, model in zip(self.cells, self.models)
        ]
        parts.append(self._color_features(rgb))
        parts.append(torch.ones((len(rgb), 1), device=self.device))
        return torch.cat(parts, dim=1)

    def _solve(self, gram, rhs, regularization):
        regularized_gram = gram.clone()
        regularized_gram.diagonal().add_(regularization)
        regularized_gram[-1, -1] -= regularization * 0.999
        factor = torch.linalg.cholesky(regularized_gram)
        return torch.cholesky_solve(rhs, factor)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        X_train = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.cache = OrderedDict()
        self.cells = (2, 4)
        self.models = []
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self.region_weights = torch.tensor(
            [math.sqrt(0.5)] + [math.sqrt(0.125)] * 4,
            device=self.device,
        )[None, :, None]

        n = len(labels)
        sample_indices = rng.permutation(n)[:min(n, 2048)]
        samples = [[], []]
        for start in range(0, len(sample_indices), 64):
            rgb, hist = self._maps(X_train[sample_indices[start:start + 64]])
            for branch, cell in enumerate(self.cells):
                local = self._local(rgb, hist, cell).flatten(0, 1)
                take = min(len(local), 4096)
                indices = torch.randperm(
                    len(local), generator=generator, device=self.device
                )[:take]
                samples[branch].append(local[indices])

        for branch, cell in enumerate(self.cells):
            local = torch.cat(samples[branch], dim=0)
            samples[branch] = []
            if len(local) > 120000:
                indices = torch.randperm(
                    len(local), generator=generator, device=self.device
                )[:120000]
                local = local[indices]
            model = self._fit_dictionary(local, generator)
            model["masks"] = self._spatial_masks(cell)
            self.models.append(model)
            del local

        probe = self._encode(X_train[:1])
        dimension = probe.shape[1]
        del probe
        features = torch.empty(
            (2 * n, dimension), device=self.device, dtype=torch.float32
        )
        batch_size = 128
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            batch = X_train[start:stop]
            features[start:stop] = self._encode(batch)
            features[n + start:n + stop] = self._encode(
                np.ascontiguousarray(batch[:, :, ::-1, :])
            )

        targets = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        augmented_targets = torch.cat((targets, targets))
        rhs = torch.zeros(
            (dimension, len(self.classes)), device=self.device, dtype=torch.float32
        )
        for start in range(0, 2 * n, 2048):
            stop = min(start + 2048, 2 * n)
            indicator = torch.zeros(
                (stop - start, len(self.classes)), device=self.device
            )
            indicator.scatter_(1, augmented_targets[start:stop, None], 1.0)
            rhs.addmm_(features[start:stop].T, indicator)

        gram = torch.zeros((dimension, dimension), device=self.device)
        for start in range(0, 2 * n, 4096):
            block = features[start:start + 4096]
            gram.addmm_(block.T, block)

        validation_parts = []
        if n >= 1000:
            for label in range(len(self.classes)):
                indices = np.flatnonzero(encoded == label)
                rng.shuffle(indices)
                count = max(1, len(indices) // 10) if len(indices) > 1 else 0
                validation_parts.append(indices[:count])
        validation_indices = (
            np.concatenate(validation_parts)
            if validation_parts else np.empty(0, dtype=np.int64)
        )

        selected_ridge = max(self.ridge, 1e-4)
        if len(validation_indices) and time.monotonic() - started < 2800:
            validation = torch.as_tensor(validation_indices, device=self.device)
            held_features = torch.cat(
                (features[validation], features[n + validation]), dim=0
            )
            held_targets = torch.cat((targets[validation], targets[validation]))
            held_indicator = torch.zeros(
                (len(held_targets), len(self.classes)), device=self.device
            )
            held_indicator.scatter_(1, held_targets[:, None], 1.0)

            training_gram = gram.clone()
            training_gram.addmm_(held_features.T, held_features, alpha=-1.0)
            training_rhs = rhs - held_features.T @ held_indicator
            validation_features = (
                features[validation] + features[n + validation]
            ) * 0.5

            best_accuracy = -1.0
            candidates = sorted(set(
                [max(self.ridge * 0.1, 1e-4),
                 max(self.ridge, 1e-4),
                 max(self.ridge * 10.0, 1e-4)]
            ))
            for regularization in candidates:
                weights = self._solve(training_gram, training_rhs, regularization)
                predictions = (validation_features @ weights).argmax(1)
                accuracy = (
                    predictions == targets[validation]
                ).float().mean().item()
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    selected_ridge = regularization
                del weights
                if time.monotonic() - started > 3500:
                    break

            selected_ridge *= n / (n - len(validation_indices))
            del training_gram, training_rhs, held_features, held_indicator
            del validation_features

        del features
        self.weights = self._solve(gram, rhs, selected_ridge).contiguous()
        self.selected_ridge_ = selected_ridge
        del gram, rhs
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        pending_indices = []
        pending_keys = []
        for i in range(len(images)):
            key = images[i].tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                pending_indices.append(i)
                pending_keys.append(key)

        for start in range(0, len(pending_indices), 128):
            indices = pending_indices[start:start + 128]
            batch = np.ascontiguousarray(images[indices])
            scores = self._encode(batch) @ self.weights
            flipped = np.ascontiguousarray(batch[:, :, ::-1, :])
            scores.add_(self._encode(flipped) @ self.weights)
            predictions = self.classes[scores.argmax(1).cpu().numpy()]
            for offset, (index, label) in enumerate(zip(indices, predictions)):
                result[index] = label
                key = pending_keys[start + offset]
                self.cache[key] = label
                self.cache.move_to_end(key)
                if len(self.cache) > 4096:
                    self.cache.popitem(last=False)

        return result
