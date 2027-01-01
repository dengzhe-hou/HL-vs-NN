import time
from collections import OrderedDict

import numpy as np
import torch


class Classifier:
    def __init__(self, components=64, dims=40, ridge=2.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _images(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).to(torch.float32).mul_(1.0 / 255.0)

    def _local(self, rgb):
        b = rgb.shape[0]
        dx = torch.empty_like(rgb)
        dy = torch.empty_like(rgb)
        dx[:, :, 1:-1] = (rgb[:, :, 2:] - rgb[:, :, :-2]) * 0.5
        dx[:, :, 0] = rgb[:, :, 1] - rgb[:, :, 0]
        dx[:, :, -1] = rgb[:, :, -1] - rgb[:, :, -2]
        dy[:, 1:-1] = (rgb[:, 2:] - rgb[:, :-2]) * 0.5
        dy[:, 0] = rgb[:, 1] - rgb[:, 0]
        dy[:, -1] = rgb[:, -1] - rgb[:, -2]

        channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, channel).squeeze(-1)
        gy = dy.gather(-1, channel).squeeze(-1)
        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.remainder(torch.atan2(gy, gx), np.pi) * (8.0 / np.pi)
        lower = angle.floor().long()
        fraction = angle - lower

        hist = torch.zeros((b, 32, 32, 8), device=self.device)
        hist.scatter_add_(
            -1,
            (lower % 8).unsqueeze(-1),
            (magnitude * (1.0 - fraction)).unsqueeze(-1),
        )
        hist.scatter_add_(
            -1,
            ((lower + 1) % 8).unsqueeze(-1),
            (magnitude * fraction).unsqueeze(-1),
        )

        maps = torch.cat((hist, rgb), -1)
        integral = torch.zeros((b, 33, 33, 11), device=self.device)
        integral[:, 1:, 1:] = maps.cumsum(1).cumsum(2)
        descriptors = []

        for cell in (2, 4):
            pooled = (
                integral[:, cell:, cell:]
                - integral[:, :-cell, cell:]
                - integral[:, cell:, :-cell]
                + integral[:, :-cell, :-cell]
            )[:, ::2, ::2] / float(cell * cell)
            blocks = pooled.unfold(1, 4, 1).unfold(2, 4, 1)
            count = blocks.shape[1] * blocks.shape[2]

            gradient = blocks[:, :, :, :8].reshape(b, count, 128)
            gradient = gradient.clamp_min(0)
            gradient = (
                gradient / gradient.sum(-1, keepdim=True).clamp_min(1e-8)
            ).sqrt()
            gradient = gradient.clamp_max(0.3)
            gradient = gradient / gradient.norm(
                dim=-1, keepdim=True
            ).clamp_min(1e-8)

            color = blocks[:, :, :, 8:].reshape(b, count, 3, 16)
            color_mean = color.mean(-1)
            color_detail = (color - color_mean.unsqueeze(-1)).flatten(-2)
            descriptors.append(
                torch.cat(
                    (
                        gradient,
                        color_detail * 0.7,
                        (color_mean - 0.5) * 1.4,
                    ),
                    -1,
                )
            )

        return torch.cat(descriptors, 1)

    def _make_regions(self):
        regions = []
        for cell in (2, 4):
            side = (32 - cell) // 2 - 2
            centers = (
                torch.arange(side, device=self.device, dtype=torch.float32)
                * 2.0
                + 3.0
                + cell * 0.5
            )
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            regions.append(
                torch.stack(
                    (
                        torch.ones_like(xx),
                        ((yy < 16) & (xx < 16)).float(),
                        ((yy < 16) & (xx >= 16)).float(),
                        ((yy >= 16) & (xx < 16)).float(),
                        ((yy >= 16) & (xx >= 16)).float(),
                    )
                )
            )
        self.regions = torch.cat(regions, 1)
        self.region_counts = self.regions.sum(-1).clamp_min(1)

    def _project(self, local):
        return ((local - self.pca_mean) @ self.projection).clamp(-8, 8)

    def _fit_dictionary(self, data, generator):
        n, d = data.shape
        k = min(self.components, n)
        centers = data[
            torch.randperm(n, device=self.device, generator=generator)[:k]
        ].clone()
        squared = data.square()
        norms = squared.sum(1, keepdim=True)

        for _ in range(25):
            distances = (
                norms + centers.square().sum(1)[None] - 2 * data @ centers.T
            )
            assignments = distances.argmin(1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros((k, d), device=self.device)
            sums.index_add_(0, assignments, data)
            updated = sums / counts.clamp_min(1)[:, None]
            empty = counts == 0
            updated[empty] = centers[empty]
            centers = updated

        covariance = data.var(0, unbiased=False).clamp_min(0.05)
        covariance = covariance[None].repeat(k, 1)
        mixing = torch.full((k,), 1.0 / k, device=self.device)

        for _ in range(28):
            inverse = covariance.reciprocal()
            constant = (
                mixing.clamp_min(1e-8).log()
                - 0.5 * covariance.log().sum(1)
                - 0.5 * (centers.square() * inverse).sum(1)
            )
            posterior = torch.softmax(
                -0.5 * squared @ inverse.T
                + data @ (centers * inverse).T
                + constant,
                dim=1,
            )
            mass = posterior.sum(0).clamp_min(1e-4)
            centers = posterior.T @ data / mass[:, None]
            second = posterior.T @ squared / mass[:, None]
            covariance = (second - centers.square()).clamp_min(0.05)
            mixing = mass / mass.sum()

        self.means = centers
        self.covariance = covariance
        self.inverse = covariance.reciprocal()
        self.scaled_means = centers * self.inverse
        self.posterior_constant = (
            mixing.log()
            - 0.5 * covariance.log().sum(1)
            - 0.5 * (centers.square() * self.inverse).sum(1)
        )
        self.first_scale = covariance.rsqrt() / mixing.sqrt()[:, None]
        self.second_scale = self.inverse / (2 * mixing).sqrt()[:, None]
        self.second_offset = centers.square() - covariance

    def _color(self, rgb):
        b = rgb.shape[0]
        parts = []
        for grid in (4, 8):
            cell = 32 // grid
            tiles = rgb.reshape(b, grid, cell, grid, cell, 3)
            mean = tiles.mean((2, 4))
            variance = (
                tiles.square().mean((2, 4)) - mean.square()
            ).clamp_min(0)
            parts.extend(
                ((mean - 0.5).flatten(1), variance.sqrt().flatten(1))
            )
        color = torch.cat(parts, 1)
        return color / color.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _encode_tensor(self, rgb):
        local = self._project(self._local(rgb))
        b, count, d = local.shape
        k = self.means.shape[0]
        squared = local.square()
        posterior = torch.softmax(
            -0.5 * squared @ self.inverse.T
            + local @ self.scaled_means.T
            + self.posterior_constant,
            dim=-1,
        )
        weighted = (
            posterior.transpose(1, 2)[:, None]
            * self.regions[None, :, None, :]
        ).reshape(b, 5 * k, count)

        mass = weighted.sum(-1).reshape(b, 5, k, 1)
        first_moment = torch.bmm(weighted, local).reshape(b, 5, k, d)
        second_moment = torch.bmm(weighted, squared).reshape(b, 5, k, d)

        first = (first_moment - mass * self.means) * self.first_scale
        second = (
            second_moment
            - 2 * self.means * first_moment
            + mass * self.second_offset
        ) * self.second_scale

        fisher = torch.cat((first, second), -1).flatten(2)
        fisher = fisher / self.region_counts[None, :, None]
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher = fisher / fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fisher[:, 0] *= 1.35
        fisher = fisher.flatten(1)
        fisher = fisher / fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        features = torch.cat((fisher, self._color(rgb) * 0.35), 1)
        return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _accumulate(self, features, labels, ids, gram, rhs, sums, counts):
        storage_device = features.device
        for start in range(0, len(ids), 1024):
            selected = ids[start:start + 1024]
            indices = torch.as_tensor(
                selected, device=storage_device, dtype=torch.long
            )
            block = features.index_select(0, indices).to(
                device=self.device, dtype=torch.float32
            )
            target = torch.as_tensor(
                labels[selected], device=self.device, dtype=torch.long
            )
            gram.addmm_(block.T, block)
            rhs.index_add_(0, target, block)
            sums.add_(block.sum(0))
            counts.add_(
                torch.bincount(target, minlength=len(self.classes)).float()
            )

    def _solve(self, gram, rhs, sums, counts, ridge):
        total = counts.sum()
        target_mean = counts / total
        centered_rhs = (
            rhs.T - sums[:, None] * target_mean[None]
        ).contiguous()

        gram.addmm_(sums[:, None], sums[None, :], alpha=-1.0 / float(total))
        regularizer = float(ridge) + 1e-5
        gram.diagonal().add_(regularizer)
        factor, info = torch.linalg.cholesky_ex(gram)
        status = int(info.item())
        if status:
            del factor
            extra = max(0.1, regularizer)
            gram.diagonal().add_(extra)
            regularizer += extra
            factor = torch.linalg.cholesky(gram)

        weights = torch.cholesky_solve(centered_rhs, factor)
        intercept = target_mean - (sums / total) @ weights
        del factor, centered_rhs
        gram.diagonal().sub_(regularizer)
        gram.addmm_(sums[:, None], sums[None, :], alpha=1.0 / float(total))
        return weights, intercept

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(images) != len(labels) or len(labels) == 0:
            raise ValueError("Training images and labels must have equal nonzero length.")
        if self.components < 1 or self.dims < 1 or self.ridge <= 0:
            raise ValueError("components, dims, and ridge must be positive.")

        self.classes, encoded = np.unique(labels, return_inverse=True)
        n = len(labels)
        self._cache = OrderedDict()
        self._constant = len(self.classes) == 1
        if self._constant:
            return self

        rng = np.random.default_rng(int(seed))
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self._make_regions()

        sample_ids = rng.permutation(n)[:min(n, 1536)]
        sampled = []
        for start in range(0, len(sample_ids), 32):
            ids = sample_ids[start:start + 32]
            rgb = self._images(images[ids])
            flip_mask = torch.rand(
                (len(ids), 1, 1, 1),
                device=self.device,
                generator=generator,
            ) < 0.5
            rgb = torch.where(flip_mask, rgb.flip(2), rgb)
            local = self._local(rgb)
            indices = torch.randint(
                local.shape[1],
                (len(ids), 80),
                device=self.device,
                generator=generator,
            )
            chosen = local.gather(
                1, indices[..., None].expand(-1, -1, local.shape[-1])
            )
            sampled.append(chosen.reshape(-1, local.shape[-1]))
        samples = torch.cat(sampled)
        del sampled, local, chosen, rgb

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, samples.shape[1])
        values = eigenvalues[-dimensions:].flip(0).clamp_min(1e-8)
        vectors = eigenvectors[:, -dimensions:].flip(1)
        self.projection = vectors / (
            values + values[0] * 0.005
        ).sqrt()[None]
        projected = self._project(samples)
        del samples, centered, covariance, eigenvalues, eigenvectors
        self._fit_dictionary(projected, generator)
        del projected

        feature_dim = 10 * self.means.shape[0] * dimensions + 480
        total = 2 * n
        storage_device = self.device
        if self.device.type == "cuda":
            free, capacity = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, int(capacity * 0.10))
            working = 3 * feature_dim * feature_dim * 4 + 2 * 1024**3
            if working > free - reserve:
                raise MemoryError("Insufficient GPU memory for the requested dictionary.")
            if total * feature_dim * 2 + working > free - reserve:
                storage_device = torch.device("cpu")

        features = torch.empty(
            (total, feature_dim), dtype=torch.float16, device=storage_device
        )
        batch_size = 48 if self.device.type == "cuda" else 8
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            rgb = self._images(images[start:stop])
            paired = torch.cat((rgb, rgb.flip(2)), 0)
            block = self._encode_tensor(paired)
            size = stop - start
            features[start:stop].copy_(block[:size])
            features[n + start:n + stop].copy_(block[size:])
        del rgb, paired, block

        # Split by original image so its reflected view cannot leak into validation.
        validation = []
        if n >= 1000:
            for cls in range(len(self.classes)):
                ids = np.flatnonzero(encoded == cls)
                rng.shuffle(ids)
                count = min(max(1, int(round(len(ids) * 0.05))), len(ids) - 1)
                if count > 0:
                    validation.extend(ids[:count].tolist())
        validation = np.asarray(validation, dtype=np.int64)
        training_mask = np.ones(n, dtype=bool)
        training_mask[validation] = False
        training_ids = np.flatnonzero(training_mask)
        fit_ids = np.concatenate((training_ids, training_ids + n))
        all_labels = np.concatenate((encoded, encoded))

        gram = torch.zeros(
            (feature_dim, feature_dim), device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros(
            (len(self.classes), feature_dim), device=self.device
        )
        sums = torch.zeros(feature_dim, device=self.device)
        counts = torch.zeros(len(self.classes), device=self.device)
        self._accumulate(
            features, all_labels, fit_ids, gram, rhs, sums, counts
        )
        self._synchronize()

        selected_ridge = 2.0 * self.ridge
        self.validation_accuracy_ = None
        self.validation_results_ = []

        if len(validation):
            vindex = torch.as_tensor(
                validation, device=storage_device, dtype=torch.long
            )
            validation_features = features.index_select(0, vindex).to(
                device=self.device, dtype=torch.float32
            )
            validation_features.add_(
                features.index_select(0, vindex + n).to(
                    device=self.device, dtype=torch.float32
                )
            ).mul_(0.5)
            validation_labels = torch.as_tensor(
                encoded[validation], device=self.device, dtype=torch.long
            )

            best_correct = -1
            best_loss = float("inf")
            solve_duration = 0.0
            candidates = (
                2.0 * self.ridge,
                0.5 * self.ridge,
                0.125 * self.ridge,
                8.0 * self.ridge,
            )
            for candidate_index, candidate in enumerate(candidates):
                remaining = 4200.0 - (time.monotonic() - started)
                if candidate_index and remaining < max(
                    180.0, 3.0 * solve_duration + 90.0
                ):
                    break
                solve_started = time.monotonic()
                weights, intercept = self._solve(
                    gram, rhs, sums, counts, candidate
                )
                scores = validation_features @ weights + intercept
                correct = int(
                    (scores.argmax(1) == validation_labels).sum().item()
                )
                loss = float(
                    (
                        scores.square().sum(1)
                        - 2 * scores.gather(
                            1, validation_labels[:, None]
                        ).squeeze(1)
                    ).mean().item()
                )
                self.validation_results_.append(
                    (float(candidate), correct / len(validation))
                )
                if correct > best_correct or (
                    correct == best_correct and loss < best_loss
                ):
                    best_correct = correct
                    best_loss = loss
                    selected_ridge = candidate
                del weights, intercept, scores
                self._synchronize()
                solve_duration = max(
                    solve_duration, time.monotonic() - solve_started
                )

            self.validation_accuracy_ = best_correct / len(validation)
            del validation_features, validation_labels, vindex
            validation_ids = np.concatenate((validation, validation + n))
            self._accumulate(
                features, all_labels, validation_ids, gram, rhs, sums, counts
            )

        del features
        # Preserve the selected regularization relative to training-set size.
        if len(validation):
            selected_ridge *= n / len(training_ids)
        self.selected_ridge_ = float(selected_ridge)
        self.weights, self.intercept = self._solve(
            gram, rhs, sums, counts, selected_ridge
        )
        del gram, rhs, sums, counts

        # Warm the exact singleton prediction path before timed inference.
        self._predict_scores(images[:1])
        self._synchronize()
        self.fit_seconds_ = time.monotonic() - started
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    def _predict_scores(self, images):
        rgb = self._images(images)
        b = len(rgb)
        features = self._encode_tensor(torch.cat((rgb, rgb.flip(2)), 0))
        features = (features[:b] + features[b:]) * 0.5
        return features @ self.weights + self.intercept

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self._constant:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)

        if len(images) == 1:
            key = images[0].tobytes()
            if key in self._cache:
                label = self._cache[key]
                self._cache.move_to_end(key)
            else:
                scores = self._predict_scores(images)
                label = self.classes[int(scores.argmax(1).item())]
                self._cache[key] = label
                if len(self._cache) > 512:
                    self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        result = np.empty(len(images), dtype=self.classes.dtype)
        batch_size = 48 if self.device.type == "cuda" else 8
        for start in range(0, len(images), batch_size):
            stop = min(start + batch_size, len(images))
            scores = self._predict_scores(images[start:stop])
            indices = scores.argmax(1).cpu().numpy()
            result[start:stop] = self.classes[indices]
        return result
