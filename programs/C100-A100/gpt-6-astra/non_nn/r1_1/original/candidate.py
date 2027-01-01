import numpy as np
import torch
import math
import time


class Classifier:
    def __init__(self, components=32, dims=48, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _descriptors(self, images):
        rgb = torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).float().div_(255.0)
        gray = rgb.sqrt()
        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = (gray[:, :, 2:] - gray[:, :, :-2]) * 0.5
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]

        channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, channel).squeeze(-1)
        gy = dy.gather(-1, channel).squeeze(-1)
        magnitude = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.remainder(torch.atan2(gy, gx) * (4.0 / math.pi), 8.0)
        lower = angle.floor().long()
        fraction = angle - lower
        hist = torch.zeros(
            (*angle.shape, 8), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(
            -1, lower.unsqueeze(-1), (magnitude * (1.0 - fraction)).unsqueeze(-1)
        )
        hist.scatter_add_(
            -1, ((lower + 1) % 8).unsqueeze(-1),
            (magnitude * fraction).unsqueeze(-1)
        )
        pixels = torch.cat((hist, rgb), dim=-1)
        descriptors = []
        for cell, stride in ((2, 2), (4, 1)):
            grid = 32 // cell
            pooled = pixels.reshape(
                len(rgb), grid, cell, grid, cell, 11
            ).mean((2, 4))
            blocks = pooled.unfold(1, 4, stride).unfold(2, 4, stride)
            blocks = blocks.permute(0, 1, 2, 4, 5, 3).reshape(
                len(rgb), -1, 16, 11
            )
            h = blocks[..., :8].reshape(len(rgb), -1, 128)
            h = (h / h.sum(-1, keepdim=True).clamp_min(1e-8)).sqrt()
            color = blocks[..., 8:]
            centered = color - color.mean(-2, keepdim=True)
            contrast = centered.square().mean(
                (-2, -1), keepdim=True
            ).add(0.01).sqrt()
            local_color = centered / contrast
            descriptors.append(torch.cat(
                (
                    h,
                    0.35 * color.flatten(-2),
                    0.15 * local_color.flatten(-2)
                ),
                dim=-1
            ))
        return torch.cat(descriptors, dim=1)

    def _project(self, descriptors):
        return ((descriptors - self.pca_mean) @ self.projection).clamp(-6, 6)

    def _posterior(self, x):
        logits = (
            x @ self.mean_precision.T
            - 0.5 * (x.square() @ self.precision.T)
            + self.log_constant
        )
        return logits.softmax(-1)

    def _update_constants(self):
        self.precision = self.variances.reciprocal()
        self.mean_precision = self.means * self.precision
        self.log_constant = (
            self.mixture_weights.log()
            - 0.5 * self.variances.log().sum(-1)
            - 0.5 * (self.means.square() * self.precision).sum(-1)
        )
        self.inv_std = self.variances.rsqrt()

    def _learn_dictionary(self, local, generator):
        self.pca_mean = local.mean(0)
        centered = local - self.pca_mean
        covariance = centered.T @ centered / len(centered)
        values, vectors = torch.linalg.eigh(covariance)
        d = min(self.dims, local.shape[1])
        values = values[-d:].flip(0)
        vectors = vectors[:, -d:].flip(1)
        self.projection = vectors / (
            values + 0.001 * values.max()
        ).clamp_min(1e-8).sqrt()
        self.dims_ = d
        x = self._project(local)
        del centered, covariance, local

        k = min(self.components, len(x))
        self.components_ = k
        sample_count = min(40000, len(x))
        selection = torch.randperm(
            len(x), generator=generator, device=self.device
        )[:sample_count]
        sample = x[selection]
        centers = [sample[0].clone()]
        distance = (sample - centers[0]).square().sum(-1)
        for _ in range(1, k):
            probabilities = distance.clamp_min(1e-10)
            index = torch.multinomial(
                probabilities, 1, generator=generator
            ).item()
            centers.append(sample[index].clone())
            distance = torch.minimum(
                distance, (sample - centers[-1]).square().sum(-1)
            )
        means = torch.stack(centers)
        for _ in range(18):
            distances = (
                sample.square().sum(-1, keepdim=True)
                - 2 * sample @ means.T
                + means.square().sum(-1)[None]
            )
            assignments = distances.argmin(-1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignments, sample)
            updated = sums / counts.clamp_min(1)[:, None]
            means = torch.where(counts[:, None] > 0, updated, means)

        self.means = means
        self.variances = torch.ones_like(means)
        self.mixture_weights = torch.full(
            (k,), 1.0 / k, device=self.device
        )
        for _ in range(24):
            self._update_constants()
            counts = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(means)
            squares = torch.zeros_like(means)
            for start in range(0, len(x), 16384):
                batch = x[start:start + 16384]
                q = self._posterior(batch)
                counts += q.sum(0)
                sums.addmm_(q.T, batch)
                squares.addmm_(q.T, batch.square())
            counts.clamp_min_(1e-5)
            self.means = sums / counts[:, None]
            self.variances = (
                squares / counts[:, None] - self.means.square()
            ).clamp_min(0.035)
            self.mixture_weights = counts / counts.sum()
        self._update_constants()

        coordinates = []
        for cell, stride in ((2, 2), (4, 1)):
            grid = 32 // cell
            axis = (
                torch.arange(0, grid - 3, stride, device=self.device).float()
                + 2.0
            ) / grid
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            coordinates.append(torch.stack((yy.flatten(), xx.flatten()), -1))
        coordinates = torch.cat(coordinates)
        yy, xx = coordinates[:, 0], coordinates[:, 1]
        masks = [torch.ones_like(yy)]
        for row in range(2):
            for col in range(2):
                masks.append(
                    (((yy >= 0.5).long() == row)
                     & ((xx >= 0.5).long() == col)).float()
                )
        self.spatial_masks = torch.stack(masks)
        self.spatial_counts = self.spatial_masks.sum(-1).clamp_min(1)
        self.region_weights = torch.tensor(
            [math.sqrt(0.5)] + [math.sqrt(0.125)] * 4,
            device=self.device
        )

    def _encode(self, images):
        x = self._project(self._descriptors(images))
        q = self._posterior(x)
        regional_q = (
            q.transpose(1, 2)[:, None]
            * self.spatial_masks[None, :, None, :]
        )
        counts = regional_q.sum(-1)
        moments = regional_q @ torch.cat((x, x.square()), -1)[:, None]
        sums, squares = moments.split(self.dims_, dim=-1)

        mean = self.means[None, None]
        first = (sums - counts[..., None] * mean) * self.inv_std
        second = (
            squares - 2.0 * sums * mean
            + counts[..., None] * (mean.square() - self.variances)
        ) * self.precision / math.sqrt(2.0)
        denominator = (
            self.spatial_counts[None, :, None, None]
            * self.mixture_weights.sqrt()[None, None, :, None]
        )
        first = first / denominator
        second = second / denominator
        occupancy = (
            counts / self.spatial_counts[None, :, None]
            - self.mixture_weights[None, None]
        ) / self.mixture_weights.sqrt()[None, None]
        fisher = torch.cat(
            (occupancy[..., None], first, second), dim=-1
        ).flatten(2)
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher = fisher / fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fisher = (
            fisher * self.region_weights[None, :, None]
        ).flatten(1)

        rgb = torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).float().div_(255.0)
        colors = []
        for grid in (4, 8):
            size = 32 // grid
            pooled = rgb.reshape(
                len(rgb), grid, size, grid, size, 3
            ).mean((2, 4)).flatten(1)
            pooled = pooled - 0.5
            pooled = pooled / pooled.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            colors.append(pooled)
        result = torch.cat((fisher, 0.15 * colors[0], 0.15 * colors[1]), -1)
        return result / math.sqrt(1.045)

    def _statistics(self, features, labels, indices=None):
        width = features.shape[1]
        gram = torch.zeros((width, width), device=self.device)
        rhs = torch.zeros((len(self.classes), width), device=self.device)
        total = torch.zeros(width, device=self.device)
        counts = torch.zeros(len(self.classes), device=self.device)
        n = len(features) if indices is None else len(indices)
        for start in range(0, n, 1024):
            if indices is None:
                block = features[start:start + 1024].float()
                target = labels[start:start + 1024]
            else:
                selected = indices[start:start + 1024]
                block = features[selected].float()
                target = labels[selected]
            gram.addmm_(block.T, block)
            rhs.index_add_(0, target, block)
            total += block.sum(0)
            counts += torch.bincount(
                target, minlength=len(self.classes)
            ).float()
        return gram, rhs.T.contiguous(), total, counts, n

    def _solve(self, gram, rhs, total, counts, n, regularization):
        mean = total / n
        target_mean = counts / n
        matrix = gram.clone()
        matrix.addr_(total, total, alpha=-1.0 / n)
        matrix.diagonal().add_(regularization)
        centered_rhs = rhs - total[:, None] * target_mean[None]
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            matrix.diagonal().add_(max(regularization, 0.1))
            factor = torch.linalg.cholesky(matrix)
        weights = torch.cholesky_solve(centered_rhs, factor)
        bias = target_mean - mean @ weights
        return weights, bias

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self.classes, encoded_labels = np.unique(
            np.asarray(y_train), return_inverse=True
        )
        n = len(encoded_labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if self.components < 1 or self.dims < 1 or self.ridge <= 0:
            raise ValueError("components, dims and ridge must be positive.")

        selected = rng.permutation(n)[:min(n, 4096)]
        local_batches = []
        for start in range(0, len(selected), 128):
            local_batches.append(
                self._descriptors(X_train[selected[start:start + 128]])
                .reshape(-1, 224)
            )
        local = torch.cat(local_batches)
        del local_batches
        if len(local) > 150000:
            selected_local = torch.randperm(
                len(local), device=self.device, generator=generator
            )[:150000]
            local = local[selected_local]
        self._learn_dictionary(local, generator)
        del local

        feature_width = 5 * self.components_ * (2 * self.dims_ + 1) + 240
        feature_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        features = torch.empty(
            (2 * n, feature_width), dtype=feature_dtype, device=self.device
        )
        for view in range(2):
            for start in range(0, n, 128):
                stop = min(start + 128, n)
                images = X_train[start:stop]
                if view:
                    images = np.ascontiguousarray(images[:, :, ::-1, :])
                features[view * n + start:view * n + stop] = self._encode(images)

        labels = torch.as_tensor(
            np.tile(encoded_labels, 2), dtype=torch.long, device=self.device
        )
        gram, rhs, total, counts, rows = self._statistics(features, labels)
        chosen_ridge = self.ridge

        if n >= 1000 and time.monotonic() - started < 2700:
            held_out = []
            for c in range(len(self.classes)):
                candidates = np.flatnonzero(encoded_labels == c)
                rng.shuffle(candidates)
                amount = min(max(1, int(round(0.075 * len(candidates)))),
                             max(0, len(candidates) - 1))
                held_out.extend(candidates[:amount].tolist())
            if held_out:
                held_out = np.asarray(held_out, dtype=np.int64)
                validation_indices = torch.as_tensor(
                    np.concatenate((held_out, held_out + n)),
                    device=self.device
                )
                vg, vr, vs, vc, vn = self._statistics(
                    features, labels, validation_indices
                )
                vg.neg_().add_(gram)
                vr.neg_().add_(rhs)
                vs.neg_().add_(total)
                vc.neg_().add_(counts)
                validation_original = torch.as_tensor(
                    held_out, device=self.device
                )
                truth = labels[validation_original]
                best_accuracy = -1.0
                for alpha in (self.ridge, self.ridge * 10.0, self.ridge * 0.1):
                    if time.monotonic() - started > 3400:
                        break
                    weights, bias = self._solve(
                        vg, vr, vs, vc, rows - vn, alpha
                    )
                    correct = torch.zeros((), device=self.device)
                    for start in range(0, len(held_out), 512):
                        idx = validation_original[start:start + 512]
                        scores = features[idx].float() @ weights + bias
                        correct += (
                            scores.argmax(-1) == truth[start:start + 512]
                        ).sum()
                    accuracy = float(correct.item()) / len(held_out)
                    if accuracy > best_accuracy:
                        best_accuracy = accuracy
                        chosen_ridge = alpha * rows / (rows - vn)
                    del weights, bias
                del vg, vr, vs, vc

        self.weights, self.bias = self._solve(
            gram, rhs, total, counts, rows, chosen_ridge
        )
        self.selected_ridge_ = chosen_ridge
        del features, gram, rhs, total, counts, labels
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        predictions = []
        for start in range(0, len(X), 128):
            features = self._encode(X[start:start + 128])
            scores = features @ self.weights + self.bias
            predictions.append(scores.argmax(-1).cpu().numpy())
        return self.classes[np.concatenate(predictions)]
