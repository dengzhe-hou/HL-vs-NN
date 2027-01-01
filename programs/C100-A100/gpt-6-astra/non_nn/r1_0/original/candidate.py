import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=32, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    @torch.inference_mode()
    def _initialize_geometry(self):
        starts_y = []
        starts_x = []
        sizes = []
        centers = []

        for cell in (2, 3, 4):
            width = 4 * cell
            for y in range(0, 33 - width, 4):
                for x in range(0, 33 - width, 4):
                    for cy in range(4):
                        for cx in range(4):
                            starts_y.append(y + cy * cell)
                            starts_x.append(x + cx * cell)
                            sizes.append(cell)
                    centers.append(((y + width / 2) / 32,
                                    (x + width / 2) / 32))

        y = torch.tensor(starts_y, device=self.device, dtype=torch.long)
        x = torch.tensor(starts_x, device=self.device, dtype=torch.long)
        s = torch.tensor(sizes, device=self.device, dtype=torch.long)
        self._corners = (
            (y + s) * 33 + x + s,
            y * 33 + x + s,
            (y + s) * 33 + x,
            y * 33 + x,
        )
        self._cell_area = s.float().square().view(1, -1, 1)
        self._patch_count = len(centers)

        xy = torch.tensor(centers, device=self.device, dtype=torch.float32)
        wy = torch.stack(
            ((1.5 - 2 * xy[:, 0]).clamp(0, 1),
             (2 * xy[:, 0] - 0.5).clamp(0, 1)), dim=1
        )
        wx = torch.stack(
            ((1.5 - 2 * xy[:, 1]).clamp(0, 1),
             (2 * xy[:, 1] - 0.5).clamp(0, 1)), dim=1
        )
        quadrants = (wy[:, :, None] * wx[:, None, :]).reshape(-1, 4)
        self._spatial = torch.cat(
            (torch.ones((len(centers), 1), device=self.device), quadrants),
            dim=1,
        )
        self._spatial = self._spatial / self._spatial.sum(0, keepdim=True)
        self._region_weights = torch.tensor(
            [math.sqrt(0.5)] + [math.sqrt(0.125)] * 4,
            device=self.device,
        ).view(1, 5, 1)

    @torch.inference_mode()
    def _images(self, images):
        if isinstance(images, torch.Tensor):
            return images.to(device=self.device, dtype=torch.float32) / 255.0
        array = np.ascontiguousarray(images)
        return torch.as_tensor(array, device=self.device).float() / 255.0

    @torch.inference_mode()
    def _local(self, rgb):
        b = rgb.shape[0]
        gx = torch.empty_like(rgb)
        gy = torch.empty_like(rgb)
        gx[:, :, 1:-1] = (rgb[:, :, 2:] - rgb[:, :, :-2]) * 0.5
        gx[:, :, 0] = rgb[:, :, 1] - rgb[:, :, 0]
        gx[:, :, -1] = rgb[:, :, -1] - rgb[:, :, -2]
        gy[:, 1:-1] = (rgb[:, 2:] - rgb[:, :-2]) * 0.5
        gy[:, 0] = rgb[:, 1] - rgb[:, 0]
        gy[:, -1] = rgb[:, -1] - rgb[:, -2]

        strongest = (gx.square() + gy.square()).argmax(-1, keepdim=True)
        gx = gx.gather(-1, strongest).squeeze(-1)
        gy = gy.gather(-1, strongest).squeeze(-1)
        magnitude = (gx.square() + gy.square()).sqrt()
        angle = torch.atan2(gy, gx) * (4.0 / math.pi)
        lower = angle.floor()
        fraction = angle - lower
        lower = lower.long().remainder(8)

        hist = torch.zeros((b, 1024, 8), device=self.device)
        hist.scatter_add_(
            2, lower.reshape(b, 1024, 1),
            (magnitude * (1 - fraction)).reshape(b, 1024, 1),
        )
        hist.scatter_add_(
            2, ((lower + 1) % 8).reshape(b, 1024, 1),
            (magnitude * fraction).reshape(b, 1024, 1),
        )
        maps = torch.cat((hist.reshape(b, 32, 32, 8), rgb), dim=-1)
        integral = torch.zeros((b, 33, 33, 11), device=self.device)
        integral[:, 1:, 1:] = maps.cumsum(1).cumsum(2)
        integral = integral.reshape(b, 1089, 11)
        a, c, d, e = self._corners
        pooled = (
            integral[:, a] - integral[:, c] - integral[:, d] + integral[:, e]
        ) / self._cell_area
        pooled = pooled.reshape(b, self._patch_count, 16, 11)

        hog = pooled[..., :8].reshape(b, self._patch_count, 128).clamp_min_(0)
        hog = hog / hog.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        hog = hog.clamp_max(0.2)
        hog = (hog / hog.sum(-1, keepdim=True).clamp_min(1e-12)).sqrt()
        color = (pooled[..., 8:] - 0.5).reshape(b, self._patch_count, 48)
        return torch.cat((hog, color * 0.35), dim=-1)

    @torch.inference_mode()
    def _color(self, rgb):
        b = len(rgb)
        parts = []
        for grid in (2, 4, 8):
            cell = 32 // grid
            blocks = rgb.reshape(b, grid, cell, grid, cell, 3)
            mean = blocks.mean((2, 4))
            second = blocks.square().mean((2, 4))
            std = (second - mean.square()).clamp_min(0).sqrt()
            parts.append((mean - 0.5).reshape(b, -1) / grid)
            parts.append(std.reshape(b, -1) / grid)

        result = torch.cat(parts, dim=1)
        result = result / result.square().sum(1, keepdim=True).clamp_min(1e-12).sqrt()
        return result * 0.4

    @torch.inference_mode()
    def _project(self, local):
        return local @ self._projection - self._projection_offset

    @torch.inference_mode()
    def _encode_rgb(self, rgb):
        b = len(rgb)
        x = self._project(self._local(rgb))
        logits = (
            x @ self._mean_precision.T
            - 0.5 * (x.square() @ self._precision.T)
            + self._log_constant
        )
        q = logits.softmax(-1)
        weighted = (
            q[:, None, :, :] * self._spatial.T[None, :, :, None]
        ).permute(0, 1, 3, 2)
        weighted = weighted.reshape(b, 5 * self.components, self._patch_count)

        mass = weighted.sum(-1).reshape(b, 5, self.components, 1)
        first_raw = (weighted @ x).reshape(
            b, 5, self.components, self.dims
        )
        second_raw = (weighted @ x.square()).reshape(
            b, 5, self.components, self.dims
        )
        first = (first_raw - mass * self._means) * self._first_scale
        second = (
            second_raw
            - 2 * first_raw * self._means
            + mass * (self._means.square() - self._variances)
        ) * self._second_scale

        fv = torch.cat((first, second), dim=-1).reshape(b, 5, -1)
        fv = fv.sign() * fv.abs().sqrt()
        fv = fv / fv.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        fv = (fv * self._region_weights).reshape(b, -1)
        return torch.cat((fv, self._color(rgb)), dim=1)

    @torch.inference_mode()
    def _fit_dictionary(self, local):
        center = local.mean(0)
        centered = local - center
        covariance = centered.T @ centered / len(centered)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        values = eigenvalues[-self.dims:].clamp_min(1e-7)
        self._projection = (
            eigenvectors[:, -self.dims:] * values.pow(-0.35)[None, :]
        ).contiguous()
        self._projection_offset = center @ self._projection
        x = self._project(local).contiguous()
        del centered, local

        count = min(40000, len(x))
        subset = x[:count]
        centers = [subset[torch.randint(count, (1,), device=self.device)].squeeze(0)]
        distance = (subset - centers[0]).square().sum(1)
        for _ in range(1, self.components):
            probability = distance.clamp_min(1e-12)
            index = torch.multinomial(probability, 1)
            new_center = subset[index].squeeze(0)
            centers.append(new_center)
            distance = torch.minimum(
                distance, (subset - new_center).square().sum(1)
            )
        means = torch.stack(centers)
        subset_norm = subset.square().sum(1, keepdim=True)

        for _ in range(18):
            distances = (
                subset_norm + means.square().sum(1)[None, :]
                - 2 * subset @ means.T
            )
            assignment = distances.argmin(1)
            counts = torch.bincount(
                assignment, minlength=self.components
            ).float()
            sums = torch.zeros_like(means)
            sums.index_add_(0, assignment, subset)
            updated = sums / counts.clamp_min(1)[:, None]
            means = torch.where(counts[:, None] > 0, updated, means)

        global_var = x.var(0, unbiased=False).clamp_min(1e-5)
        variances = global_var[None, :].repeat(self.components, 1)
        mixture = torch.full(
            (self.components,), 1 / self.components, device=self.device
        )
        x2 = x.square()
        floor = global_var[None, :] * 0.025 + 1e-6
        previous = None

        for iteration in range(35):
            precision = variances.reciprocal()
            constant = (
                mixture.clamp_min(1e-8).log()
                - 0.5 * variances.log().sum(1)
                - 0.5 * (means.square() * precision).sum(1)
            )
            logits = x @ (means * precision).T - 0.5 * x2 @ precision.T
            logits += constant
            likelihood = logits.logsumexp(1).mean()
            responsibility = logits.softmax(1)
            counts = responsibility.sum(0).clamp_min(1e-5)
            new_means = responsibility.T @ x / counts[:, None]
            new_variances = (
                responsibility.T @ x2 / counts[:, None] - new_means.square()
            )
            variances = torch.maximum(new_variances, floor)
            means = new_means
            mixture = counts / counts.sum()
            value = float(likelihood)
            if previous is not None and iteration >= 12:
                if abs(value - previous) < 2e-4:
                    break
            previous = value

        self._means = means
        self._variances = variances
        self._precision = variances.reciprocal()
        self._mean_precision = means * self._precision
        self._log_constant = (
            mixture.clamp_min(1e-8).log()
            - 0.5 * variances.log().sum(1)
            - 0.5 * (means.square() * self._precision).sum(1)
        )
        self._first_scale = (
            variances.rsqrt() / mixture.sqrt()[:, None]
        )
        self._second_scale = (
            self._precision / (2 * mixture).sqrt()[:, None]
        )

    @torch.inference_mode()
    def _statistics(self, features, indices, labels):
        dimension = features.shape[1]
        gram = torch.zeros((dimension, dimension), device=self.device)
        rhs = torch.zeros((dimension, len(self.classes)), device=self.device)
        total = torch.zeros(dimension, device=self.device)
        target_total = torch.zeros(len(self.classes), device=self.device)

        for start in range(0, len(indices), 2048):
            ids = indices[start:start + 2048]
            f = features.index_select(0, ids).float()
            target = torch.zeros((len(ids), len(self.classes)), device=self.device)
            target.scatter_(1, labels[ids, None], 1.0)
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, target)
            total += f.sum(0)
            target_total += target.sum(0)

        return gram, rhs, total, target_total, len(indices)

    @torch.inference_mode()
    def _solve(self, statistics, penalty):
        gram, rhs, total, target_total, count = statistics
        mean = total / count
        target_mean = target_total / count

        matrix = gram.clone()
        matrix.addr_(total, total, alpha=-1.0 / count)
        diagonal = matrix.diagonal()
        diagonal.add_(penalty)
        centered_rhs = rhs - total[:, None] * target_mean[None, :]

        factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
        if int(info) != 0:
            diagonal.add_(max(0.1, penalty))
            factor = torch.linalg.cholesky(matrix)
        weights = torch.cholesky_solve(centered_rhs, factor)
        intercept = target_mean - mean @ weights
        return weights, intercept

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            reserve = max(4 * 1024 ** 3, int(0.10 * total))
            budget = min(total - reserve, free - reserve)
            if budget < 8 * 1024 ** 3:
                raise RuntimeError("Insufficient free GPU memory for Fisher-vector training.")
            torch.cuda.set_per_process_memory_fraction(budget / total)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.classes, encoded = np.unique(np.asarray(y_train), return_inverse=True)
        n = len(encoded)
        if n == 0:
            raise ValueError("Training data must not be empty.")
        if len(self.classes) == 1:
            self._constant_class = self.classes[0]
            return self
        self._constant_class = None
        rng = np.random.default_rng(int(seed))
        self._initialize_geometry()

        sample_ids = rng.permutation(n)[:min(n, 2048)]
        pieces = []
        for start in range(0, len(sample_ids), 64):
            ids = sample_ids[start:start + 64]
            pieces.append(self._local(self._images(X_train[ids])).reshape(-1, 176))
        local = torch.cat(pieces)
        del pieces
        if len(local) > 140000:
            selected = torch.as_tensor(
                rng.choice(len(local), 140000, replace=False),
                device=self.device,
            )
            local = local.index_select(0, selected)
        self._fit_dictionary(local)
        del local

        dimension = 10 * self.components * self.dims + 504
        features = torch.empty(
            (2 * n, dimension), device=self.device, dtype=torch.float16
        )
        for start in range(0, n, 96):
            end = min(n, start + 96)
            rgb = self._images(X_train[start:end])
            features[start:end] = self._encode_rgb(rgb).half()
            features[n + start:n + end] = self._encode_rgb(rgb.flip(2)).half()

        labels = torch.as_tensor(
            np.concatenate((encoded, encoded)), device=self.device, dtype=torch.long
        )
        validation_parts = []
        for c in range(len(self.classes)):
            ids = np.flatnonzero(encoded == c)
            rng.shuffle(ids)
            if len(ids) >= 5:
                validation_parts.append(ids[:max(1, int(round(0.10 * len(ids))))])
        validation = (
            np.concatenate(validation_parts)
            if validation_parts else np.empty(0, dtype=np.int64)
        )
        training_mask = np.ones(n, dtype=bool)
        training_mask[validation] = False
        training = np.flatnonzero(training_mask)
        training_ids = torch.as_tensor(
            np.concatenate((training, training + n)),
            device=self.device, dtype=torch.long,
        )
        stats = self._statistics(features, training_ids, labels)
        selected_penalty = max(self.ridge, 0.01)

        if len(validation):
            val_ids = torch.as_tensor(
                validation, device=self.device, dtype=torch.long
            )
            validation_features = (
                features[val_ids].float() + features[val_ids + n].float()
            ) * 0.5
            validation_labels = labels[val_ids]
            best_accuracy = -1.0
            best_loss = float("inf")
            penalties = sorted(set(
                max(0.01, self.ridge * multiplier)
                for multiplier in (0.1, 1.0, 10.0, 100.0)
            ))
            for penalty in penalties:
                weights, intercept = self._solve(stats, penalty)
                scores = validation_features @ weights + intercept
                accuracy = float(
                    (scores.argmax(1) == validation_labels).float().mean()
                )
                correct = scores.gather(1, validation_labels[:, None]).squeeze(1)
                loss = float((scores.square().sum(1) - 2 * correct).mean())
                if accuracy > best_accuracy or (
                    accuracy == best_accuracy and loss < best_loss
                ):
                    best_accuracy = accuracy
                    best_loss = loss
                    selected_penalty = penalty
                del weights, intercept, scores
                if time.monotonic() - started > 3300:
                    break
            del validation_features

            val_augmented = torch.cat((val_ids, val_ids + n))
            gram, rhs, total, target_total, count = stats
            for start in range(0, len(val_augmented), 2048):
                ids = val_augmented[start:start + 2048]
                f = features[ids].float()
                target = torch.zeros(
                    (len(ids), len(self.classes)), device=self.device
                )
                target.scatter_(1, labels[ids, None], 1.0)
                gram.addmm_(f.T, f)
                rhs.addmm_(f.T, target)
                total += f.sum(0)
                target_total += target.sum(0)
            stats = (gram, rhs, total, target_total, count + len(val_augmented))

        self.weights, self.intercept = self._solve(stats, selected_penalty)
        self.selected_ridge_ = selected_penalty
        self.weights = self.weights.contiguous()
        del stats, features
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self._constant_class is not None:
            return np.full(n, self._constant_class, dtype=self.classes.dtype)

        output = []
        for start in range(0, n, 64):
            rgb = self._images(X[start:start + 64])
            b = len(rgb)
            paired = torch.cat((rgb, rgb.flip(2)), dim=0)
            features = self._encode_rgb(paired)
            scores = features @ self.weights
            scores = (scores[:b] + scores[b:]) * 0.5 + self.intercept
            output.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(output)]
