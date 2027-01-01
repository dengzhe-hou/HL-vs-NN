import collections
import math
import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=20, ridge=None):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = ridge
        self.dictionary_size = 1024

    def _images(self, images):
        x = np.ascontiguousarray(images)
        return torch.as_tensor(x, device=self.device).permute(0, 3, 1, 2).float().div_(255.0)

    def _patches(self, x, stride=1):
        p = x.unfold(2, 6, stride).unfold(3, 6, stride)
        p = p.permute(0, 2, 3, 1, 4, 5).reshape(x.shape[0], -1, 108)
        p = p - p.mean(dim=-1, keepdim=True)
        return p * torch.rsqrt(p.square().mean(dim=-1, keepdim=True) + 0.01)

    def _locals(self, x):
        gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = (gray[:, :, 2:] - gray[:, :, :-2]) * 0.5
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = torch.sqrt(dx.square() + dy.square() + 1e-12)
        angle = torch.remainder(torch.atan2(dy, dx), math.pi) * (8.0 / math.pi)
        lower = angle.floor().long()
        fraction = angle - lower
        hog = torch.zeros(
            (x.shape[0], 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hog.scatter_add_(
            1, (lower % 8).unsqueeze(1),
            (magnitude * (1.0 - fraction)).unsqueeze(1)
        )
        hog.scatter_add_(
            1, ((lower + 1) % 8).unsqueeze(1),
            (magnitude * fraction).unsqueeze(1)
        )

        cells = hog.unfold(2, 4, 2).unfold(3, 4, 2).mean(dim=(-1, -2))
        blocks = cells.unfold(2, 2, 1).unfold(3, 2, 1)
        blocks = blocks.permute(0, 2, 3, 1, 4, 5).reshape(x.shape[0], 196, 32)
        blocks = blocks * torch.rsqrt(blocks.square().sum(-1, keepdim=True) + 1e-5)
        blocks = blocks.clamp_max(0.2)
        blocks = blocks * torch.rsqrt(blocks.square().sum(-1, keepdim=True) + 1e-5)

        color = x.unfold(2, 4, 2).unfold(3, 4, 2).mean(dim=(-1, -2))
        color = color.unfold(2, 2, 1).unfold(3, 2, 1)
        color = color.permute(0, 2, 3, 1, 4, 5).reshape(x.shape[0], 196, 12)
        return torch.cat((blocks, (color - 0.5) * 0.75), dim=-1)

    def _kmeans(self, data, count, iterations, batch=8192):
        n = data.shape[0]
        order = torch.randperm(n, generator=self.generator, device=self.device)
        centers = data[order[:count]].clone()

        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(count, device=self.device)
            center_norm = centers.square().sum(1)
            for start in range(0, n, batch):
                z = data[start:start + batch]
                distances = center_norm.unsqueeze(0) - 2.0 * (z @ centers.T)
                assignments = distances.argmin(1)
                sums.index_add_(0, assignments, z)
                counts.index_add_(
                    0, assignments, torch.ones(z.shape[0], device=self.device)
                )
            empty = counts < 1
            centers = sums / counts.clamp_min(1).unsqueeze(1)
            empty_count = int(empty.sum().item())
            if empty_count:
                chosen = torch.randint(
                    n, (empty_count,), generator=self.generator, device=self.device
                )
                centers[empty] = data[chosen]
        return centers

    def _fit_local_models(self, x_train):
        n = len(x_train)
        selected = self.rng.permutation(n)[:min(n, 4096)]
        fisher_samples = []
        patch_samples = []

        for start in range(0, len(selected), 64):
            x = self._images(x_train[selected[start:start + 64]])
            local = self._locals(x).reshape(-1, 44)
            ids = torch.randperm(
                local.shape[0], generator=self.generator, device=self.device
            )[:min(local.shape[0], 2048)]
            fisher_samples.append(local[ids])

            patches = self._patches(x, stride=2).reshape(-1, 108)
            ids = torch.randperm(
                patches.shape[0], generator=self.generator, device=self.device
            )[:min(patches.shape[0], 2048)]
            patch_samples.append(patches[ids])

        local = torch.cat(fisher_samples, dim=0)
        patches = torch.cat(patch_samples, dim=0)
        del fisher_samples, patch_samples

        self.local_mean = local.mean(0)
        centered = local - self.local_mean
        covariance = centered.T @ centered / max(1, local.shape[0] - 1)
        values, vectors = torch.linalg.eigh(covariance)
        dims = min(self.dims, 44)
        self.local_projection = vectors[:, -dims:] / torch.sqrt(
            values[-dims:].clamp_min(1e-8) + 0.001
        ).unsqueeze(0)
        local = centered @ self.local_projection
        del centered

        k = min(self.components, local.shape[0])
        means = self._kmeans(local, k, 12)
        variances = torch.ones_like(means)
        mixture = torch.full((k,), 1.0 / k, device=self.device)

        for _ in range(20):
            masses = torch.zeros(k, device=self.device)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            inverse = variances.reciprocal()
            linear = means * inverse
            constant = mixture.clamp_min(1e-8).log() - 0.5 * (
                variances.log().sum(1) + (means.square() * inverse).sum(1)
            )
            for start in range(0, local.shape[0], 8192):
                z = local[start:start + 8192]
                logits = z @ linear.T - 0.5 * (z.square() @ inverse.T)
                q = torch.softmax(logits + constant, dim=1)
                masses += q.sum(0)
                first += q.T @ z
                second += q.T @ z.square()

            denominator = masses.clamp_min(1e-5).unsqueeze(1)
            means = first / denominator
            variances = (second / denominator - means.square()).clamp_min(0.025)
            mixture = masses.clamp_min(1.0)
            mixture /= mixture.sum()

        self.gmm_means = means
        self.gmm_inverse = variances.reciprocal()
        self.gmm_inverse_std = torch.rsqrt(variances)
        self.gmm_linear = means * self.gmm_inverse
        self.gmm_constant = mixture.log() - 0.5 * (
            variances.log().sum(1) + (means.square() * self.gmm_inverse).sum(1)
        )
        self.gmm_first_scale = torch.rsqrt(mixture)
        self.gmm_second_scale = torch.rsqrt(2.0 * mixture)

        self.patch_mean = patches.mean(0)
        centered = patches - self.patch_mean
        covariance = centered.T @ centered / max(1, patches.shape[0] - 1)
        values, vectors = torch.linalg.eigh(covariance)
        self.patch_whitening = (
            vectors * torch.rsqrt(values.clamp_min(0) + 0.1).unsqueeze(0)
        ) @ vectors.T
        patches = centered @ self.patch_whitening
        count = min(self.dictionary_size, patches.shape[0])
        self.dictionary = self._kmeans(patches, count, 25, batch=4096)
        self.dictionary_norm = self.dictionary.square().sum(1)

        grid = torch.arange(14, device=self.device)
        row, col = torch.meshgrid(grid, grid, indexing="ij")
        self.fisher_regions = [
            torch.arange(196, device=self.device),
            torch.where(((row < 7) & (col < 7)).flatten())[0],
            torch.where(((row < 7) & (col >= 7)).flatten())[0],
            torch.where(((row >= 7) & (col < 7)).flatten())[0],
            torch.where(((row >= 7) & (col >= 7)).flatten())[0],
        ]

    def _unit(self, x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-12)

    def _fisher(self, x):
        z = (self._locals(x) - self.local_mean) @ self.local_projection
        logits = z @ self.gmm_linear.T
        logits -= 0.5 * (z.square() @ self.gmm_inverse.T)
        q = torch.softmax(logits + self.gmm_constant, dim=-1)
        parts = []

        for ids in self.fisher_regions:
            zr = z[:, ids]
            qr = q[:, ids]
            mass = qr.sum(1).unsqueeze(-1)
            first_raw = qr.transpose(1, 2) @ zr
            second_raw = qr.transpose(1, 2) @ zr.square()

            first = (first_raw - mass * self.gmm_means) * self.gmm_inverse_std
            first *= self.gmm_first_scale[None, :, None]
            second = (
                second_raw
                - 2.0 * first_raw * self.gmm_means
                + mass * self.gmm_means.square()
            ) * self.gmm_inverse - mass
            second *= self.gmm_second_scale[None, :, None]

            fv = torch.cat((first, second), dim=-1).flatten(1)
            fv = fv.sign() * torch.sqrt(fv.abs() + 1e-12)
            parts.append(self._unit(fv))

        return torch.cat(parts, dim=1) / math.sqrt(len(parts))

    def _triangle(self, x):
        patches = self._patches(x)
        patches = (patches - self.patch_mean) @ self.patch_whitening
        distances = (
            patches.square().sum(-1, keepdim=True)
            + self.dictionary_norm
            - 2.0 * (patches @ self.dictionary.T)
        ).clamp_min_(1e-8).sqrt_()
        activations = (distances.mean(-1, keepdim=True) - distances).clamp_min_(0)
        activations = activations.reshape(x.shape[0], 27, 27, -1)
        parts = []
        for r0, r1, c0, c1 in (
            (0, 14, 0, 14), (0, 14, 13, 27),
            (13, 27, 0, 14), (13, 27, 13, 27)
        ):
            pooled = activations[:, r0:r1, c0:c1].mean((1, 2))
            parts.append(self._unit(torch.sqrt(pooled + 1e-8)))
        return torch.cat(parts, dim=1) * 0.5

    def _color(self, x):
        parts = []
        for size in (2, 4):
            width = 32 // size
            blocks = x.reshape(x.shape[0], 3, size, width, size, width)
            mean = blocks.mean((3, 5))
            second = blocks.square().mean((3, 5))
            std = (second - mean.square()).clamp_min(0).sqrt()
            parts.append((mean - 0.5).flatten(1))
            parts.append(std.flatten(1))
        return self._unit(torch.cat(parts, dim=1)) * 0.5

    def _encode(self, x):
        return torch.cat((self._fisher(x), self._triangle(x), self._color(x)), dim=1)

    def _statistics(self, features, labels, indices):
        d = features.shape[-1]
        c = len(self.classes)
        # Accumulate in float64 before centering. Casting an already rounded
        # Gram matrix would not repair the loss of positive definiteness.
        gram = torch.zeros((d, d), device=self.device, dtype=torch.float64)
        rhs = torch.zeros((d, c), device=self.device, dtype=torch.float64)
        total = torch.zeros(d, device=self.device, dtype=torch.float64)
        counts = torch.zeros(c, device=self.device, dtype=torch.float64)

        for start in range(0, len(indices), 1024):
            ids = torch.as_tensor(indices[start:start + 1024], device=self.device)
            f = features[:, ids].reshape(-1, d).to(torch.float64)
            y = labels[ids].repeat(2)
            targets = torch.zeros(
                (len(y), c), device=self.device, dtype=torch.float64
            )
            targets.scatter_(1, y[:, None], 1.0)
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, targets)
            total += f.sum(0)
            counts += targets.sum(0)

        return gram, rhs, total, counts, 2 * len(indices)

    def _ridge_system(self, gram, rhs, total, counts, count):
        mean = total / count
        target_mean = counts / count
        variance = (gram.diagonal() / count - mean.square()).clamp_min(1e-10)
        std = variance.sqrt()
        std = std.clamp_min(std.mean() * 0.2)
        inverse_std = std.reciprocal()
        matrix = gram - torch.outer(total, mean)
        matrix *= inverse_std[:, None]
        matrix *= inverse_std[None, :]
        right = (rhs - torch.outer(total, target_mean)) * inverse_std[:, None]
        matrix = (matrix + matrix.T) * 0.5
        return matrix, right, mean, inverse_std, target_mean

    def _solve(self, matrix, right, mean, inverse_std, target_mean, alpha):
        regularized = matrix.clone()
        regularized.diagonal().add_(float(alpha))
        factor = torch.linalg.cholesky(regularized)
        weights = torch.cholesky_solve(right, factor)
        weights *= inverse_std[:, None]
        bias = target_mean - mean @ weights
        return weights.float(), bias.float()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.85, self.device)
            torch.backends.cuda.matmul.allow_tf32 = True
        self.rng = np.random.default_rng(seed)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.classes, encoded_labels = np.unique(
            np.asarray(y_train), return_inverse=True
        )
        n = len(encoded_labels)
        if n == 0:
            raise ValueError("Training data must not be empty.")
        if len(X_train) != n:
            raise ValueError("Images and labels must have matching lengths.")
        self.cache = collections.OrderedDict()
        if len(self.classes) == 1:
            self.constant = self.classes[0]
            return self
        self.constant = None
        labels = torch.as_tensor(encoded_labels, dtype=torch.long, device=self.device)

        self._fit_local_models(X_train)
        features = None
        for start in range(0, n, 48):
            end = min(n, start + 48)
            x = self._images(X_train[start:end])
            both = torch.cat((x, x.flip(-1)), dim=0)
            f = self._encode(both)
            if features is None:
                features = torch.empty(
                    (2, n, f.shape[1]), device=self.device, dtype=torch.float32
                )
            length = end - start
            features[0, start:end] = f[:length]
            features[1, start:end] = f[length:]

        train_indices = []
        validation_indices = []
        for class_id in range(len(self.classes)):
            indices = np.flatnonzero(encoded_labels == class_id)
            self.rng.shuffle(indices)
            held_out = min(
                max(1, int(round(len(indices) * 0.08))),
                max(0, len(indices) - 1)
            )
            validation_indices.extend(indices[:held_out].tolist())
            train_indices.extend(indices[held_out:].tolist())
        train_indices = np.asarray(train_indices, dtype=np.int64)
        validation_indices = np.asarray(validation_indices, dtype=np.int64)
        self.rng.shuffle(train_indices)

        gram, rhs, total, counts, count = self._statistics(
            features, labels, train_indices
        )
        system = self._ridge_system(gram, rhs, total, counts, count)
        if self.ridge is None:
            candidates = (0.001, 0.005, 0.025, 0.125)
        else:
            candidates = (max(float(self.ridge), 1e-8) / count,)

        best_ratio = candidates[0]
        best_correct = -1
        if len(validation_indices):
            valid_ids = torch.as_tensor(validation_indices, device=self.device)
            valid_features = (
                features[0, valid_ids] + features[1, valid_ids]
            ) * 0.5
            valid_labels = labels[valid_ids]
            for ratio in candidates:
                weights, bias = self._solve(*system, alpha=ratio * count)
                predicted = (valid_features @ weights + bias).argmax(1)
                correct = int((predicted == valid_labels).sum().item())
                if correct > best_correct:
                    best_correct = correct
                    best_ratio = ratio
            del valid_features, valid_labels
        del system

        if len(validation_indices):
            vg, vr, vs, vc, vn = self._statistics(
                features, labels, validation_indices
            )
            gram += vg
            rhs += vr
            total += vs
            counts += vc
            count += vn
            del vg, vr, vs, vc
        del features

        system = self._ridge_system(gram, rhs, total, counts, count)
        del gram, rhs, total, counts
        self.weights, self.bias = self._solve(
            *system, alpha=best_ratio * count
        )
        self.selected_regularization = best_ratio
        del system
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        n = len(images)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant is not None:
            return np.full(n, self.constant, dtype=self.classes.dtype)

        result = np.empty(n, dtype=self.classes.dtype)
        missing = collections.OrderedDict()
        for i in range(n):
            key = images[i].tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
            elif key in missing:
                missing[key].append(i)
            else:
                missing[key] = [i]

        items = list(missing.items())
        for start in range(0, len(items), 24):
            chunk = items[start:start + 24]
            indices = [positions[0] for _, positions in chunk]
            x = self._images(images[indices])
            both = torch.cat((x, x.flip(-1)), dim=0)
            features = self._encode(both)
            length = len(chunk)
            averaged = (features[:length] + features[length:]) * 0.5
            scores = averaged @ self.weights + self.bias
            predicted = scores.argmax(1).cpu().numpy()
            for (key, positions), class_id in zip(chunk, predicted):
                label = self.classes[class_id]
                result[positions] = label
                self.cache[key] = label
                self.cache.move_to_end(key)
                if len(self.cache) > 2048:
                    self.cache.popitem(last=False)
        return result
