import math
import time
import numpy as np
import torch


def _unit(x):
    return x / x.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)


def _delta(x):
    z = torch.cat((x[:, :, :1].expand(-1, -1, 2),
                   x, x[:, :, -1:].expand(-1, -1, 2)), dim=2)
    return (2.0 * (z[:, :, 4:] - z[:, :, :-4])
            + z[:, :, 3:-1] - z[:, :, 1:-3]) * 0.1


class Classifier:
    def __init__(self):
        self.device = None

    def _setup(self):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        d = self.device
        self.win = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(0, math.log1p(8000.0 / 700.0), 66, device=d).exp() - 1
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        i = torch.arange(64, device=d)
        self.dct = (
            torch.cos(math.pi / 64 * i[:, None] * (i[None] + 0.5))
            * math.sqrt(2.0 / 64)
        )
        self.dct[0] /= math.sqrt(2)
        self.frame_index = torch.arange(100, device=d, dtype=torch.float32)
        self.parts = (1, 2, 4)
        self.components = 48
        self.pca_dim = 32
        self.fisher_dim = self.components * self.pca_dim * 2 * sum(self.parts)
        self.temporal_dim = 1728
        self.linear_dim = self.fisher_dim + self.temporal_dim

    def _resample(self, x, size, left=None, right=None):
        b, c, t = x.shape
        if left is None:
            positions = torch.linspace(0, t - 1, size, device=self.device)
            positions = positions[None].expand(b, -1)
        else:
            positions = (
                left[:, None]
                + (right - left)[:, None]
                * torch.linspace(0, 1, size, device=self.device)[None]
            )
        lo = positions.floor().long().clamp(0, t - 1)
        hi = (lo + 1).clamp_max(t - 1)
        weight = (positions - lo).unsqueeze(1)
        a = x.gather(2, lo[:, None].expand(-1, c, -1))
        z = x.gather(2, hi[:, None].expand(-1, c, -1))
        return a + weight * (z - a)

    def _views(self, X):
        a = torch.as_tensor(
            np.asarray(X), device=self.device, dtype=torch.float32
        ) / 32768.0
        emphasized = torch.cat(
            (a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), dim=1
        )
        power = torch.stft(
            emphasized, n_fft=512, hop_length=160, win_length=400,
            window=self.win, return_complex=True
        ).abs().square()[:, :, :100]
        mel = (self.filters @ power).clamp_min(1e-7).log()
        energy = torch.logsumexp(mel, dim=1)
        padded = torch.cat(
            (energy[:, :1].expand(-1, 2), energy,
             energy[:, -1:].expand(-1, 2)), dim=1
        )
        smooth = sum(padded[:, k:k + 100] for k in range(5)) / 5.0
        active = smooth >= smooth.amax(1, keepdim=True) - 4.0
        first = active.to(torch.int64).argmax(1).float()
        last = 99.0 - active.flip(1).to(torch.int64).argmax(1).float()
        midpoint = (first + last) * 0.5
        halfwidth = ((last - first) * 0.5 + 4.0).clamp_min(12.0)
        left = (midpoint - halfwidth).clamp_min(0)
        right = (midpoint + halfwidth).clamp_max(99)

        raw = (self.dct @ mel)[:, :32]
        aligned = self._resample(raw, 100, left, right)
        raw_centered = raw - raw.mean(2, keepdim=True)
        aligned_centered = aligned - aligned.mean(2, keepdim=True)

        def descriptors(v):
            dv = _delta(v)
            return torch.cat((v, dv, _delta(dv)), dim=1).transpose(1, 2)

        temporal = torch.cat((
            self._resample(aligned_centered, 24).flatten(1),
            self._resample(raw_centered, 16).flatten(1),
            self._resample(_delta(aligned_centered), 12).flatten(1),
            raw.mean(2),
            raw.std(2, correction=0),
        ), dim=1)
        return descriptors(raw_centered), descriptors(aligned_centered), temporal

    def _posterior(self, z):
        return (
            z @ self.gmm_linear.T
            - 0.5 * z.square() @ self.gmm_precision.T
            + self.gmm_offset
        ).softmax(-1)

    def _refresh_gmm(self):
        self.gmm_precision = self.var.reciprocal()
        self.gmm_linear = self.mu * self.gmm_precision
        self.gmm_offset = (
            self.pi.clamp_min(1e-12).log()
            - 0.5 * (self.mu.square() * self.gmm_precision
                     + self.var.log()).sum(1)
        )

    def _learn_gmm(self, X, indices, rng):
        pieces = []
        for start in range(0, len(indices), 96):
            idx = indices[start:start + 96]
            raw, aligned, _ = self._views(X[idx])
            choose = torch.as_tensor(
                rng.integers(0, 2, size=len(idx)),
                device=self.device, dtype=torch.bool
            )
            frames = torch.where(choose[:, None, None], aligned, raw)
            pieces.append(frames[:, ::2].reshape(-1, 96))
        frames = torch.cat(pieces)
        self.frame_mean = frames.mean(0)
        self.frame_std = frames.std(0).clamp_min(1e-3)
        frames = (frames - self.frame_mean) / self.frame_std
        covariance = frames.T @ frames / max(1, len(frames) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.proj = (
            eigenvectors[:, -self.pca_dim:]
            / eigenvalues[-self.pca_dim:].clamp_min(1e-4).sqrt()
        )
        z = (frames @ self.proj).contiguous()
        del frames, pieces
        init = rng.choice(len(z), self.components, replace=False)
        self.mu = z[torch.as_tensor(init, device=self.device)].clone()

        subset_idx = rng.choice(len(z), min(50000, len(z)), replace=False)
        subset = z[torch.as_tensor(subset_idx, device=self.device)]
        for _ in range(10):
            assignment = (
                subset @ self.mu.T - 0.5 * self.mu.square().sum(1)
            ).argmax(1)
            counts = torch.bincount(
                assignment, minlength=self.components
            ).float()
            sums = torch.zeros_like(self.mu)
            sums.index_add_(0, assignment, subset)
            new_mu = sums / counts.clamp_min(1)[:, None]
            self.mu = torch.where(counts[:, None] > 0, new_mu, self.mu)

        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((self.components,), 1.0 / self.components)
        for _ in range(28):
            self._refresh_gmm()
            count = z.new_zeros(self.components)
            first = torch.zeros_like(self.mu)
            second = torch.zeros_like(self.mu)
            for start in range(0, len(z), 32768):
                block = z[start:start + 32768]
                p = self._posterior(block)
                count += p.sum(0)
                first.addmm_(p.T, block)
                second.addmm_(p.T, block.square())
            count = count.clamp_min(1e-3)
            self.mu = first / count[:, None]
            self.var = (
                second / count[:, None] - self.mu.square()
            ).clamp_min(0.035)
            self.pi = count / count.sum()
        self._refresh_gmm()
        self.fisher_first_scale = (self.var * self.pi[:, None]).sqrt()
        self.fisher_second_scale = (2 * self.pi[:, None]).sqrt()

    def _fisher(self, frames):
        b = len(frames)
        z = ((frames - self.frame_mean) / self.frame_std) @ self.proj
        p = self._posterior(z)
        outputs = []
        for count in self.parts:
            length = 100 // count
            a = z.reshape(b * count, length, self.pca_dim)
            probabilities = p.reshape(b * count, length, self.components)
            mass = probabilities.sum(1)[:, :, None]
            first = probabilities.transpose(1, 2) @ a
            second = probabilities.transpose(1, 2) @ a.square()
            u = (first - mass * self.mu) / self.fisher_first_scale
            v = (
                (second - 2 * first * self.mu + mass * self.mu.square())
                / self.var - mass
            ) / self.fisher_second_scale
            encoded = torch.cat((u, v), dim=2).flatten(1) / length
            encoded = _unit(encoded.sign() * encoded.abs().sqrt())
            outputs.append(encoded.reshape(b, -1))
        return _unit(torch.cat(outputs, dim=1))

    def _features(self, X):
        raw, aligned, temporal = self._views(X)
        fisher = _unit(0.35 * self._fisher(raw) + 0.65 * self._fisher(aligned))
        return fisher, temporal

    def _normalized_temporal(self, temporal):
        return _unit(
            ((temporal - self.temporal_mean) / self.temporal_std).clamp(-8, 8)
            * self.temporal_weights
        )

    def _compact(self, fisher, temporal):
        projected = _unit(fisher @ self.random_projection)
        return torch.cat((
            temporal * math.sqrt(0.75),
            projected * math.sqrt(0.25)
        ), dim=1)

    def _indices(self, y, rng):
        train, valid = [], []
        for label in range(self.classes):
            idx = np.flatnonzero(y == label)
            rng.shuffle(idx)
            nv = max(1, int(round(len(idx) * 0.08))) if len(idx) > 1 else 0
            valid.extend(idx[:nv])
            train.extend(idx[nv:])
        train = np.asarray(train, dtype=np.int64)
        valid = np.asarray(valid, dtype=np.int64)
        rng.shuffle(train)
        rng.shuffle(valid)
        return train, valid

    def _statistics(self, features, targets, indices, dtype):
        dim = features.shape[1]
        gram = torch.zeros((dim, dim), device=self.device, dtype=dtype)
        rhs = torch.zeros((dim, self.classes), device=self.device, dtype=dtype)
        sx = torch.zeros(dim, device=self.device, dtype=dtype)
        sy = torch.zeros(self.classes, device=self.device, dtype=dtype)
        for start in range(0, len(indices), 768):
            idx = torch.as_tensor(indices[start:start + 768], device=self.device)
            x = features[idx].to(dtype)
            y = targets[idx].to(dtype)
            gram.addmm_(x.T, x)
            rhs.addmm_(x.T, y)
            sx += x.sum(0)
            sy += y.sum(0)
        return gram, rhs, sx, sy

    def _linear_solve(self, gram, rhs, sx, sy, n, regularization):
        matrix = gram.clone()
        matrix.addr_(sx, sx, alpha=-1.0 / n)
        matrix.diagonal().add_(regularization)
        centered_rhs = rhs - sx[:, None] * (sy / n)[None]
        factor = torch.linalg.cholesky(matrix)
        coef = torch.cholesky_solve(centered_rhs, factor)
        bias = sy / n - (sx / n) @ coef
        return coef, bias

    def _fit_linear(self, features, targets, train, valid, y_valid):
        gram, rhs, sx, sy = self._statistics(
            features, targets, train, torch.float32
        )
        vi = torch.as_tensor(valid, device=self.device)
        vf = features[vi]
        best_accuracy = -1
        best_regularization = 0.3
        best_scores = None
        for regularization in (0.03, 0.3, 3.0):
            coef, bias = self._linear_solve(
                gram, rhs, sx, sy, len(train), regularization
            )
            scores = vf @ coef + bias
            accuracy = int((scores.argmax(1) == y_valid).sum().item())
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_regularization = regularization
                best_scores = scores.clone()
            del coef, bias, scores

        for start in range(0, len(valid), 768):
            idx = vi[start:start + 768]
            x, y = features[idx], targets[idx]
            gram.addmm_(x.T, x)
            rhs.addmm_(x.T, y)
            sx += x.sum(0)
            sy += y.sum(0)
        self.linear_coef, self.linear_bias = self._linear_solve(
            gram, rhs, sx, sy, len(features), best_regularization
        )
        self.linear_regularization = best_regularization
        return best_scores

    def _kernel(self, a, b, gamma):
        distances = (
            a.square().sum(1)[:, None]
            + b.square().sum(1)[None]
            - 2.0 * (a @ b.T)
        ).clamp_min(0)
        return (-gamma * distances).exp()

    def _kernel_solve(self, gram, rhs, sx, sy, n, penalty, regularization):
        matrix = gram + regularization * penalty
        matrix.addr_(sx, sx, alpha=-1.0 / n)
        matrix.diagonal().add_(1e-7)
        centered_rhs = rhs - sx[:, None] * (sy / n)[None]
        factor = torch.linalg.cholesky(matrix)
        coef = torch.cholesky_solve(centered_rhs, factor)
        bias = sy / n - (sx / n) @ coef
        return coef, bias

    def _fit_kernel(self, compact, targets, train, valid, y_valid, gamma):
        n = len(compact)
        m = len(self.landmarks)
        kernel = torch.empty((n, m), device=self.device, dtype=torch.float32)
        for start in range(0, n, 512):
            kernel[start:start + 512] = self._kernel(
                compact[start:start + 512], self.landmarks, gamma
            )
        landmarks64 = self.landmarks.double()
        penalty = self._kernel(landmarks64, landmarks64, gamma)
        penalty.diagonal().add_(1e-4)
        del landmarks64

        gram, rhs, sx, sy = self._statistics(
            kernel, targets, train, torch.float64
        )
        vi = torch.as_tensor(valid, device=self.device)
        vk = kernel[vi].double()
        best_accuracy = -1
        best_scores = None
        best_regularization = 0.1
        for regularization in (0.01, 0.1, 1.0):
            coef, bias = self._kernel_solve(
                gram, rhs, sx, sy, len(train), penalty, regularization
            )
            scores = (vk @ coef + bias).float()
            accuracy = int((scores.argmax(1) == y_valid).sum().item())
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_regularization = regularization
                best_scores = scores.clone()
            del coef, bias, scores

        for start in range(0, len(valid), 768):
            idx = vi[start:start + 768]
            x = kernel[idx].double()
            y = targets[idx].double()
            gram.addmm_(x.T, x)
            rhs.addmm_(x.T, y)
            sx += x.sum(0)
            sy += y.sum(0)
        coef, bias = self._kernel_solve(
            gram, rhs, sx, sy, n, penalty, best_regularization
        )
        self.kernel_models.append((gamma, coef.float(), bias.float()))
        return best_scores

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        self._setup()
        rng = np.random.default_rng(seed)
        y_train = np.asarray(y_train, dtype=np.int64)
        n = len(y_train)
        self.classes = int(y_train.max()) + 1
        train, valid = self._indices(y_train, rng)
        if not len(valid):
            raise ValueError("At least one class must have two training samples.")

        gmm_indices = rng.choice(train, min(4096, len(train)), replace=False)
        self._learn_gmm(X_train, gmm_indices, rng)

        features = torch.empty(
            (n, self.linear_dim), device=self.device, dtype=torch.float32
        )
        for start in range(0, n, 128):
            fisher, temporal = self._features(X_train[start:start + 128])
            features[start:start + 128, :self.fisher_dim] = fisher
            features[start:start + 128, self.fisher_dim:] = temporal

        train_tensor = torch.as_tensor(train, device=self.device)
        temporal_train = features[train_tensor, self.fisher_dim:]
        self.temporal_mean = temporal_train.mean(0)
        self.temporal_std = temporal_train.std(0).clamp_min(0.35)
        del temporal_train

        self.temporal_weights = torch.ones(
            self.temporal_dim, device=self.device
        )
        self.temporal_weights[768:1280] = 0.7
        self.temporal_weights[1280:1664] = 0.65
        self.temporal_weights[1664:1696] = 0.45
        self.temporal_weights[1696:] = 0.6

        projection = rng.standard_normal(
            (self.fisher_dim, 256), dtype=np.float32
        )
        projection *= 1.0 / math.sqrt(256)
        self.random_projection = torch.as_tensor(
            projection, device=self.device
        )
        del projection

        compact = torch.empty(
            (n, self.temporal_dim + 256),
            device=self.device, dtype=torch.float32
        )
        for start in range(0, n, 512):
            end = min(start + 512, n)
            fisher = features[start:end, :self.fisher_dim]
            temporal = self._normalized_temporal(
                features[start:end, self.fisher_dim:]
            )
            compact[start:end] = self._compact(fisher, temporal)
            features[start:end, self.fisher_dim:] = 0.55 * temporal

        targets = torch.zeros(
            (n, self.classes), device=self.device, dtype=torch.float32
        )
        labels = torch.as_tensor(y_train, device=self.device)
        targets.scatter_(1, labels[:, None], 1.0)
        y_valid = labels[torch.as_tensor(valid, device=self.device)]

        validation_scores = [
            self._fit_linear(features, targets, train, valid, y_valid)
        ]
        del features
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        anchor_count = min(4096, len(train))
        anchor_indices = rng.choice(train, anchor_count, replace=False)
        self.landmarks = compact[
            torch.as_tensor(anchor_indices, device=self.device)
        ].clone()
        self.kernel_models = []

        for gamma in (2.0, 5.0):
            if time.monotonic() - started > 3100:
                break
            validation_scores.append(
                self._fit_kernel(
                    compact, targets, train, valid, y_valid, gamma
                )
            )

        best_accuracy = -1
        best_weights = None
        if len(validation_scores) == 1:
            candidates = [(1.0,)]
        elif len(validation_scores) == 2:
            candidates = [(a, 1 - a) for a in (1.0, 0.75, 0.5, 0.25, 0.0)]
        else:
            candidates = []
            for a in (1.0, 0.75, 0.5, 0.25, 0.0):
                for b in (0.0, 0.5, 1.0):
                    candidates.append((a, (1 - a) * b, (1 - a) * (1 - b)))

        for weights in candidates:
            scores = torch.zeros_like(validation_scores[0])
            for weight, prediction in zip(weights, validation_scores):
                if weight:
                    scores.add_(prediction, alpha=weight)
            accuracy = int((scores.argmax(1) == y_valid).sum().item())
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_weights = weights

        self.weights = best_weights
        self.validation_accuracy = best_accuracy / len(valid)
        self.fit_seconds = time.monotonic() - started
        self.linear_coef = self.linear_coef.contiguous()
        self.linear_bias = self.linear_bias.contiguous()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        predictions = torch.empty(n, device=self.device, dtype=torch.int64)
        use_kernel = any(weight != 0 for weight in self.weights[1:])
        for i in range(n):
            fisher, temporal = self._features(X[i:i + 1])
            temporal = self._normalized_temporal(temporal)
            scores = torch.zeros(
                (1, self.classes), device=self.device, dtype=torch.float32
            )
            if self.weights[0]:
                linear_features = torch.cat((fisher, 0.55 * temporal), dim=1)
                scores.add_(
                    linear_features @ self.linear_coef + self.linear_bias,
                    alpha=self.weights[0]
                )
            if use_kernel:
                compact = self._compact(fisher, temporal)
                for weight, model in zip(self.weights[1:], self.kernel_models):
                    if weight:
                        gamma, coef, bias = model
                        kernel = self._kernel(compact, self.landmarks, gamma)
                        scores.add_(kernel @ coef + bias, alpha=weight)
            predictions[i] = scores.argmax(1)[0]
        return predictions.cpu().numpy()
