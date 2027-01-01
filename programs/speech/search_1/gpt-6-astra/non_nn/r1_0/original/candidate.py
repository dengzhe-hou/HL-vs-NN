import math
import time
import numpy as np
import torch
from sklearn.model_selection import train_test_split


def _unit(x):
    return x / x.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)


def _delta(x):
    z = torch.cat(
        (x[..., :1].expand(-1, -1, 2), x, x[..., -1:].expand(-1, -1, 2)),
        dim=-1,
    )
    return (2.0 * (z[..., 4:] - z[..., :-4]) +
            z[..., 3:-1] - z[..., 1:-3]) * 0.1


class Classifier:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _setup(self, seed):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

        d = self.device
        self.window = torch.hann_window(400, device=d)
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
        self.frame_index = torch.arange(101, device=d)[None]
        self.time_grid = torch.linspace(0, 1, 100, device=d)[None]
        self.rng = np.random.default_rng(seed)

    def _spectral(self, X):
        a = torch.as_tensor(
            np.asarray(X), device=self.device, dtype=torch.float32
        ) / 32768.0
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), dim=1)
        power = torch.stft(
            a, n_fft=512, hop_length=160, win_length=400,
            window=self.window, center=True, pad_mode="constant",
            return_complex=True,
        ).abs().square()
        mel = self.filters @ power
        energy = mel.sum(1)
        smooth = (
            energy +
            torch.cat((energy[:, :1], energy[:, :-1]), 1) +
            torch.cat((energy[:, 1:], energy[:, -1:]), 1)
        ) / 3.0
        active = smooth > smooth.amax(1, keepdim=True).clamp_min(1e-10) * 0.015
        start = torch.where(active, self.frame_index, 101).amin(1)
        end = torch.where(active, self.frame_index, -1).amax(1)
        nonempty = end >= start
        start = torch.where(nonempty, (start - 4).clamp_min(0), 0)
        end = torch.where(nonempty, (end + 4).clamp_max(100), 100)

        pos = start[:, None] + (end - start)[:, None] * self.time_grid
        lo = pos.long()
        hi = (lo + 1).clamp_max(100)
        frac = (pos - lo).unsqueeze(1)
        logmel = mel.clamp_min(1e-9).log()
        left = logmel.gather(2, lo[:, None].expand(-1, 64, -1))
        right = logmel.gather(2, hi[:, None].expand(-1, 64, -1))
        logmel = left + frac * (right - left)
        logmel = torch.maximum(
            logmel, logmel.amax((1, 2), keepdim=True) - 16.0
        )
        cep = (self.dct @ logmel)[:, :32]
        centered = cep - cep.mean(2, keepdim=True)
        dx = _delta(centered)
        frames = torch.cat(
            (centered, dx, _delta(dx)), 1
        ).transpose(1, 2).contiguous()
        duration = (end - start).float() / 100.0
        return frames, logmel, cep, duration

    def _dense(self, logmel, cep, duration):
        b = len(logmel)
        gain_free = logmel - logmel.mean((1, 2), keepdim=True)
        parts = []
        for count in (1, 2, 4, 5, 10, 20):
            pooled = gain_free.reshape(b, 64, count, 100 // count).mean(-1)
            parts.append(pooled.flatten(1))
        cmn = cep - cep.mean(2, keepdim=True)
        parts.append(cmn.reshape(b, 32, 20, 5).mean(-1).flatten(1))
        parts.append(_delta(cmn).reshape(b, 32, 10, 10).mean(-1).flatten(1))
        parts.append(gain_free.std(2, correction=0))
        parts.append(duration[:, None])
        return torch.cat(parts, 1)

    def _posterior(self, z):
        return (
            z @ self.gmm_linear.T
            - 0.5 * z.square() @ self.gmm_precision.T
            + self.gmm_offset
        ).softmax(-1)

    def _refresh_gmm(self):
        self.gmm_precision = self.var.reciprocal()
        self.gmm_linear = self.mu * self.gmm_precision
        self.gmm_offset = self.pi.log() - 0.5 * (
            self.mu.square() * self.gmm_precision + self.var.log()
        ).sum(1)

    def _learn_representation(self, X, indices):
        chosen = self.rng.choice(
            indices, size=min(4096, len(indices)), replace=False
        )
        frames = []
        dense = []
        for start in range(0, len(chosen), 128):
            f, m, c, duration = self._spectral(X[chosen[start:start + 128]])
            frames.append(f.reshape(-1, 96))
            dense.append(self._dense(m, c, duration))
        frames = torch.cat(frames)
        dense = torch.cat(dense)

        self.frame_mean = frames.mean(0)
        self.frame_std = frames.std(0).clamp_min(1e-3)
        frames.sub_(self.frame_mean).div_(self.frame_std)
        cov = frames.T @ frames / max(1, len(frames) - 1)
        values, vectors = torch.linalg.eigh(cov)
        self.frame_proj = (
            vectors[:, -32:] / values[-32:].clamp_min(1e-3).sqrt()
        )
        z = frames @ self.frame_proj
        del frames, cov

        selected = self.rng.choice(len(z), size=32, replace=False)
        self.mu = z[selected].clone()
        self.var = torch.ones_like(self.mu)
        self.pi = torch.full((32,), 1.0 / 32, device=self.device)

        for iteration in range(30):
            self._refresh_gmm()
            mass = torch.zeros(32, device=self.device)
            sums = torch.zeros_like(self.mu)
            squares = torch.zeros_like(self.mu)
            for start in range(0, len(z), 32768):
                block = z[start:start + 32768]
                p = self._posterior(block)
                mass += p.sum(0)
                sums.addmm_(p.T, block)
                squares.addmm_(p.T, block.square())
            mass.clamp_min_(1e-3)
            self.pi = mass / mass.sum()
            self.mu = sums / mass[:, None]
            self.var = (
                squares / mass[:, None] - self.mu.square()
            ).clamp_min(0.025)
        self._refresh_gmm()
        del z

        self.dense_mean = dense.mean(0)
        self.dense_std = dense.std(0).clamp_min(0.05)
        dense = (dense - self.dense_mean) / self.dense_std
        dcov = dense.T @ dense / max(1, len(dense) - 1)
        values, vectors = torch.linalg.eigh(dcov)
        keep = min(384, len(values))
        values = values[-keep:].clamp_min(0.05)
        self.dense_proj = vectors[:, -keep:] / values.pow(0.25)
        projected = dense @ self.dense_proj
        self.dense_scale = (
            projected.square().sum(1).mean().sqrt().clamp_min(1e-6)
        )
        self.dense_proj /= self.dense_scale

    def _fisher(self, frames):
        b = len(frames)
        z = ((frames - self.frame_mean) / self.frame_std) @ self.frame_proj
        p = self._posterior(z)
        outputs = []
        for count in (1, 2, 4):
            length = 100 // count
            a = z.reshape(b * count, length, 32)
            posterior = p.reshape(b * count, length, 32)
            mass = posterior.sum(1)[:, :, None]
            sums = posterior.transpose(1, 2) @ a
            squares = posterior.transpose(1, 2) @ a.square()
            first = (
                (sums - mass * self.mu) /
                (self.var * self.pi[:, None]).sqrt()
            )
            second = (
                (squares - 2 * sums * self.mu + mass * self.mu.square())
                / self.var - mass
            ) / (2 * self.pi[:, None]).sqrt()
            fv = torch.cat((first, second), 2).flatten(1) / length
            fv = _unit(fv.sign() * fv.abs().sqrt())
            outputs.append(fv.reshape(b, -1))
        return _unit(torch.cat(outputs, 1))

    def _encode(self, X):
        frames, logmel, cep, duration = self._spectral(X)
        fisher = self._fisher(frames)
        dense = self._dense(logmel, cep, duration)
        dense = ((dense - self.dense_mean) / self.dense_std) @ self.dense_proj
        return fisher, dense

    def _kernel(self, x, anchors=None):
        if anchors is None:
            anchors = self.anchors
            anchor_norm = self.anchor_norm
        else:
            anchor_norm = anchors.square().sum(1)
        distances = (
            x.square().sum(1, keepdim=True) + anchor_norm[None]
            - 2 * (x @ anchors.T)
        ).clamp_min_(0)
        distances /= self.kernel_scale
        return (
            torch.exp(-distances * 0.5) +
            torch.exp(-distances) +
            torch.exp(-distances * 2.0)
        ) / 3.0

    def _accumulate(self, features, labels, indices, gram, rhs):
        for start in range(0, len(indices), 1024):
            ix = torch.as_tensor(
                indices[start:start + 1024], device=self.device,
                dtype=torch.long,
            )
            block = features.index_select(0, ix).float()
            target = self.targets.index_select(0, labels.index_select(0, ix))
            gram.addmm_(block.T, block)
            rhs.addmm_(block.T, target)

    def _solve(self, gram, rhs, regularization):
        a = gram.clone()
        a.diagonal().add_(regularization)
        factor = torch.linalg.cholesky(a)
        return torch.cholesky_solve(rhs, factor)

    def _ridge_validation(self, features, labels, train, valid, lambdas):
        dim = features.shape[1]
        gram = torch.zeros((dim, dim), device=self.device)
        rhs = torch.zeros((dim, self.n_classes), device=self.device)
        self._accumulate(features, labels, train, gram, rhs)
        vi = torch.as_tensor(valid, device=self.device, dtype=torch.long)
        validation = features.index_select(0, vi).float()
        predictions = []
        accuracies = []
        truth = labels.index_select(0, vi)
        for regularization in lambdas:
            coef = self._solve(gram, rhs, regularization)
            scores = validation @ coef
            predictions.append(scores)
            accuracies.append(int((scores.argmax(1) == truth).sum().item()))
        best = int(np.argmax(accuracies))
        return gram, rhs, predictions[best], lambdas[best]

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self.started_at = time.monotonic()
        self._setup(seed)
        y_train = np.asarray(y_train, dtype=np.int64)
        n = len(y_train)
        self.n_classes = int(y_train.max()) + 1
        train, valid = train_test_split(
            np.arange(n), test_size=0.08, random_state=seed,
            stratify=y_train,
        )
        self._learn_representation(X_train, train)
        labels = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        self.targets = torch.eye(self.n_classes, device=self.device)
        self.targets -= 1.0 / self.n_classes

        fisher_features = torch.empty(
            (n, 14336), device=self.device, dtype=torch.float16
        )
        dense_features = torch.empty(
            (n, self.dense_proj.shape[1]), device=self.device
        )
        for start in range(0, n, 128):
            fisher, dense = self._encode(X_train[start:start + 128])
            fisher_features[start:start + len(fisher)] = fisher
            dense_features[start:start + len(dense)] = dense

        anchor_indices = []
        per_class = max(1, 6144 // self.n_classes)
        for label in range(self.n_classes):
            candidates = train[y_train[train] == label]
            chosen = self.rng.choice(
                candidates, size=min(per_class, len(candidates)), replace=False
            )
            anchor_indices.extend(chosen.tolist())
        anchor_indices = np.asarray(anchor_indices, dtype=np.int64)
        self.anchors = dense_features[anchor_indices].clone()
        self.anchor_norm = self.anchors.square().sum(1)

        sample_count = min(2048, len(train))
        ia = self.rng.choice(train, sample_count, replace=False)
        ib = self.rng.choice(train, sample_count, replace=False)
        pair_distance = (
            dense_features[ia] - dense_features[ib]
        ).square().sum(1)
        self.kernel_scale = pair_distance.median().clamp_min(1e-4)

        landmark_kernel = self._kernel(self.anchors)
        landmark_kernel = (landmark_kernel + landmark_kernel.T) * 0.5
        eigenvalues, eigenvectors = torch.linalg.eigh(landmark_kernel)
        retained = min(4096, len(eigenvalues))
        eigenvalues = eigenvalues[-retained:].clamp_min(1e-4)
        self.kernel_projection = (
            eigenvectors[:, -retained:] / eigenvalues.sqrt()
        )
        del landmark_kernel, eigenvalues, eigenvectors

        kernel_features = torch.empty(
            (n, retained), device=self.device, dtype=torch.float16
        )
        for start in range(0, n, 512):
            mapped = (
                self._kernel(dense_features[start:start + 512])
                @ self.kernel_projection
            )
            kernel_features[start:start + len(mapped)] = mapped
        del dense_features

        fg, fr, fisher_valid, fisher_lambda = self._ridge_validation(
            fisher_features, labels, train, valid, (0.03, 0.1, 0.3, 1.0)
        )
        self._accumulate(fisher_features, labels, valid, fg, fr)
        self.fisher_coef = self._solve(
            fg, fr, fisher_lambda * n / len(train)
        )
        del fg, fr, fisher_features

        kg, kr, kernel_valid, kernel_lambda = self._ridge_validation(
            kernel_features, labels, train, valid, (0.01, 0.03, 0.1, 0.3)
        )
        truth = labels[valid]
        best_count = -1
        self.kernel_weight = 0.0
        for weight in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
            scores = (1 - weight) * fisher_valid + weight * kernel_valid
            count = int((scores.argmax(1) == truth).sum().item())
            if count > best_count:
                best_count = count
                self.kernel_weight = weight

        self._accumulate(kernel_features, labels, valid, kg, kr)
        kernel_coef = self._solve(
            kg, kr, kernel_lambda * n / len(train)
        )
        self.kernel_coef = self.kernel_projection @ kernel_coef
        del kg, kr, kernel_features, self.kernel_projection
        del fisher_valid, kernel_valid, self.targets

        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        weight = self.kernel_weight
        for i in range(len(X)):
            fisher, dense = self._encode(X[i:i + 1])
            fisher = fisher.to(torch.float16).float()
            scores = (1.0 - weight) * (fisher @ self.fisher_coef)
            if weight > 0:
                scores += weight * (self._kernel(dense) @ self.kernel_coef)
            result[i] = int(scores.argmax(1).item())
        return result
