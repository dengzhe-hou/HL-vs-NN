import math
import time
import numpy as np
import torch
from sklearn.model_selection import train_test_split


def _unit(x):
    return x / x.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)


def _delta(x):
    z = torch.cat(
        (x[..., :1].expand(-1, -1, 2), x,
         x[..., -1:].expand(-1, -1, 2)),
        dim=-1,
    )
    return (
        2.0 * (z[..., 4:] - z[..., :-4])
        + z[..., 3:-1] - z[..., 1:-3]
    ) * 0.1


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
        self.rng = np.random.default_rng(seed)
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(
                0.0, math.log1p(8000.0 / 700.0), 66, device=d
            ).exp() - 1.0
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(
            slopes[:-1], 1.0 - slopes[1:]
        ).clamp_min(0.0)
        i = torch.arange(64, device=d)
        self.dct = torch.cos(
            math.pi / 64.0 * i[:, None] * (i[None] + 0.5)
        ) * math.sqrt(2.0 / 64.0)
        self.dct[0] /= math.sqrt(2.0)
        self.frame_index = torch.arange(101, device=d)[None]
        self.time_grid = torch.linspace(0.0, 1.0, 100, device=d)[None]

    def _spectral(self, X):
        a = torch.as_tensor(
            np.asarray(X), device=self.device, dtype=torch.float32
        ) / 32768.0
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), dim=1)
        power = torch.stft(
            a,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        ).abs().square()
        mel = self.filters @ power
        energy = mel.sum(1)
        smooth = (
            energy
            + torch.cat((energy[:, :1], energy[:, :-1]), dim=1)
            + torch.cat((energy[:, 1:], energy[:, -1:]), dim=1)
        ) / 3.0
        active = (
            smooth > smooth.amax(1, keepdim=True).clamp_min(1e-10) * 0.015
        )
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
            (centered, dx, _delta(dx)), dim=1
        ).transpose(1, 2).contiguous()
        duration = (end - start).float() / 100.0
        return frames, logmel, cep, duration

    def _dense(self, logmel, cep, duration):
        b = len(logmel)
        gain_free = logmel - logmel.mean((1, 2), keepdim=True)
        parts = []
        for count in (1, 2, 4, 5, 10, 20):
            parts.append(
                gain_free.reshape(b, 64, count, 100 // count)
                .mean(-1).flatten(1)
            )
        cmn = cep - cep.mean(2, keepdim=True)
        parts.append(cmn.reshape(b, 32, 20, 5).mean(-1).flatten(1))
        parts.append(
            _delta(cmn).reshape(b, 32, 10, 10).mean(-1).flatten(1)
        )
        parts.append(gain_free.std(2, correction=0))
        parts.append(duration[:, None])
        return torch.cat(parts, dim=1)

    def _refresh_gmm(self):
        self.gmm_precision = self.var.reciprocal()
        self.gmm_linear = self.mu * self.gmm_precision
        self.gmm_offset = self.pi.log() - 0.5 * (
            self.mu.square() * self.gmm_precision + self.var.log()
        ).sum(1)
        self.first_scale = (self.var * self.pi[:, None]).rsqrt()
        self.second_scale = (2.0 * self.pi[:, None]).rsqrt()

    def _posterior(self, z):
        return (
            z @ self.gmm_linear.T
            - 0.5 * z.square() @ self.gmm_precision.T
            + self.gmm_offset
        ).softmax(-1)

    def _learn_representation(self, X, indices):
        chosen = self.rng.choice(
            indices, size=min(4096, len(indices)), replace=False
        )
        frame_parts = []
        dense_parts = []
        for start in range(0, len(chosen), 128):
            f, m, c, duration = self._spectral(
                X[chosen[start:start + 128]]
            )
            frame_parts.append(f.reshape(-1, 96))
            dense_parts.append(self._dense(m, c, duration))
        frames = torch.cat(frame_parts)
        dense = torch.cat(dense_parts)
        del frame_parts, dense_parts

        self.frame_mean = frames.mean(0)
        self.frame_std = frames.std(0).clamp_min(1e-3)
        frames.sub_(self.frame_mean).div_(self.frame_std)
        cov = frames.T @ frames / max(1, len(frames) - 1)
        values, vectors = torch.linalg.eigh(cov)
        self.frame_proj = (
            vectors[:, -32:] / values[-32:].clamp_min(1e-3).sqrt()
        ).contiguous()
        z = frames @ self.frame_proj
        del frames, cov, values, vectors

        pool_indices = self.rng.choice(
            len(z), size=min(16384, len(z)), replace=False
        )
        pool = z[pool_indices]
        centers = [pool[int(self.rng.integers(len(pool)))].clone()]
        nearest = (pool - centers[0]).square().sum(1)
        for _ in range(1, 32):
            total = nearest.sum().clamp_min(1e-12)
            threshold = float(self.rng.random()) * total
            index = torch.searchsorted(nearest.cumsum(0), threshold)
            index = index.clamp_max(len(pool) - 1)
            center = pool[index].clone()
            centers.append(center)
            nearest = torch.minimum(
                nearest, (pool - center).square().sum(1)
            )
        self.mu = torch.stack(centers)
        del pool, nearest, centers

        for _ in range(5):
            mass = torch.zeros(32, device=self.device)
            sums = torch.zeros_like(self.mu)
            for start in range(0, len(z), 32768):
                block = z[start:start + 32768]
                distances = (
                    block.square().sum(1, keepdim=True)
                    + self.mu.square().sum(1)[None]
                    - 2.0 * block @ self.mu.T
                )
                assignment = distances.argmin(1)
                mass.index_add_(
                    0, assignment,
                    torch.ones(len(block), device=self.device)
                )
                sums.index_add_(0, assignment, block)
            updated = sums / mass[:, None].clamp_min(1.0)
            self.mu = torch.where(
                (mass > 0)[:, None], updated, self.mu
            )

        self.var = torch.ones_like(self.mu)
        self.pi = torch.full((32,), 1.0 / 32, device=self.device)
        for _ in range(30):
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
        dense.sub_(self.dense_mean).div_(self.dense_std)
        covariance = dense.T @ dense / max(1, len(dense) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        keep = min(448, len(values))
        self.dense_proj = (
            vectors[:, -keep:]
            / values[-keep:].clamp_min(0.05).pow(0.25)
        ).contiguous()
        projected = dense @ self.dense_proj
        scale = projected.square().sum(1).mean().sqrt().clamp_min(1e-6)
        self.dense_proj /= scale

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
            first = (sums - mass * self.mu) * self.first_scale
            second = (
                (squares - 2.0 * sums * self.mu + mass * self.mu.square())
                * self.gmm_precision - mass
            ) * self.second_scale
            fv = torch.cat((first, second), dim=2).flatten(1) / length
            fv = _unit(fv.sign() * fv.abs().sqrt())
            outputs.append(fv.reshape(b, -1))
        return _unit(torch.cat(outputs, dim=1))

    def _encode(self, X):
        frames, logmel, cep, duration = self._spectral(X)
        fisher = self._fisher(frames).to(torch.float16).float()
        dense = self._dense(logmel, cep, duration)
        dense = (
            (dense - self.dense_mean) / self.dense_std
        ) @ self.dense_proj
        return fisher, dense

    def _kernel(self, fisher, dense):
        dd = (
            dense.square().sum(1, keepdim=True)
            + self.anchor_dense_norm[None]
            - 2.0 * (dense @ self.anchor_dense.T)
        ).clamp_min_(0.0)
        dd /= self.dense_kernel_scale
        df = (
            fisher.square().sum(1, keepdim=True)
            + self.anchor_fisher_norm[None]
            - 2.0 * (fisher @ self.anchor_fisher.T)
        ).clamp_min_(0.0)
        df /= self.fisher_kernel_scale
        joint = 0.5 * dd + 0.5 * df
        dense_kernel = (
            torch.exp(-0.5 * dd)
            + torch.exp(-dd)
            + torch.exp(-2.0 * dd)
        ) / 3.0
        joint_kernel = (
            torch.exp(-joint)
            + torch.exp(-2.0 * joint)
            + torch.exp(-4.0 * joint)
        ) / 3.0
        return 0.35 * dense_kernel + 0.65 * joint_kernel

    def _accumulate(self, features, labels, indices, gram, rhs):
        for start in range(0, len(indices), 768):
            ix = torch.as_tensor(
                indices[start:start + 768],
                device=self.device,
                dtype=torch.long,
            )
            block = features.index_select(0, ix).float()
            target = self.targets.index_select(
                0, labels.index_select(0, ix)
            )
            gram.addmm_(block.T, block)
            rhs.addmm_(block.T, target)

    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        matrix.diagonal().add_(regularization)
        factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, factor)

    def _validation_models(self, features, labels, train, valid, lambdas):
        dim = features.shape[1]
        gram = torch.zeros((dim, dim), device=self.device)
        rhs = torch.zeros((dim, self.n_classes), device=self.device)
        self._accumulate(features, labels, train, gram, rhs)
        vi = torch.as_tensor(valid, device=self.device, dtype=torch.long)
        validation = features.index_select(0, vi).float()
        scores = []
        for regularization in lambdas:
            coef = self._solve(gram, rhs, regularization)
            scores.append(validation @ coef)
        return gram, rhs, scores

    def _select(self, fisher_scores, kernel_scores, truth, counts):
        prior = counts / counts.sum()
        factors = [
            (counts.mean() / counts).pow(power)
            for power in (0.0, 0.15, 0.30, 0.45)
        ]
        best_count = -1
        best = None
        for fi, fs in enumerate(fisher_scores):
            for ki, ks in enumerate(kernel_scores):
                for weight in (0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 0.0):
                    mixed = (1.0 - weight) * fs + weight * ks
                    for ci, factor in enumerate(factors):
                        calibrated = (
                            mixed + 1.0 / self.n_classes
                        ) * factor
                        correct = int(
                            (calibrated.argmax(1) == truth).sum().item()
                        )
                        if correct > best_count:
                            best_count = correct
                            best = (fi, ki, weight, ci)
        fi, ki, weight, ci = best
        self.class_factor = factors[ci]
        self.kernel_weight = weight
        self.validation_correct_ = best_count
        self.validation_size_ = len(truth)
        return fi, ki

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self.started_at = time.monotonic()
        self._setup(seed)
        y_train = np.asarray(y_train, dtype=np.int64)
        n = len(y_train)
        self.n_classes = int(y_train.max()) + 1
        train, valid = train_test_split(
            np.arange(n),
            test_size=0.08,
            random_state=seed,
            stratify=y_train,
        )
        self._learn_representation(X_train, train)
        labels = torch.as_tensor(
            y_train, device=self.device, dtype=torch.long
        )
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
                candidates,
                size=min(per_class, len(candidates)),
                replace=False,
            )
            anchor_indices.extend(chosen.tolist())
        anchor_indices = np.asarray(anchor_indices, dtype=np.int64)
        anchor_index_tensor = torch.as_tensor(
            anchor_indices, device=self.device, dtype=torch.long
        )
        self.anchor_fisher = fisher_features.index_select(
            0, anchor_index_tensor
        ).float()
        self.anchor_dense = dense_features.index_select(
            0, anchor_index_tensor
        ).clone()
        self.anchor_fisher_norm = self.anchor_fisher.square().sum(1)
        self.anchor_dense_norm = self.anchor_dense.square().sum(1)

        sample_count = min(4096, len(train))
        ia = torch.as_tensor(
            self.rng.choice(train, sample_count, replace=False),
            device=self.device, dtype=torch.long,
        )
        ib = torch.as_tensor(
            self.rng.choice(train, sample_count, replace=False),
            device=self.device, dtype=torch.long,
        )
        self.dense_kernel_scale = (
            dense_features.index_select(0, ia)
            - dense_features.index_select(0, ib)
        ).square().sum(1).median().clamp_min(1e-4)
        self.fisher_kernel_scale = (
            fisher_features.index_select(0, ia).float()
            - fisher_features.index_select(0, ib).float()
        ).square().sum(1).median().clamp_min(1e-4)

        landmarks = len(anchor_indices)
        landmark_kernel = torch.empty(
            (landmarks, landmarks), device=self.device
        )
        for start in range(0, landmarks, 256):
            landmark_kernel[start:start + 256] = self._kernel(
                self.anchor_fisher[start:start + 256],
                self.anchor_dense[start:start + 256],
            )
        landmark_kernel = (
            landmark_kernel + landmark_kernel.T
        ) * 0.5
        landmark_kernel.diagonal().add_(0.002)
        landmark_factor = torch.linalg.cholesky(landmark_kernel)
        del landmark_kernel

        kernel_features = torch.empty(
            (n, landmarks), device=self.device, dtype=torch.float16
        )
        for start in range(0, n, 256):
            raw = self._kernel(
                fisher_features[start:start + 256].float(),
                dense_features[start:start + 256],
            )
            mapped = torch.linalg.solve_triangular(
                landmark_factor, raw.T.contiguous(), upper=False
            ).T
            kernel_features[start:start + len(mapped)] = mapped
        del dense_features, raw, mapped

        fisher_lambdas = (0.03, 0.1, 0.3, 1.0)
        kernel_lambdas = (0.01, 0.03, 0.1, 0.3)
        fg, fr, fisher_scores = self._validation_models(
            fisher_features, labels, train, valid, fisher_lambdas
        )
        kg, kr, kernel_scores = self._validation_models(
            kernel_features, labels, train, valid, kernel_lambdas
        )
        valid_tensor = torch.as_tensor(
            valid, device=self.device, dtype=torch.long
        )
        counts = torch.as_tensor(
            np.bincount(y_train[train], minlength=self.n_classes),
            device=self.device,
            dtype=torch.float32,
        ).clamp_min(1.0)
        fi, ki = self._select(
            fisher_scores,
            kernel_scores,
            labels.index_select(0, valid_tensor),
            counts,
        )
        self.fisher_lambda_ = fisher_lambdas[fi]
        self.kernel_lambda_ = kernel_lambdas[ki]
        del fisher_scores, kernel_scores

        self._accumulate(fisher_features, labels, valid, fg, fr)
        self.fisher_coef = self._solve(
            fg, fr, self.fisher_lambda_ * n / len(train)
        )
        del fg, fr, fisher_features

        self._accumulate(kernel_features, labels, valid, kg, kr)
        kernel_coef = self._solve(
            kg, kr, self.kernel_lambda_ * n / len(train)
        )
        self.kernel_coef = torch.linalg.solve_triangular(
            landmark_factor.T, kernel_coef, upper=True
        ).contiguous()
        del kg, kr, kernel_features, landmark_factor, kernel_coef
        del self.targets

        self.fisher_coef *= 1.0 - self.kernel_weight
        self.kernel_coef *= self.kernel_weight
        self.fit_seconds_ = time.monotonic() - self.started_at
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(len(X)):
            fisher, dense = self._encode(X[i:i + 1])
            scores = fisher @ self.fisher_coef
            if self.kernel_weight > 0.0:
                scores += self._kernel(fisher, dense) @ self.kernel_coef
            scores = (
                scores + 1.0 / self.n_classes
            ) * self.class_factor
            result[i] = int(scores.argmax(1).item())
        return result
