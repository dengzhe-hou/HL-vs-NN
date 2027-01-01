import math
import time
import numpy as np
import torch


def _unit(x):
    return x / x.square().sum(dim=-1, keepdim=True).clamp_min(1e-20).sqrt()


def _delta(x):
    z = torch.cat(
        (x[..., :1].expand(*x.shape[:-1], 2),
         x,
         x[..., -1:].expand(*x.shape[:-1], 2)),
        dim=-1,
    )
    return (
        2.0 * (z[..., 4:] - z[..., :-4])
        + z[..., 3:-1] - z[..., 1:-3]
    ) * 0.1


class Classifier:
    def __init__(self):
        self.device = "cuda"
        self.n_components = 48
        self.pca_dim = 32
        self.n_frames = 96
        self.batch_size = 128
        self.n_landmarks = 8192

    def _setup(self, seed):
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required.")
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(
                0.0, math.log1p(8000.0 / 700.0), 66, device=d
            ).exp() - 1.0
        )
        hz = torch.arange(257, device=d, dtype=torch.float32) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(
            slopes[:-1], 1.0 - slopes[1:]
        ).clamp_min(0.0)

        k = torch.arange(32, device=d, dtype=torch.float32)
        j = torch.arange(64, device=d, dtype=torch.float32)
        self.dct = torch.cos(
            math.pi / 64.0 * k[:, None] * (j[None] + 0.5)
        ) * math.sqrt(2.0 / 64.0)
        self.dct[0] /= math.sqrt(2.0)
        self.frame_grid = torch.linspace(0.0, 1.0, 96, device=d)
        self.original_grid = torch.arange(100, device=d)[None]

    def _frontend(self, X):
        a = torch.as_tensor(
            np.asarray(X), device=self.device, dtype=torch.float32
        ) / 32768.0
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), dim=1)
        power = torch.stft(
            a, n_fft=512, hop_length=160, win_length=400,
            window=self.window, center=True, return_complex=True,
        ).abs().square()[..., :100]
        mel = self.filters @ power

        energy = mel.sum(dim=1)
        padded = torch.cat(
            (energy[:, :1].expand(-1, 2),
             energy,
             energy[:, -1:].expand(-1, 2)),
            dim=1,
        )
        smooth = (
            padded[:, :-4] + padded[:, 1:-3] + padded[:, 2:-2]
            + padded[:, 3:-1] + padded[:, 4:]
        ) * 0.2
        floor = smooth.amin(dim=1, keepdim=True)
        peak = smooth.amax(dim=1, keepdim=True)
        active = smooth > floor + 0.025 * (peak - floor)
        first = torch.where(active, self.original_grid, 100).amin(dim=1)
        last = torch.where(active, self.original_grid, -1).amax(dim=1)
        present = last >= first
        first = torch.where(present, (first - 6).clamp(0, 99), 0)
        last = torch.where(present, (last + 6).clamp(0, 99), 99)

        center = (first.float() + last.float()) * 0.5
        width = (last - first).float().clamp_min(35.0)
        start = (center - width * 0.5).clamp_min(0.0)
        stop = (center + width * 0.5).clamp_max(99.0)
        positions = (
            start[:, None]
            + (stop - start)[:, None] * self.frame_grid[None]
        )
        left = positions.floor().long().clamp(0, 99)
        right = (left + 1).clamp_max(99)
        alpha = (positions - left.float())[:, None]

        relative_floor = mel.amax(dim=(1, 2), keepdim=True) * 1e-6
        logmel = torch.log(torch.maximum(mel, relative_floor).clamp_min(1e-12))
        lo = logmel.gather(2, left[:, None].expand(-1, 64, -1))
        hi = logmel.gather(2, right[:, None].expand(-1, 64, -1))
        logmel = lo + alpha * (hi - lo)

        cepstra = self.dct @ logmel
        cepstra -= cepstra.mean(dim=2, keepdim=True)
        velocity = _delta(cepstra)
        frames = torch.cat(
            (cepstra, velocity, _delta(velocity)), dim=1
        ).transpose(1, 2).contiguous()

        band_mean = logmel.mean(dim=2, keepdim=True)
        overall_mean = band_mean.mean(dim=1, keepdim=True)
        centered = logmel - 0.65 * band_mean - 0.35 * overall_mean
        scale = centered.square().mean(
            dim=(1, 2), keepdim=True
        ).sqrt().clamp_min(0.1)
        pooled = (centered / scale).reshape(
            len(X), 64, 32, 3
        ).mean(dim=3)
        spectral_mean = ((band_mean - overall_mean) / scale).squeeze(2)
        spectral_std = (
            (logmel - band_mean).square().mean(dim=2).sqrt()
            / scale.squeeze(2)
        )
        acoustic = _unit(torch.cat(
            (pooled.flatten(1), 2.0 * spectral_mean, spectral_std), dim=1
        ))
        return frames, acoustic

    def _refresh_gmm(self):
        self.precision = self.var.reciprocal()
        self.gmm_linear = self.mu * self.precision
        self.gmm_offset = self.pi.log() - 0.5 * (
            self.mu.square() * self.precision + self.var.log()
        ).sum(dim=1)

    def _posterior(self, z):
        return (
            z @ self.gmm_linear.T
            - 0.5 * z.square() @ self.precision.T
            + self.gmm_offset
        ).softmax(dim=-1)

    def _learn_dictionary(self, X, indices, rng):
        chosen = rng.choice(indices, min(6144, len(indices)), replace=False)
        samples = []
        for offset in range(0, len(chosen), self.batch_size):
            ids = chosen[offset:offset + self.batch_size]
            frames, _ = self._frontend(X[ids])
            positions = torch.as_tensor(
                rng.integers(0, 96, size=(len(ids), 24)),
                device=self.device, dtype=torch.long,
            )
            samples.append(frames.gather(
                1, positions[:, :, None].expand(-1, -1, 96)
            ).reshape(-1, 96))
        x = torch.cat(samples)
        del samples
        self.frame_mean = x.mean(dim=0)
        self.frame_std = x.std(dim=0).clamp_min(1e-3)
        x.sub_(self.frame_mean).div_(self.frame_std)
        covariance = x.T @ x / max(1, len(x) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        self.proj = (
            vectors[:, -self.pca_dim:]
            / values[-self.pca_dim:].clamp_min(1e-4).sqrt()
        )
        z = (x @ self.proj).contiguous()
        del x, covariance, values, vectors

        n, dimension = z.shape
        count = min(self.n_components, n)
        self.n_components = count
        centers = torch.empty((count, dimension), device=self.device)
        centers[0] = z[int(rng.integers(n))]
        nearest = (z - centers[0]).square().sum(dim=1)
        for k in range(1, count):
            cumulative = nearest.double().cumsum(dim=0)
            total = float(cumulative[-1])
            if total > 1e-15:
                target = torch.tensor(
                    rng.random() * total, device=self.device,
                    dtype=torch.float64,
                )
                selected = int(
                    torch.searchsorted(cumulative, target).clamp_max(n - 1)
                )
            else:
                selected = int(rng.integers(n))
            centers[k] = z[selected]
            nearest = torch.minimum(
                nearest, (z - centers[k]).square().sum(dim=1)
            )

        z2 = z.square()
        for _ in range(10):
            distances = (
                z2.sum(dim=1, keepdim=True)
                + centers.square().sum(dim=1)[None]
                - 2.0 * z @ centers.T
            )
            assignment = distances.argmin(dim=1)
            membership = torch.zeros((n, count), device=self.device)
            membership.scatter_(1, assignment[:, None], 1.0)
            mass = membership.sum(dim=0)
            updated = membership.T @ z / mass[:, None].clamp_min(1.0)
            centers = torch.where(mass[:, None] > 0, updated, centers)

        mass = membership.sum(dim=0).clamp_min(1.0)
        self.mu = centers
        self.var = (
            membership.T @ z2 / mass[:, None] - centers.square()
        ).clamp_min(0.08)
        self.pi = mass / mass.sum()
        del distances, assignment, membership, updated, nearest

        for _ in range(20):
            self._refresh_gmm()
            p = self._posterior(z)
            mass = p.sum(dim=0).clamp_min(1e-4)
            self.mu = p.T @ z / mass[:, None]
            self.var = (
                p.T @ z2 / mass[:, None] - self.mu.square()
            ).clamp_min(0.05)
            self.pi = mass / mass.sum()
        self._refresh_gmm()
        self.first_scale = (self.var * self.pi[:, None]).rsqrt()
        self.second_scale = (2.0 * self.pi[:, None]).rsqrt()

    def _fisher(self, frames):
        z = ((frames - self.frame_mean) / self.frame_std) @ self.proj
        p = self._posterior(z)
        batch = len(z)
        outputs = []
        for divisions in (1, 2, 4):
            length = 96 // divisions
            a = z.reshape(batch * divisions, length, self.pca_dim)
            b = p.reshape(batch * divisions, length, self.n_components)
            mass = b.sum(dim=1)[:, :, None]
            first_moment = b.transpose(1, 2) @ a
            second_moment = b.transpose(1, 2) @ a.square()
            first = (first_moment - mass * self.mu) * self.first_scale
            second = (
                (second_moment - 2.0 * first_moment * self.mu
                 + mass * self.mu.square()) / self.var - mass
            ) * self.second_scale
            fv = torch.cat((first, second), dim=2).flatten(1) / length
            fv = _unit(fv.sign() * fv.abs().sqrt())
            outputs.append(fv.reshape(batch, -1))
        return _unit(torch.cat(outputs, dim=1))

    def _kernel(self, fisher, acoustic):
        df = (
            fisher.square().sum(dim=1, keepdim=True)
            + self.landmark_fisher_norm[None]
            - 2.0 * fisher @ self.landmark_fisher.T
        ).clamp_min_(0.0)
        da = (
            acoustic.square().sum(dim=1, keepdim=True)
            + self.landmark_acoustic_norm[None]
            - 2.0 * acoustic @ self.landmark_acoustic.T
        ).clamp_min_(0.0)

        df.div_(self.fisher_scale)
        da.div_(self.acoustic_scale)
        acoustic_kernel = (
            0.7 * torch.exp(-da / 0.60)
            + 0.3 * torch.exp(-da / 0.18)
        )
        fisher_kernel = (
            0.65 * torch.exp(-df / 0.80)
            + 0.35 * torch.exp(-df / 0.30)
        )
        interaction = torch.exp(-df / 0.85 - da / 0.85)
        return (
            0.40 * acoustic_kernel
            + 0.40 * fisher_kernel
            + 0.20 * interaction
        )

    def _distance_scale(self, x):
        x = x[:1024]
        norms = x.square().sum(dim=1)
        distances = (
            norms[:, None] + norms[None] - 2.0 * x @ x.T
        ).clamp_min_(0.0)
        return float(distances.median().clamp_min(0.05))

    def _build_nystrom(self, fisher, acoustic, train, y_np, rng):
        count = min(self.n_landmarks, len(train))
        per_class = max(1, count // (2 * self.n_classes))
        selected_parts = []
        for label in range(self.n_classes):
            candidates = train[y_np[train] == label]
            if len(candidates):
                selected_parts.append(rng.choice(
                    candidates, min(per_class, len(candidates)), replace=False
                ))
        selected = np.concatenate(selected_parts)
        remaining = np.setdiff1d(train, selected, assume_unique=False)
        if len(selected) < count:
            selected = np.concatenate((
                selected,
                rng.choice(remaining, count - len(selected), replace=False),
            ))
        rng.shuffle(selected)
        ids = torch.as_tensor(selected, device=self.device)
        self.landmark_fisher = fisher[ids, :-1].float().contiguous()
        self.landmark_acoustic = acoustic[ids].float().contiguous()
        self.landmark_fisher_norm = self.landmark_fisher.square().sum(dim=1)
        self.landmark_acoustic_norm = self.landmark_acoustic.square().sum(dim=1)
        self.fisher_scale = self._distance_scale(self.landmark_fisher)
        self.acoustic_scale = self._distance_scale(self.landmark_acoustic)

        kernel = torch.empty((count, count), device=self.device)
        for offset in range(0, count, 256):
            stop = min(offset + 256, count)
            kernel[offset:stop] = self._kernel(
                self.landmark_fisher[offset:stop],
                self.landmark_acoustic[offset:stop],
            )
        kernel = (kernel + kernel.T) * 0.5
        kernel.diagonal().add_(0.002)
        factor = torch.linalg.cholesky(kernel)
        del kernel

        features = torch.empty(
            (len(fisher), count + 1),
            device=self.device, dtype=torch.float16,
        )
        for offset in range(0, len(fisher), 256):
            stop = min(offset + 256, len(fisher))
            k = self._kernel(
                fisher[offset:stop, :-1].float(),
                acoustic[offset:stop].float(),
            )
            whitened = torch.linalg.solve_triangular(
                factor, k.T.contiguous(), upper=False
            ).T
            features[offset:stop, :-1] = whitened
            features[offset:stop, -1] = 1.0
        return features, factor

    def _accumulate(self, features, labels, indices, gram=None, rhs=None):
        dimension = features.shape[1]
        if gram is None:
            gram = torch.zeros(
                (dimension, dimension), device=self.device,
                dtype=torch.float32,
            )
            rhs = torch.zeros(
                (dimension, self.n_classes), device=self.device,
                dtype=torch.float32,
            )
        for offset in range(0, len(indices), 512):
            ids = torch.as_tensor(
                indices[offset:offset + 512],
                device=self.device, dtype=torch.long,
            )
            x = features[ids].float()
            targets = torch.zeros(
                (len(ids), self.n_classes), device=self.device
            )
            targets.scatter_(1, labels[ids, None], 1.0)
            gram.addmm_(x.T, x)
            rhs.addmm_(x.T, targets)
        return gram, rhs

    def _solve(self, gram, rhs, regularization):
        a = gram.clone()
        a.diagonal().add_(regularization)
        a[-1, -1] -= regularization * 0.999
        factor = torch.linalg.cholesky(a)
        return torch.cholesky_solve(rhs, factor)

    def _scores(self, features, coef, indices):
        result = []
        for offset in range(0, len(indices), 512):
            ids = torch.as_tensor(
                indices[offset:offset + 512], device=self.device
            )
            result.append(features[ids].float() @ coef)
        return torch.cat(result)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        self._setup(seed)
        rng = np.random.default_rng(seed)
        y_np = np.asarray(y_train, dtype=np.int64)
        n = len(y_np)
        if n == 0:
            raise ValueError("Training data must be nonempty.")
        self.n_classes = int(y_np.max()) + 1
        labels = torch.as_tensor(y_np, device=self.device)

        train_parts, valid_parts = [], []
        for label in np.unique(y_np):
            ids = np.flatnonzero(y_np == label)
            rng.shuffle(ids)
            held_out = min(
                max(1, int(round(0.08 * len(ids)))), len(ids) - 1
            )
            valid_parts.append(ids[:held_out])
            train_parts.append(ids[held_out:])
        train = np.concatenate(train_parts)
        valid = np.concatenate(valid_parts)
        rng.shuffle(train)
        rng.shuffle(valid)
        if len(valid) == 0:
            raise ValueError("Validation requires a class with two examples.")

        self._learn_dictionary(X_train, train, rng)
        dimension = 14 * self.n_components * self.pca_dim
        fisher = torch.empty(
            (n, dimension + 1), device=self.device, dtype=torch.float16
        )
        acoustic = torch.empty(
            (n, 2176), device=self.device, dtype=torch.float16
        )
        for offset in range(0, n, self.batch_size):
            stop = min(offset + self.batch_size, n)
            frames, a = self._frontend(X_train[offset:stop])
            fisher[offset:stop, :-1] = self._fisher(frames)
            fisher[offset:stop, -1] = 1.0
            acoustic[offset:stop] = a
        del frames, a

        kernel_features, factor = self._build_nystrom(
            fisher, acoustic, train, y_np, rng
        )
        del acoustic

        fisher_gram, fisher_rhs = self._accumulate(fisher, labels, train)
        fisher_scores = {}
        for lam in (0.1, 1.0, 0.01, 10.0):
            coef = self._solve(fisher_gram, fisher_rhs, lam)
            fisher_scores[lam] = self._scores(fisher, coef, valid)
            del coef
            if time.monotonic() - started > 2850:
                break

        kernel_gram, kernel_rhs = self._accumulate(
            kernel_features, labels, train
        )
        kernel_scores = {}
        for lam in (0.03, 0.1, 0.01, 1.0):
            coef = self._solve(kernel_gram, kernel_rhs, lam)
            kernel_scores[lam] = self._scores(kernel_features, coef, valid)
            del coef
            if time.monotonic() - started > 3250:
                break

        valid_labels = labels[torch.as_tensor(valid, device=self.device)]
        counts = np.bincount(y_np[train], minlength=self.n_classes)
        log_frequency = torch.as_tensor(
            np.log(np.maximum(counts, 1) / max(1.0, counts.mean())),
            device=self.device, dtype=torch.float32,
        )

        best_count = -1
        best = None
        for fisher_lam, fs in fisher_scores.items():
            for kernel_lam, ks in kernel_scores.items():
                for weight in (0.0, 0.25, 0.5, 0.65, 0.8, 1.0):
                    mixed = (1.0 - weight) * fs + weight * ks
                    for correction in (0.0, 0.01, 0.02, 0.04):
                        prediction = (
                            mixed - correction * log_frequency
                        ).argmax(dim=1)
                        correct = int((prediction == valid_labels).sum())
                        if correct > best_count:
                            best_count = correct
                            best = (
                                fisher_lam, kernel_lam, weight, correction
                            )

        (
            self.fisher_regularization,
            self.kernel_regularization,
            self.kernel_weight,
            self.prior_correction,
        ) = best
        self.validation_accuracy = best_count / len(valid)
        self.class_bias = -self.prior_correction * log_frequency
        del fisher_scores, kernel_scores, valid_labels

        scale = n / len(train)
        if self.kernel_weight < 1.0:
            self._accumulate(
                fisher, labels, valid, fisher_gram, fisher_rhs
            )
            coef = self._solve(
                fisher_gram, fisher_rhs,
                self.fisher_regularization * scale,
            )
            coef.mul_(1.0 - self.kernel_weight)
            self.fisher_coef = coef[:-1].contiguous()
            self.class_bias = self.class_bias + coef[-1]
            del coef
        else:
            self.fisher_coef = None
        del fisher_gram, fisher_rhs, fisher

        if self.kernel_weight > 0.0:
            self._accumulate(
                kernel_features, labels, valid, kernel_gram, kernel_rhs
            )
            coef = self._solve(
                kernel_gram, kernel_rhs,
                self.kernel_regularization * scale,
            )
            self.kernel_coef = torch.linalg.solve_triangular(
                factor.T, coef[:-1].contiguous(), upper=True
            ) * self.kernel_weight
            self.class_bias = (
                self.class_bias + coef[-1] * self.kernel_weight
            )
            del coef
        else:
            self.kernel_coef = None
            del self.landmark_fisher, self.landmark_acoustic
            del self.landmark_fisher_norm, self.landmark_acoustic_norm

        del kernel_gram, kernel_rhs, kernel_features, factor
        torch.cuda.synchronize()
        self.fit_seconds = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        predictions = torch.empty(
            n, device=self.device, dtype=torch.int64
        )
        # A fixed one-example execution shape makes predictions independent
        # of caller batching and ordering, without storing predictions.
        for i in range(n):
            frames, acoustic = self._frontend(X[i:i + 1])
            fisher = self._fisher(frames).half().float()
            scores = self.class_bias[None].clone()
            if self.fisher_coef is not None:
                scores.add_(fisher @ self.fisher_coef)
            if self.kernel_coef is not None:
                acoustic = acoustic.half().float()
                scores.add_(self._kernel(fisher, acoustic) @ self.kernel_coef)
            predictions[i] = scores.argmax(dim=1)[0]

        return predictions.cpu().numpy()
