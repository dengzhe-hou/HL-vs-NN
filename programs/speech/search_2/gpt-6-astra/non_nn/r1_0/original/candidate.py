import math
import time
import numpy as np
import torch


def _unit(x):
    return x / x.square().sum(-1, keepdim=True).clamp_min(1e-20).sqrt()


def _delta(x):
    z = torch.cat((x[..., :1].expand(*x.shape[:-1], 2),
                   x,
                   x[..., -1:].expand(*x.shape[:-1], 2)), dim=-1)
    return (2.0 * (z[..., 4:] - z[..., :-4])
            + z[..., 3:-1] - z[..., 1:-3]) * 0.1


class Classifier:
    def __init__(self):
        self.device = "cuda"
        self.n_components = 48
        self.pca_dim = 32
        self.n_frames = 96
        self.batch_size = 128

    def _setup(self, seed):
        if not torch.cuda.is_available():
            raise RuntimeError("This classifier requires the specified CUDA GPU.")

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(0.0, math.log1p(8000.0 / 700.0), 66, device=d).exp()
            - 1.0
        )
        hz = torch.arange(257, device=d, dtype=torch.float32) * 31.25
        slopes = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)

        k = torch.arange(32, device=d, dtype=torch.float32)
        j = torch.arange(64, device=d, dtype=torch.float32)
        self.dct = (
            torch.cos(math.pi / 64.0 * k[:, None] * (j[None, :] + 0.5))
            * math.sqrt(2.0 / 64.0)
        )
        self.dct[0] /= math.sqrt(2.0)
        self.frame_grid = torch.linspace(0.0, 1.0, self.n_frames, device=d)
        self.original_grid = torch.arange(100, device=d)[None, :]

    def _frontend(self, X):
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
            return_complex=True,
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
        has_activity = last >= first

        first = torch.where(has_activity, (first - 6).clamp(0, 99), 0)
        last = torch.where(has_activity, (last + 6).clamp(0, 99), 99)
        center = (first.float() + last.float()) * 0.5
        width = (last - first).float().clamp_min(35.0)
        start = (center - width * 0.5).clamp_min(0.0)
        stop = (center + width * 0.5).clamp_max(99.0)

        positions = (
            start[:, None]
            + (stop - start)[:, None] * self.frame_grid[None, :]
        )
        left = positions.floor().long().clamp(0, 99)
        right = (left + 1).clamp_max(99)
        alpha = (positions - left.float())[:, None, :]

        relative_floor = mel.amax(dim=(1, 2), keepdim=True) * 1e-6
        logmel = torch.log(torch.maximum(mel, relative_floor).clamp_min(1e-12))
        lo = logmel.gather(2, left[:, None, :].expand(-1, 64, -1))
        hi = logmel.gather(2, right[:, None, :].expand(-1, 64, -1))
        logmel = lo + alpha * (hi - lo)

        cepstra = self.dct @ logmel
        cepstra = cepstra - cepstra.mean(dim=2, keepdim=True)
        velocity = _delta(cepstra)
        frames = torch.cat(
            (cepstra, velocity, _delta(velocity)), dim=1
        ).transpose(1, 2).contiguous()

        band_mean = logmel.mean(dim=2, keepdim=True)
        overall_mean = band_mean.mean(dim=1, keepdim=True)
        centered = logmel - 0.65 * band_mean - 0.35 * overall_mean
        scale = centered.square().mean(dim=(1, 2), keepdim=True).sqrt()
        scale = scale.clamp_min(0.1)
        centered = centered / scale

        pooled = centered.reshape(len(X), 64, 32, 3).mean(dim=3)
        spectral_mean = ((band_mean - overall_mean) / scale).squeeze(2)
        spectral_std = (
            (logmel - band_mean).square().mean(dim=2).clamp_min(0).sqrt()
            / scale.squeeze(2)
        )
        acoustic = _unit(torch.cat(
            (pooled.flatten(1), 2.0 * spectral_mean, spectral_std), dim=1
        ))
        return frames, acoustic

    def _posterior(self, z):
        return (
            z @ self.gmm_linear.T
            - 0.5 * z.square() @ self.gmm_precision.T
            + self.gmm_offset
        ).softmax(dim=-1)

    def _refresh_gmm(self):
        self.gmm_precision = self.var.reciprocal()
        self.gmm_linear = self.mu * self.gmm_precision
        self.gmm_offset = (
            self.pi.log()
            - 0.5 * (
                self.mu.square() * self.gmm_precision + self.var.log()
            ).sum(dim=1)
        )

    def _learn_dictionary(self, X, indices, rng):
        chosen = rng.choice(indices, min(6144, len(indices)), replace=False)
        samples = []
        for offset in range(0, len(chosen), self.batch_size):
            ids = chosen[offset:offset + self.batch_size]
            frames, _ = self._frontend(X[ids])
            selected = torch.as_tensor(
                rng.integers(0, self.n_frames, size=(len(ids), 24)),
                device=self.device,
                dtype=torch.long,
            )
            samples.append(
                frames.gather(
                    1, selected[:, :, None].expand(-1, -1, frames.shape[-1])
                ).reshape(-1, frames.shape[-1])
            )

        x = torch.cat(samples, dim=0)
        del samples
        self.frame_mean = x.mean(dim=0)
        self.frame_std = x.std(dim=0).clamp_min(1e-3)
        x.sub_(self.frame_mean).div_(self.frame_std)

        covariance = (x.T @ x) / max(1, len(x) - 1)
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
            if total <= 1e-15:
                selected = int(rng.integers(n))
            else:
                target = torch.tensor(
                    rng.random() * total,
                    device=self.device,
                    dtype=torch.float64,
                )
                selected = int(torch.searchsorted(cumulative, target).clamp_max(n - 1))
            centers[k] = z[selected]
            nearest = torch.minimum(
                nearest, (z - centers[k]).square().sum(dim=1)
            )

        z2 = z.square()
        for _ in range(10):
            distance = (
                z2.sum(dim=1, keepdim=True)
                + centers.square().sum(dim=1)[None, :]
                - 2.0 * (z @ centers.T)
            )
            assignment = distance.argmin(dim=1)
            membership = torch.zeros((n, count), device=self.device)
            membership.scatter_(1, assignment[:, None], 1.0)
            mass = membership.sum(dim=0)
            updated = (membership.T @ z) / mass[:, None].clamp_min(1.0)
            centers = torch.where(mass[:, None] > 0, updated, centers)

        mass = membership.sum(dim=0).clamp_min(1.0)
        self.mu = centers
        self.var = (
            (membership.T @ z2) / mass[:, None] - centers.square()
        ).clamp_min(0.08)
        self.pi = mass / mass.sum()
        del distance, assignment, membership, updated, nearest, cumulative

        for _ in range(20):
            self._refresh_gmm()
            p = self._posterior(z)
            mass = p.sum(dim=0).clamp_min(1e-4)
            self.mu = (p.T @ z) / mass[:, None]
            self.var = (
                (p.T @ z2) / mass[:, None] - self.mu.square()
            ).clamp_min(0.05)
            self.pi = mass / mass.sum()

        self._refresh_gmm()
        self.fisher_first_scale = (
            self.var * self.pi[:, None]
        ).sqrt().reciprocal()
        self.fisher_second_scale = (
            2.0 * self.pi[:, None]
        ).sqrt().reciprocal()

    def _fisher(self, frames):
        z = ((frames - self.frame_mean) / self.frame_std) @ self.proj
        p = self._posterior(z)
        batch = len(z)
        outputs = []

        for divisions in (1, 2, 4):
            length = self.n_frames // divisions
            a = z.reshape(batch * divisions, length, self.pca_dim)
            b = p.reshape(batch * divisions, length, self.n_components)
            mass = b.sum(dim=1)[:, :, None]
            first_moment = b.transpose(1, 2) @ a
            second_moment = b.transpose(1, 2) @ a.square()

            first = (
                first_moment - mass * self.mu
            ) * self.fisher_first_scale
            second = (
                (second_moment - 2.0 * first_moment * self.mu
                 + mass * self.mu.square()) / self.var - mass
            ) * self.fisher_second_scale
            fv = torch.cat((first, second), dim=2).flatten(1) / length
            fv = _unit(fv.sign() * fv.abs().sqrt())
            outputs.append(fv.reshape(batch, -1))

        return _unit(torch.cat(outputs, dim=1))

    def _kernel(self, a):
        distance = (
            a.square().sum(dim=1, keepdim=True)
            + self.landmark_norm[None, :]
            - 2.0 * (a @ self.landmarks.T)
        ).clamp_min(0.0)
        return (
            0.7 * torch.exp(-distance / (0.60 * self.kernel_scale))
            + 0.3 * torch.exp(-distance / (0.18 * self.kernel_scale))
        )

    def _build_nystrom(self, acoustic, train_indices, rng):
        count = min(4096, len(train_indices))
        landmark_ids = rng.choice(train_indices, count, replace=False)
        ids = torch.as_tensor(landmark_ids, device=self.device)
        self.landmarks = acoustic[ids].float().contiguous()
        self.landmark_norm = self.landmarks.square().sum(dim=1)

        subset = self.landmarks[:min(1024, count)]
        distances = (
            subset.square().sum(dim=1, keepdim=True)
            + subset.square().sum(dim=1)[None, :]
            - 2.0 * (subset @ subset.T)
        ).clamp_min(0.0)
        self.kernel_scale = float(distances.median().clamp_min(0.05))

        kernel = self._kernel(self.landmarks)
        kernel = (kernel + kernel.T) * 0.5
        values, vectors = torch.linalg.eigh(kernel)
        keep = values > 1e-5
        transform = vectors[:, keep] / values[keep].sqrt()[None, :]
        del kernel, values, vectors, distances

        features = torch.empty(
            (len(acoustic), transform.shape[1] + 1),
            device=self.device,
            dtype=torch.float16,
        )
        for offset in range(0, len(acoustic), 512):
            stop = min(offset + 512, len(acoustic))
            features[offset:stop, :-1] = (
                self._kernel(acoustic[offset:stop].float()) @ transform
            ).half()
            features[offset:stop, -1] = 1.0
        return features, transform

    def _accumulate(self, features, labels, indices, gram=None, rhs=None):
        dimension = features.shape[1]
        if gram is None:
            gram = torch.zeros(
                (dimension, dimension), device=self.device, dtype=torch.float32
            )
            rhs = torch.zeros(
                (dimension, self.n_classes),
                device=self.device,
                dtype=torch.float32,
            )

        for offset in range(0, len(indices), 512):
            ids = torch.as_tensor(
                indices[offset:offset + 512],
                device=self.device,
                dtype=torch.long,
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
        factor, info = torch.linalg.cholesky_ex(a, check_errors=False)
        status = int(info)
        if status != 0:
            del factor
            a.diagonal().add_(max(0.01, regularization))
            factor = torch.linalg.cholesky(a)
        return torch.cholesky_solve(rhs, factor)

    def _validation_predictions(self, features, coef, indices):
        scores = []
        for offset in range(0, len(indices), 512):
            ids = torch.as_tensor(
                indices[offset:offset + 512], device=self.device
            )
            scores.append(features[ids].float() @ coef)
        return torch.cat(scores, dim=0)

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

        train_parts = []
        valid_parts = []
        for label in np.unique(y_np):
            ids = np.flatnonzero(y_np == label)
            rng.shuffle(ids)
            held_out = min(max(1, int(round(0.08 * len(ids)))), len(ids) - 1)
            valid_parts.append(ids[:held_out])
            train_parts.append(ids[held_out:])
        train = np.concatenate(train_parts)
        valid = np.concatenate(valid_parts)
        rng.shuffle(train)
        rng.shuffle(valid)
        if len(valid) == 0:
            raise ValueError("At least one class needs two training examples.")

        self._learn_dictionary(X_train, train, rng)
        fisher_dimension = 7 * 2 * self.n_components * self.pca_dim
        fisher = torch.empty(
            (n, fisher_dimension + 1),
            device=self.device,
            dtype=torch.float16,
        )
        acoustic = torch.empty(
            (n, 2176), device=self.device, dtype=torch.float16
        )

        for offset in range(0, n, self.batch_size):
            stop = min(offset + self.batch_size, n)
            frames, a = self._frontend(X_train[offset:stop])
            fisher[offset:stop, :-1] = self._fisher(frames).half()
            fisher[offset:stop, -1] = 1.0
            acoustic[offset:stop] = a.half()
        del frames, a

        kernel_features, transform = self._build_nystrom(acoustic, train, rng)
        del acoustic

        regularizations = (0.01, 0.1, 1.0, 10.0)
        fisher_gram, fisher_rhs = self._accumulate(fisher, labels, train)
        fisher_scores = {}
        for lam in regularizations:
            coef = self._solve(fisher_gram, fisher_rhs, lam)
            fisher_scores[lam] = self._validation_predictions(fisher, coef, valid)
            del coef
            if time.monotonic() - started > 2900:
                break

        kernel_gram, kernel_rhs = self._accumulate(
            kernel_features, labels, train
        )
        kernel_scores = {}
        for lam in regularizations:
            coef = self._solve(kernel_gram, kernel_rhs, lam)
            kernel_scores[lam] = self._validation_predictions(
                kernel_features, coef, valid
            )
            del coef

        validation_labels = labels[
            torch.as_tensor(valid, device=self.device)
        ]
        best_count = -1
        best = None
        for fisher_lam, fs in fisher_scores.items():
            for kernel_lam, ks in kernel_scores.items():
                for weight in (0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 1.0):
                    predictions = (
                        (1.0 - weight) * fs + weight * ks
                    ).argmax(dim=1)
                    correct = int((predictions == validation_labels).sum())
                    if correct > best_count:
                        best_count = correct
                        best = (fisher_lam, kernel_lam, weight)

        self.fisher_regularization, self.kernel_regularization, self.kernel_weight = best
        self.validation_accuracy = best_count / len(valid)
        del fisher_scores, kernel_scores, validation_labels

        self._accumulate(
            fisher, labels, valid, fisher_gram, fisher_rhs
        )
        scale = n / len(train)
        self.fisher_coef = self._solve(
            fisher_gram, fisher_rhs, self.fisher_regularization * scale
        ) * (1.0 - self.kernel_weight)
        del fisher_gram, fisher_rhs, fisher

        self._accumulate(
            kernel_features, labels, valid, kernel_gram, kernel_rhs
        )
        kernel_coef = self._solve(
            kernel_gram, kernel_rhs, self.kernel_regularization * scale
        )
        self.kernel_coef = (
            transform @ kernel_coef[:-1]
        ) * self.kernel_weight
        self.kernel_bias = kernel_coef[-1] * self.kernel_weight
        del kernel_gram, kernel_rhs, kernel_features, transform, kernel_coef

        self.fisher_bias = self.fisher_coef[-1].clone()
        self.fisher_coef = self.fisher_coef[:-1].contiguous()
        torch.cuda.synchronize()
        self.fit_seconds = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        result = []
        for offset in range(0, len(X), self.batch_size):
            frames, acoustic = self._frontend(X[offset:offset + self.batch_size])
            scores = self.fisher_bias + self.kernel_bias

            if self.kernel_weight < 1.0:
                scores = scores + self._fisher(frames) @ self.fisher_coef
            if self.kernel_weight > 0.0:
                acoustic = acoustic.half().float()
                scores = scores + self._kernel(acoustic) @ self.kernel_coef

            result.append(scores.argmax(dim=1))

        return torch.cat(result).cpu().numpy().astype(np.int64, copy=False)
