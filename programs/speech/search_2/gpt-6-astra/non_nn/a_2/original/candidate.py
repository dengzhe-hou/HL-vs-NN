import math
import time
import numpy as np
import torch


def _unit(x):
    return x / x.square().sum(-1, keepdim=True).clamp_min(1e-20).sqrt()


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
        self.n_landmarks = 6144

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
            torch.linspace(0, math.log1p(8000.0 / 700.0), 66, device=d).exp()
            - 1.0
        )
        hz = torch.arange(257, device=d, dtype=torch.float32) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        k = torch.arange(32, device=d, dtype=torch.float32)
        j = torch.arange(64, device=d, dtype=torch.float32)
        self.dct = (
            torch.cos(math.pi / 64 * k[:, None] * (j[None] + 0.5))
            * math.sqrt(2 / 64)
        )
        self.dct[0] /= math.sqrt(2)
        self.frame_grid = torch.linspace(0, 1, self.n_frames, device=d)
        self.original_grid = torch.arange(100, device=d)[None]

    def _frontend(self, X):
        a = torch.as_tensor(
            np.asarray(X), device=self.device, dtype=torch.float32
        ) / 32768.0
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), 1)
        power = torch.stft(
            a, 512, 160, 400, self.window,
            center=True, return_complex=True,
        ).abs().square()[..., :100]
        mel = self.filters @ power
        energy = mel.sum(1)
        padded = torch.cat(
            (energy[:, :1].expand(-1, 2), energy,
             energy[:, -1:].expand(-1, 2)), 1
        )
        smooth = sum(padded[:, i:i + 100] for i in range(5)) * 0.2
        floor = smooth.amin(1, keepdim=True)
        peak = smooth.amax(1, keepdim=True)
        active = smooth > floor + 0.025 * (peak - floor)
        first = torch.where(active, self.original_grid, 100).amin(1)
        last = torch.where(active, self.original_grid, -1).amax(1)
        present = last >= first
        first = torch.where(present, (first - 6).clamp(0, 99), 0)
        last = torch.where(present, (last + 6).clamp(0, 99), 99)
        center = (first.float() + last.float()) * 0.5
        width = (last - first).float().clamp_min(35)
        start = (center - width * 0.5).clamp_min(0)
        stop = (center + width * 0.5).clamp_max(99)
        positions = start[:, None] + (
            stop - start
        )[:, None] * self.frame_grid[None]
        left = positions.floor().long().clamp(0, 99)
        right = (left + 1).clamp_max(99)
        alpha = (positions - left.float())[:, None]
        relative_floor = mel.amax((1, 2), keepdim=True) * 1e-6
        logmel = torch.maximum(mel, relative_floor).clamp_min(1e-12).log()
        lo = logmel.gather(2, left[:, None].expand(-1, 64, -1))
        hi = logmel.gather(2, right[:, None].expand(-1, 64, -1))
        logmel = lo + alpha * (hi - lo)

        cepstra = self.dct @ logmel
        cepstra -= cepstra.mean(2, keepdim=True)
        velocity = _delta(cepstra)
        frames = torch.cat(
            (cepstra, velocity, _delta(velocity)), 1
        ).transpose(1, 2).contiguous()

        band_mean = logmel.mean(2, keepdim=True)
        overall_mean = band_mean.mean(1, keepdim=True)
        centered = logmel - 0.65 * band_mean - 0.35 * overall_mean
        scale = centered.square().mean((1, 2), keepdim=True).sqrt().clamp_min(0.1)
        centered /= scale
        pooled = centered.reshape(len(X), 64, 32, 3).mean(3)
        spectral_mean = ((band_mean - overall_mean) / scale).squeeze(2)
        spectral_std = (
            (logmel - band_mean).square().mean(2).sqrt() / scale.squeeze(2)
        )
        acoustic = _unit(torch.cat(
            (pooled.flatten(1), 2 * spectral_mean, spectral_std), 1
        ))
        return frames, acoustic

    def _refresh_gmm(self):
        self.precision = self.var.reciprocal()
        self.gmm_linear = self.mu * self.precision
        self.gmm_offset = self.pi.log() - 0.5 * (
            self.mu.square() * self.precision + self.var.log()
        ).sum(1)

    def _posterior(self, z):
        return (
            z @ self.gmm_linear.T
            - 0.5 * z.square() @ self.precision.T
            + self.gmm_offset
        ).softmax(-1)

    def _learn_dictionary(self, X, train, rng):
        chosen = rng.choice(train, min(6144, len(train)), replace=False)
        samples = []
        for offset in range(0, len(chosen), self.batch_size):
            ids = chosen[offset:offset + self.batch_size]
            frames, _ = self._frontend(X[ids])
            selected = torch.as_tensor(
                rng.integers(0, self.n_frames, (len(ids), 24)),
                device=self.device,
            )
            samples.append(frames.gather(
                1, selected[:, :, None].expand(-1, -1, 96)
            ).reshape(-1, 96))
        x = torch.cat(samples)
        del samples
        self.frame_mean = x.mean(0)
        self.frame_std = x.std(0).clamp_min(1e-3)
        x.sub_(self.frame_mean).div_(self.frame_std)
        values, vectors = torch.linalg.eigh(x.T @ x / max(1, len(x) - 1))
        self.proj = (
            vectors[:, -self.pca_dim:]
            / values[-self.pca_dim:].clamp_min(1e-4).sqrt()
        )
        z = (x @ self.proj).contiguous()
        del x, values, vectors

        n, dimension = z.shape
        count = min(self.n_components, n)
        self.n_components = count
        centers = torch.empty((count, dimension), device=self.device)
        centers[0] = z[int(rng.integers(n))]
        nearest = (z - centers[0]).square().sum(1)
        for k in range(1, count):
            cumulative = nearest.double().cumsum(0)
            total = float(cumulative[-1])
            if total > 1e-15:
                target = cumulative.new_tensor(rng.random() * total)
                index = int(torch.searchsorted(cumulative, target).clamp_max(n - 1))
            else:
                index = int(rng.integers(n))
            centers[k] = z[index]
            nearest = torch.minimum(nearest, (z - centers[k]).square().sum(1))
        del nearest, cumulative

        z2 = z.square()
        for _ in range(10):
            distance = (
                z2.sum(1, keepdim=True)
                + centers.square().sum(1)[None] - 2 * z @ centers.T
            )
            assignments = distance.argmin(1)
            membership = torch.zeros((n, count), device=self.device)
            membership.scatter_(1, assignments[:, None], 1.0)
            mass = membership.sum(0)
            updated = membership.T @ z / mass[:, None].clamp_min(1)
            centers = torch.where(mass[:, None] > 0, updated, centers)
        mass = membership.sum(0).clamp_min(1)
        self.mu = centers
        self.var = (
            membership.T @ z2 / mass[:, None] - centers.square()
        ).clamp_min(0.08)
        self.pi = mass / mass.sum()
        del membership, distance, assignments, updated
        for _ in range(22):
            self._refresh_gmm()
            posterior = self._posterior(z)
            mass = posterior.sum(0).clamp_min(1e-4)
            self.mu = posterior.T @ z / mass[:, None]
            self.var = (
                posterior.T @ z2 / mass[:, None] - self.mu.square()
            ).clamp_min(0.05)
            self.pi = mass / mass.sum()
        self._refresh_gmm()
        self.first_scale = (self.var * self.pi[:, None]).rsqrt()
        self.second_scale = (2 * self.pi[:, None]).rsqrt()

    def _fisher(self, frames):
        z = ((frames - self.frame_mean) / self.frame_std) @ self.proj
        p = self._posterior(z)
        outputs = []
        batch = len(frames)
        for divisions in (1, 2, 4):
            length = self.n_frames // divisions
            a = z.reshape(batch * divisions, length, self.pca_dim)
            b = p.reshape(batch * divisions, length, self.n_components)
            mass = b.sum(1)[:, :, None]
            first_moment = b.transpose(1, 2) @ a
            second_moment = b.transpose(1, 2) @ a.square()
            first = (first_moment - mass * self.mu) * self.first_scale
            second = (
                (second_moment - 2 * first_moment * self.mu
                 + mass * self.mu.square()) / self.var - mass
            ) * self.second_scale
            fv = torch.cat((first, second), 2).flatten(1) / length
            outputs.append(
                _unit(fv.sign() * fv.abs().sqrt()).reshape(batch, -1)
            )
        return _unit(torch.cat(outputs, 1))

    @staticmethod
    def _distance(x, landmarks, norms):
        return (
            x.square().sum(1, keepdim=True)
            + norms[None] - 2 * x @ landmarks.T
        ).clamp_min(0)

    def _kernel(self, f, a):
        df = self._distance(f, self.landmark_f, self.landmark_f_norm)
        da = self._distance(a, self.landmark_a, self.landmark_a_norm)
        df /= self.f_scale
        da /= self.a_scale
        # A positive-definite sum includes both individual views and their
        # product, retaining acoustic detail and nonlinear Fisher similarity.
        return (
            0.30 * torch.exp(-da / 0.60)
            + 0.15 * torch.exp(-da / 0.18)
            + 0.35 * torch.exp(-df / 0.65)
            + 0.20 * torch.exp(-df / 0.65 - da / 0.60)
        )

    def _build_kernel_features(self, fisher, acoustic, train, y, rng):
        count = min(self.n_landmarks, len(train))
        # Half the landmarks are class-balanced; the rest follow the data.
        selected = []
        quota = count // (2 * self.n_classes)
        for label in range(self.n_classes):
            candidates = train[y[train] == label]
            if len(candidates):
                selected.extend(
                    rng.choice(candidates, min(quota, len(candidates)), replace=False)
                )
        selected = np.asarray(selected, dtype=np.int64)
        available = np.setdiff1d(train, selected, assume_unique=False)
        extra = rng.choice(available, count - len(selected), replace=False)
        selected = np.concatenate((selected, extra))
        rng.shuffle(selected)
        ids = torch.as_tensor(selected, device=self.device)

        self.landmark_f = fisher[ids, :-1].float().contiguous()
        self.landmark_a = acoustic[ids].float().contiguous()
        self.landmark_f_norm = self.landmark_f.square().sum(1)
        self.landmark_a_norm = self.landmark_a.square().sum(1)

        subset = min(1024, count)
        df = self._distance(
            self.landmark_f[:subset], self.landmark_f[:subset],
            self.landmark_f_norm[:subset],
        )
        da = self._distance(
            self.landmark_a[:subset], self.landmark_a[:subset],
            self.landmark_a_norm[:subset],
        )
        self.f_scale = float(df.median().clamp_min(0.05))
        self.a_scale = float(da.median().clamp_min(0.05))
        del df, da

        kernel = torch.empty((count, count), device=self.device)
        for offset in range(0, count, 256):
            stop = min(offset + 256, count)
            kernel[offset:stop] = self._kernel(
                self.landmark_f[offset:stop], self.landmark_a[offset:stop]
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
            features[offset:stop, :-1] = torch.linalg.solve_triangular(
                factor, k.T.contiguous(), upper=False
            ).T.half()
            features[offset:stop, -1] = 1
        return features, factor

    def _accumulate(self, features, labels, indices, gram=None, rhs=None):
        dimension = features.shape[1]
        if gram is None:
            gram = torch.zeros((dimension, dimension), device=self.device)
            rhs = torch.zeros((dimension, self.n_classes), device=self.device)
        for offset in range(0, len(indices), 512):
            ids = torch.as_tensor(
                indices[offset:offset + 512], device=self.device
            )
            x = features[ids].float()
            targets = torch.zeros((len(ids), self.n_classes), device=self.device)
            targets.scatter_(1, labels[ids, None], 1)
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
        outputs = []
        for offset in range(0, len(indices), 512):
            ids = torch.as_tensor(
                indices[offset:offset + 512], device=self.device
            )
            outputs.append(features[ids].float() @ coef)
        return torch.cat(outputs)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        self._setup(seed)
        rng = np.random.default_rng(seed)
        y = np.asarray(y_train, dtype=np.int64)
        n = len(y)
        if n == 0:
            raise ValueError("Training data must be nonempty.")
        self.n_classes = int(y.max()) + 1
        labels = torch.as_tensor(y, device=self.device)

        training, validation = [], []
        for label in np.unique(y):
            ids = np.flatnonzero(y == label)
            rng.shuffle(ids)
            held = min(max(1, int(round(0.08 * len(ids)))), len(ids) - 1)
            validation.append(ids[:held])
            training.append(ids[held:])
        train = np.concatenate(training)
        valid = np.concatenate(validation)
        rng.shuffle(train)
        rng.shuffle(valid)
        if not len(valid):
            raise ValueError("At least one class must have two samples.")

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
            fisher[offset:stop, :-1] = self._fisher(frames).half()
            fisher[offset:stop, -1] = 1
            acoustic[offset:stop] = a.half()
        del frames, a

        kernel_features, kernel_factor = self._build_kernel_features(
            fisher, acoustic, train, y, rng
        )
        del acoustic

        regularizations = (0.1, 0.03, 0.3, 1.0)
        fisher_gram, fisher_rhs = self._accumulate(fisher, labels, train)
        fisher_scores = {}
        for lam in regularizations:
            coef = self._solve(fisher_gram, fisher_rhs, lam)
            fisher_scores[lam] = self._scores(fisher, coef, valid)
            del coef
            if time.monotonic() - started > 2700:
                break

        kernel_gram, kernel_rhs = self._accumulate(
            kernel_features, labels, train
        )
        kernel_scores = {}
        for lam in (0.03, 0.1, 0.3, 1.0):
            coef = self._solve(kernel_gram, kernel_rhs, lam)
            kernel_scores[lam] = self._scores(kernel_features, coef, valid)
            del coef

        target = labels[torch.as_tensor(valid, device=self.device)]
        counts = np.bincount(y[train], minlength=self.n_classes).astype(np.float64)
        prior = torch.as_tensor(
            np.maximum(counts, 1) / max(1.0, counts.mean()),
            device=self.device, dtype=torch.float32,
        )
        corrections = [prior.pow(-p) for p in (0.0, 0.15, 0.30)]
        best_count = -1
        best = None
        for fl, fs in fisher_scores.items():
            for kl, ks in kernel_scores.items():
                for weight in (0.25, 0.40, 0.55, 0.70, 0.85, 1.0, 0.0):
                    combined = (1 - weight) * fs + weight * ks
                    for ci, correction in enumerate(corrections):
                        correct = int((
                            (combined * correction).argmax(1) == target
                        ).sum())
                        if correct > best_count:
                            best_count = correct
                            best = (fl, kl, weight, ci)

        fl, kl, weight, ci = best
        self.fisher_regularization = fl
        self.kernel_regularization = kl
        self.kernel_weight = weight
        self.class_correction = corrections[ci]
        self.validation_accuracy = best_count / len(valid)
        del fisher_scores, kernel_scores, target

        self._accumulate(fisher, labels, valid, fisher_gram, fisher_rhs)
        scale = n / len(train)
        coef = self._solve(fisher_gram, fisher_rhs, fl * scale)
        self.fisher_coef = (coef[:-1] * (1 - weight)).contiguous()
        self.bias = coef[-1] * (1 - weight)
        del coef, fisher_gram, fisher_rhs, fisher

        self._accumulate(
            kernel_features, labels, valid, kernel_gram, kernel_rhs
        )
        coef = self._solve(kernel_gram, kernel_rhs, kl * scale)
        self.kernel_coef = (
            torch.linalg.solve_triangular(
                kernel_factor.T, coef[:-1], upper=True
            ) * weight
        ).contiguous()
        self.bias += coef[-1] * weight
        del coef, kernel_gram, kernel_rhs, kernel_features, kernel_factor

        # Inference always uses a fixed single-example execution shape.
        # This makes labels independent of query batching and ordering.
        self.fisher_coef *= self.class_correction[None]
        self.kernel_coef *= self.class_correction[None]
        self.bias *= self.class_correction
        torch.cuda.synchronize()
        self.fit_seconds = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        predictions = torch.empty(n, device=self.device, dtype=torch.int64)
        for i in range(n):
            frames, acoustic = self._frontend(X[i:i + 1])
            fisher = self._fisher(frames).half().float()
            scores = self.bias
            if self.kernel_weight < 1:
                scores = scores + fisher @ self.fisher_coef
            if self.kernel_weight > 0:
                scores = scores + self._kernel(
                    fisher, acoustic.half().float()
                ) @ self.kernel_coef
            predictions[i] = scores.argmax()
        return predictions.cpu().numpy().astype(np.int64, copy=False)
