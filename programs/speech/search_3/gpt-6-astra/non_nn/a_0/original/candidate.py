import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _unit(x):
        return x / x.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()

    @staticmethod
    def _delta(x):
        z = torch.cat(
            (x[..., :1].expand(*x.shape[:-1], 2),
             x,
             x[..., -1:].expand(*x.shape[:-1], 2)),
            dim=-1,
        )
        return (2 * (z[..., 4:] - z[..., :-4])
                + z[..., 3:-1] - z[..., 1:-3]) * 0.1

    def _setup(self, seed):
        torch.set_num_threads(1)
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700 * (
            torch.linspace(0, math.log1p(8000 / 700), 66, device=d).exp() - 1
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        i = torch.arange(64, device=d)
        self.dct = (
            torch.cos(math.pi / 64 * i[:, None] * (i[None] + 0.5))
            * math.sqrt(2 / 64)
        )
        self.dct[0] /= math.sqrt(2)
        self.grid = torch.linspace(0, 1, 100, device=d)

    def _spectra(self, X):
        a = torch.as_tensor(
            np.asarray(X), device=self.device, dtype=torch.float32
        ) / 32768.0
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), 1)
        power = torch.stft(
            a, 512, 160, 400, self.window,
            center=True, return_complex=True,
        ).abs().square()[..., :100]
        mel = self.filters @ power
        logmel = mel.clamp_min(1e-9).log()
        peak = logmel.amax((1, 2), keepdim=True)
        logmel = torch.maximum(logmel, peak - 13)

        energy = mel.sum(1)
        floor = energy.kthvalue(20, dim=1).values[:, None]
        cumulative = (energy - floor).clamp_min(0).cumsum(1)
        total = cumulative[:, -1:]
        start = (cumulative < total * 0.015).sum(1).float() - 5
        end = (cumulative < total * 0.985).sum(1).float() + 5
        silent = total[:, 0] <= 1e-12
        start = torch.where(silent, torch.zeros_like(start), start)
        end = torch.where(silent, torch.full_like(end, 99), end)
        center = (start + end) * 0.5
        width = (end - start).clamp(40, 99)
        start = torch.minimum((center - width * 0.5).clamp_min(0), 99 - width)
        positions = start[:, None] + width[:, None] * self.grid[None]
        lo = positions.floor().long().clamp(0, 99)
        hi = (lo + 1).clamp_max(99)
        fraction = (positions - lo).unsqueeze(1)
        warped = (
            logmel.gather(2, lo[:, None].expand(-1, 64, -1)) * (1 - fraction)
            + logmel.gather(2, hi[:, None].expand(-1, 64, -1)) * fraction
        )
        return logmel, warped

    def _frames(self, mel):
        c = self.dct[:32] @ mel
        c -= c.mean(2, keepdim=True)
        dc = self._delta(c)
        return torch.cat((c, dc, self._delta(dc)), 1).transpose(1, 2).contiguous()

    def _descriptor(self, mel):
        z = mel - mel.mean((1, 2), keepdim=True)
        pooled = z.reshape(-1, 64, 25, 4).mean(-1).flatten(1)
        dc = self._delta(self.dct[:16] @ z)
        dc = dc.reshape(-1, 16, 25, 4).mean(-1).flatten(1)
        return torch.cat(
            (pooled, dc, z.mean(2),
             z.var(2, unbiased=False).clamp_min(1e-8).sqrt()), 1
        )

    def _refresh_gmm(self):
        precision = self.var.reciprocal()
        self.gmm_linear = (self.mu * precision).T.contiguous()
        self.gmm_quadratic = (-0.5 * precision).T.contiguous()
        self.gmm_offset = self.pi.log() - 0.5 * (
            self.mu.square() * precision + self.var.log()
        ).sum(1)
        self.first_scale = (self.var * self.pi[:, None]).rsqrt()
        self.second_scale = (2 * self.pi[:, None]).rsqrt()

    def _posterior(self, z):
        return (
            z @ self.gmm_linear
            + z.square() @ self.gmm_quadratic
            + self.gmm_offset
        ).softmax(-1)

    def _learn_representation(self, X, indices, rng):
        frames, descriptors = [], []
        for offset in range(0, len(indices), 96):
            original, warped = self._spectra(X[indices[offset:offset + 96]])
            f, g = self._frames(warped), self._frames(original)
            frames.append(
                torch.cat((f[:, ::3], g[:, 1::6]), 1).reshape(-1, 96)
            )
            descriptors.append(self._descriptor(warped))
        frames = torch.cat(frames)
        descriptors = torch.cat(descriptors)
        self.frame_mean = frames.mean(0)
        self.frame_std = frames.std(0).clamp_min(1e-3)
        frames = (frames - self.frame_mean) / self.frame_std
        values, vectors = torch.linalg.eigh(
            frames.T @ frames / max(1, len(frames) - 1)
        )
        self.projection = (
            vectors[:, -32:] / values[-32:].clamp_min(0.03).sqrt()
        ).contiguous()
        z = frames @ self.projection
        del frames

        centers = [z[int(rng.integers(len(z)))].clone()]
        nearest = (z - centers[0]).square().sum(1)
        for _ in range(31):
            index = int(torch.multinomial(
                nearest.clamp_min(1e-12), 1, generator=self.generator
            ).item())
            centers.append(z[index].clone())
            nearest = torch.minimum(nearest, (z - centers[-1]).square().sum(1))
        self.mu = torch.stack(centers)
        del centers, nearest

        for _ in range(8):
            distances = (
                z.square().sum(1, keepdim=True)
                + self.mu.square().sum(1)[None]
                - 2 * z @ self.mu.T
            )
            assignments = distances.argmin(1)
            counts = torch.bincount(assignments, minlength=32).float()
            sums = torch.zeros_like(self.mu)
            sums.index_add_(0, assignments, z)
            self.mu = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None],
                self.mu,
            )
        del distances, assignments, sums
        self.var = torch.ones_like(self.mu)
        self.pi = torch.full((32,), 1 / 32, device=self.device)
        for _ in range(24):
            self._refresh_gmm()
            counts = torch.zeros(32, device=self.device)
            sums = torch.zeros_like(self.mu)
            squares = torch.zeros_like(self.mu)
            for offset in range(0, len(z), 32768):
                batch = z[offset:offset + 32768]
                p = self._posterior(batch)
                counts += p.sum(0)
                sums.addmm_(p.T, batch)
                squares.addmm_(p.T, batch.square())
            counts.clamp_min_(1e-3)
            self.pi = counts / counts.sum()
            self.mu = sums / counts[:, None]
            self.var = (
                squares / counts[:, None] - self.mu.square()
            ).clamp_min(0.04)
        self._refresh_gmm()
        self.descriptor_mean = descriptors.mean(0)
        self.descriptor_std = descriptors.std(0).clamp_min(0.25)

    def _normalize_descriptor(self, x):
        return self._unit(
            ((x - self.descriptor_mean) / self.descriptor_std).clamp(-5, 5)
        )

    def _fisher(self, frames):
        z = ((frames - self.frame_mean) / self.frame_std) @ self.projection
        p = self._posterior(z)
        outputs = []
        batch = len(z)
        for count in (1, 2, 4):
            length = 100 // count
            a = z.reshape(batch * count, length, 32)
            b = p.reshape(batch * count, length, 32)
            n = b.sum(1).unsqueeze(-1)
            s = b.transpose(1, 2) @ a
            t = b.transpose(1, 2) @ a.square()
            first = (s - n * self.mu) * self.first_scale
            second = (
                (t - 2 * s * self.mu + n * self.mu.square()) / self.var - n
            ) * self.second_scale
            fv = torch.cat((first, second), 2).flatten(1) / length
            fv = fv.sign() * fv.abs().clamp_min(1e-12).sqrt()
            outputs.append(self._unit(fv).reshape(batch, -1) / math.sqrt(count))
        return self._unit(torch.cat(outputs, 1))

    def _base(self, X):
        original, warped = self._spectra(X)
        canonical = self._fisher(self._frames(warped))
        original = self._fisher(self._frames(original))
        fisher = self._unit(0.8 * canonical + 0.2 * original)
        descriptor = self._normalize_descriptor(self._descriptor(warped))
        return torch.cat((fisher, 0.65 * descriptor), 1)

    def _kernel(self, base):
        distance = (
            base.square().sum(1, keepdim=True)
            + self.landmark_norm[None]
            - 2 * base @ self.landmarks.T
        ).clamp_min(0)
        distance *= self.kernel_scale
        return (
            0.20 * (-distance).exp()
            + 0.50 * (-3 * distance).exp()
            + 0.30 * (-9 * distance).exp()
        )

    def _learn_kernel(self, X, indices):
        parts = []
        for offset in range(0, len(indices), 128):
            parts.append(self._base(X[indices[offset:offset + 128]]))
        self.landmarks = torch.cat(parts).contiguous()
        self.landmark_norm = self.landmarks.square().sum(1)
        distances = (
            self.landmarks - self.landmarks.roll(1, 0)
        ).square().sum(1)
        self.kernel_scale = float(distances.median().clamp_min(0.1).reciprocal())
        kernel = self._kernel(self.landmarks)
        kernel = (kernel + kernel.T) * 0.5
        kernel.diagonal().fill_(1.0)
        values, vectors = torch.linalg.eigh(kernel)
        self.kernel_projection = (
            vectors / values.clamp_min(0.002).sqrt()[None]
        ).contiguous()
        self.base_dim = self.landmarks.shape[1]
        self.feature_dim = self.base_dim + len(indices) + 1

    def _encode(self, X):
        base = self._base(X)
        nonlinear = self._kernel(base) @ self.kernel_projection
        return torch.cat(
            (base, 1.2 * nonlinear,
             base.new_full((len(base), 1), 0.25)), 1
        )

    def _accumulate(self, features, labels, indices, gram, rhs):
        for offset in range(0, len(indices), 768):
            index = torch.as_tensor(
                indices[offset:offset + 768],
                device=self.device, dtype=torch.long,
            )
            f = features.index_select(0, index).float()
            target = f.new_zeros((len(index), self.n_classes))
            target.scatter_(1, labels.index_select(0, index)[:, None], 1)
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, target)

    @staticmethod
    def _solve(gram, rhs, regularization):
        applied = float(regularization)
        gram.diagonal().add_(applied)
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        while int(info.item()):
            del factor
            increased = max(applied * 10, 0.1)
            if increased > 10000:
                gram.diagonal().sub_(applied)
                raise RuntimeError("Ridge covariance could not be factorized.")
            gram.diagonal().add_(increased - applied)
            applied = increased
            factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        coefficient = torch.cholesky_solve(rhs, factor)
        gram.diagonal().sub_(applied)
        return coefficient

    def _validation_scores(self, features, indices, coefficient):
        result = []
        for offset in range(0, len(indices), 512):
            index = torch.as_tensor(
                indices[offset:offset + 512],
                device=self.device, dtype=torch.long,
            )
            result.append(features.index_select(0, index).float() @ coefficient)
        return torch.cat(result)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        self._setup(seed)
        rng = np.random.default_rng(seed)
        y_train = np.asarray(y_train, dtype=np.int64)
        self.n_classes = int(y_train.max()) + 1
        training, validation = [], []
        for label in np.unique(y_train):
            indices = np.flatnonzero(y_train == label)
            rng.shuffle(indices)
            nv = max(1, int(round(len(indices) * 0.075))) if len(indices) > 1 else 0
            validation.append(indices[:nv])
            training.append(indices[nv:])
        train = np.concatenate(training)
        valid = np.concatenate(validation)
        rng.shuffle(train)
        rng.shuffle(valid)
        sample = rng.choice(train, min(4096, len(train)), replace=False)
        self._learn_representation(X_train, sample, rng)

        landmark_parts = []
        quota = max(1, 4096 // self.n_classes)
        for indices in training:
            landmark_parts.append(indices[:min(quota, len(indices))])
        landmarks = np.concatenate(landmark_parts)
        remaining = min(4096, len(train)) - len(landmarks)
        if remaining > 0:
            candidates = np.setdiff1d(train, landmarks, assume_unique=True)
            landmarks = np.concatenate((
                landmarks, rng.choice(candidates, remaining, replace=False)
            ))
        rng.shuffle(landmarks)
        self._learn_kernel(X_train, landmarks)

        features = torch.empty(
            (len(y_train), self.feature_dim),
            device=self.device, dtype=torch.float16,
        )
        for offset in range(0, len(y_train), 128):
            features[offset:offset + 128] = self._encode(
                X_train[offset:offset + 128]
            ).half()

        labels = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        gram = torch.zeros(
            (self.feature_dim, self.feature_dim),
            device=self.device, dtype=torch.float32,
        )
        rhs = gram.new_zeros((self.feature_dim, self.n_classes))
        self._accumulate(features, labels, train, gram, rhs)

        frequencies = torch.bincount(
            labels[torch.as_tensor(train, device=self.device)],
            minlength=self.n_classes,
        ).float().clamp_min(1)
        correction = -frequencies.log()
        correction -= correction.mean()
        truth = labels[torch.as_tensor(valid, device=self.device)]
        best = None
        self.validation_results_ = {}
        self.regularization_ = 0.3
        self.prior_correction_ = 0.0
        for regularization in (0.3, 0.03, 3.0, 0.003):
            if best is not None and time.monotonic() - started > 3000:
                break
            coefficient = self._solve(gram, rhs, regularization)
            if len(valid):
                scores = self._validation_scores(features, valid, coefficient)
                for strength in (0.0, 0.01, 0.02, 0.04):
                    adjusted = scores + strength * correction
                    correct = int((adjusted.argmax(1) == truth).sum())
                    error = float(
                        adjusted.square().sum()
                        - 2 * adjusted.gather(1, truth[:, None]).sum()
                    )
                    rank = (correct, -error)
                    self.validation_results_[(regularization, strength)] = correct
                    if best is None or rank > best:
                        best = rank
                        self.regularization_ = regularization
                        self.prior_correction_ = strength
                del scores
            else:
                best = (0, 0)
            del coefficient

        self._accumulate(features, labels, valid, gram, rhs)
        coefficient = self._solve(gram, rhs, self.regularization_)
        self.score_bias = self.prior_correction_ * correction

        # Fold the fixed Nystrom transform into the fitted readout.
        self.linear_coefficient = coefficient[:self.base_dim].contiguous()
        self.kernel_coefficient = (
            1.2 * self.kernel_projection
            @ coefficient[self.base_dim:-1]
        ).contiguous()
        self.constant_coefficient = (0.25 * coefficient[-1]).contiguous()

        # Retain the exact feature-space readout: quantization during fitting
        # makes this preferable to the algebraically folded approximation.
        self.coefficient = coefficient.contiguous()
        del features, labels, gram, rhs
        del self.linear_coefficient, self.kernel_coefficient
        del self.constant_coefficient
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for index in range(len(X)):
            features = self._encode(X[index:index + 1]).half().float()
            scores = features @ self.coefficient + self.score_bias
            result[index] = int(scores.argmax(1).item())
        return result
