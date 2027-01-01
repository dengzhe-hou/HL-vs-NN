import math
import time
import numpy as np
import torch


def _unit(x):
    return x / x.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)


def _delta(x):
    z = torch.cat((x[:, :, :1].expand(-1, -1, 2),
                   x,
                   x[:, :, -1:].expand(-1, -1, 2)), dim=2)
    return (2.0 * (z[:, :, 4:] - z[:, :, :-4])
            + z[:, :, 3:-1] - z[:, :, 1:-3]) * 0.1


class Classifier:
    def __init__(self):
        self.fitted_ = False

    def _setup(self, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.90)
            torch.backends.cuda.matmul.allow_tf32 = False

        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(0.0, math.log1p(8000.0 / 700.0), 66,
                           device=d).exp() - 1.0
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        i = torch.arange(64, device=d, dtype=torch.float32)
        self.dct = torch.cos(
            math.pi / 64.0 * i[:, None] * (i[None, :] + 0.5)
        ) * math.sqrt(2.0 / 64.0)
        self.dct[0] /= math.sqrt(2.0)
        self.grid96 = torch.linspace(0.0, 1.0, 96, device=d)
        self.components = 48
        self.dimension = 32
        self.fisher_dim = 7 * 2 * self.components * self.dimension
        self.block_sizes = (64 * 32, 64 * 24, 24 * 24)
        self.raw_dim = sum(self.block_sizes)

    def _resample(self, x, positions):
        lo = positions.floor().long().clamp(0, x.shape[2] - 1)
        hi = (lo + 1).clamp_max(x.shape[2] - 1)
        alpha = (positions - lo).unsqueeze(1)
        lo = lo.unsqueeze(1).expand(-1, x.shape[1], -1)
        hi = hi.unsqueeze(1).expand(-1, x.shape[1], -1)
        a = x.gather(2, lo)
        b = x.gather(2, hi)
        return a + (b - a) * alpha

    def _resize(self, x, length):
        positions = torch.linspace(
            0.0, float(x.shape[2] - 1), length, device=self.device
        ).unsqueeze(0).expand(x.shape[0], -1)
        return self._resample(x, positions)

    def _acoustics(self, X):
        a = torch.as_tensor(
            np.asarray(X), device=self.device
        ).to(torch.float32) / 32768.0
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), dim=1)
        spectrum = torch.stft(
            a, n_fft=512, hop_length=160, win_length=400,
            window=self.window, center=True, pad_mode="reflect",
            return_complex=True
        )
        power = spectrum.real.square() + spectrum.imag.square()
        mel = self.filters @ power
        energy = mel.sum(1)
        padded = torch.cat(
            (energy[:, :1].expand(-1, 2),
             energy,
             energy[:, -1:].expand(-1, 2)), dim=1
        )
        smooth = sum(padded[:, k:k + energy.shape[1]] for k in range(5)) / 5.0
        peak = smooth.amax(1)
        floor = smooth.kthvalue(max(1, smooth.shape[1] // 6), dim=1).values
        threshold = torch.maximum(
            peak * 0.005, torch.minimum(floor * 3.0, peak * 0.08)
        )
        active = smooth > threshold[:, None]
        first = active.to(torch.int32).argmax(1).float()
        last = (
            active.shape[1] - 1
            - active.flip(1).to(torch.int32).argmax(1)
        ).float()
        silent = peak < 1e-12
        first = torch.where(silent, torch.zeros_like(first), first)
        last = torch.where(
            silent, torch.full_like(last, float(active.shape[1] - 1)), last
        )
        left = (first - 4.0).clamp_min(0)
        right = (last + 4.0).clamp_max(active.shape[1] - 1)
        width = (right - left).clamp_min(24.0)
        midpoint = (left + right) * 0.5
        left = (midpoint - width * 0.5).clamp_min(0)
        right = (left + width).clamp_max(active.shape[1] - 1)
        left = (right - width).clamp_min(0)

        logmel = mel.clamp_min(1e-10).log()
        logmel = torch.maximum(
            logmel, logmel.amax((1, 2), keepdim=True) - 16.0
        )
        positions = (
            left[:, None]
            + (right - left)[:, None] * self.grid96[None, :]
        )
        aligned = self._resample(logmel, positions)
        cep = self.dct[:32] @ aligned
        cep = cep - cep.mean(2, keepdim=True)
        dc = _delta(cep)
        frames = torch.cat((cep, dc, _delta(dc)), dim=1)
        frames = frames.transpose(1, 2).contiguous()

        aligned = aligned - aligned.mean((1, 2), keepdim=True)
        aligned = aligned - 0.35 * aligned.mean(2, keepdim=True)
        whole = logmel - logmel.mean((1, 2), keepdim=True)
        whole = whole - 0.35 * whole.mean(2, keepdim=True)
        raw = torch.cat((
            self._resize(aligned, 32).flatten(1),
            self._resize(whole, 24).flatten(1),
            self._resize(dc[:, :24], 24).flatten(1)
        ), dim=1)
        return frames, raw

    def _posterior(self, z):
        logits = z @ self.gmm_linear.T
        logits -= 0.5 * (z.square() @ self.gmm_precision.T)
        logits += self.gmm_offset
        return logits.softmax(-1)

    def _refresh_gmm(self):
        self.gmm_precision = self.var.reciprocal()
        self.gmm_linear = self.mu * self.gmm_precision
        self.gmm_offset = (
            self.pi.log()
            - 0.5 * (self.mu.square() * self.gmm_precision
                     + self.var.log()).sum(1)
        )

    def _learn_frontend(self, X, indices, rng):
        chosen = rng.choice(indices, min(3072, len(indices)), replace=False)
        pieces = []
        for start in range(0, len(chosen), 96):
            frames, _ = self._acoustics(X[chosen[start:start + 96]])
            pieces.append(frames[:, ::2].reshape(-1, 96))
        x = torch.cat(pieces)
        del pieces

        self.frame_mean = x.mean(0)
        self.frame_std = x.std(0).clamp_min(1e-3)
        x = (x - self.frame_mean) / self.frame_std
        covariance = x.T @ x / max(1, len(x) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.projection = (
            eigenvectors[:, -self.dimension:]
            / eigenvalues[-self.dimension:].clamp_min(1e-3).sqrt()
        )
        z = x @ self.projection
        del x
        k = min(self.components, len(z))
        if k != self.components:
            raise ValueError("Insufficient training audio for the acoustic model.")

        sample_indices = rng.choice(len(z), min(32768, len(z)), replace=False)
        sample = z[torch.as_tensor(sample_indices, device=self.device)]
        centers = [sample[int(rng.integers(len(sample)))]]
        distances = (sample - centers[0]).square().sum(1)
        for _ in range(1, k):
            probabilities = distances.double()
            probabilities /= probabilities.sum().clamp_min(1e-20)
            j = int(torch.multinomial(probabilities, 1).item())
            centers.append(sample[j])
            distances = torch.minimum(
                distances, (sample - sample[j]).square().sum(1)
            )
        self.mu = torch.stack(centers)
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((k,), 1.0 / k)
        self._refresh_gmm()

        for iteration in range(24):
            mass = z.new_zeros(k)
            first = z.new_zeros((k, self.dimension))
            second = z.new_zeros((k, self.dimension))
            for start in range(0, len(z), 16384):
                a = z[start:start + 16384]
                p = self._posterior(a)
                mass += p.sum(0)
                first.addmm_(p.T, a)
                second.addmm_(p.T, a.square())
            mass = mass.clamp_min(1e-3)
            self.pi = mass / mass.sum()
            self.mu = first / mass[:, None]
            self.var = (
                second / mass[:, None] - self.mu.square()
            ).clamp_min(0.04)
            self._refresh_gmm()

        self.fisher_first_scale = (self.var * self.pi[:, None]).sqrt()
        self.fisher_second_scale = (2.0 * self.pi[:, None]).sqrt()

    def _fisher(self, frames):
        z = ((frames - self.frame_mean) / self.frame_std) @ self.projection
        p = self._posterior(z)
        outputs = []
        batch = len(z)
        for count in (1, 2, 4):
            length = 96 // count
            a = z.reshape(batch * count, length, self.dimension)
            b = p.reshape(batch * count, length, self.components)
            mass = b.sum(1).unsqueeze(-1)
            first_moment = b.transpose(1, 2) @ a
            second_moment = b.transpose(1, 2) @ a.square()
            first = (
                first_moment - mass * self.mu
            ) / self.fisher_first_scale
            second = (
                (second_moment - 2.0 * first_moment * self.mu
                 + mass * self.mu.square()) / self.var - mass
            ) / self.fisher_second_scale
            fv = torch.cat((first, second), dim=2).flatten(1) / length
            fv = _unit(fv.sign() * fv.abs().sqrt())
            outputs.append(fv.reshape(batch, -1) / math.sqrt(count))
        return _unit(torch.cat(outputs, dim=1))

    def _normalize_raw(self, raw):
        raw = (raw - self.raw_mean) / self.raw_std
        blocks = []
        start = 0
        for size, weight in zip(self.block_sizes, (1.0, 0.5, 0.35)):
            blocks.append(_unit(raw[:, start:start + size]) * weight)
            start += size
        return _unit(torch.cat(blocks, dim=1))

    def _kernel(self, a, b):
        distances = (2.0 - 2.0 * (a @ b.T)).clamp_min(0)
        distances /= self.kernel_scale
        return (
            0.25 * torch.exp(-distances / 0.20)
            + 0.50 * torch.exp(-distances / 0.50)
            + 0.25 * torch.exp(-distances / 1.00)
        )

    def _statistics(self, features, labels, indices, dtype):
        dimension = features.shape[1]
        gram = torch.zeros(
            (dimension, dimension), device=self.device, dtype=dtype
        )
        cross = torch.zeros(
            (dimension, self.classes), device=self.device, dtype=dtype
        )
        total = torch.zeros(dimension, device=self.device, dtype=torch.float64)
        counts = torch.zeros(self.classes, device=self.device, dtype=torch.float64)
        for start in range(0, len(indices), 512):
            ids = torch.as_tensor(
                indices[start:start + 512], device=self.device, dtype=torch.long
            )
            a = features[ids].to(dtype)
            y = labels[ids].to(dtype)
            gram.addmm_(a.T, a)
            cross.addmm_(a.T, y)
            total += a.sum(0, dtype=torch.float64)
            counts += y.sum(0, dtype=torch.float64)
        return gram.to(torch.float64), cross.to(torch.float64), total, counts

    def _solve(self, stats, regularization):
        gram, cross, total, counts = stats
        n = counts.sum()
        prior = counts / n
        mean = total / n
        a = gram.clone()
        a.addr_(total, total, alpha=-1.0 / float(n))
        a.diagonal().add_(regularization)
        rhs = cross - total[:, None] * prior[None, :]
        factor, info = torch.linalg.cholesky_ex(a)
        if int(info.item()) != 0:
            raise RuntimeError("Regularized covariance factorization failed.")
        del a
        coefficients = torch.cholesky_solve(rhs, factor)
        bias = prior - mean @ coefficients
        return coefficients.float(), bias.float()

    def _validation_scores(self, features, ids, coefficients, bias):
        scores = []
        for start in range(0, len(ids), 512):
            j = torch.as_tensor(ids[start:start + 512], device=self.device)
            scores.append(features[j] @ coefficients + bias)
        return torch.cat(scores)

    def _add_statistics(self, stats, features, labels, indices):
        gram, cross, total, counts = stats
        for start in range(0, len(indices), 512):
            ids = torch.as_tensor(
                indices[start:start + 512], device=self.device, dtype=torch.long
            )
            a = features[ids].double()
            y = labels[ids].double()
            gram.addmm_(a.T, a)
            cross.addmm_(a.T, y)
            total += a.sum(0)
            counts += y.sum(0)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        self._setup(seed)
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train, dtype=np.int64)
        if X_train.ndim != 2 or X_train.shape[1] != 16000:
            raise ValueError("Expected PCM audio with shape (N, 16000).")
        if len(X_train) != len(y_train) or len(y_train) < 100:
            raise ValueError("Invalid training set.")
        if y_train.min() < 0:
            raise ValueError("Labels must be nonnegative integers.")

        self.classes = int(y_train.max()) + 1
        rng = np.random.default_rng(seed)
        train_parts = []
        valid_parts = []
        for c in range(self.classes):
            ids = np.flatnonzero(y_train == c)
            rng.shuffle(ids)
            count = min(max(1, int(round(0.07 * len(ids)))), max(0, len(ids) - 1))
            valid_parts.append(ids[:count])
            train_parts.append(ids[count:])
        train = np.concatenate(train_parts)
        valid = np.concatenate(valid_parts)
        rng.shuffle(train)
        rng.shuffle(valid)
        if not len(valid):
            raise ValueError("Insufficient validation samples.")

        self._learn_frontend(X_train, train, rng)

        n = len(y_train)
        fisher = torch.empty(
            (n, self.fisher_dim), device=self.device, dtype=torch.float32
        )
        raw = torch.empty(
            (n, self.raw_dim), device=self.device, dtype=torch.float32
        )
        for start in range(0, n, 128):
            frames, r = self._acoustics(X_train[start:start + 128])
            fisher[start:start + len(frames)] = self._fisher(frames)
            raw[start:start + len(frames)] = r

        norm_ids = rng.choice(train, min(16384, len(train)), replace=False)
        normalization_sample = raw[
            torch.as_tensor(norm_ids, device=self.device)
        ]
        self.raw_mean = normalization_sample.mean(0)
        self.raw_std = normalization_sample.std(0).clamp_min(0.35)
        del normalization_sample
        for start in range(0, n, 512):
            raw[start:start + 512] = self._normalize_raw(raw[start:start + 512])

        landmark_count = min(6144, len(train))
        landmark_ids = []
        quota = landmark_count // self.classes
        for c in range(self.classes):
            ids = train[y_train[train] == c]
            if len(ids):
                landmark_ids.extend(
                    rng.choice(ids, min(quota, len(ids)), replace=False).tolist()
                )
        remaining = landmark_count - len(landmark_ids)
        if remaining:
            candidates = np.setdiff1d(
                train, np.asarray(landmark_ids, dtype=np.int64),
                assume_unique=False
            )
            landmark_ids.extend(
                rng.choice(candidates, remaining, replace=False).tolist()
            )
        landmark_ids = np.asarray(landmark_ids, dtype=np.int64)
        rng.shuffle(landmark_ids)
        self.landmarks = raw[
            torch.as_tensor(landmark_ids, device=self.device)
        ].clone()

        pair_a = rng.choice(train, min(4096, len(train)), replace=False)
        pair_b = rng.choice(train, len(pair_a), replace=True)
        distances = 2.0 - 2.0 * (
            raw[torch.as_tensor(pair_a, device=self.device)]
            * raw[torch.as_tensor(pair_b, device=self.device)]
        ).sum(1)
        self.kernel_scale = float(distances.median().clamp_min(0.1).item())

        landmark_kernel = self._kernel(self.landmarks, self.landmarks)
        landmark_kernel.diagonal().add_(1e-4)
        kernel_factor = torch.linalg.cholesky(landmark_kernel)
        del landmark_kernel
        kernel_features = torch.empty(
            (n, landmark_count), device=self.device, dtype=torch.float32
        )
        for start in range(0, n, 512):
            k = self._kernel(raw[start:start + 512], self.landmarks)
            kernel_features[start:start + len(k)] = torch.linalg.solve_triangular(
                kernel_factor, k.T, upper=False
            ).T
        del raw

        labels = torch.zeros(
            (n, self.classes), device=self.device, dtype=torch.float32
        )
        label_ids = torch.as_tensor(y_train, device=self.device)
        labels.scatter_(1, label_ids[:, None], 1.0)
        validation_labels = label_ids[
            torch.as_tensor(valid, device=self.device)
        ]

        fisher_stats = self._statistics(fisher, labels, train, torch.float32)
        fisher_candidates = []
        for regularization in (0.1, 1.0, 10.0):
            coef, bias = self._solve(fisher_stats, regularization)
            scores = self._validation_scores(fisher, valid, coef, bias)
            fisher_candidates.append((regularization, scores))
        self._add_statistics(fisher_stats, fisher, labels, valid)

        best_fisher = max(
            range(len(fisher_candidates)),
            key=lambda j: int(
                (fisher_candidates[j][1].argmax(1) == validation_labels).sum()
            )
        )
        self.fisher_regularization = fisher_candidates[best_fisher][0]
        self.fisher_coef, self.fisher_bias = self._solve(
            fisher_stats, self.fisher_regularization
        )
        del fisher_stats, fisher, coef, bias

        kernel_stats = self._statistics(
            kernel_features, labels, train, torch.float64
        )
        kernel_candidates = []
        for regularization in (0.003, 0.03, 0.3):
            coef, bias = self._solve(kernel_stats, regularization)
            scores = self._validation_scores(kernel_features, valid, coef, bias)
            kernel_candidates.append((regularization, scores))

        fisher_scores = fisher_candidates[best_fisher][1]
        best_correct = -1
        best_choice = None
        for j, (regularization, scores) in enumerate(kernel_candidates):
            for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
                combined = (1.0 - weight) * fisher_scores + weight * scores
                correct = int(
                    (combined.argmax(1) == validation_labels).sum().item()
                )
                if correct > best_correct:
                    best_correct = correct
                    best_choice = (j, weight)

        best_kernel, self.kernel_weight = best_choice
        self.kernel_regularization = kernel_candidates[best_kernel][0]
        self._add_statistics(kernel_stats, kernel_features, labels, valid)
        coef, self.kernel_bias = self._solve(
            kernel_stats, self.kernel_regularization
        )
        self.kernel_coef = torch.linalg.solve_triangular(
            kernel_factor.T.double(), coef.double(), upper=True
        ).float()
        self.validation_accuracy_ = best_correct / len(valid)
        self.fit_seconds_ = time.monotonic() - started
        self.fitted_ = True

        del kernel_stats, kernel_features, kernel_factor, labels
        del fisher_candidates, kernel_candidates, coef
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not self.fitted_:
            raise RuntimeError("Call fit before predict.")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != 16000:
            raise ValueError("Expected PCM audio with shape (N, 16000).")
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        predictions = torch.empty(
            len(X), device=self.device, dtype=torch.int64
        )
        weight = self.kernel_weight
        for i in range(len(X)):
            frames, raw = self._acoustics(X[i:i + 1])
            if weight < 1.0:
                fisher = self._fisher(frames)
                score = (
                    fisher @ self.fisher_coef + self.fisher_bias
                ) * (1.0 - weight)
            if weight > 0.0:
                raw = self._normalize_raw(raw)
                kernel = self._kernel(raw, self.landmarks)
                kernel_score = (
                    kernel @ self.kernel_coef + self.kernel_bias
                ) * weight
                score = kernel_score if weight == 1.0 else score + kernel_score
            predictions[i] = score.argmax(1)[0]
        return predictions.cpu().numpy()
