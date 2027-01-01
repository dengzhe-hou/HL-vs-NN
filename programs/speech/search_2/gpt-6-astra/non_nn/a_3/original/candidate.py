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
            raise RuntimeError("A CUDA GPU is required.")
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(0, math.log1p(8000.0 / 700.0), 66, device=d).exp()
            - 1.0
        )
        hz = torch.arange(257, device=d, dtype=torch.float32) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        k = torch.arange(32, device=d, dtype=torch.float32)
        j = torch.arange(64, device=d, dtype=torch.float32)
        self.dct = (
            torch.cos(math.pi / 64.0 * k[:, None] * (j[None] + 0.5))
            * math.sqrt(2.0 / 64.0)
        )
        self.dct[0] /= math.sqrt(2.0)
        self.frame_grid = torch.linspace(0, 1, self.n_frames, device=d)
        self.original_grid = torch.arange(100, device=d)[None]

    def _frontend(self, X):
        a = torch.as_tensor(
            np.asarray(X), dtype=torch.float32, device=self.device
        ) / 32768.0
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), dim=1)
        power = torch.stft(
            a, n_fft=512, hop_length=160, win_length=400,
            window=self.window, center=True, return_complex=True,
        ).abs().square()[..., :100]
        mel = self.filters @ power
        energy = mel.sum(1)
        padded = torch.cat(
            (energy[:, :1].expand(-1, 2), energy,
             energy[:, -1:].expand(-1, 2)), dim=1,
        )
        smooth = (
            padded[:, :-4] + padded[:, 1:-3] + padded[:, 2:-2]
            + padded[:, 3:-1] + padded[:, 4:]
        ) * 0.2
        floor = smooth.amin(1, keepdim=True)
        peak = smooth.amax(1, keepdim=True)
        active = smooth > floor + 0.025 * (peak - floor)
        first = torch.where(active, self.original_grid, 100).amin(1)
        last = torch.where(active, self.original_grid, -1).amax(1)
        present = last >= first
        first = torch.where(present, (first - 6).clamp(0, 99), 0)
        last = torch.where(present, (last + 6).clamp(0, 99), 99)
        center = 0.5 * (first.float() + last.float())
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
            (cepstra, velocity, _delta(velocity)), dim=1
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
            (pooled.flatten(1), 2 * spectral_mean, spectral_std), dim=1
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

    def _learn_dictionary(self, X, indices, rng):
        chosen = rng.choice(indices, min(6144, len(indices)), replace=False)
        samples = []
        for offset in range(0, len(chosen), self.batch_size):
            ids = chosen[offset:offset + self.batch_size]
            frames, _ = self._frontend(X[ids])
            selected = torch.as_tensor(
                rng.integers(0, self.n_frames, size=(len(ids), 24)),
                dtype=torch.long, device=self.device,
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
            if total <= 1e-15:
                selected = int(rng.integers(n))
            else:
                target = cumulative.new_tensor(rng.random() * total)
                selected = int(torch.searchsorted(
                    cumulative, target
                ).clamp_max(n - 1))
            centers[k] = z[selected]
            nearest = torch.minimum(nearest, (z - centers[k]).square().sum(1))

        z2 = z.square()
        for _ in range(10):
            distance = (
                z2.sum(1, keepdim=True)
                + centers.square().sum(1)[None] - 2 * z @ centers.T
            )
            assignment = distance.argmin(1)
            membership = z.new_zeros((n, count))
            membership.scatter_(1, assignment[:, None], 1)
            mass = membership.sum(0)
            updated = membership.T @ z / mass[:, None].clamp_min(1)
            centers = torch.where(mass[:, None] > 0, updated, centers)
        mass = membership.sum(0).clamp_min(1)
        self.mu = centers
        self.var = (membership.T @ z2 / mass[:, None] - centers.square()).clamp_min(0.08)
        self.pi = mass / mass.sum()
        del membership, distance, assignment, updated, nearest
        for _ in range(20):
            self._refresh_gmm()
            p = self._posterior(z)
            mass = p.sum(0).clamp_min(1e-4)
            self.mu = p.T @ z / mass[:, None]
            self.var = (p.T @ z2 / mass[:, None] - self.mu.square()).clamp_min(0.05)
            self.pi = mass / mass.sum()
        self._refresh_gmm()
        self.first_scale = (self.var * self.pi[:, None]).rsqrt()
        self.second_scale = (2 * self.pi[:, None]).rsqrt()

    def _fisher(self, frames):
        z = ((frames - self.frame_mean) / self.frame_std) @ self.proj
        p = self._posterior(z)
        batch = len(z)
        outputs = []
        for divisions in (1, 2, 4):
            length = self.n_frames // divisions
            a = z.reshape(batch * divisions, length, self.pca_dim)
            b = p.reshape(batch * divisions, length, self.n_components)
            mass = b.sum(1)[:, :, None]
            s = b.transpose(1, 2) @ a
            t = b.transpose(1, 2) @ a.square()
            first = (s - mass * self.mu) * self.first_scale
            second = (
                (t - 2 * s * self.mu + mass * self.mu.square()) / self.var - mass
            ) * self.second_scale
            fv = torch.cat((first, second), dim=2).flatten(1) / length
            outputs.append(
                _unit(fv.sign() * fv.abs().sqrt()).reshape(batch, -1)
            )
        return _unit(torch.cat(outputs, dim=1))

    def _kernel(self, fisher, acoustic):
        # Both arguments and landmarks use the same stored half precision.
        fd = (
            fisher.float().square().sum(1, keepdim=True)
            + self.landmark_f_norm[None]
            - 2 * (fisher @ self.landmark_f.T).float()
        ).clamp_min(0)
        ad = (
            acoustic.float().square().sum(1, keepdim=True)
            + self.landmark_a_norm[None]
            - 2 * (acoustic @ self.landmark_a.T).float()
        ).clamp_min(0)
        fd /= self.fisher_scale
        ad /= self.acoustic_scale
        joint = 0.60 * fd + 0.40 * ad
        return (
            0.35 * torch.exp(-ad / 0.60)
            + 0.45 * torch.exp(-joint / 0.60)
            + 0.20 * torch.exp(-joint / 0.20)
        )

    def _build_nystrom(self, fisher, acoustic, train, y, rng):
        count = min(6144, len(train))
        # Balanced landmarks improve coverage of the less frequent commands.
        pools = []
        quota = count // self.n_classes
        for c in range(self.n_classes):
            ids = train[y[train] == c]
            pools.append(rng.choice(ids, min(quota, len(ids)), replace=False))
        chosen = np.concatenate(pools)
        remaining = np.setdiff1d(train, chosen, assume_unique=False)
        if len(chosen) < count:
            chosen = np.concatenate((
                chosen, rng.choice(remaining, count - len(chosen), replace=False)
            ))
        rng.shuffle(chosen)
        ids = torch.as_tensor(chosen, device=self.device)
        self.landmark_f = fisher[ids, :-1].contiguous()
        self.landmark_a = acoustic[ids].contiguous()
        self.landmark_f_norm = self.landmark_f.float().square().sum(1)
        self.landmark_a_norm = self.landmark_a.float().square().sum(1)

        scales = []
        for matrix in (self.landmark_f, self.landmark_a):
            subset = matrix[:min(1024, count)].float()
            norm = subset.square().sum(1)
            distances = (
                norm[:, None] + norm[None] - 2 * subset @ subset.T
            ).clamp_min(0)
            scales.append(float(distances.median().clamp_min(0.05)))
        self.fisher_scale, self.acoustic_scale = scales

        kernel = torch.empty((count, count), device=self.device)
        for offset in range(0, count, 256):
            stop = min(count, offset + 256)
            kernel[offset:stop] = self._kernel(
                self.landmark_f[offset:stop], self.landmark_a[offset:stop]
            )
        kernel = (kernel + kernel.T) * 0.5
        # Half precision distances perturb the kernel slightly; spectral
        # truncation supplies a positive, numerically stable feature map.
        values, vectors = torch.linalg.eigh(kernel)
        keep = values > max(1e-3, float(values[-1]) * 1e-6)
        transform = (
            vectors[:, keep] / values[keep].sqrt()[None]
        ).contiguous()
        del kernel, values, vectors
        features = torch.empty(
            (len(fisher), transform.shape[1] + 1),
            dtype=torch.float16, device=self.device,
        )
        for offset in range(0, len(fisher), 256):
            stop = min(len(fisher), offset + 256)
            features[offset:stop, :-1] = (
                self._kernel(
                    fisher[offset:stop, :-1].contiguous(), acoustic[offset:stop]
                ) @ transform
            ).half()
            features[offset:stop, -1] = 1
        return features, transform

    def _accumulate(self, features, labels, indices, gram=None, rhs=None):
        dimension = features.shape[1]
        if gram is None:
            gram = torch.zeros(
                (dimension, dimension), device=self.device, dtype=torch.float32
            )
            rhs = torch.zeros(
                (dimension, self.n_classes), device=self.device
            )
        # Float accumulation avoids repeated half precision Gram rounding.
        for offset in range(0, len(indices), 1024):
            ids = torch.as_tensor(indices[offset:offset + 1024], device=self.device)
            x = features[ids].float()
            target = torch.zeros((len(ids), self.n_classes), device=self.device)
            target.scatter_(1, labels[ids, None], 1)
            gram.addmm_(x.T, x)
            rhs.addmm_(x.T, target)
        return gram, rhs

    def _solve(self, gram, rhs, regularization):
        a = gram.clone()
        a.diagonal().add_(regularization)
        a[-1, -1] -= regularization * 0.999
        factor, info = torch.linalg.cholesky_ex(a)
        if int(info) != 0:
            del factor
            a.diagonal().add_(max(0.02, regularization))
            factor = torch.linalg.cholesky(a)
        return torch.cholesky_solve(rhs, factor)

    def _scores(self, features, coef, indices):
        result = []
        for offset in range(0, len(indices), 512):
            ids = torch.as_tensor(indices[offset:offset + 512], device=self.device)
            result.append(features[ids].float() @ coef)
        return torch.cat(result)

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
        train_parts, valid_parts = [], []
        for c in np.unique(y):
            ids = np.flatnonzero(y == c)
            rng.shuffle(ids)
            held = min(max(1, round(0.08 * len(ids))), len(ids) - 1)
            valid_parts.append(ids[:held])
            train_parts.append(ids[held:])
        train = np.concatenate(train_parts)
        valid = np.concatenate(valid_parts)
        if len(valid) == 0:
            raise ValueError("Validation requires at least one repeated label.")
        rng.shuffle(train)
        rng.shuffle(valid)

        self._learn_dictionary(X_train, train, rng)
        dimension = 14 * self.n_components * self.pca_dim
        fisher = torch.empty(
            (n, dimension + 1), dtype=torch.float16, device=self.device
        )
        acoustic = torch.empty(
            (n, 2176), dtype=torch.float16, device=self.device
        )
        for offset in range(0, n, self.batch_size):
            stop = min(n, offset + self.batch_size)
            frames, a = self._frontend(X_train[offset:stop])
            fisher[offset:stop, :-1] = self._fisher(frames).half()
            fisher[offset:stop, -1] = 1
            acoustic[offset:stop] = a.half()
        del frames, a

        kernel_features, transform = self._build_nystrom(
            fisher, acoustic, train, y, rng
        )
        del acoustic
        fgram, frhs = self._accumulate(fisher, labels, train)
        fscores = {}
        for lam in (0.1, 1.0, 0.01, 10.0):
            coef = self._solve(fgram, frhs, lam)
            fscores[lam] = self._scores(fisher, coef, valid)
            del coef
            if time.monotonic() - started > 2600:
                break

        kgram, krhs = self._accumulate(kernel_features, labels, train)
        kscores = {}
        for lam in (0.01, 0.1, 1.0, 10.0):
            coef = self._solve(kgram, krhs, lam)
            kscores[lam] = self._scores(kernel_features, coef, valid)
            del coef
        truth = labels[torch.as_tensor(valid, device=self.device)]
        counts = torch.bincount(labels[
            torch.as_tensor(train, device=self.device)
        ], minlength=self.n_classes).float()
        prior = (counts / counts.mean()).log()

        best_count = -1
        best = None
        # Mild class corrections are selected only using the internal split.
        for flam, fs in fscores.items():
            for klam, ks in kscores.items():
                for weight in (0.25, 0.5, 0.75, 1.0, 0.0):
                    base = (1 - weight) * fs + weight * ks
                    for correction in (0.0, 0.015, 0.03):
                        scores = base - correction * prior
                        correct = int((scores.argmax(1) == truth).sum())
                        if correct > best_count:
                            best_count = correct
                            best = (flam, klam, weight, correction)
        flam, klam, weight, correction = best
        self.validation_accuracy = best_count / len(valid)
        self.fisher_regularization = flam
        self.kernel_regularization = klam
        self.kernel_weight = weight
        self.prior_correction = correction
        del fscores, kscores, truth

        scale = n / len(train)
        if weight < 1:
            self._accumulate(fisher, labels, valid, fgram, frhs)
            coef = self._solve(fgram, frhs, flam * scale)
            self.fisher_coef = (coef[:-1] * (1 - weight)).contiguous()
            self.fisher_bias = coef[-1] * (1 - weight)
            del coef
        else:
            self.fisher_coef = None
            self.fisher_bias = torch.zeros(self.n_classes, device=self.device)
        del fgram, frhs, fisher

        if weight > 0:
            self._accumulate(kernel_features, labels, valid, kgram, krhs)
            coef = self._solve(kgram, krhs, klam * scale)
            self.kernel_coef = (transform @ coef[:-1]) * weight
            self.kernel_bias = coef[-1] * weight
            del coef
        else:
            self.kernel_coef = None
            self.kernel_bias = torch.zeros(self.n_classes, device=self.device)
        del kgram, krhs, kernel_features, transform

        full_counts = torch.bincount(labels, minlength=self.n_classes).float()
        self.bias = (
            self.fisher_bias + self.kernel_bias
            - correction * (full_counts / full_counts.mean()).log()
        )
        torch.cuda.synchronize()
        self.fit_seconds = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        predictions = torch.empty(n, device=self.device, dtype=torch.long)
        # A fixed per-example execution shape makes predictions invariant to
        # batch size, order, and singleton calls without prediction caching.
        for i in range(n):
            frames, acoustic = self._frontend(X[i:i + 1])
            fisher = self._fisher(frames).half()
            acoustic = acoustic.half()
            scores = self.bias[None]
            if self.fisher_coef is not None:
                scores = scores + fisher.float() @ self.fisher_coef
            if self.kernel_coef is not None:
                scores = scores + self._kernel(fisher, acoustic) @ self.kernel_coef
            predictions[i] = scores.argmax(1)[0]
        return predictions.cpu().numpy().astype(np.int64, copy=False)
