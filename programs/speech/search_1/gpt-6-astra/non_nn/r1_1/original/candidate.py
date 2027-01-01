import math
import time
import numpy as np
import torch


def _unit(x, dim=-1):
    return x / x.square().sum(dim=dim, keepdim=True).clamp_min(1e-12).sqrt()


def _delta(x):
    z = torch.cat((x[..., :1].expand(*x.shape[:-1], 2),
                   x,
                   x[..., -1:].expand(*x.shape[:-1], 2)), dim=-1)
    return (2.0 * (z[..., 4:] - z[..., :-4])
            + z[..., 3:-1] - z[..., 1:-3]) / 10.0


class Classifier:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.components = 48
        self.latent_dim = 24

    def _setup(self, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(0.0, math.log1p(8000.0 / 700.0), 66, device=d).exp()
            - 1.0
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        k = torch.arange(64, device=d, dtype=torch.float32)
        self.dct = torch.cos(
            math.pi / 64.0 * k[:, None] * (k[None, :] + 0.5)
        ) * math.sqrt(2.0 / 64.0)
        self.dct[0] /= math.sqrt(2.0)
        self.sample_grid = torch.arange(16000, device=d, dtype=torch.float32)
        self.frame_grid = torch.arange(98, device=d)
        self.generator = torch.Generator(device=d)
        self.generator.manual_seed(int(seed))

    def _audio(self, X):
        return torch.as_tensor(
            np.asarray(X), device=self.device
        ).to(torch.float32) / 32768.0

    def _align(self, a):
        energy = a.unfold(1, 400, 160).square().mean(dim=-1)
        peak = energy.amax(dim=1, keepdim=True)
        noise = energy.kthvalue(10, dim=1, keepdim=True).values
        threshold = torch.maximum(peak * 0.012, noise * 3.0)
        threshold = torch.minimum(threshold, peak * 0.20)
        active = energy > threshold.clamp_min(1e-12)
        first = torch.where(active, self.frame_grid[None], 98).amin(dim=1)
        last = torch.where(active, self.frame_grid[None], -1).amax(dim=1)
        good = last >= first
        start = (first * 160 - 640).clamp(0, 15999)
        stop = (last * 160 + 1040).clamp(1, 16000)
        start = torch.where(good, start, torch.zeros_like(start))
        stop = torch.where(good, stop, torch.full_like(stop, 16000))
        length = (stop - start).clamp_min(1600)
        center = (start + stop).to(torch.float32) * 0.5
        start_float = (center - length * 0.5).clamp_min(0)
        start_float = torch.minimum(start_float, 16000.0 - length)
        pos = start_float[:, None] + self.sample_grid[None] * (
            (length.to(torch.float32) - 1.0)[:, None] / 15999.0
        )
        left = pos.to(torch.long).clamp(0, 15999)
        right = (left + 1).clamp_max(15999)
        frac = pos - left
        return a.gather(1, left) * (1.0 - frac) + a.gather(1, right) * frac

    def _logmel(self, a):
        scale = a.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-5)
        a = a / scale
        pre = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), dim=1)
        spectrum = torch.stft(
            pre, n_fft=512, hop_length=160, win_length=400,
            window=self.window, center=True, pad_mode="constant",
            return_complex=True
        )
        power = spectrum.real.square() + spectrum.imag.square()
        return (self.filters @ power[..., :100]).clamp_min(1e-6).log()

    def _frames(self, lm):
        cep = (self.dct[:40] @ lm)
        cep = cep - cep.mean(dim=-1, keepdim=True)
        diff = _delta(cep)
        return torch.cat((cep, diff, _delta(diff)), dim=1).transpose(1, 2)

    def _spectral(self, lm):
        centered = lm - lm.mean(dim=(1, 2), keepdim=True)
        coarse = centered.reshape(len(lm), 64, 20, 5).mean(dim=-1)
        cep = self.dct[:20] @ centered
        motion = _delta(cep).reshape(len(lm), 20, 20, 5).mean(dim=-1)
        blocks = centered.reshape(len(lm), 64, 10, 10)
        spread = blocks.var(dim=-1, unbiased=False).clamp_min(1e-8).sqrt()
        mean = centered.mean(dim=-1)
        return torch.cat((
            coarse.flatten(1), motion.flatten(1), spread.flatten(1), mean
        ), dim=1)

    def _posterior(self, z):
        score = z @ self.precision_mean.T
        score.addmm_(z.square(), self.precision.T, beta=1.0, alpha=-0.5)
        return (score + self.offset).softmax(dim=-1)

    def _refresh_gmm(self):
        self.precision = self.var.reciprocal()
        self.precision_mean = self.mu * self.precision
        self.offset = self.pi.log() - 0.5 * (
            self.mu.square() * self.precision + self.var.log()
        ).sum(dim=1)

    def _learn(self, X, indices, rng):
        frames = []
        spectra = []
        for i in range(0, len(indices), 96):
            a = self._audio(X[indices[i:i + 96]])
            aligned = self._align(a)
            lm = self._logmel(aligned)
            spectra.append(self._spectral(lm))
            f = self._frames(lm)
            frames.append(f[:, ::4].reshape(-1, 120))
            original = self._frames(self._logmel(a))
            frames.append(original[:, 2::4].reshape(-1, 120))

        x = torch.cat(frames, dim=0)
        del frames
        self.frame_mean = x.mean(dim=0)
        self.frame_std = x.std(dim=0).clamp_min(1e-3)
        x.sub_(self.frame_mean).div_(self.frame_std)
        covariance = x.T @ x / max(len(x) - 1, 1)
        values, vectors = torch.linalg.eigh(covariance)
        self.projection = (
            vectors[:, -self.latent_dim:]
            / values[-self.latent_dim:].clamp_min(1e-3).sqrt()
        )
        z = (x @ self.projection).contiguous()
        del x

        chosen = rng.choice(len(z), self.components, replace=False)
        self.mu = z[torch.as_tensor(chosen, device=self.device)].clone()
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((self.components,), 1.0 / self.components)
        zz = z.square()

        for iteration in range(28):
            self._refresh_gmm()
            posterior = self._posterior(z)
            count = posterior.sum(dim=0).clamp_min(1.0)
            self.pi = count / count.sum()
            self.mu = (posterior.T @ z) / count[:, None]
            self.var = (
                (posterior.T @ zz) / count[:, None] - self.mu.square()
            ).clamp_min(0.045)
        self._refresh_gmm()
        self.first_scale = (self.var * self.pi[:, None]).rsqrt()
        self.second_scale = (2.0 * self.pi[:, None]).rsqrt()

        s = torch.cat(spectra, dim=0)
        self.spec_mean = s.mean(dim=0)
        self.spec_std = s.std(dim=0).clamp_min(0.15)
        s = ((s - self.spec_mean) / self.spec_std).clamp(-6.0, 6.0)
        s = s / math.sqrt(s.shape[1])
        self.spec_dim = s.shape[1]

        pair_count = min(2048, len(s))
        permutation = torch.randperm(len(s), device=self.device,
                                     generator=self.generator)[:pair_count]
        permutation2 = torch.randperm(len(s), device=self.device,
                                      generator=self.generator)[:pair_count]
        distance = (
            s[permutation] - s[permutation2]
        ).square().sum(dim=1).median().clamp_min(0.1)
        frequencies = torch.randn(
            self.spec_dim, 1024, device=self.device,
            generator=self.generator
        )
        bandwidth = torch.ones(1024, device=self.device)
        bandwidth[:512] = 0.70
        bandwidth[512:] = 1.40
        self.frequencies = frequencies / (
            distance.sqrt() * bandwidth[None, :]
        )
        self.rff_mean = self._rff(s).mean(dim=0)

    def _rff(self, s):
        angles = s @ self.frequencies
        return torch.cat((angles.cos(), angles.sin()), dim=1) / 32.0

    def _fisher(self, lm):
        f = self._frames(lm)
        z = ((f - self.frame_mean) / self.frame_std) @ self.projection
        p = self._posterior(z.reshape(-1, self.latent_dim))
        p = p.reshape(len(lm), 100, self.components)
        outputs = []
        for count in (1, 2, 4):
            length = 100 // count
            a = z.reshape(-1, length, self.latent_dim)
            b = p.reshape(-1, length, self.components)
            n = b.sum(dim=1)[..., None]
            total = b.transpose(1, 2) @ a
            squares = b.transpose(1, 2) @ a.square()
            first = (total - n * self.mu) * self.first_scale
            second = (
                (squares - 2.0 * total * self.mu
                 + n * self.mu.square()) / self.var - n
            ) * self.second_scale
            fv = torch.cat((first, second), dim=-1).flatten(1)
            fv = fv.sign() * fv.abs().sqrt()
            fv = _unit(fv)
            outputs.append(fv.reshape(len(lm), -1))
        return _unit(torch.cat(outputs, dim=1))

    def _encode(self, X):
        a = self._audio(X)
        canonical = self._logmel(self._align(a))
        fv_aligned = self._fisher(canonical)
        fv_original = self._fisher(self._logmel(a))
        fisher = _unit(0.70 * fv_aligned + 0.30 * fv_original)
        s = (
            (self._spectral(canonical) - self.spec_mean) / self.spec_std
        ).clamp(-6.0, 6.0) / math.sqrt(self.spec_dim)
        rff = self._rff(s) - self.rff_mean
        return torch.cat((
            fisher, 0.35 * s, 0.75 * rff,
            s.new_full((len(s), 1), 0.2)
        ), dim=1)

    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        matrix.diagonal().add_(float(regularization))
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            matrix.diagonal().add_(max(0.01, regularization))
            factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, factor)

    def fit(self, X_train, y_train, seed=0):
        with torch.inference_mode():
            started = time.monotonic()
            self._setup(seed)
            rng = np.random.default_rng(seed)
            labels = np.asarray(y_train, dtype=np.int64)
            n = len(labels)
            self.classes_ = np.unique(labels)
            encoded_labels = np.searchsorted(self.classes_, labels)
            self.num_classes = len(self.classes_)

            training_parts = []
            validation_parts = []
            for c in range(self.num_classes):
                ids = np.flatnonzero(encoded_labels == c)
                rng.shuffle(ids)
                count = max(1, int(round(len(ids) * 0.08))) if len(ids) > 1 else 0
                validation_parts.append(ids[:count])
                training_parts.append(ids[count:])
            training = np.concatenate(training_parts)
            validation = np.concatenate(validation_parts)
            rng.shuffle(training)
            rng.shuffle(validation)

            learning = rng.choice(
                training, min(4096, len(training)), replace=False
            )
            self._learn(X_train, learning, rng)

            first = self._encode(X_train[:min(96, n)])
            dimension = first.shape[1]
            feature_dtype = torch.float16 if self.device == "cuda" else torch.float32
            features = torch.empty(
                (n, dimension), device=self.device, dtype=feature_dtype
            )
            features[:len(first)] = first
            for i in range(len(first), n, 128):
                features[i:i + 128] = self._encode(X_train[i:i + 128])
            del first

            targets = torch.zeros(
                (n, self.num_classes), device=self.device, dtype=torch.float32
            )
            label_tensor = torch.as_tensor(encoded_labels, device=self.device)
            targets.scatter_(1, label_tensor[:, None], 1.0)

            gram = torch.zeros(
                (dimension, dimension), device=self.device, dtype=torch.float32
            )
            rhs = torch.zeros(
                (dimension, self.num_classes), device=self.device,
                dtype=torch.float32
            )

            def accumulate(indices):
                for offset in range(0, len(indices), 768):
                    ids = torch.as_tensor(
                        indices[offset:offset + 768], device=self.device
                    )
                    batch = features.index_select(0, ids).float()
                    gram.addmm_(batch.T, batch)
                    rhs.addmm_(batch.T, targets.index_select(0, ids))

            accumulate(training)
            validation_ids = torch.as_tensor(validation, device=self.device)
            valid_features = features.index_select(0, validation_ids).float()
            valid_labels = label_tensor.index_select(0, validation_ids)

            self.validation_scores_ = {}
            best_score = -1.0
            best_regularization = 0.3
            for regularization in (0.03, 0.15, 0.75, 3.75):
                coefficient = self._solve(gram, rhs, regularization)
                if len(validation):
                    score = (
                        (valid_features @ coefficient).argmax(dim=1)
                        == valid_labels
                    ).float().mean().item()
                else:
                    score = 0.0
                self.validation_scores_[regularization] = score
                if score > best_score:
                    best_score = score
                    best_regularization = regularization
                del coefficient

            del valid_features
            accumulate(validation)
            self.regularization_ = best_regularization * n / max(len(training), 1)
            self.coef = self._solve(gram, rhs, self.regularization_).contiguous()
            del gram, rhs, features, targets
            self.fit_seconds_ = time.monotonic() - started
        return self

    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        with torch.inference_mode():
            predictions = []
            for i in range(0, len(X), 128):
                encoded = self._encode(X[i:i + 128])
                indices = (encoded @ self.coef).argmax(dim=1)
                predictions.append(indices.cpu().numpy())
            indices = np.concatenate(predictions)
            return self.classes_[indices].astype(np.int64, copy=False)
