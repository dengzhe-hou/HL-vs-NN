import math
import time
import numpy as np
import torch


def _unit(x):
    return x / x.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)


def _delta(x):
    z = torch.cat(
        (x[:, :, :1].expand(-1, -1, 2), x,
         x[:, :, -1:].expand(-1, -1, 2)),
        dim=2,
    )
    return (2.0 * (z[:, :, 4:] - z[:, :, :-4])
            + z[:, :, 3:-1] - z[:, :, 1:-3]) / 10.0


class Classifier:
    def __init__(self):
        self.device = None
        self.coef = None

    def _setup(self, seed):
        torch.set_num_threads(1)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(0, math.log1p(8000.0 / 700.0), 66, device=d).exp()
            - 1.0
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)

        k = torch.arange(64, device=d)
        self.dct = (
            torch.cos(math.pi / 64.0 * k[:, None] * (k[None, :] + 0.5))
            * math.sqrt(2.0 / 64.0)
        )
        self.dct[0] /= math.sqrt(2.0)
        self.time_grid = torch.linspace(0, 1, 100, device=d)
        self.pool_grid = torch.linspace(0, 63, 40, device=d)
        self.pool_lo = self.pool_grid.floor().long()
        self.pool_hi = (self.pool_lo + 1).clamp_max(63)
        self.pool_mix = (self.pool_grid - self.pool_lo).view(1, 40, 1)

    def _spectral(self, X):
        a = torch.as_tensor(X, device=self.device).to(torch.float32)
        a = a / 32768.0
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), dim=1)
        power = torch.stft(
            a, n_fft=512, hop_length=160, win_length=400,
            window=self.window, center=True, return_complex=True,
        ).abs().square()[:, :, :100]
        mel = self.filters @ power
        energy = mel.sum(1)
        cumulative = energy.cumsum(1)
        total = cumulative[:, -1:].clamp_min(1e-12)

        left = (cumulative < total * 0.005).sum(1).to(torch.float32)
        right = (cumulative < total * 0.995).sum(1).to(torch.float32)
        left = (left - 4.0).clamp(0, 79)
        right = (right + 4.0).clamp(20, 99)
        right = torch.maximum(right, left + 20.0).clamp_max(99)

        positions = left[:, None] + (
            right - left
        )[:, None] * self.time_grid[None, :]
        lo = positions.floor().long()
        hi = (lo + 1).clamp_max(99)
        mix = (positions - lo).unsqueeze(1)
        logmel = mel.clamp_min(1e-7).log()
        warped = (
            logmel.gather(2, lo[:, None, :].expand(-1, 64, -1))
            * (1.0 - mix)
            + logmel.gather(2, hi[:, None, :].expand(-1, 64, -1)) * mix
        )
        return warped

    def _descriptors(self, X):
        logmel = self._spectral(X)
        cep = (self.dct @ logmel)[:, :32, :]
        cep = cep - cep.mean(2, keepdim=True)
        dx = _delta(cep)
        frames = torch.cat((cep, dx, _delta(dx)), dim=1)
        frames = frames.transpose(1, 2).contiguous()

        compressed = (
            logmel[:, self.pool_lo, :] * (1.0 - self.pool_mix)
            + logmel[:, self.pool_hi, :] * self.pool_mix
        )
        compressed = compressed - compressed.mean((1, 2), keepdim=True)
        compressed = compressed - 0.65 * compressed.mean(2, keepdim=True)
        pooled = compressed.reshape(len(X), 40, 20, 5).mean(3)
        return frames, pooled.flatten(1)

    def _posterior(self, z):
        scores = (
            z @ self.gmm_linear.T
            - 0.5 * z.square() @ self.gmm_precision.T
            + self.gmm_offset
        )
        return scores.softmax(-1)

    def _refresh_gmm(self):
        self.gmm_precision = self.var.reciprocal()
        self.gmm_linear = self.mu * self.gmm_precision
        self.gmm_offset = (
            self.pi.log()
            - 0.5 * (
                self.mu.square() * self.gmm_precision + self.var.log()
            ).sum(1)
        )

    def _learn(self, X, indices, rng):
        frame_parts = []
        pool_parts = []
        for start in range(0, len(indices), 128):
            j = indices[start:start + 128]
            frames, pooled = self._descriptors(X[j])
            frame_parts.append(frames[:, ::2, :].reshape(-1, 96))
            pool_parts.append(pooled)
        frames = torch.cat(frame_parts)
        pools = torch.cat(pool_parts)
        del frame_parts, pool_parts

        self.frame_mean = frames.mean(0)
        self.frame_std = frames.std(0).clamp_min(0.05)
        frames = (frames - self.frame_mean) / self.frame_std
        covariance = frames.T @ frames / max(1, len(frames) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        self.proj = (
            vectors[:, -32:] / values[-32:].clamp_min(0.02).sqrt()
        )
        z = (frames @ self.proj).contiguous()
        del frames, covariance

        # K-means++ initialization followed by discrete centroid updates.
        chosen = int(rng.integers(len(z)))
        centers = [z[chosen].clone()]
        distances = (z - centers[0]).square().sum(1)
        for _ in range(1, 32):
            probabilities = distances.clamp_min(1e-10)
            chosen = int(torch.multinomial(
                probabilities, 1, generator=self.generator
            ).item())
            centers.append(z[chosen].clone())
            distances = torch.minimum(
                distances, (z - centers[-1]).square().sum(1)
            )
        self.mu = torch.stack(centers)
        for _ in range(8):
            distance = (
                z.square().sum(1, keepdim=True)
                + self.mu.square().sum(1)[None, :]
                - 2.0 * z @ self.mu.T
            )
            assignment = distance.argmin(1)
            membership = (
                assignment[:, None]
                == torch.arange(32, device=self.device)[None, :]
            ).to(torch.float32)
            counts = membership.sum(0).clamp_min(1.0)
            proposed = membership.T @ z / counts[:, None]
            self.mu = torch.where(
                (counts > 1)[:, None], proposed, self.mu
            )

        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((32,), 1.0 / 32)
        for _ in range(30):
            self._refresh_gmm()
            p = self._posterior(z)
            counts = p.sum(0).clamp_min(1e-3)
            self.pi = counts / counts.sum()
            self.mu = p.T @ z / counts[:, None]
            self.var = (
                p.T @ z.square() / counts[:, None] - self.mu.square()
            ).clamp_min(0.04)
        self._refresh_gmm()
        self.fv_first_scale = (self.var * self.pi[:, None]).rsqrt()
        self.fv_second_scale = (2.0 * self.pi[:, None]).rsqrt()

        self.pool_mean = pools.mean(0)
        self.pool_std = pools.std(0).clamp_min(0.35)
        standardized = (
            (pools - self.pool_mean) / self.pool_std
        ).clamp(-6, 6)
        sample_count = min(2048, len(standardized))
        p1 = torch.as_tensor(
            rng.choice(len(standardized), sample_count, replace=False),
            device=self.device,
        )
        p2 = torch.as_tensor(
            rng.choice(len(standardized), sample_count, replace=False),
            device=self.device,
        )
        median_distance = (
            (standardized[p1] - standardized[p2]).square().sum(1)
            .median().clamp_min(1.0)
        )
        frequencies = torch.randn(
            800, 4096, device=self.device, generator=self.generator
        )
        bandwidth = torch.cat((
            torch.full((2048,), 0.65, device=self.device),
            torch.full((2048,), 1.35, device=self.device),
        ))
        self.rff_weights = (
            frequencies / (median_distance.sqrt() * bandwidth[None, :])
        )
        self.rff_phase = (
            torch.rand(4096, device=self.device, generator=self.generator)
            * (2.0 * math.pi)
        )

    def _encode(self, X):
        frames, pools = self._descriptors(X)
        z = ((frames - self.frame_mean) / self.frame_std) @ self.proj
        p = self._posterior(z)
        output = []
        for count in (1, 2, 4):
            length = 100 // count
            a = z.reshape(-1, length, 32)
            b = p.reshape(-1, length, 32)
            n = b.sum(1).unsqueeze(2)
            s = b.transpose(1, 2) @ a
            t = b.transpose(1, 2) @ a.square()
            first = (s - n * self.mu) * self.fv_first_scale
            second = (
                (t - 2.0 * s * self.mu + n * self.mu.square())
                * self.gmm_precision - n
            ) * self.fv_second_scale
            fv = torch.cat((first, second), dim=2).flatten(1) / length
            fv = _unit(fv.sign() * fv.abs().sqrt())
            output.append(fv.reshape(len(X), -1) / math.sqrt(count))
        fisher = _unit(torch.cat(output, dim=1))

        pools = ((pools - self.pool_mean) / self.pool_std).clamp(-6, 6)
        rff = (pools @ self.rff_weights + self.rff_phase).cos()
        rff = _unit(rff)
        raw = _unit(pools)
        return torch.cat((fisher, 0.85 * rff, 0.25 * raw), dim=1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        self._setup(seed)
        rng = np.random.default_rng(seed)
        y_train = np.asarray(y_train, dtype=np.int64)
        self.classes = int(y_train.max()) + 1
        n = len(y_train)

        train_parts = []
        valid_parts = []
        for label in np.unique(y_train):
            members = np.flatnonzero(y_train == label)
            rng.shuffle(members)
            nv = min(
                max(1, int(round(0.07 * len(members)))),
                max(0, len(members) - 1),
            )
            valid_parts.append(members[:nv])
            train_parts.append(members[nv:])
        train = np.concatenate(train_parts)
        valid = np.concatenate(valid_parts)
        rng.shuffle(train)
        rng.shuffle(valid)

        learn_indices = rng.choice(
            train, size=min(4096, len(train)), replace=False
        )
        self._learn(X_train, learn_indices, rng)

        dimension = 14336 + 4096 + 800
        features = torch.empty(
            (n, dimension), dtype=torch.float32, device=self.device
        )
        for start in range(0, n, 128):
            end = min(start + 128, n)
            features[start:end] = self._encode(X_train[start:end])

        labels = torch.as_tensor(y_train, device=self.device)
        targets = (
            labels[:, None]
            == torch.arange(self.classes, device=self.device)[None, :]
        ).to(torch.float64)
        gram = torch.zeros(
            dimension, dimension, dtype=torch.float64, device=self.device
        )
        rhs = torch.zeros(
            dimension, self.classes,
            dtype=torch.float64, device=self.device,
        )

        def accumulate(indices):
            for start in range(0, len(indices), 512):
                j = torch.as_tensor(
                    indices[start:start + 512], device=self.device
                )
                f = features[j].to(torch.float64)
                gram.addmm_(f.T, f)
                rhs.addmm_(f.T, targets[j])

        def solve(regularization):
            system = gram.clone()
            system.diagonal().add_(regularization)
            factor = torch.linalg.cholesky(system)
            del system
            return torch.cholesky_solve(rhs, factor)

        accumulate(train)
        validation_indices = torch.as_tensor(valid, device=self.device)
        validation_labels = labels[validation_indices]
        best_correct = -1
        best_lambda = 0.1
        self.validation_scores = {}

        for regularization in (0.03, 0.1, 0.3, 1.0, 3.0):
            coef = solve(regularization)
            correct = 0
            for start in range(0, len(valid), 512):
                j = validation_indices[start:start + 512]
                scores = features[j].to(torch.float64) @ coef
                correct += int((
                    scores.argmax(1)
                    == validation_labels[start:start + 512]
                ).sum().item())
            self.validation_scores[regularization] = correct
            if correct > best_correct:
                best_correct = correct
                best_lambda = regularization
            del coef
            if time.monotonic() - started > 3300:
                break

        accumulate(valid)
        self.regularization = best_lambda * n / max(1, len(train))
        self.coef = solve(self.regularization).to(torch.float32)
        del features, gram, rhs, targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.fit_seconds = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 128):
            end = min(start + 128, len(X))
            features = self._encode(X[start:end])
            scores = features @ self.coef
            result[start:end] = scores.argmax(1).cpu().numpy()
        return result
