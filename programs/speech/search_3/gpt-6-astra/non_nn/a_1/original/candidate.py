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
            (
                x[..., :1].expand(*x.shape[:-1], 2),
                x,
                x[..., -1:].expand(*x.shape[:-1], 2),
            ),
            dim=-1,
        )
        return (
            2.0 * (z[..., 4:] - z[..., :-4])
            + z[..., 3:-1] - z[..., 1:-3]
        ) * 0.1

    def _setup(self, seed):
        torch.set_num_threads(1)
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(0.0, math.log1p(8000.0 / 700.0), 66, device=d).exp()
            - 1.0
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        i = torch.arange(64, device=d)
        self.dct = (
            torch.cos(math.pi / 64.0 * i[:, None] * (i[None] + 0.5))
            * math.sqrt(2.0 / 64.0)
        )
        self.dct[0] /= math.sqrt(2.0)
        self.grid = torch.linspace(0.0, 1.0, 100, device=d)
        self.descriptor_rff_dim = 2048
        self.joint_rff_dim = 2048

    def _spectra(self, X):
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
        logmel = mel.clamp_min(1e-9).log()
        peak = logmel.amax(dim=(1, 2), keepdim=True)
        logmel = torch.maximum(logmel, peak - 13.0)

        energy = mel.sum(1)
        floor = energy.kthvalue(20, dim=1).values[:, None]
        mass = (energy - floor).clamp_min(0)
        cumulative = mass.cumsum(1)
        total = cumulative[:, -1:]
        start = (cumulative < total * 0.015).sum(1).float() - 5.0
        end = (cumulative < total * 0.985).sum(1).float() + 5.0
        silent = total[:, 0] <= 1e-12
        start = torch.where(silent, torch.zeros_like(start), start)
        end = torch.where(silent, torch.full_like(end, 99.0), end)
        center = (start + end) * 0.5
        width = (end - start).clamp(40.0, 99.0)
        start = (center - width * 0.5).clamp_min(0.0)
        start = torch.minimum(start, 99.0 - width)
        positions = start[:, None] + width[:, None] * self.grid[None]
        lo = positions.floor().long().clamp(0, 99)
        hi = (lo + 1).clamp_max(99)
        fraction = (positions - lo).unsqueeze(1)
        lo = lo[:, None].expand(-1, 64, -1)
        hi = hi[:, None].expand(-1, 64, -1)
        warped = (
            logmel.gather(2, lo) * (1.0 - fraction)
            + logmel.gather(2, hi) * fraction
        )
        return logmel, warped

    def _frames(self, logmel):
        c = self.dct[:32] @ logmel
        c = c - c.mean(2, keepdim=True)
        dc = self._delta(c)
        return torch.cat(
            (c, dc, self._delta(dc)), dim=1
        ).transpose(1, 2).contiguous()

    def _descriptor(self, logmel):
        normalized = logmel - logmel.mean(dim=(1, 2), keepdim=True)
        pooled = normalized.reshape(-1, 64, 25, 4).mean(-1).flatten(1)
        c = self.dct[:16] @ normalized
        dc = self._delta(c).reshape(-1, 16, 25, 4).mean(-1).flatten(1)
        mean = normalized.mean(2)
        std = normalized.var(2, unbiased=False).clamp_min(1e-8).sqrt()
        return torch.cat((pooled, dc, mean, std), dim=1)

    def _normalize_descriptor(self, descriptor):
        z = (
            (descriptor - self.descriptor_mean) / self.descriptor_std
        ).clamp(-5.0, 5.0)
        return self._unit(z)

    def _refresh_gmm(self):
        precision = self.var.reciprocal()
        self.gmm_linear = (self.mu * precision).T.contiguous()
        self.gmm_quadratic = (-0.5 * precision).T.contiguous()
        self.gmm_offset = (
            self.pi.log()
            - 0.5 * (self.mu.square() * precision + self.var.log()).sum(1)
        )
        self.first_scale = (self.var * self.pi[:, None]).rsqrt()
        self.second_scale = (2.0 * self.pi[:, None]).rsqrt()

    def _posterior(self, z):
        return (
            z @ self.gmm_linear
            + z.square() @ self.gmm_quadratic
            + self.gmm_offset
        ).softmax(-1)

    def _learn_representation(self, X, indices, rng):
        frame_parts = []
        descriptor_parts = []
        for offset in range(0, len(indices), 96):
            original, warped = self._spectra(X[indices[offset:offset + 96]])
            f = self._frames(warped)
            g = self._frames(original)
            frame_parts.append(
                torch.cat((f[:, ::3], g[:, 1::6]), dim=1).reshape(-1, 96)
            )
            descriptor_parts.append(self._descriptor(warped))

        frames = torch.cat(frame_parts)
        descriptors = torch.cat(descriptor_parts)
        del frame_parts, descriptor_parts
        self.frame_mean = frames.mean(0)
        self.frame_std = frames.std(0).clamp_min(1e-3)
        frames = (frames - self.frame_mean) / self.frame_std
        covariance = frames.T @ frames / max(1, len(frames) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        self.projection = (
            vectors[:, -32:] / values[-32:].clamp_min(0.03).sqrt()
        ).contiguous()
        z = frames @ self.projection
        del frames

        centers = [z[int(rng.integers(len(z)))].clone()]
        nearest = (z - centers[0]).square().sum(1)
        for _ in range(31):
            chosen = int(torch.multinomial(
                nearest.clamp_min(1e-12), 1, generator=self.generator
            ).item())
            centers.append(z[chosen].clone())
            nearest = torch.minimum(
                nearest, (z - centers[-1]).square().sum(1)
            )
        self.mu = torch.stack(centers)
        del centers, nearest

        for _ in range(8):
            distances = (
                z.square().sum(1, keepdim=True)
                + self.mu.square().sum(1)[None]
                - 2.0 * z @ self.mu.T
            )
            assignments = distances.argmin(1)
            counts = torch.bincount(assignments, minlength=32).float()
            sums = torch.zeros_like(self.mu)
            sums.index_add_(0, assignments, z)
            self.mu = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1.0)[:, None],
                self.mu,
            )
        del distances, assignments, sums

        self.var = torch.ones_like(self.mu)
        self.pi = torch.full((32,), 1.0 / 32.0, device=self.device)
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
        del z

        self.descriptor_mean = descriptors.mean(0)
        self.descriptor_std = descriptors.std(0).clamp_min(0.25)
        normalized = self._normalize_descriptor(descriptors)
        descriptor_distance = (
            normalized - normalized.roll(1, dims=0)
        ).square().sum(1).median().clamp_min(0.1)

        self.rff_weight = torch.randn(
            normalized.shape[1], self.descriptor_rff_dim,
            generator=self.generator, device=self.device,
        )
        scales = torch.tensor(
            [0.75, 1.5, 3.0], device=self.device
        )[torch.arange(self.descriptor_rff_dim, device=self.device) % 3]
        self.rff_weight *= (
            scales * math.sqrt(2.0) / descriptor_distance.sqrt()
        )[None]
        self.rff_bias = torch.rand(
            self.descriptor_rff_dim,
            generator=self.generator, device=self.device,
        ) * (2.0 * math.pi)

        base_parts = []
        for offset in range(0, min(768, len(indices)), 96):
            fisher, descriptor = self._base(
                X[indices[offset:min(offset + 96, 768)]]
            )
            base_parts.append(torch.cat((fisher, 0.55 * descriptor), 1))
        base = torch.cat(base_parts)
        joint_distance = (
            base - base.roll(1, dims=0)
        ).square().sum(1).median().clamp_min(0.1)
        self.joint_weight = torch.randn(
            base.shape[1], self.joint_rff_dim,
            generator=self.generator, device=self.device,
        )
        scales = torch.tensor(
            [1.0, 2.0], device=self.device
        ).repeat_interleave(self.joint_rff_dim // 2)
        self.joint_weight *= (
            scales * math.sqrt(2.0) / joint_distance.sqrt()
        )[None]
        self.joint_bias = torch.rand(
            self.joint_rff_dim,
            generator=self.generator, device=self.device,
        ) * (2.0 * math.pi)
        self.feature_dim = (
            base.shape[1] + self.descriptor_rff_dim + self.joint_rff_dim + 1
        )

    def _fisher(self, frames):
        z = ((frames - self.frame_mean) / self.frame_std) @ self.projection
        p = self._posterior(z)
        outputs = []
        batch_size = z.shape[0]
        for count in (1, 2, 4):
            length = 100 // count
            a = z.reshape(batch_size * count, length, 32)
            b = p.reshape(batch_size * count, length, 32)
            n = b.sum(1).unsqueeze(-1)
            s = b.transpose(1, 2) @ a
            t = b.transpose(1, 2) @ a.square()
            first = (s - n * self.mu) * self.first_scale
            second = (
                (t - 2.0 * s * self.mu + n * self.mu.square()) / self.var - n
            ) * self.second_scale
            fv = torch.cat((first, second), dim=2).flatten(1) / length
            fv = fv.sign() * fv.abs().clamp_min(1e-12).sqrt()
            outputs.append(
                self._unit(fv).reshape(batch_size, -1) / math.sqrt(count)
            )
        return self._unit(torch.cat(outputs, dim=1))

    def _base(self, X):
        original, warped = self._spectra(X)
        canonical = self._fisher(self._frames(warped))
        original = self._fisher(self._frames(original))
        fisher = self._unit(0.8 * canonical + 0.2 * original)
        descriptor = self._normalize_descriptor(self._descriptor(warped))
        return fisher, descriptor

    def _encode(self, X):
        fisher, descriptor = self._base(X)
        base = torch.cat((fisher, 0.55 * descriptor), dim=1)
        descriptor_rff = (
            descriptor @ self.rff_weight + self.rff_bias
        ).cos() * math.sqrt(2.0 / self.descriptor_rff_dim)
        joint_rff = (
            base @ self.joint_weight + self.joint_bias
        ).cos() * math.sqrt(2.0 / self.joint_rff_dim)
        constant = base.new_full((len(X), 1), 0.25)
        return torch.cat(
            (base, 0.8 * descriptor_rff, 0.85 * joint_rff, constant), dim=1
        )

    def _accumulate(self, features, labels, indices, gram, rhs):
        for offset in range(0, len(indices), 768):
            index = torch.as_tensor(
                indices[offset:offset + 768],
                device=self.device, dtype=torch.long,
            )
            f = features.index_select(0, index).float()
            y = torch.zeros(
                (len(index), self.n_classes),
                device=self.device, dtype=torch.float32,
            )
            y.scatter_(1, labels.index_select(0, index)[:, None], 1.0)
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, y)

    @staticmethod
    def _solve(gram, rhs, regularization):
        applied = float(regularization)
        gram.diagonal().add_(applied)
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        while int(info.item()) != 0:
            del factor
            increased = max(applied * 10.0, 0.1)
            if increased > 10000.0:
                gram.diagonal().sub_(applied)
                raise RuntimeError("Ridge covariance could not be factorized.")
            gram.diagonal().add_(increased - applied)
            applied = increased
            factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        coefficient = torch.cholesky_solve(rhs, factor)
        gram.diagonal().sub_(applied)
        return coefficient, applied

    def _validation_predictions(self, features, indices, coefficient):
        outputs = []
        for offset in range(0, len(indices), 512):
            index = torch.as_tensor(
                indices[offset:offset + 512],
                device=self.device, dtype=torch.long,
            )
            outputs.append(
                features.index_select(0, index).float() @ coefficient
            )
        return torch.cat(outputs)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        self._setup(seed)
        rng = np.random.default_rng(seed)
        y_train = np.asarray(y_train, dtype=np.int64)
        self.n_classes = int(y_train.max()) + 1

        train_parts = []
        valid_parts = []
        for label in np.unique(y_train):
            indices = np.flatnonzero(y_train == label)
            rng.shuffle(indices)
            n_valid = max(1, int(round(len(indices) * 0.075)))
            if len(indices) < 2:
                n_valid = 0
            valid_parts.append(indices[:n_valid])
            train_parts.append(indices[n_valid:])
        train = np.concatenate(train_parts)
        valid = np.concatenate(valid_parts)
        rng.shuffle(train)
        rng.shuffle(valid)

        sample = rng.choice(train, min(4096, len(train)), replace=False)
        self._learn_representation(X_train, sample, rng)

        features = torch.empty(
            (len(y_train), self.feature_dim),
            device=self.device, dtype=torch.float16,
        )
        for offset in range(0, len(y_train), 128):
            features[offset:offset + 128] = self._encode(
                X_train[offset:offset + 128]
            ).half()

        labels = torch.as_tensor(
            y_train, device=self.device, dtype=torch.long
        )
        gram = torch.zeros(
            (self.feature_dim, self.feature_dim),
            device=self.device, dtype=torch.float32,
        )
        rhs = torch.zeros(
            (self.feature_dim, self.n_classes),
            device=self.device, dtype=torch.float32,
        )
        self._accumulate(features, labels, train, gram, rhs)

        class_counts = np.bincount(
            y_train[train], minlength=self.n_classes
        ).astype(np.float64)
        relative_counts = torch.as_tensor(
            class_counts / max(1.0, float(class_counts.max())),
            device=self.device, dtype=torch.float32,
        ).clamp_min(1e-6)
        valid_index = torch.as_tensor(
            valid, device=self.device, dtype=torch.long
        )
        truth = labels.index_select(0, valid_index)

        self.validation_results_ = {}
        best_key = None
        best_regularization = 0.3
        best_exponent = 0.0

        for regularization in (0.3, 3.0, 0.03, 30.0):
            if best_key is not None and time.monotonic() - started > 2900.0:
                break
            coefficient, applied = self._solve(gram, rhs, regularization)
            if len(valid):
                scores = self._validation_predictions(
                    features, valid, coefficient
                )
                for exponent in (0.0, 0.1, 0.2, 0.3):
                    scale = relative_counts.pow(-exponent)
                    adjusted = scores * scale[None]
                    correct = int(
                        (adjusted.argmax(1) == truth).sum().item()
                    )
                    margin = adjusted.gather(1, truth[:, None]).squeeze(1)
                    other = adjusted.clone()
                    other.scatter_(1, truth[:, None], -float("inf"))
                    margin = float((margin - other.amax(1)).mean().item())
                    key = (correct, margin, -exponent)
                    self.validation_results_[
                        (regularization, exponent)
                    ] = correct
                    if best_key is None or key > best_key:
                        best_key = key
                        best_regularization = applied
                        best_exponent = exponent
                del scores
            else:
                best_key = (0, 0.0, 0.0)
                best_regularization = applied
            del coefficient

        self.regularization_ = best_regularization
        self.prior_exponent_ = best_exponent
        self._accumulate(features, labels, valid, gram, rhs)
        coefficient, self.applied_regularization_ = self._solve(
            gram, rhs, best_regularization
        )
        self.coefficient = (
            coefficient * relative_counts.pow(-best_exponent)[None]
        ).contiguous()
        del coefficient, features, labels, gram, rhs
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for index in range(len(X)):
            features = self._encode(X[index:index + 1]).half().float()
            result[index] = int(
                (features @ self.coefficient).argmax(1).item()
            )
        return result
