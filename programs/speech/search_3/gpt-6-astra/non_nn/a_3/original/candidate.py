import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.n_components = 48
        self.projection_dim = 32
        self.n_random_features = 3072
        self.max_landmarks = 4096
        self.kernel_scale = 0.9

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
            + z[..., 3:-1]
            - z[..., 1:-3]
        ) * 0.1

    def _setup(self, seed):
        torch.set_num_threads(1)
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))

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
        self.dct = (
            torch.cos(math.pi / 64.0 * i[:, None] * (i[None] + 0.5))
            * math.sqrt(2.0 / 64.0)
        )
        self.dct[0] /= math.sqrt(2.0)
        self.grid = torch.linspace(0.0, 1.0, 100, device=d)

    def _spectra(self, X):
        a = torch.as_tensor(
            np.ascontiguousarray(X),
            device=self.device,
            dtype=torch.float32,
        ) / 32768.0
        a = torch.cat(
            (a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), dim=1
        )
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
        mass = (energy - floor).clamp_min(0.0)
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
        normalized = logmel - logmel.mean(
            dim=(1, 2), keepdim=True
        )
        pooled = normalized.reshape(
            -1, 64, 25, 4
        ).mean(-1).flatten(1)
        c = self.dct[:16] @ normalized
        dc = self._delta(c).reshape(
            -1, 16, 25, 4
        ).mean(-1).flatten(1)
        mean = normalized.mean(2)
        std = normalized.var(
            2, unbiased=False
        ).clamp_min(1e-8).sqrt()
        return torch.cat((pooled, dc, mean, std), dim=1)

    def _normalize_descriptor(self, descriptors):
        z = (
            (descriptors - self.descriptor_mean)
            / self.descriptor_std
        ).clamp(-5.0, 5.0)
        return self._unit(z)

    def _refresh_gmm(self):
        precision = self.var.reciprocal()
        self.gmm_linear = (self.mu * precision).T.contiguous()
        self.gmm_quadratic = (-0.5 * precision).T.contiguous()
        self.gmm_offset = (
            self.pi.log()
            - 0.5 * (
                self.mu.square() * precision + self.var.log()
            ).sum(1)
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
            original, warped = self._spectra(
                X[indices[offset:offset + 96]]
            )
            f = self._frames(warped)
            g = self._frames(original)
            frame_parts.append(
                torch.cat(
                    (f[:, ::3], g[:, 1::6]), dim=1
                ).reshape(-1, 96)
            )
            descriptor_parts.append(self._descriptor(warped))

        frames = torch.cat(frame_parts, dim=0)
        descriptors = torch.cat(descriptor_parts, dim=0)
        del frame_parts, descriptor_parts

        self.frame_mean = frames.mean(0)
        self.frame_std = frames.std(0).clamp_min(1e-3)
        frames = (frames - self.frame_mean) / self.frame_std
        covariance = frames.T @ frames / max(1, len(frames) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        self.projection = (
            vectors[:, -self.projection_dim:]
            / values[-self.projection_dim:].clamp_min(0.03).sqrt()
        ).contiguous()
        z = frames @ self.projection
        del frames, covariance, values, vectors

        first = int(rng.integers(len(z)))
        centers = [z[first].clone()]
        nearest = (z - centers[0]).square().sum(1)
        for _ in range(self.n_components - 1):
            chosen = int(
                torch.multinomial(
                    nearest.clamp_min(1e-12),
                    1,
                    generator=self.generator,
                ).item()
            )
            centers.append(z[chosen].clone())
            nearest = torch.minimum(
                nearest, (z - centers[-1]).square().sum(1)
            )
        self.mu = torch.stack(centers)
        del centers, nearest

        z_norm = z.square().sum(1, keepdim=True)
        for _ in range(8):
            distances = (
                z_norm
                + self.mu.square().sum(1)[None]
                - 2.0 * z @ self.mu.T
            )
            assignments = distances.argmin(1)
            counts = torch.bincount(
                assignments, minlength=self.n_components
            ).float()
            sums = torch.zeros_like(self.mu)
            sums.index_add_(0, assignments, z)
            updated = sums / counts.clamp_min(1.0)[:, None]
            self.mu = torch.where(
                (counts > 0)[:, None], updated, self.mu
            )
        del distances, assignments, counts, sums, updated, z_norm

        self.var = torch.ones_like(self.mu)
        self.pi = torch.full(
            (self.n_components,),
            1.0 / self.n_components,
            device=self.device,
        )
        for _ in range(24):
            self._refresh_gmm()
            counts = torch.zeros(
                self.n_components, device=self.device
            )
            sums = torch.zeros_like(self.mu)
            squares = torch.zeros_like(self.mu)
            for offset in range(0, len(z), 32768):
                batch = z[offset:offset + 32768]
                p = self._posterior(batch)
                counts += p.sum(0)
                sums.addmm_(p.T, batch)
                squares.addmm_(p.T, batch.square())
            counts = counts.clamp_min(1e-3)
            self.pi = counts / counts.sum()
            self.mu = sums / counts[:, None]
            self.var = (
                squares / counts[:, None] - self.mu.square()
            ).clamp_min(0.04)
        self._refresh_gmm()
        del z, batch, p, counts, sums, squares

        self.descriptor_mean = descriptors.mean(0)
        self.descriptor_std = descriptors.std(0).clamp_min(0.25)
        normalized = self._normalize_descriptor(descriptors)
        distances = (
            normalized - normalized.roll(1, dims=0)
        ).square().sum(1)
        median_distance = distances.median().clamp_min(0.1)

        self.rff_weight = torch.randn(
            normalized.shape[1],
            self.n_random_features,
            generator=self.generator,
            device=self.device,
        )
        scales = torch.tensor(
            [0.75, 1.5, 3.0], device=self.device
        ).repeat_interleave(self.n_random_features // 3)
        self.rff_weight *= (
            scales * math.sqrt(2.0) / median_distance.sqrt()
        )[None]
        self.rff_bias = torch.rand(
            self.n_random_features,
            generator=self.generator,
            device=self.device,
        ) * (2.0 * math.pi)

        self.fisher_dim = (
            7 * self.n_components * self.projection_dim * 2
        )
        self.descriptor_dim = normalized.shape[1]
        self.kernel_input_dim = self.fisher_dim + self.descriptor_dim
        self.base_dim = (
            self.kernel_input_dim + self.n_random_features + 1
        )

    def _fisher(self, frames):
        z = (
            (frames - self.frame_mean) / self.frame_std
        ) @ self.projection
        p = self._posterior(z)
        outputs = []
        batch_size = z.shape[0]

        for count in (1, 2, 4):
            length = 100 // count
            a = z.reshape(
                batch_size * count, length, self.projection_dim
            )
            b = p.reshape(
                batch_size * count, length, self.n_components
            )
            n = b.sum(1).unsqueeze(-1)
            s = b.transpose(1, 2) @ a
            t = b.transpose(1, 2) @ a.square()

            first = (s - n * self.mu) * self.first_scale
            second = (
                (t - 2.0 * s * self.mu + n * self.mu.square())
                / self.var - n
            ) * self.second_scale

            fv = torch.cat(
                (first, second), dim=2
            ).flatten(1) / length
            fv = fv.sign() * fv.abs().clamp_min(1e-12).sqrt()
            fv = self._unit(fv).reshape(batch_size, -1)
            outputs.append(fv / math.sqrt(count))

        return self._unit(torch.cat(outputs, dim=1))

    def _encode(self, X):
        original, warped = self._spectra(X)
        canonical_fv = self._fisher(self._frames(warped))
        original_fv = self._fisher(self._frames(original))
        fisher = self._unit(
            0.8 * canonical_fv + 0.2 * original_fv
        )
        descriptor = self._normalize_descriptor(
            self._descriptor(warped)
        )
        random_features = (
            descriptor @ self.rff_weight + self.rff_bias
        ).cos() * math.sqrt(2.0 / self.n_random_features)
        constant = torch.full(
            (len(X), 1),
            0.25,
            device=self.device,
            dtype=torch.float32,
        )
        return torch.cat(
            (
                fisher,
                0.55 * descriptor,
                0.8 * random_features,
                constant,
            ),
            dim=1,
        )

    def _kernel_input(self, features):
        return self._unit(
            features[:, :self.kernel_input_dim].float()
        )

    @staticmethod
    def _kernel_from_distances(distances):
        distances = distances.clamp_min(0.0)
        return (
            0.4 * (-1.5 * distances).exp()
            + 0.6 * (-5.0 * distances).exp()
        )

    def _kernel(self, features):
        q = self._kernel_input(features)
        distances = (
            q.square().sum(1, keepdim=True)
            + self.landmark_norm[None]
            - 2.0 * q @ self.landmarks_t
        )
        return self._kernel_from_distances(distances)

    def _choose_landmarks(self, train, y, rng):
        count = min(self.max_landmarks, len(train))
        classes = np.unique(y[train])
        quota = count // len(classes)
        parts = []
        used = np.zeros(len(y), dtype=np.bool_)

        for label in classes:
            candidates = train[y[train] == label]
            take = min(quota, len(candidates))
            chosen = rng.choice(candidates, take, replace=False)
            parts.append(chosen)
            used[chosen] = True

        selected = np.concatenate(parts)
        remaining = count - len(selected)
        if remaining:
            candidates = train[~used[train]]
            selected = np.concatenate(
                (
                    selected,
                    rng.choice(candidates, remaining, replace=False),
                )
            )
        rng.shuffle(selected)
        return selected

    def _learn_kernel(self, base, train, y, rng):
        chosen = self._choose_landmarks(train, y, rng)
        index = torch.as_tensor(
            chosen, device=self.device, dtype=torch.long
        )
        landmarks = self._kernel_input(base.index_select(0, index))
        self.landmarks_t = landmarks.T.contiguous()
        self.landmark_norm = landmarks.square().sum(1)
        self.n_landmarks = len(chosen)

        distances = (
            self.landmark_norm[:, None]
            + self.landmark_norm[None]
            - 2.0 * landmarks @ self.landmarks_t
        )
        kernel = self._kernel_from_distances(distances)
        kernel = (kernel + kernel.T) * 0.5
        kernel.diagonal().add_(0.005)
        factor = torch.linalg.cholesky(kernel)
        del landmarks, distances, kernel

        expanded = torch.empty(
            (len(base), self.n_landmarks),
            device=self.device,
            dtype=torch.float32,
        )
        for offset in range(0, len(base), 512):
            values = self._kernel(base[offset:offset + 512])
            transformed = torch.linalg.solve_triangular(
                factor, values.T.contiguous(), upper=False
            ).T
            expanded[offset:offset + len(values)] = (
                self.kernel_scale * transformed
            )

        return expanded, factor

    def _accumulate(self, base, expanded, labels, indices, gram, rhs):
        for offset in range(0, len(indices), 512):
            index = torch.as_tensor(
                indices[offset:offset + 512],
                device=self.device,
                dtype=torch.long,
            )
            f = torch.cat(
                (
                    base.index_select(0, index).float(),
                    expanded.index_select(0, index),
                ),
                dim=1,
            )
            y = torch.zeros(
                (len(index), self.n_classes),
                device=self.device,
                dtype=torch.float32,
            )
            y.scatter_(
                1, labels.index_select(0, index)[:, None], 1.0
            )
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, y)

    @staticmethod
    def _solve(gram, rhs, regularization):
        gram.diagonal().add_(float(regularization))
        factor, info = torch.linalg.cholesky_ex(
            gram, check_errors=False
        )
        gram.diagonal().sub_(float(regularization))
        if int(info.item()) != 0:
            raise RuntimeError(
                "The regularized feature covariance is not positive definite."
            )
        return torch.cholesky_solve(rhs, factor)

    def _validation_scores(
        self, base, expanded, indices, coefficient
    ):
        predictions = []
        for offset in range(0, len(indices), 512):
            index = torch.as_tensor(
                indices[offset:offset + 512],
                device=self.device,
                dtype=torch.long,
            )
            scores = (
                base.index_select(0, index).float()
                @ coefficient[:self.base_dim]
            )
            scores.addmm_(
                expanded.index_select(0, index),
                coefficient[self.base_dim:],
            )
            predictions.append(scores)
        return torch.cat(predictions, dim=0)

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
            n_valid = (
                max(1, int(round(len(indices) * 0.075)))
                if len(indices) > 1 else 0
            )
            valid_parts.append(indices[:n_valid])
            train_parts.append(indices[n_valid:])
        train = np.concatenate(train_parts)
        valid = np.concatenate(valid_parts)
        rng.shuffle(train)
        rng.shuffle(valid)

        sample = rng.choice(
            train, min(4096, len(train)), replace=False
        )
        self._learn_representation(X_train, sample, rng)

        base = torch.empty(
            (len(y_train), self.base_dim),
            device=self.device,
            dtype=torch.float16,
        )
        for offset in range(0, len(y_train), 128):
            base[offset:offset + 128] = self._encode(
                X_train[offset:offset + 128]
            ).half()

        expanded, kernel_factor = self._learn_kernel(
            base, train, y_train, rng
        )
        self.feature_dim = self.base_dim + self.n_landmarks
        labels = torch.as_tensor(
            y_train, device=self.device, dtype=torch.long
        )
        gram = torch.zeros(
            (self.feature_dim, self.feature_dim),
            device=self.device,
            dtype=torch.float32,
        )
        rhs = torch.zeros(
            (self.feature_dim, self.n_classes),
            device=self.device,
            dtype=torch.float32,
        )
        self._accumulate(
            base, expanded, labels, train, gram, rhs
        )

        self.validation_results_ = {}
        best_score = None
        best_regularization = 0.3
        best_bias_strength = 0.0

        counts = np.bincount(
            y_train[train], minlength=self.n_classes
        ).astype(np.float64)
        relative_frequency = np.log(
            np.maximum(counts, 1.0)
            / max(float(counts.mean()), 1.0)
        )
        frequency = torch.as_tensor(
            relative_frequency,
            device=self.device,
            dtype=torch.float32,
        )
        truth = labels[
            torch.as_tensor(
                valid, device=self.device, dtype=torch.long
            )
        ]

        if len(valid):
            for regularization in (0.3, 3.0, 0.03, 30.0):
                if (
                    best_score is not None
                    and time.monotonic() - started > 2900.0
                ):
                    break
                coefficient = self._solve(
                    gram, rhs, regularization
                )
                scores = self._validation_scores(
                    base, expanded, valid, coefficient
                )
                for bias_strength in (0.0, 0.015, 0.03):
                    adjusted = scores - bias_strength * frequency[None]
                    correct = int(
                        (adjusted.argmax(1) == truth).sum().item()
                    )
                    error = (
                        adjusted.square().sum()
                        - 2.0
                        * adjusted.gather(1, truth[:, None]).sum()
                    )
                    score = (correct, -float(error.item()))
                    self.validation_results_[
                        (regularization, bias_strength)
                    ] = correct
                    if best_score is None or score > best_score:
                        best_score = score
                        best_regularization = regularization
                        best_bias_strength = bias_strength
                del coefficient, scores, adjusted

        self.regularization_ = best_regularization
        self.bias_strength_ = best_bias_strength
        self._accumulate(
            base, expanded, labels, valid, gram, rhs
        )
        coefficient = self._solve(
            gram, rhs, best_regularization
        )
        self.coefficient = coefficient[:self.base_dim].contiguous()
        self.kernel_coefficient = (
            self.kernel_scale
            * torch.linalg.solve_triangular(
                kernel_factor.T,
                coefficient[self.base_dim:].contiguous(),
                upper=True,
            )
        ).contiguous()

        full_counts = np.bincount(
            y_train, minlength=self.n_classes
        ).astype(np.float64)
        full_frequency = np.log(
            np.maximum(full_counts, 1.0)
            / max(float(full_counts.mean()), 1.0)
        )
        self.score_bias = torch.as_tensor(
            -best_bias_strength * full_frequency,
            device=self.device,
            dtype=torch.float32,
        )

        del base, expanded, labels, gram, rhs, kernel_factor
        del coefficient, truth, frequency
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.fit_seconds_ = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for index in range(len(X)):
            features = self._encode(
                X[index:index + 1]
            ).half().float()
            scores = features @ self.coefficient
            scores.addmm_(
                self._kernel(features), self.kernel_coefficient
            )
            scores += self.score_bias
            result[index] = int(scores.argmax(1).item())
        return result
