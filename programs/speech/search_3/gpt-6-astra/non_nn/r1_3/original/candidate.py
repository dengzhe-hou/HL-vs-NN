import math
import time
import numpy as np
import torch


def _unit(x):
    return x / x.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()


def _delta(x):
    z = torch.cat((x[..., :1].expand(*x.shape[:-1], 2),
                   x,
                   x[..., -1:].expand(*x.shape[:-1], 2)), -1)
    return (2.0 * (z[..., 4:] - z[..., :-4])
            + z[..., 3:-1] - z[..., 1:-3]) / 10.0


class Classifier:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _setup(self):
        torch.set_num_threads(1)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        d = self.device
        self.win = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(0, math.log1p(8000.0 / 700.0), 66, device=d).exp() - 1
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        i = torch.arange(64, device=d)
        self.dct = (
            torch.cos(math.pi / 64 * i[:, None] * (i[None] + 0.5))
            * math.sqrt(2.0 / 64)
        )
        self.dct[0] /= math.sqrt(2)
        self.grid100 = torch.linspace(0, 1, 100, device=d)
        self.grid40 = torch.linspace(0, 99, 40, device=d)
        self.n_components = 64
        self.projected_dim = 24
        self.fv_dim = 7 * self.n_components * self.projected_dim * 2

    def _interpolate(self, x, positions):
        lo = positions.floor().long().clamp(0, x.shape[-1] - 1)
        hi = (lo + 1).clamp_max(x.shape[-1] - 1)
        w = (positions - lo).unsqueeze(1)
        lo = lo.unsqueeze(1).expand(-1, x.shape[1], -1)
        hi = hi.unsqueeze(1).expand_as(lo)
        return x.gather(2, lo) * (1 - w) + x.gather(2, hi) * w

    def _acoustic(self, X):
        a = torch.as_tensor(
            np.asarray(X), device=self.device, dtype=torch.float32
        ) / 32768.0
        b = a.shape[0]
        sample_index = torch.arange(a.shape[1], device=self.device)
        last = torch.where(
            a != 0, sample_index[None], 0
        ).amax(1)
        support_end = ((last + 159) // 160).clamp(10, 99)

        emphasized = torch.cat(
            (a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), 1
        )
        power = torch.stft(
            emphasized, n_fft=512, hop_length=160, win_length=400,
            window=self.win, return_complex=True
        ).abs().square()[..., :100]
        energy = power.sum(1)
        frame_index = torch.arange(100, device=self.device)[None]
        eligible = frame_index <= support_end[:, None]
        threshold = energy.amax(1, keepdim=True) * 0.008
        active = (energy >= threshold) & eligible
        first = torch.where(active, frame_index, 99).amin(1)
        final = torch.where(active, frame_index, 0).amax(1)
        start = (first - 6).clamp_min(0)
        stop = torch.minimum(final + 6, support_end)
        stop = torch.maximum(stop, start + 8).clamp_max(99)
        start = torch.minimum(start, stop - 8).clamp_min(0)
        positions = (
            start[:, None]
            + (stop - start)[:, None] * self.grid100[None]
        )

        mel = torch.log(self.filters @ power + 1e-7)
        mel = self._interpolate(mel, positions)
        cepstra = (self.dct @ mel)[:, :32]
        centered = cepstra - cepstra.mean(2, keepdim=True)
        derivative = _delta(centered)
        frames = torch.cat(
            (centered, derivative, _delta(derivative)), 1
        ).transpose(1, 2).contiguous()

        mean = mel.mean(2, keepdim=True)
        overall = mean.mean(1, keepdim=True)
        shape = mel - 0.75 * mean - 0.25 * overall
        pooled = self._interpolate(
            shape, self.grid40[None].expand(b, -1)
        )
        descriptor = torch.cat(
            (
                pooled.flatten(1),
                2.0 * (mean - overall).squeeze(2),
                2.0 * mel.std(2, unbiased=False),
            ), 1
        )
        return frames, descriptor

    def _posterior(self, z):
        score = (
            z @ self.precision_mean.T
            - 0.5 * z.square() @ self.precision.T
            + self.offset
        )
        return score.softmax(-1)

    def _refresh_mixture(self):
        self.precision = self.var.reciprocal()
        self.precision_mean = self.mu * self.precision
        self.offset = (
            self.pi.log()
            - 0.5 * (self.mu.square() * self.precision
                     + self.var.log()).sum(1)
        )

    def _learn(self, X, indices, rng):
        chunks = []
        for k in range(0, len(indices), 96):
            frames, _ = self._acoustic(X[indices[k:k + 96]])
            chunks.append(frames.reshape(-1, 96))
        x = torch.cat(chunks)
        del chunks
        self.mean = x.mean(0)
        self.std = x.std(0).clamp_min(1e-3)
        x = (x - self.mean) / self.std
        eigenvalues, eigenvectors = torch.linalg.eigh(
            (x.T @ x).double() / max(1, len(x) - 1)
        )
        self.proj = (
            eigenvectors[:, -self.projected_dim:]
            / eigenvalues[-self.projected_dim:].clamp_min(1e-4).sqrt()
        ).float()
        z = x @ self.proj
        del x

        if len(z) > 240000:
            selection = rng.choice(len(z), 240000, replace=False)
            z = z[torch.as_tensor(selection, device=self.device)]
        count = self.n_components
        chosen = rng.choice(len(z), count, replace=False)
        self.mu = z[torch.as_tensor(chosen, device=self.device)].clone()

        for _ in range(7):
            distance = (
                z.square().sum(1, keepdim=True)
                + self.mu.square().sum(1)[None]
                - 2 * z @ self.mu.T
            )
            assignment = distance.argmin(1)
            sums = torch.zeros_like(self.mu)
            sums.index_add_(0, assignment, z)
            totals = torch.bincount(
                assignment, minlength=count
            ).float().clamp_min(1)
            self.mu = sums / totals[:, None]

        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((count,), 1.0 / count)
        self._refresh_mixture()
        for _ in range(22):
            totals = z.new_zeros(count)
            sums = torch.zeros_like(self.mu)
            squares = torch.zeros_like(self.mu)
            for k in range(0, len(z), 30000):
                block = z[k:k + 30000]
                p = self._posterior(block)
                totals += p.sum(0)
                sums.addmm_(p.T, block)
                squares.addmm_(p.T, block.square())
            totals.clamp_min_(1e-3)
            self.pi = totals / totals.sum()
            self.mu = sums / totals[:, None]
            self.var = (
                squares / totals[:, None] - self.mu.square()
            ).clamp_min(0.04)
            self._refresh_mixture()
        self.first_scale = (self.var * self.pi[:, None]).sqrt()
        self.second_scale = (2 * self.pi[:, None]).sqrt()

    def _encode(self, X):
        frames, descriptor = self._acoustic(X)
        z = ((frames - self.mean) / self.std) @ self.proj
        p = self._posterior(z)
        outputs = []
        for count in (1, 2, 4):
            length = 100 // count
            a = z.reshape(-1, length, self.projected_dim)
            responsibilities = p.reshape(-1, length, self.n_components)
            n = responsibilities.sum(1).unsqueeze(2)
            s = responsibilities.transpose(1, 2) @ a
            t = responsibilities.transpose(1, 2) @ a.square()
            first = (s - n * self.mu) / self.first_scale
            second = (
                (t - 2 * s * self.mu + n * self.mu.square()) / self.var - n
            ) / self.second_scale
            fv = torch.cat((first, second), 2) / length
            fv = fv.sign() * fv.abs().sqrt()
            fv = _unit(fv.flatten(1))
            outputs.append(
                fv.reshape(len(X), -1) / math.sqrt(count)
            )
        return _unit(torch.cat(outputs, 1)), descriptor

    def _standard_descriptor(self, x):
        return _unit(((x - self.desc_mean) / self.desc_std).clamp(-6, 6))

    def _kernel_features(self, x):
        distances = (
            x.square().sum(1, keepdim=True)
            + self.landmark_norm[None]
            - 2 * x @ self.landmarks.T
        ).clamp_min(0)
        result = []
        for gamma, transform in zip(self.gammas, self.transforms):
            result.append(torch.exp(-gamma * distances) @ transform)
        return torch.cat(result, 1) / math.sqrt(len(result))

    def _statistics(self, features, labels, indices):
        dimension = features.shape[1]
        gram = torch.zeros(
            (dimension, dimension), device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros(
            (dimension, self.n_classes),
            device=self.device, dtype=torch.float32
        )
        self._accumulate(gram, rhs, features, labels, indices)
        return gram, rhs

    def _accumulate(self, gram, rhs, features, labels, indices):
        for k in range(0, len(indices), 512):
            index = torch.as_tensor(
                indices[k:k + 512], device=self.device, dtype=torch.long
            )
            block = features[index].float()
            target = self.target_table[labels[index]]
            gram.addmm_(block.T, block)
            rhs.addmm_(block.T, target)

    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        matrix.diagonal().add_(regularization)
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.item()) != 0:
            del factor, matrix
            matrix = gram.double()
            matrix.diagonal().add_(regularization)
            return torch.cholesky_solve(
                rhs.double(), torch.linalg.cholesky(matrix)
            ).float()
        return torch.cholesky_solve(rhs, factor)

    def _scores(self, features, indices, coefficient):
        outputs = []
        for k in range(0, len(indices), 512):
            index = torch.as_tensor(
                indices[k:k + 512], device=self.device, dtype=torch.long
            )
            outputs.append(features[index].float() @ coefficient)
        return torch.cat(outputs)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self._setup()
        started = time.monotonic()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True

        y_np = np.asarray(y_train, dtype=np.int64)
        self.n_classes = int(y_np.max()) + 1
        train_parts, valid_parts = [], []
        for label in np.unique(y_np):
            ids = np.flatnonzero(y_np == label)
            rng.shuffle(ids)
            n_valid = max(1, int(round(0.08 * len(ids))))
            if len(ids) < 3:
                n_valid = 0
            valid_parts.append(ids[:n_valid])
            train_parts.append(ids[n_valid:])
        train = np.concatenate(train_parts)
        valid = np.concatenate(valid_parts)
        rng.shuffle(train)
        rng.shuffle(valid)

        learn_ids = rng.choice(
            train, min(5500, len(train)), replace=False
        )
        self._learn(X_train, learn_ids, rng)

        n = len(y_np)
        features = torch.empty(
            (n, self.fv_dim), dtype=torch.float16, device=self.device
        )
        descriptors = torch.empty(
            (n, 2688), dtype=torch.float32, device=self.device
        )
        for k in range(0, n, 96):
            fv, descriptor = self._encode(X_train[k:k + 96])
            features[k:k + len(fv)] = fv.half()
            descriptors[k:k + len(fv)] = descriptor

        train_index = torch.as_tensor(train, device=self.device)
        training_descriptors = descriptors[train_index]
        self.desc_mean = training_descriptors.mean(0)
        self.desc_std = training_descriptors.std(0).clamp_min(0.3)
        del training_descriptors
        for k in range(0, n, 1024):
            descriptors[k:k + 1024] = self._standard_descriptor(
                descriptors[k:k + 1024]
            )

        landmark_count = min(1536, len(train))
        landmark_ids = rng.choice(train, landmark_count, replace=False)
        self.landmarks = descriptors[
            torch.as_tensor(landmark_ids, device=self.device)
        ].clone()
        self.landmark_norm = self.landmarks.square().sum(1)
        landmark_distances = (
            self.landmark_norm[:, None] + self.landmark_norm[None]
            - 2 * self.landmarks @ self.landmarks.T
        ).clamp_min(0)
        median_distance = float(
            landmark_distances.flatten().median().clamp_min(0.05).item()
        )
        self.gammas = [
            1.0 / median_distance,
            2.5 / median_distance,
            6.0 / median_distance,
        ]
        self.transforms = []
        for gamma in self.gammas:
            kernel = torch.exp(-gamma * landmark_distances).double()
            eigenvalues, eigenvectors = torch.linalg.eigh(kernel)
            cutoff = max(1e-5, float(eigenvalues[-1].item()) * 1e-6)
            transform = (
                eigenvectors / eigenvalues.clamp_min(cutoff).sqrt()[None]
            ).float()
            self.transforms.append(transform)
        del kernel, eigenvalues, eigenvectors, landmark_distances

        kernel_dim = landmark_count * len(self.gammas)
        kernel_features = torch.empty(
            (n, kernel_dim), dtype=torch.float16, device=self.device
        )
        for k in range(0, n, 512):
            kernel_features[k:k + 512] = self._kernel_features(
                descriptors[k:k + 512]
            ).half()
        del descriptors

        labels = torch.as_tensor(y_np, device=self.device)
        self.target_table = (
            torch.eye(self.n_classes, device=self.device)
            - 1.0 / self.n_classes
        )
        truth = labels[torch.as_tensor(valid, device=self.device)]

        kernel_gram, kernel_rhs = self._statistics(
            kernel_features, labels, train
        )
        kernel_candidates = []
        for regularization in (0.03, 0.3, 3.0):
            coefficient = self._solve(
                kernel_gram, kernel_rhs, regularization
            )
            scores = self._scores(kernel_features, valid, coefficient)
            kernel_candidates.append((regularization, scores))
        del coefficient

        fv_gram, fv_rhs = self._statistics(features, labels, train)
        best_accuracy = -1
        best_choice = (0.3, 0.3, 0.5)
        candidates = (0.03, 0.3, 3.0)
        for candidate_number, regularization in enumerate(candidates):
            coefficient = self._solve(fv_gram, fv_rhs, regularization)
            fv_scores = self._scores(features, valid, coefficient)
            for kernel_regularization, kernel_scores in kernel_candidates:
                for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
                    scores = (1 - weight) * fv_scores + weight * kernel_scores
                    accuracy = int((scores.argmax(1) == truth).sum().item())
                    if accuracy > best_accuracy:
                        best_accuracy = accuracy
                        best_choice = (
                            regularization, kernel_regularization, weight
                        )
            del coefficient, fv_scores
            if candidate_number >= 1 and time.monotonic() - started > 3100:
                break

        fv_regularization, kernel_regularization, self.kernel_weight = best_choice
        self.validation_accuracy_ = (
            best_accuracy / len(valid) if len(valid) else float("nan")
        )
        self.regularization_ = (
            fv_regularization, kernel_regularization
        )
        del kernel_candidates

        self._accumulate(
            fv_gram, fv_rhs, features, labels, valid
        )
        del features
        self.fv_coef = self._solve(fv_gram, fv_rhs, fv_regularization)
        del fv_gram, fv_rhs

        self._accumulate(
            kernel_gram, kernel_rhs, kernel_features, labels, valid
        )
        del kernel_features
        kernel_coef = self._solve(
            kernel_gram, kernel_rhs, kernel_regularization
        )
        del kernel_gram, kernel_rhs
        self.kernel_coef = []
        for i, transform in enumerate(self.transforms):
            part = kernel_coef[
                i * landmark_count:(i + 1) * landmark_count
            ]
            self.kernel_coef.append(
                transform @ part / math.sqrt(len(self.gammas))
            )
        del self.transforms, self.target_table
        self.fit_seconds_ = time.monotonic() - started

        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        predictions = []
        for k in range(0, len(X), 96):
            fv, descriptor = self._encode(X[k:k + 96])
            scores = (1 - self.kernel_weight) * (fv @ self.fv_coef)
            if self.kernel_weight != 0:
                descriptor = self._standard_descriptor(descriptor)
                distances = (
                    descriptor.square().sum(1, keepdim=True)
                    + self.landmark_norm[None]
                    - 2 * descriptor @ self.landmarks.T
                ).clamp_min(0)
                for gamma, coefficient in zip(
                    self.gammas, self.kernel_coef
                ):
                    scores.add_(
                        (torch.exp(-gamma * distances) @ coefficient)
                        * self.kernel_weight
                    )
            predictions.append(scores.argmax(1).cpu().numpy())
        return np.concatenate(predictions).astype(np.int64, copy=False)
