import math
import time
import numpy as np
import torch
from sklearn.model_selection import train_test_split


def _unit(x):
    return x / x.square().sum(-1, keepdim=True).clamp_min(1e-20).sqrt()


def _delta(x):
    z = torch.cat((x[..., :1], x[..., :1], x, x[..., -1:], x[..., -1:]), -1)
    return (2.0 * (z[..., 4:] - z[..., :-4]) + z[..., 3:-1] - z[..., 1:-3]) * 0.1


class Classifier:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.n_components = 32
        self.n_projection = 32
        self.models = []
        self.linear_coef = None

    def _setup(self):
        torch.set_num_threads(1)
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(0.0, math.log1p(8000.0 / 700.0), 66, device=d).exp() - 1.0
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        k = torch.arange(64, device=d, dtype=torch.float32)
        self.dct = torch.cos(
            math.pi / 64.0 * k[:, None] * (k[None, :] + 0.5)
        ) * math.sqrt(2.0 / 64.0)
        self.dct[0] /= math.sqrt(2.0)
        self.time100 = torch.linspace(0.0, 1.0, 100, device=d)
        self.time32 = torch.linspace(0.0, 1.0, 32, device=d)
        self.frame_ids = torch.arange(100, device=d)[None, :]

    def _resample(self, x, start, end, grid):
        positions = start[:, None] + (end - start)[:, None] * grid[None, :]
        lower = positions.long().clamp(0, x.shape[-1] - 1)
        upper = (lower + 1).clamp_max(x.shape[-1] - 1)
        weight = (positions - lower).unsqueeze(1)
        shape = (-1, x.shape[1], -1)
        a = x.gather(2, lower[:, None, :].expand(*shape))
        b = x.gather(2, upper[:, None, :].expand(*shape))
        return a + (b - a) * weight

    def _acoustics(self, X):
        a = torch.as_tensor(np.asarray(X), device=self.device).float() / 32768.0
        peak = a.abs().amax(1, keepdim=True).clamp_min(1e-5)
        a = a / peak
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), 1)
        power = torch.stft(
            a,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window,
            center=True,
            return_complex=True,
        ).abs().square()[..., :100]
        energy = power.sum(1)
        smooth = (
            energy
            + torch.cat((energy[:, :1], energy[:, :-1]), 1)
            + torch.cat((energy[:, 1:], energy[:, -1:]), 1)
        ) / 3.0
        active = smooth > smooth.amax(1, keepdim=True).clamp_min(1e-12) * 0.018
        start = torch.where(active, self.frame_ids, 100).amin(1).float()
        end = torch.where(active, self.frame_ids, 0).amax(1).float()
        silent = end < start
        start = torch.where(silent, torch.zeros_like(start), start)
        end = torch.where(silent, torch.full_like(end, 99.0), end)
        start = (start - 4.0).clamp_min(0)
        end = (end + 4.0).clamp_max(99)
        center = (start + end) * 0.5
        length = (end - start).clamp_min(24.0)
        start = (center - length * 0.5).clamp(0, 75)
        end = (start + length).clamp_max(99)

        mel = self.filters @ power
        floor = mel.amax((1, 2), keepdim=True).clamp_min(1e-8) * 1e-6
        logmel = torch.maximum(mel, floor).log()
        aligned = self._resample(logmel, start, end, self.time100)
        cep = (self.dct @ aligned)[:, :32]
        cep_mean = cep.mean(2)
        cep_std = cep.std(2, correction=0)
        centered = cep - cep_mean[:, :, None]
        first = _delta(centered)
        frames = torch.cat((centered, first, _delta(first)), 1)
        frames = frames.transpose(1, 2).contiguous()

        small = self._resample(logmel, start, end, self.time32)
        small = small - small.mean((1, 2), keepdim=True)
        mean_shape = cep_mean[:, 1:]
        side = torch.cat(
            (
                small.flatten(1),
                mean_shape,
                cep_std,
                first.square().mean(2).sqrt(),
                ((end - start) / 100.0)[:, None],
            ),
            1,
        )
        return frames, side

    def _posterior(self, z):
        score = z @ self.gmm_linear.T - 0.5 * z.square() @ self.gmm_precision.T
        return (score + self.gmm_offset).softmax(-1)

    def _refresh_gmm(self):
        self.gmm_precision = self.var.reciprocal()
        self.gmm_linear = self.mu * self.gmm_precision
        self.gmm_offset = self.pi.log() - 0.5 * (
            self.mu.square() * self.gmm_precision + self.var.log()
        ).sum(1)

    def _learn_encoder(self, X, indices, rng):
        count = min(3072, len(indices))
        chosen = rng.choice(indices, count, replace=False)
        samples = []
        for offset in range(0, count, 96):
            frames, _ = self._acoustics(X[chosen[offset:offset + 96]])
            samples.append(frames[:, 1::4].reshape(-1, 96))
        frames = torch.cat(samples, 0)
        self.frame_mean = frames.mean(0)
        self.frame_std = frames.std(0, correction=0).clamp_min(0.05)
        frames = (frames - self.frame_mean) / self.frame_std
        covariance = frames.T @ frames / len(frames)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.double())
        self.projection = (
            eigenvectors[:, -self.n_projection:]
            / eigenvalues[-self.n_projection:].clamp_min(0.01).sqrt()
        ).float()
        z = (frames @ self.projection).clamp(-10.0, 10.0)
        del frames, samples, covariance, eigenvectors, eigenvalues

        means = [z[int(rng.integers(len(z)))]]
        nearest = (z - means[0]).square().sum(1)
        for _ in range(1, self.n_components):
            probabilities = nearest.double().cpu().numpy()
            total = probabilities.sum()
            if total > 0:
                j = int(rng.choice(len(z), p=probabilities / total))
            else:
                j = int(rng.integers(len(z)))
            means.append(z[j])
            nearest = torch.minimum(nearest, (z - z[j]).square().sum(1))
        self.mu = torch.stack(means)
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((self.n_components,), 1.0 / self.n_components)

        for _ in range(8):
            distance = (
                z.square().sum(1, keepdim=True)
                + self.mu.square().sum(1)[None, :]
                - 2.0 * z @ self.mu.T
            )
            labels = distance.argmin(1)
            assignments = torch.zeros(
                (len(z), self.n_components), device=self.device, dtype=torch.float32
            )
            assignments.scatter_(1, labels[:, None], 1.0)
            counts = assignments.sum(0).clamp_min(1.0)
            updated = assignments.T @ z / counts[:, None]
            self.mu = torch.where((counts > 1)[:, None], updated, self.mu)
        self.var = (
            assignments.T @ z.square() / counts[:, None] - self.mu.square()
        ).clamp_min(0.15)
        self.pi = counts / counts.sum()
        del assignments, distance, nearest

        for iteration in range(24):
            self._refresh_gmm()
            posterior = self._posterior(z)
            counts = posterior.sum(0).clamp_min(1e-4)
            self.pi = counts / counts.sum()
            self.mu = posterior.T @ z / counts[:, None]
            self.var = (
                posterior.T @ z.square() / counts[:, None] - self.mu.square()
            ).clamp_min(0.06 if iteration < 8 else 0.025)
        self._refresh_gmm()
        self.fisher_first_scale = (self.var * self.pi[:, None]).sqrt()
        self.fisher_second_scale = (2.0 * self.pi[:, None]).sqrt()

    def _encode_raw(self, X):
        frames, side = self._acoustics(X)
        z = (
            ((frames - self.frame_mean) / self.frame_std) @ self.projection
        ).clamp(-10.0, 10.0)
        posterior = self._posterior(z)
        outputs = []
        batch = len(X)
        for segments in (1, 2, 4):
            width = 100 // segments
            a = z.reshape(batch * segments, width, self.n_projection)
            p = posterior.reshape(batch * segments, width, self.n_components)
            counts = p.sum(1)[:, :, None]
            first_moment = p.transpose(1, 2) @ a
            second_moment = p.transpose(1, 2) @ a.square()
            first = (first_moment - counts * self.mu) / self.fisher_first_scale
            second = (
                (
                    second_moment
                    - 2.0 * first_moment * self.mu
                    + counts * self.mu.square()
                ) / self.var - counts
            ) / self.fisher_second_scale
            fv = torch.cat((first, second), 2).flatten(1) / width
            fv = _unit(fv.sign() * fv.abs().sqrt())
            outputs.append(fv.reshape(batch, -1) / math.sqrt(segments))
        return _unit(torch.cat(outputs, 1)), side

    def _standardize_side(self, side):
        return _unit(((side - self.side_mean) / self.side_std).clamp(-6.0, 6.0))

    def _take(self, tensor, indices):
        return tensor[torch.as_tensor(indices, dtype=torch.long, device=self.device)].float()

    def _solve(self, gram, rhs, regularization):
        matrix = gram.clone()
        matrix.diagonal().add_(float(regularization))
        factor, info = torch.linalg.cholesky_ex(matrix)
        if int(info.max().item()) != 0:
            matrix = gram.double()
            matrix.diagonal().add_(float(regularization))
            factor = torch.linalg.cholesky(matrix)
            return torch.cholesky_solve(rhs.double(), factor).float()
        return torch.cholesky_solve(rhs, factor)

    def _linear_statistics(self, features, labels, indices):
        dimension = features.shape[1]
        gram = torch.zeros((dimension, dimension), device=self.device)
        rhs = torch.zeros((dimension, self.n_classes), device=self.device)
        for offset in range(0, len(indices), 768):
            ids = indices[offset:offset + 768]
            f = self._take(features, ids)
            targets = labels[
                torch.as_tensor(ids, dtype=torch.long, device=self.device)
            ]
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, targets)
        return gram, rhs

    def _kernel(self, f, a, landmark_f, landmark_a, gamma):
        similarity = 0.8 * (f @ landmark_f.T) + 0.2 * (a @ landmark_a.T)
        return ((similarity.clamp(-1.0, 1.0) - 1.0) * gamma).exp()

    def _kernel_features(self, f, a, model):
        kernel = self._kernel(
            f, a, model["landmark_f"], model["landmark_a"], model["gamma"]
        )
        return torch.linalg.solve_triangular(
            model["factor"], kernel.T, upper=False
        ).T.contiguous()

    def _train_kernel(self, features, acoustic, targets, train, valid, landmarks, gamma):
        model = {
            "landmark_f": self._take(features, landmarks),
            "landmark_a": self._take(acoustic, landmarks),
            "gamma": gamma,
        }
        landmark_kernel = self._kernel(
            model["landmark_f"],
            model["landmark_a"],
            model["landmark_f"],
            model["landmark_a"],
            gamma,
        )
        landmark_kernel = (landmark_kernel + landmark_kernel.T) * 0.5
        landmark_kernel.diagonal().add_(0.003)
        model["factor"] = torch.linalg.cholesky(landmark_kernel)
        del landmark_kernel

        dimension = len(landmarks)
        gram = torch.zeros((dimension, dimension), device=self.device)
        rhs = torch.zeros((dimension, self.n_classes), device=self.device)
        phi = torch.empty(
            (len(features), dimension), device=self.device, dtype=torch.float16
        )
        for offset in range(0, len(features), 512):
            stop = min(offset + 512, len(features))
            p = self._kernel_features(
                features[offset:stop].float(), acoustic[offset:stop].float(), model
            )
            phi[offset:stop] = p.half()
        for offset in range(0, len(train), 1024):
            ids = train[offset:offset + 1024]
            p = self._take(phi, ids)
            t = targets[torch.as_tensor(ids, device=self.device)]
            gram.addmm_(p.T, p)
            rhs.addmm_(p.T, t)

        validation_phi = self._take(phi, valid)
        validation_labels = targets[
            torch.as_tensor(valid, device=self.device)
        ].argmax(1)
        best_accuracy = -1
        best_regularization = None
        best_scores = None
        for regularization in (0.03, 0.1, 0.3, 1.0, 3.0):
            coefficient = self._solve(gram, rhs, regularization)
            scores = validation_phi @ coefficient
            accuracy = int((scores.argmax(1) == validation_labels).sum().item())
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_regularization = regularization
                best_scores = scores.clone()

        for offset in range(0, len(valid), 1024):
            ids = valid[offset:offset + 1024]
            p = self._take(phi, ids)
            t = targets[torch.as_tensor(ids, device=self.device)]
            gram.addmm_(p.T, p)
            rhs.addmm_(p.T, t)
        coefficient = self._solve(gram, rhs, best_regularization)
        model["weight"] = torch.linalg.solve_triangular(
            model["factor"].T, coefficient, upper=True
        ).contiguous()
        model["regularization"] = best_regularization
        del model["factor"]
        del phi, gram, rhs, validation_phi
        return model, best_scores

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        self._setup()
        self.models = []
        self.linear_coef = None
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        y_train = np.asarray(y_train, dtype=np.int64)
        n = len(y_train)
        self.n_classes = int(y_train.max()) + 1
        indices = np.arange(n, dtype=np.int64)
        train, valid = train_test_split(
            indices,
            test_size=min(6000, max(self.n_classes * 2, int(n * 0.08))),
            random_state=seed,
            stratify=y_train,
        )
        self._learn_encoder(X_train, train, rng)

        features = None
        acoustic = None
        for offset in range(0, n, 128):
            stop = min(offset + 128, n)
            f, a = self._encode_raw(X_train[offset:stop])
            if features is None:
                features = torch.empty(
                    (n, f.shape[1]), device=self.device, dtype=torch.float16
                )
                acoustic = torch.empty(
                    (n, a.shape[1]), device=self.device, dtype=torch.float16
                )
            features[offset:stop] = f.half()
            acoustic[offset:stop] = a.half()

        side_sum = torch.zeros(acoustic.shape[1], device=self.device)
        side_square_sum = torch.zeros_like(side_sum)
        for offset in range(0, len(train), 1024):
            a = self._take(acoustic, train[offset:offset + 1024])
            side_sum += a.sum(0)
            side_square_sum += a.square().sum(0)
        self.side_mean = side_sum / len(train)
        self.side_std = (
            side_square_sum / len(train) - self.side_mean.square()
        ).clamp_min(0.04).sqrt()
        for offset in range(0, n, 1024):
            acoustic[offset:offset + 1024] = self._standardize_side(
                acoustic[offset:offset + 1024].float()
            ).half()

        targets = torch.zeros((n, self.n_classes), device=self.device)
        labels = torch.as_tensor(y_train, device=self.device)
        targets.scatter_(1, labels[:, None], 1.0)
        valid_labels = labels[torch.as_tensor(valid, device=self.device)]
        gram, rhs = self._linear_statistics(features, targets, train)
        validation_features = self._take(features, valid)
        best_accuracy = -1
        linear_scores = None
        self.linear_regularization = 1.0
        for regularization in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
            coefficient = self._solve(gram, rhs, regularization)
            scores = validation_features @ coefficient
            accuracy = int((scores.argmax(1) == valid_labels).sum().item())
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                self.linear_regularization = regularization
                linear_scores = scores.clone()
        for offset in range(0, len(valid), 768):
            ids = valid[offset:offset + 768]
            f = self._take(features, ids)
            t = targets[torch.as_tensor(ids, device=self.device)]
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, t)
        self.linear_coef = self._solve(gram, rhs, self.linear_regularization)
        del gram, rhs, validation_features, coefficient, scores

        landmark_count = min(6144, len(train))
        landmark_parts = []
        per_class = max(1, landmark_count // self.n_classes)
        for label in range(self.n_classes):
            eligible = train[y_train[train] == label]
            size = min(per_class, len(eligible))
            landmark_parts.append(rng.choice(eligible, size, replace=False))
        landmarks = np.concatenate(landmark_parts)
        if len(landmarks) < landmark_count:
            remaining = np.setdiff1d(train, landmarks, assume_unique=False)
            extra = rng.choice(
                remaining, min(landmark_count - len(landmarks), len(remaining)),
                replace=False
            )
            landmarks = np.concatenate((landmarks, extra))
        rng.shuffle(landmarks)

        probe_ids = rng.choice(train, min(2048, len(train)), replace=False)
        probe_f = self._take(features, probe_ids)
        probe_a = self._take(acoustic, probe_ids)
        similarity = (
            0.8 * (probe_f * probe_f.roll(1, 0)).sum(1)
            + 0.2 * (probe_a * probe_a.roll(1, 0)).sum(1)
        )
        typical_distance = float((1.0 - similarity).median().clamp_min(0.15).item())
        base_gamma = 2.0 / typical_distance
        del probe_f, probe_a, similarity

        validation_scores = [linear_scores]
        for multiplier in (1.0, 2.0):
            if self.models and time.monotonic() - started > 3100.0:
                break
            model, scores = self._train_kernel(
                features,
                acoustic,
                targets,
                train,
                valid,
                landmarks,
                base_gamma * multiplier,
            )
            self.models.append(model)
            validation_scores.append(scores)

        scale_values = []
        normalized_scores = []
        for scores in validation_scores:
            centered = scores - scores.mean(1, keepdim=True)
            scale = float(centered.square().mean().sqrt().clamp_min(1e-5).item())
            scale_values.append(scale)
            normalized_scores.append(centered / scale)

        best_correct = -1
        best_loss = float("inf")
        best_weights = None
        if len(normalized_scores) == 2:
            candidates = [
                (i / 10.0, 1.0 - i / 10.0) for i in range(11)
            ]
        else:
            candidates = []
            for i in range(11):
                for j in range(11 - i):
                    candidates.append((i / 10.0, j / 10.0, (10 - i - j) / 10.0))
        for weights in candidates:
            combined = torch.zeros_like(normalized_scores[0])
            for weight, scores in zip(weights, normalized_scores):
                combined.add_(scores, alpha=weight)
            correct = int((combined.argmax(1) == valid_labels).sum().item())
            margins = combined.gather(1, valid_labels[:, None]).squeeze(1)
            loss = float((torch.logsumexp(combined, 1) - margins).mean().item())
            if correct > best_correct or (correct == best_correct and loss < best_loss):
                best_correct = correct
                best_loss = loss
                best_weights = weights

        self.linear_coef.mul_(best_weights[0] / scale_values[0])
        retained = []
        for index, model in enumerate(self.models, 1):
            weight = best_weights[index] / scale_values[index]
            if weight > 0:
                model["weight"].mul_(weight)
                retained.append(model)
        self.models = retained
        self.validation_accuracy_ = best_correct / len(valid)
        self.blend_weights_ = tuple(best_weights)
        self.fit_seconds_ = time.monotonic() - started
        del features, acoustic, targets, labels, validation_scores, normalized_scores
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for index in range(len(X)):
            f, a = self._encode_raw(X[index:index + 1])
            f = f.half().float()
            a = self._standardize_side(a.half().float()).half().float()
            scores = f @ self.linear_coef
            for model in self.models:
                kernel = self._kernel(
                    f,
                    a,
                    model["landmark_f"],
                    model["landmark_a"],
                    model["gamma"],
                )
                scores.addmm_(kernel, model["weight"])
            result[index] = int(scores.argmax(1).item())
        return result
