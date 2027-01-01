import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.batch_size = 64
        self.components = 64
        self.dimension = 24
        self.landmark_count = 8192

    def _setup(self, seed):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.device = torch.device("cuda:0")
        torch.cuda.set_per_process_memory_fraction(0.90, self.device)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.rng = np.random.default_rng(seed)

        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(0.0, math.log1p(8000.0 / 700.0), 66, device=d).exp()
            - 1.0
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        j = torch.arange(64, device=d)
        self.dct = (
            torch.cos(math.pi / 64.0 * j[:, None] * (j[None, :] + 0.5))
            * math.sqrt(2.0 / 64.0)
        )
        self.dct[0] /= math.sqrt(2.0)
        self.sample_grid = torch.arange(16000, device=d).float() / 15999.0
        self.frame_grid = torch.arange(100, device=d)[None, :]

    @staticmethod
    def _unit(x):
        return x / x.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-10)

    @staticmethod
    def _delta(x):
        p = torch.cat(
            (x[:, :, :1].expand(-1, -1, 2), x, x[:, :, -1:].expand(-1, -1, 2)),
            dim=2,
        )
        return (
            2.0 * (p[:, :, 4:] - p[:, :, :-4])
            + p[:, :, 3:-1]
            - p[:, :, 1:-3]
        ) * 0.1

    def _acoustics(self, X):
        n = len(X)
        a = torch.zeros(
            (self.batch_size, 16000), device=self.device, dtype=torch.float32
        )
        a[:n] = torch.as_tensor(
            np.asarray(X), device=self.device, dtype=torch.float32
        )
        a *= 1.0 / 32768.0

        energy = a.reshape(self.batch_size, 100, 160).square().mean(-1)
        smooth = (
            energy
            + torch.cat((energy[:, :1], energy[:, :-1]), dim=1)
            + torch.cat((energy[:, 1:], energy[:, -1:]), dim=1)
        ) / 3.0
        active = smooth > smooth.amax(1, keepdim=True).clamp_min(1e-12) * 0.015
        first = torch.where(active, self.frame_grid, 100).amin(1)
        last = torch.where(active, self.frame_grid, -1).amax(1)
        silent = last < first
        first = torch.where(silent, torch.zeros_like(first), first)
        last = torch.where(silent, torch.full_like(last, 99), last)

        start = ((first - 3) * 160).clamp(0, 15999).float()
        end = ((last + 5) * 160).clamp(1, 16000).float()
        center = (start + end) * 0.5
        length = (end - start).clamp_min(4000.0)
        start = (center - length * 0.5).clamp_min(0.0)
        start = torch.minimum(start, 16000.0 - length)
        position = start[:, None] + self.sample_grid[None, :] * (
            length[:, None] - 1.0
        )
        lower = position.long()
        upper = (lower + 1).clamp_max(15999)
        fraction = position - lower
        a = a.gather(1, lower) * (1.0 - fraction) + a.gather(1, upper) * fraction
        a -= a.mean(1, keepdim=True)
        a /= a.square().mean(1, keepdim=True).sqrt().clamp_min(1e-5)

        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), dim=1)
        power = torch.stft(
            a,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window,
            return_complex=True,
        ).abs().square()
        mel = (self.filters @ power[:, :, :100]).clamp_min(1e-7).log()
        cep = self.dct @ mel
        centered = cep[:, :32] - cep[:, :32].mean(2, keepdim=True)
        derivative = self._delta(centered)
        frames = torch.cat(
            (centered, derivative[:, :24], self._delta(derivative[:, :24])),
            dim=1,
        ).transpose(1, 2).contiguous()

        mel_shape = mel - mel.mean((1, 2), keepdim=True)
        side = torch.cat(
            (
                mel_shape.reshape(self.batch_size, 64, 25, 4).mean(-1).flatten(1),
                centered[:, :24]
                .reshape(self.batch_size, 24, 25, 4)
                .mean(-1)
                .flatten(1),
                derivative[:, :16]
                .reshape(self.batch_size, 16, 25, 4)
                .mean(-1)
                .flatten(1),
                (length / 16000.0).log()[:, None],
            ),
            dim=1,
        )
        return frames[:n], side[:n]

    def _posterior(self, z):
        precision = self.variance.reciprocal()
        offset = self.prior.log() - 0.5 * (
            self.centers.square() * precision + self.variance.log()
        ).sum(1)
        scores = (
            z @ (self.centers * precision).T
            - 0.5 * z.square() @ precision.T
            + offset
        )
        return scores.softmax(-1)

    def _learn_frontend(self, X, indices):
        selected = self.rng.choice(indices, min(3072, len(indices)), replace=False)
        frame_parts = []
        side_parts = []
        for start in range(0, len(selected), self.batch_size):
            frames, side = self._acoustics(
                X[selected[start:start + self.batch_size]]
            )
            frame_parts.append(frames.reshape(-1, frames.shape[-1]))
            side_parts.append(side)
        frames = torch.cat(frame_parts)
        side = torch.cat(side_parts)
        del frame_parts, side_parts

        self.side_mean = side.mean(0)
        self.side_std = side.std(0).clamp_min(0.1)
        self.frame_mean = frames.mean(0)
        self.frame_std = frames.std(0).clamp_min(1e-3)
        standardized = (frames - self.frame_mean) / self.frame_std
        covariance = standardized.T @ standardized / len(standardized)
        values, vectors = torch.linalg.eigh(covariance)
        self.projection = vectors[:, -self.dimension:] / (
            values[-self.dimension:].clamp_min(1e-3).sqrt()
        )
        z = standardized @ self.projection
        del frames, side, standardized, covariance

        chosen = self.rng.choice(len(z), self.components, replace=False)
        self.centers = z[torch.as_tensor(chosen, device=self.device)].clone()
        self.variance = torch.ones_like(self.centers)
        self.prior = z.new_full((self.components,), 1.0 / self.components)
        z2 = z.square()
        for _ in range(30):
            p = self._posterior(z)
            count = p.sum(0).clamp_min(1e-3)
            centers = (p.T @ z) / count[:, None]
            variance = (p.T @ z2) / count[:, None] - centers.square()
            self.centers = centers
            self.variance = variance.clamp_min(0.03)
            self.prior = count / count.sum()

    def _encode(self, X):
        frames, side = self._acoustics(X)
        z = ((frames - self.frame_mean) / self.frame_std) @ self.projection
        p = self._posterior(z)
        n_samples = len(X)
        pieces = []
        for bins in (1, 2, 4):
            count = 100 // bins
            a = z.reshape(n_samples * bins, count, self.dimension)
            b = p.reshape(n_samples * bins, count, self.components)
            occupancy = b.sum(1)[:, :, None]
            first_moment = b.transpose(1, 2) @ a
            second_moment = b.transpose(1, 2) @ a.square()
            first = (
                first_moment - occupancy * self.centers
            ) / (self.variance * self.prior[:, None]).sqrt()
            second = (
                (
                    second_moment
                    - 2.0 * first_moment * self.centers
                    + occupancy * self.centers.square()
                ) / self.variance
                - occupancy
            ) / (2.0 * self.prior[:, None]).sqrt()
            fisher = torch.cat((first, second), dim=2).flatten(1) / count
            fisher = self._unit(fisher.sign() * fisher.abs().sqrt())
            pieces.append(
                fisher.reshape(n_samples, -1) / math.sqrt(float(bins))
            )
        fisher = self._unit(torch.cat(pieces, dim=1))
        side = ((side - self.side_mean) / self.side_std).clamp(-6.0, 6.0)
        side = self._unit(side)
        features = torch.cat((fisher * math.sqrt(0.82), side * math.sqrt(0.18)), 1)
        return features.half()

    def _split(self, labels):
        train = []
        valid = []
        for label in range(self.classes):
            indices = np.flatnonzero(labels == label)
            self.rng.shuffle(indices)
            count = max(1, int(round(0.1 * len(indices))))
            if len(indices) < 2:
                count = 0
            valid.extend(indices[:count])
            train.extend(indices[count:])
        train = np.asarray(train, dtype=np.int64)
        valid = np.asarray(valid, dtype=np.int64)
        self.rng.shuffle(train)
        self.rng.shuffle(valid)
        return train, valid

    def _statistics(self, features, targets, indices, gram=None, rhs=None):
        width = features.shape[1]
        if gram is None:
            gram = torch.zeros(
                (width, width), device=self.device, dtype=torch.float64
            )
            rhs = torch.zeros(
                (width, self.classes), device=self.device, dtype=torch.float64
            )
        for start in range(0, len(indices), 1024):
            j = torch.as_tensor(
                indices[start:start + 1024], device=self.device, dtype=torch.long
            )
            a = features[j].double()
            gram.addmm_(a.T, a)
            rhs.addmm_(a.T, targets[j])
        return gram, rhs

    @staticmethod
    def _solve(gram, rhs, regularization, metric=None):
        matrix = gram.clone()
        if metric is None:
            matrix.diagonal().add_(regularization)
        else:
            matrix.add_(metric, alpha=regularization)
            matrix.diagonal().add_(1e-7)
        factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, factor)

    def _kernel(self, similarities, norms, landmark_norms, gamma):
        distance = (
            norms[:, None] + landmark_norms[None, :] - 2.0 * similarities
        ).clamp_min(0.0)
        return (-gamma * distance).exp()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self.started = time.monotonic()
        self._setup(seed)
        labels = np.asarray(y_train, dtype=np.int64)
        self.classes = int(labels.max()) + 1
        train, valid = self._split(labels)
        self._learn_frontend(X_train, train)

        first = self._encode(X_train[:self.batch_size])
        features = torch.empty(
            (len(labels), first.shape[1]), device=self.device, dtype=torch.float16
        )
        features[:len(first)] = first
        for start in range(self.batch_size, len(labels), self.batch_size):
            features[start:start + self.batch_size] = self._encode(
                X_train[start:start + self.batch_size]
            )
        del first

        label_tensor = torch.as_tensor(labels, device=self.device)
        targets = torch.zeros(
            (len(labels), self.classes), device=self.device, dtype=torch.float64
        )
        targets.scatter_(1, label_tensor[:, None], 1.0)
        valid_index = torch.as_tensor(valid, device=self.device)
        validation_features = features[valid_index].double()
        validation_labels = label_tensor[valid_index]

        gram, rhs = self._statistics(features, targets, train)
        best_accuracy = -1
        best_regularization = 0.1
        linear_validation = None
        for regularization in (0.03, 0.1, 0.3, 1.0, 3.0):
            coefficient = self._solve(gram, rhs, regularization)
            scores = (validation_features @ coefficient).float()
            accuracy = int((scores.argmax(1) == validation_labels).sum())
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_regularization = regularization
                linear_validation = scores.clone()
        del coefficient, scores, validation_features

        gram, rhs = self._statistics(features, targets, valid, gram, rhs)
        self.linear_coefficient = self._solve(
            gram, rhs, best_regularization
        ).float()
        self.linear_regularization = best_regularization
        del gram, rhs

        m = min(self.landmark_count, len(train))
        landmark_indices = self.rng.choice(train, m, replace=False)
        landmark_index = torch.as_tensor(landmark_indices, device=self.device)
        self.landmarks = features[landmark_index].float()
        self.landmark_norms = self.landmarks.square().sum(1)

        norms = torch.empty(len(labels), device=self.device)
        similarities = torch.empty(
            (len(labels), m), device=self.device, dtype=torch.float32
        )
        for start in range(0, len(labels), 256):
            a = features[start:start + 256].float()
            norms[start:start + len(a)] = a.square().sum(1)
            similarities[start:start + len(a)] = a @ self.landmarks.T
        del features, a

        landmark_similarity = self.landmarks @ self.landmarks.T
        best_configuration = None
        self.validation_correct = {"linear": best_accuracy}

        for gamma in (1.5, 3.0, 6.0):
            kernel = torch.empty_like(similarities)
            for start in range(0, len(labels), 1024):
                kernel[start:start + 1024] = self._kernel(
                    similarities[start:start + 1024],
                    norms[start:start + 1024],
                    self.landmark_norms,
                    gamma,
                )
            metric = self._kernel(
                landmark_similarity,
                self.landmark_norms,
                self.landmark_norms,
                gamma,
            ).double()
            metric = (metric + metric.T) * 0.5
            metric.diagonal().add_(1e-5)
            gram, rhs = self._statistics(kernel, targets, train)
            validation_kernel = kernel[valid_index].double()

            for regularization in (0.001, 0.01, 0.1, 1.0):
                coefficient = self._solve(gram, rhs, regularization, metric)
                scores = (validation_kernel @ coefficient).float()
                for weight in (0.25, 0.5, 0.75, 1.0):
                    combined = (
                        (1.0 - weight) * linear_validation + weight * scores
                    )
                    accuracy = int(
                        (combined.argmax(1) == validation_labels).sum()
                    )
                    if accuracy > best_accuracy:
                        best_accuracy = accuracy
                        best_configuration = (gamma, regularization, weight)
            del kernel, metric, gram, rhs, validation_kernel
            del coefficient, scores, combined

        self.validation_correct["ensemble"] = best_accuracy
        self.kernel_weight = 0.0
        if best_configuration is not None:
            gamma, regularization, weight = best_configuration
            self.gamma = gamma
            self.kernel_weight = weight
            self.kernel_regularization = regularization
            kernel = torch.empty_like(similarities)
            for start in range(0, len(labels), 1024):
                kernel[start:start + 1024] = self._kernel(
                    similarities[start:start + 1024],
                    norms[start:start + 1024],
                    self.landmark_norms,
                    gamma,
                )
            metric = self._kernel(
                landmark_similarity,
                self.landmark_norms,
                self.landmark_norms,
                gamma,
            ).double()
            metric = (metric + metric.T) * 0.5
            metric.diagonal().add_(1e-5)
            indices = np.arange(len(labels), dtype=np.int64)
            gram, rhs = self._statistics(kernel, targets, indices)
            self.kernel_coefficient = self._solve(
                gram, rhs, regularization, metric
            ).float()
            del kernel, metric, gram, rhs
        else:
            self.landmarks = None
            self.landmark_norms = None

        del similarities, norms, landmark_similarity, targets
        self.fit_seconds = time.monotonic() - self.started
        torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        outputs = []
        for start in range(0, len(X), self.batch_size):
            encoded = self._encode(X[start:start + self.batch_size])
            n = len(encoded)
            features = torch.zeros(
                (self.batch_size, self.linear_coefficient.shape[0]),
                device=self.device,
                dtype=torch.float32,
            )
            features[:n] = encoded.float()
            scores = features @ self.linear_coefficient
            if self.kernel_weight:
                similarities = features @ self.landmarks.T
                norms = features.square().sum(1)
                kernel = self._kernel(
                    similarities, norms, self.landmark_norms, self.gamma
                )
                scores *= 1.0 - self.kernel_weight
                scores.add_(
                    kernel @ self.kernel_coefficient, alpha=self.kernel_weight
                )
            outputs.append(scores[:n].argmax(1).cpu().numpy())
        return np.concatenate(outputs).astype(np.int64, copy=False)
