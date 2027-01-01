import math
import numpy as np
import torch


def _unit(x):
    return x / x.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)


def _delta(x):
    p = torch.cat(
        (x[:, :, :1].expand(-1, -1, 2), x,
         x[:, :, -1:].expand(-1, -1, 2)), dim=2
    )
    return (
        2.0 * (p[:, :, 4:] - p[:, :, :-4])
        + p[:, :, 3:-1] - p[:, :, 1:-3]
    ) * 0.1


class Classifier:
    def __init__(self):
        self.device = None

    def _setup(self):
        torch.set_num_threads(1)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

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

        i = torch.arange(64, device=d, dtype=torch.float32)
        self.dct = torch.cos(
            math.pi / 64.0 * i[:, None] * (i[None] + 0.5)
        ) * math.sqrt(2.0 / 64.0)
        self.dct[0] /= math.sqrt(2.0)
        self.frame_numbers = torch.arange(100, device=d)[None]
        self.time_grid = torch.linspace(0.0, 1.0, 100, device=d)
        self.small_grid = torch.linspace(0.0, 99.0, 32, device=d)
        self.small_lo = self.small_grid.floor().long()
        self.small_hi = (self.small_lo + 1).clamp_max(99)
        self.small_fraction = (
            self.small_grid - self.small_lo
        )[None, None, :]

    def _acoustic(self, X):
        a = torch.as_tensor(
            np.asarray(X), device=self.device
        ).to(torch.float32) / 32768.0
        energy = a.reshape(-1, 100, 160).square().mean(2)
        peak = energy.amax(1, keepdim=True)
        active = energy > torch.maximum(
            peak * 0.018, peak.new_full(peak.shape, 1e-9)
        )
        first = torch.where(
            active, self.frame_numbers, 100
        ).amin(1).clamp_max(99)
        last = torch.where(
            active, self.frame_numbers, 0
        ).amax(1)

        silent = peak[:, 0] < 1e-9
        first = torch.where(silent, torch.zeros_like(first), first)
        last = torch.where(silent, torch.full_like(last, 99), last)

        start = (first - 4).clamp_min(0).float()
        end = (last + 5).clamp_max(99).float()
        center = (start + end) * 0.5
        width = (end - start).clamp_min(24.0)
        start = (center - width * 0.5).clamp_min(0.0)
        end = (center + width * 0.5).clamp_max(99.0)

        scale = energy.mean(1).sqrt().clamp_min(1e-5)
        a = a / scale[:, None]
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), 1)
        power = torch.stft(
            a, n_fft=512, hop_length=160, win_length=400,
            window=self.window, center=True, pad_mode="constant",
            return_complex=True
        ).abs().square()
        cep = (
            self.dct @ (self.filters @ power).clamp_min(1e-7).log()
        )[:, :32, :100]

        pos = (
            start[:, None]
            + (end - start)[:, None] * self.time_grid[None]
        )
        lo = pos.floor().long().clamp(0, 99)
        hi = (lo + 1).clamp_max(99)
        fraction = (pos - lo)[:, None, :]
        left = cep.gather(2, lo[:, None, :].expand(-1, 32, -1))
        right = cep.gather(2, hi[:, None, :].expand(-1, 32, -1))
        cep = left + (right - left) * fraction

        absolute_mean = cep.mean(2)
        cep = cep - absolute_mean[:, :, None]
        spread = cep.square().mean(2).sqrt()
        velocity = _delta(cep)
        frames = torch.cat(
            (cep, velocity, _delta(velocity)), dim=1
        ).transpose(1, 2).contiguous()
        return frames, absolute_mean, spread

    def _posterior(self, z):
        return (
            z @ self.gmm_linear.T
            - 0.5 * z.square() @ self.gmm_precision.T
            + self.gmm_offset
        ).softmax(-1)

    def _refresh_gmm(self):
        self.gmm_precision = self.var.reciprocal()
        self.gmm_linear = self.mu * self.gmm_precision
        self.gmm_offset = (
            self.pi.log()
            - 0.5 * (
                self.mu.square() * self.gmm_precision + self.var.log()
            ).sum(1)
        )

    def _learn_representation(self, X, indices, rng):
        selected = rng.choice(
            indices, size=min(3072, len(indices)), replace=False
        )
        frame_parts = []
        mean_parts = []
        spread_parts = []
        for begin in range(0, len(selected), 128):
            f, m, s = self._acoustic(X[selected[begin:begin + 128]])
            frame_parts.append(f.reshape(-1, 96))
            mean_parts.append(m)
            spread_parts.append(s)

        frames = torch.cat(frame_parts, 0)
        means = torch.cat(mean_parts, 0)
        spreads = torch.cat(spread_parts, 0)
        del frame_parts, mean_parts, spread_parts

        self.frame_mean = frames.mean(0)
        self.frame_std = frames.std(0).clamp_min(1e-3)
        self.absolute_mean = means.mean(0)
        self.absolute_std = means.std(0).clamp_min(0.25)
        self.spread_mean = spreads.mean(0)
        self.spread_std = spreads.std(0).clamp_min(0.25)
        del means, spreads

        frames.sub_(self.frame_mean).div_(self.frame_std)
        covariance = frames.T @ frames / max(1, len(frames) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.projection = (
            eigenvectors[:, -32:]
            / eigenvalues[-32:].clamp_min(1e-4).sqrt()
        )
        z = frames @ self.projection
        del frames

        # K-means++ initialization followed by diagonal-covariance EM.
        centers = []
        first = int(rng.integers(len(z)))
        centers.append(z[first].clone())
        distance = (z - centers[0]).square().sum(1)
        for _ in range(1, 32):
            total = float(distance.sum())
            if total <= 1e-12:
                choice = int(rng.integers(len(z)))
            else:
                target = float(rng.random()) * total
                choice = int(
                    torch.searchsorted(distance.cumsum(0), target)
                    .clamp_max(len(z) - 1)
                )
            centers.append(z[choice].clone())
            distance = torch.minimum(
                distance, (z - centers[-1]).square().sum(1)
            )

        self.mu = torch.stack(centers)
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((32,), 1.0 / 32.0)
        for _ in range(24):
            self._refresh_gmm()
            counts = z.new_zeros(32)
            sums = z.new_zeros((32, 32))
            squares = z.new_zeros((32, 32))
            for begin in range(0, len(z), 32768):
                block = z[begin:begin + 32768]
                posterior = self._posterior(block)
                counts.add_(posterior.sum(0))
                sums.addmm_(posterior.T, block)
                squares.addmm_(posterior.T, block.square())
            counts.clamp_min_(1e-3)
            self.pi = counts / counts.sum()
            self.mu = sums / counts[:, None]
            self.var = (
                squares / counts[:, None] - self.mu.square()
            ).clamp_min(0.035)
        self._refresh_gmm()

        self.first_denominator = (
            self.var * self.pi[:, None]
        ).sqrt()
        self.second_denominator = (
            2.0 * self.pi[:, None]
        ).sqrt()

    def _describe(self, frames, means, spreads):
        standardized = (
            frames - self.frame_mean
        ) / self.frame_std
        c = standardized[:, :, :24].transpose(1, 2)
        v = standardized[:, :, 32:56].transpose(1, 2)

        c = (
            c[:, :, self.small_lo]
            + (
                c[:, :, self.small_hi] - c[:, :, self.small_lo]
            ) * self.small_fraction
        )
        v = (
            v[:, :, self.small_lo]
            + (
                v[:, :, self.small_hi] - v[:, :, self.small_lo]
            ) * self.small_fraction
        )
        m = (
            (means[:, 1:25] - self.absolute_mean[1:25])
            / self.absolute_std[1:25]
        ).clamp(-5.0, 5.0)
        s = (
            (spreads[:, :24] - self.spread_mean[:24])
            / self.spread_std[:24]
        ).clamp(-5.0, 5.0)
        descriptor = torch.cat(
            (
                _unit(c.flatten(1)),
                0.45 * _unit(v.flatten(1)),
                0.25 * _unit(m),
                0.20 * _unit(s),
            ), 1
        )
        return _unit(descriptor)

    def _fisher(self, frames):
        batch = len(frames)
        z = (
            (frames - self.frame_mean) / self.frame_std
        ) @ self.projection
        posterior = self._posterior(z)
        outputs = []
        for count in (1, 2, 4):
            length = 100 // count
            values = z.reshape(batch * count, length, 32)
            weights = posterior.reshape(batch * count, length, 32)
            mass = weights.sum(1)[:, :, None]
            first_sum = weights.transpose(1, 2) @ values
            second_sum = weights.transpose(1, 2) @ values.square()
            first = (
                first_sum - mass * self.mu
            ) / self.first_denominator
            second = (
                (
                    second_sum - 2.0 * first_sum * self.mu
                    + mass * self.mu.square()
                ) / self.var - mass
            ) / self.second_denominator
            fv = torch.cat((first, second), 2).flatten(1) / length
            fv = _unit(fv.sign() * fv.abs().sqrt())
            outputs.append(fv.reshape(batch, -1))
        return _unit(torch.cat(outputs, 1))

    def _kernel(self, a, b):
        distance = (
            a.square().sum(1)[:, None]
            + b.square().sum(1)[None, :]
            - 2.0 * (a @ b.T)
        ).clamp_min(0.0)
        return (
            0.5 * torch.exp(-self.gamma * distance)
            + 0.5 * torch.exp(-4.0 * self.gamma * distance)
        )

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self._setup()
        rng = np.random.default_rng(seed)
        labels = np.asarray(y_train, dtype=np.int64)
        n = len(labels)
        self.classes = int(labels.max()) + 1

        train_parts = []
        valid_parts = []
        for label in np.unique(labels):
            indices = np.flatnonzero(labels == label)
            rng.shuffle(indices)
            count = max(1, int(round(0.08 * len(indices))))
            count = min(count, max(0, len(indices) - 1))
            valid_parts.append(indices[:count])
            train_parts.append(indices[count:])
        train = np.concatenate(train_parts)
        valid = np.concatenate(valid_parts)
        rng.shuffle(train)
        rng.shuffle(valid)

        self._learn_representation(X_train, train, rng)

        descriptor_size = 24 * 32 * 2 + 48
        descriptors = torch.empty(
            (n, descriptor_size), device=self.device, dtype=torch.float32
        )
        fisher_size = 14336
        basis_count = min(4096, len(train))
        basis_indices = rng.choice(
            train, size=basis_count, replace=False
        )

        for begin in range(0, n, 192):
            end = min(begin + 192, n)
            frames, means, spreads = self._acoustic(X_train[begin:end])
            descriptors[begin:end] = self._describe(
                frames, means, spreads
            )

        self.centers = descriptors[
            torch.as_tensor(basis_indices, device=self.device)
        ].clone()
        probe = self.centers[:min(768, basis_count)]
        distances = (
            probe.square().sum(1)[:, None]
            + probe.square().sum(1)[None, :]
            - 2.0 * probe @ probe.T
        ).clamp_min(0.0)
        median = float(distances.median())
        self.gamma = 2.0 / max(median, 0.05)
        del distances, probe

        basis_kernel = self._kernel(self.centers, self.centers)
        basis_kernel = (basis_kernel + basis_kernel.T) * 0.5
        eigenvalues, eigenvectors = torch.linalg.eigh(basis_kernel)
        floor = max(1e-5, float(eigenvalues[-1]) * 1e-7)
        whitening = eigenvectors / eigenvalues.clamp_min(floor).sqrt()
        del basis_kernel, eigenvectors, eigenvalues

        self.kernel_weight = 0.9
        dimension = fisher_size + basis_count
        features = torch.empty(
            (n, dimension), device=self.device, dtype=torch.float32
        )
        for begin in range(0, n, 192):
            end = min(begin + 192, n)
            frames, _, _ = self._acoustic(X_train[begin:end])
            features[begin:end, :fisher_size] = self._fisher(frames)
            features[begin:end, fisher_size:] = (
                self.kernel_weight
                * (self._kernel(descriptors[begin:end], self.centers)
                   @ whitening)
            )
        del descriptors, frames

        targets = torch.zeros(
            (n, self.classes), device=self.device, dtype=torch.float32
        )
        target_indices = torch.as_tensor(labels, device=self.device)
        targets.scatter_(1, target_indices[:, None], 1.0)

        gram = torch.zeros(
            (dimension, dimension), device=self.device, dtype=torch.float32
        )
        rhs = torch.zeros(
            (dimension, self.classes),
            device=self.device, dtype=torch.float32
        )
        feature_sum = torch.zeros(
            dimension, device=self.device, dtype=torch.float64
        )
        target_sum = torch.zeros(
            self.classes, device=self.device, dtype=torch.float64
        )

        def accumulate(indices):
            for begin in range(0, len(indices), 1024):
                index = torch.as_tensor(
                    indices[begin:begin + 1024], device=self.device
                )
                block = features[index]
                target = targets[index]
                gram.addmm_(block.T, block)
                rhs.addmm_(block.T, target)
                feature_sum.add_(block.sum(0, dtype=torch.float64))
                target_sum.add_(target.sum(0, dtype=torch.float64))

        def solve(regularization, count):
            feature_mean = (feature_sum / count).float()
            prior = (target_sum / count).float()
            centered_gram = gram.clone()
            centered_gram.addmm_(
                feature_mean[:, None], feature_mean[None, :],
                beta=1.0, alpha=-float(count)
            )
            centered_gram.diagonal().add_(regularization)
            centered_rhs = (
                rhs - float(count) * feature_mean[:, None] * prior
            )
            factor, info = torch.linalg.cholesky_ex(centered_gram)
            if int(info) != 0:
                raise RuntimeError(
                    "Ridge normal matrix is not positive definite."
                )
            coef = torch.cholesky_solve(centered_rhs, factor)
            intercept = prior - feature_mean @ coef
            return coef, intercept

        accumulate(train)
        best_score = -1
        best_loss = float("inf")
        best_regularization = 0.1
        if len(valid):
            for regularization in (0.01, 0.1, 1.0, 10.0):
                coef, intercept = solve(regularization, len(train))
                correct = 0
                squared_error = 0.0
                for begin in range(0, len(valid), 512):
                    index = torch.as_tensor(
                        valid[begin:begin + 512], device=self.device
                    )
                    scores = features[index] @ coef + intercept
                    correct += int(
                        (scores.argmax(1) == target_indices[index]).sum()
                    )
                    squared_error += float(
                        (scores - targets[index]).square().sum()
                    )
                if (
                    correct > best_score
                    or (
                        correct == best_score
                        and squared_error < best_loss
                    )
                ):
                    best_score = correct
                    best_loss = squared_error
                    best_regularization = regularization
                del coef, intercept

        accumulate(valid)
        coef, self.intercept = solve(best_regularization, n)
        self.regularization = best_regularization
        self.fisher_coef = coef[:fisher_size].contiguous()
        self.kernel_coef = (
            self.kernel_weight * whitening @ coef[fisher_size:]
        ).contiguous()

        del features, targets, target_indices, gram, rhs
        del feature_sum, target_sum, whitening, coef
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        output = np.empty(n, dtype=np.int64)
        for begin in range(0, n, 128):
            end = min(begin + 128, n)
            frames, means, spreads = self._acoustic(X[begin:end])
            descriptor = self._describe(frames, means, spreads)
            scores = (
                self._fisher(frames) @ self.fisher_coef
                + self._kernel(descriptor, self.centers) @ self.kernel_coef
                + self.intercept
            )
            output[begin:end] = scores.argmax(1).cpu().numpy()
        return output
