import math
import time
import numpy as np
import torch
from sklearn.model_selection import train_test_split


def _unit(x):
    return x / x.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)


def _delta(x):
    p = torch.cat((x[..., :1].expand(-1, -1, 2),
                   x, x[..., -1:].expand(-1, -1, 2)), dim=-1)
    return (2.0 * (p[..., 4:] - p[..., :-4])
            + p[..., 3:-1] - p[..., 1:-3]) * 0.1


class Classifier:
    def __init__(self):
        self.fitted = False

    def _setup(self, seed):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            usable = min(36 * 1024 ** 3, total - 4 * 1024 ** 3)
            torch.cuda.set_per_process_memory_fraction(usable / total)
        torch.set_float32_matmul_precision("high")

        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(0.0, math.log1p(8000.0 / 700.0),
                           66, device=d).exp() - 1.0
        )
        hz = torch.arange(257, device=d, dtype=torch.float32) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(
            slopes[:-1], 1.0 - slopes[1:]
        ).clamp_min(0.0)
        k = torch.arange(32, device=d, dtype=torch.float32)
        j = torch.arange(64, device=d, dtype=torch.float32)
        self.dct = (
            torch.cos(math.pi / 64.0 * k[:, None] * (j[None] + 0.5))
            * math.sqrt(2.0 / 64.0)
        )
        self.dct[0] /= math.sqrt(2.0)
        self.sample_positions = torch.arange(16000, device=d)
        self.warp_positions = torch.linspace(0.0, 1.0, 96, device=d)
        self.components = 64
        self.projected_dim = 24

    def _acoustic(self, X):
        a = torch.as_tensor(
            np.asarray(X), device=self.device
        ).to(torch.float32) / 32768.0

        last = torch.where(
            a != 0, self.sample_positions[None] + 1, 0
        ).amax(1)
        emphasized = torch.cat(
            (a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), dim=1
        )
        spec = torch.stft(
            emphasized, n_fft=512, hop_length=160, win_length=400,
            window=self.window, center=True, pad_mode="constant",
            return_complex=True
        )
        power = spec.real.square() + spec.imag.square()
        logmel = (self.filters @ power).clamp_min(1e-8).log()
        cepstra = self.dct @ logmel

        energy = power.sum(1)
        energy = (
            torch.cat((energy[:, :1], energy[:, :-1]), 1)
            + 2.0 * energy
            + torch.cat((energy[:, 1:], energy[:, -1:]), 1)
        ) * 0.25
        positions = torch.arange(
            energy.shape[1], device=self.device
        )[None]
        extent = ((last + 159) // 160).clamp(1, energy.shape[1] - 1)
        energy = energy * (positions <= extent[:, None])
        floor = energy.amax(1, keepdim=True) * 0.008
        mass = (energy - floor).clamp_min(0.0)
        cumulative = mass.cumsum(1)
        total = cumulative[:, -1:]
        lo = (cumulative < total * 0.005).sum(1).sub(3).clamp_min(0)
        hi = (cumulative < total * 0.995).sum(1).add(3)
        hi = torch.minimum(hi, extent)
        silent = total[:, 0] <= 1e-15
        lo = torch.where(silent, torch.zeros_like(lo), lo)
        hi = torch.where(silent, extent, hi)
        hi = torch.maximum(hi, lo + 1).clamp_max(energy.shape[1] - 1)
        lo = torch.minimum(lo, hi - 1)

        grid = lo[:, None].float() + (
            (hi - lo)[:, None].float() * self.warp_positions[None]
        )
        left = grid.long()
        right = (left + 1).clamp_max(cepstra.shape[-1] - 1)
        weight = (grid - left).unsqueeze(1)
        left = left[:, None].expand(-1, 32, -1)
        right = right[:, None].expand(-1, 32, -1)
        c = (
            cepstra.gather(2, left) * (1.0 - weight)
            + cepstra.gather(2, right) * weight
        )

        mean = c.mean(2)
        centered = c - mean[:, :, None]
        dc = _delta(centered)
        ddc = _delta(dc)

        descriptor = []
        for bins in (4, 8, 16):
            descriptor.append(
                centered[:, :20].reshape(
                    len(a), 20, bins, 96 // bins
                ).mean(-1).flatten(1)
            )
        descriptor.append(
            dc[:, :20].reshape(len(a), 20, 8, 12).mean(-1).flatten(1)
        )
        descriptor.append(centered.square().mean(2).sqrt())
        descriptor.append(dc.square().mean(2).sqrt())
        descriptor.append(mean[:, 1:])
        descriptor.append(((hi - lo).float() / 100.0)[:, None])
        descriptor = torch.cat(descriptor, dim=1)

        frames = torch.cat(
            (centered, dc, ddc), dim=1
        ).transpose(1, 2).contiguous()
        return frames, descriptor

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

    def _learn_frontend(self, X, indices, rng):
        frame_parts = []
        descriptor_parts = []
        for start in range(0, len(indices), 96):
            f, q = self._acoustic(X[indices[start:start + 96]])
            frame_parts.append(f.reshape(-1, 96))
            descriptor_parts.append(q)

        frames = torch.cat(frame_parts)
        descriptors = torch.cat(descriptor_parts)
        del frame_parts, descriptor_parts

        self.descriptor_mean = descriptors.mean(0)
        self.descriptor_std = descriptors.std(0).clamp_min(0.05)
        del descriptors

        self.frame_mean = frames.mean(0)
        self.frame_std = frames.std(0).clamp_min(1e-3)
        frames.sub_(self.frame_mean).div_(self.frame_std)
        covariance = frames.T @ frames / max(1, len(frames) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        self.projection = (
            eigenvectors[:, -self.projected_dim:]
            / eigenvalues[-self.projected_dim:].clamp_min(1e-3).sqrt()
        )
        z = (frames @ self.projection).clamp(-8.0, 8.0)
        del frames, covariance

        sample_count = min(100000, len(z))
        chosen = torch.as_tensor(
            rng.choice(len(z), sample_count, replace=False),
            device=self.device
        )
        small = z[chosen]
        initial = torch.as_tensor(
            rng.choice(sample_count, self.components, replace=False),
            device=self.device
        )
        self.mu = small[initial].clone()

        for _ in range(10):
            distances = (
                small.square().sum(1, keepdim=True)
                + self.mu.square().sum(1)[None]
                - 2.0 * small @ self.mu.T
            )
            assignments = distances.argmin(1)
            membership = small.new_zeros((len(small), self.components))
            membership.scatter_(1, assignments[:, None], 1.0)
            counts = membership.sum(0)
            means = membership.T @ small / counts.clamp_min(1.0)[:, None]
            self.mu = torch.where(
                (counts > 0)[:, None], means, self.mu
            )

        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((self.components,), 1.0 / self.components)
        del small, distances, membership, assignments
        zz = z.square()

        for _ in range(24):
            self._refresh_gmm()
            p = self._posterior(z)
            counts = p.sum(0).clamp_min(1.0)
            self.pi = counts / counts.sum()
            self.mu = (p.T @ z) / counts[:, None]
            self.var = (
                (p.T @ zz) / counts[:, None] - self.mu.square()
            ).clamp_min(0.06)

        self._refresh_gmm()
        self.fisher_first_scale = (self.var * self.pi[:, None]).sqrt()
        self.fisher_second_scale = (2.0 * self.pi[:, None]).sqrt()

    def _encode(self, X):
        frames, descriptor = self._acoustic(X)
        z = (
            ((frames - self.frame_mean) / self.frame_std)
            @ self.projection
        ).clamp(-8.0, 8.0)
        posterior = self._posterior(z)
        outputs = []
        n_samples = len(z)

        for bins in (1, 2, 4):
            segment_length = 96 // bins
            a = z.reshape(n_samples * bins, segment_length,
                          self.projected_dim)
            b = posterior.reshape(n_samples * bins, segment_length,
                                  self.components)
            n = b.sum(1)[:, :, None]
            first_moment = b.transpose(1, 2) @ a
            second_moment = b.transpose(1, 2) @ a.square()

            first = (
                first_moment - n * self.mu
            ) / self.fisher_first_scale
            second = (
                (
                    second_moment
                    - 2.0 * first_moment * self.mu
                    + n * self.mu.square()
                ) / self.var - n
            ) / self.fisher_second_scale

            fv = torch.cat((first, second * 0.75), dim=2).flatten(1)
            fv = fv.sign() * fv.abs().clamp_min(1e-20).sqrt()
            outputs.append(_unit(fv).reshape(n_samples, -1))

        fisher = _unit(torch.cat(outputs, dim=1))
        descriptor = (
            (descriptor - self.descriptor_mean) / self.descriptor_std
        ).clamp(-6.0, 6.0)
        descriptor = _unit(descriptor)
        return torch.cat(
            (fisher * math.sqrt(0.85),
             descriptor * math.sqrt(0.15)), dim=1
        )

    @staticmethod
    def _ridge(gram, rhs, regularization):
        a = gram.clone()
        a.diagonal().add_(regularization)
        factor = torch.linalg.cholesky(a)
        return torch.cholesky_solve(rhs, factor)

    @staticmethod
    def _kernel_ridge(gram, rhs, landmark_kernel, regularization):
        a = gram + regularization * landmark_kernel
        a.diagonal().add_(1e-6)
        factor = torch.linalg.cholesky(a)
        return torch.cholesky_solve(rhs, factor)

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        self._setup(seed)
        rng = np.random.default_rng(seed)
        labels = np.asarray(y_train, dtype=np.int64)
        n = len(labels)
        self.classes = int(labels.max()) + 1

        train, valid = train_test_split(
            np.arange(n), test_size=min(4096, max(self.classes, n // 10)),
            random_state=seed, stratify=labels
        )
        frontend_indices = rng.choice(
            train, min(3072, len(train)), replace=False
        )
        self._learn_frontend(X_train, frontend_indices, rng)

        first = self._encode(X_train[:min(128, n)])
        dimension = first.shape[1]
        features = torch.empty(
            (n, dimension), device=self.device, dtype=torch.float16
        )
        features[:len(first)] = first
        for start in range(len(first), n, 128):
            features[start:start + 128] = self._encode(
                X_train[start:start + 128]
            )
        del first

        train_index = torch.as_tensor(train, device=self.device)
        valid_index = torch.as_tensor(valid, device=self.device)
        label_tensor = torch.as_tensor(labels, device=self.device)
        targets = torch.zeros(
            (n, self.classes), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, label_tensor[:, None], 1.0)
        self.prior = targets[train_index].mean(0)
        targets.sub_(self.prior)

        gram = torch.zeros(
            (dimension, dimension), device=self.device,
            dtype=torch.float32
        )
        rhs = torch.zeros(
            (dimension, self.classes), device=self.device,
            dtype=torch.float32
        )
        for start in range(0, len(train), 512):
            idx = train_index[start:start + 512]
            f = features[idx].float()
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, targets[idx])

        validation_features = features[valid_index].float()
        validation_labels = label_tensor[valid_index]
        best_correct = -1
        best_regularization = 1.0
        best_validation = None
        self.inner = {}

        for regularization in (1.0, 0.1, 10.0):
            coef = self._ridge(gram, rhs, regularization)
            prediction = validation_features @ coef + self.prior
            correct = int(
                (prediction.argmax(1) == validation_labels).sum().item()
            )
            self.inner[regularization] = correct
            if correct > best_correct:
                best_correct = correct
                best_regularization = regularization
                best_validation = prediction.clone()
            del coef, prediction
            self._synchronize()
            if time.monotonic() - started > 2400:
                break

        for start in range(0, len(valid), 512):
            idx = valid_index[start:start + 512]
            f = features[idx].float()
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, targets[idx])

        self.linear_regularization = best_regularization
        self.coef = self._ridge(gram, rhs, best_regularization)
        self.kernel_weight = 0.0
        del gram, rhs, f, validation_features
        self._synchronize()

        if time.monotonic() - started < 3000:
            landmark_count = min(4096, len(train))
            buckets = [train[labels[train] == c] for c in range(self.classes)]
            for bucket in buckets:
                rng.shuffle(bucket)
            landmark_indices = []
            depth = 0
            while len(landmark_indices) < landmark_count:
                for bucket in buckets:
                    if depth < len(bucket):
                        landmark_indices.append(int(bucket[depth]))
                        if len(landmark_indices) == landmark_count:
                            break
                depth += 1

            landmark_index = torch.as_tensor(
                landmark_indices, device=self.device
            )
            anchors = features[landmark_index].float().contiguous()
            anchor_norm = anchors.square().sum(1)
            similarity = torch.empty(
                (n, landmark_count), device=self.device,
                dtype=torch.float32
            )
            for start in range(0, n, 256):
                f = features[start:start + 256].float()
                distance = (
                    f.square().sum(1, keepdim=True)
                    + anchor_norm[None]
                    - 2.0 * f @ anchors.T
                )
                similarity[start:start + len(f)] = (
                    -0.5 * distance.clamp_min(0.0)
                )
            anchor_similarity = (
                -0.5 * (
                    anchor_norm[:, None] + anchor_norm[None]
                    - 2.0 * anchors @ anchors.T
                ).clamp_min(0.0)
            )
            anchor_similarity.diagonal().zero_()

            best_kernel_state = None
            for gamma in (6.0, 2.0, 14.0):
                self._synchronize()
                if time.monotonic() - started > 3650:
                    break

                kernel_gram = torch.zeros(
                    (landmark_count, landmark_count),
                    device=self.device, dtype=torch.float64
                )
                kernel_rhs = torch.zeros(
                    (landmark_count, self.classes),
                    device=self.device, dtype=torch.float64
                )
                for start in range(0, len(train), 1024):
                    idx = train_index[start:start + 1024]
                    k = (similarity[idx] * gamma).exp().double()
                    kernel_gram.addmm_(k.T, k)
                    kernel_rhs.addmm_(k.T, targets[idx].double())

                validation_kernel = (
                    similarity[valid_index] * gamma
                ).exp().double()
                landmark_kernel = (
                    anchor_similarity * gamma
                ).exp().double()

                candidate_state = None
                for regularization in (0.1, 1.0, 10.0):
                    beta = self._kernel_ridge(
                        kernel_gram, kernel_rhs,
                        landmark_kernel, regularization
                    )
                    kernel_validation = (
                        validation_kernel @ beta
                    ).float() + self.prior

                    for weight in (0.25, 0.5, 0.75, 1.0):
                        combined = (
                            best_validation * (1.0 - weight)
                            + kernel_validation * weight
                        )
                        correct = int(
                            (combined.argmax(1) == validation_labels)
                            .sum().item()
                        )
                        if correct > best_correct:
                            best_correct = correct
                            candidate_state = (
                                regularization, weight, gamma
                            )
                    del beta
                    self._synchronize()
                    if time.monotonic() - started > 3850:
                        break

                if candidate_state is not None:
                    for start in range(0, len(valid), 1024):
                        idx = valid_index[start:start + 1024]
                        k = (similarity[idx] * gamma).exp().double()
                        kernel_gram.addmm_(k.T, k)
                        kernel_rhs.addmm_(k.T, targets[idx].double())
                    regularization, weight, chosen_gamma = candidate_state
                    beta = self._kernel_ridge(
                        kernel_gram, kernel_rhs,
                        landmark_kernel, regularization
                    )
                    self.kernel_coef = beta.float()
                    self.kernel_weight = weight
                    self.kernel_gamma = chosen_gamma
                    self.kernel_regularization = regularization
                    best_kernel_state = candidate_state

                del kernel_gram, kernel_rhs
                del validation_kernel, landmark_kernel
                self._synchronize()
                if time.monotonic() - started > 3850:
                    break

            if best_kernel_state is not None:
                self.anchors = anchors
                self.anchor_norm = anchor_norm
            del similarity, anchor_similarity

        self.validation_correct = best_correct
        self.validation_count = len(valid)
        self.fitted = True
        self._synchronize()
        self.fit_seconds = time.monotonic() - started
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not self.fitted:
            raise RuntimeError("Call fit before predict.")
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        result = torch.empty(n, device=self.device, dtype=torch.int64)
        for i in range(n):
            f = self._encode(X[i:i + 1]).half().float()
            linear = f @ self.coef + self.prior
            if self.kernel_weight:
                distance = (
                    f.square().sum(1, keepdim=True)
                    + self.anchor_norm[None]
                    - 2.0 * f @ self.anchors.T
                ).clamp_min(0.0)
                kernel = (-0.5 * self.kernel_gamma * distance).exp()
                nonlinear = kernel @ self.kernel_coef + self.prior
                scores = (
                    (1.0 - self.kernel_weight) * linear
                    + self.kernel_weight * nonlinear
                )
            else:
                scores = linear
            result[i] = scores.argmax(1)[0]
        return result.cpu().numpy()
