import math
import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _signed_root(x):
    return x.sign() * x.abs().sqrt()


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")

    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        self.time = torch.arange(100, device=d, dtype=torch.float32)
        self.freq = torch.arange(56, device=d, dtype=torch.float32)
        edges = 700 * torch.expm1(torch.linspace(
            math.log1p(45 / 700), math.log1p(7800 / 700), 58, device=d
        ))
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        self.filters /= self.filters.sum(1, keepdim=True).clamp_min(1e-6)
        self.patch_indices = []
        for offsets in ((-4, -2, 0, 2, 4), (-12, -8, -4, 0, 4, 8, 12)):
            self.patch_indices.append(
                (self.time.long()[:, None] + torch.tensor(offsets, device=d)).clamp(0, 99)
            )
        self.centers = (torch.arange(4, device=d) + 0.5) / 4
        self.dense_centers = (torch.arange(24, device=d) + 0.5) / 24

    def _spectra(self, samples):
        a = torch.as_tensor(np.ascontiguousarray(samples), device=self.device).float()
        a *= 1 / 32768
        a = torch.cat((0.04 * a[:, :1], a[:, 1:] - 0.96 * a[:, :-1]), 1)
        power = torch.stft(
            a, 512, 160, 400, self.window, center=True, pad_mode="constant",
            return_complex=True
        )[:, :, :100].abs().square()
        mel = (self.filters @ power).transpose(1, 2).contiguous()
        energy = mel.mean(2)
        floor = energy.kthvalue(11, dim=1).values[:, None]
        mass = (energy - floor - 0.003 * energy.amax(1, keepdim=True)).clamp_min(0).sqrt()
        total = mass.sum(1)
        cdf = mass.cumsum(1)
        left = (cdf < 0.018 * total[:, None]).sum(1).float()
        right = (cdf < 0.982 * total[:, None]).sum(1).float()
        center = torch.where(total > 1e-8, 0.5 * (left + right), 49.5)
        width = (right - left + 13).clamp(35, 102)
        mel = (mel + 1e-7 + 0.000025 * mel.amax((1, 2), keepdim=True)).log()
        return mel, center, width

    def _view(self, raw, stretch, speed, shift):
        mel, center, width = raw
        if stretch != 1:
            f = (self.freq * stretch + (stretch - 1) * 7).clamp(0, 55)
            idx = f.long()
            mel = torch.lerp(mel[:, :, idx], mel[:, :, (idx + 1).clamp_max(55)], f - idx)
        if speed != 1:
            t = ((self.time - center[:, None]) * speed + center[:, None]).clamp(0, 99)
            idx = t.long()
            batch = torch.arange(len(mel), device=self.device)[:, None]
            mel = torch.lerp(
                mel[batch, idx], mel[batch, (idx + 1).clamp_max(99)], (t - idx)[:, :, None]
            )
        pos = (self.time - center[:, None] - shift) / (width[:, None] / speed) + 0.5
        active = torch.exp(-0.5 * ((pos - 0.5).abs() / 0.54).pow(6))
        mean = (mel * active[:, :, None]).sum(1, keepdim=True)
        mean /= active.sum(1, keepdim=True)[:, :, None].clamp_min(1)
        return mel - 0.68 * mean - 0.32 * mean.mean(2, keepdim=True), pos, active

    def _score_parameters(self, mu, var, pi):
        return (
            (mu / var).T.contiguous(),
            (-0.5 / var).T.contiguous(),
            pi.log() - 0.5 * (mu.square() / var + var.log()).sum(1)
        )

    def _posterior(self, z, score):
        linear, quadratic, offset = score
        return (z @ linear + z.square() @ quadratic + offset).softmax(-1)

    def _learn(self, X):
        ids = self.rng.choice(len(X), min(4800, len(X)), replace=False)
        mel = torch.cat([
            self._view(self._spectra(X[ids[i:i + 96]]), 1, 1, 0)[0]
            for i in range(0, len(ids), 96)
        ])
        self.models = []
        for index in self.patch_indices:
            x = mel[:, index[1::3]].flatten(2).flatten(0, 1)
            mean = x.mean(0)
            x -= mean
            val, vec = torch.linalg.eigh(x.T @ x / len(x))
            proj = (vec[:, -32:] / val[-32:].clamp_min(0.01).sqrt()).contiguous()
            z = x @ proj
            del x
            k = min(48, len(z))
            mu = z[self.rng.choice(len(z), k, replace=False)].clone()
            cluster = torch.arange(k, device=self.device)
            for _ in range(9):
                assignment = (2 * (z @ mu.T) - mu.square().sum(1)).argmax(1)
                p = (assignment[:, None] == cluster).float()
                count = p.sum(0)[:, None]
                mu = torch.where(count > 0, (p.T @ z) / count.clamp_min(1), mu)
            var = torch.ones_like(mu)
            pi = z.new_full((k,), 1 / k)
            z2 = z.square()
            for _ in range(24):
                p = self._posterior(z, self._score_parameters(mu, var, pi))
                count = p.sum(0).clamp_min(0.01)
                pi = count / count.sum()
                mu = (p.T @ z) / count[:, None]
                var = ((p.T @ z2) / count[:, None] - mu.square()).clamp_min(0.055)
            self.models.append((mean, proj, mu, var, pi, self._score_parameters(mu, var, pi)))

    def _encode(self, mel, pos, active):
        temporal = torch.exp(-0.5 * ((pos[:, :, None] - self.centers) / 0.155).square())
        w = torch.cat((active[:, :, None], temporal * active[:, :, None]), 2)
        w /= w.sum(1, keepdim=True).clamp_min(0.01)
        result = []
        for idx, model in zip(self.patch_indices, self.models):
            mean, proj, mu, var, pi, score = model
            z = (mel[:, idx].flatten(2) - mean) @ proj
            p = self._posterior(z, score)
            wp = (w.transpose(1, 2)[:, :, :, None] * p[:, None]).transpose(2, 3)
            wp = wp.reshape(len(z), -1, 100)
            shape = (len(z), 5, len(mu), 32)
            n = wp.sum(-1).reshape(len(z), 5, len(mu), 1)
            s = (wp @ z).reshape(shape)
            t = (wp @ z.square()).reshape(shape)
            prior = pi[:, None].clamp_min(0.001).sqrt()
            first = (s - n * mu) / (var.sqrt() * prior)
            second = ((t - 2 * mu * s + n * mu.square()) / var - n) / (math.sqrt(2) * prior)
            block = _unit(_signed_root(torch.cat((first, second), -1).flatten(2)))
            result.append(_unit(block.flatten(1)))
        w = torch.exp(-0.5 * ((pos[:, :, None] - self.dense_centers) / 0.042).square())
        w /= w.sum(1, keepdim=True).clamp_min(0.001)
        m = w.transpose(1, 2) @ mel
        # Equalize the contribution of the four successive portions of the word.
        diff = torch.cat((m[:, 1:2] - m[:, :1], m.diff(dim=1)), 1)
        dense = torch.cat((
            _unit(m.reshape(len(m), 4, -1)),
            _unit(diff.reshape(len(m), 4, -1))
        ), 2)
        result.append(_unit(dense.flatten(1)))
        return result

    def _features(self, samples):
        raw = self._spectra(samples)
        groups = self._encode(*self._view(raw, 1, 1, 0))
        for stretch, speed, shift in (
            (0.953, 0.94, -0.65), (1.047, 1.06, 0.65),
            (0.978, 1.10, -0.35), (1.022, 0.90, 0.35)
        ):
            view = self._encode(*self._view(raw, stretch, speed, shift))
            for dest, src in zip(groups, view):
                dest.add_(src, alpha=0.55)
        return [_unit(g).half() for g in groups]

    def _kernel(self, groups, reference):
        a, b, c = [
            torch.mm(x, y.T, out_dtype=torch.float32)
            for x, y in zip(groups, reference)
        ]
        sim = 0.38 * a + 0.38 * b + 0.24 * c
        # Both terms are positive definite kernels on the normalized descriptors.
        return (0.67 * torch.exp(3.8 * (sim - 1))
                + 0.18 * sim + 0.075 * a.square() + 0.075 * b.square())

    def _coefficients(self, kernel, y, penalty):
        n = len(y)
        # A low-rank preconditioner removes the leading acoustic similarity modes.
        # Rows have already been randomly permuted before constructing the kernel.
        m = min(1536, n)
        landmarks = kernel[:, :m].float().contiguous()
        small = landmarks[:m].clone()
        small.diagonal().add_(0.007)
        damping = penalty + 0.55
        factor = torch.linalg.cholesky(landmarks.T @ landmarks + damping * small)
        def precondition(r):
            return r - landmarks @ torch.cholesky_solve(landmarks.T @ r, factor)

        def multiply(p):
            out = torch.empty_like(p)
            for i in range(0, n, 768):
                out[i:i + 768] = kernel[i:i + 768].float() @ p
            return out.add_(p, alpha=penalty)

        x = torch.zeros_like(y)
        r = y.clone()
        z = precondition(r)
        p = z.clone()
        rho = (r * z).sum(0)
        tolerance = y.square().sum(0).clamp_min(1) * 1e-10
        for step in range(110):
            ap = multiply(p)
            alpha = rho / (p * ap).sum(0).clamp_min(1e-24)
            x += p * alpha
            r -= ap * alpha
            if step % 5 == 4 and bool((r.square().sum(0) < tolerance).all()):
                break
            z = precondition(r)
            next_rho = (r * z).sum(0)
            p = z + p * (next_rho / rho.clamp_min(1e-24))
            rho = next_rho
        return x

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.rng = np.random.default_rng(seed)
        self._setup()
        self._learn(X_train)
        n = len(y_train)
        order = self.rng.permutation(n)
        self.reference = []
        for i in range(0, n, 96):
            features = self._features(X_train[order[i:i + 96]])
            if not self.reference:
                self.reference = [g.new_empty((n, g.size(1))) for g in features]
            for ref, g in zip(self.reference, features):
                ref[i:i + len(g)].copy_(g)

        kernel = torch.empty((n, n), device=self.device, dtype=torch.float16)
        block = 1024
        for i in range(0, n, block):
            left = [ref[i:i + block] for ref in self.reference]
            for j in range(0, i + 1, block):
                right = [ref[j:j + block] for ref in self.reference]
                tile = self._kernel(left, right).half()
                kernel[i:i + block, j:j + block].copy_(tile)
                if i != j:
                    kernel[j:j + block, i:i + block].copy_(tile.T)
        labels = torch.as_tensor(np.asarray(y_train)[order], device=self.device).long()
        targets = torch.eye(35, device=self.device)[labels]
        self.prior = targets.mean(0)
        targets -= self.prior
        self.coef = self._coefficients(kernel, targets, 0.21)
        del kernel
        torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        results = []
        for i in range(0, len(X), 8):
            samples = X[i:i + 8]
            n = len(samples)
            if n < 8:
                samples = np.concatenate((samples, np.repeat(samples[-1:], 8 - n, axis=0)))
            groups = self._features(samples)
            kernel = self._kernel(groups, self.reference).half().float()
            results.append((kernel @ self.coef + self.prior)[:n].argmax(1))
        return torch.cat(results).cpu().numpy()
