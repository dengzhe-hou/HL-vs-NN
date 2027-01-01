import math

import numpy as np
import torch


def _normalize(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _cosine_basis(size, count, device):
    rows = torch.arange(count, device=device, dtype=torch.float32)
    cols = torch.arange(size, device=device, dtype=torch.float32)
    basis = torch.cos((math.pi / size) * rows[:, None] * (cols + 0.5))
    basis *= math.sqrt(2.0 / size)
    basis[0] *= math.sqrt(0.5)
    return basis


def _shift(x, amount):
    if amount > 0:
        return torch.cat((x[:, amount:], x[:, -1:].expand(-1, amount, -1)), 1)
    amount = -amount
    return torch.cat((x[:, :1].expand(-1, amount, -1), x[:, :-amount]), 1)


class _Fisher:
    def __init__(self, components, dimensions):
        self.components = components
        self.dimensions = dimensions

    def _update_scores(self):
        precision = self.var.reciprocal()
        self.linear = (self.mu * precision).T.contiguous()
        self.quadratic = (-0.5 * precision).T.contiguous()
        self.offset = self.prior.log() - 0.5 * (
            self.mu.square() * precision + self.var.log()
        ).sum(1)

    def posterior(self, z):
        return (z @ self.linear + z.square() @ self.quadratic + self.offset).softmax(-1)

    def fit(self, x, rng):
        self.center = x.mean(0)
        x = x - self.center
        scale = x.square().mean(0).clamp_min(1e-5).rsqrt()
        x *= scale
        values, vectors = torch.linalg.eigh((x.T @ x) / len(x))
        directions = vectors[:, -self.dimensions:]
        whitening = values[-self.dimensions:].clamp_min(0.025).rsqrt()
        self.projection = (scale[:, None] * directions * whitening).contiguous()
        z = (x @ directions) * whitening
        initial = rng.choice(len(z), self.components, replace=False)
        self.mu = z[initial].clone()
        self.var = torch.ones_like(self.mu)
        self.prior = z.new_full((self.components,), 1.0 / self.components)
        for step in range(30):
            self._update_scores()
            count = torch.zeros_like(self.prior)
            first = torch.zeros_like(self.mu)
            second = torch.zeros_like(self.mu)
            for chunk in z.split(32768):
                p = self.posterior(chunk)
                count += p.sum(0)
                first.addmm_(p.T, chunk)
                second.addmm_(p.T, chunk.square())
            n = count.clamp_min(1e-5)[:, None]
            means = first / n
            variances = (second / n - means.square()).clamp_min(0.045)
            weak = count < 8
            replacements = z[rng.choice(len(z), self.components, replace=False)]
            self.mu = torch.where(weak[:, None], replacements, means)
            self.var = torch.where(weak[:, None], 1.0, variances)
            self.prior = count.clamp_min(8)
            self.prior /= self.prior.sum()
        self._update_scores()
        self.first_scale = (self.var * self.prior[:, None]).rsqrt()
        self.second_scale = (2 * self.prior[:, None]).rsqrt()

    def encode(self, x, windows):
        z = (x - self.center) @ self.projection
        p = self.posterior(z)
        batch, frames, dim = z.shape
        encoded = []
        for count in windows:
            length = frames // count
            a = z.reshape(batch * count, length, dim)
            weights = p.reshape(batch * count, length, self.components).transpose(1, 2)
            n = weights.sum(2, keepdim=True)
            s = weights @ a
            first = (s - n * self.mu) * self.first_scale
            second = (
                ((weights @ a.square()) - 2 * s * self.mu + n * self.mu.square())
                / self.var - n
            ) * self.second_scale
            block = torch.cat((first, second), 2).flatten(1)
            block = _normalize(block.sign() * block.abs().sqrt())
            encoded.append(block.reshape(batch, -1) / math.sqrt(count))
        return torch.cat(encoded, 1) / math.sqrt(len(windows))


class Classifier:
    def _setup(self):
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        d = self.device
        self.window = torch.hann_window(400, device=d)
        self.hz = torch.arange(257, device=d) * 31.25
        edges = 700 * torch.linspace(
            math.log1p(35 / 700), math.log1p(7900 / 700), 66, device=d
        ).expm1()
        slopes = (self.hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        self.cepstrum = _cosine_basis(64, 36, d).T.contiguous()
        self.local_basis = _cosine_basis(20, 10, d).T.contiguous()
        self.times = torch.linspace(0, 1, 96, device=d)
        self.freqs = torch.arange(64, device=d, dtype=torch.float32)
        self.models = [_Fisher(64, 40)] + [_Fisher(32, 24) for _ in range(5)]

    def _spectra(self, pcm, rng=None):
        x = torch.as_tensor(pcm, device=self.device).float() / 32768
        x = torch.cat((x[:, :1] * 0.03, x[:, 1:] - 0.97 * x[:, :-1]), 1)
        spec = torch.stft(x, 512, 160, 400, self.window, return_complex=True)
        power = (self.filters @ spec.abs().square()).transpose(1, 2).contiguous()
        peak = power.amax((1, 2), keepdim=True).clamp_min(1e-9)
        power = power / peak
        floor = power.quantile(0.15, dim=1, keepdim=True)
        energy = (power - floor).clamp_min(0).sum(2)
        energy = (energy - 0.012 * energy.amax(1, keepdim=True)).clamp_min(0).sqrt()
        cumulative = energy.cumsum(1)
        total = cumulative[:, -1:]
        left = (cumulative < total * 0.018).sum(1).float()
        right = (cumulative < total * 0.982).sum(1).float()
        center = (left + right) * 0.5
        span = (right - left + 12).clamp(28, 106)
        freq = self.freqs[None].expand(len(x), -1)
        if rng is not None:
            random_values = torch.as_tensor(
                rng.uniform(-1, 1, (len(x), 6)).astype(np.float32), device=self.device
            )
            center = center + random_values[:, 0] * 3.0
            span = span * (1 + random_values[:, 1] * 0.15)
            freq = freq + random_values[:, 2:3] * (1.0 + 1.8 * freq / 63)
            freq = freq + random_values[:, 3:4] * (math.pi * self.freqs / 63).sin()
            power = power + (10 ** (-5 + random_values[:, 4:5]))[:, :, None]
        positions = center[:, None] + span[:, None] * (self.times - 0.5)
        if rng is not None:
            positions += random_values[:, 5:6] * 3.5 * (math.pi * self.times).sin()
        positions = positions.clamp(0, power.shape[1] - 1)
        lo = positions.long()
        batch = torch.arange(len(x), device=self.device)[:, None]
        logmel = power.clamp_min(2e-7).log()
        aligned = torch.lerp(
            logmel[batch, lo], logmel[batch, (lo + 1).clamp_max(power.shape[1] - 1)],
            (positions - lo).unsqueeze(2)
        )
        if rng is not None:
            freq = freq.clamp(0, 63)
            low = freq.long()
            idx = low[:, None].expand(-1, 96, -1)
            aligned = torch.lerp(
                aligned.gather(2, idx), aligned.gather(2, (idx + 1).clamp_max(63)),
                (freq - low)[:, None]
            )
        return aligned

    def _descriptors(self, mel):
        static = mel @ self.cepstrum
        static = static - 0.78 * static.mean(1, keepdim=True)
        near = _shift(static, 2) - _shift(static, -2)
        far = _shift(static, 6) - _shift(static, -6)
        bend = _shift(static, 4) + _shift(static, -4) - 2 * static
        descriptors = [torch.cat((static, near[:, :, :26], far[:, :, :22],
                                  bend[:, :, :22]), 2)]
        for start in (0, 11, 22, 33, 44):
            patch = mel[:, :, start:start + 20] @ self.local_basis
            patch = patch - 0.65 * patch.mean(1, keepdim=True)
            descriptors.append(torch.cat(
                [_shift(patch, -6), _shift(patch, -2), patch,
                 _shift(patch, 2), _shift(patch, 6)], 2
            ))
        return descriptors

    def _encode(self, pcm, rng=None):
        mel = self._spectra(pcm, rng)
        descriptors = self._descriptors(mel)
        global_fv = self.models[0].encode(descriptors[0], (1, 3, 6))
        local = [
            model.encode(desc, (1, 4))
            for model, desc in zip(self.models[1:], descriptors[1:])
        ]
        envelope = mel.reshape(len(mel), 24, 4, 32, 2).mean((2, 4))
        envelope -= envelope.mean(1, keepdim=True) * 0.8
        return (global_fv.half(), (torch.cat(local, 1) / math.sqrt(5)).half(),
                _normalize(envelope.flatten(1)).half())

    def _kernel(self, features):
        similarities = [
            torch.mm(f, a.T, out_dtype=torch.float32)
            for f, a in zip(features, self.anchors)
        ]
        global_sim, local_sim, env_sim = similarities
        mixed = 0.49 * global_sim + 0.38 * local_sim + 0.13 * env_sim
        return (0.55 * (3.4 * (mixed - 1)).exp()
                + 0.21 * (2.7 * (global_sim - 1)).exp()
                + 0.19 * (3.8 * (local_sim - 1)).exp()
                + 0.05 * (5.0 * (env_sim - 1)).exp())

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._setup()
        rng = np.random.default_rng(seed)
        n = len(y_train)
        subset = rng.choice(n, min(4096, n), replace=False)
        samples = [[] for _ in self.models]
        for group in np.array_split(subset, math.ceil(len(subset) / 96)):
            desc = self._descriptors(self._spectra(X_train[group]))
            for buf, z in zip(samples, desc):
                buf.append(z[:, ::2].reshape(-1, z.shape[-1]).contiguous())
        for model, buf in zip(self.models, samples):
            model.fit(torch.cat(buf), rng)
            buf.clear()

        count = min(24576, n)
        chosen = rng.choice(n, count, replace=False)
        self.anchors = []
        for start in range(0, count, 128):
            group = chosen[start:start + 128]
            features = self._encode(X_train[group])
            if not self.anchors:
                self.anchors = [f.new_empty((count, f.shape[1])) for f in features]
            for a, f in zip(self.anchors, features):
                a[start:start + len(group)].copy_(f)

        labels = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        targets = torch.eye(35, device=self.device, dtype=torch.float64)[labels]
        gram = torch.empty((count, count), device=self.device, dtype=torch.float64)
        for start in range(0, count, 256):
            end = min(start + 256, count)
            gram[start:end] = 0.08 * self._kernel([a[start:end] for a in self.anchors])
        gram.diagonal().add_(0.004)
        rhs = gram.new_zeros((count, 35))
        for view in range(4):
            order = rng.permutation(n)
            for start in range(0, n, 512):
                group = order[start:start + 512]
                blocks = []
                for pos in range(0, len(group), 128):
                    ids = group[pos:pos + 128]
                    features = self._encode(X_train[ids], rng if view else None)
                    blocks.append(self._kernel(features))
                k = torch.cat(blocks).double()
                weight = 0.4 if view == 0 else 0.2
                gram.addmm_(k.T, k, alpha=weight)
                rhs.addmm_(k.T, targets[group], alpha=weight)
        factor = torch.linalg.cholesky(gram)
        self.coef = torch.cholesky_solve(rhs, factor).float().contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 8):
            pcm = X[start:start + 8]
            size = len(pcm)
            if size < 8:
                padded = np.zeros((8, 16000), dtype=np.int16)
                padded[:size] = pcm
                pcm = padded
            scores = self._kernel(self._encode(pcm)) @ self.coef
            result[start:start + size] = scores[:size].argmax(1).cpu().numpy()
        return result
