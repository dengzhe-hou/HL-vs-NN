import math
import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _interpolate(x, positions):
    positions = positions.clamp(0, x.shape[-1] - 1)
    left = positions.long()
    weight = (positions - left)[:, None, :]
    left = left[:, None, :].expand(-1, x.shape[1], -1)
    return torch.lerp(
        x.gather(2, left),
        x.gather(2, (left + 1).clamp_max(x.shape[2] - 1)),
        weight,
    )


def _shift(x, offset):
    if offset > 0:
        return torch.cat((x[:, :, offset:], x[:, :, -1:].expand(-1, -1, offset)), 2)
    return torch.cat((x[:, :, :1].expand(-1, -1, -offset), x[:, :, :offset]), 2)


class _Fisher:
    def __init__(self, components, dimensions):
        self.components = components
        self.dimensions = dimensions

    def whiten(self, x):
        return (x - self.center) @ self.transform

    def posterior(self, z):
        return (z @ self.linear + z.square() @ self.quadratic + self.bias).softmax(-1)

    def update_constants(self):
        precision = self.var.reciprocal()
        self.linear = (self.mu * precision).T.contiguous()
        self.quadratic = (-0.5 * precision).T.contiguous()
        self.bias = self.pi.log() - 0.5 * (
            self.mu.square() * precision + self.var.log()
        ).sum(1)

    def fit(self, x, rng):
        x = x.reshape(-1, x.shape[-1])
        self.center = x.mean(0)
        x = x - self.center
        scale = x.square().mean(0).clamp_min(1e-5).rsqrt()
        x = x * scale
        eigenvalues, eigenvectors = torch.linalg.eigh(x.T @ x / len(x))
        projection = (
            eigenvectors[:, -self.dimensions:]
            * eigenvalues[-self.dimensions:].clamp_min(0.015).rsqrt()
        ).contiguous()
        self.transform = scale[:, None] * projection
        z = x @ projection
        del x
        self.mu = z[rng.choice(len(z), self.components, replace=False)].clone()
        self.pi = z.new_full((self.components,), 1.0 / self.components)
        self.var = torch.ones_like(self.mu)
        for _ in range(32):
            self.update_constants()
            count = torch.zeros_like(self.pi)
            first = torch.zeros_like(self.mu)
            second = torch.zeros_like(self.mu)
            for part in z.split(32768):
                p = self.posterior(part)
                count += p.sum(0)
                first.addmm_(p.T, part)
                second.addmm_(p.T, part.square())
            count.clamp_min_(0.01)
            self.mu = first / count[:, None]
            self.var = (second / count[:, None] - self.mu.square()).clamp_min_(0.035)
            self.pi = count / count.sum()
        self.update_constants()
        self.first_scale = (self.var * self.pi[:, None]).rsqrt()
        self.second_scale = (2 * self.pi[:, None]).rsqrt()

    def encode(self, x):
        z = self.whiten(x)
        p = self.posterior(z)
        parts = []
        for bins in (1, 2, 4):
            width = z.shape[1] // bins
            a = z.reshape(-1, width, self.dimensions)
            b = p.reshape(-1, width, self.components).transpose(1, 2)
            n = b.sum(-1, keepdim=True)
            s = b @ a
            t = b @ a.square()
            f = (s - n * self.mu) * self.first_scale
            g = ((t - 2 * self.mu * s + n * self.mu.square()) / self.var - n)
            v = torch.cat((f, g * self.second_scale), -1).flatten(1)
            v = _unit(v.sign() * v.abs().sqrt())
            parts.append(v.reshape(len(x), -1) / math.sqrt(3 * bins))
        return torch.cat(parts, 1)


class Classifier:
    def _setup(self):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.device = torch.device("cuda")
        d = self.device
        self.win = torch.hann_window(400, device=d)
        self.time_axis = torch.linspace(0, 1, 96, device=d)
        self.mel_axis = torch.arange(64, device=d, dtype=torch.float32)
        edges = 700 * torch.expm1(torch.linspace(0, math.log1p(8000 / 700), 66, device=d))
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.bank = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        self.dct = (
            torch.cos(math.pi / 64 * self.mel_axis[:30, None] * (self.mel_axis[None] + 0.5))
            * math.sqrt(2 / 64)
        )
        self.dct[0] /= math.sqrt(2)

    def _spectra(self, X, rng=None):
        x = torch.as_tensor(np.ascontiguousarray(X), device=self.device).float() / 32768
        x = torch.cat((x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]), 1)
        power = torch.stft(x, 512, 160, 400, self.win, return_complex=True).abs().square()
        mel = self.bank @ power
        energy = mel.sum(1)
        floor = energy.quantile(0.15, dim=1, keepdim=True)
        peak = energy.amax(1, keepdim=True)
        mass = (energy - floor - peak * 0.001).clamp_min(0).sqrt()
        cdf = mass.cumsum(1)
        total = cdf[:, -1:]
        left = (cdf < total * 0.018).sum(1).float() - 5
        right = (cdf < total * 0.982).sum(1).float() + 5
        center = (left + right) * 0.5
        center = torch.where(total[:, 0] > 0, center, 50.0)
        width = (right - left).clamp(28, 108)
        mel = (mel / mel.amax((1, 2), keepdim=True).clamp_min(1e-10) + 1e-6).log()
        axis = self.time_axis[None, :]
        if rng is not None:
            draws = torch.as_tensor(
                rng.uniform(-1, 1, size=(len(X), 5)).astype(np.float32), device=self.device
            )
            center += draws[:, 0] * 2
            width *= 1 + 0.12 * draws[:, 1]
            axis = axis + draws[:, 2:3] * 0.055 * torch.sin(math.pi * axis)
            freq = self.mel_axis[None, :]
            freq = freq + draws[:, 3:4] * 2.2 * (1 - torch.exp(-freq / 12))
            mel = _interpolate(mel.transpose(1, 2), freq).transpose(1, 2)
            mel = mel + draws[:, 4:5, None] * (self.mel_axis[None, :, None] / 32 - 1)
        aligned = _interpolate(mel, center[:, None] + (axis - 0.5) * width[:, None])
        return aligned

    def _descriptors(self, mel):
        c = self.dct @ mel
        c = c - 0.8 * c.mean(2, keepdim=True)
        v = (_shift(c, 2) - _shift(c, -2)) * 0.25
        acc = (_shift(v, 2) - _shift(v, -2)) * 0.25
        short = torch.cat((c, v, acc), 1)
        c = c[:, :18]
        long = torch.cat(
            (c, _shift(c, -8), _shift(c, -4), _shift(c, 4), _shift(c, 8)), 1
        )
        return short.transpose(1, 2).contiguous(), long.transpose(1, 2).contiguous()

    def _template(self, mel):
        m = mel.reshape(len(mel), 32, 2, 24, 4).mean((2, 4))
        m = m - 0.65 * m.mean(2, keepdim=True)
        m = m - m.mean((1, 2), keepdim=True)
        diff = m[:, :, 2:] - m[:, :, :-2]
        return torch.cat(
            (_unit(m.flatten(1)) * math.sqrt(0.75),
             _unit(diff.flatten(1)) * 0.5), 1
        )

    def _encode(self, X, rng=None):
        mel = self._spectra(X, rng)
        a, b = self._descriptors(mel)
        return (
            self.short.encode(a).half(),
            self.long.encode(b).half(),
            self._template(mel).half(),
        )

    def _kernel(self, features):
        a, b, c = (
            (f @ ref.T).float().clamp_(-1, 1)
            for f, ref in zip(features, self.references)
        )
        similarity = 0.44 * a + 0.38 * b + 0.18 * c
        return (
            0.54 * torch.exp(3.5 * (similarity - 1))
            + 0.22 * torch.exp(2.2 * (b - 1))
            + 0.14 * torch.exp(2.2 * (a - 1))
            + 0.10 * torch.exp(5.0 * (c - 1))
        )

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._setup()
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(y_train))
        examples = [[], []]
        for idx in np.array_split(order[:min(4608, len(order))],
                                  max(1, math.ceil(min(4608, len(order)) / 96))):
            descriptors = self._descriptors(self._spectra(X_train[idx]))
            for rows, feature in zip(examples, descriptors):
                rows.append(feature[:, ::2].contiguous())
        self.short = _Fisher(64, 32)
        self.long = _Fisher(48, 36)
        for model, rows in zip((self.short, self.long), examples):
            model.fit(torch.cat(rows), rng)
            rows.clear()

        nref = min(16384, len(order))
        self.references = []
        for i in range(0, nref, 96):
            idx = order[i:min(nref, i + 96)]
            features = self._encode(X_train[idx])
            if not self.references:
                self.references = [f.new_empty(nref, f.shape[1]) for f in features]
            for ref, f in zip(self.references, features):
                ref[i:i + len(idx)].copy_(f)

        labels = torch.as_tensor(np.asarray(y_train, dtype=np.int64), device=self.device)
        targets = torch.eye(35, device=self.device)[labels].double()
        gram = torch.zeros(nref, nref, device=self.device, dtype=torch.float64)
        rhs = gram.new_zeros(nref, 35)
        ridge = 0.13
        for i in range(0, nref, 256):
            k = self._kernel(tuple(r[i:i + 256] for r in self.references))
            gram[i:i + len(k)].copy_(k * ridge)
        gram.diagonal().add_(0.015)
        for epoch, weight in enumerate((1.0, 0.55, 0.55)):
            sequence = order if epoch == 0 else rng.permutation(len(order))
            for i in range(0, len(sequence), 192):
                idx = sequence[i:i + 192]
                if epoch == 0 and i + len(idx) <= nref:
                    features = tuple(r[i:i + len(idx)] for r in self.references)
                else:
                    features = self._encode(X_train[idx], rng if epoch else None)
                k = self._kernel(features).double()
                gram.addmm_(k.T, k, alpha=weight)
                rhs.addmm_(k.T, targets[idx], alpha=weight)
        self.coef = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram)).float()
        return self

    @torch.inference_mode()
    def predict(self, X):
        output = np.empty(len(X), dtype=np.int64)
        block = 8
        for i in range(0, len(X), block):
            samples = X[i:i + block]
            size = len(samples)
            if size < block:
                samples = np.concatenate((samples, np.repeat(samples[-1:], block - size, axis=0)))
            scores = self._kernel(self._encode(samples)) @ self.coef
            output[i:i + size] = scores[:size].argmax(1).cpu().numpy()
        return output
