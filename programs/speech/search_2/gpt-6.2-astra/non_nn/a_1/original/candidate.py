import math
import time

import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _signed_root(x):
    return x.sign() * x.abs().sqrt()


class _Dictionary:
    def __init__(self, dimension, clusters):
        self.dimension = dimension
        self.clusters = clusters

    def _prepare(self):
        inv = self.var.reciprocal()
        self.linear = (self.mu * inv).T.contiguous()
        self.quad = (-0.5 * inv).T.contiguous()
        self.offset = self.pi.log() - 0.5 * (
            self.mu.square() * inv + self.var.log()
        ).sum(1)
        self.inv_scale = inv.sqrt()

    def posterior(self, z):
        score = z @ self.linear + z.square() @ self.quad
        return ((score + self.offset) * 0.84).softmax(-1)

    def project(self, x):
        return (x - self.mean) @ self.projection

    def fit(self, x, rng):
        self.mean = x.mean(0)
        x = x - self.mean
        scale = x.square().mean(0).clamp_min(1e-6).rsqrt()
        x.mul_(scale)
        values, vectors = torch.linalg.eigh(((x.T @ x) / len(x)).double())
        basis = vectors[:, -self.dimension:].float()
        basis = basis * values[-self.dimension:].float().clamp_min(0.025).rsqrt()
        self.projection = (scale[:, None] * basis).contiguous()
        z = (x @ basis).contiguous()
        del x
        self.mu = z[rng.choice(len(z), self.clusters, replace=False)].clone()
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((self.clusters,), 1.0 / self.clusters)
        for iteration in range(34):
            self._prepare()
            mass = torch.zeros_like(self.pi)
            first = torch.zeros_like(self.mu)
            second = torch.zeros_like(self.mu)
            for block in z.split(16384):
                p = self.posterior(block)
                mass += p.sum(0)
                first.addmm_(p.T, block)
                second.addmm_(p.T, block.square())
            count = mass.clamp_min(1)[:, None]
            self.mu = first / count
            self.var = (second / count - self.mu.square()).clamp(0.055, 16)
            if iteration < 5:
                self.var = 0.56 * self.var + 0.44
            sparse = mass < 8
            k = int(sparse.sum())
            if k:
                self.mu[sparse] = z[rng.choice(len(z), k, replace=False)]
                self.var[sparse] = 1
            self.pi = mass.clamp_min(8)
            self.pi /= self.pi.sum()
        self._prepare()


class Classifier:
    def _pool(self, length, bins):
        pos = (torch.arange(length, device=self.device) + 0.5) / length
        centers = torch.arange(bins, device=self.device) + 0.5
        w = (1 - (bins * pos - centers[:, None]).abs()).clamp_min(0)
        w /= w.sum(1, keepdim=True)
        return torch.cat([torch.full_like(w[:1], 1 / length), w])

    def _setup(self, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        d = self.device
        self.gen = torch.Generator(device=d).manual_seed(int(seed))
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.linspace(
            math.log1p(30 / 700), math.log1p(7900 / 700), 66, device=d
        ).expm1()
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[:, None] - edges[:-1]) / edges.diff()
        filters = torch.minimum(slopes[:, :-1], 1 - slopes[:, 1:]).clamp_min(0)
        self.filters = filters / filters.sum(0).clamp_min(1)
        bins = torch.arange(64, device=d, dtype=torch.float32)
        self.dct = torch.cos((bins[:, None] + 0.5) * bins[None, :40] * (math.pi / 64))
        self.dct *= math.sqrt(2 / 64)
        self.dct[:, 0] /= math.sqrt(2)
        self.samples = torch.arange(16000, device=d, dtype=torch.float32)
        self.place = torch.linspace(-0.5, 0.5, 96, device=d)
        self.t = torch.arange(96, device=d)
        self.patch_time = (
            self.t[::2, None] + torch.tensor([-7, -3, 0, 3, 7], device=d)
        ).clamp(0, 95)
        self.full_pool = self._pool(96, 6)
        self.patch_pool = self._pool(48, 6)
        self.band_axis = torch.linspace(-1, 1, 64, device=d)

    def _random(self, n, amplitude):
        return (torch.rand(n, 1, device=self.device, generator=self.gen) * 2 - 1) * amplitude

    def _spectra(self, X, augment, view):
        x = torch.as_tensor(X, device=self.device).float() / 32768
        n = len(x)
        if augment or view:
            rate = self._random(n, 0.16).exp() if augment else math.exp(0.071 * view)
            pos = (self.samples * rate).expand(n, -1)
            left = pos.long().clamp_max(15999)
            x = torch.lerp(x.gather(1, left), x.gather(1, (left + 1).clamp_max(15999)), pos.frac())
            x *= pos < 16000
        x = torch.cat([x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]], 1)
        spec = torch.stft(
            x, 512, 160, 400, self.window, center=True,
            pad_mode="constant", return_complex=True
        )
        energy = spec.abs().square().transpose(1, 2).contiguous() @ self.filters
        energy = (energy / energy.amax((1, 2), keepdim=True).clamp_min(1e-9) + 1e-7).log()
        floor = energy.kthvalue(15, dim=1, keepdim=True).values
        contrast = (energy - floor - 1.4).clamp(0, 12).mean(2)
        activity = (contrast - 0.15 * contrast.amax(1, keepdim=True)).clamp_min(0)
        cum = activity.cumsum(1)
        total = cum[:, -1:]
        start = (cum < 0.022 * total).sum(1, keepdim=True).float()
        end = (cum < 0.978 * total).sum(1, keepdim=True).float()
        mid = torch.where(total > 0.01, 0.5 * (start + end), 50.0)
        width = 0.9 * (end - start + 16).clamp(42, 106) + 10
        if augment:
            mid += self._random(n, 3.2)
            width *= 1 + self._random(n, 0.12)
            bend = self._random(n, 0.055)
            time_axis = self.place + bend * (1 - 4 * self.place.square())
        else:
            mid = mid + 0.7 * view
            width = width * (1 + 0.03 * view)
            time_axis = self.place
        pos = (mid + width * time_axis).clamp(0, 100)
        index = pos.long().unsqueeze(-1).expand(-1, -1, 64)
        energy = torch.lerp(energy.gather(1, index),
                            energy.gather(1, (index + 1).clamp_max(100)),
                            pos.frac().unsqueeze(-1))
        if augment:
            energy += (self._random(n, 1.25) * self.band_axis)[:, None]
        return energy

    def _descriptors(self, X, augment=False, view=0):
        energy = self._spectra(X, augment, view)
        cep = energy @ self.dct
        cep -= 0.78 * cep.mean(1, keepdim=True)
        parts = [cep]
        for spacing, dim in ((2, 32), (6, 24), (13, 20)):
            left = cep[:, (self.t - spacing).clamp_min(0), :dim]
            right = cep[:, (self.t + spacing).clamp_max(95), :dim]
            parts.extend([right - left, right + left - 2 * cep[:, :, :dim]])
        band = energy - 0.40 * energy.mean(1, keepdim=True)
        patch = band[:, self.patch_time].unfold(-1, 15, 7)
        patch = patch.permute(0, 1, 3, 2, 4).reshape(len(X), 48, 8, 75)
        return torch.cat(parts, -1), patch

    def _learn(self, X, rng):
        selected = rng.choice(len(X), min(4608, len(X)), replace=False)
        full, local = [], []
        for i in range(0, len(selected), 64):
            a, b = self._descriptors(X[selected[i:i + 64]])
            a = a.flatten(0, 1)
            b = b.flatten(0, 2)
            full.append(a[rng.choice(len(a), len(a) // 2, replace=False)])
            local.append(b[rng.choice(len(b), len(b) // 7, replace=False)])
        self.full = _Dictionary(40, 72)
        self.local = _Dictionary(26, 96)
        self.full.fit(torch.cat(full), rng)
        del full
        self.local.fit(torch.cat(local), rng)

    def _features(self, X, augment=False, view=0):
        a, b = self._descriptors(X, augment, view)
        m = self.full
        z = m.project(a)
        p = m.posterior(z)
        weights = (self.full_pool[None, :, :, None] * p[:, None]).transpose(-1, -2)
        mass = weights.sum(-1, keepdim=True)
        first = weights @ z[:, None]
        second = weights @ z.square()[:, None]
        r = first - mass * m.mu
        v = (second - m.mu * (first + r)) / m.var - mass
        stats = torch.cat([r * m.inv_scale, 0.70710678 * v, 2 * mass], -1)
        stats *= m.pi.rsqrt()[:, None]
        full = _unit(_signed_root(stats.flatten(2))).flatten(1)

        m = self.local
        z = m.project(b)
        p = m.posterior(z)
        coords = z[..., -5:]
        stats = torch.cat([p.unsqueeze(-1), p.unsqueeze(-1) * coords.unsqueeze(-2)], -1)
        stats = self.patch_pool @ stats.reshape(len(a), 48, -1)
        stats = stats.reshape(len(a), 7, 8, m.clusters, 6)
        mass = stats[..., :1]
        r = (stats[..., 1:] - mass * m.mu[:, -5:]) * m.inv_scale[:, -5:]
        stats = torch.cat([2 * mass, r], -1) * m.pi.rsqrt()[:, None]
        local = _unit(_signed_root(stats.flatten(3))).flatten(1)
        return torch.cat([_unit(full) * math.sqrt(0.58), _unit(local) * math.sqrt(0.42)], 1)

    def _kernel(self, f):
        sim = (f.half() @ self.anchors.T).float().clamp(-1, 1)
        return (4.5 * (sim - 1)).exp() + 0.32 * sim.square() + 0.12 * sim.pow(4)

    def _design(self, f):
        sketch = (f[:, self.permutation] * self.sign).reshape(len(f), -1, self.width).sum(1)
        return torch.cat([self._kernel(f), 0.72 * sketch], 1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        self._setup(seed)
        rng = np.random.default_rng(seed)
        self._learn(X_train, rng)
        n = len(X_train)
        count = min(20480, n)
        selected = rng.choice(n, count, replace=False)
        for i in range(0, count, 64):
            f = self._features(X_train[selected[i:i + 64]])
            if i == 0:
                self.anchors = torch.empty(count, f.size(1), device=self.device, dtype=torch.float16)
            self.anchors[i:i + len(f)] = f
        dim = self.anchors.size(1)
        self.width = 6144
        used = dim // self.width * self.width
        self.permutation = torch.as_tensor(rng.permutation(dim)[:used], device=self.device)
        self.sign = torch.as_tensor(
            2 * rng.integers(0, 2, used, dtype=np.int8) - 1, device=self.device
        ).float()
        size = count + self.width
        gram = torch.zeros(size, size, device=self.device, dtype=torch.float64)
        rhs = gram.new_zeros(size, 35)
        for i in range(0, count, 192):
            block = self.anchors[i:i + 192]
            gram[i:i + len(block), :count] = 0.24 * self._kernel(block)
        gram.diagonal()[:count].add_(0.04)
        gram.diagonal()[count:].add_(0.24)
        target = torch.eye(35, device=self.device, dtype=torch.float64)[
            torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        ]
        order = np.arange(n)
        for epoch in range(5):
            rng.shuffle(order)
            epoch_start = time.monotonic()
            for i in range(0, n, 512):
                indices = order[i:i + 512]
                blocks = []
                for j in range(0, len(indices), 64):
                    f = self._features(X_train[indices[j:j + 64]], augment=epoch > 0)
                    blocks.append(self._design(f))
                design = torch.cat(blocks).double()
                weight = 1.0 if epoch == 0 else 0.63
                gram.addmm_(design.T, design, alpha=weight)
                rhs.addmm_(design.T, target[indices], alpha=weight)
                if epoch and i % 4096 == 0:
                    torch.cuda.synchronize()
                    if time.monotonic() - started > 3960:
                        break
            torch.cuda.synchronize()
            now = time.monotonic()
            if now - started + (now - epoch_start) * 1.10 > 3970:
                break
        factor = torch.linalg.cholesky(gram)
        del gram
        self.coef = torch.cholesky_solve(rhs, factor).float().contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        out = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 8):
            n = min(8, len(X) - i)
            block = X[i:i + n]
            if n != 8:
                padded = np.zeros((8, 16000), dtype=np.int16)
                padded[:n] = block
                block = padded
            design = self._design(self._features(block)) * 0.46
            for view in (-1, 1):
                design.add_(self._design(self._features(block, view=view)), alpha=0.27)
            out[i:i + n] = (design @ self.coef)[:n].argmax(1).cpu().numpy()
        return out
