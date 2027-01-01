import math

import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _root(x):
    return x.sign() * x.abs().sqrt()


class _Dictionary:
    def __init__(self, dimensions, components):
        self.dimensions = dimensions
        self.components = components

    def _prepare(self):
        precision = self.var.reciprocal()
        self.linear = (self.mu * precision).T.contiguous()
        self.quadratic = (-0.5 * precision).T.contiguous()
        self.offset = self.prior.log() - 0.5 * (
            self.mu.square() * precision + self.var.log()
        ).sum(1)
        self.inv_std = self.var.rsqrt()
        self.inv_prior = self.prior.rsqrt()

    def project(self, x):
        return (x - self.mean) @ self.projection

    def posterior(self, z):
        score = z @ self.linear + z.square() @ self.quadratic
        return ((score + self.offset) * 0.82).softmax(-1)

    def fit(self, x, rng):
        self.mean = x.mean(0)
        x.sub_(self.mean)
        scale = x.square().mean(0).clamp_min(1e-6).rsqrt()
        x.mul_(scale)
        values, vectors = torch.linalg.eigh((x.T @ x).double() / len(x))
        basis = (
            vectors[:, -self.dimensions:].float()
            * values[-self.dimensions:].float().clamp_min(0.03).rsqrt()
        )
        self.projection = (scale[:, None] * basis).contiguous()
        z = (x @ basis).contiguous()
        del x
        k = self.components
        self.mu = z[rng.choice(len(z), k, replace=len(z) < k)].clone()
        self.var = torch.ones_like(self.mu)
        self.prior = z.new_full((k,), 1 / k)
        for iteration in range(32):
            self._prepare()
            mass = torch.zeros_like(self.prior)
            first = torch.zeros_like(self.mu)
            second = torch.zeros_like(self.mu)
            for block in z.split(16384):
                p = self.posterior(block)
                mass += p.sum(0)
                first.addmm_(p.T, block)
                second.addmm_(p.T, block.square())
            count = mass.clamp_min(1)[:, None]
            self.mu = first / count
            self.var = (second / count - self.mu.square()).clamp(0.055, 15)
            if iteration < 5:
                self.var = 0.55 * self.var + 0.45
            sparse = mass < 8
            missing = int(sparse.sum().item())
            if missing:
                self.mu[sparse] = z[rng.choice(len(z), missing)]
                self.var[sparse] = 1
            self.prior = mass.clamp_min(8)
            self.prior /= self.prior.sum()
        self._prepare()


class Classifier:
    def _pool(self, length, bins, global_bin=True):
        t = (torch.arange(length, device=self.device) + 0.5) / length
        centers = torch.arange(bins, device=self.device) + 0.5
        w = (1 - (t[None] * bins - centers[:, None]).abs()).clamp_min(0)
        w /= w.sum(1, keepdim=True)
        if global_bin:
            w = torch.cat([torch.full_like(w[:1], 1 / length), w])
        return w

    def _setup(self, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        d = self.device
        self.generator = torch.Generator(device=d).manual_seed(int(seed))
        self.win = torch.hann_window(400, device=d)
        edges = 700 * torch.linspace(
            math.log1p(35 / 700), math.log1p(7900 / 700), 66, device=d
        ).expm1()
        hz = torch.arange(257, device=d) * 31.25
        ramps = (hz[:, None] - edges[:-1]) / edges.diff()
        filters = torch.minimum(ramps[:, :-1], 1 - ramps[:, 1:]).clamp_min(0)
        self.filters = filters / filters.sum(0).clamp_min(1)
        self.bins = torch.arange(64, device=d, dtype=torch.float32)
        self.dct = torch.cos(
            (self.bins[:, None] + 0.5) * self.bins[None, :40] * (math.pi / 64)
        ) * math.sqrt(2 / 64)
        self.dct[:, 0] /= math.sqrt(2)
        self.samples = torch.arange(16000, device=d, dtype=torch.float32)
        self.place = torch.linspace(-0.5, 0.5, 96, device=d)
        self.t = torch.arange(96, device=d)
        self.patch_time = (
            self.t[::2, None] + torch.tensor([-6, -3, 0, 3, 6], device=d)
        ).clamp(0, 95)
        self.full_pool = self._pool(96, 5)
        self.local_pool = self._pool(48, 6)
        self.shape_pool = self._pool(96, 20, False)
        self.tilt = torch.linspace(-1, 1, 64, device=d)
        self.warp_profile = (self.bins * (math.pi / 63)).sin()

    def _uniform(self, n, lo, hi):
        return torch.rand(
            (n, 1), device=self.device, generator=self.generator
        ) * (hi - lo) + lo

    def _spectra(self, X, mode):
        x = torch.as_tensor(X, device=self.device).float() / 32768
        n = len(x)
        if mode != 0:
            if mode == 1:
                rate = self._uniform(n, 0.85, 1.17)
            else:
                rate = 0.947 if mode == 2 else 1.056
            pos = self.samples[None] * rate
            pos = pos.expand(n, -1)
            left = pos.long().clamp_max(15999)
            x = torch.lerp(
                x.gather(1, left), x.gather(1, (left + 1).clamp_max(15999)), pos.frac()
            ) * (pos < 16000)
        x = torch.cat([x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]], 1)
        spec = torch.stft(
            x, 512, 160, 400, self.win, center=True,
            pad_mode="constant", return_complex=True
        )
        energy = spec.abs().square().transpose(1, 2).contiguous() @ self.filters
        peak = energy.amax((1, 2), keepdim=True).clamp_min(1e-9)
        energy = (energy / peak + 1e-7).log()
        floor = energy.kthvalue(15, dim=1, keepdim=True).values
        contrast = (energy - floor - 1.4).clamp(0, 12).mean(2)
        activity = (contrast - 0.16 * contrast.amax(1, keepdim=True)).clamp_min(0)
        cumul = activity.cumsum(1)
        total = cumul[:, -1:]
        start = (cumul < 0.025 * total).sum(1, keepdim=True).float()
        end = (cumul < 0.975 * total).sum(1, keepdim=True).float()
        center = torch.where(total > 0.01, 0.5 * (start + end), 50.0)
        width = 0.89 * (end - start + 16).clamp(43, 106) + 11
        if mode == 1:
            center += self._uniform(n, -3.0, 3.0)
            width *= self._uniform(n, 0.87, 1.14)
        elif mode == 2:
            width *= 0.95
        elif mode == 3:
            width *= 1.05
        pos = (center + width * self.place).clamp(0, 100)
        left = pos.long()[:, :, None].expand(-1, -1, 64)
        energy = torch.lerp(
            energy.gather(1, left), energy.gather(1, (left + 1).clamp_max(100)),
            pos.frac()[:, :, None]
        )
        if mode == 1:
            freq = (self.bins + self._uniform(n, -1.6, 1.6) * self.warp_profile).clamp(0, 63)
            idx = freq.long()[:, None].expand(-1, 96, -1)
            energy = torch.lerp(
                energy.gather(2, idx), energy.gather(2, (idx + 1).clamp_max(63)),
                freq.frac()[:, None]
            )
            energy += (self._uniform(n, -1.3, 1.3) * self.tilt)[:, None]
        return energy

    def _descriptors(self, X, mode):
        energy = self._spectra(X, mode)
        cep = energy @ self.dct
        cep -= 0.78 * cep.mean(1, keepdim=True)
        parts = [cep]
        for spacing, dims in ((2, 32), (6, 24), (12, 16)):
            left = cep[:, (self.t - spacing).clamp_min(0), :dims]
            right = cep[:, (self.t + spacing).clamp_max(95), :dims]
            parts.extend([right - left, left + right - 2 * cep[:, :, :dims]])
        band = energy - 0.40 * energy.mean(1, keepdim=True)
        patch = band[:, self.patch_time].unfold(-1, 15, 7)
        patch = patch.permute(0, 1, 3, 2, 4).contiguous().flatten(-2)
        return torch.cat(parts, -1), patch, energy

    def _learn(self, X, rng):
        indices = rng.choice(len(X), min(4400, len(X)), replace=False)
        full, patches = [], []
        for i in range(0, len(indices), 64):
            a, b, _ = self._descriptors(X[indices[i:i + 64]], 0)
            for source, dest, stride in ((a, full, 2), (b, patches, 7)):
                flat = source.reshape(-1, source.size(-1))
                dest.append(flat[rng.choice(len(flat), len(flat) // stride, replace=False)])
        self.full = _Dictionary(40, 64)
        self.local = _Dictionary(24, 96)
        self.full.fit(torch.cat(full), rng)
        self.local.fit(torch.cat(patches), rng)

    def _features(self, X, mode=0):
        a, b, energy = self._descriptors(X, mode)
        n = len(a)
        m = self.full
        z = m.project(a)
        p = m.posterior(z)
        w = (self.full_pool[None, :, :, None] * p[:, None]).transpose(-1, -2)
        mass = w.sum(-1, keepdim=True)
        first = w @ z[:, None]
        second = w @ z.square()[:, None]
        residual = (first - mass * m.mu) * m.inv_std
        curvature = (second - 2 * first * m.mu + mass * m.mu.square()) / m.var - mass
        fv = torch.cat([residual, curvature * 0.70710678, 2 * mass], -1)
        fv = _unit(_root((fv * m.inv_prior[:, None]).flatten(2))).flatten(1)
        m = self.local
        z = m.project(b)
        p = m.posterior(z)
        coords = z[..., -4:]
        stats = torch.cat([p[..., None], p[..., None] * coords[..., None, :]], -1)
        stats = (self.local_pool @ stats.reshape(n, 48, -1)).reshape(n, 7, 8, 96, 5)
        mass = stats[..., :1]
        residual = (stats[..., 1:] - mass * m.mu[:, -4:]) * m.inv_std[:, -4:]
        stats = torch.cat([2 * mass, residual], -1) * m.inv_prior[:, None]
        patches = _unit(_root(stats.flatten(3))).flatten(1)

        shape = self.shape_pool @ energy
        bands = shape.reshape(n, 20, 32, 2).mean(-1)
        bands = bands - bands.mean(1, keepdim=True)
        envelope = bands.mean(2, keepdim=True)
        bands = bands - 0.65 * envelope
        slope = bands[:, 2:] - bands[:, :-2]
        shape = torch.cat([
            _unit(bands.flatten(1)), 0.8 * _unit(slope.flatten(1)),
            0.35 * _unit(envelope.flatten(1))
        ], 1)
        return _unit(fv), _unit(patches), _unit(shape)

    def _kernel(self, features):
        full, local, shape = [
            (f.half() @ a.T).float().clamp(-1, 1)
            for f, a in zip(features, self.anchors)
        ]
        sim = 0.54 * full + 0.39 * local + 0.07 * shape
        return (
            (3.8 * (sim - 1)).exp() + 0.24 * sim.square()
            + 0.18 * (4.2 * (local - 1)).exp()
            + 0.13 * (3.2 * (full - 1)).exp()
            + 0.045 * (4.5 * (shape - 1)).exp()
        )

    def _design(self, features):
        kernel = self._kernel(features)
        combined = torch.cat([
            features[0].float() * math.sqrt(0.56),
            features[1].float() * math.sqrt(0.40),
            features[2].float() * 0.20
        ], 1)
        sketch = (combined[:, self.indices] * self.signs).reshape(
            len(combined), -1, self.width
        ).sum(1)
        return torch.cat([kernel, 0.72 * sketch], 1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._setup(seed)
        rng = np.random.default_rng(seed)
        y = np.asarray(y_train, dtype=np.int64)
        self._learn(X_train, rng)
        count = min(20480, len(y))
        sampling = np.bincount(y, minlength=35)[y].astype(np.float64) ** -0.35
        selected = rng.choice(len(y), count, replace=False, p=sampling / sampling.sum())
        blocks = []
        for i in range(0, count, 64):
            features = self._features(X_train[selected[i:i + 64]])
            if i == 0:
                self.anchors = [
                    torch.empty((count, f.size(1)), device=self.device, dtype=torch.float16)
                    for f in features
                ]
            for a, f in zip(self.anchors, features):
                a[i:i + len(f)].copy_(f)
        dim = sum(a.size(1) for a in self.anchors)
        self.width = 5120
        used = dim // self.width * self.width
        self.indices = torch.as_tensor(rng.permutation(dim)[:used], device=self.device)
        self.signs = torch.as_tensor(
            2 * rng.integers(0, 2, size=used, dtype=np.int8) - 1, device=self.device
        ).float()
        size = count + self.width
        gram = torch.zeros((size, size), device=self.device, dtype=torch.float64)
        rhs = gram.new_zeros((size, 35))
        for i in range(0, count, 256):
            k = self._kernel([a[i:i + 256] for a in self.anchors])
            gram[i:i + len(k), :count].copy_(k * 0.31)
        gram.diagonal()[:count].add_(0.055)
        gram.diagonal()[count:].add_(0.31)
        labels = torch.eye(35, device=self.device, dtype=torch.float64)[
            torch.as_tensor(y, device=self.device)
        ]
        order = np.arange(len(y))
        for epoch, weight in enumerate((1.0, 0.72, 0.72, 0.72)):
            rng.shuffle(order)
            for i in range(0, len(order), 512):
                indices = order[i:i + 512]
                blocks.clear()
                for j in range(0, len(indices), 64):
                    features = self._features(X_train[indices[j:j + 64]], int(epoch > 0))
                    blocks.append(self._design(features))
                design = torch.cat(blocks).double()
                gram.addmm_(design.T, design, alpha=weight)
                rhs.addmm_(design.T, labels[indices], alpha=weight)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.coef = torch.cholesky_solve(rhs, factor).float().contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 8):
            block = X[i:i + 8]
            n = len(block)
            if n < 8:
                padded = np.zeros((8, 16000), dtype=np.int16)
                padded[:n] = block
                block = padded
            views = [self._features(block, mode) for mode in (0, 2, 3)]
            design = self._design([torch.cat(parts) for parts in zip(*views)])
            scores = (design @ self.coef).reshape(3, 8, 35)
            pooled = scores[0] + 0.60 * (scores[1] + scores[2])
            result[i:i + n] = pooled[:n].argmax(1).cpu().numpy()
        return result
