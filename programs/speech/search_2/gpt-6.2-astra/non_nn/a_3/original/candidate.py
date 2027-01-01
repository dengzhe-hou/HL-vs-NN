import math

import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _signed_root(x):
    return x.sign() * x.abs().sqrt()


class _Dictionary:
    def __init__(self, dimensions, components):
        self.dimensions = dimensions
        self.components = components

    def _prepare(self):
        inv = self.var.reciprocal()
        self.linear = (self.mu * inv).T.contiguous()
        self.quadratic = (-0.5 * inv).T.contiguous()
        self.offset = self.pi.log() - 0.5 * (
            self.mu.square() * inv + self.var.log()
        ).sum(1)
        self.inv_std = inv.sqrt()
        self.inv_prior = self.pi.rsqrt()[:, None]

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
        cov = (x.T @ x) / len(x)
        values, vectors = torch.linalg.eigh(cov.double())
        basis = vectors[:, -self.dimensions:].float()
        basis *= values[-self.dimensions:].float().clamp_min(0.03).rsqrt()
        self.projection = (scale[:, None] * basis).contiguous()
        z = (x @ basis).contiguous()
        self.mu = z[rng.choice(len(z), self.components, replace=False)].clone()
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((self.components,), 1 / self.components)
        for step in range(32):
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
            self.var = (second / count - self.mu.square()).clamp_(0.055, 18)
            if step < 5:
                self.var.mul_(0.55).add_(0.45)
            weak = mass < 8
            k = int(weak.sum())
            if k:
                self.mu[weak] = z[rng.choice(len(z), k, replace=False)]
                self.var[weak] = 1
            self.pi = mass.clamp_min(8)
            self.pi /= self.pi.sum()
        self._prepare()


class Classifier:
    def _pool(self, length, bins, global_bin=True):
        position = (torch.arange(length, device=self.device) + 0.5) / length
        center = torch.arange(bins, device=self.device) + 0.5
        w = (1 - (position[None] * bins - center[:, None]).abs()).clamp_min(0)
        w /= w.sum(1, keepdim=True)
        if global_bin:
            w = torch.cat((torch.full_like(w[:1], 1 / length), w))
        return w

    def _setup(self, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        d = self.device
        self.generator = torch.Generator(device=d).manual_seed(int(seed))
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.linspace(
            math.log1p(35 / 700), math.log1p(7900 / 700), 66, device=d
        ).expm1()
        hz = torch.arange(257, device=d) * 31.25
        ramp = (hz[:, None] - edges[:-1]) / edges.diff()
        filt = torch.minimum(ramp[:, :-1], 1 - ramp[:, 1:]).clamp_min(0)
        self.filters = (filt / filt.sum(0).clamp_min(1)).contiguous()
        self.freq = torch.arange(64, device=d, dtype=torch.float32)
        self.dct = torch.cos(
            (self.freq[:, None] + 0.5) * self.freq[None, :40] * (math.pi / 64)
        ) * math.sqrt(2 / 64)
        self.dct[:, 0] /= math.sqrt(2)
        self.samples = torch.arange(16000, device=d, dtype=torch.float32)
        self.t = torch.arange(96, device=d)
        self.phase = self.t.float() / 95 - 0.5
        self.patch_times = (
            self.t[::2, None] + torch.tensor([-6, -3, 0, 3, 6], device=d)
        ).clamp(0, 95)
        self.shifts = {
            s: ((self.t - s).clamp_min(0), (self.t + s).clamp_max(95))
            for s in (2, 4, 6, 8, 12)
        }
        self.full_pool = self._pool(96, 5)
        self.local_pool = self._pool(48, 6)
        self.detail_pool = self._pool(96, 14, False)

    def _uniform(self, n, lo, hi):
        return torch.rand(
            (n, 1), generator=self.generator, device=self.device
        ) * (hi - lo) + lo

    def _spectra(self, X, augment=False, view=0):
        x = torch.as_tensor(X, device=self.device).float() / 32768
        n = len(x)
        if augment:
            rate = self._uniform(n, 0.85, 1.17)
            pos = self.samples[None] * rate
            left = pos.long().clamp_max(15999)
            x = torch.lerp(
                x.gather(1, left), x.gather(1, (left + 1).clamp_max(15999)),
                pos.frac()
            ) * (pos < 16000)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]), 1)
        spec = torch.stft(
            x, 512, 160, 400, self.window, center=True,
            pad_mode="constant", return_complex=True
        )
        e = spec.abs().square().transpose(1, 2).contiguous() @ self.filters
        peak = e.amax((1, 2), keepdim=True).clamp_min(1e-9)
        e = (e / peak + 1e-7).log()
        floor = e.kthvalue(15, dim=1, keepdim=True).values
        contrast = (e - floor - 1.4).clamp(0, 12).mean(2)
        activity = (contrast - 0.16 * contrast.amax(1, keepdim=True)).clamp_min(0)
        cumulative = activity.cumsum(1)
        total = cumulative[:, -1:]
        start = (cumulative < total * 0.025).sum(1, keepdim=True).float()
        end = (cumulative < total * 0.975).sum(1, keepdim=True).float()
        mid = torch.where(total > 0.01, (start + end) * 0.5, 50.0)
        width = 0.89 * (end - start + 16).clamp(43, 106) + 11
        if augment:
            mid += self._uniform(n, -3.0, 3.0)
            width *= self._uniform(n, 0.88, 1.13)
            bend = self._uniform(n, -2.8, 2.8)
        else:
            width *= 1 + view * 0.055
            bend = 0
        pos = (mid + width * self.phase + bend * (1 - 4 * self.phase.square())).clamp(0, 100)
        idx = pos.long()[:, :, None].expand(-1, -1, 64)
        e = torch.lerp(
            e.gather(1, idx), e.gather(1, (idx + 1).clamp_max(100)),
            pos.frac()[:, :, None]
        )
        if augment or view:
            shift = self._uniform(n, -1.35, 1.35) if augment else 0.65 * view
            f = (self.freq + shift * (0.3 + 0.7 * self.freq / 63)).clamp(0, 63)
            f = f.reshape(-1, 1, 64).expand(n, 96, 64)
            low = f.long()
            e = torch.lerp(e.gather(2, low), e.gather(2, (low + 1).clamp_max(63)), f.frac())
        if augment:
            e += (self._uniform(n, -1.3, 1.3) * (self.freq / 31.5 - 1))[:, None]
        return e

    def _descriptors(self, energy):
        cep = energy @ self.dct
        cep -= 0.78 * cep.mean(1, keepdim=True)
        parts = [cep]
        for spacing, dims in ((2, 32), (6, 24), (12, 16)):
            lo, hi = self.shifts[spacing]
            left = cep[:, lo, :dims]
            right = cep[:, hi, :dims]
            parts.extend((right - left, right + left - 2 * cep[:, :, :dims]))
        band = energy - 0.4 * energy.mean(1, keepdim=True)
        patches = band[:, self.patch_times].unfold(-1, 15, 7)
        patches = patches.permute(0, 1, 3, 2, 4).contiguous().flatten(-2)
        return torch.cat(parts, -1), patches

    def _learn_dictionaries(self, X, rng):
        ids = rng.choice(len(X), min(len(X), 4096), replace=False)
        full, local = [], []
        for i in range(0, len(ids), 64):
            energy = self._spectra(X[ids[i:i + 64]], augment=(i // 64) % 4 == 3)
            a, b = self._descriptors(energy)
            for source, target, stride in ((a, full, 2), (b, local, 8)):
                flat = source.reshape(-1, source.size(-1))
                target.append(flat[rng.choice(len(flat), len(flat) // stride, replace=False)])
        self.full = _Dictionary(40, 72)
        self.local = _Dictionary(24, 96)
        self.full.fit(torch.cat(full), rng)
        del full
        self.local.fit(torch.cat(local), rng)

    def _detail(self, energy):
        band = energy.reshape(len(energy), 96, 32, 2).mean(-1)
        centered = band - band.mean(1, keepdim=True)
        maps = [_unit((self.detail_pool @ centered).flatten(1))]
        for spacing in (2, 4, 8):
            lo, hi = self.shifts[spacing]
            rising = band[:, hi] - band[:, lo]
            bending = band[:, hi] + band[:, lo] - 2 * band
            for signal in (rising, bending):
                signed = self.detail_pool @ signal
                magnitude = self.detail_pool @ signal.abs()
                maps.append(_unit(_signed_root(signed).flatten(1)))
                maps.append(_unit(_signed_root(
                    magnitude - magnitude.mean(1, keepdim=True)
                ).flatten(1)))
        return _unit(torch.cat(maps, 1))

    def _features(self, X, augment=False, view=0):
        energy = self._spectra(X, augment, view)
        a, b = self._descriptors(energy)
        n = len(a)
        model = self.full
        z = model.project(a)
        p = model.posterior(z)
        pooled = (self.full_pool[None, :, :, None] * p[:, None]).transpose(-1, -2)
        mass = pooled.sum(-1, keepdim=True)
        first = pooled @ z[:, None]
        second = pooled @ z.square()[:, None]
        residual = first - mass * model.mu
        curvature = (second - model.mu * (first + residual)) / model.var - mass
        fv = torch.cat((
            residual * model.inv_std, curvature * math.sqrt(0.5), 2 * mass
        ), -1) * model.inv_prior
        fv = _unit(_unit(_signed_root(fv.flatten(2))).flatten(1))
        model = self.local
        z = model.project(b)
        p = model.posterior(z)
        coords = z[..., -4:]
        stats = torch.cat((p[..., None], p[..., None] * coords[..., None, :]), -1)
        stats = self.local_pool @ stats.reshape(n, 48, -1)
        stats = stats.reshape(n, 7, 8, model.components, 5)
        mass = stats[..., :1]
        residual = (stats[..., 1:] - mass * model.mu[:, -4:]) * model.inv_std[:, -4:]
        stats = torch.cat((2 * mass, residual), -1) * model.inv_prior
        local = _unit(_unit(_signed_root(stats.flatten(3))).flatten(1))
        return torch.cat((
            fv * math.sqrt(0.54), local * math.sqrt(0.37),
            self._detail(energy) * 0.3
        ), 1)

    def _kernel(self, f):
        s = (f.half() @ self.anchors.T).float().clamp_(-1, 1)
        return (4.2 * (s - 1)).exp() + 0.28 * s.square() + 0.09 * s

    def _design(self, f):
        sketch = (f[:, self.indices] * self.signs).reshape(
            len(f), -1, self.sketch_width
        ).sum(1)
        return torch.cat((self._kernel(f), 0.75 * sketch), 1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._setup(seed)
        rng = np.random.default_rng(seed)
        self._learn_dictionaries(X_train, rng)
        y_train = np.asarray(y_train, dtype=np.int64)
        freq = np.bincount(y_train, minlength=35)
        prob = freq[y_train].astype(np.float64) ** -0.35
        count = min(20480, len(y_train))
        ids = rng.choice(len(y_train), count, replace=False, p=prob / prob.sum())
        for i in range(0, count, 64):
            f = self._features(X_train[ids[i:i + 64]])
            if i == 0:
                self.anchors = torch.empty(
                    (count, f.shape[1]), device=self.device, dtype=torch.float16
                )
            self.anchors[i:i + len(f)].copy_(f)
        dim = self.anchors.size(1)
        self.sketch_width = 6144
        used = dim // self.sketch_width * self.sketch_width
        self.indices = torch.as_tensor(rng.permutation(dim)[:used], device=self.device)
        signs = rng.integers(0, 2, used, dtype=np.int8) * 2 - 1
        self.signs = torch.as_tensor(signs, device=self.device).float()
        size = count + self.sketch_width
        gram = torch.zeros((size, size), device=self.device, dtype=torch.float64)
        rhs = gram.new_zeros(size, 35)
        for i in range(0, count, 256):
            gram[i:min(i + 256, count), :count] = 0.36 * self._kernel(self.anchors[i:i + 256])
        gram.diagonal()[:count].add_(0.035)
        gram.diagonal()[count:].add_(0.42)
        y = torch.eye(35, device=self.device, dtype=torch.float64)[
            torch.as_tensor(y_train, device=self.device)
        ]
        order = np.arange(len(y_train))
        for epoch, weight in enumerate((1.0, 0.67, 0.67, 0.67)):
            rng.shuffle(order)
            for i in range(0, len(order), 512):
                indices = order[i:i + 512]
                blocks = []
                for j in range(0, len(indices), 64):
                    features = self._features(
                        X_train[indices[j:j + 64]], augment=epoch > 0
                    )
                    blocks.append(self._design(features))
                design = torch.cat(blocks).double()
                gram.addmm_(design.T, design, alpha=weight)
                rhs.addmm_(design.T, y[indices], alpha=weight)
        factor = torch.linalg.cholesky(gram)
        self.coef = torch.cholesky_solve(rhs, factor).float().contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 4):
            block = X[i:i + 4]
            n = len(block)
            if n < 4:
                padded = np.zeros((4, 16000), dtype=np.int16)
                padded[:n] = block
                block = padded
            features = torch.cat([
                self._features(block, view=view) for view in (0, -1, 1)
            ])
            scores = (self._design(features) @ self.coef).reshape(3, 4, 35)
            combined = scores[0] + 0.55 * (scores[1] + scores[2])
            result[i:i + n] = combined[:n].argmax(1).cpu().numpy()
        return result
