import math

import numpy as np
import torch


def _normalize(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _power(x):
    return x.sign() * x.abs().sqrt()


class _AcousticDictionary:
    def __init__(self, dimensions, components):
        self.dimensions = dimensions
        self.components = components

    def _update_scores(self):
        precision = self.variance.reciprocal()
        self.linear = (self.centers * precision).T.contiguous()
        self.quadratic = (-0.5 * precision).T.contiguous()
        self.offset = self.prior.log() - 0.5 * (
            self.centers.square() * precision + self.variance.log()
        ).sum(1)

    def project(self, x):
        return (x - self.mean) @ self.projection

    def posterior(self, z):
        scores = z @ self.linear + z.square() @ self.quadratic
        return ((scores + self.offset) * 0.82).softmax(-1)

    def fit(self, x, rng):
        self.mean = x.mean(0)
        x = x - self.mean
        scale = x.square().mean(0).clamp_min(1e-6).rsqrt()
        x.mul_(scale)
        covariance = (x.T @ x) / len(x)
        values, vectors = torch.linalg.eigh(covariance.double())
        retained = values[-self.dimensions:].float().clamp_min(0.03)
        basis = vectors[:, -self.dimensions:].float() * retained.rsqrt()
        self.projection = (scale[:, None] * basis).contiguous()
        z = (x @ basis).contiguous()
        del x
        indices = rng.choice(len(z), self.components, replace=False)
        self.centers = z[indices].clone()
        self.variance = torch.ones_like(self.centers)
        self.prior = z.new_full((self.components,), 1.0 / self.components)
        for iteration in range(31):
            self._update_scores()
            mass = torch.zeros_like(self.prior)
            first = torch.zeros_like(self.centers)
            second = torch.zeros_like(self.centers)
            for block in z.split(16384):
                p = self.posterior(block)
                mass.add_(p.sum(0))
                first.addmm_(p.T, block)
                second.addmm_(p.T, block.square())
            count = mass.clamp_min(1.0)[:, None]
            centers = first / count
            variance = (second / count - centers.square()).clamp(0.055, 15.0)
            if iteration < 5:
                variance = 0.55 * variance + 0.45
            sparse = mass < 8
            if sparse.any():
                k = int(sparse.sum().item())
                centers[sparse] = z[rng.choice(len(z), k, replace=False)]
                variance[sparse] = 1
            self.centers = centers
            self.variance = variance
            self.prior = mass.clamp_min(8)
            self.prior.div_(self.prior.sum())
        self._update_scores()


class Classifier:
    def _setup(self, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        self.random = torch.Generator(device=self.device)
        self.random.manual_seed(int(seed))
        d = self.device
        self.window = torch.hann_window(400, device=d)
        mel = torch.linspace(math.log1p(35 / 700), math.log1p(7900 / 700), 66, device=d)
        edges = 700 * mel.expm1()
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[:, None] - edges[:-1]) / edges.diff()
        self.filters = torch.minimum(slopes[:, :-1], 1 - slopes[:, 1:]).clamp_min(0)
        self.filters /= self.filters.sum(0).clamp_min(1)
        bins = torch.arange(64, device=d, dtype=torch.float32)
        self.cosines = (
            torch.cos((bins[:, None] + 0.5) * bins[None, :40] * (math.pi / 64))
            * math.sqrt(2 / 64)
        )
        self.cosines[:, 0] /= math.sqrt(2)
        self.samples = torch.arange(16000, device=d, dtype=torch.float32)
        self.place = torch.arange(96, device=d, dtype=torch.float32) / 95
        self.time_index = torch.arange(96, device=d)
        self.local_time = (
            torch.arange(0, 96, 2, device=d)[:, None]
            + torch.tensor([-6, -3, 0, 3, 6], device=d)
        ).clamp(0, 95)
        self.pool_full = self._pool_weights(96, 5)
        self.pool_local = self._pool_weights(48, 6)

    def _pool_weights(self, length, bins):
        pos = (torch.arange(length, device=self.device) + 0.5) / length
        centers = torch.arange(bins, device=self.device) + 0.5
        weights = (1 - (pos[None, :] * bins - centers[:, None]).abs()).clamp_min(0)
        weights /= weights.sum(1, keepdim=True)
        return torch.cat([torch.full_like(weights[:1], 1 / length), weights], 0)

    def _uniform(self, n, low, high):
        return torch.rand(
            (n, 1), device=self.device, generator=self.random
        ) * (high - low) + low

    def _spectra(self, X, augment):
        x = torch.as_tensor(X, device=self.device).float() / 32768
        n = len(x)
        if augment:
            rate = self._uniform(n, 0.86, 1.16)
            pos = self.samples[None, :] * rate
            left = pos.long().clamp_max(15999)
            right = (left + 1).clamp_max(15999)
            x = torch.lerp(x.gather(1, left), x.gather(1, right), pos.frac())
            x *= pos < 16000
        emphasized = torch.cat([x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]], 1)
        spec = torch.stft(
            emphasized, 512, 160, 400, self.window, center=True,
            pad_mode="constant", return_complex=True
        )
        energy = spec.abs().square().transpose(1, 2).contiguous() @ self.filters
        peak = energy.amax((1, 2), keepdim=True).clamp_min(1e-9)
        energy = torch.log(energy / peak + 1e-7)
        floor = energy.kthvalue(15, dim=1, keepdim=True).values
        contrast = (energy - floor - 1.4).clamp(0, 12).mean(2)
        activity = (contrast - 0.16 * contrast.amax(1, keepdim=True)).clamp_min(0)
        cumulative = activity.cumsum(1)
        total = cumulative[:, -1:]
        start = (cumulative < total * 0.025).sum(1, keepdim=True).float()
        end = (cumulative < total * 0.975).sum(1, keepdim=True).float()
        midpoint = torch.where(total > 0.01, (start + end) * 0.5, 50.0)
        width = (end - start + 16).clamp(43, 106)
        width = 0.89 * width + 11
        if augment:
            midpoint += self._uniform(n, -3.2, 3.2)
            width *= self._uniform(n, 0.88, 1.12)
        pos = (midpoint + (self.place[None, :] - 0.5) * width).clamp(0, 100)
        index = pos.long()[:, :, None].expand(-1, -1, 64)
        energy = torch.lerp(
            energy.gather(1, index), energy.gather(1, (index + 1).clamp_max(100)),
            pos.frac()[:, :, None]
        )
        if augment:
            tilt = self._uniform(n, -1.2, 1.2)
            energy += (tilt * torch.linspace(-1, 1, 64, device=self.device))[:, None, :]
        return energy

    def _descriptors(self, X, augment=False):
        energy = self._spectra(X, augment)
        cep = energy @ self.cosines
        cep = cep - 0.78 * cep.mean(1, keepdim=True)
        t = self.time_index
        parts = [cep]
        for spacing, dims in ((2, 32), (6, 24), (12, 16)):
            left = cep[:, (t - spacing).clamp_min(0), :dims]
            right = cep[:, (t + spacing).clamp_max(95), :dims]
            parts.extend([right - left, left + right - 2 * cep[:, :, :dims]])
        global_desc = torch.cat(parts, -1)
        band = energy - 0.40 * energy.mean(1, keepdim=True)
        patch = band[:, self.local_time, :].unfold(-1, 15, 7)
        patch = patch.permute(0, 1, 3, 2, 4).contiguous().flatten(-2)
        return global_desc, patch

    def _learn_dictionaries(self, X, rng):
        selected = rng.choice(len(X), min(3600, len(X)), replace=False)
        full, local = [], []
        for i in range(0, len(selected), 64):
            a, b = self._descriptors(X[selected[i:i + 64]])
            a = a.reshape(-1, a.size(-1))
            b = b.reshape(-1, b.size(-1))
            full.append(a[rng.choice(len(a), max(1, len(a) // 2), replace=False)])
            local.append(b[rng.choice(len(b), max(1, len(b) // 8), replace=False)])
        self.full_dict = _AcousticDictionary(40, 64)
        self.local_dict = _AcousticDictionary(24, 96)
        self.full_dict.fit(torch.cat(full), rng)
        del full
        self.local_dict.fit(torch.cat(local), rng)

    def _features(self, X, augment=False):
        a, b = self._descriptors(X, augment)
        n = len(a)
        model = self.full_dict
        z = model.project(a)
        p = model.posterior(z)
        weighted = self.pool_full[None, :, :, None] * p[:, None, :, :]
        pooled = weighted.transpose(-1, -2)
        mass = pooled.sum(-1, keepdim=True)
        first = pooled @ z[:, None]
        second = pooled @ z.square()[:, None]
        residual = first - mass * model.centers
        curvature = (
            second - 2 * model.centers * first + mass * model.centers.square()
        ) / model.variance - mass
        fv = torch.cat([
            residual / model.variance.sqrt(),
            curvature * 0.70710678,
            mass * 2
        ], -1) * model.prior.rsqrt()[:, None]
        fv = _normalize(_power(fv.flatten(2))).flatten(1)
        model = self.local_dict
        z = model.project(b)
        p = model.posterior(z)
        # Retain occupancy and four low-order conditional patch coordinates.
        coords = z[..., -4:]
        stats = torch.cat([p[..., None], p[..., None] * coords[..., None, :]], -1)
        stats = self.pool_local @ stats.reshape(n, 48, -1)
        stats = stats.reshape(n, 7, 8, model.components, 5)
        mass = stats[..., :1]
        residual = (stats[..., 1:] - mass * model.centers[:, -4:]) / model.variance[:, -4:].sqrt()
        stats = torch.cat([2 * mass, residual], -1) * model.prior.rsqrt()[:, None]
        parts = _normalize(_power(stats.flatten(3))).flatten(1)
        return torch.cat([_normalize(fv) * math.sqrt(0.59),
                          _normalize(parts) * math.sqrt(0.41)], 1)

    def _kernel(self, f):
        similarity = (f.half() @ self.anchors.T).float().clamp(-1, 1)
        return (3.5 * (similarity - 1)).exp() + 0.30 * similarity.square()

    def _design(self, f):
        compressed = (f[:, self.sketch_indices] * self.sketch_sign).reshape(
            len(f), -1, self.sketch_width
        ).sum(1)
        return torch.cat([self._kernel(f), compressed * 0.72], 1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._setup(seed)
        rng = np.random.default_rng(seed)
        self._learn_dictionaries(X_train, rng)
        y_train = np.asarray(y_train)
        count = min(16384, len(X_train))
        selected = rng.choice(len(X_train), count, replace=False)
        anchors = []
        for i in range(0, count, 64):
            f = self._features(X_train[selected[i:i + 64]])
            anchors.append(f.half())
        self.anchors = torch.cat(anchors)
        del anchors
        dim = self.anchors.shape[1]
        self.sketch_width = 6144
        used = dim // self.sketch_width * self.sketch_width
        self.sketch_indices = torch.as_tensor(rng.permutation(dim)[:used], device=self.device)
        signs = rng.integers(0, 2, size=used, dtype=np.int8) * 2 - 1
        self.sketch_sign = torch.as_tensor(signs, device=self.device).float()
        size = count + self.sketch_width
        labels = torch.eye(35, device=self.device)[
            torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        ]
        gram = torch.zeros((size, size), device=self.device, dtype=torch.float64)
        rhs = gram.new_zeros((size, 35))
        # The landmark block uses the RKHS norm of its expansion coefficients.
        for i in range(0, count, 256):
            gram[i:i + min(256, count - i), :count] = (
                self._kernel(self.anchors[i:i + 256]).double() * 0.27
            )
        gram.diagonal()[:count].add_(0.025)
        gram.diagonal()[count:].add_(0.27)
        order = np.arange(len(X_train))
        for epoch in range(3):
            rng.shuffle(order)
            for i in range(0, len(order), 512):
                indices = order[i:i + 512]
                batches = []
                for j in range(0, len(indices), 64):
                    f = self._features(X_train[indices[j:j + 64]], augment=epoch > 0)
                    batches.append(self._design(f))
                design = torch.cat(batches).double()
                weight = 1.0 if epoch == 0 else 0.70
                gram.addmm_(design.T, design, alpha=weight)
                rhs.addmm_(design.T, labels[indices].double(), alpha=weight)
        factor = torch.linalg.cholesky(gram)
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
            scores = self._design(self._features(block)) @ self.coef
            result[i:i + n] = scores[:n].argmax(1).cpu().numpy()
        return result
