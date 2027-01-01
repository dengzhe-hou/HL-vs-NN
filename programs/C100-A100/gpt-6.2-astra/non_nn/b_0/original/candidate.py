import math

import numpy as np
import torch


class Classifier:
    def _images(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).float().mul_(1.0 / 255.0)

    def _patch(self, x, size, stride):
        patches = x.unfold(1, size, stride).unfold(2, size, stride)
        return patches.reshape(*patches.shape[:3], -1)

    def _raw(self, x, size, stride):
        patches = self._patch(x, size, stride)
        patches = patches - patches.mean(-1, keepdim=True)
        return patches * (patches.square().mean(-1, keepdim=True) + 0.009).rsqrt()

    def _unit(self, x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _sample(self, images, transform, count=4000, per_image=24):
        ids = self.rng.choice(len(images), min(count, len(images)), replace=False)
        samples = []
        for start in range(0, len(ids), 24):
            x = self._images(images[ids[start:start + 24]])
            p = transform(x).flatten(1, 2)
            index = self.rng.integers(p.shape[1], size=(len(x), per_image))
            rows = torch.arange(len(x), device=self.device)[:, None]
            samples.append(p[rows, torch.as_tensor(index, device=self.device)].flatten(0, 1))
        return torch.cat(samples)

    def _pca(self, samples, dims, floor):
        mean = samples.mean(0)
        cov = samples.new_zeros((samples.shape[1], samples.shape[1]))
        for block in samples.split(8192):
            centered = block - mean
            cov.addmm_(centered.T, centered)
        cov.div_(max(1, len(samples) - 1))
        values, axes = torch.linalg.eigh(cov)
        values = values[-dims:].clamp_min_(0)
        scale = (values + floor * values.mean() + 1e-7).rsqrt()
        return mean, (axes[:, -dims:] * scale).contiguous()

    def _dictionary(self, samples, dims, k):
        mean, projection = self._pca(samples, dims, 0.10)
        z = self._unit((samples - mean) @ projection)
        k = min(k, len(z))
        centers = z[self.rng.choice(len(z), k, replace=False)].contiguous()
        for _ in range(19):
            sums = torch.zeros_like(centers)
            for block in z.split(8192):
                assignments = (block @ centers.T).argmax(1)
                sums.index_add_(0, assignments, block)
            centers = self._unit(torch.where(
                sums.square().sum(1, keepdim=True) > 0, sums, centers
            ))
        return projection, (mean @ projection), centers.T.contiguous()

    def _code(self, patches, model):
        projection, offset, centers = model
        z = self._unit(patches @ projection - offset)
        sim = z @ centers
        return (sim - 0.54 * sim.amax(-1, keepdim=True)).clamp_min_(0)

    def _reduce(self, x):
        n, h, w, c = x.shape
        h, w = h // 2, w // 2
        return x[:, :2*h, :2*w].reshape(n, h, 2, w, 2, c).mean((2, 4)).sqrt_()

    def _context(self, reduced, pca):
        mean, projection = pca
        return self._patch((reduced - mean) @ projection, 3, 1)

    def _pool(self, x, grids):
        h, w = x.shape[1:3]
        key = (h, w, grids)
        if key not in self.pools:
            y = (torch.arange(h, device=self.device) + 0.5) / h
            u = (torch.arange(w, device=self.device) + 0.5) / w
            masks = []
            for g in grids:
                for i in range(g):
                    for j in range(g):
                        a = (1 - (g * y - i - 0.5).abs()).clamp_min(0)
                        b = (1 - (g * u - j - 0.5).abs()).clamp_min(0)
                        mask = a[:, None] * b
                        masks.append((mask / mask.sum()).flatten())
            self.pools[key] = torch.stack(masks)
        return self.pools[key] @ x.flatten(1, 2)

    def _spatial(self, x, grids):
        v = self._pool(x, grids).clamp_min_(0).sqrt_()
        return self._unit(self._unit(v).flatten(1))

    def _hog(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1],
                        (x[:, 2:] - x[:, :-2]) * 0.5,
                        x[:, -1:] - x[:, -2:-1]), 1)
        energy = dx.square() + dy.square()
        channel = energy.argmax(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, channel), dx.gather(-1, channel)) * (8 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        idx = lower.long().remainder_(8)
        mag = energy.gather(-1, channel).sqrt_()
        bins = x.new_zeros((*x.shape[:3], 8))
        bins.scatter_add_(-1, idx, mag * (1 - frac))
        bins.scatter_add_(-1, (idx + 1) % 8, mag * frac)
        cells = torch.cat((bins, x), -1).reshape(-1, 8, 4, 8, 4, 11).mean((2, 4))
        hog = self._unit(self._patch(cells[..., :8], 3, 1) + 0.0005).sqrt_()
        return torch.cat((hog, self._patch(cells[..., 8:], 3, 1)), -1)

    def _gaussian(self, mu, var, prior):
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(-1)
        return (mu * inv).T.contiguous(), (-0.5 * inv.T).contiguous(), bias

    def _posterior(self, z, params):
        a, b, bias = params
        return torch.softmax(z @ a + z.square() @ b + bias, -1)

    def _fit_fisher(self, samples):
        self.hog_pca = self._pca(samples, 32, 0.035)
        mean, proj = self.hog_pca
        z = (samples - mean) @ proj
        k = min(48, len(z))
        mu = z[self.rng.choice(len(z), k, replace=False)]
        var = torch.ones_like(mu)
        prior = z.new_full((k,), 1 / k)
        squared = z.square()
        for _ in range(25):
            q = self._posterior(z, self._gaussian(mu, var, prior))
            mass = q.sum(0).clamp_min_(0.001)
            mu = (q.T @ z) / mass[:, None]
            var = ((q.T @ squared) / mass[:, None] - mu.square()).clamp_min_(0.055)
            prior = mass / mass.sum()
        self.gaussian = self._gaussian(mu, var, prior)
        self.stats = mu, var.rsqrt(), prior.rsqrt()

    def _fisher(self, x):
        mean, proj = self.hog_pca
        z = (self._hog(x) - mean) @ proj
        mu, scale, weight = self.stats
        q = (self._posterior(z, self.gaussian) * weight).unsqueeze(-1)
        diff = (z.unsqueeze(-2) - mu) * scale
        a = self._pool((q * diff).flatten(-2), (1, 2))
        b = self._pool((q * (diff.square() - 1)).flatten(-2), (1, 2))
        v = torch.cat((a, b * math.sqrt(0.5)), -1)
        return self._unit(self._unit(v.sign() * v.abs().sqrt()).flatten(1))

    def _first(self, x):
        return self._code(self._raw(x, 5, 1), self.small)

    def _second(self, first_reduced):
        return self._code(self._context(first_reduced, self.pca1), self.middle)

    def _parts(self, x):
        first = self._first(x)
        low = self._spatial(first, (1, 2, 3))
        second = self._second(self._reduce(first))
        del first
        mid = self._spatial(second, (1, 2, 3))
        third = self._code(self._context(self._reduce(second), self.pca2), self.top)
        high = self._spatial(third, (1, 2))
        large = self._code(self._raw(x, 12, 2), self.large)
        return low, mid, high, self._spatial(large, (1, 2, 3)), self._fisher(x)

    def _features(self, x):
        parts = self._parts(x)
        return torch.cat([
            (self._unit(p - center) * scale).half()
            for p, center, scale in zip(parts, self.centers, self.scales)
        ], dim=1)

    def _pair(self, x):
        features = self._features(torch.cat((x, x.flip((2,))), 0))
        return torch.stack(features.chunk(2), dim=1).flatten(0, 1)

    def _kernel(self, a, b):
        dot = (a @ b.T).float().clamp_(-1, 1)
        k = ((dot - 1) * 1.9).exp_()
        k.add_(dot, alpha=0.28)
        return k.reshape(len(a) // 2, 2, len(b) // 2, 2).mean((1, 3))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_float32_matmul_precision("high")
        self.rng = np.random.default_rng(seed)
        self.pools = {}
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.small = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 5, 1)),
                                      64, 512)
        self.large = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 12, 2)),
                                      120, 768)

        def reduced1(x):
            return self._reduce(self._first(x))

        self.pca1 = self._pca(self._sample(X_train, reduced1, 3000, 20), 56, 0.08)
        self.middle = self._dictionary(
            self._sample(X_train, lambda x: self._context(reduced1(x), self.pca1)),
            144, 1024
        )

        def reduced2(x):
            return self._reduce(self._second(reduced1(x)))

        self.pca2 = self._pca(self._sample(X_train, reduced2, 3000, 20), 64, 0.09)
        self.top = self._dictionary(
            self._sample(X_train, lambda x: self._context(reduced2(x), self.pca2)),
            160, 1024
        )
        self._fit_fisher(self._sample(X_train, self._hog))
        ids = self.rng.choice(n, min(1536, n), replace=False)
        sums = None
        for start in range(0, len(ids), 24):
            parts = self._parts(self._images(X_train[ids[start:start + 24]]))
            if sums is None:
                sums = [p.sum(0) for p in parts]
            else:
                for acc, p in zip(sums, parts):
                    acc.add_(p.sum(0))
        self.centers = [s / len(ids) for s in sums]
        self.scales = [math.sqrt(w) for w in (0.15, 0.29, 0.26, 0.19, 0.11)]
        for start in range(0, n, 24):
            f = self._pair(self._images(X_train[start:start + 24]))
            if start == 0:
                self.bank = f.new_empty((2*n, f.shape[1]))
            self.bank[2*start:2*start + len(f)].copy_(f)

        gram = torch.empty((n, n), device=self.device, dtype=torch.float32).T
        step = 640
        for i in range(0, n, step):
            a = self.bank[2*i:2*(i + step)]
            for j in range(0, i + 1, step):
                b = self.bank[2*j:2*(j + step)]
                k = self._kernel(a, b)
                gram[i:i + step, j:j + step].copy_(k)
                if i != j:
                    gram[j:j + step, i:i + step].copy_(k.T)
        gram.diagonal().add_(0.055)
        rhs = gram.new_zeros((n, len(self.classes)))
        rhs.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1.0)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(rhs, factor).contiguous()
        del factor
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=self.classes.dtype)
        for start in range(0, len(X), 16):
            q = self._pair(self._images(X[start:start + 16]))
            scores = self._kernel(q, self.bank) @ self.alpha
            labels[start:start + len(scores)] = self.classes[scores.argmax(1).cpu().numpy()]
        return labels
