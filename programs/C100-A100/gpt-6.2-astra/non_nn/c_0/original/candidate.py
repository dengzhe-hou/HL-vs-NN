import math
import numpy as np
import torch


class Classifier:
    def _images(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).float().mul_(1.0 / 255.0)

    def _unit(self, x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _patch(self, x, size, stride=1):
        p = x.unfold(1, size, stride).unfold(2, size, stride)
        return p.reshape(*p.shape[:3], -1)

    def _raw(self, x, size, stride):
        p = self._patch(x, size, stride)
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.008).rsqrt_()

    def _sample(self, images, transform, count, per_image):
        ids = self.rng.choice(len(images), min(count, len(images)), replace=False)
        parts = []
        for start in range(0, len(ids), 24):
            x = self._images(images[ids[start:start + 24]])
            p = transform(x).flatten(1, 2)
            indices = self.rng.integers(
                p.shape[1], size=(len(x), min(per_image, p.shape[1]))
            )
            indices = torch.as_tensor(indices, device=self.device)
            rows = torch.arange(len(x), device=self.device)[:, None]
            parts.append(p[rows, indices].flatten(0, 1))
        return torch.cat(parts)

    def _pca(self, samples, dims, floor):
        mean = samples.mean(0)
        centered = samples - mean
        cov = centered.T @ centered / max(1, len(samples) - 1)
        values, axes = torch.linalg.eigh(cov)
        values = values[-dims:].clamp_min(0)
        scale = (values + floor * values.mean() + 1e-7).rsqrt()
        return mean, (axes[:, -dims:] * scale).contiguous()

    def _dictionary(self, samples, dims, count):
        mean, proj = self._pca(samples, dims, 0.10)
        z = self._unit((samples - mean) @ proj)
        count = min(count, len(z))
        centers = z[self.rng.choice(len(z), count, replace=False)]
        for _ in range(20):
            total = torch.zeros_like(centers)
            for block in z.split(8192):
                ids = (block @ centers.T).argmax(1)
                total.index_add_(0, ids, block)
            centers = self._unit(torch.where(
                total.square().sum(-1, keepdim=True) > 0, total, centers
            ))
        return proj, mean @ proj, centers.T.contiguous()

    def _encode(self, patches, model):
        proj, offset, centers = model
        z = self._unit(patches @ proj - offset)
        sim = z @ centers
        threshold = 0.57 * sim.amax(-1, keepdim=True)
        return (sim - threshold).clamp_min_(0)

    def _reduce(self, a):
        b, h, w, c = a.shape
        h, w = h // 2, w // 2
        blocks = a[:, :2*h, :2*w].reshape(b, h, 2, w, 2, c)
        return blocks.mean((2, 4)).clamp_min_(0).sqrt_()

    def _context(self, reduced, pca):
        mean, proj = pca
        return self._patch((reduced - mean) @ proj, 3)

    def _first(self, x):
        return self._encode(self._raw(x, 5, 1), self.small)

    def _second(self, reduced):
        return self._encode(self._context(reduced, self.channel1), self.middle)

    def _pool(self, x, grids):
        h, w = x.shape[1:3]
        key = h, w, grids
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

    def _spatial(self, code, grids):
        pooled = self._pool(code, grids).clamp_min_(0).sqrt_()
        return self._unit(self._unit(pooled).flatten(1))

    def _hog(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                        x[:, :, -1:] - x[:, :, -2:-1]), dim=2)
        dy = torch.cat((x[:, 1:2] - x[:, :1],
                        (x[:, 2:] - x[:, :-2]) * 0.5,
                        x[:, -1:] - x[:, -2:-1]), dim=1)
        magnitude = dx.square() + dy.square()
        channel = magnitude.argmax(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, channel), dx.gather(-1, channel))
        angle = angle * (8.0 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        idx = lower.long().remainder_(8)
        mag = magnitude.gather(-1, channel).sqrt_()
        bins = x.new_zeros((*x.shape[:3], 8))
        bins.scatter_add_(-1, idx, mag * (1 - frac))
        bins.scatter_add_(-1, (idx + 1) % 8, mag * frac)
        cells = torch.cat((bins, x), -1).reshape(-1, 8, 4, 8, 4, 11).mean((2, 4))
        hog = self._unit(self._patch(cells[..., :8], 3) + 0.0005).sqrt_()
        color = self._patch(cells[..., 8:], 3)
        return torch.cat((hog, color), -1)

    def _gaussian_terms(self, mu, var, prior):
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(-1)
        return (mu * inv).T.contiguous(), (-0.5 * inv.T).contiguous(), bias

    def _posteriors(self, z, terms):
        linear, quadratic, bias = terms
        return (z @ linear + z.square() @ quadratic + bias).softmax(-1)

    def _fit_fisher(self, samples):
        self.hog_pca = self._pca(samples, 32, 0.035)
        mean, proj = self.hog_pca
        z = (samples - mean) @ proj
        k = min(48, len(z))
        mu = z[self.rng.choice(len(z), k, replace=False)]
        var = torch.ones_like(mu)
        prior = z.new_full((k,), 1.0 / k)
        squares = z.square()
        for _ in range(25):
            q = self._posteriors(z, self._gaussian_terms(mu, var, prior))
            count = q.sum(0).clamp_min_(0.001)
            mu = (q.T @ z) / count[:, None]
            var = ((q.T @ squares) / count[:, None] - mu.square()).clamp_min_(0.05)
            prior = count / count.sum()
        self.terms = self._gaussian_terms(mu, var, prior)
        self.gaussian = mu, var.rsqrt(), prior.rsqrt()

    def _fisher(self, x):
        mean, proj = self.hog_pca
        z = (self._hog(x) - mean) @ proj
        mu, invstd, weight = self.gaussian
        q = (self._posteriors(z, self.terms) * weight).unsqueeze(-1)
        residual = (z.unsqueeze(-2) - mu) * invstd
        first = self._pool((q * residual).flatten(-2), (1, 2))
        second = self._pool((q * (residual.square() - 1)).flatten(-2), (1, 2))
        f = torch.cat((first, second * 0.70710678), -1)
        return self._unit(self._unit(f.sign() * f.abs().sqrt()).flatten(1))

    def _parts(self, x):
        first = self._first(x)
        low = self._spatial(first, (2, 4))
        reduced = self._reduce(first)
        del first
        middle = self._second(reduced)
        mid = self._spatial(middle, (1, 2, 3))
        high = self._encode(self._context(self._reduce(middle), self.channel2), self.deep)
        large = self._encode(self._raw(x, 11, 2), self.large)
        return (low, mid, self._spatial(high, (1, 2)),
                self._spatial(large, (2, 3)), self._fisher(x))

    def _pair(self, x):
        parts = self._parts(torch.cat((x, x.flip((2,))), 0))
        features = [
            (self._unit(p - m) * w).half()
            for p, m, w in zip(parts, self.means, self.scales)
        ]
        f = torch.cat(features, 1)
        return torch.stack(f.chunk(2, dim=0), 1).flatten(0, 1)

    def _kernel(self, a, b):
        dot = (a @ b.T).float().clamp_(-1, 1)
        k = ((dot - 1) * 1.65).exp_()
        k.add_(dot, alpha=0.35)
        return k.reshape(len(a) // 2, 2, len(b) // 2, 2).mean((1, 3))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        self.rng = np.random.default_rng(seed)
        self.pools = {}
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.small = self._dictionary(
            self._sample(X_train, lambda x: self._raw(x, 5, 1), 4500, 32), 64, 640
        )
        self.large = self._dictionary(
            self._sample(X_train, lambda x: self._raw(x, 11, 2), 4500, 24), 112, 768
        )

        def reduced_first(x):
            return self._reduce(self._first(x))

        self.channel1 = self._pca(self._sample(X_train, reduced_first, 3200, 24), 64, 0.10)
        self.middle = self._dictionary(self._sample(
            X_train, lambda x: self._context(reduced_first(x), self.channel1), 4500, 24
        ), 160, 1024)

        def reduced_second(x):
            return self._reduce(self._second(reduced_first(x)))

        self.channel2 = self._pca(self._sample(X_train, reduced_second, 3200, 20), 80, 0.10)
        self.deep = self._dictionary(self._sample(
            X_train, lambda x: self._context(reduced_second(x), self.channel2), 5000, 16
        ), 192, 1536)
        self._fit_fisher(self._sample(X_train, self._hog, 4000, 24))

        ids = self.rng.choice(n, min(n, 1536), replace=False)
        sums = None
        for start in range(0, len(ids), 24):
            x = self._images(X_train[ids[start:start + 24]])
            parts = self._parts(torch.cat((x, x.flip((2,))), 0))
            if sums is None:
                sums = [p.sum(0) for p in parts]
            else:
                for s, p in zip(sums, parts):
                    s.add_(p.sum(0))
        self.means = [s / (2 * len(ids)) for s in sums]
        self.scales = [math.sqrt(w) for w in (0.15, 0.29, 0.29, 0.16, 0.11)]
        for start in range(0, n, 24):
            f = self._pair(self._images(X_train[start:start + 24]))
            if start == 0:
                self.bank = f.new_empty((2 * n, f.shape[1]))
            self.bank[2 * start:2 * start + len(f)].copy_(f)

        gram = torch.empty((n, n), device=self.device)
        step = 768
        for i in range(0, n, step):
            a = self.bank[2*i:2*(i+step)]
            for j in range(0, i + 1, step):
                b = self.bank[2*j:2*(j+step)]
                k = self._kernel(a, b)
                gram[i:i+step, j:j+step] = k
                if j < i:
                    gram[j:j+step, i:i+step] = k.T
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
        result = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            query = self._pair(self._images(X[i:i + 1]))
            scores = self._kernel(query, self.bank) @ self.alpha
            result[i] = self.classes[scores.argmax().item()]
        return result
