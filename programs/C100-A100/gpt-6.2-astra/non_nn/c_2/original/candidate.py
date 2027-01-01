import math
import numpy as np
import torch


class Classifier:
    def _images(self, images):
        return torch.as_tensor(np.ascontiguousarray(images), device=self.device).float().mul_(1 / 255)

    def _unit(self, x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _patch(self, x, size, stride=1, dilation=1):
        span = (size - 1) * dilation + 1
        p = x.unfold(1, span, stride).unfold(2, span, stride)
        return p[..., ::dilation, ::dilation].reshape(*p.shape[:3], -1)

    def _raw(self, x, size):
        p = self._patch(x, size, 2)
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.009).rsqrt()

    def _sample(self, images, transform, count=4096, per_image=24):
        ids = self.rng.permutation(len(images))[:count]
        parts = []
        for start in range(0, len(ids), 32):
            x = self._images(images[ids[start:start + 32]])
            x[::2] = x[::2].flip((2,))
            p = transform(x).flatten(1, 2)
            idx = self.rng.integers(p.shape[1], size=(len(x), min(per_image, p.shape[1])))
            rows = torch.arange(len(x), device=self.device)[:, None]
            parts.append(p[rows, torch.as_tensor(idx, device=self.device)].flatten(0, 1))
        return torch.cat(parts)

    def _pca(self, samples, dims, floor):
        mean = samples.mean(0)
        z = samples - mean
        cov = (z.T @ z) / max(1, len(z) - 1)
        eig, axes = torch.linalg.eigh(cov)
        eig = eig[-dims:].clamp_min(0)
        scale = (eig + floor * eig.mean() + 1e-8).rsqrt()
        return mean, (axes[:, -dims:] * scale).contiguous()

    def _dictionary(self, samples, dims, k):
        mean, proj = self._pca(samples, dims, 0.10)
        z = self._unit((samples - mean) @ proj)
        k = min(len(z), k)
        centers = z[self.rng.choice(len(z), k, replace=False)]
        zh = z.half()
        for _ in range(19):
            total = torch.zeros_like(centers)
            ct = centers.T.half().contiguous()
            for i in range(0, len(z), 8192):
                ids = (zh[i:i + 8192] @ ct).argmax(1)
                total.index_add_(0, ids, z[i:i + 8192])
            centers = self._unit(torch.where(total.abs().sum(1, keepdim=True) > 0,
                                                 total, centers))
        return proj, mean @ proj, centers.T.contiguous().half()

    def _code(self, p, model):
        proj, bias, centers = model
        z = self._unit(p @ proj - bias)
        sim = (z.half() @ centers).float()
        return (sim - 0.54 * sim.amax(-1, keepdim=True)).clamp_min_(0)

    def _smooth(self, x):
        return ((x[:, :-1, :-1] + x[:, 1:, :-1] +
                 x[:, :-1, 1:] + x[:, 1:, 1:]) * 0.25).sqrt_()

    def _context(self, code, pca):
        mean, proj = pca
        pooled = self._smooth(code)
        return self._patch((pooled - mean) @ proj, 3, dilation=2)

    def _pool(self, x, grids):
        h, w = x.shape[1:3]
        key = h, w, grids
        if key not in self.masks:
            y = (torch.arange(h, device=self.device) + 0.5) / h
            u = (torch.arange(w, device=self.device) + 0.5) / w
            masks = []
            for g in grids:
                for i in range(g):
                    for j in range(g):
                        a = (1 - (g * y - i - 0.5).abs()).clamp_min(0)
                        b = (1 - (g * u - j - 0.5).abs()).clamp_min(0)
                        m = a[:, None] * b
                        masks.append((m / m.sum()).flatten())
            self.masks[key] = torch.stack(masks)
        return self.masks[key] @ x.flatten(1, 2)

    def _spatial(self, x, grids):
        pooled = self._pool(x, grids).clamp_min_(0).sqrt_()
        return self._unit(self._unit(pooled).flatten(1))

    def _hog(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1],
                        (x[:, 2:] - x[:, :-2]) * 0.5,
                        x[:, -1:] - x[:, -2:-1]), 1)
        energy = dx.square() + dy.square()
        ch = energy.argmax(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, ch), dx.gather(-1, ch)) * (8 / math.pi)
        lo = angle.floor()
        frac = angle - lo
        idx = lo.long().remainder_(8)
        mag = energy.gather(-1, ch).sqrt_()
        bins = x.new_zeros((*x.shape[:3], 8))
        bins.scatter_add_(-1, idx, mag * (1 - frac))
        bins.scatter_add_(-1, (idx + 1) % 8, mag * frac)
        cells = torch.cat((bins, x), -1).reshape(-1, 8, 4, 8, 4, 11).mean((2, 4))
        hog = self._unit(self._patch(cells[..., :8], 3) + 0.0005).sqrt_()
        return torch.cat((hog, self._patch(cells[..., 8:], 3)), -1)

    def _gmm_terms(self, mu, var, prior):
        inv = var.reciprocal()
        return ((mu * inv).T.contiguous(), (-0.5 * inv).T.contiguous(),
                prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(-1))

    def _fit_fisher(self, samples):
        self.hog_pca = self._pca(samples, 32, 0.035)
        mean, proj = self.hog_pca
        z = (samples - mean) @ proj
        zz = z.square()
        k = min(40, len(z))
        mu = z[self.rng.choice(len(z), k, replace=False)]
        var = torch.ones_like(mu)
        prior = z.new_full((k,), 1 / k)
        for _ in range(25):
            linear, quad, bias = self._gmm_terms(mu, var, prior)
            q = (z @ linear + zz @ quad + bias).softmax(-1)
            counts = q.sum(0).clamp_min_(0.001)
            mu = (q.T @ z) / counts[:, None]
            var = ((q.T @ zz) / counts[:, None] - mu.square()).clamp_min_(0.055)
            prior = counts / counts.sum()
        self.gmm = self._gmm_terms(mu, var, prior)
        self.fisher_scale = mu, var.rsqrt(), prior.rsqrt()

    def _fisher(self, x):
        mean, proj = self.hog_pca
        z = (self._hog(x) - mean) @ proj
        linear, quad, bias = self.gmm
        mu, scale, weight = self.fisher_scale
        q = ((z @ linear + z.square() @ quad + bias).softmax(-1) * weight).unsqueeze(-1)
        diff = (z.unsqueeze(-2) - mu) * scale
        a = self._pool((q * diff).flatten(-2), (1, 2))
        b = self._pool((q * (diff.square() - 1)).flatten(-2), (1, 2))
        v = torch.cat((a, b * math.sqrt(0.5)), -1)
        return self._unit(self._unit(v.sign() * v.abs().sqrt()).flatten(1))

    def _first(self, x):
        return self._code(self._raw(x, 6), self.small)

    def _second(self, first):
        return self._code(self._context(first, self.channels1), self.middle)

    def _features(self, x):
        first = self._first(x)
        second = self._second(first)
        third = self._code(self._context(second, self.channels2), self.top)
        large = self._code(self._raw(x, 12), self.large)
        parts = (self._spatial(first, (1, 2, 3)), self._spatial(large, (1, 2, 3)),
                 self._spatial(second, (1, 2, 3)), self._spatial(third, (1, 2)),
                 self._fisher(x))
        weights = (0.17, 0.18, 0.29, 0.23, 0.13)
        return torch.cat([(v * math.sqrt(w)).half() for v, w in zip(parts, weights)], 1)

    def _pair(self, x):
        f = self._features(torch.cat((x, x.flip((2,))), 0))
        return torch.stack(f.chunk(2), 1).flatten(0, 1)

    def _kernel(self, a, b):
        dot = (a @ b.T).float().clamp_(-1, 1)
        k = ((dot - 1) * 5.0).exp_().addcmul_(dot, dot, value=0.45)
        return k.reshape(len(a) // 2, 2, len(b) // 2, 2).mean((1, 3))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rng = np.random.default_rng(seed)
        self.masks = {}
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        self.small = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 6)), 80, 768)
        self.large = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 12)), 128, 896)
        self.channels1 = self._pca(
            self._sample(X_train, lambda x: self._smooth(self._first(x)), 2800, 20), 64, 0.09)
        self.middle = self._dictionary(
            self._sample(X_train, lambda x: self._context(self._first(x), self.channels1)),
            160, 1280)

        def second(x):
            return self._second(self._first(x))

        self.channels2 = self._pca(
            self._sample(X_train, lambda x: self._smooth(second(x)), 2800, 20), 80, 0.12)
        self.top = self._dictionary(
            self._sample(X_train, lambda x: self._context(second(x), self.channels2)),
            160, 1536)
        self._fit_fisher(self._sample(X_train, self._hog))

        n = len(labels)
        for start in range(0, n, 32):
            features = self._pair(self._images(X_train[start:start + 32]))
            if start == 0:
                self.bank = features.new_empty((2 * n, features.shape[1]))
            self.bank[2 * start:2 * start + len(features)].copy_(features)

        gram = torch.empty((n, n), dtype=torch.float32, device=self.device)
        step = 768
        for i in range(0, n, step):
            a = self.bank[2 * i:2 * (i + step)]
            for j in range(0, i + 1, step):
                block = self._kernel(a, self.bank[2 * j:2 * (j + step)])
                gram[i:i + step, j:j + step] = block
                if j < i:
                    gram[j:j + step, i:i + step] = block.T
        gram.diagonal().add_(0.08)
        rhs = gram.new_zeros((n, len(self.classes)))
        rhs.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(rhs, factor).contiguous()
        del factor
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        out = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            f = self._pair(self._images(X[i:i + 1]))
            scores = self._kernel(f, self.bank) @ self.alpha
            out[i] = self.classes[scores.argmax().item()]
        return out
