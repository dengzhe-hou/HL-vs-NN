import math
import numpy as np
import torch


class Classifier:
    def _images(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).float().mul_(1 / 255)

    def _patch(self, x, size, stride=1):
        p = x.unfold(1, size, stride).unfold(2, size, stride)
        return p.reshape(*p.shape[:3], -1)

    def _raw(self, x, size, stride):
        p = self._patch(x, size, stride)
        p = p - p.mean(-1, keepdim=True)
        return p.mul_(torch.rsqrt(p.square().mean(-1, keepdim=True) + 0.008))

    def _unit(self, x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _sample(self, images, transform, count=4800, per_image=24):
        ids = self.rng.choice(len(images), min(count, len(images)), replace=False)
        parts = []
        for start in range(0, len(ids), 24):
            x = self._images(images[ids[start:start + 24]])
            p = transform(x).flatten(1, 2)
            index = self.rng.integers(p.shape[1], size=(len(x), min(per_image, p.shape[1])))
            index = torch.as_tensor(index, device=self.device)
            rows = torch.arange(len(x), device=self.device)[:, None]
            parts.append(p[rows, index].flatten(0, 1).float())
        return torch.cat(parts)

    def _pca(self, samples, dims, floor):
        mean = samples.mean(0)
        x = samples - mean
        cov = (x.T @ x) / max(1, len(x) - 1)
        values, axes = torch.linalg.eigh(cov)
        values = values[-dims:].clamp_min_(0)
        scale = (values + floor * values.mean() + 1e-8).rsqrt_()
        return mean, (axes[:, -dims:] * scale).contiguous()

    def _dictionary(self, samples, dims, k, floor):
        mean, proj = self._pca(samples, dims, floor)
        z = self._unit((samples - mean) @ proj)
        k = min(k, len(z))
        centers = z[self.rng.choice(len(z), k, replace=False)]
        zh = z.to(self.fast_dtype)
        for _ in range(20):
            total = torch.zeros_like(centers)
            ct = centers.T.to(self.fast_dtype).contiguous()
            for start in range(0, len(z), 4096):
                assignment = (zh[start:start + 4096] @ ct).argmax(1)
                total.index_add_(0, assignment, z[start:start + 4096])
            centers = self._unit(torch.where(total.abs().sum(1, keepdim=True) > 0,
                                             total, centers))
        return mean, proj.to(self.fast_dtype), centers.T.contiguous().to(self.fast_dtype)

    def _code(self, p, model):
        mean, projection, centers = model
        z = ((p - mean).to(self.fast_dtype) @ projection).float()
        sim = self._unit(z).to(self.fast_dtype) @ centers
        return (sim - 0.53 * sim.amax(-1, keepdim=True)).clamp_min_(0)

    def _down(self, x):
        b, h, w, c = x.shape
        h, w = h // 2, w // 2
        return x[:, :2*h, :2*w].reshape(b, h, 2, w, 2, c).mean((2, 4)).sqrt_()

    def _next_patch(self, x, model):
        mean, projection = model
        a = (x - mean).to(self.fast_dtype) @ projection
        return self._patch(a, 3)

    def _first(self, x):
        return self._code(self._raw(x, 5, 1), self.small)

    def _second_patch(self, x):
        return self._next_patch(self._down(self._first(x)), self.channel1)

    def _second_down(self, x):
        return self._down(self._code(self._second_patch(x), self.middle))

    def _pool(self, x, grids):
        h, w = x.shape[1:3]
        key = h, w, grids, x.dtype
        if key not in self.pools:
            y = (torch.arange(h, device=self.device) + 0.5) / h
            u = (torch.arange(w, device=self.device) + 0.5) / w
            masks = []
            for g in grids:
                for i in range(g):
                    for j in range(g):
                        a = (1 - (g*y - i - 0.5).abs()).clamp_min_(0)
                        b = (1 - (g*u - j - 0.5).abs()).clamp_min_(0)
                        mask = a[:, None] * b
                        masks.append((mask / mask.sum().clamp_min(1e-12)).flatten())
            self.pools[key] = torch.stack(masks).to(x.dtype)
        return self.pools[key] @ x.flatten(1, 2)

    def _spatial(self, code, grids):
        v = self._pool(code, grids).float().clamp_min_(0).sqrt_()
        return self._unit(self._unit(v).flatten(1))

    def _hog(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1],
                        (x[:, 2:] - x[:, :-2]) * 0.5,
                        x[:, -1:] - x[:, -2:-1]), 1)
        mag2 = dx.square() + dy.square()
        channel = mag2.argmax(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, channel), dx.gather(-1, channel)) * (8 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        idx = lower.long().remainder_(8)
        mag = mag2.gather(-1, channel).sqrt_()
        bins = x.new_zeros((*x.shape[:3], 8))
        bins.scatter_add_(-1, idx, mag * (1 - frac))
        bins.scatter_add_(-1, (idx + 1) % 8, mag * frac)
        cells = torch.cat((bins, x), -1).reshape(-1, 8, 4, 8, 4, 11).mean((2, 4))
        hog = self._unit(self._patch(cells[..., :8], 3) + 0.0005).sqrt_()
        return torch.cat((hog, self._patch(cells[..., 8:], 3)), -1)

    def _gmm_terms(self, mu, var, prior):
        inv = var.reciprocal()
        return ((mu * inv).T.contiguous(), (-0.5 * inv).T.contiguous(),
                prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1))

    def _posterior(self, z, terms):
        a, b, bias = terms
        return (z @ a + z.square() @ b + bias).softmax(-1)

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
            q = self._posterior(z, self._gmm_terms(mu, var, prior))
            counts = q.sum(0).clamp_min_(0.001)
            mu = (q.T @ z) / counts[:, None]
            var = ((q.T @ squared) / counts[:, None] - mu.square()).clamp_min_(0.055)
            prior = counts / counts.sum()
        self.terms = self._gmm_terms(mu, var, prior)
        self.fisher_params = mu, var.rsqrt(), prior.rsqrt()

    def _fisher(self, x):
        mean, proj = self.hog_pca
        z = (self._hog(x) - mean) @ proj
        mu, scale, weight = self.fisher_params
        q = self._posterior(z, self.terms) * weight
        diff = (z.unsqueeze(-2) - mu) * scale
        a = self._pool((q.unsqueeze(-1) * diff).flatten(-2), (1, 2))
        b = self._pool((q.unsqueeze(-1) * (diff.square() - 1)).flatten(-2), (1, 2))
        v = torch.cat((a, b * 0.70710678), -1)
        return self._unit(self._unit(v.sign() * v.abs().sqrt()).flatten(1))

    def _features(self, x):
        first = self._first(x)
        a = self._spatial(first, (1, 2, 3))
        patch = self._next_patch(self._down(first), self.channel1)
        del first
        middle = self._code(patch, self.middle)
        b = self._spatial(middle, (1, 2, 3))
        patch = self._next_patch(self._down(middle), self.channel2)
        del middle
        c = self._spatial(self._code(patch, self.deep), (1, 2))
        d = self._spatial(self._code(self._raw(x, 12, 2), self.large), (1, 2, 3))
        e = self._fisher(x)
        weights = (0.14, 0.29, 0.26, 0.19, 0.12)
        return torch.cat([p.mul_(math.sqrt(w)).to(self.fast_dtype)
                          for p, w in zip((a, b, c, d, e), weights)], 1)

    def _pair(self, x):
        f = self._features(torch.cat((x, x.flip((2,))), 0))
        return torch.stack(f.chunk(2), 1).flatten(0, 1)

    def _kernel(self, a, b):
        dot = (a @ b.T).float().clamp_(-1, 1)
        k = torch.exp((dot - 1) * 4.0)
        k.addcmul_(dot, dot, value=0.45)
        return k.reshape(len(a)//2, 2, len(b)//2, 2).mean((1, 3))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fast_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.rng = np.random.default_rng(seed)
        self.pools = {}
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.small = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 5, 1)),
                                      64, 512, 0.10)
        self.large = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 12, 2)),
                                      112, 768, 0.12)
        samples = self._sample(X_train, lambda x: self._down(self._first(x)), 3000, 20)
        m, p = self._pca(samples, 56, 0.08)
        self.channel1 = m, p.to(self.fast_dtype)
        del samples
        self.middle = self._dictionary(self._sample(X_train, self._second_patch),
                                       144, 1024, 0.16)
        samples = self._sample(X_train, self._second_down, 3200, 16)
        m, p = self._pca(samples, 64, 0.11)
        self.channel2 = m, p.to(self.fast_dtype)
        del samples
        self.deep = self._dictionary(self._sample(
            X_train, lambda x: self._next_patch(self._second_down(x), self.channel2),
            6400, 16), 160, 1536, 0.18)
        self._fit_fisher(self._sample(X_train, self._hog))
        for i in range(0, n, 24):
            f = self._pair(self._images(X_train[i:i + 24]))
            if i == 0:
                self.bank = f.new_empty((2*n, f.shape[1]))
            self.bank[2*i:2*i + len(f)].copy_(f)
        gram = torch.empty((n, n), device=self.device)
        step = 768
        for i in range(0, n, step):
            a = self.bank[2*i:2*(i + step)]
            for j in range(0, i + 1, step):
                k = self._kernel(a, self.bank[2*j:2*(j + step)])
                gram[i:i + step, j:j + step] = k
                if j < i:
                    gram[j:j + step, i:i + step] = k.T
        gram.diagonal().add_(0.065)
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
        result = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(0, len(X), 16):
            q = self._pair(self._images(X[i:i + 16]))
            scores = self._kernel(q, self.bank) @ self.alpha
            result[i:i + 16] = self.classes[scores.argmax(1).cpu().numpy()]
        return result
