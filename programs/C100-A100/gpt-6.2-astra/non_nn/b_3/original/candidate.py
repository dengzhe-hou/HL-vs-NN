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
        return p * (p.square().mean(-1, keepdim=True) + 0.008).rsqrt()

    def _unit(self, x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _sample(self, images, transform, count=4200, per_image=24):
        ids = self.rng.choice(len(images), min(count, len(images)), replace=False)
        result = []
        for i in range(0, len(ids), 24):
            x = self._images(images[ids[i:i + 24]])
            p = transform(x).flatten(1, 2)
            idx = self.rng.integers(p.shape[1], size=(len(x), min(per_image, p.shape[1])))
            result.append(p[torch.arange(len(x), device=self.device)[:, None],
                            torch.as_tensor(idx, device=self.device)].flatten(0, 1).float())
        return torch.cat(result)

    def _pca(self, x, dims, floor):
        mean = x.mean(0)
        z = x - mean
        cov = z.T @ z / max(1, len(z) - 1)
        val, vec = torch.linalg.eigh(cov)
        val = val[-dims:].clamp_min(0)
        proj = vec[:, -dims:] * (val + floor * val.mean() + 1e-7).rsqrt()
        return mean, proj.contiguous()

    def _dictionary(self, x, dims, k):
        mean, proj = self._pca(x, dims, 0.1)
        z = self._unit((x - mean) @ proj)
        ids = self.rng.choice(len(z), min(k, len(z)), replace=False)
        centers = z[ids]
        zh = z.to(self.fast)
        for _ in range(20):
            ct = centers.T.contiguous().to(self.fast)
            sums = torch.zeros_like(centers)
            for i in range(0, len(z), 8192):
                assignments = (zh[i:i + 8192] @ ct).argmax(1)
                sums.index_add_(0, assignments, z[i:i + 8192])
            centers = self._unit(torch.where(sums.square().sum(1, keepdim=True) > 0,
                                              sums, centers))
        return proj.to(self.fast), (mean @ proj).to(self.fast), centers.T.contiguous().to(self.fast)

    def _code(self, p, model):
        proj, offset, centers = model
        z = self._unit((p.to(self.fast) @ proj - offset).float()).to(self.fast)
        sim = z @ centers
        return (sim - 0.51 * sim.amax(-1, keepdim=True)).clamp_min_(0)

    def _reduce(self, x, size, stride):
        p = x.unfold(1, size, stride).unfold(2, size, stride)
        return p.mean((-1, -2)).clamp_min_(0).sqrt_()

    def _compact(self, code, size, stride, model):
        proj, offset = model
        return self._reduce(code, size, stride).to(self.fast) @ proj - offset

    def _compression(self, x, dims):
        mean, proj = self._pca(x, dims, 0.15)
        return proj.to(self.fast), (mean @ proj).to(self.fast)

    def _first(self, x):
        return self._code(self._raw(x, 5, 1), self.small)

    def _midpatch(self, a):
        return self._patch(self._compact(a, 4, 2, self.compress1), 3)

    def _mid(self, x):
        return self._code(self._midpatch(self._first(x)), self.middle)

    def _toppatch(self, a):
        return self._patch(self._compact(a, 3, 2, self.compress2), 3)

    def _pool(self, x, grids):
        key = (x.shape[1], x.shape[2], grids)
        if key not in self.pools:
            h, w, _ = key
            y = (torch.arange(h, device=self.device) + 0.5) / h
            u = (torch.arange(w, device=self.device) + 0.5) / w
            masks = []
            for g in grids:
                for i in range(g):
                    a = (1 - (g * y - i - 0.5).abs()).clamp_min(0)
                    for j in range(g):
                        b = (1 - (g * u - j - 0.5).abs()).clamp_min(0)
                        m = a[:, None] * b
                        masks.append(m.flatten() / m.sum())
            self.pools[key] = torch.stack(masks).to(self.fast)
        return (self.pools[key] @ x.flatten(1, 2).to(self.fast)).float()

    def _spatial(self, a, grids):
        pooled = self._pool(a, grids).clamp_min_(0).sqrt_()
        return self._unit(self._unit(pooled).flatten(1))

    def _hog(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1], (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1], (x[:, 2:] - x[:, :-2]) * 0.5,
                        x[:, -1:] - x[:, -2:-1]), 1)
        mag, c = (dx.square() + dy.square()).max(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, c), dx.gather(-1, c)) * (8 / math.pi)
        lo = angle.floor()
        frac = angle - lo
        idx = lo.long() % 8
        bins = x.new_zeros((*x.shape[:3], 8))
        mag.sqrt_()
        bins.scatter_add_(-1, idx, mag * (1 - frac))
        bins.scatter_add_(-1, (idx + 1) % 8, mag * frac)
        cells = torch.cat((bins, x), -1).reshape(-1, 8, 4, 8, 4, 11).mean((2, 4))
        return torch.cat((self._unit(self._patch(cells[..., :8], 3) + 0.0005).sqrt(),
                          self._patch(cells[..., 8:], 3)), -1)

    def _gparams(self, mu, var, prior):
        inv = var.reciprocal()
        return ((mu * inv).T.contiguous(), (-0.5 * inv).T.contiguous(),
                prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(-1))

    def _prob(self, z, params):
        a, b, bias = params
        return (z @ a + z.square() @ b + bias).softmax(-1)

    def _fit_fisher(self, x):
        self.hp = self._pca(x, 32, 0.04)
        z = (x - self.hp[0]) @ self.hp[1]
        k = min(40, len(z))
        mu = z[self.rng.choice(len(z), k, replace=False)]
        var = torch.ones_like(mu)
        prior = z.new_full((k,), 1 / k)
        for _ in range(24):
            q = self._prob(z, self._gparams(mu, var, prior))
            n = q.sum(0).clamp_min(0.001)
            mu = (q.T @ z) / n[:, None]
            var = ((q.T @ z.square()) / n[:, None] - mu.square()).clamp_min(0.05)
            prior = n / n.sum()
        self.gparams = self._gparams(mu, var, prior)
        self.fstats = mu, var.rsqrt(), prior.rsqrt()

    def _fisher(self, x):
        z = (self._hog(x) - self.hp[0]) @ self.hp[1]
        mu, scale, weight = self.fstats
        q = (self._prob(z, self.gparams) * weight).unsqueeze(-1)
        diff = (z.unsqueeze(-2) - mu) * scale
        a = self._pool((q * diff).flatten(-2), (1, 2))
        b = self._pool((q * (diff.square() - 1)).flatten(-2), (1, 2))
        v = torch.cat((a, b * 0.70710678), -1)
        return self._unit(self._unit(v.sign() * v.abs().sqrt()).flatten(1))

    def _features(self, x):
        first = self._first(x)
        middle = self._code(self._midpatch(first), self.middle)
        top = self._code(self._toppatch(middle), self.top)
        large = self._code(self._raw(x, 12, 2), self.large)
        parts = (self._spatial(first, (2, 3)), self._spatial(middle, (1, 2, 3)),
                 self._spatial(top, (1, 2)), self._spatial(large, (1, 2, 3)), self._fisher(x))
        weights = (0.13, 0.30, 0.25, 0.20, 0.12)
        return torch.cat([p.mul_(math.sqrt(w)).to(self.fast) for p, w in zip(parts, weights)], 1)

    def _pair(self, x):
        f = self._features(torch.cat((x, x.flip((2,))), 0))
        return torch.stack(f.chunk(2), 1).flatten(0, 1)

    def _kernel(self, a, b):
        dot = (a @ b.T).float().clamp_(-1, 1)
        k = ((dot - 1) * 5).exp_().addcmul_(dot, dot, value=0.4)
        return k.reshape(len(a) // 2, 2, len(b) // 2, 2).mean((1, 3))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fast = torch.float16 if self.device.type == "cuda" else torch.float32
        self.rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        self.pools = {}
        self.small = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 5, 1)), 64, 512)
        self.large = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 12, 2)), 128, 768)
        self.compress1 = self._compression(
            self._sample(X_train, lambda x: self._reduce(self._first(x), 4, 2)), 64)
        self.middle = self._dictionary(
            self._sample(X_train, lambda x: self._midpatch(self._first(x))), 160, 1024)
        self.compress2 = self._compression(
            self._sample(X_train, lambda x: self._reduce(self._mid(x), 3, 2)), 80)
        self.top = self._dictionary(
            self._sample(X_train, lambda x: self._toppatch(self._mid(x)), 7500, 9), 192, 1536)
        self._fit_fisher(self._sample(X_train, self._hog))

        n = len(labels)
        for i in range(0, n, 24):
            f = self._pair(self._images(X_train[i:i + 24]))
            if i == 0:
                self.bank = f.new_empty((2 * n, f.shape[1]))
            self.bank[2 * i:2 * i + len(f)].copy_(f)

        gram = torch.empty((n, n), device=self.device)
        step = 768
        for i in range(0, n, step):
            a = self.bank[2 * i:2 * (i + step)]
            for j in range(0, i + 1, step):
                k = self._kernel(a, self.bank[2 * j:2 * (j + step)])
                gram[i:i + step, j:j + step] = k
                if j < i:
                    gram[j:j + step, i:i + step] = k.T
        gram.diagonal().add_(0.05)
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
        labels = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(0, len(X), 16):
            f = self._pair(self._images(X[i:i + 16]))
            scores = self._kernel(f, self.bank) @ self.alpha
            labels[i:i + 16] = self.classes[scores.argmax(1).cpu().numpy()]
        return labels
