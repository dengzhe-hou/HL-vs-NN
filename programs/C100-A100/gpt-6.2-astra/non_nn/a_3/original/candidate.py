import math
import numpy as np
import torch


class Classifier:
    def _images(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).float().mul_(1 / 255)

    def _unit(self, x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-10).rsqrt_()

    def _patch(self, x, size, stride):
        p = x.unfold(1, size, stride).unfold(2, size, stride)
        return p.reshape(*p.shape[:3], -1)

    def _reflect(self, x, pad):
        key = (x.shape[1], pad)
        if key not in self.indices:
            n = x.shape[1]
            idx = torch.arange(-pad, n + pad, device=self.device)
            idx = idx.remainder(2 * n - 2)
            self.indices[key] = torch.minimum(idx, 2 * n - 2 - idx)
        idx = self.indices[key]
        return x.index_select(1, idx).index_select(2, idx)

    def _raw(self, x, size):
        p = self._patch(self._reflect(x, (size - 2) // 2), size, 2)
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.009).rsqrt_()

    def _sample(self, images, transform, count=4200, per=24):
        ids = self.rng.choice(len(images), min(len(images), count), replace=False)
        out = []
        for start in range(0, len(ids), 24):
            x = self._images(images[ids[start:start + 24]])
            a = transform(x).flatten(1, 2)
            positions = self.rng.integers(a.shape[1], size=(len(x), min(per, a.shape[1])))
            rows = torch.arange(len(x), device=self.device)[:, None]
            out.append(a[rows, torch.as_tensor(positions, device=self.device)].flatten(0, 1))
        return torch.cat(out)

    def _pca(self, x, dims, floor):
        mean = x.mean(0)
        cov = x.new_zeros((x.shape[1], x.shape[1]))
        for block in x.split(8192):
            z = block - mean
            cov.addmm_(z.T, z)
        values, axes = torch.linalg.eigh(cov.div_(max(len(x) - 1, 1)))
        values = values[-dims:].clamp_min_(0)
        proj = axes[:, -dims:] * (values + floor * values.mean() + 1e-7).rsqrt()
        return mean, proj.contiguous()

    def _dict(self, x, dims, k, threshold):
        mean, proj = self._pca(x, dims, 0.11)
        z = self._unit((x - mean) @ proj)
        k = min(k, len(z))
        centers = z[self.rng.choice(len(z), k, replace=False)]
        for _ in range(17):
            total = torch.zeros_like(centers)
            for block in z.split(4096):
                nearest = (block @ centers.T).argmax(1)
                total.index_add_(0, nearest, block)
            centers = self._unit(torch.where(total.square().sum(1, keepdim=True) > 0,
                                             total, centers))
        return mean, proj, centers.T.contiguous(), threshold

    def _code(self, x, model):
        mean, proj, atoms, threshold = model
        sim = self._unit((x - mean) @ proj) @ atoms
        return (sim - threshold * sim.amax(-1, keepdim=True)).clamp_min_(0)

    def _down(self, x):
        b, h, w, c = x.shape
        return x.reshape(b, h // 2, 2, w // 2, 2, c).mean((2, 4)).sqrt_()

    def _first(self, x):
        return self._code(self._raw(x, 6), self.small), self._code(self._raw(x, 12), self.large)

    def _joint(self, first, large):
        blocks = []
        for a, (mean, proj) in zip((first, large), self.channel):
            blocks.append((self._down(a) - mean) @ proj)
        return self._patch(self._reflect(torch.cat(blocks, -1), 1), 3, 1)

    def _middle(self, x):
        return self._code(self._joint(*self._first(x)), self.middle)

    def _top_input(self, mid):
        mean, proj = self.mid_channel
        a = (self._down(mid) - mean) @ proj
        return self._patch(self._reflect(a, 1), 3, 1)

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
                        if g == 1:
                            m = x.new_ones(h, w)
                        else:
                            m = ((1 - (y * g - i - 0.5).abs()).clamp_min(0)[:, None]
                                 * (1 - (u * g - j - 0.5).abs()).clamp_min(0))
                        masks.append(m.flatten() / m.sum().clamp_min(1e-8))
            self.pools[key] = torch.stack(masks)
        return self.pools[key] @ x.flatten(1, 2)

    def _spatial(self, x, grids):
        p = self._pool(x, grids).clamp_min_(0).sqrt_()
        return self._unit(self._unit(p).flatten(1))

    def _hog(self, x):
        p = self._reflect(x, 1)
        dx = p[:, 1:-1, 2:] - p[:, 1:-1, :-2]
        dy = p[:, 2:, 1:-1] - p[:, :-2, 1:-1]
        power = dx.square() + dy.square()
        idx = power.argmax(-1, keepdim=True)
        mag = power.gather(-1, idx).sqrt_()
        angle = torch.atan2(dy.gather(-1, idx), dx.gather(-1, idx)) * (8 / math.pi)
        floor = angle.floor()
        f = angle - floor
        i = floor.long().remainder_(8)
        bins = x.new_zeros((*x.shape[:3], 8))
        bins.scatter_add_(-1, i, mag * (1 - f))
        bins.scatter_add_(-1, (i + 1) % 8, mag * f)
        a = torch.cat((bins, x), -1).reshape(len(x), 8, 4, 8, 4, 11).mean((2, 4))
        h = self._unit(self._patch(a[..., :8], 3, 1) + 0.001).sqrt_()
        return torch.cat((h, self._patch(a[..., 8:], 3, 1)), -1)

    def _gaussian(self, mu, var, prior):
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
        return (mu * inv).T.contiguous(), (-0.5 * inv.T).contiguous(), bias

    def _fit_gmm(self, x):
        self.hog_proj = self._pca(x, 32, 0.035)
        mean, proj = self.hog_proj
        z = (x - mean) @ proj
        zz = z.square()
        k = min(48, len(z))
        mu = z[self.rng.choice(len(z), k, replace=False)]
        var = torch.ones_like(mu)
        prior = z.new_full((k,), 1 / k)
        for _ in range(24):
            a, b, bias = self._gaussian(mu, var, prior)
            q = (z @ a + zz @ b + bias).softmax(1)
            count = q.sum(0).clamp_min_(0.001)
            mu = (q.T @ z) / count[:, None]
            var = ((q.T @ zz) / count[:, None] - mu.square()).clamp_min_(0.055)
            prior = count / count.sum()
        self.gauss = self._gaussian(mu, var, prior)
        self.moments = mu, var.rsqrt(), prior.rsqrt()

    def _fisher(self, x):
        mean, proj = self.hog_proj
        z = (self._hog(x) - mean) @ proj
        a, b, bias = self.gauss
        mu, invstd, weight = self.moments
        q = ((z @ a + z.square() @ b + bias).softmax(-1) * weight).unsqueeze(-1)
        d = (z.unsqueeze(-2) - mu) * invstd
        first = self._pool((q * d).flatten(-2), (1, 2))
        second = self._pool((q * (d.square() - 1)).flatten(-2), (1, 2))
        v = torch.cat((first, second * math.sqrt(0.5)), -1)
        return self._unit(self._unit(v.sign() * v.abs().sqrt()).flatten(1))

    def _features(self, x):
        first, large = self._first(x)
        mid = self._code(self._joint(first, large), self.middle)
        top = self._code(self._top_input(mid), self.top)
        return [self._spatial(first, (2, 3)), self._spatial(large, (2, 3)),
                self._spatial(mid, (1, 2, 3)), self._spatial(top, (1, 2)),
                self._fisher(x)]

    def _pair(self, x):
        a = self._features(torch.cat((x, x.flip((2,))), 0))
        vectors = []
        for p, center, w in zip(a, self.centers, (0.16, 0.18, 0.30, 0.23, 0.13)):
            vectors.append(self._unit(p - center).mul_(math.sqrt(w)).half())
        v = torch.cat(vectors, 1)
        return torch.stack(v.chunk(2), dim=1).flatten(0, 1)

    def _kernel(self, x, y):
        dot = (x @ y.T).float().clamp_(-1, 1)
        k = torch.exp((dot - 1) * 2.6)
        k.add_(dot, alpha=0.50)
        k.addcmul_(dot, dot, value=0.40)
        return k.reshape(len(x) // 2, 2, len(y) // 2, 2).mean((1, 3))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        self.indices = {}
        self.pools = {}
        self.rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.small = self._dict(self._sample(X_train, lambda x: self._raw(x, 6)),
                                72, 768, 0.54)
        self.large = self._dict(self._sample(X_train, lambda x: self._raw(x, 12)),
                                112, 768, 0.54)
        self.channel = []
        for size, model in ((6, self.small), (12, self.large)):
            patches = self._sample(X_train, lambda x: self._down(self._code(self._raw(x, size), model)),
                                   2600, 20)
            self.channel.append(self._pca(patches, 48, 0.10))
            del patches
        self.middle = self._dict(self._sample(X_train, lambda x: self._joint(*self._first(x))),
                                 160, 1536, 0.50)
        self.mid_channel = self._pca(self._sample(X_train, lambda x: self._down(self._middle(x)),
                                                  3200, 16), 88, 0.12)
        self.top = self._dict(self._sample(X_train, lambda x: self._top_input(self._middle(x)),
                                           5200, 16), 160, 1536, 0.45)
        self._fit_gmm(self._sample(X_train, self._hog))
        ids = self.rng.choice(n, min(n, 1536), replace=False)
        sums = None
        for start in range(0, len(ids), 24):
            x = self._images(X_train[ids[start:start + 24]])
            p = self._features(torch.cat((x, x.flip((2,))), 0))
            if sums is None:
                sums = [a.sum(0) for a in p]
            else:
                for s, a in zip(sums, p):
                    s.add_(a.sum(0))
        self.centers = [s / (2 * len(ids)) for s in sums]
        for start in range(0, n, 24):
            f = self._pair(self._images(X_train[start:start + 24]))
            if start == 0:
                self.bank = f.new_empty(2 * n, f.shape[1])
            self.bank[2 * start:2 * start + len(f)].copy_(f)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gram = torch.empty((n, n), device=self.device)
        step = 640
        for i in range(0, n, step):
            a = self.bank[2 * i:2 * (i + step)]
            for j in range(0, i + 1, step):
                b = self.bank[2 * j:2 * (j + step)]
                k = self._kernel(a, b)
                gram[i:i + step, j:j + step].copy_(k)
                if j < i:
                    gram[j:j + step, i:i + step].copy_(k.T)
        gram.diagonal().add_(0.11)
        rhs = gram.new_zeros(n, len(self.classes))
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
        for start in range(0, len(X), 16):
            query = self._pair(self._images(X[start:start + 16]))
            scores = self._kernel(query, self.bank) @ self.alpha
            result[start:start + len(scores)] = self.classes[scores.argmax(1).cpu().numpy()]
        return result
