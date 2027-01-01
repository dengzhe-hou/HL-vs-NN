import math
import numpy as np
import torch


class Classifier:
    def _images(self, images):
        x = torch.as_tensor(np.ascontiguousarray(images), device=self.device)
        return x.float().mul_(1.0 / 255.0)

    def _patch(self, x, size, stride):
        p = x.unfold(1, size, stride).unfold(2, size, stride)
        return p.reshape(*p.shape[:3], -1)

    def _raw(self, x, size, stride):
        p = self._patch(x, size, stride)
        p = p - p.mean(-1, keepdim=True)
        return p * torch.rsqrt(p.square().mean(-1, keepdim=True) + 0.012)

    def _sample(self, images, transform, count=3600, per_image=24):
        ids = self.rng.choice(len(images), min(count, len(images)), replace=False)
        parts = []
        for start in range(0, len(ids), 64):
            x = self._images(images[ids[start:start + 64]])
            p = transform(x).flatten(1, 2)
            index = self.rng.integers(p.shape[1], size=(len(x), min(per_image, p.shape[1])))
            index = torch.as_tensor(index, device=self.device)
            rows = torch.arange(len(x), device=self.device)[:, None]
            parts.append(p[rows, index].flatten(0, 1))
        return torch.cat(parts)

    def _pca(self, samples, dims, floor):
        mean = samples.mean(0)
        centered = samples - mean
        cov = centered.T @ centered / max(1, len(samples) - 1)
        values, axes = torch.linalg.eigh(cov)
        values = values[-dims:].clamp_min(0)
        axes = axes[:, -dims:]
        scale = (values + floor * values.mean().clamp_min(1e-7) + 1e-8).rsqrt()
        return mean, (axes * scale).contiguous()

    def _unit(self, x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True).clamp_min(1e-12))

    def _dictionary(self, samples, dims, k):
        mean, proj = self._pca(samples, dims, 0.12)
        z = self._unit((samples - mean) @ proj)
        k = min(k, len(z))
        index = self.rng.choice(len(z), k, replace=False)
        centers = z[index].contiguous()
        for _ in range(15):
            total = torch.zeros_like(centers)
            for block in z.split(8192):
                assignment = (block @ centers.T).argmax(1)
                total.index_add_(0, assignment, block)
            centers = self._unit(torch.where(total.abs().sum(1, keepdim=True) > 0,
                                               total, centers))
        return mean, proj, centers.T.contiguous()

    def _code(self, p, model):
        mean, proj, centers = model
        z = self._unit((p - mean) @ proj)
        sim = z @ centers
        threshold = 0.53 * sim.amax(-1, keepdim=True)
        return (sim - threshold).clamp_min_(0)

    def _pool(self, x, grids):
        key = (x.shape[1], x.shape[2], grids)
        if key not in self.pools:
            h, w, _ = key
            y = (torch.arange(h, device=self.device) + 0.5) / h
            u = (torch.arange(w, device=self.device) + 0.5) / w
            masks = []
            for g in grids:
                for i in range(g):
                    for j in range(g):
                        a = (1 - (g * y - i - 0.5).abs()).clamp_min(0)
                        b = (1 - (g * u - j - 0.5).abs()).clamp_min(0)
                        mask = a[:, None] * b[None, :]
                        masks.append((mask / mask.sum().clamp_min(1e-9)).flatten())
            self.pools[key] = torch.stack(masks)
        return self.pools[key] @ x.flatten(1, 2)

    def _spatial_code(self, code, grids):
        v = self._pool(code, grids).clamp_min_(0).sqrt_()
        return self._unit(self._unit(v).flatten(1))

    def _higher(self, code):
        b, h, w, c = code.shape
        h, w = h // 2, w // 2
        a = code[:, :2*h, :2*w].reshape(b, h, 2, w, 2, c).mean((2, 4)).sqrt_()
        mean, projection = self.channel_pca
        a = (a - mean) @ projection
        return self._patch(a, 3, 1)

    def _hog(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1],
                        (x[:, 2:] - x[:, :-2]) * 0.5,
                        x[:, -1:] - x[:, -2:-1]), 1)
        mag2 = dx.square() + dy.square()
        channel = mag2.argmax(-1, keepdim=True)
        gx = dx.gather(-1, channel)
        gy = dy.gather(-1, channel)
        angle = torch.atan2(gy, gx) * (8.0 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        idx = lower.long().remainder_(8)
        mag = mag2.gather(-1, channel).sqrt_()
        bins = x.new_zeros((*x.shape[:3], 8))
        bins.scatter_add_(-1, idx, mag * (1 - frac))
        bins.scatter_add_(-1, (idx + 1) % 8, mag * frac)
        cells = torch.cat((bins, x), -1).reshape(-1, 8, 4, 8, 4, 11).mean((2, 4))
        hog = self._patch(cells[..., :8], 3, 1)
        hog = self._unit(hog + 0.0005).sqrt()
        color = self._patch(cells[..., 8:], 3, 1)
        return torch.cat((hog, color), -1)

    def _responsibility(self, z, g):
        mu, var, prior = g
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(-1)
        return torch.softmax(z @ (mu * inv).T - 0.5 * (z.square() @ inv.T) + bias, -1)

    def _fit_fisher(self, samples):
        self.hog_pca = self._pca(samples, 32, 0.035)
        mean, proj = self.hog_pca
        z = (samples - mean) @ proj
        k = min(48, len(z))
        mu = z[self.rng.choice(len(z), k, replace=False)]
        var = torch.ones_like(mu)
        prior = z.new_full((k,), 1.0 / k)
        for _ in range(22):
            q = self._responsibility(z, (mu, var, prior))
            counts = q.sum(0).clamp_min_(0.001)
            mu = (q.T @ z) / counts[:, None]
            var = ((q.T @ z.square()) / counts[:, None] - mu.square()).clamp_min_(0.055)
            prior = counts / counts.sum()
        self.gmm = mu, var, prior

    def _fisher(self, x):
        mean, proj = self.hog_pca
        z = (self._hog(x) - mean) @ proj
        mu, var, prior = self.gmm
        q = self._responsibility(z, self.gmm) * prior.rsqrt()
        diff = (z.unsqueeze(-2) - mu) * var.rsqrt()
        a = self._pool((q.unsqueeze(-1) * diff).flatten(-2), (1, 2))
        b = self._pool((q.unsqueeze(-1) * (diff.square() - 1)).flatten(-2), (1, 2))
        v = torch.cat((a, b * 0.70710678), -1)
        v = v.sign() * v.abs().sqrt()
        return self._unit(self._unit(v).flatten(1))

    def _features(self, x):
        first = self._code(self._raw(x, 6, 2), self.small)
        higher = self._code(self._higher(first), self.deep)
        large = self._code(self._raw(x, 12, 2), self.large)
        parts = (self._spatial_code(first, (1, 2, 3)),
                 self._spatial_code(large, (1, 2, 3)),
                 self._spatial_code(higher, (1, 2)),
                 self._fisher(x))
        weights = (0.26, 0.25, 0.31, 0.18)
        return torch.cat([p.mul_(math.sqrt(w)).half() for p, w in zip(parts, weights)], 1)

    def _pair(self, x):
        f = self._features(torch.cat((x, x.flip((2,))), 0))
        return torch.stack(f.chunk(2, dim=0), 1).flatten(0, 1)

    def _kernel(self, a, b):
        dot = (a @ b.T).float().clamp_(-1, 1)
        nonlinear = torch.exp((dot - 1) * 4.5)
        nonlinear.addcmul_(dot, dot, value=0.45)
        return nonlinear.reshape(len(a)//2, 2, len(b)//2, 2).mean((1, 3))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rng = np.random.default_rng(seed)
        self.pools = {}
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        small_patches = lambda x: self._raw(x, 6, 2)
        large_patches = lambda x: self._raw(x, 12, 2)
        self.small = self._dictionary(self._sample(X_train, small_patches), 72, 768)
        self.large = self._dictionary(self._sample(X_train, large_patches), 112, 768)

        def small_codes(x):
            return self._code(small_patches(x), self.small)

        def channel_samples(x):
            a = small_codes(x)
            return a.reshape(len(x), 7, 2, 7, 2, a.shape[-1]).mean((2, 4)).sqrt_()

        self.channel_pca = self._pca(self._sample(X_train, channel_samples, 2400, 20), 48, 0.08)
        self.deep = self._dictionary(self._sample(X_train, lambda x: self._higher(small_codes(x))),
                                     128, 1024)
        self._fit_fisher(self._sample(X_train, self._hog))
        for start in range(0, n, 32):
            f = self._pair(self._images(X_train[start:start + 32]))
            if start == 0:
                self.bank = f.new_empty((2*n, f.shape[1]))
            self.bank[2*start:2*start + len(f)].copy_(f)
        gram = torch.empty((n, n), device=self.device)
        step = 768
        for i in range(0, n, step):
            a = self.bank[2*i:2*(i+step)]
            for j in range(0, i+1, step):
                b = self.bank[2*j:2*(j+step)]
                k = self._kernel(a, b)
                gram[i:i+step, j:j+step] = k
                if j < i:
                    gram[j:j+step, i:i+step] = k.T
        gram.diagonal().add_(0.06)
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
        if len(X) == 0:
            return self.classes[:0].copy()
        indices = []
        for start in range(0, len(X), 32):
            q = self._pair(self._images(X[start:start + 32]))
            scores = self._kernel(q, self.bank) @ self.alpha
            indices.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(indices)]
