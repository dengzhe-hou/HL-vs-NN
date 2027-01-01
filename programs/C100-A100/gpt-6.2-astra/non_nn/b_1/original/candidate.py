import math
import numpy as np
import torch


class Classifier:
    def _images(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).float().mul_(1 / 255)

    def _patch(self, x, size, stride):
        p = x.unfold(1, size, stride).unfold(2, size, stride)
        return p.reshape(*p.shape[:3], -1)

    def _raw(self, x, size, stride):
        p = self._patch(x, size, stride)
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.009).rsqrt()

    def _unit(self, x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _sample(self, images, transform, count=4800, per_image=24):
        ids = self.rng.choice(len(images), min(count, len(images)), replace=False)
        parts = []
        for start in range(0, len(ids), 32):
            x = self._images(images[ids[start:start + 32]])
            if (start // 32) % 2:
                x = x.flip((2,))
            p = transform(x).flatten(1, 2)
            index = self.rng.integers(p.shape[1], size=(len(x), min(per_image, p.shape[1])))
            rows = torch.arange(len(x), device=self.device)[:, None]
            parts.append(p[rows, torch.as_tensor(index, device=self.device)].flatten(0, 1))
        return torch.cat(parts)

    def _pca(self, samples, dims, floor):
        mean = samples.mean(0)
        centered = samples - mean
        cov = centered.T @ centered / max(len(samples) - 1, 1)
        val, axes = torch.linalg.eigh(cov)
        val = val[-dims:].clamp_min(0)
        proj = axes[:, -dims:] * (val + floor * val.mean() + 1e-8).rsqrt()
        return mean, proj.contiguous()

    def _dictionary(self, samples, dims, k):
        mean, proj = self._pca(samples, dims, 0.12)
        z = self._unit((samples - mean) @ proj)
        k = min(k, len(z))
        centers = z[self.rng.choice(len(z), k, replace=False)].contiguous()
        for _ in range(18):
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
        return (sim - 0.54 * sim.amax(-1, keepdim=True)).clamp_min_(0)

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
                        mask = a[:, None] * b[None, :]
                        masks.append((mask / mask.sum().clamp_min(1e-9)).flatten())
            self.pools[key] = torch.stack(masks)
        return self.pools[key] @ x.flatten(1, 2)

    def _spatial(self, x, grids):
        v = self._pool(x, grids).clamp_min_(0).sqrt_()
        return self._unit(self._unit(v).flatten(1))

    def _first(self, x):
        return self._code(self._raw(x, 6, 2), self.small)

    def _reduce(self, code):
        b, h, w, c = code.shape
        h, w = h // 2, w // 2
        return code[:, :2*h, :2*w].reshape(b, h, 2, w, 2, c).mean((2, 4)).sqrt_()

    def _project(self, x, pca):
        return (x - pca[0]) @ pca[1]

    def _mid_input(self, x):
        return self._patch(self._project(self._reduce(self._first(x)), self.channels), 3, 1)

    def _mid(self, x):
        return self._code(self._mid_input(x), self.middle)

    def _hog(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        0.5 * (x[:, :, 2:] - x[:, :, :-2]),
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1],
                        0.5 * (x[:, 2:] - x[:, :-2]),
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
        hog = self._unit(self._patch(cells[..., :8], 3, 1) + 0.0005).sqrt_()
        return torch.cat((hog, self._patch(cells[..., 8:], 3, 1)), -1)

    def _gaussian_params(self, mu, var, prior):
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(-1)
        return (mu * inv).T.contiguous(), (-0.5 * inv).T.contiguous(), bias

    def _responsibility(self, z, params):
        linear, quadratic, bias = params
        return (z @ linear + z.square() @ quadratic + bias).softmax(-1)

    def _fit_fisher(self, samples):
        self.hog_pca = self._pca(samples, 32, 0.035)
        z = self._project(samples, self.hog_pca)
        k = min(48, len(z))
        mu = z[self.rng.choice(len(z), k, replace=False)]
        var = torch.ones_like(mu)
        prior = z.new_full((k,), 1 / k)
        zz = z.square()
        for _ in range(24):
            q = self._responsibility(z, self._gaussian_params(mu, var, prior))
            counts = q.sum(0).clamp_min_(1e-3)
            mu = (q.T @ z) / counts[:, None]
            var = ((q.T @ zz) / counts[:, None] - mu.square()).clamp_min_(0.055)
            prior = counts / counts.sum()
        self.gaussian = self._gaussian_params(mu, var, prior)
        self.fisher_stats = mu, var.rsqrt(), prior.rsqrt()

    def _fisher(self, x):
        z = self._project(self._hog(x), self.hog_pca)
        mu, scale, weight = self.fisher_stats
        q = self._responsibility(z, self.gaussian) * weight
        d = (z.unsqueeze(-2) - mu) * scale
        a = self._pool((q.unsqueeze(-1) * d).flatten(-2), (1, 2))
        b = self._pool((q.unsqueeze(-1) * (d.square() - 1)).flatten(-2), (1, 2))
        v = torch.cat((a, b * math.sqrt(0.5)), -1)
        return self._unit(self._unit(v.sign() * v.abs().sqrt()).flatten(1))

    def _texture(self, x):
        z = self._unit(x).flatten(1, 2)
        cov = z.transpose(1, 2) @ z
        v = cov[:, self.tri[0], self.tri[1]]
        return self._unit(v.sign() * v.abs().sqrt())

    def _features(self, x):
        first = self._first(x)
        ch = self._project(self._reduce(first), self.channels)
        mid = self._code(self._patch(ch, 3, 1), self.middle)
        upper = self._project(mid.sqrt(), self.upper_channels)
        deep = self._code(self._patch(upper, 3, 1), self.deep)
        large = self._code(self._raw(x, 12, 2), self.large)
        parts = ((self._spatial(first, (1, 2, 3)), 0.18),
                 (self._spatial(large, (1, 2, 3)), 0.19),
                 (self._spatial(mid, (1, 2, 3)), 0.27),
                 (self._spatial(deep, (1, 2)), 0.17),
                 (self._texture(ch), 0.055),
                 (self._fisher(x), 0.135))
        return torch.cat([p.mul_(math.sqrt(w)).half() for p, w in parts], 1)

    def _pair(self, x):
        f = self._features(torch.cat((x, x.flip((2,))), 0))
        return torch.stack(f.chunk(2, dim=0), 1).flatten(0, 1)

    def _kernel(self, a, b):
        dot = (a @ b.T).float().clamp_(-1, 1)
        k = ((dot - 1) * 6.0).exp_()
        k.addcmul_(dot, dot, value=0.32)
        return k.reshape(len(a)//2, 2, len(b)//2, 2).mean((1, 3))

    def _shift(self, x, offsets):
        axis = torch.arange(32, device=self.device)
        y = (axis + offsets[:, 0:1]).abs()
        u = (axis + offsets[:, 1:2]).abs()
        y = torch.minimum(y, 62 - y)
        u = torch.minimum(u, 62 - u)
        return x[torch.arange(len(x), device=self.device)[:, None, None],
                 y[:, :, None], u[:, None, :]]

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rng = np.random.default_rng(seed)
        self.pools = {}
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.small = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 6, 2)),
                                      80, 768)
        self.large = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 12, 2)),
                                      120, 768)
        self.channels = self._pca(self._sample(X_train, lambda x: self._reduce(self._first(x)),
                                               3200, 18), 72, 0.09)
        self.tri = torch.triu_indices(self.channels[1].shape[1], self.channels[1].shape[1],
                                      device=self.device)
        self.middle = self._dictionary(self._sample(X_train, self._mid_input), 160, 1152)
        self.upper_channels = self._pca(self._sample(X_train, lambda x: self._mid(x).sqrt(),
                                                     3600, 16), 80, 0.12)
        self.deep = self._dictionary(
            self._sample(X_train, lambda x: self._patch(
                self._project(self._mid(x).sqrt(), self.upper_channels), 3, 1), 7200, 9),
            144, 1024)
        self._fit_fisher(self._sample(X_train, self._hog))
        for start in range(0, n, 32):
            x = self._images(X_train[start:start + 32])
            f = self._pair(x).float().mul_(0.5)
            offsets = torch.as_tensor(self.rng.integers(-2, 3, size=(len(x), 2)),
                                      device=self.device)
            f.add_(self._pair(self._shift(x, offsets)), alpha=0.25)
            f.add_(self._pair(self._shift(x, -offsets)), alpha=0.25)
            f = self._unit(f).half()
            if start == 0:
                self.bank = f.new_empty((2*n, f.shape[1]))
            self.bank[2*start:2*start + len(f)].copy_(f)

        gram = torch.empty((n, n), device=self.device)
        step = 768
        for i in range(0, n, step):
            a = self.bank[2*i:2*(i+step)]
            for j in range(0, i+1, step):
                k = self._kernel(a, self.bank[2*j:2*(j+step)])
                gram[i:i+step, j:j+step] = k
                if j < i:
                    gram[j:j+step, i:i+step] = k.T
        gram.diagonal().add_(0.075)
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
        for i in range(0, len(X), 16):
            x = self._images(X[i:i + 16])
            q = self._pair(x).float().mul_(0.5)
            offset = torch.tensor([[1, -1]], device=self.device).expand(len(x), 2)
            q.add_(self._pair(self._shift(x, offset)), alpha=0.25)
            q.add_(self._pair(self._shift(x, -offset)), alpha=0.25)
            scores = self._kernel(self._unit(q).half(), self.bank) @ self.alpha
            result[i:i + len(x)] = self.classes[scores.argmax(1).cpu().numpy()]
        return result
