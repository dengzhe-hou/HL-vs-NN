import math
import numpy as np
import torch


class Classifier:
    def _images(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).float().mul_(1 / 255)

    def _patch(self, x, size, stride):
        p = x.unfold(1, size, stride).unfold(2, size, stride)
        return p.reshape(*p.shape[:3], -1)

    def _unit(self, x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _raw(self, x, size):
        p = self._patch(x, size, 2)
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.009).rsqrt_()

    def _sample(self, images, transform, count=4608, per_image=22):
        ids = self.rng.choice(len(images), min(len(images), count), replace=False)
        parts = []
        for start in range(0, len(ids), 40):
            part = ids[start:start + 40]
            p = transform(self._images(images[part])).flatten(1, 2)
            indices = self.rng.integers(p.shape[1], size=(len(part), min(per_image, p.shape[1])))
            indices = torch.as_tensor(indices, device=self.device)
            rows = torch.arange(len(part), device=self.device)[:, None]
            parts.append(p[rows, indices].flatten(0, 1))
        return torch.cat(parts)

    def _pca(self, x, dims, floor, power=0.5):
        mean = x.mean(0)
        x = x - mean
        cov = (x.T @ x) / max(len(x) - 1, 1)
        values, vectors = torch.linalg.eigh(cov)
        values = values[-dims:].clamp_min_(0)
        scales = (values + floor * values.mean() + 1e-7).pow(-power)
        return mean, (vectors[:, -dims:] * scales).contiguous()

    def _dictionary(self, samples, dims, k):
        mean, proj = self._pca(samples, dims, 0.1)
        z = self._unit((samples - mean) @ proj)
        ids = self.rng.choice(len(z), min(len(z), k), replace=False)
        centers = z[ids].contiguous()
        for _ in range(18):
            total = torch.zeros_like(centers)
            for block in z.split(8192):
                assignment = (block @ centers.T).argmax(1)
                total.index_add_(0, assignment, block)
            centers = self._unit(torch.where(total.square().sum(1, keepdim=True) > 0,
                                              total, centers))
        return mean, proj, centers.T.contiguous()

    def _code(self, p, model):
        mean, proj, centers = model
        sim = self._unit((p - mean) @ proj) @ centers
        return (sim - 0.56 * sim.amax(-1, keepdim=True)).clamp_min_(0)

    def _small(self, x):
        return self._code(self._raw(x, 6), self.small)

    def _large(self, x):
        return self._code(self._raw(x, 12), self.large)

    def _reduce(self, x):
        b, h, w, c = x.shape
        h, w = h // 2, w // 2
        return x[:, :2*h, :2*w].reshape(b, h, 2, w, 2, c).mean((2, 4)).sqrt_()

    def _context(self, x, model, size):
        mean, proj = model
        return self._patch((self._reduce(x) - mean) @ proj, size, 1)

    def _middle(self, first):
        return self._code(self._context(first, self.first_pca, 3), self.middle)

    def _wide(self, large):
        return self._code(self._context(large, self.large_pca, 3), self.wide)

    def _last_input(self, middle):
        mean, proj = self.middle_pca
        return self._patch((middle.sqrt() - mean) @ proj, 3, 1)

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
        hog = self._unit(self._patch(cells[..., :8], 3, 1) + 0.0005).sqrt()
        return torch.cat((hog, self._patch(cells[..., 8:], 3, 1)), -1)

    def _gmm_params(self, mu, var, prior):
        inv = var.reciprocal()
        linear = (mu * inv).T.contiguous()
        quadratic = (-0.5 * inv.T).contiguous()
        bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(-1)
        return linear, quadratic, bias

    def _fit_fisher(self, samples):
        self.hog_pca = self._pca(samples, 32, 0.035)
        mean, proj = self.hog_pca
        z = (samples - mean) @ proj
        sq = z.square()
        k = min(40, len(z))
        mu = z[self.rng.choice(len(z), k, replace=False)]
        var = torch.ones_like(mu)
        prior = z.new_full((k,), 1 / k)
        for _ in range(24):
            linear, quadratic, bias = self._gmm_params(mu, var, prior)
            q = (z @ linear + sq @ quadratic + bias).softmax(-1)
            counts = q.sum(0).clamp_min_(0.001)
            mu = (q.T @ z) / counts[:, None]
            var = ((q.T @ sq) / counts[:, None] - mu.square()).clamp_min_(0.055)
            prior = counts / counts.sum()
        self.gmm = (*self._gmm_params(mu, var, prior), mu, var.rsqrt(), prior.rsqrt())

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
                        m = a[:, None] * b[None, :]
                        masks.append((m / m.sum().clamp_min(1e-8)).flatten())
            self.pools[key] = torch.stack(masks)
        return self.pools[key] @ x.flatten(1, 2)

    def _fisher(self, x):
        mean, proj = self.hog_pca
        z = (self._hog(x) - mean) @ proj
        linear, quadratic, bias, mu, scale, weight = self.gmm
        q = (z @ linear + z.square() @ quadratic + bias).softmax(-1) * weight
        residual = (z.unsqueeze(-2) - mu) * scale
        q = q.unsqueeze(-1)
        a = self._pool((q * residual).flatten(-2), (1, 2))
        b = self._pool((q * (residual.square() - 1)).flatten(-2), (1, 2))
        f = torch.cat((a, b * 0.70710678), -1)
        return self._unit(self._unit(f.sign() * f.abs().sqrt()).flatten(1))

    def _spatial(self, x, grids):
        p = self._pool(x, grids).clamp_min_(0).sqrt_()
        return self._unit(self._unit(p).flatten(1))

    def _parts(self, x):
        first = self._small(x)
        middle = self._middle(first)
        large = self._large(x)
        wide = self._wide(large)
        last = self._code(self._last_input(middle), self.last)
        return (self._spatial(first, (1, 2, 3)), self._spatial(large, (1, 2, 3)),
                self._spatial(middle, (1, 2, 3)), self._spatial(wide, (1, 2)),
                self._spatial(last, (1, 2)), self._fisher(x))

    def _pair(self, x):
        x = torch.stack((x, x.flip((2,))), dim=1).flatten(0, 1)
        parts = self._parts(x)
        weights = (0.15, 0.15, 0.25, 0.18, 0.15, 0.12)
        return torch.cat([(self._unit(p - m) * math.sqrt(w)).half()
                          for p, m, w in zip(parts, self.means, weights)], 1)

    def _kernel(self, a, b):
        dot = (a @ b.T).float().clamp_(-1, 1)
        k = ((dot - 1) * 2.1).exp_()
        k.add_(dot, alpha=0.45)
        k.addcmul_(dot, dot, value=0.3)
        return k.reshape(len(a)//2, 2, len(b)//2, 2).mean((1, 3))

    def _scores(self, x):
        q = self._pair(x)
        return self._kernel(q, self.bank) @ self.alpha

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
        self.small = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 6)), 80, 896)
        self.large = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 12)), 128, 768)
        self.first_pca = self._pca(self._sample(X_train, lambda x: self._reduce(self._small(x)),
                                                3072, 18), 64, 0.12)
        self.large_pca = self._pca(self._sample(X_train, lambda x: self._reduce(self._large(x)),
                                                3072, 18), 56, 0.12)
        self.middle = self._dictionary(self._sample(
            X_train, lambda x: self._context(self._small(x), self.first_pca, 3)), 160, 1536)
        self.wide = self._dictionary(self._sample(
            X_train, lambda x: self._context(self._large(x), self.large_pca, 3)), 144, 1024)
        self.middle_pca = self._pca(self._sample(
            X_train, lambda x: self._middle(self._small(x)).sqrt_(), 3072, 16), 80, 0.16)
        self.last = self._dictionary(self._sample(
            X_train, lambda x: self._last_input(self._middle(self._small(x))), 5400, 9), 160, 1280)
        self._fit_fisher(self._sample(X_train, self._hog))

        ids = self.rng.choice(n, min(n, 2048), replace=False)
        sums = None
        for start in range(0, len(ids), 32):
            x = self._images(X_train[ids[start:start + 32]])
            parts = self._parts(torch.cat((x, x.flip((2,))), 0))
            if sums is None:
                sums = [p.sum(0) for p in parts]
            else:
                for s, p in zip(sums, parts):
                    s.add_(p.sum(0))
        self.means = [s / (2 * len(ids)) for s in sums]
        del parts, sums
        for start in range(0, n, 32):
            f = self._pair(self._images(X_train[start:start + 32]))
            if start == 0:
                self.bank = f.new_empty((2*n, f.shape[1]))
            self.bank[2*start:2*start + len(f)].copy_(f)
        gram = torch.empty((n, n), device=self.device)
        step = 768
        for i in range(0, n, step):
            a = self.bank[2*i:2*(i + step)]
            for j in range(0, i + 1, step):
                k = self._kernel(a, self.bank[2*j:2*(j + step)])
                gram[i:i+step, j:j+step] = k
                if i != j:
                    gram[j:j+step, i:i+step] = k.T
        gram.diagonal().add_(0.14)
        rhs = gram.new_zeros((n, len(self.classes)))
        rhs.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(rhs, factor).contiguous()
        del factor
        self.graph = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            self.input_buffer = torch.empty((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
            self.input_buffer.copy_(torch.as_tensor(np.ascontiguousarray(X_train[:1])))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._scores(self.input_buffer.float().mul_(1 / 255)).argmax(1)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output_buffer = self._scores(self.input_buffer.float().mul_(1 / 255)).argmax(1)
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            if self.graph is None:
                idx = self._scores(self._images(X[i:i + 1])).argmax(1).item()
            else:
                self.input_buffer.copy_(torch.as_tensor(np.ascontiguousarray(X[i:i + 1])))
                self.graph.replay()
                idx = self.output_buffer.item()
            labels[i] = self.classes[idx]
        return labels
