import math
import numpy as np
import torch


class Classifier:
    def _images(self, images):
        return torch.as_tensor(np.ascontiguousarray(images), device=self.device).float().div_(255)

    def _patch(self, x, size, stride):
        p = x.unfold(1, size, stride).unfold(2, size, stride)
        return p.reshape(*p.shape[:3], -1)

    def _raw(self, x, size, stride):
        p = self._patch(x, size, stride)
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.008).rsqrt()

    def _sample(self, images, transform, count=4800, per_image=24, balanced=False):
        if balanced:
            ids = np.concatenate([
                self.rng.choice(group, min(len(group), count), replace=False)
                for group in self.groups
            ])
        else:
            ids = self.rng.choice(len(images), min(count, len(images)), replace=False)
        parts = []
        for start in range(0, len(ids), 48):
            x = self._images(images[ids[start:start + 48]])
            p = transform(x).flatten(1, 2)
            m = min(per_image, p.shape[1])
            if m == p.shape[1]:
                parts.append(p.flatten(0, 1))
            else:
                j = self.rng.integers(p.shape[1], size=(len(x), m))
                parts.append(p[torch.arange(len(x), device=self.device)[:, None],
                               torch.as_tensor(j, device=self.device)].flatten(0, 1))
        return torch.cat(parts), m

    def _pca(self, samples, dims, floor):
        mean = samples.mean(0)
        cov = mean.new_zeros((len(mean), len(mean)))
        for block in samples.split(8192):
            v = block - mean
            cov.addmm_(v.T, v)
        values, axes = torch.linalg.eigh(cov / max(1, len(samples) - 1))
        values = values[-dims:].clamp_min(0)
        scale = (values + floor * values.mean() + 1e-7).rsqrt()
        return mean, (axes[:, -dims:] * scale).contiguous()

    def _unit(self, x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _centers(self, z, k, iterations):
        k = min(len(z), k)
        centers = z[self.rng.choice(len(z), k, replace=False)].contiguous()
        for _ in range(iterations):
            total = torch.zeros_like(centers)
            counts = z.new_zeros(k)
            for block in z.split(8192):
                scores = block @ centers.T
                ids = scores.argmax(1)
                total.index_add_(0, ids, block)
                counts.index_add_(0, ids, torch.ones_like(ids, dtype=z.dtype))
            centers = self._unit(torch.where(counts[:, None] > 0, total, centers))
        return centers

    def _dictionary(self, samples, dims, k, floor=0.12):
        mean, proj = self._pca(samples, dims, floor)
        z = self._unit((samples - mean) @ proj)
        centers = self._centers(z, k, 19)
        return mean, proj, centers.T.contiguous()

    def _code(self, p, model):
        mean, proj, centers = model
        z = self._unit((p - mean) @ proj)
        s = z @ centers
        return (s - 0.54 * s.amax(-1, keepdim=True)).clamp_min_(0)

    def _pool(self, x, grids):
        h, w = x.shape[1:3]
        key = h, w, grids
        if key not in self.pools:
            y = (torch.arange(h, device=self.device) + 0.5) / h
            u = (torch.arange(w, device=self.device) + 0.5) / w
            masks = []
            for g in grids:
                for i in range(g):
                    a = (1 - (g * y - i - 0.5).abs()).clamp_min(0)
                    for j in range(g):
                        b = (1 - (g * u - j - 0.5).abs()).clamp_min(0)
                        mask = a[:, None] * b
                        masks.append((mask / mask.sum().clamp_min(1e-9)).flatten())
            self.pools[key] = torch.stack(masks)
        return self.pools[key] @ x.flatten(1, 2)

    def _spatial(self, code, grids):
        pooled = self._pool(code, grids).clamp_min_(0).sqrt_()
        return self._unit(self._unit(pooled).flatten(1))

    def _small(self, x):
        return self._code(self._raw(x, 6, 2), self.small)

    def _cells(self, a):
        return a.reshape(len(a), 7, 2, 7, 2, a.shape[-1]).mean((2, 4)).sqrt_()

    def _higher(self, a):
        mean, proj = self.channel_pca
        return self._patch((self._cells(a) - mean) @ proj, 3, 1)

    def _context(self, code):
        mean, proj = self.context_pca
        p = (code.sqrt() - mean) @ proj
        return self._patch(p, 3, 1)

    def _deep(self, x):
        return self._code(self._higher(self._small(x)), self.deep)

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
        hog = self._unit(self._patch(cells[..., :8], 3, 1) + 0.0005).sqrt_()
        return torch.cat((hog, self._patch(cells[..., 8:], 3, 1)), -1)

    def _gmm_terms(self, mu, var, prior):
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(-1)
        return (mu * inv).T.contiguous(), (-0.5 * inv).T.contiguous(), bias

    def _responsibility(self, z, terms):
        a, b, bias = terms
        return torch.softmax(z @ a + z.square() @ b + bias, -1)

    def _fit_fisher(self, samples):
        self.hog_pca = self._pca(samples, 32, 0.035)
        mean, proj = self.hog_pca
        z = (samples - mean) @ proj
        k = min(48, len(z))
        mu = z[self.rng.choice(len(z), k, replace=False)]
        var = torch.ones_like(mu)
        prior = z.new_full((k,), 1 / k)
        z2 = z.square()
        for _ in range(27):
            q = self._responsibility(z, self._gmm_terms(mu, var, prior))
            counts = q.sum(0).clamp_min_(0.001)
            mu = (q.T @ z) / counts[:, None]
            var = ((q.T @ z2) / counts[:, None] - mu.square()).clamp_min_(0.055)
            prior = counts / counts.sum()
        self.gmm = self._gmm_terms(mu, var, prior), mu, var.rsqrt(), prior.rsqrt()

    def _fisher(self, x):
        mean, proj = self.hog_pca
        z = (self._hog(x) - mean) @ proj
        terms, mu, scale, weight = self.gmm
        q = (self._responsibility(z, terms) * weight).unsqueeze(-1)
        diff = (z.unsqueeze(-2) - mu) * scale
        first = self._pool((q * diff).flatten(-2), (1, 2))
        second = self._pool((q * (diff.square() - 1)).flatten(-2), (1, 2))
        v = torch.cat((first, second * 0.70710678), -1)
        return self._unit(self._unit(v.sign() * v.abs().sqrt()).flatten(1))

    def _pair(self, x):
        x = torch.cat((x, x.flip((2,))), 0)
        first = self._small(x)
        deep = self._code(self._higher(first), self.deep)
        context = self._code(self._context(deep), self.context)
        large = self._code(self._raw(x, 12, 2), self.large)
        parts = (
            (self._spatial(first, (1, 2, 3)), 0.17),
            (self._spatial(large, (1, 2, 3)), 0.20),
            (self._spatial(deep, (1, 2, 3)), 0.27),
            (self._spatial(context, (1, 2)), 0.23),
            (self._fisher(x), 0.13),
        )
        f = torch.cat([v.mul_(math.sqrt(w)).half() for v, w in parts], 1)
        return torch.stack(f.chunk(2), 1).flatten(0, 1)

    def _kernel(self, a, b):
        if self.device.type == "cuda":
            dot = torch.mm(a, b.T, out_dtype=torch.float32)
        else:
            dot = a.float() @ b.float().T
        dot.clamp_(-1, 1)
        k = ((dot - 1) * 5.5).exp_()
        k.addcmul_(dot, dot, value=0.35)
        return k.reshape(len(a) // 2, 2, len(b) // 2, 2).mean((1, 3))

    def _scores(self, x):
        q = self._pair(x)
        return self._kernel(q, self.bank) @ self.alpha

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.graph = None
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        self.rng = np.random.default_rng(seed)
        self.pools = {}
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.groups = [np.flatnonzero(labels == c) for c in range(len(self.classes))]

        def sample(transform, count=4800, per_image=24):
            return self._sample(X_train, transform, count, per_image)[0]

        self.small = self._dictionary(sample(lambda x: self._raw(x, 6, 2)), 72, 896)
        self.large = self._dictionary(sample(lambda x: self._raw(x, 12, 2)), 128, 896)
        self.channel_pca = self._pca(sample(lambda x: self._cells(self._small(x)), 3000, 16),
                                     64, 0.08)
        self.deep = self._dictionary(sample(lambda x: self._higher(self._small(x))),
                                     160, 1280, 0.1)
        self.context_pca = self._pca(sample(lambda x: self._deep(x).sqrt(), 3500, 16),
                                     64, 0.1)
        samples, m = self._sample(X_train, lambda x: self._context(self._deep(x)),
                                  min(96, max(1, 10000 // len(self.classes))), 9, True)
        mean, proj = self._pca(samples, 160, 0.15)
        z = self._unit((samples - mean) @ proj)
        del samples
        centers = [self._centers(z, 640, 16)]
        offset = 0
        per_class = min(96, max(1, 10000 // len(self.classes)))
        for group in self.groups:
            end = offset + min(len(group), per_class) * m
            centers.append(self._centers(z[offset:end], 12, 12))
            offset = end
        self.context = mean, proj, torch.cat(centers).T.contiguous()
        del z, centers
        self._fit_fisher(sample(self._hog))

        for start in range(0, n, 32):
            f = self._pair(self._images(X_train[start:start + 32]))
            if start == 0:
                self.bank = f.new_empty((2 * n, f.shape[1]))
            self.bank[2 * start:2 * start + len(f)].copy_(f)
        del f
        gram = torch.empty((n, n), device=self.device, dtype=torch.float32)
        step = 768
        for i in range(0, n, step):
            a = self.bank[2*i:2*(i+step)]
            for j in range(0, i + 1, step):
                b = self.bank[2*j:2*(j+step)]
                k = self._kernel(a, b)
                gram[i:i+step, j:j+step].copy_(k)
                if j < i:
                    gram[j:j+step, i:i+step].copy_(k.T)
        gram.diagonal().add_(0.055)
        rhs = gram.new_zeros((n, len(self.classes)))
        rhs.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(rhs, factor).contiguous()
        del factor
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            self.input_buffer = torch.empty((1, 32, 32, 3), device=self.device,
                                            dtype=torch.uint8)
            self.input_buffer.copy_(torch.as_tensor(np.ascontiguousarray(X_train[:1])))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._scores(self.input_buffer.float().div_(255)).argmax(1)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.output_buffer = self._scores(self.input_buffer.float().div_(255)).argmax(1)
            self.graph = graph
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            image = X[i:i + 1]
            if self.graph is None:
                label = self._scores(self._images(image)).argmax(1).item()
            else:
                self.input_buffer.copy_(torch.as_tensor(np.ascontiguousarray(image)),
                                        non_blocking=True)
                self.graph.replay()
                label = self.output_buffer.item()
            result[i] = self.classes[label]
        return result
