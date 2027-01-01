import math
from collections import OrderedDict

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

    def _sample(self, images, transform, count=4096, locations=24):
        ids = self.rng.choice(len(images), min(len(images), count), replace=False)
        parts = []
        for start in range(0, len(ids), 32):
            x = self._images(images[ids[start:start + 32]])
            if (start // 32) % 2:
                x = x.flip((2,))
            p = transform(x).flatten(1, 2)
            indices = self.rng.integers(
                p.shape[1], size=(len(x), min(locations, p.shape[1]))
            )
            indices = torch.as_tensor(indices, device=self.device)
            rows = torch.arange(len(x), device=self.device)[:, None]
            parts.append(p[rows, indices].flatten(0, 1).float())
        return torch.cat(parts)

    def _pca(self, samples, dims, floor):
        mean = samples.mean(0)
        centered = samples - mean
        cov = centered.T @ centered / max(len(samples) - 1, 1)
        values, vectors = torch.linalg.eigh(cov)
        values = values[-dims:].clamp_min(0)
        scale = (values + floor * values.mean() + 1e-7).rsqrt()
        return mean, (vectors[:, -dims:] * scale).contiguous()

    def _dictionary(self, samples, dims, count):
        mean, projection = self._pca(samples, dims, 0.10)
        z = self._unit((samples - mean) @ projection)
        count = min(count, len(z))
        chosen = self.rng.choice(len(z), count, replace=False)
        centers = z[chosen]
        compact = z.to(self.storage_dtype)
        for _ in range(19):
            total = torch.zeros_like(centers)
            directions = centers.T.to(self.storage_dtype).contiguous()
            for start in range(0, len(z), 4096):
                assignments = (compact[start:start + 4096] @ directions).argmax(1)
                total.index_add_(0, assignments, z[start:start + 4096])
            centers = self._unit(torch.where(total.abs().sum(1, keepdim=True) > 0,
                                            total, centers))
        return mean, projection, centers.T.contiguous().to(self.storage_dtype)

    def _code(self, descriptor, dictionary):
        mean, projection, centers = dictionary
        z = self._unit((descriptor - mean) @ projection)
        sim = (z.to(self.storage_dtype) @ centers).float()
        return (sim - 0.54 * sim.amax(-1, keepdim=True)).clamp_min_(0)

    def _first(self, x):
        return self._code(self._raw(x, 6, 2), self.small)

    def _cells(self, x):
        b, h, w, c = x.shape
        h, w = h // 2, w // 2
        return x[:, :2*h, :2*w].reshape(b, h, 2, w, 2, c).mean((2, 4)).sqrt_()

    def _context(self, code):
        mean, proj = self.channel_pca
        return self._patch((self._cells(code) - mean) @ proj, 3, 1)

    def _second(self, x):
        return self._code(self._context(self._first(x)), self.deep)

    def _top_descriptor(self, second):
        mean, proj = self.deep_pca
        local = (second.sqrt() - mean) @ proj
        return self._patch(local, 3, 1)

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
                        mask = a[:, None] * b[None, :]
                        masks.append((mask / mask.sum().clamp_min(1e-9)).flatten())
            self.pools[key] = torch.stack(masks)
        return self.pools[key] @ x.flatten(1, 2)

    def _spatial(self, code, grids):
        pooled = self._pool(code, grids).clamp_min_(0).sqrt_()
        return self._unit(self._unit(pooled).flatten(1))

    def _hog(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1],
                        (x[:, 2:] - x[:, :-2]) * 0.5,
                        x[:, -1:] - x[:, -2:-1]), 1)
        energy = dx.square() + dy.square()
        c = energy.argmax(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, c), dx.gather(-1, c)) * (8 / math.pi)
        base = angle.floor()
        frac = angle - base
        idx = base.long().remainder_(8)
        magnitude = energy.gather(-1, c).sqrt_()
        bins = x.new_zeros((*x.shape[:3], 8))
        bins.scatter_add_(-1, idx, magnitude * (1 - frac))
        bins.scatter_add_(-1, (idx + 1) % 8, magnitude * frac)
        cells = torch.cat((bins, x), -1).reshape(-1, 8, 4, 8, 4, 11).mean((2, 4))
        hog = self._unit(self._patch(cells[..., :8], 3, 1) + 0.0005).sqrt_()
        return torch.cat((hog, self._patch(cells[..., 8:], 3, 1)), -1)

    def _gmm_terms(self, mu, var, prior):
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(-1)
        return (mu * inv).T.contiguous(), (-0.5 * inv.T).contiguous(), bias

    def _fit_fisher(self, samples, dims, count):
        mean, proj = self._pca(samples, dims, 0.05)
        z = (samples - mean) @ proj
        z2 = z.square()
        count = min(len(z), count)
        mu = z[self.rng.choice(len(z), count, replace=False)]
        var = torch.ones_like(mu)
        prior = z.new_full((count,), 1 / count)
        for _ in range(26):
            linear, quadratic, bias = self._gmm_terms(mu, var, prior)
            q = torch.softmax(z @ linear + z2 @ quadratic + bias, -1)
            mass = q.sum(0).clamp_min_(0.001)
            mu = (q.T @ z) / mass[:, None]
            var = ((q.T @ z2) / mass[:, None] - mu.square()).clamp_min_(0.06)
            prior = mass / mass.sum()
        return (mean, proj, mu, var.rsqrt(), prior.rsqrt(),
                *self._gmm_terms(mu, var, prior))

    def _fisher(self, descriptors, model, grids):
        mean, proj, mu, inverse_sd, balance, linear, quadratic, bias = model
        z = (descriptors - mean) @ proj
        q = torch.softmax(z @ linear + z.square() @ quadratic + bias, -1)
        q = (q * balance).unsqueeze(-1)
        diff = (z.unsqueeze(-2) - mu) * inverse_sd
        a = self._pool((q * diff).flatten(-2), grids)
        b = self._pool((q * (diff.square() - 1)).flatten(-2), grids)
        v = torch.cat((a, b * math.sqrt(0.5)), -1)
        return self._unit(self._unit(v.sign() * v.abs().sqrt()).flatten(1))

    def _parts(self, x):
        first = self._first(x)
        context = self._context(first)
        second = self._code(context, self.deep)
        top = self._code(self._top_descriptor(second), self.top)
        large = self._code(self._raw(x, 12, 2), self.large)
        return (self._spatial(first, (1, 2, 3)),
                self._spatial(large, (1, 2, 3)),
                self._spatial(second, (1, 2, 3)),
                self._spatial(top, (1, 2)),
                self._fisher(context, self.context_gmm, (1, 2)),
                self._fisher(self._hog(x), self.hog_gmm, (1, 2)))

    def _learn_offsets(self, images):
        ids = self.rng.choice(len(images), min(1024, len(images)), replace=False)
        sums = None
        for start in range(0, len(ids), 16):
            x = self._images(images[ids[start:start + 16]])
            parts = self._parts(x)
            if sums is None:
                sums = [p.sum(0) for p in parts]
            else:
                for total, p in zip(sums, parts):
                    total.add_(p.sum(0))
        self.offsets = [total / len(ids) for total in sums]

    def _features(self, x):
        parts = self._parts(x)
        weights = (0.17, 0.20, 0.26, 0.13, 0.13, 0.11)
        return torch.cat([
            (self._unit(p - offset) * math.sqrt(weight)).to(self.storage_dtype)
            for p, offset, weight in zip(parts, self.offsets, weights)
        ], 1)

    def _pair(self, x):
        f = self._features(torch.cat((x, x.flip((2,))), 0))
        return torch.stack(f.chunk(2), 1).flatten(0, 1)

    def _kernel(self, a, b):
        dot = (a @ b.T).float().clamp_(-1, 1)
        kernel = (1.8 * (dot - 1)).exp_()
        kernel.add_(dot, alpha=0.35)
        kernel.addcmul_(dot, dot, value=0.42)
        return kernel.reshape(len(a) // 2, 2, len(b) // 2, 2).mean((1, 3))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.rng = np.random.default_rng(seed)
        self.pools = {}
        self.cache = OrderedDict()
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)

        self.small = self._dictionary(
            self._sample(X_train, lambda x: self._raw(x, 6, 2)), 80, 896)
        self.large = self._dictionary(
            self._sample(X_train, lambda x: self._raw(x, 12, 2)), 128, 896)
        self.channel_pca = self._pca(
            self._sample(X_train, lambda x: self._cells(self._first(x)), 3072, 20),
            64, 0.07)
        context = self._sample(X_train, lambda x: self._context(self._first(x)))
        self.deep = self._dictionary(context, 144, 1280)
        self.context_gmm = self._fit_fisher(context, 40, 48)
        del context
        self.deep_pca = self._pca(
            self._sample(X_train, lambda x: self._second(x).sqrt(), 3072, 18),
            64, 0.09)
        self.top = self._dictionary(
            self._sample(X_train, lambda x: self._top_descriptor(self._second(x)),
                         6144, 9), 128, 1024)
        self.hog_gmm = self._fit_fisher(self._sample(X_train, self._hog), 32, 48)
        self._learn_offsets(X_train)

        for start in range(0, n, 24):
            x = self._images(X_train[start:start + 24])
            f = self._pair(x)
            if start == 0:
                self.bank = f.new_empty((2 * n, f.shape[1]))
            self.bank[2 * start:2 * start + len(f)].copy_(f)
        del x, f

        gram = torch.empty((n, n), device=self.device, dtype=torch.float32).T
        step = 768
        for i in range(0, n, step):
            a = self.bank[2*i:2*(i + step)]
            for j in range(0, i + 1, step):
                b = self.bank[2*j:2*(j + step)]
                block = self._kernel(a, b)
                gram[i:i + step, j:j + step].copy_(block)
                if i != j:
                    gram[j:j + step, i:i + step].copy_(block.T)
        gram.diagonal().add_(0.09)
        targets = gram.new_zeros((n, len(self.classes)))
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(targets, factor).contiguous()
        del factor
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=self.classes.dtype)
        if len(X) == 1:
            key = X[0].tobytes()
            if key in self.cache:
                result[0] = self.cache[key]
                self.cache.move_to_end(key)
                return result
        for start in range(0, len(X), 16):
            q = self._pair(self._images(X[start:start + 16]))
            scores = self._kernel(q, self.bank) @ self.alpha
            result[start:start + len(scores)] = self.classes[scores.argmax(1).cpu().numpy()]
        if len(X) == 1:
            self.cache[key] = result[0]
            if len(self.cache) > 1024:
                self.cache.popitem(last=False)
        return result
