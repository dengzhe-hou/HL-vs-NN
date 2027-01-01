import math
import numpy as np
import torch


class Classifier:
    def _images(self, images):
        return torch.as_tensor(np.ascontiguousarray(images), device=self.device).float().mul_(1 / 255)

    @staticmethod
    def _patch(x, size, stride):
        p = x.unfold(1, size, stride).unfold(2, size, stride)
        return p.reshape(*p.shape[:3], -1)

    def _raw(self, x, size):
        p = self._patch(x, size, 2)
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.009).rsqrt()

    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min(1e-12).rsqrt()

    def _sample(self, images, transform, count=4800, per_image=24):
        ids = self.rng.choice(len(images), min(count, len(images)), replace=False)
        parts = []
        for start in range(0, len(ids), 40):
            x = self._images(images[ids[start:start + 40]])
            x[::2] = x[::2].flip((2,))
            p = transform(x).flatten(1, 2)
            positions = self.rng.integers(p.shape[1], size=(len(x), min(per_image, p.shape[1])))
            rows = torch.arange(len(x), device=self.device)[:, None]
            parts.append(p[rows, torch.as_tensor(positions, device=self.device)].contiguous())
        return torch.cat(parts).flatten(0, 1)

    @staticmethod
    def _pca(samples, dims, floor):
        offset = samples.mean(0)
        x = samples - offset
        cov = x.T @ x / max(1, len(x) - 1)
        values, axes = torch.linalg.eigh(cov)
        values = values[-dims:].clamp_min(0)
        proj = axes[:, -dims:] * (values + floor * values.mean() + 1e-7).rsqrt()
        return offset, proj.contiguous()

    def _dictionary(self, samples, dims, size):
        offset, proj = self._pca(samples, dims, 0.10)
        z = self._unit((samples - offset) @ proj)
        ids = self.rng.choice(len(z), min(len(z), size), replace=False)
        centers = z[ids]
        for _ in range(19):
            sums = torch.zeros_like(centers)
            base = centers.T.contiguous()
            for block in z.split(8192):
                index = (block @ base).argmax(1)
                sums.index_add_(0, index, block)
            centers = self._unit(torch.where(sums.abs().sum(1, keepdim=True) > 0, sums, centers))
        return offset, proj, centers.T.contiguous()

    def _code(self, x, model):
        offset, proj, centers = model
        sim = self._unit((x - offset) @ proj) @ centers
        return (sim - 0.53 * sim.amax(-1, keepdim=True)).clamp_min_(0)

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
                        masks.append(mask.flatten() / mask.sum().clamp_min(1e-9))
            self.pools[key] = torch.stack(masks)
        return self.pools[key] @ x.flatten(1, 2)

    def _spatial(self, x, grids):
        pooled = self._pool(x, grids).clamp_min_(0).sqrt_()
        return self._unit(self._unit(pooled).flatten(1))

    def _first(self, x):
        return self._code(self._raw(x, 6), self.small)

    @staticmethod
    def _cells(first):
        return first.reshape(len(first), 7, 2, 7, 2, first.shape[-1]).mean((2, 4)).sqrt_()

    def _higher(self, first):
        offset, proj = self.channel_pca
        return self._patch((self._cells(first) - offset) @ proj, 3, 1)

    def _hog(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1], (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1], (x[:, 2:] - x[:, :-2]) * 0.5,
                        x[:, -1:] - x[:, -2:-1]), 1)
        power = dx.square() + dy.square()
        ch = power.argmax(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, ch), dx.gather(-1, ch)) * (8 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        idx = lower.long().remainder_(8)
        mag = power.gather(-1, ch).sqrt_()
        bins = x.new_zeros((*x.shape[:3], 8))
        bins.scatter_add_(-1, idx, mag * (1 - frac))
        bins.scatter_add_(-1, (idx + 1) % 8, mag * frac)
        cells = torch.cat((bins, x), -1).reshape(-1, 8, 4, 8, 4, 11).mean((2, 4))
        hog = self._unit(self._patch(cells[..., :8], 3, 1) + 0.0005).sqrt_()
        return torch.cat((hog, self._patch(cells[..., 8:], 3, 1)), -1)

    @staticmethod
    def _mixture_params(mu, var, prior):
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(-1)
        return (mu * inv).T.contiguous(), (-0.5 * inv).T.contiguous(), bias

    def _fit_fisher(self, samples, dims, size):
        offset, proj = self._pca(samples, dims, 0.055)
        z = (samples - offset) @ proj
        z2 = z.square()
        k = min(len(z), size)
        mu = z[self.rng.choice(len(z), k, replace=False)]
        var = torch.ones_like(mu)
        prior = z.new_full((k,), 1 / k)
        for _ in range(27):
            linear, quadratic, bias = self._mixture_params(mu, var, prior)
            q = torch.softmax(z @ linear + z2 @ quadratic + bias, 1)
            counts = q.sum(0).clamp_min_(0.001)
            mu = (q.T @ z) / counts[:, None]
            var = ((q.T @ z2) / counts[:, None] - mu.square()).clamp_min_(0.07)
            prior = counts / counts.sum()
        return (offset, proj, mu, var.rsqrt(), prior.rsqrt(),
                *self._mixture_params(mu, var, prior))

    def _fisher(self, x, model):
        offset, proj, mu, inv_std, weight, linear, quadratic, bias = model
        z = (x - offset) @ proj
        q = torch.softmax(z @ linear + z.square() @ quadratic + bias, -1) * weight
        residual = (z.unsqueeze(-2) - mu) * inv_std
        first = self._pool((q.unsqueeze(-1) * residual).flatten(-2), (1, 2))
        second = self._pool((q.unsqueeze(-1) * (residual.square() - 1)).flatten(-2), (1, 2))
        fv = torch.cat((first, second * 0.70710678), -1)
        fv = fv.sign() * fv.abs().sqrt_()
        return self._unit(self._unit(fv).flatten(1))

    def _features(self, x):
        x = torch.cat((x, x.flip((2,))), 0)
        first = self._first(x)
        higher = self._higher(first)
        deep = self._code(higher, self.deep)
        large = self._code(self._raw(x, 12), self.large)
        parts = (
            self._spatial(first, (1, 2, 3)),
            self._spatial(large, (1, 2, 3)),
            self._spatial(deep, (1, 2, 3)),
            self._fisher(self._hog(x), self.hog_model),
            self._fisher(higher, self.deep_model),
        )
        out = []
        for part in parts:
            left, right = part.chunk(2)
            out.append((left + right).mul_(0.5).half())
        return out

    def _normalize(self, parts):
        features = []
        for p, (mean, gain), weight in zip(parts, self.scaling, self.weights):
            centered = (p.float() - mean) * gain
            features.append((self._unit(centered) * math.sqrt(weight)).half())
        return torch.cat(features, 1)

    def _kernel(self, a, b):
        if self.device.type == "cuda":
            dot = torch.mm(a, b.T, out_dtype=torch.float32)
        else:
            dot = a.float() @ b.float().T
        dot.clamp_(-1, 1)
        return (dot - 1).mul_(2.0).exp_().add_(dot, alpha=0.65).addcmul_(dot, dot, value=0.35)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_float32_matmul_precision("high")
        self.rng = np.random.default_rng(seed)
        self.pools = {}
        self.weights = (0.20, 0.21, 0.27, 0.12, 0.20)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)

        self.small = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 6)), 80, 1024)
        self.large = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 12)), 144, 1280)
        channels = self._sample(X_train, lambda x: self._cells(self._first(x)), 3200, 20)
        self.channel_pca = self._pca(channels, 72, 0.10)
        del channels
        higher = self._sample(X_train, lambda x: self._higher(self._first(x)))
        self.deep = self._dictionary(higher, 176, 2048)
        self.deep_model = self._fit_fisher(higher, 48, 64)
        del higher
        self.hog_model = self._fit_fisher(self._sample(X_train, self._hog), 40, 64)

        sample = self.rng.choice(n, min(n, 3072), replace=False)
        sums, squares = [], []
        for start in range(0, len(sample), 24):
            parts = self._features(self._images(X_train[sample[start:start + 24]]))
            if not sums:
                sums = [p.new_zeros(p.shape[1], dtype=torch.float32) for p in parts]
                squares = [torch.zeros_like(s) for s in sums]
            for i, p in enumerate(parts):
                v = p.float()
                sums[i].add_(v.sum(0))
                squares[i].add_(v.square().sum(0))
        self.scaling = []
        for total, square in zip(sums, squares):
            mean = total / len(sample)
            var = (square / len(sample) - mean.square()).clamp_min_(0)
            gain = (var + 0.25 * var.mean() + 1e-10).pow_(-0.22)
            self.scaling.append((mean, gain))

        for start in range(0, n, 24):
            f = self._normalize(self._features(self._images(X_train[start:start + 24])))
            if start == 0:
                self.bank = f.new_empty((n, f.shape[1]))
            self.bank[start:start + len(f)].copy_(f)

        gram = torch.empty((n, n), device=self.device)
        step = 1024
        for i in range(0, n, step):
            a = self.bank[i:i + step]
            for j in range(0, i + 1, step):
                b = self.bank[j:j + step]
                block = self._kernel(a, b)
                gram[i:i + step, j:j + step] = block
                if j != i:
                    gram[j:j + step, i:i + step] = block.T
        gram.diagonal().add_(0.11)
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
        for start in range(0, len(X), 24):
            f = self._normalize(self._features(self._images(X[start:start + 24])))
            scores = self._kernel(f, self.bank) @ self.alpha
            result[start:start + len(f)] = self.classes[scores.argmax(1).cpu().numpy()]
        return result
