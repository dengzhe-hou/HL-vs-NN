import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min(1e-16).rsqrt()

    def _images(self, x):
        if isinstance(x, np.ndarray) and not x.flags.c_contiguous:
            x = np.ascontiguousarray(x)
        return torch.as_tensor(x, device=self.device).float().mul_(1.0 / 255)

    def _windows(self, x, size, stride):
        side = x.shape[1]
        key = (side, size, stride)
        if key not in self.indices:
            center = torch.arange(0, side, stride, device=self.device)
            offset = torch.arange(size, device=self.device) - (size - 1) // 2
            pos = (center[:, None] + offset).abs()
            pos = torch.minimum(pos, 2 * side - 2 - pos)
            self.indices[key] = (
                pos[:, None, :, None] * side + pos[None, :, None, :]
            ).reshape(-1)
        width = (side + stride - 1) // stride
        return x.reshape(len(x), side * side, -1).index_select(
            1, self.indices[key]
        ).reshape(len(x), width * width, -1)

    def _pixels(self, x, size):
        p = self._windows(x, size, 1 if size == 6 else 2)
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.0025).rsqrt()

    def _pool(self, x, grid, spread):
        side = math.isqrt(x.shape[1])
        key = (side, grid, spread)
        if key not in self.pool_weights:
            pos = (torch.arange(side, device=self.device) + 0.5) * grid / side
            centers = torch.arange(grid, device=self.device) + 0.5
            w = (1 - (centers[:, None] - pos).abs() / spread).clamp_min_(0)
            w = w / w.sum(1, keepdim=True)
            self.pool_weights[key] = (
                w[:, None, :, None] * w[None, :, None, :]
            ).reshape(grid * grid, side * side)
        return self.pool_weights[key] @ x

    def _pca(self, x, dim, reg):
        mean = x.mean(0)
        v = x - mean
        cov = v.T @ v / len(v)
        values, vectors = torch.linalg.eigh(cov)
        values = values[-dim:].clamp_min(0)
        proj = vectors[:, -dim:] * (values + reg * values.mean() + 1e-7).rsqrt()
        return mean, proj.contiguous()

    def _subset(self, x, n):
        idx = torch.randperm(len(x), device=self.device, generator=self.generator)
        return x[idx[:n]]

    def _centroids(self, x, count, spherical):
        centers = self._subset(x, count)
        for _ in range(19):
            total = torch.zeros_like(centers)
            mass = centers.new_zeros(len(centers))
            penalty = 0 if spherical else 0.5 * centers.square().sum(1)
            for block in x.split(4096):
                ids = (block @ centers.T - penalty).argmax(1)
                total.index_add_(0, ids, block)
                mass.index_add_(0, ids, torch.ones_like(ids, dtype=x.dtype))
            centers = torch.where(mass[:, None] > 0,
                                  total / mass[:, None].clamp_min(1), centers)
            if spherical:
                centers = self._unit(centers)
        return centers

    @staticmethod
    def _gaussian(mu, var, prior):
        return ((mu / var).T.contiguous(), (-0.5 / var).T.contiguous(),
                prior.log() - 0.5 * (var.log() + mu.square() / var).sum(1))

    def _dictionary(self, sample, dim, count, moment, mixtures):
        mean, proj = self._pca(sample, dim, 0.12)
        x = (sample - mean) @ proj
        unit = self._unit(x)
        directions = self._centroids(unit, count, True).T.contiguous()
        threshold = 0.49 * torch.cat([
            (block @ directions).amax(1) for block in unit.split(4096)
        ]).median()
        z = x[:, -moment:].contiguous()
        mu = self._centroids(z, mixtures, False)
        var = z.var(0, unbiased=False).clamp_min(0.045).expand_as(mu).clone()
        prior = z.new_full((len(mu),), 1 / len(mu))
        for _ in range(14):
            a, b, bias = self._gaussian(mu, var, prior)
            mass = torch.zeros_like(prior)
            first = torch.zeros_like(mu)
            second = torch.zeros_like(mu)
            for block in z.split(8192):
                square = block.square()
                q = (block @ a + square @ b + bias).softmax(-1)
                mass += q.sum(0)
                first += q.T @ block
                second += q.T @ square
            denom = mass[:, None].clamp_min(1)
            mu = first / denom
            var = (second / denom - mu.square()).clamp_min_(0.045)
            prior = mass.clamp_min(1)
            prior /= prior.sum()
        return (mean, proj, directions, threshold, mu, var.rsqrt(),
                prior.rsqrt()[:, None], *self._gaussian(mu, var, prior))

    def _responses(self, x, model):
        mean, proj, directions, threshold = model[:4]
        z = (x - mean) @ proj
        act = (self._unit(z) @ directions - threshold).clamp_min_(0)
        return z, act

    def _parts(self, z, act, model, weight, fine_grid):
        mu, inv_std, inv_prior, a, b, bias = model[4:]
        v = z[..., -mu.shape[1]:].contiguous()
        square = v.square()
        q = (v @ a + square @ b + bias).softmax(-1)
        side = math.isqrt(v.shape[1])

        def tiles(t):
            return t.reshape(len(t), 2, side // 2, 2, side // 2, -1).transpose(
                2, 3
            ).reshape(len(t), 4, side * side // 4, -1)

        qt = tiles(q).transpose(-1, -2)
        mass = qt.sum(-1, keepdim=True)
        first = qt @ tiles(v)
        m = (first - mass * mu) * inv_std
        s = (qt @ tiles(square) - 2 * mu * first + mass * mu.square())
        s = s * inv_std.square() - mass
        fv = torch.cat((m, s * 0.70710678), -1) * inv_prior
        fv = self._unit((fv.sign() * fv.abs().sqrt()).flatten(2)).flatten(1)
        result = [self._unit(fv) * (0.74 * weight)]
        for grid, spread, scale in ((fine_grid, 1.15, 1.0), (2, 1.0, 0.55)):
            pooled = self._pool(act, grid, spread).clamp_min_(0).sqrt_()
            result.append(self._unit(self._unit(pooled).flatten(1)) * (weight * scale))
        return result

    def _base(self, images, parts=None):
        maps = []
        for size, model in zip((6, 10), self.base_models):
            z, act = self._responses(self._pixels(images, size), model)
            if parts is not None:
                parts.extend(self._parts(z, act, model, 1.0, 4))
            maps.append(self._pool(act, 16, 1.45).clamp_min_(0).sqrt_())
        return torch.cat(maps, -1)

    def _context(self, maps, pca):
        side = math.isqrt(maps.shape[1])
        mean, proj = pca
        x = ((maps - mean) @ proj).reshape(len(maps), side, side, -1)
        return self._windows(x, 3, 1)

    def _middle(self, maps, parts=None):
        z, act = self._responses(self._context(maps, self.base_pca), self.middle_model)
        if parts is not None:
            parts.extend(self._parts(z, act, self.middle_model, 1.4, 4))
        return self._pool(act, 8, 1.3).clamp_min_(0).sqrt_()

    def _encode(self, images):
        parts = []
        maps = self._base(images, parts)
        maps = self._middle(maps, parts)
        z, act = self._responses(self._context(maps, self.middle_pca), self.top_model)
        parts.extend(self._parts(z, act, self.top_model, 1.45, 3))
        rgb = images.reshape(len(images), 1024, 3)
        color = (self._pool(rgb, 4, 1.0) - 0.45).flatten(1)
        parts.append(0.30 * self._unit(color))
        return self._unit(torch.cat(parts, 1)).to(self.storage_dtype)

    def _collect(self, data, ids, function, per_batch):
        samples = []
        for start in range(0, len(ids), 24):
            x = self._images(data[ids[start:start + 24]])
            if (start // 24) % 2:
                x = x.flip((2,))
            local = function(x).flatten(0, 1)
            samples.append(self._subset(local, per_batch))
        return torch.cat(samples)

    def _kernel(self, x, y):
        if self.device.type == "cuda":
            d = torch.mm(x, y.T, out_dtype=torch.float32)
        else:
            d = x @ y.T
        d2 = d.square()
        return 0.14 * d + d2 * (0.30 + d2 * (0.40 + 0.16 * d2))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self.indices = {}
        self.pool_weights = {}
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        ids = np.random.default_rng(seed).permutation(n)[:3072]
        self.base_models = []
        for size, dim in ((6, 48), (10, 72)):
            local = self._collect(X_train, ids, lambda x: self._pixels(x, size), 896)
            self.base_models.append(self._dictionary(local, dim, 224, 20, 32))
            del local

        local = self._collect(X_train, ids, self._base, 768)
        self.base_pca = self._pca(local, 56, 0.18)
        del local
        local = self._collect(X_train, ids,
                              lambda x: self._context(self._base(x), self.base_pca), 896)
        self.middle_model = self._dictionary(local, 112, 576, 32, 36)
        del local
        local = self._collect(X_train, ids, lambda x: self._middle(self._base(x)), 768)
        self.middle_pca = self._pca(local, 64, 0.18)
        del local
        local = self._collect(
            X_train, ids, lambda x: self._context(self._middle(self._base(x)), self.middle_pca),
            896
        )
        self.top_model = self._dictionary(local, 128, 768, 32, 36)
        del local

        for start in range(0, n, 24):
            x = self._images(X_train[start:start + 24])
            vectors = self._encode(torch.cat((x, x.flip((2,))), 0))
            if start == 0:
                self.support = vectors.new_empty((2 * n, vectors.shape[1]))
            self.support[start:start + len(x)] = vectors[:len(x)]
            self.support[n + start:n + start + len(x)] = vectors[len(x):]
        gram = torch.empty((n, n), device=self.device)
        for start in range(0, n, 384):
            end = min(start + 384, n)
            block = self._kernel(self.support[start:end], self.support)
            block += self._kernel(self.support[n + start:n + end], self.support)
            gram[start:end] = (block[:, :n] + block[:, n:]) * 0.25
            del block
        gram.diagonal().add_(0.035)
        targets = gram.new_zeros((n, len(self.classes)))
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None].long(), 1)
        self.intercept = targets.mean(0)
        factor = torch.linalg.cholesky(gram)
        del gram
        alpha = torch.cholesky_solve(targets - self.intercept, factor)
        self.alpha = torch.cat((alpha, alpha), 0) * 0.25
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        out = []
        for start in range(0, len(X), 16):
            x = self._images(X[start:start + 16])
            features = self._encode(torch.cat((x, x.flip((2,))), 0))
            scores = self._kernel(features, self.support) @ self.alpha
            out.append((scores[:len(x)] + scores[len(x):] + self.intercept).argmax(1))
        return self.classes[torch.cat(out).cpu().numpy()]
