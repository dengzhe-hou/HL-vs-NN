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
        return torch.as_tensor(x, device=self.device).to(torch.float32) / 255.0

    def _windows(self, x, size, stride):
        side = x.shape[1]
        key = (side, size, stride)
        if key not in self.indices:
            centers = torch.arange(0, side, stride, device=self.device)
            offsets = torch.arange(size, device=self.device) - (size - 1) // 2
            pos = (centers[:, None] + offsets).abs()
            pos = torch.minimum(pos, 2 * side - 2 - pos)
            index = pos[:, None, :, None] * side + pos[None, :, None, :]
            self.indices[key] = index.flatten()
        return x.flatten(1, 2).index_select(1, self.indices[key]).reshape(
            len(x), ((side + stride - 1) // stride) ** 2, -1
        )

    def _raw(self, images, size):
        p = self._windows(images, size, 1 if size == 6 else 2)
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.0025).rsqrt()

    def _draw(self, x, count):
        flat = x.flatten(0, 1)
        idx = torch.randperm(len(flat), generator=self.generator, device=self.device)
        return flat[idx[:count]]

    def _pca(self, x, dim, regularizer):
        mean = x.mean(0)
        centered = x - mean
        cov = centered.T @ centered / len(x)
        values, vectors = torch.linalg.eigh(cov)
        values = values[-dim:].clamp_min(0)
        projection = vectors[:, -dim:] * (
            values + regularizer * values.mean() + 1e-7
        ).rsqrt()
        return mean, projection.contiguous()

    def _centers(self, x, count, spherical):
        if spherical:
            x = self._unit(x)
        idx = torch.randperm(len(x), generator=self.generator, device=self.device)
        centers = x[idx[:count]].clone()
        for _ in range(20):
            sums = torch.zeros_like(centers)
            mass = x.new_zeros(len(centers))
            penalty = 0 if spherical else 0.5 * centers.square().sum(1)
            for block in x.split(6144):
                nearest = (block @ centers.T - penalty).argmax(1)
                sums.index_add_(0, nearest, block)
                mass.index_add_(0, nearest, torch.ones_like(nearest, dtype=x.dtype))
            centers = torch.where(
                mass[:, None] > 1, sums / mass[:, None].clamp_min(1), centers
            )
            if spherical:
                centers = self._unit(centers)
        return centers

    @staticmethod
    def _gaussian(mu, var, prior):
        return (
            (mu / var).T.contiguous(),
            (-0.5 / var).T.contiguous(),
            prior.log() - 0.5 * (var.log() + mu.square() / var).sum(1),
        )

    def _model(self, sample, dim, directions, moment_dim):
        mean, projection = self._pca(sample, dim, 0.12)
        x = (sample - mean) @ projection
        dictionary = self._centers(x, directions, True).T.contiguous()
        best = torch.cat([
            (self._unit(block) @ dictionary).amax(1) for block in x.split(4096)
        ])
        threshold = best.median() * 0.49
        z = x[:, -moment_dim:].contiguous()
        mu = self._centers(z, 32, False)
        var = z.var(0, unbiased=False).clamp_min(0.04).expand_as(mu).clone()
        prior = z.new_full((len(mu),), 1.0 / len(mu))
        for _ in range(14):
            mass = torch.zeros_like(prior)
            first = torch.zeros_like(mu)
            second = torch.zeros_like(mu)
            a, b, bias = self._gaussian(mu, var, prior)
            for block in z.split(8192):
                square = block.square()
                q = (block @ a + square @ b + bias).softmax(-1)
                mass += q.sum(0)
                first += q.T @ block
                second += q.T @ square
            denom = mass[:, None].clamp_min(1)
            mu = first / denom
            var = (second / denom - mu.square()).clamp_min(0.045)
            prior = mass.clamp_min(1) / mass.clamp_min(1).sum()
        return (
            mean, projection, dictionary, threshold, mu, var, prior,
            *self._gaussian(mu, var, prior)
        )

    def _pool(self, x, grid, spread):
        side = math.isqrt(x.shape[1])
        key = (side, grid, spread)
        if key not in self.pools:
            t = (torch.arange(side, device=self.device) + 0.5) * grid / side
            c = torch.arange(grid, device=self.device) + 0.5
            weights = (1 - (c[:, None] - t).abs() / spread).clamp_min(0)
            weights /= weights.sum(1, keepdim=True)
            self.pools[key] = (
                weights[:, None, :, None] * weights[None, :, None, :]
            ).reshape(grid * grid, side * side)
        return self.pools[key] @ x

    def _responses(self, p, model):
        mean, projection, dictionary, threshold = model[:4]
        z = (p - mean) @ projection
        acts = (self._unit(z) @ dictionary - threshold).clamp_min_(0)
        return z, acts

    def _features(self, z, acts, model, grid):
        mu, var, prior, a, b, bias = model[4:]
        v = z[..., -mu.shape[1]:].contiguous()
        square = v.square()
        q = (v @ a + square @ b + bias).softmax(-1)
        side = math.isqrt(v.shape[1])

        def quadrants(t):
            return t.reshape(len(t), 2, side // 2, 2, side // 2, -1).transpose(
                2, 3
            ).reshape(len(t), 4, side * side // 4, -1)

        weights = quadrants(q).transpose(-1, -2)
        mass = weights.sum(-1, keepdim=True)
        first = weights @ quadrants(v)
        second = weights @ quadrants(square)
        m = (first - mass * mu) * var.rsqrt()
        s = (second - 2 * mu * first + mass * mu.square()) / var - mass
        fisher = torch.cat((m, s * 0.70710678), -1) * prior.rsqrt()[:, None]
        fisher = fisher.sign() * fisher.abs().sqrt()
        fv = self._unit(self._unit(fisher.flatten(2)).flatten(1))
        local = self._pool(acts, grid, 1.15).clamp_min(0).sqrt()
        coarse = self._pool(acts, 2, 1.0).clamp_min(0).sqrt()
        return torch.cat((
            0.72 * fv,
            self._unit(self._unit(local).flatten(1)),
            0.5 * self._unit(self._unit(coarse).flatten(1))
        ), 1)

    def _bottom(self, images, parts=None):
        maps = []
        for size, model in zip((6, 10), self.models):
            z, acts = self._responses(self._raw(images, size), model)
            if parts is not None:
                parts.append(self._features(z, acts, model, 4))
            maps.append(self._pool(acts, 16, 1.45).clamp_min(0).sqrt())
        return torch.cat(maps, -1)

    def _context(self, maps, pca):
        mean, projection = pca
        side = math.isqrt(maps.shape[1])
        x = ((maps - mean) @ projection).reshape(len(maps), side, side, -1)
        return self._windows(x, 3, 1)

    def _middle(self, maps, parts=None):
        z, acts = self._responses(self._context(maps, self.map_pca), self.upper)
        if parts is not None:
            parts.append(1.35 * self._features(z, acts, self.upper, 4))
        return self._pool(acts, 8, 1.25).clamp_min(0).sqrt()

    def _encode(self, images):
        parts = []
        maps = self._bottom(images, parts)
        maps = self._middle(maps, parts)
        z, acts = self._responses(self._context(maps, self.context_pca), self.top)
        parts.append(1.35 * self._features(z, acts, self.top, 3))
        rgb = images.reshape(len(images), 1024, 3)
        color = (self._pool(rgb, 4, 1.0) - 0.45).flatten(1)
        parts.append(0.32 * self._unit(color))
        return self._unit(torch.cat(parts, 1)).to(self.storage_dtype)

    @staticmethod
    def _kernel(x, y):
        dots = (x @ y.T).float()
        return dots * (0.15 + dots * (0.30 + 0.55 * dots.square()))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self.indices = {}
        self.pools = {}
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        ids = np.random.default_rng(seed).permutation(n)[:2048]

        def collect(transform, count):
            samples = []
            for start in range(0, len(ids), 16):
                batch = self._images(X_train[ids[start:start + 16]])
                samples.append(self._draw(transform(batch), count))
            return torch.cat(samples)

        self.models = []
        for size, dim in ((6, 48), (10, 64)):
            sample = collect(lambda batch: self._raw(batch, size), 768)
            self.models.append(self._model(sample, dim, 256, 20))
            del sample

        self.map_pca = self._pca(collect(self._bottom, 640), 64, 0.18)
        sample = collect(lambda batch: self._context(self._bottom(batch), self.map_pca), 768)
        self.upper = self._model(sample, 112, 640, 32)
        del sample

        def middle_maps(batch):
            return self._middle(self._bottom(batch))

        self.context_pca = self._pca(collect(middle_maps, 512), 64, 0.20)
        sample = collect(lambda batch: self._context(middle_maps(batch), self.context_pca), 640)
        self.top = self._model(sample, 128, 768, 32)
        del sample

        for start in range(0, n, 16):
            images = self._images(X_train[start:start + 16])
            features = self._encode(torch.cat((images, images.flip((2,))), 0))
            direct, mirror = features.chunk(2)
            if start == 0:
                self.direct = features.new_empty((n, features.shape[1]))
                self.mirror = torch.empty_like(self.direct)
            self.direct[start:start + len(images)] = direct
            self.mirror[start:start + len(images)] = mirror

        gram = torch.empty((n, n), device=self.device)
        for start in range(0, n, 256):
            sl = slice(start, min(n, start + 256))
            block = self._kernel(self.direct[sl], self.direct)
            block += self._kernel(self.mirror[sl], self.direct)
            block += self._kernel(self.direct[sl], self.mirror)
            block += self._kernel(self.mirror[sl], self.mirror)
            gram[sl] = block.mul_(0.25)
        del block
        gram.diagonal().add_(0.035)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, torch.as_tensor(labels, device=self.device).long()[:, None], 1)
        self.intercept = targets.mean(0)
        factor, info = torch.linalg.cholesky_ex(gram)
        if info.item():
            del factor
            gram.diagonal().add_(0.12)
            factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(targets - self.intercept, factor)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        result = []
        for start in range(0, len(X), 16):
            images = self._images(X[start:start + 16])
            features = self._encode(torch.cat((images, images.flip((2,))), 0))
            k = self._kernel(features, self.direct)
            k += self._kernel(features, self.mirror)
            direct, mirror = k.chunk(2)
            scores = ((direct + mirror) * 0.25) @ self.alpha + self.intercept
            result.append(scores.argmax(1))
        return self.classes[torch.cat(result).cpu().numpy()]
