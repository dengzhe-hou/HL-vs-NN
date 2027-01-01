import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min_(1e-8)

    def _images(self, x):
        if isinstance(x, np.ndarray) and not x.flags.c_contiguous:
            x = np.ascontiguousarray(x)
        return torch.as_tensor(x, device=self.device).float() * (1.0 / 255.0)

    def _perm(self, n, k):
        return torch.randperm(n, generator=self.generator, device=self.device)[:k]

    def _windows(self, x, size, stride):
        side = x.shape[1]
        key = (side, size, stride)
        if key not in self.indices:
            centers = torch.arange(0, side, stride, device=self.device)
            offsets = torch.arange(size, device=self.device) - (size - 1) // 2
            p = (centers[:, None] + offsets).abs()
            p = torch.minimum(p, 2 * side - 2 - p)
            self.indices[key] = (
                p[:, None, :, None] * side + p[None, :, None, :]
            ).reshape(-1)
        patches = x.flatten(1, 2).index_select(1, self.indices[key])
        return patches.reshape(len(x), ((side + stride - 1) // stride) ** 2, -1)

    def _raw(self, images, size):
        p = self._windows(images, size, 1 if size == 6 else 2)
        p -= p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.0025).rsqrt()

    def _pool(self, x, grid, spread):
        side = math.isqrt(x.shape[1])
        key = (side, grid, spread)
        if key not in self.pools:
            t = (torch.arange(side, device=self.device) + 0.5) * grid / side
            c = torch.arange(grid, device=self.device) + 0.5
            w = (1 - (c[:, None] - t).abs() / spread).clamp_min_(0)
            w /= w.sum(1, keepdim=True)
            self.pools[key] = (w[:, None, :, None] * w[None, :, None, :]).reshape(
                grid * grid, side * side
            ).contiguous()
        return self.pools[key] @ x

    def _pca(self, x, dim, regularizer):
        mean = x.mean(0)
        x = x - mean
        cov = x.T @ x / len(x)
        values, vectors = torch.linalg.eigh(cov)
        values = values[-dim:].clamp_min(0)
        projection = vectors[:, -dim:] * (
            values + regularizer * values.mean() + 1e-7
        ).rsqrt()
        projection = projection.contiguous()
        return projection, (-mean @ projection).contiguous()

    def _centers(self, x, count, spherical):
        if spherical:
            x = self._unit(x)
        centers = x[self._perm(len(x), count)].clone()
        for _ in range(19):
            sums = torch.zeros_like(centers)
            counts = centers.new_zeros(len(centers))
            penalty = 0 if spherical else 0.5 * centers.square().sum(1)
            for block in x.split(8192):
                idx = (block @ centers.T - penalty).argmax(1)
                counts.index_add_(0, idx, torch.ones_like(idx, dtype=x.dtype))
                sums.index_add_(0, idx, block)
            centers = torch.where(
                counts[:, None] > 1, sums / counts[:, None].clamp_min(1), centers
            )
            if spherical:
                centers = self._unit(centers)
        return centers

    @staticmethod
    def _gaussian(mu, var, prior):
        return (
            (mu / var).T.contiguous(),
            (-0.5 / var).T.contiguous(),
            prior.log() - 0.5 * (var.log() + mu.square() / var).sum(1)
        )

    def _model(self, sample, dim, count, moment_dim):
        projection, offset = self._pca(sample, dim, 0.12)
        x = sample @ projection + offset
        directions = self._centers(x, count, True).T.contiguous()
        peaks = torch.cat([
            (self._unit(block) @ directions).amax(1) for block in x.split(4096)
        ])
        threshold = peaks.median() * 0.49
        z = x[:, -moment_dim:].contiguous()
        mu = self._centers(z, 32, False)
        var = z.var(0, unbiased=False).clamp_min(0.02).expand_as(mu).clone()
        prior = mu.new_full((len(mu),), 1 / len(mu))
        for _ in range(14):
            a, b, bias = self._gaussian(mu, var, prior)
            mass = torch.zeros_like(prior)
            first = torch.zeros_like(mu)
            second = torch.zeros_like(mu)
            for v in z.split(8192):
                v2 = v.square()
                q = (v @ a + v2 @ b + bias).softmax(-1)
                mass += q.sum(0)
                first += q.T @ v
                second += q.T @ v2
            denom = mass[:, None].clamp_min(1)
            mu = first / denom
            var = (second / denom - mu.square()).clamp_min(0.045)
            prior = mass.clamp_min(1)
            prior /= prior.sum()
        return (projection, offset, directions, threshold, mu, var.reciprocal(),
                prior.rsqrt()[:, None], *self._gaussian(mu, var, prior))

    def _responses(self, p, model):
        projection, offset, directions, threshold = model[:4]
        z = p @ projection + offset
        acts = (self._unit(z) @ directions - threshold).clamp_min_(0)
        return z, acts

    def _features(self, z, acts, model, weight, grid):
        mu, precision, scale, a, b, bias = model[4:]
        v = z[..., -mu.shape[1]:].contiguous()
        v2 = v.square()
        q = (v @ a + v2 @ b + bias).softmax(-1)
        side = math.isqrt(v.shape[1])

        def quadrants(x):
            return x.reshape(len(x), 2, side // 2, 2, side // 2, -1).transpose(
                2, 3
            ).reshape(len(x), 4, side * side // 4, -1)

        qt = quadrants(q).transpose(-1, -2)
        mass = qt.sum(-1, keepdim=True)
        first = qt @ quadrants(v)
        second = qt @ quadrants(v2)
        m = (first - mass * mu) * precision.sqrt()
        s = (second - 2 * mu * first + mass * mu.square()) * precision - mass
        fisher = torch.cat((m, s * 0.70710678), -1) * scale
        fv = self._unit((fisher.sign() * fisher.abs().sqrt()).flatten(2)).flatten(1)
        local = self._pool(acts, grid, 1.15).clamp_min_(0).sqrt_()
        coarse = self._pool(acts, 2, 1.0).clamp_min_(0).sqrt_()
        return [
            self._unit(fv) * (weight * 0.72),
            self._unit(self._unit(local).flatten(1)) * weight,
            self._unit(self._unit(coarse).flatten(1)) * (weight * 0.50)
        ]

    def _lower(self, images, parts=None):
        maps = []
        for size, model in zip((6, 10), self.lower):
            z, acts = self._responses(self._raw(images, size), model)
            if parts is not None:
                parts.extend(self._features(z, acts, model, 1.0, 4))
            maps.append(self._pool(acts, 16, 1.45).clamp_min_(0).sqrt_())
        return torch.cat(maps, -1)

    def _neighborhood(self, maps, pca):
        side = math.isqrt(maps.shape[1])
        projection, offset = pca
        compressed = (maps @ projection + offset).reshape(len(maps), side, side, -1)
        return self._windows(compressed, 3, 1)

    def _mid_maps(self, maps, parts=None):
        p = self._neighborhood(maps, self.lower_pca)
        z, acts = self._responses(p, self.middle)
        if parts is not None:
            parts.extend(self._features(z, acts, self.middle, 1.4, 4))
        return self._pool(acts, 8, 1.2).clamp_min_(0).sqrt_()

    def _encode(self, images):
        parts = []
        maps = self._mid_maps(self._lower(images, parts), parts)
        z, acts = self._responses(self._neighborhood(maps, self.middle_pca), self.top)
        parts.extend(self._features(z, acts, self.top, 1.25, 3))
        rgb = images.reshape(len(images), 1024, 3)
        color = (self._pool(rgb, 4, 1.0) - 0.45).flatten(1)
        parts.append(0.32 * self._unit(color))
        return self._unit(torch.cat(parts, 1)).to(self.storage_dtype)

    def _sample(self, images, indices, extract, per_batch):
        chunks = []
        for start in range(0, len(indices), 16):
            batch = self._images(images[indices[start:start + 16]])
            x = extract(batch).flatten(0, 1)
            chunks.append(x[self._perm(len(x), per_batch)])
        return torch.cat(chunks)

    def _kernel(self, x, bank):
        if self.storage_dtype == torch.float16:
            dots = torch.mm(x, bank.T, out_dtype=torch.float32)
        else:
            dots = x @ bank.T
        return dots * (0.2 + dots * (0.3 + 0.5 * dots.square()))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self.indices = {}
        self.pools = {}
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        ids = np.random.default_rng(seed).permutation(n)[:2048]
        self.lower = []
        for size, dim in ((6, 48), (10, 64)):
            sample = self._sample(X_train, ids, lambda x: self._raw(x, size), 768)
            self.lower.append(self._model(sample, dim, 192, 20))
            del sample

        sample = self._sample(X_train, ids, self._lower, 640)
        self.lower_pca = self._pca(sample, 56, 0.18)
        del sample
        sample = self._sample(
            X_train, ids, lambda x: self._neighborhood(self._lower(x), self.lower_pca), 768
        )
        self.middle = self._model(sample, 112, 512, 32)
        del sample

        def middle_maps(x):
            return self._mid_maps(self._lower(x))

        sample = self._sample(X_train, ids, middle_maps, 512)
        self.middle_pca = self._pca(sample, 64, 0.16)
        del sample
        sample = self._sample(
            X_train, ids, lambda x: self._neighborhood(middle_maps(x), self.middle_pca), 640
        )
        self.top = self._model(sample, 128, 640, 32)
        del sample

        for start in range(0, n, 24):
            images = self._images(X_train[start:start + 24])
            features = self._encode(torch.cat((images, images.flip((2,))), 0))
            if start == 0:
                self.bank = features.new_empty((2 * n, features.shape[1]))
            self.bank[start:start + len(images)] = features[:len(images)]
            self.bank[n + start:n + start + len(images)] = features[len(images):]

        gram = torch.empty((n, n), device=self.device)
        for start in range(0, n, 256):
            end = min(start + 256, n)
            kernel = self._kernel(self.bank[start:end], self.bank)
            kernel += self._kernel(self.bank[n + start:n + end], self.bank)
            gram[start:end] = (kernel[:, :n] + kernel[:, n:]) * 0.25
        del kernel
        gram.diagonal().add_(0.032)
        targets = gram.new_zeros((n, len(self.classes)))
        targets.scatter_(1, torch.as_tensor(labels, device=self.device).long()[:, None], 1)
        self.intercept = targets.mean(0)
        factor, info = torch.linalg.cholesky_ex(gram)
        if info.item():
            del factor
            gram.diagonal().add_(0.10)
            factor = torch.linalg.cholesky(gram)
        del gram
        alpha = torch.cholesky_solve(targets - self.intercept, factor)
        self.dual = torch.cat((alpha, alpha), dim=0) * 0.25
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        predicted = []
        for start in range(0, len(X), 16):
            images = self._images(X[start:start + 16])
            features = self._encode(torch.cat((images, images.flip((2,))), 0))
            kernel = self._kernel(features, self.bank)
            direct, mirror = kernel.chunk(2, dim=0)
            scores = (direct + mirror) @ self.dual + self.intercept
            predicted.append(scores.argmax(1))
        return self.classes[torch.cat(predicted).cpu().numpy()]
