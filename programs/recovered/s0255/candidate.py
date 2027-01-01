import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def _images(self, x):
        if isinstance(x, np.ndarray) and not x.flags.c_contiguous:
            x = np.ascontiguousarray(x)
        return torch.as_tensor(x, device=self.device).float().mul_(1.0 / 255)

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
        width = (side + stride - 1) // stride
        return x.reshape(len(x), side * side, -1).index_select(
            1, self.indices[key]
        ).reshape(len(x), width * width, -1)

    def _raw(self, images, size):
        patches = self._windows(images, size, 1 if size == 6 else 2)
        patches.sub_(patches.mean(-1, keepdim=True))
        return patches.mul_(torch.rsqrt(patches.square().mean(-1, keepdim=True) + 0.0025))

    def _pca(self, sample, dims, shrinkage):
        mean = sample.mean(0)
        centered = sample - mean
        cov = centered.T @ centered / len(sample)
        values, vectors = torch.linalg.eigh((cov + cov.T) * 0.5)
        values = values[-dims:].clamp_min(0)
        basis = vectors[:, -dims:] * (values + shrinkage * values.mean() + 1e-7).rsqrt()
        return mean, basis.contiguous()

    def _sample(self, x, count):
        ids = torch.randperm(len(x), generator=self.generator, device=self.device)
        return x[ids[:count]]

    def _centers(self, x, count, spherical):
        centers = self._sample(x, count).clone()
        for _ in range(20):
            sums = torch.zeros_like(centers)
            counts = centers.new_zeros(len(centers))
            penalty = 0 if spherical else 0.5 * centers.square().sum(1)
            for block in x.split(4096):
                ids = (block @ centers.T - penalty).argmax(1)
                sums.index_add_(0, ids, block)
                counts.index_add_(0, ids, torch.ones_like(ids, dtype=x.dtype))
            updated = sums / counts[:, None].clamp_min(1)
            centers = torch.where(counts[:, None] > 1, updated, centers)
            if spherical:
                centers = self._unit(centers)
        return centers

    @staticmethod
    def _gaussian(mu, var, prior):
        return ((mu / var).T.contiguous(), (-0.5 / var).T.contiguous(),
                prior.log() - 0.5 * (var.log() + mu.square() / var).sum(1))

    def _model(self, sample, dim, filters, moment_dim, mixtures):
        mean, proj = self._pca(sample, dim, 0.12)
        x = (sample - mean) @ proj
        unit = self._unit(x)
        directions = self._centers(unit, filters, True).T.contiguous()
        peaks = torch.cat([(v @ directions).amax(1) for v in unit.split(4096)])
        threshold = peaks.median() * 0.49
        z = x[:, -moment_dim:].contiguous()
        mu = self._centers(z, mixtures, False)
        var = z.var(0, unbiased=False).clamp_min(0.04).expand_as(mu).clone()
        prior = var.new_full((len(mu),), 1 / len(mu))
        for _ in range(14):
            mass = torch.zeros_like(prior)
            first = torch.zeros_like(mu)
            second = torch.zeros_like(mu)
            a, b, bias = self._gaussian(mu, var, prior)
            for v in z.split(8192):
                v2 = v.square()
                q = (v @ a + v2 @ b + bias).softmax(-1)
                mass += q.sum(0)
                first += q.T @ v
                second += q.T @ v2
            denom = mass[:, None].clamp_min(1)
            mu = first / denom
            var = (second / denom - mu.square()).clamp_min(0.045)
            prior = mass.clamp_min(1) / mass.clamp_min(1).sum()
        return (mean, proj, directions, threshold, mu, var, prior,
                *self._gaussian(mu, var, prior))

    def _pool(self, x, grid, spread):
        side = math.isqrt(x.shape[1])
        key = (side, grid, spread)
        if key not in self.pools:
            t = (torch.arange(side, device=self.device) + 0.5) * grid / side
            c = torch.arange(grid, device=self.device) + 0.5
            w = (1 - (c[:, None] - t).abs() / spread).clamp_min(0)
            w /= w.sum(1, keepdim=True)
            self.pools[key] = (w[:, None, :, None] * w[None, :, None, :]).reshape(
                grid * grid, side * side
            )
        return self.pools[key] @ x

    def _responses(self, patches, model):
        mean, projection, directions, threshold = model[:4]
        z = (patches - mean) @ projection
        acts = (self._unit(z) @ directions - threshold).clamp_min_(0)
        return z, acts

    def _features(self, z, acts, model, grid):
        mu, var, prior, a, b, bias = model[4:]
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
        m = (first - mass * mu) * var.rsqrt()
        s = (second - 2 * mu * first + mass * mu.square()) / var - mass
        fisher = torch.cat((m, s * 0.70710678), -1) * prior.rsqrt()[:, None]
        rooted = fisher.sign() * fisher.abs().sqrt()
        fv = self._unit(self._unit(rooted.flatten(2)).flatten(1))
        local = self._pool(acts, grid, 1.12).clamp_min_(0).sqrt_()
        coarse = self._pool(acts, 2, 1.0).clamp_min_(0).sqrt_()
        return [0.72 * fv, self._unit(self._unit(local).flatten(1)),
                0.50 * self._unit(self._unit(coarse).flatten(1))]

    def _lower(self, images, collect):
        maps = []
        parts = []
        for size, model in zip((6, 10), self.models):
            z, acts = self._responses(self._raw(images, size), model)
            if collect:
                parts.extend(self._features(z, acts, model, 4))
            maps.append(self._pool(acts, 16, 1.45).clamp_min_(0).sqrt_())
        return torch.cat(maps, -1), parts

    def _context(self, maps, pca):
        mean, proj = pca
        side = math.isqrt(maps.shape[1])
        flat = (maps - mean) @ proj
        return self._windows(flat.reshape(len(flat), side, side, -1), 3, 1)

    def _middle(self, maps, collect):
        z, acts = self._responses(self._context(maps, self.lower_pca), self.middle)
        parts = self._features(z, acts, self.middle, 4) if collect else []
        pooled = self._pool(acts, 8, 1.28).clamp_min_(0).sqrt_()
        return pooled, parts

    def _encode(self, images):
        maps, parts = self._lower(images, True)
        pooled, middle_parts = self._middle(maps, True)
        parts.extend(1.32 * f for f in middle_parts)
        z, acts = self._responses(self._context(pooled, self.middle_pca), self.upper)
        parts.extend(1.20 * f for f in self._features(z, acts, self.upper, 3))
        rgb = images.flatten(1, 2)
        color = self._pool(rgb, 4, 1.0)
        parts.append(0.32 * self._unit((color - 0.45).flatten(1)))
        return self._unit(torch.cat(parts, 1)).to(self.storage_dtype)

    def _kernel(self, x, y):
        dot = (x @ y.T).float()
        polynomial = dot * (0.2 + dot * (0.3 + 0.5 * dot.square()))
        return polynomial.mul_(0.75).add_((4.5 * (dot - 1)).exp_(), alpha=0.25)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self.indices = {}
        self.pools = {}
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        ids = rng.permutation(n)[:2560]

        def examples():
            for start in range(0, len(ids), 16):
                yield self._images(X_train[ids[start:start + 16]])

        def sampled(extractor, count):
            pieces = []
            for images in examples():
                values = extractor(images).flatten(0, 1)
                pieces.append(self._sample(values, count))
            return torch.cat(pieces)

        self.models = []
        for size, dim in ((6, 48), (10, 64)):
            sample = sampled(lambda images: self._raw(images, size), 768)
            self.models.append(self._model(sample, dim, 224, 20, 32))
            del sample

        def lower_maps(images):
            return self._lower(images, False)[0]

        self.lower_pca = self._pca(sampled(lower_maps, 640), 56, 0.18)
        sample = sampled(lambda images: self._context(lower_maps(images), self.lower_pca), 768)
        self.middle = self._model(sample, 112, 640, 32, 40)
        del sample

        def middle_maps(images):
            return self._middle(lower_maps(images), False)[0]

        self.middle_pca = self._pca(sampled(middle_maps, 512), 64, 0.16)
        sample = sampled(lambda images: self._context(middle_maps(images), self.middle_pca), 640)
        self.upper = self._model(sample, 128, 768, 36, 40)
        del sample

        for start in range(0, n, 24):
            images = self._images(X_train[start:start + 24])
            direct = self._encode(images)
            mirror = self._encode(images.flip((2,)))
            if start == 0:
                self.direct = direct.new_empty((n, direct.shape[1]))
                self.mirror = torch.empty_like(self.direct)
            self.direct[start:start + len(images)] = direct
            self.mirror[start:start + len(images)] = mirror

        gram = torch.empty((n, n), device=self.device)
        for start in range(0, n, 384):
            sl = slice(start, min(start + 384, n))
            block = self._kernel(self.direct[sl], self.direct)
            block += self._kernel(self.direct[sl], self.mirror)
            block += self._kernel(self.mirror[sl], self.direct)
            block += self._kernel(self.mirror[sl], self.mirror)
            gram[sl] = block.mul_(0.25)
        del block
        gram.diagonal().add_(0.035)
        targets = gram.new_zeros((n, len(self.classes)))
        targets.scatter_(1, torch.as_tensor(labels, device=self.device).long()[:, None], 1)
        self.intercept = targets.mean(0)
        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()):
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
        predictions = []
        for start in range(0, len(X), 12):
            images = self._images(X[start:start + 12])
            features = self._encode(torch.cat((images, images.flip((2,))), 0))
            gram = self._kernel(features, self.direct)
            gram += self._kernel(features, self.mirror)
            direct, mirror = gram.chunk(2, dim=0)
            scores = ((direct + mirror) * 0.25) @ self.alpha + self.intercept
            predictions.append(scores.argmax(1))
        return self.classes[torch.cat(predictions).cpu().numpy()]
