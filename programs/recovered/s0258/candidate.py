import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    @staticmethod
    def _root(x):
        return x.sign() * x.abs().sqrt()

    def _images(self, x):
        if isinstance(x, np.ndarray) and not x.flags.c_contiguous:
            x = np.ascontiguousarray(x)
        return torch.as_tensor(x, device=self.device).float().mul_(1.0 / 255)

    def _windows(self, x, size, stride):
        side = x.shape[1]
        key = (side, size, stride)
        if key not in self.indices:
            center = torch.arange(0, side, stride, device=self.device)
            offsets = torch.arange(size, device=self.device) - (size - 1) // 2
            pos = (center[:, None] + offsets).abs()
            pos = torch.minimum(pos, 2 * side - 2 - pos)
            index = pos[:, None, :, None] * side + pos[None, :, None, :]
            self.indices[key] = index.reshape(-1)
        width = (side + stride - 1) // stride
        return x.reshape(len(x), side * side, -1).index_select(
            1, self.indices[key]
        ).reshape(len(x), width * width, -1)

    def _raw(self, images, size):
        p = self._windows(images, size, 1 if size == 6 else 2)
        mean = p.mean(-1, keepdim=True)
        p = p - mean
        return p * torch.rsqrt(p.square().mean(-1, keepdim=True) + 0.0025)

    def _pca(self, x, dim, regularizer):
        mean = x.mean(0)
        centered = x - mean
        cov = centered.T @ centered / len(x)
        values, vec = torch.linalg.eigh(cov)
        values = values[-dim:].clamp_min(0)
        transform = vec[:, -dim:] * (values + regularizer * values.mean() + 1e-7).rsqrt()
        return mean, transform.contiguous()

    def _perm(self, n, limit):
        return torch.randperm(n, generator=self.generator, device=self.device)[:limit]

    def _centers(self, x, count, spherical):
        if spherical:
            x = self._unit(x)
        centers = x[self._perm(len(x), count)].clone()
        for _ in range(18):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(len(centers), device=self.device)
            penalty = 0 if spherical else centers.square().sum(1) * 0.5
            for block in x.split(8192):
                idx = (block @ centers.T - penalty).argmax(1)
                sums.index_add_(0, idx, block)
                counts.index_add_(0, idx, torch.ones_like(idx, dtype=x.dtype))
            updated = sums / counts[:, None].clamp_min(1)
            centers = torch.where(counts[:, None] > 1, updated, centers)
            if spherical:
                centers = self._unit(centers)
        return centers

    def _model(self, sample, dim, filters, moment_dim):
        mean, projection = self._pca(sample, dim, 0.12)
        x = (sample - mean) @ projection
        directions = self._centers(x, filters, True)
        unit = self._unit(x)
        threshold = torch.cat([
            (v @ directions.T).amax(1) for v in unit.split(4096)
        ]).median() * 0.49
        z = x[:, -moment_dim:].contiguous()
        mu = self._centers(z, 32, False)
        var = z.var(0, unbiased=False).clamp_min(0.02).expand_as(mu).clone()
        prior = torch.full((len(mu),), 1 / len(mu), device=self.device)
        for _ in range(12):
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
        return (mean, projection, directions.T.contiguous(), threshold,
                mu, var, prior, *self._gaussian(mu, var, prior))

    @staticmethod
    def _gaussian(mu, var, prior):
        return ((mu / var).T.contiguous(), (-0.5 / var).T.contiguous(),
                prior.log() - 0.5 * (var.log() + mu.square() / var).sum(1))

    def _pool(self, x, grid, spread=0.65):
        side = math.isqrt(x.shape[1])
        key = (side, grid, spread)
        if key not in self.pools:
            t = (torch.arange(side, device=self.device) + 0.5) * grid / side
            c = torch.arange(grid, device=self.device) + 0.5
            w = (1 - (c[:, None] - t).abs() / spread).clamp_min(0)
            w = w / w.sum(1, keepdim=True)
            self.pools[key] = (w[:, None, :, None] * w[None, :, None, :]).reshape(
                grid * grid, side * side
            )
        return self.pools[key] @ x

    def _responses(self, p, model):
        mean, projection, directions, threshold = model[:4]
        z = (p - mean) @ projection
        acts = (self._unit(z) @ directions - threshold).clamp_min_(0)
        return z, acts

    def _features(self, z, acts, model):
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
        fv = self._unit(self._root(fisher).flatten(2)).flatten(1)
        local = self._pool(acts, 4, 1.15).clamp_min(0).sqrt()
        coarse = self._pool(acts, 2, 1.0).clamp_min(0).sqrt()
        return [self._unit(fv) * 0.72,
                self._unit(self._unit(local).flatten(1)),
                self._unit(self._unit(coarse).flatten(1)) * 0.50]

    def _layers(self, images, features):
        maps = []
        result = []
        for size, model in zip((6, 10), self.models):
            z, acts = self._responses(self._raw(images, size), model)
            if features:
                result.extend(self._features(z, acts, model))
            maps.append(self._pool(acts, 16, 1.45).clamp_min(0).sqrt())
        return torch.cat(maps, -1), result

    def _upper_input(self, maps):
        mean, proj = self.map_pca
        compressed = ((maps - mean) @ proj).reshape(len(maps), 16, 16, -1)
        return self._windows(compressed, 3, 1)

    def _encode(self, images):
        maps, parts = self._layers(images, True)
        z, acts = self._responses(self._upper_input(maps), self.upper)
        parts.extend([1.4 * f for f in self._features(z, acts, self.upper)])
        rgb = images.reshape(len(images), 1024, 3)
        color = (self._pool(rgb, 4, 1.0) - 0.45).flatten(1)
        parts.append(0.32 * self._unit(color))
        return self._unit(torch.cat(parts, 1)).to(self.storage_dtype)

    def _kernel(self, x, y):
        dots = (x @ y.T).float()
        return dots * (0.2 + dots * (0.3 + 0.5 * dots.square()))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        torch.set_num_threads(1)
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self.indices = {}
        self.pools = {}
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        sample_ids = rng.permutation(n)[:2048]
        self.models = []
        for size, dim in ((6, 48), (10, 64)):
            sample = []
            for start in range(0, len(sample_ids), 16):
                images = self._images(X_train[sample_ids[start:start + 16]])
                raw = self._raw(images, size).flatten(0, 1)
                sample.append(raw[self._perm(len(raw), 768)])
            self.models.append(self._model(torch.cat(sample), dim, 192, 20))
            del sample

        maps_sample = []
        for start in range(0, len(sample_ids), 16):
            images = self._images(X_train[sample_ids[start:start + 16]])
            maps, _ = self._layers(images, False)
            maps_sample.append(maps.flatten(0, 1)[self._perm(maps.numel() // maps.shape[-1], 640)])
        self.map_pca = self._pca(torch.cat(maps_sample), 48, 0.18)
        del maps_sample
        upper_sample = []
        for start in range(0, len(sample_ids), 16):
            images = self._images(X_train[sample_ids[start:start + 16]])
            maps, _ = self._layers(images, False)
            upper = self._upper_input(maps).flatten(0, 1)
            upper_sample.append(upper[self._perm(len(upper), 768)])
        self.upper = self._model(torch.cat(upper_sample), 96, 512, 32)
        del upper_sample

        for start in range(0, n, 16):
            images = self._images(X_train[start:start + 16])
            direct = self._encode(images)
            mirror = self._encode(images.flip((2,)))
            if start == 0:
                self.direct = direct.new_empty((n, direct.shape[1]))
                self.mirror = torch.empty_like(self.direct)
            self.direct[start:start + len(images)] = direct
            self.mirror[start:start + len(images)] = mirror

        gram = torch.empty((n, n), device=self.device)
        for start in range(0, n, 256):
            sl = slice(start, min(start + 256, n))
            block = self._kernel(self.direct[sl], self.direct)
            block += self._kernel(self.direct[sl], self.mirror)
            block += self._kernel(self.mirror[sl], self.direct)
            block += self._kernel(self.mirror[sl], self.mirror)
            gram[sl] = block.mul_(0.25)
        gram.diagonal().add_(0.035)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None].long(), 1)
        self.intercept = targets.mean(0)
        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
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
        for start in range(0, len(X), 16):
            images = self._images(X[start:start + 16])
            count = len(images)
            features = self._encode(torch.cat((images, images.flip((2,))), 0))
            kernel = self._kernel(features, self.direct)
            kernel += self._kernel(features, self.mirror)
            scores = ((kernel[:count] + kernel[count:]) * 0.25) @ self.alpha
            predictions.append((scores + self.intercept).argmax(1))
        return self.classes[torch.cat(predictions).cpu().numpy()]
