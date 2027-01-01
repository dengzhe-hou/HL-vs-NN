import math
import numpy as np
import torch


class Classifier:
    def _images(self, images):
        return torch.as_tensor(np.ascontiguousarray(images), device=self.device).float().mul_(1 / 255)

    def _unit(self, x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _patch(self, x, size, stride):
        patches = x.unfold(1, size, stride).unfold(2, size, stride)
        return patches.reshape(*patches.shape[:3], -1)

    def _raw(self, x, size, stride):
        patches = self._patch(x, size, stride)
        patches = patches - patches.mean(-1, keepdim=True)
        return patches * (patches.square().mean(-1, keepdim=True) + 0.008).rsqrt()

    def _sample(self, images, transform, count=4800, per_image=24):
        indices = self.rng.choice(len(images), min(count, len(images)), replace=False)
        pieces = []
        for start in range(0, len(indices), 32):
            x = self._images(images[indices[start:start + 32]])
            patches = transform(x).flatten(1, 2)
            positions = self.rng.integers(patches.shape[1], size=(len(x), per_image))
            rows = torch.arange(len(x), device=self.device)[:, None]
            pieces.append(patches[rows, torch.as_tensor(positions, device=self.device)].flatten(0, 1))
        return torch.cat(pieces)

    def _pca(self, x, dims, floor):
        mean = x.mean(0)
        x = x - mean
        cov = (x.T @ x) / max(1, len(x) - 1)
        values, axes = torch.linalg.eigh(cov)
        values = values[-dims:].clamp_min_(0)
        projection = axes[:, -dims:] * (values + floor * values.mean() + 1e-7).rsqrt()
        return mean, projection.contiguous()

    def _project(self, x, pca):
        mean, projection = pca
        return (x - mean) @ projection

    def _dictionary(self, samples, dims, count):
        pca = self._pca(samples, dims, 0.10)
        z = self._unit(self._project(samples, pca))
        count = min(len(z), count)
        indices = self.rng.choice(len(z), count, replace=False)
        centers = z[indices].contiguous()
        for _ in range(22):
            total = torch.zeros_like(centers)
            for block in z.split(4096):
                assignment = (block @ centers.T).argmax(1)
                total.index_add_(0, assignment, block)
            centers = self._unit(torch.where(total.square().sum(1, keepdim=True) > 0,
                                             total, centers))
        return pca, centers.T.contiguous()

    def _code(self, patches, model):
        pca, centers = model
        z = self._unit(self._project(patches, pca))
        sim = z @ centers
        return (sim - 0.54 * sim.amax(-1, keepdim=True)).clamp_min_(0)

    def _mask(self, h, w, grids):
        key = h, w, grids
        if key not in self.masks:
            y = (torch.arange(h, device=self.device) + 0.5) / h
            x = (torch.arange(w, device=self.device) + 0.5) / w
            masks = []
            for g in grids:
                for row in range(g):
                    wy = (1 - (g * y - row - 0.5).abs()).clamp_min(0)
                    for col in range(g):
                        wx = (1 - (g * x - col - 0.5).abs()).clamp_min(0)
                        mask = (wy[:, None] * wx).flatten()
                        masks.append(mask / mask.sum().clamp_min(1e-8))
            self.masks[key] = torch.stack(masks)
        return self.masks[key]

    def _pool_code(self, code, grids):
        mask = self._mask(code.shape[1], code.shape[2], grids)
        pooled = (mask @ code.flatten(1, 2)).clamp_min_(0).sqrt_()
        return self._unit(self._unit(pooled).flatten(1))

    def _first(self, x):
        return self._code(self._raw(x, 6, 2), self.small)

    def _channels(self, first):
        return first.reshape(len(first), 7, 2, 7, 2, first.shape[-1]).mean((2, 4)).sqrt_()

    def _contexts(self, first):
        channels = self._project(self._channels(first), self.channel_pca)
        return self._patch(channels, 3, 1)

    def _hog(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        0.5 * (x[:, :, 2:] - x[:, :, :-2]),
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1],
                        0.5 * (x[:, 2:] - x[:, :-2]),
                        x[:, -1:] - x[:, -2:-1]), 1)
        energy = dx.square() + dy.square()
        index = energy.argmax(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, index), dx.gather(-1, index)) * (8 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        index_angle = lower.long().remainder_(8)
        magnitude = energy.gather(-1, index).sqrt_()
        bins = x.new_zeros((*x.shape[:3], 8))
        bins.scatter_add_(-1, index_angle, magnitude * (1 - frac))
        bins.scatter_add_(-1, (index_angle + 1) % 8, magnitude * frac)
        cells = torch.cat((bins, x), -1).unfold(1, 4, 2).unfold(2, 4, 2).mean((-2, -1))
        blocks = cells.unfold(1, 5, 1).unfold(2, 5, 1)[..., ::2, ::2]
        hog = blocks[:, :, :, :8].flatten(3)
        color = blocks[:, :, :, 8:].flatten(3)
        return torch.cat((self._unit(hog + 0.0003).sqrt_(), color), -1)

    def _gaussian_terms(self, mu, var, prior):
        inv = var.reciprocal()
        linear = (mu * inv).T.contiguous()
        quadratic = (-0.5 * inv).T.contiguous()
        bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
        return linear, quadratic, bias

    def _posterior(self, z, terms):
        linear, quadratic, bias = terms
        return torch.softmax(z @ linear + z.square() @ quadratic + bias, -1)

    def _mixture(self, samples, dims, count, floor):
        pca = self._pca(samples, dims, 0.06)
        z = self._project(samples, pca)
        count = min(count, len(z))
        mu = z[self.rng.choice(len(z), count, replace=False)]
        var = torch.ones_like(mu)
        prior = z.new_full((count,), 1 / count)
        square = z.square()
        for _ in range(27):
            q = self._posterior(z, self._gaussian_terms(mu, var, prior))
            mass = q.sum(0).clamp_min_(0.001)
            mu = (q.T @ z) / mass[:, None]
            var = ((q.T @ square) / mass[:, None] - mu.square()).clamp_min_(floor)
            prior = mass / mass.sum()
        return pca, self._gaussian_terms(mu, var, prior), mu, var, prior.rsqrt()

    def _fisher(self, patches, model):
        pca, terms, mu, var, scale = model
        masks = self._mask(patches.shape[1], patches.shape[2], (1, 2))
        z = self._project(patches.flatten(1, 2), pca)
        q = self._posterior(z, terms)
        weighted = (q.transpose(1, 2)[:, None] * masks[None, :, None, :])
        mass = weighted.sum(-1, keepdim=True)
        moment = weighted @ z[:, None]
        first = (moment - mass * mu) * var.rsqrt()
        second = ((weighted @ z.square()[:, None]) - 2 * mu * moment
                  + mass * (mu.square() - var)) / var
        fv = torch.cat((first, second * math.sqrt(0.5)), -1) * scale[:, None]
        fv = fv.sign() * fv.abs().sqrt()
        return self._unit(self._unit(fv.flatten(2)).flatten(1))

    def _features(self, x):
        first = self._first(x)
        contexts = self._contexts(first)
        deep = self._code(contexts, self.deep)
        large = self._code(self._raw(x, 12, 2), self.large)
        appearance = torch.cat((
            self._pool_code(first, (1, 2, 3)) * math.sqrt(0.38),
            self._pool_code(large, (1, 2, 3)) * math.sqrt(0.36),
            self._fisher(self._hog(x), self.hog_model) * math.sqrt(0.26)), 1)
        structure = torch.cat((
            self._pool_code(deep, (1, 2, 3)) * math.sqrt(0.67),
            self._fisher(contexts, self.context_model) * math.sqrt(0.33)), 1)
        return appearance.to(self.storage), structure.to(self.storage)

    def _pair(self, x):
        groups = self._features(torch.cat((x, x.flip((2,))), 0))
        return tuple(torch.stack(g.chunk(2), 1).flatten(0, 1) for g in groups)

    def _kernel(self, a, b):
        low = (a[0] @ b[0].T).float()
        high = (a[1] @ b[1].T).float()
        joint = 0.55 * low + 0.45 * high
        kernel = (joint - 1).mul_(5).exp_()
        kernel.add_((high - 1).mul_(3.0).exp_(), alpha=0.30)
        kernel.add_((low - 1).mul_(7.0).exp_(), alpha=0.20)
        kernel.addcmul_(joint, joint, value=0.45)
        return kernel.reshape(len(low) // 2, 2, low.shape[1] // 2, 2).mean((1, 3))

    def _solve(self, gram, rhs):
        # Block Cholesky uses the lower triangle of the existing kernel allocation.
        n = len(gram)
        step = 2048
        for start in range(0, n, step):
            end = min(n, start + step)
            diag = torch.linalg.cholesky(gram[start:end, start:end].contiguous())
            gram[start:end, start:end].copy_(diag)
            if end < n:
                panel = torch.linalg.solve_triangular(
                    diag, gram[end:, start:end].T.contiguous(), upper=False).T.contiguous()
                gram[end:, start:end].copy_(panel)
                for row in range(end, n, step):
                    stop = min(n, row + step)
                    gram[row:stop, end:stop].addmm_(
                        panel[row-end:stop-end], panel[:stop-end].T, beta=1, alpha=-1)
        for start in range(0, n, step):
            end = min(n, start + step)
            block = torch.linalg.solve_triangular(
                gram[start:end, start:end], rhs[start:end], upper=False)
            rhs[start:end].copy_(block)
            if end < n:
                rhs[end:].addmm_(gram[end:, start:end], block, alpha=-1)
        for start in reversed(range(0, n, step)):
            end = min(n, start + step)
            block = torch.linalg.solve_triangular(
                gram[start:end, start:end].T, rhs[start:end], upper=True)
            rhs[start:end].copy_(block)
            if start:
                rhs[:start].addmm_(gram[start:end, :start].T, block, alpha=-1)
        return rhs

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self.rng = np.random.default_rng(seed)
        self.masks = {}
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.small = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 6, 2)),
                                      80, 1024)
        self.large = self._dictionary(self._sample(X_train, lambda x: self._raw(x, 12, 2)),
                                      128, 1024)
        self.channel_pca = self._pca(
            self._sample(X_train, lambda x: self._channels(self._first(x)), 3200, 18),
            64, 0.10)
        contexts = self._sample(X_train, lambda x: self._contexts(self._first(x)))
        self.deep = self._dictionary(contexts, 160, 1536)
        self.context_model = self._mixture(contexts, 40, 48, 0.12)
        del contexts
        self.hog_model = self._mixture(self._sample(X_train, self._hog), 36, 64, 0.065)

        for start in range(0, n, 24):
            features = self._pair(self._images(X_train[start:start + 24]))
            if start == 0:
                self.bank = tuple(f.new_empty((2 * n, f.shape[1])) for f in features)
            for bank, f in zip(self.bank, features):
                bank[2 * start:2 * start + len(f)].copy_(f)
        gram = torch.empty((n, n), device=self.device)
        step = 512
        for i in range(0, n, step):
            a = tuple(bank[2*i:2*(i+step)] for bank in self.bank)
            for j in range(0, i + 1, step):
                b = tuple(bank[2*j:2*(j+step)] for bank in self.bank)
                k = self._kernel(a, b)
                gram[i:i+step, j:j+step].copy_(k)
        gram.diagonal().add_(0.095)
        rhs = gram.new_zeros((n, len(self.classes)))
        rhs.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        # The factorization reads complete diagonal tiles of width 2048.
        for start in range(0, n, 2048):
            end = min(n, start + 2048)
            tile = gram[start:end, start:end]
            lower = tile.tril()
            tile.copy_(lower + lower.tril(-1).T)
        self.alpha = self._solve(gram, rhs)
        del gram
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=self.classes.dtype)
        for start in range(0, len(X), 8):
            query = self._pair(self._images(X[start:start + 8]))
            scores = self._kernel(query, self.bank) @ self.alpha
            indices = scores.argmax(1).cpu().numpy()
            labels[start:start + len(indices)] = self.classes[indices]
        return labels
