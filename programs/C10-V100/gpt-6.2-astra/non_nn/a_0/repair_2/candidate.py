import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min(1e-12).rsqrt()

    def _images(self, images):
        images = np.ascontiguousarray(images)
        if any(stride < 0 for stride in images.strides):
            images = images.copy(order="C")
        x = torch.as_tensor(images, device=self.device)
        return x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    @staticmethod
    def _patches(x, size):
        p = x.unfold(2, size, 2).unfold(3, size, 2)
        p = p.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, 3 * size * size)
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.001).rsqrt()

    def _pool(self, side, grids):
        u = (torch.arange(side, device=self.device) + 0.5) / side
        masks = []
        for grid in grids:
            centers = (torch.arange(grid, device=self.device) + 0.5) / grid
            hats = (1 - grid * (centers[:, None] - u).abs()).clamp_min(0)
            w = (hats[:, None, :, None] * hats[None, :, None, :]).reshape(grid * grid, -1)
            masks.append(w / w.sum(1, keepdim=True))
        return torch.cat(masks).to(self.fast)

    def _sample(self, images, descriptor, per_image):
        indices = self.rng.choice(len(images), min(4096, len(images)), replace=False)
        samples = []
        for ids in np.array_split(indices, math.ceil(len(indices) / 48)):
            x = self._images(images[ids])
            p = descriptor(x)
            cols = torch.as_tensor(self.rng.integers(p.shape[1], size=(len(x), per_image)),
                                   device=self.device)
            rows = torch.arange(len(x), device=self.device)[:, None]
            samples.append(p[rows, cols].flatten(0, 1).float())
        return torch.cat(samples)

    @staticmethod
    def _pca(sample, dims, regularizer):
        mean = sample.mean(0)
        x = sample - mean
        eigen, vectors = torch.linalg.eigh(x.T @ x / len(x))
        proj = vectors[:, -dims:] * (eigen[-dims:].clamp_min(0) + regularizer).rsqrt()
        return mean, proj.contiguous()

    def _centers(self, x, count):
        ids = self.rng.choice(len(x), min(count, len(x)), replace=False)
        c = x[ids].clone()
        for _ in range(12):
            sums = torch.zeros_like(c)
            ct = c.T.contiguous().to(self.fast)
            for v in x.split(4096):
                index = (v.to(self.fast) @ ct).argmax(1)
                sums.index_add_(0, index, v)
            c = torch.where(sums.square().sum(1, keepdim=True) > 0, self._unit(sums), c)
        return c.T.contiguous().to(self.fast)

    def _book(self, sample, dims, reg, count):
        mean, proj = self._pca(sample, dims, reg)
        z = self._unit((sample - mean) @ proj)
        return mean, proj, self._centers(z, count)

    def _activation(self, p, book, threshold):
        mean, proj, centers = book
        z = self._unit((p - mean) @ proj).to(self.fast)
        return (z @ centers).sub_(threshold).clamp_min_(0)

    def _context(self, act):
        n = len(act)
        a = act.reshape(n, 7, 2, 7, 2, -1).mean((2, 4)).float().sqrt_()
        mean, proj = self.local_pca
        a = (a - mean) @ proj
        blocks = a.unfold(1, 3, 1).unfold(2, 3, 1)
        return blocks.reshape(n, 25, -1)

    @staticmethod
    def _gaussian(mu, var, pi):
        inv = var.reciprocal()
        bias = pi.log() - 0.5 * (var.log() + mu.square() * inv).sum(1)
        return (mu * inv).T.contiguous(), (-0.5 * inv).T.contiguous(), bias

    def _fit_fisher(self, p):
        mean, proj = self._pca(p, 32, 0.04)
        x = (p - mean) @ proj
        k = min(64, len(x))
        mu = x[self.rng.choice(len(x), k, replace=False)].clone()
        var = x.var(0, unbiased=False).clamp_min(0.04).expand_as(mu).clone()
        pi = x.new_full((k,), 1 / k)
        for _ in range(20):
            a, b, bias = self._gaussian(mu, var, pi)
            n = torch.zeros_like(pi)
            first = torch.zeros_like(mu)
            second = torch.zeros_like(mu)
            for v in x.split(8192):
                v2 = v.square()
                q = (v @ a + v2 @ b + bias).softmax(1)
                n += q.sum(0)
                first.addmm_(q.T, v)
                second.addmm_(q.T, v2)
            denom = n[:, None].clamp_min(1e-6)
            update = first / denom
            var = torch.where(denom > 1, (second / denom - update.square()).clamp_min(0.035), var)
            mu = torch.where(denom > 1, update, mu)
            pi = n.clamp_min(1) / n.clamp_min(1).sum()
        return mean, proj, *self._gaussian(mu, var, pi), mu, var.rsqrt(), pi.rsqrt()[:, None]

    def _fisher(self, p):
        mean, proj, a, b, bias, mu, inv, prior = self.fisher
        v = (p - mean) @ proj
        v2 = v.square()
        q = (v @ a + v2 @ b + bias).softmax(-1)
        wt = (q[:, None] * self.fpool[None, :, :, None]).transpose(-1, -2)
        n = wt.sum(-1, keepdim=True)
        s = wt @ v[:, None]
        t = wt @ v2[:, None]
        f = (s - n * mu) * inv * prior
        h = ((t - 2 * s * mu + n * mu.square()) * inv.square() - n) * prior
        fv = torch.cat((f, h * math.sqrt(0.5)), -1)
        fv = fv.sign() * fv.abs().sqrt()
        return self._unit(fv.flatten(2)).flatten(1) * 0.5

    def _pooled(self, act, pool):
        p = (pool @ act).float().clamp_min_(0).sqrt_()
        return self._unit(p.flatten(1))

    def _features(self, x):
        p = self._patches(x, 6)
        a = self._activation(p, self.small, 0.18)
        context = self._activation(self._context(a), self.large_context, 0.12)
        b = self._activation(self._patches(x, 10), self.large, 0.16)
        rgb = x.reshape(len(x), 3, 4, 8, 4, 8).mean((3, 5))
        parts = (self._pooled(a, self.spool), self._pooled(b, self.lpool),
                 self._pooled(context, self.cpool) * 1.12, self._fisher(p) * 0.75,
                 self._unit((rgb - 0.45).flatten(1)) * 0.35)
        return self._unit(torch.cat(parts, 1)).to(self.fast)

    def _kernel(self, f):
        dot = (f @ self.anchor_t).float().clamp_(-1, 1)
        d4 = dot.square().square()
        return 0.12 * dot + 0.48 * d4 + 0.4 * d4.square()

    def _paired_kernel(self, x):
        k = self._kernel(self._features(torch.cat((x, x.flip((3,))), 0)))
        left, right = k.chunk(2)
        return (left + right) * 0.5

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fast = torch.float16 if self.device.type == "cuda" else torch.float32
        self.rng = np.random.default_rng(seed)
        images = np.asarray(X_train)
        self.classes, targets = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        self.spool = self._pool(14, (2, 3))
        self.lpool = self._pool(12, (2, 3))
        self.cpool = self._pool(5, (1, 2, 3))
        self.fpool = self._pool(14, (2,)).float()
        p = self._sample(images, lambda x: self._patches(x, 6), 32)
        self.small = self._book(p, 108, 0.09, 1536)
        self.fisher = self._fit_fisher(p)
        del p
        p = self._sample(images, lambda x: self._patches(x, 10), 32)
        self.large = self._book(p, 192, 0.09, 1536)
        del p

        def local(x):
            return self._activation(self._patches(x, 6), self.small, 0.18)

        def cells(x):
            a = local(x).reshape(len(x), 7, 2, 7, 2, -1)
            return a.mean((2, 4)).float().sqrt_().flatten(1, 2)

        p = self._sample(images, cells, 12)
        self.local_pca = self._pca(p, 64, 0.008)
        del p
        p = self._sample(images, lambda x: self._context(local(x)), 20)
        self.large_context = self._book(p, 192, 0.15, 1536)
        del p

        m = min(12288, len(images))
        ids = self.rng.choice(len(images), m, replace=False)
        for start in range(0, m, 48):
            x = self._images(images[ids[start:start + 48]])
            if (start // 48) % 2:
                x = x.flip((3,))
            f = self._features(x)
            if start == 0:
                self.anchor_t = torch.empty((f.shape[1], m), device=self.device, dtype=self.fast)
            self.anchor_t[:, start:start + len(f)] = f.T

        gram = torch.empty((m, m), device=self.device)
        for start in range(0, m, 128):
            gram[start:start + 128] = self._kernel(self.anchor_t[:, start:start + 128].T.contiguous())
        gram.mul_(0.32)
        gram.diagonal().add_(0.28)
        rhs = torch.zeros((m, len(self.classes)), device=self.device)
        labels = torch.eye(len(self.classes), device=self.device)[torch.as_tensor(targets, device=self.device)]
        self.offset = labels.mean(0)
        labels -= self.offset
        for start in range(0, len(images), 384):
            original = []
            shifted = []
            end = min(start + 384, len(images))
            for j in range(start, end, 32):
                x = self._images(images[j:min(j + 32, end)])
                original.append(self._paired_kernel(x))
                dy, dx = self.rng.integers(-2, 3, size=2)
                axis = torch.arange(32, device=self.device)
                yy = (axis + int(dy)).clamp(0, 31)
                xx = (axis + int(dx)).clamp(0, 31)
                shifted.append(self._paired_kernel(x.index_select(2, yy).index_select(3, xx)))
            k = torch.cat(original)
            aug = torch.cat(shifted)
            gram.addmm_(k.T, k, alpha=0.67)
            gram.addmm_(aug.T, aug, alpha=0.33)
            rhs.addmm_((0.67 * k + 0.33 * aug).T, labels[start:end])
        matrix = gram.double()
        del gram
        factor = torch.linalg.cholesky(matrix)
        self.weights = torch.cholesky_solve(rhs.double(), factor).float()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.shape == (32, 32, 3):
            images = images[None]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 32):
            x = self._images(images[start:start + 32])
            scores = self._paired_kernel(x) @ self.weights + self.offset
            result[start:start + len(x)] = self.classes[scores.argmax(1).cpu().numpy()]
        return result
