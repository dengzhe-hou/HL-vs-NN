import math

import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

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
        for g in grids:
            c = (torch.arange(g, device=self.device) + 0.5) / g
            hats = (1 - g * (c[:, None] - u).abs()).clamp_min_(0)
            w = (hats[:, None, :, None] * hats[None, :, None, :]).reshape(g * g, -1)
            masks.append(w / w.sum(1, keepdim=True))
        return torch.cat(masks).to(self.fast)

    def _ids(self, n, count):
        return self.rng.choice(n, min(n, count), replace=False)

    def _sample(self, images, size):
        ids = self._ids(len(images), 4096)
        samples = []
        for group in np.array_split(ids, math.ceil(len(ids) / 64)):
            p = self._patches(self._images(images[group]), size)
            loc = self.rng.integers(p.shape[1], size=(len(group), 32))
            rows = torch.arange(len(group), device=self.device)[:, None]
            samples.append(p[rows, torch.as_tensor(loc, device=self.device)])
        return torch.cat(samples).flatten(0, 1)

    @staticmethod
    def _pca(x, dims, floor):
        mean = x.mean(0)
        v = x - mean
        e, u = torch.linalg.eigh(v.T @ v / len(v))
        return mean, (u[:, -dims:] * (e[-dims:].clamp_min(0) + floor).rsqrt()).contiguous()

    def _book(self, x, dims, floor, count, side, grids):
        mean, proj = self._pca(x, dims, floor)
        z = self._unit((x - mean) @ proj)
        indices = torch.as_tensor(self._ids(len(z), count), device=self.device)
        centers = z.index_select(0, indices)
        for _ in range(10):
            sums = torch.zeros_like(centers)
            ct = centers.T.contiguous().to(self.fast)
            for v in z.split(4096):
                assignments = (v.to(self.fast) @ ct).argmax(1)
                sums.index_add_(0, assignments, v)
            centers = torch.where(sums.square().sum(1, keepdim=True) > 0,
                                  self._unit(sums), centers)
        return mean, proj, centers.T.contiguous().to(self.fast), self._pool(side, grids)

    def _histogram(self, p, book, threshold):
        mean, proj, ct, pool = book
        z = self._unit((p - mean) @ proj).to(self.fast)
        votes = (z @ ct).sub_(threshold).clamp_min_(0)
        hist = (pool @ votes).float().clamp_min_(0).sqrt_()
        return votes, self._unit(hist.flatten(1))

    @staticmethod
    def _cells(votes):
        v = votes[:, :, :512].reshape(len(votes), 7, 2, 7, 2, -1)
        return v.float().mean((2, 4)).clamp_min_(0).sqrt_()

    def _neighborhoods(self, cells):
        mean, proj = self.cell_pca
        v = ((cells - mean) @ proj).permute(0, 3, 1, 2)
        blocks = v.unfold(2, 3, 1).unfold(3, 3, 1)
        return blocks.permute(0, 2, 3, 1, 4, 5).reshape(len(v), 25, -1)

    def _fit_neighborhoods(self, images):
        ids = self._ids(len(images), 3072)
        cells = []
        for group in np.array_split(ids, math.ceil(len(ids) / 48)):
            p = self._patches(self._images(images[group]), 6)
            votes, _ = self._histogram(p, self.small_book, 0.18)
            cells.append(self._cells(votes).to(self.fast))
        cells = torch.cat(cells)
        self.cell_pca = self._pca(cells.flatten(0, 2).float(), 48, 0.0006)
        blocks = torch.cat([self._neighborhoods(c.float()) for c in cells.split(64)])
        self.shape_book = self._book(blocks.flatten(0, 1), 192, 0.10, 1536, 5, (1, 2, 3))

    @staticmethod
    def _gaussian(mu, var, prior):
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (var.log() + mu.square() * inv).sum(1)
        return (mu * inv).T.contiguous(), (-0.5 * inv).T.contiguous(), bias

    def _fit_fisher(self, p):
        mean, proj = self._pca(p, 24, 0.04)
        x = (p - mean) @ proj
        indices = torch.as_tensor(self._ids(len(x), 64), device=self.device)
        mu = x.index_select(0, indices)
        var = x.var(0, unbiased=False).clamp_min(0.04).expand_as(mu).clone()
        prior = torch.full((len(mu),), 1 / len(mu), device=self.device)
        for _ in range(20):
            a, b, bias = self._gaussian(mu, var, prior)
            n = torch.zeros_like(prior)
            first = torch.zeros_like(mu)
            second = torch.zeros_like(mu)
            for v in x.split(8192):
                v2 = v.square()
                q = (v @ a + v2 @ b + bias).softmax(1)
                n += q.sum(0)
                first.addmm_(q.T, v)
                second.addmm_(q.T, v2)
            den = n[:, None].clamp_min(1e-6)
            m = first / den
            var = torch.where(den > 1, (second / den - m.square()).clamp_min(0.035), var)
            mu = torch.where(den > 1, m, mu)
            prior = n.clamp_min(1) / n.clamp_min(1).sum()
        self.fisher = (mean, proj, *self._gaussian(mu, var, prior), mu, var.rsqrt(),
                       prior.rsqrt()[:, None], self._pool(14, (2,)).float())

    def _fv(self, p):
        mean, proj, a, b, bias, mu, invstd, ip, pool = self.fisher
        v = (p - mean) @ proj
        v2 = v.square()
        q = (v @ a + v2 @ b + bias).softmax(-1)
        wt = (q[:, None] * pool[None, :, :, None]).transpose(-1, -2)
        n = wt.sum(-1, keepdim=True)
        s = wt @ v[:, None]
        t = wt @ v2[:, None]
        f = (s - n * mu) * invstd * ip
        h = ((t - 2 * s * mu + n * mu.square()) * invstd.square() - n) * ip
        fv = torch.cat((f, h * math.sqrt(0.5)), -1)
        fv = fv.sign() * fv.abs().sqrt()
        return self._unit(fv.flatten(2)).flatten(1) * 0.5

    def _features(self, x):
        p = self._patches(x, 6)
        votes, small = self._histogram(p, self.small_book, 0.18)
        blocks = self._neighborhoods(self._cells(votes))
        del votes
        _, shape = self._histogram(blocks, self.shape_book, 0.12)
        fv = self._fv(p)
        _, large = self._histogram(self._patches(x, 10), self.large_book, 0.18)
        rgb = x.reshape(len(x), 3, 4, 8, 4, 8).mean((3, 5))
        color = self._unit((rgb - 0.45).flatten(1))
        return self._unit(torch.cat((small, large, fv * 0.78, shape * 1.15,
                                     color * 0.35), 1)).to(self.fast)

    def _kernel(self, f):
        d = (f @ self.anchor_t).float().clamp_(-1, 1)
        d4 = d.square().square()
        return 0.12 * d + 0.48 * d4 + 0.40 * d4.square()

    def _views(self, x):
        k = self._kernel(self._features(torch.cat((x, x.flip((3,))), 0)))
        a, b = k.chunk(2, 0)
        return (a + b) * 0.5

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fast = torch.float16 if self.device.type == "cuda" else torch.float32
        if isinstance(seed, (int, np.integer)) and seed < 0:
            seed = int(seed) % (1 << 64)
        self.rng = np.random.default_rng(seed)
        images = np.asarray(X_train)
        self.classes, y = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        p = self._sample(images, 6)
        self.small_book = self._book(p, 108, 0.09, 1536, 14, (2, 3))
        self._fit_fisher(p)
        del p
        p = self._sample(images, 10)
        self.large_book = self._book(p, 300, 0.09, 1536, 12, (2, 3))
        del p
        self._fit_neighborhoods(images)

        ids = self._ids(len(images), 14336)
        m = len(ids)
        for start in range(0, m, 48):
            x = self._images(images[ids[start:start + 48]])
            if (start // 48) % 2:
                x = x.flip((3,))
            f = self._features(x)
            if start == 0:
                self.anchor_t = torch.empty((f.shape[1], m), device=self.device,
                                            dtype=self.fast)
            self.anchor_t[:, start:start + len(x)] = f.T

        labels = torch.eye(len(self.classes), device=self.device, dtype=torch.float64)[
            torch.as_tensor(y, device=self.device)]
        self.offset = labels.mean(0).float()
        labels -= self.offset
        gram = torch.empty((m, m), device=self.device, dtype=torch.float64)
        for start in range(0, m, 128):
            gram[start:start + 128] = self._kernel(self.anchor_t[:, start:start + 128].T)
        gram.mul_(0.30)
        gram.diagonal().add_(0.24)
        rhs = torch.zeros((m, len(self.classes)), device=self.device, dtype=torch.float64)
        coords = torch.arange(32, device=self.device)
        for shifted in (False, True):
            strength = 0.55 if shifted else 1.0
            for start in range(0, len(images), 384):
                chunks = []
                end = min(start + 384, len(images))
                for j in range(start, end, 32):
                    x = self._images(images[j:min(j + 32, end)])
                    if shifted:
                        dy, dx = self.rng.integers(-2, 3, size=2)
                        iy = 31 - ((coords + int(dy)).abs() - 31).abs()
                        ix = 31 - ((coords + int(dx)).abs() - 31).abs()
                        x = x.index_select(2, iy).index_select(3, ix)
                    chunks.append(self._views(x))
                k = torch.cat(chunks).double()
                gram.addmm_(k.T, k, alpha=strength)
                rhs.addmm_(k.T, labels[start:end], alpha=strength)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.weights = torch.cholesky_solve(rhs, factor).float()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        result = np.empty(len(images), dtype=self.classes.dtype)
        # Use identical kernel shapes for each image and its mirrored view.
        for i in range(len(images)):
            x = self._images(images[i:i + 1])
            scores = self._views(x) @ self.weights + self.offset
            result[i] = self.classes[scores.argmax(1).item()]
        return result
