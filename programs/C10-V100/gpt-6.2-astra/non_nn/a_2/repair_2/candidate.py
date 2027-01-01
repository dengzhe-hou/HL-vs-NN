import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min(1e-12).rsqrt()

    @staticmethod
    def _array(value):
        if torch.is_tensor(value):
            return value.cpu().numpy()
        if isinstance(value, (list, tuple)) and len(value):
            return np.stack([
                item.cpu().numpy() if torch.is_tensor(item) else np.asarray(item)
                for item in value
            ])
        return np.asarray(value)

    @classmethod
    def _batch(cls, images):
        images = cls._array(images)
        if images.ndim == 3:
            images = images[None, ...]
        return images

    def _images(self, images):
        images = np.ascontiguousarray(images)
        if any(stride < 0 for stride in images.strides):
            images = images.copy(order="C")
        return torch.as_tensor(
            images, device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    @staticmethod
    def _patches(x, size):
        p = x.unfold(2, size, 2).unfold(3, size, 2)
        return p.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, 3 * size * size)

    @staticmethod
    def _contrast(p):
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.001).rsqrt()

    def _pool(self, side, grids):
        u = (torch.arange(side, device=self.device) + 0.5) / side
        masks = []
        for grid in grids:
            centers = (torch.arange(grid, device=self.device) + 0.5) / grid
            hats = (1 - grid * (centers[:, None] - u).abs()).clamp_min(0)
            w = (hats[:, None, :, None] * hats[None, :, None, :]).flatten(2)
            w = w.reshape(grid * grid, -1)
            masks.append(w / w.sum(-1, keepdim=True))
        return torch.cat(masks).to(self.fast)

    def _sample(self, images, size):
        ids = self.rng.choice(len(images), min(len(images), 4096), replace=False)
        samples = []
        for i in range(0, len(ids), 64):
            x = self._images(images[ids[i:i + 64]])
            p = self._patches(x, size)
            j = self.rng.integers(p.shape[1], size=(len(x), 32))
            rows = torch.arange(len(x), device=self.device)[:, None]
            samples.append(self._contrast(p[rows, torch.as_tensor(j, device=self.device)]))
        return torch.cat(samples).flatten(0, 1)

    def _centers(self, x, count):
        ids = self.rng.choice(len(x), min(count, len(x)), replace=False)
        c = x[ids].clone()
        for _ in range(10):
            sums = torch.zeros_like(c)
            ct = c.T.contiguous().to(self.fast)
            for chunk in x.split(4096):
                idx = (chunk.to(self.fast) @ ct).argmax(1)
                sums.index_add_(0, idx, chunk)
            c = torch.where(sums.square().sum(1, keepdim=True) > 0, self._unit(sums), c)
        return c.T.contiguous().to(self.fast)

    @staticmethod
    def _axes(p):
        mean = p.mean(0)
        v = p - mean
        eig, basis = torch.linalg.eigh((v.T @ v) / len(v))
        return mean, eig.clamp_min_(0), basis

    def _book(self, p, size):
        mean, eig, basis = self._axes(p)
        proj = basis * (eig + 0.09).rsqrt()
        centers = self._centers(self._unit((p - mean) @ proj), 1536)
        return size, mean, proj, centers, self._pool((32 - size) // 2 + 1, (2, 3))

    @staticmethod
    def _gaussian(mu, var, pi):
        inv = var.reciprocal()
        bias = pi.log() - 0.5 * (var.log() + mu.square() * inv).sum(1)
        return (mu * inv).T.contiguous(), (-0.5 * inv).T.contiguous(), bias

    def _fit_fisher(self, p):
        mean, eig, basis = self._axes(p)
        proj = basis[:, -24:] * (eig[-24:] + 0.04).rsqrt()
        x = (p - mean) @ proj
        k = min(64, len(x))
        mu = x[self.rng.choice(len(x), k, replace=False)].clone()
        var = x.var(0, unbiased=False).clamp_min(0.04).expand_as(mu).clone()
        pi = torch.full((k,), 1 / k, device=self.device)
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
            new_mu = first / denom
            var = torch.where(denom > 1, (second / denom - new_mu.square()).clamp_min(0.035), var)
            mu = torch.where(denom > 1, new_mu, mu)
            pi = n.clamp_min(1)
            pi /= pi.sum()
        return (mean, proj, *self._gaussian(mu, var, pi), mu, var.rsqrt(),
                pi.rsqrt()[:, None], self._pool(14, (2,)).float())

    def _fisher(self, p):
        mean, proj, a, b, bias, mu, invstd, prior, pool = self.fisher
        v = (p - mean) @ proj
        v2 = v.square()
        q = (v @ a + v2 @ b + bias).softmax(-1)
        wt = (q[:, None] * pool[None, :, :, None]).transpose(-1, -2)
        n = wt.sum(-1, keepdim=True)
        s = wt @ v[:, None]
        t = wt @ v2[:, None]
        f = (s - n * mu) * invstd * prior
        h = ((t - 2 * s * mu + n * mu.square()) * invstd.square() - n) * prior
        fv = torch.cat((f, h * math.sqrt(0.5)), -1)
        fv = fv.sign() * fv.abs().sqrt()
        return self._unit(fv.flatten(2)).flatten(1) * 0.5

    def _cells(self, sim):
        k = min(256, sim.shape[-1])
        a = (sim[..., :k].float() - 0.16).clamp_min_(0)
        return a.reshape(len(a), 7, 2, 7, 2, k).mean((2, 4)).sqrt_()

    @staticmethod
    def _neighbors(cells):
        blocks = cells.unfold(1, 3, 1).unfold(2, 3, 1)
        return blocks.reshape(len(cells), 25, -1)

    def _fit_context(self, images):
        ids = self.rng.choice(len(images), min(4096, len(images)), replace=False)
        size, mean, proj, centers, _ = self.books[0]
        ct = centers[:, :256].contiguous()
        cells = []
        for i in range(0, len(ids), 64):
            x = self._images(images[ids[i:i + 64]])
            p = self._contrast(self._patches(x, size))
            z = self._unit((p - mean) @ proj).to(self.fast)
            cells.append(self._cells(z @ ct))
        cells = torch.cat(cells)
        cm, eig, basis = self._axes(cells.reshape(-1, cells.shape[-1]))
        cp = basis[:, -48:] * (eig[-48:] + 0.001).pow(-0.35)
        blocks = self._neighbors((cells - cm) @ cp).flatten(0, 1)
        bm, eig, basis = self._axes(blocks)
        bp = basis[:, -128:] * (eig[-128:] + 0.02 * eig[-1] + 1e-7).pow(-0.35)
        z = self._unit((blocks - bm) @ bp)
        return cm, cp, bm, bp, self._centers(z, 2048), self._pool(5, (1, 2, 3))

    def _context(self, sim):
        cm, cp, bm, bp, ct, pool = self.context
        blocks = self._neighbors((self._cells(sim) - cm) @ cp)
        z = self._unit((blocks - bm) @ bp).to(self.fast)
        act = (z @ ct - 0.13).clamp_min_(0)
        return self._unit((pool @ act).float().sqrt_().flatten(1))

    def _features(self, x):
        parts = []
        for size, mean, proj, centers, pool in self.books:
            p = self._contrast(self._patches(x, size))
            z = self._unit((p - mean) @ proj).to(self.fast)
            sim = z @ centers
            if size == 6:
                parts.extend((self._context(sim) * 1.12, self._fisher(p) * 0.78))
            act = (sim - 0.18).clamp_min_(0)
            parts.append(self._unit((pool @ act).float().sqrt_().flatten(1)))
        rgb = x.reshape(len(x), 3, 4, 8, 4, 8).mean((3, 5))
        parts.append(self._unit((rgb - 0.45).flatten(1)) * 0.35)
        return self._unit(torch.cat(parts, 1)).to(self.fast)

    def _kernel(self, f):
        dot = (f @ self.anchor_t).float().clamp_(-1, 1)
        d4 = dot.square().square()
        return 0.15 * dot + 0.5 * d4 + 0.35 * d4.square()

    def _views(self, x):
        features = self._features(torch.cat((x, x.flip((3,)))))
        a, b = self._kernel(features).chunk(2)
        return (a + b) * 0.5

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fast = torch.float16 if self.device.type == "cuda" else torch.float32
        self.rng = np.random.default_rng(seed)
        images = self._batch(X_train)
        self.classes, targets = np.unique(self._array(y_train).reshape(-1), return_inverse=True)
        self.books = []
        for size in (6, 10):
            sample = self._sample(images, size)
            self.books.append(self._book(sample, size))
            if size == 6:
                self.fisher = self._fit_fisher(sample)
            del sample
        self.context = self._fit_context(images)

        m = min(14336, len(images))
        ids = self.rng.choice(len(images), m, replace=False)
        for i in range(0, m, 48):
            x = self._images(images[ids[i:i + 48]])
            if (i // 48) % 2:
                x = x.flip((3,))
            f = self._features(x)
            if i == 0:
                self.anchor_t = torch.empty((f.shape[1], m), device=self.device, dtype=self.fast)
            self.anchor_t[:, i:i + len(x)] = f.T

        gram = torch.empty((m, m), device=self.device)
        for i in range(0, m, 128):
            gram[i:i + 128] = self._kernel(self.anchor_t[:, i:i + 128].T.contiguous()) * 0.35
        gram.diagonal().add_(0.45)
        labels = torch.eye(len(self.classes), device=self.device)[
            torch.as_tensor(targets, device=self.device)
        ]
        self.offset = labels.mean(0)
        labels -= self.offset
        rhs = torch.zeros((m, len(self.classes)), device=self.device)
        for i in range(0, len(images), 384):
            end = min(i + 384, len(images))
            ks = []
            for j in range(i, end, 32):
                x = self._images(images[j:min(j + 32, end)])
                ks.append(self._views(x))
            k = torch.cat(ks)
            gram.addmm_(k.T, k)
            rhs.addmm_(k.T, labels[i:end])
        g = gram.double()
        del gram
        factor = torch.linalg.cholesky(g)
        self.weights = torch.cholesky_solve(rhs.double(), factor).float()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = self._batch(X)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(0, len(images), 32):
            x = self._images(images[i:i + 32])
            scores = self._views(x) @ self.weights + self.offset
            result[i:i + len(x)] = self.classes[scores.argmax(1).cpu().numpy()]
        return result
