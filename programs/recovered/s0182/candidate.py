import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _windows(x, size, stride):
        v = x.unfold(1, size, stride).unfold(2, size, stride)
        return v.reshape(*v.shape[:3], -1)

    @staticmethod
    def _unit(x):
        return x / x.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()

    def _raw(self, x, size, stride):
        p = self._windows(x, size, stride)
        p = p.reshape(*p.shape[:3], 3, size * size)
        mean = p.mean(-1, keepdim=True)
        detail = p - mean
        contrast = (detail.square().mean((-1, -2), keepdim=True) + 0.0025).sqrt()
        return torch.cat(((detail / contrast).flatten(-2),
                          3.0 * (mean.squeeze(-1) - 0.5),
                          contrast.flatten(-2).log()), -1)

    def _hog(self, x, cell):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1], x[:, :, 2:] - x[:, :, :-2],
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1], x[:, 2:] - x[:, :-2],
                        x[:, -1:] - x[:, -2:-1]), 1)
        ch = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        dx = dx.gather(-1, ch)
        dy = dy.gather(-1, ch)
        angle = torch.atan2(dy, dx) * (8.0 / math.pi)
        lo = angle.floor()
        frac = angle - lo
        mag = (dx.square() + dy.square()).sqrt()
        h = x.new_zeros((*x.shape[:-1], 16))
        idx = lo.long().remainder(16)
        h.scatter_add_(-1, idx, mag * (1.0 - frac))
        h.scatter_add_(-1, (idx + 1).remainder(16), mag * frac)
        both = torch.cat((h, x, x.square()), -1)
        n = 32 // cell
        both = both.reshape(-1, n, cell, n, cell, 22).mean((2, 4))
        h = both[..., :16]
        color = both[..., 16:19]
        std = (both[..., 19:] - color.square()).clamp_min(0.0001).sqrt()
        strength = h.sum(-1, keepdim=True)
        h = (h / (0.04 + strength)).sqrt()
        desc = torch.cat((h, (h[..., :8].square() + h[..., 8:].square()).sqrt(),
                          color - 0.5, std * 2, (strength + 0.02).log() * 0.25), -1)
        return self._windows(desc, 4 if cell == 2 else 3, 1)

    def _local(self, x, route):
        if route < 2:
            return self._hog(x, 2 if route == 0 else 4)
        if route == 2:
            return self._raw(x, 8, 2)
        p = self._raw(x, 6, 2)
        z = (p - self.patch_mean) @ self.patch_proj
        z = self._unit(z)
        sim = z @ self.words.T
        hist = torch.softmax(sim * 14.0, -1)
        hist = hist.unfold(1, 3, 2).unfold(2, 3, 2).mean((-2, -1)).sqrt()
        return self._windows(hist, 3, 1)

    def _pca(self, x, dims, floor):
        mean = x.mean(0)
        x = x - mean
        cov = (x.T @ x) / len(x)
        vals, vec = torch.linalg.eigh(cov.double())
        vals = vals[-dims:].float().clamp_min(0)
        proj = vec[:, -dims:].float() * (vals + floor * vals.mean() + 1e-7).rsqrt()
        return mean, proj.contiguous()

    def _sample(self, route, count):
        indices = self.rng.choice(len(self.train_images), min(count, len(self.train_images)),
                                  replace=False)
        chunks = []
        for s in range(0, len(indices), 32):
            x = self.train_images[torch.as_tensor(indices[s:s + 32], device=self.dev)]
            x = x.float().mul_(1 / 255)
            p = self._raw(x, 6, 2) if route == -1 else self._local(x, route)
            p = p.flatten(1, 2)
            positions = torch.randperm(p.shape[1], generator=self.gen, device=self.dev)
            chunks.append(p[:, positions[:min(64, len(positions))]].flatten(0, 1))
        return torch.cat(chunks)

    def _centers(self, z, k, spherical=False):
        k = min(k, len(z))
        centers = z[torch.randperm(len(z), device=self.dev, generator=self.gen)[:k]]
        for _ in range(22):
            ids = torch.randint(len(z), (min(24576, len(z)),), device=self.dev,
                                generator=self.gen)
            sub = z[ids]
            scores = sub @ centers.T
            if not spherical:
                scores -= 0.5 * centers.square().sum(-1)
            labels = scores.argmax(-1)
            sums = torch.zeros_like(centers).index_add_(0, labels, sub)
            counts = torch.bincount(labels, minlength=k).float()[:, None]
            centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
            if spherical:
                centers = self._unit(centers)
        return centers

    @staticmethod
    def _gaussian_params(m, v, w):
        inv = v.reciprocal()
        return ((m * inv).T.contiguous(), (-0.5 * inv).T.contiguous(),
                w.log() - 0.5 * (m.square() * inv + v.log()).sum(1))

    def _fit_route(self, route):
        x = self._sample(route, 2400)
        mean, proj = self._pca(x, 32, 0.055)
        z = ((x - mean) @ proj).clamp_(-6, 6)
        del x
        m = self._centers(z, 64)
        k = len(m)
        v = z.var(0, unbiased=False).clamp_min(0.06).expand_as(m).clone()
        w = z.new_full((k,), 1.0 / k)
        for _ in range(16):
            a, b, c = self._gaussian_params(m, v, w)
            nk = torch.zeros_like(w)
            first = torch.zeros_like(m)
            second = torch.zeros_like(m)
            for sub in z.split(24576):
                sq = sub.square()
                q = torch.softmax(sub @ a + sq @ b + c, -1)
                nk += q.sum(0)
                first += q.T @ sub
                second += q.T @ sq
            denom = nk[:, None].clamp_min(1e-6)
            new_m = first / denom
            new_v = (second / denom - new_m.square()).clamp_min(0.055)
            m = torch.where(denom > 2, new_m, m)
            v = torch.where(denom > 2, new_v, v)
            w = nk.clamp_min(2)
            w /= w.sum()
        return (mean, proj, m, v.rsqrt(), w.rsqrt(), *self._gaussian_params(m, v, w))

    def _encode(self, x, route):
        mean, proj, m, scale, prior, a, b, c = self.models[route]
        p = self._local(x, route)
        z = ((p - mean) @ proj).clamp_(-6, 6)
        h, w = z.shape[1:3]
        sq = z.square()
        q = torch.softmax(z @ a + sq @ b + c, -1)
        by, bx = (h + 1) // 2, (w + 1) // 2
        bounds = ((0, h, 0, w), (0, by, 0, bx), (0, by, w - bx, w),
                  (h - by, h, 0, bx), (h - by, h, w - bx, w))
        parts = []
        for i, (y0, y1, x0, x1) in enumerate(bounds):
            region = (slice(None), slice(y0, y1), slice(x0, x1))
            resp = q[region].flatten(1, 2).transpose(1, 2)
            mass = resp.sum(2, keepdim=True)
            f = resp @ z[region].flatten(1, 2)
            s = resp @ sq[region].flatten(1, 2)
            d1 = (f - mass * m) * scale
            d2 = ((s - 2 * m * f + mass * m.square()) * scale.square() - mass)
            fv = torch.cat((d1, d2 * 0.70710678), -1) * prior[:, None]
            fv = fv.flatten(1)
            norm = self._unit(fv.sign() * fv.abs().sqrt())
            parts.append(norm * (1.45 if i == 0 else 1.0))
        return self._unit(torch.cat(parts, -1))

    def _features(self, imgs, route):
        x = imgs.float().mul_(1 / 255)
        f = self._encode(torch.cat((x, x.flip((2,))), 0), route)
        left, right = f.chunk(2)
        return self._unit(left + right).half()

    @staticmethod
    def _kernel(sim):
        return 0.50 * sim + 0.30 * sim.square() + 0.20 * ((sim - 1.0) * 3.5).exp()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(1)
        self.gen = torch.Generator(device=self.dev).manual_seed(int(seed))
        self.rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        self.train_images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.dev)
        n = len(labels)
        patches = self._sample(-1, 2000)
        self.patch_mean, self.patch_proj = self._pca(patches, 48, 0.075)
        p = self._unit((patches - self.patch_mean) @ self.patch_proj)
        self.words = self._centers(p, 96, spherical=True)
        del p, patches
        self.models = []
        self.bank = []
        for route in range(4):
            self.models.append(self._fit_route(route))
            for start in range(0, n, 48):
                f = self._features(self.train_images[start:start + 48], route)
                if start == 0:
                    self.bank.append(f.new_empty(n, f.shape[1]))
                self.bank[route][start:start + len(f)].copy_(f)
        del self.train_images
        gram = torch.empty((n, n), device=self.dev, dtype=torch.float32)
        for start in range(0, n, 256):
            sl = slice(start, min(start + 256, n))
            sim = (self.bank[0][sl] @ self.bank[0].T).float()
            for bank in self.bank[1:]:
                sim.add_((bank[sl] @ bank.T).float())
            gram[sl] = self._kernel(sim.mul_(0.25))
        gram.diagonal().add_(0.32)
        targets = torch.zeros((n, len(self.classes)), device=self.dev)
        targets.scatter_(1, torch.as_tensor(labels, device=self.dev).long()[:, None], 1)
        self.bias = targets.mean(0)
        targets -= self.bias
        chol = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(targets, chol).contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = torch.as_tensor(np.ascontiguousarray(X), device=self.dev)
        result = []
        for batch in images.split(32):
            if not len(batch):
                continue
            sim = None
            for route, bank in enumerate(self.bank):
                f = self._features(batch, route)
                dots = (f @ bank.T).float()
                if sim is None:
                    sim = dots
                else:
                    sim.add_(dots)
            scores = self._kernel(sim.mul_(0.25)) @ self.alpha + self.bias
            result.append(scores.argmax(1))
        if not result:
            return self.classes[:0].copy()
        return self.classes[torch.cat(result).cpu().numpy()]
