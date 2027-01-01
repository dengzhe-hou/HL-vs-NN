import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x / x.square().sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()

    def _images(self, images):
        x = torch.as_tensor(np.ascontiguousarray(images), device=self.device)
        return x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    @staticmethod
    def _patches(x, size):
        p = x.unfold(2, size, 2).unfold(3, size, 2)
        return p.permute(0, 2, 3, 1, 4, 5).reshape(x.shape[0], -1, 3 * size * size)

    @staticmethod
    def _contrast(p):
        p = p - p.mean(dim=-1, keepdim=True)
        return p * torch.rsqrt(p.square().mean(dim=-1, keepdim=True) + 0.001)

    def _pooling(self, side, grids):
        u = (torch.arange(side, device=self.device).float() + 0.5) / side
        masks = []
        for g in grids:
            centers = (torch.arange(g, device=self.device).float() + 0.5) / g
            hats = (1.0 - (centers[:, None] - u).abs() * g).clamp_min(0)
            w = (hats[:, None, :, None] * hats[None, :, None, :]).reshape(g * g, -1)
            masks.append(w / w.sum(dim=1, keepdim=True))
        return torch.cat(masks).to(self.fast)

    def _sample(self, images, size):
        idx = self.rng.choice(len(images), min(4096, len(images)), replace=False)
        samples = []
        for start in range(0, len(idx), 96):
            x = self._images(images[idx[start:start + 96]])
            p = self._patches(x, size)
            ids = torch.as_tensor(
                self.rng.integers(p.shape[1], size=(len(x), 32)), device=self.device
            )
            rows = torch.arange(len(x), device=self.device)[:, None]
            samples.append(self._contrast(p[rows, ids]))
        return torch.cat(samples).flatten(0, 1)

    def _centers(self, x, count, iterations):
        count = min(count, len(x))
        ids = self.rng.choice(len(x), count, replace=False)
        c = x[ids].clone()
        for _ in range(iterations):
            sums = torch.zeros_like(c)
            ct = c.T.contiguous().to(self.fast)
            for chunk in x.split(8192):
                nearest = (chunk.to(self.fast) @ ct).argmax(dim=1)
                sums.index_add_(0, nearest, chunk)
            c = torch.where(sums.square().sum(1, keepdim=True) > 0,
                            self._unit(sums), c)
        return c

    def _dictionary(self, p, size):
        mean = p.mean(0)
        centered = p - mean
        eigen, basis = torch.linalg.eigh(centered.T @ centered / len(p))
        whitening = (basis * (eigen.clamp_min(0) + 0.09).rsqrt()) @ basis.T
        white = self._unit(centered @ whitening)
        centers = self._centers(white, 1536, 9)
        side = (32 - size) // 2 + 1
        return (size, mean, whitening, centers.T.contiguous().to(self.fast),
                self._pooling(side, (2, 3)))

    def _fit_fisher(self, p):
        mean = p.mean(0)
        p = p - mean
        eigen, basis = torch.linalg.eigh(p.T @ p / len(p))
        d = 24
        proj = basis[:, -d:] * (eigen[-d:].clamp_min(0) + 0.04).rsqrt()
        x = p @ proj
        k = min(64, len(x))
        mu = x[self.rng.choice(len(x), k, replace=False)].clone()
        var = x.var(0, unbiased=False).clamp_min(0.04).expand_as(mu).clone()
        pi = torch.full((k,), 1.0 / k, device=self.device)
        for _ in range(20):
            a, b, bias = self._gaussian(mu, var, pi)
            n = torch.zeros_like(pi)
            first = torch.zeros_like(mu)
            second = torch.zeros_like(mu)
            for v in x.split(8192):
                v2 = v.square()
                q = (v @ a + v2 @ b + bias).softmax(1)
                n += q.sum(0)
                first += q.T @ v
                second += q.T @ v2
            denom = n[:, None].clamp_min(1e-6)
            new_mu = first / denom
            var = torch.where(denom > 1, (second / denom - new_mu.square()).clamp_min(0.035), var)
            mu = torch.where(denom > 1, new_mu, mu)
            pi = n.clamp_min(1) / n.clamp_min(1).sum()
        return (mean, proj, *self._gaussian(mu, var, pi), mu, var.rsqrt(),
                pi.rsqrt()[:, None], self._pooling(14, (2,)).float())

    @staticmethod
    def _gaussian(mu, var, pi):
        inv = var.reciprocal()
        bias = pi.log() - 0.5 * (var.log() + mu.square() * inv).sum(1)
        return (mu * inv).T.contiguous(), (-0.5 * inv).T.contiguous(), bias

    def _fisher(self, patches):
        mean, proj, a, b, bias, mu, invstd, prior, pool = self.fisher
        v = (patches - mean) @ proj
        v2 = v.square()
        q = (v @ a + v2 @ b + bias).softmax(-1)
        weighted = q[:, None, :, :] * pool[None, :, :, None]
        wt = weighted.transpose(-1, -2)
        n = wt.sum(-1, keepdim=True)
        s = wt @ v[:, None]
        t = wt @ v2[:, None]
        f = (s - n * mu) * invstd * prior
        h = ((t - 2 * s * mu + n * mu.square()) * invstd.square() - n) * prior
        fv = torch.cat((f, h * math.sqrt(0.5)), dim=-1)
        fv = fv.sign() * fv.abs().sqrt()
        return self._unit(fv.flatten(2)).flatten(1) * 0.5

    def _features(self, x):
        parts = []
        for size, mean, white, centers, pool in self.books:
            p = self._contrast(self._patches(x, size))
            z = self._unit((p - mean) @ white).to(self.fast)
            sim = (z @ centers).float()
            act = (sim - 0.18).clamp_min_(0).to(self.fast)
            pooled = (pool @ act).float().clamp_min_(0).sqrt_()
            parts.append(self._unit(pooled.flatten(1)))
            if size == 6:
                parts.append(self._fisher(p) * 0.78)
        rgb = x.reshape(len(x), 3, 4, 8, 4, 8).mean((3, 5))
        parts.append(self._unit((rgb - 0.45).flatten(1)) * 0.35)
        return self._unit(torch.cat(parts, dim=1)).to(self.fast)

    def _kernel(self, f):
        dot = (f @ self.anchor_t).float().clamp_(-1, 1)
        d2 = dot.square()
        d4 = d2.square()
        return 0.15 * dot + 0.5 * d4 + 0.35 * d4.square()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fast = torch.float16 if self.device.type == "cuda" else torch.float32
        self.rng = np.random.default_rng(seed)
        images = np.asarray(X_train)
        self.classes, targets = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        self.books = []
        for size in (6, 10):
            sample = self._sample(images, size)
            self.books.append(self._dictionary(sample, size))
            if size == 6:
                self.fisher = self._fit_fisher(sample)
            del sample

        m = min(8192, len(images))
        anchor_ids = self.rng.choice(len(images), m, replace=False)
        anchors = []
        for start in range(0, m, 64):
            x = self._images(images[anchor_ids[start:start + 64]])
            if (start // 64) % 2:
                x = x.flip((3,))
            anchors.append(self._features(x))
        self.anchor_t = torch.cat(anchors).T.contiguous()
        del anchors
        gram = torch.empty((m, m), device=self.device)
        for start in range(0, m, 256):
            gram[start:start + 256] = self._kernel(self.anchor_t[:, start:start + 256].T)
        gram.mul_(0.35)
        gram.diagonal().add_(0.3)
        rhs = torch.zeros((m, len(self.classes)), device=self.device)
        labels = torch.eye(len(self.classes), device=self.device)[
            torch.as_tensor(targets, device=self.device)
        ]
        self.offset = labels.mean(0)
        labels -= self.offset
        for start in range(0, len(images), 512):
            ks = []
            for j in range(start, min(start + 512, len(images)), 64):
                x = self._images(images[j:j + 64])
                k1 = self._kernel(self._features(x))
                k2 = self._kernel(self._features(x.flip((3,))))
                ks.append((k1 + k2) * 0.5)
            k = torch.cat(ks)
            gram.addmm_(k.T, k)
            rhs.addmm_(k.T, labels[start:start + len(k)])
        factor = torch.linalg.cholesky(gram.double())
        self.weights = torch.cholesky_solve(rhs.double(), factor).float()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(len(images)):
            x = self._images(images[i:i + 1])
            f = self._features(torch.cat((x, x.flip((3,))), dim=0))
            score = self._kernel(f).mean(0) @ self.weights + self.offset
            result[i] = self.classes[score.argmax().item()]
        return result
