import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True).clamp_min(1e-12))

    def _images(self, X):
        if isinstance(X, torch.Tensor):
            return X.to(device=self.device, dtype=torch.float32) * (1.0 / 255)
        return torch.as_tensor(
            np.ascontiguousarray(X), device=self.device, dtype=torch.float32
        ) * (1.0 / 255)

    @staticmethod
    def _patches(x, size, stride):
        p = x.unfold(1, size, stride).unfold(2, size, stride)
        return p.contiguous().flatten(3)

    def _raw(self, x):
        p = self._patches(x, 6, 2)
        p = p.unflatten(-1, (3, 36))
        mean = p.mean(-1, keepdim=True)
        detail = p - mean
        scale = torch.rsqrt(detail.square().mean((-2, -1), keepdim=True) + 0.003)
        return ((detail + 0.3 * (mean - 0.47)) * scale).flatten(-2)

    @staticmethod
    def _pca(x, dim, damping):
        mean = x.mean(0)
        c = x - mean
        cov = c.T @ c / len(c)
        val, vec = torch.linalg.eigh(cov.double())
        val = val[-dim:].float().clamp_min(0)
        vec = vec[:, -dim:].float()
        proj = vec * torch.rsqrt(val + damping * val.mean().clamp_min(1e-8))
        return mean, proj.contiguous()

    @staticmethod
    def _transform(x, pca):
        return (x - pca[0]) @ pca[1]

    def _sample(self, X, fn, n_images, per_image):
        ids = self.rng.choice(len(X), min(n_images, len(X)), replace=False)
        chunks = []
        for start in range(0, len(ids), 48):
            idx = ids[start:start + 48]
            x = self._images(X[idx])
            x[::2] = x[::2].flip((2,))
            p = fn(x).flatten(1, 2)
            positions = torch.randint(
                p.shape[1], (len(p), min(per_image, p.shape[1])),
                generator=self.gen, device=self.device
            )
            chunks.append(p.gather(1, positions[..., None].expand(-1, -1, p.shape[-1])))
        return torch.cat(chunks).flatten(0, 1)

    def _dictionary(self, x, k):
        x = self._unit(x)
        k = min(k, len(x))
        ids = torch.randperm(len(x), device=self.device, generator=self.gen)[:k]
        centers = x[ids].clone()
        for step in range(16):
            sums = torch.zeros_like(centers)
            for part in x.split(8192):
                assignment = (part @ centers.T).argmax(1)
                sums.index_add_(0, assignment, part)
            empty = sums.square().sum(1) < 1e-8
            replacements = torch.randint(len(x), (k,), device=self.device, generator=self.gen)
            centers = self._unit(torch.where(empty[:, None], x[replacements], sums))
        return centers.T.contiguous()

    def _activate(self, x, dictionary, threshold):
        response = self._unit(x) @ dictionary
        return (response - threshold).clamp_min_(0)

    def _first(self, x):
        p = self._transform(self._raw(x), self.pca1)
        return self._activate(p, self.dict1, 0.19)

    def _context(self, a):
        x = self._transform(a, self.channel_pca)
        x = (x[:, :-1, :-1] + x[:, 1:, :-1] +
             x[:, :-1, 1:] + x[:, 1:, 1:]) * 0.25
        h, w = x.shape[1:3]
        return torch.cat([
            x[:, i:i + h - 4:1, j:j + w - 4:1]
            for i in (0, 2, 4) for j in (0, 2, 4)
        ], dim=-1)

    def _gaussian(self, x):
        k = min(64, len(x))
        ids = torch.randperm(len(x), device=self.device, generator=self.gen)[:k]
        means = x[ids].clone()
        var = x.var(0, unbiased=False).clamp_min(0.03).expand_as(means).clone()
        weight = x.new_full((k,), 1 / k)
        for _ in range(20):
            inv = var.reciprocal()
            bias = weight.log() - 0.5 * (var.log() + means.square() * inv).sum(1)
            count = torch.zeros_like(weight)
            s1 = torch.zeros_like(means)
            s2 = torch.zeros_like(means)
            for v in x.split(8192):
                vv = v.square()
                q = (v @ (means * inv).T - 0.5 * (vv @ inv.T) + bias).softmax(1)
                count += q.sum(0)
                s1 += q.T @ v
                s2 += q.T @ vv
            denom = count[:, None].clamp_min(1e-6)
            means = s1 / denom
            var = (s2 / denom - means.square()).clamp_min(0.035)
            weight = count.clamp_min(1) / count.clamp_min(1).sum()
        inv = var.reciprocal()
        self.gmean = means
        self.ginv = inv
        self.gscale = inv.sqrt()
        self.gprior = weight.rsqrt().unsqueeze(1)
        self.glinear = (means * inv).T.contiguous()
        self.gquad = (-0.5 * inv.T).contiguous()
        self.gbias = weight.log() - 0.5 * (var.log() + means.square() * inv).sum(1)

    def _regions(self, h, w, grids):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        masks = []
        for g in grids:
            for i in range(g):
                wy = (1 - (y * g - i - 0.5).abs()).clamp_min(0)
                for j in range(g):
                    wx = (1 - (x * g - j - 0.5).abs()).clamp_min(0)
                    m = (wy[:, None] * wx).flatten()
                    masks.append(m / m.sum())
        return torch.stack(masks)

    def _pool(self, a, masks):
        pooled = masks @ a.flatten(1, 2)
        return self._unit(pooled.clamp_min_(0).sqrt_().flatten(1))

    def _fisher(self, p):
        v = p.flatten(1, 2).contiguous()
        vv = v.square()
        q = (v @ self.glinear + vv @ self.gquad + self.gbias).softmax(-1)
        q = self.fmask[None, :, :, None] * q[:, None, :, :]
        q = q.transpose(2, 3).flatten(1, 2)
        mass = q.sum(-1).unflatten(1, (len(self.fmask), -1)).unsqueeze(-1)
        s1 = (q @ v).unflatten(1, (len(self.fmask), -1))
        s2 = (q @ vv).unflatten(1, (len(self.fmask), -1))
        delta = s1 - mass * self.gmean
        first = delta * self.gscale * self.gprior
        second = ((s2 - self.gmean * (s1 + delta)) * self.ginv - mass)
        z = torch.cat((first, second * self.gprior * (1 / math.sqrt(2))), -1)
        z = z.sign() * z.abs().sqrt()
        return self._unit(z.flatten(1))

    def _features(self, x):
        a = self._first(x)
        p = self._transform(self._context(a), self.pca2)
        b = self._activate(p, self.dict2, 0.11)
        f = self._fisher(p[..., -32:])
        return torch.cat((0.55 * self._pool(a, self.mask1),
                          0.8 * self._pool(b, self.mask2), 0.65 * f), 1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(labels, device=self.device)
        raw = self._sample(X_train, self._raw, 8000, 24)
        self.pca1 = self._pca(raw, 96, 0.075)
        self.dict1 = self._dictionary(self._transform(raw, self.pca1), 512)
        act = self._activate(self._transform(raw, self.pca1), self.dict1, 0.19)
        self.channel_pca = self._pca(act, 64, 0.08)
        del act, raw
        ctx = self._sample(X_train, lambda x: self._context(self._first(x)), 9000, 16)
        self.pca2 = self._pca(ctx, 144, 0.13)
        p = self._transform(ctx, self.pca2)
        del ctx
        self.dict2 = self._dictionary(p, 1536)
        self._gaussian(p[:, -32:].contiguous())
        del p
        self.mask1 = self._regions(14, 14, (3,))
        self.mask2 = self._regions(9, 9, (1, 3))
        self.fmask = self._regions(9, 9, (2,))
        n = len(labels)
        c = len(self.classes)
        first = self._features(self._images(X_train[:1]))
        d = first.shape[1]
        gram = first.new_zeros((d, d))
        rhs = first.new_zeros((d, c))
        total = first.new_zeros(d)
        prior = torch.bincount(labels, minlength=c).float() / n
        eye = torch.eye(c, device=self.device)
        for start in range(0, n, 512):
            feats = []
            end = min(start + 512, n)
            for j in range(start, end, 32):
                x = self._images(X_train[j:min(j + 32, end)])
                feats.append(self._features(torch.cat((x, x.flip((2,))), 0))
                             .reshape(2, len(x), d).transpose(0, 1).reshape(-1, d))
            f = torch.cat(feats)
            y = eye[labels[start:end]].repeat_interleave(2, dim=0)
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, y - prior)
            total += f.sum(0)
        mean = total / (2 * n)
        gram.addr_(total, mean, alpha=-1)
        gram.diagonal().add_(0.9)
        chol = torch.linalg.cholesky(gram)
        self.weights = torch.cholesky_solve(rhs, chol).contiguous()
        self.bias = prior - mean @ self.weights
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        out = []
        for start in range(0, len(X), 32):
            x = self._images(X[start:start + 32])
            f = self._features(torch.cat((x, x.flip((2,))), 0))
            score = (f @ self.weights).reshape(2, len(x), -1).mean(0) + self.bias
            out.append(score.argmax(1))
        return self.classes[torch.cat(out).cpu().numpy()]
