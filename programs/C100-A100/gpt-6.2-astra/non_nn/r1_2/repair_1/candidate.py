import math
import numpy as np
import torch


class Classifier:
    def _images(self, x):
        if isinstance(x, np.ndarray) and any(s < 0 for s in x.strides):
            x = np.ascontiguousarray(x)
        return torch.as_tensor(x, device=self.device).float().mul_(1.0 / 255.0)

    def _windows(self, x, width, stride, dilation=1):
        span = 1 + (width - 1) * dilation
        w = x.unfold(1, span, stride).unfold(2, span, stride)
        return w[..., ::dilation, ::dilation].permute(0, 1, 2, 4, 5, 3)

    def _raw(self, x):
        w = self._windows(x, 6, 2)
        mean = w.mean((-3, -2), keepdim=True)
        diff = w - mean
        scale = (diff.square().mean((-3, -2, -1), keepdim=True) + 0.0009).rsqrt()
        return torch.cat(((diff * scale).flatten(3),
                          3.0 * (mean.flatten(3) - 0.5)), dim=-1)

    def _hog(self, x):
        px = torch.cat((x[:, :, :1], x, x[:, :, -1:]), 2)
        py = torch.cat((x[:, :1], x, x[:, -1:]), 1)
        dx = px[:, :, 2:] - px[:, :, :-2]
        dy = py[:, 2:] - py[:, :-2]
        idx = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, idx)
        gy = dy.gather(-1, idx)
        orient = (gx * self.cosines + gy * self.sines).clamp_min_(0)
        mag2 = gx.square() + gy.square()
        orient = orient.square().square() * (mag2 + 1.e-7).pow(-1.5)
        cell = torch.cat((orient, x), -1).reshape(len(x), 16, 2, 16, 2, -1).mean((2, 4))
        w = self._windows(cell, 4, 1)
        g = w[..., :-3].sqrt()
        g = g * (g.square().mean((-3, -2, -1), keepdim=True) + 0.008).rsqrt()
        rgb = w[..., -3:]
        mu = rgb.mean((-3, -2), keepdim=True)
        rgb = (rgb - mu) * ((rgb - mu).square().mean(
            (-3, -2, -1), keepdim=True) + 0.0025).rsqrt()
        return torch.cat((g.flatten(3), rgb.flatten(3), (mu.flatten(3) - 0.5) * 4), -1)

    def _unit(self, x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1.e-12).rsqrt_()

    def _descriptor(self, x, kind):
        if kind == 1:
            return self._hog(x)
        a = self._raw(x)
        if kind == 0:
            return a
        z = self._unit((a - self.raw_mean) @ self.raw_proj)
        response = ((z @ self.filters) - 0.18).clamp_min_(0)
        cell = response.unfold(1, 3, 1).unfold(2, 3, 1).mean((-2, -1))
        return self._windows(cell, 3, 1, 2).flatten(3)

    def _sample(self, images, kind, count=3072):
        idx = self.rng.permutation(len(images))[:count]
        chunks = []
        for i in range(0, len(idx), 32):
            x = self._images(images[idx[i:i + 32]])
            desc = self._descriptor(x, kind).flatten(1, 2)
            pos = torch.randint(desc.shape[1], (len(x), 24), generator=self.gen,
                                device=self.device)
            chunks.append(desc[torch.arange(len(x), device=self.device)[:, None], pos])
        return torch.cat(chunks).flatten(0, 1)

    def _pca(self, x, dim, power):
        mean = x.mean(0)
        xc = x - mean
        cov = (xc.T @ xc) / len(x)
        vals, vecs = torch.linalg.eigh(cov)
        vals = vals[-dim:].clamp_min(0)
        proj = vecs[:, -dim:] * (vals + vals.mean() * 0.025 + 1.e-8).pow(-power)
        return mean, proj.contiguous()

    def _centers(self, x, k, spherical):
        centers = x[torch.randperm(len(x), device=self.device, generator=self.gen)[:k]]
        for _ in range(16):
            idx = torch.randint(len(x), (min(24576, len(x)),), device=self.device,
                                generator=self.gen)
            a = x[idx]
            score = a @ centers.T
            if not spherical:
                score -= 0.5 * centers.square().sum(1)
            label = score.argmax(1)
            sums = torch.zeros_like(centers).index_add_(0, label, a)
            counts = torch.zeros(k, device=self.device).index_add_(
                0, label, torch.ones_like(label, dtype=a.dtype))
            means = sums / counts.clamp_min(1)[:, None]
            centers = torch.where(counts[:, None] > 0, means, a[:k])
            if spherical:
                centers = self._unit(centers)
        return centers

    def _parameters(self, means, var, weights):
        inv = var.reciprocal()
        linear = (means * inv).T.contiguous()
        quad = (-0.5 * inv).T.contiguous()
        bias = weights.log() - 0.5 * (var.log() + means.square() * inv).sum(1)
        return linear, quad, bias

    def _dictionary(self, local, dims, k):
        mean, proj = self._pca(local, dims, 0.46)
        x = (local - mean) @ proj
        mu = self._centers(x, k, False)
        total_var = x.var(0, unbiased=False).clamp_min_(0.0001)
        var = total_var.expand_as(mu).contiguous()
        weights = torch.full((k,), 1.0 / k, device=self.device)
        x2 = x.square()
        for _ in range(18):
            linear, quad, bias = self._parameters(mu, var, weights)
            q = (x @ linear + x2 @ quad + bias).softmax(1)
            mass = q.sum(0).clamp_min_(1.e-5)
            mu = (q.T @ x) / mass[:, None]
            var = torch.maximum((q.T @ x2) / mass[:, None] - mu.square(),
                                0.045 * total_var + 1.e-5)
            weights = mass / mass.sum()
        linear, quad, bias = self._parameters(mu, var, weights)
        return mean, proj, linear, quad, bias, mu, var.rsqrt(), weights

    def _pool(self, h, w):
        key = (h, w)
        if key not in self.pools:
            y = ((torch.arange(h, device=self.device) + 0.5) / h * 2 - 0.5).clamp(0, 1)
            x = ((torch.arange(w, device=self.device) + 0.5) / w * 2 - 0.5).clamp(0, 1)
            quadrants = [v[:, None] * u for v in (1 - y, y) for u in (1 - x, x)]
            self.pools[key] = torch.stack([torch.ones_like(quadrants[0])] + quadrants
                                          ).reshape(1, 5, h * w, 1)
        return self.pools[key]

    def _encode(self, x, kind):
        desc = self._descriptor(x, kind)
        b, h, w, _ = desc.shape
        mean, proj, linear, quad, bias, mu, iv, weights = self.models[kind]
        z = (desc.flatten(1, 2) - mean) @ proj
        z2 = z.square()
        q = (z @ linear + z2 @ quad + bias).softmax(-1)
        k = q.shape[-1]
        pooled = (q[:, None] * self._pool(h, w)).transpose(2, 3).reshape(b, 5 * k, h * w)
        mass = pooled.sum(-1).reshape(b, 5, k, 1)
        sums = (pooled @ torch.cat((z, z2), -1)).reshape(b, 5, k, -1)
        first, second = sums.chunk(2, -1)
        residual = first - mass * mu
        second = ((second - mu * (first + residual)) * iv.square() - mass) * 0.70710678
        f = torch.cat((residual * iv, second), -1) * weights.clamp_min(1.e-6).rsqrt()[:, None]
        f = f.sign() * f.abs().sqrt()
        f = self._unit(f.flatten(2))
        f[:, 0] *= 1.35
        return self._unit(f.flatten(1))

    def _feature(self, x, kind):
        f = self._encode(torch.cat((x, x.flip((2,))), 0), kind)
        a, b = f.chunk(2, 0)
        return self._unit(a + b).half()

    def _kernel(self, s):
        s = s.float()
        return s * (0.35 + s * (0.45 + 0.20 * s))

    def _solve(self, gram, targets):
        n = len(gram)
        block = 2048
        for i in range(0, n, block):
            j = min(n, i + block)
            diag = torch.linalg.cholesky(gram[i:j, i:j].contiguous())
            gram[i:j, i:j].copy_(diag)
            if j < n:
                panel = torch.linalg.solve_triangular(
                    diag, gram[j:, i:j].T.contiguous(), upper=False).T.contiguous()
                gram[j:, i:j].copy_(panel)
                for r in range(j, n, block):
                    end = min(n, r + block)
                    gram[r:end, j:end].addmm_(panel[r-j:end-j], panel[:end-j].T, alpha=-1)
        y = targets.clone()
        for i in range(0, n, block):
            j = min(i + block, n)
            if i:
                y[i:j].addmm_(gram[i:j, :i], y[:i], alpha=-1)
            y[i:j] = torch.linalg.solve_triangular(gram[i:j, i:j], y[i:j], upper=False)
        for i in reversed(range(0, n, block)):
            j = min(i + block, n)
            if j < n:
                y[i:j].addmm_(gram[j:, i:j].T, y[j:], alpha=-1)
            y[i:j] = torch.linalg.solve_triangular(gram[i:j, i:j].T, y[i:j], upper=True)
        return y

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        angles = torch.arange(12, device=self.device) * (math.pi / 6)
        self.cosines, self.sines = angles.cos(), angles.sin()
        self.pools, self.models, self.refs = {}, [], []
        self.mix = (0.24, 0.28, 0.48)
        n = len(labels)
        for kind, (dims, k) in enumerate(((32, 64), (40, 64), (56, 64))):
            local = self._sample(X_train, kind)
            if kind == 0:
                self.raw_mean, self.raw_proj = self._pca(local, 64, 0.47)
                filters = self._centers(self._unit((local - self.raw_mean) @ self.raw_proj),
                                        min(192, len(local)), True)
                self.filters = filters.T.contiguous()
            self.models.append(self._dictionary(local, dims, min(k, len(local))))
            del local
            for i in range(0, n, 48):
                feat = self._feature(self._images(X_train[i:i + 48]), kind)
                if i == 0:
                    self.refs.append(torch.empty((n, feat.shape[1]), dtype=torch.float16,
                                                 device=self.device))
                self.refs[kind][i:i + len(feat)].copy_(feat)
        gram = torch.empty((n, n), dtype=torch.float32, device=self.device)
        for i in range(0, n, 256):
            j = min(i + 256, n)
            sim = sum(weight * (ref[i:j] @ ref[:j].T).float()
                      for ref, weight in zip(self.refs, self.mix))
            gram[i:j, :j] = self._kernel(sim)
        gram.diagonal().add_(0.30)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.prior = targets.mean(0)
        self.alpha = self._solve(gram, targets - self.prior)
        del gram
        self.predict(X_train[:1])
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = []
        for i in range(len(X)):
            x = self._images(X[i:i + 1]).contiguous()
            sim = sum(weight * (self._feature(x, kind) @ ref.T).float()
                      for kind, (weight, ref) in enumerate(zip(self.mix, self.refs)))
            scores = self._kernel(sim) @ self.alpha + self.prior
            result.append(scores.argmax(1))
        if not result:
            return self.classes[:0]
        return self.classes[torch.cat(result).cpu().numpy()]
