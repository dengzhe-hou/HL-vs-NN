import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def _images(self, x):
        if isinstance(x, torch.Tensor):
            x = x.to(self.device)
        else:
            x = torch.as_tensor(np.ascontiguousarray(x), device=self.device)
        return x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    @staticmethod
    def _windows(x, size, step):
        b = x.shape[0]
        w = x.unfold(2, size, step).unfold(3, size, step)
        return w.permute(0, 2, 3, 1, 4, 5).reshape(b, w.shape[2], w.shape[3], -1)

    def _raw(self, x, size):
        w = self._windows(x, size, 2)
        b, h, s, _ = w.shape
        w = w.reshape(b, h, s, 3, -1)
        color = w.mean(-1)
        w = w - color.unsqueeze(-1)
        scale = w.square().mean((-1, -2), keepdim=True).add_(0.0016).rsqrt_()
        return torch.cat(((w * scale).flatten(-2), (color - 0.45) * 5.0), -1)

    def _sift(self, x):
        b = len(x)
        dx = torch.cat((x[:, :, :, 1:2] - x[:, :, :, :1],
                        (x[:, :, :, 2:] - x[:, :, :, :-2]) * 0.5,
                        x[:, :, :, -1:] - x[:, :, :, -2:-1]), 3)
        dy = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        power = dx.square() + dy.square()
        channel = power.argmax(1, keepdim=True)
        dx = dx.gather(1, channel)
        dy = dy.gather(1, channel)
        mag = (dx.square() + dy.square()).sqrt()
        orient = torch.atan2(dy, dx) * (4.0 / math.pi)
        lo = orient.floor()
        frac = orient - lo
        lo = lo.long().remainder_(8)
        hist = x.new_zeros((b, 8, 32, 32))
        hist.scatter_add_(1, lo, mag * (1 - frac))
        hist.scatter_add_(1, (lo + 1) % 8, mag * frac)
        cells = torch.cat((hist, x), 1).unfold(2, 4, 2).unfold(3, 4, 2).mean((-1, -2))
        blocks = self._windows(cells, 4, 1).reshape(b, 12, 12, 11, 16)
        orientation_hist = blocks[..., :8, :].flatten(-2)
        orientation_hist = (orientation_hist / (orientation_hist.sum(-1, keepdim=True) + 0.04)).sqrt() * 8
        color = (blocks[..., 8:, :].flatten(-2) - 0.45) * 1.5
        return torch.cat((orientation_hist, color), -1)

    def _desc(self, x, branch):
        if branch == 0:
            return self._raw(x, 6)
        if branch == 1:
            return self._raw(x, 10)
        if branch == 2:
            return self._sift(x)
        z = self._project(self._raw(x, 6), self.models[0])
        q = self._post(z, self.models[0]).sqrt()
        q = q @ self.context_axes
        cells = q.permute(0, 3, 1, 2).unfold(2, 2, 1).unfold(3, 2, 1).mean((-1, -2))
        return self._windows(cells, 5, 1)

    @staticmethod
    def _pca(x, dims, floor):
        mean = x.mean(0)
        xc = x - mean
        cov = (xc.T @ xc) / len(x)
        vals, vecs = torch.linalg.eigh(cov)
        vals = vals[-dims:].clamp_min(0)
        axes = vecs[:, -dims:] * (vals + vals[-1].clamp_min(1e-8) * floor).rsqrt()
        return mean, axes.contiguous()

    @staticmethod
    def _project(x, model):
        return (x - model["offset"]) @ model["axes"]

    @staticmethod
    def _params(model, mean, var, prior):
        inv = var.reciprocal()
        model.update(mean=mean, var=var, prior=prior,
                     linear=(mean * inv).T.contiguous(),
                     quad=(-0.5 * inv).T.contiguous(),
                     bias=prior.log() - 0.5 * (mean.square() * inv + var.log()).sum(1))

    @staticmethod
    def _post(z, m):
        return (z @ m["linear"] + z.square() @ m["quad"] + m["bias"]).softmax(-1)

    def _dictionary(self, x, dims, k):
        offset, axes = self._pca(x, dims, 0.007)
        m = dict(offset=offset, axes=axes)
        z = self._project(x, m)
        k = min(k, len(z))
        centers = z[torch.randperm(len(z), device=self.device, generator=self.gen)[:k]]
        for _ in range(12):
            counts = z.new_zeros(k)
            sums = torch.zeros_like(centers)
            for u in z.split(8192):
                idx = (u @ centers.T - 0.5 * centers.square().sum(1)).argmax(1)
                counts += torch.bincount(idx, minlength=k)
                sums.index_add_(0, idx, u)
            centers = torch.where(counts[:, None] > 0, sums / counts[:, None].clamp_min(1), centers)
        base = z.var(0, unbiased=False).clamp_min(1e-4)
        self._params(m, centers, base.expand_as(centers).contiguous(),
                     z.new_full((k,), 1.0 / k))
        for _ in range(16):
            mass = z.new_zeros(k)
            sx = torch.zeros_like(centers)
            ss = torch.zeros_like(centers)
            for u in z.split(8192):
                q = self._post(u, m)
                mass += q.sum(0)
                sx += q.T @ u
                ss += q.T @ u.square()
            den = mass[:, None] + 2
            mu = (sx + 2 * m["mean"]) / den
            var = (ss + 2 * (base + m["mean"].square())) / den - mu.square()
            self._params(m, mu, torch.maximum(var, base * 0.055), (mass + 1) / (len(z) + k))
        return m

    def _pool(self, h, bins):
        key = (h, bins)
        if key not in self.pools:
            t = (torch.arange(h, device=self.device) + 0.5) * (bins / h)
            centers = torch.arange(bins, device=self.device) + 0.5
            w = (1 - (centers[:, None] - t).abs()).clamp_min(0)
            w = w / w.sum(1, keepdim=True)
            self.pools[key] = (w[:, None, :, None] * w[None, :, None, :]).reshape(bins * bins, h * h)
        return self.pools[key]

    def _feature(self, x, branch):
        m = self.models[branch]
        desc = self._desc(x, branch)
        b, h, _, _ = desc.shape
        z = self._project(desc.flatten(1, 2), m)
        q = self._post(z, m)
        z2 = torch.cat((z, z.square()), -1)
        p = torch.cat((self._pool(h, 1), self._pool(h, 2)), 0)
        w = q[:, None] * p[None, :, :, None]
        mass = w.sum(2).unsqueeze(-1)
        first, second = (w.transpose(-1, -2) @ z2[:, None]).chunk(2, -1)
        mu, var = m["mean"], m["var"]
        centered = first - mass * mu
        second = (second - first * mu - centered * mu - mass * var) / var
        fisher = torch.cat((centered * var.rsqrt(), second * 0.70710678), -1)
        fisher = fisher * m["prior"].rsqrt()[:, None]
        fisher = self._unit((fisher.sign() * fisher.abs().sqrt()).flatten(2))
        hist = self._unit((self._pool(h, 4) @ q).clamp_min(0).sqrt())
        return torch.cat((fisher[:, 0] * 0.50, fisher[:, 1:].flatten(1) * 0.36,
                          hist.reshape(b, -1) * 0.12), 1)

    def _symmetric(self, x, branch):
        a, b = self._feature(torch.cat((x, x.flip((3,))), 0), branch).chunk(2)
        return self._unit(a + b)

    @staticmethod
    def _kernel(dot):
        dot.clamp_(-1, 1)
        return (dot - 1).mul_(3.5).exp_().add_(dot, alpha=0.25)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        self.pools = {}
        self.bank = []
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        for branch, (dims, k) in enumerate(((32, 96), (36, 80), (32, 64), (40, 96))):
            subset = rng.permutation(n)[:1536]
            local = []
            for start in range(0, len(subset), 32):
                x = self._images(X_train[subset[start:start + 32]])
                d = self._desc(x, branch).flatten(1, 2)
                rows = torch.randperm(d.shape[1], generator=self.gen, device=self.device)[:64]
                local.append(d[:, rows].reshape(-1, d.shape[-1]))
            samples = torch.cat(local)
            del local, d
            model = self._dictionary(samples, dims, k)
            self.models.append(model)
            if branch == 0:
                q = self._post(self._project(samples, model), model).sqrt()
                _, axes = self._pca(q, 20, 0.035)
                self.context_axes = axes
                del q
            del samples
            for start in range(0, n, 48):
                feature = self._symmetric(self._images(X_train[start:start + 48]), branch)
                if start == 0:
                    bank = torch.empty((n, feature.shape[1]), device=self.device, dtype=self.storage)
                bank[start:start + len(feature)] = feature
            self.bank.append(bank)
        self.mix = (0.26, 0.21, 0.18, 0.35)
        gram = torch.empty((n, n), device=self.device)
        for start in range(0, n, 512):
            sl = slice(start, min(start + 512, n))
            dot = None
            for weight, bank in zip(self.mix, self.bank):
                v = (bank[sl] @ bank.T).float()
                if dot is None:
                    dot = v.mul_(weight)
                else:
                    dot.add_(v, alpha=weight)
            gram[sl] = self._kernel(dot)
        gram.diagonal().add_(0.18)
        rhs = torch.zeros((n, len(self.classes)), device=self.device)
        rhs.scatter_(1, torch.as_tensor(labels, device=self.device).long()[:, None], 1)
        self.prior = rhs.mean(0)
        rhs -= self.prior
        block = 2048
        for i in range(0, n, block):
            end = min(n, i + block)
            here = slice(i, end)
            chol = torch.linalg.cholesky(gram[here, here])
            gram[here, here] = chol
            rhs[here] = torch.linalg.solve_triangular(chol, rhs[here], upper=False)
            if end < n:
                tail = gram[end:, here]
                tail.copy_(torch.linalg.solve_triangular(chol, tail.T, upper=False).T)
                rhs[end:].addmm_(tail, rhs[here], alpha=-1)
                for j in range(end, n, block):
                    stop = min(j + block, n)
                    gram[j:stop, end:stop].addmm_(gram[j:stop, here], gram[end:stop, here].T, alpha=-1)
        for i in reversed(range(0, n, block)):
            end = min(n, i + block)
            here = slice(i, end)
            if end < n:
                rhs[here].addmm_(gram[end:, here].T, rhs[end:], alpha=-1)
            rhs[here] = torch.linalg.solve_triangular(gram[here, here].T, rhs[here], upper=True)
        self.coef = rhs
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        outputs = []
        for start in range(0, len(X), 32):
            x = self._images(X[start:start + 32])
            dot = None
            for branch, (weight, bank) in enumerate(zip(self.mix, self.bank)):
                f = self._symmetric(x, branch).to(self.storage)
                v = (f @ bank.T).float()
                if dot is None:
                    dot = v.mul_(weight)
                else:
                    dot.add_(v, alpha=weight)
            score = self._kernel(dot) @ self.coef + self.prior
            outputs.append(score.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(outputs)]
