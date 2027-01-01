import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    @staticmethod
    def _windows(x, size, stride):
        patches = x.unfold(1, size, stride).unfold(2, size, stride)
        return patches.flatten(3)

    def _pixels(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).float().mul_(1 / 255)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        p = self._windows(x, 6, 1 if coarse else 2)
        colors = p.unflatten(-1, (3, 36)).mean(-1)
        p = p - p.mean(-1, keepdim=True)
        inv = (p.square().mean(-1, keepdim=True) + 0.002).rsqrt()
        return torch.cat((p * inv, 3 * (colors - 0.5), 0.5 * inv.log()), -1)

    def _hog(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        x[:, :, 2:] - x[:, :, :-2],
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1],
                        x[:, 2:] - x[:, :-2],
                        x[:, -1:] - x[:, -2:-1]), 1)
        energy = dx.square() + dy.square()
        mag, channel = energy.max(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, channel), dx.gather(-1, channel)) * (8 / math.pi)
        base = angle.floor()
        frac = angle - base
        idx = base.long().remainder_(16)
        mag = mag.sqrt_()
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_add_(-1, idx, mag * (1 - frac))
        hist.scatter_add_(-1, (idx + 1) % 16, mag * frac)
        cells = torch.cat((hist[..., :8] + hist[..., 8:], hist * 0.5, x), -1)
        cells = cells.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        p = self._windows(cells, 4, 1).unflatten(-1, (27, 16))
        g = p[..., :24, :].flatten(-2)
        g = g * (g.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        return torch.cat((g.clamp_max_(4).sqrt_(), (p[..., 24:, :].flatten(-2) - 0.5) * 3), -1)

    def _parts(self, x):
        p = self._raw(x, False)
        z = self._unit(self._project(p, self.parts))
        sim = z @ self.parts["atoms"]
        a = (sim - sim.amax(-1, keepdim=True) * 0.52).clamp_min_(0)
        a = a.reshape(-1, 7, 2, 7, 2, a.shape[-1]).mean((2, 4)).sqrt_()
        return self._windows(a, 3, 1)

    def _local(self, x, kind):
        if kind == 2:
            return self._hog(x)
        if kind == 3:
            return self._parts(x)
        return self._raw(x, kind == 1)

    @staticmethod
    def _project(x, model):
        return x @ model["proj"] + model["bias"]

    def _sample(self, x, kind):
        ids = self.rng.permutation(len(x))[:4096]
        count = 16 if kind == 3 else 32
        out = None
        for i in range(0, len(ids), 48):
            imgs = self._pixels(x[ids[i:i + 48]])
            imgs[::2] = imgs[::2].flip((2,))
            p = self._local(imgs, kind).flatten(1, 2)
            ix = torch.randint(p.size(1), (len(p), count, 1), generator=self.gen,
                               device=self.device)
            if out is None:
                out = p.new_empty((len(ids), count, p.size(-1)))
            out[i:i + len(p)] = p.gather(1, ix.expand(-1, -1, p.size(-1)))
        return out.flatten(0, 1)

    def _pca(self, x, dim):
        center = x.mean(0)
        x.sub_(center)
        cov = x.T @ x / len(x)
        val, vec = torch.linalg.eigh(cov)
        val = val[-dim:].clamp_min(0)
        proj = (vec[:, -dim:] * (val + 0.025 * val.mean() + 1e-6).rsqrt()).contiguous()
        return {"proj": proj, "bias": -(center @ proj)}, x @ proj

    def _cluster(self, z, k, spherical):
        k = min(k, len(z))
        ids = torch.randperm(len(z), generator=self.gen, device=self.device)[:k]
        means = z[ids]
        for _ in range(19 if spherical else 12):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            offset = 0 if spherical else -0.5 * means.square().sum(1)
            for batch in z.split(4096):
                idx = (batch @ means.T + offset).argmax(1)
                sums.index_add_(0, idx, batch)
                counts.scatter_add_(0, idx, torch.ones_like(idx, dtype=z.dtype))
            means = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], means)
            if spherical:
                means = self._unit(means)
        return means, counts

    def _set_gmm(self, model, mu, var, prior):
        inv = var.reciprocal()
        model.update(mu=mu, scale=inv.sqrt(), balance=prior.rsqrt(),
                     linear=(mu * inv).T.contiguous(), quad=(-0.5 * inv).T.contiguous(),
                     offset=prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1))

    @staticmethod
    def _q(z, model):
        return (z @ model["linear"] + z.square() @ model["quad"] + model["offset"]).softmax(-1)

    def _learn(self, x, kind, dim, k, dictionary):
        samples = self._sample(x, kind)
        model, z = self._pca(samples, dim)
        del samples
        model["kind"] = kind
        if dictionary:
            atoms, _ = self._cluster(self._unit(z), k, True)
            model["atoms"] = atoms.T.contiguous()
            return model
        mu, counts = self._cluster(z, k, False)
        var = z.var(0, unbiased=False).clamp_min_(0.04).expand_as(mu)
        self._set_gmm(model, mu, var, (counts + 1) / (counts.sum() + len(mu)))
        for _ in range(19):
            mass = torch.zeros_like(counts)
            first = torch.zeros_like(mu)
            second = torch.zeros_like(mu)
            for batch in z.split(8192):
                q = self._q(batch, model)
                mass += q.sum(0)
                first += q.T @ batch
                second += q.T @ batch.square()
            denom = mass.clamp_min(1e-6)[:, None]
            mu = first / denom
            var = (second / denom - mu.square()).clamp_min_(0.045)
            self._set_gmm(model, mu, var, (mass + 1) / (mass.sum() + len(mu)))
        return model

    def _regions(self, h, w, sizes):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        regions = []
        for s in sizes:
            for i in range(s):
                for j in range(s):
                    wy = (1 - (s * y - i - 0.5).abs()).clamp_min(0)
                    wx = (1 - (s * x - j - 0.5).abs()).clamp_min(0)
                    regions.append((wy[:, None] * wx).flatten() if s > 1 else
                                   torch.ones(h * w, device=self.device))
        pool = torch.stack(regions)
        return pool / pool.sum(1, keepdim=True)

    def _encode(self, x, m):
        local = self._local(x, m["kind"])
        z = self._project(local.flatten(1, 2), m)
        pool = m["pool"]
        if "atoms" in m:
            sim = self._unit(z) @ m["atoms"]
            threshold = sim.topk(min(24, sim.size(-1)), sorted=False).values.amin(-1, keepdim=True)
            f = (pool @ (sim - threshold).clamp_min_(0)).sqrt_()
        else:
            q = self._q(z, m)
            b, p, k = q.shape
            w = (pool[:, None, :] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            mass = w.sum(-1).reshape(b, -1, k, 1)
            moments = (w @ torch.cat((z, z.square()), -1)).reshape(b, -1, k, 2 * z.size(-1))
            first, second = moments.chunk(2, -1)
            r = first - mass * m["mu"]
            v = (second - m["mu"] * (first + r)) * m["scale"].square() - mass
            f = torch.cat((r * m["scale"], v * (1 / math.sqrt(2))), -1)
            f = (f * m["balance"][:, None]).flatten(2)
            f = f.sign() * f.abs().sqrt()
        return self._unit(f)

    def _compress(self, x, m):
        # Share a regional PCA basis across spatial bins and both mirror views.
        ids = self.rng.permutation(len(x))[:2048]
        covariance = None
        total = None
        count = 0
        for i in range(0, len(ids), 32):
            imgs = self._pixels(x[ids[i:i + 32]])
            imgs[::2] = imgs[::2].flip((2,))
            f = self._encode(imgs, m).flatten(0, 1)
            if covariance is None:
                covariance = f.new_zeros((f.size(1), f.size(1)))
                total = f.new_zeros(f.size(1))
            covariance.addmm_(f.T, f)
            total += f.sum(0)
            count += len(f)
        center = total / count
        covariance.div_(count).addr_(center, center, alpha=-1)
        values, vectors = torch.linalg.eigh(covariance)
        dim = min(384, len(values))
        values = values[-dim:].clamp_min_(0)
        m["reduce"] = (vectors[:, -dim:] *
                       (values / values.mean().clamp_min(1e-12) + 0.22).pow(-0.18)).contiguous()
        m["shift"] = center @ m["reduce"]

    def _views(self, imgs, m):
        f = self._encode(torch.cat((imgs, imgs.flip((2,)))), m)
        f = self._unit(f @ m["reduce"] - m["shift"])
        a, b = self._unit(f.flatten(1)).chunk(2)
        return ((a + b) * 0.5).half(), ((a - b) * 0.5).half()

    @staticmethod
    def _kernel(a, b, c, d):
        even = torch.mm(a, c.T, out_dtype=torch.float32)
        odd = torch.mm(b, d.T, out_dtype=torch.float32)
        return even.sub_(1).mul_(2.4).exp_().mul_(odd.mul_(2.4).cosh_())

    @staticmethod
    def _solve(kernel, target):
        block = 1536
        n = len(kernel)
        for i in range(0, n, block):
            j = min(n, i + block)
            diag = torch.linalg.cholesky(kernel[i:j, i:j].contiguous())
            kernel[i:j, i:j] = diag
            target[i:j] = torch.linalg.solve_triangular(diag, target[i:j], upper=False)
            if j < n:
                panel = torch.linalg.solve_triangular(diag, kernel[j:, i:j].T.contiguous(),
                                                      upper=False).T.contiguous()
                kernel[j:, i:j] = panel
                target[j:].addmm_(panel, target[i:j], alpha=-1)
                for r in range(j, n, block):
                    s = min(r + block, n)
                    kernel[r:, r:s].addmm_(panel[r-j:], panel[r-j:s-j].T, alpha=-1)
        for i in reversed(range(0, n, block)):
            j = min(n, i + block)
            target[i:j] = torch.linalg.solve_triangular(kernel[i:j, i:j].T, target[i:j], upper=True)
            if i:
                target[:i].addmm_(kernel[i:j, :i].T, target[i:j], alpha=-1)
        return target

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda")
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.parts = self._learn(X_train, 0, 64, 192, True)
        self.models = []
        kernel = torch.zeros((n, n), device=self.device)
        specs = ((0, 56, 1024, True, (1, 2, 4), 0.18),
                 (0, 28, 64, False, (1, 3), 0.13),
                 (1, 36, 72, False, (1, 3), 0.16),
                 (2, 36, 80, False, (1, 3), 0.25),
                 (3, 64, 1024, True, (1, 2, 3), 0.17),
                 (3, 36, 64, False, (1, 2), 0.11))
        for kind, dim, k, dictionary, grids, weight in specs:
            m = self._learn(X_train, kind, dim, k, dictionary)
            probe = self._local(self._pixels(X_train[:1]), kind)
            m["pool"] = self._regions(probe.size(1), probe.size(2), grids)
            self._compress(X_train, m)
            m["weight"] = weight
            for i in range(0, n, 40):
                j = min(n, i + 40)
                a, b = self._views(self._pixels(X_train[i:j]), m)
                if i == 0:
                    m["a"] = a.new_empty((n, a.size(1)))
                    m["b"] = b.new_empty((n, b.size(1)))
                m["a"][i:j] = a
                m["b"][i:j] = b
            for i in range(0, n, 1024):
                j = min(i + 1024, n)
                for l in range(0, j, 4096):
                    r = min(l + 4096, j)
                    part = self._kernel(m["a"][i:j], m["b"][i:j], m["a"][l:r], m["b"][l:r])
                    kernel[i:j, l:r].add_(part, alpha=weight)
            self.models.append(m)
        kernel.diagonal().add_(0.075)
        target = kernel.new_zeros((n, len(self.classes)))
        target.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, target)
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            imgs = self._pixels(X[i:i + 1])
            scores = imgs.new_zeros((1, len(self.classes)))
            for m in self.models:
                a, b = self._views(imgs, m)
                similarity = self._kernel(a, b, m["a"], m["b"])
                scores.addmm_(similarity, self.alpha, alpha=m["weight"])
            result[i] = self.classes[scores.argmax().item()]
        return result
