import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min_(1e-8)

    @staticmethod
    def _images(x):
        return torch.as_tensor(x, device="cuda", dtype=torch.float32) * (1.0 / 255.0)

    @staticmethod
    def _windows(x, width, stride):
        u = x.unfold(1, width, stride).unfold(2, width, stride)
        return u.reshape(*u.shape[:3], -1)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        u = self._windows(x, 6, 1 if coarse else 2)
        v = u - u.mean(-1, keepdim=True)
        scale = (v.square().mean(-1, keepdim=True) + 0.0025).rsqrt()
        color = u.unflatten(-1, (3, 36)).mean(-1)
        return torch.cat((v * scale, (color - 0.5) * 2.5, scale.log() * 0.5), -1)

    def _hog(self, x):
        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        dx[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        dx[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        dy[:, 1:-1] = x[:, 2:] - x[:, :-2]
        dy[:, 0] = x[:, 1] - x[:, 0]
        dy[:, -1] = x[:, -1] - x[:, -2]
        energy = dx.square() + dy.square()
        idx = energy.argmax(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, idx), dx.gather(-1, idx)) * (8 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        lower = lower.long().remainder_(16)
        mag = energy.gather(-1, idx).sqrt_()
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_add_(-1, lower, mag * (1 - frac))
        hist.scatter_add_(-1, (lower + 1) % 16, mag * frac)
        pix = torch.cat((hist[..., :8] + hist[..., 8:], hist * 0.5, x), -1)
        cells = pix.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        local = self._windows(cells, 4, 1).unflatten(-1, (27, 16))
        h = local[..., :24, :].flatten(-2)
        h = h * (h.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        return torch.cat((h.clamp_max_(4).sqrt_(), (local[..., 24:, :].flatten(-2) - 0.5) * 2.5), -1)

    @staticmethod
    def _project(x, model):
        return (x - model["center"]) @ model["projection"]

    def _texture(self, x):
        base = self.dictionary
        z = self._unit(self._project(self._raw(x, False), base))
        s = z @ base["small_atoms"]
        t = s.topk(12, sorted=False).values.amin(-1, keepdim=True)
        s = (s - t).clamp_min_(0)
        cells = s.unfold(1, 3, 2).unfold(2, 3, 2).mean((-2, -1)).sqrt_()
        return self._unit(self._windows(cells, 2, 1))

    def _local(self, x, kind):
        if kind == 3:
            return self._texture(x)
        if kind == 2:
            return self._hog(x)
        return self._raw(x, kind == 1)

    def _sample(self, x, kind, rng):
        ids = rng.permutation(len(x))[:4608]
        records = []
        for chunk in np.array_split(ids, (len(ids) + 47) // 48):
            imgs = self._images(x[chunk])
            imgs[::2] = imgs[::2].flip((2,))
            v = self._local(imgs, kind).flatten(1, 2)
            pos = torch.randint(v.shape[1], (len(chunk), min(v.shape[1], 32)),
                                device="cuda", generator=self.generator)
            records.append(v.gather(1, pos[..., None].expand(-1, -1, v.shape[-1])).flatten(0, 1))
        return torch.cat(records)

    @staticmethod
    def _gaussian(m, prior, mean, var):
        var = var.expand_as(mean)
        inv = var.reciprocal()
        m.update(mu=mean, scale=inv.sqrt(), balance=prior.rsqrt(),
                 linear=(mean * inv).T.contiguous(), quadratic=(-0.5 * inv).T.contiguous(),
                 offset=prior.log() - 0.5 * (mean.square() * inv + var.log()).sum(1))

    @staticmethod
    def _posterior(z, m):
        return (z @ m["linear"] + z.square() @ m["quadratic"] + m["offset"]).softmax(-1)

    def _learn(self, samples, kind, dictionary):
        center = samples.mean(0)
        samples.sub_(center)
        vals, vecs = torch.linalg.eigh(samples.T @ samples / len(samples))
        dims = 56 if dictionary else (40 if kind == 3 else 28)
        vals = vals[-dims:].clamp_min(0)
        projection = vecs[:, -dims:] * (vals + vals.mean() * 0.025 + 1e-7).rsqrt()
        m = dict(center=center, projection=projection.contiguous(), kind=kind)
        z = samples @ projection
        if dictionary:
            z = self._unit(z)
        k = min(len(z), 1024 if dictionary else 64)
        ids = torch.randperm(len(z), device="cuda", generator=self.generator)[:k]
        means = z[ids]
        for _ in range(18 if dictionary else 10):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            bias = 0 if dictionary else -0.5 * means.square().sum(1)
            for v in z.split(8192):
                ix = (v @ means.T + bias).argmax(1)
                sums.index_add_(0, ix, v)
                counts.scatter_add_(0, ix, torch.ones_like(ix, dtype=z.dtype))
            means = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            m["atoms"] = means.T.contiguous()
            m["small_atoms"] = means[:256].T.contiguous()
            return m
        prior = (counts + 1) / (counts.sum() + k)
        self._gaussian(m, prior, means, z.var(0, unbiased=False).clamp_min_(0.05))
        for _ in range(18):
            mass = z.new_zeros(k)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for v in z.split(8192):
                q = self._posterior(v, m)
                mass += q.sum(0)
                first.addmm_(q.T, v)
                second.addmm_(q.T, v.square())
            denom = mass.clamp_min(1e-6)[:, None]
            means = first / denom
            self._gaussian(m, (mass + 1) / (mass.sum() + k), means,
                           (second / denom - means.square()).clamp_min_(0.045))
        return m

    @staticmethod
    def _pool(h, w, grids):
        y = (torch.arange(h, device="cuda") + 0.5) / h
        x = (torch.arange(w, device="cuda") + 0.5) / w
        parts = [torch.ones((1, h, w), device="cuda")]
        for n in grids:
            centers = torch.arange(n, device="cuda")[:, None] + 0.5
            a = (1 - (y * n - centers).abs() / 1.05).clamp_min_(0)
            b = (1 - (x * n - centers).abs() / 1.05).clamp_min_(0)
            parts.append((a[:, None, :, None] * b[None, :, None, :]).flatten(0, 1))
        pool = torch.cat(parts).flatten(1)
        return pool / pool.sum(1, keepdim=True)

    def _encode(self, imgs, m):
        v = self._local(imgs, m["kind"])
        z = self._project(v.flatten(1, 2), m)
        pool = m["pool"]
        if "atoms" in m:
            sim = self._unit(z) @ m["atoms"]
            t = sim.topk(min(24, sim.shape[-1]), sorted=False).values.amin(-1, keepdim=True)
            feature = (pool @ (sim - t).clamp_min_(0)).sqrt_()
        else:
            q = self._posterior(z, m)
            weights = pool[None, :, None, :] * q.transpose(1, 2)[:, None]
            moments = weights.flatten(1, 2) @ torch.cat((z, z.square()), -1)
            first, second = moments.unflatten(1, (len(pool), q.shape[-1])).chunk(2, -1)
            mass = weights.sum(-1, keepdim=True)
            residual = first - mass * m["mu"]
            var = (second - m["mu"] * (first + residual)) * m["scale"].square() - mass
            fv = torch.cat((residual * m["scale"], var * (0.5 ** 0.5)), -1)
            fv = fv * m["balance"][:, None]
            feature = (fv.sign() * fv.abs().sqrt()).flatten(2)
        return self._unit(self._unit(feature).flatten(1))

    def _views(self, imgs, m):
        f, g = self._encode(torch.cat((imgs, imgs.flip((2,)))), m).chunk(2)
        even = ((f + g) * 0.5).half()
        odd = (f - g) * 0.5
        if "signs" not in m:
            m["signs"] = torch.randint(2, (odd.shape[1],), generator=self.generator,
                                       device="cuda").float().mul_(2).sub_(1)
        odd = odd * m["signs"]
        pad = (-odd.shape[-1]) % 4
        if pad:
            odd = torch.cat((odd, odd.new_zeros((len(odd), pad))), -1)
        return even, odd.unflatten(-1, (-1, 4)).sum(-1).half()

    @staticmethod
    def _kernel(x, y, a, b, gamma):
        s = torch.mm(x, a.T, out_dtype=torch.float32)
        t = torch.mm(y, b.T, out_dtype=torch.float32)
        return s.sub_(1).mul_(gamma).exp_().mul_(t.mul_(gamma).cosh_())

    @staticmethod
    def _solve(k, y):
        n = len(y)
        block = 1536
        for i in range(0, n, block):
            j = min(n, i + block)
            l = torch.linalg.cholesky(k[i:j, i:j].contiguous())
            k[i:j, i:j] = l
            if j < n:
                p = torch.linalg.solve_triangular(l, k[j:, i:j].T.contiguous(),
                                                  upper=False).T.contiguous()
                k[j:, i:j] = p
                for r in range(j, n, block):
                    s = min(n, r + block)
                    k[r:, r:s].addmm_(p[r-j:], p[r-j:s-j].T, alpha=-1)
        for i in range(0, n, block):
            j = min(n, i + block)
            sol = torch.linalg.solve_triangular(k[i:j, i:j], y[i:j], upper=False)
            y[i:j] = sol
            if j < n:
                y[j:].addmm_(k[j:, i:j], sol, alpha=-1)
        for i in reversed(range(0, n, block)):
            j = min(n, i + block)
            sol = torch.linalg.solve_triangular(k[i:j, i:j].T, y[i:j], upper=True)
            y[i:j] = sol
            if i:
                y[:i].addmm_(k[i:j, :i].T, sol, alpha=-1)
        return y

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.generator = torch.Generator(device="cuda").manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        self.dictionary = None
        self.alpha = None
        kernel = torch.zeros((n, n), device="cuda")
        specs = ((0, True, 0.19, 3.8), (3, False, 0.24, 2.8),
                 (0, False, 0.16, 2.8), (1, False, 0.16, 2.8),
                 (2, False, 0.25, 3.0))
        for kind, dictionary, weight, gamma in specs:
            m = self._learn(self._sample(X_train, kind, rng), kind, dictionary)
            if dictionary:
                self.dictionary = m
            probe = self._local(self._images(X_train[:1]), kind)
            grids = (2, 4) if dictionary else ((2,) if kind == 3 else (3,))
            m.update(pool=self._pool(probe.shape[1], probe.shape[2], grids),
                     weight=weight, gamma=gamma)
            for start in range(0, n, 48):
                end = min(start + 48, n)
                e, o = self._views(self._images(X_train[start:end]), m)
                if start == 0:
                    m["even"] = e.new_empty((n, e.shape[1]))
                    m["odd"] = o.new_empty((n, o.shape[1]))
                m["even"][start:end] = e
                m["odd"][start:end] = o
            e, o = m["even"], m["odd"]
            for i in range(0, n, 1024):
                j = min(n, i + 1024)
                for a in range(0, j, 4096):
                    b = min(j, a + 4096)
                    part = self._kernel(e[i:j], o[i:j], e[a:b], o[a:b], gamma)
                    kernel[i:j, a:b].add_(part, alpha=weight)
            self.models.append(m)
        kernel.diagonal().add_(0.055)
        y = torch.zeros((n, len(self.classes)), device="cuda")
        y.scatter_(1, torch.as_tensor(labels, device="cuda")[:, None], 1)
        self.alpha = self._solve(kernel, y).contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        result = []
        for start in range(0, len(X), 32):
            imgs = self._images(X[start:start + 32])
            score = imgs.new_zeros((len(imgs), len(self.classes)))
            for m in self.models:
                e, o = self._views(imgs, m)
                k = self._kernel(e, o, m["even"], m["odd"], m["gamma"])
                score.addmm_(k, self.alpha, alpha=m["weight"])
            result.append(score.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(result)]
