import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min_(1e-8)

    @staticmethod
    def _windows(x, width, stride):
        u = x.unfold(1, width, stride).unfold(2, width, stride)
        return u.reshape(*u.shape[:3], -1)

    def _images(self, x):
        if isinstance(x, np.ndarray) and any(s < 0 for s in x.strides):
            x = np.ascontiguousarray(x)
        return torch.as_tensor(x, device=self.device).float().mul_(1.0 / 255.0)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        u = self._windows(x, 6, 1 if coarse else 2)
        rgb = u.reshape(*u.shape[:3], 3, 36).mean(-1)
        centered = u - u.mean(-1, keepdim=True)
        inv = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt_()
        return torch.cat((centered * inv, (rgb - 0.5) * 3, inv.log() * 0.5), -1)

    def _hog(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        x[:, :, 2:] - x[:, :, :-2],
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1],
                        x[:, 2:] - x[:, :-2],
                        x[:, -1:] - x[:, -2:-1]), 1)
        energy = dx.square() + dy.square()
        channel = energy.argmax(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, channel), dx.gather(-1, channel))
        angle *= 8 / math.pi
        lower = angle.floor()
        frac = angle - lower
        mag = energy.gather(-1, channel).sqrt_()
        idx = lower.long().remainder_(16)
        hist = x.new_zeros((*x.shape[:3], 16))
        hist.scatter_add_(-1, idx, mag * (1 - frac))
        hist.scatter_add_(-1, (idx + 1) % 16, mag * frac)
        px = torch.cat((hist[..., :8] + hist[..., 8:], hist * 0.5, x), -1)
        cells = px.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        block = self._windows(cells, 4, 1).reshape(len(x), 13, 13, 27, 16)
        bins = block[..., :24, :].flatten(-2)
        bins = bins * (bins.square().mean(-1, keepdim=True) + 0.00012).rsqrt_()
        return torch.cat((bins.clamp_max_(4).sqrt_(),
                          (block[..., 24:, :].flatten(-2) - 0.5) * 2.5), -1)

    @staticmethod
    def _projection(x, model):
        return x @ model["proj"] - model["bias"]

    def _local(self, x, kind):
        if kind < 2:
            return self._raw(x, kind == 1)
        if kind == 2:
            return self._hog(x)
        first = self.stem
        z = self._unit(self._projection(self._raw(x, False), first))
        response = (z @ first["atoms"] - 0.24).clamp_min_(0)
        pooled = self.stem_pool @ response.flatten(1, 2)
        pooled = self._unit(pooled.clamp_min_(0).sqrt_()).reshape(len(x), 7, 7, -1)
        border = self.border
        pooled = pooled.index_select(1, border).index_select(2, border)
        return self._windows(pooled, 3, 1)

    def _sample(self, x, kind):
        ids = self.rng.permutation(len(x))[:4096]
        patches = []
        for offset in range(0, len(ids), 48):
            imgs = self._images(x[ids[offset:offset + 48]])
            imgs[::2] = imgs[::2].flip((2,))
            local = self._local(imgs, kind).flatten(1, 2)
            pos = torch.randint(local.shape[1], (len(imgs), 16 if kind == 3 else 32),
                                device=self.device, generator=self.gen)
            patches.append(local.gather(1, pos[..., None].expand(-1, -1, local.shape[-1]))
                           .flatten(0, 1))
        return torch.cat(patches)

    @staticmethod
    def _set_gmm(model, prior, mean, var):
        inv = var.reciprocal()
        model.update(mu=mean, invstd=inv.sqrt(), balance=prior.rsqrt(),
                     lin=(mean * inv).T.contiguous(), quad=(-0.5 * inv).T.contiguous(),
                     offset=prior.log() - 0.5 * (mean.square() * inv + var.log()).sum(1))

    @staticmethod
    def _posterior(z, m):
        return (z @ m["lin"] + z.square() @ m["quad"] + m["offset"]).softmax(-1)

    def _learn(self, samples, dims, k, dictionary):
        center = samples.mean(0)
        centered = samples - center
        vals, vec = torch.linalg.eigh(centered.T @ centered / len(centered))
        vals = vals[-dims:].clamp_min(0)
        proj = (vec[:, -dims:] * (vals + vals.mean() * 0.035 + 1e-5).rsqrt()).contiguous()
        m = dict(proj=proj, bias=center @ proj)
        z = centered @ proj
        del centered
        if dictionary:
            z = self._unit(z)
        k = min(k, len(z))
        perm = torch.randperm(len(z), device=self.device, generator=self.gen)
        means = z[perm[:k]]
        for _ in range(22 if dictionary else 12):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            penalty = 0 if dictionary else 0.5 * means.square().sum(1)
            for batch in z.split(8192):
                idx = (batch @ means.T - penalty).argmax(1)
                sums.index_add_(0, idx, batch)
                counts.scatter_add_(0, idx, torch.ones_like(idx, dtype=z.dtype))
            means = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None],
                                means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            m["atoms"] = means.T.contiguous()
            return m
        prior = (counts + 1) / (counts.sum() + k)
        var = z.var(0, unbiased=False).clamp_min(0.05).expand_as(means)
        self._set_gmm(m, prior, means, var)
        for _ in range(20):
            counts = z.new_zeros(k)
            sums = torch.zeros_like(means)
            squares = torch.zeros_like(means)
            for batch in z.split(8192):
                q = self._posterior(batch, m)
                counts += q.sum(0)
                sums += q.T @ batch
                squares += q.T @ batch.square()
            denom = counts.clamp_min(1e-6)[:, None]
            means = sums / denom
            var = (squares / denom - means.square()).clamp_min_(0.045)
            self._set_gmm(m, (counts + 1) / (counts.sum() + k), means, var)
        return m

    def _pool(self, h, w, levels, spread):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        regions = []
        for n in levels:
            c = torch.arange(n, device=self.device)[:, None] + 0.5
            wy = (1 - (y * n - c).abs() / spread).clamp_min_(0)
            wx = (1 - (x * n - c).abs() / spread).clamp_min_(0)
            weights = (wy[:, None, :, None] * wx[None, :, None, :]).reshape(n * n, h * w)
            if n == 1:
                weights.fill_(1)
            regions.append(weights / weights.sum(1, keepdim=True))
        return torch.cat(regions)

    def _encode(self, local, m):
        z = self._projection(local.flatten(1, 2), m)
        pool = m["pool"]
        if "atoms" in m:
            sim = self._unit(z) @ m["atoms"]
            cutoff = sim.topk(min(24, sim.shape[-1]), sorted=False).values.amin(-1, True)
            fv = (pool @ (sim - cutoff).clamp_min_(0)).clamp_min_(0).sqrt_()
        else:
            q = self._posterior(z, m)
            b, p, k = q.shape
            weights = (pool[:, None, :] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            moments = weights @ torch.cat((z, z.square()), -1)
            first, second = moments.reshape(b, len(pool), k, -1).chunk(2, -1)
            mass = weights.sum(-1).reshape(b, len(pool), k, 1)
            residual = first - mass * m["mu"]
            scale = m["invstd"]
            second = ((second - m["mu"] * (first + residual)) * scale.square() - mass)
            fv = torch.cat((residual * scale, second * (1 / math.sqrt(2))), -1)
            fv *= m["balance"][:, None]
            fv = (fv.sign() * fv.abs().sqrt()).flatten(2)
        return self._unit(self._unit(fv).flatten(1))

    def _views(self, imgs):
        both = torch.cat((imgs, imgs.flip((2,))), 0)
        for kind, group in enumerate(self.groups):
            local = self._local(both, kind)
            for m in group:
                a, b = self._encode(local, m).chunk(2)
                yield m, ((a + b) * 0.5).half(), ((a - b) * 0.5).half()

    def _cross(self, imgs):
        out = imgs.new_zeros((len(imgs), self.landmarks))
        for m, even, odd in self._views(imgs):
            a = torch.mm(even, m["even"].T, out_dtype=torch.float32)
            b = torch.mm(odd, m["odd"].T, out_dtype=torch.float32)
            beta = m["beta"]
            out.add_(((a - 1) * beta).exp_() * (b * beta).cosh_(), alpha=m["weight"])
        return out

    def _shift(self, imgs):
        shifts = torch.randint(-3, 4, (2, len(imgs), 1), device=self.device,
                               generator=self.gen)
        grid = self.grid + shifts
        grid = 31 - (31 - grid.abs()).abs()
        return imgs[self.batch_ids[:len(imgs), None, None],
                    grid[0, :, :, None], grid[1, :, None, :]]

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda")
        self.rng = np.random.default_rng(int(seed))
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.groups = [[], [], [], []]
        self.grid = torch.arange(32, device=self.device)
        self.batch_ids = torch.arange(64, device=self.device)
        self.stem_pool = self._pool(14, 14, (7,), 1.15)
        self.border = torch.arange(-1, 8, device=self.device).clamp_(0, 6)
        specs = (
            ((32, 64, False, .14), (64, 1024, True, .17)),
            ((32, 64, False, .13),),
            ((36, 64, False, .23),),
            ((48, 64, False, .15), (96, 1536, True, .18)),
        )
        sides = (14, 11, 13, 7)
        for kind, group in enumerate(specs):
            samples = self._sample(X_train, kind)
            if kind == 0:
                self.stem = self._learn(samples, 64, 160, True)
            for dims, components, dictionary, weight in group:
                m = self._learn(samples, dims, components, dictionary)
                levels = (1, 2, 4) if dictionary else (1, 3)
                m.update(weight=weight, beta=3.2 if dictionary else 2.6,
                         pool=self._pool(sides[kind], sides[kind], levels, 1.1))
                self.groups[kind].append(m)
            del samples

        anchors = self.rng.permutation(n)[:16000]
        self.landmarks = len(anchors)
        step = 48
        for i in range(0, len(anchors), step):
            imgs = self._images(X_train[anchors[i:i + step]])
            for m, even, odd in self._views(imgs):
                if i == 0:
                    m["even"] = even.new_empty((len(anchors), even.shape[1]))
                    m["odd"] = torch.empty_like(m["even"])
                m["even"][i:i + len(imgs)] = even
                m["odd"][i:i + len(imgs)] = odd

        cross = torch.empty((n, len(anchors)), device=self.device)
        for i in range(0, n, step):
            cross[i:i + step] = self._cross(self._images(X_train[i:i + step]))
        ids = torch.as_tensor(anchors, device=self.device)
        basis = cross.index_select(0, ids).double()
        basis = (basis + basis.T) * 0.5
        basis.diagonal().add_(0.005)
        chol = torch.linalg.cholesky(basis)
        del basis
        y = torch.zeros((n, len(self.classes)), dtype=torch.float64, device=self.device)
        y.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        prior = y.mean(0)
        y -= prior
        gram = chol.new_zeros(chol.shape)
        rhs = chol.new_zeros((len(anchors), len(self.classes)))
        for view, weight in enumerate((1.0, 0.45, 0.45)):
            if view:
                for i in range(0, n, step):
                    imgs = self._shift(self._images(X_train[i:i + step]))
                    cross[i:i + step] = self._cross(imgs)
            for i in range(0, n, 1024):
                projected = torch.linalg.solve_triangular(
                    chol, cross[i:i + 1024].T.contiguous().double(), upper=False)
                gram.addmm_(projected, projected.T, alpha=weight)
                rhs.addmm_(projected, y[i:i + 1024], alpha=weight)
        del cross
        gram.diagonal().add_(0.09)
        weights = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
        self.alpha = torch.linalg.solve_triangular(chol.T, weights, upper=True).float()
        self.prior = prior.float()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()

        # Keep every kernel's input shape identical to a single-image call.
        results = []
        for i in range(len(X)):
            image = self._images(X[i:i + 1]).contiguous()
            scores = self._cross(image) @ self.alpha + self.prior
            results.append(scores.argmax(1))
        return self.classes[torch.cat(results).cpu().numpy()]
