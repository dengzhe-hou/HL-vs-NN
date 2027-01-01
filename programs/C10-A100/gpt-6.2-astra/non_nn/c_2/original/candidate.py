import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    @staticmethod
    def _windows(x, width, stride):
        u = x.unfold(1, width, stride).unfold(2, width, stride)
        return u.reshape(*u.shape[:3], -1)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        u = self._windows(x, 6, 1 if coarse else 2)
        color = u.reshape(*u.shape[:3], 3, 36).mean(-1)
        u = u - u.mean(-1, keepdim=True)
        inv = (u.square().mean(-1, keepdim=True) + 0.0025).rsqrt()
        return torch.cat((u * inv, (color - 0.5) * 2.5, inv.log() * 0.5), -1)

    def _hog(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1], x[:, :, 2:] - x[:, :, :-2],
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1], x[:, 2:] - x[:, :-2],
                        x[:, -1:] - x[:, -2:-1]), 1)
        energy = dx.square() + dy.square()
        channel = energy.argmax(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, channel), dx.gather(-1, channel)) * (8 / math.pi)
        lo = angle.floor()
        frac = angle - lo
        idx = lo.long().remainder_(16)
        mag = energy.gather(-1, channel).sqrt()
        hist = x.new_zeros((*x.shape[:3], 16))
        hist.scatter_(-1, idx, mag * (1 - frac))
        hist.scatter_add_(-1, (idx + 1) % 16, mag * frac)
        pixels = torch.cat((hist[..., :8] + hist[..., 8:], hist * 0.5, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        blocks = self._windows(cells, 4, 1).reshape(len(x), 13, 13, 27, 16)
        grad = blocks[..., :24, :].flatten(-2)
        grad = grad * (grad.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        return torch.cat((grad.clamp_max_(4).sqrt_(),
                          (blocks[..., 24:, :].flatten(-2) - 0.5) * 2.5), -1)

    def _local(self, x, kind):
        if kind == "hog":
            return self._hog(x)
        if kind == "context":
            raw = self._raw(x, False)
            base = self.base
            z = self._unit((raw - base["center"]) @ base["proj"])
            sim = z @ base["context_atoms"]
            codes = (sim - 0.18).clamp_min_(0)
            # Each context descriptor retains the arrangement of four neighboring
            # pooled visual-word histograms within a roughly 16-pixel field.
            cells = codes.reshape(len(x), 7, 2, 7, 2, -1).mean((2, 4)).sqrt_()
            return self._windows(cells, 3, 1)
        return self._raw(x, kind == "coarse")

    def _images(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).float().mul_(1 / 255)

    def _sample(self, x, kind, rng):
        ids = rng.choice(len(x), min(len(x), 4096), replace=False)
        samples = []
        for start in range(0, len(ids), 48):
            imgs = self._images(x[ids[start:start + 48]])
            imgs[::2] = imgs[::2].flip((2,))
            local = self._local(imgs, kind).flatten(1, 2)
            pos = torch.randint(local.shape[1], (len(imgs), min(32, local.shape[1])),
                                generator=self.gen, device=self.device)
            samples.append(local.gather(1, pos[..., None].expand(-1, -1, local.shape[-1]))
                           .flatten(0, 1))
        return torch.cat(samples)

    @staticmethod
    def _gaussian(m, prior, mu, var):
        inv = var.reciprocal()
        m["linear"] = (mu * inv).T.contiguous()
        m["quad"] = (-0.5 * inv).T.contiguous()
        m["offset"] = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
        m["mu"] = mu
        m["scale"] = inv.sqrt()
        m["balance"] = prior.rsqrt()

    @staticmethod
    def _q(z, m):
        return (z @ m["linear"] + z.square() @ m["quad"] + m["offset"]).softmax(-1)

    def _learn(self, x, kind, dictionary, rng):
        samples = self._sample(x, kind, rng)
        center = samples.mean(0)
        samples.sub_(center)
        vals, vecs = torch.linalg.eigh(samples.T @ samples / len(samples))
        d = min(len(vals), 64 if dictionary else (48 if kind == "context" else 32))
        vals = vals[-d:].clamp_min_(0)
        proj = (vecs[:, -d:] * (vals + 0.025 * vals.mean() + 1e-6).rsqrt()).contiguous()
        z = samples @ proj
        del samples
        if dictionary:
            z = self._unit(z)
        k = min(1024 if dictionary else 64, len(z))
        seeds = torch.randperm(len(z), device=self.device, generator=self.gen)[:k]
        mu = z[seeds]
        for _ in range(16 if dictionary else 9):
            sums = torch.zeros_like(mu)
            counts = z.new_zeros(k)
            bias = 0 if dictionary else -0.5 * mu.square().sum(1)
            for block in z.split(4096):
                nearest = (block @ mu.T + bias).argmax(1)
                sums.index_add_(0, nearest, block)
                counts.scatter_add_(0, nearest, torch.ones_like(nearest, dtype=z.dtype))
            mu = torch.where(counts[:, None] > 0, sums / counts[:, None].clamp_min(1), mu)
            if dictionary:
                mu = self._unit(mu)
        model = dict(kind=kind, center=center, proj=proj)
        if dictionary:
            model["atoms"] = mu.T.contiguous()
            model["context_atoms"] = mu[:128].T.contiguous()
        else:
            self._gaussian(model, (counts + 1) / (len(z) + k), mu,
                           z.var(0, unbiased=False).clamp_min_(0.05).expand_as(mu))
            for _ in range(16):
                mass = z.new_zeros(k)
                first = torch.zeros_like(mu)
                second = torch.zeros_like(mu)
                for block in z.split(8192):
                    q = self._q(block, model)
                    mass += q.sum(0)
                    first.addmm_(q.T, block)
                    second.addmm_(q.T, block.square())
                inv = mass.clamp_min(1e-6).reciprocal()[:, None]
                mu = first * inv
                var = (second * inv - mu.square()).clamp_min_(0.05)
                self._gaussian(model, (mass + 1) / (len(z) + k), mu, var)
        side = {"fine": 14, "coarse": 11, "hog": 13, "context": 5}[kind]
        coord = (torch.arange(side, device=self.device) + 0.5) / side
        pools = [z.new_ones(side, side)]
        grids = (2, 4) if dictionary else ((2,) if kind == "context" else (3,))
        for grid in grids:
            axis = (1 - (grid * coord[None] - torch.arange(grid, device=self.device)[:, None]
                         - 0.5).abs() / 1.05).clamp_min_(0)
            pools.extend((axis[:, None, :, None] * axis[None, :, None, :]).flatten(0, 1))
        pool = torch.stack(pools).flatten(1)
        model["pool"] = pool / pool.sum(1, keepdim=True)
        return model

    def _encode(self, x, m):
        local = self._local(x, m["kind"]).flatten(1, 2)
        z = (local - m["center"]) @ m["proj"]
        pool = m["pool"]
        if "atoms" in m:
            sim = self._unit(z) @ m["atoms"]
            threshold = sim.topk(min(24, sim.shape[-1]), sorted=False).values.amin(-1, keepdim=True)
            features = (pool @ (sim - threshold).clamp_min_(0)).clamp_min_(0).sqrt_()
        else:
            q = self._q(z, m)
            b, p, k = q.shape
            weights = (pool[None, :, None, :] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            mass = weights.sum(-1).reshape(b, len(pool), k, 1)
            moments = weights @ torch.cat((z, z.square()), -1)
            first, second = moments.reshape(b, len(pool), k, -1).chunk(2, -1)
            residual = first - mass * m["mu"]
            variance = (second - m["mu"] * (first + residual)) * m["scale"].square() - mass
            fv = torch.cat((residual * m["scale"], variance * (1 / math.sqrt(2))), -1)
            fv = fv * m["balance"][:, None]
            features = (fv.sign() * fv.abs().sqrt()).flatten(2)
        return self._unit(self._unit(features).flatten(1))

    def _views(self, imgs, m):
        l, r = self._encode(torch.cat((imgs, imgs.flip((2,)))), m).chunk(2)
        return ((l + r) * 0.5).half(), ((l - r) * 0.5).half()

    @staticmethod
    def _kernel(e, o, m):
        a = torch.mm(e, m["even"].T, out_dtype=torch.float32)
        b = torch.mm(o, m["odd"].T, out_dtype=torch.float32)
        return ((a - 1) * 3.2).exp_() * (b * 3.2).cosh_()

    def _translate(self, imgs, offsets):
        axis = self.axis
        y = 31 - ((axis[None] + offsets[:, :1] - 31).abs() - 0).abs()
        x = 31 - (axis[None] + offsets[:, 1:] - 31).abs()
        return imgs[torch.arange(len(imgs), device=self.device)[:, None, None],
                    y.abs()[:, :, None], x.abs()[:, None, :]]

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda")
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.axis = torch.arange(32, device=self.device)
        offsets = torch.as_tensor(rng.integers(-3, 4, (n, 2)), device=self.device)
        self.models = []
        specs = (("fine", True, 0.21), ("context", False, 0.24),
                 ("hog", False, 0.25), ("coarse", False, 0.16), ("fine", False, 0.14))
        width = min(6144, n)
        total = width * len(specs)
        design = torch.empty((2 * n, total), dtype=torch.float16, device=self.device)
        factors = []
        for branch, (kind, dictionary, weight) in enumerate(specs):
            m = self._learn(X_train, kind, dictionary, rng)
            if dictionary:
                self.base = m
            ids = rng.choice(n, width, replace=False)
            anchors = [self._views(self._images(X_train[ids[i:i + 32]]), m)
                       for i in range(0, width, 32)]
            m["even"] = torch.cat([pair[0] for pair in anchors])
            m["odd"] = torch.cat([pair[1] for pair in anchors])
            del anchors
            gram = torch.cat([self._kernel(m["even"][i:i + 256], m["odd"][i:i + 256], m)
                              for i in range(0, width, 256)])
            gram.diagonal().add_(0.025)
            factor = torch.linalg.cholesky(gram)
            del gram
            cols = slice(branch * width, (branch + 1) * width)
            for start in range(0, n, 96):
                end = min(n, start + 96)
                imgs = self._images(X_train[start:end])
                for view in range(2):
                    current = imgs if view == 0 else self._translate(imgs, offsets[start:end])
                    kernels = []
                    for batch in current.split(24):
                        e, o = self._views(batch, m)
                        kernels.append(self._kernel(e, o, m))
                    coords = torch.linalg.solve_triangular(factor, torch.cat(kernels).T,
                                                          upper=False).T
                    design[view * n + start:view * n + end, cols] = coords * math.sqrt(weight)
            factors.append(factor)
            self.models.append(m)
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.prior = target.mean(0, keepdim=True)
        target = (target - self.prior).repeat(2, 1)
        rhs = torch.empty((total, target.shape[1]), device=self.device)
        gram = torch.empty((total, total), device=self.device)
        for start in range(0, total, 512):
            end = min(total, start + 512)
            stripe = design[:, start:end].contiguous()
            gram[start:end, :end] = torch.mm(stripe.T, design[:, :end],
                                             out_dtype=torch.float32)
            rhs[start:end] = stripe.float().T @ target
        del design
        gram.diagonal().add_(0.12)
        factor = torch.linalg.cholesky(gram)
        del gram
        weights = torch.cholesky_solve(rhs, factor)
        for i, (m, lower) in enumerate(zip(self.models, factors)):
            coef = weights[i * width:(i + 1) * width] * math.sqrt(specs[i][2])
            m["coef"] = torch.linalg.solve_triangular(lower.T, coef, upper=True).contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=self.classes.dtype)
        for start in range(0, len(X), 24):
            imgs = self._images(X[start:start + 24])
            scores = self.prior.expand(len(imgs), -1).clone()
            for m in self.models:
                e, o = self._views(imgs, m)
                scores.addmm_(self._kernel(e, o, m), m["coef"])
            result[start:start + len(imgs)] = self.classes[scores.argmax(1).cpu().numpy()]
        return result
