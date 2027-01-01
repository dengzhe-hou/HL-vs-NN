import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _images(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).float().mul_(1 / 255)

    @staticmethod
    def _windows(x, size, stride):
        u = x.unfold(1, size, stride).unfold(2, size, stride)
        return u.reshape(*u.shape[:3], -1)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        u = self._windows(x, 6, 1 if coarse else 2)
        centered = u - u.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt()
        color = u.unflatten(-1, (3, 36)).mean(-1)
        return torch.cat((centered * scale, (color - 0.5) * 2.5, scale.log() * 0.5), -1)

    def _hog(self, x):
        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        dx[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        dx[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        dy[:, 1:-1] = x[:, 2:] - x[:, :-2]
        dy[:, 0] = x[:, 1] - x[:, 0]
        dy[:, -1] = x[:, -1] - x[:, -2]
        mag2 = dx.square() + dy.square()
        channel = mag2.argmax(-1, keepdim=True)
        mag = mag2.gather(-1, channel).sqrt()
        angle = torch.atan2(dy.gather(-1, channel), dx.gather(-1, channel)) * (8 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        idx = lower.long().remainder_(16)
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_add_(-1, idx, mag * (1 - frac))
        hist.scatter_add_(-1, (idx + 1) % 16, mag * frac)
        pixels = torch.cat((hist[..., :8] + hist[..., 8:], hist * 0.5, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        blocks = self._windows(cells, 4, 1).unflatten(-1, (27, 16))
        grad = blocks[..., :24, :].flatten(-2)
        grad = grad * (grad.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        return torch.cat((grad.clamp_max_(4).sqrt_(),
                          (blocks[..., 24:, :].flatten(-2) - 0.5) * 2.5), -1)

    @staticmethod
    def _project(x, model):
        return x @ model["proj"] + model["bias"]

    def _activation(self, local, model, compact=False):
        z = self._unit(self._project(local, model))
        atoms = model["small_atoms"] if compact else model["atoms"]
        sim = z @ atoms
        count = min(10 if compact else 24, sim.shape[-1])
        cutoff = sim.topk(count, sorted=False).values.amin(-1, keepdim=True)
        return (sim - cutoff * 0.92).clamp_min_(0)

    def _context(self, activation):
        # Each quadrant summarizes a 3 by 3 neighborhood of fine-scale patches.
        pooled = sum(activation[:, i:i + activation.shape[1] - 2,
                                j:j + activation.shape[2] - 2]
                     for i in range(3) for j in range(3))
        pooled = self._unit(pooled.clamp_min_(0).sqrt_())
        return torch.cat((pooled[:, :-3, :-3], pooled[:, :-3, 3:],
                          pooled[:, 3:, :-3], pooled[:, 3:, 3:]), -1)

    def _local(self, x, kind, cache):
        if kind in cache:
            return cache[kind]
        if kind == "hog":
            result = self._hog(x)
        elif kind == "context":
            fine = self._local(x, "fine", cache)
            result = self._context(self._activation(fine, self.dictionary, True))
        else:
            result = self._raw(x, kind == "coarse")
        cache[kind] = result
        return result

    def _samples(self, x, kind, rng):
        ids = rng.choice(len(x), min(len(x), 4608), replace=False)
        records = []
        for start in range(0, len(ids), 48):
            batch = self._images(x[ids[start:start + 48]])
            batch[::2] = batch[::2].flip((2,))
            local = self._local(batch, kind, {}).flatten(1, 2)
            pos = torch.randint(local.shape[1], (len(batch), 32), device=self.device,
                                generator=self.generator)
            records.append(local.gather(1, pos[..., None].expand(-1, -1, local.shape[-1]))
                           .flatten(0, 1))
        return torch.cat(records)

    @staticmethod
    def _gaussian(model, prior, mean, var):
        inv = var.reciprocal()
        model["lin"] = (mean * inv).T.contiguous()
        model["quad"] = (-0.5 * inv).T.contiguous()
        model["offset"] = prior.log() - 0.5 * (mean.square() * inv + var.log()).sum(1)
        model["mu"] = mean
        model["scale"] = inv.sqrt()
        model["balance"] = prior.rsqrt()

    @staticmethod
    def _posterior(z, m):
        return (z @ m["lin"] + z.square() @ m["quad"] + m["offset"]).softmax(-1)

    def _learn(self, samples, dims, k, dictionary):
        center = samples.mean(0)
        samples.sub_(center)
        values, vectors = torch.linalg.eigh((samples.T @ samples) / len(samples))
        values = values[-dims:].clamp_min(0)
        proj = (vectors[:, -dims:] * (values + 0.025 * values.mean() + 1e-6).rsqrt()).contiguous()
        m = {"proj": proj, "bias": -(center @ proj)}
        z = samples @ proj
        if dictionary:
            z = self._unit(z)
        k = min(k, len(z))
        ids = torch.randperm(len(z), device=self.device, generator=self.generator)[:k]
        means = z[ids]
        for _ in range(16 if dictionary else 10):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            penalty = 0 if dictionary else means.square().sum(1) * 0.5
            for batch in z.split(8192):
                nearest = (batch @ means.T - penalty).argmax(1)
                sums.index_add_(0, nearest, batch)
                counts.scatter_add_(0, nearest, torch.ones_like(nearest, dtype=z.dtype))
            means = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            m["atoms"] = means.T.contiguous()
            m["small_atoms"] = means[:192].T.contiguous()
            return m
        prior = (counts + 1) / (counts.sum() + k)
        self._gaussian(m, prior, means, z.var(0, unbiased=False).clamp_min_(0.045).expand_as(means))
        for _ in range(18):
            mass = z.new_zeros(k)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for batch in z.split(8192):
                q = self._posterior(batch, m)
                mass += q.sum(0)
                first.addmm_(q.T, batch)
                second.addmm_(q.T, batch.square())
            denom = mass.clamp_min(1e-6)[:, None]
            means = first / denom
            var = (second / denom - means.square()).clamp_min_(0.045)
            self._gaussian(m, (mass + 1) / (mass.sum() + k), means, var)
        return m

    def _regions(self, h, w, dictionary):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        regions = [torch.ones((h, w), device=self.device)]
        for n in ((2, 4) if dictionary else (3,)):
            by = (1 - (y[None] * n - torch.arange(n, device=self.device)[:, None]
                       - 0.5).abs() / 1.05).clamp_min_(0)
            bx = (1 - (x[None] * n - torch.arange(n, device=self.device)[:, None]
                       - 0.5).abs() / 1.05).clamp_min_(0)
            regions.extend((by[:, None, :, None] * bx[None, :, None, :]).flatten(0, 1).unbind())
        pool = torch.stack(regions).flatten(1)
        return pool / pool.sum(1, keepdim=True)

    def _encode(self, local, m):
        pool = m["pool"]
        local = local.flatten(1, 2)
        if "atoms" in m:
            features = (pool @ self._activation(local, m)).clamp_min_(0).sqrt_()
        else:
            z = self._project(local, m)
            q = self._posterior(z, m)
            b, p, k = q.shape
            weights = (pool[None, :, None, :] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            moments = weights @ torch.cat((z, z.square()), -1)
            moments = moments.reshape(b, len(pool), k, -1)
            first, second = moments.chunk(2, -1)
            mass = weights.sum(-1).reshape(b, len(pool), k, 1)
            residual = first - mass * m["mu"]
            variance = (second - m["mu"] * (first + residual)) * m["scale"].square() - mass
            fv = torch.cat((residual * m["scale"], variance * (1 / math.sqrt(2))), -1)
            fv = fv * m["balance"][:, None]
            features = (fv.sign() * fv.abs().sqrt()).flatten(2)
            # A fixed signed projection halves support storage per spatial region.
            shuffled = features.index_select(-1, m["perm"])
            left, right = shuffled.chunk(2, -1)
            features = left + right * m["sign"]
        return self._unit(self._unit(features).flatten(1))

    def _views(self, local, model):
        a, b = self._encode(local, model).chunk(2, 0)
        return ((a + b) * 0.5).half(), ((a - b) * 0.5).half()

    @staticmethod
    def _kernel(a, b, se, so, gamma):
        even = torch.mm(a, se.T, out_dtype=torch.float32)
        odd = torch.mm(b, so.T, out_dtype=torch.float32)
        return even.sub_(1).mul_(gamma).exp_().mul_(odd.mul_(gamma).cosh_())

    @staticmethod
    def _mix(x):
        return x * (0.82 + 0.18 * x)

    @staticmethod
    def _solve(matrix, rhs):
        n = len(matrix)
        step = 2048
        for i in range(0, n, step):
            j = min(n, i + step)
            diag = torch.linalg.cholesky(matrix[i:j, i:j].contiguous())
            matrix[i:j, i:j] = diag
            rhs[i:j] = torch.linalg.solve_triangular(diag, rhs[i:j], upper=False)
            if j < n:
                panel = torch.linalg.solve_triangular(
                    diag, matrix[j:, i:j].T.contiguous(), upper=False).T.contiguous()
                matrix[j:, i:j] = panel
                rhs[j:].addmm_(panel, rhs[i:j], alpha=-1)
                for r in range(j, n, step):
                    s = min(n, r + step)
                    matrix[r:, r:s].addmm_(panel[r-j:], panel[r-j:s-j].T, alpha=-1)
        for i in reversed(range(0, n, step)):
            j = min(n, i + step)
            rhs[i:j] = torch.linalg.solve_triangular(matrix[i:j, i:j].T, rhs[i:j], upper=True)
            if i:
                rhs[:i].addmm_(matrix[i:j, :i].T, rhs[i:j], alpha=-1)
        return rhs.contiguous()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda")
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        self.dictionary = None
        specs = (("fine", True, 56, 1024, 0.16, 3.3),
                 ("fine", False, 32, 64, 0.15, 2.8),
                 ("coarse", False, 32, 64, 0.16, 2.8),
                 ("hog", False, 36, 80, 0.24, 2.8),
                 ("context", False, 48, 96, 0.29, 2.7))
        kernel = torch.zeros((n, n), device=self.device)
        for kind, dictionary, dims, k, weight, gamma in specs:
            samples = self._samples(X_train, kind, rng)
            model = self._learn(samples, dims, k, dictionary)
            del samples
            if dictionary:
                self.dictionary = model
            else:
                width = 2 * model["mu"].numel()
                model["perm"] = torch.randperm(width, device=self.device, generator=self.generator)
                model["sign"] = torch.randint(2, (width // 2,), device=self.device,
                                              generator=self.generator).float().mul_(2).sub_(1)
            model.update(kind=kind, weight=weight, gamma=gamma)
            for i in range(0, n, 40):
                j = min(n, i + 40)
                x = self._images(X_train[i:j])
                local = self._local(torch.cat((x, x.flip((2,)))), kind, {})
                if i == 0:
                    model["pool"] = self._regions(*local.shape[1:3], dictionary)
                a, b = self._views(local, model)
                if i == 0:
                    model["even"] = a.new_empty((n, a.shape[1]))
                    model["odd"] = b.new_empty((n, b.shape[1]))
                model["even"][i:j] = a
                model["odd"][i:j] = b
                del local
            se, so = model["even"], model["odd"]
            for i in range(0, n, 1024):
                j = min(n, i + 1024)
                for c in range(0, j, 4096):
                    d = min(j, c + 4096)
                    part = self._kernel(se[i:j], so[i:j], se[c:d], so[c:d], gamma)
                    kernel[i:j, c:d].add_(part, alpha=weight)
            self.models.append(model)
        for i in range(0, n, 512):
            j = min(n, i + 512)
            kernel[i:j, :j] = self._mix(kernel[i:j, :j])
        kernel.diagonal().add_(0.045)
        rhs = torch.zeros((n, len(self.classes)), device=self.device)
        rhs.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, rhs)
        del kernel
        torch.cuda.empty_cache()
        self.predict(X_train[:1])
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            x = self._images(X[i:i + 1])
            both = torch.cat((x, x.flip((2,))))
            cache = {}
            kernel = x.new_zeros((1, len(self.alpha)))
            for model in self.models:
                local = self._local(both, model["kind"], cache)
                a, b = self._views(local, model)
                kernel.add_(self._kernel(a, b, model["even"], model["odd"], model["gamma"]),
                            alpha=model["weight"])
            result[i] = self.classes[(self._mix(kernel) @ self.alpha).argmax().item()]
        return result
