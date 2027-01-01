import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min_(1e-8)

    def _images(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).float().mul_(1 / 255)

    @staticmethod
    def _windows(x, width, step):
        v = x.unfold(1, width, step).unfold(2, width, step)
        return v.reshape(*v.shape[:3], -1)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        u = self._windows(x, 6, 1 if coarse else 2)
        centered = u - u.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt()
        color = u.reshape(*u.shape[:3], 3, 36).mean(-1)
        return torch.cat((centered * scale, 2.5 * (color - 0.5), 0.5 * scale.log()), -1)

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
        c = energy.argmax(-1, keepdim=True)
        mag = energy.gather(-1, c).sqrt_()
        angle = torch.atan2(dy.gather(-1, c), dx.gather(-1, c)) * (8 / math.pi)
        base = angle.floor()
        frac = angle - base
        idx = base.long().remainder_(16)
        hist = x.new_zeros((*x.shape[:3], 16))
        hist.scatter_add_(-1, idx, mag * (1 - frac))
        hist.scatter_add_(-1, (idx + 1) % 16, mag * frac)
        pixels = torch.cat((hist[..., :8] + hist[..., 8:], hist * 0.5, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        v = self._windows(cells, 4, 1)
        v = v.reshape(*v.shape[:3], 27, 16)
        g = v[..., :24, :].flatten(-2)
        g = g * (g.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        return torch.cat((g.clamp_max_(4).sqrt_(), (v[..., 24:, :].flatten(-2) - 0.5) * 2.5), -1)

    def _base(self, x, kind):
        return self._hog(x) if kind == 2 else self._raw(x, kind == 1)

    @staticmethod
    def _project(local, model):
        return (local - model["center"]) @ model["proj"]

    def _context(self, local, codebook):
        z = self._unit(self._project(local, codebook))
        sim = z @ codebook["atoms"]
        threshold = sim.topk(12, sorted=False).values.amin(-1, keepdim=True)
        acts = (sim - threshold).clamp_min_(0)
        # Integrate neighboring patch responses before encoding their spatial arrangement.
        smooth = acts[:, 1:-1] * 2 + acts[:, :-2] + acts[:, 2:]
        smooth = smooth[:, :, 1:-1] * 2 + smooth[:, :, :-2] + smooth[:, :, 2:]
        smooth = self._unit(smooth.clamp_min_(0).sqrt_())
        h, w = smooth.shape[1] - 4, smooth.shape[2] - 4
        return torch.cat([smooth[:, y:y + h, x:x + w]
                          for y in (0, 2, 4) for x in (0, 2, 4)], -1)

    def _sample(self, images, kind, codebook=None):
        count = min(len(images), 5000)
        ids = self.rng.choice(len(images), count, replace=False)
        records = []
        for start in range(0, count, 48):
            x = self._images(images[ids[start:start + 48]])
            x[::2] = x[::2].flip((2,))
            local = self._base(x, kind)
            if codebook is not None:
                local = self._context(local, codebook)
            local = local.flatten(1, 2)
            idx = torch.randint(local.shape[1], (len(x), 16 if codebook else 32),
                                generator=self.generator, device=self.device)
            records.append(local.gather(1, idx[..., None].expand(-1, -1, local.shape[-1])).flatten(0, 1))
        return torch.cat(records)

    @staticmethod
    def _gaussian(model, prior, mu, var):
        inv = var.reciprocal()
        model.update(mu=mu, scale=inv.sqrt(), balance=prior.rsqrt(),
                     linear=(mu * inv).T.contiguous(), quadratic=(-0.5 * inv).T.contiguous(),
                     offset=prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1))

    @staticmethod
    def _posterior(z, model):
        return (z @ model["linear"] + z.square() @ model["quadratic"] + model["offset"]).softmax(-1)

    def _learn(self, sample, dims, clusters, dictionary):
        center = sample.mean(0)
        sample = sample - center
        cov = sample.T @ sample / len(sample)
        vals, vecs = torch.linalg.eigh(cov)
        vals = vals[-dims:].clamp_min(0)
        proj = (vecs[:, -len(vals):] * (vals + 0.025 * vals.mean() + 1e-5).rsqrt()).contiguous()
        model = dict(center=center, proj=proj)
        z = sample @ proj
        if dictionary:
            z = self._unit(z)
        k = min(len(z), clusters)
        ids = torch.randperm(len(z), generator=self.generator, device=self.device)[:k]
        means = z[ids]
        for _ in range(18 if dictionary else 10):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            penalty = 0 if dictionary else 0.5 * means.square().sum(1)
            for batch in z.split(8192):
                idx = (batch @ means.T - penalty).argmax(1)
                sums.index_add_(0, idx, batch)
                counts.scatter_add_(0, idx, torch.ones_like(idx, dtype=z.dtype))
            means = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            model["atoms"] = means.T.contiguous()
            return model
        prior = (counts + 1) / (counts.sum() + k)
        var = z.var(0, unbiased=False).clamp_min_(0.045).expand_as(means)
        self._gaussian(model, prior, means, var)
        for _ in range(18):
            mass = z.new_zeros(k)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for batch in z.split(8192):
                q = self._posterior(batch, model)
                mass += q.sum(0)
                first += q.T @ batch
                second += q.T @ batch.square()
            denom = mass.clamp_min(1e-5)[:, None]
            means = first / denom
            var = (second / denom - means.square()).clamp_min_(0.045)
            self._gaussian(model, (mass + 1) / (mass.sum() + k), means, var)
        return model

    def _regions(self, h, w, grids):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        pools = [torch.ones((h, w), device=self.device)]
        for n in grids:
            for row in range(n):
                wy = (1 - (y * n - row - 0.5).abs() / 1.05).clamp_min(0)
                for col in range(n):
                    wx = (1 - (x * n - col - 0.5).abs() / 1.05).clamp_min(0)
                    pools.append(wy[:, None] * wx)
        pool = torch.stack(pools).flatten(1)
        return pool / pool.sum(1, keepdim=True)

    def _encode(self, local, model):
        z = self._project(local.flatten(1, 2), model)
        pool = model["pool"]
        if "atoms" in model:
            sim = self._unit(z) @ model["atoms"]
            threshold = sim.topk(min(24, sim.shape[-1]), sorted=False).values.amin(-1, keepdim=True)
            features = (pool @ (sim - threshold).clamp_min_(0)).clamp_min_(0).sqrt_()
        else:
            q = self._posterior(z, model)
            b, p, k = q.shape
            weights = (pool[None, :, None, :] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            mass = weights.sum(-1).reshape(b, len(pool), k, 1)
            moments = weights @ torch.cat((z, z.square()), -1)
            first, second = moments.reshape(b, len(pool), k, -1).chunk(2, -1)
            mu, scale = model["mu"], model["scale"]
            residual = first - mass * mu
            variance = (second - mu * (first + residual)) * scale.square() - mass
            f = torch.cat((residual * scale, variance * (1 / math.sqrt(2))), -1)
            f = f * model["balance"][:, None]
            features = (f.sign() * f.abs().sqrt()).flatten(2)
        a, b = self._unit(self._unit(features).flatten(1)).chunk(2, 0)
        return ((a + b) * 0.5).half(), ((a - b) * 0.5).half()

    @staticmethod
    def _kernel(a, b, c, d):
        even = torch.mm(a, c.T, out_dtype=torch.float32)
        odd = torch.mm(b, d.T, out_dtype=torch.float32)
        return even.sub_(1).mul_(2.8).exp_().mul_(odd.mul_(2.8).cosh_())

    @staticmethod
    def _solve(kernel, targets):
        n = len(kernel)
        block = 2048
        for i in range(0, n, block):
            j = min(n, i + block)
            diag = torch.linalg.cholesky(kernel[i:j, i:j].contiguous())
            kernel[i:j, i:j] = diag
            if j < n:
                panel = torch.linalg.solve_triangular(
                    diag, kernel[j:, i:j].T.contiguous(), upper=False).T.contiguous()
                kernel[j:, i:j] = panel
                for r in range(j, n, block):
                    s = min(n, r + block)
                    kernel[r:, r:s].addmm_(panel[r-j:], panel[r-j:s-j].T, alpha=-1)
        for i in range(0, n, block):
            j = min(n, i + block)
            sol = torch.linalg.solve_triangular(kernel[i:j, i:j], targets[i:j], upper=False)
            targets[i:j] = sol
            if j < n:
                targets[j:].addmm_(kernel[j:, i:j], sol, alpha=-1)
        for i in reversed(range(0, n, block)):
            j = min(n, i + block)
            sol = torch.linalg.solve_triangular(kernel[i:j, i:j].T, targets[i:j], upper=True)
            targets[i:j] = sol
            if i:
                targets[:i].addmm_(kernel[i:j, :i].T, sol, alpha=-1)
        return targets

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda")
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self.rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        self.books = {}
        kernel = torch.zeros((n, n), device=self.device)
        specs = ((0, "fv", 28, 64, 0.16), (1, "fv", 28, 64, 0.14),
                 (2, "fv", 28, 64, 0.20), (0, "dict", 56, 1024, 0.16),
                 (0, "context", 40, 48, 0.19), (2, "context", 40, 48, 0.15))
        for kind, mode, dims, clusters, weight in specs:
            if mode == "context":
                self.books[kind] = self._learn(self._sample(X_train, kind), 48, 128, True)
            book = self.books.get(kind) if mode == "context" else None
            sample = self._sample(X_train, kind, book)
            model = self._learn(sample, dims, clusters, mode == "dict")
            del sample
            model.update(kind=kind, mode=mode, weight=weight)
            for start in range(0, n, 48):
                end = min(n, start + 48)
                x = self._images(X_train[start:end])
                local = self._base(torch.cat((x, x.flip((2,)))), kind)
                if book is not None:
                    local = self._context(local, book)
                if start == 0:
                    grids = (2, 4) if mode == "dict" else ((2,) if book is not None else (3,))
                    model["pool"] = self._regions(*local.shape[1:3], grids)
                a, b = self._encode(local, model)
                if start == 0:
                    model["even"] = a.new_empty((n, a.shape[1]))
                    model["odd"] = b.new_empty((n, b.shape[1]))
                model["even"][start:end] = a
                model["odd"][start:end] = b
            se, so = model["even"], model["odd"]
            for start in range(0, n, 1024):
                end = min(n, start + 1024)
                for col in range(0, end, 4096):
                    stop = min(end, col + 4096)
                    part = self._kernel(se[start:end], so[start:end], se[col:stop], so[col:stop])
                    kernel[start:end, col:stop].add_(part, alpha=weight)
            self.models.append(model)
        kernel.diagonal().add_(0.055)
        targets = kernel.new_zeros((n, len(self.classes)))
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, targets)
        return self

    @torch.inference_mode()
    def predict(self, X):
        predictions = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            x = self._images(X[i:i + 1])
            pair = torch.cat((x, x.flip((2,))))
            descriptors = {}
            scores = x.new_zeros((1, len(self.classes)))
            for model in self.models:
                kind = model["kind"]
                if kind not in descriptors:
                    descriptors[kind] = self._base(pair, kind)
                local = descriptors[kind]
                if model["mode"] == "context":
                    local = self._context(local, self.books[kind])
                a, b = self._encode(local, model)
                kernel = self._kernel(a, b, model["even"], model["odd"])
                scores.addmm_(kernel, self.alpha, alpha=model["weight"])
            predictions[i] = self.classes[scores.argmax().item()]
        return predictions
