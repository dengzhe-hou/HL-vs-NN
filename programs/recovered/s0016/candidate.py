import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min_(1e-8)

    @staticmethod
    def _windows(x, width, step):
        u = x.unfold(1, width, step).unfold(2, width, step)
        return u.reshape(*u.shape[:3], -1)

    def _images(self, x):
        return torch.as_tensor(x, device=self.device).float().mul_(1.0 / 255.0)

    def _local(self, x, kind):
        if kind == 2:
            return self._hog(x)
        if kind == 1:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        u = self._windows(x, 6, 1 if kind == 1 else 2)
        centered = u - u.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt()
        color = u.reshape(*u.shape[:-1], 3, 36).mean(-1)
        return torch.cat((centered * scale, 2.5 * (color - 0.5),
                          0.5 * scale.log()), -1)

    def _hog(self, x):
        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        dx[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        dx[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        dy[:, 1:-1] = x[:, 2:] - x[:, :-2]
        dy[:, 0] = x[:, 1] - x[:, 0]
        dy[:, -1] = x[:, -1] - x[:, -2]
        power = dx.square() + dy.square()
        best = power.argmax(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, best), dx.gather(-1, best)) * (8 / math.pi)
        mag = power.gather(-1, best).sqrt()
        lower = angle.floor()
        frac = angle - lower
        idx = lower.long().remainder_(16)
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_add_(-1, idx, mag * (1 - frac))
        hist.scatter_add_(-1, (idx + 1) % 16, mag * frac)
        pixels = torch.cat((hist[..., :8] + hist[..., 8:], 0.5 * hist, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        local = self._windows(cells, 4, 1)
        local = local.reshape(*local.shape[:-1], 27, 16)
        bins = local[..., :24, :].flatten(-2)
        bins = bins * (bins.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        color = local[..., 24:, :].flatten(-2)
        return torch.cat((bins.clamp_max_(4).sqrt_(), 2.5 * (color - 0.5)), -1)

    def _sample(self, images, descriptor, rng, count=5000, positions=32):
        ids = rng.choice(len(images), min(len(images), count), replace=False)
        samples = []
        for start in range(0, len(ids), 32):
            x = self._images(images[ids[start:start + 32]])
            x[::2] = x[::2].flip((2,))
            local = descriptor(x).flatten(1, 2)
            chosen = torch.randint(local.shape[1], (len(x), positions),
                                   device=self.device, generator=self.generator)
            samples.append(local.gather(1, chosen[..., None].expand(-1, -1, local.shape[-1]))
                           .flatten(0, 1))
        return torch.cat(samples)

    @staticmethod
    def _pca(samples, dims, regularizer):
        center = samples.mean(0)
        centered = samples - center
        cov = centered.T @ centered / len(samples)
        values, vectors = torch.linalg.eigh(cov)
        values = values[-dims:].clamp_min_(0)
        projection = vectors[:, -dims:] * (values + regularizer * values.mean() + 1e-7).rsqrt()
        return center, projection.contiguous()

    @staticmethod
    def _project(local, model):
        return (local - model["center"]) @ model["projection"]

    def _learn(self, samples, dims, components, dictionary=False):
        center, projection = self._pca(samples, dims, 0.025)
        model = dict(center=center, projection=projection)
        z = self._project(samples, model)
        if dictionary:
            z = self._unit(z)
        k = min(len(z), components)
        ids = torch.randperm(len(z), generator=self.generator, device=self.device)[:k]
        means = z[ids].clone()
        for _ in range(18 if dictionary else 10):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            for batch in z.split(8192):
                sim = batch @ means.T
                if not dictionary:
                    sim -= 0.5 * means.square().sum(1)
                ids = sim.argmax(1)
                sums.index_add_(0, ids, batch)
                counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=z.dtype))
            means = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            model["atoms"] = means.T.contiguous()
            return model
        prior = (counts + 1) / (counts.sum() + k)
        var = z.var(0, unbiased=False).clamp_min_(0.045).expand_as(means)
        for iteration in range(19):
            inv = var.reciprocal()
            model.update(linear=(means * inv).T.contiguous(),
                         quadratic=(-0.5 * inv).T.contiguous(),
                         offset=prior.log() - 0.5 * (means.square() * inv + var.log()).sum(1))
            if iteration == 18:
                break
            mass = z.new_zeros(k)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for batch in z.split(8192):
                q = self._posterior(batch, model)
                mass += q.sum(0)
                first.addmm_(q.T, batch)
                second.addmm_(q.T, batch.square())
            denom = mass.clamp_min(1e-5)[:, None]
            means = first / denom
            var = (second / denom - means.square()).clamp_min_(0.045)
            prior = (mass + 1) / (mass.sum() + k)
        model.update(mu=means, scale=var.rsqrt(), balance=prior.rsqrt())
        return model

    @staticmethod
    def _posterior(z, model):
        return (z @ model["linear"] + z.square() @ model["quadratic"] +
                model["offset"]).softmax(-1)

    def _regions(self, h, w, levels):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        pools = [torch.ones((h, w), device=self.device)]
        for n in levels:
            for row in range(n):
                wy = (1 - (y * n - row - 0.5).abs() / 1.05).clamp_min(0)
                for col in range(n):
                    wx = (1 - (x * n - col - 0.5).abs() / 1.05).clamp_min(0)
                    pools.append(wy[:, None] * wx)
        weights = torch.stack(pools).flatten(1)
        return weights / weights.sum(1, keepdim=True)

    def _activations(self, raw):
        z = self._unit(self._project(raw, self.dictionary))
        sim = z @ self.dictionary["atoms"]
        threshold = sim.topk(min(24, sim.shape[-1])).values[..., -1:]
        return (sim - threshold).clamp_min_(0)

    @staticmethod
    def _cells(activation):
        b, h, w, d = activation.shape
        return activation.reshape(b, h // 2, 2, w // 2, 2, d).mean((2, 4)).sqrt_()

    def _context(self, cells):
        pooled = (cells - self.cell_center) @ self.cell_projection
        return self._windows(pooled, 3, 1)

    def _encode(self, local, model):
        pool = model["pool"]
        if "atoms" in model:
            features = (pool @ local.flatten(1, 2)).clamp_min_(0).sqrt_()
        else:
            z = self._project(local.flatten(1, 2), model)
            q = self._posterior(z, model)
            b, p, k = q.shape
            weights = (pool[None, :, None, :] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            d = z.shape[-1]
            moments = weights @ torch.cat((z, z.square()), -1)
            first, second = moments.reshape(b, len(pool), k, 2 * d).split(d, -1)
            mass = weights.sum(-1).reshape(b, len(pool), k, 1)
            mu, scale = model["mu"], model["scale"]
            residual = first - mass * mu
            variance = (second - mu * (first + residual)) * scale.square() - mass
            fv = torch.cat((residual * scale, variance * (1 / math.sqrt(2))), -1)
            fv = fv * model["balance"][:, None]
            features = (fv.sign() * fv.abs().sqrt()).flatten(2)
        return self._unit(self._unit(features).flatten(1))

    def _views(self, local, model):
        a, b = self._encode(local, model).chunk(2)
        return ((a + b) * 0.5).half(), ((a - b) * 0.5).half()

    @staticmethod
    def _kernel(even, odd, support_even, support_odd, gamma):
        a = torch.mm(even, support_even.T, out_dtype=torch.float32)
        b = torch.mm(odd, support_odd.T, out_dtype=torch.float32)
        return a.sub_(1).mul_(gamma).exp_().mul_(b.mul_(gamma).cosh_())

    def _store(self, images, model, kernel, descriptor):
        n = len(images)
        for start in range(0, n, 40):
            imgs = self._images(images[start:start + 40])
            local = descriptor(torch.cat((imgs, imgs.flip((2,)))))
            if start == 0:
                levels = (2, 4) if "atoms" in model else ((2,) if model["kind"] == 4 else (3,))
                model["pool"] = self._regions(local.shape[1], local.shape[2], levels)
            even, odd = self._views(local, model)
            if start == 0:
                model["even"] = even.new_empty((n, even.shape[1]))
                model["odd"] = odd.new_empty((n, odd.shape[1]))
            model["even"][start:start + 40] = even
            model["odd"][start:start + 40] = odd
            del local
        se, so = model["even"], model["odd"]
        for start in range(0, n, 1024):
            end = min(n, start + 1024)
            for col in range(0, end, 4096):
                stop = min(end, col + 4096)
                part = self._kernel(se[start:end], so[start:end], se[col:stop], so[col:stop],
                                    model["gamma"])
                kernel[start:end, col:stop].add_(part, alpha=model["weight"])
        self.models.append(model)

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
            solution = torch.linalg.solve_triangular(kernel[i:j, i:j], targets[i:j], upper=False)
            targets[i:j] = solution
            if j < n:
                targets[j:].addmm_(kernel[j:, i:j], solution, alpha=-1)
        for i in reversed(range(0, n, block)):
            j = min(n, i + block)
            solution = torch.linalg.solve_triangular(kernel[i:j, i:j].T, targets[i:j], upper=True)
            targets[i:j] = solution
            if i:
                targets[:i].addmm_(kernel[i:j, :i].T, solution, alpha=-1)
        return targets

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
        kernel = torch.zeros((n, n), device=self.device)
        for kind, weight in enumerate((0.18, 0.16, 0.27, 0.17)):
            def descriptor(x):
                return self._local(x, kind if kind < 3 else 0)

            samples = self._sample(X_train, descriptor, rng)
            dictionary = kind == 3
            model = self._learn(samples, 56 if dictionary else 28,
                                1024 if dictionary else 64, dictionary)
            del samples
            model.update(kind=kind, weight=weight, gamma=2.8)
            if dictionary:
                self.dictionary = model
                self._store(X_train, model, kernel, lambda x: self._activations(self._local(x, 0)))
            else:
                self._store(X_train, model, kernel, descriptor)

        def cells(x):
            return self._cells(self._activations(self._local(x, 0)))

        samples = self._sample(X_train, cells, rng, count=5000, positions=16)
        self.cell_center, self.cell_projection = self._pca(samples, 80, 0.07)
        del samples

        def context(x):
            return self._context(cells(x))

        samples = self._sample(X_train, context, rng, count=6000, positions=20)
        model = self._learn(samples, 48, 64)
        del samples
        model.update(kind=4, weight=0.22, gamma=2.25)
        self._store(X_train, model, kernel, context)
        kernel.diagonal().add_(0.055)
        targets = kernel.new_zeros((n, len(self.classes)))
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, targets)
        return self

    @torch.inference_mode()
    def predict(self, X):
        results = []
        for start in range(0, len(X), 40):
            imgs = self._images(X[start:start + 40])
            both = torch.cat((imgs, imgs.flip((2,))))
            raw = self._local(both, 0)
            scores = imgs.new_zeros((len(imgs), len(self.classes)))
            for model in self.models:
                kind = model["kind"]
                if kind == 0:
                    local = raw
                elif kind < 3:
                    local = self._local(both, kind)
                elif kind == 3:
                    activation = self._activations(raw)
                    local = activation
                else:
                    local = self._context(self._cells(activation))
                even, odd = self._views(local, model)
                kernel = self._kernel(even, odd, model["even"], model["odd"], model["gamma"])
                scores.addmm_(kernel, self.alpha, alpha=model["weight"])
            results.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(results)] if results else self.classes[:0].copy()
