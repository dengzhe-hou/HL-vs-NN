import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min_(1e-8)

    @staticmethod
    def _windows(x, width, step):
        blocks = x.unfold(1, width, step).unfold(2, width, step)
        return blocks.reshape(*blocks.shape[:3], -1)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        u = self._windows(x, 6, 1 if coarse else 2)
        centered = u - u.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt()
        colors = u.reshape(*u.shape[:-1], 3, 36).mean(-1)
        return torch.cat((centered * scale, 2.5 * (colors - 0.5),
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
        mag2 = dx.square() + dy.square()
        best = mag2.argmax(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, best), dx.gather(-1, best)) * (8 / math.pi)
        mag = mag2.gather(-1, best).sqrt_()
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
        grad = local[..., :24, :].flatten(-2)
        grad = grad * (grad.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        return torch.cat((grad.clamp_max_(4).sqrt_(),
                          (local[..., 24:, :].flatten(-2) - 0.5) * 2.5), -1)

    @staticmethod
    def _project(x, model):
        return (x - model["center"]) @ model["projection"]

    @staticmethod
    def _posterior(z, model):
        return (z @ model["linear"] + z.square() @ model["quadratic"]
                + model["offset"]).softmax(-1)

    def _local(self, x, kind, cache):
        if kind in cache:
            return cache[kind]
        if kind < 2:
            local = self._raw(x, kind == 1)
        elif kind == 2:
            local = self._hog(x)
        else:
            parts = []
            for source in (0, 2):
                model = self.models[source]
                q = cache.get(("posterior", source))
                if q is None:
                    base = self._local(x, source, cache)
                    q = self._posterior(self._project(base, model), model)
                if source == 0:
                    q = (q[:, 1:, 1:] + q[:, :-1, 1:] +
                         q[:, 1:, :-1] + q[:, :-1, :-1]) * 0.25
                cells = q.unfold(1, 3, 2).unfold(2, 3, 2).mean((-1, -2))
                parts.append(self._windows(cells.sqrt(), 3, 1))
            local = torch.cat(parts, -1)
        cache[kind] = local
        return local

    def _samples(self, images, kind, rng):
        ids = rng.choice(len(images), min(5000, len(images)), replace=False)
        result = []
        for indices in np.array_split(ids, (len(ids) + 63) // 64):
            batch = images[torch.as_tensor(indices, device=self.device)].float().mul_(1 / 255)
            batch[::2] = batch[::2].flip((2,))
            local = self._local(batch, kind, {}).flatten(1, 2)
            positions = torch.randint(local.shape[1], (len(indices), min(32, local.shape[1])),
                                      device=self.device, generator=self.generator)
            result.append(local.gather(1, positions[..., None].expand(-1, -1, local.shape[-1]))
                          .flatten(0, 1))
        return torch.cat(result)

    @staticmethod
    def _set_gaussian(model, prior, means, var):
        inv = var.reciprocal()
        model["linear"] = (means * inv).T.contiguous()
        model["quadratic"] = (-0.5 * inv).T.contiguous()
        model["offset"] = prior.log() - 0.5 * (means.square() * inv + var.log()).sum(-1)
        model["mu"] = means
        model["scale"] = inv.sqrt()
        model["balance"] = prior.rsqrt()

    def _learn(self, samples, kind, dictionary):
        center = samples.mean(0)
        samples.sub_(center)
        cov = samples.T @ samples / len(samples)
        vals, vecs = torch.linalg.eigh(cov)
        d = 56 if dictionary else (48 if kind == 3 else 28)
        vals = vals[-d:].clamp_min(0)
        proj = (vecs[:, -d:] * (vals + 0.025 * vals.mean() + 1e-5).rsqrt()).contiguous()
        model = dict(center=center, projection=proj, kind=kind)
        z = samples @ proj
        if dictionary:
            z = self._unit(z)
        k = min(1024 if dictionary else 64, len(z))
        ids = torch.randperm(len(z), generator=self.generator, device=self.device)[:k]
        means = z[ids]
        for _ in range(18 if dictionary else 10):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            bias = 0 if dictionary else 0.5 * means.square().sum(-1)
            for batch in z.split(8192):
                nearest = (batch @ means.T - bias).argmax(-1)
                sums.index_add_(0, nearest, batch)
                counts.index_add_(0, nearest, torch.ones_like(nearest, dtype=z.dtype))
            means = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            model["atoms"] = means.T.contiguous()
            return model
        prior = (counts + 1) / (counts.sum() + k)
        var = z.var(0, unbiased=False).clamp_min_(0.045).expand_as(means)
        self._set_gaussian(model, prior, means, var)
        for _ in range(18):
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
            self._set_gaussian(model, (mass + 1) / (mass.sum() + k), means, var)
        return model

    def _regions(self, h, w, sizes):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        pools = [torch.ones((h, w), device=self.device)]
        for n in sizes:
            for row in range(n):
                wy = (1 - (y * n - row - 0.5).abs() / 1.05).clamp_min(0)
                for col in range(n):
                    wx = (1 - (x * n - col - 0.5).abs() / 1.05).clamp_min(0)
                    pools.append(wy[:, None] * wx)
        weights = torch.stack(pools).flatten(1)
        return weights / weights.sum(-1, keepdim=True)

    def _encode(self, x, model, cache):
        kind = model["kind"]
        local = self._local(x, kind, cache)
        z = self._project(local.flatten(1, 2), model)
        pool = model["pool"]
        if "atoms" in model:
            sim = self._unit(z) @ model["atoms"]
            threshold = sim.topk(min(24, sim.shape[-1]), sorted=True).values[..., -1:]
            features = (pool @ (sim - threshold).clamp_min_(0)).clamp_min_(0).sqrt_()
        else:
            q = self._posterior(z, model)
            if kind in (0, 2):
                cache["posterior", kind] = q.reshape(*local.shape[:3], -1)
            b, p, k = q.shape
            weights = (pool[None, :, None, :] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            moments = weights @ torch.cat((z, z.square()), -1)
            moments = moments.reshape(b, len(pool), k, -1)
            first, second = moments.chunk(2, -1)
            mass = weights.sum(-1).reshape(b, len(pool), k, 1)
            mu = model["mu"]
            scale = model["scale"]
            residual = first - mass * mu
            variance = (second - mu * (first + residual)) * scale.square() - mass
            fv = torch.cat((residual * scale, variance * (1 / math.sqrt(2))), -1)
            fv *= model["balance"][:, None]
            features = (fv.sign() * fv.abs().sqrt()).flatten(2)
        features = self._unit(self._unit(features).flatten(1))
        left, right = features.chunk(2, 0)
        return ((left + right) * 0.5).half(), ((left - right) * 0.5).half()

    @staticmethod
    def _kernel(even, odd, se, so):
        a = torch.mm(even, se.T, out_dtype=torch.float32)
        b = torch.mm(odd, so.T, out_dtype=torch.float32)
        return a.sub_(1).mul_(2.8).exp_().mul_(b.mul_(2.8).cosh_())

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
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        n = len(images)
        self.models = []
        kernel = torch.zeros((n, n), dtype=torch.float32, device=self.device)
        specs = ((0, False, 0.17), (1, False, 0.16), (2, False, 0.25),
                 (0, True, 0.18), (3, False, 0.24))
        for kind, dictionary, weight in specs:
            model = self._learn(self._samples(images, kind, rng), kind, dictionary)
            model["weight"] = weight
            probe = self._local(images[:1].float().mul_(1 / 255), kind, {})
            sizes = (2, 4) if dictionary else ((2,) if kind == 3 else (3,))
            model["pool"] = self._regions(probe.shape[1], probe.shape[2], sizes)
            for i in range(0, n, 48):
                j = min(n, i + 48)
                imgs = images[i:j].float().mul_(1 / 255)
                even, odd = self._encode(torch.cat((imgs, imgs.flip((2,))), 0), model, {})
                if i == 0:
                    model["even"] = even.new_empty((n, even.shape[1]))
                    model["odd"] = odd.new_empty((n, odd.shape[1]))
                model["even"][i:j] = even
                model["odd"][i:j] = odd
            se, so = model["even"], model["odd"]
            for i in range(0, n, 1024):
                j = min(n, i + 1024)
                for c in range(0, j, 4096):
                    e = min(j, c + 4096)
                    kernel[i:j, c:e].add_(self._kernel(se[i:j], so[i:j], se[c:e], so[c:e]),
                                          alpha=weight)
            self.models.append(model)
        for rows in kernel.split(512):
            rows.addcmul_(rows, rows, value=0.45)
        kernel.diagonal().add_(0.07)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.prior = targets.mean(0)
        self.alpha = self._solve(kernel, targets.sub_(self.prior))
        return self

    @torch.inference_mode()
    def predict(self, X):
        predictions = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            img = torch.as_tensor(np.ascontiguousarray(X[i:i+1]), device=self.device)
            img = img.float().mul_(1 / 255)
            views = torch.cat((img, img.flip((2,))), 0)
            cache = {}
            kernel = img.new_zeros((1, len(self.alpha)))
            for model in self.models:
                even, odd = self._encode(views, model, cache)
                kernel.add_(self._kernel(even, odd, model["even"], model["odd"]),
                            alpha=model["weight"])
            kernel.addcmul_(kernel, kernel, value=0.45)
            predictions[i] = self.classes[(kernel @ self.alpha + self.prior).argmax().item()]
        return predictions
