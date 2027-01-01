import math
import numpy as np
import torch


class Classifier:
    def _images(self, x):
        return torch.as_tensor(x, device=self.device).float().mul_(1.0 / 255.0)

    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min_(1e-8)

    @staticmethod
    def _windows(x, width, step):
        u = x.unfold(1, width, step).unfold(2, width, step)
        return u.reshape(*u.shape[:3], -1)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        u = self._windows(x, 6, 1 if coarse else 2)
        centered = u - u.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt()
        colors = u.reshape(*u.shape[:3], 3, 36).mean(-1)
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
        idx = mag2.argmax(-1, keepdim=True)
        mag = mag2.gather(-1, idx).sqrt()
        angle = torch.atan2(dy.gather(-1, idx), dx.gather(-1, idx)) * (8 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        idx = lower.long().remainder_(16)
        hist = x.new_zeros((*x.shape[:3], 16))
        hist.scatter_(-1, idx, mag * (1 - frac))
        hist.scatter_(-1, (idx + 1) % 16, mag * frac)
        pixels = torch.cat((hist[..., :8] + hist[..., 8:], 0.5 * hist, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        local = self._windows(cells, 4, 1).reshape(len(x), 13, 13, 27, 16)
        bins = local[..., :24, :].flatten(-2)
        bins *= (bins.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        return torch.cat((bins.clamp_max_(4).sqrt_(),
                          2.5 * (local[..., 24:, :].flatten(-2) - 0.5)), -1)

    @staticmethod
    def _project(x, model):
        return x @ model["projection"] - model["bias"]

    @staticmethod
    def _posterior(z, model):
        return (z @ model["linear"] + z.square() @ model["quadratic"]
                + model["offset"]).softmax(-1)

    def _local(self, x, kind):
        if kind == 2:
            return self._hog(x)
        if kind == 3:
            # Describe the arrangement of small texture elements over a
            # 16-pixel neighborhood by four overlapping visual-word histograms.
            raw = self._raw(x, False)
            q = self._posterior(self._project(raw, self.texture), self.texture)
            cells = q.unfold(1, 3, 1).unfold(2, 3, 1).mean((-2, -1))
            cells = cells.clamp_min_(0).sqrt_()
            return torch.cat((cells[:, :-3, :-3], cells[:, :-3, 3:],
                              cells[:, 3:, :-3], cells[:, 3:, 3:]), -1)
        return self._raw(x, kind == 1)

    def _samples(self, x, kind, rng):
        indices = rng.permutation(len(x))[:5000]
        records = []
        for start in range(0, len(indices), 64):
            imgs = self._images(x[indices[start:start + 64]])
            imgs[::2] = imgs[::2].flip((2,))
            local = self._local(imgs, kind).flatten(1, 2)
            pos = torch.randint(local.shape[1], (len(imgs), 32),
                                device=self.device, generator=self.generator)
            records.append(local.gather(1, pos[..., None].expand(-1, -1, local.shape[-1]))
                           .flatten(0, 1))
        return torch.cat(records)

    @staticmethod
    def _set_gaussian(model, prior, mean, var):
        inv = var.reciprocal()
        model["linear"] = (mean * inv).T.contiguous()
        model["quadratic"] = (-0.5 * inv).T.contiguous()
        model["offset"] = prior.log() - 0.5 * (mean.square() * inv + var.log()).sum(1)
        model["mu"] = mean
        model["scale"] = inv.sqrt()
        model["balance"] = prior.rsqrt()

    def _learn(self, samples, dictionary, kind):
        center = samples.mean(0)
        samples.sub_(center)
        vals, vectors = torch.linalg.eigh(samples.T @ samples / len(samples))
        dims = 56 if dictionary else (40 if kind == 3 else 28)
        vals = vals[-dims:].clamp_min(0)
        projection = (vectors[:, -dims:] *
                      (vals + 0.025 * vals.mean() + 1e-6).rsqrt()).contiguous()
        model = dict(projection=projection, bias=center @ projection, kind=kind)
        z = samples @ projection
        if dictionary:
            z = self._unit(z)
        k = min(1024 if dictionary else 64, len(z))
        idx = torch.randperm(len(z), device=self.device, generator=self.generator)[:k]
        means = z[idx]
        for _ in range(18 if dictionary else 10):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            penalty = 0 if dictionary else 0.5 * means.square().sum(1)
            for batch in z.split(8192):
                ids = (batch @ means.T - penalty).argmax(1)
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

    def _regions(self, h, w, dictionary, kind):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        pools = [torch.ones((h, w), device=self.device)]
        for n in ((2, 4) if dictionary else ((2,) if kind == 3 else (3,))):
            for row in range(n):
                wy = (1 - (n * y - row - 0.5).abs() / 1.05).clamp_min(0)
                for col in range(n):
                    wx = (1 - (n * x - col - 0.5).abs() / 1.05).clamp_min(0)
                    pools.append(wy[:, None] * wx)
        weights = torch.stack(pools).flatten(1)
        return weights / weights.sum(1, keepdim=True)

    def _encode(self, x, model):
        z = self._project(self._local(x, model["kind"]).flatten(1, 2), model)
        pool = model["pool"]
        if "atoms" in model:
            sim = self._unit(z) @ model["atoms"]
            threshold = sim.topk(min(24, sim.shape[-1]), sorted=False).values.amin(-1, keepdim=True)
            features = (pool @ (sim - threshold).clamp_min_(0)).clamp_min_(0).sqrt_()
        else:
            q = self._posterior(z, model)
            b, p, k = q.shape
            w = pool[None, :, None, :] * q.transpose(1, 2)[:, None]
            w = w.reshape(b, -1, p)
            moments = w @ torch.cat((z, z.square()), -1)
            moments = moments.reshape(b, len(pool), k, -1)
            first, second = moments.chunk(2, -1)
            mass = w.sum(-1).reshape(b, len(pool), k, 1)
            mu, scale = model["mu"], model["scale"]
            residual = first - mass * mu
            variance = (second - mu * (first + residual)) * scale.square() - mass
            fv = torch.cat((residual * scale, variance * (1 / math.sqrt(2))), -1)
            fv *= model["balance"][:, None]
            features = (fv.sign() * fv.abs().sqrt()).flatten(2)
        return self._unit(self._unit(features).flatten(1))

    def _views(self, imgs, model):
        both = self._encode(torch.cat((imgs, imgs.flip((2,)))), model)
        left, right = both.chunk(2)
        return ((left + right) * 0.5).half(), ((left - right) * 0.5).half()

    @staticmethod
    def _kernel(e, o, se, so, gamma):
        a = torch.mm(e, se.T, out_dtype=torch.float32)
        b = torch.mm(o, so.T, out_dtype=torch.float32)
        return a.sub_(1).mul_(gamma).exp_().mul_(b.mul_(gamma).cosh_())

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
        self.device = torch.device("cuda")
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        torch.set_float32_matmul_precision("highest")
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        self.texture = None
        kernel = torch.zeros((n, n), device=self.device)
        specs = ((0, False, 0.17, 2.8), (1, False, 0.17, 2.8),
                 (2, False, 0.27, 2.8), (0, True, 0.18, 3.6),
                 (3, False, 0.21, 2.8))
        for kind, dictionary, weight, gamma in specs:
            model = self._learn(self._samples(X_train, kind, rng), dictionary, kind)
            if kind == 0 and not dictionary:
                self.texture = {k: model[k] for k in
                                ("projection", "bias", "linear", "quadratic", "offset")}
            probe = self._local(self._images(X_train[:1]), kind)
            model["pool"] = self._regions(probe.shape[1], probe.shape[2], dictionary, kind)
            model["weight"], model["gamma"] = weight, gamma
            for i in range(0, n, 48):
                e, o = self._views(self._images(X_train[i:i + 48]), model)
                if i == 0:
                    se = e.new_empty((n, e.shape[1]))
                    so = o.new_empty((n, o.shape[1]))
                se[i:i + len(e)] = e
                so[i:i + len(e)] = o
            model["even"], model["odd"] = se, so
            for i in range(0, n, 1024):
                j = min(i + 1024, n)
                for c in range(0, j, 4096):
                    d = min(j, c + 4096)
                    part = self._kernel(se[i:j], so[i:j], se[c:d], so[c:d], gamma)
                    kernel[i:j, c:d].add_(part, alpha=weight)
            self.models.append(model)
        kernel.diagonal().add_(0.055)
        target = kernel.new_zeros((n, len(self.classes)))
        target.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, target)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        results = []
        for start in range(0, len(X), 48):
            imgs = self._images(X[start:start + 48])
            scores = imgs.new_zeros((len(imgs), len(self.classes)))
            for model in self.models:
                e, o = self._views(imgs, model)
                kernel = self._kernel(e, o, model["even"], model["odd"], model["gamma"])
                scores.addmm_(kernel, self.alpha, alpha=model["weight"])
            results.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(results)]
