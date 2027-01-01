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
        patches = x.unfold(1, width, step).unfold(2, width, step)
        return patches.reshape(*patches.shape[:3], -1)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        patches = self._windows(x, 6, 1 if coarse else 2)
        centered = patches - patches.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt()
        colors = patches.unflatten(-1, (3, 36)).mean(-1)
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
        energy = dx.square() + dy.square()
        channel = energy.argmax(-1, keepdim=True)
        mag = energy.gather(-1, channel).sqrt()
        angle = torch.atan2(dy.gather(-1, channel), dx.gather(-1, channel)) * (8 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        index = lower.long().remainder_(16)
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_add_(-1, index, mag * (1 - frac))
        hist.scatter_add_(-1, (index + 1) % 16, mag * frac)
        pixels = torch.cat((hist[..., :8] + hist[..., 8:], 0.5 * hist, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        local = self._windows(cells, 4, 1).unflatten(-1, (27, 16))
        gradient = local[..., :24, :].flatten(-2)
        gradient = gradient * (gradient.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        return torch.cat((gradient.clamp_max_(4).sqrt_(),
                          2.5 * (local[..., 24:, :].flatten(-2) - 0.5)), -1)

    @staticmethod
    def _project(x, model):
        return x @ model["projection"] - model["projected_center"]

    def _similarities(self, raw):
        z = self._unit(self._project(raw, self.dictionary))
        return z @ self.dictionary["atoms"]

    def _context(self, similarities):
        sim = similarities[..., :256].contiguous()
        threshold = sim.topk(12, sorted=False).values.amin(-1, keepdim=True)
        code = (sim - threshold).clamp_min_(0)
        cells = code.unfold(1, 4, 2).unfold(2, 4, 2).mean((-1, -2)).sqrt_()
        return self._windows(self._unit(cells), 3, 1)

    def _local(self, x, kind):
        if kind == "context":
            return self._context(self._similarities(self._raw(x, False)))
        if kind == "hog":
            return self._hog(x)
        return self._raw(x, kind == "coarse")

    def _samples(self, images, kind, rng):
        context = kind == "context"
        indices = rng.choice(len(images), min(len(images), 5000), replace=False)
        records = []
        for start in range(0, len(indices), 48):
            x = self._images(images[indices[start:start + 48]])
            x[::2] = x[::2].flip((2,))
            local = self._local(x, kind).flatten(1, 2)
            pos = torch.randint(local.shape[1], (len(x), 12 if context else 32),
                                generator=self.generator, device=self.device)
            records.append(local.gather(1, pos[..., None].expand(-1, -1, local.shape[-1]))
                           .flatten(0, 1))
        return torch.cat(records)

    @staticmethod
    def _posterior(z, model):
        return (z @ model["linear"] + z.square() @ model["quadratic"] +
                model["offset"]).softmax(-1)

    @staticmethod
    def _gaussian(model, prior, means, var):
        inv = var.reciprocal()
        model["linear"] = (means * inv).T.contiguous()
        model["quadratic"] = (-0.5 * inv).T.contiguous()
        model["offset"] = prior.log() - 0.5 * (means.square() * inv + var.log()).sum(1)
        model["mu"] = means
        model["scale"] = inv.sqrt()
        model["balance"] = prior.rsqrt()

    def _learn(self, samples, kind):
        dictionary = kind == "dictionary"
        center = samples.mean(0)
        samples.sub_(center)
        cov = samples.T @ samples / len(samples)
        vals, vectors = torch.linalg.eigh(cov)
        dims = 56 if dictionary else (48 if kind == "context" else 28)
        vals = vals[-dims:].clamp_min(0)
        proj = (vectors[:, -dims:] * (vals + 0.025 * vals.mean() + 1e-6).rsqrt()).contiguous()
        model = {"projection": proj, "projected_center": center @ proj, "kind": kind}
        z = samples @ proj
        if dictionary:
            z = self._unit(z)
        k = min(len(z), 1024 if dictionary else 64)
        perm = torch.randperm(len(z), generator=self.generator, device=self.device)
        means = z[perm[:k]].clone()
        for _ in range(18 if dictionary else 10):
            counts = z.new_zeros(k)
            sums = torch.zeros_like(means)
            bias = 0.5 * means.square().sum(-1)
            for batch in z.split(8192):
                sim = batch @ means.T
                if not dictionary:
                    sim.sub_(bias)
                ids = sim.argmax(1)
                sums.index_add_(0, ids, batch)
                counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=z.dtype))
            means = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            model["atoms"] = means.T.contiguous()
            return model

        var = z.var(0, unbiased=False).clamp_min_(0.045).expand_as(means)
        self._gaussian(model, (counts + 1) / (counts.sum() + k), means, var)
        for _ in range(18):
            mass = z.new_zeros(k)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for batch in z.split(8192):
                q = self._posterior(batch, model)
                mass += q.sum(0)
                first.addmm_(q.T, batch)
                second.addmm_(q.T, batch.square())
            denom = mass.clamp_min(1e-6)[:, None]
            means = first / denom
            var = (second / denom - means.square()).clamp_min_(0.045)
            self._gaussian(model, (mass + 1) / (mass.sum() + k), means, var)
        return model

    def _regions(self, h, w, kind):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        regions = [x.new_ones((h, w))]
        levels = (2, 4) if kind == "dictionary" else ((2,) if kind == "context" else (3,))
        for n in levels:
            for row in range(n):
                wy = (1 - (y * n - row - 0.5).abs() / 1.05).clamp_min(0)
                for col in range(n):
                    wx = (1 - (x * n - col - 0.5).abs() / 1.05).clamp_min(0)
                    regions.append(wy[:, None] * wx)
        pool = torch.stack(regions).flatten(1)
        return pool / pool.sum(1, keepdim=True)

    def _views(self, local, model):
        pool = model["pool"]
        if model["kind"] == "dictionary":
            sim = local.flatten(1, 2)
            threshold = sim.topk(min(24, sim.shape[-1]), sorted=False).values.amin(-1, keepdim=True)
            features = (pool @ (sim - threshold).clamp_min_(0)).clamp_min_(0).sqrt_()
        else:
            z = self._project(local.flatten(1, 2), model)
            q = self._posterior(z, model)
            b, p, k = q.shape
            weights = (pool[None, :, None, :] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            d = z.shape[-1]
            moments = (weights @ torch.cat((z, z.square()), -1)).reshape(b, len(pool), k, 2*d)
            mass = weights.sum(-1).reshape(b, len(pool), k, 1)
            first, second = moments.split(d, -1)
            residual = first - mass * model["mu"]
            variance = (second - model["mu"] * (first + residual)) * model["scale"].square() - mass
            fv = torch.cat((residual * model["scale"], variance * math.sqrt(0.5)), -1)
            fv = fv * model["balance"][:, None]
            features = (fv.sign() * fv.abs().sqrt()).flatten(2)
        encoded = self._unit(self._unit(features).flatten(1))
        left, right = encoded.chunk(2)
        return ((left + right) * 0.5).half(), ((left - right) * 0.5).half()

    @staticmethod
    def _kernel(e, o, se, so, gamma):
        a = torch.mm(e, se.T, out_dtype=torch.float32)
        b = torch.mm(o, so.T, out_dtype=torch.float32)
        return a.sub_(1).mul_(gamma).exp_().mul_(b.mul_(gamma).cosh_())

    @staticmethod
    def _solve(kernel, rhs):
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
            sol = torch.linalg.solve_triangular(diag, rhs[i:j], upper=False)
            rhs[i:j] = sol
            if j < n:
                rhs[j:].addmm_(panel, sol, alpha=-1)
        for i in reversed(range(0, n, block)):
            j = min(n, i + block)
            sol = torch.linalg.solve_triangular(kernel[i:j, i:j].T, rhs[i:j], upper=True)
            rhs[i:j] = sol
            if i:
                rhs[:i].addmm_(kernel[i:j, :i].T, sol, alpha=-1)
        return rhs

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        self.dictionary = None
        specs = (("dictionary", 0.19, 3.0), ("context", 0.24, 2.4),
                 ("coarse", 0.16, 2.8), ("hog", 0.25, 2.8), ("fine", 0.16, 2.8))
        kernel = torch.zeros((n, n), device=self.device)
        for kind, weight, gamma in specs:
            torch.set_float32_matmul_precision("high")
            samples = self._samples(X_train, kind, rng)
            model = self._learn(samples, kind)
            del samples
            if kind == "dictionary":
                self.dictionary = model
            model["weight"] = weight
            model["gamma"] = gamma
            for start in range(0, n, 48):
                end = min(start + 48, n)
                imgs = self._images(X_train[start:end])
                both = torch.cat((imgs, imgs.flip((2,))), 0)
                local = self._local(both, kind)
                if kind == "dictionary":
                    local = self._similarities(local)
                if start == 0:
                    model["pool"] = self._regions(local.shape[1], local.shape[2], kind)
                e, o = self._views(local, model)
                if start == 0:
                    model["even"] = e.new_empty((n, e.shape[1]))
                    model["odd"] = o.new_empty((n, o.shape[1]))
                model["even"][start:end] = e
                model["odd"][start:end] = o
            se, so = model["even"], model["odd"]
            for start in range(0, n, 1024):
                end = min(start + 1024, n)
                for col in range(0, end, 4096):
                    stop = min(end, col + 4096)
                    part = self._kernel(se[start:end], so[start:end], se[col:stop], so[col:stop], gamma)
                    kernel[start:end, col:stop].add_(part, alpha=weight)
            self.models.append(model)
        torch.set_float32_matmul_precision("highest")
        kernel.diagonal().add_(0.055)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, targets)
        del kernel
        torch.cuda.empty_cache()
        torch.set_float32_matmul_precision("high")
        self.predict(X_train[:1])
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = []
        for start in range(0, len(X), 32):
            imgs = self._images(X[start:start + 32])
            both = torch.cat((imgs, imgs.flip((2,))), 0)
            raw = self._raw(both, False)
            similarities = self._similarities(raw)
            scores = imgs.new_zeros((len(imgs), len(self.classes)))
            for model in self.models:
                kind = model["kind"]
                if kind == "dictionary":
                    local = similarities
                elif kind == "context":
                    local = self._context(similarities)
                elif kind == "fine":
                    local = raw
                else:
                    local = self._local(both, kind)
                e, o = self._views(local, model)
                k = self._kernel(e, o, model["even"], model["odd"], model["gamma"])
                scores.addmm_(k, self.alpha, alpha=model["weight"])
            result.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(result)] if result else self.classes[:0].copy()
