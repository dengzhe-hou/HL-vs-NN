import math
import numpy as np
import torch


class Classifier:
    def _images(self, x):
        return torch.as_tensor(x, device=self.device).to(torch.float32).mul_(1.0 / 255.0)

    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min_(1e-8)

    @staticmethod
    def _windows(x, width, stride):
        u = x.unfold(1, width, stride).unfold(2, width, stride)
        return u.reshape(*u.shape[:3], -1)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        u = self._windows(x, 6, 1 if coarse else 2)
        centered = u - u.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt()
        colors = u.unflatten(-1, (3, 36)).mean(-1)
        return torch.cat((centered * scale, 2.5 * (colors - 0.5),
                          0.5 * scale.log()), -1)

    def _hog(self, x, coarse):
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
        mag = mag2.gather(-1, best).sqrt_()
        angle = torch.atan2(dy.gather(-1, best), dx.gather(-1, best)) * (8.0 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        idx = lower.long().remainder_(16)
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_add_(-1, idx, mag * (1 - frac))
        hist.scatter_add_(-1, (idx + 1) % 16, mag * frac)
        pixels = torch.cat((hist[..., :8] + hist[..., 8:], hist * 0.5, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        if coarse:
            cells = (cells[:, :-1, :-1] + cells[:, 1:, :-1] +
                     cells[:, :-1, 1:] + cells[:, 1:, 1:]) * 0.25
            u = cells.unfold(1, 7, 1).unfold(2, 7, 1)[..., ::2, ::2]
            local = u.flatten(-2)
        else:
            local = self._windows(cells, 4, 1).unflatten(-1, (27, 16))
        bins = local[..., :24, :].flatten(-2)
        bins = bins * (bins.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        return torch.cat((bins.clamp_max_(4).sqrt_(),
                          2.5 * (local[..., 24:, :].flatten(-2) - 0.5)), -1)

    @staticmethod
    def _project(x, model):
        return (x - model["center"]) @ model["projection"]

    def _codes(self, x):
        model = self.dictionary
        z = self._unit(self._project(self._raw(x, False), model))
        sim = z @ model["atoms"]
        threshold = sim.topk(min(24, sim.shape[-1])).values[..., -1:]
        return (sim - threshold).clamp_min_(0)

    def _pooled_codes(self, x):
        a = self._codes(x)
        return (a[:, 1:, 1:] + a[:, 1:, :-1] +
                a[:, :-1, 1:] + a[:, :-1, :-1]).clamp_min_(0).sqrt_()

    def _local(self, x, kind):
        if kind < 2:
            return self._raw(x, kind == 1)
        if kind in (2, 3):
            return self._hog(x, kind == 3)
        a = self._pooled_codes(x)
        if kind == 4:
            return a
        reduced = self._project(a, self.code_pca)
        u = reduced.unfold(1, 5, 1).unfold(2, 5, 1)[..., ::2, ::2]
        return u.reshape(*u.shape[:3], -1)

    def _sample(self, x, kind, rng):
        ids = rng.permutation(len(x))[:5000]
        chunks = []
        for ix in np.array_split(ids, (len(ids) + 39) // 40):
            imgs = self._images(x[ix])
            imgs[::2] = imgs[::2].flip((2,))
            v = self._local(imgs, kind).flatten(1, 2)
            pos = torch.randint(v.shape[1], (len(ix), 32), generator=self.gen,
                                device=self.device)
            chunks.append(v.gather(1, pos[..., None].expand(-1, -1, v.shape[-1])).flatten(0, 1))
        return torch.cat(chunks)

    @staticmethod
    def _pca(samples, dims, shrink):
        center = samples.mean(0)
        cov = center.new_zeros((len(center), len(center)))
        for part in samples.split(16384):
            x = part - center
            cov.addmm_(x.T, x)
        values, axes = torch.linalg.eigh(cov / len(samples))
        values = values[-dims:].clamp_min_(0)
        proj = axes[:, -dims:] * (values + shrink * values.mean() + 1e-6).rsqrt()
        return {"center": center, "projection": proj.contiguous()}

    @staticmethod
    def _gaussian(model, mass, mu, var):
        inv = var.reciprocal()
        prior = (mass + 1) / (mass.sum() + len(mass))
        model.update(mu=mu, scale=inv.sqrt(), balance=prior.rsqrt(),
                     linear=(mu * inv).T.contiguous(),
                     quad=(-0.5 * inv).T.contiguous(),
                     bias=prior.log() - 0.5 * (var.log() + mu.square() * inv).sum(1))

    @staticmethod
    def _posterior(z, model):
        return (z @ model["linear"] + z.square() @ model["quad"] + model["bias"]).softmax(-1)

    def _learn(self, samples, dims, size, dictionary):
        model = self._pca(samples, dims, 0.025)
        z = self._project(samples, model)
        if dictionary:
            z = self._unit(z)
        ids = torch.randperm(len(z), device=self.device, generator=self.gen)[:size]
        mu = z[ids].clone()
        k = len(mu)
        for _ in range(20 if dictionary else 12):
            sums = torch.zeros_like(mu)
            mass = z.new_zeros(k)
            bias = 0 if dictionary else -0.5 * mu.square().sum(1)
            for batch in z.split(8192):
                ids = (batch @ mu.T + bias).argmax(1)
                sums.index_add_(0, ids, batch)
                mass.scatter_add_(0, ids, torch.ones_like(ids, dtype=z.dtype))
            mu = torch.where(mass[:, None] > 0, sums / mass.clamp_min(1)[:, None], mu)
            if dictionary:
                mu = self._unit(mu)
        if dictionary:
            model["atoms"] = mu.T.contiguous()
            return model
        var = z.var(0, unbiased=False).clamp_min_(0.045).expand_as(mu)
        self._gaussian(model, mass, mu, var)
        for _ in range(20):
            first = torch.zeros_like(mu)
            second = torch.zeros_like(mu)
            mass.zero_()
            for batch in z.split(8192):
                q = self._posterior(batch, model)
                mass += q.sum(0)
                first.addmm_(q.T, batch)
                second.addmm_(q.T, batch.square())
            denom = mass.clamp_min(1e-5)[:, None]
            mu = first / denom
            var = (second / denom - mu.square()).clamp_min_(0.045)
            self._gaussian(model, mass, mu, var)
        return model

    def _regions(self, h, w, levels):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        regions = [x.new_ones((h, w))]
        for n in levels:
            for row in range(n):
                wy = (1 - (n * y - row - 0.5).abs() / 1.05).clamp_min(0)
                for col in range(n):
                    wx = (1 - (n * x - col - 0.5).abs() / 1.05).clamp_min(0)
                    regions.append(wy[:, None] * wx)
        pools = torch.stack(regions).flatten(1)
        return pools / pools.sum(1, keepdim=True)

    def _encode(self, imgs, model):
        pool = model["pool"]
        if "atoms" in model:
            features = (pool @ self._codes(imgs).flatten(1, 2)).clamp_min_(0).sqrt_()
        else:
            z = self._project(self._local(imgs, model["kind"]).flatten(1, 2), model)
            q = self._posterior(z, model)
            b, p, k = q.shape
            weighted = (pool[None, :, None, :] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            moments = weighted @ torch.cat((z, z.square()), -1)
            first, second = moments.reshape(b, len(pool), k, -1).chunk(2, -1)
            mass = weighted.sum(-1).reshape(b, len(pool), k, 1)
            residual = first - mass * model["mu"]
            var = (second - model["mu"] * (first + residual)) * model["scale"].square() - mass
            f = torch.cat((residual * model["scale"], var * (2 ** -0.5)), -1)
            f *= model["balance"][:, None]
            features = (f.sign() * f.abs().sqrt_()).flatten(2)
        return self._unit(self._unit(features).flatten(1))

    def _views(self, imgs, model):
        a, b = self._encode(torch.cat((imgs, imgs.flip((2,)))), model).chunk(2)
        even = (a + b) * 0.5
        if model["symmetric"]:
            return self._unit(even).half(), None
        return even.half(), ((a - b) * 0.5).half()

    @staticmethod
    def _kernel(e, o, ref, ref_o):
        a = torch.mm(e, ref.T, out_dtype=torch.float32)
        a.sub_(1).mul_(2.8).exp_()
        if o is not None:
            b = torch.mm(o, ref_o.T, out_dtype=torch.float32)
            a.mul_(b.mul_(2.8).cosh_())
        return a

    @staticmethod
    def _solve(kernel, y):
        block = 1536
        n = len(y)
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
                del panel
        for i in range(0, n, block):
            j = min(n, i + block)
            sol = torch.linalg.solve_triangular(kernel[i:j, i:j], y[i:j], upper=False)
            y[i:j] = sol
            if j < n:
                y[j:].addmm_(kernel[j:, i:j], sol, alpha=-1)
        for i in reversed(range(0, n, block)):
            j = min(n, i + block)
            sol = torch.linalg.solve_triangular(kernel[i:j, i:j].T, y[i:j], upper=True)
            y[i:j] = sol
            if i:
                y[:i].addmm_(kernel[i:j, :i].T, sol, alpha=-1)
        return y

    def _scores(self, imgs):
        total = imgs.new_zeros((len(imgs), len(self.alpha)))
        for model in self.models:
            e, o = self._views(imgs, model)
            total.add_(self._kernel(e, o, model["even"], model["odd"]), alpha=model["weight"])
        total.mul_(1 + 0.30 * total)
        return (total @ self.alpha).argmax(1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda")
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        self.graph = None
        kernel = torch.zeros((n, n), device=self.device)
        specs = (
            (0, True, 56, 1024, (2, 4), 0.16),
            (0, False, 28, 64, (3,), 0.15),
            (1, False, 28, 64, (3,), 0.14),
            (2, False, 28, 64, (3,), 0.24),
            (3, False, 32, 64, (2,), 0.12),
            (5, False, 40, 80, (3,), 0.19),
        )
        for kind, dictionary, dims, size, levels, weight in specs:
            if kind == 5:
                samples = self._sample(X_train, 4, rng)
                self.code_pca = self._pca(samples, 64, 0.12)
                del samples
            samples = self._sample(X_train, kind, rng)
            model = self._learn(samples, dims, size, dictionary)
            del samples
            if dictionary:
                self.dictionary = model
            local = self._local(self._images(X_train[:1]), kind)
            model.update(kind=kind, weight=weight, symmetric=kind in (3, 5),
                         pool=self._regions(local.shape[1], local.shape[2], levels))
            for i in range(0, n, 32):
                j = min(n, i + 32)
                e, o = self._views(self._images(X_train[i:j]), model)
                if i == 0:
                    model["even"] = e.new_empty((n, e.shape[1]))
                    model["odd"] = None if o is None else o.new_empty((n, o.shape[1]))
                model["even"][i:j] = e
                if o is not None:
                    model["odd"][i:j] = o
            se, so = model["even"], model["odd"]
            for i in range(0, n, 1024):
                j = min(n, i + 1024)
                for c in range(0, j, 4096):
                    d = min(c + 4096, j)
                    value = self._kernel(se[i:j], None if so is None else so[i:j],
                                         se[c:d], None if so is None else so[c:d])
                    kernel[i:j, c:d].add_(value, alpha=weight)
            self.models.append(model)

        for rows in kernel.split(512):
            rows.mul_(1 + 0.30 * rows)
        kernel.diagonal().add_(0.065)
        y = kernel.new_zeros((n, len(self.classes)))
        y.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, y)
        del kernel
        self.single = self._images(X_train[:1])
        prep = torch.cuda.Stream()
        prep.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(prep):
            for _ in range(3):
                self._scores(self.single)
        torch.cuda.current_stream().wait_stream(prep)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.single_result = self._scores(self.single)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if isinstance(X, np.ndarray) and any(s < 0 for s in X.strides):
            X = np.ascontiguousarray(X)
        if len(X) == 1:
            self.single.copy_(self._images(X))
            self.graph.replay()
            return self.classes[self.single_result.cpu().numpy()]
        indices = self.single_result.new_empty(len(X))
        for start in range(0, len(X), 32):
            images = self._images(X[start:start + 32])
            for offset in range(len(images)):
                self.single.copy_(images[offset:offset + 1])
                self.graph.replay()
                i = start + offset
                indices[i:i + 1].copy_(self.single_result)
        return self.classes[indices.cpu().numpy()]
