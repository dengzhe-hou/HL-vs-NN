import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _images(self, x):
        return torch.as_tensor(x, device=self.device).float().mul_(1.0 / 255)

    @staticmethod
    def _windows(x, width, stride):
        u = x.unfold(1, width, stride).unfold(2, width, stride)
        return u.reshape(*u.shape[:3], -1)

    def _local(self, x, kind):
        if kind == 2:
            dx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                            x[:, :, 2:] - x[:, :, :-2],
                            x[:, :, -1:] - x[:, :, -2:-1]), 2)
            dy = torch.cat((x[:, 1:2] - x[:, :1],
                            x[:, 2:] - x[:, :-2],
                            x[:, -1:] - x[:, -2:-1]), 1)
            energy = dx.square() + dy.square()
            best = energy.argmax(-1, keepdim=True)
            mag = energy.gather(-1, best).sqrt_()
            angle = torch.atan2(dy.gather(-1, best), dx.gather(-1, best)) * (8 / math.pi)
            lower = angle.floor()
            frac = angle - lower
            idx = lower.long() % 16
            hist = x.new_zeros((*x.shape[:-1], 16))
            hist.scatter_add_(-1, idx, mag * (1 - frac))
            hist.scatter_add_(-1, (idx + 1) % 16, mag * frac)
            pixels = torch.cat((hist[..., :8] + hist[..., 8:], hist * 0.5, x), -1)
            cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
            local = self._windows(cells, 4, 1).reshape(len(x), 13, 13, 27, 16)
            bins = local[..., :24, :].flatten(-2)
            bins = bins * (bins.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
            return torch.cat((bins.clamp_max_(4).sqrt_(),
                              (local[..., 24:, :].flatten(-2) - 0.5) * 2.5), -1)
        if kind == 1:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        u = self._windows(x, 6, 1 if kind == 1 else 2)
        centered = u - u.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.0016).rsqrt()
        rgb = u.reshape(*u.shape[:-1], 3, 36).mean(-1)
        return torch.cat((centered * scale, (rgb - 0.5) * 3, scale.log() * 0.5), -1)

    def _sample(self, data, transform, count, locations):
        ids = self.rng.choice(len(data), min(count, len(data)), replace=False)
        records = []
        for start in range(0, len(ids), 32):
            x = self._images(data[ids[start:start + 32]])
            x[::2] = x[::2].flip((2,))
            values = transform(x).flatten(1, 2)
            pos = torch.randint(values.shape[1], (len(x), locations), device=self.device,
                                generator=self.gen)
            records.append(values.gather(1, pos[..., None].expand(-1, -1, values.size(-1)))
                           .flatten(0, 1))
        return torch.cat(records)

    @staticmethod
    def _pca(x, dim, regularizer, exponent):
        center = x.mean(0)
        covariance = x.new_zeros((x.size(1), x.size(1)))
        for chunk in x.split(4096):
            centered = chunk - center
            covariance.addmm_(centered.T, centered, alpha=1 / len(x))
        vals, vecs = torch.linalg.eigh(covariance)
        vals = vals[-dim:].clamp_min_(0)
        proj = vecs[:, -dim:] * (vals + regularizer * vals.mean() + 1e-7).pow(exponent)
        return center, proj.contiguous()

    @staticmethod
    def _project(x, pca):
        return (x - pca[0]) @ pca[1]

    def _centroids(self, z, k, spherical):
        k = min(k, len(z))
        ids = torch.randperm(len(z), generator=self.gen, device=self.device)[:k]
        means = z[ids]
        for _ in range(15):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            bias = 0 if spherical else -0.5 * means.square().sum(1)
            for chunk in z.split(4096):
                indices = (chunk @ means.T + bias).argmax(1)
                sums.index_add_(0, indices, chunk)
                counts.scatter_add_(0, indices, torch.ones_like(indices, dtype=z.dtype))
            means = torch.where(counts[:, None] > 0, sums / counts[:, None].clamp_min(1), means)
            if spherical:
                means = self._unit(means)
        return means, counts

    def _dictionary(self, samples, dim, k):
        pca = self._pca(samples, dim, 0.025, -0.5)
        z = self._unit(self._project(samples, pca))
        atoms, _ = self._centroids(z, k, True)
        return pca, atoms.T.contiguous()

    def _activate(self, x, dictionary):
        pca, atoms = dictionary
        sim = self._unit(self._project(x, pca)) @ atoms
        top = sim.topk(min(20, atoms.size(1)), sorted=False).values
        threshold = top.amin(-1, keepdim=True) * 0.92
        return (sim - threshold).clamp_min_(0)

    def _context(self, act, model):
        compact = self._project(act.sqrt(), model["compact"])
        h, w = compact.shape[1:3]
        compact = compact[:, :h // 2 * 2, :w // 2 * 2].reshape(
            len(act), h // 2, 2, w // 2, 2, -1).mean((2, 4))
        return self._windows(compact, 3, 1)

    @staticmethod
    def _gaussian(means, var, counts):
        prior = (counts + 1) / (counts.sum() + len(counts))
        inv = var.reciprocal()
        lin = (means * inv).T.contiguous()
        quad = (-0.5 * inv).T.contiguous()
        bias = prior.log() - 0.5 * (means.square() * inv + var.log()).sum(1)
        return lin, quad, bias, means, inv.sqrt(), prior.rsqrt()

    @staticmethod
    def _post(z, g):
        return (z @ g[0] + z.square() @ g[1] + g[2]).softmax(-1)

    def _mixture(self, samples):
        pca = self._pca(samples, 32, 0.02, -0.5)
        z = self._project(samples, pca)
        means, counts = self._centroids(z, 64, False)
        g = self._gaussian(means, torch.ones_like(means), counts)
        for _ in range(16):
            mass = torch.zeros_like(counts)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for chunk in z.split(8192):
                q = self._post(chunk, g)
                mass += q.sum(0)
                first.addmm_(q.T, chunk)
                second.addmm_(q.T, chunk.square())
            denom = mass[:, None].clamp_min(1e-6)
            means = first / denom
            g = self._gaussian(means, (second / denom - means.square()).clamp_min_(0.045), mass)
        return pca, g

    def _pool(self, height, grids):
        axis = (torch.arange(height, device=self.device) + 0.5) / height
        rows = []
        for grid in grids:
            centers = torch.arange(grid, device=self.device) + 0.5
            basis = (1 - (axis[None] * grid - centers[:, None]).abs() / 1.1).clamp_min_(0)
            rows.append((basis[:, None, :, None] * basis[None, :, None, :]).reshape(-1, height**2))
        w = torch.cat(rows)
        return w / w.sum(1, keepdim=True)

    def _fisher(self, local, model):
        pca, g = model["mixture"]
        z = self._project(local.flatten(1, 2), pca)
        q = self._post(z, g)
        pool = model["pool"]
        b, p, k = q.shape
        w = (pool[None, :, None] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
        stats = (w @ torch.cat((z, z.square()), -1)).reshape(b, len(pool), k, -1)
        first, second = stats.chunk(2, -1)
        mass = w.sum(-1).reshape(b, len(pool), k, 1)
        residual = first - mass * g[3]
        variance = (second - g[3] * (first + residual)) * g[4].square() - mass
        fv = torch.cat((residual * g[4], variance * 0.70710678), -1) * g[5][:, None]
        return self._unit((fv.sign() * fv.abs().sqrt()).flatten(2))

    def _encode(self, x, model):
        local = self._local(x, model["kind"])
        if "mixture" in model:
            region = self._fisher(local, model)
            return self._unit((region @ model["reduce"]).flatten(1))
        act = self._activate(local, model["first"])
        deep = self._activate(self._context(act, model), model["second"])
        shallow = (model["pool"] @ act.flatten(1, 2)).sqrt_()
        deep = (model["deep_pool"] @ deep.flatten(1, 2)).sqrt_()
        parts = [self._unit(self._unit(feat).flatten(1)) * weight
                 for feat, weight in ((shallow, math.sqrt(0.42)), (deep, math.sqrt(0.58)))]
        return torch.cat(parts, -1)

    def _views(self, imgs, model):
        left, right = self._encode(torch.cat((imgs, imgs.flip((2,)))), model).chunk(2, 0)
        return ((left + right) * 0.5).half(), ((left - right) * 0.5).half()

    @staticmethod
    def _kernel(e, o, se, so):
        a = torch.mm(e, se.T, out_dtype=torch.float32)
        b = torch.mm(o, so.T, out_dtype=torch.float32)
        return ((a - 1) * 3.0).exp_() * (b * 3.0).cosh_()

    @staticmethod
    def _solve(kernel, targets):
        n = len(targets)
        step = 2048
        for i in range(0, n, step):
            j = min(i + step, n)
            diag = torch.linalg.cholesky(kernel[i:j, i:j].contiguous())
            kernel[i:j, i:j] = diag
            if j < n:
                panel = torch.linalg.solve_triangular(
                    diag, kernel[j:, i:j].T.contiguous(), upper=False).T.contiguous()
                kernel[j:, i:j] = panel
                for r in range(j, n, step):
                    s = min(r + step, n)
                    kernel[r:, r:s].addmm_(panel[r-j:], panel[r-j:s-j].T, alpha=-1)
        for i in range(0, n, step):
            j = min(i + step, n)
            sol = torch.linalg.solve_triangular(kernel[i:j, i:j], targets[i:j], upper=False)
            targets[i:j] = sol
            if j < n:
                targets[j:].addmm_(kernel[j:, i:j], sol, alpha=-1)
        for i in reversed(range(0, n, step)):
            j = min(i + step, n)
            sol = torch.linalg.solve_triangular(kernel[i:j, i:j].T, targets[i:j], upper=True)
            targets[i:j] = sol
            if i:
                targets[:i].addmm_(kernel[i:j, :i].T, sol, alpha=-1)
        return targets

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        self.device = torch.device("cuda")
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        kernel = torch.zeros((n, n), device=self.device)
        for kind, fisher, weight in ((0, False, 0.34), (1, False, 0.18),
                                     (2, False, 0.26), (2, True, 0.22)):
            model = {"kind": kind, "weight": weight}
            local = lambda x: self._local(x, kind)
            samples = self._sample(X_train, local, 4500, 28)
            height = (14, 11, 13)[kind]
            if fisher:
                model["mixture"] = self._mixture(samples)
                del samples
                model["pool"] = self._pool(height, (1, 3))
                ids = self.rng.choice(n, min(n, 3200), replace=False)
                regions = []
                for start in range(0, len(ids), 32):
                    x = self._images(X_train[ids[start:start + 32]])
                    regions.append(self._fisher(local(x), model).flatten(0, 1))
                regions = torch.cat(regions)
                _, model["reduce"] = self._pca(regions, 640, 0.01, -0.125)
                del regions
            else:
                model["first"] = self._dictionary(samples, 60, 640)
                codes = torch.cat([self._activate(chunk, model["first"]).sqrt_()
                                   for chunk in samples.split(4096)])
                model["compact"] = self._pca(codes, 72, 0.05, -0.22)
                del samples, codes
                context = lambda x: self._context(self._activate(local(x), model["first"]), model)
                samples = self._sample(X_train, context, 6000, 16)
                model["second"] = self._dictionary(samples, 104, 1024)
                del samples
                model["pool"] = self._pool(height, (1, 3))
                model["deep_pool"] = self._pool(height // 2 - 2, (1, 2))
            for start in range(0, n, 40):
                end = min(start + 40, n)
                e, o = self._views(self._images(X_train[start:end]), model)
                if start == 0:
                    model["e"] = e.new_empty((n, e.size(1)))
                    model["o"] = o.new_empty((n, o.size(1)))
                model["e"][start:end] = e
                model["o"][start:end] = o
            se, so = model["e"], model["o"]
            for i in range(0, n, 1024):
                j = min(i + 1024, n)
                for r in range(0, j, 4096):
                    s = min(r + 4096, j)
                    kernel[i:j, r:s].add_(self._kernel(se[i:j], so[i:j], se[r:s], so[r:s]),
                                         alpha=weight)
            self.models.append(model)
        torch.set_float32_matmul_precision("highest")
        kernel.diagonal().add_(0.065)
        targets = kernel.new_zeros((n, len(self.classes)))
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, targets)
        del kernel
        torch.set_float32_matmul_precision("high")
        return self

    @torch.inference_mode()
    def predict(self, X):
        results = []
        for start in range(0, len(X), 40):
            x = self._images(X[start:start + 40])
            scores = x.new_zeros((len(x), len(self.classes)))
            for model in self.models:
                e, o = self._views(x, model)
                k = self._kernel(e, o, model["e"], model["o"])
                scores.addmm_(k, self.alpha, alpha=model["weight"])
            results.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(results)] if results else self.classes[:0].copy()
