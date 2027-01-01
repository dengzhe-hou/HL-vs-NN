import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-14).rsqrt_()

    def _images(self, x):
        return torch.as_tensor(x, device=self.device).float().mul_(1.0 / 255.0)

    @staticmethod
    def _windows(x, width, step):
        blocks = x.unfold(1, width, step).unfold(2, width, step)
        return blocks.reshape(*blocks.shape[:3], -1)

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
        power = dx.square() + dy.square()
        channel = power.argmax(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, channel), dx.gather(-1, channel))
        angle = angle * (8.0 / math.pi)
        base = angle.floor()
        fraction = angle - base
        index = base.long().remainder_(16)
        magnitude = power.gather(-1, channel).sqrt_()
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_add_(-1, index, magnitude * (1 - fraction))
        hist.scatter_add_(-1, (index + 1) % 16, magnitude * fraction)
        unsigned = hist[..., :8] + hist[..., 8:]
        pixels = torch.cat((unsigned, hist * 0.5, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        blocks = self._windows(cells, 4, 1).unflatten(-1, (27, 16))
        bins = blocks[..., :24, :].flatten(-2)
        bins = bins * (bins.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        colors = blocks[..., 24:, :].flatten(-2)
        return torch.cat((bins.clamp_max_(4).sqrt_(), (colors - 0.5) * 2.5), -1)

    @staticmethod
    def _project(x, model):
        return x @ model["projection"] + model["bias"]

    @staticmethod
    def _posterior(z, model):
        return (z @ model["linear"] + z.square() @ model["quadratic"]
                + model["offset"]).softmax(-1)

    def _context(self, raw, hog):
        parts = []
        for x, model in ((raw, self.models[0]), (hog, self.models[2])):
            z = self._project(x, model)
            q = self._posterior(z, model)
            # Align the 14- and 13-position grids at half-cell precision.
            if q.shape[1] == 14:
                q = (q[:, 1:, 1:] + q[:, :-1, 1:] +
                     q[:, 1:, :-1] + q[:, :-1, :-1]) * 0.25
            cells = q.unfold(1, 4, 2).unfold(2, 4, 2).mean((-1, -2))
            cells = cells.clamp_min_(0).sqrt_()
            parts.append(self._windows(cells, 2, 1))
        return torch.cat(parts, -1)

    def _local(self, x, kind):
        if kind < 2:
            return self._raw(x, kind == 1)
        if kind == 2:
            return self._hog(x)
        return self._context(self._raw(x, False), self._hog(x))

    def _samples(self, images, kind, rng):
        ids = rng.permutation(len(images))[:5000]
        chunks = []
        for group in np.array_split(ids, (len(ids) + 47) // 48):
            x = self._images(images[group])
            x[::2] = x[::2].flip((2,))
            patches = self._local(x, kind).flatten(1, 2)
            if patches.shape[1] > 32:
                pos = torch.randint(patches.shape[1], (len(group), 32),
                                    device=self.device, generator=self.generator)
                patches = patches.gather(1, pos[..., None].expand(-1, -1, patches.shape[-1]))
            chunks.append(patches.flatten(0, 1))
        return torch.cat(chunks)

    @staticmethod
    def _gaussian(model, prior, mean, var):
        inv = var.reciprocal()
        model.update(mu=mean, scale=inv.sqrt(), balance=prior.rsqrt(),
                     linear=(mean * inv).T.contiguous(),
                     quadratic=(-0.5 * inv).T.contiguous(),
                     offset=prior.log() - 0.5 * (mean.square() * inv + var.log()).sum(1))

    def _learn(self, samples, dims, components, dictionary):
        center = samples.mean(0)
        samples.sub_(center)
        vals, vecs = torch.linalg.eigh(samples.T @ samples / len(samples))
        vals = vals[-dims:].clamp_min_(0)
        projection = (vecs[:, -dims:] * (vals + 0.025 * vals.mean() + 1e-6).rsqrt()).contiguous()
        model = dict(projection=projection, bias=-(center @ projection))
        z = samples @ projection
        if dictionary:
            z = self._unit(z)
        k = min(components, len(z))
        ids = torch.randperm(len(z), generator=self.generator, device=self.device)
        means = z[ids[:k]]
        for _ in range(16 if dictionary else 10):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            penalty = 0 if dictionary else 0.5 * means.square().sum(1)
            for batch in z.split(8192):
                labels = (batch @ means.T - penalty).argmax(1)
                sums.index_add_(0, labels, batch)
                counts.scatter_add_(0, labels, torch.ones_like(labels, dtype=z.dtype))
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
                first.addmm_(q.T, batch)
                second.addmm_(q.T, batch.square())
            denom = mass.clamp_min(1e-6)[:, None]
            means = first / denom
            var = (second / denom - means.square()).clamp_min_(0.045)
            self._gaussian(model, (mass + 1) / (mass.sum() + k), means, var)
        return model

    def _regions(self, h, w, grids):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        pools = [x.new_ones((h, w))]
        for n in grids:
            for i in range(n):
                wy = (1 - (y * n - i - 0.5).abs() / 1.05).clamp_min(0)
                for j in range(n):
                    wx = (1 - (x * n - j - 0.5).abs() / 1.05).clamp_min(0)
                    pools.append(wy[:, None] * wx)
        pool = torch.stack(pools).flatten(1)
        return pool / pool.sum(1, keepdim=True)

    def _encode(self, local, model):
        z = self._project(local.flatten(1, 2), model)
        pool = model["pool"]
        if "atoms" in model:
            sim = self._unit(z) @ model["atoms"]
            top = sim.topk(min(24, sim.shape[-1]), sorted=False).values
            sim.sub_(top.amin(-1, keepdim=True)).clamp_min_(0)
            features = (pool @ sim).clamp_min_(0).sqrt_()
        else:
            q = self._posterior(z, model)
            b, p, k = q.shape
            weights = (pool[None, :, None, :] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            moments = weights @ torch.cat((z, z.square()), -1)
            first, second = moments.reshape(b, len(pool), k, -1).chunk(2, -1)
            mass = weights.sum(-1).reshape(b, len(pool), k, 1)
            residual = first - mass * model["mu"]
            scale = model["scale"]
            variance = (second - model["mu"] * (first + residual)) * scale.square() - mass
            fv = torch.cat((residual * scale, variance * (1 / math.sqrt(2))), -1)
            fv *= model["balance"][:, None]
            features = (fv.sign() * fv.abs().sqrt_()).flatten(2)
        return self._unit(self._unit(features).flatten(1))

    def _views(self, local, model):
        left, right = self._encode(local, model).chunk(2, 0)
        return ((left + right) * 0.5).half(), ((left - right) * 0.5).half()

    @staticmethod
    def _kernel(even, odd, se, so, gamma):
        a = torch.mm(even, se.T, out_dtype=torch.float32)
        b = torch.mm(odd, so.T, out_dtype=torch.float32)
        return a.sub_(1).mul_(gamma).exp_().mul_(b.mul_(gamma).cosh_())

    @staticmethod
    def _solve(kernel, targets):
        n = len(kernel)
        block = 2048
        for i in range(0, n, block):
            j = min(n, i + block)
            diag = torch.linalg.cholesky(kernel[i:j, i:j].contiguous())
            kernel[i:j, i:j] = diag
            targets[i:j] = torch.linalg.solve_triangular(diag, targets[i:j], upper=False)
            if j < n:
                panel = torch.linalg.solve_triangular(
                    diag, kernel[j:, i:j].T.contiguous(), upper=False).T.contiguous()
                kernel[j:, i:j] = panel
                targets[j:].addmm_(panel, targets[i:j], alpha=-1)
                for r in range(j, n, block):
                    s = min(n, r + block)
                    kernel[r:, r:s].addmm_(panel[r-j:], panel[r-j:s-j].T, alpha=-1)
        for i in reversed(range(0, n, block)):
            j = min(n, i + block)
            targets[i:j] = torch.linalg.solve_triangular(kernel[i:j, i:j].T,
                                                          targets[i:j], upper=True)
            if i:
                targets[:i].addmm_(kernel[i:j, :i].T, targets[i:j], alpha=-1)
        return targets

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        torch.set_float32_matmul_precision("high")
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        kernel = torch.zeros((n, n), device=self.device)
        specs = ((0, 28, 64, False, 0.18, 2.8),
                 (1, 28, 64, False, 0.16, 2.8),
                 (2, 28, 64, False, 0.26, 2.8),
                 (0, 56, 1024, True, 0.18, 2.8),
                 (3, 48, 64, False, 0.22, 2.1))
        for kind, dims, k, dictionary, weight, gamma in specs:
            samples = self._samples(X_train, kind, rng)
            model = self._learn(samples, dims, k, dictionary)
            del samples
            model.update(kind=kind, weight=weight, gamma=gamma)
            grids = (2, 4) if dictionary else ((2,) if kind == 3 else (3,))
            for i in range(0, n, 48):
                j = min(i + 48, n)
                x = self._images(X_train[i:j])
                local = self._local(torch.cat((x, x.flip((2,))), 0), kind)
                if i == 0:
                    model["pool"] = self._regions(local.shape[1], local.shape[2], grids)
                even, odd = self._views(local, model)
                if i == 0:
                    model["even"] = even.new_empty(n, even.shape[-1])
                    model["odd"] = odd.new_empty(n, odd.shape[-1])
                model["even"][i:j] = even
                model["odd"][i:j] = odd
            se, so = model["even"], model["odd"]
            for i in range(0, n, 1024):
                j = min(i + 1024, n)
                for r in range(0, j, 4096):
                    s = min(r + 4096, j)
                    kernel[i:j, r:s].add_(self._kernel(se[i:j], so[i:j], se[r:s], so[r:s],
                                                         gamma), alpha=weight)
            self.models.append(model)
        torch.set_float32_matmul_precision("highest")
        kernel.diagonal().add_(0.055)
        targets = kernel.new_zeros(n, len(self.classes))
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, targets)
        del kernel
        torch.set_float32_matmul_precision("high")
        return self

    @torch.inference_mode()
    def predict(self, X):
        results = []
        for start in range(0, len(X), 32):
            x = self._images(X[start:start + 32])
            both = torch.cat((x, x.flip((2,))), 0)
            raw = self._raw(both, False)
            hog = self._hog(both)
            descriptors = (raw, self._raw(both, True), hog, self._context(raw, hog))
            scores = x.new_zeros(len(x), len(self.classes))
            for model in self.models:
                even, odd = self._views(descriptors[model["kind"]], model)
                values = self._kernel(even, odd, model["even"], model["odd"], model["gamma"])
                scores.addmm_(values, self.alpha, alpha=model["weight"])
            results.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(results)] if results else self.classes[:0].copy()
