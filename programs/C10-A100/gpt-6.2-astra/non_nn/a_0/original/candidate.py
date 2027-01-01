import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-16).rsqrt_()

    def _images(self, x):
        return torch.as_tensor(x, device=self.device).float().mul_(1.0 / 255.0)

    @staticmethod
    def _windows(x, width, stride):
        blocks = x.unfold(1, width, stride).unfold(2, width, stride)
        return blocks.reshape(*blocks.shape[:3], -1)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        patches = self._windows(x, 6, 1 if coarse else 2)
        centered = patches - patches.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt_()
        color = patches.unflatten(-1, (3, 36)).mean(-1)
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
        strength = dx.square() + dy.square()
        strength, channel = strength.max(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, channel), dx.gather(-1, channel)) * (8 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        index = lower.long().remainder_(16)
        magnitude = strength.sqrt_()
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_add_(-1, index, magnitude * (1 - frac))
        hist.scatter_add_(-1, (index + 1) % 16, magnitude * frac)
        pixels = torch.cat((hist[..., :8] + hist[..., 8:], hist * 0.5, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        blocks = self._windows(cells, 4, 1).unflatten(-1, (27, 16))
        gradients = blocks[..., :24, :].flatten(-2)
        gradients = gradients * (gradients.square().mean(-1, keepdim=True) + 0.00012).rsqrt_()
        return torch.cat((gradients.clamp_max_(4).sqrt_(),
                          (blocks[..., 24:, :].flatten(-2) - 0.5) * 2.5), -1)

    @staticmethod
    def _project(local, model):
        return local @ model["projection"] - model["bias"]

    def _codes(self, raw):
        model = self.dictionary
        z = self._unit(self._project(raw, model))
        sim = z @ model["atoms"]
        cutoff = sim.topk(min(24, sim.shape[-1]), sorted=False).values.amin(-1, keepdim=True)
        return (sim - cutoff).clamp_min_(0)

    def _parts(self, codes):
        # Compress each pooled visual-word histogram before making descriptors
        # of four neighboring histograms. This PCA is fitted on training cells.
        pooled = codes.unfold(1, 4, 2).unfold(2, 4, 2).mean((-1, -2)).sqrt_()
        if self.cell_pca is None:
            return pooled
        return self._windows(self._project(pooled, self.cell_pca), 2, 1)

    def _local(self, x, kind):
        if kind == "hog":
            return self._hog(x)
        raw = self._raw(x, kind == "coarse")
        if kind == "parts":
            return self._parts(self._codes(raw))
        return raw

    def _sample(self, x, kind, rng, count=4608, positions=32):
        indices = rng.choice(len(x), min(len(x), count), replace=False)
        samples = []
        for start in range(0, len(indices), 32):
            imgs = self._images(x[indices[start:start + 32]])
            imgs[::2] = imgs[::2].flip((2,))
            local = self._local(imgs, kind).flatten(1, 2)
            sel = torch.randint(local.shape[1], (len(imgs), min(positions, local.shape[1])),
                                device=self.device, generator=self.generator)
            samples.append(local.gather(1, sel[..., None].expand(-1, -1, local.shape[-1]))
                           .flatten(0, 1))
        return torch.cat(samples)

    @staticmethod
    def _pca(samples, dim, regularization):
        center = samples.mean(0)
        centered = samples - center
        cov = centered.T @ centered / len(samples)
        values, axes = torch.linalg.eigh(cov)
        values = values[-dim:].clamp_min_(0)
        projection = (axes[:, -dim:] *
                      (values + regularization * values.mean() + 1e-6).rsqrt()).contiguous()
        return {"projection": projection, "bias": center @ projection}

    @staticmethod
    def _set_mixture(model, prior, means, var):
        inv = var.reciprocal()
        model.update(linear=(means * inv).T.contiguous(),
                     quadratic=(-0.5 * inv).T.contiguous(),
                     offset=prior.log() - 0.5 * (means.square() * inv + var.log()).sum(1),
                     mu=means, scale=inv.sqrt(), balance=prior.rsqrt())

    @staticmethod
    def _posterior(z, model):
        return (z @ model["linear"] + z.square() @ model["quadratic"] +
                model["offset"]).softmax(-1)

    def _learn(self, samples, kind):
        dictionary = kind == "dictionary"
        dim = 56 if dictionary else (40 if kind == "parts" else 28)
        model = self._pca(samples, dim, 0.025)
        z = self._project(samples, model)
        if dictionary:
            z = self._unit(z)
        k = min(len(z), 1024 if dictionary else 64)
        indices = torch.randperm(len(z), device=self.device, generator=self.generator)[:k]
        means = z[indices]
        for _ in range(20 if dictionary else 10):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            cost = 0 if dictionary else 0.5 * means.square().sum(1)
            for batch in z.split(8192):
                nearest = (batch @ means.T - cost).argmax(1)
                sums.index_add_(0, nearest, batch)
                counts.scatter_add_(0, nearest, torch.ones_like(nearest, dtype=z.dtype))
            updated = sums / counts.clamp_min(1)[:, None]
            means = torch.where(counts[:, None] > 0, updated, means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            model["atoms"] = means.T.contiguous()
        else:
            prior = (counts + 1) / (counts.sum() + k)
            var = z.var(0, unbiased=False).clamp_min_(0.045).expand_as(means)
            self._set_mixture(model, prior, means, var)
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
                self._set_mixture(model, (mass + 1) / (mass.sum() + k), means, var)
        model["kind"] = kind
        return model

    def _pool(self, h, w, kind):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        weights = [x.new_ones(h, w)]
        for grid in ((2, 4) if kind == "dictionary" else ((2,) if kind == "parts" else (3,))):
            centers = torch.arange(grid, device=self.device)[:, None] + 0.5
            wy = (1 - (y * grid - centers).abs() / 1.05).clamp_min_(0)
            wx = (1 - (x * grid - centers).abs() / 1.05).clamp_min_(0)
            weights.extend((wy[:, None, :, None] * wx[None, :, None, :]).flatten(0, 1).unbind())
        pool = torch.stack(weights).flatten(1)
        return pool / pool.sum(-1, keepdim=True)

    def _encode(self, x, model, codes=None):
        kind = model["kind"]
        if kind in ("parts", "dictionary"):
            if codes is None:
                codes = self._codes(self._raw(x, False))
            local = codes if kind == "dictionary" else self._parts(codes)
        else:
            local = self._local(x, kind)
        if "pool" not in model:
            model["pool"] = self._pool(local.shape[1], local.shape[2], kind)
        pool = model["pool"]
        local = local.flatten(1, 2)
        if kind == "dictionary":
            features = (pool @ local).clamp_min_(0).sqrt_()
        else:
            z = self._project(local, model)
            q = self._posterior(z, model)
            weights = pool[:, None, :] * q.transpose(1, 2)[:, None]
            moments = weights.flatten(1, 2) @ torch.cat((z, z.square()), -1)
            moments = moments.reshape(len(z), len(pool), q.shape[-1], -1)
            first, second = moments.chunk(2, -1)
            mass = weights.sum(-1, keepdim=True)
            residual = first - mass * model["mu"]
            variance = (second - model["mu"] * (first + residual)) * model["scale"].square() - mass
            fv = torch.cat((residual * model["scale"], variance * (1 / math.sqrt(2))), -1)
            fv = fv * model["balance"][:, None]
            features = (fv.sign() * fv.abs().sqrt_()).flatten(2)
        return self._unit(self._unit(features).flatten(1))

    @staticmethod
    def _views(features):
        left, right = features.chunk(2)
        return ((left + right) * 0.5).half(), ((left - right) * 0.5).half()

    @staticmethod
    def _kernel(e, o, se, so):
        a = torch.mm(e, se.T, out_dtype=torch.float32)
        b = torch.mm(o, so.T, out_dtype=torch.float32)
        return a.sub_(1).mul_(2.8).exp_().mul_(b.mul_(2.8).cosh_())

    @staticmethod
    def _solve(kernel, targets):
        n = len(kernel)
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
                    s = min(n, r + step)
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
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda")
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        self.cell_pca = None
        kernel = torch.zeros((n, n), dtype=torch.float32, device=self.device)
        for kind, weight in (("dictionary", 0.19), ("parts", 0.25), ("fine", 0.16),
                             ("coarse", 0.15), ("hog", 0.25)):
            if kind == "parts":
                cells = self._sample(X_train, kind, rng, count=2048, positions=18)
                self.cell_pca = self._pca(cells, 72, 0.045)
                del cells
            model = self._learn(self._sample(X_train, kind, rng), kind)
            if kind == "dictionary":
                self.dictionary = model
            model["weight"] = weight
            for start in range(0, n, 32):
                imgs = self._images(X_train[start:start + 32])
                features = self._encode(torch.cat((imgs, imgs.flip((2,)))), model)
                e, o = self._views(features)
                if start == 0:
                    se = e.new_empty(n, e.shape[1])
                    so = torch.empty_like(se)
                se[start:start + len(e)] = e
                so[start:start + len(e)] = o
            model["even"], model["odd"] = se, so
            for start in range(0, n, 1024):
                end = min(start + 1024, n)
                for col in range(0, end, 4096):
                    stop = min(end, col + 4096)
                    block = self._kernel(se[start:end], so[start:end], se[col:stop], so[col:stop])
                    kernel[start:end, col:stop].add_(block, alpha=weight)
            self.models.append(model)
        kernel.diagonal().add_(0.055)
        targets = kernel.new_zeros((n, len(self.classes)))
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, targets)
        del kernel
        # Evaluate a symmetric pair of small translations along with the original.
        coord = torch.arange(32, device=self.device)
        self.shift_plus = (coord + 1).clamp_max_(31)
        self.shift_minus = (coord - 1).clamp_min_(0)
        self.query = torch.empty((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
        self.query.copy_(torch.as_tensor(X_train[:1]))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._score(self.query)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.result = self._score(self.query).argmax()
        return self

    def _score(self, image):
        imgs = image.float().mul_(1 / 255.)
        imgs = torch.cat((imgs, imgs.index_select(1, self.shift_plus).index_select(2, self.shift_minus),
                          imgs.index_select(1, self.shift_minus).index_select(2, self.shift_plus)))
        imgs = torch.cat((imgs, imgs.flip((2,))))
        codes = self._codes(self._raw(imgs, False))
        scores = imgs.new_zeros((3, len(self.classes)))
        for model in self.models:
            e, o = self._views(self._encode(imgs, model, codes))
            kernel = self._kernel(e, o, model["even"], model["odd"])
            scores.addmm_(kernel, self.alpha, alpha=model["weight"])
        return scores[0] + 0.45 * (scores[1] + scores[2])

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            self.query.copy_(torch.as_tensor(np.ascontiguousarray(X[i:i + 1])), non_blocking=True)
            self.graph.replay()
            labels[i] = self.classes[self.result.item()]
        return labels
