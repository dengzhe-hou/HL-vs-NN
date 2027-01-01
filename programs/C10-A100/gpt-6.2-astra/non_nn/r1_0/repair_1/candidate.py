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
    def _windows(x, width, step):
        b = len(x)
        u = x.unfold(1, width, step).unfold(2, width, step)
        return u.reshape(b, u.shape[1], u.shape[2], -1)

    def _raw(self, x, kind):
        if kind == 1:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        step = 1 if kind == 1 else 2
        u = self._windows(x, 6, step)
        mean = u.mean(-1, keepdim=True)
        centered = u - mean
        scale = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt()
        colors = u.reshape(*u.shape[:-1], 3, 36).mean(-1)
        return torch.cat((centered * scale, 2.5 * (colors - 0.5),
                          0.5 * scale.log()), dim=-1)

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
        gx = dx.gather(-1, best)
        gy = dy.gather(-1, best)
        mag = mag2.gather(-1, best).sqrt()
        angle = torch.atan2(gy, gx) * (8.0 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        idx = lower.long().remainder_(16)
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_add_(-1, idx, mag * (1.0 - frac))
        hist.scatter_add_(-1, (idx + 1) % 16, mag * frac)
        unsigned = hist[..., :8] + hist[..., 8:]
        pixels = torch.cat((unsigned, 0.5 * hist, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        local = self._windows(cells, 4, 1)
        local = local.reshape(*local.shape[:-1], 27, 16)
        grad = local[..., :24, :].flatten(-2)
        grad = grad / (grad.square().mean(-1, keepdim=True) + 0.00012).sqrt()
        grad = grad.clamp_max_(4.0).sqrt_()
        color = local[..., 24:, :].flatten(-2)
        return torch.cat((grad, (color - 0.5) * 2.5), -1)

    def _local(self, x, kind):
        if kind == 2:
            return self._hog(x)
        return self._raw(x, kind)

    def _samples(self, x, kind, rng):
        indices = rng.choice(len(x), min(len(x), 5000), replace=False)
        records = []
        for start in range(0, len(indices), 64):
            ids = indices[start:start + 64]
            imgs = self._images(x[ids])
            imgs[::2] = imgs[::2].flip((2,))
            local = self._local(imgs, kind).flatten(1, 2)
            positions = torch.randint(local.shape[1], (len(ids), 32),
                                      device=self.device, generator=self.generator)
            records.append(local.gather(1, positions[..., None].expand(-1, -1, local.shape[-1]))
                           .flatten(0, 1))
        return torch.cat(records)

    def _project(self, values, model):
        return (values - model["center"]) @ model["projection"]

    @staticmethod
    def _posterior(z, model):
        return (z @ model["linear"] + z.square() @ model["quadratic"] +
                model["offset"]).softmax(-1)

    @staticmethod
    def _set_gaussian(model, prior, mean, var):
        inv = var.reciprocal()
        model["linear"] = (mean * inv).T.contiguous()
        model["quadratic"] = (-0.5 * inv).T.contiguous()
        model["offset"] = prior.log() - 0.5 * (mean.square() * inv + var.log()).sum(1)
        model["mu"] = mean
        model["scale"] = inv.sqrt()
        model["balance"] = prior.rsqrt()

    def _learn_model(self, samples, dictionary):
        center = samples.mean(0)
        samples = samples - center
        cov = samples.T @ samples / len(samples)
        vals, vectors = torch.linalg.eigh(cov)
        d = min(56 if dictionary else 28, len(vals))
        vals = vals[-d:].clamp_min(0)
        projection = vectors[:, -d:] * (vals + 0.025 * vals.mean() + 1e-5).rsqrt()
        model = {"center": center, "projection": projection.contiguous()}
        z = samples @ projection
        if dictionary:
            z = self._unit(z)
        k = min(1024 if dictionary else 64, len(z))
        initial = torch.randperm(len(z), generator=self.generator, device=self.device)[:k]
        means = z[initial].clone()
        for _ in range(18 if dictionary else 10):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            for batch in z.split(8192):
                sim = batch @ means.T
                if not dictionary:
                    sim -= 0.5 * means.square().sum(1)
                nearest = sim.argmax(1)
                sums.index_add_(0, nearest, batch)
                counts += torch.bincount(nearest, minlength=k)
            updated = sums / counts.clamp_min(1)[:, None]
            means = torch.where(counts[:, None] > 0, updated, means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            model["atoms"] = means.T.contiguous()
            return model

        prior = (counts + 1) / (counts.sum() + k)
        var = z.var(0, unbiased=False).clamp_min_(0.04).expand_as(means)
        self._set_gaussian(model, prior, means, var)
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
            prior = (mass + 1) / (mass.sum() + k)
            self._set_gaussian(model, prior, means, var)
        return model

    def _regions(self, h, w, dictionary):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        pools = [torch.ones((h, w), device=self.device)]
        for n in ((2, 4) if dictionary else (3,)):
            for row in range(n):
                wy = (1 - (y * n - row - 0.5).abs() / 1.05).clamp_min(0)
                for col in range(n):
                    wx = (1 - (x * n - col - 0.5).abs() / 1.05).clamp_min(0)
                    pools.append(wy[:, None] * wx)
        weights = torch.stack(pools).flatten(1)
        return weights / weights.sum(1, keepdim=True)

    def _encode(self, x, model):
        local = self._local(x, model["kind"])
        z = self._project(local.flatten(1, 2), model)
        pool = model["pool"]
        if "atoms" in model:
            sim = self._unit(z) @ model["atoms"]
            threshold = sim.topk(min(24, sim.shape[-1]), sorted=True).values[..., -1:]
            activation = (sim - threshold).clamp_min_(0)
            features = (pool @ activation).clamp_min_(0).sqrt_()
        else:
            q = self._posterior(z, model)
            b, p, k = q.shape
            weights = pool[None, :, None, :] * q.transpose(1, 2)[:, None, :, :]
            weights = weights.reshape(b, -1, p)
            d = z.shape[-1]
            moments = weights @ torch.cat((z, z.square()), dim=-1)
            moments = moments.reshape(b, len(pool), k, 2 * d)
            mass = weights.sum(-1).reshape(b, len(pool), k, 1)
            first, second = moments.split(d, -1)
            mu = model["mu"]
            scale = model["scale"]
            residual = first - mass * mu
            variance = (second - mu * (first + residual)) * scale.square() - mass
            fv = torch.cat((residual * scale, variance * (1 / math.sqrt(2))), dim=-1)
            fv = fv * model["balance"][:, None]
            features = (fv.sign() * fv.abs().sqrt()).flatten(2)
        features = self._unit(features)
        return self._unit(features.flatten(1))

    def _views(self, imgs, model):
        both = self._encode(torch.cat((imgs, imgs.flip((2,))), dim=0), model)
        left, right = both.chunk(2, dim=0)
        return ((left + right) * 0.5).half(), ((left - right) * 0.5).half()

    @staticmethod
    def _kernel(even, odd, support_even, support_odd):
        a = torch.mm(even, support_even.T, out_dtype=torch.float32)
        b = torch.mm(odd, support_odd.T, out_dtype=torch.float32)
        return ((a - 1.0) * 2.8).exp_() * (b * 2.8).cosh_()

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
        self.device = torch.device("cuda")
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        torch.set_float32_matmul_precision("highest")
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        kernel = torch.zeros((n, n), dtype=torch.float32, device=self.device)
        for kind, dictionary, weight in ((0, False, 0.23), (1, False, 0.20),
                                         (2, False, 0.34), (0, True, 0.23)):
            samples = self._samples(X_train, kind, rng)
            model = self._learn_model(samples, dictionary)
            del samples
            model["kind"] = kind
            model["weight"] = weight
            probe = self._local(self._images(X_train[:1]), kind)
            model["pool"] = self._regions(probe.shape[1], probe.shape[2], dictionary)
            for start in range(0, n, 48):
                end = min(start + 48, n)
                even, odd = self._views(self._images(X_train[start:end]), model)
                if start == 0:
                    shape = (n, even.shape[1])
                    model["even"] = even.new_empty(shape)
                    model["odd"] = odd.new_empty(shape)
                model["even"][start:end] = even
                model["odd"][start:end] = odd
            se, so = model["even"], model["odd"]
            for start in range(0, n, 1024):
                end = min(n, start + 1024)
                for col in range(0, end, 4096):
                    stop = min(end, col + 4096)
                    part = self._kernel(se[start:end], so[start:end], se[col:stop], so[col:stop])
                    kernel[start:end, col:stop].add_(part, alpha=weight)
            self.models.append(model)
        kernel.diagonal().add_(0.07)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, targets)
        return self

    @torch.inference_mode()
    def predict(self, X):
        predictions = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            # Keep every reduction and matrix product on the singleton inference path.
            imgs = self._images(np.ascontiguousarray(X[i])[None])
            scores = imgs.new_zeros((1, len(self.classes)))
            for model in self.models:
                even, odd = self._views(imgs, model)
                k = self._kernel(even, odd, model["even"], model["odd"])
                scores.addmm_(k, self.alpha, alpha=model["weight"])
            predictions[i] = self.classes[scores.argmax(1).item()]
        return predictions
