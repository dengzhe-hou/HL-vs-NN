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
        windows = x.unfold(1, width, step).unfold(2, width, step)
        return windows.reshape(*windows.shape[:3], -1)

    def _patches(self, x, width, step):
        patches = self._windows(x, width, step)
        centered = patches - patches.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt()
        colors = patches.reshape(*patches.shape[:-1], 3, width * width).mean(-1)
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
        angle = torch.atan2(dy.gather(-1, best), dx.gather(-1, best)) * (8 / math.pi)
        lower = angle.floor()
        fraction = angle - lower
        idx = lower.long().remainder_(16)
        magnitude = mag2.gather(-1, best).sqrt_()
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_add_(-1, idx, magnitude * (1 - fraction))
        hist.scatter_add_(-1, (idx + 1) % 16, magnitude * fraction)
        pixels = torch.cat((hist[..., :8] + hist[..., 8:], 0.5 * hist, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        local = self._windows(cells, 4, 1)
        local = local.reshape(*local.shape[:-1], 27, 16)
        bins = local[..., :24, :].flatten(-2)
        bins = bins * (bins.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        return torch.cat((bins.clamp_max_(4).sqrt_(),
                          (local[..., 24:, :].flatten(-2) - 0.5) * 2.5), -1)

    def _local(self, x, kind):
        if kind == 0:
            return self._patches(x, 6, 2)
        if kind == 1:
            return self._patches(x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4)), 6, 1)
        if kind == 2:
            return self._hog(x)
        patches = self._patches(x, 5, 1)
        if kind == 3:
            return patches
        z = self._unit(self._project(patches, self.front))
        responses = ((z @ self.front["atoms"] - 1) * 5.0).exp_()
        cells = responses.reshape(len(x), 14, 2, 14, 2, -1).mean((2, 4))
        cells = cells * (cells.square().mean(-1, keepdim=True) + 0.0003).rsqrt()
        return self._windows(cells, 4, 1)

    def _sample(self, x, kind, rng):
        count = min(len(x), 3600 if kind == 4 else 4800)
        per_image = 20 if kind == 4 else 32
        ids = rng.choice(len(x), count, replace=False)
        records = []
        batch_size = 24 if kind == 4 else 64
        for start in range(0, count, batch_size):
            images = self._images(x[ids[start:start + batch_size]])
            images[::2] = images[::2].flip((2,))
            local = self._local(images, kind).flatten(1, 2)
            positions = torch.randint(local.shape[1], (len(images), per_image),
                                      generator=self.generator, device=self.device)
            records.append(local.gather(1, positions[..., None].expand(
                -1, -1, local.shape[-1])).flatten(0, 1))
        return torch.cat(records)

    @staticmethod
    def _project(values, model):
        return values @ model["projection"] - model["shift"]

    @staticmethod
    def _posterior(z, model):
        return (z @ model["linear"] + z.square() @ model["quadratic"]
                + model["offset"]).softmax(-1)

    @staticmethod
    def _gaussian(model, prior, mean, variance):
        inv = variance.reciprocal()
        model["linear"] = (mean * inv).T.contiguous()
        model["quadratic"] = (-0.5 * inv).T.contiguous()
        model["offset"] = prior.log() - 0.5 * (mean.square() * inv + variance.log()).sum(1)
        model["mu"] = mean
        model["scale"] = inv.sqrt()
        model["balance"] = prior.rsqrt()

    def _learn(self, samples, dims, size, dictionary):
        center = samples.mean(0)
        samples.sub_(center)
        covariance = samples.T @ samples / len(samples)
        values, vectors = torch.linalg.eigh(covariance)
        values = values[-dims:].clamp_min_(0)
        projection = (vectors[:, -dims:] *
                      (values + 0.025 * values.mean() + 1e-5).rsqrt()).contiguous()
        model = {"projection": projection, "shift": center @ projection}
        z = samples @ projection
        if dictionary:
            z = self._unit(z)
        size = min(size, len(z))
        initial = torch.randperm(len(z), generator=self.generator, device=self.device)[:size]
        means = z[initial].clone()
        for _ in range(18 if dictionary else 10):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(size)
            penalty = 0 if dictionary else 0.5 * means.square().sum(1)
            for batch in z.split(8192):
                labels = (batch @ means.T - penalty).argmax(1)
                sums.index_add_(0, labels, batch)
                counts.scatter_add_(0, labels, torch.ones_like(labels, dtype=z.dtype))
            means = torch.where(counts[:, None] > 0,
                                sums / counts.clamp_min(1)[:, None], means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            model["atoms"] = means.T.contiguous()
            return model
        prior = (counts + 1) / (counts.sum() + size)
        variance = z.var(0, unbiased=False).clamp_min_(0.045).expand_as(means)
        self._gaussian(model, prior, means, variance)
        for _ in range(18):
            mass = z.new_zeros(size)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for batch in z.split(8192):
                q = self._posterior(batch, model)
                mass += q.sum(0)
                first.addmm_(q.T, batch)
                second.addmm_(q.T, batch.square())
            denominator = mass.clamp_min(1e-5)[:, None]
            means = first / denominator
            variance = (second / denominator - means.square()).clamp_min_(0.045)
            self._gaussian(model, (mass + 1) / (mass.sum() + size), means, variance)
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

    def _encode(self, local, model):
        z = self._project(local.flatten(1, 2), model)
        pool = model["pool"]
        if "atoms" in model:
            similarity = self._unit(z) @ model["atoms"]
            threshold = similarity.topk(min(24, similarity.shape[-1]), sorted=False).values.amin(
                -1, keepdim=True)
            features = (pool @ (similarity - threshold).clamp_min_(0)).clamp_min_(0).sqrt_()
        else:
            q = self._posterior(z, model)
            b, p, k = q.shape
            weights = (pool[None, :, None, :] *
                       q.transpose(1, 2)[:, None, :, :]).reshape(b, -1, p)
            d = z.shape[-1]
            moments = weights @ torch.cat((z, z.square()), dim=-1)
            first, second = moments.reshape(b, len(pool), k, 2 * d).split(d, -1)
            mass = weights.sum(-1).reshape(b, len(pool), k, 1)
            residual = first - mass * model["mu"]
            variance = ((second - model["mu"] * (first + residual))
                        * model["scale"].square() - mass)
            fv = torch.cat((residual * model["scale"], variance * (1 / math.sqrt(2))), -1)
            fv *= model["balance"][:, None]
            features = (fv.sign() * fv.abs().sqrt()).flatten(2)
        return self._unit(self._unit(features).flatten(1))

    def _views(self, local, model):
        left, right = self._encode(local, model).chunk(2, dim=0)
        return ((left + right) * 0.5).half(), ((left - right) * 0.5).half()

    @staticmethod
    def _kernel(even, odd, se, so):
        a = torch.mm(even, se.T, out_dtype=torch.float32)
        b = torch.mm(odd, so.T, out_dtype=torch.float32)
        return a.sub_(1).mul_(2.8).exp_().mul_(b.mul_(2.8).cosh_())

    @staticmethod
    def _solve(kernel, targets):
        block = 2048
        n = len(kernel)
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
        n = len(labels)
        self.groups = {}
        self.front = self._learn(self._sample(X_train, 3, rng), 48, 128, True)
        kernel = torch.zeros((n, n), device=self.device)
        specifications = ((4, True, 96, 1536, 0.32),
                          (0, False, 28, 64, 0.15),
                          (0, True, 56, 1024, 0.17),
                          (1, False, 28, 64, 0.14),
                          (2, False, 28, 64, 0.22))
        for kind, dictionary, dims, size, weight in specifications:
            model = self._learn(self._sample(X_train, kind, rng), dims, size, dictionary)
            model["weight"] = weight
            batch_size = 24 if kind == 4 else 48
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                imgs = self._images(X_train[start:end])
                local = self._local(torch.cat((imgs, imgs.flip((2,)))), kind)
                if start == 0:
                    model["pool"] = self._regions(local.shape[1], local.shape[2], dictionary)
                even, odd = self._views(local, model)
                if start == 0:
                    model["even"] = even.new_empty((n, even.shape[1]))
                    model["odd"] = odd.new_empty((n, odd.shape[1]))
                model["even"][start:end] = even
                model["odd"][start:end] = odd
                del local, even, odd
            se, so = model["even"], model["odd"]
            for start in range(0, n, 1024):
                end = min(n, start + 1024)
                for col in range(0, end, 4096):
                    stop = min(end, col + 4096)
                    part = self._kernel(se[start:end], so[start:end], se[col:stop], so[col:stop])
                    kernel[start:end, col:stop].add_(part, alpha=weight)
            self.groups.setdefault(kind, []).append(model)
        kernel.diagonal().add_(0.06)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, targets)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        results = []
        for start in range(0, len(X), 24):
            images = self._images(X[start:start + 24])
            paired = torch.cat((images, images.flip((2,))))
            scores = images.new_zeros((len(images), len(self.classes)))
            for kind, models in self.groups.items():
                local = self._local(paired, kind)
                for model in models:
                    even, odd = self._views(local, model)
                    k = self._kernel(even, odd, model["even"], model["odd"])
                    scores.addmm_(k, self.alpha, alpha=model["weight"])
            results.append(scores.argmax(1))
        return self.classes[torch.cat(results).cpu().numpy()]
