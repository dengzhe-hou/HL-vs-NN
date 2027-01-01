import math

import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-16).rsqrt_()

    @staticmethod
    def _windows(x, size, stride):
        u = x.unfold(1, size, stride).unfold(2, size, stride)
        return u.reshape(*u.shape[:3], -1)

    def _images(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).float().mul_(1 / 255)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        u = self._windows(x, 6, 1 if coarse else 2)
        centered = u - u.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt_()
        colors = u.reshape(*u.shape[:-1], 3, 36).mean(-1)
        return torch.cat((centered * scale, 2.5 * (colors - 0.5), 0.5 * scale.log()), -1)

    def _hog(self, x, coarse):
        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        dx[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        dx[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        dy[:, 1:-1] = x[:, 2:] - x[:, :-2]
        dy[:, 0] = x[:, 1] - x[:, 0]
        dy[:, -1] = x[:, -1] - x[:, -2]
        energy = dx.square() + dy.square()
        strength, channel = energy.max(-1, keepdim=True)
        angle = torch.atan2(dy.gather(-1, channel), dx.gather(-1, channel)) * (8 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        idx = lower.long().remainder_(16)
        mag = strength.sqrt_()
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_add_(-1, idx, mag * (1 - frac))
        hist.scatter_add_(-1, (idx + 1) % 16, mag * frac)
        pixels = torch.cat((hist[..., :8] + hist[..., 8:], hist * 0.5, x), -1)
        if coarse:
            cells = pixels.unfold(1, 4, 2).unfold(2, 4, 2).mean((-1, -2))
            local = cells.unfold(1, 7, 1).unfold(2, 7, 1)[..., ::2, ::2]
            local = local.reshape(*local.shape[:3], 27, 16)
        else:
            cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
            local = self._windows(cells, 4, 1).reshape(len(x), 13, 13, 27, 16)
        grad = local[..., :24, :].flatten(-2)
        grad = grad * (grad.square().mean(-1, keepdim=True) + 0.00012).rsqrt_()
        return torch.cat((grad.clamp_max_(4).sqrt_(), (local[..., 24:, :].flatten(-2) - 0.5) * 2.5), -1)

    @staticmethod
    def _project(local, model):
        return local @ model["projection"] - model["bias"]

    def _mid(self, x):
        raw = self._raw(x, False)
        base = self.base
        z = self._unit(self._project(raw, base))
        sim = z @ base["local_atoms"]
        threshold = sim.topk(10, sorted=True).values[..., -1:]
        votes = (sim - threshold).clamp_min_(0)
        cells = votes.unfold(1, 3, 1).unfold(2, 3, 1).mean((-2, -1)).clamp_min_(0).sqrt_()
        cells = self._unit(cells)
        neighborhoods = cells.unfold(1, 4, 1).unfold(2, 4, 1)[..., ::3, ::3]
        return neighborhoods.reshape(*neighborhoods.shape[:3], -1)

    def _local(self, x, kind):
        if kind < 2:
            return self._raw(x, kind == 1)
        if kind < 4:
            return self._hog(x, kind == 3)
        return self._mid(x)

    def _sample(self, x, kind, rng):
        ids = rng.choice(len(x), min(len(x), 4500), replace=False)
        result = []
        for start in range(0, len(ids), 40):
            imgs = self._images(x[ids[start:start + 40]])
            imgs[::2] = imgs[::2].flip((2,))
            desc = self._local(imgs, kind).flatten(1, 2)
            pos = torch.randint(desc.shape[1], (len(imgs), 32), device=self.device,
                                generator=self.generator)
            result.append(desc.gather(1, pos[..., None].expand(-1, -1, desc.shape[-1])).flatten(0, 1))
        return torch.cat(result)

    @staticmethod
    def _gaussians(model, prior, mean, var):
        inv = var.reciprocal()
        model.update(mu=mean, scale=inv.sqrt(), balance=prior.rsqrt(),
                     linear=(mean * inv).T.contiguous(),
                     quadratic=(-0.5 * inv).T.contiguous(),
                     offset=prior.log() - 0.5 * (mean.square() * inv + var.log()).sum(-1))

    @staticmethod
    def _posterior(z, model):
        return (z @ model["linear"] + z.square() @ model["quadratic"] + model["offset"]).softmax(-1)

    def _learn(self, samples, kind, dictionary):
        center = samples.mean(0)
        samples.sub_(center)
        cov = samples.T @ samples / len(samples)
        eigenvalues, basis = torch.linalg.eigh(cov)
        d = min(len(center), 64 if dictionary or kind == 4 else 32)
        vals = eigenvalues[-d:].clamp_min(0)
        projection = (basis[:, -d:] * (vals + 0.025 * vals.mean() + 1e-7).rsqrt()).contiguous()
        model = dict(kind=kind, projection=projection, bias=center @ projection)
        z = samples @ projection
        if dictionary:
            z = self._unit(z)
        k = min(len(z), 1024 if dictionary else 64)
        initial = torch.randperm(len(z), device=self.device, generator=self.generator)[:k]
        means = z[initial]
        for _ in range(18 if dictionary else 10):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            penalty = 0 if dictionary else 0.5 * means.square().sum(-1)
            for batch in z.split(8192):
                nearest = (batch @ means.T - penalty).argmax(1)
                sums.index_add_(0, nearest, batch)
                counts.scatter_add_(0, nearest, torch.ones_like(nearest, dtype=z.dtype))
            means = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            model["atoms"] = means.T.contiguous()
            model["local_atoms"] = means[:256].T.contiguous()
        else:
            prior = (counts + 1) / (len(z) + k)
            var = z.var(0, unbiased=False).clamp_min_(0.045).expand_as(means)
            self._gaussians(model, prior, means, var)
            for _ in range(20):
                mass = z.new_zeros(k)
                first = torch.zeros_like(means)
                second = torch.zeros_like(means)
                for batch in z.split(8192):
                    q = self._posterior(batch, model)
                    mass += q.sum(0)
                    first += q.T @ batch
                    second += q.T @ batch.square()
                denom = mass.clamp_min(1e-6)[:, None]
                means = first / denom
                var = (second / denom - means.square()).clamp_min_(0.045)
                self._gaussians(model, (mass + 1) / (mass.sum() + k), means, var)
        return model

    def _regions(self, h, w, dictionary):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        parts = [x.new_ones(h, w)]
        for n in ((2, 4) if dictionary else (3,)):
            for i in range(n):
                wy = (1 - (y * n - i - 0.5).abs() / 1.05).clamp_min(0)
                for j in range(n):
                    wx = (1 - (x * n - j - 0.5).abs() / 1.05).clamp_min(0)
                    parts.append(wy[:, None] * wx)
        weights = torch.stack(parts).flatten(1)
        return weights / weights.sum(-1, keepdim=True)

    def _encode(self, imgs, model):
        local = self._local(imgs, model["kind"]).flatten(1, 2)
        z = self._project(local, model)
        pool = model["pool"]
        if "atoms" in model:
            sim = self._unit(z) @ model["atoms"]
            cutoff = sim.topk(min(24, sim.shape[-1]), sorted=True).values[..., -1:]
            features = (pool @ (sim - cutoff).clamp_min_(0)).clamp_min_(0).sqrt_()
        else:
            q = self._posterior(z, model)
            b, p, k = q.shape
            weights = (pool[None, :, None] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            mass = weights.sum(-1).reshape(b, len(pool), k, 1)
            moments = weights @ torch.cat((z, z.square()), -1)
            first, second = moments.reshape(b, len(pool), k, -1).chunk(2, -1)
            residual = first - mass * model["mu"]
            variance = (second - model["mu"] * (first + residual)) * model["scale"].square() - mass
            fv = torch.cat((residual * model["scale"], variance * math.sqrt(0.5)), -1)
            fv *= model["balance"][:, None]
            features = (fv.sign() * fv.abs().sqrt()).flatten(2)
        normalized = self._unit(features)
        compressed = normalized.half() @ model["sketch"]
        return self._unit(compressed.float().flatten(1))

    def _views(self, imgs, model):
        both = self._encode(torch.cat((imgs, imgs.flip((2,))), 0), model)
        a, b = both.chunk(2, 0)
        return ((a + b) * 0.5).half(), ((a - b) * 0.5).half()

    @staticmethod
    def _kernel(even, odd, se, so):
        a = torch.mm(even, se.T, out_dtype=torch.float32)
        b = torch.mm(odd, so.T, out_dtype=torch.float32)
        return ((a - 1) * 3).exp_() * (b * 3).cosh_()

    @staticmethod
    def _solve(kernel, targets):
        n = len(kernel)
        block = 2048
        for i in range(0, n, block):
            j = min(i + block, n)
            diag = torch.linalg.cholesky(kernel[i:j, i:j].contiguous())
            kernel[i:j, i:j] = diag
            if j < n:
                panel = torch.linalg.solve_triangular(
                    diag, kernel[j:, i:j].T.contiguous(), upper=False).T.contiguous()
                kernel[j:, i:j] = panel
                targets[i:j] = torch.linalg.solve_triangular(diag, targets[i:j], upper=False)
                targets[j:].addmm_(panel, targets[i:j], alpha=-1)
                for r in range(j, n, block):
                    s = min(r + block, n)
                    kernel[r:, r:s].addmm_(panel[r-j:], panel[r-j:s-j].T, alpha=-1)
            else:
                targets[i:j] = torch.linalg.solve_triangular(diag, targets[i:j], upper=False)
        for i in reversed(range(0, n, block)):
            j = min(i + block, n)
            targets[i:j] = torch.linalg.solve_triangular(kernel[i:j, i:j].T, targets[i:j], upper=True)
            if i:
                targets[:i].addmm_(kernel[i:j, :i].T, targets[i:j], alpha=-1)
        return targets

    def _score(self, imgs):
        scores = imgs.new_zeros((len(imgs), len(self.classes)))
        for model in self.models:
            even, odd = self._views(imgs, model)
            k = self._kernel(even, odd, model["even"], model["odd"])
            scores.addmm_(k, self.alpha, alpha=model["weight"])
        return scores.argmax(-1)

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
        kernel = torch.zeros((n, n), device=self.device)
        specs = ((0, True, 0.18), (0, False, 0.14), (1, False, 0.13),
                 (2, False, 0.21), (3, False, 0.14), (4, False, 0.20))
        for kind, dictionary, weight in specs:
            samples = self._sample(X_train, kind, rng)
            model = self._learn(samples, kind, dictionary)
            del samples
            if dictionary:
                self.base = model
            model["weight"] = weight
            probe = self._local(self._images(X_train[:1]), kind)
            pool = self._regions(probe.shape[1], probe.shape[2], dictionary)
            model["pool"] = pool
            width = model["atoms"].shape[1] if dictionary else 2 * model["mu"].numel()
            out = min(width, 512 if dictionary else 1280)
            sketch = torch.randn(width, out, device=self.device, generator=self.generator)
            model["sketch"] = (sketch * (out ** -0.5)).half()
            shape = (n, len(pool) * out)
            model["even"] = torch.empty(shape, dtype=torch.float16, device=self.device)
            model["odd"] = torch.empty_like(model["even"])
            for i in range(0, n, 48):
                j = min(i + 48, n)
                even, odd = self._views(self._images(X_train[i:j]), model)
                model["even"][i:j] = even
                model["odd"][i:j] = odd
            se, so = model["even"], model["odd"]
            for i in range(0, n, 1024):
                j = min(i + 1024, n)
                for c in range(0, j, 4096):
                    d = min(c + 4096, j)
                    value = self._kernel(se[i:j], so[i:j], se[c:d], so[c:d])
                    kernel[i:j, c:d].add_(value, alpha=weight)
            self.models.append(model)
        kernel.diagonal().add_(0.055)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, targets)
        del kernel
        self.buffer = self._images(X_train[:1])
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                self._score(self.buffer)
        torch.cuda.current_stream().wait_stream(warm)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.result = self._score(self.buffer)
        return self

    @torch.inference_mode()
    def predict(self, X):
        indices = np.empty(len(X), dtype=np.int64)
        for i in range(len(X)):
            self.buffer.copy_(self._images(X[i:i + 1]))
            self.graph.replay()
            indices[i] = self.result.item()
        return self.classes[indices]
