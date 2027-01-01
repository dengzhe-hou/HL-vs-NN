import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min_(1e-8)

    def _images(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).float().mul_(1 / 255)

    @staticmethod
    def _windows(x, width, stride):
        u = x.unfold(1, width, stride).unfold(2, width, stride)
        return u.reshape(*u.shape[:3], -1)

    def _raw(self, x, coarse=False, dense=False):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        u = self._windows(x, 6, 1 if coarse or dense else 2)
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
        channel = mag2.argmax(-1, keepdim=True)
        gx = dx.gather(-1, channel)
        gy = dy.gather(-1, channel)
        mag = mag2.gather(-1, channel).sqrt()
        angle = torch.atan2(gy, gx) * (8 / math.pi)
        lower = angle.floor()
        fraction = angle - lower
        idx = lower.long().remainder_(16)
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_add_(-1, idx, mag * (1 - fraction))
        hist.scatter_add_(-1, (idx + 1) % 16, mag * fraction)
        pixels = torch.cat((hist[..., :8] + hist[..., 8:], hist * 0.5, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        local = self._windows(cells, 4, 1)
        local = local.reshape(*local.shape[:-1], 27, 16)
        grad = local[..., :24, :].flatten(-2)
        grad = grad * (grad.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        color = local[..., 24:, :].flatten(-2)
        return torch.cat((grad.clamp_max_(4).sqrt_(), (color - 0.5) * 2.5), -1)

    @staticmethod
    def _project(x, model):
        return x @ model["projection"] + model["bias"]

    def _parts(self, x):
        local = self._raw(x, dense=True)
        z = self._unit(self._project(local, self.front))
        sim = z @ self.front["atoms"]
        activity = (sim - 0.28).clamp_min_(0)
        b, h, w, c = activity.shape
        cells = activity[:, :h // 2 * 2, :w // 2 * 2].reshape(
            b, h // 2, 2, w // 2, 2, c).mean((2, 4)).sqrt_()
        cells = self._unit(cells)
        return self._windows(cells, 3, 1)

    def _local(self, x, kind):
        if kind == 2:
            return self._hog(x)
        if kind == 3:
            return self._parts(x)
        return self._raw(x, coarse=kind == 1)

    def _samples(self, x, kind, rng):
        indices = rng.choice(len(x), min(len(x), 5000), replace=False)
        records = []
        for start in range(0, len(indices), 40):
            ids = indices[start:start + 40]
            imgs = self._images(x[ids])
            imgs[::2] = imgs[::2].flip((2,))
            local = self._local(imgs, kind).flatten(1, 2)
            pos = torch.randint(local.shape[1], (len(ids), 24 if kind == 3 else 32),
                                generator=self.generator, device=self.device)
            records.append(local.gather(1, pos[..., None].expand(-1, -1, local.shape[-1]))
                           .flatten(0, 1))
        return torch.cat(records)

    @staticmethod
    def _posterior(z, model):
        coeff = model["coeff"]
        return (torch.cat((z, z.square()), -1) @ coeff + model["offset"]).softmax(-1)

    @staticmethod
    def _gaussian(model, prior, mean, var):
        inv = var.reciprocal()
        model["coeff"] = torch.cat((mean * inv, -0.5 * inv), 1).T.contiguous()
        model["offset"] = prior.log() - 0.5 * (mean.square() * inv + var.log()).sum(1)
        model["mean"] = mean
        model["scale"] = inv.sqrt()
        model["balance"] = prior.rsqrt()[:, None]

    def _learn(self, samples, dims, count, dictionary):
        center = samples.mean(0)
        cov = samples.new_zeros((len(center), len(center)))
        for batch in samples.split(8192):
            centered = batch - center
            cov.addmm_(centered.T, centered)
        vals, vectors = torch.linalg.eigh(cov / len(samples))
        vals = vals[-dims:].clamp_min(0)
        proj = (vectors[:, -dims:] * (vals + 0.025 * vals.mean() + 1e-6).rsqrt()).contiguous()
        model = {"projection": proj, "bias": -(center @ proj)}
        z = self._project(samples, model)
        if dictionary:
            z = self._unit(z)
        k = min(count, len(z))
        initial = torch.randperm(len(z), generator=self.generator, device=self.device)[:k]
        means = z[initial]
        for _ in range(18 if dictionary else 10):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            penalty = 0 if dictionary else 0.5 * means.square().sum(1)
            for batch in z.split(8192):
                nearest = (batch @ means.T - penalty).argmax(1)
                sums.index_add_(0, nearest, batch)
                counts.scatter_add_(0, nearest, torch.ones_like(nearest, dtype=z.dtype))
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
        pool = torch.stack(pools).flatten(1)
        return pool / pool.sum(1, keepdim=True)

    def _encode(self, x, model):
        local = self._local(x, model["kind"])
        z = self._project(local.flatten(1, 2), model)
        pool = model["pool"]
        if "atoms" in model:
            sim = self._unit(z) @ model["atoms"]
            threshold = sim.topk(min(24, sim.shape[-1]), sorted=False).values.amin(-1, keepdim=True)
            feat = (pool @ (sim - threshold).clamp_min_(0)).clamp_min_(0).sqrt_()
        else:
            q = self._posterior(z, model)
            b, p, k = q.shape
            weights = pool[None, :, None, :] * q.transpose(1, 2)[:, None]
            weights = weights.reshape(b, -1, p)
            moments = weights @ torch.cat((z, z.square()), -1)
            first, second = moments.reshape(b, len(pool), k, -1).chunk(2, -1)
            mass = weights.sum(-1).reshape(b, len(pool), k, 1)
            residual = first - mass * model["mean"]
            scale = model["scale"]
            variance = (second - model["mean"] * (first + residual)) * scale.square() - mass
            fv = torch.cat((residual * scale, variance * (1 / math.sqrt(2))), -1)
            fv = fv * model["balance"]
            feat = (fv.sign() * fv.abs().sqrt()).flatten(2)
        return self._unit(self._unit(feat).flatten(1))

    def _views(self, x, model):
        both = self._encode(torch.cat((x, x.flip((2,))), 0), model)
        left, right = both.chunk(2, 0)
        return ((left + right) * 0.5).half(), ((left - right) * 0.5).half()

    @staticmethod
    def _kernel(e, o, se, so):
        a = torch.mm(e, se.T, out_dtype=torch.float32)
        b = torch.mm(o, so.T, out_dtype=torch.float32)
        return ((a - 1) * 2.8).exp_() * (b * 2.8).cosh_()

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

    def _infer_one(self, x):
        scores = x.new_zeros((1, len(self.classes)), dtype=torch.float32)
        imgs = x.float().mul_(1 / 255)
        for model in self.models:
            e, o = self._views(imgs, model)
            k = self._kernel(e, o, model["even"], model["odd"])
            scores.addmm_(k, self.alpha, alpha=model["weight"])
        return scores.argmax(1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda")
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.graph = None
        self.models = []
        samples = self._samples(X_train, 0, rng)
        self.front = self._learn(samples, 48, 128, True)
        del samples
        kernel = torch.zeros((n, n), device=self.device)
        specs = ((3, False, 36, 64, 0.26), (0, False, 28, 56, 0.15),
                 (1, False, 28, 56, 0.15), (2, False, 28, 64, 0.26),
                 (0, True, 56, 1024, 0.18))
        for kind, dictionary, dims, count, weight in specs:
            samples = self._samples(X_train, kind, rng)
            model = self._learn(samples, dims, count, dictionary)
            del samples
            model.update(kind=kind, weight=weight)
            probe = self._local(self._images(X_train[:1]), kind)
            model["pool"] = self._regions(probe.shape[1], probe.shape[2], dictionary)
            for i in range(0, n, 32):
                j = min(i + 32, n)
                e, o = self._views(self._images(X_train[i:j]), model)
                if i == 0:
                    model["even"] = e.new_empty((n, e.shape[1]))
                    model["odd"] = o.new_empty((n, o.shape[1]))
                model["even"][i:j] = e
                model["odd"][i:j] = o
            se, so = model["even"], model["odd"]
            for i in range(0, n, 1024):
                j = min(i + 1024, n)
                for c in range(0, j, 4096):
                    d = min(j, c + 4096)
                    kernel[i:j, c:d].add_(self._kernel(se[i:j], so[i:j], se[c:d], so[c:d]),
                                          alpha=weight)
            self.models.append(model)
            torch.cuda.empty_cache()
        kernel.diagonal().add_(0.06)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, targets)
        del kernel
        torch.cuda.empty_cache()
        self.input = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._infer_one(self.input)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self._infer_one(self.input)
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            self.input.copy_(torch.from_numpy(np.ascontiguousarray(X[i:i + 1])))
            self.graph.replay()
            result[i] = self.classes[self.output.item()]
        return result
