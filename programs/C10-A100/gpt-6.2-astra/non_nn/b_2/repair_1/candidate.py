import math
import numpy as np
import torch


class Classifier:
    def _images(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).float().mul_(1 / 255)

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
        colors = u.reshape(*u.shape[:-1], 3, 36).mean(-1)
        return torch.cat((centered * scale, 2.5 * (colors - 0.5), 0.5 * scale.log()), -1)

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
        mag = mag2.gather(-1, best).sqrt()
        angle = torch.atan2(dy.gather(-1, best), dx.gather(-1, best)) * (8 / math.pi)
        lower = angle.floor()
        idx = lower.long().remainder_(16)
        frac = angle - lower
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_add_(-1, idx, mag * (1 - frac))
        hist.scatter_add_(-1, (idx + 1) % 16, mag * frac)
        pix = torch.cat((hist[..., :8] + hist[..., 8:], 0.5 * hist, x), -1)
        cells = pix.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        block = self._windows(cells, 4, 1)
        block = block.reshape(*block.shape[:-1], 27, 16)
        g = block[..., :24, :].flatten(-2)
        g = g * (g.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        return torch.cat((g.clamp_max_(4).sqrt_(), (block[..., 24:, :].flatten(-2) - 0.5) * 2.5), -1)

    def _codes(self, raw, model, compact=False):
        z = self._unit((raw - model["center"]) @ model["projection"])
        atoms = model["atoms"]
        if compact:
            atoms = model["compact"]
        sim = z @ atoms
        count = min(10 if compact else 24, sim.shape[-1])
        cutoff = sim.topk(count, sorted=False).values.amin(-1, keepdim=True)
        return (sim - cutoff).clamp_min_(0)

    def _local(self, x, kind):
        if kind == "hog":
            return self._hog(x)
        raw = self._raw(x, kind == "coarse")
        if kind != "context":
            return raw
        code = self._codes(raw, self.dictionary, True)
        cells = code.unfold(1, 3, 2).unfold(2, 3, 2).mean((-1, -2)).sqrt_()
        return self._windows(cells, 2, 1)

    def _sample(self, images, kind, rng):
        ids = rng.permutation(len(images))[:4096]
        records = []
        for start in range(0, len(ids), 32):
            x = self._images(images[ids[start:start + 32]])
            x[::2] = x[::2].flip((2,))
            local = self._local(x, kind).flatten(1, 2)
            positions = torch.randint(local.shape[1], (len(x), min(local.shape[1], 32)),
                                      device=self.device, generator=self.gen)
            records.append(local.gather(1, positions[..., None].expand(-1, -1, local.shape[-1])).flatten(0, 1))
        return torch.cat(records)

    @staticmethod
    def _gaussians(m, prior, mu, var):
        inv = var.reciprocal()
        m["linear"] = (mu * inv).T.contiguous()
        m["quadratic"] = (-0.5 * inv).T.contiguous()
        m["offset"] = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
        m["mu"] = mu
        m["scale"] = inv.sqrt()
        m["balance"] = prior.rsqrt()

    @staticmethod
    def _posterior(z, m):
        return (z @ m["linear"] + z.square() @ m["quadratic"] + m["offset"]).softmax(-1)

    def _learn(self, samples, kind):
        dictionary = kind == "dictionary"
        center = samples.mean(0)
        samples.sub_(center)
        cov = samples.T @ samples / len(samples)
        vals, vec = torch.linalg.eigh(cov)
        d = 56 if dictionary else (48 if kind == "context" else 28)
        vals = vals[-d:].clamp_min_(0)
        proj = (vec[:, -d:] * (vals + 0.025 * vals.mean() + 1e-6).rsqrt()).contiguous()
        m = dict(center=center, projection=proj, kind=kind)
        z = samples @ proj
        if dictionary:
            z = self._unit(z)
        k = min(1024 if dictionary else 64, len(z))
        initial = torch.randperm(len(z), generator=self.gen, device=self.device)[:k]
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
            m["atoms"] = means.T.contiguous()
            m["compact"] = means[:256].T.contiguous()
            return m
        prior = (counts + 1) / (counts.sum() + k)
        self._gaussians(m, prior, means, z.var(0, unbiased=False).clamp_min_(0.045).expand_as(means))
        for _ in range(18):
            mass = z.new_zeros(k)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for batch in z.split(8192):
                q = self._posterior(batch, m)
                mass += q.sum(0)
                first.addmm_(q.T, batch)
                second.addmm_(q.T, batch.square())
            denom = mass.clamp_min(1e-5)[:, None]
            means = first / denom
            var = (second / denom - means.square()).clamp_min_(0.045)
            self._gaussians(m, (mass + 1) / (mass.sum() + k), means, var)
        return m

    def _pool(self, h, w, kind):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        weights = [torch.ones((h, w), device=self.device)]
        grids = (2, 4) if kind == "dictionary" else ((2,) if kind == "context" else (3,))
        for n in grids:
            for row in range(n):
                wy = (1 - (y * n - row - 0.5).abs() / 1.05).clamp_min_(0)
                for col in range(n):
                    wx = (1 - (x * n - col - 0.5).abs() / 1.05).clamp_min_(0)
                    weights.append(wy[:, None] * wx)
        weights = torch.stack(weights).flatten(1)
        return weights / weights.sum(1, keepdim=True)

    def _views(self, x, m):
        local = self._local(torch.cat((x, x.flip((2,))), 0), m["kind"]).flatten(1, 2)
        pool = m["pool"]
        if m["kind"] == "dictionary":
            features = (pool @ self._codes(local, m)).clamp_min_(0).sqrt_()
        else:
            z = (local - m["center"]) @ m["projection"]
            q = self._posterior(z, m)
            b, p, k = q.shape
            w = (q.transpose(1, 2)[:, None] * pool[None, :, None]).reshape(b, -1, p)
            mass = w.sum(-1).reshape(b, len(pool), k, 1)
            moments = w @ torch.cat((z, z.square()), -1)
            first, second = moments.reshape(b, len(pool), k, -1).chunk(2, -1)
            residual = first - mass * m["mu"]
            variance = (second - m["mu"] * (first + residual)) * m["scale"].square() - mass
            fv = torch.cat((residual * m["scale"], variance * math.sqrt(0.5)), -1)
            fv = fv * m["balance"][:, None]
            features = (fv.sign() * fv.abs().sqrt()).flatten(2)
        left, right = self._unit(self._unit(features).flatten(1)).chunk(2, 0)
        return ((left + right) * 0.5).half(), ((left - right) * 0.5).half()

    @staticmethod
    def _kernel(e, o, se, so):
        a = torch.mm(e, se.T, out_dtype=torch.float32)
        b = torch.mm(o, so.T, out_dtype=torch.float32)
        return a.sub_(1).mul_(2.8).exp_().mul_(b.mul_(2.8).cosh_())

    @staticmethod
    def _solve(kernel, target):
        n = len(kernel)
        block = 2048
        for i in range(0, n, block):
            j = min(i + block, n)
            diag = torch.linalg.cholesky(kernel[i:j, i:j].contiguous())
            kernel[i:j, i:j] = diag
            target[i:j] = torch.linalg.solve_triangular(diag, target[i:j], upper=False)
            if j < n:
                panel = torch.linalg.solve_triangular(diag, kernel[j:, i:j].T.contiguous(),
                                                      upper=False).T.contiguous()
                kernel[j:, i:j] = panel
                target[j:].addmm_(panel, target[i:j], alpha=-1)
                for r in range(j, n, block):
                    s = min(r + block, n)
                    kernel[r:, r:s].addmm_(panel[r-j:], panel[r-j:s-j].T, alpha=-1)
        for i in reversed(range(0, n, block)):
            j = min(i + block, n)
            target[i:j] = torch.linalg.solve_triangular(kernel[i:j, i:j].T, target[i:j], upper=True)
            if i:
                target[:i].addmm_(kernel[i:j, :i].T, target[i:j], alpha=-1)
        return target

    def _score(self, x):
        score = x.new_zeros((len(x), len(self.classes)))
        for m in self.models:
            e, o = self._views(x, m)
            k = self._kernel(e, o, m["even"], m["odd"])
            score.addmm_(k, self.alpha, alpha=m["weight"])
        return score.argmax(1)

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
        kernel = torch.zeros((n, n), device=self.device)
        specs = (("dictionary", 0.18), ("fine", 0.17), ("coarse", 0.15),
                 ("hog", 0.27), ("context", 0.23))
        for kind, weight in specs:
            m = self._learn(self._sample(X_train, kind, rng), kind)
            if kind == "dictionary":
                self.dictionary = m
            probe = self._local(self._images(X_train[:1]), kind)
            m["pool"] = self._pool(probe.shape[1], probe.shape[2], kind)
            m["weight"] = weight
            for i in range(0, n, 48):
                j = min(i + 48, n)
                e, o = self._views(self._images(X_train[i:j]), m)
                if i == 0:
                    m["even"] = e.new_empty(n, e.shape[1])
                    m["odd"] = o.new_empty(n, o.shape[1])
                m["even"][i:j] = e
                m["odd"][i:j] = o
            se, so = m["even"], m["odd"]
            for i in range(0, n, 1024):
                j = min(i + 1024, n)
                for c in range(0, j, 4096):
                    end = min(c + 4096, j)
                    kernel[i:j, c:end].add_(self._kernel(se[i:j], so[i:j], se[c:end], so[c:end]),
                                           alpha=weight)
            self.models.append(m)
        kernel.diagonal().add_(0.055)
        targets = kernel.new_zeros(n, len(self.classes))
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, targets)
        del kernel
        self.input = self._images(X_train[:1])
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._score(self.input)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self._score(self.input)
        return self

    @torch.inference_mode()
    def predict(self, X):
        ids = np.empty(len(X), dtype=np.int64)
        for i in range(len(X)):
            self.input.copy_(self._images(X[i:i + 1]))
            self.graph.replay()
            ids[i] = self.output.item()
        return self.classes[ids]
