import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _images(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).float().mul_(1 / 255)

    @staticmethod
    def _windows(x, width, stride):
        u = x.unfold(1, width, stride).unfold(2, width, stride)
        return u.reshape(*u.shape[:3], -1)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        u = self._windows(x, 6, 1 if coarse else 2)
        color = u.reshape(*u.shape[:3], 3, 36).mean(-1)
        u = u - u.mean(-1, keepdim=True)
        scale = (u.square().mean(-1, keepdim=True) + 0.0025).rsqrt()
        return torch.cat((u * scale, 2.5 * (color - 0.5), 0.5 * scale.log()), -1)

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
        idx = power.argmax(-1, keepdim=True)
        mag = power.gather(-1, idx).sqrt()
        angle = torch.atan2(dy.gather(-1, idx), dx.gather(-1, idx)) * (8 / math.pi)
        base = angle.floor()
        frac = angle - base
        idx = base.long().remainder_(16)
        hist = x.new_zeros((*x.shape[:3], 16))
        hist.scatter_add_(-1, idx, mag * (1 - frac))
        hist.scatter_add_(-1, (idx + 1) % 16, mag * frac)
        pixels = torch.cat((hist[..., :8] + hist[..., 8:], 0.5 * hist, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        local = self._windows(cells, 4, 1).reshape(-1, 13, 13, 27, 16)
        grad = local[..., :24, :].flatten(-2)
        grad = grad * (grad.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        return torch.cat((grad.clamp_max_(4).sqrt_(), 2.5 * (local[..., 24:, :].flatten(-2) - 0.5)), -1)

    @staticmethod
    def _project(x, m):
        return (x - m["center"]) @ m["proj"]

    @staticmethod
    def _posterior(z, m):
        return (z @ m["linear"] + z.square() @ m["quad"] + m["offset"]).softmax(-1)

    def _local(self, x, kind, cache):
        if kind in cache:
            return cache[kind]
        if kind < 2:
            local = self._raw(x, kind == 1)
        elif kind == 2:
            local = self._hog(x)
        else:
            parts = []
            for base in (0, 2):
                m = self.bases[base]
                z = self._project(self._local(x, base, cache), m)
                q = self._posterior(z, m)
                # The two descriptor grids differ by one position.
                q = q[:, :13, :13]
                pooled = q.unfold(1, 3, 2).unfold(2, 3, 2).mean((-1, -2))
                parts.append(self._windows(pooled.sqrt(), 3, 1))
            local = torch.cat(parts, -1)
        cache[kind] = local
        return local

    def _sample(self, x, kind, rng):
        ids = rng.permutation(len(x))[:5000]
        samples = []
        for start in range(0, len(ids), 32):
            batch = self._images(x[ids[start:start + 32]])
            batch[::2] = batch[::2].flip((2,))
            local = self._local(batch, kind, {}).flatten(1, 2)
            count = min(32, local.shape[1])
            pos = torch.randint(local.shape[1], (len(batch), count), generator=self.gen, device=self.device)
            samples.append(local.gather(1, pos[..., None].expand(-1, -1, local.shape[-1])).flatten(0, 1))
        return torch.cat(samples)

    @staticmethod
    def _set_gmm(m, mass, means, var):
        prior = (mass + 1) / (mass.sum() + len(mass))
        inv = var.reciprocal()
        m.update(mu=means, scale=inv.sqrt(), balance=prior.rsqrt(),
                 linear=(means * inv).T.contiguous(), quad=(-0.5 * inv).T.contiguous(),
                 offset=prior.log() - 0.5 * (means.square() * inv + var.log()).sum(1))

    def _learn(self, x, kind, dictionary):
        center = x.mean(0)
        x.sub_(center)
        vals, vecs = torch.linalg.eigh(x.T @ x / len(x))
        dims = 64 if dictionary else (48 if kind == 3 else 32)
        vals = vals[-dims:].clamp_min_(0)
        proj = (vecs[:, -dims:] * (vals + 0.025 * vals.mean() + 1e-5).rsqrt()).contiguous()
        m = dict(center=center, proj=proj, kind=kind)
        z = x @ proj
        if dictionary:
            z = self._unit(z)
        k = min(len(z), 1536 if dictionary else 80)
        means = z[torch.randperm(len(z), device=self.device, generator=self.gen)[:k]]
        for _ in range(18 if dictionary else 10):
            sums = torch.zeros_like(means)
            mass = z.new_zeros(k)
            for batch in z.split(8192):
                sim = batch @ means.T
                if not dictionary:
                    sim -= 0.5 * means.square().sum(1)
                ids = sim.argmax(1)
                sums.index_add_(0, ids, batch)
                mass.scatter_add_(0, ids, torch.ones_like(ids, dtype=z.dtype))
            means = torch.where(mass[:, None] > 0, sums / mass[:, None].clamp_min(1), means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            m["atoms"] = means.T.contiguous()
            return m
        var = z.var(0, unbiased=False).clamp_min_(0.05).expand_as(means)
        self._set_gmm(m, mass, means, var)
        for _ in range(18):
            mass = z.new_zeros(k)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for batch in z.split(8192):
                q = self._posterior(batch, m)
                mass += q.sum(0)
                first += q.T @ batch
                second += q.T @ batch.square()
            denom = mass[:, None].clamp_min(1e-6)
            means = first / denom
            var = (second / denom - means.square()).clamp_min_(0.045)
            self._set_gmm(m, mass, means, var)
        return m

    def _pool(self, h, w, levels):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        regions = [x.new_ones(h, w)]
        for level in levels:
            for row in range(level):
                wy = (1 - (y * level - row - 0.5).abs() / 1.05).clamp_min(0)
                for col in range(level):
                    wx = (1 - (x * level - col - 0.5).abs() / 1.05).clamp_min(0)
                    regions.append(wy[:, None] * wx)
        pool = torch.stack(regions).flatten(1)
        return pool / pool.sum(1, keepdim=True)

    def _regions(self, x, m, cache):
        z = self._project(self._local(x, m["kind"], cache).flatten(1, 2), m)
        pool = m["pool"]
        if "atoms" in m:
            sim = self._unit(z) @ m["atoms"]
            threshold = sim.topk(min(32, sim.shape[-1])).values[..., -1:]
            return self._unit((pool @ (sim - threshold).clamp_min_(0)).clamp_min_(0).sqrt_())
        q = self._posterior(z, m)
        b, p, k = q.shape
        weights = (pool[None, :, None] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
        moments = weights @ torch.cat((z, z.square()), -1)
        first, second = moments.reshape(b, len(pool), k, -1).chunk(2, -1)
        mass = weights.sum(-1).reshape(b, len(pool), k, 1)
        res = first - mass * m["mu"]
        variance = (second - m["mu"] * (first + res)) * m["scale"].square() - mass
        fv = torch.cat((res * m["scale"], variance * (2 ** -0.5)), -1) * m["balance"][:, None]
        return self._unit((fv.sign() * fv.abs().sqrt()).flatten(2))

    def _compressor(self, x, m, rng):
        # Shared uncentered regional PCA retains common appearance and spatial alignment.
        ids = rng.permutation(len(x))[:2304]
        records = []
        for start in range(0, len(ids), 32):
            batch = self._images(x[ids[start:start + 32]])
            batch[::2] = batch[::2].flip((2,))
            records.append(self._regions(batch, m, {}).flatten(0, 1).half())
        data = torch.cat(records)
        width = min(896 if "atoms" not in m else 768, data.shape[1], len(data))
        # Randomized subspace iteration avoids a full descriptor-space eigensolve.
        rank = min(width + 96, data.shape[1], len(data))
        basis = torch.randn((data.shape[1], rank), device=self.device, generator=self.gen)
        for _ in range(3):
            product = torch.zeros_like(basis)
            for block in data.split(4096):
                v = block.float()
                product.addmm_(v.T, v @ basis)
            basis = torch.linalg.qr(product, mode="reduced")[0]
        cov = basis.new_zeros(rank, rank)
        for block in data.split(4096):
            scores = block.float() @ basis
            cov.addmm_(scores.T, scores)
        vectors = torch.linalg.eigh(cov)[1]
        return (basis @ vectors[:, -width:]).contiguous()

    def _views(self, both, m, cache):
        r = self._regions(both, m, cache)
        feat = self._unit((r @ m["reduce"]).flatten(1))
        a, b = feat.chunk(2, 0)
        return ((a + b) * 0.5).half(), ((a - b) * 0.5).half()

    @staticmethod
    def _kernel(e, o, se, so, gamma):
        a = torch.mm(e, se.T, out_dtype=torch.float32)
        b = torch.mm(o, so.T, out_dtype=torch.float32)
        return ((a - 1) * gamma).exp_() * (b * gamma).cosh_()

    @staticmethod
    def _solve(a, y):
        n = len(a)
        size = 2048
        for i in range(0, n, size):
            j = min(i + size, n)
            diag = torch.linalg.cholesky(a[i:j, i:j].contiguous())
            a[i:j, i:j] = diag
            if j < n:
                panel = torch.linalg.solve_triangular(diag, a[j:, i:j].T.contiguous(), upper=False).T.contiguous()
                a[j:, i:j] = panel
                for r in range(j, n, size):
                    s = min(n, r + size)
                    a[r:, r:s].addmm_(panel[r-j:], panel[r-j:s-j].T, alpha=-1)
        for i in range(0, n, size):
            j = min(n, i + size)
            y[i:j] = torch.linalg.solve_triangular(a[i:j, i:j], y[i:j], upper=False)
            if j < n:
                y[j:].addmm_(a[j:, i:j], y[i:j], alpha=-1)
        for i in reversed(range(0, n, size)):
            j = min(n, i + size)
            y[i:j] = torch.linalg.solve_triangular(a[i:j, i:j].T, y[i:j], upper=True)
            if i:
                y[:i].addmm_(a[i:j, :i].T, y[i:j], alpha=-1)
        return y

    def _decision(self, image):
        x = image.float().mul_(1 / 255)
        both = torch.cat((x, x.flip((2,))), 0)
        cache = {}
        result = x.new_zeros(1, len(self.classes))
        for m in self.models:
            e, o = self._views(both, m, cache)
            kernel = self._kernel(e, o, m["even"], m["odd"], m["gamma"])
            result.addmm_(kernel, self.alpha, alpha=m["weight"])
        return result.argmax(1)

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
        self.bases = {}
        self.graph = None
        kernel = torch.zeros((n, n), device=self.device)
        specs = ((0, False, 0.16, 2.8), (1, False, 0.15, 2.8),
                 (2, False, 0.23, 2.8), (0, True, 0.17, 3.6),
                 (2, True, 0.11, 3.6), (3, False, 0.18, 2.6))
        for kind, dictionary, weight, gamma in specs:
            samples = self._sample(X_train, kind, rng)
            m = self._learn(samples, kind, dictionary)
            del samples
            if not dictionary and kind in (0, 2):
                self.bases[kind] = m
            local = self._local(self._images(X_train[:1]), kind, {})
            levels = (2, 4) if dictionary else ((2,) if kind == 3 else (3,))
            m.update(pool=self._pool(local.shape[1], local.shape[2], levels), weight=weight, gamma=gamma)
            m["reduce"] = self._compressor(X_train, m, rng)
            for i in range(0, n, 32):
                j = min(i + 32, n)
                x = self._images(X_train[i:j])
                e, o = self._views(torch.cat((x, x.flip((2,))), 0), m, {})
                if i == 0:
                    m["even"] = e.new_empty(n, e.shape[1])
                    m["odd"] = o.new_empty(n, o.shape[1])
                m["even"][i:j] = e
                m["odd"][i:j] = o
            se, so = m["even"], m["odd"]
            for i in range(0, n, 768):
                j = min(n, i + 768)
                for c in range(0, j, 4096):
                    d = min(j, c + 4096)
                    kernel[i:j, c:d].add_(self._kernel(se[i:j], so[i:j], se[c:d], so[c:d], gamma), alpha=weight)
            self.models.append(m)
        kernel.diagonal().add_(0.055)
        targets = kernel.new_zeros(n, len(self.classes))
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, targets)
        del kernel
        self.input = torch.as_tensor(np.ascontiguousarray(X_train[:1]), device=self.device).clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._decision(self.input)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self._decision(self.input)
        self.graph.replay()
        torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        indices = np.empty(len(X), dtype=np.int64)
        for i in range(len(X)):
            self.input.copy_(torch.from_numpy(np.ascontiguousarray(X[i:i + 1])), non_blocking=True)
            self.graph.replay()
            indices[i] = self.output.item()
        return self.classes[indices]
