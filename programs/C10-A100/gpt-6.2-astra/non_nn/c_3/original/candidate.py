import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    @staticmethod
    def _windows(x, size, stride):
        w = x.unfold(1, size, stride).unfold(2, size, stride)
        return w.reshape(*w.shape[:3], -1)

    @staticmethod
    def _rgb(x):
        return x.to(torch.float32) * (1.0 / 255.0)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        p = self._windows(x, 6, 1 if coarse else 2)
        color = p.reshape(*p.shape[:3], 3, 36).mean(-1)
        p = p - p.mean(-1, keepdim=True)
        inv = (p.square().mean(-1, keepdim=True) + 0.002).rsqrt_()
        return torch.cat((p * inv, 2.5 * (color - 0.5), 0.5 * inv.log()), -1)

    def _hog(self, x):
        gx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        x[:, :, 2:] - x[:, :, :-2],
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        gy = torch.cat((x[:, 1:2] - x[:, :1],
                        x[:, 2:] - x[:, :-2],
                        x[:, -1:] - x[:, -2:-1]), 1)
        power = gx.square() + gy.square()
        idx = power.argmax(-1, keepdim=True)
        mag = power.gather(-1, idx).sqrt_()
        angle = torch.atan2(gy.gather(-1, idx), gx.gather(-1, idx)) * (8 / math.pi)
        floor = angle.floor()
        frac = angle - floor
        lo = floor.long().remainder_(16)
        h = x.new_zeros((*x.shape[:-1], 16))
        h.scatter_add_(-1, lo, mag * (1 - frac))
        h.scatter_add_(-1, (lo + 1) % 16, mag * frac)
        cells = torch.cat((h[..., :8] + h[..., 8:], h * 0.5, x), -1)
        cells = cells.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        p = self._windows(cells, 4, 1).reshape(len(x), 13, 13, 27, 16)
        grad = p[..., :24, :].flatten(-2)
        grad = grad * (grad.square().mean(-1, keepdim=True) + 0.00012).rsqrt_()
        return torch.cat((grad.clamp_max_(4).sqrt_(), (p[..., 24:, :].flatten(-2) - 0.5) * 2.5), -1)

    @staticmethod
    def _project(x, m):
        return x @ m["proj"] - m["bias"]

    def _codes(self, raw):
        z = self._unit(self._project(raw, self.book))
        sim = z @ self.book["atoms"]
        threshold = sim.topk(24, sorted=False).values.amin(-1, keepdim=True)
        return (sim - threshold).clamp_min_(0)

    def _context(self, raw):
        z = self._unit(self._project(raw, self.book))
        sim = z @ self.book["small"]
        threshold = sim.topk(12, sorted=False).values.amin(-1, keepdim=True)
        a = (sim - threshold).clamp_min_(0)
        cell = a.unfold(1, 3, 1).unfold(2, 3, 1).mean((-1, -2)).sqrt_()
        return torch.cat((cell[:, :-3, :-3], cell[:, :-3, 3:],
                          cell[:, 3:, :-3], cell[:, 3:, 3:]), -1)

    def _local(self, x, kind):
        if kind == "hog":
            return self._hog(x)
        raw = self._raw(x, kind == "coarse")
        return self._context(raw) if kind == "context" else raw

    def _sample(self, x, kind, rng):
        ids = rng.permutation(len(x))[:4096]
        values = []
        for start in range(0, len(ids), 32):
            block = self._rgb(x[ids[start:start + 32].tolist()])
            block[::2] = block[::2].flip((2,))
            desc = self._local(block, kind).flatten(1, 2)
            pos = torch.randint(desc.shape[1], (len(block), 24), device=x.device,
                                generator=self.gen)
            values.append(desc.gather(1, pos[..., None].expand(-1, -1, desc.shape[-1])).flatten(0, 1))
        return torch.cat(values)

    def _pca(self, x, dims):
        center = x.mean(0)
        x = x - center
        cov = x.T @ x / len(x)
        vals, vecs = torch.linalg.eigh(cov)
        vals = vals[-dims:].clamp_min(0)
        proj = (vecs[:, -dims:] * (vals + 0.025 * vals.mean() + 1e-7).rsqrt()).contiguous()
        return {"proj": proj, "bias": center @ proj}, x @ proj

    def _centers(self, z, k, spherical):
        k = min(k, len(z))
        idx = torch.randperm(len(z), device=z.device, generator=self.gen)[:k]
        centers = z[idx]
        for _ in range(17 if spherical else 9):
            sums = torch.zeros_like(centers)
            counts = z.new_zeros(k)
            bias = 0 if spherical else -0.5 * centers.square().sum(1)
            for rows in z.split(8192):
                group = (rows @ centers.T + bias).argmax(1)
                sums.index_add_(0, group, rows)
                counts.index_add_(0, group, torch.ones_like(group, dtype=z.dtype))
            centers = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], centers)
            if spherical:
                centers = self._unit(centers)
        return centers, counts

    @staticmethod
    def _set_gmm(m, mu, var, priors):
        inv = var.reciprocal()
        m["mu"] = mu
        m["invstd"] = inv.sqrt()
        m["balance"] = priors.rsqrt()[:, None]
        m["linear"] = (mu * inv).T.contiguous()
        m["quad"] = (-0.5 * inv).T.contiguous()
        m["offset"] = priors.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)

    @staticmethod
    def _responsibility(z, m):
        return (z @ m["linear"] + z.square() @ m["quad"] + m["offset"]).softmax(-1)

    def _learn(self, samples, kind):
        dictionary = kind == "dictionary"
        dims = 56 if dictionary else (48 if kind == "context" else 32)
        m, z = self._pca(samples, dims)
        m["kind"] = kind
        if dictionary:
            z = self._unit(z)
            centers, _ = self._centers(z, 1024, True)
            m["atoms"] = centers.T.contiguous()
            small, _ = self._centers(z, 192, True)
            m["small"] = small.T.contiguous()
            return m
        mu, counts = self._centers(z, 64 if kind != "coarse" else 48, False)
        var = z.var(0, unbiased=False).clamp_min(0.045).expand_as(mu)
        for iteration in range(17):
            priors = (counts + 1) / (counts.sum() + len(mu))
            self._set_gmm(m, mu, var, priors)
            if iteration == 16:
                break
            counts = torch.zeros_like(counts)
            first = torch.zeros_like(mu)
            second = torch.zeros_like(mu)
            for rows in z.split(8192):
                q = self._responsibility(rows, m)
                counts += q.sum(0)
                first += q.T @ rows
                second += q.T @ rows.square()
            den = counts.clamp_min(1e-5)[:, None]
            mu = first / den
            var = (second / den - mu.square()).clamp_min_(0.045)
        return m

    def _pool(self, h, w, kind):
        ys = (torch.arange(h, device=self.device) + 0.5) / h
        xs = (torch.arange(w, device=self.device) + 0.5) / w
        pools = [torch.ones((h, w), device=self.device)]
        grids = (2, 4) if kind == "dictionary" else ((2,) if kind == "context" else (3,))
        for n in grids:
            for i in range(n):
                wy = (1 - (ys * n - i - 0.5).abs()).clamp_min_(0)
                for j in range(n):
                    wx = (1 - (xs * n - j - 0.5).abs()).clamp_min_(0)
                    pools.append(wy[:, None] * wx)
        weights = torch.stack(pools).flatten(1)
        return weights / weights.sum(1, keepdim=True)

    def _encode(self, x, m):
        kind = m["kind"]
        local = self._local(x, kind).flatten(1, 2)
        pool = m["pool"]
        if kind == "dictionary":
            fv = (pool @ self._codes(local)).clamp_min_(0).sqrt_()
        else:
            z = self._project(local, m)
            q = self._responsibility(z, m)
            b, p, k = q.shape
            weights = (pool[None, :, None] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            mass = weights.sum(-1).reshape(b, len(pool), k, 1)
            moments = weights @ torch.cat((z, z.square()), -1)
            first, second = moments.reshape(b, len(pool), k, -1).chunk(2, -1)
            residual = first - mass * m["mu"]
            variance = (second - m["mu"] * (first + residual)) * m["invstd"].square() - mass
            fv = torch.cat((residual * m["invstd"], variance * (2 ** -0.5)), -1)
            fv = (fv * m["balance"]).flatten(2)
            fv = fv.sign() * fv.abs().sqrt_()
        return self._unit(self._unit(fv).flatten(1))

    def _views(self, imgs, m):
        z = self._encode(torch.cat((imgs, imgs.flip((2,))), 0), m)
        a, b = z.chunk(2, 0)
        return ((a + b) * 0.5).half(), ((a - b) * 0.5).half()

    @staticmethod
    def _kernel(a, b, c, d, gamma):
        even = torch.mm(a, c.T, out_dtype=torch.float32)
        odd = torch.mm(b, d.T, out_dtype=torch.float32)
        return ((even - 1) * gamma).exp_() * (odd * gamma).cosh_()

    @staticmethod
    def _solve(k, y):
        n = len(k)
        block = 2048
        for i in range(0, n, block):
            j = min(n, i + block)
            diag = torch.linalg.cholesky(k[i:j, i:j].contiguous())
            k[i:j, i:j] = diag
            if j < n:
                panel = torch.linalg.solve_triangular(diag, k[j:, i:j].T.contiguous(),
                                                      upper=False).T.contiguous()
                k[j:, i:j] = panel
                for r in range(j, n, block):
                    s = min(n, r + block)
                    k[r:, r:s].addmm_(panel[r-j:], panel[r-j:s-j].T, alpha=-1)
        for i in range(0, n, block):
            j = min(n, i + block)
            sol = torch.linalg.solve_triangular(k[i:j, i:j], y[i:j], upper=False)
            y[i:j] = sol
            if j < n:
                y[j:].addmm_(k[j:, i:j], sol, alpha=-1)
        for i in reversed(range(0, n, block)):
            j = min(n, i + block)
            sol = torch.linalg.solve_triangular(k[i:j, i:j].T, y[i:j], upper=True)
            y[i:j] = sol
            if i:
                y[:i].addmm_(k[i:j, :i].T, sol, alpha=-1)
        return y

    def _classify_one(self, image):
        x = self._rgb(image)
        score = x.new_zeros((1, len(self.classes)))
        for m in self.models:
            a, b = self._views(x, m)
            k = self._kernel(a, b, m["even"], m["odd"], m["gamma"])
            score.addmm_(k, self.alpha, alpha=m["weight"])
        return score.argmax(1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        torch.set_float32_matmul_precision("highest")
        rng = np.random.default_rng(seed)
        self.classes, ids = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        data = torch.as_tensor(X_train, device=self.device)
        n = len(data)
        kernel = torch.zeros((n, n), device=self.device)
        self.models = []
        for kind, weight, gamma in (("dictionary", 0.22, 5.5), ("context", 0.26, 2.6),
                                    ("hog", 0.26, 2.8), ("fine", 0.14, 2.8),
                                    ("coarse", 0.12, 2.8)):
            samples = self._sample(data, kind, rng)
            m = self._learn(samples, kind)
            del samples
            if kind == "dictionary":
                self.book = m
            local = self._local(self._rgb(data[:1]), kind)
            m["pool"] = self._pool(local.shape[1], local.shape[2], kind)
            m["weight"], m["gamma"] = weight, gamma
            for i in range(0, n, 32):
                a, b = self._views(self._rgb(data[i:i + 32]), m)
                if i == 0:
                    m["even"] = a.new_empty((n, a.shape[1]))
                    m["odd"] = b.new_empty((n, b.shape[1]))
                m["even"][i:i + 32] = a
                m["odd"][i:i + 32] = b
            for i in range(0, n, 1024):
                j = min(i + 1024, n)
                for col in range(0, j, 4096):
                    end = min(col + 4096, j)
                    part = self._kernel(m["even"][i:j], m["odd"][i:j],
                                        m["even"][col:end], m["odd"][col:end], gamma)
                    kernel[i:j, col:end].add_(part, alpha=weight)
            self.models.append(m)
        kernel.diagonal().add_(0.055)
        y = kernel.new_zeros((n, len(self.classes)))
        y.scatter_(1, torch.as_tensor(ids, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, y)
        del kernel, data
        torch.cuda.empty_cache()
        self.input = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._classify_one(self.input)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self._classify_one(self.input)
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            self.input.copy_(torch.as_tensor(np.ascontiguousarray(X[i:i + 1])))
            self.graph.replay()
            labels[i] = self.classes[self.output.item()]
        return labels
