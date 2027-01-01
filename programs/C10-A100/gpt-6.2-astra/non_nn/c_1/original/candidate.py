import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    @staticmethod
    def _windows(x, size, stride):
        v = x.unfold(1, size, stride).unfold(2, size, stride)
        return v.reshape(*v.shape[:3], -1)

    @staticmethod
    def _images(x):
        return torch.as_tensor(np.ascontiguousarray(x), device="cuda").float().mul_(1 / 255)

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        v = self._windows(x, 6, 1 if coarse else 2)
        colors = v.unflatten(-1, (3, 36)).mean(-1)
        centered = v - v.mean(-1, keepdim=True)
        norm = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt()
        return torch.cat((centered * norm, 2.5 * (colors - 0.5), 0.5 * norm.log()), -1)

    def _hog(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1], x[:, :, 2:] - x[:, :, :-2],
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1], x[:, 2:] - x[:, :-2],
                        x[:, -1:] - x[:, -2:-1]), 1)
        energy = dx.square() + dy.square()
        best = energy.argmax(-1, keepdim=True)
        mag = energy.gather(-1, best).sqrt()
        angle = torch.atan2(dy.gather(-1, best), dx.gather(-1, best)) * (8 / math.pi)
        base = angle.floor()
        frac = angle - base
        idx = base.long().remainder_(16)
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_(-1, idx, mag * (1 - frac))
        hist.scatter_(-1, (idx + 1) % 16, mag * frac)
        pixels = torch.cat((hist[..., :8] + hist[..., 8:], hist * 0.5, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        blocks = self._windows(cells, 4, 1).unflatten(-1, (27, 16))
        g = blocks[..., :24, :].flatten(-2)
        g = (g * (g.square().mean(-1, keepdim=True) + 0.00012).rsqrt()).clamp_max_(4).sqrt_()
        return torch.cat((g, (blocks[..., 24:, :].flatten(-2) - 0.5) * 2.5), -1)

    def _codes(self, local, model):
        z = self._unit(local @ model["proj"] - model["bias"])
        sim = z @ model["atoms"]
        return (sim - model["threshold"]).clamp_min_(0)

    def _local(self, x, kind):
        if kind == 2:
            return self._hog(x)
        if kind == 3:
            codes = self._codes(self._raw(x, False), self.dictionary)
            pooled = codes.unfold(1, 3, 2).unfold(2, 3, 2).mean((-1, -2))
            return self._windows(pooled.sqrt_(), 2, 1)
        return self._raw(x, kind == 1)

    def _sample(self, x, kind, rng):
        ids = rng.choice(len(x), min(len(x), 4096), replace=False)
        records = []
        for start in range(0, len(ids), 48):
            imgs = self._images(x[ids[start:start + 48]])
            imgs[::2] = imgs[::2].flip((2,))
            local = self._local(imgs, kind).flatten(1, 2)
            pos = torch.randint(local.shape[1], (len(local), 16 if kind == 3 else 32),
                                device="cuda", generator=self.generator)
            records.append(local.gather(1, pos[..., None].expand(-1, -1, local.shape[-1]))
                           .flatten(0, 1))
        return torch.cat(records)

    @staticmethod
    def _params(m, prior, mu, var):
        inv = var.reciprocal()
        m["linear"] = (mu * inv).T.contiguous()
        m["quad"] = (-0.5 * inv).T.contiguous()
        m["offset"] = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
        m["mu"] = mu
        m["scale"] = inv.sqrt()
        m["balance"] = prior.rsqrt()[:, None]

    @staticmethod
    def _posterior(z, m):
        return (z @ m["linear"] + z.square() @ m["quad"] + m["offset"]).softmax(-1)

    def _learn(self, data, kind, dictionary):
        center = data.mean(0)
        data.sub_(center)
        cov = data.T @ data / len(data)
        vals, vecs = torch.linalg.eigh(cov)
        dim = min(64 if dictionary else (48 if kind == 3 else 32), len(vals))
        vals = vals[-dim:].clamp_min(0)
        proj = (vecs[:, -dim:] * (vals + 0.025 * vals.mean() + 1e-6).rsqrt()).contiguous()
        m = {"proj": proj, "bias": center @ proj, "kind": kind}
        z = data @ proj
        if dictionary:
            z = self._unit(z)
        k = min(512 if dictionary else 64, len(z))
        mu = z[torch.randperm(len(z), device="cuda", generator=self.generator)[:k]]
        if dictionary:
            mu = self._unit(mu)
        for _ in range(18 if dictionary else 10):
            sums = torch.zeros_like(mu)
            counts = z.new_zeros(k)
            for v in z.split(8192):
                sim = v @ mu.T
                if not dictionary:
                    sim -= 0.5 * mu.square().sum(1)
                idx = sim.argmax(1)
                sums.index_add_(0, idx, v)
                counts.scatter_add_(0, idx, torch.ones_like(idx, dtype=z.dtype))
            mu = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], mu)
            if dictionary:
                mu = self._unit(mu)
        if dictionary:
            m["atoms"] = mu.T.contiguous()
            sim = z[:8192] @ m["atoms"]
            m["threshold"] = sim.topk(min(16, k), dim=1).values[:, -1].mean() * 0.90
            return m
        var = z.var(0, unbiased=False).clamp_min_(0.05).expand_as(mu)
        self._params(m, (counts + 1) / (counts.sum() + k), mu, var)
        for _ in range(18):
            mass = z.new_zeros(k)
            first = torch.zeros_like(mu)
            second = torch.zeros_like(mu)
            for v in z.split(8192):
                q = self._posterior(v, m)
                mass += q.sum(0)
                first.addmm_(q.T, v)
                second.addmm_(q.T, v.square())
            den = mass.clamp_min(1e-5)[:, None]
            mu = first / den
            var = (second / den - mu.square()).clamp_min_(0.045)
            self._params(m, (mass + 1) / (mass.sum() + k), mu, var)
        return m

    @staticmethod
    def _pool(h, w, grids):
        y = (torch.arange(h, device="cuda") + 0.5) / h
        x = (torch.arange(w, device="cuda") + 0.5) / w
        parts = [torch.ones((h, w), device="cuda")]
        for n in grids:
            yc = torch.arange(n, device="cuda")[:, None] + 0.5
            wy = (1 - (y * n - yc).abs()).clamp_min_(0)
            wx = (1 - (x * n - yc).abs()).clamp_min_(0)
            parts.extend((wy[:, None, :, None] * wx[None, :, None, :]).reshape(-1, h, w))
        p = torch.stack(parts).flatten(1)
        return p / p.sum(1, keepdim=True)

    def _encode(self, x, m):
        local = self._local(x, m["kind"]).flatten(1, 2)
        pool = m["pool"]
        if "atoms" in m:
            f = (pool @ self._codes(local, m)).sqrt_()
        else:
            z = local @ m["proj"] - m["bias"]
            q = self._posterior(z, m)
            b, p, k = q.shape
            w = (pool[None, :, None, :] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            moments = (w @ torch.cat((z, z.square()), -1)).reshape(b, len(pool), k, -1)
            first, second = moments.chunk(2, -1)
            mass = w.sum(-1).reshape(b, len(pool), k, 1)
            residual = first - mass * m["mu"]
            var = (second - m["mu"] * (first + residual)) * m["scale"].square() - mass
            f = torch.cat((residual * m["scale"], var * (2 ** -0.5)), -1) * m["balance"]
            f = (f.sign() * f.abs().sqrt()).flatten(2)
        return self._unit(self._unit(f).flatten(1))

    def _views(self, imgs, m):
        a, b = self._encode(torch.cat((imgs, imgs.flip((2,)))), m).chunk(2)
        return ((a + b) * 0.5).half(), ((a - b) * 0.5).half()

    @staticmethod
    def _dot(x, y):
        return torch.mm(x, y.T, out_dtype=torch.float32)

    def _nonlinear(self, e, o, m):
        a = self._dot(e, m["land_e"]) * 2.8
        b = self._dot(o, m["land_o"]) * 2.8
        return (a.exp() * b.cosh() - 1 - a) * math.exp(-2.8)

    @staticmethod
    def _solve(kernel, targets):
        n = len(kernel)
        block = 1536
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
            targets[i:j] = torch.linalg.solve_triangular(diag, targets[i:j], upper=False)
            if j < n:
                targets[j:].addmm_(panel, targets[i:j], alpha=-1)
        for i in reversed(range(0, n, block)):
            j = min(n, i + block)
            targets[i:j] = torch.linalg.solve_triangular(
                kernel[i:j, i:j].T, targets[i:j], upper=True)
            if i:
                targets[:i].addmm_(kernel[i:j, :i].T, targets[i:j], alpha=-1)
        return targets

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.generator = torch.Generator(device="cuda").manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        kernel = torch.zeros((n, n), device="cuda")
        for kind, dictionary, weight in ((0, True, 0.17), (3, False, 0.27),
                                         (2, False, 0.27), (0, False, 0.16),
                                         (1, False, 0.13)):
            m = self._learn(self._sample(X_train, kind, rng), kind, dictionary)
            if dictionary:
                self.dictionary = m
            probe = self._local(self._images(X_train[:1]), kind)
            grids = (2, 4) if dictionary else ((2,) if kind == 3 else (3,))
            m["pool"] = self._pool(*probe.shape[1:3], grids)
            m["weight"] = weight
            landmarks = torch.randperm(n, device="cuda", generator=self.generator)[:min(n, 4096)]
            le, lo = [], []
            for ids in landmarks.cpu().numpy().reshape(-1).tolist()[::len(landmarks)]:
                pass
            for ids in np.array_split(landmarks.cpu().numpy(), (len(landmarks) + 47) // 48):
                e, o = self._views(self._images(X_train[ids]), m)
                le.append(e)
                lo.append(o)
            m["land_e"], m["land_o"] = torch.cat(le), torch.cat(lo)
            del le, lo
            gram = self._nonlinear(m["land_e"], m["land_o"], m)
            gram = (gram + gram.T) * 0.5
            gram.diagonal().add_(0.002)
            factor = torch.linalg.cholesky(gram)
            del gram
            even = e.new_empty((n, e.shape[1]))
            ny = e.new_empty((n, len(landmarks)))
            for i in range(0, n, 48):
                j = min(i + 48, n)
                e, o = self._views(self._images(X_train[i:j]), m)
                even[i:j] = e
                cross = self._nonlinear(e, o, m)
                ny[i:j] = torch.linalg.solve_triangular(factor, cross.T, upper=False).T
            for i in range(0, n, 768):
                j = min(n, i + 768)
                for r in range(0, j, 3072):
                    s = min(j, r + 3072)
                    part = self._dot(even[i:j], even[r:s]).mul_(0.48)
                    part += self._dot(ny[i:j], ny[r:s])
                    kernel[i:j, r:s].add_(part, alpha=weight)
            m["train"] = (even, ny, factor)
            self.models.append(m)
        kernel.diagonal().add_(0.065)
        targets = torch.zeros((n, len(self.classes)), device="cuda")
        targets.scatter_(1, torch.as_tensor(labels, device="cuda")[:, None], 1)
        self.base = targets.mean(0, keepdim=True)
        alpha = self._solve(kernel, targets.sub_(self.base))
        del kernel
        for m in self.models:
            even, ny, factor = m.pop("train")
            linear = alpha.new_zeros((even.shape[1], alpha.shape[1]))
            beta = alpha.new_zeros((ny.shape[1], alpha.shape[1]))
            for i in range(0, n, 1024):
                linear.addmm_(even[i:i+1024].float().T, alpha[i:i+1024])
                beta.addmm_(ny[i:i+1024].float().T, alpha[i:i+1024])
            m["linear_readout"] = linear * (0.48 * m["weight"])
            m["nonlinear_readout"] = torch.linalg.solve_triangular(
                factor.T, beta, upper=True) * m["weight"]
        del even, ny, factor
        self.input = torch.empty((1, 32, 32, 3), device="cuda", dtype=torch.uint8)
        self.input.zero_()
        self._decision()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self._decision()
        return self

    def _decision(self):
        x = self.input.float() * (1 / 255)
        score = self.base.clone()
        for m in self.models:
            e, o = self._views(x, m)
            score.addmm_(e.float(), m["linear_readout"])
            score.addmm_(self._nonlinear(e, o, m), m["nonlinear_readout"])
        return score.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            self.input.copy_(torch.as_tensor(np.ascontiguousarray(X[i:i+1])))
            self.graph.replay()
            result[i] = self.classes[self.output.item()]
        return result
