import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min_(1e-8)

    def _images(self, x):
        return torch.as_tensor(x, device=self.device).float().mul_(1.0 / 255.0)

    @staticmethod
    def _windows(x, width, stride):
        v = x.unfold(1, width, stride).unfold(2, width, stride)
        return v.reshape(*v.shape[:3], -1)

    def _local(self, x, kind):
        if kind in (0, 1):
            if kind == 1:
                x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
            u = self._windows(x, 6, 2 if kind == 0 else 1)
            colors = u.reshape(*u.shape[:-1], 3, 36).mean(-1)
            centered = u - u.mean(-1, keepdim=True)
            scale = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt_()
            return torch.cat((centered * scale, 3 * (colors - 0.5),
                              0.6 * scale.log()), -1)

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
        mag = power.gather(-1, idx).sqrt_()
        angle = torch.atan2(dy.gather(-1, idx), dx.gather(-1, idx)) * (8 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        idx = lower.long().remainder_(16)
        hist = x.new_zeros((*x.shape[:-1], 16))
        hist.scatter_add_(-1, idx, mag * (1 - frac))
        hist.scatter_add_(-1, (idx + 1) % 16, mag * frac)
        pixels = torch.cat((hist[..., :8] + hist[..., 8:], hist * 0.5, x), -1)
        cell = 2 if kind == 2 else 3
        size = 32 // cell
        offset = (32 - size * cell) // 2
        pixels = pixels[:, offset:offset + size * cell, offset:offset + size * cell]
        cells = pixels.reshape(-1, size, cell, size, cell, 27).mean((2, 4))
        local = self._windows(cells, 4, 1)
        local = local.reshape(*local.shape[:-1], 27, 16)
        bins = local[..., :24, :].flatten(-2)
        bins = bins * (bins.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        return torch.cat((bins.clamp_max_(4).sqrt_(),
                          2.5 * (local[..., 24:, :].flatten(-2) - 0.5)), -1)

    def _samples(self, x, kind, rng):
        ids = rng.permutation(len(x))[:5500]
        pieces = []
        for start in range(0, len(ids), 64):
            batch = self._images(x[ids[start:start + 64]])
            batch[::2] = batch[::2].flip((2,))
            v = self._local(batch, kind).flatten(1, 2)
            pos = torch.randint(v.shape[1], (len(v), 32), device=self.device,
                                generator=self.gen)
            pieces.append(v.gather(1, pos[..., None].expand(-1, -1, v.shape[-1]))
                          .flatten(0, 1))
        return torch.cat(pieces)

    @staticmethod
    def _gaussian(m, mass, mean, var):
        prior = (mass + 1) / (mass.sum() + len(mass))
        var = var.expand_as(mean)
        inv = var.reciprocal()
        m["mean"] = mean
        m["scale"] = inv.sqrt()
        m["balance"] = prior.rsqrt()
        m["linear"] = (mean * inv).T.contiguous()
        m["quad"] = (-0.5 * inv).T.contiguous()
        m["bias"] = prior.log() - 0.5 * (mean.square() * inv + var.log()).sum(1)

    @staticmethod
    def _posterior(z, m):
        return (z @ m["linear"] + z.square() @ m["quad"] + m["bias"]).softmax(-1)

    def _learn(self, samples, dictionary):
        center = samples.mean(0)
        samples.sub_(center)
        vals, vecs = torch.linalg.eigh(samples.T @ samples / len(samples))
        d = 64 if dictionary else 32
        vals = vals[-d:].clamp_min(0)
        proj = (vecs[:, -d:] * (vals + 0.025 * vals.mean() + 1e-5).rsqrt()).contiguous()
        m = {"projection": proj, "shift": center @ proj}
        z = samples @ proj
        if dictionary:
            z = self._unit(z)
        k = min(len(z), 1536 if dictionary else 64)
        initial = torch.randperm(len(z), generator=self.gen, device=self.device)[:k]
        means = z[initial]
        for _ in range(16 if dictionary else 10):
            counts = z.new_zeros(k)
            sums = torch.zeros_like(means)
            penalty = None if dictionary else 0.5 * means.square().sum(1)
            for batch in z.split(4096):
                sim = batch @ means.T
                if penalty is not None:
                    sim.sub_(penalty)
                near = sim.argmax(1)
                sums.index_add_(0, near, batch)
                counts.scatter_add_(0, near, torch.ones_like(near, dtype=z.dtype))
            means = torch.where(counts[:, None] > 0,
                                sums / counts.clamp_min(1)[:, None], means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            m["atoms"] = means.T.contiguous()
        else:
            self._gaussian(m, counts, means, z.var(0, unbiased=False).clamp_min_(0.04))
            for _ in range(17):
                mass = z.new_zeros(k)
                first = torch.zeros_like(means)
                second = torch.zeros_like(means)
                for batch in z.split(8192):
                    q = self._posterior(batch, m)
                    mass += q.sum(0)
                    first.addmm_(q.T, batch)
                    second.addmm_(q.T, batch.square())
                denom = mass.clamp_min(1e-6)[:, None]
                means = first / denom
                self._gaussian(m, mass, means, (second / denom - means.square()).clamp_min_(0.045))
        return m

    def _regions(self, size, dictionary):
        t = (torch.arange(size, device=self.device) + 0.5) / size
        pools = [torch.ones((size, size), device=self.device)]
        for n in ((2, 4) if dictionary else (3,)):
            tents = (1 - (n * t[None, :] - torch.arange(n, device=self.device)[:, None]
                          - 0.5).abs() / 1.1).clamp_min(0)
            pools.extend((tents[:, None, :, None] * tents[None, :, None, :]).flatten(0, 1)
                         .unbind(0))
        weights = torch.stack(pools).flatten(1)
        return weights / weights.sum(-1, keepdim=True)

    def _encode(self, x, m):
        local = self._local(x, m["kind"]).flatten(1, 2)
        z = local @ m["projection"] - m["shift"]
        pool = m["pool"]
        if "atoms" in m:
            sim = self._unit(z) @ m["atoms"]
            cutoff = sim.topk(min(32, sim.shape[-1]), sorted=False).values.amin(-1, keepdim=True)
            activation = (sim - cutoff).clamp_min_(0)
            features = (pool @ activation).clamp_min_(0).sqrt_()
        else:
            q = self._posterior(z, m)
            b, p, k = q.shape
            w = (pool[None, :, None, :] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            d = z.shape[-1]
            moments = (w @ torch.cat((z, z.square()), -1)).reshape(b, len(pool), k, 2 * d)
            first, second = moments.split(d, -1)
            mass = w.sum(-1).reshape(b, len(pool), k, 1)
            residual = first - mass * m["mean"]
            variance = (second - m["mean"] * (first + residual)) * m["scale"].square() - mass
            fv = torch.cat((residual * m["scale"], variance * (1 / math.sqrt(2))), -1)
            fv *= m["balance"][:, None]
            features = (fv.sign() * fv.abs().sqrt()).flatten(2)
        return self._unit(self._unit(features).flatten(1))

    def _views(self, x, m):
        f = self._encode(torch.cat((x, x.flip((2,)))), m)
        a, b = self._unit(f - m["origin"]).chunk(2)
        return ((a + b) * 0.5).half(), ((a - b) * 0.5).half()

    @staticmethod
    def _dot(a, b):
        return torch.mm(a, b.T, out_dtype=torch.float32)

    def _nonlinear(self, even, odd, m):
        a = self._dot(even, m["anchor_e"])
        b2 = self._dot(odd, m["anchor_o"]).square_()
        a2 = a.square()
        return 0.65 * (a2 + b2) + 0.35 * a * (a2 + 3 * b2)

    @staticmethod
    def _solve(matrix, targets):
        block = 2048
        n = len(matrix)
        for i in range(0, n, block):
            j = min(n, i + block)
            diag = torch.linalg.cholesky(matrix[i:j, i:j].contiguous())
            matrix[i:j, i:j] = diag
            if j < n:
                panel = torch.linalg.solve_triangular(
                    diag, matrix[j:, i:j].T.contiguous(), upper=False).T.contiguous()
                matrix[j:, i:j] = panel
                for r in range(j, n, block):
                    s = min(n, r + block)
                    matrix[r:, r:s].addmm_(panel[r-j:], panel[r-j:s-j].T, alpha=-1)
        for i in range(0, n, block):
            j = min(n, i + block)
            sol = torch.linalg.solve_triangular(matrix[i:j, i:j], targets[i:j], upper=False)
            targets[i:j] = sol
            if j < n:
                targets[j:].addmm_(matrix[j:, i:j], sol, alpha=-1)
        for i in reversed(range(0, n, block)):
            j = min(n, i + block)
            sol = torch.linalg.solve_triangular(matrix[i:j, i:j].T, targets[i:j], upper=True)
            targets[i:j] = sol
            if i:
                targets[:i].addmm_(matrix[i:j, :i].T, sol, alpha=-1)
        return targets

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        torch.set_float32_matmul_precision("highest")
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        kernel = torch.zeros((n, n), device=self.device)
        self.models = []
        training = []
        specs = ((0, False, 0.15), (1, False, 0.14), (2, False, 0.22),
                 (3, False, 0.16), (0, True, 0.18), (2, True, 0.15))
        for kind, dictionary, weight in specs:
            m = self._learn(self._samples(X_train, kind, rng), dictionary)
            m["kind"] = kind
            size = (14, 11, 13, 7)[kind]
            m["pool"] = self._regions(size, dictionary)
            center_ids = rng.permutation(n)[:768]
            total = 0
            for ids in np.array_split(center_ids, max(1, math.ceil(len(center_ids) / 32))):
                x = self._images(X_train[ids])
                f = self._encode(torch.cat((x, x.flip((2,)))), m)
                total = total + f.sum(0)
            m["origin"] = total / (2 * len(center_ids))
            ids = rng.permutation(n)[:min(n, 6144)]
            anchor_positions = torch.as_tensor(ids, device=self.device)
            even = torch.empty((n, f.shape[1]), dtype=torch.float16, device=self.device)
            odd = torch.empty_like(even)
            for i in range(0, n, 32):
                even[i:i+32], odd[i:i+32] = self._views(self._images(X_train[i:i+32]), m)
            m["anchor_e"] = even[anchor_positions]
            m["anchor_o"] = odd[anchor_positions]
            landmark = self._nonlinear(m["anchor_e"], m["anchor_o"], m)
            landmark = (landmark + landmark.T) * 0.5
            landmark.diagonal().add_(0.025)
            factor = torch.linalg.cholesky(landmark)
            del landmark
            basis = even.new_empty((n, len(ids)))
            for i in range(0, n, 768):
                cross = self._nonlinear(even[i:i+768], odd[i:i+768], m)
                basis[i:i+768] = torch.linalg.solve_triangular(
                    factor, cross.T.contiguous(), upper=False).T
            del odd
            linear_weight = 0.54 * weight
            nonlinear_weight = 0.46 * weight
            for i in range(0, n, 1024):
                j = min(n, i + 1024)
                for c in range(0, j, 4096):
                    s = min(j, c + 4096)
                    tile = kernel[i:j, c:s]
                    tile.add_(self._dot(even[i:j], even[c:s]), alpha=linear_weight)
                    tile.add_(self._dot(basis[i:j], basis[c:s]), alpha=nonlinear_weight)
            training.append((even.cpu(), basis, factor, linear_weight, nonlinear_weight))
            del even, basis, factor
            self.models.append(m)

        kernel.diagonal().add_(0.085)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.intercept = targets.mean(0)
        alpha = self._solve(kernel, targets.sub_(self.intercept))
        del kernel
        for m, (even, basis, factor, wl, wn) in zip(self.models, training):
            beta = alpha.new_zeros((even.shape[1], alpha.shape[1]))
            for i in range(0, n, 512):
                beta.addmm_(even[i:i+512].to(self.device, dtype=torch.float32).T,
                            alpha[i:i+512], alpha=wl)
            m["beta"] = beta
            coeff = alpha.new_zeros((len(factor), alpha.shape[1]))
            for i in range(0, n, 2048):
                coeff.addmm_(basis[i:i+2048].float().T, alpha[i:i+2048], alpha=wn)
            m["gamma"] = torch.linalg.solve_triangular(factor.T, coeff, upper=True)
        del training
        self._graph = None
        return self

    def _scores(self, x):
        imgs = self._images(x)
        scores = self.intercept.expand(len(imgs), -1).clone()
        for m in self.models:
            even, odd = self._views(imgs, m)
            scores.addmm_(even.float(), m["beta"])
            scores.addmm_(self._nonlinear(even, odd, m), m["gamma"])
        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 1:
            if self._graph is None:
                self._input = torch.as_tensor(X, device=self.device).clone()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    self._scores(self._input)
                torch.cuda.current_stream().wait_stream(stream)
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph):
                    self._result = self._scores(self._input)
            else:
                self._input.copy_(torch.as_tensor(X))
            self._graph.replay()
            return self.classes[self._result.cpu().numpy()]
        if not len(X):
            return self.classes[:0].copy()
        result = [self._scores(X[i:i+32]).cpu().numpy() for i in range(0, len(X), 32)]
        return self.classes[np.concatenate(result)]
