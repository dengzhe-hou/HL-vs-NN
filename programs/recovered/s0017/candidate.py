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

    def _raw(self, x, coarse):
        if coarse:
            x = x.reshape(-1, 16, 2, 16, 2, 3).mean((2, 4))
        u = self._windows(x, 6, 1 if coarse else 2)
        centered = u - u.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.0025).rsqrt()
        colors = u.unflatten(-1, (3, 36)).mean(-1)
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
        power = dx.square() + dy.square()
        strongest = power.argmax(-1, keepdim=True)
        mag = power.gather(-1, strongest).sqrt()
        angle = torch.atan2(dy.gather(-1, strongest), dx.gather(-1, strongest)) * (8 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        idx = lower.long().remainder_(16)
        signed = x.new_zeros((*x.shape[:-1], 16))
        signed.scatter_(-1, idx, mag * (1 - frac))
        signed.scatter_(-1, (idx + 1) % 16, mag * frac)
        pixels = torch.cat((signed[..., :8] + signed[..., 8:], signed * 0.5, x), -1)
        cells = pixels.reshape(-1, 16, 2, 16, 2, 27).mean((2, 4))
        local = self._windows(cells, 4, 1).unflatten(-1, (27, 16))
        bins = local[..., :24, :].flatten(-2)
        bins = bins * (bins.square().mean(-1, keepdim=True) + 0.00012).rsqrt()
        colors = local[..., 24:, :].flatten(-2)
        return torch.cat((bins.clamp_max_(4).sqrt_(), (colors - 0.5) * 2.5), -1)

    @staticmethod
    def _pca(data, dims, regularization):
        center = data.mean(0)
        centered = data - center
        cov = centered.T @ centered / len(centered)
        vals, vecs = torch.linalg.eigh(cov)
        vals = vals[-dims:].clamp_min_(0)
        transform = vecs[:, -dims:] * (vals + regularization * vals.mean() + 1e-8).rsqrt()
        return center, transform.contiguous()

    @staticmethod
    def _project(x, model):
        return (x - model["center"]) @ model["projection"]

    def _codes(self, x, model):
        z = self._unit(self._project(x, model))
        sim = z @ model["atoms"]
        threshold = sim.topk(min(24, sim.shape[-1]), sorted=False).values.amin(-1, keepdim=True)
        return (sim - threshold).clamp_min_(0)

    @staticmethod
    def _cells(codes):
        b, h, w, c = codes.shape
        return codes.reshape(b, h // 2, 2, w // 2, 2, c).mean((2, 4)).sqrt_()

    def _context(self, cells):
        projected = (cells - self.cell_center) @ self.cell_projection
        return self._windows(projected, 3, 1)

    def _local(self, images, kind):
        if kind == "hog":
            return self._hog(images)
        if kind in ("cells", "context"):
            codes = self._codes(self._raw(images, False), self.codebook)
            cells = self._cells(codes)
            return cells if kind == "cells" else self._context(cells)
        return self._raw(images, kind == "coarse")

    def _samples(self, x, kind, count, positions):
        ids = self.rng.choice(len(x), min(count, len(x)), replace=False)
        parts = []
        for start in range(0, len(ids), 32):
            images = self._images(x[ids[start:start + 32]])
            images[::2] = images[::2].flip((2,))
            local = self._local(images, kind).flatten(1, 2)
            index = torch.randint(local.shape[1], (len(images), positions),
                                  device=self.device, generator=self.generator)
            selected = local.gather(1, index.unsqueeze(-1).expand(-1, -1, local.shape[-1]))
            parts.append(selected.flatten(0, 1))
        return torch.cat(parts)

    @staticmethod
    def _gaussian(model, prior, means, var):
        inv = var.reciprocal()
        model.update(mu=means, scale=inv.sqrt(), balance=prior.rsqrt(),
                     linear=(means * inv).T.contiguous(),
                     quadratic=(-0.5 * inv).T.contiguous(),
                     offset=prior.log() - 0.5 * (means.square() * inv + var.log()).sum(1))

    @staticmethod
    def _posterior(z, m):
        return (z @ m["linear"] + z.square() @ m["quadratic"] + m["offset"]).softmax(-1)

    def _learn(self, data, dims, components, dictionary):
        center, projection = self._pca(data, dims, 0.025)
        model = dict(center=center, projection=projection)
        z = self._project(data, model)
        if dictionary:
            z = self._unit(z)
        k = min(components, len(z))
        init = torch.randperm(len(z), device=self.device, generator=self.generator)[:k]
        means = z[init]
        for _ in range(20 if dictionary else 10):
            sums = torch.zeros_like(means)
            counts = z.new_zeros(k)
            offset = 0 if dictionary else -0.5 * means.square().sum(1)
            for batch in z.split(8192):
                nearest = (batch @ means.T + offset).argmax(1)
                sums.index_add_(0, nearest, batch)
                counts.scatter_add_(0, nearest, torch.ones_like(nearest, dtype=z.dtype))
            means = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            model["atoms"] = means.T.contiguous()
            return model

        prior = (counts + 1) / (len(z) + k)
        var = z.var(0, unbiased=False).clamp_min_(0.045).expand_as(means)
        self._gaussian(model, prior, means, var)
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
            self._gaussian(model, (mass + 1) / (len(z) + k), means, var)
        return model

    def _pool(self, h, w, grids):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        weights = [torch.ones((h, w), device=self.device)]
        for n in grids:
            for row in range(n):
                wy = (1 - (y * n - row - 0.5).abs() / 1.05).clamp_min_(0)
                for col in range(n):
                    wx = (1 - (x * n - col - 0.5).abs() / 1.05).clamp_min_(0)
                    weights.append(wy[:, None] * wx)
        weights = torch.stack(weights).flatten(1)
        return weights / weights.sum(1, keepdim=True)

    def _encode(self, local, m, codes=None):
        pool = m["pool"]
        if "atoms" in m:
            if codes is None:
                codes = self._codes(local, m)
            features = (pool @ codes.flatten(1, 2)).clamp_min_(0).sqrt_()
        else:
            z = self._project(local.flatten(1, 2), m)
            q = self._posterior(z, m)
            b, p, k = q.shape
            weights = (pool[None, :, None, :] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            moments = weights @ torch.cat((z, z.square()), -1)
            first, second = moments.reshape(b, len(pool), k, -1).chunk(2, -1)
            mass = weights.sum(-1).reshape(b, len(pool), k, 1)
            residual = first - mass * m["mu"]
            variance = (second - m["mu"] * (first + residual)) * m["scale"].square() - mass
            fv = torch.cat((residual * m["scale"], variance * (1 / math.sqrt(2))), -1)
            fv *= m["balance"][:, None]
            features = (fv.sign() * fv.abs().sqrt_()).flatten(2)
        return self._unit(self._unit(features).flatten(1))

    @staticmethod
    def _views(features):
        left, right = features.chunk(2, dim=0)
        return ((left + right) * 0.5).half(), ((left - right) * 0.5).half()

    @staticmethod
    def _kernel(e, o, se, so, bandwidth):
        a = torch.mm(e, se.T, out_dtype=torch.float32)
        b = torch.mm(o, so.T, out_dtype=torch.float32)
        return a.sub_(1).mul_(bandwidth).exp_().mul_(b.mul_(bandwidth).cosh_())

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

    def _score(self, images):
        x = torch.cat((images, images.flip((2,))), 0)
        raw = self._raw(x, False)
        codes = self._codes(raw, self.codebook)
        context = self._context(self._cells(codes))
        scores = images.new_zeros((len(images), len(self.classes)))
        for m in self.models:
            kind = m["kind"]
            if kind == "raw":
                local = raw
            elif kind == "context":
                local = context
            else:
                local = self._local(x, kind)
            feats = self._encode(local, m, codes if m is self.codebook else None)
            e, o = self._views(feats)
            k = self._kernel(e, o, m["even"], m["odd"], m["bandwidth"])
            scores.addmm_(k, self.alpha, alpha=m["weight"])
        return scores.argmax(1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda")
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self.rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        kernel = torch.zeros((n, n), device=self.device)
        specs = (
            ("raw", True, 56, 1024, (2, 4), 0.17, 3.0),
            ("context", False, 40, 64, (2,), 0.23, 2.6),
            ("context", True, 96, 1024, (2, 3), 0.12, 2.8),
            ("hog", False, 28, 64, (3,), 0.23, 2.8),
            ("coarse", False, 28, 64, (3,), 0.12, 2.8),
            ("raw", False, 28, 64, (3,), 0.13, 2.8),
        )
        for kind, dictionary, dims, components, grids, weight, bandwidth in specs:
            if kind == "context" and not dictionary:
                data = self._samples(X_train, "cells", 3600, 20)
                self.cell_center, self.cell_projection = self._pca(data, 80, 0.07)
                del data
            data = self._samples(X_train, kind, 5500, 24 if kind == "context" else 32)
            m = self._learn(data, dims, components, dictionary)
            del data
            m.update(kind=kind, bandwidth=bandwidth, weight=weight)
            if kind == "raw" and dictionary:
                self.codebook = m
            for start in range(0, n, 32):
                end = min(start + 32, n)
                images = self._images(X_train[start:end])
                local = self._local(torch.cat((images, images.flip((2,))), 0), kind)
                if start == 0:
                    m["pool"] = self._pool(local.shape[1], local.shape[2], grids)
                e, o = self._views(self._encode(local, m))
                if start == 0:
                    m["even"] = e.new_empty(n, e.shape[1])
                    m["odd"] = o.new_empty(n, o.shape[1])
                m["even"][start:end] = e
                m["odd"][start:end] = o
            del local, e, o
            se, so = m["even"], m["odd"]
            for start in range(0, n, 1024):
                end = min(start + 1024, n)
                for col in range(0, end, 4096):
                    stop = min(end, col + 4096)
                    part = self._kernel(se[start:end], so[start:end], se[col:stop],
                                        so[col:stop], bandwidth)
                    kernel[start:end, col:stop].add_(part, alpha=weight)
            self.models.append(m)
        kernel.diagonal().add_(0.055)
        targets = kernel.new_zeros(n, len(self.classes))
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, targets)
        del kernel
        torch.cuda.empty_cache()
        self.static_image = torch.zeros((1, 32, 32, 3), device=self.device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._score(self.static_image)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.static_prediction = self._score(self.static_image)
        self.graph.replay()
        torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        if len(X) == 1:
            self.static_image.copy_(torch.as_tensor(np.ascontiguousarray(X)))
            self.static_image.mul_(1 / 255)
            self.graph.replay()
            return self.classes[self.static_prediction.cpu().numpy()]
        indices = []
        for start in range(0, len(X), 32):
            images = self._images(X[start:start + 32])
            indices.append(self._score(images).cpu().numpy())
        return self.classes[np.concatenate(indices)]
