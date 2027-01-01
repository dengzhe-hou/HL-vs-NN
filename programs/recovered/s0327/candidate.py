import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(dim=-1, keepdim=True).clamp_min(1e-12).rsqrt()

    def _images(self, x):
        if isinstance(x, torch.Tensor):
            return x.to(device=self.device, dtype=torch.float32) * (1.0 / 255.0)
        return torch.as_tensor(
            np.ascontiguousarray(x), device=self.device, dtype=torch.float32
        ) * (1.0 / 255.0)

    @staticmethod
    def _windows(x, size, step):
        b = x.shape[0]
        w = x.unfold(1, size, step).unfold(2, size, step)
        return w.reshape(b, w.shape[1] * w.shape[2], -1)

    def _locals(self, x):
        r, g, b = x.unbind(-1)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        color = torch.stack((lum, (r - g) * 0.75, (b - g) * 0.75), -1)

        dx = torch.cat((color[:, :, 1:2] - color[:, :, :1],
                        (color[:, :, 2:] - color[:, :, :-2]) * 0.5,
                        color[:, :, -1:] - color[:, :, -2:-1]), 2)
        dy = torch.cat((color[:, 1:2] - color[:, :1],
                        (color[:, 2:] - color[:, :-2]) * 0.5,
                        color[:, -1:] - color[:, -2:-1]), 1)
        channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        dx = dx.gather(-1, channel)
        dy = dy.gather(-1, channel)
        magnitude = (dx.square() + dy.square()).sqrt()
        angle = torch.atan2(dy, dx) * (8.0 / math.pi)
        base = angle.floor()
        frac = angle - base
        index = base.long().remainder(8)
        hist = x.new_zeros((*x.shape[:3], 8))
        hist.scatter_add_(-1, index, (1.0 - frac) * magnitude)
        hist.scatter_add_(-1, (index + 1).remainder(8), frac * magnitude)

        def raw(im, size, step):
            v = self._windows(im, size, step)
            v = v.reshape(*v.shape[:2], 3, size * size)
            mean = v.mean(-1)
            centered = v - mean.unsqueeze(-1)
            contrast = centered.square().mean((-1, -2)).add(0.001).sqrt()
            shape = centered.flatten(2) / contrast.unsqueeze(-1)
            return torch.cat((shape, mean * 5.0, contrast.unsqueeze(-1) * 8.0), -1)

        small = color.reshape(len(x), 16, 2, 16, 2, 3).mean((2, 4))
        result = [raw(color, 6, 2), raw(small, 6, 1)]
        for cell in (2, 4):
            n = 32 // cell
            hc = hist.reshape(len(x), n, cell, n, cell, 8).mean((2, 4))
            desc = self._windows(hc, 4, 1)
            desc = desc / (desc.sum(-1, keepdim=True) + 0.035)
            desc = (desc + 1e-7).sqrt()
            cc = color.reshape(len(x), n, cell, n, cell, 3).mean((2, 4))
            cv = self._windows(cc, 4, 1).reshape(len(x), desc.shape[1], 3, 4, 4)
            cv = cv.reshape(len(x), desc.shape[1], 3, 2, 2, 2, 2).mean((4, 6))
            result.append(torch.cat((desc, cv.flatten(2) * 0.45), -1))
        return result

    def _fit_local(self, v, positions):
        mean = v.mean(0)
        v = v - mean
        cov = (v.T @ v) / len(v)
        eig, vec = torch.linalg.eigh(cov)
        dims = min(24, v.shape[1])
        eig = eig[-dims:].clamp_min(1e-8)
        proj = vec[:, -dims:] * (eig + eig[-1] * 0.002).rsqrt()
        z = (v @ proj).contiguous()
        k = min(48, len(z))
        mu = z[self.rng.choice(len(z), k, replace=False)].clone()
        for _ in range(14):
            score = z @ mu.T - 0.5 * mu.square().sum(1)
            a = score.argmax(1)
            one = torch.zeros_like(score).scatter_(1, a[:, None], 1.0)
            count = one.sum(0)
            mu = torch.where(count[:, None] > 0,
                             (one.T @ z) / count[:, None].clamp_min(1), mu)
        var = z.var(0, unbiased=False).clamp_min(0.05).expand_as(mu).clone()
        prior = z.new_full((k,), 1.0 / k)
        z2 = z.square()
        for _ in range(22):
            inv = var.reciprocal()
            offset = prior.log() - 0.5 * (var.log() + mu.square() * inv).sum(1)
            logits = z @ (mu * inv).T - 0.5 * (z2 @ inv.T) + offset
            q = logits.softmax(1)
            count = q.sum(0).clamp_min(1e-5)
            mu = (q.T @ z) / count[:, None]
            var = ((q.T @ z2) / count[:, None] - mu.square()).clamp_min(0.035)
            prior = count / count.sum()
        side = math.isqrt(positions)
        c = (torch.arange(side, device=self.device) + 0.5) / side
        y, x = torch.meshgrid(c, c, indexing="ij")
        regions = [torch.ones_like(x)]
        for cy in (0.23, 0.77):
            for cx in (0.23, 0.77):
                regions.append(torch.exp(-((x - cx).square() + (y - cy).square())
                                         / (2 * 0.24 ** 2)))
        pool = torch.stack(regions).reshape(5, positions)
        pool = (pool / pool.sum(1, keepdim=True)).contiguous()
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (var.log() + mu.square() * inv).sum(1)
        return (mean, proj, mu, inv, (mu * inv).T.contiguous(),
                (-0.5 * inv.T).contiguous(), bias, prior.rsqrt(), pool)

    def _encode(self, x):
        parts = []
        for v, model in zip(self._locals(x), self.models):
            mean, proj, mu, inv, linear, quadratic, bias, scale, pool = model
            z = (v - mean) @ proj
            z2 = z.square()
            q = (z @ linear + z2 @ quadratic + bias).softmax(-1)
            b, p, k = q.shape
            w = (pool[None, :, :, None] * q[:, None]).transpose(2, 3)
            w = w.reshape(b, -1, p)
            count = w.sum(-1).reshape(b, 5, k, 1)
            moments = (w @ torch.cat((z, z2), -1)).reshape(b, 5, k, -1)
            m1, m2 = moments.chunk(2, -1)
            first = (m1 - count * mu) * inv.sqrt()
            second = ((m2 - 2 * mu * m1 + count * mu.square()) * inv - count)
            fv = torch.cat((first, second * 0.70710678), -1) * scale[:, None]
            fv = fv.sign() * fv.abs().sqrt()
            parts.append(self._unit(fv.flatten(2)).flatten(1))
        return self._unit(torch.cat(parts, -1))

    def _features(self, x):
        v = self._encode(torch.cat((x, x.flip((2,))), 0))
        a, b = v.chunk(2)
        return self._unit(a + b).to(torch.float16)

    @staticmethod
    def _kernel(dot):
        dot = dot.float()
        return (dot - 1.0).mul_(2.8).exp_().add_(dot, alpha=0.18)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rng = np.random.default_rng(int(seed))
        labels = np.asarray(y_train).reshape(-1)
        self.classes, target = np.unique(labels, return_inverse=True)
        n = len(labels)
        ids = self.rng.permutation(n)[:min(n, 3072)]
        samples = [[], [], [], []]
        positions = []
        for start in range(0, len(ids), 32):
            batch = self._images(X_train[ids[start:start + 32]])
            batch[::2] = batch[::2].flip((2,))
            desc = self._locals(batch)
            positions = [v.shape[1] for v in desc]
            for group, v in zip(samples, desc):
                b, p, d = v.shape
                idx = torch.as_tensor(self.rng.integers(p, size=(b, 30)),
                                      device=self.device)
                group.append(v.gather(1, idx[:, :, None].expand(-1, -1, d)).reshape(-1, d))
        self.models = []
        for group, p in zip(samples, positions):
            self.models.append(self._fit_local(torch.cat(group), p))
            group.clear()
        for start in range(0, n, 32):
            f = self._features(self._images(X_train[start:start + 32]))
            if start == 0:
                self.bank = f.new_empty((n, f.shape[1]))
            self.bank[start:start + len(f)] = f

        gram = torch.empty((n, n), device=self.device)
        for start in range(0, n, 384):
            stop = min(start + 384, n)
            gram[start:stop] = self._kernel(self.bank[start:stop] @ self.bank.T)
        gram.diagonal().add_(0.18)
        y = torch.zeros((n, len(self.classes)), device=self.device)
        y.scatter_(1, torch.as_tensor(target, device=self.device)[:, None], 1.0)
        self.base = y.mean(0)
        y -= self.base

        # Factor panels in place to keep peak storage close to one kernel matrix.
        block = 1536
        for s in range(0, n, block):
            t = min(n, s + block)
            diag = torch.linalg.cholesky(gram[s:t, s:t].contiguous())
            gram[s:t, s:t] = diag
            if t < n:
                panel = torch.linalg.solve_triangular(
                    diag, gram[t:, s:t].T.contiguous(), upper=False
                ).T.contiguous()
                gram[t:, s:t] = panel
                for i in range(t, n, block):
                    j = min(n, i + block)
                    gram[i:j, t:j].addmm_(panel[i-t:j-t], panel[:j-t].T,
                                          beta=1.0, alpha=-1.0)
        for s in range(0, n, block):
            t = min(n, s + block)
            y[s:t] = torch.linalg.solve_triangular(
                gram[s:t, s:t].contiguous(), y[s:t], upper=False)
            if t < n:
                y[t:].addmm_(gram[t:, s:t], y[s:t], alpha=-1.0)
        for s in reversed(range(0, n, block)):
            t = min(n, s + block)
            y[s:t] = torch.linalg.solve_triangular(
                gram[s:t, s:t].T.contiguous(), y[s:t], upper=True)
            if s:
                y[:s].addmm_(gram[s:t, :s].T, y[s:t], alpha=-1.0)
        self.alpha = y.contiguous()
        del gram
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        predictions = []
        for start in range(0, len(X), 32):
            f = self._features(self._images(X[start:start + 32]))
            k = self._kernel(f @ self.bank.T)
            predictions.append((k @ self.alpha + self.base).argmax(1))
        return self.classes[torch.cat(predictions).cpu().numpy()]
