import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = []
        self.spatial = {}

    def _images(self, x):
        return torch.as_tensor(
            np.ascontiguousarray(x), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    @staticmethod
    def _windows(x, size, step):
        w = x.unfold(2, size, step).unfold(3, size, step)
        return w.permute(0, 2, 3, 1, 4, 5).flatten(3)

    @staticmethod
    def _pool(x, size, step):
        return torch.ops.aten.avg_pool2d.default(
            x, [size, size], [step, step], [0, 0], False, True
        )

    def _local(self, rgb, route):
        if route < 2:
            x = rgb if route == 0 else self._pool(rgb, 2, 1)
            if route == 1:
                x = x[:, :, ::2, ::2]
            size = 6
            w = self._windows(x, size, 2 if route == 0 else 1)
            w = w.unflatten(-1, (3, size * size))
            color = w.mean(-1)
            detail = w - color.unsqueeze(-1)
            scale = (detail.square().mean((-1, -2)) + 0.0016).sqrt()
            return torch.cat(
                (detail.flatten(-2) / scale.unsqueeze(-1),
                 (color - 0.45) * 5.0, scale.unsqueeze(-1) * 6.0), -1
            )

        ix = self.prev_index
        jx = self.next_index
        dx = rgb.index_select(3, jx) - rgb.index_select(3, ix)
        dy = rgb.index_select(2, jx) - rgb.index_select(2, ix)
        strength = dx.square() + dy.square()
        ch = strength.argmax(1, keepdim=True)
        dx = dx.gather(1, ch)
        dy = dy.gather(1, ch)
        angle = torch.atan2(dy, dx) * (8.0 / math.pi)
        lower = angle.floor()
        frac = angle - lower
        mag = (dx.square() + dy.square()).sqrt()
        hist = rgb.new_zeros((len(rgb), 8, 32, 32))
        idx = lower.long()
        hist.scatter_add_(1, idx.remainder(8), mag * (1.0 - frac))
        hist.scatter_add_(1, (idx + 1).remainder(8), mag * frac)
        cell = self._pool(torch.cat((hist, rgb), 1), 4, 2)
        w = self._windows(cell, 4, 1).unflatten(-1, (11, 16))
        h = w[..., :8, :].flatten(-2)
        h = (h / (h.mean(-1, keepdim=True) + 0.007)).clamp_max(6).sqrt()
        c = w[..., 8:, :]
        cm = c.mean(-1, keepdim=True)
        return torch.cat((h, ((c - cm) * 5).flatten(-2),
                          (cm.squeeze(-1) - 0.45) * 4), -1)

    def _learn(self, x, route, rng):
        take = rng.choice(len(x), min(len(x), 2200), replace=False)
        samples = []
        for ids in np.array_split(take, max(1, math.ceil(len(take) / 48))):
            v = self._local(self._images(x[ids]), route).flatten(1, 2)
            ids2 = rng.integers(v.shape[1], size=(len(ids), 64))
            rows = torch.arange(len(ids), device=self.device)[:, None]
            samples.append(v[rows, torch.as_tensor(ids2, device=self.device)].flatten(0, 1))
        raw = torch.cat(samples)
        mu = raw.mean(0)
        raw.sub_(mu)
        eig, vec = torch.linalg.eigh(raw.T @ raw / len(raw))
        dims = 24
        eig = eig[-dims:].clamp_min(1e-6)
        proj = vec[:, -dims:] * eig.rsqrt()
        z = raw @ proj
        k = min(48, len(z))
        centers = z[torch.as_tensor(rng.choice(len(z), k, replace=False),
                                    device=self.device)].clone()
        for _ in range(12):
            assignment = (2 * (z @ centers.T) - centers.square().sum(1)).argmax(1)
            q = (assignment[:, None] == torch.arange(k, device=self.device)).float()
            count = q.sum(0)
            centers = torch.where(count[:, None] > 0,
                                  (q.T @ z) / count[:, None].clamp_min(1), centers)
        sq = z.square()
        var = torch.ones_like(centers)
        prior = z.new_full((k,), 1 / k)
        for _ in range(18):
            inv = var.reciprocal()
            bias = prior.log() - 0.5 * (var.log() + centers.square() * inv).sum(1)
            logits = z @ (centers * inv).T - 0.5 * (sq @ inv.T) + bias
            q = logits.softmax(1)
            count = q.sum(0).clamp_min(1e-4)
            centers = (q.T @ z) / count[:, None]
            var = ((q.T @ sq) / count[:, None] - centers.square()).clamp_min(0.07)
            prior = (count / count.sum()).clamp_min(1e-7)
        inv = var.reciprocal()
        return (mu, proj, centers, var, prior, (centers * inv).T.contiguous(),
                (-0.5 * inv.T).contiguous(),
                prior.log() - 0.5 * (var.log() + centers.square() * inv).sum(1),
                inv.sqrt(), prior.rsqrt())

    def _regions(self, h, w):
        key = (h, w)
        if key not in self.spatial:
            y = (torch.arange(h, device=self.device) + 0.5) / h
            x = (torch.arange(w, device=self.device) + 0.5) / w
            axes = torch.tensor([1/6, 0.5, 5/6], device=self.device)
            a = (1 - 2.6 * (y[:, None] - axes).abs()).clamp_min(0)
            b = (1 - 2.6 * (x[:, None] - axes).abs()).clamp_min(0)
            local = (a[:, None, :, None] * b[None, :, None, :]).reshape(h*w, 9)
            regions = torch.cat((torch.ones_like(local[:, :1]), local), 1).T
            self.spatial[key] = (regions / regions.sum(1, keepdim=True)).contiguous()
        return self.spatial[key]

    def _encode(self, rgb):
        parts = []
        for route, model in enumerate(self.models):
            mu, proj, centers, var, prior, linear, quad, bias, istd, iw = model
            v = self._local(rgb, route)
            n, h, w, _ = v.shape
            z = (v.flatten(1, 2) - mu) @ proj
            sq = z.square()
            q = (z @ linear + sq @ quad + bias).softmax(-1)
            regions = self._regions(h, w)
            weighted = (regions[None, :, None, :] * q.transpose(1, 2)[:, None])
            stats = weighted.flatten(1, 2) @ torch.cat((z, sq), -1)
            first, second = stats.unflatten(1, (len(regions), len(prior))).chunk(2, -1)
            mass = weighted.sum(-1, keepdim=True)
            second = (second - 2 * centers * first +
                      mass * (centers.square() - var)) * istd.square()
            first = (first - mass * centers) * istd
            dev = torch.cat((first, second * 0.70710678,
                             mass - prior[:, None]), -1) * iw[:, None]
            dev = dev.flatten(2)
            dev = dev.sign() * dev.abs().sqrt()
            dev = dev / dev.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            dev[:, 0].mul_(1.5)
            parts.append(dev.flatten(1))
        return (torch.cat(parts, 1) / math.sqrt(len(parts) * 11.25)).to(self.storage)

    @staticmethod
    def _kernel(dot):
        s = dot.float()
        return s * (0.35 + s * (0.45 + 0.20 * s))

    def _solve(self, a, y):
        n = len(a)
        step = 2048
        for i in range(0, n, step):
            j = min(i + step, n)
            l = torch.linalg.cholesky(a[i:j, i:j].contiguous())
            a[i:j, i:j].copy_(l)
            if j < n:
                below = a[j:, i:j]
                below.copy_(torch.linalg.solve_triangular(
                    l, below.T.contiguous(), upper=False).T)
                for t in range(j, n, step):
                    u = min(t + step, n)
                    a[t:, t:u].addmm_(a[t:, i:j], a[t:u, i:j].T, alpha=-1)
        for i in range(0, n, step):
            j = min(i + step, n)
            y[i:j] = torch.linalg.solve_triangular(
                a[i:j, i:j], y[i:j], upper=False)
            if j < n:
                y[j:].addmm_(a[j:, i:j], y[i:j], alpha=-1)
        for i in reversed(range(0, n, step)):
            j = min(i + step, n)
            y[i:j] = torch.linalg.solve_triangular(
                a[i:j, i:j].T, y[i:j], upper=True)
            if i:
                y[:i].addmm_(a[i:j, :i].T, y[i:j], alpha=-1)
        return y

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        axis = torch.arange(32, device=self.device)
        self.prev_index = (axis - 1).clamp_min(0)
        self.next_index = (axis + 1).clamp_max(31)
        self.models = [self._learn(X_train, r, rng) for r in range(3)]
        for i in range(0, n, 32):
            x = self._images(X_train[i:i+32])
            f = self._encode(x)
            if i == 0:
                self.bank = torch.empty((n, f.shape[1]), dtype=self.storage, device=self.device)
                self.mirror = torch.empty_like(self.bank)
            self.bank[i:i+len(x)] = f
            self.mirror[i:i+len(x)] = self._encode(x.flip((3,)))
        gram = torch.empty((n, n), device=self.device)
        for i in range(0, n, 512):
            j = min(n, i + 512)
            for t in range(0, j, 4096):
                u = min(t + 4096, j)
                block = self._kernel(self.bank[i:j] @ self.bank[t:u].T)
                block += self._kernel(self.bank[i:j] @ self.mirror[t:u].T)
                block += self._kernel(self.mirror[i:j] @ self.bank[t:u].T)
                block += self._kernel(self.mirror[i:j] @ self.mirror[t:u].T)
                gram[i:j, t:u] = block.mul_(0.25)
        gram.diagonal().add_(0.065)
        y = torch.as_tensor(labels, device=self.device)
        targets = (y[:, None] == torch.arange(len(self.classes), device=self.device)).float()
        targets.sub_(targets.mean(0))
        self.alpha = self._solve(gram, targets)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        predictions = []
        for i in range(0, len(X), 16):
            x = self._images(X[i:i+16])
            n = len(x)
            f = self._encode(torch.cat((x, x.flip((3,))), 0))
            k = self._kernel(f @ self.bank.T)
            k += self._kernel(f @ self.mirror.T)
            scores = (k[:n] + k[n:]) @ self.alpha
            predictions.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(predictions)]
