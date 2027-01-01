import math
import numpy as np
import torch


class Classifier:
    def _images(self, x):
        if isinstance(x, torch.Tensor):
            t = x.to(device=self.device, dtype=torch.float32)
        else:
            t = torch.as_tensor(np.ascontiguousarray(x), device=self.device).float()
        return t.mul_(1.0 / 255.0) if t.dtype == torch.float32 and not isinstance(x, torch.Tensor) else t * (1.0 / 255.0)

    def _descriptors(self, x, kind):
        if kind < 2:
            size = (6, 10)[kind]
            p = x.unfold(1, size, 2).unfold(2, size, 2)
            color = p.mean(dim=(-1, -2))
            p = p.flatten(3)
            p = p - p.mean(-1, keepdim=True)
            p = p * torch.rsqrt(p.square().mean(-1, keepdim=True) + 0.008)
            return torch.cat((p, (color - 0.5) * 4.0), dim=-1)

        pad = x.index_select(1, self.edge).index_select(2, self.edge)
        gx = pad[:, 1:-1, 2:] - pad[:, 1:-1, :-2]
        gy = pad[:, 2:, 1:-1] - pad[:, :-2, 1:-1]
        channel = (gx.square() + gy.square()).argmax(3, keepdim=True)
        gx = gx.gather(3, channel)
        gy = gy.gather(3, channel)
        orientation = torch.atan2(gy, gx) * (8.0 / math.pi)
        base = orientation.floor()
        frac = orientation - base
        mag = (gx.square() + gy.square()).sqrt()
        bins = base.long().remainder_(16)
        hist = x.new_zeros((*x.shape[:3], 16))
        hist.scatter_add_(3, bins, mag * (1.0 - frac))
        hist.scatter_add_(3, (bins + 1).remainder_(16), mag * frac)
        cells = torch.cat((hist, x), 3).unfold(1, 4, 2).unfold(2, 4, 2).mean((-1, -2))
        blocks = cells.unfold(1, 7, 1).unfold(2, 7, 1)[..., ::2, ::2]
        h = blocks[:, :, :, :16].flatten(3).clamp_min_(0).sqrt_()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 0.0015)
        colors = (blocks[:, :, :, 16:].flatten(3) - 0.5) * 3.0
        return torch.cat((h, colors), dim=-1)

    def _normalize(self, x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True).clamp_min_(1e-12))

    def _rand(self, n, count):
        return torch.randint(n, (count,), generator=self.gen, device=self.device)

    def _fit_local(self, x_train, kind):
        ids = self.rng.permutation(len(x_train))[:2400]
        samples = []
        for start in range(0, len(ids), 64):
            x = self._images(x_train[ids[start:start + 64]])
            p = self._descriptors(x, kind).flatten(0, 2)
            samples.append(p[self._rand(len(p), min(len(p), len(x) * 48))])
        p = torch.cat(samples)
        del samples
        center = p.mean(0)
        p -= center
        cov = p.T @ p / len(p)
        vals, vecs = torch.linalg.eigh(cov.double())
        dim = (32, 40, 48)[kind]
        vals = vals[-dim:].float().clamp_min_(1e-6)
        proj = vecs[:, -dim:].float() * (vals + 0.025 * vals.mean()).rsqrt()
        z = (p @ proj).contiguous()
        del p
        k = min(64, len(z))
        means = z[self._rand(len(z), k)].clone()
        for _ in range(12):
            batch = z[self._rand(len(z), min(24576, len(z)))]
            ix = (batch @ means.T - 0.5 * means.square().sum(1)).argmax(1)
            cnt = torch.bincount(ix, minlength=k).float().unsqueeze(1)
            sums = torch.zeros_like(means).index_add_(0, ix, batch)
            means = torch.where(cnt > 0, sums / cnt.clamp_min(1), means)
        var = torch.ones_like(means)
        weight = z.new_full((k,), 1.0 / k)
        for _ in range(16):
            batch = z[self._rand(len(z), min(49152, len(z)))]
            inv = var.reciprocal()
            linear = means * inv
            bias = weight.log() - 0.5 * (means * linear + var.log()).sum(1)
            q = (batch @ linear.T - 0.5 * batch.square() @ inv.T + bias).softmax(1)
            cnt = q.sum(0).clamp_min_(1e-4)
            m = (q.T @ batch) / cnt[:, None]
            v = (q.T @ batch.square()) / cnt[:, None] - m.square()
            means = torch.where(cnt[:, None] > 2, m, means)
            var = torch.where(cnt[:, None] > 2, v.clamp_min(0.055), var)
            weight = cnt.clamp_min(2)
            weight /= weight.sum()
        unit = self._normalize(z)
        words = unit[self._rand(len(z), 768)].clone()
        for _ in range(15):
            batch = unit[self._rand(len(unit), min(24576, len(unit)))]
            ix = (batch @ words.T).argmax(1)
            sums = torch.zeros_like(words).index_add_(0, ix, batch)
            words = torch.where(sums.square().sum(1, keepdim=True) > 0,
                                self._normalize(sums), words)
        inv = var.reciprocal()
        linear = means * inv
        bias = weight.log() - 0.5 * (means * linear + var.log()).sum(1)
        return (center, proj, means, inv, weight.rsqrt(), linear.T.contiguous(),
                (-0.5 * inv.T).contiguous(), bias, words.T.contiguous())

    def _pool(self, side, centers, width):
        t = (torch.arange(side, device=self.device) + 0.5) / side
        c = t.new_tensor(centers)
        u = (1 - (t[None] - c[:, None]).abs() / width).clamp_min_(0)
        w = (u[:, None, :, None] * u[None, :, None, :]).reshape(-1, side * side)
        return w / w.sum(1, keepdim=True)

    def _feature(self, x, kind):
        center, proj, means, inv, prior, linear, quad, bias, words = self.local[kind]
        p = self._descriptors(x, kind)
        z = (p.flatten(1, 2) - center) @ proj
        z2 = z.square()
        q = (z @ linear + z2 @ quad + bias).softmax(-1)
        pool, word_pool = self.pools[kind]
        n, sites, k = q.shape
        a = (q[:, None] * pool[None, :, :, None]).transpose(2, 3)
        mass = a.sum(-1, keepdim=True)
        first = a @ z[:, None]
        second = a @ z2[:, None]
        second = ((second - 2 * means * first + means.square() * mass) * inv - mass)
        first = (first - mass * means) * inv.sqrt()
        fv = torch.cat((first, second * 0.70710678), -1) * prior[:, None]
        fv = fv.sign() * fv.abs().sqrt()
        fv = self._normalize(fv.flatten(2)).flatten(1)
        corr = self._normalize(z) @ words
        activ = (corr - 0.20).clamp_min_(0).square_()
        wp = (word_pool @ activ).clamp_min_(0).sqrt_()
        wp = self._normalize(wp).flatten(1)
        return torch.cat((self._normalize(fv) * math.sqrt(0.55),
                          self._normalize(wp) * math.sqrt(0.45)), 1).half()

    def _kernel(self, x):
        sim = None
        for kind in range(3):
            f = self._feature(x, kind)
            dot = (f @ self.anchors[kind].T).float()
            if sim is None:
                sim = dot
            else:
                sim += dot
        sim.mul_(1 / 3)
        return (sim * 0.8 + 0.2).pow_(4)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.classes, yi = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(yi)
        labels = torch.as_tensor(yi, device=self.device)
        targets = torch.eye(len(self.classes), device=self.device)[labels]
        self.offset = targets.mean(0)
        targets -= self.offset
        self.edge = torch.tensor([1] + list(range(32)) + [30], device=self.device)
        self.local = []
        self.pools = []
        self.anchors = []
        ids = self.rng.permutation(n)[:min(12288, n)]
        m = len(ids)
        for kind, side in enumerate((14, 12, 9)):
            self.local.append(self._fit_local(X_train, kind))
            pool = self._pool(side, (0.25, 0.75), 0.53)
            pool = torch.cat((pool, self._pool(side, (0.5,), 0.48)), 0)
            self.pools.append((pool, self._pool(side, (1/6, 0.5, 5/6), 0.40)))
            for start in range(0, m, 64):
                x = self._images(X_train[ids[start:start + 64]])
                f = self._feature(x, kind)
                if start == 0:
                    self.anchors.append(f.new_empty((m, f.shape[1])))
                self.anchors[kind][start:start + len(x)] = f

        gram = torch.empty((m, m), device=self.device, dtype=torch.float64)
        for start in range(0, m, 256):
            sl = slice(start, min(start + 256, m))
            sim = sum((a[sl] @ a.T).float() for a in self.anchors)
            gram[sl] = (sim * (0.8 / 3) + 0.2).pow_(4) * 0.065
        gram.diagonal().add_(0.015)
        rhs = gram.new_zeros((m, len(self.classes)))
        for epoch in range(4):
            order = self.rng.permutation(n)
            for start in range(0, n, 256):
                idx = order[start:start + 256]
                all_k = []
                for s in range(0, len(idx), 64):
                    x = self._images(X_train[idx[s:s + 64]])
                    if epoch >= 2:
                        shifts = self.rng.integers(-2, 3, size=2)
                        axis = torch.arange(32, device=self.device)
                        yy = (axis + int(shifts[0])).abs()
                        xx = (axis + int(shifts[1])).abs()
                        x = x.index_select(1, torch.minimum(yy, 62 - yy)).index_select(
                            2, torch.minimum(xx, 62 - xx))
                    if epoch % 2:
                        x = x.flip((2,))
                    all_k.append(self._kernel(x))
                features = torch.cat(all_k).double()
                gram.addmm_(features.T, features, alpha=0.25)
                rhs.addmm_(features.T, targets[idx].double(), alpha=0.25)
        chol = torch.linalg.cholesky(gram)
        self.coef = torch.cholesky_solve(rhs, chol).float().contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not len(X):
            return self.classes[:0].copy()
        out = []
        for start in range(0, len(X), 32):
            x = self._images(X[start:start + 32])
            views = torch.cat((x, x.flip((2,))), dim=0)
            scores = self._kernel(views) @ self.coef
            a, b = scores.chunk(2)
            out.append((0.5 * (a + b) + self.offset).argmax(1).cpu().numpy())
        return self.classes[np.concatenate(out)]
