import math
import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _delta(x):
    p = torch.cat((x[:, :1], x[:, :1], x, x[:, -1:], x[:, -1:]), dim=1)
    return (2 * (p[:, 4:] - p[:, :-4]) + p[:, 3:-1] - p[:, 1:-3]) * 0.1


class Classifier:
    def _setup(self, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.expm1(torch.linspace(
            math.log1p(35 / 700), math.log1p(7900 / 700), 66, device=d))
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        self.filters /= self.filters.sum(1, keepdim=True).clamp_min(1e-6)
        i = torch.arange(64, device=d)
        self.dct = (torch.cos((math.pi / 64) * (i[:, None] + .5) *
                              i[None, :32]) * math.sqrt(2 / 64)).contiguous()
        self.dct[:, 0] /= math.sqrt(2)
        self.ticks = torch.arange(96, device=d)
        self.half = torch.float16 if d.type == "cuda" else torch.float32

    def _uniform(self, n):
        return torch.rand(n, generator=self.gen, device=self.device)

    def _mel(self, X, augment=False):
        a = torch.as_tensor(X, device=self.device).float() / 32768
        x = torch.cat((a[:, :1], a[:, 1:] - .95 * a[:, :-1]), dim=1)
        power = torch.stft(x, 512, 160, 400, self.window, pad_mode="constant",
                           return_complex=True).abs().square()
        m = (self.filters @ power).transpose(1, 2).contiguous()
        e = m.sum(2)
        floor = e.kthvalue(8, dim=1).values[:, None]
        weight = (e - floor * 1.3 - e.amax(1, keepdim=True) * .001).clamp_min(0).sqrt()
        cumulative = weight.cumsum(1)
        total = cumulative[:, -1:]
        left = (cumulative < .015 * total).sum(1).float()
        right = (cumulative < .985 * total).sum(1).float()
        center = (left + right) * .5
        span = (right - left + 17).clamp(34, 104)
        center = torch.where(total[:, 0] > 0, center, 50.)
        if augment:
            span = span * (.87 + .26 * self._uniform(len(X)))
            center = center + 5 * (self._uniform(len(X)) - .5)
        pos = (center[:, None] + (self.ticks / 95 - .5) * span[:, None]).clamp(0, 100)
        base = pos.long()
        row = torch.arange(len(X), device=self.device)[:, None]
        peak = m.amax((1, 2), keepdim=True).clamp_min(1e-10)
        m = (m / peak + 1e-6).log()
        m = torch.lerp(m[row, base], m[row, (base + 1).clamp_max(100)],
                       (pos - base)[:, :, None])
        if augment:
            f = torch.arange(64, device=self.device)[None]
            shift = (self._uniform(len(X)) - .5)[:, None] * 3.4
            warp = (self._uniform(len(X)) - .5)[:, None] * .055
            f = (f + shift + warp * (f - 30)).clamp(0, 63)
            lo = f.long()[:, None].expand(-1, 96, -1)
            m = torch.lerp(m.gather(2, lo), m.gather(2, (lo + 1).clamp_max(63)),
                           (f - f.long())[:, None])
        return m - .68 * m.mean(1, keepdim=True)

    def _contexts(self, m):
        c = m @ self.dct
        d = _delta(c)
        idx = self.ticks
        return torch.cat((c, d, _delta(d), c[:, (idx - 5).clamp_min(0), :16],
                          c[:, (idx + 5).clamp_max(95), :16]), 2)

    def _patches(self, m):
        # 30 temporal positions and 14 overlapping frequency bands.
        p = m.unfold(1, 9, 3).unfold(2, 12, 4).flatten(-2)
        p = p - p.mean(-1, keepdim=True)
        return p / (p.square().mean(-1, keepdim=True) + 1.).sqrt()

    def _whiten(self, x, rank, standardize):
        mean = x.mean(0)
        scale = x.std(0).clamp_min(.01) if standardize else torch.ones_like(mean)
        z = (x - mean) / scale
        v, u = torch.linalg.eigh((z.T @ z) / len(z))
        ridge = .005 if standardize else .025
        proj = u[:, -rank:] / (v[-rank:].clamp_min(0) + ridge).sqrt()
        return mean, (proj / scale[:, None]).contiguous()

    def _posterior(self, z):
        return (z @ self.linear + z.square() @ self.quad + self.bias).softmax(-1)

    def _refresh(self):
        self.linear = (self.mu / self.var).T.contiguous()
        self.quad = (-.5 / self.var).T.contiguous()
        self.bias = self.pi.log() - .5 * (
            self.mu.square() / self.var + self.var.log()).sum(1)

    def _learn(self, X):
        ids = self.rng.choice(len(X), min(len(X), 4096), replace=False)
        frames, patches = [], []
        for i in range(0, len(ids), 96):
            m = self._mel(X[ids[i:i + 96]])
            frames.append(self._contexts(m)[:, ::2].reshape(-1, 128))
            p = self._patches(m).reshape(-1, 108)
            sel = torch.randint(len(p), (40 * len(m),), device=self.device,
                                generator=self.gen)
            patches.append(p[sel])
        x = torch.cat(frames)
        self.cm, self.cp = self._whiten(x, 40, True)
        z = (x - self.cm) @ self.cp
        self.mu = z[self.rng.choice(len(z), 64, replace=len(z) < 64)].clone()
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((64,), 1 / 64)
        for _ in range(30):
            self._refresh()
            p = self._posterior(z)
            n = p.sum(0).clamp_min(.01)
            self.pi = n / n.sum()
            self.mu = (p.T @ z) / n[:, None]
            self.var = ((p.T @ z.square()) / n[:, None] -
                        self.mu.square()).clamp_min(.055)
        self._refresh()
        x = torch.cat(patches)
        self.pm, self.pp = self._whiten(x, 64, False)
        z = _unit((x - self.pm) @ self.pp)
        centers = z[self.rng.choice(len(z), 192, replace=len(z) < 192)].clone()
        for _ in range(22):
            assignment = (z @ centers.T).argmax(1)
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignment, z)
            centers = _unit(torch.where(sums.norm(dim=1, keepdim=True) > 0,
                                        sums, centers))
        self.centers = centers.T.contiguous()

    def _features(self, X, augment=False):
        m = self._mel(X, augment)
        z = (self._contexts(m) - self.cm) @ self.cp
        prob = self._posterior(z)
        fv = []
        for bins in (1, 3, 6):
            a = z.reshape(-1, 96 // bins, 40)
            b = prob.reshape(-1, 96 // bins, 64)
            n = b.sum(1)[:, :, None]
            s = b.transpose(1, 2) @ a
            t = b.transpose(1, 2) @ a.square()
            first = (s - n * self.mu) / (self.pi[:, None] * self.var).sqrt()
            second = ((t - 2 * s * self.mu + n * self.mu.square()) /
                      self.var - n) / (2 * self.pi[:, None]).sqrt()
            v = torch.cat((first, second), -1).flatten(1)
            fv.append(_unit(v.sign() * v.abs().sqrt()).reshape(len(X), -1) /
                      math.sqrt(bins))
        f = _unit(torch.cat(fv, 1)).to(self.half)
        p = _unit((self._patches(m) - self.pm) @ self.pp)
        act = ((p @ self.centers) - .18).clamp_min(0)
        local = []
        for nt, nf in ((3, 2), (6, 7)):
            cells = act.reshape(len(X), nt, 30 // nt, nf, 14 // nf, -1)
            avg = cells.mean((2, 4))
            peak = cells.amax((2, 4))
            v = (.7 * avg + .3 * peak).sqrt()
            local.append(_unit(v.flatten(1)))
        g = _unit(torch.cat(local, 1)).to(self.half)
        return f, g

    def _kernel(self, f, g):
        a = (f @ self.land_f.T).float()
        b = (g @ self.land_g.T).float()
        return (.55 * torch.exp(3.5 * (a - 1)) +
                .45 * torch.exp(12 * (b - 1)) +
                .15 * torch.exp(2 * (a - 1) + 6 * (b - 1)))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._setup(seed)
        self._learn(X_train)
        y = np.asarray(y_train)
        n = len(y)
        k = min(n, 12288)
        ids = self.rng.choice(n, k, replace=False)
        bs = 64
        for i in range(0, k, bs):
            f, g = self._features(X_train[ids[i:i + bs]])
            if i == 0:
                self.land_f = f.new_empty((k, f.shape[1]))
                self.land_g = g.new_empty((k, g.shape[1]))
            self.land_f[i:i + len(f)] = f
            self.land_g[i:i + len(g)] = g
        gram = torch.zeros((k, k), device=self.device, dtype=torch.float64)
        rhs = gram.new_zeros((k, 35))
        eye = torch.eye(35, device=self.device, dtype=torch.float64)
        for epoch in range(3):
            order = self.rng.permutation(n)
            for i in range(0, n, 512):
                idx = order[i:i + 512]
                rows = []
                for j in range(0, len(idx), bs):
                    f, g = self._features(X_train[idx[j:j + bs]], epoch > 0)
                    rows.append(self._kernel(f, g))
                h = torch.cat(rows).double()
                target = eye[torch.as_tensor(y[idx], device=self.device).long()]
                gram.addmm_(h.T, h)
                rhs.addmm_(h.T, target)
        for i in range(0, k, 256):
            kernel = self._kernel(self.land_f[i:i + 256], self.land_g[i:i + 256])
            gram[i:i + len(kernel)].add_(kernel, alpha=.20)
        gram.diagonal().add_(.025)
        self.coef = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram)).float()
        return self

    @torch.inference_mode()
    def predict(self, X):
        output = np.empty(len(X), dtype=np.int64)
        # Fixed execution shape for both singleton and batched calls.
        block = 8
        for i in range(0, len(X), block):
            a = X[i:i + block]
            n = len(a)
            if n < block:
                padded = np.zeros((block, 16000), dtype=np.int16)
                padded[:n] = a
                a = padded
            f, g = self._features(a)
            scores = self._kernel(f, g) @ self.coef
            output[i:i + n] = scores[:n].argmax(1).cpu().numpy()
        return output
