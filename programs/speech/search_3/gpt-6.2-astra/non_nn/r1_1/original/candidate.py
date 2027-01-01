import math
import time

import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _power_normalize(x):
    return _unit(x.sign() * x.abs().sqrt())


class Classifier:
    def _setup(self, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.expm1(torch.linspace(
            math.log1p(45 / 700), math.log1p(7900 / 700), 66, device=d
        ))
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        k = torch.arange(24, device=d)[:, None]
        f = torch.arange(64, device=d)[None]
        self.dct = torch.cos(math.pi * k * (f + 0.5) / 64) * math.sqrt(2 / 64)
        self.dct[0] /= math.sqrt(2)
        self.times = torch.linspace(0, 1, 96, device=d)
        self.bins = torch.arange(64, device=d, dtype=torch.float32)
        self.frame_index = torch.arange(96, device=d)
        self.context = (self.frame_index[:, None] + torch.tensor(
            [-8, -4, -2, 0, 2, 4, 8], device=d
        )).clamp(0, 95)
        self.pool = []
        for count in (1, 3, 6):
            pos = (self.frame_index.float() + 0.5) * count / 96
            centers = torch.arange(count, device=d) + 0.5
            w = (1 - (pos[None] - centers[:, None]).abs()).clamp_min(0)
            self.pool.append(w / w.sum(1, keepdim=True))

    def _rand(self, shape):
        return torch.rand(shape, generator=self.gen, device=self.device)

    def _spectra(self, X, augment):
        a = torch.as_tensor(X, device=self.device).float() / 32768
        b = len(a)
        if augment:
            noise = torch.randn(a.shape, generator=self.gen, device=self.device)
            level = a.square().mean(1, keepdim=True).sqrt()
            a = a + noise * level * (0.002 + 0.075 * self._rand((b, 1)).square())
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), 1)
        p = torch.stft(a, 512, 160, 400, self.window, return_complex=True)
        mel = (self.filters @ p.abs().square()).clamp_min(1e-10).log()
        floor = mel.kthvalue(12, dim=2).values[:, :, None]
        contrast = (mel - floor).clamp(0, 12)
        activity = contrast.mean(1)
        activity = (activity - 0.15 * activity.amax(1, keepdim=True)).clamp_min(0).square()
        mass = activity.cumsum(1)
        total = mass[:, -1:]
        lo = (mass < total * 0.018).sum(1).float()
        hi = (mass < total * 0.982).sum(1).float()
        center = 0.5 * (lo + hi)
        width = (hi - lo + 16).clamp(39, 108)
        center = torch.where(total[:, 0] > 1e-5, center, 50.0)
        if augment:
            width = width * (0.86 + 0.28 * self._rand((b,)))
            center = center + (self._rand((b,)) - 0.5) * 8
        t = (center[:, None] + width[:, None] * (self.times - 0.5)).clamp(0, 100)
        left = t.long()
        i = left[:, None].expand(-1, 64, -1)
        mel = torch.lerp(mel.gather(2, i), mel.gather(2, (i + 1).clamp_max(100)),
                         (t - left)[:, None])
        if augment:
            freq = (self.bins[None] * (0.96 + 0.08 * self._rand((b, 1)))
                    + (self._rand((b, 1)) - 0.5) * 3).clamp(0, 63)
            low = freq.long()
            j = low[:, :, None].expand(-1, -1, 96)
            mel = torch.lerp(mel.gather(1, j), mel.gather(1, (j + 1).clamp_max(63)),
                             (freq - low)[:, :, None])
        mel = torch.maximum(mel, mel.amax((1, 2), keepdim=True) - 15)
        mel = mel - mel.mean((1, 2), keepdim=True)
        return mel - 0.55 * mel.mean(2, keepdim=True)

    def _descriptors(self, mel):
        c = (self.dct @ mel).transpose(1, 2)
        return c[:, self.context].flatten(2)

    def _patches(self, mel):
        p = mel.unfold(1, 12, 4).unfold(2, 12, 4).flatten(-2)
        p = p - p.mean(-1, keepdim=True)
        return p / (0.4 + p.square().mean(-1, keepdim=True)).sqrt()

    def _whiten(self, x, dim):
        mean = x.mean(0)
        x = x - mean
        scale = x.square().mean(0).sqrt().clamp_min(0.01)
        x = x / scale
        val, vec = torch.linalg.eigh(x.T @ x / len(x))
        mat = vec[:, -dim:] / (val[-dim:].clamp_min(0) + 0.04).sqrt()
        return mean, mat / scale[:, None]

    def _kmeans(self, x, count, iterations):
        centers = x[self.rng.choice(len(x), count, replace=False)].clone()
        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            counts = x.new_zeros(count)
            for z in x.split(8192):
                idx = (z @ centers.T - 0.5 * centers.square().sum(1)).argmax(1)
                sums.index_add_(0, idx, z)
                counts.add_(torch.bincount(idx, minlength=count))
            centers = torch.where(counts[:, None] > 0,
                                  sums / counts[:, None].clamp_min(1), centers)
        return centers

    def _gmm_constants(self):
        prec = self.var.reciprocal()
        self.linear = (self.mu * prec).T.contiguous()
        self.quadratic = (-0.5 * prec).T.contiguous()
        self.offset = self.pi.log() - 0.5 * (
            self.mu.square() * prec + self.var.log()
        ).sum(1)

    def _post(self, z):
        return (z @ self.linear + z.square() @ self.quadratic + self.offset).softmax(-1)

    def _learn(self, X):
        frames, patches = [], []
        ids = self.rng.choice(len(X), min(3584, len(X)), replace=False)
        for j in np.array_split(ids, math.ceil(len(ids) / 64)):
            mel = self._spectra(X[j], False)
            frames.append(self._descriptors(mel)[:, ::2].reshape(-1, 168))
            p = self._patches(mel).flatten(1, 2)
            patches.append(p[:, self.rng.choice(p.size(1), 40, replace=False)].reshape(-1, 144))
        f = torch.cat(frames)
        self.fm, self.fp = self._whiten(f, 40)
        z = (f - self.fm) @ self.fp
        self.mu = self._kmeans(z, 64, 10)
        self.pi = z.new_full((64,), 1 / 64)
        self.var = torch.ones_like(self.mu)
        for _ in range(17):
            self._gmm_constants()
            n = torch.zeros_like(self.pi)
            s = torch.zeros_like(self.mu)
            t = torch.zeros_like(s)
            for v in z.split(8192):
                resp = self._post(v)
                n += resp.sum(0)
                s.addmm_(resp.T, v)
                t.addmm_(resp.T, v.square())
            n.clamp_min_(0.001)
            self.pi = n / n.sum()
            self.mu = s / n[:, None]
            self.var = (t / n[:, None] - self.mu.square()).clamp_min(0.07)
        self._gmm_constants()
        p = torch.cat(patches)
        self.pm, self.pp = self._whiten(p, 48)
        u = _unit((p - self.pm) @ self.pp)
        self.centers = _unit(self._kmeans(u, 384, 16)).T.contiguous()

    def _encode(self, X, augment=False):
        mel = self._spectra(X, augment)
        z = (self._descriptors(mel) - self.fm) @ self.fp
        resp = self._post(z)
        fisher = []
        for w in self.pool:
            weights = resp[:, None] * w[None, :, :, None]
            n = weights.sum(2).unsqueeze(-1)
            s = weights.transpose(2, 3) @ z[:, None]
            t = weights.transpose(2, 3) @ z.square()[:, None]
            first = (s - n * self.mu) / (self.var * self.pi[:, None]).sqrt()
            second = ((t - 2 * s * self.mu + n * self.mu.square()) / self.var - n)
            second = second / (2 * self.pi[:, None]).sqrt()
            fv = _power_normalize(torch.cat((first, second), -1).flatten(2))
            fisher.append(fv.flatten(1) / math.sqrt(len(w)))
        f = _unit(torch.cat(fisher, 1))
        p = _unit((self._patches(mel) - self.pm) @ self.pp)
        activ = (p @ self.centers - 0.26).clamp_min_(0)
        pooled = []
        for bands, segments in ((3, 3), (5, 6)):
            cells = []
            for band in range(bands):
                left = band * activ.size(1) // bands
                right = math.ceil((band + 1) * activ.size(1) / bands)
                region = activ[:, left:right].mean(1)
                for part in range(segments):
                    a = part * region.size(1) // segments
                    b = math.ceil((part + 1) * region.size(1) / segments)
                    cells.append(region[:, a:b].mean(1))
            pooled.append(_unit(torch.cat(cells, 1).sqrt()))
        return f.half(), _unit(torch.cat(pooled, 1)).half()

    def _kernel(self, f, p):
        a = (f @ self.fa.T).float().clamp_(-1, 1)
        b = (p @ self.pa.T).float().clamp_(-1, 1)
        return (0.43 * (2.8 * (a - 1)).exp()
                + 0.32 * (9 * (b - 1)).exp()
                + 0.25 * (1.7 * (a - 1) + 5 * (b - 1)).exp())

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self._setup(seed)
        self._learn(X_train)
        n = len(y_train)
        m = min(16384, n)
        anchors = self.rng.choice(n, m, replace=False)
        for i in range(0, m, 64):
            f, p = self._encode(X_train[anchors[i:i + 64]])
            if i == 0:
                self.fa = f.new_empty((m, f.size(1)))
                self.pa = p.new_empty((m, p.size(1)))
            self.fa[i:i + len(f)] = f
            self.pa[i:i + len(p)] = p
        gram = torch.zeros((m, m), device=self.device, dtype=torch.float32)
        rhs = gram.new_zeros((m, 35))
        labels = torch.eye(35, device=self.device)[
            torch.as_tensor(y_train, device=self.device).long()
        ]
        passes = 0
        for epoch in range(6):
            epoch_start = time.monotonic()
            order = self.rng.permutation(n)
            for i in range(0, n, 512):
                j = order[i:i + 512]
                rows = []
                for k in range(0, len(j), 64):
                    f, p = self._encode(X_train[j[k:k + 64]], epoch > 0)
                    rows.append(self._kernel(f, p))
                features = torch.cat(rows)
                gram.addmm_(features.T, features)
                rhs.addmm_(features.T, labels[j])
            passes += 1
            torch.cuda.synchronize()
            elapsed = time.monotonic() - epoch_start
            if time.monotonic() - start + 1.35 * elapsed + 90 > 4100:
                break
        reg = 0.035 * passes
        for i in range(0, m, 128):
            gram[i:i + 128].add_(self._kernel(self.fa[i:i + 128], self.pa[i:i + 128]),
                                 alpha=reg)
        gram.diagonal().add_(0.004 * passes)
        chol, info = torch.linalg.cholesky_ex(gram)
        if info.item():
            del chol
            gram = gram.double()
            gram = (gram + gram.T) * 0.5
            gram.diagonal().add_(0.08 * passes)
            chol = torch.linalg.cholesky(gram)
        self.coef = torch.cholesky_solve(rhs.to(chol.dtype), chol).float()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = torch.empty(len(X), device=self.device, dtype=torch.long)
        for i in range(len(X)):
            f, p = self._encode(X[i:i + 1])
            result[i] = (self._kernel(f, p) @ self.coef).argmax()
        return result.cpu().numpy()
