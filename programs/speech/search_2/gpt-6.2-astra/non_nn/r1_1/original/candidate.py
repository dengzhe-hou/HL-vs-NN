import math
import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


class Classifier:
    def _setup(self):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        d = self.device
        self.win = torch.hann_window(400, device=d)
        edges = 700 * torch.expm1(
            torch.linspace(math.log1p(45 / 700), math.log1p(7900 / 700), 66, device=d)
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        i = torch.arange(64, device=d)
        self.dct = torch.cos(math.pi / 64 * i[:32, None] * (i[None] + 0.5))
        self.dct *= math.sqrt(2 / 64)
        self.dct[0] /= math.sqrt(2)
        self.freq = torch.arange(64, device=d, dtype=torch.float32)
        self.frame = torch.arange(96, device=d, dtype=torch.float32)
        self.contexts = []
        for offsets in ((-4, -2, 0, 2, 4), (-12, -6, 0, 6, 12), (-24, -12, 0, 12, 24)):
            self.contexts.append(
                (self.frame.long()[:, None] + torch.tensor(offsets, device=d)).clamp(0, 95)
            )
        self.pools = []
        for bins in (1, 3, 6):
            position = (self.frame + 0.5) * bins / 96 - 0.5
            weights = (1 - (position[None] - torch.arange(bins, device=d)[:, None]).abs()).clamp_min(0)
            self.pools.append(weights / weights.sum(1, keepdim=True))
        self.pool = torch.cat(self.pools)
        self.fast = torch.float16 if d.type == "cuda" else torch.float32

    def _cepstra(self, X, augment=False):
        x = torch.as_tensor(np.ascontiguousarray(X), device=self.device).float() / 32768
        x = torch.cat((x[:, :1] * 0.03, x[:, 1:] - 0.97 * x[:, :-1]), dim=1)
        power = torch.stft(
            x, 512, 160, 400, self.win, pad_mode="constant", return_complex=True
        ).abs().square()
        mel = self.filters @ power
        energy = mel.sum(1)
        floor = energy.quantile(0.12, dim=1, keepdim=True)
        mass = (energy - floor).clamp_min(0).sqrt()
        mass = (mass - 0.045 * mass.amax(1, keepdim=True)).clamp_min(0)
        cumulative = mass.cumsum(1)
        total = cumulative[:, -1:]
        left = (cumulative < total * 0.015).sum(1).float()
        right = (cumulative < total * 0.985).sum(1).float()
        center = torch.where(total[:, 0] > 0, (left + right) / 2, 50.0)
        width = (right - left + 17).clamp(34, 106)
        logmel = torch.log(mel + 1e-5 + mel.amax((1, 2), keepdim=True) * 1e-6)
        if augment:
            r = torch.as_tensor(
                self.rng.uniform(-1, 1, (len(X), 5)).astype(np.float32), device=self.device
            )
            width = width * (1 + 0.12 * r[:, 0])
            center = center + 3.2 * r[:, 1]
            freq = self.freq[None] + r[:, 2:3] * 2.3 * torch.sin(
                math.pi * (self.freq[None] + 4) / 72
            )
            freq = freq.clamp(0, 63)
            lo = freq.long()
            idx = lo[:, :, None].expand(-1, -1, logmel.size(2))
            logmel = torch.lerp(
                logmel.gather(1, idx), logmel.gather(1, (idx + 1).clamp_max(63)),
                (freq - lo)[:, :, None]
            )
            logmel += r[:, 3:4, None] * (self.freq[None, :, None] - 31.5) / 24
            logmel += r[:, 4:5, None]
        t = (center[:, None] + width[:, None] * ((self.frame + 0.5) / 96 - 0.5)).clamp(0, 100)
        idx = t.long()[:, None].expand(-1, 64, -1)
        aligned = torch.lerp(
            logmel.gather(2, idx), logmel.gather(2, (idx + 1).clamp_max(100)),
            (t - t.long())[:, None]
        )
        c = (self.dct @ aligned).transpose(1, 2)
        c = c - 0.65 * c.mean(1, keepdim=True)
        c[:, :, 0] -= c[:, :, 0].mean(1, keepdim=True) * 0.95
        return c.contiguous()

    def _local(self, c, view):
        if view == 0:
            padded = torch.cat((c[:, :1].expand(-1, 4, -1), c, c[:, -1:].expand(-1, 4, -1)), 1)
            delta = (padded[:, 7:-1] - padded[:, 1:-7]) / 6
            curve = (padded[:, 8:] + padded[:, :-8] - 2 * c) / 8
            return torch.cat((c, delta, curve), -1)
        return c[:, self.contexts[view - 1], :24].flatten(2)

    def _posterior(self, z):
        return (z @ self.glin.T + z.square() @ self.gquad.T + self.gbias).softmax(-1)

    def _set_gaussian(self, mu, var, pi):
        self.mu, self.var, self.pi = mu, var, pi
        self.glin = mu / var
        self.gquad = -0.5 / var
        self.gbias = pi.log() - 0.5 * (mu.square() / var + var.log()).sum(1)

    def _learn(self, X):
        idx = self.rng.choice(len(X), min(len(X), 3500), replace=False)
        c = torch.cat([self._cepstra(X[idx[i:i + 96]]) for i in range(0, len(idx), 96)])
        self.transforms = []
        self.books = []
        for view in range(4):
            raw = self._local(c, view)[:, ::3].reshape(-1, 96 if view == 0 else 120)
            mean = raw.mean(0)
            std = raw.std(0, unbiased=False).clamp_min(0.01)
            raw = (raw - mean) / std
            val, vec = torch.linalg.eigh(raw.T @ raw / len(raw))
            dim = 40 if view == 0 else 48
            proj = vec[:, -dim:] / val[-dim:].clamp_min(0.025).pow(0.5 if view == 0 else 0.36)
            z = (raw @ proj).contiguous()
            self.transforms.append((mean, std, proj))
            if view == 0:
                k = min(64, len(z))
                mu = z[self.rng.choice(len(z), k, replace=False)]
                self._set_gaussian(mu, torch.ones_like(mu), mu.new_full((k,), 1 / k))
                for _ in range(32):
                    p = self._posterior(z)
                    n = p.sum(0).clamp_min(0.001)
                    mu = (p.T @ z) / n[:, None]
                    var = ((p.T @ z.square()) / n[:, None] - mu.square()).clamp_min(0.045)
                    self._set_gaussian(mu, var, n / n.sum())
            else:
                z = _unit(z)
                k = min(1024, len(z))
                centers = z[self.rng.choice(len(z), k, replace=False)]
                for _ in range(18):
                    sums = torch.zeros_like(centers)
                    for a in z.split(8192):
                        assignments = (a @ centers.T).argmax(1)
                        sums.index_add_(0, assignments, a)
                    centers = torch.where(
                        sums.norm(dim=1, keepdim=True) > 0, _unit(sums), centers
                    )
                self.books.append(centers)

    def _encode(self, X, augment=False):
        c = self._cepstra(X, augment)
        features = []
        for view, (mean, std, proj) in enumerate(self.transforms):
            z = ((self._local(c, view) - mean) / std) @ proj
            if view == 0:
                p = self._posterior(z)
                levels = []
                for w in self.pools:
                    bins = []
                    for row in w:
                        weights = p * row[None, :, None]
                        n = weights.sum(1)[:, :, None]
                        s = weights.transpose(1, 2) @ z
                        t = weights.transpose(1, 2) @ z.square()
                        first = (s - n * self.mu) / (self.var * self.pi[:, None]).sqrt()
                        second = (
                            (t - 2 * s * self.mu + n * self.mu.square()) / self.var - n
                        ) / (2 * self.pi[:, None]).sqrt()
                        f = torch.cat((first, second), -1).flatten(1)
                        bins.append(_unit(f.sign() * f.abs().sqrt()))
                    levels.append(torch.cat(bins, 1) / math.sqrt(len(w)))
                features.append(_unit(torch.cat(levels, 1)).to(self.fast))
            else:
                similarity = _unit(z) @ self.books[view - 1].T
                threshold = similarity.topk(min(12, similarity.size(-1)), dim=-1).values[..., -1:]
                votes = (similarity - threshold + 0.015).clamp_min(0)
                pooled = (self.pool @ votes).clamp_min(0).sqrt()
                levels = [_unit(block).flatten(1) / math.sqrt(block.size(1))
                          for block in pooled.split((1, 3, 6), dim=1)]
                features.append(_unit(torch.cat(levels, 1)).to(self.fast))
        return features

    def _kernel(self, features):
        sims = []
        for f, reference in zip(features, self.references):
            sims.append((f @ reference.T).float())
        fisher = sims[0]
        patch = (sims[1] + sims[2] + sims[3]) / 3
        return (
            0.40 * torch.exp(3.0 * (fisher - 1))
            + 0.38 * torch.exp(5.0 * (patch - 1))
            + 0.22 * torch.exp(2.0 * (fisher - 1) + 2.5 * (patch - 1))
        )

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        self._setup()
        self.rng = np.random.default_rng(seed)
        self._learn(X_train)
        y = np.asarray(y_train, dtype=np.int64)
        m = min(14336, len(y))
        reference_idx = self.rng.choice(len(y), m, replace=False)
        self.references = []
        for i in range(0, m, 64):
            parts = self._encode(X_train[reference_idx[i:i + 64]])
            if i == 0:
                self.references = [f.new_empty((m, f.size(1))) for f in parts]
            for reference, part in zip(self.references, parts):
                reference[i:i + len(part)] = part
        gram = torch.zeros((m, m), dtype=torch.float64, device=self.device)
        rhs = gram.new_zeros((m, 35))
        labels = torch.eye(35, device=self.device, dtype=torch.float64)[
            torch.as_tensor(y, device=self.device)
        ]
        for i in range(0, m, 256):
            k = self._kernel([f[i:i + 256] for f in self.references])
            gram[i:i + len(k)] = 0.065 * k.double()
        gram.diagonal().add_(0.004)
        for epoch in range(3):
            for start in range(0, len(y), 512):
                end = min(start + 512, len(y))
                k = torch.cat([
                    self._kernel(self._encode(X_train[i:min(i + 64, end)], epoch > 0))
                    for i in range(start, end, 64)
                ]).double()
                gram.addmm_(k.T, k)
                rhs.addmm_(k.T, labels[start:end])
        self.coef = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram)).float()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        size = 8
        for i in range(0, len(X), size):
            batch = X[i:i + size]
            n = len(batch)
            if n != size:
                padded = np.zeros((size, 16000), dtype=np.int16)
                padded[:n] = batch
                batch = padded
            scores = self._kernel(self._encode(batch)) @ self.coef
            result[i:i + n] = scores[:n].argmax(1).cpu().numpy()
        return result
