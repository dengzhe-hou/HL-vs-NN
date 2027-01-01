import math

import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")
        self.specs = (
            ((-4, -2, 0, 2, 4), 36, 64),
            ((-12, -6, 0, 6, 12), 44, 64),
            ((-21, -12, -5, 0, 5, 12, 21), 48, 64),
        )

    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.expm1(
            torch.linspace(math.log1p(35 / 700), math.log1p(7900 / 700), 66, device=d)
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        self.filters /= self.filters.sum(1, keepdim=True).clamp_min(0.01)
        k = torch.arange(64, device=d)
        self.dct = (
            torch.cos(math.pi / 64 * (k[:28, None] * (k[None] + 0.5)))
            * math.sqrt(2 / 64)
        )
        self.dct[0] /= math.sqrt(2)
        self.time_axis = torch.arange(96, device=d).float()
        self.patch_indices = [
            (torch.arange(0, 96, 2, device=d)[:, None]
             + torch.tensor(offsets, device=d)[None]).clamp(0, 95)
            for offsets, _, _ in self.specs
        ]
        t = (self.time_axis[::2] + 1) / 96
        windows = [torch.ones_like(t)]
        for parts in (2, 4):
            for j in range(parts):
                windows.append((1 - (t * parts - j - 0.5).abs()).clamp_min(0))
        self.pool = torch.stack(windows)
        self.pool /= self.pool.sum(1, keepdim=True)

    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def _spectrum(self, samples, augment=False):
        x = torch.as_tensor(samples, device=self.device).float() / 32768
        x = torch.cat((x[:, :1] * 0.03, x[:, 1:] - 0.97 * x[:, :-1]), 1)
        spectrum = torch.stft(
            x, 512, 160, 400, self.window, return_complex=True, pad_mode="constant"
        ).abs().square()
        mel = self.filters @ spectrum
        peak = mel.amax((1, 2), keepdim=True).clamp_min(1e-10)
        mel = torch.log((mel / peak).clamp_min(1e-8))
        energy = (spectrum.sum(1) + 1e-9).log()
        floor = energy.kthvalue(12, dim=1).values[:, None]
        top = energy.amax(1, keepdim=True)
        weight = ((energy - torch.maximum(floor + 0.7, top - 6.5)) / 3).clamp(0, 1)
        cum = weight.cumsum(1)
        total = cum[:, -1:]
        left = (cum < total * 0.015).sum(1).float()
        right = (cum < total * 0.985).sum(1).float()
        center = (left + right) * 0.5
        span = (right - left + 17).clamp(36, 110)
        center = torch.where(total[:, 0] > 0.01, center, 50.0)
        if augment:
            rand = torch.rand((len(x), 5), device=self.device, generator=self.gen)
            center = center + (rand[:, 0] - 0.5) * 6
            span = span * (0.86 + rand[:, 1] * 0.28)
            freq = torch.arange(64, device=self.device)[None, :]
            freq = (
                freq * (0.95 + 0.10 * rand[:, 2:3])
                + (rand[:, 3:4] - 0.5) * 2.6 * (1 - torch.exp(-freq / 7))
            ).clamp(0, 63)
            i = freq.long()
            j = i[:, :, None].expand(-1, -1, mel.size(2))
            mel = torch.lerp(
                mel.gather(1, j), mel.gather(1, (j + 1).clamp_max(63)),
                (freq - i)[:, :, None],
            )
        pos = self.time_axis / 95 - 0.5
        if augment:
            pos = pos + (rand[:, 4:5] - 0.5) * 0.17 * (1 - 4 * pos.square())
        pos = (center[:, None] + span[:, None] * pos).clamp(0, mel.size(2) - 1)
        idx = pos.long()[:, None].expand(-1, 64, -1)
        aligned = torch.lerp(
            mel.gather(2, idx), mel.gather(2, (idx + 1).clamp_max(mel.size(2) - 1)),
            (pos - pos.long())[:, None],
        )
        cep = self.dct @ aligned
        cep = cep - 0.72 * cep.mean(2, keepdim=True)
        return cep.transpose(1, 2).contiguous()

    def _patch(self, cep, view):
        return cep[:, self.patch_indices[view]].flatten(2)

    @staticmethod
    def _posterior(z, model):
        linear, quadratic, offset = model[-3:]
        return (z @ linear + z.square() @ quadratic + offset).softmax(-1)

    @staticmethod
    def _terms(mu, var, prior):
        prec = var.reciprocal()
        return (
            (mu * prec).T.contiguous(),
            (-0.5 * prec).T.contiguous(),
            prior.log() - 0.5 * (mu.square() * prec + var.log()).sum(1),
        )

    def _learn_views(self, X, rng):
        ids = rng.choice(len(X), min(6400, len(X)), replace=False)
        cep = torch.cat([
            self._spectrum(X[ids[i:i + 128]]) for i in range(0, len(ids), 128)
        ])
        self.models = []
        for view, (_, dim, count) in enumerate(self.specs):
            p = self._patch(cep, view).flatten(0, 1)
            mean = p.mean(0)
            p -= mean
            scale = p.std(0).clamp_min(0.01)
            p /= scale
            values, vectors = torch.linalg.eigh(p.T @ p / len(p))
            project = vectors[:, -dim:] / values[-dim:].clamp_min(0.0001).sqrt()
            z = p @ project
            project = project / scale[:, None]
            del p
            subset = torch.randperm(len(z), device=self.device, generator=self.gen)
            mu = z[subset[:count]].clone()
            warm = z[subset[:min(64000, len(z))]]
            for _ in range(8):
                group = (warm @ mu.T - 0.5 * mu.square().sum(1)).argmax(1)
                hits = torch.bincount(group, minlength=count)
                sums = torch.zeros_like(mu).index_add_(0, group, warm)
                mu = torch.where(hits[:, None] > 0, sums / hits.clamp_min(1)[:, None], mu)
            var = torch.ones_like(mu)
            prior = var.new_full((count,), 1 / count)
            z2 = z.square()
            for _ in range(22):
                prob = self._posterior(z, self._terms(mu, var, prior))
                hits = prob.sum(0).clamp_min(0.001)
                mu = (prob.T @ z) / hits[:, None]
                var = ((prob.T @ z2) / hits[:, None] - mu.square()).clamp_min(0.035)
                prior = hits / hits.sum()
            self.models.append(
                (mean, project, mu, var, prior, *self._terms(mu, var, prior))
            )

    def _features(self, cep, view):
        model = self.models[view]
        mean, project, mu, var, prior = model[:5]
        z = (self._patch(cep, view) - mean) @ project
        prob = self._posterior(z, model)
        b, t, k = prob.shape
        weights = (prob[:, None] * self.pool[None, :, :, None]).transpose(2, 3)
        weights = weights.reshape(b, -1, t)
        sums = weights @ torch.cat((z, z.square()), dim=-1)
        sums = sums.reshape(b, 7, k, -1)
        first, second = sums.chunk(2, dim=-1)
        n = weights.sum(2).reshape(b, 7, k, 1)
        diff = first - n * mu
        f = diff / (var * prior[:, None]).sqrt()
        s = ((second - mu * (first + diff)) / var - n) / (2 * prior[:, None]).sqrt()
        h = torch.cat((f, s), dim=-1).flatten(2)
        h = self._unit(h.sign() * h.abs().sqrt())
        h[:, 1:3] *= math.sqrt(0.68)
        h[:, 3:] *= math.sqrt(0.48)
        return (h.flatten(1) / math.sqrt(4.28)).half()

    def _kernel(self, cep):
        kernel = None
        for v, bank in enumerate(self.banks):
            cosine = (self._features(cep, v) @ bank.T).float()
            part = (cosine * 3.4 - 3.4).exp() + 0.12 * cosine
            if kernel is None:
                kernel = part
            else:
                kernel += part
        return kernel / len(self.banks)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self._setup()
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self._learn_views(X_train, rng)
        n = len(y_train)
        m = min(18432, n)
        ids = rng.choice(n, m, replace=False)
        self.banks = [
            torch.empty((m, 7 * 2 * dim * count), device=self.device, dtype=torch.float16)
            for _, dim, count in self.specs
        ]
        for i in range(0, m, 96):
            cep = self._spectrum(X_train[ids[i:i + 96]])
            for v, bank in enumerate(self.banks):
                bank[i:i + len(cep)] = self._features(cep, v)

        gram = torch.empty((m, m), device=self.device, dtype=torch.float64)
        for i in range(0, m, 256):
            block = None
            for bank in self.banks:
                sim = (bank[i:i + 256] @ bank.T).float()
                part = (sim * 3.4 - 3.4).exp() + 0.12 * sim
                block = part if block is None else block + part
            gram[i:i + len(block)] = block * (0.36 / len(self.banks))
        gram.diagonal().add_(0.025)
        rhs = gram.new_zeros((m, 35))
        targets = torch.eye(35, device=self.device, dtype=torch.float64)[
            torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        ]
        for epoch in range(3):
            for start in range(0, n, 768):
                end = min(n, start + 768)
                rows = torch.cat([
                    self._kernel(self._spectrum(X_train[i:min(i + 96, end)], epoch > 0))
                    for i in range(start, end, 96)
                ]).double()
                gram.addmm_(rows.T, rows)
                rhs.addmm_(rows.T, targets[start:end])
        factor = torch.linalg.cholesky(gram)
        self.coef = torch.cholesky_solve(rhs, factor)
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 16):
            chunk = X[i:i + 16]
            size = len(chunk)
            if size < 16:
                padded = np.empty((16, 16000), dtype=np.int16)
                padded[:size] = chunk
                padded[size:] = chunk[-1]
                chunk = padded
            kernel = self._kernel(self._spectrum(chunk))
            result[i:i + size] = (kernel.double() @ self.coef).argmax(1)[:size].cpu().numpy()
        return result
