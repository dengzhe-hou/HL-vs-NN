import math
import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _power_normalize(x):
    return _unit(x.sign() * x.abs().sqrt())


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")

    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        self.time = torch.arange(100, device=d, dtype=torch.float32)
        self.freq = torch.arange(56, device=d, dtype=torch.float32)
        edges = 700 * torch.expm1(
            torch.linspace(math.log1p(45 / 700), math.log1p(7800 / 700), 58, device=d)
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        self.filters /= self.filters.sum(1, keepdim=True).clamp_min(1e-6)
        self.offsets = [
            torch.tensor(v, device=d) for v in ((-4, -2, 0, 2, 4), (-12, -8, -4, 0, 4, 8, 12))
        ]
        self.pool_centers = torch.tensor([0.125, 0.375, 0.625, 0.875], device=d)
        self.dense_centers = (torch.arange(18, device=d) + 0.5) / 18

    def _spectra(self, samples, augment):
        a = torch.as_tensor(np.ascontiguousarray(samples), device=self.device).float()
        a *= 1 / 32768
        a = torch.cat((a[:, :1] * 0.04, a[:, 1:] - 0.96 * a[:, :-1]), 1)
        power = torch.stft(
            a, 512, 160, 400, self.window, center=True, pad_mode="constant",
            return_complex=True
        )[:, :, :100].abs().square()
        mel = (self.filters @ power).transpose(1, 2).contiguous()
        energy = mel.mean(2)
        floor = energy.kthvalue(11, dim=1).values[:, None]
        peak = energy.amax(1, keepdim=True)
        mass = (energy - floor - 0.003 * peak).clamp_min(0).sqrt()
        total = mass.sum(1, keepdim=True)
        cdf = mass.cumsum(1)
        left = (cdf < 0.018 * total).sum(1).float()
        right = (cdf < 0.982 * total).sum(1).float()
        center = (left + right) * 0.5
        width = (right - left + 13).clamp(35, 102)
        center = torch.where(total[:, 0] > 1e-8, center, 49.5)
        mel = (mel + 1e-7 + 0.000025 * mel.amax((1, 2), keepdim=True)).log()

        if augment:
            n = len(a)
            params = torch.as_tensor(
                self.rng.uniform(-1, 1, (n, 5)).astype(np.float32), device=self.device
            )
            f = (self.freq[None] * (1 + 0.054 * params[:, :1])
                 + 1.3 * params[:, 1:2]).clamp(0, 55)
            idx = f.long()
            batch = torch.arange(n, device=self.device)[:, None]
            m = mel.transpose(1, 2)
            mel = torch.lerp(
                m[batch, idx], m[batch, (idx + 1).clamp_max(55)],
                (f - idx)[:, :, None]
            ).transpose(1, 2)
            speed = 1 + 0.14 * params[:, 2:3]
            t = ((self.time[None] - center[:, None]) * speed + center[:, None]).clamp(0, 99)
            idx = t.long()
            mel = torch.lerp(
                mel[batch, idx], mel[batch, (idx + 1).clamp_max(99)], (t - idx)[:, :, None]
            )
            width = width / speed[:, 0] * (1 + 0.065 * params[:, 3])
            center = center + 2.8 * params[:, 4]

        pos = (self.time[None] - center[:, None]) / width[:, None] + 0.5
        active = torch.exp(-0.5 * ((pos - 0.5).abs() / 0.54).pow(6))
        mean = (mel * active[:, :, None]).sum(1, keepdim=True)
        mean /= active.sum(1, keepdim=True)[:, :, None].clamp_min(1)
        mel = mel - 0.68 * mean - 0.32 * mean.mean(2, keepdim=True)
        return mel, pos, active

    def _patches(self, mel, stream, times):
        offsets = self.offsets[stream]
        idx = (times[:, None] + offsets).clamp(0, 99)
        return mel[:, idx, :].flatten(2)

    def _posterior(self, z, model):
        linear, quadratic, offset = model["score"]
        return (z @ linear + z.square() @ quadratic + offset).softmax(-1)

    def _set_score(self, model):
        mu, var, pi = model["mu"], model["var"], model["pi"]
        model["score"] = (
            (mu / var).T.contiguous(),
            (-0.5 / var).T.contiguous(),
            pi.log() - 0.5 * (mu.square() / var + var.log()).sum(1)
        )

    def _learn(self, X):
        indices = self.rng.choice(len(X), min(len(X), 3600), replace=False)
        spectra = []
        for i in range(0, len(indices), 96):
            m, _, _ = self._spectra(X[indices[i:i + 96]], False)
            spectra.append(m)
        mel = torch.cat(spectra)
        del spectra
        self.models = []
        for stream in range(2):
            patches = self._patches(mel, stream, self.time.long()[1::3]).flatten(0, 1)
            mean = patches.mean(0)
            patches -= mean
            cov = patches.T @ patches / len(patches)
            val, vec = torch.linalg.eigh(cov)
            proj = (vec[:, -32:].flip((1,)) /
                    val[-32:].flip((0,)).clamp_min(0.01).sqrt())
            z = (patches @ proj).contiguous()
            del patches
            k = min(48, len(z))
            centers = z[self.rng.choice(len(z), k, replace=False)].clone()
            for _ in range(8):
                assignments = (2 * z @ centers.T - centers.square().sum(1)).argmax(1)
                p = (assignments[:, None] == torch.arange(k, device=self.device)).float()
                counts = p.sum(0)
                centers = torch.where(
                    counts[:, None] > 0, (p.T @ z) / counts[:, None].clamp_min(1), centers
                )
            model = dict(mean=mean, proj=proj, mu=centers, var=torch.ones_like(centers),
                         pi=z.new_full((k,), 1 / k))
            z2 = z.square()
            for _ in range(22):
                self._set_score(model)
                p = self._posterior(z, model)
                counts = p.sum(0).clamp_min(0.01)
                mu = p.T @ z / counts[:, None]
                model.update(mu=mu, pi=counts / counts.sum(),
                             var=(p.T @ z2 / counts[:, None] - mu.square()).clamp_min(0.055))
            self._set_score(model)
            self.models.append(model)

    def _features(self, X, augment=False):
        mel, pos, active = self._spectra(X, augment)
        temporal = torch.exp(-0.5 * ((pos[:, :, None] - self.pool_centers) / 0.163).square())
        weights = torch.cat((active[:, :, None], temporal * active[:, :, None]), 2)
        weights /= weights.sum(1, keepdim=True).clamp_min(0.01)
        groups = []
        for stream, model in enumerate(self.models):
            z = (self._patches(mel, stream, self.time.long()) - model["mean"]) @ model["proj"]
            p = self._posterior(z, model)
            wp = (weights.transpose(1, 2)[:, :, :, None] * p[:, None]).transpose(2, 3)
            wp = wp.reshape(len(X), -1, 100)
            n = wp.sum(-1).reshape(len(X), 5, -1, 1)
            s = (wp @ z).reshape(len(X), 5, -1, 32)
            t = (wp @ z.square()).reshape_as(s)
            mu, var = model["mu"], model["var"]
            prior = model["pi"][:, None].clamp_min(0.001).sqrt()
            first = (s - n * mu) / (var.sqrt() * prior)
            second = ((t - 2 * mu * s + n * mu.square()) / var - n) / (1.414214 * prior)
            block = _power_normalize(torch.cat((first, second), -1).flatten(2))
            groups.append(_unit(block.flatten(1)).half())
        w = torch.exp(-0.5 * ((pos[:, :, None] - self.dense_centers) / 0.055).square())
        w = w / w.sum(1, keepdim=True).clamp_min(0.001)
        pooled = w.transpose(1, 2) @ mel
        dense = torch.cat((_unit(pooled.flatten(1)), _unit(pooled.diff(dim=1).flatten(1))), 1)
        groups.append(_unit(dense).half())
        return groups

    def _kernel(self, groups):
        sim = None
        for x, anchor, weight in zip(groups, self.anchors, (0.37, 0.37, 0.26)):
            v = torch.mm(x, anchor.T, out_dtype=torch.float32)
            if sim is None:
                sim = v.mul_(weight)
            else:
                sim.add_(v, alpha=weight)
        return torch.exp(4.8 * (sim - 1))

    def _solve(self, gram, rhs, penalty):
        gram.diagonal().add_(penalty)
        factor = torch.linalg.cholesky(gram)
        return torch.cholesky_solve(rhs, factor)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.rng = np.random.default_rng(seed)
        self._setup()
        self._learn(X_train)
        n = len(X_train)
        anchor_idx = self.rng.choice(n, min(14336, n), replace=False)
        parts = [[], [], []]
        for i in range(0, len(anchor_idx), 96):
            for dest, x in zip(parts, self._features(X_train[anchor_idx[i:i + 96]])):
                dest.append(x)
        self.anchors = [torch.cat(v) for v in parts]
        del parts
        sizes = [self.anchors[0].shape[1], self.anchors[1].shape[1], len(anchor_idx)]
        grams = [torch.zeros((s, s), device=self.device) for s in sizes]
        targets = [g.new_zeros((len(g), 35)) for g in grams]
        for i in range(0, len(anchor_idx), 256):
            sl = slice(i, i + 256)
            grams[2][sl] = 0.07 * self._kernel([x[sl] for x in self.anchors])
        labels = torch.as_tensor(y_train, device=self.device).long()
        eye = torch.eye(35, device=self.device)
        for epoch in range(3):
            order = self.rng.permutation(n)
            for start in range(0, n, 768):
                ids = order[start:start + 768]
                blocks = [[], [], []]
                for i in range(0, len(ids), 96):
                    features = self._features(X_train[ids[i:i + 96]], epoch > 0)
                    blocks[0].append(features[0])
                    blocks[1].append(features[1])
                    blocks[2].append(self._kernel(features).half())
                y = eye[labels[ids]].half()
                for g, target, chunks in zip(grams, targets, blocks):
                    x = torch.cat(chunks)
                    g.add_(torch.mm(x.T, x, out_dtype=torch.float32))
                    target.add_(torch.mm(x.T, y, out_dtype=torch.float32))
        self.coefs = []
        for j, penalty in enumerate((1.15, 1.15, 0.075)):
            self.coefs.append(self._solve(grams[j], targets[j], penalty))
            grams[j] = None
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        results = []
        for i in range(0, len(X), 4):
            chunk = X[i:i + 4]
            count = len(chunk)
            if count < 4:
                chunk = np.concatenate((chunk, np.repeat(chunk[-1:], 4 - count, axis=0)))
            groups = self._features(chunk)
            score = 0.23 * (groups[0].float() @ self.coefs[0])
            score += 0.23 * (groups[1].float() @ self.coefs[1])
            score += 0.54 * (self._kernel(groups).half().float() @ self.coefs[2])
            results.append(score[:count].argmax(1))
        return torch.cat(results).cpu().numpy()
