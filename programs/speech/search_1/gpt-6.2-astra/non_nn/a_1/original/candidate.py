import math
import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _fisher_normalize(x):
    return _unit(x.sign() * x.abs().sqrt())


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")

    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        self.time = torch.arange(100, device=d, dtype=torch.float32)
        self.freq = torch.arange(56, device=d, dtype=torch.float32)
        edges = 700 * torch.expm1(torch.linspace(
            math.log1p(45 / 700), math.log1p(7800 / 700), 58, device=d
        ))
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        self.filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-6)
        self.patch_indices = []
        for offsets in ((-4, -2, 0, 2, 4), (-12, -8, -4, 0, 4, 8, 12),
                        (-6, -3, 0, 3, 6)):
            idx = self.time.long()[:, None] + torch.tensor(offsets, device=d)
            self.patch_indices.append(idx.clamp(0, 99))
        self.bands = torch.arange(20, device=d)[None] + torch.tensor(
            [0, 12, 24, 36], device=d
        )[:, None]
        self.centers = (torch.arange(4, device=d) + 0.5) / 4
        self.dense_centers = (torch.arange(18, device=d) + 0.5) / 18

    def _spectra(self, samples, augment=False, views=False):
        a = torch.as_tensor(np.ascontiguousarray(samples), device=self.device).float()
        a *= 1 / 32768
        a = torch.cat((0.04 * a[:, :1], a[:, 1:] - 0.96 * a[:, :-1]), 1)
        power = torch.stft(a, 512, 160, 400, self.window, center=True,
                           pad_mode="constant", return_complex=True)
        mel = (self.filters @ power[:, :, :100].abs().square()).transpose(1, 2).contiguous()
        energy = mel.mean(2)
        floor = energy.kthvalue(11, dim=1).values[:, None]
        peak = energy.amax(1, keepdim=True)
        mass = (energy - floor - 0.003 * peak).clamp_min(0).sqrt()
        total = mass.sum(1, keepdim=True)
        cdf = mass.cumsum(1)
        left = (cdf < 0.018 * total).sum(1).float()
        right = (cdf < 0.982 * total).sum(1).float()
        center = torch.where(total[:, 0] > 1e-8, (left + right) / 2, 49.5)
        width = (right - left + 13).clamp(35, 102)
        mel = (mel + 1e-7 + 0.000025 * mel.amax((1, 2), keepdim=True)).log()

        if views or augment:
            if views:
                mel = mel.repeat(3, 1, 1)
                center = center.repeat(3)
                width = width.repeat(3)
                shifts = mel.new_tensor([0, -0.55, 0.55]).repeat_interleave(len(a))
                f = self.freq[None] * (1 + 0.038 * shifts[:, None]) + shifts[:, None]
                speed = 1 + 0.045 * shifts
            else:
                params = torch.as_tensor(
                    self.rng.uniform(-1, 1, (len(a), 6)).astype(np.float32),
                    device=self.device
                )
                f = self.freq[None] * (1 + 0.06 * params[:, :1]) + 1.45 * params[:, 1:2]
                speed = 1 + 0.16 * params[:, 2]
            f = f.clamp(0, 55)
            idx = f.long()
            batch = torch.arange(len(mel), device=self.device)[:, None]
            m = mel.transpose(1, 2)
            mel = torch.lerp(m[batch, idx], m[batch, (idx + 1).clamp_max(55)],
                             (f - idx)[:, :, None]).transpose(1, 2)
            relative_time = self.time[None] - center[:, None]
            t = relative_time * speed[:, None] + center[:, None]
            if augment:
                t += (2.5 * params[:, 5:6] *
                      torch.sin(relative_time * (math.pi / 45)))
            t = t.clamp(0, 99)
            idx = t.long()
            mel = torch.lerp(mel[batch, idx], mel[batch, (idx + 1).clamp_max(99)],
                             (t - idx)[:, :, None])
            width = width / speed
            if augment:
                width = width * (1 + 0.075 * params[:, 3])
                center = center + 3.0 * params[:, 4]

        pos = (self.time[None] - center[:, None]) / width[:, None] + 0.5
        active = torch.exp(-0.5 * ((pos - 0.5).abs() / 0.54).pow(6))
        mean = (mel * active[:, :, None]).sum(1, keepdim=True)
        mean /= active.sum(1, keepdim=True)[:, :, None].clamp_min(1)
        return mel - 0.68 * mean - 0.32 * mean.mean(2, keepdim=True), pos, active

    def _patches(self, mel, stream, sample_frames=False):
        idx = self.patch_indices[stream]
        if sample_frames:
            idx = idx[1::3]
        if stream < 2:
            return mel[:, idx].flatten(2)
        bands = mel[:, :, self.bands].permute(0, 2, 1, 3)
        patches = bands[:, :, idx].flatten(3)
        return patches.reshape(-1, len(idx), patches.size(-1))

    def _set_score(self, model):
        mu, var, pi = model["mu"], model["var"], model["pi"]
        model["score"] = (
            (mu / var).T.contiguous(), (-0.5 / var).T.contiguous(),
            pi.log() - 0.5 * (mu.square() / var + var.log()).sum(1)
        )

    def _posterior(self, z, model):
        linear, quadratic, offset = model["score"]
        return (z @ linear + z.square() @ quadratic + offset).softmax(-1)

    def _learn(self, X):
        ids = self.rng.choice(len(X), min(4096, len(X)), replace=False)
        mel = torch.cat([self._spectra(X[ids[i:i + 96]])[0]
                         for i in range(0, len(ids), 96)])
        self.models = []
        for stream, (dim, components) in enumerate(((32, 48), (32, 48), (20, 32))):
            subset = mel if stream < 2 else mel[:2048]
            patches = self._patches(subset, stream, True).flatten(0, 1)
            mean = patches.mean(0)
            patches -= mean
            val, vec = torch.linalg.eigh(patches.T @ patches / len(patches))
            proj = (vec[:, -dim:] / val[-dim:].clamp_min(0.01).sqrt()).contiguous()
            z = (patches @ proj).contiguous()
            del patches
            k = min(components, len(z))
            centers = z[self.rng.choice(len(z), k, replace=False)].clone()
            component_ids = torch.arange(k, device=self.device)
            for _ in range(9):
                assignments = (2 * (z @ centers.T) - centers.square().sum(1)).argmax(1)
                p = (assignments[:, None] == component_ids).float()
                counts = p.sum(0)
                centers = torch.where(counts[:, None] > 0,
                                      (p.T @ z) / counts[:, None].clamp_min(1), centers)
            model = dict(mean=mean, proj=proj, mu=centers, var=torch.ones_like(centers),
                         pi=z.new_full((k,), 1 / k))
            z2 = z.square()
            for _ in range(24):
                self._set_score(model)
                p = self._posterior(z, model)
                counts = p.sum(0).clamp_min(0.01)
                mu = (p.T @ z) / counts[:, None]
                model.update(mu=mu, pi=counts / counts.sum(),
                             var=((p.T @ z2) / counts[:, None] - mu.square()).clamp_min(0.055))
            self._set_score(model)
            self.models.append(model)

    def _features(self, samples, augment=False, views=False):
        mel, pos, active = self._spectra(samples, augment, views)
        temporal = torch.exp(-0.5 * ((pos[:, :, None] - self.centers) / 0.163).square())
        weights = torch.cat((active[:, :, None], temporal * active[:, :, None]), 2)
        weights /= weights.sum(1, keepdim=True).clamp_min(0.01)
        groups = []
        for stream, model in enumerate(self.models):
            z = (self._patches(mel, stream) - model["mean"]) @ model["proj"]
            p = self._posterior(z, model)
            w = weights if stream < 2 else weights[:, :, 1:].repeat_interleave(4, dim=0)
            wp = (w.transpose(1, 2)[:, :, :, None] * p[:, None]).transpose(2, 3)
            wp = wp.reshape(len(z), -1, 100)
            shape = (len(z), w.size(2), p.size(-1), z.size(-1))
            n = wp.sum(-1).reshape(*shape[:-1], 1)
            s = (wp @ z).reshape(shape)
            t = (wp @ z.square()).reshape(shape)
            mu, var = model["mu"], model["var"]
            prior = model["pi"][:, None].clamp_min(0.001).sqrt()
            first = (s - n * mu) / (var.sqrt() * prior)
            second = ((t - 2 * mu * s + n * mu.square()) / var - n) / (math.sqrt(2) * prior)
            block = _fisher_normalize(torch.cat((first, second), -1).flatten(2))
            groups.append(_unit(block.reshape(len(mel), -1)).half())
        w = torch.exp(-0.5 * ((pos[:, :, None] - self.dense_centers) / 0.055).square())
        pooled = (w / w.sum(1, keepdim=True).clamp_min(0.001)).transpose(1, 2) @ mel
        dense = torch.cat((_unit(pooled.flatten(1)), _unit(pooled.diff(dim=1).flatten(1))), 1)
        groups.append(_unit(dense).half())
        return groups

    def _kernel(self, groups):
        sim = None
        for x, anchor, weight in zip(groups, self.anchors, (0.28, 0.32, 0.21, 0.19)):
            v = torch.mm(x, anchor.T, out_dtype=torch.float32)
            if sim is None:
                sim = v.mul_(weight)
            else:
                sim.add_(v, alpha=weight)
        return torch.exp(4.6 * (sim - 1))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.rng = np.random.default_rng(seed)
        self._setup()
        self._learn(X_train)
        labels_np = np.asarray(y_train, dtype=np.int64)
        n = len(labels_np)
        counts = np.bincount(labels_np, minlength=35)
        probability = counts[labels_np].astype(np.float64) ** -0.45
        anchor_ids = self.rng.choice(n, min(n, 16384), replace=False,
                                     p=probability / probability.sum())
        self.anchors = []
        for i in range(0, len(anchor_ids), 96):
            ids = anchor_ids[i:i + 96]
            groups = self._features(X_train[ids])
            if not self.anchors:
                self.anchors = [g.new_empty((len(anchor_ids), g.shape[1])) for g in groups]
            for dest, g in zip(self.anchors, groups):
                dest[i:i + len(ids)] = g

        sizes = [self.anchors[0].size(1), self.anchors[1].size(1), len(anchor_ids)]
        grams = [torch.zeros((s, s), device=self.device) for s in sizes]
        rhs = [g.new_zeros((len(g), 35)) for g in grams]
        for i in range(0, len(anchor_ids), 256):
            sl = slice(i, i + 256)
            grams[-1][sl] = 0.075 * self._kernel([x[sl] for x in self.anchors])
        targets = torch.eye(35, device=self.device, dtype=torch.float16)[
            torch.as_tensor(labels_np, device=self.device)
        ]
        for epoch in range(3):
            order = self.rng.permutation(n)
            for start in range(0, n, 768):
                ids = order[start:start + 768]
                blocks = [[], [], []]
                for j in range(0, len(ids), 96):
                    groups = self._features(X_train[ids[j:j + 96]], augment=epoch > 0)
                    blocks[0].append(groups[0])
                    blocks[1].append(groups[1])
                    blocks[2].append(self._kernel(groups).half())
                y = targets[ids]
                for g, r, chunks in zip(grams, rhs, blocks):
                    x = torch.cat(chunks)
                    g.add_(torch.mm(x.T, x, out_dtype=torch.float32))
                    r.add_(torch.mm(x.T, y, out_dtype=torch.float32))
        self.coefs = []
        for j, penalty in enumerate((1.15, 1.15, 0.075)):
            grams[j].diagonal().add_(penalty)
            factor = torch.linalg.cholesky(grams[j])
            grams[j] = None
            self.coefs.append(torch.cholesky_solve(rhs[j], factor))
            del factor
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        results = []
        for i in range(0, len(X), 8):
            chunk = X[i:i + 8]
            count = len(chunk)
            if count < 8:
                chunk = np.concatenate((chunk, np.repeat(chunk[-1:], 8 - count, axis=0)))
            groups = self._features(chunk, views=True)
            scores = 0.19 * (groups[0].float() @ self.coefs[0])
            scores += 0.21 * (groups[1].float() @ self.coefs[1])
            scores += 0.60 * (self._kernel(groups).half().float() @ self.coefs[2])
            original, lower, upper = scores.reshape(3, 8, 35).unbind(0)
            results.append((2 * original + lower + upper)[:count].argmax(1))
        return torch.cat(results).cpu().numpy()
