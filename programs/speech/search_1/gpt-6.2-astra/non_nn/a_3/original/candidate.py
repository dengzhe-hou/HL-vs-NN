import math
import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _signed_root(x):
    return _unit(x.sign() * x.abs().sqrt())


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")

    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        self.frames = torch.arange(100, device=d)
        self.time = self.frames.float()
        self.freq = torch.arange(56, device=d, dtype=torch.float32)
        edges = 700 * torch.expm1(torch.linspace(
            math.log1p(45 / 700), math.log1p(7800 / 700), 58, device=d
        ))
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        self.filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-6)
        self.indices = []
        for offsets in ((-4, -2, 0, 2, 4), (-12, -8, -4, 0, 4, 8, 12),
                        (-7, -3, 0, 3, 7)):
            idx = self.frames[:, None] + torch.tensor(offsets, device=d)
            self.indices.append(idx.clamp(0, 99))
        self.band_indices = (torch.arange(5, device=d)[:, None] * 10
                             + torch.arange(16, device=d))
        self.centers = (torch.arange(4, device=d) + 0.5) / 4
        self.dense_centers = (torch.arange(20, device=d) + 0.5) / 20

    def _spectra(self, samples):
        a = torch.as_tensor(np.ascontiguousarray(samples), device=self.device).float()
        a *= 1 / 32768
        a = torch.cat((0.04 * a[:, :1], a[:, 1:] - 0.96 * a[:, :-1]), dim=1)
        power = torch.stft(a, 512, 160, 400, self.window, center=True,
                           pad_mode="constant", return_complex=True)
        mel = (self.filters @ power[:, :, :100].abs().square()).transpose(1, 2).contiguous()
        energy = mel.mean(2)
        floor = energy.kthvalue(11, dim=1).values[:, None]
        mass = (energy - floor - 0.003 * energy.amax(1, keepdim=True)).clamp_min(0).sqrt()
        total = mass.sum(1, keepdim=True)
        cdf = mass.cumsum(1)
        left = (cdf < 0.018 * total).sum(1).float()
        right = (cdf < 0.982 * total).sum(1).float()
        center = torch.where(total[:, 0] > 1e-8, 0.5 * (left + right), 49.5)
        width = (right - left + 13).clamp(35, 102)
        mel = (mel + 1e-7 + 0.000025 * mel.amax((1, 2), keepdim=True)).log()
        return mel, center, width

    def _align(self, spec, augment=False, warp=0):
        mel, center, width = spec
        n = len(mel)
        if augment or warp:
            batch = torch.arange(n, device=self.device)[:, None]
            if augment:
                params = torch.as_tensor(self.rng.uniform(-1, 1, (n, 6)).astype(np.float32),
                                         device=self.device)
                f = self.freq[None] * (1 + 0.055 * params[:, :1]) + 1.45 * params[:, 1:2]
            else:
                f = (self.freq[None] + warp * (0.65 + 0.013 * self.freq)).expand(n, -1)
            f = f.clamp(0, 55)
            ix = f.long()
            ft = mel.transpose(1, 2)
            mel = torch.lerp(ft[batch, ix], ft[batch, (ix + 1).clamp_max(55)],
                             (f - ix)[:, :, None]).transpose(1, 2)
            if augment:
                speed = 1 + 0.16 * params[:, 2:3]
                rel = self.time[None] - center[:, None]
                bend = 0.08 * params[:, 5:6] * rel.abs()
                t = (rel * speed + center[:, None] + bend).clamp(0, 99)
                ix = t.long()
                mel = torch.lerp(mel[batch, ix], mel[batch, (ix + 1).clamp_max(99)],
                                 (t - ix)[:, :, None])
                width = width / speed[:, 0] * (1 + 0.075 * params[:, 3])
                center = center + 2.8 * params[:, 4]
        pos = (self.time[None] - center[:, None]) / width[:, None] + 0.5
        active = torch.exp(-0.5 * ((pos - 0.5).abs() / 0.54).pow(6))
        mean = (active[:, :, None] * mel).sum(1, keepdim=True)
        mean /= active.sum(1, keepdim=True)[:, :, None].clamp_min(1)
        mel = mel - 0.68 * mean - 0.32 * mean.mean(2, keepdim=True)
        return mel.contiguous(), pos, active

    def _patches(self, mel, stream, sampled=False):
        idx = self.indices[stream]
        if sampled:
            idx = idx[1::3]
        if stream < 2:
            return mel[:, idx].flatten(2)
        bands = mel[:, :, self.band_indices].permute(0, 2, 1, 3)
        return bands[:, :, idx].flatten(3)

    def _update_score(self, model):
        mu, var, prior = model["mu"], model["var"], model["prior"]
        model["linear"] = (mu / var).T.contiguous()
        model["quadratic"] = (-0.5 / var).T.contiguous()
        model["offset"] = prior.log() - 0.5 * (mu.square() / var + var.log()).sum(1)

    def _posterior(self, z, model):
        return (z @ model["linear"] + z.square() @ model["quadratic"]
                + model["offset"]).softmax(-1)

    def _learn(self, X):
        ids = self.rng.choice(len(X), min(len(X), 4200), replace=False)
        spectra = []
        for start in range(0, len(ids), 96):
            spec = self._spectra(X[ids[start:start + 96]])
            spectra.append(self._align(spec)[0])
        mel = torch.cat(spectra)
        del spectra
        self.models = []
        for stream, (dim, components) in enumerate(((32, 48), (32, 48), (18, 32))):
            data = self._patches(mel if stream < 2 else mel[::3], stream, sampled=True)
            data = data.reshape(-1, data.shape[-1])
            mean = data.mean(0)
            data -= mean
            val, vec = torch.linalg.eigh(data.T @ data / len(data))
            proj = (vec[:, -dim:] / val[-dim:].clamp_min(0.01).sqrt()).contiguous()
            z = (data @ proj).contiguous()
            del data
            k = min(components, len(z))
            centers = z[self.rng.choice(len(z), k, replace=False)].clone()
            codes = torch.arange(k, device=self.device)
            for _ in range(9):
                nearest = (2 * (z @ centers.T) - centers.square().sum(1)).argmax(1)
                p = (nearest[:, None] == codes).float()
                count = p.sum(0)[:, None]
                centers = torch.where(count > 0, (p.T @ z) / count.clamp_min(1), centers)
            model = dict(mean=mean, proj=proj, mu=centers, var=torch.ones_like(centers),
                         prior=z.new_full((k,), 1 / k))
            z2 = z.square()
            for _ in range(23):
                self._update_score(model)
                p = self._posterior(z, model)
                count = p.sum(0).clamp_min(0.01)
                mu = p.T @ z / count[:, None]
                model.update(mu=mu, prior=count / count.sum(),
                             var=(p.T @ z2 / count[:, None] - mu.square()).clamp_min(0.055))
            self._update_score(model)
            self.models.append(model)

    def _fisher(self, patches, weights, model):
        z = (patches - model["mean"]) @ model["proj"]
        p = self._posterior(z, model)
        batch, frames, components = p.shape
        pools = weights.shape[-1]
        wp = (weights.transpose(1, 2)[:, :, :, None] * p[:, None]).transpose(2, 3)
        wp = wp.reshape(batch, pools * components, frames)
        n = wp.sum(-1).reshape(batch, pools, components, 1)
        s = (wp @ z).reshape(batch, pools, components, -1)
        t = (wp @ z.square()).reshape_as(s)
        mu, var = model["mu"], model["var"]
        prior = model["prior"][:, None].clamp_min(0.001).sqrt()
        residual = s - n * mu
        first = residual / (var.sqrt() * prior)
        second = ((t - mu * (s + residual)) / var - n) / (math.sqrt(2) * prior)
        return _signed_root(torch.cat((first, second), -1).flatten(2))

    def _features(self, spec, augment=False, warp=0):
        mel, pos, active = self._align(spec, augment, warp)
        temporal = torch.exp(-0.5 * ((pos[:, :, None] - self.centers) / 0.163).square())
        w = torch.cat((active[:, :, None], temporal * active[:, :, None]), 2)
        w = w / w.sum(1, keepdim=True).clamp_min(0.01)
        groups = []
        for stream, model in enumerate(self.models):
            patches = self._patches(mel, stream)
            if stream < 2:
                block = self._fisher(patches, w, model)
            else:
                bw = w[:, None, :, 1:].expand(-1, 5, -1, -1).reshape(-1, 100, 4)
                block = self._fisher(patches.flatten(0, 1), bw, model)
            groups.append(_unit(block.reshape(len(mel), -1)).half())
        dense_w = torch.exp(-0.5 * ((pos[:, :, None] - self.dense_centers) / 0.049).square())
        dense_w /= dense_w.sum(1, keepdim=True).clamp_min(0.001)
        pooled = dense_w.transpose(1, 2) @ mel
        dense = torch.cat((_unit(pooled.flatten(1)), _unit(pooled.diff(dim=1).flatten(1))), 1)
        groups.append(_unit(dense).half())
        return groups

    def _kernel(self, groups):
        sim = None
        for x, anchor, weight in zip(groups, self.anchors, (0.29, 0.28, 0.22, 0.21)):
            dot = torch.mm(x, anchor.T, out_dtype=torch.float32)
            if sim is None:
                sim = dot.mul_(weight)
            else:
                sim.add_(dot, alpha=weight)
        return sim.sub_(1).mul_(5.0).exp_()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.rng = np.random.default_rng(seed)
        self._setup()
        self._learn(X_train)
        n = len(y_train)
        ids = self.rng.choice(n, min(n, 22528), replace=False)
        self.anchors = []
        for start in range(0, len(ids), 80):
            group = self._features(self._spectra(X_train[ids[start:start + 80]]))
            if not self.anchors:
                self.anchors = [x.new_empty((len(ids), x.shape[1])) for x in group]
            for bank, x in zip(self.anchors, group):
                bank[start:start + len(x)].copy_(x)
        sizes = [self.anchors[i].shape[1] for i in (0, 1)] + [len(ids)]
        grams = [torch.zeros((s, s), device=self.device) for s in sizes]
        targets = [g.new_zeros((len(g), 35)) for g in grams]
        for start in range(0, len(ids), 192):
            sl = slice(start, start + 192)
            grams[-1][sl] = 0.12 * self._kernel([x[sl] for x in self.anchors])
        labels = torch.as_tensor(y_train, device=self.device).long()
        eye = torch.eye(35, device=self.device, dtype=torch.float16)
        for epoch in range(4):
            order = self.rng.permutation(n)
            for start in range(0, n, 800):
                batch = order[start:start + 800]
                chunks = [[], [], []]
                for i in range(0, len(batch), 80):
                    spec = self._spectra(X_train[batch[i:i + 80]])
                    group = self._features(spec, augment=epoch > 0)
                    chunks[0].append(group[0])
                    chunks[1].append(group[1])
                    chunks[2].append(self._kernel(group).half())
                y = eye[labels[batch]]
                for gram, rhs, parts in zip(grams, targets, chunks):
                    x = torch.cat(parts)
                    gram.add_(torch.mm(x.T, x, out_dtype=torch.float32))
                    rhs.add_(torch.mm(x.T, y, out_dtype=torch.float32))
        self.coefs = []
        for i, penalty in enumerate((1.25, 1.25, 0.10)):
            gram = grams[i].double()
            grams[i] = None
            gram.diagonal().add_(penalty)
            factor = torch.linalg.cholesky(gram)
            del gram
            self.coefs.append(torch.cholesky_solve(targets[i].double(), factor).float())
            del factor
        return self

    def _score(self, groups):
        linear = groups[0].float() @ self.coefs[0] + groups[1].float() @ self.coefs[1]
        nonlinear = self._kernel(groups).half().float() @ self.coefs[2]
        return 0.16 * linear + 0.68 * nonlinear

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        outputs = []
        for start in range(0, len(X), 4):
            batch = X[start:start + 4]
            n = len(batch)
            if n < 4:
                batch = np.concatenate((batch, np.repeat(batch[-1:], 4 - n, axis=0)))
            spec = self._spectra(batch)
            score = self._score(self._features(spec))
            for warp in (-1, 1):
                score.add_(self._score(self._features(spec, warp=warp)), alpha=0.55)
            outputs.append(score[:n].argmax(1))
        return torch.cat(outputs).cpu().numpy()
