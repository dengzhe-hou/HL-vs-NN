import math
import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _fisher(first, second):
    x = torch.cat((first, second), dim=-1).flatten(-2)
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
        self.offsets = [
            torch.tensor(v, device=d) for v in
            ((-4, -2, 0, 2, 4), (-12, -8, -4, 0, 4, 8, 12), (-6, -3, 0, 3, 6))
        ]
        self.local_times = self.time.long()[::2]
        self.band_centers = torch.arange(7, device=d) * 7 + 7
        self.pool_centers = (torch.arange(4, device=d) + 0.5) / 4
        self.dense_centers = (torch.arange(20, device=d) + 0.5) / 20
        band_pos = (self.band_centers - 0.5) / 55
        centers = (torch.arange(3, device=d) + 0.5) / 3
        band_pool = torch.exp(-0.5 * ((band_pos[None] - centers[:, None]) / 0.19).square())
        self.band_pool = band_pool / band_pool.sum(1, keepdim=True)

    def _spectra(self, samples, view):
        x = torch.as_tensor(np.ascontiguousarray(samples), device=self.device).float()
        x *= 1 / 32768
        x = torch.cat((0.04 * x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]), dim=1)
        power = torch.stft(
            x, 512, 160, 400, self.window, center=True, pad_mode="constant",
            return_complex=True
        )[:, :, :100].abs().square()
        mel = (self.filters @ power).transpose(1, 2).contiguous()
        energy = mel.mean(2)
        base = energy.kthvalue(11, dim=1).values[:, None]
        mass = (energy - base - 0.003 * energy.amax(1, keepdim=True)).clamp_min(0).sqrt()
        total = mass.sum(1, keepdim=True)
        cdf = mass.cumsum(1)
        left = (cdf < 0.018 * total).sum(1)
        right = (cdf < 0.982 * total).sum(1)
        center = torch.where(total[:, 0] > 1e-8, (left + right) * 0.5, 49.5)
        width = (right - left + 13).clamp(35, 102).float()
        mel = (mel + 1e-7 + 0.000025 * mel.amax((1, 2), keepdim=True)).log()
        if view:
            n = len(x)
            if view == "train":
                params = torch.as_tensor(
                    self.rng.uniform(-1, 1, (n, 6)).astype(np.float32), device=self.device
                )
            else:
                params = mel.new_tensor(view).expand(n, -1)
            f = (self.freq * (1 + 0.065 * params[:, :1]) + 1.4 * params[:, 1:2]).clamp(0, 55)
            batch = torch.arange(n, device=self.device)[:, None]
            idx = f.long()
            m = mel.transpose(1, 2)
            mel = torch.lerp(
                m[batch, idx], m[batch, (idx + 1).clamp_max(55)], (f - idx)[:, :, None]
            ).transpose(1, 2)
            speed = 1 + 0.15 * params[:, 2:3]
            rel = self.time - center[:, None]
            bend = 0.055 * params[:, 5:6] * rel.abs()
            t = (rel * speed + bend + center[:, None]).clamp(0, 99)
            idx = t.long()
            mel = torch.lerp(
                mel[batch, idx], mel[batch, (idx + 1).clamp_max(99)], (t - idx)[:, :, None]
            )
            width = width / speed[:, 0] * (1 + 0.07 * params[:, 3])
            center = center + 2.8 * params[:, 4]
        pos = (self.time - center[:, None]) / width[:, None] + 0.5
        active = torch.exp(-0.5 * ((pos - 0.5).abs() / 0.54).pow(6))
        mean = (mel * active[:, :, None]).sum(1, keepdim=True)
        mean /= active.sum(1, keepdim=True)[:, :, None].clamp_min(1)
        return mel - 0.68 * mean - 0.32 * mean.mean(2, keepdim=True), pos, active

    def _patches(self, mel, stream, times):
        idx = (times[:, None] + self.offsets[stream]).clamp(0, 99)
        x = mel[:, idx]
        if stream < 2:
            return x.flatten(2)
        x = x.unfold(-1, 14, 7).transpose(2, 3).flatten(-2)
        return x - 0.8 * x.mean(-1, keepdim=True)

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
        indices = self.rng.choice(len(X), min(len(X), 4096), replace=False)
        mel = torch.cat([
            self._spectra(X[indices[i:i + 96]], None)[0]
            for i in range(0, len(indices), 96)
        ])
        self.models = []
        for stream, (dim, components) in enumerate(((32, 48), (32, 48), (20, 24))):
            times = self.time.long()[1::3] if stream < 2 else self.time.long()[2::8]
            chunks = []
            for part in mel.split(128):
                patches = self._patches(part, stream, times)
                patches = patches.reshape(-1, patches.shape[-1])
                chunks.append(patches if stream < 2 else patches[::2].contiguous())
            patches = torch.cat(chunks)
            del chunks
            mean = patches.mean(0)
            patches -= mean
            eigenvalues, vectors = torch.linalg.eigh(patches.T @ patches / len(patches))
            proj = (vectors[:, -dim:] / eigenvalues[-dim:].clamp_min(0.01).sqrt()).contiguous()
            z = patches @ proj
            del patches
            k = min(components, len(z))
            centers = z[self.rng.choice(len(z), k, replace=False)].clone()
            cluster_ids = torch.arange(k, device=self.device)
            for _ in range(8):
                assignments = (2 * z @ centers.T - centers.square().sum(1)).argmax(1)
                p = (assignments[:, None] == cluster_ids).float()
                counts = p.sum(0)
                centers = torch.where(
                    counts[:, None] > 0, (p.T @ z) / counts[:, None].clamp_min(1), centers
                )
            model = dict(mean=mean, proj=proj, mu=centers, var=torch.ones_like(centers),
                         pi=z.new_full((k,), 1 / k))
            z2 = z.square()
            for _ in range(24):
                self._set_score(model)
                p = self._posterior(z, model)
                counts = p.sum(0).clamp_min(0.01)
                mu = p.T @ z / counts[:, None]
                model.update(mu=mu, pi=counts / counts.sum(),
                             var=(p.T @ z2 / counts[:, None] - mu.square()).clamp_min(0.055))
            self._set_score(model)
            self.models.append(model)

    def _encode_stream(self, mel, weights, stream, model):
        local = stream == 2
        times = self.local_times if local else self.time.long()
        z = (self._patches(mel, stream, times) - model["mean"]) @ model["proj"]
        if local:
            weights = weights[:, ::2]
            weights = weights / weights.sum(1, keepdim=True).clamp_min(0.001)
            weights = (weights.transpose(1, 2)[:, :, None, :, None] *
                       self.band_pool[None, None, :, None, :]).flatten(1, 2).flatten(2)
            z = z.flatten(1, 2)
        else:
            weights = weights.transpose(1, 2)
        p = self._posterior(z, model)
        wp = (weights[:, :, :, None] * p[:, None]).transpose(2, 3)
        shape = wp.shape[:3]
        wp = wp.flatten(1, 2)
        n = wp.sum(-1).reshape(*shape, 1)
        s = (wp @ z).reshape(*shape, -1)
        t = (wp @ z.square()).reshape_as(s)
        mu, var = model["mu"], model["var"]
        prior = model["pi"][:, None].clamp_min(0.001).sqrt()
        first = (s - n * mu) / (var.sqrt() * prior)
        second = ((t - 2 * mu * s + n * mu.square()) / var - n) / (math.sqrt(2) * prior)
        return _unit(_fisher(first, second).flatten(1)).half()

    def _features(self, X, view=None):
        mel, pos, active = self._spectra(X, view)
        temporal = torch.exp(-0.5 * ((pos[:, :, None] - self.pool_centers) / 0.163).square())
        weights = torch.cat((active[:, :, None], temporal * active[:, :, None]), 2)
        weights /= weights.sum(1, keepdim=True).clamp_min(0.01)
        groups = [
            self._encode_stream(mel, weights, stream, model)
            for stream, model in enumerate(self.models)
        ]
        w = torch.exp(-0.5 * ((pos[:, :, None] - self.dense_centers) / 0.05).square())
        w /= w.sum(1, keepdim=True).clamp_min(0.001)
        pooled = w.transpose(1, 2) @ mel
        dense = torch.cat((_unit(pooled.flatten(1)), _unit(pooled.diff(dim=1).flatten(1))), 1)
        groups.append(_unit(dense).half())
        return groups

    def _kernel(self, groups):
        sim = None
        for x, anchor, weight in zip(groups, self.anchors, (0.29, 0.31, 0.22, 0.18)):
            v = torch.mm(x, anchor.T, out_dtype=torch.float32)
            if sim is None:
                sim = v.mul_(weight)
            else:
                sim.add_(v, alpha=weight)
        return torch.exp(4.5 * (sim - 1))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.rng = np.random.default_rng(seed)
        self._setup()
        self._learn(X_train)
        n = len(X_train)
        anchors = self.rng.choice(n, min(n, 15360), replace=False)
        parts = [[], [], [], []]
        for i in range(0, len(anchors), 64):
            for dest, features in zip(parts, self._features(X_train[anchors[i:i + 64]])):
                dest.append(features)
        self.anchors = [torch.cat(v) for v in parts]
        del parts
        dims = [x.shape[1] for x in self.anchors[:3]] + [len(anchors)]
        grams = [torch.zeros((d, d), device=self.device) for d in dims]
        targets = [g.new_zeros((len(g), 35)) for g in grams]
        for i in range(0, len(anchors), 256):
            sl = slice(i, i + 256)
            grams[-1][sl] = 0.075 * self._kernel([a[sl] for a in self.anchors])
        eye = torch.eye(35, device=self.device, dtype=torch.float16)
        labels = torch.as_tensor(y_train, device=self.device).long()
        for epoch in range(4):
            order = self.rng.permutation(n)
            for start in range(0, n, 768):
                ids = order[start:start + 768]
                blocks = [[], [], [], []]
                for i in range(0, len(ids), 64):
                    group = self._features(X_train[ids[i:i + 64]], "train" if epoch else None)
                    for dest, features in zip(blocks, group[:3]):
                        dest.append(features)
                    blocks[-1].append(self._kernel(group).half())
                y = eye[labels[ids]]
                for gram, target, chunks in zip(grams, targets, blocks):
                    x = torch.cat(chunks)
                    gram.add_(torch.mm(x.T, x, out_dtype=torch.float32))
                    target.add_(torch.mm(x.T, y, out_dtype=torch.float32))
        self.coefs = []
        for i, penalty in enumerate((1.35, 1.35, 1.65, 0.085)):
            grams[i].diagonal().add_(penalty)
            factor = torch.linalg.cholesky(grams[i])
            self.coefs.append(torch.cholesky_solve(targets[i], factor).contiguous())
            grams[i] = None
            del factor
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
            total = None
            for view, weight in (
                (None, 0.5),
                ((0.45, 0.12, -0.38, 0, 0, 0), 0.25),
                ((-0.45, -0.12, 0.38, 0, 0, 0), 0.25)
            ):
                group = self._features(chunk, view)
                score = 0.55 * (self._kernel(group).half().float() @ self.coefs[3])
                for x, coef, alpha in zip(group, self.coefs, (0.16, 0.18, 0.11)):
                    score.addmm_(x.float(), coef, alpha=alpha)
                if total is None:
                    total = score.mul_(weight)
                else:
                    total.add_(score, alpha=weight)
            results.append(total[:count].argmax(1))
        return torch.cat(results).cpu().numpy()
