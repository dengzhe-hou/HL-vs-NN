import math

import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32

    def _images(self, images):
        if isinstance(images, torch.Tensor):
            x = images.to(self.device)
        else:
            x = torch.as_tensor(np.ascontiguousarray(images), device=self.device)
        return x.permute(0, 3, 1, 2).float().mul_(1.0 / 255)

    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min(1e-12).rsqrt()

    def _indices(self, n, limit):
        return torch.randperm(n, device=self.device, generator=self.gen)[:limit]

    def _cells(self, x):
        dx = torch.cat((x[..., 1:2] - x[..., :1],
                        0.5 * (x[..., 2:] - x[..., :-2]),
                        x[..., -1:] - x[..., -2:-1]), dim=3)
        dy = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        0.5 * (x[:, :, 2:] - x[:, :, :-2]),
                        x[:, :, -1:] - x[:, :, -2:-1]), dim=2)
        channel = (dx.square() + dy.square()).argmax(1, keepdim=True)
        gx = dx.gather(1, channel)
        gy = dy.gather(1, channel)
        magnitude = (gx.square() + gy.square()).sqrt()
        phase = torch.atan2(gy, gx) * (8 / math.pi)
        dist = (phase - self.angles + 8).remainder_(16).sub_(8)
        signed = (1 - dist.abs()).clamp_min_(0) * magnitude
        maps = torch.cat((signed[:, :8] + signed[:, 8:], 0.5 * signed,
                          0.25 * (x - 0.5)), dim=1)
        return maps.reshape(len(x), 27, 16, 2, 16, 2).mean((3, 5))

    def _local(self, x, mode, cells=None):
        if mode < 2:
            size = (6, 10)[mode]
            p = x.unfold(2, size, 2).unfold(3, size, 2)
            p = p.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, 3 * size * size)
            p = p - p.mean(-1, keepdim=True)
            return p * (p.square().mean(-1, keepdim=True) + 0.004).rsqrt()

        if cells is None:
            cells = self._cells(x)
        if mode == 2:
            p = cells.unfold(2, 4, 1).unfold(3, 4, 1)
        else:
            smooth = 0.25 * (cells[:, :, :-1, :-1] + cells[:, :, :-1, 1:]
                             + cells[:, :, 1:, :-1] + cells[:, :, 1:, 1:])
            p = smooth.unfold(2, 7, 1).unfold(3, 7, 1)[..., ::2, ::2]
        p = p.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, 432)
        return p * (p.square().mean(-1, keepdim=True) + 0.00016).rsqrt()

    def _pool(self, side, grids):
        coord = (torch.arange(side, device=self.device) + 0.5) / side
        rows = []
        for grid in grids:
            centers = (torch.arange(grid, device=self.device) + 0.5) / grid
            w = (1 - grid * (centers[:, None] - coord).abs()).clamp_min_(0)
            w = w / w.sum(1, keepdim=True)
            rows.append((w[:, None, :, None] * w[None, :, None, :]).flatten(2)
                        .reshape(grid * grid, side * side))
        return torch.cat(rows)

    @staticmethod
    def _gaussian(mu, var, prior):
        linear = (mu / var).T.contiguous()
        quad = (-0.5 / var).T.contiguous()
        bias = prior.clamp_min(1e-10).log() - 0.5 * (mu.square() / var + var.log()).sum(1)
        return linear, quad, bias

    def _learn(self, images, mode):
        parts = []
        for i in range(0, len(images), 32):
            p = self._local(self._images(images[i:i + 32]), mode)
            side = math.isqrt(p.shape[1])
            p = p.flatten(0, 1)
            parts.append(p[self._indices(len(p), 1536)])
        data = torch.cat(parts)
        del parts
        mean = data.mean(0)
        data -= mean
        eigen, axes = torch.linalg.eigh(data.T @ data / len(data))
        dim = min((84, 112, 96, 104)[mode], len(eigen))
        eigen = eigen[-dim:].flip((0,)).clamp_min_(0)
        projection = axes[:, -dim:].flip((1,)) * (eigen + 0.035 * eigen.mean() + 0.001).rsqrt()
        data = data @ projection
        unit = self._unit(data)
        centers = unit[self._indices(len(unit), 896)].clone()
        for _ in range(18):
            sample = unit[self._indices(len(unit), 49152)]
            sums = torch.zeros_like(centers)
            for chunk in sample.split(4096):
                index = (chunk @ centers.T).argmax(1)
                sums.index_add_(0, index, chunk)
            centers = self._unit(torch.where(sums.square().sum(1, keepdim=True) > 0,
                                             sums, centers))

        s = data[self._indices(len(data), 65536), :24].contiguous()
        s2 = s.square()
        mu = s[self._indices(len(s), 40)].clone()
        var = s.var(0, unbiased=False).clamp_min(0.06).expand_as(mu).clone()
        prior = torch.full((len(mu),), 1 / len(mu), device=self.device)
        for _ in range(26):
            linear, quad, bias = self._gaussian(mu, var, prior)
            q = (s @ linear + s2 @ quad + bias).softmax(1)
            counts = q.sum(0).clamp_min_(1e-5)
            mu = (q.T @ s) / counts[:, None]
            var = ((q.T @ s2) / counts[:, None] - mu.square()).clamp_min_(0.06)
            prior = counts / counts.sum()
        linear, quad, bias = self._gaussian(mu, var, prior)
        return (mean, projection, centers.T.contiguous(), linear, quad, bias,
                mu, var.rsqrt(), prior.clamp_min(0.001).rsqrt(),
                self._pool(side, (1, 2, 3)), self._pool(side, (2,)))

    def _features(self, x, mode, cells):
        (mean, proj, centers, linear, quad, bias, mu, invstd,
         invroot, pool, regions) = self.models[mode]
        z = (self._local(x, mode, cells) - mean) @ proj
        cos = self._unit(z) @ centers
        code = (cos - (0.13, 0.12, 0.14, 0.14)[mode]).clamp_min_(0).square_()
        hist = self._unit((pool @ code).clamp_min_(0).sqrt_()).flatten(1)
        s = z[..., :mu.shape[1]].contiguous()
        s2 = s.square()
        q = (s @ linear + s2 @ quad + bias).softmax(-1)
        weighted = regions[None, :, :, None] * q[:, None]
        qt = weighted.transpose(-1, -2)
        m0 = weighted.sum(2).unsqueeze(-1)
        m1 = qt @ s[:, None]
        m2 = qt @ s2[:, None]
        f1 = (m1 - m0 * mu) * invstd
        f2 = (m2 - 2 * mu * m1 + m0 * mu.square()) * invstd.square() - m0
        fv = torch.cat((f1, f2 * math.sqrt(0.5)), -1) * invroot[:, None]
        fv = self._unit((fv.sign() * fv.abs().sqrt()).flatten(2)).flatten(1)
        return torch.cat((hist * math.sqrt(0.72 / pool.shape[0]),
                          fv * math.sqrt(0.28 / regions.shape[0])), dim=1).to(self.storage)

    def _views(self, x):
        views = torch.cat((x, x.flip((3,))), dim=0)
        cells = self._cells(views)
        return [self._features(views, m, cells) for m in range(4)]

    def _kernel(self, views, start, end):
        individual = None
        joint = None
        for query, bank, scale, weight in zip(views, self.bank, self.scales, self.mix):
            dots = (query @ bank[2 * start:2 * end].T).float()
            n = len(query) // 2
            sim = dots.reshape(2, n, end - start, 2)
            same = (sim[0, :, :, 0] + sim[1, :, :, 1]) * 0.5
            cross = (sim[0, :, :, 1] + sim[1, :, :, 0]) * 0.5
            aligned = torch.stack((same, cross)).sub_(1).mul_(scale)
            if joint is None:
                joint = aligned * weight
                individual = aligned.exp_().sum(0).mul_(weight)
            else:
                joint.add_(aligned, alpha=weight)
                individual.add_(aligned.exp_().sum(0), alpha=weight)
        return individual.mul_(0.30).add_(joint.exp_().sum(0), alpha=0.20)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.angles = torch.arange(16, device=self.device).reshape(1, 16, 1, 1)
        idx = np.random.default_rng(seed).permutation(n)[:3072]
        sample = X_train[idx]
        self.models = [self._learn(sample, mode) for mode in range(4)]
        self.mix = (0.27, 0.25, 0.26, 0.22)
        self.bank = []
        self.scales = []
        for i in range(0, n, 32):
            features = self._views(self._images(X_train[i:i + 32]))
            for m, feature in enumerate(features):
                a, b = feature.chunk(2)
                if i == 0:
                    self.bank.append(torch.empty((2 * n, feature.shape[1]),
                                                 dtype=self.storage, device=self.device))
                out = self.bank[m][2 * i:2 * (i + len(a))]
                out[::2].copy_(a)
                out[1::2].copy_(b)
        del features
        idx = 2 * self._indices(n, 768)
        for bank in self.bank:
            selected = bank[idx].float()
            dist = 1 - (selected * selected.roll(1, 0)).sum(1).mean().item()
            self.scales.append(1.65 / max(0.05, dist))
        del selected

        gram = torch.empty((n, n), device=self.device)
        for i in range(0, n, 512):
            end = min(i + 512, n)
            views = [torch.cat((bank[2 * i:2 * end:2], bank[2 * i + 1:2 * end:2]))
                     for bank in self.bank]
            for j in range(0, end, 2048):
                stop = min(end, j + 2048)
                gram[i:end, j:stop] = self._kernel(views, j, stop)
        gram.diagonal().add_(0.035)
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, torch.as_tensor(labels, dtype=torch.long, device=self.device)[:, None], 1)
        self.prior = target.mean(0)
        target -= self.prior
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(target, factor)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        outputs = []
        for i in range(0, len(X), 32):
            features = self._views(self._images(X[i:i + 32]))
            kernel = self._kernel(features, 0, len(self.alpha))
            outputs.append((kernel @ self.alpha + self.prior).argmax(1))
        return self.classes[torch.cat(outputs).cpu().numpy()]
