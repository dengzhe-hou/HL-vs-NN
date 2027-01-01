import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def _images(self, x):
        if isinstance(x, torch.Tensor):
            x = x.to(self.device)
        else:
            x = torch.as_tensor(np.ascontiguousarray(x), device=self.device)
        if x.ndim == 3:
            x = x.unsqueeze(0)
        return x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _patches(self, x, kind):
        if kind == 2:
            left = torch.cat((x[:, :, :, :1], x[:, :, :, :-1]), dim=3)
            right = torch.cat((x[:, :, :, 1:], x[:, :, :, -1:]), dim=3)
            top = torch.cat((x[:, :, :1], x[:, :, :-1]), dim=2)
            bottom = torch.cat((x[:, :, 1:], x[:, :, -1:]), dim=2)
            dx, dy = right - left, bottom - top
            channel = (dx.square() + dy.square()).argmax(1, keepdim=True)
            dx, dy = dx.gather(1, channel), dy.gather(1, channel)
            magnitude = (dx.square() + dy.square()).sqrt()
            angle = torch.atan2(dy, dx) * (4.0 / math.pi)
            offsets = (angle - self.angles + 4.0).remainder(8.0) - 4.0
            hist = (1.0 - offsets.abs()).clamp_min_(0).mul_(magnitude)
            cells = hist.reshape(-1, 8, 16, 2, 16, 2).mean((3, 5))
            color = x.reshape(-1, 3, 16, 2, 16, 2).mean((3, 5))
            cells = torch.cat((cells.clamp_min(0).sqrt(), color * 0.55), 1)
            return cells.unfold(2, 4, 1).unfold(3, 4, 1).permute(
                0, 2, 3, 1, 4, 5
            ).reshape(len(x), 169, -1)

        side = (6, 10)[kind]
        p = x.unfold(2, side, 2).unfold(3, side, 2)
        p = p.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, 3, side * side)
        color = p.mean(-1, keepdim=True)
        p = p - color
        contrast = (p.square().mean((-1, -2), keepdim=True) + 0.0016).rsqrt()
        detail = (p * contrast).flatten(2)
        return torch.cat((detail, (color.squeeze(-1) - 0.5) * 7.0), -1)

    def _learn(self, sample, kind):
        mean = sample.mean(0)
        sample = sample - mean
        cov = sample.T @ sample / len(sample)
        val, vec = torch.linalg.eigh(cov)
        dims = min(64, sample.shape[1])
        val, vec = val[-dims:].flip((0,)), vec[:, -dims:].flip((1,))
        floor = 0.035 * val.mean()
        projection = vec * (val.clamp_min(0) + floor + 1e-7).rsqrt()
        z = sample @ projection
        del sample

        unit = self._unit(z)
        k = min(768, len(z))
        centers = unit[self._perm(len(z))[:k]].clone()
        for _ in range(18):
            ids = self._perm(len(z))[:32768]
            points = unit[ids]
            labels = (points.half() @ centers.T.contiguous().half()).argmax(1)
            sums = torch.zeros_like(centers)
            sums.index_add_(0, labels, points)
            centers = torch.where(
                sums.norm(dim=1, keepdim=True) > 1e-6,
                self._unit(sums),
                points[:k],
            )

        z = z[:, :24].contiguous()
        k = min(48, len(z))
        mu = z[self._perm(len(z))[:k]].clone()
        variance = z.var(0, unbiased=False).clamp_min(0.03).expand_as(mu).clone()
        weight = torch.full((k,), 1.0 / k, device=self.device)
        for iteration in range(22):
            points = z[self._perm(len(z))[:49152]]
            inverse = variance.reciprocal()
            bias = weight.log() - 0.5 * (
                variance.log() + mu.square() * inverse
            ).sum(1)
            logits = points @ (mu * inverse).T - 0.5 * points.square() @ inverse.T
            q = ((logits + bias) / (1.4 if iteration < 4 else 1.0)).softmax(1)
            mass = q.sum(0)
            denom = mass.clamp_min(1e-6)[:, None]
            new_mu = q.T @ points / denom
            new_var = (q.T @ points.square() / denom - new_mu.square()).clamp_min(0.045)
            alive = mass[:, None] >= 2
            mu = torch.where(alive, new_mu, points[:k])
            variance = torch.where(alive, new_var, torch.ones_like(mu))
            weight = mass.clamp_min(2)
            weight = weight / weight.sum()

        grid = (14, 12, 13)[kind]
        coord = (torch.arange(grid, device=self.device) + 0.5) / grid
        yy, xx = torch.meshgrid(coord, coord, indexing="ij")
        def pools(n):
            loc = (torch.arange(n, device=self.device) + 0.5) / n
            wy = (1 - n * (yy.flatten()[None] - loc[:, None]).abs()).clamp_min(0)
            wx = (1 - n * (xx.flatten()[None] - loc[:, None]).abs()).clamp_min(0)
            a = (wy[:, None] * wx[None]).reshape(n * n, -1)
            return a / a.sum(1, keepdim=True)

        inverse = variance.reciprocal()
        return (
            mean, projection, centers.T.contiguous().half(),
            (mu * inverse).T.contiguous(), inverse.T.contiguous(),
            weight.log() - 0.5 * (variance.log() + mu.square() * inverse).sum(1),
            mu, inverse.sqrt(), weight.rsqrt(), pools(3),
            torch.cat((pools(1), pools(2))),
        )

    def _perm(self, n):
        return torch.randperm(n, device=self.device, generator=self.generator)

    def _encode(self, x, kind):
        mean, proj, centers, mi, inv, bias, mu, scale, prior, pool, regions = self.models[kind]
        z = (self._patches(x, kind) - mean) @ proj
        sim = (self._unit(z).half() @ centers).float()
        threshold = sim.amax(-1, keepdim=True) * 0.48
        code = (sim - threshold).clamp_min_(0)
        pooled = (pool @ code).clamp_min_(0).sqrt_()
        pooled = self._unit(self._unit(pooled).flatten(1))

        z = z[:, :, :mu.shape[1]].contiguous()
        sq = z.square()
        q = (z @ mi - 0.5 * (sq @ inv) + bias).softmax(-1)
        weighted = (q[:, None] * regions[None, :, :, None]).transpose(2, 3)
        mass = weighted.sum(-1, keepdim=True)
        first = weighted @ z[:, None]
        second = weighted @ sq[:, None]
        second = ((second - 2 * mu * first + mu.square() * mass) * scale.square() - mass)
        first = (first - mu * mass) * scale
        fv = torch.cat((first, second * 0.70710678), -1) * prior[:, None]
        fv = fv.flatten(2)
        fv = self._unit(fv.sign() * fv.abs().sqrt())
        fv = self._unit(fv.flatten(1))
        return torch.cat((pooled * math.sqrt(0.55), fv * math.sqrt(0.45)), 1)

    def _feature(self, images, kind):
        x = self._images(images)
        a, b = self._encode(torch.cat((x, x.flip((3,)))), kind).chunk(2)
        return self._unit(a + b).half()

    @staticmethod
    def _kernel(sim):
        sim = sim.float().clamp_(-1, 1)
        sq = sim.square()
        return 0.25 * sim + 0.45 * sq * sim + 0.30 * sq.square() * sq

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self.angles = torch.arange(8, device=self.device)[None, :, None, None]
        y = np.asarray(y_train).reshape(-1)
        self.classes, labels = np.unique(y, return_inverse=True)
        rng = np.random.default_rng(seed)
        n = len(y)
        self.models = []
        self.bank = []
        gram = torch.zeros((n, n), device=self.device)
        for kind in range(3):
            sampled = []
            indices = rng.permutation(n)[:4096]
            for start in range(0, len(indices), 64):
                x = self._images(X_train[indices[start:start + 64]])
                p = self._patches(x, kind)
                pos = torch.randint(p.shape[1], (len(x), 32), device=self.device,
                                    generator=self.generator)
                sampled.append(p[torch.arange(len(x), device=self.device)[:, None], pos])
            local = torch.cat(sampled).flatten(0, 1)
            del sampled
            self.models.append(self._learn(local, kind))
            del local
            for start in range(0, n, 64):
                feat = self._feature(X_train[start:start + 64], kind)
                if start == 0:
                    bank = torch.empty((n, feat.shape[1]), dtype=torch.float16,
                                       device=self.device)
                bank[start:start + len(feat)].copy_(feat)
            self.bank.append(bank)
            for start in range(0, n, 384):
                row = slice(start, min(n, start + 384))
                gram[row].add_(self._kernel(bank[row] @ bank.T), alpha=1.0 / 3)
        targets = torch.as_tensor(labels, device=self.device)
        rhs = torch.zeros((n, len(self.classes)), device=self.device)
        rhs.scatter_(1, targets[:, None], 1.0)
        self.prior = rhs.mean(0)
        rhs -= self.prior
        gram.diagonal().add_(0.12)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(rhs, factor)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if X.ndim == 3:
            X = X[None]
        output = np.empty(len(X), dtype=self.classes.dtype)
        for start in range(0, len(X), 64):
            images = X[start:start + 64]
            scores = self.prior.expand(len(images), -1).clone()
            for kind, bank in enumerate(self.bank):
                f = self._feature(images, kind)
                scores.add_(self._kernel(f @ bank.T) @ self.alpha, alpha=1.0 / 3)
            output[start:start + len(images)] = self.classes[scores.argmax(1).cpu().numpy()]
        return output
