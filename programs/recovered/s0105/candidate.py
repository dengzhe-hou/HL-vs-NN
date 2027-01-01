import math

import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _images(self, x):
        if isinstance(x, torch.Tensor):
            x = x.to(self.device)
        else:
            x = torch.as_tensor(np.ascontiguousarray(x), device=self.device)
        return x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min(1e-12).rsqrt()

    def _local(self, x, mode):
        if mode == 2:
            dx = torch.cat((x[:, :, :, 1:2] - x[:, :, :, :1],
                            (x[:, :, :, 2:] - x[:, :, :, :-2]) * 0.5,
                            x[:, :, :, -1:] - x[:, :, :, -2:-1]), 3)
            dy = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                            (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                            x[:, :, -1:] - x[:, :, -2:-1]), 2)
            mag2 = dx.square() + dy.square()
            channel = mag2.argmax(1, keepdim=True)
            gx = dx.gather(1, channel)
            gy = dy.gather(1, channel)
            mag = (gx.square() + gy.square()).clamp_min(1e-12).sqrt()
            phase = torch.atan2(gy, gx) * (8.0 / math.pi)
            dist = (phase - self.angles + 8.0).remainder(16.0) - 8.0
            signed = (1.0 - dist.abs()).clamp_min_(0) * mag
            unsigned = signed[:, :8] + signed[:, 8:]
            maps = torch.cat((unsigned, 0.5 * signed, 0.25 * (x - 0.5)), 1)
            cells = maps.reshape(len(x), 27, 16, 2, 16, 2).mean((3, 5))
            p = cells.unfold(2, 4, 1).unfold(3, 4, 1)
            p = p.permute(0, 2, 3, 1, 4, 5).reshape(len(x), 169, -1)
            return p * (p.square().mean(-1, keepdim=True) + 0.00016).rsqrt()
        size = (6, 10)[mode]
        p = x.unfold(2, size, 2).unfold(3, size, 2)
        p = p.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, 3 * size * size)
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.004).rsqrt()

    def _pool(self, side, grids):
        a = (torch.arange(side, device=self.device) + 0.5) / side
        rows = []
        for grid in grids:
            c = (torch.arange(grid, device=self.device) + 0.5) / grid
            w = (1.0 - (a[None] - c[:, None]).abs() * grid).clamp_min(0)
            w = w / w.sum(1, keepdim=True)
            rows.append((w[:, None, :, None] * w[None, :, None, :]).reshape(
                grid * grid, side * side))
        return torch.cat(rows)

    def _indices(self, n, limit):
        return torch.randperm(n, generator=self.gen, device=self.device)[:limit]

    def _learn(self, images, mode):
        parts = []
        for start in range(0, len(images), 32):
            p = self._local(self._images(images[start:start + 32]), mode)
            side = math.isqrt(p.shape[1])
            p = p.flatten(0, 1)
            parts.append(p[self._indices(len(p), min(len(p), 1536))])
        data = torch.cat(parts)
        del parts
        mean = data.mean(0)
        data -= mean
        eigen, axes = torch.linalg.eigh(data.T @ data / len(data))
        dim = min((84, 112, 96)[mode], len(eigen))
        eigen = eigen[-dim:].flip((0,)).clamp_min(0)
        axes = axes[:, -dim:].flip((1,))
        projection = axes * (eigen + 0.035 * eigen.mean() + 0.001).rsqrt()
        data = data @ projection
        unit = self._unit(data)
        k = min(768, len(unit))
        centers = unit[self._indices(len(unit), k)].clone()
        for _ in range(14):
            sample = unit[self._indices(len(unit), 32768)]
            sums = torch.zeros_like(centers)
            for chunk in sample.split(4096):
                assignment = (chunk @ centers.T).argmax(1)
                sums.index_add_(0, assignment, chunk)
            centers = self._unit(torch.where(sums.square().sum(1, keepdim=True) > 0,
                                             sums, centers))
        fd = min(dim, 24)
        s = data[self._indices(len(data), 49152), :fd].contiguous()
        kf = min(32, len(s))
        mu = s[self._indices(len(s), kf)].clone()
        var = s.var(0, unbiased=False).clamp_min(0.05).expand_as(mu).clone()
        pi = torch.full((kf,), 1.0 / kf, device=self.device)
        for _ in range(22):
            linear, quadratic, bias = self._gaussian(mu, var, pi)
            q = (s @ linear + s.square() @ quadratic + bias).softmax(1)
            counts = q.sum(0).clamp_min(1e-5)
            mu = (q.T @ s) / counts[:, None]
            var = ((q.T @ s.square()) / counts[:, None] - mu.square()).clamp_min_(0.06)
            pi = counts / counts.sum()
        linear, quadratic, bias = self._gaussian(mu, var, pi)
        return (mean, projection, centers.T.contiguous(), linear, quadratic, bias,
                mu, var.rsqrt(), pi.clamp_min(0.001).rsqrt(),
                self._pool(side, (1, 2, 3)), self._pool(side, (2,)))

    @staticmethod
    def _gaussian(mu, var, pi):
        return ((mu / var).T.contiguous(), (-0.5 / var).T.contiguous(),
                pi.log() - 0.5 * (mu.square() / var + var.log()).sum(1))

    def _features(self, x, mode):
        (mean, proj, centers, linear, quad, bias, mu, invstd, invroot,
         pool, regions) = self.models[mode]
        z = (self._local(x, mode) - mean) @ proj
        cos = self._unit(z) @ centers
        code = (cos - (0.13, 0.12, 0.14)[mode]).clamp_min_(0).square_()
        hist = (pool @ code).clamp_min_(0).sqrt_()
        hist = self._unit(hist).flatten(1)
        s = z[:, :, :mu.shape[1]].contiguous()
        q = (s @ linear + s.square() @ quad + bias).softmax(-1)
        weighted = regions[None, :, :, None] * q[:, None]
        qt = weighted.transpose(-1, -2)
        m0 = weighted.sum(2).unsqueeze(-1)
        m1 = qt @ s[:, None]
        m2 = qt @ s.square()[:, None]
        f1 = (m1 - m0 * mu) * invstd
        f2 = ((m2 - 2 * mu * m1 + mu.square() * m0) * invstd.square() - m0)
        fv = torch.cat((f1, f2 * (0.5 ** 0.5)), -1) * invroot[:, None]
        fv = fv.sign() * fv.abs().sqrt()
        fv = self._unit(fv.flatten(2)).flatten(1)
        return torch.cat((self._unit(hist) * math.sqrt(0.72),
                          self._unit(fv) * math.sqrt(0.28)), 1)

    def _kernel(self, query, start, stop):
        result = None
        for mode, (a, b) in enumerate(query):
            scale = self.scales[mode]
            u, v = self.bank[mode]
            dots = a @ u[start:stop].T
            dots = dots.float()
            dots.add_((b @ v[start:stop].T).float()).mul_(0.5)
            cross = (a @ v[start:stop].T).float()
            cross.add_((b @ u[start:stop].T).float()).mul_(0.5)
            dots.sub_(1).mul_(scale).exp_()
            cross.sub_(1).mul_(scale).exp_()
            dots.add_(cross).mul_(1 / 6)
            result = dots if result is None else result.add_(dots)
        return result

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.classes, y = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(y)
        self.angles = torch.arange(16, device=self.device).reshape(1, 16, 1, 1)
        sample = X_train[rng.permutation(n)[:2048]]
        self.models = [self._learn(sample, m) for m in range(3)]
        self.bank = []
        self.scales = []
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        for mode in range(3):
            for i in range(0, n, 32):
                x = self._images(X_train[i:i + 32])
                a, b = self._features(torch.cat((x, x.flip((3,)))), mode).chunk(2)
                if i == 0:
                    u = torch.empty((n, a.shape[1]), device=self.device, dtype=self.dtype)
                    v = torch.empty_like(u)
                u[i:i + len(x)].copy_(a)
                v[i:i + len(x)].copy_(b)
            self.bank.append((u, v))
            idx = self._indices(n, min(n, 512))
            sample_features = u[idx].float()
            distance = 1 - (sample_features * sample_features.roll(1, 0)).sum(1).mean()
            self.scales.append(1.65 / max(0.05, distance.item()))
        gram = torch.empty((n, n), dtype=torch.float32, device=self.device)
        for i in range(0, n, 512):
            end = min(i + 512, n)
            query = [(u[i:end], v[i:end]) for u, v in self.bank]
            for j in range(0, end, 4096):
                stop = min(end, j + 4096)
                gram[i:end, j:stop] = self._kernel(query, j, stop)
        gram.diagonal().add_(0.035)
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, torch.as_tensor(y, device=self.device).long()[:, None], 1)
        self.prior = target.mean(0)
        target -= self.prior
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(target, factor)
        return self

    @torch.inference_mode()
    def predict(self, X):
        outputs = []
        for start in range(0, len(X), 16):
            x = self._images(X[start:start + 16])
            views = torch.cat((x, x.flip((3,))))
            query = [self._features(views, mode).to(self.dtype).chunk(2)
                     for mode in range(3)]
            kernel = self._kernel(query, 0, len(self.alpha))
            outputs.append((kernel @ self.alpha + self.prior).argmax(1).cpu().numpy())
        if not outputs:
            return np.empty(0, dtype=self.classes.dtype)
        return self.classes[np.concatenate(outputs)]
