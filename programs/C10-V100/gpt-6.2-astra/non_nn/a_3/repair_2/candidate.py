import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    @staticmethod
    def _image_batch(images):
        if isinstance(images, (list, tuple)) and len(images):
            if torch.is_tensor(images[0]):
                images = torch.stack(images)
            else:
                images = np.stack(images)
        elif not torch.is_tensor(images):
            images = np.asarray(images)
        if images.ndim == 3:
            images = images[None]
        return images

    def _images(self, images):
        if torch.is_tensor(images):
            x = images.to(self.device)
        else:
            images = np.asarray(images)
            if any(stride < 0 for stride in images.strides):
                images = images.copy(order="C")
            x = torch.as_tensor(np.ascontiguousarray(images), device=self.device)
        return x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    @staticmethod
    def _patch(x, size):
        p = x.unfold(2, size, 2).unfold(3, size, 2)
        p = p.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, 3 * size * size)
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.001).rsqrt()

    def _pool(self, side, grids):
        u = (torch.arange(side, device=self.device) + 0.5) / side
        masks = []
        for g in grids:
            centers = (torch.arange(g, device=self.device) + 0.5) / g
            hats = (1 - g * (centers[:, None] - u).abs()).clamp_min_(0)
            w = (hats[:, None, :, None] * hats[None, :, None, :]).reshape(g * g, -1)
            masks.append(w / w.sum(1, keepdim=True))
        return torch.cat(masks).to(self.fast)

    def _sample(self, images, transform, per_image):
        idx = self.rng.choice(len(images), min(4096, len(images)), replace=False)
        parts = []
        for start in range(0, len(idx), 48):
            ids = idx[start:start + 48]
            p = transform(self._images(images[ids]))
            rows = torch.arange(len(p), device=self.device)[:, None]
            cols = torch.as_tensor(
                self.rng.integers(p.shape[1], size=(len(p), per_image)),
                device=self.device,
            )
            parts.append(p[rows, cols].flatten(0, 1).to(self.fast))
        return torch.cat(parts)

    def _basis(self, sample, dim, floor):
        mean = sample.mean(0, dtype=torch.float32)
        cov = torch.zeros((len(mean), len(mean)), device=self.device)
        for chunk in sample.split(4096):
            x = chunk.float() - mean
            cov.addmm_(x.T, x)
        eigen, basis = torch.linalg.eigh(cov / len(sample))
        proj = basis[:, -dim:] * (eigen[-dim:].clamp_min(0) + floor).rsqrt()
        return mean, proj.contiguous()

    def _book(self, sample, dim, floor, count, side):
        mean, proj = self._basis(sample, dim, floor)
        x = torch.cat([
            self._unit((v.float() - mean) @ proj).to(self.fast)
            for v in sample.split(4096)
        ])
        ids = self.rng.choice(len(x), min(count, len(x)), replace=False)
        centers = x[ids].float()
        for _ in range(10):
            sums = torch.zeros_like(centers)
            ct = centers.T.contiguous().to(self.fast)
            for v in x.split(4096):
                nearest = (v @ ct).argmax(1)
                sums.index_add_(0, nearest, v.float())
            centers = torch.where(
                sums.square().sum(1, keepdim=True) > 0, self._unit(sums), centers
            )
        return mean, proj.to(self.fast), centers.T.contiguous().to(self.fast), self._pool(side, (2, 3))

    @staticmethod
    def _gaussian(mu, var, pi):
        inv = var.reciprocal()
        bias = pi.log() - 0.5 * (var.log() + mu.square() * inv).sum(1)
        return (mu * inv).T.contiguous(), (-0.5 * inv).T.contiguous(), bias

    def _fit_fisher(self, sample):
        mean, proj = self._basis(sample, 24, 0.04)
        x = (sample.float() - mean) @ proj
        k = min(64, len(x))
        mu = x[self.rng.choice(len(x), k, replace=False)].clone()
        var = x.var(0, unbiased=False).clamp_min(0.04).expand_as(mu).clone()
        pi = torch.full((k,), 1.0 / k, device=self.device)
        for _ in range(22):
            a, b, bias = self._gaussian(mu, var, pi)
            n = torch.zeros_like(pi)
            first = torch.zeros_like(mu)
            second = torch.zeros_like(mu)
            for v in x.split(8192):
                v2 = v.square()
                q = (v @ a + v2 @ b + bias).softmax(1)
                n += q.sum(0)
                first.addmm_(q.T, v)
                second.addmm_(q.T, v2)
            denom = n[:, None].clamp_min(1e-6)
            new_mu = first / denom
            var = torch.where(
                denom > 1, (second / denom - new_mu.square()).clamp_min(0.035), var
            )
            mu = torch.where(denom > 1, new_mu, mu)
            pi = n.clamp_min(1) / n.clamp_min(1).sum()
        return (
            mean, proj, *self._gaussian(mu, var, pi), mu, var.rsqrt(),
            pi.rsqrt()[:, None], self._pool(14, (2,)).float()
        )

    def _fisher(self, p):
        mean, proj, a, b, bias, mu, invstd, prior, pool = self.fisher
        v = (p - mean) @ proj
        v2 = v.square()
        q = (v @ a + v2 @ b + bias).softmax(-1)
        wt = (q[:, None] * pool[None, :, :, None]).transpose(-1, -2)
        n = wt.sum(-1, keepdim=True)
        s = wt @ v[:, None]
        t = wt @ v2[:, None]
        f = (s - n * mu) * invstd
        h = (t - 2 * s * mu + n * mu.square()) * invstd.square() - n
        fv = torch.cat((f * prior, h * prior * math.sqrt(0.5)), -1)
        fv = fv.sign() * fv.abs().sqrt()
        return self._unit(fv.flatten(2)).flatten(1) * 0.36

    def _coordinates(self, p, book):
        mean, proj, _, _ = book
        return self._unit(((p - mean).to(self.fast) @ proj).float()).to(self.fast)

    def _pooled(self, sim, pool, threshold):
        act = (sim - threshold).clamp_min(0)
        pooled = (pool @ act).float().clamp_min_(0).sqrt_()
        return self._unit(pooled.flatten(1))

    def _context(self, response):
        s = (response[:, :, :128].float() - 0.15).clamp_min_(0)
        s = s.reshape(len(s), 14, 14, -1)
        s = ((s[:, :-1, :-1] + s[:, 1:, :-1] + s[:, :-1, 1:] + s[:, 1:, 1:]) * 0.25).sqrt_()
        blocks = [s[:, i:i + 7, j:j + 7] for i in (0, 3, 6) for j in (0, 3, 6)]
        return self._unit(torch.cat(blocks, -1).reshape(len(s), 49, -1)) * 12

    def _context_sample(self, x):
        z = self._coordinates(self._patch(x, 6), self.small)
        return self._context(z @ self.small[2][:, :128])

    def _features(self, x):
        p = self._patch(x, 6)
        z = self._coordinates(p, self.small)
        sim = z @ self.small[2]
        fine = self._pooled(sim, self.small[3], 0.18)
        context = self._coordinates(self._context(sim), self.context_book)
        shape = self._pooled(context @ self.context_book[2], self.context_book[3], 0.13)
        fisher = self._fisher(p)
        coarse = self._coordinates(self._patch(x, 10), self.large)
        coarse = self._pooled(coarse @ self.large[2], self.large[3], 0.18)
        rgb = x.reshape(len(x), 3, 4, 8, 4, 8).mean((3, 5))
        color = self._unit((rgb - 0.45).flatten(1))
        return self._unit(torch.cat((fine, coarse, shape * 1.15, fisher, color * 0.32), 1)).to(self.fast)

    def _views(self, x):
        return self._features(torch.stack((x, x.flip((3,))), 1).flatten(0, 1))

    def _kernel(self, features):
        dots = (features @ self.bank).float().clamp_(-1, 1)
        fourth = dots.square().square()
        values = 0.12 * dots + 0.53 * fourth + 0.35 * fourth.square()
        return values.reshape(len(features) // 2, 2, -1, 2).mean((1, 3))

    def _solve(self, matrix, rhs):
        n = len(matrix)
        step = 768
        spans = [slice(i, min(i + step, n)) for i in range(0, n, step)]
        for index, rows in enumerate(spans):
            i = rows.start
            left = matrix[rows, :i].to(self.device)
            diag = matrix[rows, rows].to(self.device).double()
            if i:
                ld = left.double()
                diag.addmm_(ld, ld.T, alpha=-1)
                del ld
            factor = torch.linalg.cholesky(diag)
            matrix[rows, rows] = factor.float().cpu()
            for below in spans[index + 1:]:
                block = matrix[below, rows].to(self.device)
                if i:
                    prev = matrix[below, :i].to(self.device)
                    block = torch.addmm(block, prev, left.T, alpha=-1)
                    del prev
                solved = torch.linalg.solve_triangular(factor, block.T.double(), upper=False)
                matrix[below, rows] = solved.T.float().cpu()
        y = rhs.double().clone()
        for rows in spans:
            i = rows.start
            if i:
                y[rows] -= matrix[rows, :i].to(self.device, torch.float64) @ y[:i]
            factor = matrix[rows, rows].to(self.device, torch.float64)
            y[rows] = torch.linalg.solve_triangular(factor, y[rows], upper=False)
        for rows in reversed(spans):
            j = rows.stop
            if j < n:
                y[rows] -= matrix[j:, rows].to(self.device, torch.float64).T @ y[j:]
            factor = matrix[rows, rows].to(self.device, torch.float64)
            y[rows] = torch.linalg.solve_triangular(factor.T, y[rows], upper=True)
        return y.float()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fast = torch.float16 if self.device.type == "cuda" else torch.float32
        self.rng = np.random.default_rng(int(seed))
        images = self._image_batch(X_train)
        if torch.is_tensor(y_train):
            y_train = y_train.cpu().numpy()
        self.classes, target = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(images)
        sample = self._sample(images, lambda x: self._patch(x, 6), 32)
        self.small = self._book(sample, 108, 0.09, 1280, 14)
        self.fisher = self._fit_fisher(sample)
        del sample
        sample = self._sample(images, lambda x: self._patch(x, 10), 32)
        self.large = self._book(sample, 224, 0.09, 1280, 12)
        del sample
        sample = self._sample(images, self._context_sample, 20)
        self.context_book = self._book(sample, 128, 0.045, 1024, 7)
        del sample
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        for i in range(0, n, 24):
            features = self._views(self._images(images[i:i + 24]))
            if i == 0:
                self.bank = torch.empty((features.shape[1], 2 * n), device=self.device, dtype=self.fast)
            self.bank[:, 2 * i:2 * i + len(features)] = features.T
        matrix = torch.empty((n, n), dtype=torch.float32, device="cpu")
        for i in range(0, n, 128):
            features = self.bank[:, 2 * i:2 * (i + 128)].T.contiguous()
            matrix[i:i + 128] = self._kernel(features).cpu()
        matrix.diagonal().add_(0.22)
        targets = torch.as_tensor(target, device=self.device)
        labels = torch.eye(len(self.classes), device=self.device)[targets]
        self.offset = labels.mean(0)
        self.weights = self._solve(matrix, labels - self.offset)
        del matrix
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = self._image_batch(X)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(0, len(images), 24):
            features = self._views(self._images(images[i:i + 24]))
            scores = self._kernel(features) @ self.weights + self.offset
            result[i:i + 24] = self.classes[scores.argmax(1).cpu().numpy()]
        return result
