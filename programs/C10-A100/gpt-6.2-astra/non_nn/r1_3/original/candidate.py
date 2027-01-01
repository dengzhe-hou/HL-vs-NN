import math

import numpy as np
import torch


class Classifier:
    def _images(self, x):
        x = torch.as_tensor(x, device=self.device)
        return x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _patches(self, x, spec):
        size, stride, reduce = spec
        if reduce == 2:
            b, c, h, w = x.shape
            x = x.reshape(b, c, h // 2, 2, w // 2, 2).mean((3, 5))
        p = x.unfold(2, size, stride).unfold(3, size, stride)
        p = p.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, 3 * size * size)
        p = p - p.mean(-1, keepdim=True)
        return p * torch.rsqrt(p.square().mean(-1, keepdim=True) + 0.0015)

    def _unit(self, x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True).clamp_min(1e-12))

    def _indices(self, n, shape):
        return torch.randint(n, shape, generator=self.gen, device=self.device)

    def _dictionary(self, images, spec):
        samples = []
        for _ in range(48):
            x = images[self._indices(len(images), (128,))].float().mul_(1 / 255)
            p = self._patches(x, spec)
            j = self._indices(p.shape[1], (len(p), 16))
            samples.append(p[torch.arange(len(p), device=self.device)[:, None], j])
        sample = torch.cat(samples).flatten(0, 1)
        mean = sample.mean(0)
        sample -= mean
        eig, vec = torch.linalg.eigh(sample.T @ sample / len(sample))
        dim = min(96, len(eig))
        projection = (vec[:, -dim:] * (eig[-dim:].clamp_min(0) + 0.10).rsqrt()).contiguous()
        sample = self._unit(sample @ projection)
        k = 1536
        centers = sample[self._indices(len(sample), (k,))]
        for _ in range(32):
            chunk = sample[self._indices(len(sample), (16384,))]
            assignments = (chunk.half() @ centers.half().T).argmax(1)
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignments, chunk)
            counts = torch.bincount(assignments, minlength=k).float()[:, None]
            update = self._unit(sums + centers * 2)
            centers = torch.where(counts > 0, update, centers)

        # Estimate diagonal Gaussian mixtures in the leading whitened coordinates.
        d = 24
        z = sample[:, -d:].contiguous()
        zscale = z.square().mean(0).clamp_min(1e-6).rsqrt()
        z = z * zscale
        g = 48
        mu = z[self._indices(len(z), (g,))]
        var = torch.ones_like(mu)
        prior = torch.full((g,), 1 / g, device=self.device)
        for _ in range(20):
            inv = var.reciprocal()
            bias = prior.log() - 0.5 * (var.log() + mu.square() * inv).sum(1)
            q = (z @ (mu * inv).T - 0.5 * z.square() @ inv.T + bias).softmax(1)
            mass = q.sum(0).clamp_min(1e-5)
            mu = (q.T @ z) / mass[:, None]
            var = ((q.T @ z.square()) / mass[:, None] - mu.square()).clamp_min(0.08)
            prior = mass / mass.sum()

        side = math.isqrt(self._patches(images[:1].float(), spec).shape[1])
        axis = (torch.arange(side, device=self.device) + 0.5) / side
        pools = []
        for grid in (1, 2, 3):
            pos = (torch.arange(grid, device=self.device) + 0.5) / grid
            a = (1 - grid * (axis[None] - pos[:, None]).abs()).clamp_min(0)
            w = torch.einsum("ai,bj->abij", a, a).reshape(grid * grid, side * side)
            pools.append(w / w.sum(1, keepdim=True))
        pool = torch.cat(pools).half()
        inv = var.reciprocal()
        return (spec, mean, projection, centers.T.contiguous().half(), pool,
                zscale, (mu * inv).T.contiguous(), (-0.5 * inv).T.contiguous(),
                prior.log() - 0.5 * (var.log() + mu.square() * inv).sum(1),
                mu, inv.sqrt(), prior.rsqrt())

    def _encode(self, x):
        parts = []
        for spec, mean, proj, centers, pool, scale, lin, quad, bias, mu, sd, freq in self.models:
            p = self._unit((self._patches(x, spec) - mean) @ proj)
            sim = p.half() @ centers
            # A patch votes for several compatible centroids. Squaring emphasizes
            # close matches while retaining the relative strengths of the votes.
            code = (sim - 0.22).clamp_min_(0).square_()
            pooled = (pool @ code).float().clamp_min_(0).sqrt_()
            for a, b, weight in ((0, 1, 0.40), (1, 5, 0.65), (5, 14, 0.70)):
                parts.append(self._unit(pooled[:, a:b].flatten(1)) * weight)

            z = (p[..., -len(scale):] * scale).contiguous()
            z2 = z.square()
            q = (z @ lin + z2 @ quad + bias).softmax(-1)
            # Pool sufficient statistics before forming Fisher scores.
            wq = pool[1:5].float()[None, :, :, None] * q[:, None]
            qt = wq.transpose(-2, -1)
            mass = qt.sum(-1, keepdim=True)
            s1 = qt @ z[:, None]
            s2 = qt @ z2[:, None]
            first = (s1 - mass * mu) * sd * freq[:, None]
            second = ((s2 - 2 * mu * s1 + mass * mu.square()) * sd.square() - mass)
            second = second * (freq[:, None] / math.sqrt(2))
            fv = torch.cat((first, second), -1).flatten(1)
            parts.append(self._unit(fv.sign() * fv.abs().sqrt()) * 0.55)
        return torch.cat(parts, 1).half()

    def _features(self, x):
        f = self._encode(x)
        return self._unit(f.float() - self.center).half()

    def _kernel(self, f):
        similarity = (f @ self.anchors.T).float().clamp_(-1, 1)
        return (similarity - 1).mul_(2.4).exp_()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.classes, inverse = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(inverse, dtype=torch.long, device=self.device)
        images = torch.as_tensor(X_train, device=self.device).permute(0, 3, 1, 2).contiguous()
        n = len(images)
        self.models = [self._dictionary(images, spec) for spec in
                       ((6, 2, 1), (10, 2, 1), (8, 1, 2))]

        def views(idx):
            x = images[idx].float().mul_(1 / 255)
            return torch.cat((x, x.flip((-1,))), dim=0)

        order = torch.randperm(n, generator=self.gen, device=self.device)
        center_count = min(n, 2048)
        total = None
        for idx in order[:center_count].split(32):
            f = self._encode(views(idx)).sum(0, dtype=torch.float32)
            total = f if total is None else total + f
        self.center = total / (2 * center_count)
        m = min(12288, n)
        self.anchors = torch.empty((m, self.center.numel()), dtype=torch.float16,
                                   device=self.device)
        for start in range(0, m, 64):
            idx = order[start:min(start + 64, m)]
            x = images[idx].float().mul_(1 / 255)
            x[::2] = x[::2].flip((-1,))
            self.anchors[start:start + len(idx)] = self._features(x)

        # Solve ridge regression in the span of the sampled kernel sections.
        # Include both orientations as training examples.
        self.offset = torch.bincount(labels, minlength=len(self.classes)).float() / n
        gram = torch.empty((m, m), dtype=torch.float32, device=self.device)
        for start in range(0, m, 128):
            gram[start:start + 128] = self._kernel(self.anchors[start:start + 128])
        gram.mul_(0.12)
        gram.diagonal().add_(0.06)
        rhs = torch.zeros((m, len(self.classes)), device=self.device)
        eye = torch.eye(len(self.classes), device=self.device)
        pending = []
        targets = []
        for start in range(0, n, 32):
            sl = slice(start, min(start + 32, n))
            k = self._kernel(self._features(views(sl)))
            pending.append(k)
            targets.append((eye[labels[sl]] - self.offset).repeat(2, 1))
            if len(pending) == 16 or start + 32 >= n:
                k = torch.cat(pending)
                t = torch.cat(targets)
                gram.addmm_(k.T, k)
                rhs.addmm_(k.T, t)
                pending.clear()
                targets.clear()
        # Double precision refinement of the final factorization is inexpensive
        # compared with constructing the training features.
        gram64 = gram.double()
        del gram
        factor, info = torch.linalg.cholesky_ex(gram64)
        if int(info.item()):
            gram64.diagonal().add_(0.5)
            factor = torch.linalg.cholesky(gram64)
        self.weights = torch.cholesky_solve(rhs.double(), factor).float()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not len(X):
            return self.classes[:0].copy()
        predictions = []
        for start in range(0, len(X), 32):
            x = self._images(X[start:start + 32])
            f = self._features(torch.cat((x, x.flip((-1,))), dim=0))
            scores = self._kernel(f) @ self.weights
            a, b = scores.chunk(2)
            predictions.append((0.5 * (a + b) + self.offset).argmax(1))
        return self.classes[torch.cat(predictions).cpu().numpy()]
