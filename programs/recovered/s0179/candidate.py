import math

import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _images(self, x):
        x = torch.as_tensor(np.ascontiguousarray(x), device=self.device)
        return x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _prepare(self):
        d = self.device
        self.storage = torch.float16 if d.type == "cuda" else torch.float32
        self.color = torch.tensor(
            [[0.299, 0.587, 0.114],
             [0.707107, 0.0, -0.707107],
             [-0.408248, 0.816497, -0.408248]],
            device=d
        )
        angles = torch.arange(8, device=d) * (math.pi / 4)
        self.cosine = angles.cos().view(1, 8, 1, 1)
        self.sine = angles.sin().view(1, 8, 1, 1)
        self.indices = {}
        for side, pad in ((32, 2), (32, 4), (32, 8), (16, 4)):
            t = torch.arange(-pad, side + pad, device=d)
            self.indices[side, pad] = torch.where(
                t < 0, -1 - t, torch.where(t >= side, 2 * side - 1 - t, t)
            )
        self.pools = {}
        for side in (8, 16):
            t = (torch.arange(side, device=d) + 0.5) / side
            left = (1.5 - 2 * t).clamp(0, 1)
            center = 1 - (2 * t - 1).abs()
            regions = [torch.ones(side, side, device=d)]
            regions.extend(a[:, None] * b[None, :] for a in (left, 1 - left)
                           for b in (left, 1 - left))
            regions.append(center[:, None] * center[None, :])
            regions = torch.stack(regions).flatten(1)
            self.pools[side] = regions / regions.sum(1, keepdim=True)
        self.region_weights = torch.tensor(
            [1.0, 0.65, 0.65, 0.65, 0.65, 0.65], device=d
        ).view(1, 6, 1)
        self.parents = (None, None, None, 0, 1)
        self.mix = (0.18, 0.18, 0.20, 0.22, 0.22)

    def _pad(self, x, pad):
        idx = self.indices[x.shape[-1], pad]
        return x.index_select(2, idx).index_select(3, idx)

    @staticmethod
    def _windows(x, width, stride):
        return x.unfold(2, width, stride).unfold(3, width, stride)

    def _local(self, rgb, branch):
        b = len(rgb)
        col = (rgb.permute(0, 2, 3, 1) @ self.color.T).permute(0, 3, 1, 2)
        if branch == 0:
            patches = self._windows(self._pad(col, 2), 6, 2)
            patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(b, 256, 3, 36)
            mean = patches.mean(-1, keepdim=True)
            delta = patches - mean
            energy = delta.square().mean((-1, -2), keepdim=True)
            return torch.cat([(delta * (energy + 0.001).rsqrt()).flatten(2),
                              4 * mean.squeeze(-1),
                              (energy + 0.001).log().flatten(2) * 0.45], -1)

        padded = self._pad(rgb, 2)
        dx = padded[:, :, 2:34, 3:35] - padded[:, :, 2:34, 1:33]
        dy = padded[:, :, 3:35, 2:34] - padded[:, :, 1:33, 2:34]
        channel = (dx.square() + dy.square()).argmax(1, keepdim=True)
        dx, dy = dx.gather(1, channel), dy.gather(1, channel)
        magnitude = (dx.square() + dy.square() + 1e-12).sqrt()
        proj = (dx * self.cosine + dy * self.sine) / magnitude
        hist = (proj - 0.70710678).clamp_min_(0) * magnitude.sqrt()
        cell = 2 if branch == 1 else 4
        field = self._pad(torch.cat([hist, col], 1), 2 * cell)
        avg = self._windows(field, cell, 2).mean((-1, -2))
        step = cell // 2
        tiles = self._windows(avg, 3 * step + 1, 1)[:, :, :16, :16, ::step, ::step]
        tiles = tiles.permute(0, 2, 3, 1, 4, 5).reshape(b, 256, 11, 16)
        hist = tiles[:, :, :8].flatten(2)
        energy = hist.square().mean(-1, keepdim=True) + 0.00003
        hist = (hist * energy.rsqrt()).clamp_max_(4)
        colors = tiles[:, :, 8:]
        mean = colors.mean(-1, keepdim=True)
        delta = colors - mean
        delta = delta * (delta.square().mean((-1, -2), keepdim=True) + 0.002).rsqrt()
        return torch.cat([hist, delta.flatten(2), 4 * mean.squeeze(-1),
                          0.45 * energy.log()], -1)

    def _context(self, posterior, z):
        b = len(z)
        field = torch.cat([posterior, z], -1)
        field = field.transpose(1, 2).reshape(b, -1, 16, 16)
        cells = self._windows(self._pad(field, 4), 4, 2).mean((-1, -2))
        cells = self._windows(cells, 5, 1)[:, :, :8, :8, ::2, ::2]
        cells = cells.permute(0, 2, 3, 1, 4, 5).reshape(b, 64, -1, 9)
        k = posterior.shape[-1]
        hist = cells[:, :, :k].clamp_min(0).sqrt()
        hist = hist * math.sqrt(k)
        return torch.cat([hist.flatten(2), cells[:, :, k:].flatten(2)], -1)

    def _posterior(self, descriptors, branch):
        mean, proj, linear, quad, bias, _, _, _ = self.books[branch]
        z = (descriptors - mean) @ proj
        z2 = z.square()
        q = (z @ linear - 0.5 * (z2 @ quad) + bias).softmax(-1)
        return z, z2, q

    def _descriptors(self, rgb, branch):
        parent = self.parents[branch]
        if parent is None:
            return self._local(rgb, branch)
        z, _, q = self._posterior(self._local(rgb, parent), parent)
        return self._context(q, z)

    def _book(self, images, order, branch, rng):
        pieces = []
        upper = self.parents[branch] is not None
        samples = 20 if upper else 40
        for start in range(0, len(order), 32):
            rgb = self._images(images[order[start:start + 32]])
            local = self._descriptors(rgb, branch)
            idx = torch.randint(local.shape[1], (len(local), samples),
                                device=self.device, generator=rng)
            pieces.append(local.gather(1, idx.unsqueeze(-1).expand(-1, -1, local.size(2)))
                          .flatten(0, 1))
        data = torch.cat(pieces)
        del pieces
        mean = data.mean(0)
        data.sub_(mean)
        values, vectors = torch.linalg.eigh(data.T @ data / len(data))
        dim = 48 if upper else 32
        proj = (vectors[:, -dim:] *
                (values[-dim:].clamp_min(0) + 0.015 * values[-1] + 1e-6).rsqrt())
        z = (data @ proj).contiguous()
        del data
        k = min(64, len(z))
        mu = z[torch.randperm(len(z), device=self.device, generator=rng)[:k]].clone()
        for _ in range(18):
            ids = (2 * (z @ mu.T) - mu.square().sum(1)).argmax(1)
            count = torch.bincount(ids, minlength=k).float()
            sums = torch.zeros_like(mu).index_add_(0, ids, z)
            mu = torch.where(count[:, None] > 0, sums / count.clamp_min(1)[:, None], mu)
        z2 = z.square()
        var = z.var(0, unbiased=False).clamp_min(0.02).expand_as(mu).contiguous()
        floor = 0.035 * var[0] + 0.005
        prior = torch.full((k,), 1 / k, device=self.device)
        for _ in range(18):
            inv = var.reciprocal()
            bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
            q = (z @ (mu * inv).T - 0.5 * (z2 @ inv.T) + bias).softmax(1)
            count = q.sum(0).clamp_min(1e-6)
            mu = (q.T @ z) / count[:, None]
            var = ((q.T @ z2) / count[:, None] - mu.square()).maximum(floor)
            prior = count / count.sum()
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
        return (mean, proj.contiguous(), (mu * inv).T.contiguous(), inv.T.contiguous(),
                bias, mu, inv.sqrt(), prior.clamp_min(1e-6).rsqrt())

    def _fisher(self, z, z2, q, branch):
        mu, precision, scale = self.books[branch][-3:]
        b, n, k = q.shape
        pools = self.pools[math.isqrt(n)]
        weights = (q.transpose(1, 2)[:, None] * pools[None, :, None]).reshape(b, 6 * k, n)
        moments = weights @ torch.cat([z, z2], -1)
        first, second = moments.reshape(b, 6, k, -1).chunk(2, -1)
        mass = weights.sum(-1).reshape(b, 6, k, 1)
        centered = first - mass * mu
        second = ((second - (first + centered) * mu) * precision.square() - mass)
        f = torch.cat([centered * precision, second * 0.70710678,
                       (mass - scale.reciprocal().square()[:, None])], -1)
        f = f * scale[:, None]
        f = (f.sign() * f.abs().sqrt()).flatten(2)
        f = f / f.norm(dim=-1, keepdim=True).clamp_min_(1e-8)
        f = (f * self.region_weights).flatten(1)
        return (f / f.norm(dim=-1, keepdim=True).clamp_min_(1e-8)).to(self.storage)

    @staticmethod
    def _kernel(dot):
        return dot.float().clamp_(-1, 1).sub_(1).mul_(2.0).exp_()

    def _solve(self, gram, rhs):
        # Factor the lower triangle in panels to keep the solve workspace bounded.
        n = len(gram)
        width = 2048
        for i in range(0, n, width):
            j = min(i + width, n)
            factor = torch.linalg.cholesky(gram[i:j, i:j].contiguous())
            gram[i:j, i:j].copy_(factor)
            if j < n:
                panel = torch.linalg.solve_triangular(
                    factor, gram[j:, i:j].T.contiguous(), upper=False
                ).T.contiguous()
                gram[j:, i:j].copy_(panel)
                for a in range(j, n, width):
                    b = min(a + width, n)
                    gram[a:b, j:b].addmm_(panel[a-j:b-j], panel[:b-j].T, alpha=-1)
                rhs[j:].addmm_(panel, torch.linalg.solve_triangular(
                    factor, rhs[i:j], upper=False), alpha=-1)
            rhs[i:j] = torch.linalg.solve_triangular(factor, rhs[i:j], upper=False)
        for i in reversed(range(0, n, width)):
            j = min(i + width, n)
            if j < n:
                rhs[i:j].addmm_(gram[j:, i:j].T, rhs[j:], alpha=-1)
            rhs[i:j] = torch.linalg.solve_triangular(
                gram[i:j, i:j].T.contiguous(), rhs[i:j], upper=True
            )
        return rhs

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self._prepare()
        images = np.asarray(X_train)
        n = len(images)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        order = np.random.default_rng(seed).permutation(n)[:3072]
        rng = torch.Generator(device=self.device).manual_seed(int(seed))
        self.books = []
        self.gallery = []
        gram = torch.zeros((n, n), device=self.device)
        for branch, mix in enumerate(self.mix):
            self.books.append(self._book(images, order, branch, rng))
            gallery = None
            for i in range(0, n, 32):
                rgb = self._images(images[i:i + 32])
                pair = torch.cat([rgb, rgb.flip([3])])
                descriptors = self._descriptors(pair, branch)
                features = self._fisher(*self._posterior(descriptors, branch), branch)
                if gallery is None:
                    gallery = torch.empty((2, n, features.shape[1]), device=self.device,
                                          dtype=self.storage)
                gallery[:, i:i + len(rgb)] = features.reshape(2, len(rgb), -1)
            self.gallery.append(gallery)
            for i in range(0, n, 384):
                j = min(i + 384, n)
                for query in gallery:
                    for reference in gallery:
                        value = self._kernel(query[i:j] @ reference.T)
                        gram[i:j].add_(value, alpha=0.25 * mix)
        gram.diagonal().add_(0.065)
        rhs = torch.zeros(n, len(self.classes), device=self.device)
        rhs.scatter_(1, torch.as_tensor(labels, device=self.device).long()[:, None], 1)
        self.alpha = self._solve(gram, rhs)
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        out = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(0, len(images), 16):
            rgb = self._images(images[i:i + 16])
            pair = torch.cat([rgb, rgb.flip([3])])
            contexts = {}
            total = None
            for branch, gallery in enumerate(self.gallery):
                parent = self.parents[branch]
                desc = self._local(pair, branch) if parent is None else contexts.pop(parent)
                z, z2, q = self._posterior(desc, branch)
                if branch in (0, 1):
                    contexts[branch] = self._context(q, z)
                f = self._fisher(z, z2, q, branch)
                dots = f @ gallery.flatten(0, 1).T
                kernel = self._kernel(dots).reshape(2, len(rgb), 2, -1).sum((0, 2))
                if total is None:
                    total = kernel.mul_(self.mix[branch])
                else:
                    total.add_(kernel, alpha=self.mix[branch])
            ids = (total @ self.alpha).argmax(1).cpu().numpy()
            out[i:i + len(rgb)] = self.classes[ids]
        return out
