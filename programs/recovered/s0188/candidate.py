import math

import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _images(self, x):
        return torch.as_tensor(x, device=self.device).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    @staticmethod
    def _windows(x, size, stride):
        return x.unfold(2, size, stride).unfold(3, size, stride)

    def _prepare(self):
        d = self.device
        self.color = torch.tensor(
            [[0.299, 0.587, 0.114], [0.7071, 0.0, -0.7071],
             [-0.4082, 0.8165, -0.4082]], device=d
        )
        self.indices = {}
        for width in (2, 4, 6, 8):
            idx = torch.arange(-width, 32 + width, device=d)
            self.indices[width] = torch.where(idx < 0, -idx - 1,
                                               torch.where(idx >= 32, 63 - idx, idx))
        angle = torch.arange(8, device=d) * (math.pi / 4.0)
        self.cosine = angle.cos().view(1, 8, 1, 1)
        self.sine = angle.sin().view(1, 8, 1, 1)
        t = (torch.arange(16, device=d) + 0.5) / 16
        left = (1.5 - 2 * t).clamp(0, 1)
        center = (1 - (2 * t - 1).abs())
        pools = [torch.ones(16, 16, device=d)]
        pools.extend(a[:, None] * b[None, :] for a in (left, 1 - left)
                     for b in (left, 1 - left))
        pools.append(center[:, None] * center[None, :])
        pools = torch.stack(pools).reshape(6, 256)
        self.pools = pools / pools.sum(1, keepdim=True)
        self.region_weights = torch.tensor([1.0, 0.65, 0.65, 0.65, 0.65, 0.65],
                                           device=d).view(1, 6, 1)

    def _pad(self, x, p):
        idx = self.indices[p]
        return x.index_select(2, idx).index_select(3, idx)

    def _descriptors(self, rgb, branch):
        b = len(rgb)
        col = (rgb.permute(0, 2, 3, 1) @ self.color.T).permute(0, 3, 1, 2)
        if branch == 0:
            patch = self._windows(self._pad(col, 2), 6, 2)
            patch = patch.permute(0, 2, 3, 1, 4, 5).reshape(b, 256, 3, 36)
            mean = patch.mean(-1, keepdim=True)
            delta = patch - mean
            scale = (delta.square().mean((-2, -1), keepdim=True) + 0.001).rsqrt()
            return torch.cat([(delta * scale).flatten(2), 4 * mean.squeeze(-1)], -1)

        px = self._pad(rgb, 2)
        dx = px[:, :, 2:34, 3:35] - px[:, :, 2:34, 1:33]
        dy = px[:, :, 3:35, 2:34] - px[:, :, 1:33, 2:34]
        dominant = (dx.square() + dy.square()).argmax(1, keepdim=True)
        dx = dx.gather(1, dominant)
        dy = dy.gather(1, dominant)
        magnitude = (dx.square() + dy.square() + 1e-12).sqrt()
        proj = (dx * self.cosine + dy * self.sine) / magnitude
        hist = (proj - 0.70710678).clamp_min_(0) * magnitude.sqrt()
        cell = 2 if branch == 1 else 4
        # Average each cell first, then gather the 4 by 4 cell neighborhoods.
        field = self._pad(torch.cat([hist, col], 1), 2 * cell)
        avg = self._windows(field, cell, 2).mean((-1, -2))
        step = cell // 2
        span = 3 * step + 1
        tiles = self._windows(avg, span, 1)[:, :, :16, :16, ::step, ::step]
        tiles = tiles.permute(0, 2, 3, 1, 4, 5).reshape(b, 256, 11, 16)
        h = tiles[:, :, :8].flatten(2)
        h = h / (h.square().mean(-1, keepdim=True) + 0.00003).sqrt()
        colors = tiles[:, :, 8:]
        cm = colors.mean(-1, keepdim=True)
        contrast = colors - cm
        contrast = contrast / (contrast.square().mean((-1, -2), keepdim=True) + 0.002).sqrt()
        return torch.cat([h.clamp_max(4), contrast.flatten(2), 4 * cm.squeeze(-1)], -1)

    def _codebook(self, x, order, branch, rng):
        pieces = []
        for i in range(0, len(order), 48):
            local = self._descriptors(self._images(x[order[i:i + 48]]), branch)
            idx = torch.randint(256, (len(local), 36), generator=rng, device=self.device)
            pieces.append(local.gather(1, idx.unsqueeze(-1).expand(-1, -1, local.size(-1))).flatten(0, 1))
        data = torch.cat(pieces)
        mean = data.mean(0)
        data -= mean
        values, axes = torch.linalg.eigh(data.T @ data / len(data))
        dim = 32
        proj = axes[:, -dim:] * (values[-dim:].clamp_min(0) + 0.02 * values[-1] + 1e-6).rsqrt()
        z = (data @ proj).contiguous()
        k = min(64, len(z))
        ids = torch.randperm(len(z), generator=rng, device=self.device)[:k]
        mu = z[ids].clone()
        for _ in range(14):
            label = (2 * z @ mu.T - mu.square().sum(1)).argmax(1)
            count = torch.bincount(label, minlength=k).float()
            sums = torch.zeros_like(mu).index_add_(0, label, z)
            mu = torch.where(count[:, None] > 0, sums / count.clamp_min(1)[:, None], mu)
        var = z.var(0, unbiased=False).clamp_min(0.02).expand_as(mu).contiguous()
        prior = torch.full((k,), 1 / k, device=self.device)
        z2 = z.square()
        floor = 0.035 * var[0] + 0.005
        for _ in range(14):
            inv = var.reciprocal()
            logits = z @ (mu * inv).T - 0.5 * (z2 @ inv.T)
            logits += prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
            q = logits.softmax(1)
            count = q.sum(0).clamp_min(1e-6)
            mu = (q.T @ z) / count[:, None]
            var = ((q.T @ z2) / count[:, None] - mu.square()).maximum(floor)
            prior = count / count.sum()
        inv = var.reciprocal()
        return (mean, proj, mu, inv, (mu * inv).T.contiguous(),
                inv.T.contiguous(), prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1),
                prior.clamp_min(1e-6).rsqrt())

    def _encode(self, rgb, branch):
        mean, proj, mu, inv, linear, quad, bias, scale = self.books[branch]
        z = (self._descriptors(rgb, branch) - mean) @ proj
        z2 = z.square()
        q = (z @ linear - 0.5 * (z2 @ quad) + bias).softmax(-1)
        b, n, k = q.shape
        pooled = (q.transpose(1, 2)[:, None] * self.pools[None, :, None]).reshape(b, 6 * k, n)
        moments = pooled @ torch.cat([z, z2], -1)
        first, second = moments.reshape(b, 6, k, -1).chunk(2, -1)
        mass = pooled.sum(-1).reshape(b, 6, k, 1)
        centered = first - mass * mu
        second = ((second - (first + centered) * mu) * inv - mass) * 0.70710678
        f = torch.cat([centered * inv.sqrt(), second], -1) * scale[:, None]
        f = (f.sign() * f.abs().sqrt()).flatten(2)
        f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        f = (f * self.region_weights).flatten(1)
        return (f / f.norm(dim=1, keepdim=True).clamp_min(1e-8)).to(self.storage)

    @staticmethod
    def _kernel(dot):
        return (dot.float().clamp_(-1, 1).sub_(1).mul_(2.4)).exp_()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self._prepare()
        x = np.asarray(X_train)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(x)
        order = np.random.default_rng(seed).permutation(n)[:3072]
        rng = torch.Generator(device=self.device).manual_seed(int(seed))
        self.books = []
        self.gallery = []
        gram = torch.zeros(n, n, device=self.device)
        for branch in range(3):
            self.books.append(self._codebook(x, order, branch, rng))
            gallery = None
            for i in range(0, n, 48):
                rgb = self._images(x[i:i + 48])
                pair = self._encode(torch.cat([rgb, rgb.flip([3])]), branch)
                if gallery is None:
                    gallery = torch.empty(2, n, pair.size(1), dtype=self.storage, device=self.device)
                a, b = pair.chunk(2)
                gallery[0, i:i + len(rgb)] = a
                gallery[1, i:i + len(rgb)] = b
            self.gallery.append(gallery)
            for i in range(0, n, 512):
                sl = slice(i, min(i + 512, n))
                for a in gallery:
                    for b in gallery:
                        val = self._kernel(a[sl] @ b.T)
                        gram[sl].add_(val, alpha=1 / 12)
        gram.diagonal().add_(0.08)
        target = torch.zeros(n, len(self.classes), device=self.device)
        target.scatter_(1, torch.as_tensor(labels, device=self.device).long()[:, None], 1)
        factor = torch.linalg.cholesky(gram)
        self.alpha = torch.cholesky_solve(target, factor)
        return self

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None]
        out = np.empty(len(x), dtype=self.classes.dtype)
        for i in range(0, len(x), 32):
            rgb = self._images(x[i:i + 32])
            pair = torch.cat([rgb, rgb.flip([3])])
            kernel = None
            for branch, gallery in enumerate(self.gallery):
                f = self._encode(pair, branch)
                for g in gallery:
                    val = self._kernel(f @ g.T)
                    a, b = val.chunk(2)
                    if kernel is None:
                        kernel = a + b
                    else:
                        kernel.add_(a).add_(b)
            label = (kernel @ self.alpha).argmax(1).cpu().numpy()
            out[i:i + len(rgb)] = self.classes[label]
        return out
