import math

import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _images(self, images):
        rgb = torch.as_tensor(np.ascontiguousarray(images), device=self.device)
        return rgb.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _prepare(self):
        d = self.device
        self.color = torch.tensor([[0.299, 0.587, 0.114],
                                   [0.707107, 0, -0.707107],
                                   [-0.408248, 0.816497, -0.408248]], device=d)
        self.pad_indices = {}
        for width in (2, 4, 8):
            idx = torch.arange(-width, 32 + width, device=d)
            self.pad_indices[width] = torch.where(
                idx < 0, -idx - 1, torch.where(idx >= 32, 63 - idx, idx))
        angles = torch.arange(8, device=d) * (math.pi / 4)
        self.cos = angles.cos().view(1, 8, 1, 1)
        self.sin = angles.sin().view(1, 8, 1, 1)
        self.pools = {}
        for side in (8, 16):
            t = (torch.arange(side, device=d) + 0.5) / side
            left = (1.5 - 2 * t).clamp(0, 1)
            mid = 1 - (2 * t - 1).abs()
            masks = [torch.ones(side, side, device=d)]
            masks.extend(a[:, None] * b for a in (left, 1 - left)
                         for b in (left, 1 - left))
            masks.append(mid[:, None] * mid)
            masks = torch.stack(masks).flatten(1)
            self.pools[side * side] = masks / masks.sum(1, keepdim=True)
        self.region = torch.tensor([1, .68, .68, .68, .68, .68],
                                   device=d).reshape(1, 6, 1)
        self.context_indices = {}
        for cell in (3, 5):
            # Four overlapping square neighborhoods around each coarse grid point.
            center = 2 * torch.arange(8, device=d) + 1
            offsets = torch.arange(cell, device=d) - cell // 2
            axes = [(center[:, None] + shift + offsets).clamp(0, 15)
                    for shift in (-cell // 2 + 1, cell // 2)]
            masks = []
            for axis in axes:
                m = torch.zeros(8, 16, device=d)
                m.scatter_add_(1, axis, torch.ones_like(axis, dtype=m.dtype) / cell)
                masks.append(m)
            self.context_indices[cell] = torch.stack([
                (a[:, None, :, None] * b[None, :, None, :]).reshape(64, 256)
                for a in masks for b in masks]).transpose(0, 1).reshape(256, 256)

    def _pad(self, x, width):
        idx = self.pad_indices[width]
        return x.index_select(2, idx).index_select(3, idx)

    @staticmethod
    def _windows(x, size, stride):
        return x.unfold(2, size, stride).unfold(3, size, stride)

    def _base(self, rgb):
        b = len(rgb)
        col = (rgb.permute(0, 2, 3, 1) @ self.color.T).permute(0, 3, 1, 2)
        patch = self._windows(self._pad(col, 2), 6, 2)
        patch = patch.permute(0, 2, 3, 1, 4, 5).reshape(b, 256, 3, 36)
        mean = patch.mean(-1, keepdim=True)
        diff = patch - mean
        diff *= (diff.square().mean((-1, -2), keepdim=True) + .001).rsqrt()
        result = [torch.cat([diff.flatten(2), 4 * mean.squeeze(-1)], -1)]

        pad = self._pad(rgb, 2)
        dx = pad[:, :, 2:34, 3:35] - pad[:, :, 2:34, 1:33]
        dy = pad[:, :, 3:35, 2:34] - pad[:, :, 1:33, 2:34]
        strongest = (dx.square() + dy.square()).argmax(1, keepdim=True)
        dx, dy = dx.gather(1, strongest), dy.gather(1, strongest)
        mag = (dx.square() + dy.square() + 1e-12).sqrt()
        hist = ((dx * self.cos + dy * self.sin) / mag - .70710678).clamp_min_(0)
        field = torch.cat([hist * mag.sqrt(), col], 1)
        for cell in (2, 4):
            avg = self._windows(self._pad(field, 2 * cell), cell, 2).mean((-1, -2))
            step = cell // 2
            tiles = self._windows(avg, 3 * step + 1, 1)[:, :, :16, :16, ::step, ::step]
            tiles = tiles.permute(0, 2, 3, 1, 4, 5).reshape(b, 256, 11, 16)
            h = tiles[:, :, :8].flatten(2)
            h = h * (h.square().mean(-1, keepdim=True) + .00003).rsqrt()
            colors = tiles[:, :, 8:]
            mean = colors.mean(-1, keepdim=True)
            diff = colors - mean
            diff *= (diff.square().mean((-1, -2), keepdim=True) + .002).rsqrt()
            result.append(torch.cat([h.clamp_max_(4), diff.flatten(2),
                                     4 * mean.squeeze(-1)], -1))
        return result

    def _sample(self, x, order, context, rng):
        samples = [[] for _ in range(2 if context else 3)]
        for i in range(0, len(order), 32):
            rgb = self._images(x[order[i:i + 32]])
            descriptors = self._base(rgb)
            if context:
                posts = [self._posterior(v, book)[2]
                         for v, book in zip(descriptors, self.books)]
                descriptors = self._context(posts)
            for parts, v in zip(samples, descriptors):
                idx = torch.randint(v.shape[1], (len(v), 32), generator=rng,
                                    device=self.device)
                parts.append(v.gather(1, idx.unsqueeze(-1).expand(-1, -1, v.size(-1)))
                             .flatten(0, 1))
        return [torch.cat(parts) for parts in samples]

    def _book(self, data, dim, rng):
        mean = data.mean(0)
        data -= mean
        values, axes = torch.linalg.eigh(data.T @ data / len(data))
        proj = (axes[:, -dim:] * (values[-dim:].clamp_min(0) +
                                  .012 * values[-1] + 1e-6).rsqrt()).contiguous()
        z = data @ proj
        k = min(64, len(z))
        mu = z[torch.randperm(len(z), generator=rng, device=self.device)[:k]]
        for _ in range(16):
            idx = (z @ (2 * mu.T) - mu.square().sum(1)).argmax(1)
            counts = torch.bincount(idx, minlength=k).clamp_min(1)
            sums = torch.zeros_like(mu).index_add_(0, idx, z)
            mu = sums / counts[:, None]
        variance = z.var(0, unbiased=False).clamp_min(.02)
        floor = .035 * variance + .005
        var = variance.expand_as(mu)
        prior = torch.full((k,), 1 / k, device=self.device)
        z2 = z.square()
        for _ in range(16):
            inv = var.reciprocal()
            bias = prior.log() - .5 * (mu.square() * inv + var.log()).sum(1)
            q = (z @ (mu * inv).T - .5 * (z2 @ inv.T) + bias).softmax(1)
            count = q.sum(0).clamp_min(1e-5)
            mu = (q.T @ z) / count[:, None]
            var = ((q.T @ z2) / count[:, None] - mu.square()).maximum(floor)
            prior = count / count.sum()
        inv = var.reciprocal()
        return (mean, proj, mu, inv, (mu * inv).T.contiguous(), inv.T.contiguous(),
                prior.log() - .5 * (mu.square() * inv + var.log()).sum(1),
                prior.clamp_min(1e-6).rsqrt(), inv.sqrt())

    @staticmethod
    def _posterior(v, book):
        mean, proj, _, _, linear, quad, bias, _, _ = book
        z = (v - mean) @ proj
        z2 = z.square()
        q = (z @ linear - .5 * (z2 @ quad) + bias).softmax(-1)
        return z, z2, q

    def _context(self, posts):
        result = []
        for cell, lo in ((3, 0), (5, 1)):
            joint = torch.cat(posts[lo:lo + 2], -1)
            pooled = self.context_indices[cell] @ joint
            result.append((pooled.clamp_min_(0) + .0001).sqrt_().reshape(len(joint), 64, -1))
        return result

    def _fisher(self, stats, book):
        z, z2, q = stats
        _, _, mu, inv, _, _, _, scale, stdinv = book
        b, n, k = q.shape
        pooled = (q.transpose(1, 2)[:, None] *
                  self.pools[n][None, :, None]).reshape(b, 6 * k, n)
        moments = pooled @ torch.cat([z, z2], -1)
        first, second = moments.reshape(b, 6, k, -1).chunk(2, -1)
        mass = pooled.sum(-1).reshape(b, 6, k, 1)
        centered = first - mass * mu
        second = ((second - (first + centered) * mu) * inv - mass) * .70710678
        f = torch.cat([centered * stdinv, second], -1) * scale[:, None]
        f = (f.sign() * f.abs().sqrt()).flatten(2)
        f = (f / f.norm(dim=-1, keepdim=True).clamp_min_(1e-8) * self.region).flatten(1)
        a, b = f.chunk(2)
        f = a + b
        return (f / f.norm(dim=1, keepdim=True).clamp_min_(1e-8)).to(self.storage)

    def _features(self, rgb):
        both = torch.cat([rgb, rgb.flip([3])])
        stats = [self._posterior(v, book) for v, book in
                 zip(self._base(both), self.books[:3])]
        context = self._context([s[2] for s in stats])
        stats.extend(self._posterior(v, book) for v, book in zip(context, self.books[3:]))
        return [self._fisher(s, book) for s, book in zip(stats, self.books)]

    @staticmethod
    def _kernel(dots):
        return dots.float().clamp_(-1, 1).sub_(1).mul_(2.2).exp_()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self._prepare()
        x = np.asarray(X_train)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(x)
        rng = torch.Generator(device=self.device).manual_seed(int(seed))
        order = np.random.default_rng(seed).permutation(n)[:3072]
        self.books = []
        for context in (False, True):
            samples = self._sample(x, order, context, rng)
            self.books.extend([self._book(data, 40 if context else 32, rng)
                               for data in samples])
            del samples
        self.gallery = []
        self.mix = (.18, .18, .19, .23, .22)
        for i in range(0, n, 32):
            features = self._features(self._images(x[i:i + 32]))
            if not self.gallery:
                self.gallery = [v.new_empty(n, v.size(1)) for v in features]
            for g, v in zip(self.gallery, features):
                g[i:i + len(v)] = v
        gram = torch.empty(n, n, device=self.device)
        for i in range(0, n, 384):
            rows = slice(i, min(i + 384, n))
            block = gram[rows]
            block.zero_()
            for g, weight in zip(self.gallery, self.mix):
                block.add_(self._kernel(g[rows] @ g.T), alpha=weight)
        gram.diagonal().add_(.07)
        targets = torch.zeros(n, len(self.classes), device=self.device)
        targets.scatter_(1, torch.as_tensor(labels, device=self.device).long()[:, None], 1)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(targets, factor)
        return self

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None]
        out = np.empty(len(x), dtype=self.classes.dtype)
        for i in range(0, len(x), 32):
            features = self._features(self._images(x[i:i + 32]))
            kernel = torch.zeros(len(features[0]), len(self.alpha), device=self.device)
            for v, g, w in zip(features, self.gallery, self.mix):
                kernel.add_(self._kernel(v @ g.T), alpha=w)
            idx = (kernel @ self.alpha).argmax(1).cpu().numpy()
            out[i:i + len(idx)] = self.classes[idx]
        return out
