import math

import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _prepare(self):
        device = self.device
        self.color = torch.tensor(
            [[0.299, 0.587, 0.114], [0.707107, 0.0, -0.707107],
             [-0.408248, 0.816497, -0.408248]], device=device
        )
        self.pad_indices = {}
        for side, widths in ((32, (2, 4, 8)), (16, (2,)), (8, (1,))):
            for width in widths:
                i = torch.arange(-width, side + width, device=device)
                self.pad_indices[side, width] = torch.where(
                    i < 0, -1 - i, torch.where(i >= side, 2 * side - 1 - i, i)
                )
        angles = torch.arange(8, device=device) * (math.pi / 4)
        self.cosine = angles.cos().reshape(1, 8, 1, 1)
        self.sine = angles.sin().reshape(1, 8, 1, 1)
        self.pool = {}
        for side in (8, 16):
            coord = (torch.arange(side, device=device) + 0.5) / side
            left = (1.5 - 2 * coord).clamp(0, 1)
            center = 1 - (2 * coord - 1).abs()
            masks = [torch.ones(side, side, device=device)]
            masks.extend(a[:, None] * b[None, :] for a in (left, 1 - left)
                         for b in (left, 1 - left))
            masks.append(center[:, None] * center[None, :])
            masks = torch.stack(masks).flatten(1)
            self.pool[side * side] = masks / masks.sum(1, keepdim=True)
        self.regions = torch.tensor(
            [1, 0.65, 0.65, 0.65, 0.65, 0.75], device=device
        ).reshape(1, 6, 1)
        self.branch_weights = (0.16, 0.18, 0.22, 0.21, 0.23)

    def _pad(self, x, width):
        i = self.pad_indices[x.size(-1), width]
        return x.index_select(2, i).index_select(3, i)

    @staticmethod
    def _windows(x, width, stride):
        return x.unfold(2, width, stride).unfold(3, width, stride)

    def _images(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).permute(
            0, 3, 1, 2
        ).float().mul_(1 / 255)

    def _fields(self, rgb):
        col = (rgb.permute(0, 2, 3, 1) @ self.color.T).permute(0, 3, 1, 2)
        padded = self._pad(rgb, 2)
        dx = padded[:, :, 2:34, 3:35] - padded[:, :, 2:34, 1:33]
        dy = padded[:, :, 3:35, 2:34] - padded[:, :, 1:33, 2:34]
        channel = (dx.square() + dy.square()).argmax(1, keepdim=True)
        dx = dx.gather(1, channel)
        dy = dy.gather(1, channel)
        mag = (dx.square() + dy.square() + 1e-12).sqrt()
        hist = ((dx * self.cosine + dy * self.sine) / mag - 0.70710678).clamp_min_(0)
        return col, torch.cat((hist * mag.sqrt(), col), 1)

    def _base(self, fields, branch):
        col, field = fields
        b = len(col)
        if branch == 0:
            patch = self._windows(self._pad(col, 2), 6, 2)
            patch = patch.permute(0, 2, 3, 1, 4, 5).reshape(b, 256, 3, 36)
            mean = patch.mean(-1, keepdim=True)
            delta = patch - mean
            delta *= (delta.square().mean((-1, -2), keepdim=True) + 0.001).rsqrt()
            return torch.cat((delta.flatten(2), 4 * mean.squeeze(-1)), -1)

        cell = 2 if branch == 1 else 4
        step = cell // 2
        avg = self._windows(self._pad(field, 2 * cell), cell, 2).mean((-1, -2))
        tiles = self._windows(avg, 3 * step + 1, 1)[:, :, :16, :16, ::step, ::step]
        tiles = tiles.permute(0, 2, 3, 1, 4, 5).reshape(b, 256, 11, 16)
        hist = tiles[:, :, :8].flatten(2)
        hist = hist * (hist.square().mean(-1, keepdim=True) + 0.00003).rsqrt()
        colors = tiles[:, :, 8:]
        mean = colors.mean(-1, keepdim=True)
        delta = colors - mean
        delta *= (delta.square().mean((-2, -1), keepdim=True) + 0.002).rsqrt()
        return torch.cat((hist.clamp_max_(4), delta.flatten(2), 4 * mean.squeeze(-1)), -1)

    def _context(self, q, z):
        b, _, k = q.shape
        field = torch.cat((q, z), -1).transpose(1, 2).reshape(b, -1, 16, 16)
        cells = self._windows(self._pad(field, 2), 4, 2)[:, :, :8, :8].mean((-1, -2))
        counts = (cells[:, :k].clamp_min(0) + 1e-6).sqrt() * math.sqrt(k)
        cells = torch.cat((counts, cells[:, k:]), 1)
        local = self._windows(self._pad(cells, 1), 3, 1)
        return local.permute(0, 2, 3, 1, 4, 5).reshape(b, 64, -1)

    def _posterior(self, desc, branch):
        mean, axes, linear, quad, bias = self.books[branch][:5]
        z = (desc - mean) @ axes
        z2 = z.square()
        q = (z @ linear - 0.5 * (z2 @ quad) + bias).softmax(-1)
        return z, z2, q

    def _local(self, fields, branch):
        if branch < 3:
            return self._base(fields, branch)
        parent = branch - 3
        z, _, q = self._posterior(self._base(fields, parent), parent)
        return self._context(q, z)

    def _learn_book(self, x, sample, branch, rng):
        pieces = []
        for i in range(0, len(sample), 40):
            fields = self._fields(self._images(x[sample[i:i + 40]]))
            desc = self._local(fields, branch)
            idx = torch.randint(desc.size(1), (len(desc), 32), generator=rng, device=self.device)
            pieces.append(desc.gather(1, idx[..., None].expand(-1, -1, desc.size(2))).flatten(0, 1))
        data = torch.cat(pieces)
        del pieces
        mean = data.mean(0)
        data -= mean
        values, axes = torch.linalg.eigh(data.T @ data / len(data))
        axes = (axes[:, -32:] * (values[-32:].clamp_min(0) + 0.018 * values[-1] + 1e-6).rsqrt()).contiguous()
        z = data @ axes
        del data
        k = min(64, len(z))
        ids = torch.randperm(len(z), generator=rng, device=self.device)[:k]
        mu = z[ids]
        for _ in range(18):
            labels = (2 * (z @ mu.T) - mu.square().sum(1)).argmax(1)
            counts = torch.bincount(labels, minlength=k).reshape(-1, 1)
            sums = torch.zeros_like(mu).index_add_(0, labels, z)
            mu = torch.where(counts > 0, sums / counts.clamp_min(1), mu)
        var = z.var(0, unbiased=False).clamp_min(0.02).expand_as(mu).contiguous()
        floor = 0.035 * var[0] + 0.005
        prior = torch.full((k,), 1 / k, device=self.device)
        z2 = z.square()
        for _ in range(18):
            inv = var.reciprocal()
            bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
            q = (z @ (mu * inv).T - 0.5 * (z2 @ inv.T) + bias).softmax(1)
            counts = q.sum(0).clamp_min(1e-6)
            mu = (q.T @ z) / counts[:, None]
            var = ((q.T @ z2) / counts[:, None] - mu.square()).maximum(floor)
            prior = counts / counts.sum()
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
        return (mean, axes, (mu * inv).T.contiguous(), inv.T.contiguous(), bias,
                mu, inv, inv.sqrt(), prior.clamp_min(1e-6).rsqrt()[:, None])

    def _fisher(self, posterior, branch):
        z, z2, q = posterior
        mu, inv, root_inv, scale = self.books[branch][5:]
        b, n, k = q.shape
        weights = (q.transpose(1, 2)[:, None] * self.pool[n][None, :, None]).reshape(b, 6 * k, n)
        mass = weights.sum(-1).reshape(b, 6, k, 1)
        moments = weights @ torch.cat((z, z2), -1)
        first, second = moments.reshape(b, 6, k, -1).chunk(2, -1)
        centered = first - mass * mu
        second = ((second - (first + centered) * mu) * inv - mass) * 0.70710678
        f = torch.cat((centered * root_inv, second), -1) * scale
        f = (f.sign() * f.abs().sqrt()).flatten(2)
        f /= f.norm(dim=2, keepdim=True).clamp_min_(1e-8)
        f = (f * self.regions).flatten(1)
        return (f / f.norm(dim=1, keepdim=True).clamp_min_(1e-8)).to(self.storage)

    @staticmethod
    def _kernel(dot):
        return dot.float().clamp_(-1, 1).sub_(1).mul_(2.4).exp_()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self._prepare()
        x = np.asarray(X_train)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        sample = np.random.default_rng(seed).permutation(n)[:4096]
        rng = torch.Generator(device=self.device).manual_seed(int(seed))
        self.books = []
        self.gallery = []
        gram = torch.zeros((n, n), device=self.device)
        for branch, weight in enumerate(self.branch_weights):
            self.books.append(self._learn_book(x, sample, branch, rng))
            gallery = None
            for i in range(0, n, 48):
                rgb = self._images(x[i:i + 48])
                fields = self._fields(torch.cat((rgb, rgb.flip((3,)))))
                desc = self._local(fields, branch)
                f = self._fisher(self._posterior(desc, branch), branch)
                if gallery is None:
                    gallery = torch.empty((2, n, f.size(1)), dtype=self.storage, device=self.device)
                a, b = f.chunk(2)
                gallery[0, i:i + len(rgb)] = a
                gallery[1, i:i + len(rgb)] = b
            for i in range(0, n, 512):
                rows = slice(i, min(i + 512, n))
                for u in range(2):
                    for v in range(2):
                        gram[rows].add_(self._kernel(gallery[u, rows] @ gallery[v].T),
                                        alpha=weight / 4)
            self.gallery.append(gallery.cpu() if branch < 3 else gallery)
            del gallery

        gram.diagonal().add_(0.09)
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, torch.as_tensor(labels, device=self.device).long()[:, None], 1)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(target, factor)
        del factor
        for j in range(len(self.gallery)):
            self.gallery[j] = self.gallery[j].to(self.device)
        return self

    def _scores(self, rgb):
        fields = self._fields(torch.cat((rgb, rgb.flip((3,)))))
        kernel = None
        for parent in range(3):
            posterior = self._posterior(self._base(fields, parent), parent)
            branches = (parent, parent + 3) if parent < 2 else (parent,)
            for branch in branches:
                if branch != parent:
                    local = self._context(posterior[2], posterior[0])
                    posterior = self._posterior(local, branch)
                f = self._fisher(posterior, branch)
                gallery = self.gallery[branch]
                dots = f @ gallery.view(-1, f.size(1)).T
                vals = self._kernel(dots).reshape(2, len(rgb), 2, -1).sum((0, 2))
                weight = self.branch_weights[branch] * 0.25
                if kernel is None:
                    kernel = vals.mul_(weight)
                else:
                    kernel.add_(vals, alpha=weight)
        return kernel @ self.alpha

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None]
        out = np.empty(len(x), dtype=self.classes.dtype)
        for i in range(0, len(x), 24):
            rgb = self._images(x[i:i + 24])
            ids = self._scores(rgb).argmax(1).cpu().numpy()
            out[i:i + len(rgb)] = self.classes[ids]
        return out
