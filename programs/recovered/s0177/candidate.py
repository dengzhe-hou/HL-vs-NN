import math

import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.graph = None

    def _images(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).permute(
            0, 3, 1, 2
        ).float().mul_(1.0 / 255.0)

    def _prepare(self):
        self.color = torch.tensor(
            [[0.299, 0.587, 0.114], [0.7071, 0.0, -0.7071],
             [-0.4082, 0.8165, -0.4082]], device=self.device
        )
        self.indices = {}
        for side, pad in ((32, 2), (32, 4), (32, 8), (16, 3)):
            idx = torch.arange(-pad, side + pad, device=self.device)
            self.indices[side, pad] = torch.where(
                idx < 0, -idx - 1, torch.where(idx >= side, 2 * side - idx - 1, idx)
            )
        angle = torch.arange(8, device=self.device) * (math.pi / 4)
        self.cosine = angle.cos().view(1, 8, 1, 1)
        self.sine = angle.sin().view(1, 8, 1, 1)
        self.pools = {}
        for side in (8, 16):
            t = (torch.arange(side, device=self.device) + 0.5) / side
            left = (1.5 - 2 * t).clamp(0, 1)
            center = 1 - (2 * t - 1).abs()
            pools = [torch.ones(side, side, device=self.device)]
            pools.extend(a[:, None] * b[None, :] for a in (left, 1 - left)
                         for b in (left, 1 - left))
            pools.append(center[:, None] * center[None, :])
            pools = torch.stack(pools).flatten(1)
            self.pools[side * side] = pools / pools.sum(1, keepdim=True)
        self.region_weights = torch.tensor(
            [1.0, 0.65, 0.65, 0.65, 0.65, 0.65], device=self.device
        ).view(1, 6, 1)
        self.branch_weights = (0.19, 0.22, 0.25, 0.34)

    def _pad(self, x, p):
        idx = self.indices[x.size(2), p]
        return x.index_select(2, idx).index_select(3, idx)

    @staticmethod
    def _windows(x, size, stride):
        return x.unfold(2, size, stride).unfold(3, size, stride)

    def _descriptors(self, rgb, branch):
        if branch == 3:
            parts = []
            for source in (0, 1):
                local = self._descriptors(rgb, source)
                _, _, q = self._posterior(local, self.books[source])
                parts.append(q)
            return self._context(parts)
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
        mag = (dx.square() + dy.square() + 1e-12).sqrt()
        hist = ((dx * self.cosine + dy * self.sine) / mag - 0.70710678).clamp_min_(0)
        hist *= mag.sqrt()
        cell = 2 if branch == 1 else 4
        field = self._pad(torch.cat([hist, col], 1), 2 * cell)
        avg = self._windows(field, cell, 2).mean((-1, -2))
        step = cell // 2
        tiles = self._windows(avg, 3 * step + 1, 1)[:, :, :16, :16, ::step, ::step]
        tiles = tiles.permute(0, 2, 3, 1, 4, 5).reshape(b, 256, 11, 16)
        hist = tiles[:, :, :8].flatten(2)
        hist = hist * (hist.square().mean(-1, keepdim=True) + 0.00003).rsqrt()
        colors = tiles[:, :, 8:]
        mean = colors.mean(-1, keepdim=True)
        delta = colors - mean
        delta = delta * (delta.square().mean((-1, -2), keepdim=True) + 0.002).rsqrt()
        return torch.cat([hist.clamp_max(4), delta.flatten(2), 4 * mean.squeeze(-1)], -1)

    def _context(self, parts):
        q = torch.cat(parts, -1)
        field = q.transpose(1, 2).reshape(len(q), -1, 16, 16)
        # Four overlapping local histograms cover a 16-pixel receptive field
        # on the posterior map, in addition to the source patch footprint.
        field = self._pad(field, 3)
        cells = self._windows(field, 4, 2).mean((-1, -2)).clamp_min_(0).sqrt_()
        groups = self._windows(cells, 3, 1)[:, :, :8, :8, ::2, ::2]
        return groups.permute(0, 2, 3, 4, 5, 1).reshape(len(q), 64, -1)

    def _codebook(self, x, order, branch, rng, flips):
        samples = []
        for i in range(0, len(order), 32):
            rgb = self._images(x[order[i:i + 32]])
            rgb = torch.where(flips[i:i + len(rgb), None, None, None], rgb.flip([3]), rgb)
            local = self._descriptors(rgb, branch)
            idx = torch.randint(local.size(1), (len(local), 32), device=self.device, generator=rng)
            samples.append(local.gather(1, idx[:, :, None].expand(-1, -1, local.size(2))).flatten(0, 1))
        data = torch.cat(samples)
        del samples
        mean = data.mean(0)
        data -= mean
        eig, axes = torch.linalg.eigh(data.T @ data / len(data))
        dim = 48 if branch == 3 else 32
        proj = axes[:, -dim:] * (eig[-dim:].clamp_min(0) + 0.02 * eig[-1] + 1e-7).rsqrt()
        z = (data @ proj).contiguous()
        del data
        k = min(64, len(z))
        mu = z[torch.randperm(len(z), generator=rng, device=self.device)[:k]]
        for _ in range(18):
            labels = (2 * (z @ mu.T) - mu.square().sum(1)).argmax(1)
            count = torch.bincount(labels, minlength=k)
            sums = torch.zeros_like(mu).index_add_(0, labels, z)
            mu = torch.where(count[:, None] > 0, sums / count.clamp_min(1)[:, None], mu)
        var = z.var(0, unbiased=False).clamp_min(0.02).expand_as(mu).contiguous()
        prior = torch.full((k,), 1 / k, device=self.device)
        z2 = z.square()
        floor = 0.035 * var[0] + 0.005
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
                bias, mu, inv, inv.sqrt(), prior.clamp_min(1e-6).rsqrt()[:, None])

    @staticmethod
    def _posterior(local, book):
        mean, proj, linear, quad, bias = book[:5]
        z = (local - mean) @ proj
        z2 = z.square()
        q = (z @ linear - 0.5 * (z2 @ quad) + bias).softmax(-1)
        return z, z2, q

    def _fisher(self, z, z2, q, branch):
        mu, inv, precision, scale = self.books[branch][5:]
        b, n, k = q.shape
        pooled = (q.transpose(1, 2)[:, None] * self.pools[n][None, :, None]).reshape(b, 6 * k, n)
        moments = pooled @ torch.cat([z, z2], -1)
        first, second = moments.reshape(b, 6, k, -1).chunk(2, -1)
        mass = pooled.sum(-1).reshape(b, 6, k, 1)
        centered = first - mass * mu
        second = ((second - (first + centered) * mu) * inv - mass) * 0.70710678
        fv = torch.cat([centered * precision, second], -1) * scale
        fv = (fv.sign() * fv.abs().sqrt()).flatten(2)
        fv = fv / fv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fv = (fv * self.region_weights).flatten(1)
        return (fv / fv.norm(dim=1, keepdim=True).clamp_min(1e-8)).to(self.storage)

    @staticmethod
    def _kernel(dots):
        return dots.float().clamp_(-1, 1).sub_(1).mul_(2.2).exp_()

    def _scores(self, rgb):
        pair = torch.cat([rgb, rgb.flip([3])])
        parts = []
        kernel = None
        for branch, gallery in enumerate(self.gallery):
            local = self._context(parts) if branch == 3 else self._descriptors(pair, branch)
            z, z2, q = self._posterior(local, self.books[branch])
            if branch < 2:
                parts.append(q)
            f = self._fisher(z, z2, q, branch)
            dots = f @ gallery.T
            values = self._kernel(dots).reshape(2, len(rgb), 2, -1).sum((0, 2))
            values *= self.branch_weights[branch] * 0.25
            kernel = values if kernel is None else kernel + values
        return kernel @ self.alpha

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.graph = None
        self.gallery = []
        self.books = []
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self._prepare()
        x = np.asarray(X_train)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(x)
        order = np.random.default_rng(seed).permutation(n)[:4096]
        rng = torch.Generator(device=self.device).manual_seed(int(seed))
        flips = torch.rand(len(order), device=self.device, generator=rng) < 0.5
        gram = torch.zeros(n, n, device=self.device)
        for branch, weight in enumerate(self.branch_weights):
            self.books.append(self._codebook(x, order, branch, rng, flips))
            width = 12 * self.books[-1][5].numel()
            gallery = torch.empty(2 * n, width, device=self.device, dtype=self.storage)
            for i in range(0, n, 32):
                rgb = self._images(x[i:i + 32])
                pair = torch.cat([rgb, rgb.flip([3])])
                local = self._descriptors(pair, branch)
                z, z2, q = self._posterior(local, self.books[branch])
                a, b = self._fisher(z, z2, q, branch).chunk(2)
                gallery[i:i + len(rgb)] = a
                gallery[n + i:n + i + len(rgb)] = b
            self.gallery.append(gallery)
            # The transpose block gives the reverse cross-orientation term.
            for i in range(0, n, 384):
                sl = slice(i, min(i + 384, n))
                a, b = gallery[:n], gallery[n:]
                same = self._kernel(a[sl] @ a.T)
                same += self._kernel(b[sl] @ b.T)
                cross = self._kernel(a[sl] @ b.T)
                gram[sl].add_(same + cross, alpha=weight * 0.25)
                gram[:, sl].add_(cross.T, alpha=weight * 0.25)
        gram.diagonal().add_(0.10)
        target = torch.zeros(n, len(self.classes), device=self.device)
        target.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None].long(), 1)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(target, factor).contiguous()
        del factor
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            self.static_image = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
            def single():
                rgb = self.static_image.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
                return self._scores(rgb).argmax(1)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                single()
                single()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.static_label = single()
            self.graph.replay()
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None]
        if len(x) == 1 and self.graph is not None:
            self.static_image.copy_(torch.from_numpy(np.ascontiguousarray(x)))
            self.graph.replay()
            return self.classes[self.static_label.cpu().numpy()]
        out = np.empty(len(x), dtype=self.classes.dtype)
        for i in range(0, len(x), 16):
            rgb = self._images(x[i:i + 16])
            out[i:i + len(rgb)] = self.classes[self._scores(rgb).argmax(1).cpu().numpy()]
        return out
