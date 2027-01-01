import math
import numpy as np
import torch


class Classifier:
    def _pixels(self, images):
        return torch.as_tensor(images, device=self.device).float().permute(0, 3, 1, 2) / 255.0

    def _maps(self, x):
        r, g, b = x.unbind(1)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        colors = torch.stack((lum, r - g, b - 0.5 * (r + g)), dim=1)
        dx = torch.roll(x, -1, 3) - torch.roll(x, 1, 3)
        dy = torch.roll(x, -1, 2) - torch.roll(x, 1, 2)
        dx[:, :, :, 0] = x[:, :, :, 1] - x[:, :, :, 0]
        dx[:, :, :, -1] = x[:, :, :, -1] - x[:, :, :, -2]
        dy[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        dy[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        strength = dx.square() + dy.square()
        channel = strength.argmax(1, keepdim=True)
        gx = dx.gather(1, channel)
        gy = dy.gather(1, channel)
        angle = torch.atan2(gy, gx) * (4.0 / math.pi)
        lower = angle.floor()
        fraction = angle - lower
        magnitude = (gx.square() + gy.square()).sqrt()
        bins = lower.long().remainder(8)
        hist = x.new_zeros((len(x), 8, 32, 32))
        hist.scatter_(1, bins, magnitude * (1 - fraction))
        hist.scatter_add_(1, (bins + 1).remainder(8), magnitude * fraction)
        return torch.cat((colors, hist), dim=1)

    def _local(self, maps, scale):
        cell, width, step = scale
        cells = maps.unfold(2, cell, step).unfold(3, cell, step).mean((-1, -2))
        stride = cell // step
        extent = 1 + (width - 1) * stride
        windows = cells.unfold(2, extent, 1).unfold(3, extent, 1)
        windows = windows[..., ::stride, ::stride].permute(0, 2, 3, 1, 4, 5)
        grid = windows.shape[1]
        patches = windows.reshape(len(maps), grid * grid, 11, width * width)
        color = patches[:, :, :3]
        avg = color.mean(-1, keepdim=True)
        residual = color - avg
        contrast = (0.012 + residual.square().mean((-1, -2), keepdim=True)).rsqrt()
        grad = patches[:, :, 3:].flatten(2)
        grad = (grad / (grad.mean(-1, keepdim=True) + 0.025)).clamp_max(8).sqrt()
        return torch.cat((grad, (contrast * residual).flatten(2), 4 * avg.squeeze(-1)), -1)

    def _dictionary(self, sample, scale):
        raw = []
        for batch in sample.split(32):
            v = self._local(self._maps(self._pixels(batch)), scale)
            indices = torch.randperm(v.shape[1], generator=self.rng, device=self.device)[:48]
            raw.append(v[:, indices].reshape(-1, v.shape[-1]))
        raw = torch.cat(raw)
        center = raw.mean(0)
        raw -= center
        values, vectors = torch.linalg.eigh(raw.T @ raw / len(raw))
        dim = min(24, len(values))
        projection = vectors[:, -dim:] * (values[-dim:].clamp_min(0.002) + 0.015).rsqrt()
        v = raw @ projection
        k = min(48, len(v))
        means = v[torch.randperm(len(v), device=self.device, generator=self.rng)[:k]].clone()
        for _ in range(16):
            distance = means.square().sum(1) - 2 * v @ means.T
            assignment = distance.argmin(1)
            counts = torch.bincount(assignment, minlength=k).float()
            sums = torch.zeros_like(means).index_add_(0, assignment, v)
            replacements = v[torch.randint(len(v), (k,), generator=self.rng, device=self.device)]
            means = torch.where(counts[:, None] > 0, sums / counts[:, None].clamp_min(1), replacements)
        variance = v.var(0, unbiased=False).clamp_min(0.05).expand_as(means).clone()
        prior = torch.full_like(means[:, 0], 1 / k)
        square = v.square()
        for _ in range(20):
            inv = variance.reciprocal()
            offset = prior.log() - 0.5 * (means.square() * inv + variance.log()).sum(1)
            q = (v @ (means * inv).T - 0.5 * square @ inv.T + offset).softmax(1)
            mass = q.sum(0).clamp_min(0.001)
            means = q.T @ v / mass[:, None]
            variance = (q.T @ square / mass[:, None] - means.square()).clamp_min(0.045)
            prior = mass / mass.sum()
        inv = variance.reciprocal()
        offset = prior.log() - 0.5 * (means.square() * inv + variance.log()).sum(1)
        grid = (32 - cell_extent(scale)) // scale[2] + 1
        coord = torch.linspace(-1, 1, grid, device=self.device)
        yy, xx = torch.meshgrid(coord, coord, indexing="ij")
        pools = [torch.ones_like(xx)]
        for sy in (-1, 1):
            for sx in (-1, 1):
                pools.append((0.5 + sy * yy).clamp(0, 1) * (0.5 + sx * xx).clamp(0, 1))
        pooling = torch.stack(pools).flatten(1)
        return (center, projection, means, inv.sqrt(), prior.rsqrt(), (means * inv).T.contiguous(),
                (-0.5 * inv).T.contiguous(), offset, pooling)

    def _encode(self, maps, scale, model):
        center, proj, mu, precision, balance, lin, quad, offset, pooling = model
        v = (self._local(maps, scale) - center) @ proj
        sq = v.square()
        q = (v @ lin + sq @ quad + offset).softmax(-1)
        w = (q.transpose(1, 2)[:, None] * pooling[None, :, None]).flatten(1, 2)
        mass = w.sum(-1).reshape(len(v), 5, len(mu), 1)
        first = (w @ v).reshape(len(v), 5, *mu.shape)
        second = (w @ sq).reshape_as(first)
        second = ((second - 2 * mu * first + mu.square() * mass) * precision.square() - mass)
        first = (first - mass * mu) * precision
        f = torch.cat((first, second * 0.70710678), -1) * balance[:, None]
        f = (f.sign() * f.abs().sqrt()).flatten(2)
        f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        f[:, 0] *= 1.4
        return (f.flatten(1) / math.sqrt(5.96)).half()

    def _views(self, images):
        x = self._pixels(images)
        maps = self._maps(torch.cat((x, x.flip((3,))), 0))
        return [self._encode(maps, scale, model) for scale, model in zip(self.scales, self.models)]

    def _kernel(self, views):
        n = len(views[0]) // 2
        total = None
        for v, ref in zip(views, self.bank):
            dots = (v @ ref.T).float()
            if total is None:
                total = dots
            else:
                total += dots
        total *= 1 / len(views)
        kernel = (3.5 * (total - 1)).exp_()
        kernel += 0.12 * total
        return kernel.reshape(2, n, 2, self.count).mean((0, 2))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rng = torch.Generator(device=self.device).manual_seed(int(seed))
        self.classes, ids = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        self.count = len(ids)
        n = self.count
        images = torch.as_tensor(X_train, device=self.device)
        sample = images[torch.randperm(n, device=self.device, generator=self.rng)[:2048]]
        self.scales = [(2, 4, 2), (4, 3, 2), (4, 5, 2)]
        self.models = [self._dictionary(sample, scale) for scale in self.scales]
        self.bank = []
        for start in range(0, n, 64):
            batch = images[start:start + 64]
            views = self._views(batch)
            if start == 0:
                self.bank = [v.new_empty(2 * n, v.shape[1]) for v in views]
            for ref, v in zip(self.bank, views):
                a, b = v.chunk(2)
                ref[start:start + len(batch)] = a
                ref[n + start:n + start + len(batch)] = b
        gram = torch.empty((n, n), device=self.device)
        for start in range(0, n, 192):
            stop = min(n, start + 192)
            views = [torch.cat((ref[start:stop], ref[n + start:n + stop])) for ref in self.bank]
            gram[start:stop] = self._kernel(views)
        gram.diagonal().add_(0.035)
        labels = torch.as_tensor(ids, device=self.device)
        target = torch.eye(len(self.classes), device=self.device)[labels]
        self.bias = target.mean(0)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(target - self.bias, factor)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if isinstance(X, np.ndarray):
            X = np.ascontiguousarray(X)
        result = []
        for i in range(len(X)):
            views = self._views(X[i:i + 1])
            scores = self._kernel(views) @ self.alpha + self.bias
            result.append(scores.argmax(1))
        return self.classes[torch.cat(result).cpu().numpy()] if result else self.classes[:0]


def cell_extent(scale):
    return scale[0] * scale[1]
