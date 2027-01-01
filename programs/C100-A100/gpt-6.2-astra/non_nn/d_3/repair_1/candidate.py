import math
import numpy as np
import torch


class Classifier:
    def __init__(self, components=64, dims=24, ridge=0.22):
        self.components = components
        self.dims = dims
        self.ridge = ridge

    def _images(self, x):
        return torch.as_tensor(x, device=self.device).permute(0, 3, 1, 2).float().mul_(1.0 / 255)

    @staticmethod
    def _windows(x, size, step):
        w = x.unfold(2, size, step).unfold(3, size, step)
        return w.permute(0, 2, 3, 1, 4, 5).reshape(x.shape[0], w.shape[2] * w.shape[3], -1)

    def _local(self, x, mode):
        if mode < 2:
            if mode == 1:
                x = x.reshape(-1, 3, 16, 2, 16, 2).mean((3, 5))
            size = 6
            w = self._windows(x, size, 2 if mode == 0 else 1)
            w = w.reshape(*w.shape[:2], 3, size * size)
            color = w.mean(-1, keepdim=True)
            centered = w - color
            energy = centered.square().mean((-2, -1), keepdim=True)
            texture = centered * torch.rsqrt(energy + 0.0016)
            return torch.cat((texture.flatten(2), color.flatten(2) * 5,
                              (energy + 0.0001).log().flatten(2)), -1)

        left = torch.cat((x[:, :, :, :1], x[:, :, :, :-1]), 3)
        right = torch.cat((x[:, :, :, 1:], x[:, :, :, -1:]), 3)
        top = torch.cat((x[:, :, :1], x[:, :, :-1]), 2)
        bottom = torch.cat((x[:, :, 1:], x[:, :, -1:]), 2)
        dx, dy = right - left, bottom - top
        channel = (dx.square() + dy.square()).argmax(1, keepdim=True)
        gx, gy = dx.gather(1, channel), dy.gather(1, channel)
        magnitude = (gx.square() + gy.square()).sqrt()
        angle = torch.atan2(gy, gx) * (8.0 / math.pi)
        base = angle.floor()
        frac = angle - base
        index = base.long().remainder_(8)
        hist = x.new_zeros((len(x), 8, 32, 32))
        hist.scatter_add_(1, index, magnitude * (1 - frac))
        hist.scatter_add_(1, (index + 1) % 8, magnitude * frac)
        cells = torch.cat((hist, x), 1).reshape(-1, 11, 16, 2, 16, 2).mean((3, 5))
        blocks = self._windows(cells, 4, 1).reshape(len(x), 169, 11, 16)
        h = blocks[:, :, :8].flatten(2)
        h = (h / (h.sum(2, keepdim=True) + 0.035)).sqrt()
        c = blocks[:, :, 8:]
        mu = c.mean(3, keepdim=True)
        return torch.cat((h, ((c - mu) * 0.65).flatten(2), mu.flatten(2)), 2)

    def _dictionary(self, x, indices, rng, mode):
        samples = []
        for start in range(0, len(indices), 48):
            batch = self._images(x[indices[start:start + 48]])
            batch[::2] = batch[::2].flip((3,))
            w = self._local(batch, mode)
            chosen = torch.as_tensor(rng.integers(w.shape[1], size=(len(w), 48)),
                                     device=self.device)
            rows = torch.arange(len(w), device=self.device)[:, None]
            samples.append(w[rows, chosen].flatten(0, 1))
        a = torch.cat(samples)
        center = a.mean(0)
        a.sub_(center)
        vals, vecs = torch.linalg.eigh(a.T @ a / len(a))
        d = min(self.dims, len(vals))
        transform = (vecs[:, -d:] * (vals[-d:].clamp_min(0) + vals[-1] * 0.001 + 1e-8).rsqrt()).contiguous()
        z = a @ transform
        z2 = z.square()
        k = min(self.components, len(z))
        means = z[torch.as_tensor(rng.choice(len(z), k, replace=False), device=self.device)]
        for _ in range(12):
            idx = (2 * (z @ means.T) - means.square().sum(1)).argmax(1)
            count = torch.bincount(idx, minlength=k).float()[:, None]
            sums = torch.zeros_like(means).index_add_(0, idx, z)
            means = torch.where(count > 0, sums / count.clamp_min(1), means)
        var = (torch.zeros_like(means).index_add_(0, idx, z2) /
               count.clamp_min(1) - means.square()).clamp_min_(0.09)
        prior = count.flatten().clamp_min(1)
        prior /= prior.sum()
        for _ in range(16):
            inv = var.reciprocal()
            bias = prior.log() - 0.5 * (var.log() + means.square() * inv).sum(1)
            q = torch.softmax(z @ (means * inv).T - 0.5 * (z2 @ inv.T) + bias, 1)
            n = q.sum(0).clamp_min_(1e-7)
            means = (q.T @ z) / n[:, None]
            var = ((q.T @ z2) / n[:, None] - means.square()).clamp_min_(0.06)
            prior = n.clamp_min(1)
            prior /= prior.sum()
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (var.log() + means.square() * inv).sum(1)
        grid = (14, 11, 13)[mode]
        coord = (torch.arange(grid, device=self.device) + 0.5) / grid
        hi = ((coord - 0.25) * 2).clamp(0, 1)
        regions = [torch.ones((grid, grid), device=self.device)]
        regions.extend(y[:, None] * xw[None, :] for y in (1 - hi, hi) for xw in (1 - hi, hi))
        spatial = torch.stack(regions).reshape(5, -1)
        return (center, transform, means, inv, (means * inv).T.contiguous(),
                (-0.5 * inv.T).contiguous(), bias, prior, spatial)

    def _encode(self, x, mode, model):
        center, transform, means, inv, linear, quadratic, bias, prior, spatial = model
        z = (self._local(x, mode) - center) @ transform
        z2 = z.square()
        q = torch.softmax(z @ linear + z2 @ quadratic + bias, -1)
        weights = q[:, None] * spatial[None, :, :, None]
        mass = weights.sum(2).unsqueeze(-1)
        stats = weights.transpose(2, 3) @ torch.cat((z, z2), -1)[:, None]
        first, second = stats.chunk(2, -1)
        residual = first - mass * means
        variance = (second - means * (first + residual)) * inv - mass
        fv = torch.cat((residual * inv.sqrt(), variance * (0.5 ** 0.5)), -1)
        fv *= prior.rsqrt()[:, None]
        fv = fv.flatten(2)
        fv = fv.sign() * fv.abs().sqrt()
        fv /= fv.norm(dim=2, keepdim=True).clamp_min_(1e-8)
        fv[:, 0] *= math.sqrt(0.36)
        fv[:, 1:] *= 0.4
        return fv.flatten(1).to(self.storage_dtype)

    @staticmethod
    def _kernel(dot):
        s = dot.float()
        sq = s.square()
        return 0.30 * s + 0.48 * sq + 0.22 * sq.square()

    def _views(self, x, mode, model):
        features = self._encode(torch.cat((x, x.flip((3,))), 0), mode, model)
        return features.chunk(2, 0)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        rng = np.random.default_rng(seed)
        self.models = []
        self.banks = []
        gram = torch.zeros((n, n), dtype=torch.float32, device=self.device)
        for mode in range(3):
            indices = rng.permutation(n)[:3072]
            model = self._dictionary(X_train, indices, rng, mode)
            self.models.append(model)
            for start in range(0, n, 64):
                end = min(start + 64, n)
                v, f = self._views(self._images(X_train[start:end]), mode, model)
                if start == 0:
                    bank = torch.empty((2, n, v.shape[1]), dtype=self.storage_dtype, device=self.device)
                bank[0, start:end].copy_(v)
                bank[1, start:end].copy_(f)
            self.banks.append(bank)
            for start in range(0, n, 256):
                end = min(start + 256, n)
                block = gram[start:end]
                for target in bank.unbind():
                    for source in bank.unbind():
                        block.add_(self._kernel(source[start:end] @ target.T), alpha=1.0 / 12)
        gram.diagonal().add_(self.ridge)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(targets, factor).contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        out = np.empty(len(X), dtype=self.classes.dtype)
        for i in range(len(X)):
            image = X[i]
            if isinstance(image, np.ndarray):
                image = np.ascontiguousarray(image)
            x = self._images(image[None])
            kernel = self.alpha.new_zeros((1, len(self.alpha)))
            for mode, (model, bank) in enumerate(zip(self.models, self.banks)):
                views = torch.cat(self._views(x, mode, model), 0)
                for target in bank.unbind():
                    direct, flipped = self._kernel(views @ target.T).chunk(2, 0)
                    kernel.add_(direct).add_(flipped)
            idx = (kernel @ self.alpha).argmax(1).item()
            out[i] = self.classes[idx]
        return out
