import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.specs = (
            ("rgb", 5, 2, 24, 48),
            ("rgb", 9, 2, 32, 48),
            ("grad", 3, 1, 32, 64),
            ("grad", 4, 1, 36, 48),
        )

    def _images(self, x):
        x = torch.as_tensor(np.ascontiguousarray(x), device=self.device)
        return x.permute(0, 3, 1, 2).float().mul_(1.0 / 255)

    def _grad_cells(self, x, cell):
        padded = torch.cat((x[:, :, :, :1], x, x[:, :, :, -1:]), 3)
        dx = padded[:, :, :, 2:] - padded[:, :, :, :-2]
        padded = torch.cat((x[:, :, :1], x, x[:, :, -1:]), 2)
        dy = padded[:, :, 2:] - padded[:, :, :-2]
        index = (dx.square() + dy.square()).argmax(1, keepdim=True)
        dx = dx.gather(1, index)
        dy = dy.gather(1, index)
        magnitude = (dx.square() + dy.square()).sqrt()
        angle = torch.atan2(dy, dx) * (8.0 / math.pi)
        delta = (angle - self.angles + 4).remainder(8) - 4
        hist = (1 - delta.abs()).clamp_min_(0) * magnitude
        planes = torch.cat((hist, x), 1)
        return planes.unfold(2, cell, cell).unfold(3, cell, cell).mean((-2, -1))

    def _local(self, x, spec):
        kind, size, step, _, _ = spec
        if kind == "grad":
            cell = 2 if size == 3 else 3
            planes = self._grad_cells(x, cell)
        else:
            planes = x
        blocks = planes.unfold(2, size, step).unfold(3, size, step)
        b, c, h, w = blocks.shape[:4]
        blocks = blocks.permute(0, 2, 3, 1, 4, 5).reshape(b, h * w, c, -1)
        if kind == "grad":
            grad = blocks[:, :, :8].flatten(2)
            grad = (grad / (grad.sum(-1, keepdim=True) + 0.05)).sqrt()
            rgb = blocks[:, :, 8:]
            mean = rgb.mean(-1, keepdim=True)
            values = torch.cat((grad, ((rgb - mean) * 0.6).flatten(2),
                                mean.squeeze(-1) * 0.6), 2)
        else:
            mean = blocks.mean(-1, keepdim=True)
            centered = blocks - mean
            scale = (centered.square().mean((2, 3), keepdim=True) + 0.0016).rsqrt()
            values = torch.cat(((centered * scale).flatten(2),
                                mean.squeeze(-1) * math.sqrt(size),
                                scale.flatten(2).log()), 2)
        return values, h, w

    def _mixture(self, x, k):
        n, d = x.shape
        k = min(k, n)
        means = x[self.rng.choice(n, k, replace=False)].clone()
        for _ in range(12):
            sums = torch.zeros_like(means)
            counts = x.new_zeros(k)
            for block in x.split(8192):
                nearest = (2 * block @ means.T - means.square().sum(1)).argmax(1)
                sums.index_add_(0, nearest, block)
                counts.index_add_(0, nearest, torch.ones_like(block[:, 0]))
            means = torch.where(counts[:, None] > 0,
                                sums / counts[:, None].clamp_min(1), means)
        variance = x.var(0, unbiased=False).clamp_min(0.02).expand_as(means).clone()
        prior = x.new_full((k,), 1 / k)
        for _ in range(16):
            a, b, bias = self._density(means, variance, prior)
            total = torch.zeros_like(prior)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for block in x.split(8192):
                square = block.square()
                q = torch.softmax(block @ a + square @ b + bias, 1)
                total += q.sum(0)
                first += q.T @ block
                second += q.T @ square
            count = total[:, None].clamp_min(1e-6)
            new_mean = first / count
            active = count > 2
            variance = torch.where(active, (second / count - new_mean.square()).clamp_min(0.035),
                                   variance)
            means = torch.where(active, new_mean, means)
            prior = total.clamp_min(1) / total.clamp_min(1).sum()
        return means, variance, prior

    def _density(self, mean, var, prior):
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (mean.square() * inv + var.log()).sum(1)
        return (mean * inv).T.contiguous(), (-0.5 * inv).T.contiguous(), bias

    def _learn_local(self, images, spec):
        indices = self.rng.choice(len(images), min(6144, len(images)), replace=False)
        samples = []
        for group in np.array_split(indices, math.ceil(len(indices) / 64)):
            x = self._images(images[group])
            local, h, w = self._local(x, spec)
            pos = self.rng.integers(h * w, size=(len(group), min(32, h * w)))
            rows = torch.arange(len(group), device=self.device)[:, None]
            samples.append(local[rows, torch.as_tensor(pos, device=self.device)].flatten(0, 1))
        data = torch.cat(samples)
        center = data.mean(0)
        data -= center
        eig, vec = torch.linalg.eigh(data.T @ data / len(data))
        dims = spec[3]
        proj = vec[:, -dims:] * (eig[-dims:].clamp_min(0) + eig[-1] * 0.008 + 1e-7).rsqrt()
        mean, var, prior = self._mixture(data @ proj, spec[4])
        a, b, bias = self._density(mean, var, prior)
        axis_y = (torch.arange(h, device=self.device) + 0.5) / h
        axis_x = (torch.arange(w, device=self.device) + 0.5) / w
        y = ((axis_y - 0.25) * 2).clamp(0, 1)[:, None]
        x = ((axis_x - 0.25) * 2).clamp(0, 1)[None, :]
        bins = torch.stack((torch.ones_like(y * x), (1-y)*(1-x), (1-y)*x,
                            y*(1-x), y*x)).flatten(1)
        return (center, proj, mean, var.rsqrt(), prior.rsqrt(), a, b, bias, bins)

    def _encode(self, x):
        pieces = []
        for spec, model in zip(self.specs, self.models):
            center, proj, mean, istd, iprior, a, b, bias, bins = model
            local, _, _ = self._local(x, spec)
            z = (local - center) @ proj
            square = z.square()
            q = torch.softmax(z @ a + square @ b + bias, -1)
            pooled = q.transpose(1, 2)[:, None] * bins[None, :, None, :]
            count = pooled.sum(-1, keepdim=True)
            moments = pooled.flatten(1, 2) @ torch.cat((z, square), -1)
            first, second = moments.reshape(*count.shape[:-1], -1).chunk(2, -1)
            centered = first - count * mean
            second = ((second - mean * (first + centered)) * istd.square() - count)
            fv = torch.cat((centered * istd, second * (0.5 ** 0.5)), -1)
            fv = (fv * iprior[:, None]).flatten(2)
            fv = fv.sign() * fv.abs().sqrt()
            fv = fv / fv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            pieces.append(fv.flatten(1).to(self.storage))
        return torch.cat(pieces, 1)

    def _kernel(self, f):
        values = (f @ self.anchors).float() * (1 / (5 * len(self.specs)))
        values.clamp_(-1, 1)
        return 0.25 * values + 0.45 * values.square() + 0.30 * ((values - 1) * 3).exp()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self.rng = np.random.default_rng(seed)
        self.angles = torch.arange(8, device=self.device).reshape(1, 8, 1, 1)
        images = np.asarray(X_train)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = [self._learn_local(images, spec) for spec in self.specs]
        order = self.rng.permutation(n)
        landmarks = order[:min(12288, n)]
        m = len(landmarks)
        for start in range(0, m, 64):
            idx = landmarks[start:start + 64]
            features = self._encode(self._images(images[idx]))
            if start == 0:
                anchor_rows = torch.empty((m, features.shape[1]), device=self.device,
                                          dtype=self.storage)
            anchor_rows[start:start + len(idx)] = features
        self.anchors = anchor_rows.T
        kernel_mm = torch.cat([self._kernel(f) for f in anchor_rows.split(128)])
        kernel_mm = (kernel_mm + kernel_mm.T) * 0.5
        system = torch.zeros((m, m), device=self.device, dtype=torch.float64)
        rhs = system.new_zeros(m, len(self.classes))
        targets = torch.eye(len(self.classes), device=self.device, dtype=torch.float64)
        for start in range(0, n, 512):
            idx = order[start:start + 512]
            rows = []
            for j in range(0, len(idx), 48):
                part = idx[j:j + 48]
                x = self._images(images[part])
                for_view = self._kernel(self._encode(x))
                rev_view = self._kernel(self._encode(x.flip((3,))))
                rows.append(torch.stack((for_view, rev_view), 1).flatten(0, 1))
            k = torch.cat(rows).double()
            target = targets[torch.as_tensor(labels[idx], device=self.device)].repeat_interleave(2, 0)
            system.addmm_(k.T, k)
            rhs.addmm_(k.T, target)
        system.add_(kernel_mm, alpha=0.12)
        system.diagonal().add_(0.012)
        self.weights = torch.cholesky_solve(rhs, torch.linalg.cholesky(system)).float()
        self._scores(self._images(images[:1]))
        return self

    def _scores(self, x):
        n = len(x)
        both = torch.cat((x, x.flip((3,))), 0)
        scores = self._kernel(self._encode(both)) @ self.weights
        return scores[:n] + scores[n:]

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 32):
            x = self._images(images[start:start + 32])
            indices = self._scores(x).argmax(1).cpu().numpy()
            result[start:start + len(x)] = self.classes[indices]
        return result
