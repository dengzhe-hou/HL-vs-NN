import math

import numpy as np
import torch


class Classifier:
    def __init__(self, components=64, dims=32, ridge=0.35):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _images(self, images):
        if isinstance(images, np.ndarray):
            images = torch.from_numpy(np.ascontiguousarray(images))
        return images.to(device=self.device, dtype=torch.float32).mul_(1.0 / 255.0)

    @staticmethod
    def _windows(x, width, stride):
        patches = x.unfold(1, width, stride).unfold(2, width, stride)
        return patches.flatten(3)

    def _pixels(self, x):
        patches = self._windows(x, 6, 2)
        colors = patches.reshape(*patches.shape[:3], 3, 36).mean(-1)
        centered = patches - patches.mean(-1, keepdim=True)
        contrast = (centered.square().mean(-1, keepdim=True) + 0.0025).sqrt()
        return torch.cat((centered / contrast, 3.0 * colors, 3.0 * contrast), -1)

    def _gradients(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        0.5 * (x[:, :, 2:] - x[:, :, :-2]),
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1],
                        0.5 * (x[:, 2:] - x[:, :-2]),
                        x[:, -1:] - x[:, -2:-1]), 1)
        strength = dx.square() + dy.square()
        channel = strength.argmax(-1, keepdim=True)
        gx = dx.gather(-1, channel)
        gy = dy.gather(-1, channel)
        magnitude = (gx.square() + gy.square()).sqrt()
        angle = torch.atan2(gy, gx) * (8.0 / math.pi)
        lower = angle.floor()
        fraction = angle - lower
        index = lower.long().remainder(8)
        hist = x.new_zeros((*x.shape[:3], 8))
        hist.scatter_add_(-1, index, magnitude * (1.0 - fraction))
        hist.scatter_add_(-1, (index + 1).remainder(8), magnitude * fraction)
        cells = torch.cat((hist, x), -1).reshape(-1, 16, 2, 16, 2, 11).mean((2, 4))
        patches = self._windows(cells, 4, 1).reshape(len(x), 13, 13, 11, 16)
        texture = patches[..., :8, :].flatten(3)
        texture = (texture / (texture.sum(-1, keepdim=True) + 0.08)).sqrt()
        colors = patches[..., 8:, :].flatten(3)
        return torch.cat((texture, 0.35 * colors), -1)

    def _context(self, z, q):
        b, h, w, _ = z.shape
        local = torch.cat((q.sqrt(), z.clamp(-3, 3) * 0.13), -1)
        cells = local.reshape(b, h // 2, 2, w // 2, 2, -1).mean((2, 4))
        return self._windows(cells, 3, 1)

    def _sample(self, images, kind, rng):
        chosen = rng.permutation(len(images))[:min(4096, len(images))]
        samples = []
        for start in range(0, len(chosen), 48):
            x = self._images(images[chosen[start:start + 48]])
            if kind == 1:
                raw = self._gradients(x)
            else:
                raw = self._pixels(x)
                if kind == 2:
                    z, q = self._project(raw, self.models[0])
                    raw = self._context(z, q)
            local = raw.flatten(1, 2)
            count = min(24, local.shape[1])
            indices = torch.as_tensor(rng.integers(local.shape[1], size=(len(x), count)),
                                      device=self.device)
            rows = torch.arange(len(x), device=self.device)[:, None]
            samples.append(local[rows, indices].flatten(0, 1))
        return torch.cat(samples)

    def _learn(self, raw, dim, components, rng):
        center = raw.mean(0)
        raw.sub_(center)
        cov = (raw.T @ raw) / len(raw)
        values, axes = torch.linalg.eigh(cov)
        dim = min(dim, raw.shape[-1])
        values = values[-dim:].clamp_min(0)
        projection = (axes[:, -dim:] *
                      (values + values.mean().clamp_min(1e-8) * 0.035).rsqrt())
        z = raw @ projection
        size = min(components, len(z))
        means = z[rng.choice(len(z), size=size, replace=False)].clone()
        for _ in range(14):
            ids = rng.choice(len(z), min(24576, len(z)), replace=False)
            block = z[ids]
            dist = means.square().sum(1) - 2.0 * (block @ means.T)
            assignment = dist.argmin(1)
            counts = torch.bincount(assignment, minlength=size)
            sums = torch.zeros_like(means).index_add_(0, assignment, block)
            means = torch.where(counts[:, None] > 0,
                                sums / counts[:, None].clamp_min(1),
                                block[dist.min(1).values.topk(size).indices])
        variance = z.var(0, unbiased=False).clamp_min(0.01)
        variances = variance.expand_as(means).clone()
        prior = torch.full((size,), 1.0 / size, device=self.device)
        for _ in range(16):
            linear, quadratic, bias = self._log_density(means, variances, prior)
            mass = torch.zeros_like(prior)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for block in z.split(8192):
                squared = block.square()
                q = (block @ linear + squared @ quadratic + bias).softmax(1)
                mass += q.sum(0)
                first.addmm_(q.T, block)
                second.addmm_(q.T, squared)
            denom = mass[:, None] + 2.0
            new_means = (first + 2.0 * means) / denom
            second_moment = (second + 2.0 * (variance + means.square())) / denom
            variances = torch.maximum(second_moment - new_means.square(),
                                      0.045 * variance + 0.001)
            means = new_means
            prior = (mass + 1.0) / (len(z) + size)
        return (center, projection, *self._log_density(means, variances, prior),
                means, variances.rsqrt(), prior.rsqrt())

    @staticmethod
    def _log_density(means, variances, prior):
        inverse = variances.reciprocal()
        bias = prior.log() - 0.5 * (means.square() * inverse + variances.log()).sum(1)
        return (means * inverse).T.contiguous(), (-0.5 * inverse).T.contiguous(), bias

    @staticmethod
    def _project(raw, model):
        center, projection, linear, quadratic, bias = model[:5]
        z = (raw - center) @ projection
        q = (z @ linear + z.square() @ quadratic + bias).softmax(-1)
        return z, q

    @staticmethod
    def _unit(x):
        return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-8)

    def _fisher(self, z, q, model):
        b, h, w, d = z.shape
        if (h, w) not in self.spatial:
            y = (torch.arange(h, device=self.device) + 0.5) / h
            x = (torch.arange(w, device=self.device) + 0.5) / w
            top = (1.5 - 2.0 * y).clamp(0, 1)
            left = (1.5 - 2.0 * x).clamp(0, 1)
            regions = [torch.ones((h, w), device=self.device)]
            regions.extend(v[:, None] * u[None, :] for v in (top, 1 - top)
                           for u in (left, 1 - left))
            self.spatial[h, w] = torch.stack(regions).reshape(1, 5, h * w, 1)
        weighted = q.reshape(b, 1, h * w, -1) * self.spatial[h, w]
        weighted = weighted.transpose(2, 3).reshape(b, -1, h * w)
        z = z.reshape(b, h * w, d)
        moments = weighted @ torch.cat((z, z.square()), -1)
        first, second = moments.reshape(b, 5, -1, 2 * d).split(d, -1)
        mass = weighted.sum(-1).reshape(b, 5, -1, 1)
        means, inv_std, inv_prior = model[-3:]
        residual = first - mass * means
        second = ((second - means * (first + residual)) * inv_std.square() - mass)
        scale = inv_prior[:, None]
        stats = torch.cat((residual * inv_std * scale,
                           second * (scale / math.sqrt(2.0))), -1)
        stats = stats.sign() * stats.abs().sqrt()
        stats = self._unit(stats.flatten(2))
        stats[:, 0] *= 1.4
        return self._unit(stats.flatten(1))

    def _features(self, x):
        augmented = torch.cat((x, x.flip((2,))), 0)
        pixel, context = self.models[0], self.models[2]
        z, q = self._project(self._pixels(augmented), pixel)
        deep = self._context(z, q)
        features = [self._fisher(z, q, pixel)]
        for raw, model in ((deep, context), (self._gradients(augmented), self.models[1])):
            z, q = self._project(raw, model)
            features.append(self._fisher(z, q, model))
        result = []
        for f in features:
            original, mirror = f.chunk(2, 0)
            result.append(self._unit(original + mirror).to(self.storage_dtype))
        return result

    def _kernel(self, features):
        similarities = None
        for f, bank, weight in zip(features, self.banks, (0.29, 0.43, 0.28)):
            s = (f @ bank.T).float()
            term = s.mul(1.8).sub_(1.8).exp_().mul_(0.55).add_(s, alpha=0.45)
            if similarities is None:
                similarities = term.mul_(weight)
            else:
                similarities.add_(term, alpha=weight)
        return similarities

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        rng = np.random.default_rng(int(seed))
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        self.models = []
        self.banks = []
        self.spatial = {}
        for kind, dim, size in ((0, self.dims, self.components),
                                (1, self.dims, self.components),
                                (2, self.dims + 16, self.components + 16)):
            sample = self._sample(X_train, kind, rng)
            self.models.append(self._learn(sample, dim, size, rng))
            del sample
        n = len(labels)
        for start in range(0, n, 48):
            features = self._features(self._images(X_train[start:start + 48]))
            if not self.banks:
                self.banks = [f.new_empty((n, f.shape[1])) for f in features]
            for f, bank in zip(features, self.banks):
                bank[start:start + len(f)].copy_(f)
        kernel = torch.empty((n, n), device=self.device)
        for start in range(0, n, 384):
            end = min(start + 384, n)
            kernel[start:end] = self._kernel([bank[start:end] for bank in self.banks])
        kernel.diagonal().add_(self.ridge)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)
        factor = torch.linalg.cholesky(kernel)
        del kernel
        self.alpha = torch.cholesky_solve(targets, factor).contiguous()
        del factor
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        predictions = []
        for start in range(0, len(X), 48):
            features = self._features(self._images(X[start:start + 48]))
            scores = self._kernel(features) @ self.alpha + self.prior
            predictions.append(scores.argmax(1))
        return self.classes[torch.cat(predictions).cpu().numpy()]
