import math
import time

import numpy as np
import torch


class Classifier:
    def _images(self, x):
        return torch.as_tensor(
            np.ascontiguousarray(x), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    @staticmethod
    def _windows(x, size, step):
        w = x.unfold(2, size, step).unfold(3, size, step)
        return w.permute(0, 2, 3, 1, 4, 5).flatten(3)

    @staticmethod
    def _opponent(x):
        r, g, b = x.unbind(1)
        return torch.stack(
            ((r + 2 * g + b) * 0.25, (r - g) * 0.7,
             (b - (r + g) * 0.5) * 0.8), dim=1
        )

    def _raw(self, x, size):
        w = self._windows(self._opponent(x), size, 2)
        w = w.reshape(*w.shape[:3], 3, size * size)
        mu = w.mean(-1, keepdim=True)
        centered = w - mu
        scale = (centered.square().mean((-1, -2), keepdim=True) + 0.0016).rsqrt()
        return torch.cat(
            ((centered * scale).flatten(3),
             (mu.squeeze(-1) - self.color_center) * (size * 1.6),
             scale.squeeze(-1).log() * (size * 0.25)), -1
        )

    def _sift(self, x, size):
        rgb = self._opponent(x)
        ix = self.right
        jx = self.left
        dx = x.index_select(3, ix) - x.index_select(3, jx)
        dy = x.index_select(2, ix) - x.index_select(2, jx)
        energy = dx.square() + dy.square()
        channel = energy.argmax(1, keepdim=True)
        dx = dx.gather(1, channel)
        dy = dy.gather(1, channel)
        mag = (dx.square() + dy.square()).sqrt()
        angle = torch.atan2(dy, dx) * (8.0 / math.pi)
        distance = (angle - self.angles + 8).remainder(16) - 8
        hist = (1 - distance.abs()).clamp_min_(0) * mag
        cells = torch.cat((hist, rgb), dim=1)
        cells = cells.reshape(len(x), 19, 16, 2, 16, 2).mean((3, 5))
        w = self._windows(cells, size, 1)
        h, c = w.split((16 * size * size, 3 * size * size), dim=-1)
        h = (h / (h.mean(-1, keepdim=True) + 0.003)).clamp_max_(8).sqrt()
        c = c.reshape(*c.shape[:3], 3, size * size)
        mu = c.mean(-1, keepdim=True)
        return torch.cat(
            (h, ((c - mu) * 3.5).flatten(3),
             (mu.squeeze(-1) - self.color_center) * (size * 2)), -1
        )

    @staticmethod
    def _project(v, model):
        return ((v - model["center"]) @ model["projection"]).clamp_(-7, 7)

    @staticmethod
    def _posterior(z, model):
        logits = z @ model["linear"] + z.square() @ model["quadratic"]
        return (logits + model["bias"]).softmax(-1)

    def _local(self, x, model):
        kind = model["kind"]
        if kind == "raw":
            return self._raw(x, model["size"])
        if kind == "sift":
            return self._sift(x, model["size"])
        parent = self.models[model["parent"]]
        z = self._project(self._local(x, parent), parent)
        q = self._posterior(z, parent)
        moments = q.unsqueeze(-1) * (
            z[..., None, :4] - parent["means"][:, :4]
        ) * parent["invstd"][:, :4]
        local = torch.cat((q.unsqueeze(-1), moments), -1).flatten(3)
        local = local.permute(0, 3, 1, 2)
        pooled = local.unfold(2, 3, 2).unfold(3, 3, 2).mean((-1, -2))
        pooled = pooled.sign() * pooled.abs().sqrt()
        return self._windows(pooled, 2, 1)

    def _dictionary(self, x, model, dims, k):
        indices = self.rng.choice(len(x), min(len(x), 3500), replace=False)
        samples = []
        for start in range(0, len(indices), 32):
            v = self._local(self._images(x[indices[start:start + 32]]), model)
            v = v.flatten(1, 2)
            locations = torch.randperm(v.shape[1], generator=self.gen,
                                       device=self.device)[:28]
            samples.append(v[:, locations].reshape(-1, v.shape[-1]).half())
        data = torch.cat(samples).float()
        del samples
        center = data.mean(0)
        data.sub_(center)
        cov = data.T @ data / len(data)
        values, vectors = torch.linalg.eigh(cov.double())
        dims = min(dims, len(values))
        values = values[-dims:].float().clamp_min_(0)
        projection = vectors[:, -dims:].float() * (
            values + values.max() * 0.008 + 1e-6
        ).rsqrt()
        model.update(center=center, projection=projection)
        z = (data @ projection).clamp_(-7, 7)
        del data
        k = min(k, len(z))
        means = z[torch.randperm(len(z), generator=self.gen, device=self.device)[:k]]
        z2 = z.square()
        for _ in range(10):
            cluster = (z @ means.T - 0.5 * means.square().sum(1)).argmax(1)
            count = torch.bincount(cluster, minlength=k).float().unsqueeze(1)
            sums = torch.zeros_like(means).index_add_(0, cluster, z)
            means = torch.where(count > 0, sums / count.clamp_min(1), means)
        var = torch.ones_like(means) * 0.65
        prior = torch.full((k,), 1 / k, device=self.device)
        for iteration in range(16):
            inv = var.reciprocal()
            model.update(
                linear=(means * inv).T.contiguous(),
                quadratic=(-0.5 * inv).T.contiguous(),
                bias=prior.log() - 0.5 * (means.square() * inv + var.log()).sum(1)
            )
            if iteration == 15:
                break
            q = self._posterior(z, model)
            n = q.sum(0).clamp_min_(0.001)
            updated = q.T @ z / n[:, None]
            variance = q.T @ z2 / n[:, None] - updated.square()
            means = torch.where(n[:, None] > 2, updated, means)
            var = torch.where(n[:, None] > 2, variance, var).clamp_(0.075, 8)
            prior = (n + 2) / (n.sum() + 2 * k)
        model.update(means=means, invstd=var.rsqrt(), prior=prior)

    def _spatial(self, h, w):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        weights = [torch.ones_like(xx)]
        for cy in (0.19, 0.5, 0.81):
            for cx in (0.19, 0.5, 0.81):
                weights.append(torch.exp(-((xx - cx).square() + (yy - cy).square())
                                         / (2 * 0.215 ** 2)))
        return torch.stack(weights).flatten(1)

    def _encode(self, x, model):
        z = self._project(self._local(x, model), model)
        b, h, w, d = z.shape
        z = z.reshape(b, h * w, d)
        q = self._posterior(z, model)
        if "spatial" not in model:
            model["spatial"] = self._spatial(h, w)
        spatial = model["spatial"]
        assignments = (q.transpose(1, 2)[:, None] * spatial[None, :, None])
        k = q.shape[-1]
        n = assignments.sum(-1, keepdim=True)
        moments = assignments.reshape(b, -1, h * w) @ torch.cat((z, z.square()), -1)
        first, second = moments.reshape(b, len(spatial), k, 2 * d).split(d, -1)
        mu = model["means"]
        s = model["invstd"]
        delta = first - n * mu
        second = ((second - (first + delta) * mu) * s.square() - n) * 0.70710678
        count = n - spatial.sum(1)[None, :, None, None] * model["prior"][:, None]
        f = torch.cat((count, delta * s, second), -1)
        f *= model["prior"].rsqrt()[:, None]
        f = (f.sign() * f.abs().sqrt()).flatten(2)
        f = f / f.norm(dim=-1, keepdim=True).clamp_min_(1e-8)
        f[:, 0] *= 1.9
        return f.flatten(1)

    def _feature(self, x, model):
        f = self._encode(torch.cat((x, x.flip((3,))), 0), model)
        a, b = f.chunk(2, 0)
        f = a + b
        return (f / f.norm(dim=1, keepdim=True).clamp_min_(1e-8)).half()

    @staticmethod
    def _kernel(dot):
        dot = dot.float()
        return dot + 1.6 * dot.square() + 0.7 * (3.5 * (dot - 1)).exp()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        start_time = time.monotonic()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.models = []
        self.classes, yi = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(yi)
        grid = torch.arange(32, device=self.device)
        self.right = (grid + 1).clamp_max(31)
        self.left = (grid - 1).clamp_min(0)
        self.angles = torch.arange(16, device=self.device).reshape(1, -1, 1, 1)
        self.color_center = torch.tensor([0.48, 0.0, 0.0], device=self.device)
        gram = torch.zeros(n, n, device=self.device)
        specs = [
            ("raw", 6, 32, 48, 0),
            ("sift", 4, 32, 48, 0),
            ("mid", 0, 40, 48, 0),
            ("raw", 11, 40, 48, 0),
            ("mid", 0, 40, 48, 1),
        ]
        durations = []
        for kind, size, dims, k, parent in specs:
            now = time.monotonic()
            if durations and now - start_time + max(durations) * 1.65 + 240 > 4190:
                break
            model = dict(kind=kind, size=size, parent=parent)
            self._dictionary(X_train, model, dims, k)
            bank = None
            for i in range(0, n, 48):
                features = self._feature(self._images(X_train[i:i + 48]), model)
                if bank is None:
                    bank = torch.empty((n, features.shape[1]), device=self.device,
                                       dtype=torch.float16)
                bank[i:i + len(features)].copy_(features)
            model["bank"] = bank
            self.models.append(model)
            for i in range(0, n, 768):
                part = bank[i:i + 768]
                for j in range(0, i + 1, 768):
                    other = bank[j:j + 768]
                    block = self._kernel(part @ other.T)
                    gram[i:i + len(part), j:j + len(other)].add_(block)
                    if j != i:
                        gram[j:j + len(other), i:i + len(part)].add_(block.T)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            durations.append(time.monotonic() - now)
        gram.diagonal().add_(0.65 * len(self.models))
        y = torch.zeros(n, len(self.classes), device=self.device)
        labels = torch.as_tensor(yi, dtype=torch.long, device=self.device)
        y.scatter_(1, labels[:, None], 1)
        self.offset = y.mean(0)
        y -= self.offset
        chol = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(y, chol).contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        result = []
        for i in range(0, len(X), 32):
            x = self._images(X[i:i + 32])
            kernel = None
            for model in self.models:
                f = self._feature(x, model)
                k = self._kernel(f @ model["bank"].T)
                if kernel is None:
                    kernel = k
                else:
                    kernel.add_(k)
            scores = kernel @ self.alpha + self.offset
            result.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(result)]
