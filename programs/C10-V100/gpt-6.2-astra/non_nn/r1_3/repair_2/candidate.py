import math
import numpy as np
import torch


class Classifier:
    def _image_batch(self, images):
        if not isinstance(images, torch.Tensor):
            images = np.asarray(images)
            if not images.flags.c_contiguous or any(s < 0 for s in images.strides):
                images = images.copy(order="C")
        if images.ndim == 3:
            images = images[None]
        return images

    def _images(self, images):
        images = self._image_batch(images)
        return torch.as_tensor(images, device=self.device).to(torch.float32) / 255

    def _local(self, x, kind):
        if kind < 2:
            size = (6, 10)[kind]
            p = x.unfold(1, size, 2).unfold(2, size, 2)
            p = p.reshape(len(x), p.shape[1], p.shape[2], -1)
            p = p - p.mean(-1, keepdim=True)
            return p * torch.rsqrt(p.square().mean(-1, keepdim=True) + 0.0016)

        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1],
                        (x[:, 2:] - x[:, :-2]) * 0.5,
                        x[:, -1:] - x[:, -2:-1]), 1)
        channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, channel)
        gy = dy.gather(-1, channel)
        mag = (gx.square() + gy.square()).clamp_min(1e-12).sqrt()
        alignment = (gx * self.cosines + gy * self.sines).abs() / mag
        hist = (alignment - 0.9238795).clamp_min_(0) * (mag / 0.0761205)
        cells = torch.cat((hist, x), -1).unfold(1, 4, 2).unfold(2, 4, 2).mean((-1, -2))
        blocks = cells.unfold(1, 3, 1).unfold(2, 3, 1)
        grad = blocks[:, :, :, :8].flatten(3)
        grad = (grad / (grad.sum(-1, keepdim=True) + 0.08)).sqrt()
        color = blocks[:, :, :, 8:].flatten(3)
        return torch.cat((grad, color * 0.28), -1)

    def _unit(self, x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True).clamp_min_(1e-12))

    def _project(self, p, model):
        z = (p - model["mean"]) @ model["proj"]
        if model["kind"] < 2:
            return self._unit(z)
        return z.clamp_(-6, 6)

    def _posterior(self, z, model):
        mu, var, prior = model["mu"], model["var"], model["prior"]
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
        logits = z @ (mu * inv).T - 0.5 * (z.square() @ inv.T) + bias
        return logits.softmax(-1)

    def _learn(self, imgs, kind):
        samples = []
        for start in range(0, len(imgs), 32):
            p = self._local(self._images(imgs[start:start + 32]), kind).flatten(1, 2)
            loc = torch.randint(p.shape[1], (len(p), 64), device=self.device)
            samples.append(p.gather(1, loc.unsqueeze(-1).expand(-1, -1, p.shape[-1])).flatten(0, 1))
        p = torch.cat(samples)
        del samples
        mean = p.mean(0)
        p -= mean
        eig, axes = torch.linalg.eigh((p.T @ p) / len(p))
        dim = (72, 96, 24)[kind]
        eig = eig[-dim:].clamp_min(1e-8)
        floor = (0.08, 0.12, 0.00004)[kind]
        proj = (axes[:, -dim:] * (eig + floor).rsqrt()).contiguous()
        model = dict(mean=mean, proj=proj, kind=kind)
        z = p @ proj
        del p
        z = self._unit(z) if kind < 2 else z.clamp_(-6, 6)
        k = min((512, 512, 32)[kind], len(z))
        centers = z[torch.randperm(len(z), device=self.device)[:k]].clone()
        for _ in range(24):
            subset = z[torch.randint(len(z), (8192,), device=self.device)]
            similarity = subset @ centers.T
            if kind == 2:
                similarity -= centers.square().sum(1) * 0.5
            ids = similarity.argmax(1)
            counts = torch.bincount(ids, minlength=k)
            sums = torch.zeros_like(centers).index_add_(0, ids, subset)
            updated = sums / counts.clamp_min(1)[:, None]
            if kind < 2:
                updated = self._unit(updated)
            centers = torch.where(counts[:, None] > 0, updated, subset[:k])
        if kind < 2:
            model["centers"] = centers.T.contiguous()
        else:
            model.update(mu=centers, var=torch.ones_like(centers),
                         prior=torch.full((k,), 1 / k, device=self.device))
            for _ in range(18):
                subset = z[torch.randint(len(z), (16384,), device=self.device)]
                q = self._posterior(subset, model)
                n = q.sum(0).clamp_min_(1e-4)
                mu = (q.T @ subset) / n[:, None]
                var = (q.T @ subset.square()) / n[:, None] - mu.square()
                model.update(mu=mu, var=var.clamp_min_(0.055),
                             prior=(n + 1) / (n.sum() + k))
        side = (14, 12, 13)[kind]
        a = (torch.arange(side, device=self.device) + 0.5) / side
        pools = []
        for grid in ((1, 2, 3) if kind < 2 else (1, 2)):
            for i in range(grid):
                for j in range(grid):
                    if grid == 1:
                        w = torch.ones((side, side), device=self.device)
                    else:
                        dist = (a[:, None] * grid - i - 0.5).square() + (a[None, :] * grid - j - 0.5).square()
                        w = torch.exp(-dist / 0.5)
                    pools.append((w / w.sum()).flatten())
        model["pool"] = torch.stack(pools)
        return model

    def _parts(self, x):
        parts = []
        for m in self.models:
            z = self._project(self._local(x, m["kind"]).flatten(1, 2), m)
            if m["kind"] < 2:
                response = (z @ m["centers"] - 0.12).clamp_min_(0).square_()
                h = (m["pool"] @ response).clamp_min_(1e-10).sqrt_()
            else:
                q = self._posterior(z, m)
                weights = q[:, None] * m["pool"][None, :, :, None]
                weights = weights.transpose(2, 3).flatten(1, 2)
                count = weights.sum(-1).reshape(len(x), -1, q.shape[-1], 1)
                shape = (len(x), -1, q.shape[-1], z.shape[-1])
                first = (weights @ z).reshape(shape)
                second = (weights @ z.square()).reshape(shape)
                mu, var = m["mu"], m["var"]
                second = (second - 2 * first * mu + count * (mu.square() - var)) / var
                first = (first - count * mu) * var.rsqrt()
                scale = m["prior"].rsqrt()[:, None]
                h = torch.cat((first * scale, second * (scale * 0.70710678)), -1)
                h = (h.sign() * h.abs().sqrt()).flatten(2)
            parts.append(h.flatten(1))
        return parts

    def _features(self, x):
        both = torch.stack((x, x.flip((2,))), 1).flatten(0, 1)
        parts = self._parts(both)
        return torch.cat([self._unit((p - mean) * scale) * weight
                          for p, (mean, scale), weight in zip(parts, self.stats, (0.60, 0.60, math.sqrt(0.28)))], 1).half()

    def _kernel(self, a, b):
        sim = (a @ b.T).float()
        sq = sim.square()
        values = sim.mul_(0.45).add_(sq, alpha=0.35).addcmul_(sq, sq, value=0.20)
        return values.view(len(a) // 2, 2, len(b) // 2, 2).mean((1, 3))

    def _solve(self, gram, labels):
        n = len(labels)
        step = 1024
        for start in range(0, n, step):
            end = min(n, start + step)
            diag = torch.linalg.cholesky(gram[start:end, start:end].contiguous())
            gram[start:end, start:end].copy_(diag)
            if end < n:
                below = gram[end:, start:end]
                panel = torch.linalg.solve_triangular(diag, below.T.contiguous(), upper=False).T.contiguous()
                below.copy_(panel)
                for row in range(end, n, step):
                    stop = min(n, row + step)
                    gram[row:stop, end:stop].addmm_(panel[row-end:stop-end], panel[:stop-end].T, alpha=-1)
        rhs = labels.clone()
        for start in range(0, n, step):
            end = min(n, start + step)
            diag = gram[start:end, start:end].contiguous()
            v = torch.linalg.solve_triangular(diag, rhs[start:end], upper=False)
            rhs[start:end].copy_(v)
            if end < n:
                rhs[end:].addmm_(gram[end:, start:end], v, alpha=-1)
        for start in reversed(range(0, n, step)):
            end = min(n, start + step)
            diag = gram[start:end, start:end].T.contiguous()
            v = torch.linalg.solve_triangular(diag, rhs[start:end], upper=True)
            rhs[start:end].copy_(v)
            if start:
                rhs[:start].addmm_(gram[start:end, :start].T, v, alpha=-1)
        return rhs

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        seed = int(seed)
        torch.manual_seed(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        X_train = self._image_batch(X_train)
        if isinstance(y_train, torch.Tensor):
            y_train = y_train.cpu().numpy()
        self.classes, inverse = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(inverse)
        rng = np.random.default_rng(seed % (1 << 64))
        sample = rng.choice(n, min(1536, n), replace=False)
        if isinstance(X_train, torch.Tensor):
            sample = torch.as_tensor(sample, dtype=torch.long, device=X_train.device)
        imgs = X_train[sample]
        angles = torch.arange(8, device=self.device) * (math.pi / 8)
        self.cosines, self.sines = angles.cos(), angles.sin()
        self.models = [self._learn(imgs, k) for k in range(3)]
        sums, squares = [], []
        m = min(len(imgs), 1024)
        for start in range(0, m, 32):
            parts = self._parts(self._images(imgs[start:min(m, start + 32)]))
            if not sums:
                sums = [p.sum(0) for p in parts]
                squares = [p.square().sum(0) for p in parts]
            else:
                for s, ss, p in zip(sums, squares, parts):
                    s += p.sum(0)
                    ss += p.square().sum(0)
        self.stats = []
        for s, ss in zip(sums, squares):
            mean = s / m
            var = (ss / m - mean.square()).clamp_min_(0)
            self.stats.append((mean, (var + 0.12 * var.mean() + 1e-9).pow(-0.35)))
        for start in range(0, n, 32):
            f = self._features(self._images(X_train[start:start + 32]))
            if start == 0:
                self.bank = torch.empty((2 * n, f.shape[1]), dtype=torch.float16, device=self.device)
            self.bank[2*start:2*start+len(f)].copy_(f)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gram = torch.empty((n, n), device=self.device)
        step = 512
        for i in range(0, n, step):
            end = min(n, i + step)
            for j in range(0, end, 2 * step):
                stop = min(end, j + 2 * step)
                gram[i:end, j:stop] = self._kernel(self.bank[2*i:2*end], self.bank[2*j:2*stop])
        gram.diagonal().add_(0.065)
        labels = torch.zeros((n, len(self.classes)), device=self.device)
        labels.scatter_(1, torch.as_tensor(inverse, device=self.device).long().reshape(n, 1), 1)
        self.bias = labels.mean(0)
        self.alpha = self._solve(gram, labels - self.bias)
        del gram
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = self._image_batch(X)
        result = np.empty(len(X), dtype=self.classes.dtype)
        for start in range(0, len(X), 16):
            f = self._features(self._images(X[start:start + 16]))
            scores = self._kernel(f, self.bank) @ self.alpha + self.bias
            ids = scores.argmax(1).cpu().numpy()
            result[start:start + len(ids)] = self.classes[ids]
        return result
