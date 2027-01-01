import math
import numpy as np
import torch


class Classifier:
    def _images(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).to(torch.float32).mul_(1.0 / 255.0)

    @staticmethod
    def _windows(x, width, stride):
        b, h, w, c = x.shape
        windows = x.unfold(1, width, stride).unfold(2, width, stride)
        return windows.permute(0, 1, 2, 4, 5, 3).reshape(
            b, (h - width) // stride + 1, (w - width) // stride + 1,
            width * width * c
        )

    @staticmethod
    def _contrast(x):
        centered = x - x.mean(-1, keepdim=True)
        return centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + 0.0016)

    @staticmethod
    def _cells(x, size, stride):
        b, h, w, c = x.shape
        windows = x.unfold(1, size, stride).unfold(2, size, stride)
        return windows.mean((-1, -2))

    def _raw(self, images, branch):
        if branch == 0:
            return self._contrast(self._windows(images, 6, 2))

        if branch == 1:
            dx = torch.cat((images[:, :, 1:2], images[:, :, 2:], images[:, :, -1:]), 2)
            dx = dx - torch.cat((images[:, :, :1], images[:, :, :-2], images[:, :, -2:-1]), 2)
            dy = torch.cat((images[:, 1:2], images[:, 2:], images[:, -1:]), 1)
            dy = dy - torch.cat((images[:, :1], images[:, :-2], images[:, -2:-1]), 1)
            energy = dx.square() + dy.square()
            channel = energy.argmax(-1, keepdim=True)
            dx = dx.gather(-1, channel)
            dy = dy.gather(-1, channel)
            mag = (dx.square() + dy.square()).sqrt()
            angle = torch.atan2(dy, dx) * (8.0 / math.pi)
            distance = (angle - self.angles + 4.0).remainder(8.0) - 4.0
            hist = (1.0 - distance.abs()).clamp_min_(0).mul_(mag)
            cells = self._cells(hist, 4, 2)
            blocks = cells.unfold(1, 5, 1).unfold(2, 5, 1)
            blocks = blocks[..., ::2, ::2].reshape(*blocks.shape[:3], 72)
            blocks = torch.sqrt(blocks / (blocks.mean(-1, keepdim=True) + 0.009))
            color = self._cells(images, 4, 2)
            color = color.unfold(1, 5, 1).unfold(2, 5, 1)[..., ::2, ::2]
            color = color.reshape(*blocks.shape[:3], 27)
            return torch.cat((blocks, (color - 0.45) * 2.5), -1)

        if branch == 2:
            small = self._cells(images, 2, 2)
            return self._contrast(self._windows(small, 6, 1))

        fine = self._raw(images, 0)
        local = self._project(fine, self.models[0])
        q = self._posterior(local, self.models[0])
        cells = self._cells(q, 3, 2).clamp_min_(0).sqrt_()
        return self._windows(cells, 3, 1)

    @staticmethod
    def _project(x, model):
        return (x - model["center"]) @ model["basis"]

    @staticmethod
    def _posterior(x, model):
        logits = x.square() @ model["quadratic"] + x @ model["linear"]
        return (logits + model["bias"]).softmax(-1)

    @staticmethod
    def _parameters(model, mu, var, prob):
        inv = var.reciprocal()
        model["quadratic"] = (-0.5 * inv.T).contiguous()
        model["linear"] = (mu * inv).T.contiguous()
        model["bias"] = prob.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
        model["mu"] = mu
        model["stdinv"] = inv.sqrt()
        model["prob"] = prob

    def _fit_local(self, images, order, branch, dim, count):
        samples = []
        for start in range(0, len(order), 48):
            x = self._images(images[order[start:start + 48]])
            raw = self._raw(x, branch).flatten(1, 2)
            pos = torch.randint(raw.shape[1], (len(x), min(40, raw.shape[1])),
                                device=self.device, generator=self.generator)
            samples.append(raw.gather(1, pos.unsqueeze(-1).expand(-1, -1, raw.shape[-1]))
                           .flatten(0, 1))
        sample = torch.cat(samples)
        del samples
        center = sample.mean(0)
        sample.sub_(center)
        values, vectors = torch.linalg.eigh(sample.T @ sample / len(sample))
        basis = vectors[:, -dim:] * (values[-dim:].clamp_min(1e-7) +
                                     0.012 * values[-1]).rsqrt()
        x = (sample @ basis).contiguous()
        del sample
        model = dict(center=center, basis=basis)
        mu = x[torch.randperm(len(x), device=self.device, generator=self.generator)[:count]]
        for _ in range(9):
            labels = (x @ mu.T - 0.5 * mu.square().sum(1)).argmax(1)
            counts = torch.bincount(labels, minlength=count)
            sums = torch.zeros_like(mu).index_add_(0, labels, x)
            mu = torch.where(counts[:, None] > 0, sums / counts[:, None].clamp_min(1), mu)
        floor = x.var(0).clamp_min(1e-5) * 0.045
        var = (x.var(0) * 0.55).expand_as(mu).contiguous()
        prob = torch.full((count,), 1.0 / count, device=self.device)
        squared = x.square()
        for _ in range(18):
            self._parameters(model, mu, var, prob)
            q = self._posterior(x, model)
            mass = q.sum(0).clamp_min_(0.001)
            mean = (q.T @ x) / mass[:, None]
            variance = (q.T @ squared) / mass[:, None] - mean.square()
            mu = torch.where(mass[:, None] > 1, mean, mu)
            var = torch.maximum(variance, floor)
            prob = mass / mass.sum()
        self._parameters(model, mu, var, prob)
        return model

    def _encode(self, images, branch):
        model = self.models[branch]
        raw = self._raw(images, branch)
        b, h, w = raw.shape[:3]
        x = self._project(raw.flatten(1, 2), model)
        q = self._posterior(x, model)
        if branch not in self.spatial:
            yy = (torch.arange(h, device=self.device) + 0.5) / h
            xx = (torch.arange(w, device=self.device) + 0.5) / w
            masks = [torch.ones((h, w), device=self.device)]
            for cy in (0.25, 0.75):
                for cx in (0.25, 0.75):
                    my = (1 - (yy - cy).abs() / 0.51).clamp_min(0)
                    mx = (1 - (xx - cx).abs() / 0.51).clamp_min(0)
                    masks.append(my[:, None] * mx)
            self.spatial[branch] = torch.stack(masks).reshape(1, 5, h * w, 1)
        pooled_q = (q[:, None] * self.spatial[branch]).transpose(2, 3)
        k = q.shape[-1]
        pooled_q = pooled_q.reshape(b, 5 * k, h * w)
        mass = pooled_q.sum(-1, keepdim=True)
        moments = pooled_q @ torch.cat((x, x.square()), -1)
        first, second = moments.reshape(b, 5, k, -1).chunk(2, -1)
        mass = mass.reshape(b, 5, k, 1)
        mu = model["mu"]
        scale = model["stdinv"]
        residual = first - mass * mu
        curvature = (second - mu * (first + residual)) * scale.square() - mass
        weight = model["prob"].rsqrt()[:, None]
        fv = torch.cat((residual * scale * weight, curvature * weight * 0.70710678), -1)
        fv = fv.sign() * fv.abs().sqrt()
        fv = fv.flatten(2)
        fv = fv / fv.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        return (fv.flatten(1) * (1 / math.sqrt(5))).to(self.storage)

    @staticmethod
    def _kernel(a, b):
        dot = (a.flatten(0, 1) @ b.flatten(0, 1).T).float()
        dot = dot.reshape(len(a), 2, len(b), 2)
        return ((dot - 1).mul_(2.8).exp_() + 0.28 * dot).mean((1, 3))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        torch.set_num_threads(1)
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        images = np.asarray(X_train)
        self.classes, targets = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(images)
        self.angles = torch.arange(8, device=self.device)
        self.models = []
        self.spatial = {}
        self.support = []
        self.mix = (0.28, 0.23, 0.20, 0.29)
        gram = torch.zeros((n, n), device=self.device)
        for branch, (dim, count) in enumerate(((28, 48), (32, 48), (32, 48), (40, 48))):
            order = rng.permutation(n)[:4096]
            self.models.append(self._fit_local(images, order, branch, dim, count))
            features = torch.empty((n, 2, 10 * count * dim), device=self.device,
                                   dtype=self.storage)
            for start in range(0, n, 48):
                x = self._images(images[start:start + 48])
                features[start:start + len(x), 0] = self._encode(x, branch)
                features[start:start + len(x), 1] = self._encode(x.flip((2,)), branch)
            self.support.append(features)
            for i in range(0, n, 512):
                a = features[i:i + 512]
                for j in range(0, i + 1, 512):
                    b = features[j:j + 512]
                    block = self._kernel(a, b)
                    gram[i:i + len(a), j:j + len(b)].add_(block, alpha=self.mix[branch])
                    if i != j:
                        gram[j:j + len(b), i:i + len(a)].add_(block.T, alpha=self.mix[branch])
        gram.diagonal().add_(0.12)
        labels = torch.as_tensor(targets, device=self.device)
        y = torch.zeros((n, len(self.classes)), device=self.device)
        y.scatter_(1, labels[:, None], 1)
        self.prior = y.mean(0)
        chol = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(y - self.prior, chol).contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        predictions = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 32):
            x = self._images(images[start:start + 32])
            views = torch.stack((x, x.flip((2,))), dim=1).flatten(0, 1)
            scores = self.prior.expand(len(x), -1).clone()
            for branch, support in enumerate(self.support):
                fv = self._encode(views, branch).reshape(len(x), 2, -1)
                kernel = self._kernel(fv, support)
                scores.addmm_(kernel, self.alpha, alpha=self.mix[branch])
            predictions[start:start + len(x)] = self.classes[scores.argmax(1).cpu().numpy()]
        return predictions
