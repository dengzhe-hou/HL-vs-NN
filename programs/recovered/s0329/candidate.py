import math
import numpy as np
import torch


class Classifier:
    def _tensor(self, images):
        if isinstance(images, torch.Tensor):
            return images.to(self.device)
        return torch.as_tensor(np.ascontiguousarray(images), device=self.device)

    def _patches(self, x, size, stride):
        p = x.unfold(1, size, stride).unfold(2, size, stride)
        return p.flatten(3)

    def _local(self, x, route):
        if route < 2:
            size, stride = ((6, 2), (10, 2))[route]
            p = self._patches(x, size, stride)
            mean = p.mean(-1, keepdim=True)
            p = p - mean
            contrast = (p.square().mean(-1, keepdim=True) + 0.006).sqrt()
            return torch.cat((p / contrast, 2.5 * mean, 3.0 * contrast), -1)

        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1],
                        (x[:, 2:] - x[:, :-2]) * 0.5,
                        x[:, -1:] - x[:, -2:-1]), 1)
        channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, channel)
        gy = dy.gather(-1, channel)
        mag = (gx.square() + gy.square()).sqrt()
        angle = torch.atan2(gy, gx) * (8.0 / math.pi)
        distance = (angle - self.bins + 4).remainder(8) - 4
        hist = (1 - distance.abs()).clamp_min_(0) * mag
        cell_size = 4 if route == 2 else 6
        cells = self._patches(hist, cell_size, 2).reshape(
            len(x), (32 - cell_size) // 2 + 1, (32 - cell_size) // 2 + 1,
            8, cell_size * cell_size).mean(-1)
        size = 4
        if route == 3:
            cells = cells[:, ::2, ::2]
        p = self._patches(cells, size, 1)
        total = p.sum(-1, keepdim=True)
        hog = (p / (total + 0.035)).clamp_min_(0).sqrt()
        return torch.cat((hog, 0.045 * (total + 0.035).log()), -1)

    def _learn(self, sample, route):
        local = []
        for x in sample.split(32):
            p = self._local(x, route).flatten(1, 2)
            idx = torch.randint(p.shape[1], (len(p), 48), device=self.device,
                                generator=self.gen)
            local.append(p.gather(1, idx[..., None].expand(-1, -1, p.shape[-1])))
        p = torch.cat(local).flatten(0, 1)
        mean = p.mean(0)
        p -= mean
        val, vec = torch.linalg.eigh(p.T @ p / len(p))
        dim = min(32, p.shape[1])
        transform = vec[:, -dim:] * (val[-dim:].clamp_min(0)
                                     + val[-1] * 0.002 + 1e-8).rsqrt()
        z = p @ transform
        k = min(48, len(z))
        centers = z[torch.randperm(len(z), generator=self.gen,
                                   device=self.device)[:k]].clone()
        for _ in range(16):
            ids = (z @ centers.T - 0.5 * centers.square().sum(1)).argmax(1)
            counts = torch.bincount(ids, minlength=k)
            new = torch.zeros_like(centers).index_add_(0, ids, z)
            centers = torch.where(counts[:, None] > 0,
                                  new / counts[:, None].clamp_min(1), centers)
        var = torch.ones_like(centers)
        prior = torch.full_like(centers[:, 0], 1 / k)
        for _ in range(14):
            inv = var.reciprocal()
            bias = prior.log() - 0.5 * (centers.square() * inv + var.log()).sum(1)
            q = (z @ (centers * inv).T - 0.5 * z.square() @ inv.T + bias).softmax(1)
            counts = q.sum(0).clamp_min(1e-4)
            centers = q.T @ z / counts[:, None]
            var = (q.T @ z.square() / counts[:, None] - centers.square()).clamp_(0.07, 8)
            prior = counts / counts.sum()
        h = self._local(sample[:1], route).shape[1]
        grid = torch.linspace(0, 1, h, device=self.device)
        axis = torch.stack(((1.5 - 2 * grid).clamp(0, 1),
                            (2 * grid - 0.5).clamp(0, 1)))
        windows = (axis[:, None, :, None] * axis[None, :, None, :]).reshape(4, -1)
        windows = torch.cat((torch.ones_like(windows[:1]), windows))
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (centers.square() * inv + var.log()).sum(1)
        return (mean, transform, (centers * inv).T.contiguous(),
                (-0.5 * inv).T.contiguous(), bias, centers, inv.sqrt(),
                prior.rsqrt(), windows)

    def _features(self, x, route):
        mean, trans, lin, quad, bias, mu, istd, weight, windows = self.models[route]
        p = self._local(x, route).flatten(1, 2)
        z = (p - mean) @ trans
        zz = z.square()
        q = (z @ lin + zz @ quad + bias).softmax(-1)
        q = q[:, None] * windows[None, :, :, None]
        mass = q.sum(2)[..., None]
        moments = q.transpose(-1, -2) @ torch.cat((z, zz), -1)[:, None]
        m, s = moments.chunk(2, -1)
        first = (m - mass * mu) * istd
        second = (s - 2 * mu * m + mass * mu.square()) * istd.square() - mass
        f = torch.cat((first, second * 0.70710678), -1) * weight[:, None]
        f = f.flatten(2)
        f = f.sign() * f.abs().sqrt()
        f /= f.norm(dim=-1, keepdim=True).clamp_min_(1e-8)
        f[:, 0] *= 1.4
        return (f.flatten(1) / math.sqrt(5.96)).half()

    def _kernel(self, fs):
        dots = None
        for f, ref in zip(fs, self.refs):
            d = (f @ ref.T).float()
            term = ((d - 1) * 2.8).exp()
            if dots is None:
                dots = term
            else:
                dots += term
        return dots.mul_(1 / len(fs))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        y = self._tensor(labels).long()
        images = self._tensor(X_train)
        n = len(images)
        perm = torch.randperm(n, device=self.device, generator=self.gen)
        sample = images[perm[:min(2048, n)]].float() / 255
        self.bins = torch.arange(8, device=self.device)
        self.models = [self._learn(sample, r) for r in range(4)]
        size = min(n, 8192)
        anchors = perm[:size]
        self.refs = []
        for route in range(4):
            self.refs.append(torch.cat([
                self._features(images[idx].float() / 255, route)
                for idx in anchors.split(48)]))
        gram = torch.zeros(size, size, device=self.device)
        rhs = torch.zeros(size, len(self.classes), device=self.device)
        scale = 0.025
        for start in range(0, size, 256):
            sl = slice(start, min(start + 256, size))
            gram[sl] = scale * self._kernel([ref[sl] for ref in self.refs])
        for start in range(0, n, 256):
            batch = images[start:start + 256]
            target = (y[start:start + len(batch), None] ==
                      torch.arange(len(self.classes), device=self.device)).float()
            kernels = []
            for raw in batch.split(32):
                x = raw.float() / 255
                both = torch.cat((x, x.flip((2,))))
                kernels.append(self._kernel([self._features(both, r) for r in range(4)]))
            k = torch.cat(kernels)
            t = torch.cat([part.repeat(2, 1) for part in target.split(32)])
            gram.addmm_(k.T, k)
            rhs.addmm_(k.T, t)
        gram.diagonal().add_(0.02)
        factor, info = torch.linalg.cholesky_ex(gram)
        if info.item():
            gram.diagonal().add_(0.5)
            factor = torch.linalg.cholesky(gram)
        self.weights = torch.cholesky_solve(rhs, factor)
        return self

    @torch.inference_mode()
    def predict(self, X):
        outputs = []
        for start in range(0, len(X), 32):
            x = self._tensor(X[start:start + 32]).float() / 255
            both = torch.cat((x, x.flip((2,))))
            k = self._kernel([self._features(both, r) for r in range(4)])
            a, b = k.chunk(2)
            outputs.append(((a + b) @ self.weights).argmax(1))
        if not outputs:
            return self.classes[:0].copy()
        return self.classes[torch.cat(outputs).cpu().numpy()]
