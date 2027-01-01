import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32

    def _tensor(self, x):
        if isinstance(x, torch.Tensor):
            return x.to(self.device)
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device)

    def _images(self, images):
        return self._tensor(images).float().mul_(1.0 / 255)

    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-10).rsqrt_()

    @staticmethod
    def _power(x):
        return x.sign() * x.abs().sqrt()

    def _pca(self, x, dims, regularizer):
        x = x.reshape(-1, x.shape[-1])
        mean = x.mean(0)
        xc = x - mean
        cov = (xc.T @ xc) / len(x)
        values, vectors = torch.linalg.eigh((cov + cov.T) * 0.5)
        values = values.flip(0).clamp_min_(0)
        vectors = vectors.flip(1)
        dims = min(dims, len(values))
        floor = regularizer * values.mean().clamp_min(1e-8)
        matrix = vectors[:, :dims] * (values[:dims] + floor).rsqrt()
        return mean, matrix.contiguous()

    @staticmethod
    def _project(x, pca):
        return (x - pca[0]) @ pca[1]

    def _raw(self, images, route):
        k = route["patch"]
        x = images.index_select(1, route["pad"]).index_select(2, route["pad"])
        x = x.unfold(1, k, 2).unfold(2, k, 2)
        x = x.reshape(len(images), 16, 16, 3, k * k)
        color = x.mean(-1, keepdim=True)
        centered = x - color
        scale = (centered.square().mean((-2, -1), keepdim=True) + 0.0016).rsqrt()
        detail = (centered * scale).flatten(-2)
        return torch.cat((detail, (color.squeeze(-1) - 0.48) * math.sqrt(k * k)), -1)

    def _pack(self, means, var, prior):
        inv = var.reciprocal()
        a = torch.cat((means * inv, -0.5 * inv), 1).T.contiguous()
        bias = prior.log() - 0.5 * (means.square() * inv + var.log()).sum(1)
        return a, bias, means, inv.sqrt(), prior.rsqrt()

    def _mixture(self, descriptors, count):
        x = descriptors.reshape(-1, descriptors.shape[-1]).contiguous()
        n = len(x)
        count = min(count, n)
        ids = torch.randperm(n, generator=self.generator, device=self.device)
        means = x[ids[:count]].clone()
        for iteration in range(12):
            z = x[ids[:min(n, 60000)]] if iteration < 6 else x
            scores = z @ means.T - 0.5 * means.square().sum(1)
            labels = scores.argmax(1)
            mass = torch.bincount(labels, minlength=count)
            sums = torch.zeros_like(means).index_add_(0, labels, z)
            means = torch.where(mass[:, None] > 0, sums / mass[:, None].clamp_min(1), means)
        global_var = x.var(0, unbiased=False).clamp_min(1e-4)
        var = global_var.expand_as(means).clone()
        prior = torch.full((count,), 1.0 / count, device=self.device)
        for iteration in range(14):
            a, bias, _, _, _ = self._pack(means, var, prior)
            mass = torch.zeros_like(prior)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for part in x.split(16384):
                square = part.square()
                q = (torch.cat((part, square), 1) @ a + bias).softmax(1)
                mass += q.sum(0)
                first += q.T @ part
                second += q.T @ square
            denominator = mass[:, None].clamp_min(1e-6)
            new_means = first / denominator
            valid = mass[:, None] > 2
            means = torch.where(valid, new_means, means)
            var = torch.where(valid, second / denominator - means.square(), var)
            var = torch.maximum(var, global_var * 0.035 + 1e-5)
            prior = (mass + 1) / (n + count)
        return self._pack(means, var, prior)

    def _fisher(self, x, mixture, groups=None):
        a, bias, means, inv_std, prior_scale = mixture
        d = x.shape[-1]
        stats = torch.cat((x, x.square()), -1)
        q = ((stats @ a + bias) * 0.8).softmax(-1)
        if groups is None:
            mass = q.sum(-2)
            moments = q.transpose(-1, -2) @ stats
        else:
            weights = q.unsqueeze(1) * groups[None, :, :, None]
            mass = weights.sum(-2)
            moments = weights.transpose(-1, -2) @ stats.unsqueeze(1)
        first = moments[..., :d] - mass[..., None] * means
        second = moments[..., d:] - means * (first + moments[..., :d])
        return torch.cat((
            mass[..., None] * prior_scale[:, None],
            first * (inv_std * prior_scale[:, None]),
            (second * inv_std.square() - mass[..., None]) * (0.70710678 * prior_scale[:, None])
        ), -1).flatten(-2)

    def _cells(self, images, route):
        x = self._project(self._raw(images, route), route["raw_pca"])
        x = x.reshape(len(x), 8, 2, 8, 2, -1).transpose(2, 3)
        x = x.reshape(len(x), 64, 4, -1)
        return self._fisher(x, route["first"])

    def _blocks(self, cells, route):
        local = self._unit(self._power(cells))
        local = self._project(local, route["cell_pca"])
        local = local.reshape(len(local), 8, 8, -1)
        return local.unfold(1, 2, 1).unfold(2, 2, 1).reshape(len(local), 49, -1)

    def _regions(self, size):
        pos = (torch.arange(size, device=self.device) + 0.5) / size
        regions = [torch.ones(size, size, device=self.device)]
        for center in (1 / 6, 0.5, 5 / 6):
            wy = (1 - 3 * (pos - center).abs()).clamp_min(0)
            for cx in (1 / 6, 0.5, 5 / 6):
                wx = (1 - 3 * (pos - cx).abs()).clamp_min(0)
                regions.append(wy[:, None] * wx)
        return torch.stack(regions).flatten(1)

    def _learn_route(self, sample, patch):
        p = (patch - 2) // 2
        route = {"patch": patch, "pad": torch.arange(-p, 32 + p, device=self.device).clamp(0, 31)}
        raw = torch.cat([self._raw(b, route)[:, ::2, ::2].reshape(-1, 3 * patch * patch + 3)
                         for b in sample.split(32)])
        route["raw_pca"] = self._pca(raw, 32, 0.06)
        reduced = self._project(raw, route["raw_pca"])
        del raw
        route["first"] = self._mixture(reduced, 48)
        del reduced
        local = torch.cat([self._unit(self._power(self._cells(b, route)[:, ::4])).flatten(0, 1)
                           for b in sample[:1024].split(24)])
        route["cell_pca"] = self._pca(local, 64, 0.16)
        del local
        blocks = torch.cat([self._blocks(self._cells(b, route), route) for b in sample.split(24)])
        route["block_pca"] = self._pca(blocks, 48, 0.12)
        route["second"] = self._mixture(self._project(blocks, route["block_pca"]), 64)
        return route

    def _pool(self, pooled):
        x = self._unit(self._power(pooled))
        return self._unit(torch.cat((1.7 * x[:, 0], x[:, 1:].flatten(1)), 1))

    def _encode(self, images, route):
        cells = self._cells(images, route)
        low = self._pool(self.grid8 @ cells)
        blocks = self._project(self._blocks(cells, route), route["block_pca"])
        high = self._pool(self._fisher(blocks, route["second"], self.grid7))
        return torch.cat((low * math.sqrt(0.42), high * math.sqrt(0.58)), 1).to(self.storage)

    def _kernel(self, images, route):
        views = torch.cat((images, images.flip((2,))), 0)
        features = self._encode(views, route)
        sims = (features @ route["anchors"].T).float()
        k = sims.clamp(max=1).sub_(1).mul_(3.5).exp_()
        return k.reshape(2, len(images), 2, -1).mean((0, 2))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        self.classes, indices = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(indices)
        images = self._tensor(X_train)
        labels = self._tensor(indices.astype(np.int64))
        permutation = torch.randperm(n, device=self.device, generator=self.generator)
        m = min(8192, n)
        landmarks = permutation[:m]
        sample = self._images(images[permutation[:min(n, 1536)]])
        self.grid8 = self._regions(8)
        self.grid7 = self._regions(7)
        self.routes = []
        kernel = torch.zeros((n, m), device=self.device)
        for patch in (6, 10):
            route = self._learn_route(sample, patch)
            anchors = None
            for start in range(0, m, 24):
                batch = self._images(images[landmarks[start:start + 24]])
                pair = self._encode(torch.cat((batch, batch.flip((2,))), 0), route)
                if anchors is None:
                    anchors = torch.empty((2 * m, pair.shape[-1]), device=self.device,
                                          dtype=self.storage)
                left, right = pair.chunk(2)
                anchors[start:start + len(batch)] = left
                anchors[m + start:m + start + len(batch)] = right
            route["anchors"] = anchors
            for start in range(0, n, 24):
                batch = self._images(images[start:start + 24])
                kernel[start:start + len(batch)] += 0.5 * self._kernel(batch, route)
            self.routes.append(route)
        landmark_kernel = kernel[landmarks].double()
        gram = 0.04 * (landmark_kernel + landmark_kernel.T) * 0.5
        rhs = torch.zeros((m, len(self.classes)), dtype=torch.float64, device=self.device)
        targets = torch.eye(len(self.classes), device=self.device, dtype=torch.float64)[labels]
        for start in range(0, n, 2048):
            k = kernel[start:start + 2048].double()
            gram.addmm_(k.T, k)
            rhs.addmm_(k.T, targets[start:start + len(k)])
        gram.diagonal().add_(0.003)
        self.weights = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram)).float()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        outputs = []
        for start in range(0, len(X), 24):
            images = self._images(X[start:start + 24])
            k = self._kernel(images, self.routes[0])
            k += self._kernel(images, self.routes[1])
            outputs.append((k @ self.weights).argmax(1))
        return self.classes[torch.cat(outputs).cpu().numpy()]
