import numpy as np
import torch


class Classifier:
    def _images(self, x):
        return torch.as_tensor(
            np.array(x, order="C", copy=True), device=self.device
        ).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _patches(self, x, size, stride):
        p = x.unfold(2, size, stride).unfold(3, size, stride)
        return p.permute(0, 2, 3, 1, 4, 5).reshape(
            x.shape[0], p.shape[2], p.shape[3], -1
        )

    def _raw(self, x, size):
        p = self._patches(x, size, 2)
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.004).rsqrt()

    def _sample(self, images, extractor, count):
        ids = self.rng.choice(len(images), min(len(images), 4500), replace=False)
        per_image = max(1, (count + len(ids) - 1) // len(ids))
        chunks = []
        for start in range(0, len(ids), 48):
            x = self._images(images[ids[start:start + 48]])
            p = extractor(x).flatten(1, 2)
            j = torch.randint(
                p.shape[1], (len(x), per_image),
                generator=self.gen, device=self.device
            )
            chunks.append(p.gather(1, j[..., None].expand(-1, -1, p.shape[-1]))
                          .reshape(-1, p.shape[-1]).half())
        return torch.cat(chunks)[:count]

    def _pca(self, sample, dims, floor):
        x = sample.float()
        mean = x.mean(0)
        x.sub_(mean)
        cov = (x.T @ x) / len(x)
        values, vectors = torch.linalg.eigh(cov)
        values = values[-dims:].clamp_min(0)
        basis = vectors[:, -dims:] * (values + floor * cov.diag().mean()
                                       + 1e-7).rsqrt()
        return mean, basis

    def _unit(self, x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-8).rsqrt_()

    def _dictionary(self, sample, dims, count, floor):
        mean, basis = self._pca(sample, dims, floor)
        z = self._unit((sample.float() - mean) @ basis).half()
        count = min(count, len(z))
        centers = z[torch.randperm(len(z), generator=self.gen,
                                   device=self.device)[:count]].float()
        for _ in range(12):
            sums = torch.zeros_like(centers)
            centers_h = centers.T.contiguous().half()
            for batch in z.split(8192):
                labels = (batch @ centers_h).argmax(1)
                sums.index_add_(0, labels, batch.float())
            centers = torch.where(sums.square().sum(1, keepdim=True) > 1e-8,
                                  self._unit(sums), centers)
        return basis.half(), (mean @ basis).half(), centers.T.contiguous().half()

    def _activate(self, p, model):
        basis, bias, centers = model
        z = (p.half() @ basis - bias).float()
        z = self._unit(z).half()
        scores = z @ centers
        return (scores - scores.amax(-1, keepdim=True) * 0.48).clamp_min_(0)

    def _pool_matrix(self, h, w, grid):
        key = (h, w, grid)
        if key not in self.pools:
            a = torch.arange(h, device=self.device).float() + 0.5
            b = torch.arange(w, device=self.device).float() + 0.5
            c = torch.arange(grid, device=self.device).float() + 0.5
            rows = (1 - (a[None] * grid / h - c[:, None]).abs() / 1.15).clamp_min(0)
            cols = (1 - (b[None] * grid / w - c[:, None]).abs() / 1.15).clamp_min(0)
            m = (rows[:, None, :, None] * cols[None, :, None, :]).reshape(
                grid * grid, h * w
            )
            self.pools[key] = (m / m.sum(1, keepdim=True)).half()
        return self.pools[key]

    def _pool(self, a, grid):
        m = self._pool_matrix(a.shape[1], a.shape[2], grid)
        return m @ a.flatten(1, 2)

    def _upper(self, a):
        mean, basis = self.channel_projection
        p = self._pool(a, 8).float().clamp_min_(0).sqrt_()
        p = (p - mean) @ basis
        p = p.reshape(len(a), 8, 8, -1).permute(0, 3, 1, 2)
        return self._patches(p, 3, 1)

    def _first(self, x):
        return self._activate(self._raw(x, 6), self.small)

    def _features(self, x):
        a = self._first(x)
        b = self._activate(self._raw(x, 10), self.large)
        c = self._activate(self._upper(a), self.deep)
        parts = []
        for activation, grid in ((a, 4), (b, 3), (c, 3)):
            p = self._pool(activation, grid).float().clamp_min_(0).sqrt_()
            parts.append(self._unit(p.flatten(1)).half())
        color = self._pool(x.permute(0, 2, 3, 1).half(), 4).float()
        color = self._unit((color - 0.47).flatten(1))
        return torch.cat(parts + [(0.22 * color).half()], dim=1)

    def _kernel(self, features):
        sim = (features @ self.anchors).float() / 3.0484
        return torch.exp((sim - 1.0) * 9.0)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.rng = np.random.default_rng(seed)
        self.pools = {}
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1),
                                         return_inverse=True)
        images = np.asarray(X_train)
        for size, dims, count in ((6, 80, 768), (10, 112, 768)):
            sample = self._sample(images, lambda x: self._raw(x, size), 128000)
            model = self._dictionary(sample, dims, count, 0.12)
            if size == 6:
                self.small = model
            else:
                self.large = model
            del sample

        def pooled(x):
            return self._pool(self._first(x), 8).reshape(
                len(x), 8, 8, -1
            ).float().clamp_min_(0).sqrt_()

        sample = self._sample(images, pooled, 72000)
        self.channel_projection = self._pca(sample, 48, 0.8)
        del sample
        sample = self._sample(images, lambda x: self._upper(self._first(x)), 108000)
        self.deep = self._dictionary(sample, 144, 1024, 0.28)
        del sample

        n = len(images)
        order = self.rng.permutation(n)
        num_anchors = min(n, 8192)
        anchors = []
        for start in range(0, num_anchors, 48):
            ids = order[start:min(start + 48, num_anchors)]
            anchors.append(self._features(self._images(images[ids])))
        self.anchors = torch.cat(anchors).T.contiguous()
        del anchors
        gram = torch.zeros((num_anchors, num_anchors), device=self.device)
        rhs = torch.zeros((num_anchors, len(self.classes)), device=self.device)
        targets = torch.eye(len(self.classes), device=self.device)[
            torch.as_tensor(labels, device=self.device, dtype=torch.long)
        ]
        targets -= targets.mean(0, keepdim=True)
        for start in range(0, n, 384):
            kernels = []
            for j in range(start, min(start + 384, n), 48):
                x = self._images(images[j:min(j + 48, n)])
                k = self._kernel(self._features(x))
                k += self._kernel(self._features(x.flip((3,))))
                kernels.append(k.mul_(0.5))
            k = torch.cat(kernels)
            gram.addmm_(k.T, k)
            rhs.addmm_(k.T, targets[start:start + len(k)])
        gram.diagonal().add_(0.08)
        self.coef = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None, ...]
        result = []
        for start in range(0, len(X), 32):
            x = self._images(X[start:start + 32])
            both = torch.cat((x, x.flip((3,))))
            scores = self._kernel(self._features(both)) @ self.coef
            result.append((scores[:len(x)] + scores[len(x):]).argmax(1).cpu().numpy())
        return self.classes[np.concatenate(result)] if result else self.classes[:0]
