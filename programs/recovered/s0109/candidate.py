import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.branches = []

    def _images(self, x, indices):
        if isinstance(x, torch.Tensor):
            idx = torch.as_tensor(indices, device=x.device)
            batch = x.index_select(0, idx)
        else:
            batch = torch.from_numpy(np.ascontiguousarray(x[indices]))
        return batch.to(self.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0

    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    @staticmethod
    def _windows(x, size, stride, index):
        x = x.index_select(2, index).index_select(3, index)
        x = x.unfold(2, size, stride).unfold(3, size, stride)
        return x.permute(0, 2, 3, 1, 4, 5).flatten(3)

    def _raw(self, x, branch):
        p = self._windows(x, branch["size"], 2, branch["index"])
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.0016).rsqrt()

    def _projection(self, x, dims, regularization):
        x = x.float().reshape(-1, x.shape[-1])
        mean = x.mean(0)
        centered = x - mean
        cov = centered.T @ centered / len(x)
        values, vectors = torch.linalg.eigh(cov)
        values = values[-dims:].clamp_min(0)
        transform = vectors[:, -dims:] * (values + regularization).rsqrt()
        return mean, transform.contiguous()

    def _project(self, x, projection):
        mean, transform = projection
        return (x - mean) @ transform

    def _choice(self, n, count):
        return torch.as_tensor(self.rng.choice(n, count, replace=n < count),
                               device=self.device)

    def _centers(self, x, count, spherical):
        centers = x[self._choice(len(x), count)].clone()
        for _ in range(14):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(count, device=self.device)
            for part in x.split(8192):
                scores = part @ centers.T
                if not spherical:
                    scores -= 0.5 * centers.square().sum(1)
                labels = scores.argmax(1)
                sums.index_add_(0, labels, part)
                counts += torch.bincount(labels, minlength=count)
            updated = sums / counts.clamp_min(1)[:, None]
            centers = torch.where(counts[:, None] > 0, updated,
                                  x[self._choice(len(x), count)])
            if spherical:
                centers = self._unit(centers)
        return centers

    def _local_maps(self, x, branch):
        p = self._unit(self._project(self._raw(x, branch), branch["raw_pca"]))
        similarity = p @ branch["centers"].T
        return (similarity - branch["threshold"]).clamp_min_(0)

    def _mid_input(self, maps, branch):
        b, _, _, channels = maps.shape
        cells = maps.reshape(b, 8, 2, 8, 2, channels).mean((2, 4))
        cells = cells.clamp_min(0).sqrt()
        cells = self._project(cells, branch["cell_pca"])
        return self._windows(cells.permute(0, 3, 1, 2), 3, 1, self.mid_index)

    @staticmethod
    def _log_params(means, var, weight):
        inv = var.reciprocal()
        bias = weight.log() - 0.5 * (var.log() + means.square() * inv).sum(1)
        return (means * inv).T.contiguous(), (-0.5 * inv).T.contiguous(), bias

    def _gmm(self, x, k):
        means = self._centers(x, k, False)
        var = x.var(0).clamp_min(0.05).expand_as(means).clone() * 0.75
        weights = torch.full((k,), 1 / k, device=self.device)
        for _ in range(18):
            a, b, c = self._log_params(means, var, weights)
            counts = torch.zeros_like(weights)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for p in x.split(8192):
                p2 = p.square()
                q = (p @ a + p2 @ b + c).softmax(-1)
                counts += q.sum(0)
                first += q.T @ p
                second += q.T @ p2
            alive = counts[:, None] > 1
            new_mean = first / counts.clamp_min(1)[:, None]
            new_var = second / counts.clamp_min(1)[:, None] - new_mean.square()
            means = torch.where(alive, new_mean, means)
            var = torch.where(alive, new_var.clamp_min(0.06), var)
            weights = counts.clamp_min(1)
            weights /= weights.sum()
        return means, var.rsqrt(), weights.rsqrt(), self._log_params(means, var, weights)

    def _fit_branch(self, x, ids, size):
        offset = size // 2 - 1
        branch = {"size": size, "index": self._reflect(32, offset)}
        samples = []
        for chunk in np.array_split(ids, math.ceil(len(ids) / 64)):
            raw = self._raw(self._images(x, chunk), branch)
            samples.append(raw.flatten(0, 2)[self._choice(len(chunk) * 256,
                                                          len(chunk) * 32)])
        raw = torch.cat(samples)
        branch["raw_pca"] = self._projection(raw, min(96, raw.shape[-1]), 0.09)
        descriptors = self._unit(self._project(raw, branch["raw_pca"]))
        centers = self._centers(descriptors, 512, True)
        branch["centers"] = centers.T.contiguous()
        sims = descriptors[:4096] @ branch["centers"]
        branch["threshold"] = torch.quantile(sims, 0.94, dim=0).clamp_min(0.10)
        del raw, samples, descriptors, sims

        cells = []
        for chunk in np.array_split(ids, math.ceil(len(ids) / 64)):
            maps = self._local_maps(self._images(x, chunk), branch)
            pooled = maps.reshape(len(chunk), 8, 2, 8, 2, 512).mean((2, 4)).sqrt()
            cells.append(pooled.flatten(0, 2)[self._choice(len(chunk) * 64,
                                                            len(chunk) * 16)])
        branch["cell_pca"] = self._projection(torch.cat(cells), 48, 0.0005)
        del cells
        mid = []
        for chunk in np.array_split(ids, math.ceil(len(ids) / 64)):
            maps = self._local_maps(self._images(x, chunk), branch)
            blocks = self._mid_input(maps, branch).flatten(0, 2)
            mid.append(blocks[self._choice(len(blocks), len(chunk) * 32)])
        mid = torch.cat(mid)
        branch["mid_pca"] = self._projection(mid, 48, 0.12)
        z = self._project(mid, branch["mid_pca"])
        branch["gmm"] = self._gmm(z, 64)
        return branch

    def _reflect(self, side, offset):
        i = torch.arange(-offset, side + offset, device=self.device).abs()
        return torch.minimum(i, 2 * side - 2 - i)

    def _features(self, x):
        parts = []
        for branch in self.branches:
            maps = self._local_maps(x, branch)
            spatial = self.pool @ maps.flatten(1, 2)
            spatial = self._unit(spatial.clamp_min(0).sqrt()).flatten(1)
            parts.append(self._unit(spatial))

            z = self._project(self._mid_input(maps, branch), branch["mid_pca"])
            z = z.reshape(len(x), 2, 4, 2, 4, 48).transpose(2, 3)
            z = z.reshape(-1, 16, 48)
            means, inv_std, inv_weight, (a, b, c) = branch["gmm"]
            z2 = z.square()
            q = (z @ a + z2 @ b + c).softmax(-1).transpose(1, 2)
            mass = q.sum(2, keepdim=True)
            first = q @ z
            second = q @ z2 - 2 * means * first + mass * means.square()
            first = (first - mass * means) * inv_std
            second = (second * inv_std.square() - mass) * (0.5 ** 0.5)
            fv = torch.cat((first, second), dim=-1) * inv_weight[:, None]
            fv = fv.sign() * fv.abs().sqrt()
            fv = self._unit(fv.flatten(1)).reshape(len(x), -1)
            parts.append(self._unit(fv))
        return parts

    def _encoded(self, x):
        parts = self._features(x)
        return torch.cat([self._unit(p - m) for p, m in zip(parts, self.feature_means)],
                         dim=1).to(self.storage_dtype)

    def _kernel(self, features):
        cosine = (features @ self.landmarks.T).float() / len(self.feature_means)
        return (cosine + 0.5).pow_(3).add_(0.10 * cosine)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(1)
        self.storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.rng = np.random.default_rng(seed)
        if isinstance(y_train, torch.Tensor):
            y_train = y_train.cpu().numpy()
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        order = self.rng.permutation(n)
        ids = order[:2048]
        self.mid_index = self._reflect(8, 1)
        grid = torch.arange(16, device=self.device, dtype=torch.float32)
        centers = torch.arange(4, device=self.device, dtype=torch.float32) * 4 + 1.5
        basis = torch.exp(-0.5 * ((grid[None] - centers[:, None]) / 2.5).square())
        basis /= basis.sum(1, keepdim=True)
        self.pool = (basis[:, None, :, None] * basis[None, :, None, :]).reshape(16, 256)
        self.branches = [self._fit_branch(X_train, ids, size) for size in (6, 10)]

        totals = None
        for start in range(0, len(ids), 64):
            parts = self._features(self._images(X_train, ids[start:start + 64]))
            if totals is None:
                totals = [p.sum(0) for p in parts]
            else:
                for total, p in zip(totals, parts):
                    total += p.sum(0)
        self.feature_means = [t / len(ids) for t in totals]

        m = min(n, 8192)
        anchors = order[:m]
        banks = []
        for start in range(0, m, 64):
            banks.append(self._encoded(self._images(X_train, anchors[start:start + 64])))
        self.landmarks = torch.cat(banks)
        del banks
        gram = torch.empty((m, m), device=self.device)
        for start in range(0, m, 128):
            gram[start:start + 128] = self._kernel(self.landmarks[start:start + 128])
        gram.mul_(0.18)
        gram.diagonal().add_(0.05)
        rhs = torch.zeros((m, len(self.classes)), device=self.device)
        labels = torch.as_tensor(labels, device=self.device)
        target = torch.eye(len(self.classes), device=self.device)[labels]
        self.prior = target.mean(0)
        target -= self.prior
        for start in range(0, n, 512):
            batch_ids = order[start:start + 512]
            rows = []
            for j in range(0, len(batch_ids), 64):
                x = self._images(X_train, batch_ids[j:j + 64])
                rows.append(self._kernel(self._encoded(x)))
                rows.append(self._kernel(self._encoded(x.flip((-1,)))))
            k = torch.cat(rows)
            ys = torch.cat([chunk.repeat(2, 1) for chunk in
                            target[torch.as_tensor(batch_ids, device=self.device)].split(64)])
            gram.addmm_(k.T, k)
            rhs.addmm_(k.T, ys)
        gram = gram.double()
        gram = (gram + gram.T) * 0.5
        factor, info = torch.linalg.cholesky_ex(gram)
        if info.item():
            gram.diagonal().add_(0.5)
            factor = torch.linalg.cholesky(gram)
        self.weights = torch.cholesky_solve(rhs.double(), factor).float()
        return self

    @torch.inference_mode()
    def predict(self, X):
        output = []
        for start in range(0, len(X), 32):
            x = self._images(X, np.arange(start, min(start + 32, len(X))))
            both = torch.cat((x, x.flip((-1,))))
            scores = self._kernel(self._encoded(both)) @ self.weights
            scores = scores.reshape(2, len(x), -1).mean(0) + self.prior
            output.append(scores.argmax(1).cpu().numpy())
        if not output:
            return self.classes[:0].copy()
        return self.classes[np.concatenate(output)]
