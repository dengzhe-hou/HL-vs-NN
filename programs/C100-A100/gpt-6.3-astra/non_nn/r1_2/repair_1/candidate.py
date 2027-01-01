import numpy as np
import torch
import math


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32

    def _randint(self, high, shape):
        return torch.randint(high, shape, device=self.device, generator=self.rng)

    def _perm(self, n):
        return torch.randperm(n, device=self.device, generator=self.rng)

    @staticmethod
    def _unit(x, eps=1e-7):
        return x / torch.linalg.vector_norm(
            x, dim=-1, keepdim=True, dtype=torch.float32
        ).clamp_min_(eps)

    @staticmethod
    def _reflect(x, size):
        x = x.remainder(2 * (size - 1))
        return torch.minimum(x, 2 * (size - 1) - x)

    def _patch_indices(self, size, width):
        a = torch.arange(size, device=self.device)
        offsets = torch.arange(width, device=self.device) - width // 2
        positions = self._reflect(a[:, None] + offsets[None, :], size)
        return (
            positions[:, None, :, None] * size
            + positions[None, :, None, :]
        ).reshape(size * size, width * width).contiguous()

    def _view_indices(self):
        a = torch.arange(32, device=self.device)
        views = []
        for dy, dx in ((0, 0), (-1, -1), (1, 1), (-1, 1), (1, -1)):
            yy = self._reflect(a + dy, 32)
            xx = self._reflect(a + dx, 32)
            idx = yy[:, None] * 32 + xx[None, :]
            views.append(idx.reshape(-1))
            views.append(idx.flip(1).reshape(-1))
        return torch.stack(views)

    def _pool_matrix(self, size, out_size, sigma):
        a = torch.arange(size, device=self.device, dtype=torch.float32)
        b = (
            (torch.arange(out_size, device=self.device, dtype=torch.float32) + 0.5)
            * (size / out_size) - 0.5
        )
        p = torch.exp(-0.5 * ((b[:, None] - a[None, :]) / sigma).square())
        p /= p.sum(1, keepdim=True)
        return torch.einsum("ij,kl->ikjl", p, p).reshape(
            out_size * out_size, size * size
        ).contiguous().to(self.storage)

    def _spatial_matrix(self, size, grid):
        if grid == 1:
            return torch.full(
                (1, size * size), 1.0 / (size * size),
                device=self.device, dtype=self.storage
            )
        if grid == 5:
            return torch.cat((
                self._spatial_matrix(size, 1),
                self._spatial_matrix(size, 2)
            ), dim=0)
        return self._pool_matrix(size, grid, 0.57 * size / grid)

    def _training_views(self, x):
        b = x.shape[0]
        idx = self.view_idx[self._randint(len(self.view_idx), (b,))]
        return torch.gather(
            x.reshape(b, 1024, 3), 1, idx[:, :, None].expand(-1, -1, 3)
        ).to(self.storage)

    def _all_views(self, x):
        b = x.shape[0]
        return x.reshape(b, 1024, 3).index_select(
            1, self.flat_view_idx
        ).reshape(b * self.nviews, 1024, 3).to(self.storage)

    def _raw_transform(self, x, branch):
        x = x.float().reshape(x.shape[0], -1, 3) * (1.0 / 255.0)
        channel_mean = x.mean(1, keepdim=True)
        gray_mean = channel_mean.mean(2, keepdim=True)
        if branch == 0:
            x = x - 0.65 * channel_mean - 0.35 * gray_mean
            contrast = x.square().mean((1, 2), keepdim=True)
            x *= torch.rsqrt(contrast + 0.0025)
        else:
            r, g, b = x.unbind(2)
            intensity = (r + 2.0 * g + b) * 0.25
            red_green = (r - g) * 0.72
            blue_yellow = (b - 0.5 * (r + g)) * 0.72
            x = torch.stack((intensity, red_green, blue_yellow), dim=2)
            m = x.mean(1, keepdim=True)
            x[:, :, 0] -= m[:, :, 0]
            x[:, :, 1:] -= 0.6 * m[:, :, 1:]
            contrast = x.square().mean((1, 2), keepdim=True)
            x *= torch.rsqrt(contrast + 0.0016)
        return x.flatten(1)

    def _sample_patches(self, maps, indices, count, level, branch):
        b, l, c = maps.shape
        count = min(count, b * l)
        if count * 2 >= b * l:
            ids = self._perm(b * l)[:count]
        else:
            ids = self._randint(b * l, (count,))
        flat = maps.reshape(b * l, c)
        d = indices.shape[1] * c
        out = torch.empty((count, d), device=self.device, dtype=self.storage)
        for start in range(0, count, 8192):
            s = ids[start:start + 8192]
            gather = indices[s.remainder(l)] + (s // l)[:, None] * l
            p = flat.index_select(0, gather.flatten()).reshape(len(s), d)
            if level == 0:
                p = self._raw_transform(p, branch)
            out[start:start + len(s)] = p
        return out

    def _fit_pca(self, x, dims, power, regularization):
        n, d = x.shape
        dims = min(dims, d, max(1, n - 1))
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        for i in range(0, n, 16384):
            mean += x[i:i + 16384].float().sum(0)
        mean /= n
        cov = torch.zeros((d, d), device=self.device, dtype=torch.float32)
        for i in range(0, n, 8192):
            z = x[i:i + 8192].float() - mean
            cov.addmm_(z.T, z)
        cov /= max(1, n - 1)
        eig, vec = torch.linalg.eigh(cov.double())
        eig = eig[-dims:].flip(0).float().clamp_min_(0)
        vec = vec[:, -dims:].flip(1).float().contiguous()
        floor = eig.mean().clamp_min(1e-10) * regularization
        scale = (eig + floor).pow(-power)
        scale /= torch.sqrt((eig * scale.square()).mean().clamp_min(1e-10))
        projection = vec * scale[None, :]
        offset = -(mean @ projection)
        return projection.to(self.storage), offset.contiguous()

    def _project(self, x, pca):
        matrix, bias = pca
        z = (x.to(self.storage) @ matrix).float()
        z += bias
        return z

    def _project_training(self, x, pca):
        output = torch.empty(
            (len(x), pca[0].shape[1]), device=self.device, dtype=self.storage
        )
        for i in range(0, len(x), 8192):
            output[i:i + 8192] = self._project(x[i:i + 8192], pca)
        return output

    def _spherical_kmeans(self, x, k, iterations):
        n, d = x.shape
        k = min(k, n)
        centers = x[self._perm(n)[:k]].float().contiguous()
        centers = self._unit(centers)
        for _ in range(iterations):
            sums = torch.zeros((k, d), device=self.device, dtype=torch.float32)
            ct = centers.to(self.storage).T.contiguous()
            for start in range(0, n, 8192):
                batch = x[start:start + 8192]
                nearest = (batch @ ct).argmax(1)
                sums.index_add_(0, nearest, batch.float())
            lengths = torch.linalg.vector_norm(sums, dim=1, keepdim=True)
            replacement = x[self._randint(n, (k,))].float()
            centers = torch.where(
                lengths > 1e-6, sums / lengths.clamp_min(1e-6), replacement
            )
        return centers.to(self.storage).T.contiguous()

    def _fit_gmm(self, x, components, dims):
        x = x[:, :dims].float().contiguous()
        std = x.square().mean(0).sqrt().clamp_min_(1e-4)
        x /= std
        x.clamp_(-6.0, 6.0)
        n, d = x.shape
        k = min(components, n)
        centers = x[self._perm(n)[:k]].clone()
        for _ in range(9):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(k, device=self.device)
            bias = -0.5 * centers.square().sum(1)
            for start in range(0, n, 16384):
                a = x[start:start + 16384]
                labels = (a @ centers.T + bias).argmax(1)
                sums.index_add_(0, labels, a)
                counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
            centers = torch.where(
                counts[:, None] > 0,
                sums / counts[:, None].clamp_min(1),
                centers
            )
        variances = torch.ones_like(centers)
        priors = torch.full((k,), 1.0 / k, device=self.device)
        for _ in range(13):
            inv = variances.reciprocal()
            linear = (centers * inv).T.contiguous()
            quadratic = (-0.5 * inv).T.contiguous()
            bias = priors.log() - 0.5 * (
                centers.square() * inv + variances.log()
            ).sum(1)
            sums = torch.zeros_like(centers)
            sums2 = torch.zeros_like(centers)
            counts = torch.zeros_like(priors)
            for start in range(0, n, 16384):
                a = x[start:start + 16384]
                a2 = a.square()
                logits = a @ linear
                logits.addmm_(a2, quadratic)
                logits += bias
                q = torch.softmax(logits, 1)
                counts += q.sum(0)
                sums.addmm_(q.T, a)
                sums2.addmm_(q.T, a2)
            denominator = counts[:, None].clamp_min(1e-5)
            means = sums / denominator
            var = sums2 / denominator - means.square()
            valid = counts[:, None] >= 3.0
            centers = torch.where(valid, means, centers)
            variances = torch.where(valid, var.clamp(0.12, 6.0), variances)
            priors = (counts + 2.0) / (n + 2.0 * k)
        inv = variances.reciprocal()
        bias = priors.log() - 0.5 * (
            centers.square() * inv + variances.log()
        ).sum(1)
        return {
            "std": std,
            "means": centers,
            "inv": inv,
            "linear": (centers * inv).T.contiguous(),
            "quadratic": (-0.5 * inv).T.contiguous(),
            "bias": bias,
            "prior_scale": priors.rsqrt(),
            "dims": d,
            "components": k,
        }

    def _descriptors(self, maps, stage):
        b, l, c = maps.shape
        p = maps.index_select(1, stage["flat_indices"]).reshape(b * l, -1)
        if stage["level"] == 0:
            p = self._raw_transform(p, stage["branch"])
        return self._project(p, stage["pca"])

    def _word_histograms(self, z, stage):
        norms = torch.linalg.vector_norm(z, dim=1, keepdim=True)
        normalized = (z / norms.clamp_min(1e-6)).to(self.storage)
        scores = normalized @ stage["centers"]
        best = scores.amax(1, keepdim=True).float()
        rms = torch.linalg.vector_norm(
            scores, dim=1, keepdim=True, dtype=torch.float32
        ) * stage["inverse_sqrt_k"]
        threshold = stage["relative"] * best + stage["spread"] * rms
        scores.sub_(threshold.to(self.storage)).clamp_min_(0)
        energy = torch.linalg.vector_norm(
            scores, dim=1, keepdim=True, dtype=torch.float32
        ).clamp_min_(1e-5)
        amplitude = (norms * stage["inverse_norm"]).clamp_(0.08, 2.5).sqrt_()
        scores.mul_((amplitude / energy).to(self.storage))
        return scores

    def _pooled_maps(self, words, stage):
        pooled = stage["pool"] @ words
        pooled = pooled.float().clamp_min_(0)
        pooled = torch.sqrt(pooled + 0.0003) - 0.017320508075688773
        scale = torch.linalg.vector_norm(pooled, dim=2, keepdim=True)
        pooled /= scale.clamp_min_(0.05)
        return pooled.to(self.storage)

    def _fit_branch(self, x, branch):
        sample_count = min(len(x), 8192)
        selection = self._perm(len(x))[:sample_count]
        maps = self._training_views(x.index_select(0, selection))
        if branch == 0:
            specs = (
                (5, 72, 768, 144, 1.22, 3),
                (3, 256, 2048, 224, 1.16, 4),
                (3, 320, 4096, 256, 1.10, 3),
                (3, 384, 4096, 0, 0.0, 5),
            )
        else:
            specs = (
                (3, 27, 512, 112, 0.96, 3),
                (3, 224, 2048, 224, 1.02, 4),
                (3, 320, 4096, 256, 1.06, 3),
                (3, 384, 4096, 0, 0.0, 5),
            )
        stages = []
        for level, (width, dims, k, next_dims, sigma, grid) in enumerate(specs):
            size = 32 >> level
            indices = self._patch_indices(size, width)
            sample = self._sample_patches(
                maps, indices, (180000, 180000, 160000, 120000)[level],
                level, branch
            )
            pca = self._fit_pca(
                sample, dims,
                (0.48, 0.40, 0.36, 0.33)[level],
                (0.035, 0.09, 0.12, 0.16)[level]
            )
            projected = self._project_training(sample, pca)
            del sample
            lengths = torch.linalg.vector_norm(
                projected, dim=1, dtype=torch.float32
            )
            inverse_norm = lengths.mean().clamp_min(1e-5).reciprocal()
            unit = (projected.float() / lengths[:, None].clamp_min(1e-6)).to(
                self.storage
            )
            centers = self._spherical_kmeans(
                unit, k, (19, 18, 16, 15)[level]
            )
            del unit, lengths
            stage = {
                "level": level,
                "branch": branch,
                "size": size,
                "pca": pca,
                "flat_indices": indices.flatten(),
                "centers": centers,
                "inverse_norm": inverse_norm,
                "inverse_sqrt_k": centers.shape[1] ** -0.5,
                "relative": (0.43, 0.46, 0.46, 0.45)[level],
                "spread": (0.44, 0.48, 0.48, 0.44)[level],
                "spatial": self._spatial_matrix(size, grid),
                "grid": grid,
            }
            if level == 1:
                stage["gmm"] = self._fit_gmm(projected, 64, 40)
                stage["fv_pool"] = self._spatial_matrix(size, 2).float()
            if level == 2:
                stage["gmm"] = self._fit_gmm(projected, 128, 64)
                stage["fv_pool"] = self._spatial_matrix(size, 1).float()
            del projected
            if next_dims:
                stage["pool"] = self._pool_matrix(size, size // 2, sigma)
                pooled = torch.empty(
                    (sample_count, (size // 2) ** 2, centers.shape[1]),
                    device=self.device, dtype=self.storage
                )
                batch_size = (32, 48, 64)[level]
                for start in range(0, sample_count, batch_size):
                    m = maps[start:start + batch_size]
                    z = self._descriptors(m, stage)
                    words = self._word_histograms(z, stage).reshape(
                        len(m), size * size, -1
                    )
                    pooled[start:start + len(m)] = self._pooled_maps(words, stage)
                    del z, words
                del maps, m
                flat = pooled.flatten(0, 1)
                subsample = flat.index_select(
                    0, self._randint(len(flat), (min(125000, len(flat)),))
                )
                reduction = self._fit_pca(subsample, next_dims, 0.08, 0.12)
                del subsample
                stage["reduction"] = reduction
                maps = self._project_training(flat, reduction).reshape(
                    sample_count, (size // 2) ** 2, -1
                )
                del flat, pooled
            stages.append(stage)
        return stages

    def _fisher(self, z, batch, stage):
        g = stage["gmm"]
        d = g["dims"]
        k = g["components"]
        l = stage["size"] ** 2
        x = z[:, :d] / g["std"]
        x.clamp_(-6.0, 6.0)
        x2 = x.square()
        logits = x @ g["linear"]
        logits.addmm_(x2, g["quadratic"])
        logits += g["bias"]
        q = torch.softmax(logits * 0.87, dim=1).reshape(batch, l, k)
        spatial = stage["fv_pool"]
        r = spatial.shape[0]
        q = (q[:, None, :, :] * spatial[None, :, :, None]).reshape(
            batch, r * k, l
        ) if False else (
            q.transpose(1, 2)[:, None, :, :] * spatial[None, :, None, :]
        ).reshape(batch, r * k, l)
        mass = q.sum(2).reshape(batch, r, k, 1)
        x = x.reshape(batch, l, d)
        x2 = x2.reshape(batch, l, d)
        first = torch.bmm(q, x).reshape(batch, r, k, d)
        second = torch.bmm(q, x2).reshape(batch, r, k, d)
        mean = g["means"]
        inv = g["inv"]
        second.addcmul_(first, mean, value=-2.0)
        second += mass * mean.square()
        second *= inv
        second -= mass
        second *= 0.7071067811865476
        first -= mass * mean
        first *= inv.sqrt()
        fv = torch.cat((first, second), dim=3)
        fv *= g["prior_scale"][None, None, :, None]
        fv = fv.sign() * fv.abs().sqrt()
        local_norm = torch.linalg.vector_norm(fv, dim=3, keepdim=True)
        fv /= (local_norm + 0.35).sqrt()
        fv = self._unit(fv.flatten(2))
        return self._unit(fv.flatten(1))

    def _hist_feature(self, words, stage):
        h = (stage["spatial"] @ words).float()
        h.clamp_min_(0)
        h = (h + 0.00005).sqrt_() - 0.007071067811865475
        h = self._unit(h)
        if stage["grid"] == 5:
            h[:, 0] *= 1.35
        return self._unit(h.flatten(1))

    def _average_views(self, feature, n):
        feature = feature.reshape(n, self.nviews, -1)
        averaged = torch.matmul(self.view_weights, feature)
        return self._unit(averaged)

    def _features(self, images, stages):
        n = len(images)
        maps = self._all_views(images)
        batch = maps.shape[0]
        for stage in stages:
            l = stage["size"] ** 2
            z = self._descriptors(maps, stage)
            if "gmm" in stage:
                fisher = self._fisher(z, batch, stage)
                yield self._average_views(fisher, n)
                del fisher
            words = self._word_histograms(z, stage).reshape(batch, l, -1)
            del z
            h = self._hist_feature(words, stage)
            yield self._average_views(h, n)
            del h
            if "reduction" in stage:
                pooled = self._pooled_maps(words, stage)
                maps = self._project(
                    pooled.flatten(0, 1), stage["reduction"]
                ).reshape(batch, pooled.shape[1], -1).to(self.storage)
                del pooled
            del words

    def _group_dims(self, stages):
        result = []
        for stage in stages:
            if "gmm" in stage:
                g = stage["gmm"]
                result.append(
                    2 * g["dims"] * g["components"] * stage["fv_pool"].shape[0]
                )
            result.append(stage["spatial"].shape[0] * stage["centers"].shape[1])
        return result

    def _center_bank(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        for start in range(0, n, 512):
            mean += bank[start:start + 512].float().sum(0)
        mean /= n
        for start in range(0, n, 512):
            part = bank[start:start + 512]
            part.copy_(self._unit(part.float() - mean))
        return mean

    def _kernel_transform(self, similarity):
        return similarity * (
            0.64 + similarity * (0.255 + 0.105 * similarity)
        )

    def _make_gram(self):
        n = self.n_train
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        block = 2048
        for bank, weight in zip(self.banks, self.kernel_weights):
            for start in range(0, n, block):
                stop = min(n, start + block)
                a = bank[start:stop]
                if self.storage == torch.float16:
                    similarity = torch.mm(
                        a, bank[:stop].T, out_dtype=torch.float32
                    )
                else:
                    similarity = a @ bank[:stop].T
                value = self._kernel_transform(similarity)
                gram[start:stop, :stop].add_(value, alpha=weight)
                del similarity, value
        for start in range(0, n, block):
            stop = min(n, start + block)
            if start:
                gram[:start, start:stop].copy_(gram[start:stop, :start].T)
        return gram

    def _solve(self, gram, targets, ridge):
        n = len(gram)
        gram.diagonal().add_(ridge)
        block = 3072
        rhs = targets.float().clone()
        for start in range(0, n, block):
            stop = min(n, start + block)
            diagonal = gram[start:stop, start:stop].contiguous()
            chol = torch.linalg.cholesky(diagonal)
            gram[start:stop, start:stop].copy_(chol)
            rhs[start:stop] = torch.linalg.solve_triangular(
                chol, rhs[start:stop], upper=False
            )
            if stop < n:
                below = gram[stop:, start:stop]
                solution = torch.linalg.solve_triangular(
                    chol, below.T, upper=False
                ).T.contiguous()
                below.copy_(solution)
                rhs[stop:].addmm_(solution, rhs[start:stop], alpha=-1.0)
                for row in range(stop, n, block):
                    end = min(row + block, n)
                    gram[row:end, stop:end].addmm_(
                        solution[row - stop:end - stop],
                        solution[:end - stop].T,
                        alpha=-1.0
                    )
                del solution
            del diagonal, chol
        for start in reversed(range(0, n, block)):
            stop = min(n, start + block)
            if stop < n:
                rhs[start:stop].addmm_(
                    gram[stop:, start:stop].T, rhs[stop:], alpha=-1.0
                )
            rhs[start:stop] = torch.linalg.solve_triangular(
                gram[start:stop, start:stop].T,
                rhs[start:stop],
                upper=True
            )
        return rhs.contiguous()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.n_train = len(labels)
        x = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        self.view_idx = self._view_indices()
        self.flat_view_idx = self.view_idx.flatten()
        self.nviews = len(self.view_idx)
        self.view_weights = torch.tensor(
            [0.15, 0.15] + [0.0875] * 8,
            device=self.device, dtype=torch.float32
        )
        self.branches = []
        self.banks = []
        self.means = []
        self.kernel_weights = []
        branch_weights = (0.53, 0.47)
        group_weights = (0.055, 0.135, 0.205, 0.135, 0.265, 0.205)
        for branch in range(2):
            stages = self._fit_branch(x, branch)
            self.branches.append(stages)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            dims = self._group_dims(stages)
            banks = [
                torch.empty(
                    (self.n_train, d), device=self.device, dtype=self.storage
                ) for d in dims
            ]
            batch_size = 8 if self.device.type == "cuda" else 2
            for start in range(0, self.n_train, batch_size):
                images = x[start:start + batch_size]
                for bank, feature in zip(banks, self._features(images, stages)):
                    bank[start:start + len(images)].copy_(feature)
            for bank, weight in zip(banks, group_weights):
                self.means.append(self._center_bank(bank))
                self.banks.append(bank)
                self.kernel_weights.append(weight * branch_weights[branch])
            del banks
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        del x
        y = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.zeros(
            (self.n_train, len(self.classes)),
            device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, y[:, None], 1.0)
        self.prior = targets.mean(0)
        targets -= self.prior
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gram = self._make_gram()
        self.alpha = self._solve(gram, targets, 0.085)
        del gram, targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        return self

    def _predict_batch(self, x):
        similarities = torch.zeros(
            (len(x), self.n_train), device=self.device, dtype=torch.float32
        )
        index = 0
        for stages in self.branches:
            for feature in self._features(x, stages):
                query = self._unit(feature - self.means[index]).to(self.storage)
                bank = self.banks[index]
                sim = (bank @ query.T).T.float()
                similarities.add_(
                    self._kernel_transform(sim),
                    alpha=self.kernel_weights[index]
                )
                index += 1
        return (similarities @ self.alpha + self.prior).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None]
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        images = torch.as_tensor(
            np.ascontiguousarray(x),
            device=self.device,
            dtype=torch.uint8
        )

        # Use identical singleton computation shapes for every image.
        # This prevents batch-dependent floating-point reduction differences.
        if len(images) == 1:
            indices = self._predict_batch(images).cpu().numpy()
        else:
            output = [
                self._predict_batch(images[i:i + 1])
                for i in range(len(images))
            ]
            indices = torch.cat(output).cpu().numpy()

        return self.classes[indices]
