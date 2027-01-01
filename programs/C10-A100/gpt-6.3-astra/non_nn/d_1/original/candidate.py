import numpy as np
import torch
import math
import time


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.paths = []
        self.banks = []
        self.graph = None

    def _randint(self, high, size):
        return torch.randint(high, size, device=self.device, generator=self.rng)

    def _permutation(self, n):
        return torch.randperm(n, device=self.device, generator=self.rng)

    def _store(self, x):
        return x.to(self.storage_dtype).contiguous()

    def _normalize(self, x, eps=1e-8):
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32)
        return x / norm.clamp_min_(eps).to(x.dtype)

    def _images(self, x):
        return x.to(dtype=torch.float32).mul_(1.0 / 255.0)

    def _views(self, images):
        x = self._images(images)
        return torch.cat((x, x.flip(2)), dim=0)

    def _matrix_product(self, a, b):
        if a.is_cuda and a.dtype == torch.float16:
            return torch.mm(a, b, out_dtype=torch.float32)
        return torch.mm(a, b)

    def _pca(self, x, dims, regularization, exponent=0.5):
        x = x.reshape(-1, x.shape[-1])
        n, d = x.shape
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        for i in range(0, n, 8192):
            mean.add_(x[i:i + 8192].float().sum(0))
        mean.div_(n)
        covariance = torch.zeros((d, d), device=self.device, dtype=torch.float32)
        for i in range(0, n, 8192):
            z = x[i:i + 8192].float() - mean
            covariance.addmm_(z.T, z)
        covariance.div_(max(n - 1, 1))
        values, vectors = torch.linalg.eigh(covariance)
        dims = min(dims, d)
        floor = values.clamp_min(0).mean().mul(regularization).clamp_min(1e-8)
        values = values[-dims:].flip(0).clamp_min_(0)
        vectors = vectors[:, -dims:].flip(1).contiguous()
        vectors.mul_((values + floor).pow(-exponent).unsqueeze(0))
        return mean, vectors

    def _project(self, x, pca):
        mean, basis = pca
        shape = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])
        if basis.dtype == torch.float16:
            z = (x.to(basis.dtype) - mean) @ basis
        else:
            z = (x.float() - mean) @ basis
        return z.reshape(*shape, basis.shape[1])

    def _compact_pca(self, pca):
        return self._store(pca[0]), self._store(pca[1])

    def _blocks(self, grid, size):
        return grid.unfold(1, size, 1).unfold(2, size, 1).permute(0, 1, 2, 4, 5, 3)

    def _sample_blocks(self, grid, size, count):
        h = grid.shape[1] - size + 1
        w = grid.shape[2] - size + 1
        count = min(count, grid.shape[0] * h * w)
        blocks = self._blocks(grid, size)
        a = self._randint(grid.shape[0], (count,))
        b = self._randint(h, (count,))
        c = self._randint(w, (count,))
        return blocks[a, b, c].reshape(count, -1)

    def _preprocess(self, x, kind):
        x = x.float()
        if kind == 0:
            x = x - x.mean(-1, keepdim=True)
            return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.0016)
        if kind == 1:
            shape = x.shape
            z = x.reshape(*shape[:-1], -1, 3)
            color = z.mean(-2, keepdim=True)
            z = z - color
            z = z * torch.rsqrt(z.square().mean((-1, -2), keepdim=True) + 0.0012)
            color = (color - 0.48) * 4.0
            return torch.cat((z.reshape(*shape), color.squeeze(-2)), dim=-1)
        if kind == 2:
            shape = x.shape
            z = x.reshape(*shape[:-1], -1, 3)
            luminance = z.mean(-1, keepdim=True)
            chroma = z - luminance
            luminance = luminance - luminance.mean(-2, keepdim=True)
            z = luminance + 0.65 * chroma
            z = z.reshape(*shape)
            return z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 0.0025)
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.15)

    def _spherical_kmeans(self, x, k, iterations):
        x = self._normalize(x.float())
        n, d = x.shape
        k = min(k, max(1, n // 4))
        centers = x[self._permutation(n)[:k]].clone()
        data = self._store(x)
        batch = min(8192, n)
        for iteration in range(iterations):
            if iteration < 4:
                take = min(n, max(32768, k * 20))
            elif iteration < 10:
                take = min(n, max(65536, k * 32))
            else:
                take = n
            if take < n:
                order = self._permutation(n)[:take]
            else:
                order = None
            sums = torch.zeros((k, d), dtype=torch.float32, device=self.device)
            counts = torch.zeros(k, dtype=torch.float32, device=self.device)
            ct = self._store(centers.T)
            for start in range(0, take, batch):
                if order is None:
                    xb = data[start:start + batch]
                else:
                    xb = data[order[start:start + batch]]
                scores = xb @ ct
                labels = scores.argmax(1)
                sums.index_add_(0, labels, xb.float())
                counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
            replacement = x[self._randint(n, (k,))]
            centers = torch.where((counts > 0).unsqueeze(1), sums, replacement)
            centers = self._normalize(centers)
        ct = self._store(centers.T)
        sample = data[:min(32768, n)]
        maxima = []
        for i in range(0, len(sample), 4096):
            maxima.append((sample[i:i + 4096] @ ct).amax(1).float())
        peak = torch.cat(maxima).mean().item()
        return ct, peak

    def _fit_vocabulary(self, grid, size, kind, dims, words, reg, power, cut):
        count = 196608 if kind < 3 else 163840
        x = self._sample_blocks(grid, size, count)
        x = self._preprocess(x, kind)
        pca = self._pca(x, dims, reg, power)
        projected = self._project(x, pca)
        del x
        centers, peak = self._spherical_kmeans(projected, words, 19)
        return {
            "size": size,
            "kind": kind,
            "pca": self._compact_pca(pca),
            "centers": centers,
            "cut": max(0.015, peak * cut),
            "words": centers.shape[1]
        }

    def _word_map(self, grid, vocab):
        size = vocab["size"]
        b = grid.shape[0]
        h = grid.shape[1] - size + 1
        w = grid.shape[2] - size + 1
        x = self._blocks(grid, size).reshape(b * h * w, -1)
        x = self._preprocess(x, vocab["kind"])
        x = self._project(x, vocab["pca"])
        x = self._normalize(x, 1e-4)
        scores = x @ vocab["centers"]
        scores.sub_(vocab["cut"]).clamp_min_(0).square_()
        scores = self._normalize(scores, 1e-4)
        return scores.reshape(b, h * w, -1)

    def _pool_matrix(self, h, out, sigma, spacing=None, offsets=((0.0, 0.0),)):
        if spacing is None:
            spacing = h / out
        source = torch.arange(h, dtype=torch.float32, device=self.device)
        target = torch.arange(out, dtype=torch.float32, device=self.device)
        target = (target - (out - 1) * 0.5) * spacing + (h - 1) * 0.5
        matrices = []
        for dy, dx in offsets:
            ay = torch.exp(-0.5 * ((target[:, None] + dy - source[None]) / sigma).square())
            ax = torch.exp(-0.5 * ((target[:, None] + dx - source[None]) / sigma).square())
            ay = ay / ay.sum(1, keepdim=True)
            ax = ax / ax.sum(1, keepdim=True)
            matrices.append((ay[:, None, :, None] * ax[None, :, None, :]).reshape(out * out, h * h))
        return self._store(torch.cat(matrices, 0))

    def _spatial_matrix(self, h, level):
        if level == 0:
            return self._pool_matrix(h, 4, h * 0.155)
        if level == 1:
            return self._pool_matrix(h, 4, h * 0.177)
        local = self._pool_matrix(h, 2, h * 0.285)
        global_pool = torch.full((1, h * h), 1.0 / (h * h),
                                 dtype=self.storage_dtype, device=self.device)
        return torch.cat((local, global_pool), 0)

    def _learn_compression(self, grid, vocab, pool, dims):
        samples = []
        n = min(len(grid), 3072)
        per_image = max(8, min(pool.shape[0], 98304 // max(n, 1)))
        for start in range(0, n, 96):
            codes = self._word_map(grid[start:start + 96], vocab)
            pooled = torch.matmul(pool, codes)
            index = self._randint(pool.shape[0], (pooled.shape[0], per_image))
            batch = torch.arange(pooled.shape[0], device=self.device)[:, None]
            pooled = pooled[batch, index].reshape(-1, pooled.shape[-1])
            samples.append(pooled)
        x = torch.cat(samples, 0)
        x = x.float().clamp_min_(0).sqrt_()
        pca = self._pca(x, dims, 0.15, 0.32)
        return self._compact_pca(pca)

    def _compressed_grid(self, codes, pool, pca, size):
        x = torch.matmul(pool, codes)
        x.clamp_min_(0).sqrt_()
        x = self._project(x, pca)
        return x.reshape(-1, size, size, x.shape[-1])

    def _next_training_grid(self, grid, vocab, pool, pca, size):
        output = torch.empty((len(grid), size, size, pca[1].shape[1]),
                             device=self.device, dtype=self.storage_dtype)
        for start in range(0, len(grid), 96):
            codes = self._word_map(grid[start:start + 96], vocab)
            z = self._compressed_grid(codes, pool, pca, size)
            output[start:start + len(z)].copy_(z)
        return output

    def _fit_path(self, images, config):
        patch, kind, k1, k2, k3, reg, exponent, cut = config
        h1 = 33 - patch
        g1 = (h1 - 1) // 2
        h2 = g1 - 2
        g2 = 7
        h3 = g2 - 2
        first = self._fit_vocabulary(
            images, patch, kind, patch * patch * 3 + 3, k1, reg, exponent, cut
        )
        pool1 = self._pool_matrix(h1, g1, 1.04, 2.0)
        pca1 = self._learn_compression(images, first, pool1, 96)
        grid1 = self._next_training_grid(images, first, pool1, pca1, g1)
        second = self._fit_vocabulary(grid1, 3, 3, 320, k2, 0.12, 0.40, 0.255)
        pool2 = self._pool_matrix(h2, g2, 0.94, (h2 - 2.0) / (g2 - 1))
        pca2 = self._learn_compression(grid1, second, pool2, 128)
        grid2 = self._next_training_grid(grid1, second, pool2, pca2, g2)
        del grid1
        third = self._fit_vocabulary(grid2, 3, 3, 384, k3, 0.16, 0.37, 0.205)
        del grid2
        offsets = ((-0.52, -0.52), (-0.52, 0.52), (0.52, -0.52), (0.52, 0.52))
        return {
            "vocabs": (first, second, third),
            "spatial": (self._spatial_matrix(h1, 0),
                        self._spatial_matrix(h2, 1),
                        self._spatial_matrix(h3, 2)),
            "pool1": self._pool_matrix(h1, g1, 1.04, 2.0, offsets),
            "pool2": pool2,
            "pca1": pca1,
            "pca2": pca2,
            "g1": g1,
            "g2": g2,
            "phases": len(offsets)
        }

    def _histogram(self, codes, spatial, batch, phases):
        pooled = torch.matmul(spatial, codes)
        pooled = pooled.reshape(2, batch, phases, -1)
        pooled = pooled.mean(2, dtype=torch.float32).mean(0)
        return pooled.clamp_min_(0).sqrt_()

    def _path_features(self, views, path):
        batch = views.shape[0] // 2
        phases = path["phases"]
        first, second, third = path["vocabs"]
        s1, s2, s3 = path["spatial"]
        codes = self._word_map(views, first)
        f1 = self._histogram(codes, s1, batch, 1)
        grid = self._compressed_grid(codes, path["pool1"], path["pca1"], path["g1"])
        del codes
        codes = self._word_map(grid, second)
        del grid
        f2 = self._histogram(codes, s2, batch, phases)
        grid = self._compressed_grid(codes, path["pool2"], path["pca2"], path["g2"])
        del codes
        codes = self._word_map(grid, third)
        f3 = self._histogram(codes, s3, batch, phases)
        return f1, f2, f3

    def _sift_descriptors(self, x):
        b = x.shape[0]
        gray = x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114
        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]
        magnitude = torch.sqrt(dx.square() + dy.square() + 1e-12)
        angle = torch.atan2(dy, dx).mul_(4.0 / math.pi)
        floor = angle.floor()
        frac = angle - floor
        index = floor.long().remainder_(8)
        hist = torch.zeros((b, 32, 32, 8), device=self.device, dtype=torch.float32)
        hist.scatter_(3, index.unsqueeze(-1), ((1.0 - frac) * magnitude).unsqueeze(-1))
        hist.scatter_add_(3, ((index + 1) % 8).unsqueeze(-1), (frac * magnitude).unsqueeze(-1))
        cells = torch.cat((hist, x), -1).reshape(b, 16, 2, 16, 2, 11).mean((2, 4))
        blocks = self._blocks(cells, 4).reshape(b, 169, 16, 11)
        hog = blocks[..., :8].reshape(b, 169, 128)
        hog = self._normalize(hog, 0.035).clamp_max_(0.25)
        hog = self._normalize(hog, 0.035).sqrt_()
        rgb = blocks[..., 8:]
        color_mean = rgb.mean(2, keepdim=True)
        rgb = (rgb - color_mean) * 1.8
        color = (color_mean.squeeze(2) - 0.48) * 1.7
        return torch.cat((hog, rgb.reshape(b, 169, 48), color), -1)

    def _gmm_parameters(self, means, variance, weights):
        inv = variance.reciprocal()
        linear = means * inv
        quadratic = -0.5 * inv
        bias = weights.log() - 0.5 * (means.square() * inv + variance.log()).sum(1)
        return linear.T.contiguous(), quadratic.T.contiguous(), bias

    def _posterior(self, x, params):
        linear, quadratic, bias = params
        scores = x @ linear
        scores.addmm_(x.square(), quadratic)
        scores.add_(bias)
        return scores.softmax(-1)

    def _fit_fisher(self, images):
        parts = []
        count = min(len(images), 3072)
        for start in range(0, count, 96):
            z = self._sift_descriptors(images[start:start + 96])
            index = self._randint(169, (len(z), 64))
            batch = torch.arange(len(z), device=self.device)[:, None]
            parts.append(z[batch, index].reshape(-1, z.shape[-1]))
        descriptors = torch.cat(parts, 0)
        pca = self._pca(descriptors, 40, 0.035, 0.5)
        x = self._project(descriptors, pca).float()
        del descriptors, parts
        n, d = x.shape
        k = min(64, max(1, n // 8))
        means = x[self._permutation(n)[:k]].clone()
        variance = x.var(0, unbiased=False).clamp_min_(0.05).expand(k, d).clone()
        weights = torch.full((k,), 1.0 / k, device=self.device)
        for iteration in range(30):
            parameters = self._gmm_parameters(means, variance, weights)
            mass = torch.zeros(k, device=self.device)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for start in range(0, n, 16384):
                xb = x[start:start + 16384]
                q = self._posterior(xb, parameters)
                mass.add_(q.sum(0))
                first.addmm_(q.T, xb)
                second.addmm_(q.T, xb.square())
            denominator = mass.clamp_min(1.0).unsqueeze(1)
            means = first / denominator
            variance = (second / denominator - means.square()).clamp_min_(0.045)
            dead = (mass < 4.0).unsqueeze(1)
            means = torch.where(dead, x[self._randint(n, (k,))], means)
            variance = torch.where(dead, torch.ones_like(variance), variance)
            weights = mass.clamp_min_(4.0)
            weights.div_(weights.sum())
        local = self._pool_matrix(13, 3, 2.45).float()
        global_pool = torch.full((1, 169), 1.0 / 169.0, device=self.device)
        return {
            "pca": pca,
            "params": self._gmm_parameters(means, variance, weights),
            "means": means,
            "invsigma": variance.rsqrt(),
            "invweight": weights.rsqrt(),
            "spatial": torch.cat((local, global_pool), 0),
            "dim": 10 * 2 * k * d
        }

    def _fisher_features(self, views):
        model = self.fisher
        b = len(views)
        x = self._project(self._sift_descriptors(views), model["pca"])
        d = x.shape[-1]
        q = self._posterior(x.reshape(-1, d), model["params"]).reshape(b, 169, -1)
        k = q.shape[-1]
        spatial = model["spatial"]
        weighted = (q.transpose(1, 2).unsqueeze(1) *
                    spatial.unsqueeze(0).unsqueeze(2)).reshape(b, -1, 169)
        mass = weighted.sum(-1).reshape(b, 10, k, 1)
        first = torch.bmm(weighted, x).reshape(b, 10, k, d)
        second = torch.bmm(weighted, x.square()).reshape(b, 10, k, d)
        mean = model["means"]
        invsigma = model["invsigma"]
        factor = model["invweight"].reshape(1, 1, k, 1)
        second = (second - 2.0 * first * mean + mass * mean.square()) * invsigma.square() - mass
        first = (first - mass * mean) * invsigma
        first = first * factor
        second = second * (factor * (1.0 / math.sqrt(2.0)))
        fv = torch.cat((first, second), -1).reshape(2, b // 2, -1).mean(0)
        return fv.sign() * fv.abs().sqrt()

    def _standardize(self, x, mean, scale):
        x = (x.float() - mean) * scale
        return self._store(self._normalize(x, 1e-7))

    def _add_bank(self, features, weight, gram):
        n, d = features.shape
        total = torch.zeros(d, device=self.device, dtype=torch.float32)
        squares = torch.zeros_like(total)
        for start in range(0, n, 1024):
            xb = features[start:start + 1024].float()
            total.add_(xb.sum(0))
            squares.add_(xb.square().sum(0))
        mean = total / n
        variance = (squares / n - mean.square()).clamp_min_(0)
        floor = variance.mean().mul(0.08).clamp_min_(1e-10)
        scale = (variance + floor).pow(-0.24)
        for start in range(0, n, 1024):
            xb = features[start:start + 1024]
            xb.copy_(self._standardize(xb, mean, scale))
        for start in range(0, n, 2048):
            xb = features[start:start + 2048]
            kernel = self._matrix_product(xb, features.T)
            target = gram[start:start + len(xb)]
            target.add_(kernel, alpha=weight * 0.72)
            target.addcmul_(kernel, kernel, value=weight * 0.28)
            del kernel
        self.banks.append((features, mean, scale, weight))

    def _fit_path_banks(self, images, path, weight, gram):
        n = len(images)
        dims = [
            path["spatial"][i].shape[0] * path["vocabs"][i]["words"]
            for i in range(3)
        ]
        arrays = [
            torch.empty((n, d), device=self.device, dtype=self.storage_dtype)
            for d in dims
        ]
        for start in range(0, n, 48):
            views = self._views(images[start:start + 48])
            values = self._path_features(views, path)
            for dest, value in zip(arrays, values):
                dest[start:start + len(value)].copy_(value)
            del values, views
        for features, part in zip(arrays, (0.215, 0.475, 0.31)):
            self._add_bank(features, weight * part, gram)

    def _fit_fisher_bank(self, images, gram, weight):
        n = len(images)
        features = torch.empty((n, self.fisher["dim"]),
                               device=self.device, dtype=self.storage_dtype)
        for start in range(0, n, 64):
            views = self._views(images[start:start + 64])
            values = self._fisher_features(views)
            features[start:start + len(values)].copy_(values)
        self._add_bank(features, weight, gram)

    def _kernel_scores(self, images):
        views = self._views(images)
        batch = len(images)
        support_count = self.alpha.shape[0]
        kernel = torch.zeros((support_count, batch), device=self.device, dtype=torch.float32)
        index = 0
        for path in self.paths:
            features = self._path_features(views, path)
            for value in features:
                support, mean, scale, weight = self.banks[index]
                value = self._standardize(value, mean, scale)
                similarity = self._matrix_product(support, value.T)
                kernel.add_(similarity, alpha=weight * 0.72)
                kernel.addcmul_(similarity, similarity, value=weight * 0.28)
                index += 1
            del features
        fv = self._fisher_features(views)
        support, mean, scale, weight = self.banks[index]
        fv = self._standardize(fv, mean, scale)
        similarity = self._matrix_product(support, fv.T)
        kernel.add_(similarity, alpha=weight * 0.72)
        kernel.addcmul_(similarity, similarity, value=weight * 0.28)
        kernel.addcmul_(kernel, kernel, value=0.085)
        return kernel.T @ self.alpha + self.prior

    def _capture_prediction(self):
        if self.device.type != "cuda":
            return
        self.static_input = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._kernel_scores(self.static_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.static_result = self._kernel_scores(self.static_input).argmax(1)
        self.graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.paths = []
        self.banks = []
        self.graph = None
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(encoded)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device,
                                 dtype=torch.uint8)
        labels = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.zeros((n, len(self.classes)), device=self.device, dtype=torch.float32)
        targets.scatter_(1, labels[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)
        gram = torch.zeros((n, n), dtype=torch.float32, device=self.device)
        configs = (
            (6, 0, 1024, 2048, 3072, 0.115, 0.50, 0.255),
            (4, 1, 768, 2048, 3072, 0.085, 0.46, 0.285),
            (8, 2, 1024, 2048, 2048, 0.175, 0.44, 0.225)
        )
        path_weights = (0.325, 0.295, 0.245)
        for config, weight in zip(configs, path_weights):
            sample_index = self._permutation(n)[:min(n, 6144)]
            sample = self._images(images[sample_index])
            sample[1::2] = sample[1::2].flip(2)
            path = self._fit_path(sample, config)
            del sample
            self.paths.append(path)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self._fit_path_banks(images, path, weight, gram)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        sample = self._images(images[self._permutation(n)[:min(n, 3072)]])
        self.fisher = self._fit_fisher(sample)
        del sample
        self._fit_fisher_bank(images, gram, 0.135)
        del images
        for start in range(0, n, 2048):
            block = gram[start:start + 2048]
            block.addcmul_(block, block, value=0.085)
        gram.diagonal().add_(0.115)
        offloaded = []
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            required = gram.numel() * gram.element_size() + 1536 * 1024 ** 2
            for i in range(len(self.banks) - 1, -1, -1):
                if free >= reserve + required:
                    break
                support, mean, scale, weight = self.banks[i]
                host_support = support.cpu()
                self.banks[i] = (host_support, mean, scale, weight)
                offloaded.append(i)
                del support
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info()
        lower = torch.linalg.cholesky(gram.T)
        del gram
        intermediate = torch.linalg.solve_triangular(lower, targets, upper=False)
        self.alpha = torch.linalg.solve_triangular(
            lower.T, intermediate, upper=True
        ).contiguous()
        del lower, intermediate, targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            for i in offloaded:
                support, mean, scale, weight = self.banks[i]
                self.banks[i] = (support.to(self.device), mean, scale, weight)
            torch.cuda.empty_cache()
        self._capture_prediction()
        return self

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X, dtype=np.uint8)
        if x.ndim == 3:
            x = x[None]
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        x = torch.as_tensor(np.ascontiguousarray(x), device=self.device)
        if self.graph is not None:
            if len(x) == 1:
                self.static_input.copy_(x)
                self.graph.replay()
                return self.classes[self.static_result.cpu().numpy()]
            indices = torch.empty(len(x), dtype=torch.long, device=self.device)
            for i in range(len(x)):
                self.static_input.copy_(x[i:i + 1])
                self.graph.replay()
                indices[i:i + 1].copy_(self.static_result)
        else:
            indices = torch.cat([
                self._kernel_scores(x[i:i + 1]).argmax(1)
                for i in range(len(x))
            ])
        return self.classes[indices.cpu().numpy()]
