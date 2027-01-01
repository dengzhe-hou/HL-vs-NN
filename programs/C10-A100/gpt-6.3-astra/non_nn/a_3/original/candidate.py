import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        self.dtype = torch.float16 if self.cuda else torch.float32
        self.models = []
        self._spatial_cache = {}
        self._basis_cache = {}
        self._graph = None

    def _randperm(self, n):
        return torch.randperm(n, generator=self.rng, device=self.device)

    @staticmethod
    def _normalize(x, eps=1e-7):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)

    def _sample(self, x, count):
        x = x.reshape(-1, x.shape[-1])
        if len(x) <= count:
            return x.float()
        indices = torch.randint(
            len(x), (count,), generator=self.rng, device=self.device
        )
        return x.index_select(0, indices).float()

    def _pca(self, samples, dims, power, regularization):
        n, d = samples.shape
        mean = torch.zeros(d, device=self.device)
        for start in range(0, n, 8192):
            mean.add_(samples[start:start + 8192].float().sum(0))
        mean.div_(n)

        covariance = torch.zeros((d, d), device=self.device)
        for start in range(0, n, 8192):
            x = samples[start:start + 8192].float() - mean
            covariance.addmm_(x.T, x)
        covariance.div_(max(1, n - 1))
        covariance = (covariance + covariance.T) * 0.5

        values, vectors = torch.linalg.eigh(covariance)
        values = values.flip(0).clamp_min_(0)
        dims = min(dims, d)
        vectors = vectors[:, -dims:].flip(1)
        floor = values.mean().clamp_min(1e-8) * regularization
        scale = (values[:dims] + floor + 1e-10).pow(-power)
        return mean, (vectors * scale).contiguous()

    @staticmethod
    def _project(x, pca):
        return (x.float() - pca[0]) @ pca[1]

    def _kmeans(self, samples, count, iterations):
        x = self._normalize(samples.float())
        count = min(count, len(x))
        centers = x[self._randperm(len(x))[:count]].clone()
        xh = x.to(self.dtype)
        chunk = 12288 if self.cuda else 2048

        for iteration in range(iterations):
            sums = torch.zeros_like(centers)
            sizes = torch.zeros(count, device=self.device)
            ct = centers.T.contiguous().to(self.dtype)
            for start in range(0, len(x), chunk):
                block = x[start:start + chunk]
                labels = (xh[start:start + chunk] @ ct).argmax(1)
                sums.index_add_(0, labels, block)
                sizes.index_add_(
                    0, labels, torch.ones_like(labels, dtype=torch.float32)
                )
            replacement = x[torch.randint(
                len(x), (count,), generator=self.rng, device=self.device
            )]
            centers = torch.where(
                (sizes < 0.5)[:, None], replacement, self._normalize(sums)
            )
        return centers.T.contiguous().to(self.dtype)

    def _fit_dictionary(self, samples, dims, count, power, reg, beta, iterations):
        pca = self._pca(samples, dims, power, reg)
        projected = []
        for start in range(0, len(samples), 8192):
            projected.append(self._normalize(
                self._project(samples[start:start + 8192], pca)
            ))
        x = torch.cat(projected)
        del projected
        centers = self._kmeans(x, count, iterations)
        return {"pca": pca, "centers": centers, "beta": beta}

    def _responses(self, x, dictionary):
        shape = x.shape[:-1]
        z = self._normalize(self._project(x, dictionary["pca"]))
        z = z.reshape(-1, z.shape[-1]).to(self.dtype)
        response = z @ dictionary["centers"]
        response.sub_(0.5).mul_(dictionary["beta"]).exp_()
        norm = torch.linalg.vector_norm(
            response, dim=1, keepdim=True, dtype=torch.float32
        )
        response.div_(norm.clamp_min_(1e-7).to(self.dtype))
        return response.reshape(*shape, -1)

    @staticmethod
    def _patches(x, size, stride=1):
        b, h, w, c = x.shape
        patches = x.unfold(1, size, stride).unfold(2, size, stride)
        return patches.permute(0, 1, 2, 4, 5, 3).reshape(
            b, (h - size) // stride + 1, (w - size) // stride + 1,
            size * size * c
        )

    def _raw(self, images, size):
        x = self._patches(images, size)
        shape = x.shape
        x = x.reshape(*shape[:-1], size * size, 3)
        mean = x.mean(-2, keepdim=True)
        x = x - mean
        contrast = x.square().mean((-1, -2), keepdim=True)
        x = x * torch.rsqrt(contrast + 0.033 ** 2)
        color = (mean - 0.48) * 0.65
        return (x + color).reshape(shape)

    def _gradient(self, images):
        gray = (
            images[..., 0] * 0.299
            + images[..., 1] * 0.587
            + images[..., 2] * 0.114
        )
        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]
        mag = (dx.square() + dy.square() + 1e-10).sqrt()
        unit = torch.stack((dx, dy), -1) / mag[..., None]
        orient = (unit @ self.directions).clamp_min_(0).pow_(6)
        orient.mul_(mag[..., None])
        unsigned = orient[..., :6] + orient[..., 6:]
        features = torch.cat((orient * 0.75, unsigned), -1)
        b = images.shape[0]
        features = features.reshape(b, 16, 2, 16, 2, 18).mean((2, 4))
        features = (features + 0.0002).sqrt()
        color = images.reshape(b, 16, 2, 16, 2, 3).mean((2, 4))
        color = (color - 0.48) * 0.24
        features = torch.cat((features, color), -1)
        x = self._patches(features, 3)
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.0025)

    def _initial(self, images, kind):
        if kind == "gradient":
            return self._gradient(images)
        return self._raw(images, kind)

    def _pool_matrix(self, h, w, gh, gw, sigma):
        key = (h, w, gh, gw, sigma)
        if key in self._spatial_cache:
            return self._spatial_cache[key]

        yy = torch.arange(h, device=self.device, dtype=torch.float32) + 0.5
        xx = torch.arange(w, device=self.device, dtype=torch.float32) + 0.5
        cy = (torch.arange(gh, device=self.device, dtype=torch.float32) + 0.5) * (h / gh)
        cx = (torch.arange(gw, device=self.device, dtype=torch.float32) + 0.5) * (w / gw)
        wy = ((yy[None] - cy[:, None]) / (sigma * h / gh)).square()
        wx = ((xx[None] - cx[:, None]) / (sigma * w / gw)).square()
        wy = (-0.5 * wy).exp()
        wx = (-0.5 * wx).exp()
        wy.div_(wy.sum(1, keepdim=True))
        wx.div_(wx.sum(1, keepdim=True))
        matrix = (wy[:, None, :, None] * wx[None, :, None, :]).reshape(
            gh * gw, h * w
        )
        matrix = matrix.contiguous().to(self.dtype)
        self._spatial_cache[key] = matrix
        return matrix

    def _pool(self, response, grid, sigma):
        b, h, w, c = response.shape
        matrix = self._pool_matrix(h, w, grid, grid, sigma)
        return torch.matmul(matrix, response.reshape(b, h * w, c).to(self.dtype))

    def _intermediate(self, response, grid):
        pooled = self._pool(response, grid, 0.555)
        return pooled.reshape(response.shape[0], grid, grid, -1)

    def _next_input(self, pooled, reduction):
        x = self._project(pooled, reduction)
        x = self._patches(x, 3)
        return self._normalize(x, 0.002)

    def _basis(self, grid, rank):
        key = (grid, rank)
        if key in self._basis_cache:
            return self._basis_cache[key]

        pos = torch.arange(grid, device=self.device, dtype=torch.float32) + 0.5
        freq = torch.arange(grid, device=self.device, dtype=torch.float32)
        basis = torch.cos((math.pi / grid) * freq[:, None] * pos[None])
        basis.mul_(math.sqrt(2.0 / grid))
        basis[0].mul_(math.sqrt(0.5))
        indices = sorted(
            ((i, j) for i in range(grid) for j in range(grid)),
            key=lambda ij: (ij[0] ** 2 + ij[1] ** 2, sum(ij), ij[0])
        )[:rank]
        vectors = []
        for i, j in indices:
            v = (basis[i, :, None] * basis[j, None, :]).reshape(-1)
            if i == 0 and j == 0:
                v = v * 0.93
            vectors.append(v)
        result = torch.stack(vectors).contiguous()
        self._basis_cache[key] = result
        return result

    def _descriptor(self, response, grid, sigma):
        pooled = self._pool(response, grid, sigma).float()
        pooled.clamp_min_(0).sqrt_()
        return self._normalize(pooled)

    def _fit_fisher(self, samples):
        pca = self._pca(samples, 24, 0.46, 0.08)
        z = self._project(samples, pca).clamp_(-5, 5)
        z2 = z.square()
        count = min(24, len(z))
        means = z[self._randperm(len(z))[:count]].clone()
        global_var = z.var(0, unbiased=False).clamp_min(1e-4)
        var = global_var[None].expand(count, -1).clone()
        weights = torch.full((count,), 1.0 / count, device=self.device)

        for iteration in range(28):
            inv = var.reciprocal()
            bias = weights.log() - 0.5 * (
                var.log() + means.square() * inv
            ).sum(1)
            logits = z @ (means * inv).T - 0.5 * (z2 @ inv.T) + bias
            q = torch.softmax(logits, dim=1)
            masses = q.sum(0).clamp_min_(1e-5)
            means = (q.T @ z) / masses[:, None]
            var = (q.T @ z2) / masses[:, None] - means.square()
            var = torch.maximum(var, 0.045 * global_var[None])
            weights = (masses + 2) / (masses.sum() + 2 * count)

        inv = var.reciprocal()
        bias = weights.log() - 0.5 * (var.log() + means.square() * inv).sum(1)
        return {
            "pca": pca,
            "means": means,
            "var": var,
            "weights": weights,
            "linear": (means * inv).T.contiguous(),
            "quadratic": (-0.5 * inv).T.contiguous(),
            "bias": bias,
            "invstd": var.rsqrt(),
            "inv": inv,
            "scale": weights.rsqrt()[None, None, :, None],
        }

    def _fisher(self, x, model):
        b, h, w, _ = x.shape
        z = self._project(x, model["pca"]).clamp_(-5, 5)
        z = z.reshape(b, h * w, -1)
        z2 = z.square()
        q = torch.softmax(
            z @ model["linear"] + z2 @ model["quadratic"] + model["bias"],
            dim=-1
        )
        matrix = self._pool_matrix(h, w, 3, 3, 0.63).float()
        k = q.shape[2]
        d = z.shape[2]
        weighted = matrix[None, :, :, None] * q[:, None, :, :]
        weighted = weighted.permute(0, 1, 3, 2).reshape(b, 9 * k, h * w)
        mass = weighted.sum(-1).reshape(b, 9, k, 1)
        moments = torch.bmm(
            weighted.to(self.dtype),
            torch.cat((z, z2), dim=2).to(self.dtype)
        ).float().reshape(b, 9, k, 2 * d)
        first, second = moments.split(d, dim=-1)
        mu = model["means"]
        residual = first - mass * mu
        second = (
            second - 2 * mu * first + mass * mu.square()
        ) * model["inv"] - mass
        first = residual * model["invstd"]
        zero = mass - model["weights"][None, None, :, None]
        result = torch.cat((zero, first, second * 0.70710678), -1)
        result.mul_(model["scale"])
        result = result.sign() * result.abs().sqrt()
        return self._normalize(result.reshape(b, 9, -1))

    @staticmethod
    def _cubic(t):
        a = -0.65
        t = t.abs()
        near = ((a + 2) * t - (a + 3)) * t.square() + 1
        far = ((a * t - 5 * a) * t + 8 * a) * t - 4 * a
        return torch.where(t <= 1, near, torch.where(t < 2, far, 0.0))

    def _resample_matrix(self, scale, shift):
        pos = torch.arange(32, device=self.device, dtype=torch.float32)
        source = (pos - 15.5) * scale + 15.5 + shift
        base = source.floor().long()
        offsets = torch.arange(-1, 3, device=self.device)
        indices = base[:, None] + offsets[None]
        weights = self._cubic(source[:, None] - indices.float())
        indices = indices.remainder(62)
        indices = torch.minimum(indices, 62 - indices)
        matrix = torch.zeros((32, 32), device=self.device)
        matrix.scatter_add_(1, indices, weights)
        matrix.div_(matrix.sum(1, keepdim=True))
        return matrix

    def _prepare_views(self):
        if self.cuda:
            views = (
                (1.0, 0.0, 0.0, 0.36),
                (1.0, -2.0, -2.0, 0.075),
                (1.0, -2.0, 2.0, 0.075),
                (1.0, 2.0, -2.0, 0.075),
                (1.0, 2.0, 2.0, 0.075),
                (0.875, 0.0, 0.0, 0.16),
                (0.8125, 0.0, 0.0, 0.08),
                (0.9375, -1.0, 0.0, 0.05),
                (0.9375, 1.0, 0.0, 0.05),
            )
        else:
            views = (
                (1.0, 0.0, 0.0, 0.65),
                (0.875, 0.0, 0.0, 0.35),
            )
        self.view_count = len(views)
        self.view_y = torch.stack([
            self._resample_matrix(scale, sy) for scale, sy, sx, weight in views
        ])
        self.view_x = torch.stack([
            self._resample_matrix(scale, sx).T for scale, sy, sx, weight in views
        ]).contiguous()
        self.view_weights = torch.tensor(
            [v[3] for v in views], device=self.device, dtype=torch.float32
        )
        self.view_weights.div_(self.view_weights.sum())

    def _views(self, images):
        b = images.shape[0]
        x = images.float().mul_(1.0 / 255.0).permute(0, 3, 1, 2)
        x = torch.matmul(self.view_y[None, :, None], x[:, None])
        x = torch.matmul(x, self.view_x[None, :, None])
        x = x.clamp_(0, 1).permute(0, 1, 3, 4, 2)
        x = torch.stack((x, x.flip(3)), dim=1)
        return x.reshape(b * 2 * self.view_count, 32, 32, 3)

    def _aggregate(self, descriptor, grid, rank):
        b = descriptor.shape[0] // self.view_count
        x = descriptor.reshape(
            b, self.view_count, grid * grid, descriptor.shape[-1]
        )
        x = (x * self.view_weights[None, :, None, None]).sum(1)
        x = self._normalize(x)
        basis = self._basis(grid, rank)
        return torch.matmul(basis, x).reshape(b, -1)

    def _learn_stream(self, images, kind, settings):
        sample_count = min(len(images), 2048 if self.cuda else 384)
        ids = self._randperm(len(images))[:sample_count]
        sample_images = images.index_select(0, ids).float().mul_(1.0 / 255.0)
        flip = torch.rand(
            (sample_count, 1, 1, 1), generator=self.rng, device=self.device
        ) < 0.5
        sample_images = torch.where(flip, sample_images.flip(2), sample_images)

        if kind == "gradient":
            grids = (13, 8, 5)
            first_config = (88, 0.40, 0.12, 6.6)
        elif kind == 5:
            grids = (16, 9, 5)
            first_config = (64, 0.49, 0.09, 5.7)
        else:
            grids = (13, 8, 5)
            first_config = (120, 0.47, 0.075, 6.6)

        stream = {
            "kind": kind,
            "grids": grids,
            "layers": [],
            "reductions": [],
            "fisher": None,
            "entries": [],
        }

        batch = 48 if self.cuda else 12
        parts = []
        for start in range(0, sample_count, batch):
            local = self._initial(sample_images[start:start + batch], kind)
            parts.append(self._sample(local, batch * 76))
        samples = torch.cat(parts)
        del parts, local

        dims, power, reg, beta = first_config
        dictionary = self._fit_dictionary(
            samples, dims, settings[0], power, reg, beta, 22
        )
        stream["layers"].append(dictionary)

        if kind in (5, "gradient"):
            stream["fisher"] = self._fit_fisher(samples)
        del samples

        pooled = []
        for start in range(0, sample_count, batch):
            x = self._initial(sample_images[start:start + batch], kind)
            response = self._responses(x, dictionary)
            pooled.append(self._intermediate(response, grids[0]))
        del x, response, sample_images
        pooled = torch.cat(pooled)

        configs = (
            (128, 256, 0.355, 0.26, 7.4, 22),
            (128, 224, 0.315, 0.35, 7.5, 21),
            (112, 192, 0.29, 0.40, 7.2, 20),
        )

        for level, config in enumerate(configs):
            reduced_dims, dims, power, reg, beta, iterations = config
            reduction_samples = self._sample(
                pooled, 65536 if self.cuda else 8192
            )
            reduction = self._pca(reduction_samples, reduced_dims, 0.0, 0.0)
            del reduction_samples
            stream["reductions"].append(reduction)

            parts = []
            for start in range(0, sample_count, batch):
                local = self._next_input(pooled[start:start + batch], reduction)
                parts.append(self._sample(local, batch * 64).to(self.dtype))
            samples = torch.cat(parts)
            del parts, local

            dictionary = self._fit_dictionary(
                samples, dims, settings[level + 1], power, reg, beta, iterations
            )
            stream["layers"].append(dictionary)
            del samples

            if level < 2:
                next_pooled = []
                for start in range(0, sample_count, batch):
                    local = self._next_input(pooled[start:start + batch], reduction)
                    response = self._responses(local, dictionary)
                    next_pooled.append(
                        self._intermediate(response, grids[level + 1])
                    )
                del pooled, local, response
                pooled = torch.cat(next_pooled)
                del next_pooled

        del pooled
        return stream

    def _encode_stream(self, images, stream):
        x = self._initial(images, stream["kind"])
        if stream["fisher"] is not None:
            fisher = self._fisher(x, stream["fisher"])
            yield self._aggregate(fisher, 3, 6)
            del fisher

        descriptor_specs = (
            (4, 10, 0.59),
            (4, 10, 0.59),
            (3, 6, 0.61),
            (2, 4, 0.66),
        )

        for level, dictionary in enumerate(stream["layers"]):
            response = self._responses(x, dictionary)
            del x
            grid, rank, sigma = descriptor_specs[level]
            descriptor = self._descriptor(response, grid, sigma)
            yield self._aggregate(descriptor, grid, rank)
            del descriptor

            if level < 3:
                pooled = self._intermediate(response, stream["grids"][level])
                del response
                x = self._next_input(pooled, stream["reductions"][level])
                del pooled
            else:
                del response

    def _finish_features(self, features):
        count = len(features)
        mean = torch.zeros(features.shape[1], device=self.device)
        for start in range(0, count, 1024):
            mean.add_(features[start:start + 1024].float().sum(0))
        mean.div_(count)
        for start in range(0, count, 512):
            block = features[start:start + 512]
            x = block.float() - mean
            block.copy_(self._normalize(x))
        return mean

    @staticmethod
    def _kernel(similarity, linear, quadratic, cubic):
        similarity.clamp_(-1.0, 1.0)
        kernel = similarity.mul(cubic).add_(quadratic)
        kernel.mul_(similarity).add_(linear)
        kernel.mul_(similarity)
        return kernel

    def _kernel_add(self, gram, entry):
        n = gram.shape[0]
        features = entry["features"]
        weight = entry["weight"]
        linear, quadratic, cubic = entry["kernel"]
        step = 512 if self.cuda else 128

        for start in range(0, n, step):
            end = min(start + step, n)
            rows = features[2 * start:2 * end]
            cols = features[:2 * end]
            similarity = (rows @ cols.T).float()
            kernel = self._kernel(similarity, linear, quadratic, cubic)
            del similarity
            kernel = kernel.reshape(end - start, 2, end, 2)
            pooled = kernel[:, 0, :, 0] + kernel[:, 0, :, 1]
            pooled.add_(kernel[:, 1, :, 0])
            pooled.add_(kernel[:, 1, :, 1])
            gram[start:end, :end].add_(pooled, alpha=0.25 * weight)
            del kernel, pooled

    def _build_stream(self, images, stream, gram, weights):
        n = len(images)
        batch_size = 6 if self.cuda else 4
        entries = []
        kernels = [
            (0.27, 0.48, 0.25),
            (0.30, 0.48, 0.22),
            (0.35, 0.46, 0.19),
            (0.41, 0.43, 0.16),
        ]
        if stream["fisher"] is not None:
            kernels.insert(0, (0.36, 0.44, 0.20))

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = self._views(images[start:end])
            for j, encoded in enumerate(self._encode_stream(batch, stream)):
                if start == 0:
                    features = torch.empty(
                        (2 * n, encoded.shape[-1]),
                        device=self.device, dtype=self.dtype
                    )
                    entries.append({
                        "features": features,
                        "weight": weights[j],
                        "kernel": kernels[j],
                    })
                entries[j]["features"][2 * start:2 * end].copy_(encoded)
            del batch, encoded

        if self.cuda:
            torch.cuda.empty_cache()

        for entry in entries:
            entry["mean"] = self._finish_features(entry["features"])
            self._kernel_add(gram, entry)

        stream["entries"] = entries

    def _solve(self, gram, targets, ridge):
        n = gram.shape[0]
        gram.diagonal().add_(ridge)
        block = 4096 if self.cuda else 2048
        solution = targets.clone()

        for start in range(0, n, block):
            end = min(n, start + block)
            diagonal = gram[start:end, start:end]
            lower = torch.linalg.cholesky(diagonal, upper=False)
            diagonal.copy_(lower)

            y = torch.linalg.solve_triangular(
                lower, solution[start:end], upper=False
            )
            solution[start:end].copy_(y)

            if end < n:
                for row in range(end, n, block):
                    last = min(n, row + block)
                    cross = gram[row:last, start:end]
                    factor = torch.linalg.solve_triangular(
                        lower, cross.T, upper=False
                    ).T.contiguous()
                    cross.copy_(factor)
                    solution[row:last].addmm_(factor, y, alpha=-1.0)
                    del factor

                for row in range(end, n, block):
                    last = min(n, row + block)
                    gram[row:last, end:last].addmm_(
                        gram[row:last, start:end],
                        gram[end:last, start:end].T,
                        beta=1.0, alpha=-1.0
                    )
            del lower, y

        for start in range(((n - 1) // block) * block, -1, -block):
            end = min(n, start + block)
            rhs = solution[start:end]
            if end < n:
                rhs.addmm_(
                    gram[end:, start:end].T, solution[end:], alpha=-1.0
                )
            x = torch.linalg.solve_triangular(
                gram[start:end, start:end].T, rhs, upper=True
            )
            rhs.copy_(x)

        return solution.contiguous()

    def _settings(self, n):
        if not self.cuda:
            return (192, 320, 256, 192)

        free, total = torch.cuda.mem_get_info()
        reserve = max(4 * 1024 ** 3, int(total * 0.10))
        available = free - reserve
        candidates = (
            (1280, 3072, 3072, 2304),
            (1024, 2560, 2304, 1792),
            (896, 2048, 2048, 1536),
            (768, 1792, 1792, 1280),
            (640, 1536, 1536, 1024),
            (512, 1280, 1024, 768),
            (384, 768, 768, 512),
            (256, 512, 512, 384),
        )
        for widths in candidates:
            a, b, c, d = widths
            dims = 3 * (10 * a + 10 * b + 6 * c + 4 * d)
            dims += 2 * 6 * 24 * 49
            bank_bytes = 4 * n * dims
            workspace = int(4.5 * 1024 ** 3)
            if bank_bytes + workspace <= available:
                return widths
        return candidates[-1]

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self._graph = None
        self.models = []
        self._spatial_cache = {}
        self._basis_cache = {}

        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(inverse)
        self.n_train = n
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        labels = torch.as_tensor(inverse, device=self.device, dtype=torch.long)
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, labels[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)

        angles = torch.arange(12, device=self.device, dtype=torch.float32)
        angles.mul_(math.pi / 6)
        self.directions = torch.stack((angles.cos(), angles.sin()), dim=0)
        self._prepare_views()

        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        settings = self._settings(n)

        specifications = (
            (5, (0.052, 0.077, 0.137, 0.102, 0.051)),
            ("gradient", (0.044, 0.066, 0.115, 0.087, 0.044)),
            (9, (0.055, 0.087, 0.059, 0.028)),
        )
        total_weight = sum(sum(weights) for _, weights in specifications)

        for kind, weights in specifications:
            stream = self._learn_stream(images, kind, settings)
            if self.cuda:
                torch.cuda.empty_cache()
            normalized_weights = tuple(w / total_weight for w in weights)
            self._build_stream(images, stream, gram, normalized_weights)
            self.models.append(stream)
            if self.cuda:
                torch.cuda.empty_cache()

        warm_image = images[:1].clone()
        del images, labels
        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False

        diagonal_mean = gram.diagonal().mean().item()
        ridge = diagonal_mean * 0.052 + 0.0005
        self.alpha = self._solve(gram, targets, ridge)
        del gram, targets

        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True

        self._predict_scores(warm_image)
        if self.cuda:
            self._prepare_graph(warm_image)
            torch.cuda.synchronize()
        return self

    def _predict_scores(self, images):
        batch = self._views(images)
        result = torch.zeros(
            (1, len(self.classes)), device=self.device, dtype=torch.float32
        )

        for stream in self.models:
            for entry, encoded in zip(
                stream["entries"], self._encode_stream(batch, stream)
            ):
                x = self._normalize(encoded - entry["mean"]).to(self.dtype)
                similarity = (entry["features"] @ x.T).float()
                kernel = self._kernel(similarity, *entry["kernel"])
                averaged = kernel.reshape(self.n_train, 2, 2).sum(
                    (1, 2)
                ).reshape(1, self.n_train)
                result.addmm_(
                    averaged, self.alpha, alpha=0.25 * entry["weight"]
                )
                del similarity, kernel, averaged, x

        return result + self.prior

    def _prepare_graph(self, warm_image):
        current = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(current)
        self._static_image = warm_image.clone()

        with torch.cuda.stream(stream):
            for _ in range(3):
                self._predict_scores(self._static_image)
        current.wait_stream(stream)
        torch.cuda.synchronize()

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._static_prediction = self._predict_scores(
                self._static_image
            ).argmax(1)
        current.wait_stream(stream)
        self._graph.replay()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        images = torch.as_tensor(
            np.ascontiguousarray(X), device=self.device, dtype=torch.uint8
        )
        predictions = torch.empty(
            len(images), device=self.device, dtype=torch.long
        )

        if self._graph is not None:
            for i in range(len(images)):
                self._static_image.copy_(images[i:i + 1])
                self._graph.replay()
                predictions[i:i + 1].copy_(self._static_prediction)
        else:
            for i in range(len(images)):
                scores = self._predict_scores(images[i:i + 1])
                predictions[i:i + 1].copy_(scores.argmax(1))

        return self.classes[predictions.cpu().numpy()]
