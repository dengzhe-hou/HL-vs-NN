import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        self.dtype = torch.float16 if self.cuda else torch.float32
        self.models = []
        self.spatial_cache = {}
        self.graph = None

    def _randperm(self, n):
        return torch.randperm(n, device=self.device, generator=self.rng)

    @staticmethod
    def _normalize(x, eps=1e-8):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)

    def _sample(self, x, count):
        x = x.reshape(-1, x.shape[-1])
        if x.shape[0] <= count:
            return x.float()
        ids = torch.randint(
            x.shape[0], (count,), device=self.device, generator=self.rng
        )
        return x.index_select(0, ids).float()

    def _pca(self, x, dims, power, regularization):
        x = x.reshape(-1, x.shape[-1]).float()
        mean = x.mean(0)
        d = x.shape[1]
        cov = torch.zeros((d, d), device=self.device, dtype=torch.float64)
        for start in range(0, x.shape[0], 8192):
            z = (x[start:start + 8192] - mean).double()
            cov.addmm_(z.T, z)
        cov.div_(max(1, x.shape[0] - 1))
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0).clamp_min_(0).float()
        dims = min(dims, d)
        vectors = vectors[:, -dims:].flip(1).float()
        floor = values.mean().clamp_min(1e-9) * regularization
        scales = (values[:dims] + floor + 1e-10).pow(-power)
        return mean, (vectors * scales).contiguous()

    @staticmethod
    def _project(x, pca):
        return (x.float() - pca[0]) @ pca[1]

    def _kmeans(self, x, count, iterations):
        x = self._normalize(x.float())
        n = x.shape[0]
        count = min(count, n)
        centers = x.index_select(0, self._randperm(n)[:count]).clone()
        xh = x.to(self.dtype)
        ones = torch.ones(n, device=self.device)
        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            sizes = torch.zeros(count, device=self.device)
            ct = centers.T.contiguous().to(self.dtype)
            for start in range(0, n, 8192):
                end = min(start + 8192, n)
                labels = (xh[start:end] @ ct).argmax(1)
                sums.index_add_(0, labels, x[start:end])
                sizes.index_add_(0, labels, ones[start:end])
            replacement = x.index_select(
                0, torch.randint(n, (count,), device=self.device, generator=self.rng)
            )
            centers = torch.where(
                (sizes > 0.5)[:, None], self._normalize(sums), replacement
            )
        return centers.T.contiguous().to(self.dtype)

    def _fit_dictionary(self, samples, dims, count, power, reg, beta):
        pca = self._pca(samples, dims, power, reg)
        x = self._project(samples, pca)
        centers = self._kmeans(x, count, 21)
        return pca, centers, beta

    def _responses(self, x, dictionary):
        pca, centers, beta = dictionary
        shape = x.shape[:-1]
        x = self._normalize(self._project(x, pca))
        x = x.reshape(-1, x.shape[-1]).to(self.dtype)
        out = x @ centers
        out.sub_(0.48).mul_(beta).exp_()
        norm = torch.linalg.vector_norm(
            out, dim=1, keepdim=True, dtype=torch.float32
        )
        out.div_(norm.clamp_min_(1e-6).to(self.dtype))
        return out.reshape(*shape, -1)

    @staticmethod
    def _patches(x, size, stride=1):
        b, h, w, c = x.shape
        p = x.unfold(1, size, stride).unfold(2, size, stride)
        return p.permute(0, 1, 2, 4, 5, 3).reshape(
            b,
            (h - size) // stride + 1,
            (w - size) // stride + 1,
            size * size * c
        )

    def _raw(self, images, size):
        x = self._patches(images, size)
        shape = x.shape
        x = x.reshape(*shape[:-1], size * size, 3)
        mean = x.mean(-2, keepdim=True)
        x = x - mean
        contrast = x.square().mean((-1, -2), keepdim=True)
        x.mul_(torch.rsqrt(contrast + 0.032 ** 2))
        x.add_((mean - 0.48) * 0.76)
        return x.reshape(shape)

    def _gradient(self, images):
        gray = (
            images[..., 0] * 0.299
            + images[..., 1] * 0.587
            + images[..., 2] * 0.114
        )
        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
        dy[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]

        mag = (dx.square() + dy.square() + 1e-10).sqrt()
        unit = torch.stack((dx, dy), dim=-1) / mag[..., None]
        orient = (unit @ self.directions).clamp_min_(0).pow_(7)
        orient.mul_(mag[..., None])
        unsigned = orient[..., :6] + orient[..., 6:]
        features = torch.cat((orient * 0.72, unsigned), dim=-1)

        b = images.shape[0]
        features = features.reshape(b, 16, 2, 16, 2, 18).mean((2, 4))
        features.add_(0.00015).sqrt_()
        color = images.reshape(b, 16, 2, 16, 2, 3).mean((2, 4))
        color = (color - 0.48) * 0.28
        features = torch.cat((features, color), dim=-1)
        x = self._patches(features, 3)
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.002)

    def _initial(self, images, kind):
        if kind == "gradient":
            return self._gradient(images)
        return self._raw(images, kind)

    def _pool_matrix(self, h, w, grid, sigma):
        key = ("pool", h, w, grid, sigma)
        if key not in self.spatial_cache:
            yy = torch.arange(h, device=self.device, dtype=torch.float32) + 0.5
            xx = torch.arange(w, device=self.device, dtype=torch.float32) + 0.5
            centers = (
                torch.arange(grid, device=self.device, dtype=torch.float32) + 0.5
            )
            cy = centers * (h / grid)
            cx = centers * (w / grid)
            wy = ((yy[None] - cy[:, None]) / (sigma * h / grid)).square()
            wx = ((xx[None] - cx[:, None]) / (sigma * w / grid)).square()
            wy = (-0.5 * wy).exp()
            wx = (-0.5 * wx).exp()
            wy.div_(wy.sum(1, keepdim=True))
            wx.div_(wx.sum(1, keepdim=True))
            matrix = (
                wy[:, None, :, None] * wx[None, :, None, :]
            ).reshape(grid * grid, h * w)
            self.spatial_cache[key] = matrix.contiguous().to(self.dtype)
        return self.spatial_cache[key]

    def _spatial_basis(self, grid):
        key = ("basis", grid)
        if key not in self.spatial_cache:
            x = torch.arange(grid, device=self.device, dtype=torch.float32)
            f = torch.arange(grid, device=self.device, dtype=torch.float32)
            cosines = torch.cos(
                (math.pi / grid) * f[:, None] * (x[None] + 0.5)
            ) * math.sqrt(2.0 / grid)
            cosines[0].mul_(1.0 / math.sqrt(2.0))
            rows = []
            for total in range(grid):
                for fy in range(total + 1):
                    fx = total - fy
                    row = cosines[fy, :, None] * cosines[fx, None, :]
                    rows.append(row.reshape(-1))
            self.spatial_cache[key] = torch.stack(rows).contiguous()
        return self.spatial_cache[key]

    def _pool(self, x, grid, sigma):
        b, h, w, c = x.shape
        matrix = self._pool_matrix(h, w, grid, sigma)
        return torch.matmul(
            matrix, x.reshape(b, h * w, c).to(self.dtype)
        )

    def _intermediate(self, response, grid):
        pooled = self._pool(response, grid, 0.53)
        return pooled.reshape(response.shape[0], grid, grid, -1)

    def _next_from_pool(self, pooled, reduction):
        x = self._project(pooled, reduction)
        x = self._patches(x, 3)
        return self._normalize(x, 0.0015)

    def _next_input(self, response, reduction, grid):
        return self._next_from_pool(
            self._intermediate(response, grid), reduction
        )

    def _descriptor(self, response, grid):
        x = self._pool(response, grid, 0.55).float()
        x.clamp_min_(0).sqrt_()
        x = self._normalize(x)
        x = torch.matmul(self._spatial_basis(grid), x)
        return x.flatten(1)

    def _fit_fisher(self, samples, dims, components):
        pca = self._pca(samples, dims, 0.47, 0.095)
        z = self._project(samples, pca).clamp_(-5, 5)
        count = min(components, z.shape[0])
        means = z.index_select(
            0, self._randperm(z.shape[0])[:count]
        ).clone()
        global_var = z.var(0, unbiased=False).clamp_min_(1e-4)
        var = global_var[None].expand(count, -1).clone()
        weights = torch.full(
            (count,), 1.0 / count, device=self.device
        )
        z2 = z.square()
        for _ in range(26):
            inv = var.reciprocal()
            bias = weights.log() - 0.5 * (
                var.log() + means.square() * inv
            ).sum(1)
            logits = z @ (means * inv).T - 0.5 * (z2 @ inv.T)
            logits.add_(bias)
            q = torch.softmax(logits, dim=1)
            masses = q.sum(0).clamp_min_(1e-5)
            means = (q.T @ z) / masses[:, None]
            var = (q.T @ z2) / masses[:, None] - means.square()
            var = torch.maximum(var, 0.055 * global_var[None])
            weights = (masses + 3.0) / (masses.sum() + 3.0 * count)

        inv = var.reciprocal()
        bias = weights.log() - 0.5 * (
            var.log() + means.square() * inv
        ).sum(1)
        return {
            "pca": pca,
            "means": means,
            "var": var,
            "weights": weights,
            "scale": weights.rsqrt()[None, None, :, None],
            "linear": (means * inv).T.contiguous(),
            "quadratic": (-0.5 * inv).T.contiguous(),
            "bias": bias
        }

    def _fisher(self, x, model):
        b, h, w, _ = x.shape
        z = self._project(x, model["pca"]).clamp_(-5, 5)
        z = z.reshape(b, h * w, -1)
        z2 = z.square()
        logits = z @ model["linear"]
        logits.add_(z2 @ model["quadratic"])
        logits.add_(model["bias"])
        q = torch.softmax(logits, dim=-1)
        matrix = self._pool_matrix(h, w, 3, 0.60).float()
        g = matrix.shape[0]
        k = q.shape[2]
        d = z.shape[2]
        weighted = matrix[None, :, None, :] * q.transpose(1, 2)[:, None]
        weighted = weighted.reshape(b, g * k, h * w)
        mass = weighted.sum(-1).reshape(b, g, k, 1)
        moments = torch.bmm(
            weighted.to(self.dtype),
            torch.cat((z, z2), dim=2).to(self.dtype)
        ).float().reshape(b, g, k, 2 * d)
        first, second = moments.split(d, dim=-1)
        mu = model["means"]
        var = model["var"]
        second = (second - 2.0 * mu * first + mass * mu.square()) / var - mass
        first = (first - mass * mu) * torch.rsqrt(var)
        zero = mass - model["weights"][None, None, :, None]
        result = torch.cat(
            (zero, first, second * 0.70710678), dim=-1
        ) * model["scale"]
        result = result.sign() * result.abs().sqrt()
        result = self._normalize(result.flatten(2))
        result = torch.matmul(self._spatial_basis(3), result)
        return result.flatten(1)

    def _prepare_views(self):
        coords = torch.arange(32, device=self.device, dtype=torch.long)
        indices = []
        for sy, sx in ((0, 0), (-2, -1), (2, 1), (-1, 2), (1, -2)):
            y = (coords + sy).abs()
            x = (coords + sx).abs()
            y = torch.minimum(y, 62 - y)
            x = torch.minimum(x, 62 - x)
            indices.append((y[:, None] * 32 + x[None, :]).reshape(-1))
        self.view_indices = torch.cat(indices)
        pos = (
            torch.arange(32, device=self.device, dtype=torch.float32) + 0.5
        ) * (28.0 / 32.0) + 1.5
        src = torch.arange(32, device=self.device, dtype=torch.float32)
        self.zoom_matrix = (
            1.0 - (pos[:, None] - src[None]).abs()
        ).clamp_min_(0).contiguous()
        self.view_weights = torch.tensor(
            [0.34, 0.115, 0.115, 0.115, 0.115, 0.20],
            device=self.device, dtype=torch.float32
        ).reshape(1, 6, 1, 1)

    def _views(self, images):
        b = images.shape[0]
        x = images.float().mul_(1.0 / 255.0)
        shifted = x.reshape(b, 1024, 3).index_select(1, self.view_indices)
        shifted = shifted.reshape(b, 5, 32, 32, 3)
        zoom = x.permute(0, 3, 1, 2)
        zoom = torch.matmul(self.zoom_matrix, zoom)
        zoom = torch.matmul(zoom, self.zoom_matrix.T)
        zoom = zoom.permute(0, 2, 3, 1)
        views = torch.cat((shifted, zoom[:, None]), dim=1)
        views = torch.stack((views, views.flip(3)), dim=2)
        return views.reshape(b * 12, 32, 32, 3)

    def _combine_views(self, encoded):
        x = encoded.reshape(-1, 6, 2, encoded.shape[-1])
        x = (x * self.view_weights).sum(1)
        return x.flatten(0, 1)

    def _learn_stream(self, images, kind, settings):
        sample_count = min(len(images), 1792 if self.cuda else 256)
        ids = self._randperm(len(images))[:sample_count]
        sample_images = images.index_select(0, ids).float().mul_(1.0 / 255.0)
        flip = torch.rand(
            (sample_count, 1, 1, 1),
            generator=self.rng, device=self.device
        ) < 0.5
        sample_images = torch.where(flip, sample_images.flip(2), sample_images)

        if kind == "gradient":
            dims, power, reg, beta = 96, 0.40, 0.13, 6.8
            grids = (13, 7)
        elif kind == 5:
            dims, power, reg, beta = 72, 0.49, 0.085, 5.8
            grids = (15, 8)
        else:
            dims, power, reg, beta = 128, 0.47, 0.08, 6.7
            grids = (13, 7)

        stream = {
            "kind": kind,
            "grids": grids,
            "layers": [],
            "reductions": [],
            "raw_fisher": None,
            "middle_fisher": None,
            "entries": []
        }

        parts = []
        for start in range(0, sample_count, 48):
            local = self._initial(sample_images[start:start + 48], kind)
            parts.append(self._sample(local, 3584))
        samples = torch.cat(parts)
        del parts, local
        dictionary = self._fit_dictionary(
            samples, dims, settings[0], power, reg, beta
        )
        stream["layers"].append(dictionary)
        if kind in (5, "gradient"):
            stream["raw_fisher"] = self._fit_fisher(samples, 24, 24)
        del samples

        pooled_parts = []
        for start in range(0, sample_count, 48):
            local = self._initial(sample_images[start:start + 48], kind)
            response = self._responses(local, dictionary)
            pooled_parts.append(self._intermediate(response, grids[0]))
            del local, response
        pooled = torch.cat(pooled_parts)
        del pooled_parts

        reduction = self._pca(
            self._sample(pooled, 90000), 128, 0.065, 0.18
        )
        stream["reductions"].append(reduction)

        parts = []
        for start in range(0, sample_count, 64):
            local = self._next_from_pool(pooled[start:start + 64], reduction)
            parts.append(self._sample(local, 4608))
        samples = torch.cat(parts)
        del parts, local

        dictionary2 = self._fit_dictionary(
            samples, 256, settings[1], 0.355, 0.26, 7.4
        )
        stream["layers"].append(dictionary2)
        stream["middle_fisher"] = self._fit_fisher(samples, 24, 16)
        del samples

        pooled_parts = []
        for start in range(0, sample_count, 48):
            local = self._next_from_pool(pooled[start:start + 48], reduction)
            response = self._responses(local, dictionary2)
            pooled_parts.append(self._intermediate(response, grids[1]))
            del local, response
        del pooled
        pooled = torch.cat(pooled_parts)
        del pooled_parts

        reduction2 = self._pca(
            self._sample(pooled, 68000), 128, 0.055, 0.22
        )
        stream["reductions"].append(reduction2)
        parts = []
        for start in range(0, sample_count, 64):
            local = self._next_from_pool(pooled[start:start + 64], reduction2)
            parts.append(self._sample(local, 2304))
        samples = torch.cat(parts)
        del parts, local, pooled
        dictionary3 = self._fit_dictionary(
            samples, 224, settings[2], 0.31, 0.37, 7.0
        )
        stream["layers"].append(dictionary3)
        return stream

    def _encode_stream(self, images, stream):
        x = self._initial(images, stream["kind"])
        if stream["raw_fisher"] is not None:
            yield self._combine_views(self._fisher(x, stream["raw_fisher"]))

        response = self._responses(x, stream["layers"][0])
        del x
        yield self._combine_views(self._descriptor(response, 4))

        x = self._next_input(
            response, stream["reductions"][0], stream["grids"][0]
        )
        del response
        yield self._combine_views(self._fisher(x, stream["middle_fisher"]))

        response = self._responses(x, stream["layers"][1])
        del x
        yield self._combine_views(self._descriptor(response, 4))

        x = self._next_input(
            response, stream["reductions"][1], stream["grids"][1]
        )
        del response
        response = self._responses(x, stream["layers"][2])
        del x
        yield self._combine_views(self._descriptor(response, 3))

    def _finish_features(self, features):
        count, dims = features.shape
        mean = torch.zeros(dims, device=self.device)
        for start in range(0, count, 1024):
            mean.add_(features[start:start + 1024].float().sum(0))
        mean.div_(count)
        for start in range(0, count, 1024):
            block = features[start:start + 1024]
            x = block.float() - mean
            block.copy_(self._normalize(x))
        return mean

    def _build_stream(self, images, stream):
        n = len(images)
        batch_size = 12 if self.cuda else 2
        if stream["kind"] == 5:
            groups = (0, 1, 0, 2, 3)
            weights = (0.77, 1.08, 0.82, 1.12, 1.04)
        elif stream["kind"] == "gradient":
            groups = (0, 1, 0, 2, 3)
            weights = (0.75, 1.02, 0.80, 1.00, 1.00)
        else:
            groups = (1, 0, 2, 3)
            weights = (0.90, 0.70, 0.88, 0.96)

        entries = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = self._views(images[start:end])
            for j, encoded in enumerate(self._encode_stream(batch, stream)):
                if start == 0:
                    entries.append({
                        "features": torch.empty(
                            (2 * n, encoded.shape[-1]),
                            device=self.device, dtype=self.dtype
                        ),
                        "group": groups[j],
                        "base_weight": weights[j]
                    })
                entries[j]["features"][2 * start:2 * end].copy_(encoded)
            del batch, encoded

        for entry in entries:
            entry["mean"] = self._finish_features(entry["features"])
        stream["entries"] = entries

    @staticmethod
    def _flip_average(kernel, rows, columns):
        kernel = kernel.reshape(rows, 2, columns, 2)
        pooled = kernel[:, 0, :, 0] + kernel[:, 0, :, 1]
        pooled.add_(kernel[:, 1, :, 0])
        pooled.add_(kernel[:, 1, :, 1])
        pooled.mul_(0.25)
        return pooled

    @staticmethod
    def _nonlinear(similarity):
        return similarity.square() * (0.70 + 0.30 * similarity)

    def _entries(self):
        return [
            entry
            for stream in self.models
            for entry in stream["entries"]
        ]

    def _calibrate(self, targets):
        entries = self._entries()
        group_sums = [0.0] * 4
        for entry in entries:
            group_sums[entry["group"]] += entry["base_weight"]
        for entry in entries:
            entry["relative_weight"] = (
                entry["base_weight"] / group_sums[entry["group"]]
            )

        default = ((0.18, 0.24, 0.38, 0.20), 0.32, 0.045)
        if self.n_train < 1500 or not self.cuda:
            return default

        nt = min(8192, int(self.n_train * 0.72))
        nv = min(3072, self.n_train - nt)
        m = nt + nv
        pieces = torch.zeros(
            (4, 2, m, nt), device=self.device, dtype=torch.float32
        )
        for entry in entries:
            features = entry["features"]
            group = entry["group"]
            weight = entry["relative_weight"]
            ft = features[:2 * nt].T
            for start in range(0, m, 512):
                end = min(m, start + 512)
                similarity = (
                    features[2 * start:2 * end] @ ft
                ).float().clamp_(-1, 1)
                linear = self._flip_average(similarity, end - start, nt)
                pieces[group, 0, start:end].add_(linear, alpha=weight)
                del linear
                nonlinear = self._nonlinear(similarity)
                pooled = self._flip_average(nonlinear, end - start, nt)
                pieces[group, 1, start:end].add_(pooled, alpha=weight)
                del similarity, nonlinear, pooled

        mixtures = (
            (0.18, 0.24, 0.38, 0.20),
            (0.12, 0.18, 0.44, 0.26),
            (0.24, 0.28, 0.32, 0.16),
            (0.12, 0.28, 0.42, 0.18),
            (0.16, 0.15, 0.39, 0.30),
            (0.28, 0.16, 0.38, 0.18)
        )
        train_mean = targets[:nt].mean(0)
        yt = targets[:nt] - train_mean
        yv = targets[nt:m] - train_mean
        yv_norm = yv.square().sum().sqrt().clamp_min_(1e-8)
        best_score = -float("inf")
        best = default

        for mixture in mixtures:
            linear = torch.zeros((m, nt), device=self.device)
            nonlinear = torch.zeros_like(linear)
            for group, weight in enumerate(mixture):
                linear.add_(pieces[group, 0], alpha=weight)
                nonlinear.add_(pieces[group, 1], alpha=weight)
            for fraction in (0.16, 0.34, 0.58, 0.80):
                kernel = nonlinear * (1.0 - fraction)
                kernel.add_(linear, alpha=fraction)
                diagonal = kernel[:nt].diagonal().mean()
                for ridge in (0.025, 0.10):
                    train = kernel[:nt].clone()
                    train.diagonal().add_(diagonal * ridge + 0.0005)
                    lower = torch.linalg.cholesky(train)
                    alpha = torch.cholesky_solve(yt, lower)
                    prediction = kernel[nt:] @ alpha
                    prediction.sub_(prediction.mean(0))
                    score = (
                        (prediction * yv).sum()
                        / (prediction.square().sum().sqrt().clamp_min_(1e-8) * yv_norm)
                    ).item()
                    if score > best_score:
                        best_score = score
                        best = (mixture, fraction, ridge)
                    del train, lower, alpha, prediction
                del kernel
            del linear, nonlinear
        del pieces
        return best

    def _kernel_add(self, gram, entry):
        features = entry["features"]
        weight = entry["weight"]
        n = self.n_train
        fraction = self.linear_fraction
        step = 512 if self.cuda else 128
        for start in range(0, n, step):
            end = min(n, start + step)
            rows = features[2 * start:2 * end]
            similarity = (rows @ features[:2 * end].T).float()
            similarity.clamp_(-1, 1)
            kernel = self._nonlinear(similarity)
            kernel.mul_(1.0 - fraction)
            kernel.add_(similarity, alpha=fraction)
            pooled = self._flip_average(kernel, end - start, end)
            gram[start:end, :end].add_(pooled, alpha=weight)
            del similarity, kernel, pooled

    def _solve(self, gram, targets):
        n = gram.shape[0]
        block = 8192 if self.cuda else 2048
        if n <= block:
            lower = torch.linalg.cholesky(gram)
            return torch.cholesky_solve(targets, lower)

        y = targets.clone()
        for start in range(0, n, block):
            end = min(start + block, n)
            a = gram[start:end, start:end]
            lower = torch.linalg.cholesky(a)
            a.copy_(lower)
            rhs = torch.linalg.solve_triangular(
                lower, y[start:end], upper=False
            )
            y[start:end].copy_(rhs)
            for i in range(end, n, block):
                ie = min(i + block, n)
                cross = torch.linalg.solve_triangular(
                    lower, gram[i:ie, start:end].T.contiguous(), upper=False
                ).T
                gram[i:ie, start:end].copy_(cross)
                y[i:ie].addmm_(cross, rhs, alpha=-1.0)
                del cross
            del lower, rhs
            for i in range(end, n, block):
                ie = min(i + block, n)
                li = gram[i:ie, start:end]
                for j in range(end, i + 1, block):
                    je = min(j + block, n)
                    lj = gram[j:je, start:end]
                    gram[i:ie, j:je].addmm_(li, lj.T, alpha=-1.0)

        for start in reversed(range(0, n, block)):
            end = min(start + block, n)
            lower = gram[start:end, start:end]
            rhs = y[start:end]
            if end < n:
                rhs.addmm_(gram[end:, start:end].T, y[end:], alpha=-1.0)
            result = torch.linalg.solve_triangular(
                lower.T, rhs, upper=True
            )
            rhs.copy_(result)
        return y

    def _settings(self, n):
        if not self.cuda:
            return (192, 320, 224)
        free, total = torch.cuda.mem_get_info()
        reserve = max(4 * 1024 ** 3, int(total * 0.10))
        usable = free - reserve
        candidates = (
            (896, 2048, 1792),
            (768, 1792, 1536),
            (704, 1536, 1280),
            (640, 1280, 1024),
            (512, 1024, 768),
            (384, 768, 512),
            (256, 512, 384)
        )
        for settings in candidates:
            a, b, c = settings
            dims = 3 * (10 * a + 10 * b + 6 * c)
            dims += 2 * (6 * 24 * 49) + 3 * (6 * 16 * 49)
            feature_bytes = 4 * n * dims
            scratch = 4 * n * n + 3.8 * 1024 ** 3
            if feature_bytes + scratch < usable:
                return settings
        return candidates[-1]

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.graph = None
        self.models = []
        self.spatial_cache = {}
        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.n_train = n = len(inverse)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        labels = torch.as_tensor(inverse, device=self.device, dtype=torch.long)
        permutation = self._randperm(n)
        images = images.index_select(0, permutation)
        labels = labels.index_select(0, permutation)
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
        settings = self._settings(n)

        for kind in (5, "gradient", 8):
            stream = self._learn_stream(images, kind, settings)
            if self.cuda:
                torch.cuda.empty_cache()
            self._build_stream(images, stream)
            self.models.append(stream)
            if self.cuda:
                torch.cuda.empty_cache()

        warmup = images[:1].clone()
        del images
        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False

        mixture, self.linear_fraction, ridge_ratio = self._calibrate(targets)
        for entry in self._entries():
            entry["weight"] = (
                mixture[entry["group"]] * entry["relative_weight"]
            )

        if self.cuda:
            torch.cuda.empty_cache()
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        for entry in self._entries():
            self._kernel_add(gram, entry)

        ridge = gram.diagonal().mean() * ridge_ratio + 0.0005
        gram.diagonal().add_(ridge)
        self.alpha = self._solve(gram, targets).contiguous()
        del gram, targets

        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True
            self._capture_prediction(warmup)
        else:
            self._predict_scores(warmup)
        return self

    def _predict_scores(self, images):
        b = images.shape[0]
        views = self._views(images)
        scores = torch.zeros(
            (b, len(self.classes)), device=self.device, dtype=torch.float32
        )
        fraction = self.linear_fraction
        for stream in self.models:
            for entry, encoded in zip(
                stream["entries"], self._encode_stream(views, stream)
            ):
                x = self._normalize(encoded - entry["mean"]).to(self.dtype)
                similarity = (x @ entry["features"].T).float()
                similarity.clamp_(-1, 1)
                kernel = self._nonlinear(similarity)
                kernel.mul_(1.0 - fraction)
                kernel.add_(similarity, alpha=fraction)
                averaged = self._flip_average(kernel, b, self.n_train)
                scores.addmm_(averaged, self.alpha, alpha=entry["weight"])
                del similarity, kernel, averaged
        return scores + self.prior

    def _capture_prediction(self, example):
        self.static_input = example.clone()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._predict_scores(self.static_input).argmax(1)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.static_prediction = self._predict_scores(
                self.static_input
            ).argmax(1)
        self.graph = graph
        self.graph.replay()
        torch.cuda.synchronize()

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
        if self.graph is not None:
            if len(images) == 1:
                self.static_input.copy_(images)
                self.graph.replay()
                return self.classes[self.static_prediction.cpu().numpy()]
            predictions = torch.empty(
                len(images), device=self.device, dtype=torch.long
            )
            for i in range(len(images)):
                self.static_input.copy_(images[i:i + 1])
                self.graph.replay()
                predictions[i:i + 1].copy_(self.static_prediction)
        else:
            predictions = torch.cat([
                self._predict_scores(images[i:i + 1]).argmax(1)
                for i in range(len(images))
            ])
        return self.classes[predictions.cpu().numpy()]
