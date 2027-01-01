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
        self._view_cache = {}
        self._graph = None

    def _randperm(self, n):
        return torch.randperm(n, device=self.device, generator=self.rng)

    @staticmethod
    def _normalize(x, eps=1e-7):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)

    def _sample(self, x, count):
        x = x.reshape(-1, x.shape[-1])
        if x.shape[0] <= count:
            return x.float()
        ids = torch.randint(
            x.shape[0], (count,), generator=self.rng, device=self.device
        )
        return x.index_select(0, ids).float()

    def _pca(self, x, dims, power, regularization):
        x = x.float()
        mean = x.mean(0)
        x = x - mean
        cov = (x.T @ x) / max(1, len(x) - 1)
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0).clamp_min_(0)
        vectors = vectors.flip(1)
        dims = min(dims, vectors.shape[1])
        floor = values.mean().clamp_min(1e-8) * regularization
        scale = (values[:dims] + floor + 1e-10).pow(-power)
        return mean, (vectors[:, :dims] * scale).contiguous()

    @staticmethod
    def _project(x, pca):
        return (x.float() - pca[0]) @ pca[1]

    def _kmeans(self, x, count, iterations):
        x = self._normalize(x.float())
        count = min(count, len(x))
        centers = x[self._randperm(len(x))[:count]].clone()
        xh = x.to(self.dtype)
        for iteration in range(iterations):
            sums = torch.zeros_like(centers)
            sizes = torch.zeros(count, device=self.device)
            ct = centers.T.contiguous().to(self.dtype)
            for start in range(0, len(x), 8192):
                stop = start + 8192
                labels = (xh[start:stop] @ ct).argmax(1)
                sums.index_add_(0, labels, x[start:stop])
                sizes.index_add_(
                    0, labels, torch.ones_like(labels, dtype=torch.float32)
                )
            replacements = x[torch.randint(
                len(x), (count,), device=self.device, generator=self.rng
            )]
            centers = torch.where(
                (sizes < 0.5)[:, None], replacements, self._normalize(sums)
            )
        return centers.T.contiguous().to(self.dtype)

    def _fit_dictionary(self, samples, dims, count, power, reg, beta):
        pca = self._pca(samples, dims, power, reg)
        x = self._normalize(self._project(samples, pca))
        return {
            "pca": pca,
            "centers": self._kmeans(x, count, 20),
            "beta": beta,
        }

    def _responses(self, x, dictionary):
        shape = x.shape[:-1]
        x = self._normalize(self._project(x, dictionary["pca"]))
        x = x.reshape(-1, x.shape[-1]).to(self.dtype)
        out = x @ dictionary["centers"]
        out.sub_(0.5).mul_(dictionary["beta"]).exp_()
        norm = torch.linalg.vector_norm(
            out, dim=1, keepdim=True, dtype=torch.float32
        )
        out.div_(norm.clamp_min_(1e-7).to(self.dtype))
        return out.reshape(*shape, -1)

    @staticmethod
    def _patches(x, size, stride=1):
        b, h, w, c = x.shape
        p = x.unfold(1, size, stride).unfold(2, size, stride)
        return p.permute(0, 1, 2, 4, 5, 3).reshape(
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
        eps = 0.026 if size == 3 else 0.035
        x = x * torch.rsqrt(contrast + eps ** 2)
        color = (mean - 0.48) * (0.48 if size == 3 else 0.65)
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
        unit = torch.stack((dx, dy), dim=-1) / mag[..., None]
        orient = (unit @ self.directions).clamp_min_(0).pow_(6)
        orient = orient * mag[..., None]
        unsigned = orient[..., :6] + orient[..., 6:]
        features = torch.cat((orient * 0.75, unsigned), dim=-1)
        b = images.shape[0]
        features = features.reshape(b, 16, 2, 16, 2, -1).mean((2, 4))
        features = (features + 0.0002).sqrt()
        color = images.reshape(b, 16, 2, 16, 2, 3).mean((2, 4))
        features = torch.cat((features, (color - 0.48) * 0.24), dim=-1)
        x = self._patches(features, 3)
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.0025)

    def _initial(self, images, kind):
        if kind == "gradient":
            return self._gradient(images)
        return self._raw(images, kind)

    def _pool_matrix(self, h, w, grid, sigma):
        key = (h, w, grid, sigma)
        if key not in self._spatial_cache:
            yy = torch.arange(h, device=self.device, dtype=torch.float32) + 0.5
            xx = torch.arange(w, device=self.device, dtype=torch.float32) + 0.5
            centers = torch.arange(
                grid, device=self.device, dtype=torch.float32
            ) + 0.5
            cy = centers * (h / grid)
            cx = centers * (w / grid)
            wy = ((yy[None] - cy[:, None]) / (sigma * h / grid)).square()
            wx = ((xx[None] - cx[:, None]) / (sigma * w / grid)).square()
            wy = (-0.5 * wy).exp()
            wx = (-0.5 * wx).exp()
            wy = wy / wy.sum(1, keepdim=True)
            wx = wx / wx.sum(1, keepdim=True)
            matrix = (wy[:, None, :, None] * wx[None, :, None, :]).reshape(
                grid * grid, h * w
            )
            self._spatial_cache[key] = matrix.contiguous().to(self.dtype)
        return self._spatial_cache[key]

    def _pool(self, x, grid, sigma):
        b, h, w, c = x.shape
        matrix = self._pool_matrix(h, w, grid, sigma)
        return torch.matmul(matrix, x.reshape(b, h * w, c).to(self.dtype))

    def _intermediate(self, x, grid, sigma):
        return self._pool(x, grid, sigma).reshape(len(x), grid, grid, -1)

    def _next_input(self, x, reduction, grid, sigma):
        x = self._intermediate(x, grid, sigma)
        x = self._project(x, reduction)
        x = self._patches(x, 3)
        return self._normalize(x, 0.002)

    def _fit_fisher(self, samples, count, dims):
        pca = self._pca(samples, dims, 0.46, 0.08)
        z = self._project(samples, pca).clamp_(-5, 5)
        count = min(count, len(z))
        means = z[self._randperm(len(z))[:count]].clone()
        global_var = z.var(0, unbiased=False).clamp_min(1e-4)
        var = global_var[None].expand(count, -1).clone()
        weights = torch.full((count,), 1.0 / count, device=self.device)
        z2 = z.square()
        for iteration in range(26):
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
            "inv_std": torch.rsqrt(var),
            "weights": weights,
            "scale": weights.rsqrt()[None, None, :, None],
            "linear": (means * inv).T.contiguous(),
            "quadratic": (-0.5 * inv).T.contiguous(),
            "bias": bias,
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
        matrix = self._pool_matrix(h, w, 3, 0.65).float()
        k = q.shape[2]
        d = z.shape[2]
        weighted = matrix[None, :, :, None] * q[:, None, :, :]
        weighted = weighted.permute(0, 1, 3, 2).reshape(b, 9 * k, h * w)
        mass = weighted.sum(-1).reshape(b, 9, k, 1)
        moments = torch.bmm(
            weighted.to(self.dtype), torch.cat((z, z2), dim=2).to(self.dtype)
        ).float().reshape(b, 9, k, 2 * d)
        first, second = moments.split(d, dim=-1)
        mu = model["means"]
        var = model["var"]
        residual = first - mass * mu
        second = (second - 2 * mu * first + mass * mu.square()) / var - mass
        first = residual * model["inv_std"]
        zero = mass - model["weights"][None, None, :, None]
        result = torch.cat((zero, first, second * 0.70710678), dim=-1)
        result = result * model["scale"]
        result = result.sign() * result.abs().sqrt()
        return self._normalize(result.reshape(b, 9, -1)).flatten(1)

    def _descriptor(self, response, grid, sigma, power):
        pooled = self._pool(response, grid, sigma).float().clamp_min_(0)
        if power == 0.5:
            pooled.sqrt_()
        else:
            pooled.pow_(power)
        return self._normalize(pooled).flatten(1)

    def _learn_stream(self, images, spec):
        kind = spec["kind"]
        sample_count = min(len(images), 2048 if self.cuda else 512)
        ids = self._randperm(len(images))[:sample_count]
        sample_images = images.index_select(0, ids).float().mul_(1.0 / 255.0)
        flip = torch.rand(
            (sample_count, 1, 1, 1), device=self.device, generator=self.rng
        ) < 0.5
        sample_images = torch.where(flip, sample_images.flip(2), sample_images)

        parts = []
        for start in range(0, sample_count, 64):
            local = self._initial(sample_images[start:start + 64], kind)
            parts.append(self._sample(local, 5120))
        samples = torch.cat(parts)
        del parts, local

        stream = dict(spec)
        stream["layers"] = []
        stream["reductions"] = []
        stream["fisher"] = None
        stream["entries"] = []

        dims, power, reg, beta = spec["initial"]
        first = self._fit_dictionary(
            samples, dims, spec["counts"][0], power, reg, beta
        )
        stream["layers"].append(first)
        if spec["fisher_spec"] is not None:
            stream["fisher"] = self._fit_fisher(samples, *spec["fisher_spec"])
        del samples

        grid, last_grid = spec["grids"]
        sigma1, sigma2 = spec["middle_sigma"]
        reduced_dims = spec["reduced_dims"]
        batch = 48 if self.cuda else 12
        first_maps = []
        for start in range(0, sample_count, batch):
            x = self._initial(sample_images[start:start + batch], kind)
            r = self._responses(x, first)
            first_maps.append(self._intermediate(r, grid, sigma1))
            del x, r
        first_maps = torch.cat(first_maps)
        reduction = self._pca(
            self._sample(first_maps, 84000), reduced_dims, 0.0, 0.0
        )
        stream["reductions"].append(reduction)

        parts = []
        second_inputs = []
        for start in range(0, sample_count, batch):
            m = self._project(first_maps[start:start + batch], reduction)
            local = self._normalize(self._patches(m, 3), 0.002)
            parts.append(self._sample(local, 3072))
            second_inputs.append(local.to(self.dtype))
        del first_maps, m, local
        samples = torch.cat(parts)
        del parts
        second = self._fit_dictionary(
            samples, spec["second_dims"], spec["counts"][1],
            spec["second_power"], 0.26, spec["second_beta"]
        )
        stream["layers"].append(second)
        del samples

        second_maps = []
        for local in second_inputs:
            r = self._responses(local, second)
            second_maps.append(self._intermediate(r, last_grid, sigma2))
        del second_inputs, local, r
        second_maps = torch.cat(second_maps)
        reduction2 = self._pca(
            self._sample(second_maps, 64000), reduced_dims, 0.0, 0.0
        )
        stream["reductions"].append(reduction2)

        parts = []
        for start in range(0, sample_count, batch):
            m = self._project(second_maps[start:start + batch], reduction2)
            local = self._normalize(self._patches(m, 3), 0.002)
            parts.append(self._sample(local, 2048))
        del second_maps, m, local
        samples = torch.cat(parts)
        del parts
        third = self._fit_dictionary(
            samples, spec["third_dims"], spec["counts"][2],
            0.30, 0.38, spec["third_beta"]
        )
        stream["layers"].append(third)
        return stream

    def _encode_stream(self, images, stream):
        x = self._initial(images, stream["kind"])
        if stream["fisher"] is not None:
            yield self._fisher(x, stream["fisher"])

        grid1, grid2, grid3 = stream["output_grids"]
        sigma1, sigma2 = stream["middle_sigma"]
        middle_grid, last_grid = stream["grids"]
        power = stream["pool_power"]

        r = self._responses(x, stream["layers"][0])
        del x
        yield self._descriptor(r, grid1, 0.62, power)

        local = self._next_input(
            r, stream["reductions"][0], middle_grid, sigma1
        )
        del r
        r = self._responses(local, stream["layers"][1])
        del local
        yield self._descriptor(r, grid2, 0.60, power)

        local = self._next_input(
            r, stream["reductions"][1], last_grid, sigma2
        )
        del r
        r = self._responses(local, stream["layers"][2])
        del local
        yield self._descriptor(r, grid3, 0.64, power)

    @staticmethod
    def _reflect(coords):
        coords = coords.abs()
        return torch.where(coords > 31, 62 - coords, coords)

    def _view_parameters(self, style):
        if style in self._view_cache:
            return self._view_cache[style]

        if style == 0:
            shifts = ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2))
            zooms = ((0.875, 0.0, 0.0), (1.10, 0.0, 0.0))
            weights = (0.38, 0.115, 0.115, 0.115, 0.115, 0.10, 0.06)
        elif style == 1:
            shifts = ((0, 0), (-2, -2), (-2, 2), (2, -2), (2, 2))
            zooms = ((0.875, 0.0, 0.0), (1.10, 0.0, 0.0))
            weights = (0.46, 0.095, 0.095, 0.095, 0.095, 0.10, 0.06)
        elif style == 2:
            shifts = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
            zooms = ((0.84, 0.0, 0.0), (1.125, 0.0, 0.0))
            weights = (0.38, 0.105, 0.105, 0.105, 0.105, 0.13, 0.07)
        else:
            shifts = ((0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1))
            zooms = ((0.90, 0.0, 0.0), (1.08, 0.0, 0.0))
            weights = (0.36, 0.125, 0.125, 0.125, 0.125, 0.09, 0.05)

        base = torch.arange(32, device=self.device)
        indices = []
        for dy, dx in shifts:
            iy = self._reflect(base + dy)
            ix = self._reflect(base + dx)
            indices.append((iy[:, None] * 32 + ix[None, :]).reshape(-1))
        indices = torch.cat(indices)

        zoom_indices = []
        zoom_weights = []
        for scale, dy, dx in zooms:
            yy = self._reflect((base.float() - 15.5) * scale + 15.5 + dy)
            xx = self._reflect((base.float() - 15.5) * scale + 15.5 + dx)
            y0 = yy.floor().long()
            x0 = xx.floor().long()
            y1 = (y0 + 1).clamp_max(31)
            x1 = (x0 + 1).clamp_max(31)
            fy = yy - y0
            fx = xx - x0
            for iy, wy in ((y0, 1 - fy), (y1, fy)):
                for ix, wx in ((x0, 1 - fx), (x1, fx)):
                    zoom_indices.append(
                        (iy[:, None] * 32 + ix[None, :]).reshape(-1)
                    )
                    zoom_weights.append(
                        (wy[:, None] * wx[None, :]).reshape(-1)
                    )

        params = (
            indices,
            torch.cat(zoom_indices),
            torch.stack(zoom_weights).reshape(1, 2, 4, 1024, 1),
            torch.tensor(weights, device=self.device, dtype=torch.float32),
        )
        self._view_cache[style] = params
        return params

    def _views(self, images, style):
        indices, zoom_indices, zoom_weights, weights = self._view_parameters(style)
        b = len(images)
        flat = images.reshape(b, 1024, 3)
        shifted = flat.index_select(1, indices).reshape(b, 5, 32, 32, 3)
        zoom = flat.index_select(1, zoom_indices).reshape(b, 2, 4, 1024, 3)
        zoom = (zoom * zoom_weights).sum(2).reshape(b, 2, 32, 32, 3)
        all_views = torch.cat((shifted, zoom), dim=1)
        all_views = torch.stack((all_views, all_views.flip(3)), dim=1)
        return all_views.reshape(b * 14, 32, 32, 3), weights

    def _averaged_features(self, images, stream):
        b = len(images)
        views, weights = self._views(images, stream["view_style"])
        for encoded in self._encode_stream(views, stream):
            encoded = encoded.reshape(2 * b, 7, -1)
            averaged = (encoded * weights[None, :, None]).sum(1)
            yield averaged

    def _finish_features(self, features):
        count, dims = features.shape
        mean = torch.zeros(dims, device=self.device)
        for start in range(0, count, 1024):
            mean.add_(features[start:start + 1024].float().sum(0))
        mean.div_(count)

        for start in range(0, count, 1024):
            block = features[start:start + 1024]
            x = block.float() - mean
            block.copy_(self._normalize(x).to(self.dtype))
        return mean

    @staticmethod
    def _kernel(similarity, coefficients):
        linear, quadratic, cubic, quartic = coefficients
        similarity.clamp_(-1.0, 1.0)
        kernel = similarity.mul(quartic).add_(cubic)
        kernel.mul_(similarity).add_(quadratic)
        kernel.mul_(similarity).add_(linear)
        kernel.mul_(similarity)
        return kernel

    def _kernel_add(self, gram, features, weight, coefficients):
        n = gram.shape[0]
        step = 640 if self.cuda else 128
        ft = features.T
        for start in range(0, n, step):
            end = min(n, start + step)
            rows = features[2 * start:2 * end]
            similarity = (rows @ ft).float()
            kernel = self._kernel(similarity, coefficients)
            del similarity
            kernel = kernel.reshape(end - start, 2, n, 2)
            pooled = kernel[:, 0, :, 0] + kernel[:, 0, :, 1]
            pooled.add_(kernel[:, 1, :, 0])
            pooled.add_(kernel[:, 1, :, 1])
            gram[start:end].add_(pooled, alpha=0.25 * weight)
            del kernel, pooled

    def _build_stream(self, images, stream, gram):
        n = len(images)
        batch_size = 12 if self.cuda else 2
        entries = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = images[start:end].float().mul_(1.0 / 255.0)
            for j, encoded in enumerate(self._averaged_features(batch, stream)):
                if start == 0:
                    features = torch.empty(
                        (2 * n, encoded.shape[-1]),
                        device=self.device, dtype=self.dtype
                    )
                    entries.append({
                        "features": features,
                        "weight": stream["weights"][j],
                        "coefficients": stream["coefficients"][j],
                    })
                entries[j]["features"][2 * start:2 * end].copy_(encoded)
            del encoded, batch
        for entry in entries:
            entry["mean"] = self._finish_features(entry["features"])
            self._kernel_add(
                gram, entry["features"], entry["weight"], entry["coefficients"]
            )
        stream["entries"] = entries

    def _solve(self, gram, targets, ridge):
        n = len(gram)
        gram.diagonal().add_(ridge)
        if n <= 8192:
            lower = torch.linalg.cholesky(gram)
            return torch.cholesky_solve(targets, lower)

        block_size = 4096
        blocks = [
            (start, min(start + block_size, n))
            for start in range(0, n, block_size)
        ]
        rhs = targets.clone()
        for start, end in blocks:
            diagonal = gram[start:end, start:end]
            lower = torch.linalg.cholesky(diagonal)
            diagonal.copy_(lower)
            y = torch.linalg.solve_triangular(
                lower, rhs[start:end], upper=False
            )
            rhs[start:end].copy_(y)
            if end < n:
                panel = gram[end:, start:end]
                cross = torch.linalg.solve_triangular(
                    lower, panel.T.contiguous(), upper=False
                ).T.contiguous()
                panel.copy_(cross)
                rhs[end:].addmm_(cross, y, beta=1.0, alpha=-1.0)
                for row in range(end, n, block_size):
                    stop = min(n, row + block_size)
                    gram[row:stop, end:stop].addmm_(
                        cross[row - end:stop - end],
                        cross[:stop - end].T,
                        beta=1.0, alpha=-1.0
                    )
                del cross, panel
            del lower, y

        for start, end in reversed(blocks):
            if end < n:
                rhs[start:end].addmm_(
                    gram[end:, start:end].T, rhs[end:],
                    beta=1.0, alpha=-1.0
                )
            lower = gram[start:end, start:end]
            x = torch.linalg.solve_triangular(
                lower.T, rhs[start:end], upper=True
            )
            rhs[start:end].copy_(x)
        return rhs

    def _specifications(self, n, available):
        fisher_kernel = (0.43, 0.42, 0.12, 0.03)
        shallow_kernel = (0.27, 0.46, 0.21, 0.06)
        middle_kernel = (0.34, 0.44, 0.18, 0.04)
        deep_kernel = (0.47, 0.38, 0.12, 0.03)

        specs = [
            {
                "kind": 5,
                "counts": (640, 1280, 1024),
                "initial": (64, 0.49, 0.09, 5.5),
                "fisher_spec": (20, 24),
                "grids": (14, 7),
                "output_grids": (4, 4, 3),
                "middle_sigma": (0.55, 0.57),
                "reduced_dims": 112,
                "second_dims": 224,
                "third_dims": 192,
                "second_power": 0.35,
                "second_beta": 7.0,
                "third_beta": 6.6,
                "pool_power": 0.5,
                "view_style": 0,
                "weights": (0.051, 0.078, 0.135, 0.083),
                "coefficients": (
                    fisher_kernel, shallow_kernel, middle_kernel, deep_kernel
                ),
            },
            {
                "kind": "gradient",
                "counts": (512, 1024, 768),
                "initial": (80, 0.39, 0.12, 6.5),
                "fisher_spec": (16, 24),
                "grids": (12, 6),
                "output_grids": (4, 4, 3),
                "middle_sigma": (0.57, 0.57),
                "reduced_dims": 112,
                "second_dims": 208,
                "third_dims": 176,
                "second_power": 0.35,
                "second_beta": 7.0,
                "third_beta": 6.5,
                "pool_power": 0.5,
                "view_style": 1,
                "weights": (0.046, 0.071, 0.108, 0.066),
                "coefficients": (
                    fisher_kernel, shallow_kernel, middle_kernel, deep_kernel
                ),
            },
            {
                "kind": 9,
                "counts": (512, 1024, 768),
                "initial": (112, 0.47, 0.075, 6.5),
                "fisher_spec": None,
                "grids": (12, 6),
                "output_grids": (3, 4, 3),
                "middle_sigma": (0.57, 0.59),
                "reduced_dims": 112,
                "second_dims": 208,
                "third_dims": 176,
                "second_power": 0.35,
                "second_beta": 7.0,
                "third_beta": 6.5,
                "pool_power": 0.5,
                "view_style": 2,
                "weights": (0.054, 0.088, 0.047),
                "coefficients": (shallow_kernel, middle_kernel, deep_kernel),
            },
            {
                "kind": 3,
                "counts": (384, 1024, 768),
                "initial": (27, 0.48, 0.08, 5.0),
                "fisher_spec": None,
                "grids": (16, 8),
                "output_grids": (3, 4, 3),
                "middle_sigma": (0.52, 0.55),
                "reduced_dims": 96,
                "second_dims": 192,
                "third_dims": 192,
                "second_power": 0.38,
                "second_beta": 7.3,
                "third_beta": 6.8,
                "pool_power": 0.56,
                "view_style": 3,
                "weights": (0.027, 0.083, 0.063),
                "coefficients": (shallow_kernel, middle_kernel, deep_kernel),
            },
        ]

        if not self.cuda:
            specs = specs[:3]
            for spec in specs:
                spec["counts"] = (192, 320, 256)
                spec["reduced_dims"] = 64
                if spec["fisher_spec"] is not None:
                    spec["fisher_spec"] = (12, 16)
        else:
            def storage_size(items):
                dims = 0
                for item in items:
                    dims += sum(
                        count * grid * grid
                        for count, grid in zip(
                            item["counts"], item["output_grids"]
                        )
                    )
                    if item["fisher_spec"] is not None:
                        k, d = item["fisher_spec"]
                        dims += 9 * k * (2 * d + 1)
                return 4 * n * dims

            budget = available - 4 * n * n - 4 * 1024 ** 3
            if storage_size(specs) > budget:
                for spec in specs:
                    spec["counts"] = tuple(
                        max(128, int(count * 0.875 / 64) * 64)
                        for count in spec["counts"]
                    )
            if storage_size(specs) > budget:
                specs = specs[:3]
            if storage_size(specs) > budget:
                for spec in specs:
                    spec["counts"] = (384, 640, 448)
                    spec["reduced_dims"] = 80
                    if spec["fisher_spec"] is not None:
                        spec["fisher_spec"] = (12, 20)

        total = sum(sum(spec["weights"]) for spec in specs)
        for spec in specs:
            spec["weights"] = tuple(w / total for w in spec["weights"])
        return specs

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self.models = []
        self._spatial_cache = {}
        self._view_cache = {}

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

        if self.cuda:
            free, total = torch.cuda.mem_get_info()
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            available = free - reserve
        else:
            available = 0

        specifications = self._specifications(n, available)
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        for spec in specifications:
            stream = self._learn_stream(images, spec)
            if self.cuda:
                torch.cuda.empty_cache()
            self._build_stream(images, stream, gram)
            self.models.append(stream)
            if self.cuda:
                torch.cuda.empty_cache()

        warmup_image = images[:1].clone()
        del images
        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False

        diagonal_mean = gram.diagonal().mean().item()
        ridge = diagonal_mean * 0.052 + 0.0005
        self.alpha = self._solve(gram, targets, ridge).contiguous()
        del gram, targets

        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True
            self._prepare_graph(warmup_image)
        else:
            self._predict_scores(warmup_image)
        return self

    def _predict_scores(self, images):
        b = len(images)
        images = images.float().mul_(1.0 / 255.0)
        result = torch.zeros(
            (b, len(self.classes)), device=self.device, dtype=torch.float32
        )
        for stream in self.models:
            for entry, encoded in zip(
                stream["entries"], self._averaged_features(images, stream)
            ):
                x = self._normalize(encoded - entry["mean"]).to(self.dtype)
                similarity = (x @ entry["features"].T).float()
                kernel = self._kernel(similarity, entry["coefficients"])
                kernel = kernel.reshape(b, 2, self.n_train, 2)
                averaged = kernel.sum((1, 3)).mul_(0.25)
                result.addmm_(averaged, self.alpha, alpha=entry["weight"])
                del similarity, kernel, averaged
        return result + self.prior

    def _prepare_graph(self, image):
        self._graph_input = image.clone()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._predict_scores(self._graph_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._graph_output = self._predict_scores(
                self._graph_input
            ).argmax(1)
        self._graph.replay()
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
        predictions = torch.empty(
            len(images), device=self.device, dtype=torch.long
        )
        if self._graph is not None:
            for i in range(len(images)):
                self._graph_input.copy_(images[i:i + 1])
                self._graph.replay()
                predictions[i:i + 1].copy_(self._graph_output)
        else:
            for i in range(len(images)):
                predictions[i:i + 1].copy_(
                    self._predict_scores(images[i:i + 1]).argmax(1)
                )
        return self.classes[predictions.cpu().numpy()]
