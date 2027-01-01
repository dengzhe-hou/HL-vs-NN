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
        if x.shape[0] <= count:
            return x.float()
        indices = torch.randint(
            x.shape[0], (count,), generator=self.rng, device=self.device
        )
        return x.index_select(0, indices).float()

    def _pca(self, x, dims, power, regularization):
        x = x.float()
        mean = x.mean(0)
        centered = x - mean
        covariance = (centered.T @ centered) / max(1, len(x) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        values = values.flip(0).clamp_min_(0)
        vectors = vectors.flip(1)
        dims = min(dims, vectors.shape[1])
        floor = values.mean().clamp_min(1e-8) * regularization
        scale = (values[:dims] + floor + 1e-10).pow(-power)
        return mean, (vectors[:, :dims] * scale).contiguous()

    @staticmethod
    def _project(x, pca):
        return (x.float() - pca[0]) @ pca[1]

    def _kmeans(self, samples, count, iterations):
        x = self._normalize(samples.float())
        count = min(count, len(x))
        centers = x.index_select(0, self._randperm(len(x))[:count]).clone()
        xh = x.to(self.dtype)
        step = 12288 if self.cuda else 2048
        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            sizes = torch.zeros(count, device=self.device)
            ct = centers.T.contiguous().to(self.dtype)
            for start in range(0, len(x), step):
                xx = x[start:start + step]
                labels = (xh[start:start + step] @ ct).argmax(1)
                sums.index_add_(0, labels, xx)
                sizes.index_add_(
                    0, labels, torch.ones_like(labels, dtype=torch.float32)
                )
            replacements = x.index_select(
                0,
                torch.randint(
                    len(x), (count,), generator=self.rng, device=self.device
                )
            )
            centers = torch.where(
                (sizes < 0.5)[:, None], replacements, self._normalize(sums)
            )
        return centers.T.contiguous().to(self.dtype)

    def _fit_dictionary(self, samples, dims, count, power, reg, beta):
        pca = self._pca(samples, dims, power, reg)
        z = self._normalize(self._project(samples, pca))
        centers = self._kmeans(z, count, 22)
        return {"pca": pca, "centers": centers, "beta": beta}

    def _responses(self, x, dictionary):
        shape = x.shape[:-1]
        z = self._normalize(self._project(x, dictionary["pca"]))
        z = z.reshape(-1, z.shape[-1]).to(self.dtype)
        out = z @ dictionary["centers"]
        out.sub_(0.45).mul_(dictionary["beta"]).exp_()
        norm = torch.linalg.vector_norm(
            out, dim=1, keepdim=True, dtype=torch.float32
        )
        out.div_(norm.clamp_min_(1e-7).to(self.dtype))
        return out.reshape(*shape, -1)

    @staticmethod
    def _patches(x, size, stride=1, dilation=1):
        b, h, w, c = x.shape
        extent = (size - 1) * dilation + 1
        p = x.unfold(1, extent, stride).unfold(2, extent, stride)
        if dilation != 1:
            p = p[..., ::dilation, ::dilation]
        return p.permute(0, 1, 2, 4, 5, 3).reshape(
            b,
            (h - extent) // stride + 1,
            (w - extent) // stride + 1,
            size * size * c
        )

    def _raw(self, images, size):
        x = self._patches(images, size)
        shape = x.shape
        x = x.reshape(*shape[:-1], size * size, 3)
        mean = x.mean(-2, keepdim=True)
        x = x - mean
        contrast = x.square().mean((-1, -2), keepdim=True)
        x = x * torch.rsqrt(contrast + 0.035 ** 2)
        color = (mean - 0.48) * 0.70
        return (x + color).reshape(shape)

    @staticmethod
    def _derivatives(x):
        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        dx[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        dx[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        dy[:, 1:-1] = x[:, 2:] - x[:, :-2]
        dy[:, 0] = x[:, 1] - x[:, 0]
        dy[:, -1] = x[:, -1] - x[:, -2]
        return dx, dy

    def _gradient(self, images):
        gray = (
            images[..., 0] * 0.299
            + images[..., 1] * 0.587
            + images[..., 2] * 0.114
        )
        dx, dy = self._derivatives(gray)
        mag = (dx.square() + dy.square() + 1e-10).sqrt_()
        unit = torch.stack((dx, dy), -1) / mag[..., None]
        orient = (unit @ self.directions).clamp_min_(0).pow_(6)
        orient.mul_(mag[..., None])
        unsigned = orient[..., :6] + orient[..., 6:]
        features = torch.cat((orient * 0.75, unsigned), -1)
        b = images.shape[0]
        features = features.reshape(b, 16, 2, 16, 2, -1).mean((2, 4))
        features = (features + 0.0002).sqrt_()
        color = images.reshape(b, 16, 2, 16, 2, 3).mean((2, 4))
        color = (color - 0.48) * 0.24
        x = self._patches(torch.cat((features, color), -1), 3)
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.0025)

    def _color_gradient(self, images):
        dx, dy = self._derivatives(images)
        strength = dx.square() + dy.square()
        index = strength.argmax(-1, keepdim=True)
        dx = dx.gather(-1, index).squeeze(-1)
        dy = dy.gather(-1, index).squeeze(-1)
        mag = (dx.square() + dy.square() + 1e-10).sqrt_()
        unit = torch.stack((dx, dy), -1) / mag[..., None]
        orientation = (unit @ self.directions).clamp_min_(0).pow_(8)
        orientation.mul_(mag[..., None])
        unsigned = orientation[..., :6] + orientation[..., 6:]
        opponent = images @ self.opponent
        color = torch.cat(
            (
                (opponent[..., :1] - 0.83) * 0.105,
                opponent[..., 1:] * 0.34
            ),
            -1
        )
        orientation = torch.cat((orientation * 0.65, unsigned), -1)
        orientation = (
            orientation[:, :-1, :-1] + orientation[:, 1:, :-1]
            + orientation[:, :-1, 1:] + orientation[:, 1:, 1:]
        ) * 0.25
        color = (
            color[:, :-1, :-1] + color[:, 1:, :-1]
            + color[:, :-1, 1:] + color[:, 1:, 1:]
        ) * 0.25
        features = torch.cat(((orientation + 0.00015).sqrt_(), color), -1)
        x = self._patches(features, 4, dilation=2)
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.002)

    def _initial(self, images, kind):
        if kind == "gradient":
            return self._gradient(images)
        if kind == "color_gradient":
            return self._color_gradient(images)
        return self._raw(images, kind)

    def _pool_matrix(self, h, w, grid, sigma):
        key = (h, w, grid, sigma)
        if key in self._spatial_cache:
            return self._spatial_cache[key]
        yy = torch.arange(h, device=self.device, dtype=torch.float32) + 0.5
        xx = torch.arange(w, device=self.device, dtype=torch.float32) + 0.5
        c = torch.arange(grid, device=self.device, dtype=torch.float32) + 0.5
        wy = ((yy[None] - c[:, None] * (h / grid)) / (sigma * h / grid)).square()
        wx = ((xx[None] - c[:, None] * (w / grid)) / (sigma * w / grid)).square()
        wy = (-0.5 * wy).exp_()
        wx = (-0.5 * wx).exp_()
        wy.div_(wy.sum(1, keepdim=True))
        wx.div_(wx.sum(1, keepdim=True))
        matrix = (wy[:, None, :, None] * wx[None, :, None, :]).reshape(
            grid * grid, h * w
        )
        matrix = matrix.contiguous().to(self.dtype)
        self._spatial_cache[key] = matrix
        return matrix

    def _pool(self, x, grid, sigma):
        b, h, w, c = x.shape
        matrix = self._pool_matrix(h, w, grid, sigma)
        return torch.matmul(matrix, x.reshape(b, h * w, c).to(self.dtype))

    def _basis(self, grid, count):
        key = (grid, count)
        if key in self._basis_cache:
            return self._basis_cache[key]
        position = torch.arange(grid, device=self.device, dtype=torch.float32)
        frequencies = position[:, None]
        dct = torch.cos(math.pi / grid * frequencies * (position[None] + 0.5))
        dct[0].mul_(math.sqrt(0.5))
        dct.mul_(math.sqrt(2.0 / grid))
        pairs = sorted(
            ((i, j) for i in range(grid) for j in range(grid)),
            key=lambda p: (p[0] ** 2 + p[1] ** 2, p[0] + p[1], p[0])
        )[:count]
        basis = torch.stack(
            [(dct[i, :, None] * dct[j, None, :]).flatten() for i, j in pairs]
        )
        self._basis_cache[key] = basis.contiguous()
        return self._basis_cache[key]

    def _compress_spatial(self, x, grid, count):
        if count == grid * grid:
            return x.flatten(1)
        return torch.matmul(self._basis(grid, count), x).flatten(1)

    def _intermediate(self, x, grid):
        pooled = self._pool(x, grid, 0.55)
        return pooled.reshape(x.shape[0], grid, grid, -1)

    def _next_from_pooled(self, pooled, reduction):
        x = self._project(pooled, reduction)
        x = self._patches(x, 3)
        return self._normalize(x, 0.002)

    def _next_input(self, x, reduction, grid):
        return self._next_from_pooled(self._intermediate(x, grid), reduction)

    def _fit_fisher(self, samples):
        pca = self._pca(samples, 24, 0.46, 0.08)
        z = self._project(samples, pca).clamp_(-5, 5)
        count = min(24, len(z))
        initial = self._kmeans(z, count, 8).T.float()
        assignment = (self._normalize(z) @ initial.T).argmax(1)
        means = torch.zeros_like(initial)
        means.index_add_(0, assignment, z)
        sizes = torch.zeros(count, device=self.device)
        sizes.index_add_(0, assignment, torch.ones_like(assignment, dtype=torch.float32))
        means.div_(sizes.clamp_min(1)[:, None])
        global_var = z.var(0, unbiased=False).clamp_min_(1e-4)
        var = global_var[None].expand(count, -1).clone()
        weights = torch.full((count,), 1.0 / count, device=self.device)
        z2 = z.square()
        for _ in range(26):
            inv = var.reciprocal()
            bias = weights.log() - 0.5 * (var.log() + means.square() * inv).sum(1)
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
            "scale": weights.rsqrt()[None, None, :, None],
            "inv_std": var.rsqrt()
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
        matrix = self._pool_matrix(h, w, 3, 0.61).float()
        k = q.shape[-1]
        d = z.shape[-1]
        weighted = matrix[None, :, None, :] * q.transpose(1, 2)[:, None]
        weighted = weighted.reshape(b, 9 * k, h * w)
        mass = weighted.sum(-1).reshape(b, 9, k, 1)
        moments = torch.bmm(
            weighted.to(self.dtype),
            torch.cat((z, z2), 2).to(self.dtype)
        ).float().reshape(b, 9, k, 2 * d)
        first, second = moments.split(d, dim=-1)
        mu = model["means"]
        var = model["var"]
        residual = first - mass * mu
        second = (second - 2 * mu * first + mass * mu.square()) / var - mass
        first = residual * model["inv_std"]
        zero = mass - model["weights"][None, None, :, None]
        result = torch.cat((zero, first, second * 0.70710678), -1)
        result.mul_(model["scale"])
        result = result.sign() * result.abs().sqrt_()
        result = self._normalize(result.reshape(b, 9, -1))
        return self._compress_spatial(result, 3, self.fisher_positions)

    def _descriptor(self, response, grid, positions):
        pooled = self._pool(response, grid, 0.57).float()
        pooled = pooled.clamp_min_(0).sqrt_()
        pooled = self._normalize(pooled)
        return self._compress_spatial(pooled, grid, positions)

    def _covariance_descriptor(self, response, stream):
        b, h, w, _ = response.shape
        model = stream["covariance"]
        z = self._project(response, model["pca"])
        z = self._normalize(z, 0.04).reshape(b, h * w, -1)
        matrix = self._pool_matrix(h, w, 2, 0.56).float()
        weighted = z[:, None] * matrix[None, :, :, None]
        moment = torch.matmul(weighted.transpose(-1, -2), z[:, None])
        mean = torch.matmul(matrix, z)
        moment.sub_(0.55 * mean[..., :, None] * mean[..., None, :])
        moment = moment.flatten(-2).index_select(-1, model["upper"])
        moment.mul_(model["scale"])
        moment = moment.sign() * (moment.abs() + 1e-10).sqrt_()
        return self._normalize(moment).flatten(1)

    def _learn_stream(self, images, kind, settings):
        sample_count = min(len(images), 2048 if self.cuda else 512)
        ids = self._randperm(len(images))[:sample_count]
        sample_images = images.index_select(0, ids).float().mul_(1.0 / 255.0)
        flip = torch.rand(
            (sample_count, 1, 1, 1), generator=self.rng, device=self.device
        ) < 0.5
        sample_images = torch.where(flip, sample_images.flip(2), sample_images)
        if kind == "gradient":
            dims, power, reg, beta = 88, 0.39, 0.12, 6.7
            middle_grid, last_grid = 12, 6
        elif kind == "color_gradient":
            dims, power, reg, beta = 112, 0.39, 0.15, 7.2
            middle_grid, last_grid = 14, 7
        elif kind == 5:
            dims, power, reg, beta = 64, 0.49, 0.09, 5.7
            middle_grid, last_grid = 14, 7
        else:
            dims, power, reg, beta = 120, 0.47, 0.075, 6.6
            middle_grid, last_grid = 12, 6

        stream = {
            "kind": kind,
            "middle_grid": middle_grid,
            "last_grid": last_grid,
            "layers": [],
            "reductions": [],
            "fisher": None,
            "covariance": None,
            "entries": []
        }
        step = 48 if self.cuda else 12
        parts = []
        for start in range(0, sample_count, step):
            local = self._initial(sample_images[start:start + step], kind)
            parts.append(self._sample(local, 3456 if self.cuda else 768))
        samples = torch.cat(parts)
        del parts, local
        dictionary = self._fit_dictionary(samples, dims, settings[0], power, reg, beta)
        stream["layers"].append(dictionary)
        if kind in (5, "gradient"):
            stream["fisher"] = self._fit_fisher(samples)
        del samples

        pooled_parts = []
        for start in range(0, sample_count, step):
            x = self._initial(sample_images[start:start + step], kind)
            r = self._responses(x, dictionary)
            pooled_parts.append(self._intermediate(r, middle_grid))
            del x, r
        pooled = torch.cat(pooled_parts)
        del pooled_parts
        reduction = self._pca(
            self._sample(pooled, 88000 if self.cuda else 12000),
            112 if self.cuda else 64, 0.055, 0.12
        )
        stream["reductions"].append(reduction)
        parts = []
        for start in range(0, sample_count, step):
            local = self._next_from_pooled(pooled[start:start + step], reduction)
            parts.append(self._sample(local, 3000 if self.cuda else 600))
        samples = torch.cat(parts)
        del parts, local
        dictionary2 = self._fit_dictionary(
            samples, 208 if self.cuda else 128, settings[1], 0.35, 0.28, 7.3
        )
        stream["layers"].append(dictionary2)
        del samples

        pooled_parts = []
        covariance_parts = []
        for start in range(0, sample_count, step):
            local = self._next_from_pooled(pooled[start:start + step], reduction)
            r = self._responses(local, dictionary2)
            pooled_parts.append(self._intermediate(r, last_grid))
            covariance_parts.append(self._sample(r, 1050 if self.cuda else 240))
            del local, r
        del pooled
        pooled2 = torch.cat(pooled_parts)
        del pooled_parts
        covariance_samples = torch.cat(covariance_parts)
        del covariance_parts
        covariance_pca = self._pca(covariance_samples, self.cov_dims, 0.32, 0.22)
        del covariance_samples
        d = covariance_pca[1].shape[1]
        ij = torch.triu_indices(d, d, device=self.device)
        stream["covariance"] = {
            "pca": covariance_pca,
            "upper": ij[0] * d + ij[1],
            "scale": torch.where(
                ij[0] == ij[1],
                torch.ones_like(ij[0], dtype=torch.float32),
                torch.full_like(ij[0], math.sqrt(2.0), dtype=torch.float32)
            )
        }
        reduction2 = self._pca(
            self._sample(pooled2, 65000 if self.cuda else 10000),
            112 if self.cuda else 64, 0.045, 0.15
        )
        stream["reductions"].append(reduction2)
        parts = []
        for start in range(0, sample_count, step):
            local = self._next_from_pooled(pooled2[start:start + step], reduction2)
            parts.append(self._sample(local, 1500 if self.cuda else 320))
        samples = torch.cat(parts)
        del parts, local, pooled2
        dictionary3 = self._fit_dictionary(
            samples, 176 if self.cuda else 112, settings[2], 0.30, 0.40, 6.9
        )
        stream["layers"].append(dictionary3)
        return stream

    def _encode_stream(self, images, stream):
        x = self._initial(images, stream["kind"])
        if stream["fisher"] is not None:
            yield self._fisher(x, stream["fisher"])
        r = self._responses(x, stream["layers"][0])
        del x
        yield self._descriptor(r, 4, self.positions4)
        local = self._next_input(r, stream["reductions"][0], stream["middle_grid"])
        del r
        r = self._responses(local, stream["layers"][1])
        del local
        yield self._descriptor(r, 4, self.positions4)
        yield self._covariance_descriptor(r, stream)
        local = self._next_input(r, stream["reductions"][1], stream["last_grid"])
        del r
        r = self._responses(local, stream["layers"][2])
        del local
        yield self._descriptor(r, 3, self.positions3)

    def _resampling_matrix(self, scale, shift):
        p = torch.arange(32, dtype=torch.float32, device=self.device)
        source = (p - 15.5) * scale + 15.5 + shift
        indices = torch.arange(-6, 38, dtype=torch.float32, device=self.device)
        distance = (source[:, None] - indices[None]).abs()
        a = -0.65
        d2 = distance.square()
        d3 = d2 * distance
        weights = torch.where(
            distance < 1,
            (a + 2) * d3 - (a + 3) * d2 + 1,
            torch.where(
                distance < 2,
                a * d3 - 5 * a * d2 + 8 * a * distance - 4 * a,
                torch.zeros_like(distance)
            )
        )
        reflected = indices.long().abs()
        reflected = torch.where(reflected > 31, 62 - reflected, reflected)
        matrix = torch.zeros((32, 32), device=self.device)
        matrix.index_add_(1, reflected, weights)
        return matrix / matrix.sum(1, keepdim=True)

    def _prepare_views(self):
        if self.cuda:
            configurations = (
                (1.0, 0.0, 0.0, 0.47),
                (0.90625, -1.25, -1.25, 0.145),
                (0.90625, 1.25, 1.25, 0.145),
                (1.0, -1.0, 1.0, 0.12),
                (1.0, 1.0, -1.0, 0.12)
            )
        else:
            configurations = ((1.0, 0.0, 0.0, 1.0),)
        self.view_count = len(configurations)
        self.view_weights = torch.tensor(
            [v[3] for v in configurations], device=self.device, dtype=torch.float32
        )
        self.view_y = torch.stack([
            self._resampling_matrix(scale, y) for scale, y, x, w in configurations
        ])
        self.view_x = torch.stack([
            self._resampling_matrix(scale, x).T for scale, y, x, w in configurations
        ]).contiguous()

    def _views(self, images):
        x = images.float().mul_(1.0 / 255.0)
        x = torch.stack((x, x.flip(2)), dim=1).flatten(0, 1)
        if self.view_count == 1:
            return x
        x = x.permute(0, 3, 1, 2)
        x = torch.matmul(self.view_y[None, :, None], x[:, None])
        x = torch.matmul(x, self.view_x[None, :, None])
        x = x.clamp_(0, 1).permute(0, 1, 3, 4, 2)
        return x.reshape(-1, 32, 32, 3)

    def _combine_views(self, features):
        if self.view_count == 1:
            return features
        features = features.reshape(-1, self.view_count, features.shape[-1])
        return torch.matmul(self.view_weights, features)

    @staticmethod
    def _kernel(similarity):
        similarity.clamp_(-1.0, 1.0)
        squared = similarity.square()
        result = squared.mul(0.43)
        result.addcmul_(similarity, squared, value=0.255)
        result.add_(similarity, alpha=0.275)
        result.addcmul_(squared, squared, value=0.04)
        return result

    def _kernel_add(self, gram, features, weight):
        n = gram.shape[0]
        ft = features.T
        step = 512 if self.cuda else 128
        for start in range(0, n, step):
            end = min(n, start + step)
            rows = features[2 * start:2 * end]
            similarity = (rows @ ft).float()
            kernel = self._kernel(similarity)
            del similarity
            kernel = kernel.reshape(end - start, 2, n, 2)
            pooled = kernel[:, 0, :, 0] + kernel[:, 0, :, 1]
            pooled.add_(kernel[:, 1, :, 0])
            pooled.add_(kernel[:, 1, :, 1])
            gram[start:end].add_(pooled, alpha=0.25 * weight)
            del kernel, pooled

    def _finish_features(self, features):
        count = features.shape[0]
        mean = torch.zeros(features.shape[1], device=self.device)
        for start in range(0, count, 1024):
            mean.add_(features[start:start + 1024].float().sum(0))
        mean.div_(count)
        for start in range(0, count, 1024):
            block = features[start:start + 1024]
            x = block.float() - mean
            block.copy_(self._normalize(x))
        return mean

    def _build_stream(self, images, stream, gram, weights):
        n = len(images)
        if self.cuda:
            batch_size = 8 if stream["kind"] in (5, "color_gradient") else 10
        else:
            batch_size = 12
        entries = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = self._views(images[start:end])
            for j, encoded in enumerate(self._encode_stream(batch, stream)):
                combined = self._combine_views(encoded)
                if start == 0:
                    features = torch.empty(
                        (2 * n, combined.shape[-1]), device=self.device, dtype=self.dtype
                    )
                    entries.append({"features": features, "weight": weights[j]})
                entries[j]["features"][2 * start:2 * end].copy_(combined)
                del combined, encoded
            del batch
        if self.cuda:
            torch.cuda.empty_cache()
        for entry in entries:
            entry["mean"] = self._finish_features(entry["features"])
            self._kernel_add(gram, entry["features"], entry["weight"])
        stream["entries"] = entries

    def _solve(self, gram, targets, ridge):
        n = len(gram)
        gram.diagonal().add_(ridge)
        if n <= 8192:
            lower = torch.linalg.cholesky(gram)
            return torch.cholesky_solve(targets, lower)

        block_size = 4096
        solution = targets.clone()
        starts = list(range(0, n, block_size))
        for start in starts:
            end = min(n, start + block_size)
            diagonal = gram[start:end, start:end]
            factor = torch.linalg.cholesky(diagonal)
            diagonal.copy_(factor)
            rhs = torch.linalg.solve_triangular(
                factor, solution[start:end], upper=False
            )
            solution[start:end].copy_(rhs)
            if end < n:
                panel = gram[end:, start:end]
                cross = torch.linalg.solve_triangular(
                    factor, panel.T.contiguous(), upper=False
                ).T
                panel.copy_(cross)
                del cross
                solution[end:].addmm_(panel, rhs, alpha=-1.0)
                for row in range(end, n, block_size):
                    stop = min(n, row + block_size)
                    gram[row:stop, end:stop].addmm_(
                        gram[row:stop, start:end],
                        gram[end:stop, start:end].T,
                        alpha=-1.0
                    )
            del factor, rhs

        for start in reversed(starts):
            end = min(n, start + block_size)
            if end < n:
                solution[start:end].addmm_(
                    gram[end:, start:end].T, solution[end:], alpha=-1.0
                )
            rhs = torch.linalg.solve_triangular(
                gram[start:end, start:end].T, solution[start:end], upper=True
            )
            solution[start:end].copy_(rhs)
        return solution

    def _configuration(self, n):
        if not self.cuda:
            self.positions4 = 11
            self.positions3 = 6
            self.fisher_positions = 6
            self.cov_dims = 32
            return (256, 384, 256)

        free, total = torch.cuda.mem_get_info()
        reserve = max(4 * 1024 ** 3, int(total * 0.10))
        available = free - reserve - 4 * 1024 ** 3
        candidates = (
            ((1024, 2048, 1280), 12, 8, 8, 64),
            ((896, 1664, 1024), 12, 7, 7, 56),
            ((768, 1408, 896), 11, 6, 7, 48),
            ((704, 1280, 832), 11, 6, 7, 48),
            ((640, 1152, 768), 11, 6, 6, 40),
            ((576, 1024, 640), 10, 6, 6, 40),
            ((512, 896, 576), 10, 6, 6, 32),
            ((448, 768, 512), 10, 6, 6, 32)
        )
        for settings, p4, p3, pf, cov in candidates:
            width = 4 * (
                (settings[0] + settings[1]) * p4 + settings[2] * p3
                + 2 * cov * (cov + 1)
            ) + 2 * pf * 24 * 49
            if 4 * n * width <= available:
                self.positions4 = p4
                self.positions3 = p3
                self.fisher_positions = pf
                self.cov_dims = cov
                return settings
        self.positions4 = 9
        self.positions3 = 6
        self.fisher_positions = 6
        self.cov_dims = 32
        return (384, 640, 448)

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
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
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
        self.opponent = torch.tensor(
            [
                [1 / math.sqrt(3), 1 / math.sqrt(2), 1 / math.sqrt(6)],
                [1 / math.sqrt(3), -1 / math.sqrt(2), 1 / math.sqrt(6)],
                [1 / math.sqrt(3), 0.0, -2 / math.sqrt(6)]
            ],
            dtype=torch.float32, device=self.device
        )
        self._prepare_views()
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        settings = self._configuration(n)
        specifications = [
            (5, (0.057, 0.083, 0.134, 0.047, 0.078)),
            ("gradient", (0.046, 0.069, 0.110, 0.040, 0.062)),
            (9, (0.061, 0.091, 0.034, 0.055)),
            ("color_gradient", (0.069, 0.105, 0.042, 0.065))
        ]
        total_weight = sum(sum(weights) for _, weights in specifications)
        for kind, weights in specifications:
            stream = self._learn_stream(images, kind, settings)
            stream["weights"] = tuple(w / total_weight for w in weights)
            self.models.append(stream)
            if self.cuda:
                torch.cuda.empty_cache()

        for stream in self.models:
            self._build_stream(images, stream, gram, stream["weights"])
            if self.cuda:
                torch.cuda.empty_cache()

        example = images[:1].clone()
        del images
        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False

        diagonal_mean = gram.diagonal().mean()
        ridge = float(diagonal_mean.item()) * 0.047 + 0.0005
        self.alpha = self._solve(gram, targets, ridge).contiguous()
        del gram, targets
        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True
            self._capture_prediction(example)
        else:
            self._predict_scores(example)
        return self

    def _predict_scores(self, images):
        b = images.shape[0]
        views = self._views(images)
        result = torch.zeros(
            (b, len(self.classes)), device=self.device, dtype=torch.float32
        )
        for stream in self.models:
            for entry, encoded in zip(stream["entries"], self._encode_stream(views, stream)):
                x = self._combine_views(encoded)
                x = self._normalize(x - entry["mean"]).to(self.dtype)
                similarity = (x @ entry["features"].T).float()
                kernel = self._kernel(similarity)
                kernel = kernel.reshape(b, 2, self.n_train, 2)
                averaged = kernel.sum((1, 3)).mul_(0.25)
                result.addmm_(averaged, self.alpha, alpha=entry["weight"])
                del x, similarity, kernel, averaged, encoded
        return result + self.prior

    def _capture_prediction(self, example):
        self._static_image = example.contiguous()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._predict_scores(self._static_image).argmax(1)
        stream.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._static_result = self._predict_scores(self._static_image).argmax(1)
        self._graph.replay()
        torch.cuda.synchronize(self.device)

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
        if self._graph is not None:
            if len(images) == 1:
                self._static_image.copy_(images)
                self._graph.replay()
                return self.classes[self._static_result.cpu().numpy()]
            predictions = torch.empty(len(images), device=self.device, dtype=torch.long)
            for i in range(len(images)):
                self._static_image.copy_(images[i:i + 1])
                self._graph.replay()
                predictions[i:i + 1].copy_(self._static_result)
            return self.classes[predictions.cpu().numpy()]
        predictions = [
            self._predict_scores(images[i:i + 1]).argmax(1)
            for i in range(len(images))
        ]
        return self.classes[torch.cat(predictions).cpu().numpy()]
