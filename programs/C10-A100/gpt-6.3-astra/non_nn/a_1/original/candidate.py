import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.models = []
        self._spatial_cache = {}
        self._view_cache = {}

    @staticmethod
    def _normalize(x, eps=1e-7):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)

    def _randperm(self, n):
        return torch.randperm(n, generator=self.rng, device=self.device)

    def _sample(self, x, count):
        x = x.reshape(-1, x.shape[-1])
        if x.shape[0] <= count:
            return x.float()
        idx = torch.randint(
            x.shape[0], (count,), generator=self.rng, device=self.device
        )
        return x.index_select(0, idx).float()

    def _pca(self, x, dims, power, regularization):
        x = x.float()
        mean = x.mean(0)
        centered = x - mean
        cov = (centered.T @ centered) / max(1, len(x) - 1)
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
        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            sizes = torch.zeros(count, device=self.device)
            ct = centers.T.contiguous().to(self.dtype)
            for start in range(0, len(x), 8192):
                xx = x[start:start + 8192]
                labels = (xh[start:start + 8192] @ ct).argmax(1)
                sums.index_add_(0, labels, xx)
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

    def _fit_dictionary(self, samples, dims, count, power, reg, beta):
        pca = self._pca(samples, dims, power, reg)
        x = self._normalize(self._project(samples, pca))
        centers = self._kmeans(x, count, 21)
        return {"pca": pca, "centers": centers, "beta": beta}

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
            b, (h - size) // stride + 1,
            (w - size) // stride + 1, size * size * c
        )

    def _raw(self, images, size):
        x = self._patches(images, size)
        shape = x.shape
        x = x.reshape(*shape[:-1], size * size, 3)
        mean = x.mean(-2, keepdim=True)
        x = x - mean
        contrast = x.square().mean((-1, -2), keepdim=True)
        x.mul_(torch.rsqrt(contrast + 0.035 ** 2))
        x.add_((mean - 0.48) * 0.65)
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
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]
        mag = (dx.square() + dy.square() + 1e-10).sqrt()
        unit = torch.stack((dx, dy), dim=-1) / mag[..., None]
        orient = (unit @ self.directions).clamp_min_(0).pow_(6)
        orient.mul_(mag[..., None])
        unsigned = orient[..., :6] + orient[..., 6:]
        features = torch.cat((orient * 0.75, unsigned), dim=-1)
        b = images.shape[0]
        features = features.reshape(b, 16, 2, 16, 2, -1).mean((2, 4))
        features = (features + 0.0002).sqrt()
        color = images.reshape(b, 16, 2, 16, 2, 3).mean((2, 4))
        color = (color - 0.48) * 0.24
        features = torch.cat((features, color), dim=-1)
        x = self._patches(features, 3)
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.0025)

    def _initial(self, images, kind):
        if kind == "gradient":
            return self._gradient(images)
        return self._raw(images, kind)

    def _pool_matrix(self, h, w, grid, sigma):
        key = (h, w, grid, sigma)
        if key in self._spatial_cache:
            return self._spatial_cache[key]
        yy = torch.arange(h, device=self.device, dtype=torch.float32) + 0.5
        xx = torch.arange(w, device=self.device, dtype=torch.float32) + 0.5
        cy = (
            torch.arange(grid, device=self.device, dtype=torch.float32) + 0.5
        ) * (h / grid)
        cx = (
            torch.arange(grid, device=self.device, dtype=torch.float32) + 0.5
        ) * (w / grid)
        wy = ((yy[None] - cy[:, None]) / (sigma * h / grid)).square()
        wx = ((xx[None] - cx[:, None]) / (sigma * w / grid)).square()
        wy = (-0.5 * wy).exp()
        wx = (-0.5 * wx).exp()
        wy.div_(wy.sum(1, keepdim=True))
        wx.div_(wx.sum(1, keepdim=True))
        matrix = (wy[:, None, :, None] * wx[None, :, None, :]).reshape(
            grid * grid, h * w
        )
        result = matrix.contiguous().to(self.dtype)
        self._spatial_cache[key] = result
        return result

    def _pool(self, x, grid, sigma):
        b, h, w, c = x.shape
        matrix = self._pool_matrix(h, w, grid, sigma)
        return torch.matmul(matrix, x.reshape(b, h * w, c).to(self.dtype))

    def _intermediate(self, x, grid):
        return self._pool(x, grid, 0.55).reshape(x.shape[0], grid, grid, -1)

    def _next_input(self, x, reduction, grid):
        x = self._intermediate(x, grid)
        x = self._project(x, reduction)
        x = self._patches(x, 3)
        return self._normalize(x, 0.002)

    def _fit_fisher(self, samples, dims, count, grid):
        pca = self._pca(samples, dims, 0.46, 0.08)
        z = self._project(samples, pca).clamp_(-5, 5)
        count = min(count, len(z))
        means = z[self._randperm(len(z))[:count]].clone()
        global_var = z.var(0, unbiased=False).clamp_min_(1e-4)
        var = global_var[None].expand(count, -1).clone()
        weights = torch.full((count,), 1.0 / count, device=self.device)
        z2 = z.square()
        for _ in range(28):
            inv = var.reciprocal()
            bias = weights.log() - 0.5 * (
                var.log() + means.square() * inv
            ).sum(1)
            logits = z @ (means * inv).T
            logits.addmm_(z2, inv.T, alpha=-0.5)
            logits.add_(bias)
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
            "grid": grid,
            "scale": weights.rsqrt()[None, None, :, None],
            "invstd": var.rsqrt()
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
        grid = model["grid"]
        matrix = self._pool_matrix(h, w, grid, 0.63).float()
        g = grid * grid
        k = q.shape[2]
        d = z.shape[2]
        weighted = matrix[None, :, :, None] * q[:, None, :, :]
        weighted = weighted.permute(0, 1, 3, 2).reshape(b, g * k, h * w)
        mass = weighted.sum(-1).reshape(b, g, k, 1)
        moments = torch.bmm(
            weighted.to(self.dtype),
            torch.cat((z, z2), dim=2).to(self.dtype)
        ).float().reshape(b, g, k, 2 * d)
        first, second = moments.split(d, dim=-1)
        mu = model["means"]
        var = model["var"]
        residual = first - mass * mu
        second = (second - 2 * mu * first + mass * mu.square()) / var - mass
        first = residual * model["invstd"]
        zero = mass - model["weights"][None, None, :, None]
        result = torch.cat(
            (zero, first, second * 0.70710678), dim=-1
        ) * model["scale"]
        result = result.sign() * result.abs().sqrt()
        result = self._normalize(result.reshape(b, g, -1))
        return result.reshape(b, -1) / grid

    def _descriptor(self, response, grid, sigma):
        pooled = self._pool(response, grid, sigma).float()
        pooled.clamp_min_(0).sqrt_()
        pooled = self._normalize(pooled)
        return pooled.reshape(response.shape[0], -1) / grid

    def _make_views(self, kind):
        if kind in self._view_cache:
            return self._view_cache[kind]

        shift = 1 if kind == "gradient" else 2
        specs = [
            (1.0, 0.0, 0.0, 0.32),
            (1.0, -shift, 0.0, 0.105),
            (1.0, shift, 0.0, 0.105),
            (1.0, 0.0, -shift, 0.105),
            (1.0, 0.0, shift, 0.105),
            (0.875, -0.75, -0.75, 0.075),
            (0.875, 0.75, 0.75, 0.075),
            (1.09375, -0.5, 0.5, 0.055),
            (1.09375, 0.5, -0.5, 0.055)
        ]
        if self.device.type == "cpu":
            specs = specs[:5]

        coords = torch.arange(32, device=self.device, dtype=torch.float32)
        indices = []
        coefficients = []
        weights = []

        def reflect(v):
            v = v.remainder(62)
            return torch.minimum(v, 62 - v)

        for scale, sy, sx, weight in specs:
            ys = reflect((coords - 15.5) * scale + 15.5 + sy)
            xs = reflect((coords - 15.5) * scale + 15.5 + sx)
            y0 = ys.floor().long()
            x0 = xs.floor().long()
            y1 = (y0 + 1).clamp_max(31)
            x1 = (x0 + 1).clamp_max(31)
            fy = ys - y0
            fx = xs - x0
            ids = torch.stack((
                y0[:, None] * 32 + x0[None, :],
                y0[:, None] * 32 + x1[None, :],
                y1[:, None] * 32 + x0[None, :],
                y1[:, None] * 32 + x1[None, :]
            ), dim=-1)
            coef = torch.stack((
                (1 - fy[:, None]) * (1 - fx[None, :]),
                (1 - fy[:, None]) * fx[None, :],
                fy[:, None] * (1 - fx[None, :]),
                fy[:, None] * fx[None, :]
            ), dim=-1)
            indices.append(ids)
            coefficients.append(coef)
            weights.append(weight)

        weights = torch.tensor(weights, device=self.device, dtype=torch.float32)
        weights.div_(weights.sum())
        result = (
            torch.stack(indices).reshape(-1),
            torch.stack(coefficients).reshape(1, len(specs), 1024, 4, 1),
            weights
        )
        self._view_cache[kind] = result
        return result

    def _augment(self, images, kind):
        indices, coefficients, weights = self._make_views(kind)
        b = len(images)
        v = len(weights)
        x = images.reshape(b, 1024, 3)
        x = x.index_select(1, indices).reshape(b, v, 1024, 4, 3)
        x = (x * coefficients).sum(3).reshape(b, v, 32, 32, 3)
        x = torch.stack((x, x.flip(3)), dim=1)
        return x.reshape(b * 2 * v, 32, 32, 3), weights

    def _learn_stream(self, images, kind, settings):
        sample_count = min(len(images), 2048 if self.device.type == "cuda" else 512)
        ids = self._randperm(len(images))[:sample_count]
        sample_images = images.index_select(0, ids).float().mul_(1.0 / 255.0)
        flip = torch.rand(
            (sample_count, 1, 1, 1), generator=self.rng, device=self.device
        ) < 0.5
        sample_images = torch.where(flip, sample_images.flip(2), sample_images)

        if kind == "gradient":
            dims, power, reg, beta = 88, 0.39, 0.12, 6.5
            middle_grid, last_grid = 12, 6
        elif kind == 5:
            dims, power, reg, beta = 64, 0.49, 0.09, 5.5
            middle_grid, last_grid = 14, 7
        else:
            dims, power, reg, beta = 120, 0.47, 0.075, 6.5
            middle_grid, last_grid = 12, 6

        stream = {
            "kind": kind,
            "middle_grid": middle_grid,
            "last_grid": last_grid,
            "layers": [],
            "reductions": [],
            "fisher": None,
            "middle_fisher": None,
            "entries": []
        }

        parts = []
        for start in range(0, sample_count, 64):
            local = self._initial(sample_images[start:start + 64], kind)
            parts.append(self._sample(local, 4096))
        samples = torch.cat(parts)
        del parts, local

        dictionary = self._fit_dictionary(
            samples, dims, settings[0], power, reg, beta
        )
        stream["layers"].append(dictionary)
        if kind in (5, "gradient"):
            stream["fisher"] = self._fit_fisher(samples, 24, 24, 3)
        del samples

        pooled_parts = []
        for start in range(0, sample_count, 48):
            x = self._initial(sample_images[start:start + 48], kind)
            r = self._responses(x, dictionary)
            pooled_parts.append(self._intermediate(r, middle_grid))
        del x, r
        pooled = torch.cat(pooled_parts)
        del pooled_parts

        reduction_dims = 128 if self.device.type == "cuda" else 64
        reduction = self._pca(
            self._sample(pooled, 90000), reduction_dims, 0.0, 0.0
        )
        stream["reductions"].append(reduction)

        parts = []
        for start in range(0, sample_count, 48):
            x = self._project(pooled[start:start + 48], reduction)
            local = self._normalize(self._patches(x, 3), 0.002)
            parts.append(self._sample(local, 2688))
        samples = torch.cat(parts)
        del parts, x, local

        dictionary2 = self._fit_dictionary(
            samples, 224, settings[1], 0.35, 0.28, 7.1
        )
        stream["layers"].append(dictionary2)
        stream["middle_fisher"] = self._fit_fisher(samples, 32, 24, 2)
        del samples

        pooled_parts = []
        for start in range(0, sample_count, 48):
            x = self._project(pooled[start:start + 48], reduction)
            local = self._normalize(self._patches(x, 3), 0.002)
            r = self._responses(local, dictionary2)
            pooled_parts.append(self._intermediate(r, last_grid))
        del pooled, x, local, r
        pooled = torch.cat(pooled_parts)
        del pooled_parts

        reduction2 = self._pca(
            self._sample(pooled, 75000), reduction_dims, 0.0, 0.0
        )
        stream["reductions"].append(reduction2)

        parts = []
        for start in range(0, sample_count, 48):
            x = self._project(pooled[start:start + 48], reduction2)
            local = self._normalize(self._patches(x, 3), 0.002)
            parts.append(self._sample(local, 1600))
        samples = torch.cat(parts)
        del parts, pooled, x, local

        dictionary3 = self._fit_dictionary(
            samples, 192, settings[2], 0.30, 0.40, 6.8
        )
        stream["layers"].append(dictionary3)
        return stream

    def _encode_stream(self, images, stream):
        kind = stream["kind"]
        x = self._initial(images, kind)
        if stream["fisher"] is not None:
            yield 0, self._fisher(x, stream["fisher"])

        r = self._responses(x, stream["layers"][0])
        del x
        yield 1, self._descriptor(r, 4, 0.57)

        local = self._next_input(
            r, stream["reductions"][0], stream["middle_grid"]
        )
        del r
        yield 2, self._fisher(local, stream["middle_fisher"])

        r = self._responses(local, stream["layers"][1])
        del local
        yield 3, self._descriptor(r, 4, 0.58)

        local = self._next_input(
            r, stream["reductions"][1], stream["last_grid"]
        )
        del r
        r = self._responses(local, stream["layers"][2])
        del local
        yield 4, self._descriptor(r, 3, 0.60)

    def _encode_averaged(self, images, stream):
        b = len(images)
        augmented, weights = self._augment(images, stream["kind"])
        v = len(weights)
        for group, encoded in self._encode_stream(augmented, stream):
            encoded = encoded.reshape(b * 2, v, -1)
            averaged = torch.matmul(weights, encoded)
            yield group, averaged

    def _finish_features(self, features):
        count = features.shape[0]
        mean = torch.zeros(features.shape[1], device=self.device)
        for start in range(0, count, 512):
            mean.add_(features[start:start + 512].float().sum(0))
        mean.div_(count)
        for start in range(0, count, 512):
            block = features[start:start + 512]
            x = block.float() - mean
            block.copy_(self._normalize(x))
        return mean

    def _build_stream(self, images, stream):
        n = len(images)
        batch_size = 8 if self.device.type == "cuda" else 2
        entries = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = images[start:end].float().mul_(1.0 / 255.0)
            for j, (group, encoded) in enumerate(
                self._encode_averaged(batch, stream)
            ):
                if start == 0:
                    features = torch.empty(
                        (2 * n, encoded.shape[-1]),
                        device=self.device,
                        dtype=self.dtype
                    )
                    entries.append({"features": features, "group": group})
                entries[j]["features"][2 * start:2 * end].copy_(encoded)

        for entry in entries:
            entry["mean"] = self._finish_features(entry["features"])
        stream["entries"] = entries

    def _entries(self):
        for stream in self.models:
            for entry in stream["entries"]:
                yield entry

    @staticmethod
    def _nonlinear(similarity):
        kernel = similarity.square()
        kernel.mul_(0.72)
        kernel.addcmul_(similarity, similarity.square(), value=0.28)
        return kernel

    @staticmethod
    def _flip_average(kernel, rows, cols):
        kernel = kernel.reshape(rows, 2, cols, 2)
        pooled = kernel[:, 0, :, 0] + kernel[:, 0, :, 1]
        pooled.add_(kernel[:, 1, :, 0])
        pooled.add_(kernel[:, 1, :, 1])
        return pooled.mul_(0.25)

    def _group_weights(self, profile):
        counts = [0] * 5
        for entry in self._entries():
            counts[entry["group"]] += 1
        total = sum(profile[i] for i in range(5) if counts[i])
        return [
            profile[i] / (total * counts[i]) if counts[i] else 0.0
            for i in range(5)
        ]

    def _validation_kernels(self, indices):
        m = len(indices)
        ids = torch.stack((2 * indices, 2 * indices + 1), dim=1).flatten()
        groups = [
            torch.zeros((2, m, m), device=self.device, dtype=torch.float32)
            for _ in range(5)
        ]
        for entry in self._entries():
            group = groups[entry["group"]]
            features = entry["features"].index_select(0, ids)
            ft = features.T
            for start in range(0, m, 512):
                end = min(start + 512, m)
                similarity = (features[2 * start:2 * end] @ ft).float()
                similarity.clamp_(-1, 1)
                group[0, start:end].add_(
                    self._flip_average(similarity, end - start, m)
                )
                nonlinear = self._nonlinear(similarity)
                group[1, start:end].add_(
                    self._flip_average(nonlinear, end - start, m)
                )
                del similarity, nonlinear
            del features, ft
        return groups

    def _select_kernel(self, targets):
        profiles = [
            (0.105, 0.235, 0.115, 0.355, 0.190),
            (0.065, 0.155, 0.105, 0.405, 0.270),
            (0.045, 0.120, 0.080, 0.415, 0.340),
            (0.125, 0.180, 0.185, 0.335, 0.175),
            (0.055, 0.245, 0.065, 0.440, 0.195)
        ]
        default = (self._group_weights(profiles[1]), 0.36, 0.045)
        n = len(targets)
        if self.device.type != "cuda" or n < 5000:
            return default

        free, total = torch.cuda.mem_get_info()
        reserve = max(4 * 1024 ** 3, int(total * 0.10))
        room = free - reserve + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        m = min(n, 10240, int(math.sqrt(max(0, room - 1600 * 1024 ** 2) / 64)))
        m = (m // 256) * 256
        if m < 4096:
            return default

        indices = self._randperm(n)[:m]
        train_count = (int(m * 0.80) // 256) * 256
        y = targets.index_select(0, indices)
        train_y = y[:train_count]
        valid_y = y[train_count:]
        groups = self._validation_kernels(indices)

        candidates = []
        losses = []
        torch.backends.cuda.matmul.allow_tf32 = False

        for profile in profiles:
            group_weights = self._group_weights(profile)
            base = torch.zeros_like(groups[0])
            for group, weight in zip(groups, group_weights):
                base.add_(group, alpha=weight)

            for linear in (0.20, 0.38, 0.58, 0.76):
                kernel = torch.lerp(base[1], base[0], linear)
                train = kernel[:train_count, :train_count]
                val = kernel[train_count:, :train_count]
                scale = train.diagonal().mean()
                for ridge in (0.025, 0.075):
                    regularized = train.clone()
                    regularized.diagonal().add_(scale * ridge + 0.0005)
                    lower, info = torch.linalg.cholesky_ex(
                        regularized, check_errors=False
                    )
                    alpha = torch.cholesky_solve(train_y, lower)
                    predictions = val @ alpha
                    dot = (predictions * valid_y).sum()
                    norm = predictions.square().sum().clamp_min(1e-8)
                    slope = (dot / norm).clamp(0.5, 3.0)
                    residual = predictions * slope - valid_y
                    loss = residual.square().sum(1).mean()
                    loss = torch.where(
                        info == 0, loss, torch.full_like(loss, float("inf"))
                    )
                    candidates.append((group_weights, linear, ridge))
                    losses.append(loss)
                    del regularized, lower, alpha, predictions, residual
                del kernel, train, val
            del base

        values = torch.stack(losses).cpu().numpy()
        del groups
        torch.backends.cuda.matmul.allow_tf32 = True
        finite = np.isfinite(values)
        if not finite.any():
            return default

        best = float(values[finite].min())
        factors = np.zeros(len(values), dtype=np.float64)
        factors[finite] = np.exp(-(values[finite] - best) / 0.0015)
        factors /= factors.sum()

        group_weights = np.zeros(5, dtype=np.float64)
        linear = 0.0
        log_ridge = 0.0
        for factor, (weights, mix, ridge) in zip(factors, candidates):
            group_weights += factor * np.asarray(weights)
            linear += factor * mix
            log_ridge += factor * math.log(ridge)

        group_weights = (
            0.88 * group_weights + 0.12 * np.asarray(default[0])
        )
        linear = 0.88 * linear + 0.12 * default[1]
        ridge = math.exp(log_ridge)
        return group_weights.tolist(), float(linear), float(ridge)

    def _kernel_add(self, gram, features, weight):
        n = gram.shape[0]
        ft = features.T
        step = 512 if self.device.type == "cuda" else 128
        linear = self.linear_mix
        for start in range(0, n, step):
            end = min(n, start + step)
            rows = features[2 * start:2 * end]
            similarity = (rows @ ft).float()
            similarity.clamp_(-1, 1)
            kernel = self._nonlinear(similarity)
            kernel.mul_(1.0 - linear)
            kernel.add_(similarity, alpha=linear)
            pooled = self._flip_average(kernel, end - start, n)
            gram[start:end].add_(pooled, alpha=weight)
            del similarity, kernel, pooled

    def _solve(self, gram, targets, ridge):
        n = gram.shape[0]
        gram.diagonal().add_(ridge)
        if n <= 8192:
            lower = torch.linalg.cholesky(gram)
            return torch.cholesky_solve(targets, lower)

        block = 4096
        solution = targets.clone()
        for start in range(0, n, block):
            end = min(start + block, n)
            diagonal = gram[start:end, start:end]
            lower = torch.linalg.cholesky(diagonal)
            diagonal.copy_(lower)
            y = torch.linalg.solve_triangular(
                lower, solution[start:end], upper=False
            )
            solution[start:end].copy_(y)

            if end < n:
                panel = gram[end:, start:end]
                cross = torch.linalg.solve_triangular(
                    lower, panel.T.contiguous(), upper=False
                ).T.contiguous()
                panel.copy_(cross)
                solution[end:].addmm_(cross, y, alpha=-1.0)
                for row in range(end, n, block):
                    last = min(row + block, n)
                    gram[row:last, end:last].addmm_(
                        cross[row - end:last - end],
                        cross[:last - end].T,
                        alpha=-1.0
                    )
                del cross, panel
            del lower, y

        last_start = ((n - 1) // block) * block
        for start in range(last_start, -1, -block):
            end = min(start + block, n)
            rhs = solution[start:end]
            if end < n:
                rhs.addmm_(
                    gram[end:, start:end].T, solution[end:], alpha=-1.0
                )
            result = torch.linalg.solve_triangular(
                gram[start:end, start:end].T, rhs, upper=True
            )
            rhs.copy_(result)
        return solution

    def _choose_settings(self, n):
        if self.device.type != "cuda":
            return (256, 384, 256)
        free, total = torch.cuda.mem_get_info()
        reserve = max(4 * 1024 ** 3, int(total * 0.10))
        available = free - reserve
        options = [
            (1024, 2048, 1536),
            (896, 1664, 1152),
            (768, 1280, 896),
            (640, 1152, 896),
            (640, 1024, 768),
            (512, 896, 640),
            (448, 768, 512),
            (384, 640, 448)
        ]
        for c1, c2, c3 in options:
            dimensions = (
                3 * (16 * c1 + 16 * c2 + 9 * c3)
                + 2 * 9 * 24 * 49
                + 3 * 4 * 24 * 65
            )
            bank_bytes = 4 * n * dimensions
            gram_bytes = 4 * n * n
            workspace = max(3 * 1024 ** 3, 4 * n * 4096 * 3 + 1024 ** 3)
            if bank_bytes + gram_bytes + workspace <= available:
                return (c1, c2, c3)
        return options[-1]

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.models = []
        self._spatial_cache = {}
        self._view_cache = {}
        self.alpha = None

        if self.device.type == "cuda":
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
        labels = torch.as_tensor(
            inverse, device=self.device, dtype=torch.long
        )
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, labels[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)

        angles = torch.arange(12, device=self.device, dtype=torch.float32)
        angles.mul_(math.pi / 6)
        self.directions = torch.stack((angles.cos(), angles.sin()), dim=0)
        settings = self._choose_settings(n)

        for kind in (5, "gradient", 9):
            stream = self._learn_stream(images, kind, settings)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self._build_stream(images, stream)
            self.models.append(stream)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        warmup = images[:1].clone()
        del images
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        group_weights, self.linear_mix, self.ridge_ratio = self._select_kernel(
            targets
        )
        for entry in self._entries():
            entry["weight"] = float(group_weights[entry["group"]])

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        for entry in self._entries():
            self._kernel_add(gram, entry["features"], entry["weight"])

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False

        ridge = float(gram.diagonal().mean().item()) * self.ridge_ratio + 0.0005
        self.alpha = self._solve(gram, targets, ridge).contiguous()
        del gram, targets

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True

        for entry in self._entries():
            features = entry["features"]
            weight = entry["weight"]
            linear_weights = torch.zeros(
                (features.shape[1], len(self.classes)),
                device=self.device, dtype=torch.float32
            )
            for start in range(0, n, 512):
                end = min(start + 512, n)
                block = features[2 * start:2 * end].float()
                block = block.reshape(end - start, 2, -1).mean(1)
                linear_weights.addmm_(block.T, self.alpha[start:end])
            entry["linear_weights"] = linear_weights.mul_(
                weight * self.linear_mix
            )

        self._predict_scores(warmup)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return self

    def _predict_scores(self, images):
        b = len(images)
        images = images.float().mul_(1.0 / 255.0)
        result = torch.zeros(
            (b, len(self.classes)), device=self.device, dtype=torch.float32
        )
        for stream in self.models:
            for entry, (_, encoded) in zip(
                stream["entries"], self._encode_averaged(images, stream)
            ):
                x = self._normalize(encoded - entry["mean"])
                x = x.to(self.dtype)
                averaged_x = x.float().reshape(b, 2, -1).mean(1)
                result.addmm_(averaged_x, entry["linear_weights"])

                similarity = (x @ entry["features"].T).float()
                similarity.clamp_(-1, 1)
                kernel = self._nonlinear(similarity)
                averaged = self._flip_average(kernel, b, self.n_train)
                result.addmm_(
                    averaged, self.alpha,
                    alpha=entry["weight"] * (1.0 - self.linear_mix)
                )
                del similarity, kernel, averaged
        return result + self.prior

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
        predictions = []
        for i in range(len(images)):
            scores = self._predict_scores(images[i:i + 1])
            predictions.append(scores.argmax(1))
        return self.classes[torch.cat(predictions).cpu().numpy()]
