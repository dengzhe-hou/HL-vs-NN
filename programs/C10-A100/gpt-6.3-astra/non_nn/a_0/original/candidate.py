import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.models = []
        self._spatial_cache = {}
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
        idx = torch.randint(
            x.shape[0], (count,), generator=self.rng, device=self.device
        )
        return x.index_select(0, idx).float()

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
        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            sizes = torch.zeros(count, device=self.device)
            ct = centers.T.contiguous().to(self.dtype)
            for start in range(0, len(x), 8192):
                xx = x[start:start + 8192]
                labels = (xh[start:start + 8192] @ ct).argmax(1)
                sums.index_add_(0, labels, xx)
                sizes.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
            replacement = x[torch.randint(
                len(x), (count,), generator=self.rng, device=self.device
            )]
            centers = torch.where(
                (sizes < 0.5)[:, None], replacement, self._normalize(sums)
            )
        return centers.T.contiguous().to(self.dtype)

    def _fit_dictionary(self, samples, dims, count, power, reg, beta):
        pca = self._pca(samples, dims, power, reg)
        z = self._normalize(self._project(samples, pca))
        centers = self._kmeans(z, count, 20)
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
        x = x * torch.rsqrt(contrast + 0.035 ** 2)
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
        unit = torch.stack((dx, dy), dim=-1) / mag[..., None]
        orient = (unit @ self.directions).clamp_min_(0).pow_(6)
        orient = orient * mag[..., None]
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

    def _texture(self, images):
        r, g, b = images.unbind(-1)
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        u = (r - g) * 0.7
        v = (b - 0.5 * (r + g)) * 0.6
        opponent = torch.stack((gray, u, v), dim=-1)

        dx = opponent[:, 1:-1, 2:] - opponent[:, 1:-1, :-2]
        dy = opponent[:, 2:, 1:-1] - opponent[:, :-2, 1:-1]
        center = opponent[:, 1:-1, 1:-1]
        lap = (
            opponent[:, 1:-1, 2:] + opponent[:, 1:-1, :-2]
            + opponent[:, 2:, 1:-1] + opponent[:, :-2, 1:-1]
            - 4.0 * center
        )
        gx = dx[..., 0]
        gy = dy[..., 0]
        mag = (gx.square() + gy.square() + 1e-8).sqrt()
        orient = (
            torch.stack((gx, gy), dim=-1) @ self.texture_directions
        ).clamp_min_(0)
        orient = orient.square() / (mag[..., None] + 0.012)
        features = torch.cat((
            orient,
            dx[..., 1:] * 0.65,
            dy[..., 1:] * 0.65,
            lap * 0.55,
            mag[..., None],
        ), dim=-1)
        n = features.shape[0]
        features = features.reshape(n, 15, 2, 15, 2, -1).mean((2, 4))
        features = features.sign() * (
            (features.abs() + 0.0004).sqrt() - 0.02
        )
        color = center.reshape(n, 15, 2, 15, 2, 3).mean((2, 4))
        color = torch.stack((
            (color[..., 0] - 0.48) * 0.13,
            color[..., 1] * 0.36,
            color[..., 2] * 0.36,
        ), dim=-1)
        features = torch.cat((features, color), dim=-1)
        x = self._patches(features, 4)
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.0016)

    def _initial(self, images, kind):
        if kind == "gradient":
            return self._gradient(images)
        if kind == "texture":
            return self._texture(images)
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
        wy = wy / wy.sum(1, keepdim=True)
        wx = wx / wx.sum(1, keepdim=True)
        result = (
            wy[:, None, :, None] * wx[None, :, None, :]
        ).reshape(gh * gw, h * w).contiguous().to(self.dtype)
        self._spatial_cache[key] = result
        return result

    def _pool(self, x, grid, sigma):
        b, h, w, c = x.shape
        matrix = self._pool_matrix(h, w, grid, grid, sigma)
        return torch.matmul(matrix, x.reshape(b, h * w, c).to(self.dtype))

    def _intermediate(self, x, grid):
        pooled = self._pool(x, grid, 0.55)
        return pooled.reshape(x.shape[0], grid, grid, -1)

    def _next_input(self, x, reduction, grid):
        x = self._intermediate(x, grid)
        x = self._project(x, reduction)
        x = self._patches(x, 3)
        return self._normalize(x, 0.002)

    def _fit_fisher(self, samples):
        pca = self._pca(samples, 24, 0.46, 0.08)
        z = self._project(samples, pca).clamp_(-5, 5)
        z2 = z.square()
        count = min(24, len(z))
        means = z[self._randperm(len(z))[:count]].clone()
        global_var = z.var(0, unbiased=False).clamp_min(1e-4)
        var = global_var[None].expand(count, -1).clone()
        weights = torch.full((count,), 1.0 / count, device=self.device)
        for _ in range(25):
            inv = var.reciprocal()
            bias = weights.log() - 0.5 * (
                var.log() + means.square() * inv
            ).sum(1)
            logits = z @ (means * inv).T - 0.5 * z2 @ inv.T + bias
            q = torch.softmax(logits, dim=1)
            masses = q.sum(0).clamp_min_(1e-5)
            means = (q.T @ z) / masses[:, None]
            var = (q.T @ z2) / masses[:, None] - means.square()
            var = torch.maximum(var, 0.045 * global_var[None])
            weights = (masses + 2) / (masses.sum() + 2 * count)
        inv = var.reciprocal()
        bias = weights.log() - 0.5 * (
            var.log() + means.square() * inv
        ).sum(1)
        return {
            "pca": pca,
            "means": means,
            "var": var,
            "weights": weights,
            "linear": (means * inv).T.contiguous(),
            "quadratic": (-0.5 * inv).T.contiguous(),
            "bias": bias,
            "scale": weights.rsqrt()[None, None, :, None],
            "stdinv": var.rsqrt(),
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
        matrix = self._pool_matrix(h, w, 3, 3, 0.64).float()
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
        var = model["var"]
        residual = first - mass * mu
        second = (second - 2 * mu * first + mass * mu.square()) / var - mass
        first = residual * model["stdinv"]
        zero = mass - model["weights"][None, None, :, None]
        result = torch.cat(
            (zero, first, second * 0.70710678), dim=-1
        ) * model["scale"]
        result = result.sign() * result.abs().sqrt()
        return self._normalize(result.reshape(b, 9, -1)).flatten(1)

    def _descriptor(self, response, grid, sigma):
        pooled = self._pool(response, grid, sigma).float()
        pooled = pooled.clamp_min_(0).sqrt_()
        return self._normalize(pooled).flatten(1)

    def _learn_stream(self, images, kind, settings):
        sample_count = min(len(images), 2048 if self.device.type == "cuda" else 384)
        ids = self._randperm(len(images))[:sample_count]
        sample_images = images.index_select(0, ids).float().mul_(1.0 / 255.0)
        flip = torch.rand(
            (sample_count, 1, 1, 1), generator=self.rng, device=self.device
        ) < 0.5
        sample_images = torch.where(flip, sample_images.flip(2), sample_images)

        if kind == "gradient":
            dims, power, reg, beta = 80, 0.39, 0.12, 6.5
            middle_grid, last_grid, first_grid = 12, 6, 4
        elif kind == "texture":
            dims, power, reg, beta = 112, 0.40, 0.14, 6.7
            middle_grid, last_grid, first_grid = 11, 6, 3
        elif kind == 5:
            dims, power, reg, beta = 64, 0.49, 0.09, 5.5
            middle_grid, last_grid, first_grid = 14, 7, 4
        else:
            dims, power, reg, beta = 112, 0.47, 0.075, 6.5
            middle_grid, last_grid, first_grid = 12, 6, 3

        stream = {
            "kind": kind,
            "middle_grid": middle_grid,
            "last_grid": last_grid,
            "first_grid": first_grid,
            "layers": [],
            "reductions": [],
            "fisher": None,
            "entries": [],
        }
        parts = []
        for start in range(0, sample_count, 64):
            local = self._initial(sample_images[start:start + 64], kind)
            parts.append(self._sample(local, 4608))
        samples = torch.cat(parts)
        del parts, local
        dictionary = self._fit_dictionary(
            samples, dims, settings[0], power, reg, beta
        )
        stream["layers"].append(dictionary)
        if kind in (5, "gradient"):
            stream["fisher"] = self._fit_fisher(samples)
        del samples

        chunk = 48 if self.device.type == "cuda" else 12
        pooled_samples = []
        for start in range(0, sample_count, chunk):
            x = self._initial(sample_images[start:start + chunk], kind)
            r = self._responses(x, dictionary)
            pooled_samples.append(self._sample(
                self._intermediate(r, middle_grid), 2048
            ))
        reduction = self._pca(torch.cat(pooled_samples), 112, 0.025, 0.1)
        stream["reductions"].append(reduction)
        del pooled_samples, x, r

        parts = []
        for start in range(0, sample_count, chunk):
            x = self._initial(sample_images[start:start + chunk], kind)
            r = self._responses(x, dictionary)
            local = self._next_input(r, reduction, middle_grid)
            parts.append(self._sample(local, 2816))
        samples = torch.cat(parts)
        del parts, local, x, r
        dictionary2 = self._fit_dictionary(
            samples, 224, settings[1], 0.35, 0.28, 7.1
        )
        stream["layers"].append(dictionary2)
        del samples

        pooled_samples = []
        for start in range(0, sample_count, chunk):
            x = self._initial(sample_images[start:start + chunk], kind)
            r = self._responses(x, dictionary)
            local = self._next_input(r, reduction, middle_grid)
            r = self._responses(local, dictionary2)
            pooled_samples.append(self._sample(
                self._intermediate(r, last_grid), 1536
            ))
        reduction2 = self._pca(torch.cat(pooled_samples), 112, 0.025, 0.1)
        stream["reductions"].append(reduction2)
        del pooled_samples, local, x, r

        parts = []
        for start in range(0, sample_count, chunk):
            x = self._initial(sample_images[start:start + chunk], kind)
            r = self._responses(x, dictionary)
            local = self._next_input(r, reduction, middle_grid)
            r = self._responses(local, dictionary2)
            local = self._next_input(r, reduction2, last_grid)
            parts.append(self._sample(local, 1536))
        samples = torch.cat(parts)
        del parts, local, x, r
        dictionary3 = self._fit_dictionary(
            samples, 192, settings[2], 0.30, 0.40, 6.7
        )
        stream["layers"].append(dictionary3)
        return stream

    def _make_augmentation(self):
        views = [
            (1.0, 0.0, 0.0, 0.32),
            (1.0, -2.0, 0.0, 0.065),
            (1.0, 2.0, 0.0, 0.065),
            (1.0, 0.0, -2.0, 0.065),
            (1.0, 0.0, 2.0, 0.065),
            (0.875, -1.5, -1.5, 0.07),
            (0.875, -1.5, 1.5, 0.07),
            (0.875, 1.5, -1.5, 0.07),
            (0.875, 1.5, 1.5, 0.07),
            (1.09375, -0.75, -0.75, 0.035),
            (1.09375, -0.75, 0.75, 0.035),
            (1.09375, 0.75, -0.75, 0.035),
            (1.09375, 0.75, 0.75, 0.035),
        ]
        if self.device.type != "cuda":
            views = views[:5]
        axis = torch.arange(32, device=self.device, dtype=torch.float32)
        matrices_y = []
        matrices_x = []
        weights = []
        for scale, sy, sx, weight in views:
            for offset, matrices in ((sy, matrices_y), (sx, matrices_x)):
                coord = (axis - 15.5) * scale + 15.5 + offset
                coord = torch.where(coord < 0, -coord, coord)
                coord = torch.where(coord > 31, 62 - coord, coord)
                distance = (coord[:, None] - axis[None, :]).abs()
                a = -0.5
                d2 = distance.square()
                d3 = d2 * distance
                inner = (a + 2) * d3 - (a + 3) * d2 + 1
                outer = a * d3 - 5 * a * d2 + 8 * a * distance - 4 * a
                m = torch.where(
                    distance <= 1, inner,
                    torch.where(distance < 2, outer, torch.zeros_like(distance))
                )
                m = m / m.sum(1, keepdim=True)
                matrices.append(m)
            weights.append(weight)
        self.aug_y = torch.stack(matrices_y).contiguous()
        self.aug_x = torch.stack(matrices_x).transpose(-1, -2).contiguous()
        self.aug_weights = torch.tensor(
            weights, device=self.device, dtype=torch.float32
        )
        self.aug_weights.div_(self.aug_weights.sum())
        self.num_views = len(views)

    def _augment(self, images):
        b = images.shape[0]
        x = images.float().mul_(1.0 / 255.0)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = torch.matmul(
            self.aug_y[None, :, None], x[:, None]
        )
        x = torch.matmul(x, self.aug_x[None, :, None])
        x = x.clamp_(0.0, 1.0).permute(0, 1, 3, 4, 2)
        x = torch.stack((x, x.flip(3)), dim=1)
        return x.reshape(b * 2 * self.num_views, 32, 32, 3)

    def _average_views(self, encoded):
        x = encoded.reshape(-1, self.num_views, encoded.shape[-1])
        return torch.matmul(self.aug_weights, x)

    def _encode_stream(self, images, stream):
        x = self._initial(images, stream["kind"])
        if stream["fisher"] is not None:
            yield self._average_views(self._fisher(x, stream["fisher"]))

        r = self._responses(x, stream["layers"][0])
        del x
        yield self._average_views(
            self._descriptor(r, stream["first_grid"], 0.59)
        )

        local = self._next_input(
            r, stream["reductions"][0], stream["middle_grid"]
        )
        del r
        r = self._responses(local, stream["layers"][1])
        del local
        yield self._average_views(self._descriptor(r, 4, 0.59))

        local = self._next_input(
            r, stream["reductions"][1], stream["last_grid"]
        )
        del r
        r = self._responses(local, stream["layers"][2])
        del local
        yield self._average_views(self._descriptor(r, 3, 0.62))

    @staticmethod
    def _kernel(similarity):
        similarity.clamp_(-1, 1)
        kernel = similarity.square()
        kernel.mul_(0.46)
        kernel.addcmul_(similarity, similarity.square(), value=0.23)
        kernel.add_(similarity, alpha=0.28)
        kernel.addcmul_(
            similarity.square(), similarity.square(), value=0.03
        )
        return kernel

    def _kernel_add(self, gram, features, weight):
        n = gram.shape[0]
        step = 512 if self.device.type == "cuda" else 128
        for start in range(0, n, step):
            end = min(n, start + step)
            rows = features[2 * start:2 * end]
            similarity = (rows @ features[:2 * end].T).float()
            kernel = self._kernel(similarity)
            kernel = kernel.reshape(end - start, 2, end, 2)
            pooled = kernel[:, 0, :, 0] + kernel[:, 0, :, 1]
            pooled.add_(kernel[:, 1, :, 0])
            pooled.add_(kernel[:, 1, :, 1])
            gram[start:end, :end].add_(pooled, alpha=0.25 * weight)
            del similarity, kernel, pooled

    def _finish_features(self, features):
        count = features.shape[0]
        mean = torch.zeros(features.shape[1], device=self.device)
        for start in range(0, count, 1024):
            mean.add_(features[start:start + 1024].float().sum(0))
        mean.div_(count)
        for start in range(0, count, 1024):
            block = features[start:start + 1024]
            x = block.float() - mean
            block.copy_(self._normalize(x).to(self.dtype))
        return mean

    def _build_stream(self, images, stream, gram, weights):
        n = len(images)
        batch_size = 6 if self.device.type == "cuda" else 2
        entries = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = self._augment(images[start:end])
            for j, encoded in enumerate(self._encode_stream(batch, stream)):
                if start == 0:
                    features = torch.empty(
                        (2 * n, encoded.shape[-1]),
                        device=self.device, dtype=self.dtype
                    )
                    entries.append({
                        "features": features,
                        "weight": weights[j],
                    })
                entries[j]["features"][2 * start:2 * end].copy_(encoded)
        del batch, encoded
        for entry in entries:
            entry["mean"] = self._finish_features(entry["features"])
            self._kernel_add(gram, entry["features"], entry["weight"])
        stream["entries"] = entries

    def _solve(self, gram, targets, ridge):
        n = gram.shape[0]
        gram.diagonal().add_(ridge)
        block = 4096 if self.device.type == "cuda" else 1024
        y = targets.clone()

        for start in range(0, n, block):
            end = min(n, start + block)
            diagonal = gram[start:end, start:end]
            factor = torch.linalg.cholesky(diagonal)
            diagonal.copy_(factor)
            rhs = torch.linalg.solve_triangular(
                factor, y[start:end], upper=False
            )
            y[start:end].copy_(rhs)

            if end < n:
                panel = gram[end:, start:end]
                for low in range(end, n, block):
                    high = min(n, low + block)
                    cross = torch.linalg.solve_triangular(
                        factor,
                        gram[low:high, start:end].T.contiguous(),
                        upper=False
                    ).T
                    gram[low:high, start:end].copy_(cross)
                    del cross
                y[end:].addmm_(panel, rhs, beta=1.0, alpha=-1.0)
                for low in range(end, n, block):
                    high = min(n, low + block)
                    gram[low:high, end:high].addmm_(
                        gram[low:high, start:end],
                        gram[end:high, start:end].T,
                        beta=1.0, alpha=-1.0
                    )
            del factor, rhs

        alpha = torch.empty_like(y)
        for start in reversed(range(0, n, block)):
            end = min(n, start + block)
            rhs = y[start:end].clone()
            if end < n:
                rhs.addmm_(
                    gram[end:, start:end].T,
                    alpha[end:],
                    beta=1.0, alpha=-1.0
                )
            alpha[start:end].copy_(torch.linalg.solve_triangular(
                gram[start:end, start:end].T, rhs, upper=True
            ))
        return alpha.contiguous()

    def _choose_settings(self, n):
        if self.device.type != "cuda":
            return (192, 256, 192), 3

        free, total = torch.cuda.mem_get_info()
        reserve = max(4 * 1024 ** 3, int(total * 0.10))
        available = free - reserve
        workspace = int(2.7 * 1024 ** 3)

        choices = [
            ((1024, 1792, 1408), 4),
            ((896, 1536, 1280), 4),
            ((768, 1280, 1024), 4),
            ((704, 1152, 896), 4),
            ((640, 1088, 832), 4),
            ((640, 1024, 768), 4),
            ((576, 960, 704), 4),
            ((640, 1024, 768), 3),
            ((512, 768, 512), 3),
            ((384, 640, 448), 3),
            ((256, 384, 256), 3),
        ]
        for settings, streams in choices:
            a, b, c = settings
            first_cells = 32 + 9 * (streams - 2)
            dim = 2 * 9 * 24 * 49
            dim += first_cells * a + streams * (16 * b + 9 * c)
            bank_bytes = 4 * n * dim
            if bank_bytes + workspace < available:
                return settings, streams
        raise MemoryError("Insufficient GPU memory for the training feature bank")

    def _predict_scores(self, images):
        batch = self._augment(images)
        result = torch.zeros(
            (images.shape[0], len(self.classes)),
            device=self.device, dtype=torch.float32
        )
        for stream in self.models:
            for entry, encoded in zip(
                stream["entries"], self._encode_stream(batch, stream)
            ):
                x = self._normalize(encoded - entry["mean"]).to(self.dtype)
                similarity = (x @ entry["features"].T).float()
                kernel = self._kernel(similarity)
                kernel = kernel.reshape(images.shape[0], 2, self.n_train, 2)
                averaged = kernel.sum((1, 3)).mul_(0.25)
                result.addmm_(averaged, self.alpha, alpha=entry["weight"])
                del similarity, kernel, averaged
        return result + self.prior

    def _prepare_inference(self, sample):
        self._graph = None
        if self.device.type != "cuda":
            self._predict_scores(sample)
            return
        torch.cuda.empty_cache()
        self._static_input = sample.clone().contiguous()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._predict_scores(self._static_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._static_output = self._predict_scores(
                self._static_input
            ).argmax(1)
        self._graph = graph
        self._graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self._graph = None
        self.models = []
        self._spatial_cache = {}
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
            np.ascontiguousarray(X_train),
            device=self.device, dtype=torch.uint8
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
        angles = torch.arange(8, device=self.device, dtype=torch.float32)
        angles.mul_(math.pi / 4)
        self.texture_directions = torch.stack(
            (angles.cos(), angles.sin()), dim=0
        )
        self._make_augmentation()
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        settings, stream_count = self._choose_settings(n)

        specifications = [
            (5, (0.060, 0.080, 0.135, 0.080)),
            ("gradient", (0.048, 0.068, 0.112, 0.070)),
            (9, (0.057, 0.098, 0.058)),
            ("texture", (0.042, 0.060, 0.032)),
        ][:stream_count]
        total_weight = sum(sum(weights) for _, weights in specifications)

        for kind, weights in specifications:
            stream = self._learn_stream(images, kind, settings)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            weights = tuple(w / total_weight for w in weights)
            self._build_stream(images, stream, gram, weights)
            self.models.append(stream)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        sample = images[:1].clone()
        del images
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False

        diagonal_mean = gram.diagonal().mean()
        ridge = float(diagonal_mean.item()) * 0.040 + 0.0005
        self.alpha = self._solve(gram, targets, ridge)
        del gram, targets, labels
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True

        self._prepare_inference(sample)
        return self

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
                self._static_input.copy_(images[i:i + 1])
                self._graph.replay()
                predictions[i:i + 1].copy_(self._static_output)
        else:
            for i in range(len(images)):
                predictions[i:i + 1].copy_(
                    self._predict_scores(images[i:i + 1]).argmax(1)
                )
        return self.classes[predictions.cpu().numpy()]
