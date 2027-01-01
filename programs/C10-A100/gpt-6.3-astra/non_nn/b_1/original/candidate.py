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
        return torch.randperm(n, generator=self.rng, device=self.device)

    @staticmethod
    def _normalize(x, eps=1e-7):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)

    def _sample(self, x, count):
        x = x.reshape(-1, x.shape[-1])
        if len(x) <= count:
            return x.float()
        ids = torch.randint(
            len(x), (count,), device=self.device, generator=self.rng
        )
        return x.index_select(0, ids).float()

    def _pca(self, samples, dimensions, power, regularization):
        samples = samples.float()
        mean = samples.mean(0)
        x = samples - mean
        cov = (x.T @ x) / max(1, len(x) - 1)
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0).clamp_min_(0)
        vectors = vectors.flip(1)
        dimensions = min(dimensions, len(values))
        floor = values.mean().clamp_min(1e-8) * regularization
        scales = (values[:dimensions] + floor + 1e-10).pow(-power)
        transform = vectors[:, :dimensions] * scales
        return mean.contiguous(), transform.contiguous()

    @staticmethod
    def _project(x, pca):
        return (x.float() - pca[0]) @ pca[1]

    def _kmeans(self, x, count, iterations):
        x = self._normalize(x.float())
        count = min(count, len(x))
        centers = x[self._randperm(len(x))[:count]].clone()
        xh = x.to(self.dtype)
        step = 16384 if self.cuda else 2048
        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            sizes = torch.zeros(count, device=self.device)
            ct = centers.T.contiguous().to(self.dtype)
            for start in range(0, len(x), step):
                end = min(len(x), start + step)
                ids = (xh[start:end] @ ct).argmax(1)
                sums.index_add_(0, ids, x[start:end])
                sizes.index_add_(
                    0, ids, torch.ones_like(ids, dtype=torch.float32)
                )
            replacement = x[torch.randint(
                len(x), (count,), device=self.device, generator=self.rng
            )]
            centers = torch.where(
                (sizes < 0.5)[:, None], replacement, self._normalize(sums)
            )
        return centers.T.contiguous().to(self.dtype)

    def _fit_dictionary(self, samples, dims, count, power, reg, beta):
        pca = self._pca(samples, dims, power, reg)
        x = self._normalize(self._project(samples, pca))
        centers = self._kmeans(x, count, 23 if self.cuda else 10)
        return {
            "pca": pca,
            "centers": centers,
            "beta": beta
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
        patches = x.unfold(1, size, stride).unfold(2, size, stride)
        return patches.permute(0, 1, 2, 4, 5, 3).reshape(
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
        x.mul_(torch.rsqrt(contrast + 0.035 ** 2))
        x.add_((mean - 0.48) * 0.65)
        return x.reshape(shape)

    def _gradient_cells(self, images):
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
        b = len(images)
        features = features.reshape(b, 16, 2, 16, 2, -1).mean((2, 4))
        features.add_(0.0002).sqrt_()
        color = images.reshape(b, 16, 2, 16, 2, 3).mean((2, 4))
        color = (color - 0.48) * 0.24
        return torch.cat((features, color), dim=-1)

    def _gradient(self, images):
        x = self._patches(self._gradient_cells(images), 3)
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
        cy = (
            torch.arange(gh, device=self.device, dtype=torch.float32) + 0.5
        ) * (h / gh)
        cx = (
            torch.arange(gw, device=self.device, dtype=torch.float32) + 0.5
        ) * (w / gw)
        wy = ((yy[None] - cy[:, None]) / (sigma * h / gh)).square()
        wx = ((xx[None] - cx[:, None]) / (sigma * w / gw)).square()
        wy = (-0.5 * wy).exp()
        wx = (-0.5 * wx).exp()
        wy.div_(wy.sum(1, keepdim=True))
        wx.div_(wx.sum(1, keepdim=True))
        m = (wy[:, None, :, None] * wx[None, :, None, :]).reshape(
            gh * gw, h * w
        )
        m = m.contiguous().to(self.dtype)
        self._spatial_cache[key] = m
        return m

    def _pool(self, x, grid, sigma):
        b, h, w, c = x.shape
        matrix = self._pool_matrix(h, w, grid, grid, sigma)
        return torch.matmul(matrix, x.reshape(b, h * w, c).to(self.dtype))

    def _intermediate(self, x, grid, power):
        p = self._pool(x, grid, 0.56)
        if power:
            p = p.float().clamp_min_(0).add_(1e-5).sqrt_()
        return p.reshape(len(x), grid, grid, -1)

    def _reduced_map(self, x, reduction, grid, power, images=None):
        x = self._intermediate(x, grid, power)
        x = self._project(x, reduction)
        if images is not None:
            cells = self._gradient_cells(images)
            cells = (
                cells[:, :-1, :-1]
                + cells[:, 1:, :-1]
                + cells[:, :-1, 1:]
                + cells[:, 1:, 1:]
            ) * 0.25
            cells = self._normalize(cells - self.gradient_mean, 0.004)
            x = torch.cat((self._normalize(x, 0.002), cells * 0.58), dim=-1)
        return x

    def _next_input(self, x, reduction, grid, power, images=None):
        x = self._reduced_map(x, reduction, grid, power, images)
        return self._normalize(self._patches(x, 3), 0.002)

    def _fit_fisher(self, samples):
        pca = self._pca(samples, 24, 0.46, 0.08)
        z = self._project(samples, pca).clamp_(-5, 5)
        count = min(24, len(z))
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
            logits = z @ (means * inv).T - 0.5 * (z2 @ inv.T) + bias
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
            "stdinv": torch.rsqrt(var)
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
        result = torch.cat((zero, first, second * 0.70710678), dim=-1)
        result.mul_(model["scale"])
        result = result.sign() * result.abs().sqrt()
        result = result.reshape(b, 9, -1)
        return self._normalize(result).reshape(b, -1)

    def _descriptor(self, response, grid, sigma):
        pooled = self._pool(response, grid, sigma).float()
        pooled.clamp_min_(0).sqrt_()
        pooled = self._normalize(pooled)
        if grid == 4:
            pooled = pooled.reshape(len(response), 2, 2, 2, 2, -1)
            pooled = pooled.permute(0, 1, 3, 2, 4, 5)
        return pooled.reshape(len(response), -1)

    def _learn_stream(self, images, kind, settings):
        sample_count = min(len(images), 2048 if self.cuda else 256)
        ids = self._randperm(len(images))[:sample_count]
        sample_images = images.index_select(0, ids).float().mul_(1.0 / 255.0)
        flip = torch.rand(
            (sample_count, 1, 1, 1), generator=self.rng, device=self.device
        ) < 0.5
        sample_images = torch.where(flip, sample_images.flip(2), sample_images)

        if kind == "gradient":
            dims, power, reg, beta = 88, 0.39, 0.12, 6.5
            middle_grid, last_grid = 12, 7
            reduce_dims = 112
            pool_power = False
        elif kind == 5:
            dims, power, reg, beta = 64, 0.49, 0.09, 5.6
            middle_grid, last_grid = 14, 7
            reduce_dims = 112
            pool_power = False
        elif kind == 3:
            dims, power, reg, beta = 27, 0.49, 0.10, 5.0
            middle_grid, last_grid = 15, 8
            reduce_dims = 80
            pool_power = True
        else:
            dims, power, reg, beta = 128, 0.47, 0.075, 6.6
            middle_grid, last_grid = 12, 6
            reduce_dims = 112
            pool_power = True

        stream = {
            "kind": kind,
            "middle_grid": middle_grid,
            "last_grid": last_grid,
            "power": pool_power,
            "layers": [],
            "reductions": [],
            "fisher": None,
            "entries": []
        }
        step = 48 if self.cuda else 12
        parts = []
        for start in range(0, sample_count, step):
            local = self._initial(sample_images[start:start + step], kind)
            parts.append(self._sample(local, 3552))
        samples = torch.cat(parts)
        del parts, local
        dictionary = self._fit_dictionary(
            samples, dims, settings[0], power, reg, beta
        )
        stream["layers"].append(dictionary)
        if kind in (5, "gradient"):
            stream["fisher"] = self._fit_fisher(samples)
        del samples

        pooled_samples = []
        for start in range(0, sample_count, step):
            x = self._initial(sample_images[start:start + step], kind)
            r = self._responses(x, dictionary)
            pooled_samples.append(self._sample(
                self._intermediate(r, middle_grid, pool_power), 1792
            ))
        del x, r
        reduction = self._pca(
            torch.cat(pooled_samples), reduce_dims, 0.0, 0.0
        )
        stream["reductions"].append(reduction)
        del pooled_samples

        parts = []
        for start in range(0, sample_count, step):
            batch = sample_images[start:start + step]
            x = self._initial(batch, kind)
            r = self._responses(x, dictionary)
            local = self._next_input(
                r, reduction, middle_grid, pool_power,
                batch if kind == 3 else None
            )
            parts.append(self._sample(local, 2560))
        del x, r, local
        samples = torch.cat(parts)
        del parts
        dictionary2 = self._fit_dictionary(
            samples, 224, settings[1], 0.35, 0.28,
            7.3 if kind == 3 else 7.0
        )
        stream["layers"].append(dictionary2)
        del samples

        pooled_samples = []
        for start in range(0, sample_count, step):
            batch = sample_images[start:start + step]
            x = self._initial(batch, kind)
            r = self._responses(x, dictionary)
            local = self._next_input(
                r, reduction, middle_grid, pool_power,
                batch if kind == 3 else None
            )
            r = self._responses(local, dictionary2)
            pooled_samples.append(self._sample(
                self._intermediate(r, last_grid, pool_power), 1536
            ))
        del x, r, local
        reduction2 = self._pca(
            torch.cat(pooled_samples), 112, 0.0, 0.0
        )
        stream["reductions"].append(reduction2)
        del pooled_samples

        parts = []
        for start in range(0, sample_count, step):
            batch = sample_images[start:start + step]
            x = self._initial(batch, kind)
            r = self._responses(x, dictionary)
            local = self._next_input(
                r, reduction, middle_grid, pool_power,
                batch if kind == 3 else None
            )
            r = self._responses(local, dictionary2)
            local = self._next_input(
                r, reduction2, last_grid, pool_power
            )
            parts.append(self._sample(local, 1536))
        del x, r, local
        samples = torch.cat(parts)
        del parts
        dictionary3 = self._fit_dictionary(
            samples, 192, settings[2], 0.30, 0.40, 6.7
        )
        stream["layers"].append(dictionary3)
        return stream

    def _encode_stream(self, images, stream):
        kind = stream["kind"]
        x = self._initial(images, kind)
        if stream["fisher"] is not None:
            yield self._fisher(x, stream["fisher"])

        r = self._responses(x, stream["layers"][0])
        del x
        yield self._descriptor(r, 4, 0.60)

        local = self._next_input(
            r, stream["reductions"][0], stream["middle_grid"],
            stream["power"], images if kind == 3 else None
        )
        del r
        r = self._responses(local, stream["layers"][1])
        del local
        yield self._descriptor(r, 4, 0.60)

        local = self._next_input(
            r, stream["reductions"][1], stream["last_grid"],
            stream["power"]
        )
        del r
        r = self._responses(local, stream["layers"][2])
        del local
        yield self._descriptor(r, 3, 0.64)

    def _prepare_views(self):
        if self.cuda:
            specifications = (
                (1.0, 0.0, 0.0, 0.0, 0.310),
                (1.0, -2.0, -2.0, 0.0, 0.085),
                (1.0, -2.0, 2.0, 0.0, 0.085),
                (1.0, 2.0, -2.0, 0.0, 0.085),
                (1.0, 2.0, 2.0, 0.0, 0.085),
                (0.865, 0.0, 0.0, 0.0, 0.145),
                (1.115, 0.0, 0.0, 0.0, 0.085),
                (0.98, 0.0, 0.0, -7.0, 0.060),
                (0.98, 0.0, 0.0, 7.0, 0.060)
            )
        else:
            specifications = (
                (1.0, 0.0, 0.0, 0.0, 0.60),
                (0.88, 0.0, 0.0, 0.0, 0.25),
                (1.10, 0.0, 0.0, 0.0, 0.15)
            )

        coords = torch.arange(32, dtype=torch.float32, device=self.device)
        yy, xx = torch.meshgrid(coords - 15.5, coords - 15.5, indexing="ij")
        indices = []
        interpolation = []
        weights = []
        for scale, dy, dx, angle, weight in specifications:
            angle = angle * math.pi / 180.0
            c = math.cos(angle) * scale
            s = math.sin(angle) * scale
            y = c * yy + s * xx + 15.5 + dy
            x = c * xx - s * yy + 15.5 + dx
            y = 31.0 - (31.0 - y.abs()).abs()
            x = 31.0 - (31.0 - x.abs()).abs()
            y0 = y.floor().long()
            x0 = x.floor().long()
            y1 = (y0 + 1).clamp_max_(31)
            x1 = (x0 + 1).clamp_max_(31)
            fy = y - y0
            fx = x - x0
            indices.append(torch.stack((
                y0 * 32 + x0,
                y0 * 32 + x1,
                y1 * 32 + x0,
                y1 * 32 + x1
            ), dim=-1).reshape(1024, 4))
            interpolation.append(torch.stack((
                (1 - fy) * (1 - fx),
                (1 - fy) * fx,
                fy * (1 - fx),
                fy * fx
            ), dim=-1).reshape(1024, 4))
            weights.append(weight)
        self.view_indices = torch.stack(indices).contiguous()
        self.view_interpolation = torch.stack(interpolation).contiguous()
        self.view_weights = torch.tensor(
            weights, dtype=torch.float32, device=self.device
        )
        self.view_weights.div_(self.view_weights.sum())
        self.n_views = len(weights)

    def _views(self, images, start, end):
        b = len(images)
        v = end - start
        indices = self.view_indices[start:end].reshape(-1)
        interpolation = self.view_interpolation[start:end]
        sampled = images.reshape(b, 1024, 3).index_select(1, indices)
        sampled = sampled.reshape(b, v, 1024, 4, 3)
        sampled = (
            sampled * interpolation[None, :, :, :, None]
        ).sum(3).reshape(b, v, 32, 32, 3)
        sampled = torch.stack((sampled, sampled.flip(3)), dim=1)
        return sampled.reshape(b * 2 * v, 32, 32, 3)

    def _orbit_features(self, images, stream):
        b = len(images)
        images = images.float().mul_(1.0 / 255.0)
        max_views = min(self.n_views, max(1, self.encode_batch // (2 * b)))
        accumulators = []
        for start in range(0, self.n_views, max_views):
            end = min(start + max_views, self.n_views)
            v = end - start
            batch = self._views(images, start, end)
            weights = self.view_weights[start:end]
            for j, encoded in enumerate(self._encode_stream(batch, stream)):
                encoded = encoded.reshape(b * 2, v, -1)
                value = (
                    encoded * weights[None, :, None]
                ).sum(1)
                if start == 0:
                    accumulators.append(value)
                else:
                    accumulators[j].add_(value)
                del encoded, value
            del batch
        return accumulators

    def _finish_features(self, features):
        count, dims = features.shape
        mean = torch.zeros(dims, device=self.device)
        for start in range(0, count, 768):
            mean.add_(features[start:start + 768].float().sum(0))
        mean.div_(count)
        for start in range(0, count, 768):
            block = features[start:start + 768]
            centered = block.float() - mean
            block.copy_(self._normalize(centered))
        return mean

    @staticmethod
    def _polynomial(similarity):
        s = similarity.float().clamp_(-1, 1)
        k = s.square()
        k.mul_(0.46)
        k.addcmul_(s, s.square(), value=0.23)
        k.add_(s, alpha=0.27)
        k.add_(s.square().square(), alpha=0.04)
        return k

    def _kernel_block(self, left, right, regional):
        kernel = self._polynomial(left @ right.T)
        if regional > 0:
            width = left.shape[1] // 4
            kernel.mul_(1.0 - regional)
            for quadrant in range(4):
                begin = quadrant * width
                end = begin + width
                q = (left[:, begin:end] @ right[:, begin:end].T).float()
                kernel.addcmul_(q, q, value=4.0 * regional)
                del q
        return kernel

    def _kernel_add(self, gram, entry):
        features = entry["features"]
        weight = entry["weight"]
        regional = entry["regional"]
        n = len(gram)
        step = 640 if self.cuda else 128
        for start in range(0, n, step):
            end = min(start + step, n)
            left = features[2 * start:2 * end]
            right = features[:2 * end]
            kernel = self._kernel_block(left, right, regional)
            kernel = kernel.reshape(end - start, 2, end, 2)
            pooled = kernel[:, 0, :, 0] + kernel[:, 0, :, 1]
            pooled.add_(kernel[:, 1, :, 0])
            pooled.add_(kernel[:, 1, :, 1])
            gram[start:end, :end].add_(pooled, alpha=0.25 * weight)
            del pooled, kernel

    def _build_stream(self, images, stream, gram, weights):
        n = len(images)
        if stream["fisher"] is not None:
            regions = (0.0, 0.055, 0.095, 0.0)
        else:
            regions = (0.055, 0.095, 0.0)
        entries = []
        batch_size = self.train_batch
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            descriptors = self._orbit_features(images[start:end], stream)
            for j, encoded in enumerate(descriptors):
                if start == 0:
                    features = torch.empty(
                        (2 * n, encoded.shape[-1]),
                        dtype=self.dtype, device=self.device
                    )
                    entries.append({
                        "features": features,
                        "weight": weights[j],
                        "regional": regions[j]
                    })
                entries[j]["features"][2 * start:2 * end].copy_(encoded)
            del descriptors, encoded

        for entry in entries:
            entry["mean"] = self._finish_features(entry["features"])
            self._kernel_add(gram, entry)
        stream["entries"] = entries

    def _solve(self, gram, targets, ridge):
        n = len(gram)
        gram.diagonal().add_(ridge)
        if n <= 6144:
            lower = torch.linalg.cholesky(gram)
            return torch.cholesky_solve(targets, lower)

        block = 4096
        y = targets.clone()
        for start in range(0, n, block):
            end = min(start + block, n)
            diagonal = gram[start:end, start:end]
            if start:
                previous = gram[start:end, :start]
                diagonal.addmm_(previous, previous.T, alpha=-1.0)
            factor = torch.linalg.cholesky(diagonal)
            diagonal.copy_(factor)
            if start:
                y[start:end].addmm_(
                    gram[start:end, :start], y[:start], alpha=-1.0
                )
            y[start:end].copy_(torch.linalg.solve_triangular(
                factor, y[start:end], upper=False
            ))
            for row in range(end, n, block):
                stop = min(row + block, n)
                panel = gram[row:stop, start:end]
                if start:
                    panel.addmm_(
                        gram[row:stop, :start],
                        gram[start:end, :start].T,
                        alpha=-1.0
                    )
                solved = torch.linalg.solve_triangular(
                    factor, panel.T, upper=False
                )
                panel.copy_(solved.T)
                del solved
            del factor

        result = torch.empty_like(y)
        for start in reversed(range(0, n, block)):
            end = min(start + block, n)
            rhs = y[start:end].clone()
            if end < n:
                rhs.addmm_(
                    gram[end:, start:end].T, result[end:], alpha=-1.0
                )
            result[start:end].copy_(torch.linalg.solve_triangular(
                gram[start:end, start:end].T, rhs, upper=True
            ))
        return result

    def _configuration(self, n):
        if not self.cuda:
            self.encode_batch = 24
            self.train_batch = 4
            return [
                (5, (192, 320, 192), (0.085, 0.115, 0.155, 0.085)),
                ("gradient", (192, 320, 192), (0.075, 0.105, 0.140, 0.070)),
                (9, (192, 320, 192), (0.075, 0.105, 0.055))
            ]

        free, total = torch.cuda.mem_get_info()
        reserve = max(4 * 1024 ** 3, int(total * 0.10))
        available = free - reserve
        workspace = 5.6 * 1024 ** 3
        bank_bytes = available - workspace - 4 * n * n
        capacity = bank_bytes / max(1, 4 * n)
        base = [
            (5, (640, 1152, 768), (0.054, 0.082, 0.129, 0.069)),
            ("gradient", (512, 1024, 768), (0.052, 0.073, 0.112, 0.058)),
            (9, (640, 1024, 640), (0.061, 0.088, 0.048)),
            (3, (256, 896, 896), (0.035, 0.083, 0.076))
        ]
        fisher_dims = 2 * 9 * 24 * 49
        base_dims = sum(
            16 * a + 16 * b + 9 * c for _, (a, b, c), _ in base
        )
        scale = min(1.75, (capacity - fisher_dims) / base_dims)
        scale = max(0.25, scale)
        configurations = []
        for kind, settings, weights in base:
            sizes = tuple(
                max(64, int(value * scale / 64) * 64)
                for value in settings
            )
            configurations.append((kind, sizes, weights))

        if total >= 60 * 1024 ** 3:
            self.encode_batch = 144
            self.train_batch = 24
        else:
            self.encode_batch = 108
            self.train_batch = 18
        return configurations

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self._graph = None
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
            np.ascontiguousarray(X_train),
            dtype=torch.uint8, device=self.device
        )
        labels = torch.as_tensor(inverse, dtype=torch.long, device=self.device)
        targets = torch.zeros(
            (n, len(self.classes)), dtype=torch.float32, device=self.device
        )
        targets.scatter_(1, labels[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)

        angles = torch.arange(12, dtype=torch.float32, device=self.device)
        angles.mul_(math.pi / 6)
        self.directions = torch.stack((angles.cos(), angles.sin()), dim=0)
        self._prepare_views()
        configurations = self._configuration(n)

        sample_ids = self._randperm(n)[:min(n, 512)]
        sample = images.index_select(0, sample_ids).float().mul_(1.0 / 255.0)
        self.gradient_mean = self._gradient_cells(sample).mean((0, 1, 2))
        del sample, sample_ids

        gram = torch.zeros((n, n), dtype=torch.float32, device=self.device)
        total_weight = sum(sum(w) for _, _, w in configurations)
        for kind, settings, weights in configurations:
            stream = self._learn_stream(images, kind, settings)
            if self.cuda:
                torch.cuda.empty_cache()
            weights = tuple(w / total_weight for w in weights)
            self._build_stream(images, stream, gram, weights)
            self.models.append(stream)
            if self.cuda:
                torch.cuda.empty_cache()

        warmup = images[:1].clone()
        del images
        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False

        diagonal_mean = gram.diagonal().mean().item()
        ridge = 0.038 * diagonal_mean + 0.001
        self.alpha = self._solve(gram, targets, ridge).contiguous()
        del gram, targets, labels
        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True

        self._predict_scores(warmup)
        if self.cuda:
            torch.cuda.synchronize()
            self._capture_prediction(warmup)
        return self

    def _predict_scores(self, images):
        result = torch.zeros(
            (len(images), len(self.classes)),
            dtype=torch.float32, device=self.device
        )
        for stream in self.models:
            descriptors = self._orbit_features(images, stream)
            for entry, encoded in zip(stream["entries"], descriptors):
                x = self._normalize(encoded - entry["mean"]).to(self.dtype)
                kernel = self._kernel_block(
                    x, entry["features"], entry["regional"]
                )
                kernel = kernel.reshape(len(images), 2, self.n_train, 2)
                pooled = kernel[:, 0, :, 0] + kernel[:, 0, :, 1]
                pooled.add_(kernel[:, 1, :, 0])
                pooled.add_(kernel[:, 1, :, 1])
                result.addmm_(
                    pooled, self.alpha, alpha=0.25 * entry["weight"]
                )
                del kernel, pooled, x
            del descriptors
        return result + self.prior

    def _capture_prediction(self, warmup):
        self._graph_input = warmup.clone()
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(3):
                self._predict_scores(self._graph_input).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(side)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            self._graph_output = self._predict_scores(
                self._graph_input
            ).argmax(1)
        self._graph = graph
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
            np.ascontiguousarray(X),
            dtype=torch.uint8, device=self.device
        )
        predictions = torch.empty(
            len(images), dtype=torch.long, device=self.device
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
