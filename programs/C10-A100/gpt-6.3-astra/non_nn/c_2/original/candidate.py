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
            x.shape[0], (count,), device=self.device, generator=self.rng
        )
        return x.index_select(0, ids).float()

    def _pca(self, x, dims, power, regularization):
        x = x.float()
        mean = x.mean(0)
        x = x - mean
        cov = (x.T @ x) / max(1, x.shape[0] - 1)
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        dims = min(dims, vectors.shape[1])
        values = values.flip(0).clamp_min_(0)
        floor = values.mean().clamp_min(1e-8) * regularization
        scale = (values[:dims] + floor + 1e-10).pow(-power)
        transform = vectors[:, -dims:].flip(1) * scale
        return mean, transform.contiguous()

    @staticmethod
    def _project(x, pca):
        return (x.float() - pca[0]) @ pca[1]

    def _kmeans(self, x, count, iterations):
        x = self._normalize(x.float())
        count = min(count, x.shape[0])

        centers = x[self._randperm(len(x))[:count]].clone()
        xh = x.to(self.dtype)
        ones = torch.ones(len(x), device=self.device)

        for iteration in range(iterations):
            sums = torch.zeros_like(centers)
            masses = torch.zeros(count, device=self.device)
            ct = centers.T.contiguous().to(self.dtype)
            for start in range(0, len(x), 8192):
                stop = min(start + 8192, len(x))
                labels = (xh[start:stop] @ ct).argmax(1)
                sums.index_add_(0, labels, x[start:stop])
                masses.index_add_(0, labels, ones[start:stop])
            replacement = x[torch.randint(
                len(x), (count,), device=self.device, generator=self.rng
            )]
            centers = torch.where(
                (masses < 0.5)[:, None],
                replacement,
                self._normalize(sums)
            )

        return centers.T.contiguous().to(self.dtype)

    def _fit_dictionary(self, samples, dims, count, power, reg, beta):
        pca = self._pca(samples, dims, power, reg)
        x = self._normalize(self._project(samples, pca))
        centers = self._kmeans(x, count, 22)
        return {
            "pca": pca,
            "centers": centers,
            "beta": beta
        }

    def _responses(self, x, dictionary):
        shape = x.shape[:-1]
        x = self._normalize(self._project(x, dictionary["pca"]))
        x = x.reshape(-1, x.shape[-1]).to(self.dtype)
        r = x @ dictionary["centers"]
        r.sub_(0.5).mul_(dictionary["beta"]).exp_()
        norm = torch.linalg.vector_norm(
            r, dim=1, keepdim=True, dtype=torch.float32
        )
        r.div_(norm.clamp_min_(1e-7).to(self.dtype))
        return r.reshape(*shape, -1)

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
        x = x * torch.rsqrt(contrast + 0.032 ** 2)
        color = (mean - 0.48) * 0.72
        return (x + color).reshape(shape)

    def _gradient(self, images):
        dx = torch.empty_like(images)
        dy = torch.empty_like(images)
        dx[:, :, 1:-1] = images[:, :, 2:] - images[:, :, :-2]
        dx[:, :, 0] = images[:, :, 1] - images[:, :, 0]
        dx[:, :, -1] = images[:, :, -1] - images[:, :, -2]
        dy[:, 1:-1] = images[:, 2:] - images[:, :-2]
        dy[:, 0] = images[:, 1] - images[:, 0]
        dy[:, -1] = images[:, -1] - images[:, -2]

        gx = (dx * self.luma).sum(-1)
        gy = (dy * self.luma).sum(-1)
        strongest = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        cx = dx.gather(-1, strongest).squeeze(-1)
        cy = dy.gather(-1, strongest).squeeze(-1)

        def oriented(a, b):
            mag = (a.square() + b.square() + 1e-10).sqrt()
            unit = torch.stack((a, b), -1) / mag[..., None]
            return (unit @ self.directions).clamp_min_(0).pow_(6) * mag[..., None]

        orient = oriented(gx, gy) * 0.65 + oriented(cx, cy) * 0.35
        unsigned = orient[..., :6] + orient[..., 6:]
        features = torch.cat((orient * 0.80, unsigned), dim=-1)
        b = images.shape[0]
        features = features.reshape(b, 16, 2, 16, 2, -1).mean((2, 4))
        features = (features + 0.00018).sqrt()
        color = images.reshape(b, 16, 2, 16, 2, 3).mean((2, 4))
        features = torch.cat((features, (color - 0.48) * 0.25), dim=-1)
        x = self._patches(features, 3)
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.002)

    def _initial(self, images, kind):
        if kind == "gradient":
            return self._gradient(images)
        return self._raw(images, kind)

    def _pool_matrix(self, h, w, grid, sigma):
        key = (h, w, grid, sigma)
        if key in self._spatial_cache:
            return self._spatial_cache[key]

        y = torch.arange(h, device=self.device, dtype=torch.float32) + 0.5
        x = torch.arange(w, device=self.device, dtype=torch.float32) + 0.5
        centers = torch.arange(
            grid, device=self.device, dtype=torch.float32
        ) + 0.5
        wy = ((y[None] - centers[:, None] * h / grid) / (sigma * h / grid))
        wx = ((x[None] - centers[:, None] * w / grid) / (sigma * w / grid))
        wy = torch.softmax(-0.5 * wy.square(), dim=1)
        wx = torch.softmax(-0.5 * wx.square(), dim=1)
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

    def _intermediate(self, response, grid):
        pooled = self._pool(response, grid, 0.54)
        return pooled.reshape(response.shape[0], grid, grid, -1)

    def _next_input(self, response, reduction, grid):
        x = self._intermediate(response, grid)
        x = self._project(x, reduction)
        x = self._patches(x, 3)
        return self._normalize(x, 0.002)

    def _fit_fisher(self, samples, dims=24, count=24):
        pca = self._pca(samples, dims, 0.46, 0.075)
        z = self._project(samples, pca).clamp_(-5, 5)
        count = min(count, len(z))
        means = z[self._randperm(len(z))[:count]].clone()
        global_var = z.var(0, unbiased=False).clamp_min_(1e-4)
        var = global_var[None].expand(count, -1).clone()
        weights = torch.full((count,), 1.0 / count, device=self.device)
        z2 = z.square()

        for iteration in range(26):
            inv = var.reciprocal()
            bias = weights.log() - 0.5 * (
                var.log() + means.square() * inv
            ).sum(1)
            logits = z @ (means * inv).T - 0.5 * z2 @ inv.T + bias
            q = torch.softmax(logits, dim=1)
            masses = q.sum(0).clamp_min_(1e-5)
            means = (q.T @ z) / masses[:, None]
            var = (q.T @ z2) / masses[:, None] - means.square()
            var = torch.maximum(var, 0.055 * global_var[None])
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
        q = torch.softmax(
            z @ model["linear"] + z2 @ model["quadratic"] + model["bias"],
            dim=-1
        )

        matrix = self._pool_matrix(h, w, 3, 0.68).float()
        k = q.shape[-1]
        d = z.shape[-1]
        weighted = q.transpose(1, 2)[:, None] * matrix[None, :, None, :]
        weighted = weighted.reshape(b, 9 * k, h * w)
        mass = weighted.sum(-1).reshape(b, 9, k, 1)
        moments = torch.bmm(
            weighted.to(self.dtype),
            torch.cat((z, z2), dim=-1).to(self.dtype)
        ).float().reshape(b, 9, k, 2 * d)

        first, second = moments.split(d, dim=-1)
        mu = model["means"]
        var = model["var"]
        second = (second - 2 * mu * first + mass * mu.square()) / var - mass
        first = (first - mass * mu) * torch.rsqrt(var)
        zero = mass - model["weights"][None, None, :, None]

        result = torch.cat(
            (zero * 0.85, first, second * 0.70710678), dim=-1
        ) * model["scale"]
        result = result.sign() * result.abs().sqrt()
        return self._normalize(result.reshape(b, 9, -1))

    def _descriptor(self, response, grid, sigma):
        pooled = self._pool(response, grid, sigma).float()
        pooled.clamp_min_(0).sqrt_()
        return self._normalize(pooled)

    def _learn_stream(self, images, kind, settings):
        sample_count = min(len(images), 2048 if self.cuda else 384)
        ids = self._randperm(len(images))[:sample_count]
        sample_images = images.index_select(0, ids).float().mul_(1.0 / 255)
        flip = torch.rand(
            (sample_count, 1, 1, 1), generator=self.rng, device=self.device
        ) < 0.5
        sample_images = torch.where(flip, sample_images.flip(2), sample_images)

        if kind == "gradient":
            dims, power, reg, beta = 96, 0.39, 0.12, 6.8
            middle_grid, last_grid = 13, 7
        elif kind == 5:
            dims, power, reg, beta = 72, 0.49, 0.085, 5.8
            middle_grid, last_grid = 16, 8
        else:
            dims, power, reg, beta = 128, 0.47, 0.075, 6.8
            middle_grid, last_grid = 14, 7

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

        step = 48 if self.cuda else 12
        parts = []
        for start in range(0, sample_count, step):
            local = self._initial(sample_images[start:start + step], kind)
            parts.append(self._sample(local, 3072 if self.cuda else 512))
        samples = torch.cat(parts)
        del parts

        dictionary = self._fit_dictionary(
            samples, dims, settings[0], power, reg, beta
        )
        stream["layers"].append(dictionary)
        if kind in (5, "gradient"):
            stream["fisher"] = self._fit_fisher(
                samples, self.fisher_dims, self.fisher_count
            )
        del samples

        for level, grid in enumerate((middle_grid, last_grid)):
            pooled_samples = []
            cached = []

            for start in range(0, sample_count, step):
                x = self._initial(sample_images[start:start + step], kind)
                r = self._responses(x, stream["layers"][0])
                if level == 1:
                    x = self._next_input(
                        r, stream["reductions"][0], middle_grid
                    )
                    r = self._responses(x, stream["layers"][1])
                pooled = self._intermediate(r, grid)
                pooled_samples.append(self._sample(
                    pooled, 2048 if self.cuda else 384
                ))
                cached.append(pooled)
                del x, r

            samples = torch.cat(pooled_samples)
            del pooled_samples
            reduction = self._pca(
                samples, 112 if self.cuda else 64, 0.035, 0.10
            )
            stream["reductions"].append(reduction)
            del samples

            parts = []
            for pooled in cached:
                x = self._project(pooled, reduction)
                x = self._normalize(self._patches(x, 3), 0.002)
                parts.append(self._sample(
                    x, (3072 if level == 0 else 1536) if self.cuda else 384
                ))
            del cached, pooled
            samples = torch.cat(parts)
            del parts

            if level == 0:
                stream["middle_fisher"] = self._fit_fisher(
                    samples, self.fisher_dims, self.fisher_count
                )
                dictionary = self._fit_dictionary(
                    samples, 224 if self.cuda else 128,
                    settings[1], 0.35, 0.26, 7.4
                )
            else:
                dictionary = self._fit_dictionary(
                    samples, 192 if self.cuda else 112,
                    settings[2], 0.30, 0.36, 6.9
                )
            stream["layers"].append(dictionary)
            del samples

        return stream

    def _encode_stream(self, images, stream):
        x = self._initial(images, stream["kind"])
        if stream["fisher"] is not None:
            yield self._fisher(x, stream["fisher"])

        r = self._responses(x, stream["layers"][0])
        del x
        yield self._descriptor(r, 3, 0.59)

        local = self._next_input(
            r, stream["reductions"][0], stream["middle_grid"]
        )
        del r
        yield self._fisher(local, stream["middle_fisher"])

        r = self._responses(local, stream["layers"][1])
        del local
        yield self._descriptor(r, 4, 0.63)

        local = self._next_input(
            r, stream["reductions"][1], stream["last_grid"]
        )
        del r
        r = self._responses(local, stream["layers"][2])
        del local
        yield self._descriptor(r, 3, 0.65)

    def _prepare_views(self):
        if self.cuda:
            views = (
                (0.0, 0.0, 1.0, 0.34),
                (-2.0, 0.0, 1.0, 0.105),
                (2.0, 0.0, 1.0, 0.105),
                (0.0, -2.0, 1.0, 0.105),
                (0.0, 2.0, 1.0, 0.105),
                (0.0, 0.0, 0.875, 0.14),
                (0.0, 0.0, 1.10, 0.10)
            )
        else:
            views = (
                (0.0, 0.0, 1.0, 0.6),
                (0.0, -2.0, 1.0, 0.2),
                (0.0, 2.0, 1.0, 0.2)
            )

        coords = torch.arange(32, device=self.device, dtype=torch.float32)
        indices = []
        coefficients = []

        def reflect(z):
            z = z.abs()
            return torch.where(z > 31, 62 - z, z)

        for sy, sx, scale, weight in views:
            y = reflect((coords - 15.5) * scale + 15.5 + sy)
            x = reflect((coords - 15.5) * scale + 15.5 + sx)
            y0 = y.floor().long()
            x0 = x.floor().long()
            y1 = (y0 + 1).clamp_max(31)
            x1 = (x0 + 1).clamp_max(31)
            fy = y - y0
            fx = x - x0

            ids = torch.stack((
                y0[:, None] * 32 + x0[None],
                y0[:, None] * 32 + x1[None],
                y1[:, None] * 32 + x0[None],
                y1[:, None] * 32 + x1[None]
            ), dim=-1)

            coeff = torch.stack((
                (1 - fy[:, None]) * (1 - fx[None]),
                (1 - fy[:, None]) * fx[None],
                fy[:, None] * (1 - fx[None]),
                fy[:, None] * fx[None]
            ), dim=-1)
            indices.append(ids)
            coefficients.append(coeff)

        self.view_count = len(views)
        self.view_indices = torch.stack(indices).reshape(-1)
        self.view_coefficients = torch.stack(coefficients)[None, ..., None]
        self.view_weights = torch.tensor(
            [v[3] for v in views], dtype=torch.float32, device=self.device
        ).reshape(1, 1, len(views), 1, 1)

    def _views(self, images):
        b = len(images)
        images = images.float().mul_(1.0 / 255)
        x = images.reshape(b, 1024, 3).index_select(1, self.view_indices)
        x = x.reshape(b, self.view_count, 32, 32, 4, 3)
        x = (x * self.view_coefficients).sum(-2)
        return torch.stack((x, x.flip(3)), dim=1).reshape(-1, 32, 32, 3)

    def _aggregate(self, encoded, b):
        x = encoded.reshape(b, 2, self.view_count, *encoded.shape[-2:])
        x = (x * self.view_weights).sum(2)
        return x.reshape(2 * b, *encoded.shape[-2:])

    def _finish_features(self, features):
        cells, count, channels = features.shape
        mean = torch.zeros(
            (cells, 1, channels), device=self.device, dtype=torch.float32
        )
        for start in range(0, count, 2048):
            mean.add_(features[:, start:start + 2048].float().sum(
                dim=1, keepdim=True
            ))
        mean.div_(count)

        energy = torch.zeros(
            (cells, 1, 1), device=self.device, dtype=torch.float32
        )
        for start in range(0, count, 2048):
            x = features[:, start:start + 2048].float() - mean
            energy.add_(x.square().sum((1, 2), keepdim=True))
        energy.div_(count).clamp_min_(1e-8)
        floor = energy * 0.12

        for start in range(0, count, 2048):
            block = features[:, start:start + 2048]
            x = block.float() - mean
            x = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + floor)
            block.copy_(x * math.sqrt(1.12))

        return mean, floor

    def _build_stream(self, images, stream, specifications):
        n = len(images)
        batch_size = 12 if self.cuda else 4
        entries = []

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = self._views(images[start:end])
            for j, encoded in enumerate(self._encode_stream(batch, stream)):
                pooled = self._aggregate(encoded, end - start)
                if start == 0:
                    group, weight = specifications[j]
                    entries.append({
                        "features": torch.empty(
                            (pooled.shape[1], 2 * n, pooled.shape[2]),
                            device=self.device,
                            dtype=self.dtype
                        ),
                        "group": group,
                        "weight": weight
                    })
                entries[j]["features"][:, 2 * start:2 * end].copy_(
                    pooled.transpose(0, 1)
                )
                del pooled, encoded
            del batch

        for entry in entries:
            entry["mean"], entry["floor"] = self._finish_features(
                entry["features"]
            )
        stream["entries"] = entries

    @staticmethod
    def _flip_average(x):
        a, b = x.shape
        return x.reshape(a // 2, 2, b // 2, 2).mean((1, 3))

    def _kernel_parts(self, rows, columns):
        similarity = torch.bmm(rows, columns.transpose(1, 2))
        global_sim = similarity.mean(0, dtype=torch.float32)
        similarity.square_()
        local_square = similarity.mean(0, dtype=torch.float32)
        del similarity

        global_sim.clamp_(-1.15, 1.15)
        nonlinear = global_sim.square()
        nonlinear.mul_(0.76 + 0.24 * global_sim)
        return (
            self._flip_average(global_sim),
            self._flip_average(nonlinear),
            self._flip_average(local_square)
        )

    def _validation_kernels(self, count):
        kernels = torch.zeros(
            (5, 3, count, count), device=self.device, dtype=torch.float32
        )
        step = 256 if self.cuda else 48

        for stream in self.models:
            for entry in stream["entries"]:
                features = entry["features"][:, :2 * count]
                output = kernels[entry["group"]]
                for start in range(0, count, step):
                    end = min(start + step, count)
                    parts = self._kernel_parts(
                        features[:, 2 * start:2 * end], features
                    )
                    for k in range(3):
                        output[k, start:end].add_(
                            parts[k], alpha=entry["weight"]
                        )
                    del parts
        return kernels

    def _select_kernel(self, targets):
        default_mix = (0.25, 0.47, 0.28)
        default_groups = (1.0, 1.0, 1.0, 1.0, 1.0)
        if not self.cuda or len(targets) < 5000:
            return default_mix, default_groups, 0.04

        count = min(len(targets), 8192)
        train_count = (count * 13 // 16) // 128 * 128
        kernels = self._validation_kernels(count)
        y = targets[:train_count]
        yv = targets[train_count:count]

        mixtures = (
            default_mix,
            (0.45, 0.37, 0.18),
            (0.13, 0.55, 0.32),
            (0.25, 0.25, 0.50),
            (0.22, 0.68, 0.10)
        )
        group_options = (
            default_groups,
            (0.60, 0.80, 1.10, 1.20, 1.25),
            (1.20, 0.85, 1.40, 0.95, 0.85),
            (0.75, 1.25, 0.75, 1.20, 0.90),
            (0.70, 0.75, 0.90, 1.10, 1.65)
        )
        ridges = (0.012, 0.045, 0.14)

        def evaluate(mix, groups, ridge_options):
            coefficients = torch.tensor(
                [[g * m for m in mix] for g in groups],
                device=self.device, dtype=torch.float32
            )
            kernel = torch.zeros(
                (count, count), device=self.device, dtype=torch.float32
            )
            for g in range(5):
                for k in range(3):
                    kernel.add_(kernels[g, k] * coefficients[g, k])

            train_kernel = kernel[:train_count, :train_count].contiguous()
            cross = kernel[train_count:, :train_count]
            diag = train_kernel.diagonal().mean()
            results = []
            for ratio in ridge_options:
                a = train_kernel.clone()
                a.diagonal().add_(diag * ratio + 0.0002)
                lower, info = torch.linalg.cholesky_ex(a)
                if int(info.item()) != 0:
                    continue
                alpha = torch.cholesky_solve(y, lower)
                scores = cross @ alpha
                scale = (scores * yv).sum() / scores.square().sum().clamp_min(
                    1e-8
                )
                residual = yv - scores * scale.clamp(0.65, 2.5)
                loss = residual.square().mean()
                results.append((float(loss.item()), mix, groups, ratio))
                del a, lower, alpha, scores, residual
            return results

        results = []
        for mix in mixtures:
            results.extend(evaluate(mix, default_groups, ridges))
        if not results:
            return default_mix, default_groups, 0.045

        best = min(results, key=lambda item: item[0])
        for groups in group_options[1:]:
            results.extend(evaluate(best[1], groups, ridges))

        results.sort(key=lambda item: item[0])
        chosen = results[:min(4, len(results))]
        mix = tuple(
            0.2 * default_mix[k] +
            0.8 * sum(v[1][k] for v in chosen) / len(chosen)
            for k in range(3)
        )
        groups = tuple(
            0.2 + 0.8 * sum(v[2][k] for v in chosen) / len(chosen)
            for k in range(5)
        )
        ridge = math.exp(
            sum(math.log(v[3]) for v in chosen) / len(chosen)
        )
        return mix, groups, max(0.012, min(0.12, ridge))

    def _kernel_add(self, gram, entry):
        n = gram.shape[0]
        features = entry["features"]
        weight = entry["coefficient"]
        step = 192 if self.cuda else 48

        for start in range(0, n, step):
            end = min(start + step, n)
            rows = features[:, 2 * start:2 * end]
            parts = self._kernel_parts(rows, features[:, :2 * end])
            block = gram[start:end, :end]
            for k in range(3):
                block.add_(parts[k], alpha=weight * self.mix[k])
            del parts

    def _solve(self, gram, targets, ridge):
        n = len(gram)
        gram.diagonal().add_(ridge)

        if n <= 8192:
            lower = torch.linalg.cholesky(gram)
            return torch.cholesky_solve(targets, lower)

        step = 6144
        update_step = 4096
        result = targets.clone()

        for start in range(0, n, step):
            end = min(start + step, n)
            diagonal = gram[start:end, start:end]
            lower = torch.linalg.cholesky(diagonal)
            diagonal.copy_(lower)

            current = torch.linalg.solve_triangular(
                lower, result[start:end], upper=False
            )
            result[start:end].copy_(current)

            if end < n:
                for row in range(end, n, update_step):
                    stop = min(row + update_step, n)
                    panel = gram[row:stop, start:end]
                    solved = torch.linalg.solve_triangular(
                        lower, panel.T.contiguous(), upper=False
                    )
                    panel.copy_(solved.T)
                    result[row:stop].addmm_(panel, current, alpha=-1.0)
                    del solved

                for row in range(end, n, update_step):
                    stop = min(row + update_step, n)
                    left = gram[row:stop, start:end]
                    right = gram[end:stop, start:end]
                    gram[row:stop, end:stop].addmm_(
                        left, right.T, beta=1.0, alpha=-1.0
                    )
            del lower, current

        last = ((n - 1) // step) * step
        for start in range(last, -1, -step):
            end = min(start + step, n)
            rhs = result[start:end].clone()
            if end < n:
                rhs.addmm_(
                    gram[end:, start:end].T, result[end:], alpha=-1.0
                )
            result[start:end].copy_(torch.linalg.solve_triangular(
                gram[start:end, start:end].T, rhs, upper=True
            ))

        return result

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self._graph = None
        self.models = []
        self._spatial_cache = {}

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
        order = self._randperm(n)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        ).index_select(0, order)
        labels = torch.as_tensor(
            inverse, device=self.device, dtype=torch.long
        ).index_select(0, order)

        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, labels[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)

        angles = torch.arange(12, device=self.device, dtype=torch.float32)
        angles.mul_(math.pi / 6)
        self.directions = torch.stack((angles.cos(), angles.sin()), dim=0)
        self.luma = torch.tensor(
            [0.299, 0.587, 0.114], device=self.device, dtype=torch.float32
        )
        self._prepare_views()

        if self.cuda:
            free, total = torch.cuda.mem_get_info()
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            available = free - reserve
            gram_bytes = 4 * n * n
            bank_budget = available - gram_bytes - 4 * 1024 ** 3

            configurations = (
                ((1024, 1536, 1024), 28, 32),
                ((896, 1280, 896), 24, 24),
                ((768, 1024, 768), 24, 24),
                ((640, 896, 640), 24, 20),
                ((512, 768, 512), 20, 16),
                ((384, 512, 384), 16, 16)
            )
            settings, self.fisher_dims, self.fisher_count = configurations[-1]
            for candidate, fd, fc in configurations:
                width = (
                    3 * (9 * candidate[0] + 16 * candidate[1] + 9 * candidate[2])
                    + 5 * 9 * (2 * fd + 1) * fc
                )
                if width * 4 * n <= bank_budget:
                    settings = candidate
                    self.fisher_dims = fd
                    self.fisher_count = fc
                    break
        else:
            settings = (192, 256, 192)
            self.fisher_dims = 16
            self.fisher_count = 12

        specs = (
            (5, (
                (0, 0.048),
                (1, 0.074),
                (2, 0.055),
                (3, 0.137),
                (4, 0.084)
            )),
            ("gradient", (
                (0, 0.043),
                (1, 0.068),
                (2, 0.050),
                (3, 0.123),
                (4, 0.078)
            )),
            (9, (
                (1, 0.054),
                (2, 0.042),
                (3, 0.090),
                (4, 0.054)
            ))
        )

        for kind, _ in specs:
            stream = self._learn_stream(images, kind, settings)
            self.models.append(stream)
            if self.cuda:
                torch.cuda.empty_cache()

        for stream, (_, weights) in zip(self.models, specs):
            self._build_stream(images, stream, weights)
            if self.cuda:
                torch.cuda.empty_cache()

        del images, labels, order

        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False

        self.mix, groups, ridge_ratio = self._select_kernel(targets)
        entries = [
            entry for stream in self.models for entry in stream["entries"]
        ]
        total_weight = sum(
            entry["weight"] * groups[entry["group"]] for entry in entries
        )
        for entry in entries:
            entry["coefficient"] = (
                entry["weight"] * groups[entry["group"]] / total_weight
            )

        if self.cuda:
            torch.cuda.empty_cache()

        gram = torch.zeros(
            (n, n), device=self.device, dtype=torch.float32
        )

        for entry in entries:
            self._kernel_add(gram, entry)

        diagonal_mean = float(gram.diagonal().mean().item())
        ridge = diagonal_mean * ridge_ratio + 0.0005

        if self.cuda:
            torch.cuda.empty_cache()

        self.alpha = self._solve(gram, targets, ridge).contiguous()
        del gram, targets

        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True

        example = torch.as_tensor(
            np.ascontiguousarray(X_train[:1]),
            device=self.device,
            dtype=torch.uint8
        )
        self._static_input = example.clone()

        if self.cuda:
            current = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._predict_scores(self._static_input)
            current.wait_stream(stream)
            torch.cuda.synchronize()

            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self._static_prediction = self._predict_scores(
                    self._static_input
                ).argmax(1)
            self._graph.replay()
            torch.cuda.synchronize()
        else:
            self._predict_scores(self._static_input)

        return self

    def _predict_scores(self, images):
        batch = self._views(images)
        kernel = torch.zeros(
            (1, self.n_train), device=self.device, dtype=torch.float32
        )

        for stream in self.models:
            for entry, encoded in zip(
                stream["entries"], self._encode_stream(batch, stream)
            ):
                x = self._aggregate(encoded, 1).transpose(0, 1)
                x = x - entry["mean"]
                x = x * torch.rsqrt(
                    x.square().sum(-1, keepdim=True) + entry["floor"]
                )
                x = (x * math.sqrt(1.12)).contiguous().to(self.dtype)
                parts = self._kernel_parts(x, entry["features"])
                for k in range(3):
                    kernel.add_(
                        parts[k], alpha=entry["coefficient"] * self.mix[k]
                    )
                del parts, x, encoded

        return kernel @ self.alpha + self.prior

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
                predictions[i:i + 1].copy_(self._static_prediction)
        else:
            for i in range(len(images)):
                predictions[i:i + 1].copy_(
                    self._predict_scores(images[i:i + 1]).argmax(1)
                )

        return self.classes[predictions.cpu().numpy()]
