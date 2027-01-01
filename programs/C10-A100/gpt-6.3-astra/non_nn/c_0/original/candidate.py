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
    def _normalize(x, eps=1e-8):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)

    def _sample(self, x, count):
        x = x.reshape(-1, x.shape[-1])
        if len(x) <= count:
            return x.float()
        idx = torch.randint(
            len(x), (count,), device=self.device, generator=self.rng
        )
        return x.index_select(0, idx).float()

    def _pca(self, samples, dims, power, regularization):
        x = samples.float()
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

    def _kmeans(self, samples, count, iterations):
        x = self._normalize(samples.float())
        count = min(count, len(x))
        centers = x[self._randperm(len(x))[:count]].clone()
        xh = x.to(self.dtype)

        for iteration in range(iterations):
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
            replacements = x[torch.randint(
                len(x), (count,), device=self.device, generator=self.rng
            )]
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
        x = x * torch.rsqrt(contrast + 0.032 ** 2)
        color = (mean - 0.48) * 0.70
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
        orient = orient * mag[..., None]
        unsigned = orient[..., :6] + orient[..., 6:]
        features = torch.cat((orient * 0.75, unsigned), -1)
        b = images.shape[0]
        features = features.reshape(b, 16, 2, 16, 2, -1).mean((2, 4))
        features = (features + 0.0002).sqrt()
        color = images.reshape(b, 16, 2, 16, 2, 3).mean((2, 4))
        features = torch.cat((features, (color - 0.48) * 0.25), -1)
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
        m = (wy[:, None, :, None] * wx[None, :, None, :]).reshape(
            grid * grid, h * w
        )
        result = m.contiguous().to(self.dtype)
        self._spatial_cache[key] = result
        return result

    def _pool(self, x, grid, sigma):
        b, h, w, c = x.shape
        m = self._pool_matrix(h, w, grid, sigma)
        return torch.matmul(m, x.reshape(b, h * w, c).to(self.dtype))

    def _intermediate(self, x, grid):
        return self._pool(x, grid, 0.55).reshape(
            x.shape[0], grid, grid, -1
        )

    def _next_from_pooled(self, pooled, reduction):
        x = self._project(pooled, reduction)
        x = self._patches(x, 3)
        return self._normalize(x, 0.0015)

    def _next_input(self, x, reduction, grid):
        return self._next_from_pooled(
            self._intermediate(x, grid), reduction
        )

    def _fit_fisher(self, samples, dims=24, count=24):
        pca = self._pca(samples, dims, 0.46, 0.08)
        z = self._project(samples, pca).clamp_(-5, 5)
        count = min(count, len(z))
        means = z[self._randperm(len(z))[:count]].clone()
        global_var = z.var(0, unbiased=False).clamp_min(1e-4)
        var = global_var[None].expand(count, -1).clone()
        weights = torch.full((count,), 1.0 / count, device=self.device)
        z2 = z.square()

        for iteration in range(28):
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
            "std_inv": var.rsqrt(),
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
        matrix = self._pool_matrix(h, w, 3, 0.66).float()
        g = matrix.shape[0]
        k = q.shape[2]
        d = z.shape[2]
        weighted = q[:, None].transpose(2, 3) * matrix[None, :, None, :]
        weighted = weighted.reshape(b, g * k, h * w)
        mass = weighted.sum(-1).reshape(b, g, k, 1)
        moments = torch.bmm(
            weighted.to(self.dtype),
            torch.cat((z, z2), dim=2).to(self.dtype)
        ).float().reshape(b, g, k, 2 * d)
        first, second = moments.split(d, dim=-1)
        mu = model["means"]
        residual = first - mass * mu
        second = (
            second - 2 * mu * first + mass * mu.square()
        ) / model["var"] - mass
        first = residual * model["std_inv"]
        zero = mass - model["weights"][None, None, :, None]
        result = torch.cat(
            (zero, first, second * 0.70710678), dim=-1
        ) * model["scale"]
        result = result.sign() * result.abs().sqrt()
        result = self._normalize(result.reshape(b, 9, -1))
        return result

    def _descriptor(self, response, grid):
        pooled = self._pool(response, grid, 0.60).float()
        pooled.clamp_min_(0).sqrt_()
        return self._normalize(pooled)

    def _learn_stream(self, images, kind, settings):
        sample_count = min(len(images), 2048 if self.cuda else 512)
        ids = self._randperm(len(images))[:sample_count]
        sample_images = images.index_select(0, ids).float().mul_(1.0 / 255.0)
        flip = torch.rand(
            (sample_count, 1, 1, 1),
            generator=self.rng, device=self.device
        ) < 0.5
        sample_images = torch.where(flip, sample_images.flip(2), sample_images)

        if kind == "gradient":
            dims, power, reg, beta = 96, 0.40, 0.12, 6.7
            middle_grid, last_grid = 12, 6
        elif kind == 5:
            dims, power, reg, beta = 72, 0.48, 0.09, 5.9
            middle_grid, last_grid = 14, 7
        else:
            dims, power, reg, beta = 128, 0.47, 0.08, 6.8
            middle_grid, last_grid = 12, 6

        stream = {
            "kind": kind,
            "middle_grid": middle_grid,
            "last_grid": last_grid,
            "layers": [],
            "reductions": [],
            "fisher0": None,
            "fisher1": None,
            "entries": []
        }

        parts = []
        for start in range(0, sample_count, 48):
            local = self._initial(sample_images[start:start + 48], kind)
            parts.append(self._sample(local, 3456))
        samples = torch.cat(parts)
        del parts, local
        dictionary = self._fit_dictionary(
            samples, dims, settings[0], power, reg, beta
        )
        stream["layers"].append(dictionary)
        if kind in (5, "gradient"):
            stream["fisher0"] = self._fit_fisher(samples)
        del samples

        pooled_parts = []
        for start in range(0, sample_count, 48):
            x = self._initial(sample_images[start:start + 48], kind)
            r = self._responses(x, dictionary)
            pooled_parts.append(self._intermediate(r, middle_grid))
        del x, r
        pooled = torch.cat(pooled_parts)
        del pooled_parts

        reduction = self._pca(
            self._sample(pooled, 100000), 128, 0.04, 0.15
        )
        stream["reductions"].append(reduction)
        parts = []
        for start in range(0, sample_count, 48):
            local = self._next_from_pooled(
                pooled[start:start + 48], reduction
            )
            parts.append(self._sample(local, 3072))
        samples = torch.cat(parts)
        del parts, local
        dictionary2 = self._fit_dictionary(
            samples, 224, settings[1], 0.34, 0.28, 8.0
        )
        stream["layers"].append(dictionary2)
        if kind == 5:
            stream["fisher1"] = self._fit_fisher(samples)
        del samples

        pooled_parts = []
        for start in range(0, sample_count, 48):
            local = self._next_from_pooled(
                pooled[start:start + 48], reduction
            )
            r = self._responses(local, dictionary2)
            pooled_parts.append(self._intermediate(r, last_grid))
        del pooled, local, r
        pooled2 = torch.cat(pooled_parts)
        del pooled_parts

        reduction2 = self._pca(
            self._sample(pooled2, 80000), 128, 0.025, 0.2
        )
        stream["reductions"].append(reduction2)
        parts = []
        for start in range(0, sample_count, 48):
            local = self._next_from_pooled(
                pooled2[start:start + 48], reduction2
            )
            parts.append(self._sample(local, 1600))
        samples = torch.cat(parts)
        del parts, local, pooled2

        dictionary3 = self._fit_dictionary(
            samples, 192, settings[2], 0.29, 0.38, 7.6
        )
        stream["layers"].append(dictionary3)
        return stream

    def _encode_stream(self, images, stream):
        x = self._initial(images, stream["kind"])
        if stream["fisher0"] is not None:
            yield self._fisher(x, stream["fisher0"]), 3

        r = self._responses(x, stream["layers"][0])
        del x
        yield self._descriptor(r, 4), 4

        local = self._next_input(
            r, stream["reductions"][0], stream["middle_grid"]
        )
        del r
        if stream["fisher1"] is not None:
            yield self._fisher(local, stream["fisher1"]), 3

        r = self._responses(local, stream["layers"][1])
        del local
        yield self._descriptor(r, 4), 4

        local = self._next_input(
            r, stream["reductions"][1], stream["last_grid"]
        )
        del r
        r = self._responses(local, stream["layers"][2])
        del local
        yield self._descriptor(r, 3), 3

    def _prepare_views(self):
        axis = torch.arange(32, device=self.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        specs = [
            (1.0, 0.0, 0.0, 0.34),
            (1.0, -2.0, 0.0, 0.105),
            (1.0, 2.0, 0.0, 0.105),
            (1.0, 0.0, -2.0, 0.105),
            (1.0, 0.0, 2.0, 0.105),
            (0.875, 0.0, 0.0, 0.14),
            (1.125, 0.0, 0.0, 0.10)
        ]
        if not self.cuda:
            specs = specs[:1]

        def reflect(v):
            return 31.0 - (v.abs() - 31.0).abs()

        indices = []
        coefficients = []
        weights = []
        for scale, sy, sx, weight in specs:
            y = reflect((yy - 15.5) * scale + 15.5 + sy)
            x = reflect((xx - 15.5) * scale + 15.5 + sx)
            y0 = y.floor().long()
            x0 = x.floor().long()
            y1 = (y0 + 1).clamp_max(31)
            x1 = (x0 + 1).clamp_max(31)
            fy = y - y0.float()
            fx = x - x0.float()
            indices.append(torch.stack((
                y0 * 32 + x0,
                y0 * 32 + x1,
                y1 * 32 + x0,
                y1 * 32 + x1
            ), -1))
            coefficients.append(torch.stack((
                (1 - fy) * (1 - fx),
                (1 - fy) * fx,
                fy * (1 - fx),
                fy * fx
            ), -1))
            weights.append(weight)

        self.n_views = len(specs)
        self.view_indices = torch.stack(indices).reshape(-1)
        self.view_coefficients = torch.stack(coefficients).reshape(
            1, self.n_views, 1024, 4, 1
        )
        self.view_weights = torch.tensor(
            weights, dtype=torch.float32, device=self.device
        )
        self.view_weights.div_(self.view_weights.sum())

    def _views(self, images):
        b = len(images)
        x = images.float().mul_(1.0 / 255.0).reshape(b, 1024, 3)
        x = x.index_select(1, self.view_indices)
        x = x.reshape(b, self.n_views, 1024, 4, 3)
        x = (x * self.view_coefficients).sum(3)
        x = x.reshape(b, self.n_views, 32, 32, 3)
        return torch.stack((x, x.flip(3)), dim=1).reshape(-1, 32, 32, 3)

    def _average_views(self, encoded, b, grid):
        x = encoded.reshape(b * 2, self.n_views, grid * grid, -1)
        x = (x * self.view_weights[None, :, None, None]).sum(1)
        x = self._normalize(x)
        if grid == 4:
            x = x.reshape(b * 2, 2, 2, 2, 2, -1)
            x = x.permute(0, 1, 3, 2, 4, 5).reshape(b * 2, 4, -1)
        else:
            x = x.reshape(b * 2, 3, -1)
        return x

    def _finish_features(self, bank):
        groups, count, width = bank.shape
        mean = torch.zeros(
            (groups, 1, width), device=self.device, dtype=torch.float32
        )
        for start in range(0, count, 1024):
            mean.add_(bank[:, start:start + 1024].float().sum(1, keepdim=True))
        mean.div_(count)

        for start in range(0, count, 1024):
            block = bank[:, start:start + 1024]
            x = block.float() - mean
            block.copy_(self._normalize(x).to(self.dtype))
        return mean

    @staticmethod
    def _kernel_transform(similarity):
        s = similarity.float().clamp_(-1, 1)
        global_sim = s.mean(0)
        local2 = s.square().mean(0)
        local3 = (s.square() * s).mean(0)
        result = global_sim * 0.25
        result.addcmul_(global_sim, global_sim, value=0.30)
        result.addcmul_(global_sim.square(), global_sim, value=0.15)
        result.add_(local2, alpha=0.20)
        result.add_(local3, alpha=0.10)
        return result

    def _kernel_add(self, gram, entry):
        bank = entry["features"]
        n = gram.shape[0]
        step = 192 if self.cuda else 64
        bt = bank.transpose(1, 2)
        for start in range(0, n, step):
            end = min(start + step, n)
            rows = bank[:, 2 * start:2 * end]
            sim = torch.bmm(rows, bt)
            kernel = self._kernel_transform(sim)
            del sim
            kernel = kernel.reshape(end - start, 2, n, 2)
            pooled = kernel[:, 0, :, 0] + kernel[:, 0, :, 1]
            pooled.add_(kernel[:, 1, :, 0])
            pooled.add_(kernel[:, 1, :, 1])
            gram[start:end].add_(pooled, alpha=0.25 * entry["weight"])
            del kernel, pooled

    def _build_stream(self, images, stream, gram, weights):
        n = len(images)
        batch_size = 8 if self.cuda else 8
        entries = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = self._views(images[start:end])
            for j, (encoded, grid) in enumerate(
                self._encode_stream(batch, stream)
            ):
                x = self._average_views(encoded, end - start, grid)
                if start == 0:
                    bank = torch.empty(
                        (x.shape[1], 2 * n, x.shape[2]),
                        device=self.device, dtype=self.dtype
                    )
                    entries.append({
                        "features": bank,
                        "weight": weights[j],
                        "grid": grid
                    })
                entries[j]["features"][:, 2 * start:2 * end].copy_(
                    x.transpose(0, 1)
                )
                del x, encoded
            del batch

        for entry in entries:
            entry["mean"] = self._finish_features(entry["features"])
            self._kernel_add(gram, entry)
        stream["entries"] = entries

    def _solve(self, gram, targets, ridge):
        n = len(gram)
        gram.diagonal().add_(ridge)
        if n <= 8192:
            lower = torch.linalg.cholesky(gram)
            return torch.cholesky_solve(targets, lower)

        split = n // 2
        a = gram[:split, :split]
        b = gram[split:, :split]
        c = gram[split:, split:]
        la = torch.linalg.cholesky(a)
        cross = torch.linalg.solve_triangular(
            la, b.T.contiguous(), upper=False
        ).T.contiguous()
        y1 = torch.linalg.solve_triangular(
            la, targets[:split], upper=False
        )
        y2 = targets[split:] - cross @ y1
        c.addmm_(cross, cross.T, beta=1.0, alpha=-1.0)
        lc = torch.linalg.cholesky(c)
        x2 = torch.cholesky_solve(y2, lc)
        del lc
        x1 = torch.linalg.solve_triangular(
            la.T, y1 - cross.T @ x2, upper=True
        )
        return torch.cat((x1, x2), dim=0)

    def _choose_settings(self, n):
        if not self.cuda:
            return (192, 320, 192)

        free, total = torch.cuda.mem_get_info()
        reserve = max(4 * 1024 ** 3, int(total * 0.10))
        available = free - reserve
        workspace = 5 * 1024 ** 3
        for settings in (
            (896, 1408, 896),
            (768, 1152, 768),
            (640, 1024, 768),
            (576, 896, 640),
            (512, 768, 512),
            (384, 640, 384),
            (256, 384, 256)
        ):
            a, b, c = settings
            width = 3 * (16 * a + 16 * b + 9 * c) + 3 * 9 * 24 * 49
            required = 4 * n * width + workspace
            if required < available:
                return settings
        return (192, 320, 192)

    def _offload_for_solve(self, n):
        moved = []
        if not self.cuda or n <= 8192:
            return moved
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        reserve = max(4 * 1024 ** 3, int(total * 0.10))
        needed = int(4.8 * n * n) + 2 * 1024 ** 3
        for stream in self.models:
            for entry in stream["entries"]:
                if free - reserve >= needed:
                    return moved
                bank = entry["features"]
                size = bank.numel() * bank.element_size()
                entry["features"] = bank.cpu()
                moved.append(entry)
                del bank
                free += size
        return moved

    def _select_query_rows(self):
        self.query_rows = 2
        if not self.cuda:
            return
        bank = self.models[0]["entries"][-2]["features"]
        groups, count, width = bank.shape
        bt = bank.transpose(1, 2)
        best_time = float("inf")
        for rows in (2, 8, 16):
            query = torch.zeros(
                (groups, rows, width), device=self.device, dtype=self.dtype
            )
            for _ in range(2):
                torch.bmm(query, bt)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(5):
                torch.bmm(query, bt)
            end.record()
            end.synchronize()
            elapsed = begin.elapsed_time(end)
            if elapsed < best_time:
                best_time = elapsed
                self.query_rows = rows

    def _predict_scores(self, images):
        views = self._views(images)
        result = torch.zeros(
            (1, len(self.classes)), device=self.device, dtype=torch.float32
        )
        for stream in self.models:
            for entry, (encoded, grid) in zip(
                stream["entries"], self._encode_stream(views, stream)
            ):
                x = self._average_views(encoded, 1, grid)
                x = x.transpose(0, 1).contiguous()
                x = self._normalize(x - entry["mean"]).to(self.dtype)
                if self.query_rows > 2:
                    x = x.repeat(1, self.query_rows // 2, 1)
                sim = torch.bmm(
                    x, entry["features"].transpose(1, 2)
                )[:, :2]
                kernel = self._kernel_transform(sim)
                kernel = kernel.reshape(2, self.n_train, 2)
                averaged = kernel.sum((0, 2)).mul_(0.25)
                result.addmm_(
                    averaged[None], self.alpha, alpha=entry["weight"]
                )
        return result + self.prior

    def _prepare_inference(self, image):
        self._select_query_rows()
        self._graph = None
        if not self.cuda:
            self._predict_scores(image)
            return

        self._static_image = image.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._predict_scores(self._static_image).argmax(1)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._static_prediction = self._predict_scores(
                self._static_image
            ).argmax(1)
        self._graph = graph
        self._graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.models = []
        self._graph = None
        self._spatial_cache = {}
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.cuda.empty_cache()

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
            (n, len(self.classes)),
            device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, labels[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)

        angles = torch.arange(
            12, device=self.device, dtype=torch.float32
        ).mul_(math.pi / 6)
        self.directions = torch.stack((angles.cos(), angles.sin()), 0)
        self._prepare_views()

        gram = torch.zeros(
            (n, n), device=self.device, dtype=torch.float32
        )
        settings = self._choose_settings(n)
        specifications = [
            (5, (0.045, 0.090, 0.060, 0.155, 0.100)),
            ("gradient", (0.045, 0.075, 0.125, 0.075)),
            (9, (0.060, 0.105, 0.065))
        ]
        total_weight = sum(sum(w) for _, w in specifications)

        for kind, weights in specifications:
            stream = self._learn_stream(images, kind, settings)
            if self.cuda:
                torch.cuda.empty_cache()
            weights = tuple(w / total_weight for w in weights)
            self._build_stream(images, stream, gram, weights)
            self.models.append(stream)
            if self.cuda:
                torch.cuda.empty_cache()

        first_image = images[:1].clone()
        del images, labels
        moved = self._offload_for_solve(n)
        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False

        diagonal_mean = float(gram.diagonal().mean().item())
        ridge = 0.029 * diagonal_mean + 0.0008
        self.alpha = self._solve(gram, targets, ridge).contiguous()
        del gram, targets

        if self.cuda:
            torch.cuda.empty_cache()
            for entry in moved:
                entry["features"] = entry["features"].to(self.device)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.cuda.empty_cache()

        self._prepare_inference(first_image)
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
        if self._graph is not None:
            if len(images) == 1:
                self._static_image.copy_(images)
                self._graph.replay()
                return self.classes[self._static_prediction.cpu().numpy()]
            predictions = torch.empty(
                len(images), device=self.device, dtype=torch.long
            )
            for i in range(len(images)):
                self._static_image.copy_(images[i:i + 1])
                self._graph.replay()
                predictions[i:i + 1].copy_(self._static_prediction)
        else:
            predictions = torch.cat([
                self._predict_scores(images[i:i + 1]).argmax(1)
                for i in range(len(images))
            ])
        return self.classes[predictions.cpu().numpy()]
