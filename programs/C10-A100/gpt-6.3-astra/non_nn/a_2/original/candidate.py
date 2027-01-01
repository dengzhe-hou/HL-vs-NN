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
        return torch.randperm(n, device=self.device, generator=self.rng)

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
        cov = (x.T @ x) / max(1, x.shape[0] - 1)
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0).clamp_min_(0)
        vectors = vectors.flip(1)
        dims = min(dims, vectors.shape[1])
        floor = values.mean().clamp_min(1e-8) * regularization
        scale = (values[:dims] + floor + 1e-10).pow(-power)
        transform = vectors[:, :dims] * scale
        return mean.contiguous(), transform.contiguous()

    @staticmethod
    def _project(x, pca):
        return (x.float() - pca[0]) @ pca[1]

    def _kmeans(self, x, count, iterations):
        x = self._normalize(x.float())
        count = min(count, x.shape[0])
        centers = x[self._randperm(x.shape[0])[:count]].clone()
        xh = x.to(self.dtype)
        chunk = 12288 if self.device.type == "cuda" else 2048
        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            sizes = torch.zeros(count, device=self.device)
            ct = centers.T.contiguous().to(self.dtype)
            for start in range(0, x.shape[0], chunk):
                xx = x[start:start + chunk]
                labels = (xh[start:start + chunk] @ ct).argmax(1)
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
        centers = self._kmeans(x, count, 22)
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
        x.mul_(torch.rsqrt(contrast + 0.035 ** 2))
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
        orient.mul_(mag[..., None])
        unsigned = orient[..., :6] + orient[..., 6:]
        features = torch.cat((orient * 0.75, unsigned), dim=-1)
        b = images.shape[0]
        features = features.reshape(b, 16, 2, 16, 2, -1).mean((2, 4))
        features = (features + 0.0002).sqrt()
        color = images.reshape(b, 16, 2, 16, 2, 3).mean((2, 4))
        color = (color - 0.48) * 0.24
        x = self._patches(torch.cat((features, color), dim=-1), 3)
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
        matrix = (wy[:, None, :, None] * wx[None, :, None, :]).reshape(
            gh * gw, h * w
        )
        result = matrix.contiguous().to(self.dtype)
        self._spatial_cache[key] = result
        return result

    def _pool(self, x, grid, sigma):
        b, h, w, c = x.shape
        matrix = self._pool_matrix(h, w, grid, grid, sigma)
        return torch.matmul(matrix, x.reshape(b, h * w, c).to(self.dtype))

    def _intermediate(self, x, grid):
        pooled = self._pool(x, grid, 0.57)
        return pooled.reshape(x.shape[0], grid, grid, -1)

    def _next_from_pooled(self, x, reduction):
        x = self._project(x, reduction)
        x = self._patches(x, 3)
        return self._normalize(x, 0.002)

    def _next_input(self, x, reduction, grid):
        return self._next_from_pooled(self._intermediate(x, grid), reduction)

    def _fit_fisher(self, samples):
        pca = self._pca(samples, 24, 0.46, 0.08)
        z = self._project(samples, pca).clamp_(-5, 5)
        z2 = z.square()
        count = min(24, z.shape[0])
        means = z[self._randperm(z.shape[0])[:count]].clone()
        global_var = z.var(0, unbiased=False).clamp_min(1e-4)
        var = global_var[None].expand(count, -1).clone()
        weights = torch.full((count,), 1.0 / count, device=self.device)
        for _ in range(26):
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
            "inv_std": torch.rsqrt(var),
            "scale": weights.rsqrt()[None, None, :, None]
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
        matrix = self._pool_matrix(h, w, 3, 3, 0.65).float()
        k, d = q.shape[-1], z.shape[-1]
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
        first = residual * model["inv_std"]
        zero = mass - model["weights"][None, None, :, None]
        result = torch.cat((zero, first, second * 0.70710678), dim=-1)
        result.mul_(model["scale"])
        result = result.sign() * result.abs().sqrt()
        return self._normalize(result.reshape(b, 9, -1)).reshape(b, -1)

    def _descriptor(self, response, grid, sigma):
        pooled = self._pool(response, grid, sigma).float()
        pooled.clamp_min_(0).sqrt_()
        return self._normalize(pooled).reshape(response.shape[0], -1)

    def _resample_matrix(self, width, offset):
        dst = torch.arange(32, device=self.device, dtype=torch.float32)
        pos = (dst + 0.5) * (width / 32.0) - 0.5 + offset
        base = pos.floor().long()
        idx = base[:, None] + torch.arange(
            -1, 3, device=self.device, dtype=torch.long
        )[None]
        distance = (pos[:, None] - idx.float()).abs()
        a = -0.5
        weight = torch.where(
            distance < 1,
            (a + 2) * distance.pow(3) - (a + 3) * distance.square() + 1,
            a * distance.pow(3) - 5 * a * distance.square()
            + 8 * a * distance - 4 * a
        )
        idx = torch.where(idx < 0, -idx, idx)
        idx = torch.where(idx > 31, 62 - idx, idx)
        matrix = torch.zeros((32, 32), device=self.device)
        matrix.scatter_add_(1, idx, weight)
        return matrix / matrix.sum(1, keepdim=True)

    def _prepare_views(self):
        specs = [
            (32, 0, 0),
            (32, -2, 0),
            (32, 2, 0),
            (32, 0, -2),
            (32, 0, 2),
            (28, 0.5, 0.5),
            (28, 0.5, 3.5),
            (28, 3.5, 0.5),
            (28, 3.5, 3.5),
            (26, 3, 3),
            (36, -2, -2)
        ]
        self.view_count = len(specs)
        self.view_y = torch.stack([
            self._resample_matrix(size, y) for size, y, x in specs
        ]).contiguous()
        self.view_x = torch.stack([
            self._resample_matrix(size, x).T for size, y, x in specs
        ]).contiguous()
        self.view_weights = torch.tensor(
            [
                0.32,
                0.07, 0.07, 0.07, 0.07,
                0.065, 0.065, 0.065, 0.065,
                0.065, 0.075
            ],
            device=self.device, dtype=torch.float32
        )
        self.view_weights.div_(self.view_weights.sum())
        self.fine_view_weights = torch.tensor(
            [
                0.43,
                0.085, 0.085, 0.085, 0.085,
                0.035, 0.035, 0.035, 0.035,
                0.035, 0.055
            ],
            device=self.device, dtype=torch.float32
        )
        self.fine_view_weights.div_(self.fine_view_weights.sum())

    def _make_views(self, images):
        b = images.shape[0]
        rgb = images.float().mul_(1.0 / 255.0)
        rgb = rgb.permute(0, 3, 1, 2).contiguous()
        views = torch.matmul(
            self.view_y[None, :, None], rgb[:, None]
        )
        views = torch.matmul(views, self.view_x[None, :, None])
        views.clamp_(0, 1)
        views = views.permute(0, 1, 3, 4, 2).contiguous()
        views = torch.stack((views, views.flip(3)), dim=1)
        return views.reshape(b * 2 * self.view_count, 32, 32, 3)

    def _aggregate_views(self, x, fine):
        weights = self.fine_view_weights if fine else self.view_weights
        x = x.reshape(-1, self.view_count, x.shape[-1])
        return torch.matmul(weights, x)

    def _learn_stream(self, images, kind, settings):
        sample_count = min(len(images), 2304)
        ids = self._randperm(len(images))[:sample_count]
        sample_images = images.index_select(0, ids).float().mul_(1.0 / 255.0)
        flip = torch.rand(
            (sample_count, 1, 1, 1), generator=self.rng, device=self.device
        ) < 0.5
        sample_images = torch.where(flip, sample_images.flip(2), sample_images)

        if kind == "gradient":
            dims, power, reg, beta = 80, 0.39, 0.12, 6.5
            middle_grid, last_grid = 12, 6
        elif kind == 5:
            dims, power, reg, beta = 64, 0.49, 0.09, 5.5
            middle_grid, last_grid = 14, 7
        else:
            dims, power, reg, beta = 112, 0.47, 0.075, 6.5
            middle_grid, last_grid = 12, 6

        stream = {
            "kind": kind,
            "middle_grid": middle_grid,
            "last_grid": last_grid,
            "layers": [],
            "reductions": [],
            "fisher": None,
            "entries": []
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

        pooled = []
        for start in range(0, sample_count, 48):
            x = self._initial(sample_images[start:start + 48], kind)
            r = self._responses(x, dictionary)
            pooled.append(self._intermediate(r, middle_grid))
        del x, r
        reduction = self._pca(
            torch.cat([self._sample(p, 2304) for p in pooled]),
            112, 0.0, 0.0
        )
        stream["reductions"].append(reduction)
        parts = []
        for p in pooled:
            local = self._next_from_pooled(p, reduction)
            parts.append(self._sample(local, 3072))
        samples = torch.cat(parts)
        del parts, local
        dictionary2 = self._fit_dictionary(
            samples, 208, settings[1], 0.35, 0.28, 7.0
        )
        stream["layers"].append(dictionary2)
        del samples

        pooled2 = []
        for p in pooled:
            local = self._next_from_pooled(p, reduction)
            r = self._responses(local, dictionary2)
            pooled2.append(self._intermediate(r, last_grid))
        del pooled, p, local, r
        reduction2 = self._pca(
            torch.cat([self._sample(p, 1700) for p in pooled2]),
            112, 0.0, 0.0
        )
        stream["reductions"].append(reduction2)
        parts = []
        for p in pooled2:
            local = self._next_from_pooled(p, reduction2)
            parts.append(self._sample(local, 1600))
        samples = torch.cat(parts)
        del pooled2, parts, local, p
        dictionary3 = self._fit_dictionary(
            samples, 192, settings[2], 0.30, 0.40, 6.7
        )
        stream["layers"].append(dictionary3)
        return stream

    def _encode_stream(self, images, stream):
        x = self._initial(images, stream["kind"])
        if stream["fisher"] is not None:
            yield self._aggregate_views(self._fisher(x, stream["fisher"]), True)

        r = self._responses(x, stream["layers"][0])
        del x
        yield self._aggregate_views(self._descriptor(r, 4, 0.59), True)

        local = self._next_input(
            r, stream["reductions"][0], stream["middle_grid"]
        )
        del r
        r = self._responses(local, stream["layers"][1])
        del local
        yield self._aggregate_views(self._descriptor(r, 4, 0.59), False)

        local = self._next_input(
            r, stream["reductions"][1], stream["last_grid"]
        )
        del r
        r = self._responses(local, stream["layers"][2])
        del local
        yield self._aggregate_views(self._descriptor(r, 3, 0.60), False)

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

    @staticmethod
    def _kernel(similarity):
        similarity.clamp_(-1, 1)
        kernel = similarity.mul(0.20).add_(0.47)
        kernel.mul_(similarity).add_(0.33)
        kernel.mul_(similarity)
        return kernel

    def _kernel_add(self, gram, features, weight):
        n = gram.shape[0]
        step = 512 if self.device.type == "cuda" else 128
        for start in range(0, n, step):
            end = min(n, start + step)
            rows = features[2 * start:2 * end]
            columns = features[:2 * end]
            similarity = (rows @ columns.T).float()
            kernel = self._kernel(similarity)
            del similarity
            kernel = kernel.reshape(end - start, 2, end, 2)
            pooled = kernel[:, 0, :, 0] + kernel[:, 0, :, 1]
            pooled.add_(kernel[:, 1, :, 0])
            pooled.add_(kernel[:, 1, :, 1])
            gram[start:end, :end].add_(pooled, alpha=0.25 * weight)
            del kernel, pooled

    def _build_stream(self, images, stream, gram, weights):
        n = len(images)
        batch_size = 4 if self.device.type == "cuda" else 1
        entries = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = self._make_views(images[start:end])
            for j, encoded in enumerate(self._encode_stream(batch, stream)):
                if start == 0:
                    features = torch.empty(
                        (2 * n, encoded.shape[-1]),
                        device=self.device, dtype=self.dtype
                    )
                    entries.append({
                        "features": features,
                        "weight": weights[j],
                        "chunks": 9 if encoded.shape[-1] == 10584 else (
                            16 if encoded.shape[-1] % 16 == 0 else 9
                        )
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
        rhs = targets.clone()

        for start in range(0, n, block):
            end = min(n, start + block)
            diagonal = gram[start:end, start:end]
            lower = torch.linalg.cholesky(diagonal)
            diagonal.copy_(lower)
            solved = torch.linalg.solve_triangular(
                lower, rhs[start:end], upper=False
            )
            rhs[start:end].copy_(solved)

            if end < n:
                panel = gram[end:, start:end]
                cross = torch.linalg.solve_triangular(
                    lower, panel.T.contiguous(), upper=False
                ).T.contiguous()
                panel.copy_(cross)
                rhs[end:].addmm_(cross, solved, alpha=-1.0)
                for row in range(end, n, block):
                    stop = min(n, row + block)
                    gram[row:stop, end:stop].addmm_(
                        cross[row - end:stop - end],
                        cross[:stop - end].T,
                        beta=1.0, alpha=-1.0
                    )
                del cross, panel
            del lower, solved

        last = ((n - 1) // block) * block
        for start in range(last, -1, -block):
            end = min(n, start + block)
            if end < n:
                rhs[start:end].addmm_(
                    gram[end:, start:end].T, rhs[end:], alpha=-1.0
                )
            lower = gram[start:end, start:end]
            solved = torch.linalg.solve_triangular(
                lower.T, rhs[start:end], upper=True
            )
            rhs[start:end].copy_(solved)
        return rhs

    def _settings(self, n):
        if self.device.type != "cuda":
            return (256, 384, 256)
        free, total = torch.cuda.mem_get_info()
        reserve = max(4 * 1024 ** 3, int(total * 0.10))
        available = free - reserve
        candidates = [
            (1024, 1536, 1024),
            (896, 1408, 1024),
            (768, 1280, 896),
            (704, 1152, 832),
            (640, 1024, 768),
            (576, 896, 640),
            (512, 768, 512),
            (384, 640, 384)
        ]
        for a, b, c in candidates:
            dims = 3 * (16 * a + 16 * b + 9 * c) + 2 * 10584
            bank_bytes = 4 * n * dims
            gram_bytes = 4 * n * n
            workspace = max(
                int(3.5 * 1024 ** 3),
                3 * 4 * n * min(n, 4096) + 1024 ** 3
            )
            if bank_bytes + gram_bytes + workspace <= available:
                return a, b, c
        return candidates[-1]

    def _similarity(self, x, entry):
        features = entry["features"]
        if self.device.type == "cpu":
            return (x @ features.T).float()
        chunks = entry["chunks"]
        d = features.shape[1] // chunks
        queries = x.reshape(2, chunks, d).transpose(0, 1)
        bank = features.reshape(-1, chunks, d).permute(1, 2, 0)
        partial = torch.bmm(queries, bank)
        return partial.sum(0, dtype=torch.float32)

    def _predict_scores(self, images):
        views = self._make_views(images)
        result = torch.zeros(
            (1, len(self.classes)), device=self.device, dtype=torch.float32
        )
        for stream in self.models:
            for entry, encoded in zip(
                stream["entries"], self._encode_stream(views, stream)
            ):
                x = self._normalize(encoded - entry["mean"]).to(self.dtype)
                similarity = self._similarity(x, entry)
                kernel = self._kernel(similarity)
                averaged = kernel.reshape(2, self.n_train, 2).sum((0, 2))
                result.addmm_(
                    averaged[None], self.alpha, alpha=0.25 * entry["weight"]
                )
        return result + self.prior

    def _prepare_inference(self, example):
        self._graph = None
        if self.device.type != "cuda":
            self._predict_scores(example)
            return
        self._input = example.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._predict_scores(self._input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._output = self._predict_scores(self._input).argmax(1)
        self._graph = graph
        self._graph.replay()
        torch.cuda.synchronize()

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
        settings = self._settings(n)
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)

        specifications = [
            (5, (0.060, 0.095, 0.165, 0.090)),
            ("gradient", (0.055, 0.090, 0.145, 0.080)),
            (9, (0.065, 0.100, 0.055))
        ]
        total_weight = sum(sum(w) for _, w in specifications)
        for kind, weights in specifications:
            stream = self._learn_stream(images, kind, settings)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            weights = tuple(w / total_weight for w in weights)
            self._build_stream(images, stream, gram, weights)
            self.models.append(stream)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        example = images[:1].clone()
        del images
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False
        diagonal_mean = gram.diagonal().mean().item()
        ridge = diagonal_mean * 0.038 + 0.0005
        self.alpha = self._solve(gram, targets, ridge).contiguous()
        del gram, targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True
        self._prepare_inference(example)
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
                self._input.copy_(images)
                self._graph.replay()
                return self.classes[self._output.cpu().numpy()]
            indices = torch.empty(len(images), dtype=torch.long, device=self.device)
            for i in range(len(images)):
                self._input.copy_(images[i:i + 1])
                self._graph.replay()
                indices[i:i + 1].copy_(self._output)
            return self.classes[indices.cpu().numpy()]

        predictions = []
        for i in range(len(images)):
            scores = self._predict_scores(images[i:i + 1])
            predictions.append(scores.argmax(1))
        return self.classes[torch.cat(predictions).cpu().numpy()]
