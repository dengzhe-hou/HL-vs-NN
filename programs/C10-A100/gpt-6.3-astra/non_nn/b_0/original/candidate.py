import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        self.dtype = torch.float16 if self.cuda else torch.float32
        self.models = []
        self._spatial_cache = {}

    def _randperm(self, n):
        return torch.randperm(n, generator=self.rng, device=self.device)

    @staticmethod
    def _normalize(x, eps=1e-8):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)

    def _sample(self, x, count):
        x = x.reshape(-1, x.shape[-1])
        if len(x) <= count:
            return x.float()
        idx = torch.randint(
            len(x), (count,), generator=self.rng, device=self.device
        )
        return x.index_select(0, idx).float()

    def _pca(self, x, dims, power, regularization):
        x = x.float()
        mean = x.mean(0)
        d = x.shape[1]
        cov = torch.zeros((d, d), dtype=torch.float32, device=self.device)
        for start in range(0, len(x), 8192):
            block = x[start:start + 8192] - mean
            cov.addmm_(block.T, block)
        cov.div_(max(1, len(x) - 1))
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0).clamp_min_(0)
        vectors = vectors.flip(1)
        dims = min(dims, d)
        floor = values.mean().clamp_min(1e-9) * regularization
        scale = (values[:dims] + floor + 1e-10).pow(-power)
        transform = (vectors[:, :dims] * scale).contiguous()
        return mean, transform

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
                xx = x[start:start + 8192]
                similarity = xh[start:start + 8192] @ ct
                labels = similarity.argmax(1)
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
        centers = self._kmeans(x, count, 20 if self.cuda else 10)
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
        floor = 0.028 if size == 3 else 0.035
        x = x * torch.rsqrt(contrast + floor ** 2)
        color = (mean - 0.48) * (0.82 if size == 3 else 0.65)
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
        b = len(images)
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
        center = torch.arange(
            grid, device=self.device, dtype=torch.float32
        ) + 0.5
        cy = center * (h / grid)
        cx = center * (w / grid)
        wy = ((yy[None] - cy[:, None]) / (sigma * h / grid)).square()
        wx = ((xx[None] - cx[:, None]) / (sigma * w / grid)).square()
        wy = (-0.5 * wy).exp()
        wx = (-0.5 * wx).exp()
        wy = wy / wy.sum(1, keepdim=True)
        wx = wx / wx.sum(1, keepdim=True)
        matrix = (
            wy[:, None, :, None] * wx[None, :, None, :]
        ).reshape(grid * grid, h * w)
        matrix = matrix.contiguous().to(self.dtype)
        self._spatial_cache[key] = matrix
        return matrix

    def _pool(self, x, grid, sigma):
        b, h, w, c = x.shape
        matrix = self._pool_matrix(h, w, grid, sigma)
        return torch.matmul(matrix, x.reshape(b, h * w, c).to(self.dtype))

    def _intermediate(self, x, grid, sigma):
        return self._pool(x, grid, sigma).reshape(len(x), grid, grid, -1)

    def _next_input(self, pooled, reduction):
        x = self._project(pooled, reduction)
        x = self._patches(x, 3)
        return self._normalize(x, 0.002)

    def _fit_fisher(self, samples):
        pca = self._pca(samples, 24, 0.46, 0.08)
        z = self._project(samples, pca).clamp_(-5, 5)
        count = min(24, len(z))
        initial = self._kmeans(z, count, 8).T.float()
        means = initial * z.square().sum(1).mean().sqrt() * 0.56
        global_var = z.var(0, unbiased=False).clamp_min_(1e-4)
        var = global_var[None].expand(count, -1).clone()
        weights = torch.full((count,), 1.0 / count, device=self.device)
        z2 = z.square()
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
            "std_inv": var.rsqrt()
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
        g = matrix.shape[0]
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
        first = residual * model["std_inv"]
        zero = mass - model["weights"][None, None, :, None]
        result = torch.cat(
            (zero, first, second * 0.70710678), dim=-1
        ) * model["scale"]
        result = result.sign() * result.abs().sqrt()
        result = self._normalize(result.reshape(b, g, -1))
        return result.reshape(b, -1)

    def _descriptor(self, response, grid, sigma):
        pooled = self._pool(response, grid, sigma).float()
        pooled.clamp_min_(0).sqrt_()
        return self._normalize(pooled).flatten(1)

    def _make_resampler(self, scale):
        pos = torch.arange(32, device=self.device, dtype=torch.float32)
        source = (pos - 15.5) / scale + 15.5
        base = source.floor().long()
        offsets = torch.arange(-1, 3, device=self.device)
        index = base[:, None] + offsets[None]
        dist = (source[:, None] - index).abs()
        a = -0.5
        weights = torch.where(
            dist < 1,
            (a + 2) * dist ** 3 - (a + 3) * dist ** 2 + 1,
            a * dist ** 3 - 5 * a * dist ** 2 + 8 * a * dist - 4 * a
        )
        weights = torch.where(dist < 2, weights, torch.zeros_like(weights))
        index = index.abs()
        index = torch.where(index >= 32, 62 - index, index)
        matrix = torch.zeros((32, 32), device=self.device)
        matrix.scatter_add_(1, index, weights)
        return matrix / matrix.sum(1, keepdim=True)

    def _prepare_views(self):
        offsets = [
            (0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (1, 1), (-1, 1), (1, -1)
        ]
        pos = torch.arange(32, device=self.device)
        indices = []
        for dy, dx in offsets:
            y = (pos + dy).abs()
            x = (pos + dx).abs()
            y = torch.where(y >= 32, 62 - y, y)
            x = torch.where(x >= 32, 62 - x, x)
            indices.append((32 * y[:, None] + x[None, :]).flatten())
        self.view_indices = torch.stack(indices)
        self.zoom_in = self._make_resampler(1.105)
        self.zoom_out = self._make_resampler(0.926)
        self.view_weights = {}
        for count, weights in (
            (1, [1.0]),
            (5, [0.40, 0.15, 0.15, 0.15, 0.15]),
            (7, [0.30, 0.115, 0.115, 0.115, 0.115, 0.145, 0.095]),
            (11, [0.24] + [0.09] * 4 + [0.05] * 4 + [0.12, 0.08])
        ):
            w = torch.tensor(weights, device=self.device, dtype=torch.float32)
            self.view_weights[count] = (w / w.sum()).reshape(1, count, 1)

    @staticmethod
    def _resize(images, matrix):
        x = images.permute(0, 3, 1, 2)
        x = (matrix @ x) @ matrix.T
        return x.permute(0, 2, 3, 1).clamp_(0, 1)

    def _views(self, images, count):
        images = images.float().mul_(1.0 / 255.0)
        images = torch.stack((images, images.flip(2)), dim=1).flatten(0, 1)
        if count == 1:
            return images
        translations = 9 if count == 11 else 5
        idx = self.view_indices[:translations].flatten()
        shifted = images.reshape(len(images), 1024, 3).index_select(1, idx)
        shifted = shifted.reshape(len(images), translations, 32, 32, 3)
        if count == 5:
            return shifted.flatten(0, 1)
        zoom_in = self._resize(images, self.zoom_in)
        zoom_out = self._resize(images, self.zoom_out)
        return torch.cat(
            (shifted, zoom_in[:, None], zoom_out[:, None]), dim=1
        ).flatten(0, 1)

    def _learn_stream(self, images, spec):
        kind = spec["kind"]
        sample_count = min(len(images), 2048 if self.cuda else 384)
        ids = self._randperm(len(images))[:sample_count]
        sample_images = images.index_select(0, ids).float().mul_(1.0 / 255.0)
        flip = torch.rand(
            (sample_count, 1, 1, 1), generator=self.rng, device=self.device
        ) < 0.5
        sample_images = torch.where(flip, sample_images.flip(2), sample_images)
        parts = []
        for start in range(0, sample_count, 48):
            local = self._initial(sample_images[start:start + 48], kind)
            parts.append(self._sample(local, 4096))
        samples = torch.cat(parts)
        del parts, local

        if kind == "gradient":
            first_config = (88, 0.40, 0.12, 6.8)
        elif kind == 3:
            first_config = (27, 0.49, 0.10, 5.1)
        elif kind == 5:
            first_config = (72, 0.49, 0.085, 5.8)
        else:
            first_config = (128, 0.47, 0.075, 6.7)

        stream = {
            "kind": kind,
            "grids": spec["grids"],
            "output_grids": spec["output_grids"],
            "views": spec["views"],
            "layers": [],
            "reductions": [],
            "fisher": None,
            "entries": [],
            "weights": spec["weights"]
        }
        dims, power, reg, beta = first_config
        dictionary = self._fit_dictionary(
            samples, dims, spec["counts"][0], power, reg, beta
        )
        stream["layers"].append(dictionary)
        if spec["fisher"]:
            stream["fisher"] = self._fit_fisher(samples)
        del samples

        pooled_parts = []
        grid = spec["grids"][0]
        for start in range(0, sample_count, 32):
            x = self._initial(sample_images[start:start + 32], kind)
            r = self._responses(x, dictionary)
            pooled_parts.append(self._intermediate(r, grid, 0.56))
            del x, r
        pooled = torch.cat(pooled_parts)
        del pooled_parts, sample_images

        for depth in range(1, len(spec["counts"])):
            reduction_samples = self._sample(pooled, 90000)
            reduction = self._pca(
                reduction_samples, spec["reductions"][depth - 1], 0.0, 0.0
            )
            stream["reductions"].append(reduction)
            del reduction_samples
            parts = []
            for start in range(0, sample_count, 48):
                local = self._next_input(pooled[start:start + 48], reduction)
                parts.append(self._sample(local, 3072 if depth == 1 else 1800))
            samples = torch.cat(parts)
            del parts, local
            if depth == 1:
                config = (256, 0.36, 0.25, 7.7)
            elif depth == 2:
                config = (224, 0.32, 0.34, 7.6)
            else:
                config = (176, 0.30, 0.40, 7.0)
            dims, power, reg, beta = config
            dictionary = self._fit_dictionary(
                samples, dims, spec["counts"][depth], power, reg, beta
            )
            stream["layers"].append(dictionary)
            del samples
            if depth < len(spec["counts"]) - 1:
                pooled_parts = []
                grid = spec["grids"][depth]
                for start in range(0, sample_count, 48):
                    local = self._next_input(pooled[start:start + 48], reduction)
                    r = self._responses(local, dictionary)
                    pooled_parts.append(self._intermediate(r, grid, 0.57))
                    del local, r
                del pooled
                pooled = torch.cat(pooled_parts)
                del pooled_parts
        del pooled
        return stream

    def _aggregate_views(self, x, count):
        if count == 1:
            return x
        x = x.reshape(-1, count, x.shape[-1])
        return (x * self.view_weights[count]).sum(1)

    def _encode_stream(self, images, stream):
        count = stream["views"]
        x = self._initial(images, stream["kind"])
        if stream["fisher"] is not None:
            yield self._aggregate_views(self._fisher(x, stream["fisher"]), count)

        for depth, dictionary in enumerate(stream["layers"]):
            r = self._responses(x, dictionary)
            del x
            grid = stream["output_grids"][depth]
            sigma = 0.61 if depth < 2 else 0.65
            descriptor = self._descriptor(r, grid, sigma)
            yield self._aggregate_views(descriptor, count)
            del descriptor
            if depth < len(stream["reductions"]):
                pooled = self._intermediate(
                    r, stream["grids"][depth], 0.56 if depth == 0 else 0.57
                )
                del r
                x = self._next_input(pooled, stream["reductions"][depth])
                del pooled
            else:
                del r

    @staticmethod
    def _quantize(x):
        scale = x.abs().amax(1, keepdim=True).clamp_min_(1e-10) / 127.0
        q = (x / scale).round_().clamp_(-127, 127).to(torch.int8)
        return q, scale.flatten()

    def _finish_features(self, features):
        rows, dims = features.shape
        mean = torch.zeros(dims, device=self.device)
        for start in range(0, rows, 1024):
            mean.add_(features[start:start + 1024].float().sum(0))
        mean.div_(rows)

        if not self.use_int8:
            for start in range(0, rows, 512):
                block = features[start:start + 512]
                x = self._normalize(block.float() - mean)
                block.copy_(x.to(self.dtype))
            return {"features": features, "mean": mean, "scale": None}

        padded_dims = ((dims + 31) // 32) * 32
        padded_rows = ((rows + 15) // 16) * 16
        bank = torch.zeros(
            (padded_rows, padded_dims), device=self.device, dtype=torch.int8
        )
        scales = torch.zeros(padded_rows, device=self.device)
        for start in range(0, rows, 512):
            end = min(rows, start + 512)
            x = self._normalize(features[start:end].float() - mean)
            q, scale = self._quantize(x)
            bank[start:end, :dims].copy_(q)
            scales[start:end].copy_(scale)
        return {"features": bank, "mean": mean, "scale": scales}

    def _kernel_add(self, linear, nonlinear, entry, weight):
        features = entry["features"]
        scales = entry["scale"]
        n = self.n_train
        step = 512 if self.cuda else 128
        columns = 8192 if self.cuda else 1024
        for start in range(0, n, step):
            end = min(n, start + step)
            r0, r1 = 2 * start, 2 * end
            if scales is not None:
                rows = features[r0:((r1 + 15) // 16) * 16]
                if len(rows) < 32:
                    rows = torch.cat((
                        rows,
                        torch.zeros(
                            (32 - len(rows), features.shape[1]),
                            device=self.device, dtype=torch.int8
                        )
                    ))
            else:
                rows = features[r0:r1]
            for col in range(0, end, columns):
                stop = min(n, col + columns)
                if col >= end:
                    break
                c0, c1 = 2 * col, 2 * stop
                if scales is not None:
                    cols = features[c0:((c1 + 15) // 16) * 16]
                    dots = torch._int_mm(rows, cols.T)
                    sim = dots[:r1 - r0, :c1 - c0].float()
                    sim.mul_(scales[r0:r1, None])
                    sim.mul_(scales[None, c0:c1])
                    del dots
                else:
                    sim = (rows @ features[c0:c1].T).float()
                sim.clamp_(-1, 1)
                sim = sim.reshape(end - start, 2, stop - col, 2)
                linear_part = sim.sum((1, 3)).mul_(0.25 * weight)
                squared = sim.square()
                squared.mul_(0.78 + 0.22 * sim)
                nonlinear_part = squared.sum((1, 3)).mul_(0.25 * weight)
                linear[start:end, col:stop].add_(linear_part)
                nonlinear[start:end, col:stop].add_(nonlinear_part)
                del sim, squared, linear_part, nonlinear_part

    def _symmetrize(self, gram):
        n = len(gram)
        step = 1024
        for start in range(0, n, step):
            end = min(start + step, n)
            if start:
                gram[:start, start:end].copy_(gram[start:end, :start].T)
            block = gram[start:end, start:end]
            low = torch.tril(block)
            block.copy_(low + torch.tril(low, diagonal=-1).T)

    def _build_stream(self, images, stream, linear, nonlinear):
        n = len(images)
        count = stream["views"]
        if self.cuda:
            batch_size = max(4, 112 // (2 * count))
        else:
            batch_size = 4
        buffers = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = self._views(images[start:end], count)
            for j, encoded in enumerate(self._encode_stream(batch, stream)):
                if start == 0:
                    buffers.append(torch.empty(
                        (2 * n, encoded.shape[-1]),
                        device=self.device, dtype=self.dtype
                    ))
                buffers[j][2 * start:2 * end].copy_(encoded)
            del batch, encoded
        for j, weight in enumerate(stream["weights"]):
            entry = self._finish_features(buffers[j])
            buffers[j] = None
            entry["weight"] = weight
            self._kernel_add(linear, nonlinear, entry, weight)
            stream["entries"].append(entry)

    def _solve(self, gram, targets, ridge):
        n = gram.shape[0]
        gram.diagonal().add_(ridge)
        if n <= 12000:
            lower = torch.linalg.cholesky(gram)
            return torch.cholesky_solve(targets, lower)

        split = n // 2
        a = gram[:split, :split]
        b = gram[split:, :split]
        c = gram[split:, split:]
        la = torch.linalg.cholesky(a)
        cross = torch.linalg.solve_triangular(
            la, b.T, upper=False
        ).T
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

    def _select_kernel(self, linear, nonlinear, targets):
        n = len(targets)
        if n < 3000 or not self.cuda:
            return 0.54, 0.045

        train_count = min(18000, int(n * 0.76))
        valid_count = min(4500, n - train_count)
        train = slice(0, train_count)
        valid = slice(train_count, train_count + valid_count)

        y = targets[train].contiguous()
        yv = targets[valid]
        lv = linear[valid, train].contiguous()
        nv = nonlinear[valid, train].float()
        linear_diag = linear.diagonal()[:train_count].mean().item()
        nonlinear_diag = nonlinear.diagonal()[:train_count].float().mean().item()
        candidates = (
            (0.27, 0.035),
            (0.48, 0.035),
            (0.68, 0.035),
            (0.83, 0.035),
            (0.94, 0.035),
            (0.68, 0.10),
            (0.83, 0.10)
        )
        losses = []
        for fraction, reg in candidates:
            k = linear[train, train].clone()
            k.mul_(fraction)
            for start in range(0, train_count, 1024):
                end = min(start + 1024, train_count)
                k[start:end].add_(
                    nonlinear[start:end, train].float(), alpha=1 - fraction
                )
            diagonal = fraction * linear_diag + (1 - fraction) * nonlinear_diag
            ridge = reg * diagonal + 0.0005
            alpha = self._solve(k, y, ridge)
            pred = (lv @ alpha).mul_(fraction)
            pred.addmm_(nv, alpha, alpha=1 - fraction)
            scale = (pred * yv).sum() / pred.square().sum().clamp_min(1e-8)
            loss = (pred * scale - yv).square().sum(1).mean()
            losses.append(loss)
            del k, alpha, pred
        losses = torch.stack(losses)
        probabilities = torch.softmax(
            -(losses - losses.min()) / 0.00065, dim=0
        ).cpu().numpy()
        fraction = sum(float(p) * c[0] for p, c in zip(probabilities, candidates))
        reg = sum(float(p) * c[1] for p, c in zip(probabilities, candidates))
        return float(fraction), float(reg)

    def _specifications(self, capacity):
        if self.cuda and self.use_int8:
            if capacity >= 32.0:
                counts = (
                    (1024, 2048, 1536),
                    (768, 1536, 1280),
                    (768, 1536, 1280),
                    (512, 1280, 1536, 1024)
                )
            elif capacity >= 27.0:
                counts = (
                    (896, 1664, 1280),
                    (640, 1280, 1024),
                    (640, 1280, 1024),
                    (448, 1024, 1280, 896)
                )
            else:
                counts = (
                    (640, 1280, 1024),
                    (512, 1024, 896),
                    (512, 1024, 768),
                    (384, 768, 896, 640)
                )
        elif self.cuda:
            counts = (
                (640, 1024, 768),
                (512, 896, 640),
                (448, 768, 640),
                (320, 640, 640, 448)
            )
        else:
            counts = (
                (192, 320, 192),
                (192, 320, 192),
                (192, 320, 192),
                (128, 192, 192, 128)
            )

        return [
            {
                "kind": 5,
                "counts": counts[0],
                "grids": (14, 8),
                "reductions": (144, 144),
                "output_grids": (4, 4, 3),
                "views": 7 if self.cuda else 1,
                "fisher": True,
                "weights": (0.055, 0.078, 0.129, 0.090)
            },
            {
                "kind": "gradient",
                "counts": counts[1],
                "grids": (12, 7),
                "reductions": (128, 144),
                "output_grids": (4, 4, 3),
                "views": 11 if self.cuda else 1,
                "fisher": True,
                "weights": (0.045, 0.065, 0.105, 0.065)
            },
            {
                "kind": 9,
                "counts": counts[2],
                "grids": (12, 7),
                "reductions": (144, 144),
                "output_grids": (4, 4, 3),
                "views": 7 if self.cuda else 1,
                "fisher": False,
                "weights": (0.057, 0.083, 0.047)
            },
            {
                "kind": 3,
                "counts": counts[3],
                "grids": (16, 10, 6),
                "reductions": (96, 128, 128),
                "output_grids": (4, 4, 3, 2),
                "views": 7 if self.cuda else 1,
                "fisher": False,
                "weights": (0.030, 0.055, 0.066, 0.030)
            }
        ]

    def _check_int8(self):
        if not self.cuda or not hasattr(torch, "_int_mm"):
            return False
        if torch.cuda.get_device_capability(self.device)[0] < 8:
            return False
        a = torch.ones((32, 64), dtype=torch.int8, device=self.device)
        b = torch.ones((64, 64), dtype=torch.int8, device=self.device)
        try:
            c = torch._int_mm(a, b.T)
            return bool((c == 64).all().item())
        except RuntimeError:
            return False

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self.models = []
        self._spatial_cache = {}
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.n_train = n = len(inverse)
        self.use_int8 = self._check_int8()

        if self.cuda:
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            self.reserve = max(4 * 1024 ** 3, int(total * 0.10))
            capacity = (free - self.reserve) / 1024 ** 3
        else:
            capacity = 0.0

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        labels = torch.as_tensor(
            inverse, device=self.device, dtype=torch.long
        )
        order = self._randperm(n)
        images = images.index_select(0, order)
        labels = labels.index_select(0, order)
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

        linear = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        nonlinear = torch.zeros((n, n), device=self.device, dtype=self.dtype)
        specs = self._specifications(capacity)
        if not self.cuda:
            specs = specs[:3]

        stream_times = []
        total_weight = 0.0
        for i, spec in enumerate(specs):
            if self.cuda:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            elapsed = time.monotonic() - started
            if i > 0 and self.cuda:
                estimate = max(stream_times) * (1.18 if i == 3 else 1.05)
                if elapsed + estimate > 3780:
                    if elapsed + 0.62 * estimate > 3780:
                        break
                    spec = dict(spec)
                    spec["views"] = 5
                free, _ = torch.cuda.mem_get_info()
                sizes = sum(
                    k * g * g for k, g in zip(
                        spec["counts"], spec["output_grids"]
                    )
                )
                if spec["fisher"]:
                    sizes += 10584
                buffer_bytes = 2 * n * sizes * 2
                work_bytes = int(2.6 * 1024 ** 3)
                if free - self.reserve < buffer_bytes + work_bytes:
                    break

            stream_start = time.monotonic()
            stream = self._learn_stream(images, spec)
            if self.cuda:
                torch.cuda.empty_cache()
            self._build_stream(images, stream, linear, nonlinear)
            self.models.append(stream)
            total_weight += sum(stream["weights"])
            if self.cuda:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            stream_times.append(time.monotonic() - stream_start)

        warm_image = images[:1].clone()
        del images, labels, order
        self._symmetrize(linear)
        self._symmetrize(nonlinear)
        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False

        if time.monotonic() - started < 3600:
            self.fraction, reg = self._select_kernel(linear, nonlinear, targets)
        else:
            self.fraction, reg = 0.60, 0.045

        for start in range(0, n, 512):
            end = min(n, start + 512)
            linear[start:end].mul_(self.fraction)
            linear[start:end].add_(
                nonlinear[start:end].float(), alpha=1 - self.fraction
            )
        del nonlinear
        if self.cuda:
            torch.cuda.empty_cache()

        diagonal = linear.diagonal().mean().item()
        ridge = reg * diagonal + 0.0005 * total_weight
        self.alpha = self._solve(linear, targets, ridge).contiguous()
        del linear, targets
        if self.cuda:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True

        for stream in self.models:
            for entry in stream["entries"]:
                entry["linear_weight"] = self.fraction * entry["weight"]
                entry["nonlinear_weight"] = (1 - self.fraction) * entry["weight"]
                if entry["scale"] is not None:
                    entry["query"] = torch.zeros(
                        (32, entry["features"].shape[1]),
                        dtype=torch.int8, device=self.device
                    )

        self._predict_scores(warm_image)
        if self.cuda:
            torch.cuda.synchronize()
        return self

    def _similarity(self, x, entry):
        features = entry["features"]
        if entry["scale"] is None:
            return (x.to(self.dtype) @ features.T).float().clamp_(-1, 1)

        q, scale = self._quantize(x)
        query = entry["query"]
        query[:len(x), :q.shape[1]].copy_(q)
        dots = torch._int_mm(query, features.T)
        sim = dots[:len(x), :2 * self.n_train].float()
        sim.mul_(scale[:, None])
        sim.mul_(entry["scale"][None, :2 * self.n_train])
        return sim.clamp_(-1, 1)

    def _predict_scores(self, images):
        result = torch.zeros(
            (1, len(self.classes)), device=self.device, dtype=torch.float32
        )
        views = {}
        for stream in self.models:
            count = stream["views"]
            if count not in views:
                views[count] = self._views(images, count)
            for entry, encoded in zip(
                stream["entries"], self._encode_stream(views[count], stream)
            ):
                x = self._normalize(encoded - entry["mean"])
                similarity = self._similarity(x, entry)
                kernel = similarity.square()
                kernel.mul_(0.78 + 0.22 * similarity)
                kernel.mul_(entry["nonlinear_weight"])
                kernel.add_(similarity, alpha=entry["linear_weight"])
                averaged = kernel.reshape(2, self.n_train, 2).sum((0, 2))
                result.addmm_(averaged[None], self.alpha, alpha=0.25)
        return result + self.prior

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        images = torch.as_tensor(
            np.ascontiguousarray(X), dtype=torch.uint8, device=self.device
        )
        predictions = []
        for i in range(len(images)):
            scores = self._predict_scores(images[i:i + 1])
            predictions.append(scores.argmax(1))
        return self.classes[torch.cat(predictions).cpu().numpy()]
