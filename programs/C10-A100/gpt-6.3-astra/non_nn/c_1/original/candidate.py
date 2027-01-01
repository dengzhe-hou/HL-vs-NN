import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu = self.device.type == "cuda"
        self.dtype = torch.float16 if self.gpu else torch.float32
        self.models = []
        self._spatial_cache = {}
        self._graph = None

    def _randperm(self, n):
        return torch.randperm(n, device=self.device, generator=self.rng)

    def _sample(self, x, count):
        x = x.reshape(-1, x.shape[-1])
        if len(x) <= count:
            return x.float()
        ids = torch.randint(
            len(x), (count,), device=self.device, generator=self.rng
        )
        return x.index_select(0, ids).float()

    @staticmethod
    def _normalize(x, eps=1e-7):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)

    def _pca(self, x, dims, power=0.0, reg=0.0):
        x = x.float()
        mean = x.mean(0)
        x = x - mean
        cov = (x.T @ x) / max(1, len(x) - 1)
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        dims = min(dims, len(values))
        floor = values.clamp_min(0).mean().clamp_min(1e-9) * reg
        values = values[-dims:].flip(0).clamp_min_(0)
        vectors = vectors[:, -dims:].flip(1)
        scale = (values + floor + 1e-10).pow(-power)
        return mean, (vectors * scale).contiguous()

    @staticmethod
    def _project(x, pca):
        return (x.float() - pca[0]) @ pca[1]

    def _kmeans(self, x, count, iterations=22):
        x = self._normalize(x.float())
        count = min(count, len(x))
        centers = x[self._randperm(len(x))[:count]].clone()
        xh = x.to(self.dtype)
        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            sizes = torch.zeros(count, device=self.device)
            ct = centers.T.contiguous().to(self.dtype)
            for start in range(0, len(x), 16384):
                xx = x[start:start + 16384]
                labels = (xh[start:start + 16384] @ ct).argmax(1)
                sums.index_add_(0, labels, xx)
                sizes.index_add_(
                    0, labels, torch.ones_like(labels, dtype=torch.float32)
                )
            ids = torch.randint(
                len(x), (count,), device=self.device, generator=self.rng
            )
            centers = torch.where(
                (sizes < 0.5)[:, None], x.index_select(0, ids),
                self._normalize(sums)
            )
        return centers.T.contiguous().to(self.dtype)

    def _fit_dictionary(self, x, dims, count, power, reg, beta):
        pca = self._pca(x, dims, power, reg)
        z = self._normalize(self._project(x, pca))
        centers = self._kmeans(z, count)
        return {
            "pca": pca,
            "centers": centers,
            "beta": beta
        }

    def _responses(self, x, model):
        shape = x.shape[:-1]
        z = self._normalize(self._project(x, model["pca"]))
        z = z.reshape(-1, z.shape[-1]).to(self.dtype)
        r = z @ model["centers"]
        r.sub_(r.amax(1, keepdim=True)).mul_(model["beta"]).exp_()
        norm = torch.linalg.vector_norm(
            r, dim=1, keepdim=True, dtype=torch.float32
        )
        r.div_(norm.clamp_min_(1e-6).to(self.dtype))
        return r.reshape(*shape, -1)

    @staticmethod
    def _patches(x, size, stride=1):
        b, h, w, c = x.shape
        x = x.unfold(1, size, stride).unfold(2, size, stride)
        return x.permute(0, 1, 2, 4, 5, 3).reshape(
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
        color = (mean - self.color_mean) * 0.65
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
        features = torch.cat((orient * 0.78, unsigned), -1)

        b = len(images)
        features = features.reshape(b, 16, 2, 16, 2, -1).mean((2, 4))
        features = (features + 0.00015).sqrt()
        color = images.reshape(b, 16, 2, 16, 2, 3).mean((2, 4))
        color = (color - self.color_mean) * 0.27
        features = torch.cat((features, color), -1)
        x = self._patches(features, 3)
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.002)

    def _initial(self, images, kind):
        if kind == "gradient":
            return self._gradient(images)
        return self._raw(images, kind)

    def _pool_matrix(self, h, w, grid, sigma):
        key = (h, w, grid, sigma)
        if key not in self._spatial_cache:
            y = torch.arange(h, device=self.device, dtype=torch.float32) + 0.5
            x = torch.arange(w, device=self.device, dtype=torch.float32) + 0.5
            centers = (
                torch.arange(grid, device=self.device, dtype=torch.float32) + 0.5
            )
            cy = centers * (h / grid)
            cx = centers * (w / grid)
            wy = ((y[None] - cy[:, None]) / (sigma * h / grid)).square()
            wx = ((x[None] - cx[:, None]) / (sigma * w / grid)).square()
            wy = torch.softmax(-0.5 * wy, 1)
            wx = torch.softmax(-0.5 * wx, 1)
            matrix = (
                wy[:, None, :, None] * wx[None, :, None, :]
            ).reshape(grid * grid, h * w)
            self._spatial_cache[key] = matrix.contiguous().to(self.dtype)
        return self._spatial_cache[key]

    def _pool(self, x, grid, sigma):
        b, h, w, c = x.shape
        matrix = self._pool_matrix(h, w, grid, sigma)
        return torch.matmul(matrix, x.reshape(b, h * w, c).to(self.dtype))

    def _middle_pool(self, r, grid):
        x = self._pool(r, grid, 0.54).float()
        x = x.clamp_min_(0).sqrt_()
        x = self._normalize(x)
        return x.reshape(len(r), grid, grid, -1)

    def _output_pool(self, r, grid):
        x = self._pool(r, grid, 0.59).float()
        x = x.clamp_min_(0).sqrt_()
        return self._normalize(x)

    def _next_input(self, r, reduction, grid):
        x = self._middle_pool(r, grid)
        x = self._project(x, reduction)
        return self._normalize(self._patches(x, 3), 0.0001)

    def _fit_fisher(self, samples, dims=20, count=20):
        pca = self._pca(samples, dims, 0.46, 0.075)
        z = self._project(samples, pca).clamp_(-5, 5)
        count = min(count, len(z))
        means = z[self._randperm(len(z))[:count]].clone()
        global_var = z.var(0, unbiased=False).clamp_min_(1e-5)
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
            var = torch.maximum(var, 0.055 * global_var[None])
            weights = (masses + 2) / (masses.sum() + 2 * count)

        inv = var.reciprocal()
        bias = weights.log() - 0.5 * (
            var.log() + means.square() * inv
        ).sum(1)
        return {
            "pca": pca,
            "means": means,
            "inv": inv,
            "inv_std": inv.sqrt(),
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
        k, d = q.shape[-1], z.shape[-1]
        weighted = matrix[None, :, :, None] * q[:, None, :, :]
        weighted = weighted.permute(0, 1, 3, 2).reshape(b, 9 * k, h * w)
        mass = weighted.sum(-1).reshape(b, 9, k, 1)
        moments = torch.bmm(
            weighted, torch.cat((z, z2), dim=-1)
        ).reshape(b, 9, k, 2 * d)
        first, second = moments.split(d, -1)
        mu = model["means"]
        second = (
            second - 2 * mu * first + mass * mu.square()
        ) * model["inv"] - mass
        first = (first - mass * mu) * model["inv_std"]
        zero = mass - model["weights"][None, None, :, None]
        out = torch.cat((zero, first, second * 0.70710678), -1)
        out = out * model["scale"]
        out = out.sign() * out.abs().sqrt()
        return self._normalize(out.reshape(b, 9, -1)).flatten(1)

    def _make_views(self):
        specifications = (
            (0.0, 0.0, 1.0, 0.34),
            (-2.0, -2.0, 1.0, 0.105),
            (-2.0, 2.0, 1.0, 0.105),
            (2.0, -2.0, 1.0, 0.105),
            (2.0, 2.0, 1.0, 0.105),
            (0.0, 0.0, 0.875, 0.14),
            (0.0, 0.0, 1.125, 0.10)
        )
        if not self.gpu:
            specifications = (
                (0.0, 0.0, 1.0, 0.6),
                (-1.5, -1.5, 1.0, 0.2),
                (1.5, 1.5, 1.0, 0.2)
            )

        axis = torch.arange(32, device=self.device, dtype=torch.float32)
        indices = []
        coefficients = []
        weights = []

        for sy, sx, scale, weight in specifications:
            y = (axis - 15.5) * scale + 15.5 + sy
            x = (axis - 15.5) * scale + 15.5 + sx
            y = 31.0 - (y.remainder(62.0) - 31.0).abs()
            x = 31.0 - (x.remainder(62.0) - 31.0).abs()
            y0, x0 = y.floor().long(), x.floor().long()
            y1, x1 = (y0 + 1).clamp_max(31), (x0 + 1).clamp_max(31)
            fy, fx = y - y0, x - x0
            idx = torch.stack((
                y0[:, None] * 32 + x0[None],
                y0[:, None] * 32 + x1[None],
                y1[:, None] * 32 + x0[None],
                y1[:, None] * 32 + x1[None]
            ), -1)
            coef = torch.stack((
                (1 - fy[:, None]) * (1 - fx[None]),
                (1 - fy[:, None]) * fx[None],
                fy[:, None] * (1 - fx[None]),
                fy[:, None] * fx[None]
            ), -1)
            indices.append(idx)
            coefficients.append(coef)
            weights.append(weight)

        self.view_index = torch.stack(indices).reshape(-1)
        self.view_coeff = torch.stack(coefficients)[None, ..., None]
        self.view_weights = torch.tensor(
            weights, device=self.device, dtype=torch.float32
        )
        self.view_weights.div_(self.view_weights.sum())
        self.views = len(weights)

    def _augment(self, images):
        b = len(images)
        x = images.float().mul_(1.0 / 255.0).reshape(b, 1024, 3)
        x = x.index_select(1, self.view_index)
        x = x.reshape(b, self.views, 32, 32, 4, 3)
        x = (x * self.view_coeff).sum(-2)
        return torch.stack((x, x.flip(3)), 1).reshape(-1, 32, 32, 3)

    def _average_views(self, x):
        x = x.reshape(-1, self.views, x.shape[-1])
        return (x * self.view_weights[None, :, None]).sum(1)

    def _learn_stream(self, images, kind, settings):
        sample_count = min(len(images), 2048 if self.gpu else 512)
        ids = self._randperm(len(images))[:sample_count]
        sample_images = images.index_select(0, ids).float().mul_(1.0 / 255.0)
        flip = torch.rand(
            (sample_count, 1, 1, 1), device=self.device, generator=self.rng
        ) < 0.5
        sample_images = torch.where(flip, sample_images.flip(2), sample_images)

        if kind == "gradient":
            first = (88, 0.40, 0.12, 7.0)
            grids = (12, 7)
        elif kind == 3:
            first = (27, 0.49, 0.12, 5.0)
            grids = (15, 8)
        elif kind == 5:
            first = (68, 0.49, 0.085, 6.0)
            grids = (14, 8)
        else:
            first = (120, 0.47, 0.075, 7.0)
            grids = (12, 7)

        params = (
            first,
            (224, 0.36, 0.25, 8.5),
            (192, 0.32, 0.32, 8.5)
        )
        stream = {
            "kind": kind,
            "grids": grids,
            "layers": [],
            "reductions": [],
            "outputs": [],
            "fishers": {},
            "entries": []
        }
        chunk = 48 if self.gpu else 16
        input_maps = None

        for level in range(3):
            samples = []
            for start in range(0, sample_count, chunk):
                if level == 0:
                    local = self._initial(sample_images[start:start + chunk], kind)
                else:
                    local = self._normalize(
                        self._patches(input_maps[start:start + chunk].float(), 3),
                        0.0001
                    )
                samples.append(self._sample(local, 3072 if self.gpu else 1024))
            samples = torch.cat(samples)
            dims, power, reg, beta = params[level]
            dictionary = self._fit_dictionary(
                samples, dims, settings["counts"][level], power, reg, beta
            )
            stream["layers"].append(dictionary)

            if (level == 0 and kind in (5, "gradient")) or level == 1:
                stream["fishers"][level] = self._fit_fisher(
                    samples,
                    dims=settings["fisher_dims"],
                    count=settings["fisher_count"]
                )
            del samples

            output_samples = []
            middle_samples = []
            middle_maps = []
            output_grid = 4 if level < 2 else 3

            for start in range(0, sample_count, chunk):
                if level == 0:
                    local = self._initial(sample_images[start:start + chunk], kind)
                else:
                    local = self._normalize(
                        self._patches(input_maps[start:start + chunk].float(), 3),
                        0.0001
                    )
                response = self._responses(local, dictionary)
                pooled = self._output_pool(response, output_grid)
                output_samples.append(pooled.reshape(-1, pooled.shape[-1]))
                if level < 2:
                    middle = self._middle_pool(response, grids[level])
                    middle_samples.append(self._sample(middle, 1536))
                    middle_maps.append(middle.to(self.dtype))
                del response, local, pooled

            input_maps = None
            out_pca = self._pca(
                torch.cat(output_samples),
                settings["output_dims"][level], 0.10, 0.30
            )
            stream["outputs"].append(out_pca)
            del output_samples

            if level < 2:
                reduction = self._pca(
                    torch.cat(middle_samples),
                    settings["middle_dims"][level], 0.06, 0.25
                )
                stream["reductions"].append(reduction)
                del middle_samples
                input_maps = torch.cat([
                    self._project(m, reduction).to(self.dtype)
                    for m in middle_maps
                ])
                del middle_maps

        return stream

    def _encode_stream(self, images, stream):
        x = self._initial(images, stream["kind"])
        for level in range(3):
            if level in stream["fishers"]:
                yield self._fisher(x, stream["fishers"][level])

            r = self._responses(x, stream["layers"][level])
            del x
            grid = 4 if level < 2 else 3
            pooled = self._output_pool(r, grid)
            pooled = self._project(pooled, stream["outputs"][level])
            yield self._normalize(pooled).flatten(1)
            del pooled

            if level < 2:
                x = self._next_input(
                    r, stream["reductions"][level], stream["grids"][level]
                )
            del r

    def _finish_features(self, features):
        mean = torch.zeros(features.shape[1], device=self.device)
        for start in range(0, len(features), 1024):
            mean.add_(features[start:start + 1024].float().sum(0))
        mean.div_(len(features))

        for start in range(0, len(features), 1024):
            block = features[start:start + 1024]
            x = self._normalize(block.float() - mean)
            block.copy_(x.to(self.dtype))
        return mean

    @staticmethod
    def _kernel(similarity):
        s = similarity.clamp_(-1.0, 1.0)
        k = s.square()
        k.mul_(0.46)
        k.addcmul_(s, s.square(), value=0.16)
        k.add_(s, alpha=0.38)
        return k

    def _kernel_add(self, gram, features, weight):
        n = len(gram)
        step = 640 if self.gpu else 128
        for start in range(0, n, step):
            end = min(start + step, n)
            rows = features[2 * start:2 * end]
            similarity = (rows @ features[:2 * end].T).float()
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
        batch_size = 10 if self.gpu else 4
        entries = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = self._augment(images[start:end])
            for j, encoded in enumerate(self._encode_stream(batch, stream)):
                averaged = self._average_views(encoded)
                if start == 0:
                    entries.append({
                        "features": torch.empty(
                            (2 * n, averaged.shape[-1]),
                            device=self.device, dtype=self.dtype
                        ),
                        "weight": weights[j]
                    })
                entries[j]["features"][2 * start:2 * end].copy_(averaged)
                del encoded, averaged
            del batch

        for entry in entries:
            entry["mean"] = self._finish_features(entry["features"])
            self._kernel_add(gram, entry["features"], entry["weight"])
        stream["entries"] = entries

    def _solve(self, gram, targets, ridge):
        n = len(gram)
        gram.diagonal().add_(ridge)
        block_size = 6144 if self.gpu else 2048
        rhs = targets.clone()

        for start in range(0, n, block_size):
            end = min(n, start + block_size)
            diagonal = gram[start:end, start:end]
            lower = torch.linalg.cholesky(diagonal)
            diagonal.copy_(lower)
            rhs[start:end].copy_(
                torch.linalg.solve_triangular(
                    lower, rhs[start:end], upper=False
                )
            )

            if end < n:
                panel = gram[end:, start:end]
                cross = torch.linalg.solve_triangular(
                    lower, panel.T.contiguous(), upper=False
                ).T.contiguous()
                panel.copy_(cross)
                rhs[end:].addmm_(cross, rhs[start:end], alpha=-1.0)

                for row in range(end, n, block_size):
                    stop = min(row + block_size, n)
                    gram[row:stop, end:stop].addmm_(
                        cross[row - end:stop - end],
                        cross[:stop - end].T,
                        alpha=-1.0
                    )
                del cross
            del lower

        last = ((n - 1) // block_size) * block_size
        for start in range(last, -1, -block_size):
            end = min(n, start + block_size)
            if end < n:
                rhs[start:end].addmm_(
                    gram[end:, start:end].T, rhs[end:], alpha=-1.0
                )
            rhs[start:end].copy_(
                torch.linalg.solve_triangular(
                    gram[start:end, start:end].T,
                    rhs[start:end], upper=True
                )
            )
        return rhs.contiguous()

    def _settings(self, n):
        if not self.gpu:
            return {
                "counts": (256, 384, 320),
                "output_dims": (192, 256, 224),
                "middle_dims": (64, 64),
                "fisher_dims": 14,
                "fisher_count": 12
            }

        free, total = torch.cuda.mem_get_info()
        reserve = max(4 * 1024 ** 3, int(0.10 * total))
        available = free - reserve

        configurations = (
            ((1024, 2048, 1536), (640, 1024, 896), (128, 128), 20, 20),
            ((896, 1536, 1280), (448, 768, 640), (112, 112), 16, 16),
            ((768, 1280, 1024), (384, 640, 512), (96, 96), 16, 16),
            ((640, 1024, 768), (320, 512, 384), (96, 96), 14, 12),
            ((512, 768, 640), (256, 384, 320), (80, 80), 12, 10)
        )
        for counts, outputs, middle, fd, fk in configurations:
            dimensions = (
                4 * (16 * outputs[0] + 16 * outputs[1] + 9 * outputs[2])
                + 6 * 9 * fk * (2 * fd + 1)
            )
            bank_bytes = 4 * n * dimensions
            workspace = max(5 * 1024 ** 3, 4 * n * 6144 * 3)
            if bank_bytes + workspace < available:
                break

        return {
            "counts": counts,
            "output_dims": outputs,
            "middle_dims": middle,
            "fisher_dims": fd,
            "fisher_count": fk
        }

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self._graph = None
        self.models = []
        self._spatial_cache = {}

        if self.gpu:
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
        labels = torch.as_tensor(inverse, device=self.device, dtype=torch.long)
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, labels[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)

        color_sum = torch.zeros(3, device=self.device)
        for start in range(0, n, 2048):
            color_sum.add_(images[start:start + 2048].float().sum((0, 1, 2)))
        self.color_mean = color_sum / (n * 1024 * 255.0)

        angles = torch.arange(12, device=self.device, dtype=torch.float32)
        angles.mul_(math.pi / 6)
        self.directions = torch.stack((angles.cos(), angles.sin()), 0)
        self._make_views()

        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        if self.gpu:
            torch.cuda.empty_cache()
        settings = self._settings(n)

        specifications = (
            (5, (0.043, 0.066, 0.043, 0.116, 0.076)),
            ("gradient", (0.036, 0.052, 0.039, 0.098, 0.067)),
            (3, (0.040, 0.030, 0.078, 0.056)),
            (8, (0.047, 0.031, 0.070, 0.045))
        )
        total_weight = sum(sum(weights) for _, weights in specifications)

        for kind, weights in specifications:
            stream = self._learn_stream(images, kind, settings)
            if self.gpu:
                torch.cuda.empty_cache()
            weights = tuple(w / total_weight for w in weights)
            self._build_stream(images, stream, gram, weights)
            self.models.append(stream)
            if self.gpu:
                torch.cuda.empty_cache()

        warmup = images[:1].clone()
        del images

        if self.gpu:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False

        diagonal_mean = gram.diagonal().mean().item()
        ridge = 0.032 * diagonal_mean + 0.0005
        self.alpha = self._solve(gram, targets, ridge)
        del gram, targets

        if self.gpu:
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True
            self._static_image = warmup.clone()
            capture_stream = torch.cuda.Stream()
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                for _ in range(3):
                    self._predict_scores(self._static_image)
            torch.cuda.current_stream().wait_stream(capture_stream)
            torch.cuda.synchronize()

            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=capture_stream):
                self._static_scores = self._predict_scores(self._static_image)
                self._static_prediction = self._static_scores.argmax(1)
            self._graph.replay()
            torch.cuda.synchronize()
        else:
            self._predict_scores(warmup)

        return self

    def _predict_scores(self, images):
        b = len(images)
        batch = self._augment(images)
        result = torch.zeros(
            (b, len(self.classes)), device=self.device, dtype=torch.float32
        )

        for stream in self.models:
            for entry, encoded in zip(
                stream["entries"], self._encode_stream(batch, stream)
            ):
                x = self._average_views(encoded)
                x = self._normalize(x - entry["mean"]).to(self.dtype)
                similarity = (x @ entry["features"].T).float()
                kernel = self._kernel(similarity)
                kernel = kernel.reshape(b, 2, self.n_train, 2)
                averaged = kernel.sum((1, 3)).mul_(0.25)
                result.addmm_(averaged, self.alpha, alpha=entry["weight"])
                del similarity, kernel, averaged, x, encoded

        return result + self.prior

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        images = torch.as_tensor(
            np.ascontiguousarray(X),
            device=self.device, dtype=torch.uint8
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
            return self.classes[predictions.cpu().numpy()]

        predictions = [
            self._predict_scores(images[i:i + 1]).argmax(1)
            for i in range(len(images))
        ]
        return self.classes[torch.cat(predictions).cpu().numpy()]
