import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.models = []
        self.bank = []
        self._spatial_cache = {}

    def _randperm(self, n):
        return torch.randperm(n, generator=self.rng, device=self.device)

    @staticmethod
    def _normalize(x, eps=1e-7):
        return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + eps)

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
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0).clamp_min_(0)
        vectors = vectors.flip(1)
        dims = min(dims, vectors.shape[1])
        floor = values.mean().clamp_min(1e-8) * regularization
        scale = (values[:dims] + floor + 1e-10).pow(-power)
        transform = vectors[:, :dims] * scale
        return mean, transform.contiguous()

    @staticmethod
    def _project(x, pca):
        return (x.float() - pca[0]) @ pca[1]

    def _kmeans(self, x, count, iterations):
        x = self._normalize(x.float())
        count = min(count, x.shape[0])
        centers = x[self._randperm(x.shape[0])[:count]].clone()
        xh = x.to(self.dtype)
        for iteration in range(iterations):
            sums = torch.zeros_like(centers)
            sizes = torch.zeros(count, device=self.device)
            ct = centers.T.contiguous().to(self.dtype)
            for start in range(0, x.shape[0], 8192):
                xx = x[start:start + 8192]
                labels = (xh[start:start + 8192] @ ct).argmax(1)
                sums.index_add_(0, labels, xx)
                sizes.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
            empty = sizes < 0.5
            replacement = x[torch.randint(
                x.shape[0], (count,), generator=self.rng, device=self.device
            )]
            centers = torch.where(empty[:, None], replacement, self._normalize(sums))
        return centers.T.contiguous().to(self.dtype)

    def _fit_dictionary(self, samples, dims, count, power, reg, beta):
        pca = self._pca(samples, dims, power, reg)
        x = self._normalize(self._project(samples, pca))
        centers = self._kmeans(x, count, 18)
        return {"pca": pca, "centers": centers, "beta": beta}

    def _responses(self, x, dictionary):
        shape = x.shape[:-1]
        x = self._normalize(self._project(x, dictionary["pca"]))
        x = x.reshape(-1, x.shape[-1]).to(self.dtype)
        out = x @ dictionary["centers"]
        out.sub_(0.5).mul_(dictionary["beta"]).exp_()
        norm = torch.linalg.vector_norm(out, dim=1, keepdim=True, dtype=torch.float32)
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

    def _initial(self, images, kind):
        if kind == "gradient":
            return self._gradient(images)
        return self._raw(images, kind)

    def _pool_matrix(self, h, w, gh, gw, sigma, shifts):
        key = (h, w, gh, gw, sigma, tuple(shifts))
        if key in self._spatial_cache:
            return self._spatial_cache[key]
        yy = torch.arange(h, device=self.device, dtype=torch.float32) + 0.5
        xx = torch.arange(w, device=self.device, dtype=torch.float32) + 0.5
        cy = (torch.arange(gh, device=self.device, dtype=torch.float32) + 0.5) * (h / gh)
        cx = (torch.arange(gw, device=self.device, dtype=torch.float32) + 0.5) * (w / gw)
        matrices = []
        for sy, sx in shifts:
            wy = ((yy[None] - cy[:, None] - sy) / (sigma * h / gh)).square()
            wx = ((xx[None] - cx[:, None] - sx) / (sigma * w / gw)).square()
            wy = (-0.5 * wy).exp()
            wx = (-0.5 * wx).exp()
            wy = wy / wy.sum(1, keepdim=True)
            wx = wx / wx.sum(1, keepdim=True)
            m = (wy[:, None, :, None] * wx[None, :, None, :]).reshape(gh * gw, h * w)
            matrices.append(m)
        result = torch.cat(matrices, 0).contiguous().to(self.dtype)
        self._spatial_cache[key] = result
        return result

    def _pool(self, x, grid, sigma, shifts=((0.0, 0.0),)):
        b, h, w, c = x.shape
        matrix = self._pool_matrix(h, w, grid, grid, sigma, shifts)
        return torch.matmul(matrix, x.reshape(b, h * w, c).to(self.dtype))

    def _intermediate(self, x, grid):
        b = x.shape[0]
        pooled = self._pool(x, grid, 0.57)
        return pooled.reshape(b, grid, grid, -1)

    def _next_input(self, x, reduction, grid):
        x = self._intermediate(x, grid)
        x = self._project(x, reduction)
        x = self._patches(x, 3)
        return self._normalize(x, 0.002)

    def _fit_fisher(self, samples):
        pca = self._pca(samples, 24, 0.46, 0.08)
        z = self._project(samples, pca)
        z = z.clamp(-5, 5)
        count = min(24, z.shape[0])
        means = z[self._randperm(z.shape[0])[:count]].clone()
        global_var = z.var(0, unbiased=False).clamp_min(1e-4)
        var = global_var[None].expand(count, -1).clone()
        weights = torch.full((count,), 1.0 / count, device=self.device)
        for iteration in range(22):
            inv = var.reciprocal()
            bias = weights.log() - 0.5 * (
                var.log() + means.square() * inv
            ).sum(1)
            logits = z @ (means * inv).T - 0.5 * z.square() @ inv.T + bias
            q = torch.softmax(logits, dim=1)
            masses = q.sum(0).clamp_min_(1e-5)
            means = (q.T @ z) / masses[:, None]
            var = (q.T @ z.square()) / masses[:, None] - means.square()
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
            "bias": bias
        }

    def _fisher(self, x, model, shifts):
        b, h, w, _ = x.shape
        z = self._project(x, model["pca"]).clamp_(-5, 5)
        z = z.reshape(b, h * w, -1)
        q = torch.softmax(
            z @ model["linear"] + z.square() @ model["quadratic"] + model["bias"],
            dim=-1
        )
        matrix = self._pool_matrix(h, w, 3, 3, 0.65, shifts).float()
        g = matrix.shape[0]
        k = q.shape[2]
        d = z.shape[2]
        weighted = matrix[None, :, :, None] * q[:, None, :, :]
        weighted = weighted.permute(0, 1, 3, 2).reshape(b, g * k, h * w)
        mass = weighted.sum(-1).reshape(b, g, k, 1)
        moments = torch.bmm(
            weighted.to(self.dtype),
            torch.cat((z, z.square()), dim=2).to(self.dtype)
        ).float().reshape(b, g, k, 2 * d)
        first, second = moments.split(d, dim=-1)
        mu = model["means"]
        var = model["var"]
        scale = model["weights"].rsqrt()[None, None, :, None]
        residual = first - mass * mu
        second = (second - 2 * mu * first + mass * mu.square()) / var - mass
        first = residual * torch.rsqrt(var)
        zero = mass - model["weights"][None, None, :, None]
        result = torch.cat((zero, first, second * 0.70710678), dim=-1) * scale
        result = result.sign() * result.abs().sqrt()
        result = result.reshape(b, len(shifts), 9, -1)
        result = self._normalize(result)
        return result.reshape(b, len(shifts), -1)

    def _descriptor(self, response, grid, shifts):
        pooled = self._pool(response, grid, 0.62, shifts).float()
        pooled = pooled.clamp_min_(0).sqrt_()
        pooled = self._normalize(pooled)
        return pooled.reshape(response.shape[0], len(shifts), -1)

    def _learn_stream(self, images, kind, settings):
        sample_count = min(len(images), 1536)
        ids = self._randperm(len(images))[:sample_count]
        sample_images = images.index_select(0, ids).float().mul_(1.0 / 255.0)
        flip = torch.rand(
            (sample_count, 1, 1, 1), generator=self.rng, device=self.device
        ) < 0.5
        sample_images = torch.where(flip, sample_images.flip(2), sample_images)
        parts = []
        for start in range(0, sample_count, 64):
            local = self._initial(sample_images[start:start + 64], kind)
            parts.append(self._sample(local, 4608))
        samples = torch.cat(parts)
        del parts
        if kind == "gradient":
            dims = 80
            power = 0.39
            reg = 0.12
            beta = 6.5
            middle_grid = 12
        elif kind == 5:
            dims = 64
            power = 0.49
            reg = 0.09
            beta = 5.5
            middle_grid = 14
        else:
            dims = 112
            power = 0.47
            reg = 0.075
            beta = 6.5
            middle_grid = 12

        stream = {
            "kind": kind,
            "middle_grid": middle_grid,
            "last_grid": 7 if kind == 5 else 6,
            "layers": [],
            "reductions": [],
            "fisher": None,
            "entries": []
        }
        dictionary = self._fit_dictionary(
            samples, dims, settings[0], power, reg, beta
        )
        stream["layers"].append(dictionary)
        if kind in (5, "gradient"):
            stream["fisher"] = self._fit_fisher(samples)
        del samples

        pooled_samples = []
        for start in range(0, sample_count, 48):
            x = self._initial(sample_images[start:start + 48], kind)
            r = self._responses(x, dictionary)
            pooled_samples.append(self._sample(
                self._intermediate(r, middle_grid), 2304
            ))
        reduction = self._pca(torch.cat(pooled_samples), 96, 0.0, 0.0)
        stream["reductions"].append(reduction)
        del pooled_samples

        parts = []
        for start in range(0, sample_count, 48):
            x = self._initial(sample_images[start:start + 48], kind)
            r = self._responses(x, dictionary)
            local = self._next_input(r, reduction, middle_grid)
            parts.append(self._sample(local, 3072))
        samples = torch.cat(parts)
        del parts
        dictionary2 = self._fit_dictionary(
            samples, 192, settings[1], 0.35, 0.28, 7.0
        )
        stream["layers"].append(dictionary2)
        del samples

        pooled_samples = []
        for start in range(0, sample_count, 48):
            x = self._initial(sample_images[start:start + 48], kind)
            r = self._responses(x, dictionary)
            local = self._next_input(r, reduction, middle_grid)
            r = self._responses(local, dictionary2)
            pooled_samples.append(self._sample(
                self._intermediate(r, stream["last_grid"]), 1700
            ))
        reduction2 = self._pca(torch.cat(pooled_samples), 96, 0.0, 0.0)
        stream["reductions"].append(reduction2)
        del pooled_samples

        parts = []
        for start in range(0, sample_count, 48):
            x = self._initial(sample_images[start:start + 48], kind)
            r = self._responses(x, dictionary)
            local = self._next_input(r, reduction, middle_grid)
            r = self._responses(local, dictionary2)
            local = self._next_input(r, reduction2, stream["last_grid"])
            parts.append(self._sample(local, 1600))
        samples = torch.cat(parts)
        dictionary3 = self._fit_dictionary(
            samples, 160, settings[2], 0.30, 0.40, 6.5
        )
        stream["layers"].append(dictionary3)
        return stream

    @staticmethod
    def _shifts(amount):
        return (
            (0.0, 0.0),
            (-amount, 0.0),
            (amount, 0.0),
            (0.0, -amount),
            (0.0, amount)
        )

    def _encode_stream(self, images, stream, augment):
        kind = stream["kind"]
        x = self._initial(images, kind)
        unit = 0.75 if kind == "gradient" else 1.5
        central = ((0.0, 0.0),)
        shifts = self._shifts(unit) if augment else central
        if stream["fisher"] is not None:
            yield self._fisher(x, stream["fisher"], shifts)

        r = self._responses(x, stream["layers"][0])
        del x
        yield self._descriptor(r, 4, shifts)

        local = self._next_input(
            r, stream["reductions"][0], stream["middle_grid"]
        )
        del r
        r = self._responses(local, stream["layers"][1])
        del local
        shifts = self._shifts(0.65) if augment else central
        yield self._descriptor(r, 4, shifts)

        local = self._next_input(
            r, stream["reductions"][1], stream["last_grid"]
        )
        del r
        r = self._responses(local, stream["layers"][2])
        del local
        shifts = self._shifts(0.30) if augment else central
        yield self._descriptor(r, 3, shifts)

    def _kernel_add(self, gram, features, weight):
        n = gram.shape[0]
        ft = features.T
        step = 768 if self.device.type == "cuda" else 128
        for start in range(0, n, step):
            end = min(n, start + step)
            rows = features[2 * start:2 * end]
            similarity = (rows @ ft).float()
            similarity.clamp_(-1, 1)
            kernel = similarity.square()
            kernel.mul_(0.48)
            kernel.addcmul_(similarity, similarity.square(), value=0.22)
            kernel.add_(similarity, alpha=0.30)
            kernel = kernel.reshape(end - start, 2, n, 2)
            pooled = kernel[:, 0, :, 0] + kernel[:, 0, :, 1]
            pooled.add_(kernel[:, 1, :, 0])
            pooled.add_(kernel[:, 1, :, 1])
            gram[start:end].add_(pooled, alpha=0.25 * weight)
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
        batch_size = 48 if self.device.type == "cuda" else 12
        entries = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = images[start:end].float().mul_(1.0 / 255.0)
            batch = torch.stack((batch, batch.flip(2)), dim=1).flatten(0, 1)
            for j, encoded in enumerate(self._encode_stream(batch, stream, False)):
                if start == 0:
                    features = torch.empty(
                        (2 * n, encoded.shape[-1]),
                        device=self.device,
                        dtype=self.dtype
                    )
                    entries.append({
                        "features": features,
                        "weight": weights[j]
                    })
                entries[j]["features"][2 * start:2 * end].copy_(encoded[:, 0])
        for entry in entries:
            entry["mean"] = self._finish_features(entry["features"])
            self._kernel_add(gram, entry["features"], entry["weight"])
        stream["entries"] = entries

    def _solve(self, gram, targets, ridge):
        n = gram.shape[0]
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

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.models = []
        self.bank = []
        self._spatial_cache = {}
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
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)

        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            available = free - reserve
            if available >= 26 * 1024 ** 3 or n < 30000:
                settings = (768, 1280, 768)
            elif available >= 22 * 1024 ** 3:
                settings = (640, 1024, 640)
            else:
                settings = (512, 768, 512)
        else:
            settings = (256, 384, 256)

        specifications = [
            (5, (0.075, 0.105, 0.155, 0.075)),
            ("gradient", (0.065, 0.095, 0.135, 0.065)),
            (9, (0.075, 0.105, 0.050))
        ]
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

        del images
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False
        diagonal_mean = gram.diagonal().mean()
        ridge = float(diagonal_mean.item()) * 0.045 + 0.0005
        self.alpha = self._solve(gram, targets, ridge).contiguous()
        del gram
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True

        self.shift_weights = torch.tensor(
            [0.44, 0.14, 0.14, 0.14, 0.14],
            device=self.device, dtype=torch.float32
        )
        self._predict_scores(
            torch.as_tensor(
                np.ascontiguousarray(X_train[:1]),
                dtype=torch.uint8, device=self.device
            )
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return self

    def _predict_scores(self, images):
        b = images.shape[0]
        images = images.float().mul_(1.0 / 255.0)
        images = torch.stack((images, images.flip(2)), dim=1).flatten(0, 1)
        result = torch.zeros(
            (b, len(self.classes)), device=self.device, dtype=torch.float32
        )
        for stream in self.models:
            for entry, encoded in zip(
                stream["entries"], self._encode_stream(images, stream, True)
            ):
                x = self._normalize(encoded - entry["mean"])
                x = x.reshape(-1, x.shape[-1]).to(self.dtype)
                similarity = (x @ entry["features"].T).float()
                similarity.clamp_(-1, 1)
                kernel = similarity.square()
                kernel.mul_(0.48)
                kernel.addcmul_(similarity, similarity.square(), value=0.22)
                kernel.add_(similarity, alpha=0.30)
                kernel = kernel.reshape(b, 2, 5, self.n_train, 2)
                averaged = kernel.sum((1, 4)).mul_(0.25)
                averaged = (averaged * self.shift_weights[None, :, None]).sum(1)
                result.addmm_(averaged, self.alpha, alpha=entry["weight"])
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
            np.ascontiguousarray(X),
            device=self.device,
            dtype=torch.uint8
        )

        # Keep every inference operation at the same single-image shape so
        # floating-point reductions and matrix products are batch independent.
        predictions = []
        for i in range(len(images)):
            scores = self._predict_scores(images[i:i + 1])
            predictions.append(scores.argmax(1))

        return self.classes[torch.cat(predictions).cpu().numpy()]
