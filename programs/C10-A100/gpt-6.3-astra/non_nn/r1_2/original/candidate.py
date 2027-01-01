import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.models = []
        self.blocks = []
        self._graph = None

    def _unit(self, x, eps=1e-6):
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32)
        return x / norm.clamp_min_(eps).to(x.dtype)

    def _randperm(self, n):
        return torch.randperm(n, generator=self.rng, device=self.device)

    def _reflect(self, x, n):
        x = x.remainder(2 * n - 2)
        return torch.minimum(x, 2 * n - 2 - x)

    def _neighborhood(self, size, offsets):
        p = torch.arange(size, device=self.device)
        y, x = torch.meshgrid(p, p, indexing="ij")
        indices = []
        for dy in offsets:
            for dx in offsets:
                yy = self._reflect(y + dy, size)
                xx = self._reflect(x + dx, size)
                indices.append(yy * size + xx)
        return torch.stack(indices, -1).reshape(-1)

    def _pool_matrix(self, source, target, sigma):
        x = torch.arange(source, device=self.device, dtype=torch.float32)
        centers = (torch.arange(target, device=self.device, dtype=torch.float32) + 0.5)
        centers = centers * (source / target) - 0.5
        a = torch.exp(-0.5 * ((x[None] - centers[:, None]) / sigma).square())
        return (a / a.sum(1, keepdim=True)).to(self.dtype).contiguous()

    def _pool(self, x, a):
        n, h, w, c = x.shape
        t = a.shape[0]
        x = torch.matmul(a, x.reshape(n, h, w * c))
        x = x.reshape(n, t, w, c).transpose(1, 2).reshape(n, w, t * c)
        x = torch.matmul(a, x)
        return x.reshape(n, t, t, c).transpose(1, 2).contiguous()

    def _spatial_matrix(self, size, grid, width):
        p = torch.arange(size, device=self.device, dtype=torch.float32)
        centers = (torch.arange(grid, device=self.device, dtype=torch.float32) + 0.5)
        centers = centers * (size / grid) - 0.5
        sigma = width * size / grid
        a = torch.exp(-0.5 * ((p[None] - centers[:, None]) / sigma).square())
        a = a / a.sum(1, keepdim=True)
        return (a[:, None, :, None] * a[None, :, None, :]).reshape(
            grid * grid, size * size
        ).to(self.dtype).contiguous()

    def _make_views(self):
        settings = [
            (1.00, 0.0, 0.0, 0.0),
            (1.00, -1.6, -1.6, 0.0),
            (1.00, 1.6, -1.6, 0.0),
            (1.00, -1.6, 1.6, 0.0),
            (1.00, 1.6, 1.6, 0.0),
            (0.88, 0.0, 0.0, 0.0),
            (0.94, -1.0, 0.7, -5.0),
            (0.94, 1.0, -0.7, 5.0),
            (1.09, 0.0, 0.0, 0.0),
        ]
        p = torch.arange(32, device=self.device, dtype=torch.float32) - 15.5
        y, x = torch.meshgrid(p, p, indexing="ij")
        inds = []
        weights = []
        view_weights = []
        for scale, tx, ty, angle in settings:
            theta = angle * math.pi / 180.0
            a = scale * math.cos(theta)
            b = scale * math.sin(theta)
            xx = a * x - b * y + 15.5 + tx
            yy = b * x + a * y + 15.5 + ty
            x0 = xx.floor().long()
            y0 = yy.floor().long()
            u = xx - x0
            v = yy - y0
            ii = []
            ww = []
            for j, wy in ((0, 1 - v), (1, v)):
                for i, wx in ((0, 1 - u), (1, u)):
                    ii.append(self._reflect(y0 + j, 32) * 32 + self._reflect(x0 + i, 32))
                    ww.append(wx * wy)
            indices = torch.stack(ii, -1)
            coeff = torch.stack(ww, -1)
            for flip in (False, True):
                inds.append(indices.flip(1) if flip else indices)
                weights.append(coeff.flip(1) if flip else coeff)
                view_weights.append(2.5 if len(view_weights) < 2 else 1.0)
        self.view_index = torch.stack(inds).reshape(-1)
        self.view_coeff = torch.stack(weights).reshape(1, -1, 4, 1)
        self.nviews = len(inds)
        vw = torch.tensor(view_weights, device=self.device, dtype=torch.float32)
        self.view_weights = (vw / vw.sum()).reshape(1, -1, 1)

    def _views(self, images):
        n = images.shape[0]
        x = images.reshape(n, 1024, 3).float()
        x = (x - 127.5) / 64.0
        x = x.index_select(1, self.view_index).reshape(n, -1, 4, 3)
        x = (x * self.view_coeff).sum(2)
        return x.reshape(n * self.nviews, 32, 32, 3)

    def _gradient_map(self, x):
        n = x.shape[0]
        gray = x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114
        dx = gray.index_select(2, self.plus) - gray.index_select(2, self.minus)
        dy = gray.index_select(1, self.plus) - gray.index_select(1, self.minus)
        mag = (dx.square() + dy.square() + 0.0036).sqrt()
        gx = dx / mag.sqrt()
        gy = dy / mag.sqrt()
        oriented = gx[..., None] * self.cosines + gy[..., None] * self.sines
        oriented = oriented.clamp_min_(0)
        oriented = oriented.square() / (mag[..., None].sqrt() + 0.04)
        unsigned = oriented[..., :4] + oriented[..., 4:]
        color = torch.stack(
            (gray * 0.35, (x[..., 0] - x[..., 1]) * 0.5,
             (x[..., 2] - x[..., 1]) * 0.5),
            dim=-1,
        )
        f = torch.cat((oriented, unsigned, color), dim=-1)
        return self._pool(f.to(self.dtype), self.grad_pool).reshape(n, 1024, 15)

    def _raw_patches(self, x, model):
        n = x.shape[0]
        index = model["first_index"]
        kind = model["kind"]
        if kind == 2:
            f = self._gradient_map(x)
            z = f.index_select(1, index).reshape(n, 1024, -1, 15).float()
            color = z[..., 12:]
            color = color - 0.78 * color.mean(-2, keepdim=True)
            z = torch.cat((z[..., :12], color), dim=-1)
            z = z.flatten(2)
            z = z / (z.square().mean(-1, keepdim=True) + 0.012).sqrt()
            return z.to(self.dtype)

        z = x.reshape(n, 1024, 3).index_select(1, index)
        z = z.reshape(n, 1024, -1, 3)
        mean = z.mean(2, keepdim=True)
        z = z - mean
        contrast = (z.square().mean((2, 3), keepdim=True) + 0.035).sqrt()
        z = z / contrast
        if kind == 0:
            z = z + 0.18 * mean
        else:
            chroma = mean - mean.mean(-1, keepdim=True)
            z = z + 0.10 * mean + 0.24 * chroma
        return z.flatten(2).to(self.dtype)

    def _sample_rows(self, x, count):
        x = x.reshape(-1, x.shape[-1])
        if x.shape[0] <= count:
            return x.contiguous()
        indices = torch.randint(
            x.shape[0], (count,), generator=self.rng, device=self.device
        )
        return x.index_select(0, indices)

    def _pca(self, x, dims, power, regularization):
        x = x.reshape(-1, x.shape[-1])
        n, d = x.shape
        dims = min(dims, d, n)
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        covariance = torch.zeros((d, d), device=self.device, dtype=torch.float32)
        step = max(1024, min(8192, 12000000 // d))
        for start in range(0, n, step):
            z = x[start:start + step].float()
            mean.add_(z.sum(0))
            covariance.addmm_(z.T, z)
        mean.div_(n)
        covariance.div_(n)
        covariance.addmm_(mean[:, None], mean[None, :], alpha=-1.0)
        covariance = (covariance + covariance.T) * 0.5
        values, vectors = torch.linalg.eigh(covariance)
        values = values[-dims:].flip(0).clamp_min_(1e-8)
        vectors = vectors[:, -dims:].flip(1)
        if power:
            floor = regularization * values.mean()
            vectors = vectors * (values + floor).pow(-power)[None, :]
        bias = mean @ vectors
        return vectors.to(self.dtype).contiguous(), bias.to(self.dtype).contiguous()

    def _project(self, x, transform, normalize=False):
        w, b = transform
        shape = x.shape[:-1]
        z = x.reshape(-1, x.shape[-1]) @ w
        z.sub_(b)
        if normalize:
            z = self._unit(z)
        return z.reshape(*shape, w.shape[1])

    def _project_bank(self, x, transform):
        out = torch.empty(
            (x.shape[0], transform[0].shape[1]),
            device=self.device,
            dtype=self.dtype,
        )
        for start in range(0, len(x), 8192):
            out[start:start + 8192] = self._project(
                x[start:start + 8192], transform, True
            )
        return out

    def _spherical_mixture(self, x, k, iterations, entropy):
        n, d = x.shape
        k = min(k, n)
        centers = x.index_select(0, self._randperm(n)[:k]).contiguous()
        centers = self._unit(centers)
        for step in range(iterations):
            sums = torch.zeros((k, d), device=self.device, dtype=torch.float32)
            counts = torch.zeros(k, device=self.device, dtype=torch.float32)
            ct = centers.T.contiguous()
            for start in range(0, n, 8192):
                z = x[start:start + 8192]
                similarity = z @ ct
                if step < iterations - 3:
                    labels = similarity.argmax(1)
                    sums.index_add_(0, labels, z.float())
                    counts.index_add_(
                        0, labels,
                        torch.ones(len(z), device=self.device, dtype=torch.float32)
                    )
                else:
                    top, labels = similarity.topk(min(4, k), dim=1)
                    sharpness = 45.0 if d >= 128 else 28.0
                    weights = torch.softmax(top.float() * sharpness, dim=1)
                    for j in range(labels.shape[1]):
                        sums.index_add_(0, labels[:, j], z.float() * weights[:, j:j + 1])
                        counts.index_add_(0, labels[:, j], weights[:, j])
            replacement = x.index_select(0, self._randperm(n)[:k]).float()
            sums = torch.where((counts < 0.5)[:, None], replacement, sums)
            centers = self._unit(sums).to(self.dtype)

        ct = centers.T.contiguous()
        calibration = x.index_select(0, self._randperm(n)[:min(n, 4096)])
        score = (calibration @ ct).float()
        peak = score.amax(1, keepdim=True).clamp_min_(0.03)
        typical = peak.mean()
        scale = 0.6 * typical + 0.4 * peak
        score.div_(scale)
        lower, upper = 0.5, 32.0
        target = min(entropy, math.log(max(k, 2)) * 0.85)
        for _ in range(13):
            mid = 0.5 * (lower + upper)
            logq = torch.log_softmax(score * mid, dim=1)
            h = -(logq.exp() * logq).sum(1).mean().item()
            if h > target:
                lower = mid
            else:
                upper = mid
        return ct, float(typical.item()), 0.5 * (lower + upper)

    def _responsibilities(self, x, mixture):
        centers, peak, concentration = mixture
        shape = x.shape[:-1]
        sim = x.reshape(-1, x.shape[-1]) @ centers
        maximum = sim.amax(1, keepdim=True).clamp_min_(0.03)
        maximum.mul_(0.4).add_(0.6 * peak)
        sim.mul_(concentration / maximum)
        q = torch.softmax(sim, dim=1)
        q.sqrt_()
        return q.reshape(*shape, centers.shape[1])

    def _fit_fisher(self, x, k=96, dims=24):
        x = x[:, :min(dims, x.shape[1])].float().contiguous()
        mean = x.mean(0)
        std = x.std(0, unbiased=False).clamp_min_(1e-5)
        x = ((x - mean) / std).clamp_(-5, 5)
        n, d = x.shape
        k = min(k, n)
        mu = x.index_select(0, self._randperm(n)[:k]).contiguous()
        for _ in range(9):
            logits = x @ mu.T - 0.5 * mu.square().sum(1)
            labels = logits.argmax(1)
            counts = torch.bincount(labels, minlength=k).float()
            sums = torch.zeros_like(mu)
            sums.index_add_(0, labels, x)
            mu = torch.where(
                (counts > 0)[:, None], sums / counts.clamp_min(1)[:, None], mu
            )
        var = torch.ones_like(mu)
        prior = torch.full((k,), 1.0 / k, device=self.device)
        for _ in range(18):
            inv = var.reciprocal()
            a = mu * inv
            b = -0.5 * inv
            c = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
            count = torch.zeros_like(prior)
            sx = torch.zeros_like(mu)
            sx2 = torch.zeros_like(mu)
            for start in range(0, n, 16384):
                z = x[start:start + 16384]
                z2 = z.square()
                logits = z @ a.T + z2 @ b.T + c
                q = torch.softmax(logits, dim=1)
                count.add_(q.sum(0))
                sx.addmm_(q.T, z)
                sx2.addmm_(q.T, z2)
            effective = count[:, None].clamp_min(1.0)
            updated = sx / effective
            mu = torch.where((count > 2)[:, None], updated, mu)
            var = ((sx2 - 2 * mu * sx + count[:, None] * mu.square() + 8.0)
                   / (count[:, None] + 8.0)).clamp_(0.08, 8.0)
            prior = (count + 2.0) / (n + 2.0 * k)
        inv = var.reciprocal()
        a = mu * inv
        b = -0.5 * inv
        c = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
        return {
            "mean": mean,
            "std": std,
            "mu": mu,
            "inv": inv,
            "a": a.T.contiguous(),
            "b": b.T.contiguous(),
            "c": c,
            "prior": prior.rsqrt(),
            "d": d,
            "k": k,
            "spatial": self._spatial_matrix(8, 2, 0.55).float(),
        }

    def _fisher(self, descriptors, g):
        n = descriptors.shape[0]
        d = g["d"]
        k = g["k"]
        x = descriptors.reshape(n, 64, -1)[..., :d].float()
        x = ((x - g["mean"]) / g["std"]).clamp_(-5, 5)
        x2 = x.square()
        logits = x @ g["a"] + x2 @ g["b"] + g["c"]
        q = torch.softmax(logits, dim=-1)
        q = q[:, None] * g["spatial"][None, :, :, None]
        q = q.transpose(2, 3).reshape(n, 4 * k, 64)
        moments = torch.cat((x, x2), dim=2)
        sums = torch.bmm(q, moments).reshape(n, 4, k, 2 * d)
        count = q.sum(2).reshape(n, 4, k, 1)
        sx, sx2 = sums.split(d, dim=-1)
        mu = g["mu"]
        inv = g["inv"]
        prior = g["prior"][:, None]
        first = (sx - count * mu) * inv.sqrt() * prior
        second = ((sx2 - 2 * mu * sx + count * mu.square()) * inv - count)
        second = second * (prior * 0.7071067811865476)
        f = torch.cat((first, second), dim=-1)
        f = torch.sign(f) * torch.sqrt(f.abs() + 1e-12)
        f = self._unit(f.flatten(2))
        return f.flatten(1)

    def _next_patches(self, x, layer):
        n = x.shape[0]
        x = self._pool(x, layer["pool"])
        if layer["compression"] is not None:
            x = self._project(x, layer["compression"])
        h = x.shape[1]
        x = x.reshape(n, h * h, -1)
        x = x.index_select(1, layer["next_index"])
        return x.reshape(n, h * h, -1)

    def _training_samples(self, source, model, previous, count):
        n = source.shape[0]
        size = 32 if previous is None else previous["pool"].shape[0]
        per_image = min(size * size, max(1, math.ceil(count / n)))
        chunks = []
        chunk_size = 32 if previous is None else 48
        for start in range(0, n, chunk_size):
            z = source[start:start + chunk_size]
            if previous is None:
                z = self._raw_patches(z, model)
            else:
                if previous["compression"] is not None:
                    z = self._project(z, previous["compression"])
                b = z.shape[0]
                z = z.reshape(b, size * size, -1)
                pos = torch.randint(
                    size * size, (b, per_image),
                    generator=self.rng, device=self.device
                )
                ids = previous["next_index"].reshape(size * size, -1)[pos]
                ids = ids + torch.arange(b, device=self.device)[:, None, None] * size * size
                z = z.reshape(-1, z.shape[-1]).index_select(0, ids.reshape(-1))
                chunks.append(z.reshape(b * per_image, -1))
                continue
            b = z.shape[0]
            pos = torch.randint(
                size * size, (b, per_image), generator=self.rng, device=self.device
            )
            pos = pos + torch.arange(b, device=self.device)[:, None] * size * size
            chunks.append(z.reshape(-1, z.shape[-1]).index_select(0, pos.reshape(-1)))
        return torch.cat(chunks, 0)[:count].contiguous()

    def _learn_model(self, images, kind):
        offsets = [(-2, -1, 0, 1, 2), (-1, 0, 1), (-3, -1, 1, 3)][kind]
        model = {
            "kind": kind,
            "first_index": self._neighborhood(32, offsets),
            "layers": [],
        }
        sample_count = min(len(images), 3072)
        sample = images.index_select(0, self._randperm(len(images))[:sample_count])
        sample = (sample.float() - 127.5) / 64.0
        flip = torch.rand(
            (sample_count, 1, 1, 1), generator=self.rng, device=self.device
        ) < 0.5
        source = torch.where(flip, sample.flip(2), sample)
        del sample, flip

        sizes = (32, 16, 8, 8)
        components = (384, 1536, 3072, 4096)
        dimensions = ((64, 320, 448, 512),
                      (27, 320, 448, 512),
                      (112, 320, 448, 512))[kind]
        exponents = ((0.43, 0.39, 0.36, 0.33),
                     (0.48, 0.43, 0.39, 0.36),
                     (0.38, 0.38, 0.35, 0.32))[kind]
        entropies = ((2.65, 3.25, 3.65, 3.95),
                     (2.90, 3.50, 3.90, 4.15),
                     (2.55, 3.10, 3.55, 3.80))[kind]
        pool_sigmas = ((0.95, 1.00, 0.72),
                       (0.83, 0.92, 0.63),
                       (1.05, 1.06, 0.78))[kind]
        previous = None
        for level in range(4):
            h = sizes[level]
            local = self._training_samples(source, model, previous, 131072)
            transform = self._pca(
                local, dimensions[level], exponents[level],
                0.08 if level == 0 else 0.18
            )
            descriptors = self._project_bank(local, transform)
            del local
            mixture = self._spherical_mixture(
                descriptors, components[level], 15 if level < 2 else 12,
                entropies[level]
            )
            layer = {
                "pca": transform,
                "mixture": mixture,
                "size": h,
                "grid": 3 if level < 3 else 2,
                "spatial": self._spatial_matrix(
                    h, 3 if level < 3 else 2, 0.54 if level < 2 else 0.58
                ),
                "compression": None,
            }
            if level == 2:
                model["fisher"] = self._fit_fisher(descriptors)
            del descriptors
            model["layers"].append(layer)
            if level == 3:
                break

            target = sizes[level + 1]
            layer["pool"] = self._pool_matrix(h, target, pool_sigmas[level])
            layer["next_index"] = self._neighborhood(target, (-1, 0, 1))
            k = mixture[0].shape[1]
            bank = torch.empty(
                (sample_count, target, target, k),
                device=self.device, dtype=self.dtype
            )
            for start in range(0, sample_count, 24):
                z = source[start:start + 24]
                if previous is None:
                    z = self._raw_patches(z, model)
                else:
                    if previous["compression"] is not None:
                        z = self._project(z, previous["compression"])
                    z = z.reshape(len(z), h * h, -1)
                    z = z.index_select(1, previous["next_index"])
                    z = z.reshape(len(z), h * h, -1)
                z = self._project(z, transform, True)
                q = self._responsibilities(z, mixture)
                q = q.reshape(len(z), h, h, k)
                bank[start:start + len(z)] = self._pool(q, layer["pool"])
            del source, z, q
            if level >= 1:
                subset = self._sample_rows(bank, 65536)
                layer["compression"] = self._pca(
                    subset, 288 if level == 1 else 352, 0.0, 0.0
                )
                del subset
            source = bank
            previous = layer
        return model

    def _average_views(self, x, n):
        x = x.reshape(n, self.nviews, -1)
        return (x.float() * self.view_weights).sum(1)

    def _encode_model(self, views, model):
        n = len(views) // self.nviews
        z = self._raw_patches(views, model)
        results = []
        fisher = None
        for level, layer in enumerate(model["layers"]):
            h = layer["size"]
            z = self._project(z, layer["pca"], True)
            if level == 2:
                fisher = self._average_views(self._fisher(z, model["fisher"]), n)
            q = self._responsibilities(z, layer["mixture"])
            q = q.reshape(len(views), h * h, -1)
            spatial = torch.matmul(layer["spatial"], q)
            spatial = self._unit(spatial)
            results.append(self._average_views(spatial, n))
            if level < 3:
                z = self._next_patches(
                    q.reshape(len(views), h, h, -1), layer
                )
        results.append(fisher)
        return results

    def _normalize_train(self, x):
        n, d = x.shape
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        for start in range(0, n, 1024):
            mean.add_(x[start:start + 1024].float().sum(0))
        mean.div_(n)
        for start in range(0, n, 512):
            z = x[start:start + 512].float() - mean
            x[start:start + len(z)] = self._unit(z).to(self.dtype)
        return mean

    def _compute_blocks(self, images, model):
        n = len(images)
        outputs = None
        batch = 8
        for start in range(0, n, batch):
            views = self._views(images[start:start + batch])
            features = self._encode_model(views, model)
            if outputs is None:
                outputs = [
                    torch.empty((n, f.shape[1]), device=self.device, dtype=self.dtype)
                    for f in features
                ]
            for out, feature in zip(outputs, features):
                out[start:start + len(feature)] = feature
            del views, features
        blocks = []
        for level, out in enumerate(outputs):
            mean = self._normalize_train(out)
            blocks.append({"x": out, "mean": mean, "level": level})
        return blocks

    def _dot(self, a, b):
        if self.dtype == torch.float16:
            return torch.mm(a, b.T, out_dtype=torch.float32)
        return a @ b.T

    def _kernel_transform(self, similarity, quadratic, cubic):
        if cubic:
            return similarity * (1.0 + similarity * (quadratic + cubic * similarity))
        if quadratic:
            return similarity + quadratic * similarity.square()
        return similarity

    def _solve(self, gram, targets, ridge):
        gram.diagonal().add_(ridge)
        factor = torch.linalg.cholesky(gram)
        y = torch.linalg.solve_triangular(factor, targets, upper=False)
        return torch.linalg.solve_triangular(factor.T, y, upper=True)

    def _select_kernel(self, targets):
        n = len(targets)
        default = ([0.07, 0.21, 0.30, 0.31, 0.11], 0.65, 0.20, 0.15)
        if n < 2500:
            return default
        m = min(n, 14000)
        train_n = min(m - 500, int(m * 0.82))
        selection = self._randperm(n)[:m]
        y = targets.index_select(0, selection)
        yt = y[:train_n].contiguous()
        yv = y[train_n:].contiguous()
        group = [
            torch.zeros((m, train_n), device=self.device, dtype=torch.float32)
            for _ in range(5)
        ]
        for block in self.blocks:
            x = block["x"].index_select(0, selection)
            for start in range(0, m, 1536):
                z = self._dot(x[start:start + 1536], x[:train_n])
                group[block["level"]][start:start + len(z)].add_(
                    z, alpha=1.0 / len(self.models)
                )
            del x

        profiles = [
            [0.06, 0.20, 0.31, 0.33, 0.10],
            [0.03, 0.12, 0.32, 0.45, 0.08],
            [0.12, 0.29, 0.28, 0.21, 0.10],
            [0.06, 0.18, 0.27, 0.27, 0.22],
            [0.04, 0.19, 0.36, 0.40, 0.01],
        ]
        candidates = [
            (0.0, 0.0, 0.35),
            (0.35, 0.08, 0.12),
            (0.85, 0.18, 0.10),
            (1.50, 0.50, 0.08),
            (0.50, 0.10, 0.55),
        ]
        best = float("inf")
        choice = default
        for weights in profiles:
            s = torch.zeros_like(group[0])
            for weight, g in zip(weights, group):
                s.add_(g, alpha=weight)
            for quadratic, cubic, ridge in candidates:
                kernel = self._kernel_transform(s, quadratic, cubic)
                gram = kernel[:train_n].clone()
                alpha = self._solve(gram, yt, ridge)
                prediction = kernel[train_n:] @ alpha
                scale = (prediction * yv).sum() / prediction.square().sum().clamp_min(1e-8)
                loss = (prediction * scale - yv).square().mean().item()
                if loss < best:
                    best = loss
                    choice = (weights, quadratic, cubic, ridge)
                del kernel, gram, alpha, prediction
            del s
        return choice

    def _final_ridge(self, targets):
        n = len(targets)
        weights, quadratic, cubic, ridge = self.hyper
        gram = torch.empty((n, n), device=self.device, dtype=torch.float32)
        tile = 1024
        for start in range(0, n, tile):
            end = min(n, start + tile)
            accum = torch.zeros((end - start, n), device=self.device, dtype=torch.float32)
            for block in self.blocks:
                x = block["x"]
                value = self._dot(x[start:end], x)
                accum.add_(value, alpha=weights[block["level"]] / len(self.models))
            gram[start:end] = self._kernel_transform(accum, quadratic, cubic)
            del accum, value
        gram.diagonal().add_(ridge)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if info.item() != 0:
            del factor
            gram.diagonal().add_(0.1)
            factor = torch.linalg.cholesky(gram)
        del gram
        rhs = torch.linalg.solve_triangular(factor, targets, upper=False)
        alpha = torch.linalg.solve_triangular(factor.T, rhs, upper=True)
        del factor, rhs
        return alpha.contiguous()

    def _scores(self, images):
        n = len(images)
        views = self._views(images)
        weights, quadratic, cubic, ridge = self.hyper
        kernel = torch.zeros(
            (n, self.alpha.shape[0]), device=self.device, dtype=torch.float32
        )
        offset = 0
        for model in self.models:
            features = self._encode_model(views, model)
            for level, feature in enumerate(features):
                block = self.blocks[offset]
                z = self._unit(feature - block["mean"]).to(self.dtype)
                x = block["x"]
                if n == 1 and self.device.type == "cuda":
                    z = z.expand(8, -1).contiguous()
                    similarity = self._dot(z, x)[:1]
                else:
                    similarity = self._dot(z, x)
                kernel.add_(similarity, alpha=weights[level] / len(self.models))
                offset += 1
        kernel = self._kernel_transform(kernel, quadratic, cubic)
        return kernel @ self.alpha

    def _prepare_graph(self):
        if self.device.type != "cuda":
            return
        self._static_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._static_output = self._scores(self._static_input).argmax(1)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._static_output = self._scores(self._static_input).argmax(1)
        self._graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.models = []
        self.blocks = []
        self._graph = None
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        labels = torch.as_tensor(inverse, device=self.device, dtype=torch.long)
        targets = torch.zeros(
            (len(labels), len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, labels[:, None], 1.0)
        targets.sub_(targets.mean(0, keepdim=True))

        self._make_views()
        p = torch.arange(32, device=self.device)
        self.plus = self._reflect(p + 1, 32)
        self.minus = self._reflect(p - 1, 32)
        angles = torch.arange(8, device=self.device, dtype=torch.float32) * (math.pi / 4)
        self.cosines = angles.cos()
        self.sines = angles.sin()
        self.grad_pool = self._pool_matrix(32, 32, 0.85)

        for kind in (0, 1, 2):
            model = self._learn_model(images, kind)
            self.models.append(model)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self.blocks.extend(self._compute_blocks(images, model))
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        del images, labels
        self.hyper = self._select_kernel(targets)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.alpha = self._final_ridge(targets)
        del targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self._prepare_graph()
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(X) == 1 and self._graph is not None:
            self._static_input.copy_(torch.from_numpy(np.ascontiguousarray(X)))
            self._graph.replay()
            return self.classes[self._static_output.cpu().numpy()]
        predictions = []
        for start in range(0, len(X), 8):
            images = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 8]),
                device=self.device,
                dtype=torch.uint8,
            )
            predictions.append(self._scores(images).argmax(1))
        return self.classes[torch.cat(predictions).cpu().numpy()]
