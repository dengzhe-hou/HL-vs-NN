import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.models = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32

    def _mm32(self, a, b):
        if a.is_cuda and a.dtype == torch.float16:
            return torch.mm(a, b, out_dtype=torch.float32)
        return a.float() @ b.float()

    def _unit(self, x, floor=1e-6):
        n = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32)
        return x / n.clamp_min_(floor).to(x.dtype)

    def _reflect(self, x, s):
        x = x.remainder(2 * s - 2)
        return torch.minimum(x, 2 * s - 2 - x)

    def _neighbors(self, s, width, dilation=1):
        c = torch.arange(s, device=self.device)
        yy, xx = torch.meshgrid(c, c, indexing="ij")
        d = (torch.arange(width, device=self.device) - width // 2) * dilation
        dy, dx = torch.meshgrid(d, d, indexing="ij")
        y = self._reflect(yy.reshape(-1, 1) + dy.reshape(1, -1), s)
        x = self._reflect(xx.reshape(-1, 1) + dx.reshape(1, -1), s)
        return y * s + x

    def _pool_matrix(self, s, out, sigma):
        x = torch.arange(s, dtype=torch.float32, device=self.device)
        centers = (torch.arange(out, device=self.device) + 0.5) * (s / out) - 0.5
        w = torch.exp(-0.5 * ((centers[:, None] - x[None, :]) / sigma).square())
        w = w / w.sum(1, keepdim=True)
        return torch.einsum("ai,bj->abij", w, w).reshape(out * out, s * s).to(self.dtype)

    def _pool(self, x, w):
        return torch.matmul(w, x)

    def _views(self, branch):
        if branch == 1:
            shifts = [(0, 0), (2, 2), (-2, 2), (2, -2), (-2, -2)]
        else:
            shifts = [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)]

        transforms = [(1.0, y, x) for y, x in shifts]
        transforms.extend([(0.875, 0, 0), (1.125, 0, 0)])
        weights = [3.0, 1.0, 1.0, 1.0, 1.0, 1.25, 0.75]

        p = torch.arange(32, dtype=torch.float32, device=self.device)
        yy, xx = torch.meshgrid(p, p, indexing="ij")
        indices = []
        coeffs = []
        vw = []

        for (scale, sy, sx), weight in zip(transforms, weights):
            for flip in (False, True):
                y = (yy - 15.5) * scale + 15.5 + sy
                x = ((31 - xx if flip else xx) - 15.5) * scale + 15.5 + sx
                yi = y.floor().long()
                xi = x.floor().long()
                fy = y - yi
                fx = x - xi
                ids = []
                ws = []
                for oy, ox in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    iy = self._reflect(yi + oy, 32)
                    ix = self._reflect(xi + ox, 32)
                    ids.append((iy * 32 + ix).flatten())
                    wy = fy if oy else 1 - fy
                    wx = fx if ox else 1 - fx
                    ws.append((wy * wx).flatten())
                indices.append(torch.stack(ids, 0))
                coeffs.append(torch.stack(ws, 0))
                vw.append(weight)

        idx = torch.stack(indices, 0)
        coef = torch.stack(coeffs, 0).to(self.dtype)
        vw = torch.tensor(vw, device=self.device, dtype=torch.float32)
        vw /= vw.sum()
        return idx, coef, vw

    def _augment(self, images, model):
        idx, coef, _ = model["views"]
        b = images.shape[0]
        x = images.reshape(b, 1024, 3).to(self.dtype)
        x = x * (1.0 / 255.0) - 0.5
        out = x[:, idx[:, 0], :] * coef[None, :, 0, :, None]
        for k in range(1, 4):
            out.addcmul_(x[:, idx[:, k], :], coef[None, :, k, :, None])
        return out.reshape(-1, 1024, 3)

    def _random_images(self, n):
        ids = torch.randint(
            self.train_images.shape[0], (n,), generator=self.rng, device=self.device
        )
        x = self.train_images[ids].reshape(n, 1024, 3).to(self.dtype)
        x = x * (1.0 / 255.0) - 0.5
        flip = torch.rand(n, generator=self.rng, device=self.device) < 0.5
        x = x.reshape(n, 32, 32, 3)
        return torch.where(flip[:, None, None, None], x.flip(2), x).reshape(n, 1024, 3)

    def _sample_rows(self, x, count):
        b, s, d = x.shape
        idx = torch.randint(s, (b, count), device=self.device, generator=self.rng)
        rows = torch.arange(b, device=self.device)[:, None]
        return x[rows, idx].reshape(-1, d)

    def _collect(self, fn, images, per_image, batch=96):
        parts = []
        for start in range(0, images, batch):
            b = min(batch, images - start)
            x = self._random_images(b)
            z = fn(x)
            parts.append(self._sample_rows(z, per_image))
        return torch.cat(parts, dim=0)

    def _pca(self, x, out_dim, power, reg):
        n, d = x.shape
        out_dim = min(out_dim, d)
        mean = x.mean(0, dtype=torch.float32)
        cov = torch.zeros((d, d), dtype=torch.float32, device=self.device)
        for start in range(0, n, 8192):
            a = x[start:start + 8192].float()
            a.sub_(mean)
            cov.addmm_(a.T, a)
        cov.div_(max(n - 1, 1))
        cov = (cov + cov.T) * 0.5
        vals, vecs = torch.linalg.eigh(cov)
        vals = vals.clamp_min_(0)
        avg = vals.mean().clamp_min(1e-10)
        vals = vals[-out_dim:].flip(0)
        vecs = vecs[:, -out_dim:].flip(1)
        scale = (vals + reg * avg + 1e-10).pow(-power)
        scale = scale / (vals * scale.square()).sum().clamp_min(1e-10).sqrt()
        mat = vecs * scale
        bias = -(mean @ mat)
        return mat.to(self.dtype).contiguous(), bias.to(self.dtype).contiguous()

    def _project(self, x, pca):
        mat, bias = pca
        shape = x.shape[:-1]
        z = torch.addmm(bias, x.reshape(-1, x.shape[-1]), mat)
        return z.reshape(*shape, mat.shape[1])

    def _kmeans(self, x, k, iterations=13):
        n, d = x.shape
        k = min(k, n)
        perm = torch.randperm(n, generator=self.rng, device=self.device)
        centers = self._unit(x[perm[:k]].float()).to(self.dtype)
        chunk = 8192

        for iteration in range(iterations):
            sums = torch.zeros((k, d), dtype=torch.float32, device=self.device)
            counts = torch.zeros(k, dtype=torch.float32, device=self.device)
            for start in range(0, n, chunk):
                a = x[start:start + chunk]
                labels = (a @ centers.T).argmax(1)
                sums.index_add_(0, labels, a.float())
                counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
            replace = torch.randint(n, (k,), device=self.device, generator=self.rng)
            sums = torch.where((counts > 0)[:, None], sums, x[replace].float())
            centers = self._unit(sums).to(self.dtype)

        return centers.T.contiguous()

    def _dictionary(self, x, k, target, iterations=13):
        centers = self._kmeans(x, k, iterations)
        sample_ids = torch.randint(
            len(x), (min(4096, len(x)),), device=self.device, generator=self.rng
        )
        sim = (x[sample_ids] @ centers).float()
        sim.sub_(sim.amax(1, keepdim=True))
        lo = 0.25
        hi = 512.0
        target = min(target, centers.shape[1] * 0.6)
        for _ in range(14):
            mid = math.sqrt(lo * hi)
            p = torch.softmax(sim * mid, 1)
            effective = (1.0 / p.square().sum(1).clamp_min(1e-12)).median().item()
            if effective > target:
                lo = mid
            else:
                hi = mid
        return centers, math.sqrt(lo * hi)

    def _words(self, x, dictionary):
        centers, temperature = dictionary
        shape = x.shape[:-1]
        v = x.reshape(-1, x.shape[-1]) @ centers
        v.mul_(temperature)
        v = torch.softmax(v, dim=1)
        v.sqrt_()
        return v.view(*shape, centers.shape[1])

    def _raw_patches(self, x, model):
        idx = model["raw_idx"]
        b = x.shape[0]
        patches = x[:, idx, :]
        mu = patches.mean(2, keepdim=True)
        patches.sub_(mu * model["dc"])
        patches = patches.reshape(b, 1024, -1)
        n = torch.linalg.vector_norm(
            patches, dim=-1, keepdim=True, dtype=torch.float32
        )
        n = (n.square() + 0.0009 * patches.shape[-1]).sqrt_()
        return patches / n.to(self.dtype)

    def _hog_cells(self, x, model):
        b = x.shape[0]
        im = x.reshape(b, 32, 32, 3)
        ids = model["diff_idx"]
        dx = (im[:, :, ids[1]] - im[:, :, ids[0]]).reshape(b, 1024, 3)
        dy = (im[:, ids[1]] - im[:, ids[0]]).reshape(b, 1024, 3)
        strength = dx.square() + dy.square()
        channel = strength.argmax(-1, keepdim=True)
        gx = dx.gather(2, channel)
        gy = dy.gather(2, channel)
        mag = (gx.float().square() + gy.float().square() + 1e-8).sqrt_()
        direction = torch.cat((gx, gy), 2)
        direction = direction / mag.to(self.dtype)
        hist = (direction @ model["orient"]).clamp_min_(0)
        hist.square_().square_()
        hist.mul_(mag.to(self.dtype))
        hist = self._pool(hist, model["pool0"])
        unsigned = hist[:, :, :8] + hist[:, :, 8:]
        norm = torch.linalg.vector_norm(
            unsigned, dim=-1, keepdim=True, dtype=torch.float32
        )
        contrast = norm / (norm + 0.10)
        denom = (norm + 0.025).to(self.dtype)
        hist = hist / denom
        unsigned = unsigned / denom
        rgb = self._pool(x, model["pool0"])
        rgb2 = self._pool(x.square(), model["pool0"])
        std = (rgb2.float() - rgb.float().square()).clamp_min_(0).sqrt_().to(self.dtype)
        lum = rgb.mean(2, keepdim=True)
        chroma = rgb - lum
        return torch.cat(
            (
                hist,
                unsigned,
                rgb * 0.65,
                chroma * 1.5,
                std * 1.4,
                contrast.to(self.dtype) * 0.5,
            ),
            dim=2,
        )

    def _cells(self, x, model):
        if model["branch"] == 2:
            return self._hog_cells(x, model)
        z = self._raw_patches(x, model)
        z = self._unit(self._project(z, model["raw_pca"]), 0.24)
        words = self._words(z, model["raw_dict"])
        pooled = self._pool(words, model["pool0"])
        return self._unit(pooled, 0.05)

    def _context(self, cells, level, sample_count=None):
        z = self._project(cells, level["cell_pca"])
        z = self._unit(z, level["floor"])
        idx = level["idx"]
        b = z.shape[0]
        if sample_count is None:
            patches = z[:, idx, :]
            return patches.reshape(b, idx.shape[0], -1)
        pos = torch.randint(
            idx.shape[0],
            (b, sample_count),
            device=self.device,
            generator=self.rng,
        )
        rows = torch.arange(b, device=self.device)[:, None, None]
        patches = z[rows, idx[pos]]
        return patches.reshape(b * sample_count, -1)

    def _local(self, cells, level):
        context = self._context(cells, level)
        z = self._project(context, level["context_pca"])
        return self._unit(z, 0.25)

    def _mid(self, x, model):
        cells = self._cells(x, model)
        return self._local(cells, model["mid"])

    def _deep_cells(self, x, model):
        z = self._mid(x, model)
        words = self._words(z, model["mid"]["dict"])
        pooled = self._pool(words, model["pool1"])
        return self._unit(pooled, 0.04)

    def _fit_level(
        self,
        cell_fn,
        side,
        width,
        cell_dim,
        local_dim,
        count,
        target,
        cell_power,
        local_power,
        sample_images,
        per_image,
    ):
        level = {
            "idx": self._neighbors(side, width),
            "floor": 0.40 if side == 16 else 0.35,
        }
        sample = self._collect(
            cell_fn,
            min(sample_images, 4096),
            min(per_image, 24),
            batch=64,
        )
        level["cell_pca"] = self._pca(sample, cell_dim, cell_power, 0.11)
        del sample

        parts = []
        for start in range(0, sample_images, 64):
            b = min(64, sample_images - start)
            cells = cell_fn(self._random_images(b))
            parts.append(self._context(cells, level, per_image))
        contexts = torch.cat(parts, 0)
        del parts, cells

        level["context_pca"] = self._pca(contexts, local_dim, local_power, 0.10)
        local = self._unit(self._project(contexts, level["context_pca"]), 0.25)
        del contexts
        level["dict"] = self._dictionary(local, count, target, 14)
        return level, local

    def _fit_fisher(self, local, components=48, dim=48):
        dim = min(dim, local.shape[1])
        x = local[:, :dim].float()
        mean = x.mean(0)
        std = x.std(0, unbiased=False).clamp_min_(1e-5)
        x = (x - mean) / std
        x.clamp_(-6.0, 6.0)
        k = min(components, len(x))
        init = self._kmeans(self._unit(x).to(self.dtype), k, 8)
        centers = init.T.float() * (0.65 * math.sqrt(dim))
        var = torch.ones_like(centers) * 0.75
        weight = torch.full((k,), 1.0 / k, device=self.device)
        xx = x.square()
        temperature = 1.15

        for iteration in range(20):
            inv = var.reciprocal()
            linear = centers * inv
            quadratic = -0.5 * inv
            bias = weight.clamp_min(1e-8).log() - 0.5 * (
                centers.square() * inv + var.log()
            ).sum(1)
            logits = x @ linear.T
            logits.addmm_(xx, quadratic.T)
            logits.add_(bias)
            q = torch.softmax(logits / temperature, dim=1)
            mass = q.sum(0).clamp_min_(1e-5)
            centers = (q.T @ x) / mass[:, None]
            var = (q.T @ xx) / mass[:, None] - centers.square()
            var = (0.97 * var + 0.03).clamp_(0.09, 6.0)
            weight = (mass + 2.0) / (len(x) + 2.0 * k)

        inv = var.reciprocal()
        bias = weight.log() - 0.5 * (centers.square() * inv + var.log()).sum(1)
        mat = torch.cat((centers * inv, -0.5 * inv), dim=1).T.contiguous()
        return {
            "mean": mean,
            "std": std,
            "dim": dim,
            "mat": mat / temperature,
            "bias": bias / temperature,
            "mu": centers,
            "invstd": inv.sqrt(),
            "inv": inv,
            "weight": weight.rsqrt(),
        }

    def _fisher(self, z, model):
        g = model["fisher"]
        b, n, _ = z.shape
        d = g["dim"]
        x = (z[:, :, :d].float() - g["mean"]) / g["std"]
        x.clamp_(-6.0, 6.0)
        xx = torch.cat((x, x.square()), dim=2)
        logits = torch.addmm(g["bias"], xx.reshape(-1, 2 * d), g["mat"])
        q = torch.softmax(logits, 1).reshape(b, n, -1)
        spatial = model["fisher_pool"]
        q = q[:, None, :, :] * spatial[None, :, :, None]
        q = q.permute(0, 1, 3, 2).reshape(b, -1, n)
        mass = q.sum(2, keepdim=True)
        moments = torch.bmm(q, xx)
        k = g["mu"].shape[0]
        mass = mass.reshape(b, -1, k, 1)
        moments = moments.reshape(b, -1, k, 2 * d)
        m1 = moments[:, :, :, :d]
        m2 = moments[:, :, :, d:]
        mu = g["mu"]
        first = (m1 - mass * mu) * g["invstd"]
        second = (
            (m2 - 2.0 * m1 * mu + mass * mu.square()) * g["inv"] - mass
        ) * (1.0 / math.sqrt(2.0))
        v = torch.cat((first, second), dim=3)
        v.mul_(g["weight"][None, None, :, None])
        v = v.sign() * v.abs().sqrt_()
        v = self._unit(v.flatten(2), 1e-7)
        return v.flatten(1)

    def _histogram(self, words, pool, power):
        h = self._pool(words, pool).float()
        h.clamp_min_(0)
        h.pow_(power)
        return self._unit(h, 1e-7).flatten(1)

    def _aggregate(self, feature, b, model):
        w = model["views"][2]
        z = feature.reshape(b, len(w), -1)
        return torch.sum(z * w[None, :, None], dim=1)

    def _encode(self, images, model):
        b = images.shape[0]
        x = self._augment(images, model)
        local = self._mid(x, model)
        del x
        fisher = self._aggregate(self._fisher(local, model), b, model)
        words = self._words(local, model["mid"]["dict"])
        del local
        mid = self._aggregate(
            self._histogram(words, model["mid_pool"], 0.72), b, model
        )
        deep_cells = self._unit(self._pool(words, model["pool1"]), 0.04)
        del words
        deep_local = self._local(deep_cells, model["deep"])
        del deep_cells
        deep_words = self._words(deep_local, model["deep"]["dict"])
        deep = self._aggregate(
            self._histogram(deep_words, model["deep_pool"], 0.75), b, model
        )
        return torch.cat((fisher, mid, deep), 1)

    def _fit_descriptor(self, branch):
        model = {
            "branch": branch,
            "views": self._views(branch),
            "pool0": self._pool_matrix(32, 16, 1.05 if branch != 2 else 1.25),
            "pool1": self._pool_matrix(16, 8, 1.04),
            "mid_pool": self._pool_matrix(16, 4, 2.15),
            "deep_pool": self._pool_matrix(8, 3, 1.48),
            "fisher_pool": self._pool_matrix(16, 2, 4.3).float(),
        }

        if branch < 2:
            width = 3 if branch == 0 else 6
            model["raw_idx"] = self._neighbors(32, width)
            model["dc"] = 0.86 if branch == 0 else 0.94
            sample = self._collect(
                lambda x: self._raw_patches(x, model),
                4096,
                48,
                batch=96,
            )
            model["raw_pca"] = self._pca(
                sample,
                27 if branch == 0 else 96,
                0.49,
                0.085 if branch == 0 else 0.14,
            )
            sample = self._unit(self._project(sample, model["raw_pca"]), 0.24)
            model["raw_dict"] = self._dictionary(
                sample,
                512 if branch == 0 else 1536,
                12 if branch == 0 else 22,
                16,
            )
            del sample
        else:
            c = torch.arange(32, device=self.device)
            model["diff_idx"] = (
                self._reflect(c - 1, 32),
                self._reflect(c + 1, 32),
            )
            angle = torch.arange(16, device=self.device) * (math.pi / 8)
            model["orient"] = torch.stack((angle.cos(), angle.sin()), 0).to(self.dtype)

        if branch == 0:
            width, cell_dim, local_dim = 3, 128, 320
            cell_power, local_power = 0.32, 0.20
        elif branch == 1:
            width, cell_dim, local_dim = 3, 224, 384
            cell_power, local_power = 0.29, 0.19
        else:
            width, cell_dim, local_dim = 5, 31, 320
            cell_power, local_power = 0.35, 0.28

        model["mid"], local = self._fit_level(
            lambda x: self._cells(x, model),
            16,
            width,
            cell_dim,
            local_dim,
            2048,
            24 if branch != 2 else 32,
            cell_power,
            local_power,
            6144,
            32,
        )
        model["fisher"] = self._fit_fisher(local, 48, 48)
        del local

        model["deep"], local = self._fit_level(
            lambda x: self._deep_cells(x, model),
            8,
            3,
            192,
            448,
            6144,
            42 if branch != 1 else 52,
            0.28,
            0.18,
            7168,
            24,
        )
        del local

        fdim = 4 * model["fisher"]["mu"].numel() * 2
        mdim = 16 * model["mid"]["dict"][0].shape[1]
        ddim = 9 * model["deep"]["dict"][0].shape[1]
        model["dims"] = (fdim, mdim, ddim)
        model["mix"] = (
            (0.14, 0.38, 0.48)
            if branch != 2
            else (0.20, 0.40, 0.40)
        )
        return model

    def _normalize_features(self, x, model):
        pieces = []
        start = 0
        for dim, weight in zip(model["dims"], model["mix"]):
            end = start + dim
            z = x[:, start:end].float() - model["center"][start:end]
            z = self._unit(z, 1e-7)
            z.mul_(math.sqrt(weight))
            pieces.append(z.to(self.dtype))
            start = end
        return torch.cat(pieces, 1)

    def _training_features(self, model):
        n = len(self.train_images)
        d = sum(model["dims"])
        features = torch.empty((n, d), device=self.device, dtype=self.dtype)
        center = torch.zeros(d, device=self.device, dtype=torch.float32)
        batch = 24 if self.device.type == "cuda" else 4
        for start in range(0, n, batch):
            z = self._encode(self.train_images[start:start + batch], model)
            features[start:start + len(z)].copy_(z)
            center.add_(z.sum(0))
        model["center"] = center / n
        for start in range(0, n, 256):
            sl = slice(start, start + 256)
            features[sl].copy_(self._normalize_features(features[sl], model))
        return features

    def _kernel(self, dot):
        return dot * (0.55 + dot * (0.32 + 0.13 * dot))

    def _gram(self, features):
        n = features.shape[0]
        gram = torch.empty((n, n), device=self.device, dtype=torch.float32)
        block = 1024
        for start in range(0, n, block):
            end = min(start + block, n)
            scores = self._mm32(features[start:end], features.T)
            gram[start:end].copy_(self._kernel(scores))
        return gram

    def _solve(self, gram, targets, ridge):
        gram.diagonal().add_(ridge)
        info = torch.empty((), dtype=torch.int32, device=self.device)
        factor = gram.T
        torch.linalg.cholesky_ex(
            factor,
            upper=False,
            check_errors=False,
            out=(factor, info),
        )
        if info.item() != 0:
            raise RuntimeError("Kernel ridge Cholesky factorization failed")
        tmp = torch.linalg.solve_triangular(factor, targets, upper=False)
        return torch.linalg.solve_triangular(factor.T, tmp, upper=True)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.models = []
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        labels = np.asarray(y_train).reshape(-1)
        self.classes, class_ids = np.unique(labels, return_inverse=True)
        self.train_images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        n = len(labels)
        nc = len(self.classes)
        ids = torch.as_tensor(class_ids, dtype=torch.long, device=self.device)
        targets = torch.zeros((n, nc), dtype=torch.float32, device=self.device)
        targets.scatter_(1, ids[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)
        joint = None
        offloaded = None
        branch_weights = (0.36, 0.36, 0.28)

        for branch in range(3):
            model = self._fit_descriptor(branch)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            features = self._training_features(model)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            gram = self._gram(features)
            weight = branch_weights[branch]
            if joint is None:
                joint = gram * weight
            else:
                joint.add_(gram, alpha=weight)

            model["alpha"] = self._solve(gram, targets, 0.085)
            model["weight"] = weight
            del gram

            if branch == 0 and self.device.type == "cuda":
                offloaded = features.cpu()
                del features
            else:
                model["features"] = features
                del features

            self.models.append(model)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        joint_alpha = self._solve(joint, targets, 0.055)
        del joint, targets, self.train_images

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            self.models[0]["features"] = offloaded.to(self.device)
            del offloaded

        for model in self.models:
            model["alpha"] = (
                0.40 * model["alpha"] + 0.60 * joint_alpha
            ) * model["weight"]

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        return self

    def _predict_batch(self, images):
        scores = self.prior[None, :].expand(len(images), -1).clone()
        for model in self.models:
            z = self._normalize_features(self._encode(images, model), model)
            dots = self._mm32(z, model["features"].T)
            scores.addmm_(self._kernel(dots), model["alpha"])
        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None, ...]
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        images = torch.as_tensor(
            np.ascontiguousarray(x), dtype=torch.uint8, device=self.device
        )
        # Keep every inference operation at the same single-image shape,
        # independent of batch size, image position, and input ordering.
        if len(images) == 1:
            return self.classes[self._predict_batch(images).cpu().numpy()]
        results = [
            self._predict_batch(images[i:i + 1])
            for i in range(len(images))
        ]
        return self.classes[torch.cat(results).cpu().numpy()]
