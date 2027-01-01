import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self.models = []
        self.bank = []
        self._grids = {}

    def _normalize(self, x, dim=-1, eps=1e-12):
        return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min_(eps))

    def _randperm(self, n):
        return torch.randperm(n, device=self.device, generator=self.rng)

    def _randint(self, n, shape):
        return torch.randint(n, shape, device=self.device, generator=self.rng)

    def _images(self, x):
        if isinstance(x, torch.Tensor):
            return x.to(device=self.device, dtype=torch.float32).mul_(1.0 / 255.0)
        return torch.as_tensor(
            np.ascontiguousarray(x), device=self.device, dtype=torch.float32
        ).mul_(1.0 / 255.0)

    def _axis(self, n):
        return torch.arange(n, device=self.device, dtype=torch.float32)

    def _separable(self, x, matrix):
        b, h, w, c = x.shape
        m = matrix.shape[0]
        y = torch.matmul(matrix, x.reshape(b, h, w * c))
        y = y.reshape(b, m, w, c).transpose(1, 2).reshape(b, w, m * c)
        y = torch.matmul(matrix, y)
        return y.reshape(b, m, m, c).transpose(1, 2).contiguous()

    def _zoom(self, x):
        key = ("zoom",)
        if key not in self._grids:
            p = (self._axis(32) - 15.5) * 0.875 + 15.5
            a = (1.0 - (p[:, None] - self._axis(32)[None]).abs()).clamp_min_(0)
            self._grids[key] = a / a.sum(1, keepdim=True)
        return self._separable(x, self._grids[key])

    def _views(self, x):
        z = self._zoom(x)
        return torch.cat((x, x.flip(2), z, z.flip(2)), dim=0)

    def _raw(self, x, size, stride):
        b = x.shape[0]
        n = (32 - size) // stride + 1
        p = x.unfold(1, size, stride).unfold(2, size, stride)
        p = p.contiguous().reshape(b, n, n, 3, size * size)
        mean = p.mean(-1)
        p = p - mean.unsqueeze(-1)
        energy = p.square().mean((-1, -2), keepdim=True)
        p = p * torch.rsqrt(energy + 0.0012)
        p = p.flatten(-2)
        global_mean = x.mean((1, 2), keepdim=True)
        dc = (mean - global_mean * 0.65 - 0.175) * (size * 1.65)
        chroma = (mean - mean.mean(-1, keepdim=True)) * (size * 2.0)
        contrast = torch.log(energy.squeeze(-1) + 0.0012) * 0.65
        return torch.cat((p, dc, chroma, contrast), dim=-1)

    def _gradient(self, x):
        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        dx[:, :, 0] = 2.0 * (x[:, :, 1] - x[:, :, 0])
        dx[:, :, -1] = 2.0 * (x[:, :, -1] - x[:, :, -2])
        dy[:, 1:-1] = x[:, 2:] - x[:, :-2]
        dy[:, 0] = 2.0 * (x[:, 1] - x[:, 0])
        dy[:, -1] = 2.0 * (x[:, -1] - x[:, -2])
        idx = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, idx)
        gy = dy.gather(-1, idx)
        mag = torch.sqrt(gx.square() + gy.square() + 1e-12)
        direction = torch.cat((gx, gy), -1) / mag
        key = ("orientation",)
        if key not in self._grids:
            angle = self._axis(8) * (math.pi / 8.0)
            signed = self._axis(8) * (math.pi / 4.0)
            self._grids[key] = (
                torch.stack((angle.cos(), angle.sin()), 0),
                torch.stack((signed.cos(), signed.sin()), 0),
            )
        u, s = self._grids[key]
        unsigned = (direction @ u).square()
        unsigned = unsigned.square().square().square()
        signed = (direction @ s).clamp_min_(0)
        signed = signed.square()
        signed = signed.square() * signed
        magnitude = mag.pow(0.8)
        unsigned = unsigned * (magnitude / unsigned.sum(-1, keepdim=True).clamp_min_(1e-6))
        signed = signed * (magnitude / signed.sum(-1, keepdim=True).clamp_min_(1e-6))
        return torch.cat((unsigned, signed * 0.70, x), -1)

    def _sift(self, x, spacing, grid, cells):
        key = ("sift", spacing, grid, cells)
        if key not in self._grids:
            margin = (cells - 1) * spacing * 0.5
            centers = torch.linspace(
                margin, 31.0 - margin, grid, device=self.device
            )
            offsets = (self._axis(cells) - (cells - 1) * 0.5) * spacing
            pos = (centers[:, None] + offsets[None]).flatten()
            dist = (pos[:, None] - self._axis(32)[None]).abs()
            a = (1.0 - dist / (spacing * 1.15)).clamp_min_(0)
            self._grids[key] = a / a.sum(1, keepdim=True).clamp_min_(1e-8)
        a = self._grids[key]
        g = self._gradient(x)
        pooled = self._separable(g, a)
        b = x.shape[0]
        pooled = pooled.reshape(b, grid, cells, grid, cells, 19)
        pooled = pooled.permute(0, 1, 3, 2, 4, 5).reshape(
            b, grid, grid, cells * cells, 19
        )
        hist = pooled[..., :16].contiguous().flatten(-2)
        hist = hist * torch.rsqrt(hist.square().sum(-1, keepdim=True) + 0.0003)
        hist = self._normalize(hist.clamp_max_(0.23))
        hist = torch.sqrt(hist + 1e-6)
        hist = self._normalize(hist)
        rgb = pooled[..., 16:]
        mean = rgb.mean(-2)
        color = rgb - mean.unsqueeze(-2)
        color = color.flatten(-2)
        color = color * torch.rsqrt(color.square().sum(-1, keepdim=True) + 0.06)
        dc = mean - x.mean((1, 2), keepdim=True) * 0.65 - 0.175
        chroma = mean - mean.mean(-1, keepdim=True)
        return torch.cat(
            (hist, color * 0.42, dc * 0.55, chroma * 0.75), dim=-1
        )

    def _base(self, x, spec):
        if spec[0] == "raw":
            return self._raw(x, spec[1], spec[2])
        return self._sift(x, spec[1], spec[2], spec[3])

    def _pca_fit(self, data, dims, exponent=0.40, floor=0.025):
        data = data.float()
        mu = data.mean(0)
        d = data.shape[1]
        cov = torch.zeros((d, d), dtype=torch.float32, device=self.device)
        for chunk in data.split(8192):
            z = chunk - mu
            cov.addmm_(z.T, z)
        cov.div_(max(1, len(data) - 1))
        eigen, basis = torch.linalg.eigh(cov)
        dims = min(dims, d)
        eigen = eigen[-dims:].flip(0).clamp_min_(1e-10)
        basis = basis[:, -dims:].flip(1)
        damping = eigen.mean() * floor
        scale = (eigen + damping).pow(-exponent)
        scale = scale * torch.rsqrt((eigen * scale.square()).mean().clamp_min(1e-10))
        projection = (basis * scale).contiguous()
        return mu, projection

    def _project(self, x, pca):
        mu, projection = pca
        return (x - mu) @ projection

    def _gmm_fit(self, x, components, iterations=16):
        x = x.float().contiguous()
        n, d = x.shape
        k = min(components, n)
        global_var = x.var(0, unbiased=False).clamp_min_(1e-4)
        normed = x * torch.rsqrt(global_var)
        m = normed[self._randperm(n)[:k]].clone()
        for step in range(17):
            count = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(m)
            m2 = m.square().sum(1)
            for z in normed.split(16384):
                idx = (2.0 * (z @ m.T) - m2).argmax(1)
                count.scatter_add_(0, idx, torch.ones_like(idx, dtype=z.dtype))
                sums.index_add_(0, idx, z)
            empty = count < 1
            m = sums / count.clamp_min(1).unsqueeze(1)
            replacement = normed[self._randint(n, (k,))]
            m = torch.where(empty[:, None], replacement, m)
        m = m * global_var.sqrt()
        var = global_var.expand(k, d).clone()
        weights = torch.full((k,), 1.0 / k, device=self.device)
        for step in range(iterations):
            count = torch.zeros(k, device=self.device)
            sums = torch.zeros_like(m)
            squares = torch.zeros_like(m)
            inv = var.reciprocal()
            a = (m * inv).T.contiguous()
            b = (-0.5 * inv).T.contiguous()
            bias = weights.log() - 0.5 * (
                var.log().sum(1) + (m.square() * inv).sum(1)
            )
            temperature = 1.20 if step < 5 else 1.08
            for z in x.split(16384):
                z2 = z.square()
                logits = z @ a
                logits.addmm_(z2, b)
                q = torch.softmax((logits + bias) / temperature, dim=1)
                count.add_(q.sum(0))
                sums.addmm_(q.T, z)
                squares.addmm_(q.T, z2)
            nc = count[:, None].clamp_min(1e-5)
            new_mean = sums / nc
            new_var = (squares / nc - new_mean.square()).clamp_min_(0)
            shrink = 12.0 / (nc + 12.0)
            new_var = new_var * (1.0 - shrink) + global_var * shrink
            new_var = torch.maximum(new_var, global_var * 0.055)
            empty = nc < 3.0
            replacement = x[self._randint(n, (k,))]
            m = torch.where(empty, replacement, new_mean)
            var = torch.where(empty, global_var, new_var)
            weights = (count + 2.0) / (n + 2.0 * k)
        inv = var.reciprocal()
        a = (m * inv).T.contiguous()
        b = (-0.5 * inv).T.contiguous()
        bias = weights.log() - 0.5 * (
            var.log().sum(1) + (m.square() * inv).sum(1)
        )
        return {
            "mean": m,
            "inv": inv,
            "stdinv": inv.sqrt(),
            "weight": weights,
            "a": a,
            "b": b,
            "bias": bias,
            "scale": weights.clamp_min(0.15 / k).rsqrt(),
        }

    def _regions(self, h, layout):
        key = ("regions", h, layout)
        if key not in self._grids:
            t = (self._axis(h) + 0.5) / h
            if layout == 5:
                centers = torch.tensor([0.22, 0.78], device=self.device)
                axis = torch.exp(-0.5 * ((t[None] - centers[:, None]) / 0.275).square())
                local = (axis[:, None, :, None] * axis[None, :, None, :]).reshape(4, h * h)
                global_region = torch.ones((1, h * h), device=self.device)
                pool = torch.cat((global_region, local), 0)
                region_scale = torch.tensor(
                    [1.15, 1.0, 1.0, 1.0, 1.0], device=self.device
                )
            else:
                centers = torch.tensor([0.12, 0.50, 0.88], device=self.device)
                axis = torch.exp(-0.5 * ((t[None] - centers[:, None]) / 0.235).square())
                pool = (axis[:, None, :, None] * axis[None, :, None, :]).reshape(9, h * h)
                region_scale = torch.tensor(
                    [0.95, 1.0, 0.95, 1.0, 1.20, 1.0, 0.95, 1.0, 0.95],
                    device=self.device,
                )
            pool = pool / pool.sum(1, keepdim=True)
            self._grids[key] = (pool.contiguous(), region_scale)
        return self._grids[key]

    def _local_regions(self, h, out, sigma):
        key = ("local", h, out, sigma)
        if key not in self._grids:
            t = self._axis(h)
            centers = torch.linspace(0.5, h - 1.5, out, device=self.device)
            axis = torch.exp(-0.5 * ((t[None] - centers[:, None]) / sigma).square())
            axis = axis / axis.sum(1, keepdim=True)
            self._grids[key] = (
                axis[:, None, :, None] * axis[None, :, None, :]
            ).reshape(out * out, h * h).contiguous()
        return self._grids[key]

    def _posterior(self, x, g):
        z = x.reshape(-1, x.shape[-1])
        logits = z @ g["a"]
        logits.addmm_(z.square(), g["b"])
        logits.add_(g["bias"]).mul_(1.0 / 1.13)
        return torch.softmax(logits, -1).reshape(x.shape[0], x.shape[1], -1)

    def _moments(self, x, q, pool):
        b, n, d = x.shape
        k = q.shape[-1]
        r = pool.shape[0]
        if r <= 9:
            weighted = q.transpose(1, 2)[:, None] * pool[None, :, None]
            weighted = weighted.reshape(b, r * k, n)
            count = weighted.sum(-1).reshape(b, r, k, 1)
            pair = torch.cat((x, x.square()), -1)
            moments = torch.bmm(weighted, pair).reshape(b, r, k, 2 * d)
            return count, moments[..., :d], moments[..., d:]
        pair = torch.cat((x, x.square()), -1)
        if self.device.type == "cuda":
            pair = pair.to(torch.float16)
            qh = q.to(torch.float16)
            weighted = (qh.unsqueeze(-1) * pair.unsqueeze(-2)).reshape(b, n, k * 2 * d)
            pooled = torch.matmul(pool.to(torch.float16), weighted).float()
        else:
            weighted = (q.unsqueeze(-1) * pair.unsqueeze(-2)).reshape(b, n, k * 2 * d)
            pooled = torch.matmul(pool, weighted)
        count = torch.matmul(pool, q).unsqueeze(-1)
        moments = pooled.reshape(b, r, k, 2 * d)
        return count, moments[..., :d], moments[..., d:]

    def _fisher(self, x, g, pool, region_scale=None, local=False):
        b = x.shape[0]
        x = x.reshape(b, -1, x.shape[-1]).contiguous()
        q = self._posterior(x, g)
        count, first, second = self._moments(x, q, pool)
        m = g["mean"]
        inv = g["inv"]
        first_centered = first - count * m
        second_centered = second - (2.0 * m) * first + count * m.square()
        first = first_centered * g["stdinv"]
        second = (second_centered * inv - count) * 0.7071067811865476
        scale = g["scale"][None, None, :, None]
        fv = torch.cat((first, second), dim=-1) * scale
        if local:
            fv = fv * torch.rsqrt(fv.abs() + 0.00012)
        else:
            fv = fv * torch.rsqrt(fv.abs() + 0.000025)
            energy = fv.square().sum(-1, keepdim=True)
            ref = energy.mean(-2, keepdim=True)
            fv = fv * (energy + 0.15 * ref + 1e-12).pow(-0.12)
        fv = self._normalize(fv.flatten(-2))
        if region_scale is not None:
            fv = fv * region_scale[None, :, None]
            fv = self._normalize(fv.flatten(1))
        return fv

    def _local_map(self, x, model):
        desc = self._base(x, model["base"])
        desc = self._project(desc, model["local_pca"])
        h = desc.shape[1]
        out = model["local_grid"]
        pool = self._local_regions(h, out, model["sigma"])
        features = self._fisher(desc, model["local_gmm"], pool, local=True)
        return features.reshape(x.shape[0], out, out, -1)

    def _context(self, local, model):
        z = self._project(local, model["map_pca"])
        z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 0.35)
        b, h, w, d = z.shape
        gap = model["gap"]
        size = h - 2 * gap
        blocks = []
        for i in range(3):
            for j in range(3):
                blocks.append(z[:, i * gap:i * gap + size, j * gap:j * gap + size])
        center = blocks[4]
        average = torch.stack(blocks, dim=0).mean(0)
        return torch.cat(
            (
                center * 1.2,
                average * 1.4,
                (blocks[0] + blocks[1] + blocks[3] + center) * 0.43,
                (blocks[2] + blocks[1] + blocks[5] + center) * 0.43,
                (blocks[6] + blocks[3] + blocks[7] + center) * 0.43,
                (blocks[8] + blocks[5] + blocks[7] + center) * 0.43,
                (blocks[5] - blocks[3]) * 0.50,
                (blocks[7] - blocks[1]) * 0.50,
            ),
            dim=-1,
        )

    def _descriptors(self, x, model):
        if model["kind"] == "direct":
            return self._base(x, model["base"])
        local = self._local_map(x, model)
        return self._context(local, model)

    def _sample(self, images, function, max_images, per_image, batch):
        selected = self._randperm(len(images))[:min(max_images, len(images))]
        pieces = []
        for idx in selected.split(batch):
            x = images.index_select(0, idx).float().mul_(1.0 / 255.0)
            flip = self._randint(2, (len(x), 1, 1, 1)).bool()
            x = torch.where(flip, x.flip(2), x)
            z = function(x)
            z = z.reshape(len(x), -1, z.shape[-1])
            number = min(per_image, z.shape[1])
            pick = self._randint(z.shape[1], (len(x), number))
            rows = torch.arange(len(x), device=self.device)[:, None]
            sample = z[rows, pick].reshape(-1, z.shape[-1])
            pieces.append(sample.contiguous())
        return torch.cat(pieces, dim=0)

    def _fit_model(self, images, spec):
        model = dict(spec)
        if model["kind"] == "hier":
            local_sample = self._sample(
                images,
                lambda x: self._base(x, model["base"]),
                5500, 24, 64,
            )
            model["local_pca"] = self._pca_fit(
                local_sample, model["local_dims"], 0.41, 0.035
            )
            projected = self._project(local_sample, model["local_pca"])
            del local_sample
            model["local_gmm"] = self._gmm_fit(projected, model["local_k"], 14)
            del projected
            map_sample = self._sample(
                images, lambda x: self._local_map(x, model),
                3500, 14, 20,
            )
            model["map_pca"] = self._pca_fit(
                map_sample, model["map_dims"], 0.33, 0.035
            )
            del map_sample
            sample = self._sample(
                images, lambda x: self._descriptors(x, model),
                5500, 18, 20,
            )
        else:
            sample = self._sample(
                images, lambda x: self._descriptors(x, model),
                6000, 24, 48,
            )
        model["pca"] = self._pca_fit(
            sample, model["dims"], model["exponent"], model["floor"]
        )
        projected = self._project(sample, model["pca"])
        del sample
        model["gmm"] = self._gmm_fit(projected, model["k"], 18)
        del projected
        return model

    def _encode_views(self, x, model):
        b = len(x)
        views = self._views(x)
        z = self._descriptors(views, model)
        z = self._project(z, model["pca"])
        pool, scale = self._regions(z.shape[1], model["layout"])
        fv = self._fisher(z, model["gmm"], pool, scale)
        fv = fv.reshape(4, b, -1)
        result = (fv[0] + fv[1]) + 0.72 * (fv[2] + fv[3])
        return self._normalize(result)

    def _make_bank(self, images, model):
        n = len(images)
        k = model["gmm"]["mean"].shape[0]
        d = model["pca"][1].shape[1]
        width = model["layout"] * k * 2 * d
        storage = torch.empty((n, width), device=self.device, dtype=self.storage)
        total = torch.zeros(width, device=self.device)
        if model["kind"] == "hier":
            batch = 12 if model["base"][0] == "raw" else 20
        elif model["base"][0] == "raw":
            batch = 24 if model["base"][1] <= 6 else 32
        else:
            batch = 36
        for start in range(0, n, batch):
            x = images[start:start + batch].float().mul_(1.0 / 255.0)
            f = self._encode_views(x, model)
            storage[start:start + len(x)].copy_(f)
            total.add_(f.sum(0))
        model["center"] = total.div_(n)
        for start in range(0, n, 512):
            chunk = storage[start:start + 512]
            centered = self._normalize(chunk.float() - model["center"])
            chunk.copy_(centered)
        return storage

    def _kernel(self, similarity):
        s = similarity.clamp_(-1.0, 1.0)
        sq = s.square()
        return s * 0.66 + sq * 0.24 + sq * s * 0.10

    def _accumulate_gram(self, gram, features, weight):
        n = len(features)
        block = 1024
        for i in range(0, n, block):
            end = min(i + block, n)
            sim = (features[i:end] @ features.T).float()
            kernel = self._kernel(sim)
            gram[i:end].add_(kernel, alpha=weight)

    def _solve(self, gram, targets, ridge):
        n = gram.shape[0]
        gram.diagonal().add_(ridge)
        block = 3072
        for i in range(0, n, block):
            j = min(n, i + block)
            diagonal = gram[i:j, i:j].contiguous()
            factor = torch.linalg.cholesky(diagonal)
            gram[i:j, i:j].copy_(factor)
            if j < n:
                panel = torch.linalg.solve_triangular(
                    factor, gram[j:, i:j].T.contiguous(), upper=False
                ).T.contiguous()
                gram[j:, i:j].copy_(panel)
                for r in range(j, n, 4096):
                    end = min(n, r + 4096)
                    gram[r:end, j:end].addmm_(
                        panel[r - j:end - j],
                        panel[:end - j].T,
                        beta=1.0,
                        alpha=-1.0,
                    )
                del panel
            del diagonal, factor
        rhs = targets.clone()
        for i in range(0, n, block):
            j = min(n, i + block)
            if i:
                rhs[i:j].addmm_(gram[i:j, :i], rhs[:i], alpha=-1.0)
            rhs[i:j].copy_(
                torch.linalg.solve_triangular(
                    gram[i:j, i:j], rhs[i:j], upper=False
                )
            )
        last = ((n - 1) // block) * block
        for i in range(last, -1, -block):
            j = min(n, i + block)
            if j < n:
                rhs[i:j].addmm_(gram[j:, i:j].T, rhs[j:], alpha=-1.0)
            rhs[i:j].copy_(
                torch.linalg.solve_triangular(
                    gram[i:j, i:j].T, rhs[i:j], upper=True
                )
            )
        return rhs

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.models = []
        self.bank = []
        self._grids = {}
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        n = len(images)
        self.n_train = n
        class_idx = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, class_idx[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        specs = [
            {
                "kind": "direct", "base": ("raw", 6, 1),
                "dims": 32, "k": 96, "layout": 9,
                "exponent": 0.42, "floor": 0.035, "weight": 0.185,
            },
            {
                "kind": "direct", "base": ("sift", 2.0, 16, 4),
                "dims": 40, "k": 72, "layout": 9,
                "exponent": 0.36, "floor": 0.035, "weight": 0.185,
            },
            {
                "kind": "hier", "base": ("raw", 5, 1),
                "local_dims": 20, "local_k": 32,
                "local_grid": 13, "sigma": 1.85,
                "map_dims": 56, "gap": 2,
                "dims": 48, "k": 88, "layout": 5,
                "exponent": 0.35, "floor": 0.045, "weight": 0.205,
            },
            {
                "kind": "direct", "base": ("sift", 3.6, 13, 4),
                "dims": 48, "k": 80, "layout": 5,
                "exponent": 0.36, "floor": 0.035, "weight": 0.155,
            },
            {
                "kind": "hier", "base": ("sift", 2.0, 15, 3),
                "local_dims": 24, "local_k": 32,
                "local_grid": 11, "sigma": 1.30,
                "map_dims": 56, "gap": 2,
                "dims": 48, "k": 80, "layout": 5,
                "exponent": 0.35, "floor": 0.045, "weight": 0.175,
            },
            {
                "kind": "direct", "base": ("raw", 10, 2),
                "dims": 36, "k": 80, "layout": 5,
                "exponent": 0.43, "floor": 0.035, "weight": 0.095,
            },
        ]
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        for spec in specs:
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            model = self._fit_model(images, spec)
            features = self._make_bank(images, model)
            self._accumulate_gram(gram, features, model["weight"])
            self.models.append(model)
            self.bank.append(features)
        del images, class_idx
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.alpha = self._solve(gram, targets, 0.055)
        del gram, targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        return self

    def _predict_chunk(self, x):
        b = len(x)
        kernel = torch.zeros(
            (b, self.n_train), device=self.device, dtype=torch.float32
        )
        for model, features in zip(self.models, self.bank):
            f = self._encode_views(x, model)
            f = self._normalize(f - model["center"]).to(self.storage)
            sim = (features @ f.T).T.float()
            kernel.add_(self._kernel(sim), alpha=model["weight"])
        return kernel @ self.alpha + self.prior

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        predictions = []
        # Always use identical single-image tensor shapes and reduction paths.
        for i in range(len(X)):
            x = self._images(X[i:i + 1]).contiguous()
            scores = self._predict_chunk(x)
            predictions.append(scores.argmax(1))
        idx = torch.cat(predictions).cpu().numpy()
        return self.classes[idx]
