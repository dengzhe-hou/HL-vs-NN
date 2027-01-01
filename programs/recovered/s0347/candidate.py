import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.models = []

    def _sample(self, x, count):
        x = x.reshape(-1, x.shape[-1])
        if x.shape[0] <= count:
            return x
        idx = torch.randint(x.shape[0], (count,), device=self.device,
                            generator=self.rng)
        return x.index_select(0, idx)

    def _normalize(self, x, eps=1e-8):
        if x.dtype == torch.float16:
            n = (x * x).sum(-1, keepdim=True, dtype=torch.float32)
            return x * torch.rsqrt(n + eps).to(x.dtype)
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)

    def _pca(self, x, dims, power, floor=0.025):
        x = x.reshape(-1, x.shape[-1]).float()
        mean = x.mean(0)
        x = x - mean
        cov = x.T @ x
        cov.div_(max(1, x.shape[0] - 1))
        eig, basis = torch.linalg.eigh(cov)
        dims = min(dims, eig.numel())
        eig = eig[-dims:].flip(0).clamp_min_(0)
        basis = basis[:, -dims:].flip(1)
        reg = eig.mean().clamp_min(1e-10) * floor
        scale = (eig + reg).pow(-power)
        scale = scale / torch.sqrt((eig * scale.square()).mean().clamp_min(1e-10))
        transform = basis * scale
        bias = -(mean @ transform)
        return transform.to(self.dtype), bias.to(self.dtype)

    def _project(self, x, pca):
        w, b = pca
        return torch.addmm(b, x.reshape(-1, x.shape[-1]), w).reshape(
            *x.shape[:-1], w.shape[1])

    def _spherical_kmeans(self, x, k, iterations):
        x = self._normalize(x.float()).to(self.dtype)
        n, d = x.shape
        k = min(k, n)
        indices = torch.randperm(n, device=self.device, generator=self.rng)[:k]
        centers = x.index_select(0, indices).float()
        chunk = max(512, min(8192, 12582912 // k))
        for _ in range(iterations):
            ct = centers.to(self.dtype).T.contiguous()
            sums = torch.zeros((k, d), device=self.device, dtype=torch.float32)
            counts = torch.zeros(k, device=self.device, dtype=torch.float32)
            for j in range(0, n, chunk):
                z = x[j:j + chunk]
                assignment = (z @ ct).argmax(1)
                sums.index_add_(0, assignment, z.float())
                counts.index_add_(0, assignment, torch.ones(
                    z.shape[0], device=self.device))
            new = self._normalize(sums)
            centers = torch.where((counts > 0)[:, None], new, centers)
        return centers.T.contiguous().to(self.dtype)

    def _fit_gmm(self, x, k):
        x = x.float()
        n, d = x.shape
        k = min(k, n)
        ids = torch.randperm(n, device=self.device, generator=self.rng)[:k]
        means = x.index_select(0, ids).clone()
        x2 = x.square()
        global_var = x.var(0, unbiased=False).clamp_min(0.01)
        for _ in range(7):
            scores = x @ means.T
            scores.sub_(0.5 * means.square().sum(1))
            labels = scores.argmax(1)
            sums = torch.zeros_like(means)
            sums.index_add_(0, labels, x)
            counts = torch.bincount(labels, minlength=k).float()
            means = torch.where((counts > 0)[:, None],
                                sums / counts.clamp_min(1)[:, None], means)
        var = global_var[None].expand(k, d).clone()
        weights = torch.full((k,), 1.0 / k, device=self.device)
        for _ in range(13):
            inv = var.reciprocal()
            bias = weights.log() - 0.5 * (
                var.log() + means.square() * inv).sum(1)
            logits = torch.addmm(bias, x, (means * inv).T)
            logits.addmm_(x2, inv.T, alpha=-0.5)
            q = torch.softmax(logits, 1)
            mass = q.sum(0)
            denom = mass[:, None].clamp_min(1e-5)
            new_means = (q.T @ x) / denom
            new_var = (q.T @ x2) / denom - new_means.square()
            valid = (mass > 2)[:, None]
            means = torch.where(valid, new_means, means)
            var = torch.where(valid, new_var, var)
            var = torch.maximum(var, 0.055 * global_var[None])
            weights = (mass + 2) / (n + 2 * k)
        inv = var.reciprocal()
        bias = weights.log() - 0.5 * (
            var.log() + means.square() * inv).sum(1)
        return {
            "means": means,
            "inv": inv,
            "stdinv": inv.sqrt(),
            "weight": weights.rsqrt(),
            "a": (means * inv).T.contiguous(),
            "b": (-0.5 * inv).T.contiguous(),
            "bias": bias,
        }

    def _spatial(self, size, bins, sigma):
        p = torch.arange(size, device=self.device, dtype=torch.float32) + 0.5
        c = (torch.arange(bins, device=self.device, dtype=torch.float32)
             + 0.5) * (size / bins)
        a = torch.exp(-0.5 * ((p[None] - c[:, None]) /
                              (sigma * size / bins)).square())
        a /= a.sum(1, keepdim=True)
        return (a[:, None, :, None] * a[None, :, None, :]).reshape(
            bins * bins, size * size).contiguous().to(self.dtype)

    def _patch_index(self, size, width, dilation=1):
        p = torch.arange(size, device=self.device)
        off = (torch.arange(width, device=self.device)
               - (width - 1) // 2) * dilation
        ids = p[:, None] + off[None]
        if size > 1:
            ids = ids.remainder(2 * size - 2)
            ids = torch.minimum(ids, 2 * size - 2 - ids)
        else:
            ids = ids.zero_()
        return (ids[:, None, :, None] * size +
                ids[None, :, None, :]).reshape(-1).long()

    def _patches(self, x, index):
        b, length, channels = x.shape
        return x.index_select(1, index).reshape(b, length, -1)

    def _pool(self, x, matrix):
        return torch.matmul(matrix, x)

    def _hist(self, x, centers, temperature):
        shape = x.shape
        scores = x.reshape(-1, shape[-1]) @ centers
        scores.mul_(temperature)
        return torch.softmax(scores, dim=1).reshape(
            shape[0], shape[1], centers.shape[1])

    def _resample_matrix(self, size, extent, displacement=0.0):
        out = torch.arange(size, device=self.device, dtype=torch.float32)
        pos = (out + 0.5 - size * 0.5) * (extent / size) + 15.5 + displacement
        pos = pos.remainder(62)
        pos = torch.minimum(pos, 62 - pos)
        src = torch.arange(32, device=self.device, dtype=torch.float32)
        radius = max(1.0, extent / size)
        w = (1 - (pos[:, None] - src[None]).abs() / radius).clamp_min(0)
        return w / w.sum(1, keepdim=True)

    def _views(self, images, m):
        x = images.float().mul_(1.0 / 255.0)
        x = x.permute(0, 3, 1, 2)
        base = []
        for a, b in m["resample"]:
            z = torch.matmul(a, x)
            z = torch.matmul(z, b.T)
            base.append(z)
            base.append(z.flip(-1))
        x = torch.stack(base, 1)
        return x.permute(0, 1, 3, 4, 2).reshape(
            -1, m["size"], m["size"], 3).contiguous()

    def _opponent(self, x):
        return x @ self.color

    def _raw(self, x, m):
        b, h, w, c = x.shape
        x = self._opponent(x)
        x = x - 0.85 * x.mean((1, 2), keepdim=True)
        x = x - self.color_offset
        x = x.reshape(b, h * w, c)
        p = self._patches(x, m["idx0"])
        p = p.reshape(b, h * w, -1, 3)
        p = p - m["local_center"] * p.mean(2, keepdim=True)
        p = p.flatten(2)
        n = p.square().mean(2, keepdim=True)
        return (p * torch.rsqrt(n + 0.00065)).to(self.dtype)

    def _grad(self, x, m):
        b, h, w, c = x.shape
        y = self._opponent(x)
        y = y - y.mean((1, 2), keepdim=True)
        dx = y.index_select(2, m["next"]) - y.index_select(2, m["prev"])
        dy = y.index_select(1, m["next"]) - y.index_select(1, m["prev"])
        strength = dx.square() + dy.square()
        channel = strength.argmax(-1, keepdim=True)
        dx = dx.gather(-1, channel)
        dy = dy.gather(-1, channel)
        mag = (dx.square() + dy.square() + 1e-10).sqrt()
        direction = torch.cat((dx, dy), -1) / mag
        bins = (direction @ self.orient).clamp_min_(0).pow_(12)
        bins = bins / bins.sum(-1, keepdim=True).clamp_min_(1e-7)
        signed = bins * mag
        unsigned = signed[..., :9] + signed[..., 9:]
        poscolor = y.clamp_min(0)
        negcolor = (-y).clamp_min(0)
        z = torch.cat((signed, unsigned, 0.35 * poscolor,
                       0.35 * negcolor, mag), -1)
        z = self._pool(z.reshape(b, h * w, -1).to(self.dtype),
                       m["pool0"]).float()
        contrast = z[..., -1:]
        local = self._pool(contrast, m["contrast"])
        z = z / (0.024 + local)
        return z.clamp_min_(0).sqrt_().to(self.dtype)

    def _first(self, x, m):
        if m["kind"] == "gradient":
            return self._grad(x, m)
        raw = self._raw(x, m)
        p = self._project(raw, m["pca0"])
        p = self._normalize(p, 0.08)
        q = self._hist(p, m["centers0"], m["temp0"])
        a = self._pool(q, m["pool0"])
        return a.clamp_min_(0).sqrt_()

    def _middle_input(self, a, m):
        a = self._project(a, m["pca1"])
        a = self._normalize(a, 0.8)
        z = self._patches(a, m["idx1"])
        return self._normalize(z, 0.02)

    def _middle(self, z, m):
        q = self._hist(z, m["centers1"], m["temp1"])
        a = self._pool(q, m["pool1"])
        return a.clamp_min_(0).sqrt_()

    def _deep_input(self, a, m):
        a = self._project(a, m["pca2"])
        a = self._normalize(a, 1.5)
        z = self._patches(a, m["idx2"])
        return self._normalize(z, 0.03)

    def _deep(self, z, m):
        q = self._hist(z, m["centers2"], m["temp2"])
        a = self._pool(q, m["pool2"])
        return a.clamp_min_(0).sqrt_()

    def _fisher(self, z, m):
        g = m["gmm"]
        x = self._project(z, m["fisher_pca"]).float()
        b, s, d = x.shape
        flat = x.reshape(-1, d)
        x2 = flat.square()
        logp = torch.addmm(g["bias"], flat, g["a"])
        logp.addmm_(x2, g["b"])
        q = torch.softmax(logp, dim=1).reshape(b, s, -1)
        k = q.shape[-1]
        q = q[:, None] * m["fvpool"][None, :, :, None]
        q = q.permute(0, 1, 3, 2).reshape(b, -1, s)
        mass = q.sum(2, keepdim=True).reshape(b, -1, k, 1)
        moments = torch.bmm(q, torch.cat((x, x2.reshape(b, s, d)), 2))
        moments = moments.reshape(b, -1, k, 2 * d)
        first, second = moments.split(d, -1)
        mu = g["means"]
        second = ((second - 2 * first * mu + mass * mu.square()) *
                  g["inv"] - mass)
        first = (first - mass * mu) * g["stdinv"]
        fv = torch.cat((first, second * 0.7071067811865476), -1)
        fv.mul_(g["weight"][None, None, :, None])
        fv = torch.sign(fv) * torch.sqrt(fv.abs() + 1e-12)
        return fv.flatten(1)

    def _average_views(self, x, m):
        v = m["view_weights"].shape[0]
        x = x.reshape(-1, v, x.shape[-1]).float()
        return (x * m["view_weights"][None, :, None]).sum(1)

    def _features(self, images, m):
        x = self._views(images, m)
        a = self._first(x, m)
        del x
        shallow = self._pool(a, m["read0"]).flatten(1)
        shallow = self._average_views(shallow, m)
        z = self._middle_input(a, m)
        del a
        fisher = self._average_views(self._fisher(z, m), m)
        a = self._middle(z, m)
        del z
        middle = self._pool(a, m["read1"]).flatten(1)
        middle = self._average_views(middle, m)
        compact1 = self._pool(self._project(a, m["pca2"]), m["compact1"])
        compact1 = self._average_views(compact1.flatten(1), m)
        z = self._deep_input(a, m)
        del a
        deep = self._deep(z, m)
        del z
        compact2 = self._project(deep, m["pca3"])
        compact2 = self._average_views(compact2.flatten(1), m)
        deep = self._average_views(deep.flatten(1), m)
        return (shallow, middle, deep, fisher), (compact1, compact2)

    def _configuration(self, cfg):
        kind, size, patch, mid, deep, t0, t1, t2, extent = cfg
        s1 = size // 2
        s2 = size // 4
        m = {
            "kind": kind, "size": size, "temp0": t0,
            "temp1": t1, "temp2": t2,
            "local_center": 0.94 if patch < 5 else 0.88,
            "idx0": self._patch_index(size, patch),
            "idx1": self._patch_index(s1, mid),
            "idx2": self._patch_index(s2, deep),
            "pool0": self._spatial(size, s1, 0.53),
            "pool1": self._spatial(s1, s2, 0.60),
            "pool2": self._spatial(s2, 4, 0.62),
            "read0": self._spatial(s1, 4, 0.60),
            "read1": self._spatial(s2, 5, 0.57),
            "compact1": self._spatial(s2, 4, 0.63),
            "fvpool": self._spatial(s1, 2, 0.54).float(),
            "contrast": self._spatial(s1, s1, 1.15).float(),
        }
        ar = torch.arange(size, device=self.device)
        m["next"] = (ar + 1).clamp_max(size - 1)
        m["prev"] = (ar - 1).clamp_min(0)
        if self.small:
            specs = [(32.0, 0.0, 0.0)]
            weights = [0.5, 0.5]
        else:
            specs = [(32.0, 0.0, 0.0), (extent, 0.0, 0.0),
                     (34.0, 0.0, 0.0)]
            weights = [0.25, 0.25, 0.15, 0.15, 0.10, 0.10]
        m["resample"] = [
            (self._resample_matrix(size, e, dy),
             self._resample_matrix(size, e, dx))
            for e, dy, dx in specs
        ]
        m["view_weights"] = torch.tensor(weights, device=self.device)
        return m

    def _training_views(self, images, count, m):
        n = len(images)
        count = min(count, n)
        ids = torch.randperm(n, device=self.device, generator=self.rng)[:count]
        x = images.index_select(0, ids)
        x = x.float().mul_(1 / 255.0).permute(0, 3, 1, 2)
        pieces = []
        for j, z in enumerate(x.split(max(1, (count + 3) // 4))):
            a, b = m["resample"][j % len(m["resample"])]
            z = torch.matmul(torch.matmul(a, z), b.T)
            if j % 2:
                z = z.flip(-1)
            pieces.append(z)
        return torch.cat(pieces).permute(0, 2, 3, 1).contiguous()

    def _collect(self, views, m, stage, count):
        parts = []
        batch = 24 if self.cuda else 8
        per = max(1, math.ceil(count / len(views)))
        for x in views.split(batch):
            if stage == 0:
                z = self._raw(x, m)
            else:
                z = self._first(x, m)
                if stage >= 2:
                    z = self._middle_input(z, m)
                if stage >= 3:
                    z = self._middle(z, m)
                if stage >= 4:
                    z = self._deep_input(z, m)
                if stage >= 5:
                    z = self._deep(z, m)
            z = self._sample(z, per * len(x))
            parts.append(z.contiguous())
        return self._sample(torch.cat(parts), count)

    def _fit_dictionary(self, images, m):
        if self.small:
            k0, k1, k2 = 64, 128, 192
            d1, d2, d3 = 32, 48, 64
            ns, it, nv = 8000, 5, 160
            fk, fd = 16, 24
        else:
            k0, k1, k2 = 384, 2048, 4096
            d1, d2, d3 = 96, 192, 448
            ns, it, nv = 145000, 13, 2304
            fk, fd = 64, 48
        views = self._training_views(images, nv, m)
        if m["kind"] != "gradient":
            p = self._collect(views[:min(len(views), 640)], m, 0, ns)
            m["pca0"] = self._pca(p, p.shape[-1], 0.38, 0.045)
            p = self._normalize(self._project(p, m["pca0"]), 0.08)
            m["centers0"] = self._spherical_kmeans(p, k0, it + 3)
            del p
        a = self._collect(views[:min(len(views), 1024)], m, 1, ns)
        m["pca1"] = self._pca(a, d1, 0.29, 0.050)
        del a
        z = self._collect(views[:min(len(views), 1280)], m, 2, ns)
        m["centers1"] = self._spherical_kmeans(z, k1, it)
        m["fisher_pca"] = self._pca(z, fd, 0.48, 0.018)
        fx = self._project(z, m["fisher_pca"])
        m["gmm"] = self._fit_gmm(self._sample(fx, 95000), fk)
        del z, fx
        a = self._collect(views, m, 3, min(ns, 105000))
        m["pca2"] = self._pca(a, d2, 0.24, 0.075)
        del a
        z = self._collect(views, m, 4, min(ns, 120000))
        m["centers2"] = self._spherical_kmeans(z, k2, it - 1)
        del z
        a = self._collect(views, m, 5, min(ns, 36000))
        m["pca3"] = self._pca(a, d3, 0.16, 0.10)
        del a, views

    def _center_blocks(self, features, dimensions, weights):
        means = []
        offset = 0
        n = len(features)
        for dim, weight in zip(dimensions, weights):
            block = features[:, offset:offset + dim]
            mean = torch.zeros(dim, device=self.device)
            for part in block.split(1024):
                mean.add_(part.sum(0, dtype=torch.float32))
            mean.div_(n)
            means.append(mean)
            scale = math.sqrt(weight)
            for part in block.split(512):
                v = part.float() - mean
                v = self._normalize(v, 1e-12)
                part.copy_(v.mul_(scale))
            offset += dim
        return means

    def _transform_blocks(self, blocks, means, weights):
        out = []
        for x, mu, weight in zip(blocks, means, weights):
            z = self._normalize(x.float() - mu, 1e-12)
            out.append(z * math.sqrt(weight))
        return torch.cat(out, 1).to(self.dtype)

    def _mm(self, a, b):
        if self.cuda and a.dtype == torch.float16:
            return torch.mm(a, b, out_dtype=torch.float32)
        return a @ b

    def _kernel(self, features, compact, m):
        n = features.shape[0]
        gram = torch.empty((n, n), device=self.device, dtype=torch.float32)
        step = 2048 if self.cuda else 256
        for i in range(0, n, step):
            end = min(i + step, n)
            a = self._mm(features[i:end], features[:end].T)
            c = self._mm(compact[i:end], compact[:end].T)
            a.add_(c, alpha=m["compact_linear"])
            a.addcmul_(c, c, value=m["quadratic"])
            gram[i:end, :end].copy_(a)
            if i:
                gram[:i, i:end].copy_(a[:, :i].T)
            del a, c
        return gram

    def _solve(self, gram, targets, ridge):
        n = len(gram)
        gram.diagonal().add_(ridge)
        if n <= 8192:
            factor = torch.linalg.cholesky(gram)
            return torch.cholesky_solve(targets, factor)
        block = 4096
        for i in range(0, n, block):
            e = min(i + block, n)
            diagonal = torch.linalg.cholesky(gram[i:e, i:e])
            gram[i:e, i:e].copy_(diagonal)
            if e < n:
                panel = torch.linalg.solve_triangular(
                    diagonal, gram[e:, i:e].T, upper=False).T.contiguous()
                gram[e:, i:e].copy_(panel)
                for j in range(e, n, block):
                    f = min(j + block, n)
                    gram[j:f, e:f].addmm_(
                        panel[j - e:f - e], panel[:f - e].T, alpha=-1.0)
                del panel
        rhs = targets.clone()
        for i in range(0, n, block):
            e = min(i + block, n)
            if i:
                rhs[i:e].addmm_(gram[i:e, :i], rhs[:i], alpha=-1.0)
            sol = torch.linalg.solve_triangular(
                gram[i:e, i:e], rhs[i:e], upper=False)
            rhs[i:e].copy_(sol)
        for i in range(((n - 1) // block) * block, -1, -block):
            e = min(i + block, n)
            if e < n:
                rhs[i:e].addmm_(gram[e:, i:e].T, rhs[e:], alpha=-1.0)
            sol = torch.linalg.solve_triangular(
                gram[i:e, i:e].T, rhs[i:e], upper=True)
            rhs[i:e].copy_(sol)
        return rhs

    def _ridge(self, images, targets, m):
        n = len(images)
        batch = 24 if self.cuda else 8
        groups, small = self._features(images[:min(batch, n)], m)
        dims = [g.shape[1] for g in groups]
        cdims = [g.shape[1] for g in small]
        m["weights"] = ([0.055, 0.325, 0.48, 0.14]
                        if m["kind"] != "gradient"
                        else [0.045, 0.34, 0.465, 0.15])
        m["cweights"] = [0.34, 0.66]
        m["compact_linear"] = 0.075
        m["quadratic"] = 0.22
        features = torch.empty((n, sum(dims)), device=self.device,
                               dtype=self.dtype)
        compact = torch.empty((n, sum(cdims)), device=self.device,
                              dtype=self.dtype)
        features[:len(groups[0])].copy_(torch.cat(groups, 1))
        compact[:len(small[0])].copy_(torch.cat(small, 1))
        del groups, small
        for i in range(batch, n, batch):
            groups, small = self._features(images[i:i + batch], m)
            features[i:i + batch].copy_(torch.cat(groups, 1))
            compact[i:i + batch].copy_(torch.cat(small, 1))
            del groups, small
        m["means"] = self._center_blocks(features, dims, m["weights"])
        m["cmeans"] = self._center_blocks(compact, cdims, m["cweights"])
        if self.cuda:
            torch.cuda.empty_cache()
        gram = self._kernel(features, compact, m)
        alpha = self._solve(gram, targets, 0.105)
        del gram
        coef = torch.empty((features.shape[1], targets.shape[1]),
                           device=self.device, dtype=torch.float32)
        for j in range(0, features.shape[1], 4096):
            part = features[:, j:j + 4096]
            coef[j:j + 4096].copy_(part.float().T @ alpha)
        m["coef"] = coef.to(self.dtype)
        m["compact_coef"] = (compact.float().T @ alpha).to(self.dtype)
        m["alpha"] = alpha
        m["compact"] = compact.T.contiguous().cpu()
        del features, compact, coef

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        start = time.monotonic()
        self.models = []
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")
        self.dtype = torch.float16 if self.cuda else torch.float32
        self.small = len(X_train) < 3000 or not self.cuda
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True)
        self.classes = self.classes.astype(np.int64, copy=False)
        if len(self.classes) == 1:
            return self
        images = torch.as_tensor(np.ascontiguousarray(X_train),
                                 dtype=torch.uint8, device=self.device)
        labels = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        n = len(images)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, labels[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)
        self.color = torch.tensor(
            [[0.57735027, 0.49497475, 0.2857738],
             [0.57735027, -0.49497475, 0.2857738],
             [0.57735027, 0.0, -0.5715476]],
            device=self.device)
        self.color_offset = torch.tensor(
            [0.125, 0.0, 0.0], device=self.device)
        theta = torch.arange(18, device=self.device) * (math.pi / 9)
        self.orient = torch.stack((theta.cos(), theta.sin()), 0)
        configs = [
            ("rgb", 32, 5, 3, 3, 11.5, 22.0, 30.0, 28.0),
            ("rgb", 32, 3, 4, 3, 10.0, 24.0, 32.0, 27.0),
            ("gradient", 32, 3, 4, 3, 10.0, 19.0, 28.0, 28.0),
            ("rgb", 40, 5, 3, 4, 12.0, 23.0, 34.0, 27.0),
        ]
        if self.small:
            configs = configs[:1]
        durations = []
        for index, cfg in enumerate(configs):
            if durations:
                elapsed = time.monotonic() - start
                estimate = max(durations) * (1.9 if cfg[1] == 40 else 1.35)
                if elapsed + estimate + 100 > 4100:
                    break
            model_start = time.monotonic()
            if self.cuda:
                torch.cuda.empty_cache()
            m = self._configuration(cfg)
            self._fit_dictionary(images, m)
            if self.cuda:
                torch.cuda.empty_cache()
            self._ridge(images, targets, m)
            m["ensemble_weight"] = [1.0, 1.0, 0.82, 1.05][index]
            self.models.append(m)
            if self.cuda:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            durations.append(time.monotonic() - model_start)
        del images, labels, targets
        for m in self.models:
            m["compact"] = m["compact"].to(self.device)
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    def _scores(self, images, m):
        blocks, small = self._features(images, m)
        x = self._transform_blocks(blocks, m["means"], m["weights"])
        c = self._transform_blocks(small, m["cmeans"], m["cweights"])
        scores = self._mm(x, m["coef"])
        scores.add_(self._mm(c, m["compact_coef"]),
                    alpha=m["compact_linear"])
        sim = self._mm(c, m["compact"])
        scores.addmm_(sim.square_(), m["alpha"], alpha=m["quadratic"])
        return scores

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.classes) == 1:
            return np.full(len(X), self.classes[0], dtype=np.int64)
        result = []
        for i in range(0, len(X), 24):
            images = torch.as_tensor(np.ascontiguousarray(X[i:i + 24]),
                                     dtype=torch.uint8, device=self.device)
            scores = torch.zeros((len(images), len(self.classes)),
                                 device=self.device)
            total = 0.0
            for m in self.models:
                w = m["ensemble_weight"]
                scores.add_(self._scores(images, m), alpha=w)
                total += w
            scores.add_(self.prior, alpha=total)
            result.append(scores.argmax(1))
        return self.classes[torch.cat(result).cpu().numpy()]
