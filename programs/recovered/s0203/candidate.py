import math
import time
import numpy as np
import torch


def _unit(x, eps=1e-8):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)


def _rms(x, floor=0.08):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + floor)


def _power(x):
    return x * torch.rsqrt(x.abs() + 1e-5)


def _mm(a, b):
    if a.is_cuda and a.dtype == torch.float16:
        return torch.mm(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


def _window(x, size):
    if size == 1:
        return x
    n, h, w, d = x.shape
    lo = (size - 1) // 2
    hi = size // 2
    if lo:
        x = torch.cat((x[:, 1:lo + 1].flip(1), x), 1)
        x = torch.cat((x[:, :, 1:lo + 1].flip(2), x), 2)
    if hi:
        x = torch.cat((x, x[:, -hi - 1:-1].flip(1)), 1)
        x = torch.cat((x, x[:, :, -hi - 1:-1].flip(2)), 2)
    return x.unfold(1, size, 1).unfold(2, size, 1).permute(
        0, 1, 2, 4, 5, 3
    ).reshape(n, h, w, size * size * d)


def _blur(x, amount):
    if not amount:
        return x
    a = amount
    b = 1.0 - 2.0 * a
    up = torch.cat((x[:, :1], x[:, :-1]), 1)
    down = torch.cat((x[:, 1:], x[:, -1:]), 1)
    x = x * b + (up + down) * a
    left = torch.cat((x[:, :, :1], x[:, :, :-1]), 2)
    right = torch.cat((x[:, :, 1:], x[:, :, -1:]), 2)
    return x * b + (left + right) * a


def _down(x, amount):
    n, h, w, d = x.shape
    return _blur(
        x.reshape(n, h // 2, 2, w // 2, 2, d).mean((2, 4)), amount
    )


def _regions(h, grids, device, width):
    p = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
    rows = []
    for grid in grids:
        if grid == 1:
            rows.append(torch.full((1, h * h), 1.0 / (h * h), device=device))
        else:
            c = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
            v = torch.exp(-0.5 * ((c[:, None] - p[None]) * grid / width).square())
            v = v / v.sum(1, keepdim=True)
            rows.append(
                (v[:, None, :, None] * v[None, :, None, :]).reshape(grid * grid, -1)
            )
    return torch.cat(rows, 0)


def _subset(x, limit, generator):
    if len(x) <= limit:
        return x
    ids = torch.randperm(len(x), generator=generator, device=x.device)[:limit]
    return x.index_select(0, ids)


def _shift(x, dy, dx):
    if dy > 0:
        x = torch.cat((x[:, 1:dy + 1].flip(1), x[:, :-dy]), 1)
    elif dy < 0:
        x = torch.cat((x[:, -dy:], x[:, dy - 1:-1].flip(1)), 1)
    if dx > 0:
        x = torch.cat((x[:, :, 1:dx + 1].flip(2), x[:, :, :-dx]), 2)
    elif dx < 0:
        x = torch.cat((x[:, :, -dx:], x[:, :, dx - 1:-1].flip(2)), 2)
    return x


class _PCA:
    def __init__(self, dims, whitening):
        self.dims = dims
        self.whitening = whitening

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).float()
        mean = x.mean(0)
        x = x - mean
        n, d = x.shape
        k = min(self.dims, d, max(1, n - 1))
        if d <= 1200 or k + 96 >= min(n, d):
            if d <= n or d <= 1200:
                cov = (x.T @ x) / max(n, 1)
                vals, vecs = torch.linalg.eigh(cov)
                vals = vals[-k:].flip(0)
                vecs = vecs[:, -k:].flip(1)
            else:
                cov = (x @ x.T) / max(n, 1)
                vals, u = torch.linalg.eigh(cov)
                vals = vals[-k:].flip(0)
                u = u[:, -k:].flip(1)
                vecs = (x.T @ u) * torch.rsqrt(
                    vals.clamp_min(1e-8) * max(n, 1)
                )[None]
        else:
            r = min(k + 96, n, d)
            q = torch.randn(d, r, device=x.device, generator=generator)
            q = torch.linalg.qr(q, mode="reduced")[0]
            for _ in range(4):
                q = torch.linalg.qr(x.T @ (x @ q), mode="reduced")[0]
            z = x @ q
            vals, u = torch.linalg.eigh((z.T @ z) / n)
            vals = vals[-k:].flip(0)
            vecs = q @ u[:, -k:].flip(1)
        vals = vals.clamp_min(1e-8)
        scale = (vals + vals.mean() * 0.025 + 1e-8).pow(-0.5 * self.whitening)
        scale = scale * torch.rsqrt((vals * scale.square()).mean() + 1e-8)
        self.matrix = (vecs * scale[None]).contiguous()
        self.bias = -(mean @ self.matrix)
        self.dims = k
        return self

    def transform(self, x):
        return x @ self.matrix + self.bias


class _Dictionary:
    def __init__(self, k, softness):
        self.k = k
        self.softness = softness

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).float()
        n, d = x.shape
        k = min(self.k, n)
        self.k = k
        self.d = d
        ids = torch.randperm(n, device=x.device, generator=generator)[:k]
        centers = x.index_select(0, ids)
        for _ in range(16):
            scores = x @ centers.T - 0.5 * centers.square().sum(1)
            ids = scores.argmax(1)
            sums = torch.zeros_like(centers)
            sums.index_add_(0, ids, x)
            mass = torch.zeros(k, device=x.device)
            mass.index_add_(0, ids, torch.ones(n, device=x.device))
            centers = torch.where(
                (mass > 0)[:, None], sums / mass.clamp_min(1)[:, None], centers
            )
        for i in range(6):
            scores = x @ centers.T - 0.5 * centers.square().sum(1)
            top = scores.topk(min(k, 8), 1).values
            temp = (top[:, 0] - top[:, -1]).median().clamp_min(0.05) * self.softness
            q = torch.softmax(scores / temp, 1)
            mass = q.sum(0).clamp_min(1e-4)
            if i < 5:
                centers = (q.T @ x) / mass[:, None]
        mean2 = (q.T @ x.square()) / mass[:, None]
        var = (mean2 - centers.square()).clamp_min(0)
        pooled = (var * mass[:, None]).sum(0) / mass.sum()
        self.var = 0.72 * var + 0.28 * pooled[None] + 0.035
        self.invstd = torch.rsqrt(self.var)
        self.invvar = self.var.reciprocal()
        self.centers = centers.contiguous()
        self.balance = (mass * k / mass.sum()).clamp_min(0.1).pow(-0.35)
        self.score_matrix = (centers.T / temp).contiguous()
        self.score_bias = -0.5 * centers.square().sum(1) / temp
        self.occupancy = math.sqrt(d) * 0.65
        self.second_bias = centers.square() - self.var
        return self

    def posterior(self, x):
        return torch.softmax(x @ self.score_matrix + self.score_bias, -1) * self.balance

    def local(self, x, smoothing):
        n, h, w, d = x.shape
        q = self.posterior(x)
        h2, w2 = h // 2, w // 2
        q = q.reshape(n, h2, 2, w2, 2, self.k).permute(
            0, 1, 3, 2, 4, 5
        ).reshape(-1, 4, self.k)
        p = x.reshape(n, h2, 2, w2, 2, d).permute(
            0, 1, 3, 2, 4, 5
        ).reshape(-1, 4, d)
        mass = q.mean(1)
        sx = torch.bmm(q.transpose(1, 2), p) * 0.25
        sx.sub_(mass.unsqueeze(-1) * self.centers)
        sx.mul_(self.invstd)
        z = torch.cat((sx.flatten(1), mass * self.occupancy), 1)
        z = z.reshape(n, h2, w2, -1)
        return _unit(_power(_blur(z, smoothing)))

    def spatial(self, x, regions, second_weight=0.85):
        n, h, w, d = x.shape
        p = x.reshape(n, h * w, d)
        q = self.posterior(p)
        r = regions.shape[0]
        weighted = q.transpose(1, 2).unsqueeze(1) * regions[None, :, None, :]
        weighted = weighted.reshape(n, r * self.k, h * w)
        mass = weighted.sum(-1).reshape(n, r, self.k, 1)
        sx = torch.bmm(weighted, p).reshape(n, r, self.k, d)
        first = ((sx - mass * self.centers) * self.invstd).flatten(2)
        occ = mass.squeeze(-1) * self.occupancy
        first = _unit(_power(torch.cat((first, occ), -1)))
        sx2 = torch.bmm(q.transpose(1, 2), p.square()) / (h * w)
        second = (
            sx2 - 2.0 * self.centers * sx[:, 0]
            + mass[:, 0] * self.second_bias
        ) * self.invvar
        second = _unit(_power(second.flatten(1)))
        if r > 1:
            first = torch.cat((first[:, :1] * 1.25, first[:, 1:]), 1)
        return torch.cat((first.flatten(1), second * second_weight), 1)


class _Stage:
    def __init__(self, window, dims, k, output, whitening, softness, smoothing):
        self.window = window
        self.input_pca = _PCA(dims, whitening)
        self.dictionary = _Dictionary(k, softness)
        self.output_pca = _PCA(output, 0.48) if output else None
        self.smoothing = smoothing

    def transform_input(self, x):
        return _rms(self.input_pca.transform(x), 0.08)

    def input(self, x):
        return self.transform_input(_window(x, self.window))

    def fit(self, x, generator):
        n, h, w = x.shape[:3]
        target = 76000
        count = min(n, max(16, math.ceil(target / (h * w))))
        p = _window(x[:count], self.window)
        p = _subset(p.reshape(-1, p.shape[-1]), target, generator)
        self.input_pca.fit(p, generator)
        p = self.transform_input(p)
        self.dictionary.fit(p, generator)
        del p
        if self.output_pca is None:
            return self
        count = min(n, max(16, math.ceil(30000 / ((h // 2) * (w // 2)))))
        step = max(4, min(64, 160000000 // (
            h * w * self.dictionary.k * (self.dictionary.d + 1)
        )))
        codes = []
        for i in range(0, count, step):
            p = self.input(x[i:min(count, i + step)])
            z = self.dictionary.local(p, self.smoothing)
            codes.append(z.reshape(-1, z.shape[-1]))
        z = torch.cat(codes, 0)
        del codes
        self.output_pca.fit(z, generator)
        return self

    def apply(self, x):
        p = self.input(x)
        z = self.dictionary.local(p, self.smoothing)
        return p, _rms(self.output_pca.transform(z), 0.12)


class _Descriptor:
    def __init__(self, config, device):
        self.device = device
        kind, size, w2, w3, whitening, softness, smoothing, w4 = config
        self.kind = kind
        self.size = size
        self.color = torch.tensor(
            [[0.33333333, 0.70710678, 0.40824829],
             [0.33333333, -0.70710678, 0.40824829],
             [0.33333333, 0.0, -0.81649658]],
            dtype=torch.float32, device=device
        )
        theta = torch.arange(16, device=device, dtype=torch.float32) * (math.pi / 8)
        self.directions = torch.stack((theta.cos(), theta.sin()), 0)
        if kind == 0:
            self.stage1 = _Stage(
                1, min(32, size * size * 3), 64, 80,
                whitening, softness, smoothing
            )
        self.stage2 = _Stage(w2, 64, 96, 176, 0.66, softness, smoothing)
        self.stage3 = _Stage(w3, 96, 160, 272, 0.60, softness, smoothing)
        self.stage4 = _Stage(w4, 128, 144, 0, 0.52, softness * 1.10, 0.0)
        self.r1 = _regions(16, (6,), device, 0.56)
        self.r2 = _regions(8, (5,), device, 0.55)
        self.r3 = _regions(4, (4,), device, 0.45)
        self.f2 = _regions(16, (1, 3), device, 0.57)
        self.f3 = _regions(8, (1, 2), device, 0.54)
        self.f4 = _regions(4, (1,), device, 0.58)
        self.c2 = _regions(8, (1, 2), device, 0.56).sqrt()
        self.c3 = _regions(4, (1, 2), device, 0.58).sqrt()

    def raw(self, x):
        x = x @ self.color
        p = _window(x, self.size)
        p = p.reshape(*p.shape[:-1], self.size * self.size, 3)
        m = p.mean(-2, keepdim=True)
        p = p - m
        p = p * torch.rsqrt(p.square().mean((-1, -2), keepdim=True) + 0.0025)
        m = m.squeeze(-2)
        m = torch.cat(((m[..., :1] - 0.5) * 1.7, m[..., 1:] * 2.7), -1)
        return torch.cat((p.flatten(-2), m), -1)

    def hog(self, x):
        color = x @ self.color
        src = _blur(x, 0.13) if self.kind == 2 else x
        dx = torch.cat((
            src[:, :, 1:2] - src[:, :, :1],
            src[:, :, 2:] - src[:, :, :-2],
            src[:, :, -1:] - src[:, :, -2:-1]
        ), 2)
        dy = torch.cat((
            src[:, 1:2] - src[:, :1],
            src[:, 2:] - src[:, :-2],
            src[:, -1:] - src[:, -2:-1]
        ), 1)
        channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        dx = dx.gather(-1, channel)
        dy = dy.gather(-1, channel)
        mag = torch.sqrt(dx.square() + dy.square() + 1e-8)
        direction = torch.cat((dx, dy), -1) / mag
        bins = (direction @ self.directions).clamp_min_(0).pow(14)
        bins = bins / (bins.sum(-1, keepdim=True) + 1e-7)
        bins = bins * mag.pow(0.72)
        unsigned = bins[..., :8] + bins[..., 8:]
        features = [bins, unsigned * 1.35]
        if self.kind == 2:
            lum = color[..., :1]
            diff = _window(lum, 3) - lum
            diff = diff * torch.rsqrt(diff.square().mean(-1, keepdim=True) + 0.001)
            features.extend((diff.clamp_min(0) * 0.08, (-diff).clamp_min(0) * 0.08))
        g = _down(torch.cat(features, -1), 0.11 if self.kind == 1 else 0.065)
        energy = _blur(g.square().sum(-1, keepdim=True), 0.22)
        g = torch.sqrt(g * torch.rsqrt(energy + 0.002) + 0.0001)
        c = _down(color, 0.08)
        detail = c - _blur(c, 0.23)
        c = torch.cat(((c[..., :1] - 0.5) * 0.55, c[..., 1:] * 1.3), -1)
        return torch.cat((g, c, detail * 3.0, energy.sqrt()), -1)

    def first(self, x):
        if self.kind == 0:
            return self.stage1.apply(self.raw(x))[1]
        return self.hog(x)

    def _apply_sample(self, x, fn, step=48):
        return torch.cat([fn(x[i:i + step]) for i in range(0, len(x), step)], 0)

    def _triangle(self, d):
        ij = torch.triu_indices(d, d, device=self.device)
        return ij[0] * d + ij[1]

    def fit(self, sample, generator):
        if self.kind == 0:
            raw = self.raw(sample[:min(len(sample), 152)])
            self.stage1.fit(raw, generator)
            del raw
        a = self._apply_sample(sample, self.first)
        self.stage2.fit(a, generator)
        b = self._apply_sample(a, lambda t: self.stage2.apply(t)[1])
        del a
        self.stage3.fit(b, generator)
        c = self._apply_sample(b, lambda t: self.stage3.apply(t)[1])
        del b
        self.stage4.fit(c, generator)
        del c
        db = self.stage2.output_pca.dims
        dc = self.stage3.output_pca.dims
        self.small_c = min(128, dc)
        self.tri_b = self._triangle(db)
        self.tri_c = self._triangle(dc)
        self.tri_small = self._triangle(self.small_c)
        return self

    def maps(self, x):
        a = self.first(x)
        p2, b = self.stage2.apply(a)
        p3, c = self.stage3.apply(b)
        s1 = self.r1 @ a.flatten(1, 2)
        s2 = self.r2 @ b.flatten(1, 2)
        s3 = self.r3 @ c.flatten(1, 2)
        s = torch.cat((
            _unit(s1.flatten(1)) * 0.85,
            _unit(s2.flatten(1)),
            _unit(s3.flatten(1)) * 1.12
        ), 1)
        return s, p2, b, p3, c

    def covariance(self, x, regions, triangle):
        n, h, w, d = x.shape
        x = x.reshape(n, h * w, d)
        r = regions.shape[0]
        weighted = x[:, None] * regions[None, :, :, None]
        weighted = weighted.reshape(n * r, h * w, d)
        cov = torch.bmm(weighted.transpose(1, 2), weighted)
        cov = cov.flatten(1).index_select(1, triangle)
        return _unit(_power(cov)).reshape(n, -1)

    def group(self, idx, x):
        if idx == 1:
            return self.stage2.dictionary.spatial(x, self.f2)
        if idx == 2:
            return self.covariance(x, self.c2, self.tri_b)
        if idx == 3:
            return self.stage3.dictionary.spatial(x, self.f3)
        if idx == 4:
            global_cov = self.covariance(x, self.c3[:1], self.tri_c)
            local_cov = self.covariance(
                x[..., :self.small_c], self.c3[1:], self.tri_small
            )
            return torch.cat((global_cov * 1.45, local_cov), 1)
        p4 = self.stage4.input(x)
        return self.stage4.dictionary.spatial(p4, self.f4, 0.72)


class _Branch:
    def __init__(self, config, device, shift, augmented):
        self.device = device
        self.storage = torch.float16 if device.type == "cuda" else torch.float32
        self.descriptor = _Descriptor(config, device)
        self.weights = (0.265, 0.145, 0.165, 0.185, 0.155, 0.085)
        self.means = {}
        self.coef = {}
        self.shift = shift
        self.augmented = augmented
        self.nviews = 4 if augmented else 2

    def _views(self, x):
        if self.augmented:
            dy, dx = self.shift
            a = _shift(x, dy, dx)
            b = _shift(x, -dy, -dx)
            return torch.stack((x, x.flip(2), a, b.flip(2)), 1).flatten(0, 1)
        return torch.stack((x, x.flip(2)), 1).flatten(0, 1)

    def _build_cache(self, images):
        n = len(images)
        cache = None
        step = 16 if self.device.type == "cuda" else 6
        for i in range(0, n, step):
            x = images[i:i + step].float() * (1.0 / 255.0)
            count = len(x)
            maps = self.descriptor.maps(self._views(x))
            if cache is None:
                cache = [
                    torch.empty(
                        (n, 2 if j == 0 else self.nviews, *m.shape[1:]),
                        device=self.device, dtype=self.storage
                    )
                    for j, m in enumerate(maps)
                ]
            for j, (dest, m) in enumerate(zip(cache, maps)):
                z = m.reshape(count, self.nviews, *m.shape[1:])
                if j == 0 and self.augmented:
                    z = z[:, :2] * 0.64 + z[:, 2:] * 0.36
                dest[i:i + count].copy_(z)
            del maps, z, m
        return cache

    def _pool(self, z):
        if z.shape[1] == 2:
            return z.mean(1)
        return z[:, :2].mean(1) * 0.60 + z[:, 2:].mean(1) * 0.40

    def _features(self, idx, cache, fit_mean):
        n = len(cache)
        step = 64 if self.device.type == "cuda" else 8
        features = None
        for i in range(0, n, step):
            x = cache[i:i + step]
            count = len(x)
            z = self.descriptor.group(idx, x.flatten(0, 1).float())
            z = self._pool(z.reshape(count, self.nviews, -1))
            if features is None:
                features = torch.empty(
                    (n, z.shape[1]), dtype=self.storage, device=self.device
                )
            features[i:i + count].copy_(z)
        if fit_mean:
            self.means[idx] = features.mean(0, dtype=torch.float32)
        mean = self.means[idx]
        for i in range(0, n, 256):
            z = features[i:i + 256].float() - mean
            features[i:i + 256].copy_(_unit(z))
        return features

    def _spatial_features(self, cache):
        self.means[0] = cache.mean((0, 1), dtype=torch.float32)
        for i in range(0, len(cache), 512):
            z = cache[i:i + 512].float() - self.means[0]
            cache[i:i + 512].copy_(_unit(z))
        self.train_spatial = cache.transpose(0, 1).contiguous()
        a, b = self.train_spatial
        scale = []
        for i in range(0, len(a), 1024):
            dot = (a[i:i + 1024].float() * b[i:i + 1024].float()).sum(1)
            scale.append(self._spatial_scale(dot))
        self.spatial_scale = torch.cat(scale)

    @staticmethod
    def _poly(k):
        return k * (0.20 + k * (0.49 + 0.31 * k))

    def _spatial_scale(self, dot):
        return torch.rsqrt((0.5 + 0.5 * self._poly(dot)).clamp_min(0.1))

    def _spatial_kernel(self, a, b, scale):
        u, v = self.train_spatial
        k = self._poly(_mm(a, u.T))
        k.add_(self._poly(_mm(b, v.T)))
        k.add_(self._poly(_mm(a, v.T)))
        k.add_(self._poly(_mm(b, u.T)))
        k.mul_(0.25)
        k.mul_(scale[:, None])
        k.mul_(self.spatial_scale[None])
        return k

    def _add_spatial(self, gram):
        a, b = self.train_spatial
        for i in range(0, len(a), 768):
            k = self._spatial_kernel(
                a[i:i + 768], b[i:i + 768], self.spatial_scale[i:i + 768]
            )
            gram[i:i + len(k)].add_(k, alpha=self.weights[0])
            del k

    def _add_gram(self, gram, features, idx):
        step = 1536 if self.device.type == "cuda" else 256
        for i in range(0, len(features), step):
            k = _mm(features[i:i + step], features.T)
            gram[i:i + len(k)].add_(k, alpha=self.weights[idx])
            del k

    def _project(self, features, alpha, idx):
        d = features.shape[1]
        y = (alpha * self.weights[idx]).to(self.storage)
        coef = torch.empty(
            (d, alpha.shape[1]), device=self.device, dtype=self.storage
        )
        for i in range(0, d, 8192):
            coef[i:i + 8192].copy_(_mm(features[:, i:i + 8192].T, y))
        self.coef[idx] = coef

    def _inverse_diagonal(self, chol):
        n = len(chol)
        step = 2048 if chol.is_cuda else 256
        result = torch.empty(n, device=chol.device, dtype=chol.dtype)
        for i in range(0, n, step):
            count = min(step, n - i)
            rhs = torch.zeros((n - i, count), device=chol.device, dtype=chol.dtype)
            rhs[:count].diagonal().fill_(1)
            sol = torch.linalg.solve_triangular(chol[i:, i:], rhs, upper=False)
            result[i:i + count] = sol.square().sum(0)
            del rhs, sol
        return result

    def fit(self, images, targets, sample, generator, ridge):
        self.descriptor.fit(sample, generator)
        cache = self._build_cache(images)
        n = len(images)
        self._spatial_features(cache[0])
        cache[0] = None
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        self._add_spatial(gram)
        for idx in (1, 2, 3, 4, 5):
            f = self._features(idx, cache[min(idx, 4)], True)
            self._add_gram(gram, f, idx)
            del f
        gram.diagonal().add_(ridge)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        chol, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            del chol
            gram.diagonal().add_(0.35)
            chol = torch.linalg.cholesky(gram)
        del gram
        tmp = torch.linalg.solve_triangular(chol, targets, upper=False)
        alpha = torch.linalg.solve_triangular(chol.T, tmp, upper=True)
        del tmp
        if n >= 1000 and self.device.type == "cuda":
            diagonal = self._inverse_diagonal(chol)
            loo = targets - alpha / diagonal.clamp_min(1e-6)[:, None]
        else:
            loo = None
        del chol
        self.spatial_alpha = (alpha * self.weights[0]).contiguous()
        for idx in (1, 2, 3, 5, 4):
            f = self._features(idx, cache[min(idx, 4)], False)
            if idx != 5:
                cache[idx] = None
            self._project(f, alpha, idx)
            del f
        del cache, alpha
        return loo

    def scores(self, x):
        n = len(x)
        views = torch.stack((x, x.flip(2)), 1).flatten(0, 1)
        maps = self.descriptor.maps(views)
        s = _unit(maps[0].reshape(n, 2, -1) - self.means[0])
        scale = self._spatial_scale((s[:, 0] * s[:, 1]).sum(1))
        a = s[:, 0].to(self.storage).contiguous()
        b = s[:, 1].to(self.storage).contiguous()
        k = self._spatial_kernel(a, b, scale)
        result = k @ self.spatial_alpha
        for idx in (1, 2, 3, 4, 5):
            z = self.descriptor.group(idx, maps[min(idx, 4)])
            z = z.reshape(n, 2, -1).mean(1)
            z = _unit(z - self.means[idx]).to(self.storage)
            result = result + _mm(z, self.coef[idx])
        return result


class Classifier:
    def __init__(self):
        self.branches = []
        self.graph = None
        self.graph_input = None
        self.graph_output = None
        self.calibration = None
        self.score_mean = None

    def _calibrate(self, predictions, targets):
        if len(predictions) < 2:
            return
        n, c = targets.shape
        if n < 30 * c:
            return
        p = torch.stack(predictions, 0).mean(0)
        self.score_mean = p.mean(0)
        p = p - self.score_mean
        cov = p.T @ p
        rhs = p.T @ targets
        scale = cov.diagonal().mean().clamp_min(1e-6)
        base = (rhs.diagonal().mean() / scale).clamp(0.25, 8.0)
        eye = torch.eye(c, device=p.device, dtype=p.dtype)
        penalty = scale * 0.68
        correction = torch.linalg.solve(
            cov + penalty * eye, rhs - base * cov
        )
        self.calibration = eye + (0.62 / base) * correction

    def _test_views(self, x):
        return torch.stack((
            x,
            _shift(x, 1, 0),
            _shift(x, -1, 0),
            _shift(x, 0, 1),
            _shift(x, 0, -1),
            _shift(x, 1, 1),
            _shift(x, -1, -1),
            _shift(x, 1, -1),
            _shift(x, -1, 1)
        ), 1).flatten(0, 1)

    def _predict_tensor(self, x):
        n = len(x)
        x = x.float() * (1.0 / 255.0)
        views = self._test_views(x) if self.use_translations else x
        result = None
        for branch in self.branches:
            scores = branch.scores(views)
            if self.use_translations:
                scores = scores.reshape(n, 9, -1)
                scores = (
                    scores[:, 0] * 0.36
                    + scores[:, 1:5].sum(1) * 0.11
                    + scores[:, 5:].sum(1) * 0.05
                )
            result = scores if result is None else result + scores
        result = result / len(self.branches)
        if self.calibration is not None:
            result = (result - self.score_mean) @ self.calibration
        return result.argmax(1)

    def _capture(self):
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._predict_tensor(self.graph_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.graph_output = self._predict_tensor(self.graph_input)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.perf_counter()
        self.graph = None
        self.graph_input = None
        self.graph_output = None
        self.branches = []
        self.calibration = None
        self.score_mean = None
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)
        n = len(inverse)
        if len(self.classes) == 1:
            return self
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        labels = torch.as_tensor(inverse, device=self.device, dtype=torch.long)
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, labels[:, None], 1.0)
        targets.sub_(targets.mean(0, keepdim=True))
        configs = [
            ((0, 5, 3, 3, 0.72, 0.285, 0.105, 2), (1, 1), 0.110),
            ((1, 0, 4, 3, 0.65, 0.270, 0.095, 3), (1, -1), 0.125),
            ((0, 3, 3, 3, 0.62, 0.245, 0.125, 3), (1, 0), 0.115),
            ((0, 7, 3, 2, 0.77, 0.315, 0.080, 3), (0, 1), 0.105),
            ((2, 0, 3, 3, 0.65, 0.245, 0.125, 2), (-1, 1), 0.130),
            ((0, 4, 2, 3, 0.82, 0.260, 0.075, 2), (-1, -1), 0.115),
        ]
        cuda = self.device.type == "cuda"
        if not cuda:
            configs = configs[:1]
        self.use_translations = cuda
        durations = []
        predictions = []
        augmented = cuda
        if cuda:
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            available = free - reserve
            estimated = 4 * n * n + 2 * n * (4 * 38144 + 2 * 12000 + 95000)
            augmented = available > estimated + 3 * 1024 ** 3
        for config, shift, ridge in configs:
            elapsed = time.perf_counter() - started
            if durations and elapsed + 1.38 * max(durations) + 105.0 >= 4130.0:
                break
            before = time.perf_counter()
            if cuda:
                torch.cuda.empty_cache()
            order = torch.randperm(n, device=self.device, generator=generator)
            sample = images.index_select(0, order[:min(1792, n)]).float() / 255.0
            sample = torch.cat((sample, sample.flip(2)), 0)
            perm = torch.randperm(len(sample), device=self.device, generator=generator)
            sample = sample.index_select(0, perm)
            branch = _Branch(config, self.device, shift, augmented)
            loo = branch.fit(images, targets, sample, generator, ridge)
            del sample
            if loo is not None:
                predictions.append(loo)
            if cuda:
                branch.train_spatial = branch.train_spatial.cpu()
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            self.branches.append(branch)
            durations.append(time.perf_counter() - before)
        self._calibrate(predictions, targets)
        del images, labels, targets, predictions
        if cuda:
            torch.cuda.empty_cache()
            for branch in self.branches:
                branch.train_spatial = branch.train_spatial.to(self.device)
            self._capture()
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.classes) == 1:
            return np.full(len(X), self.classes[0], dtype=np.int64)
        if self.graph is not None:
            if len(X) == 1:
                self.graph_input.copy_(torch.from_numpy(np.ascontiguousarray(X)))
                self.graph.replay()
                return self.classes[self.graph_output.cpu().numpy()]
            predictions = []
            for i in range(0, len(X), 256):
                batch = torch.as_tensor(
                    np.ascontiguousarray(X[i:i + 256]),
                    device=self.device, dtype=torch.uint8
                )
                out = torch.empty(len(batch), device=self.device, dtype=torch.long)
                for j in range(len(batch)):
                    self.graph_input.copy_(batch[j:j + 1])
                    self.graph.replay()
                    out[j:j + 1].copy_(self.graph_output)
                predictions.append(out.cpu().numpy())
            return self.classes[np.concatenate(predictions)]
        predictions = []
        for i in range(0, len(X), 8):
            batch = torch.as_tensor(
                np.ascontiguousarray(X[i:i + 8]),
                device=self.device, dtype=torch.uint8
            )
            predictions.append(self._predict_tensor(batch).cpu().numpy())
        return self.classes[np.concatenate(predictions)]
