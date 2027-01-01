import math
import time
import numpy as np
import torch


def _normalize(x, eps=1e-8):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)


def _rms(x, floor=0.025):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + floor)


def _power(x):
    return x * torch.rsqrt(x.abs() + 1e-5)


def _mixed_mm(a, b):
    if a.is_cuda and a.dtype == torch.float16:
        return torch.mm(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


def _window(x, size):
    if size == 1:
        return x
    n, h, w, d = x.shape
    left = (size - 1) // 2
    right = size // 2
    if left:
        x = torch.cat((x[:, 1:left + 1].flip(1), x), 1)
        x = torch.cat((x[:, :, 1:left + 1].flip(2), x), 2)
    if right:
        x = torch.cat((x, x[:, -right - 1:-1].flip(1)), 1)
        x = torch.cat((x, x[:, :, -right - 1:-1].flip(2)), 2)
    return x.unfold(1, size, 1).unfold(2, size, 1).permute(
        0, 1, 2, 4, 5, 3
    ).reshape(n, h, w, size * size * d)


def _valid_window(x, size):
    n, h, w, d = x.shape
    return x.unfold(1, size, 1).unfold(2, size, 1).permute(
        0, 1, 2, 4, 5, 3
    ).reshape(n, h - size + 1, w - size + 1, size * size * d)


def _blur(x, amount):
    if not amount:
        return x
    a = amount
    b = 1.0 - 2.0 * a
    t = torch.cat((x[:, :1], x[:, :-1]), 1)
    u = torch.cat((x[:, 1:], x[:, -1:]), 1)
    x = x * b + (t + u) * a
    t = torch.cat((x[:, :, :1], x[:, :, :-1]), 2)
    u = torch.cat((x[:, :, 1:], x[:, :, -1:]), 2)
    return x * b + (t + u) * a


def _down(x, amount):
    n, h, w, d = x.shape
    x = x.reshape(n, h // 2, 2, w // 2, 2, d).mean((2, 4))
    return _blur(x, amount)


def _regions(h, grids, device, width=0.56):
    p = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
    result = []
    for grid in grids:
        if grid == 1:
            result.append(torch.full(
                (1, h * h), 1.0 / (h * h), device=device
            ))
        else:
            c = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
            v = torch.exp(-0.5 * ((c[:, None] - p[None]) * grid / width).square())
            v = v / v.sum(1, keepdim=True)
            result.append(
                (v[:, None, :, None] * v[None, :, None, :]).reshape(
                    grid * grid, h * h
                )
            )
    return torch.cat(result, 0)


def _subset(x, count, generator):
    if len(x) <= count:
        return x
    idx = torch.randperm(len(x), device=x.device, generator=generator)[:count]
    return x.index_select(0, idx)


class _PCA:
    def __init__(self, dims, whitening):
        self.dims = dims
        self.whitening = whitening

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).float()
        self.mean = x.mean(0)
        x = x - self.mean
        n, d = x.shape
        k = min(self.dims, d, max(1, n - 1))
        if d <= 1200:
            cov = (x.T @ x) / max(1, n)
            vals, vecs = torch.linalg.eigh(cov)
            vals = vals[-k:].flip(0)
            vecs = vecs[:, -k:].flip(1)
        elif n <= k + 96:
            cov = (x @ x.T) / max(1, n)
            vals, u = torch.linalg.eigh(cov)
            vals = vals[-k:].flip(0)
            u = u[:, -k:].flip(1)
            vecs = (x.T @ u) * torch.rsqrt(
                vals.clamp_min(1e-8) * max(1, n)
            )[None]
        else:
            r = min(k + 96, n, d)
            q = torch.randn(
                d, r, device=x.device, dtype=torch.float32, generator=generator
            )
            for _ in range(5):
                q = x.T @ (x @ q)
                q = torch.linalg.qr(q, mode="reduced")[0]
            z = x @ q
            cov = (z.T @ z) / max(1, n)
            vals, u = torch.linalg.eigh(cov)
            vals = vals[-k:].flip(0)
            vecs = q @ u[:, -k:].flip(1)
        vals = vals.clamp_min(1e-8)
        floor = vals.mean() * 0.025 + 1e-8
        scale = (vals + floor).pow(-0.5 * self.whitening)
        scale *= torch.rsqrt((vals * scale.square()).mean() + 1e-8)
        self.matrix = (vecs * scale[None]).contiguous()
        self.bias = -(self.mean @ self.matrix)
        self.dims = k
        return self

    def transform(self, x):
        return x @ self.matrix + self.bias


class _FisherDictionary:
    def __init__(self, k, softness):
        self.k = k
        self.softness = softness

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).float()
        n, d = x.shape
        k = min(self.k, n)
        self.k = k
        start = torch.randperm(n, device=x.device, generator=generator)[:k]
        centers = x.index_select(0, start).clone()
        for _ in range(16):
            score = x @ centers.T - 0.5 * centers.square().sum(1)
            ids = score.argmax(1)
            mass = torch.bincount(ids, minlength=k).float()
            sums = torch.zeros_like(centers)
            sums.index_add_(0, ids, x)
            centers = torch.where(
                (mass > 0)[:, None],
                sums / mass.clamp_min(1)[:, None],
                centers
            )
        for i in range(6):
            score = x @ centers.T - 0.5 * centers.square().sum(1)
            top = score.topk(min(k, 8), dim=1).values
            gap = (top[:, 0] - top[:, -1]).median().clamp_min(0.05)
            temp = gap * self.softness
            q = torch.softmax(score / temp, 1)
            mass = q.sum(0).clamp_min(1e-5)
            if i < 5:
                centers = (q.T @ x) / mass[:, None]
        mean2 = (q.T @ x.square()) / mass[:, None]
        var = (mean2 - centers.square()).clamp_min(0.0)
        pooled = (var * mass[:, None]).sum(0) / mass.sum()
        var = 0.72 * var + 0.28 * pooled[None] + 0.035
        self.centers = centers.contiguous()
        self.var = var
        self.invstd = torch.rsqrt(var)
        self.invvar = var.reciprocal()
        self.balance = (mass * (k / mass.sum())).clamp_min(0.1).pow(-0.35)
        self.score_matrix = (centers.T / temp).contiguous()
        self.score_bias = -0.5 * centers.square().sum(1) / temp
        self.occupancy = math.sqrt(d) * 0.65
        self.d = d
        return self

    def posterior(self, x):
        return torch.softmax(x @ self.score_matrix + self.score_bias, -1)

    def local(self, x, smoothing):
        q = self.posterior(x) * self.balance
        z = x.unsqueeze(-2) - self.centers
        z.mul_(self.invstd)
        z.mul_(q.unsqueeze(-1))
        z = _down(z.flatten(-2), smoothing)
        occ = _down(q, smoothing) * self.occupancy
        return _normalize(_power(torch.cat((z, occ), -1)))

    def spatial(self, x, regions):
        n, h, w, d = x.shape
        x = x.reshape(n, h * w, d)
        q = self.posterior(x) * self.balance
        r = regions.shape[0]
        weighted = q.transpose(1, 2).unsqueeze(1) * regions[None, :, None, :]
        weighted = weighted.reshape(n, r * self.k, h * w)
        mass = weighted.sum(-1).reshape(n, r, self.k, 1)
        sx = torch.bmm(weighted, x).reshape(n, r, self.k, d)
        first = ((sx - mass * self.centers) * self.invstd).flatten(2)
        occ = mass.squeeze(-1) * self.occupancy
        first = _normalize(_power(torch.cat((first, occ), -1)))
        sx2 = torch.bmm(q.transpose(1, 2), x.square()) / (h * w)
        second = (
            sx2 - 2.0 * self.centers * sx[:, 0]
            + mass[:, 0] * (self.centers.square() - self.var)
        ) * self.invvar
        second = _normalize(_power(second.flatten(1)))
        return torch.cat((first.flatten(1), second * 0.85), 1)


class _Stage:
    def __init__(self, window, dims, k, output, whitening, softness, smoothing):
        self.window = window
        self.input_pca = _PCA(dims, whitening)
        self.dictionary = _FisherDictionary(k, softness)
        self.output_pca = _PCA(output, 0.48)
        self.smoothing = smoothing

    def transform_input(self, x):
        return _rms(self.input_pca.transform(x), 0.08)

    def transform_output(self, x):
        z = self.dictionary.local(x, self.smoothing)
        return _rms(self.output_pca.transform(z), 0.12)

    def fit(self, x, generator, raw=False):
        n, h, w = x.shape[:3]
        target = 85000 if x.is_cuda else 18000
        count = min(n, max(16, math.ceil(target / (h * w))))
        p = x[:count] if raw else _window(x[:count], self.window)
        p = _subset(p.reshape(-1, p.shape[-1]), target, generator)
        self.input_pca.fit(p, generator)
        p = self.transform_input(p)
        self.dictionary.fit(p, generator)
        del p
        target = 34000 if x.is_cuda else 6000
        count = min(n, max(16, math.ceil(target / ((h // 2) * (w // 2)))))
        step = max(2, min(64, 90000000 // (
            h * w * self.dictionary.k * (self.dictionary.d + 1)
        )))
        codes = []
        for i in range(0, count, step):
            part = x[i:min(count, i + step)]
            p = part if raw else _window(part, self.window)
            z = self.dictionary.local(self.transform_input(p), self.smoothing)
            codes.append(z.reshape(-1, z.shape[-1]))
        z = torch.cat(codes, 0)
        del codes
        self.output_pca.fit(z, generator)
        return self

    def apply(self, x, raw=False):
        p = x if raw else _window(x, self.window)
        p = self.transform_input(p)
        return p, self.transform_output(p)


class _Descriptor:
    def __init__(self, config, device):
        self.device = device
        self.kind, self.size, w2, w3, whitening, softness, smoothing = config
        self.color = torch.tensor(
            [[0.33333333, 0.70710678, 0.40824829],
             [0.33333333, -0.70710678, 0.40824829],
             [0.33333333, 0.0, -0.81649658]],
            device=device, dtype=torch.float32
        )
        theta = torch.arange(16, device=device, dtype=torch.float32) * (math.pi / 8)
        self.directions = torch.stack((theta.cos(), theta.sin()), 0)
        if self.kind == 0:
            self.stage1 = _Stage(
                1, min(32, self.size * self.size * 3), 64, 80,
                whitening, softness, smoothing
            )
        self.stage2 = _Stage(w2, 64, 96, 160, 0.66, softness, smoothing)
        self.stage3 = _Stage(w3, 96, 144, 240, 0.60, softness, smoothing)
        self.top_pca = _PCA(128, 0.55)
        self.top_dictionary = _FisherDictionary(128, softness * 1.08)
        self.r1 = _regions(16, (6,), device, 0.56)
        self.r2 = _regions(8, (5,), device, 0.55)
        self.r3 = _regions(4, (4,), device, 0.46)
        self.r4 = _regions(3, (3,), device, 0.47)
        self.f2 = _regions(16, (1, 3), device, 0.57)
        self.f3 = _regions(8, (1, 2), device, 0.54)
        self.f4 = _regions(3, (1,), device)
        self.c2 = _regions(8, (1, 2), device, 0.55).sqrt()
        self.c3 = _regions(4, (1, 2), device, 0.56).sqrt()

    def raw(self, x):
        x = x @ self.color
        p = _window(x, self.size)
        p = p.reshape(*p.shape[:-1], self.size * self.size, 3)
        m = p.mean(-2, keepdim=True)
        p = p - m
        p *= torch.rsqrt(p.square().mean((-1, -2), keepdim=True) + 0.0025)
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
        bins = (direction @ self.directions).clamp_min_(0).pow_(14)
        bins = bins / (bins.sum(-1, keepdim=True) + 1e-7)
        bins *= mag.pow(0.72)
        unsigned = bins[..., :8] + bins[..., 8:]
        features = [bins, unsigned * 1.35]
        if self.kind == 2:
            lum = color[..., :1]
            diff = _window(lum, 3) - lum
            diff *= torch.rsqrt(diff.square().mean(-1, keepdim=True) + 0.001)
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
            return self.stage1.apply(self.raw(x), raw=True)[1]
        return self.hog(x)

    def top(self, c):
        return _rms(self.top_pca.transform(_valid_window(c, 2)), 0.10)

    def _sample_apply(self, x, fn, step=48):
        parts = []
        for start in range(0, len(x), step):
            parts.append(fn(x[start:start + step]))
        return torch.cat(parts, 0)

    def _triangle(self, d):
        ij = torch.triu_indices(d, d, device=self.device)
        return ij[0] * d + ij[1]

    def fit(self, sample, generator):
        if self.kind == 0:
            raw = self.raw(sample[:min(len(sample), 160)])
            self.stage1.fit(raw, generator, raw=True)
            del raw
        a = self._sample_apply(sample, self.first, 32)
        self.stage2.fit(a, generator)
        b = self._sample_apply(a, lambda t: self.stage2.apply(t)[1])
        del a
        self.stage3.fit(b, generator)
        c = self._sample_apply(b, lambda t: self.stage3.apply(t)[1])
        del b
        p = _valid_window(c, 2)
        del c
        self.top_pca.fit(p, generator)
        p = _rms(self.top_pca.transform(p), 0.10)
        self.top_dictionary.fit(p, generator)
        db = self.stage2.output_pca.dims
        dc = self.stage3.output_pca.dims
        self.small_b = min(112, db)
        self.small_c = min(112, dc)
        self.tri_b = self._triangle(db)
        self.tri_c = self._triangle(dc)
        self.tri_sb = self._triangle(self.small_b)
        self.tri_sc = self._triangle(self.small_c)
        return self

    def maps(self, x):
        a = self.first(x)
        p2, b = self.stage2.apply(a)
        p3, c = self.stage3.apply(b)
        p4 = self.top(c)
        s1 = self.r1 @ a.flatten(1, 2)
        s2 = self.r2 @ b.flatten(1, 2)
        s3 = self.r3 @ c.flatten(1, 2)
        s4 = self.r4 @ p4.flatten(1, 2)
        s = torch.cat((
            _normalize(s1.flatten(1)) * 0.76,
            _normalize(s2.flatten(1)),
            _normalize(s3.flatten(1)) * 1.14,
            _normalize(s4.flatten(1)) * 0.85
        ), 1)
        return s, p2, b, p3, c, p4

    def covariance(self, x, region_sqrt, triangle):
        n, h, w, d = x.shape
        r = region_sqrt.shape[0]
        x = x.reshape(n, h * w, d)
        weighted = x[:, None] * region_sqrt[None, :, :, None]
        weighted = weighted.reshape(n * r, h * w, d)
        cov = torch.bmm(weighted.transpose(1, 2), weighted)
        cov = cov.flatten(1).index_select(1, triangle)
        return _normalize(_power(cov)).reshape(n, -1)

    def group(self, idx, x):
        if idx == 0:
            return x
        if idx == 1:
            return self.stage2.dictionary.spatial(x, self.f2)
        if idx == 2:
            g = self.covariance(x, self.c2[:1], self.tri_b)
            l = self.covariance(x[..., :self.small_b], self.c2[1:], self.tri_sb)
            return torch.cat((g * 1.32, l), 1)
        if idx == 3:
            return self.stage3.dictionary.spatial(x, self.f3)
        if idx == 4:
            g = self.covariance(x, self.c3[:1], self.tri_c)
            l = self.covariance(x[..., :self.small_c], self.c3[1:], self.tri_sc)
            return torch.cat((g * 1.48, l), 1)
        return self.top_dictionary.spatial(x, self.f4)


class _Views:
    def __init__(self, device, variant, count):
        self.device = device
        self.count = count
        patterns = (
            ((0, 0), (-1, 1), (1, -1), (0, 0)),
            ((0, 0), (1, 1), (-1, -1), (0, 0)),
            ((0, 0), (-1, 0), (1, 0), (0, 0)),
            ((0, 0), (0, -1), (0, 1), (0, 0)),
            ((0, 0), (-2, 1), (2, -1), (0, 0)),
            ((0, 0), (1, 2), (-1, -2), (0, 0))
        )
        offsets = patterns[variant % len(patterns)]
        p = torch.arange(32, device=device, dtype=torch.float32)
        indices = []
        weights = []
        for i in range(count):
            dy, dx = offsets[i]
            scale = 1.0
            if i == 3:
                scale = 0.90 if variant % 3 != 2 else 0.93
            yy = (p - 15.5) * scale + 15.5 + dy
            xx = (p - 15.5) * scale + 15.5 + dx
            yy = 31.0 - (31.0 - yy.abs()).abs()
            xx = 31.0 - (31.0 - xx.abs()).abs()
            y0 = yy.floor().long().clamp(0, 31)
            x0 = xx.floor().long().clamp(0, 31)
            y1 = (y0 + 1).clamp_max(31)
            x1 = (x0 + 1).clamp_max(31)
            fy = yy - y0.float()
            fx = xx - x0.float()
            ids = torch.stack((
                y0[:, None] * 32 + x0[None],
                y0[:, None] * 32 + x1[None],
                y1[:, None] * 32 + x0[None],
                y1[:, None] * 32 + x1[None]
            ), -1)
            wt = torch.stack((
                (1 - fy[:, None]) * (1 - fx[None]),
                (1 - fy[:, None]) * fx[None],
                fy[:, None] * (1 - fx[None]),
                fy[:, None] * fx[None]
            ), -1)
            indices.append(ids)
            weights.append(wt)
        self.indices = torch.stack(indices, 0).reshape(-1)
        self.interpolation = torch.stack(weights, 0).reshape(
            1, count, 32, 32, 4, 1
        )
        if count == 4:
            pooling = [0.40, 0.20, 0.20, 0.20]
        elif count == 3:
            pooling = [0.50, 0.25, 0.25]
        elif count == 2:
            pooling = [0.65, 0.35]
        else:
            pooling = [1.0]
        self.pooling = torch.tensor(
            pooling, device=device, dtype=torch.float32
        ).reshape(1, count, 1, 1)

    def apply(self, x):
        n = len(x)
        if self.count == 1:
            v = x[:, None]
        else:
            v = x.reshape(n, 1024, 3).index_select(1, self.indices)
            v = v.reshape(n, self.count, 32, 32, 4, 3)
            v = (v * self.interpolation).sum(4)
        return torch.stack((v, v.flip(3)), 2).reshape(-1, 32, 32, 3)

    def pool(self, z, n, orientation):
        z = z.reshape(n, self.count, 2, -1)
        z = (z * self.pooling).sum(1)
        if orientation:
            return z
        return z.mean(1)


def _spatial_kernel(k):
    return k * (0.22 + k * (0.50 + 0.28 * k))


class _Branch:
    def __init__(self, config, device, variant, views):
        self.device = device
        self.storage = torch.float16 if device.type == "cuda" else torch.float32
        self.descriptor = _Descriptor(config, device)
        self.views = _Views(device, variant, views)
        self.weights = (0.245, 0.135, 0.145, 0.205, 0.165, 0.105)
        self.means = {}
        self.coef = {}
        self.variant = variant

    def _encode(self, images):
        n = len(images)
        x = images.float() * (1.0 / 255.0)
        maps = self.descriptor.maps(self.views.apply(x))
        result = []
        for idx, m in enumerate(maps):
            z = self.descriptor.group(idx, m)
            result.append(self.views.pool(z, n, idx == 0))
        return result

    def _build_features(self, images):
        n = len(images)
        if self.device.type == "cuda":
            step = max(4, 64 // (2 * self.views.count))
            if self.descriptor.kind != 0:
                step = max(4, 96 // (2 * self.views.count))
        else:
            step = 4
        features = None
        for i in range(0, n, step):
            encoded = self._encode(images[i:i + step])
            if features is None:
                features = [
                    torch.empty(
                        (n, *z.shape[1:]), dtype=self.storage, device=self.device
                    ) for z in encoded
                ]
            for dest, z in zip(features, encoded):
                dest[i:i + len(z)].copy_(z)
            del encoded
        for idx, f in enumerate(features):
            if idx == 0:
                self.means[idx] = f.mean((0, 1), dtype=torch.float32)
            else:
                self.means[idx] = f.mean(0, dtype=torch.float32)
            mean = self.means[idx]
            for i in range(0, n, 256):
                z = f[i:i + 256].float() - mean
                f[i:i + len(z)].copy_(_normalize(z))
        return features

    def _add_gram(self, gram, f, idx):
        n = len(f)
        weight = self.weights[idx]
        if idx == 0:
            flat = f.flatten(0, 1)
            for i in range(0, n, 512):
                z = f[i:i + 512]
                k = _mixed_mm(z.flatten(0, 1), flat.T)
                k = _spatial_kernel(k)
                k = k.reshape(len(z), 2, n, 2).mean((1, 3))
                gram[i:i + len(z)].add_(k, alpha=weight)
            return
        step = 1536 if self.device.type == "cuda" else 256
        for i in range(0, n, step):
            z = f[i:i + step]
            k = _mixed_mm(z, f.T)
            gram[i:i + len(z)].add_(k, alpha=weight)

    def _project(self, f, alpha, idx):
        d = f.shape[1]
        y = (alpha * self.weights[idx]).to(self.storage)
        coef = torch.empty(
            (d, alpha.shape[1]), device=self.device, dtype=self.storage
        )
        for i in range(0, d, 8192):
            z = f[:, i:i + 8192]
            coef[i:i + z.shape[1]].copy_(_mixed_mm(z.T, y))
        self.coef[idx] = coef

    def _solve(self, gram, targets, ridge):
        gram.diagonal().add_(ridge)
        chol, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            del chol
            gram.diagonal().add_(0.35)
            chol = torch.linalg.cholesky(gram)
        return torch.cholesky_solve(targets, chol)

    def fit(self, images, targets, sample, generator, ridge):
        self.descriptor.fit(sample, generator)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        features = self._build_features(images)
        n = len(images)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        for idx, f in enumerate(features):
            self._add_gram(gram, f, idx)
        del f
        offload = self.device.type == "cuda" and n >= 20000
        if offload:
            large = features[3].cpu()
            features[3] = None
            torch.cuda.empty_cache()
        alpha = self._solve(gram, targets, ridge)
        del gram
        self.train_spatial = features[0].flatten(0, 1)
        features[0] = None
        self.spatial_alpha = (alpha * self.weights[0]).contiguous()
        for idx in (1, 2, 4, 5):
            self._project(features[idx], alpha, idx)
            features[idx] = None
        if offload:
            features[3] = large.to(self.device)
            del large
        self._project(features[3], alpha, 3)
        del features, alpha
        return self

    def scores(self, images):
        n = len(images)
        encoded = self._encode(images)
        s = _normalize(encoded[0] - self.means[0]).to(self.storage)
        k = _mixed_mm(s.flatten(0, 1), self.train_spatial.T)
        k = _spatial_kernel(k).reshape(n, 2, -1, 2).mean((1, 3))
        result = k @ self.spatial_alpha
        for idx in range(1, 6):
            z = _normalize(encoded[idx] - self.means[idx]).to(self.storage)
            result = result + _mixed_mm(z, self.coef[idx])
        return result


class Classifier:
    def __init__(self):
        self.branches = []
        self.graph = None
        self.graph_input = None
        self.graph_output = None

    def _predict_tensor(self, images):
        result = self.branches[0].scores(images)
        for branch in self.branches[1:]:
            result = result + branch.scores(images)
        return result.argmax(1)

    def _capture(self):
        if self.device.type != "cuda":
            return
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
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
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)
        n = len(inverse)
        if len(self.classes) == 1:
            return self
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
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
            (0, 5, 3, 3, 0.72, 0.285, 0.105),
            (1, 0, 4, 3, 0.65, 0.270, 0.095),
            (0, 3, 3, 3, 0.62, 0.245, 0.125),
            (0, 7, 3, 2, 0.77, 0.315, 0.080),
            (2, 0, 3, 3, 0.65, 0.245, 0.125),
            (0, 4, 2, 3, 0.82, 0.260, 0.075),
        ]
        if self.device.type == "cpu":
            configs = configs[:1]
        durations = []
        for i, config in enumerate(configs):
            elapsed = time.perf_counter() - started
            if durations and elapsed + 1.32 * max(durations) + 90.0 >= 4120.0:
                break
            before = time.perf_counter()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            order = torch.randperm(n, device=self.device, generator=generator)
            count = min(2048 if self.device.type == "cuda" else 384, n)
            sample = images.index_select(0, order[:count]).float() / 255.0
            sample = torch.cat((sample, sample.flip(2)), 0)
            permutation = torch.randperm(
                len(sample), device=self.device, generator=generator
            )
            sample = sample.index_select(0, permutation)
            views = 4 if self.device.type == "cuda" else 1
            if durations and max(durations) > 800.0:
                views = 3
            branch = _Branch(config, self.device, i, views)
            ridge = (0.115, 0.135, 0.105, 0.135, 0.120, 0.125)[i]
            branch.fit(images, targets, sample, generator, ridge)
            del sample, permutation, order
            if self.device.type == "cuda":
                branch.train_spatial = branch.train_spatial.cpu()
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            self.branches.append(branch)
            durations.append(time.perf_counter() - before)
        del images, labels, targets
        if self.device.type == "cuda":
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
            for start in range(0, len(X), 256):
                batch = torch.as_tensor(
                    np.ascontiguousarray(X[start:start + 256]),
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
        for start in range(0, len(X), 4):
            batch = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 4]),
                device=self.device, dtype=torch.uint8
            )
            predictions.append(self._predict_tensor(batch).cpu().numpy())
        return self.classes[np.concatenate(predictions)]
