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


def _blur(x, amount):
    if amount == 0:
        return x
    a = amount
    b = 1.0 - 2.0 * a
    u = torch.cat((x[:, :1], x[:, :-1]), 1)
    v = torch.cat((x[:, 1:], x[:, -1:]), 1)
    x = x * b + (u + v) * a
    u = torch.cat((x[:, :, :1], x[:, :, :-1]), 2)
    v = torch.cat((x[:, :, 1:], x[:, :, -1:]), 2)
    return x * b + (u + v) * a


def _down(x, amount):
    n, h, w, d = x.shape
    x = x.reshape(n, h // 2, 2, w // 2, 2, d).mean((2, 4))
    return _blur(x, amount)


def _regions(h, grids, device, width=0.58):
    p = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
    result = []
    for grid in grids:
        if grid == 1:
            result.append(torch.full((1, h * h), 1.0 / (h * h), device=device))
        else:
            c = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
            v = torch.exp(-0.5 * ((c[:, None] - p[None]) * grid / width).square())
            v = v / v.sum(1, keepdim=True)
            result.append(
                (v[:, None, :, None] * v[None, :, None, :]).reshape(grid * grid, h * h)
            )
    return torch.cat(result, 0)


def _subset(x, limit, generator):
    if len(x) <= limit:
        return x
    idx = torch.randperm(len(x), device=x.device, generator=generator)[:limit]
    return x.index_select(0, idx)


def _mm(a, b):
    if a.is_cuda and a.dtype == torch.float16:
        return torch.mm(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


def _spatial_kernel(k):
    return k * (0.18 + k * (0.43 + k * (0.28 + 0.11 * k)))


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
                cov = (x.T @ x) / max(1, n)
                vals, vecs = torch.linalg.eigh(cov)
                vals = vals[-k:].flip(0)
                vecs = vecs[:, -k:].flip(1)
            else:
                cov = (x @ x.T) / max(1, n)
                vals, u = torch.linalg.eigh(cov)
                vals = vals[-k:].flip(0)
                u = u[:, -k:].flip(1)
                vecs = (x.T @ u) * torch.rsqrt(
                    vals.clamp_min(1e-8) * max(1, n)
                )[None]
        else:
            r = min(k + 96, n, d)
            q = torch.randn(d, r, generator=generator, device=x.device)
            for _ in range(5):
                q = x.T @ (x @ q)
                q = torch.linalg.qr(q, mode="reduced")[0]
            z = x @ q
            vals, u = torch.linalg.eigh((z.T @ z) / max(1, n))
            vals = vals[-k:].flip(0)
            vecs = q @ u[:, -k:].flip(1)
        vals = vals.clamp_min(1e-8)
        floor = vals.mean() * 0.025 + 1e-8
        scale = (vals + floor).pow(-0.5 * self.whitening)
        scale = scale * torch.rsqrt((vals * scale.square()).mean() + 1e-8)
        self.matrix = (vecs * scale[None]).contiguous()
        self.bias = -(mean @ self.matrix)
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
        self.k = min(self.k, n)
        k = self.k
        start = torch.randperm(n, device=x.device, generator=generator)[:k]
        centers = x.index_select(0, start).clone()
        for _ in range(15):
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
            q = torch.softmax(score / temp, dim=1)
            mass = q.sum(0).clamp_min(1e-4)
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
        prior = mass / mass.sum()
        self.balance = (prior * k).clamp_min(0.1).pow(-0.35)
        self.score_matrix = (centers.T / temp).contiguous()
        self.score_bias = -0.5 * centers.square().sum(1) / temp
        self.occupancy = math.sqrt(d) * 0.65
        self.d = d
        return self

    def posterior(self, x):
        return torch.softmax(x @ self.score_matrix + self.score_bias, dim=-1)

    def local(self, x, smoothing):
        q = self.posterior(x) * self.balance
        z = x.unsqueeze(-2) - self.centers
        z.mul_(self.invstd)
        z.mul_(q.unsqueeze(-1))
        z = _down(z.flatten(-2), smoothing)
        occupancy = _down(q, smoothing) * self.occupancy
        return _normalize(_power(torch.cat((z, occupancy), -1)))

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
        return torch.cat((first.flatten(1), second * 0.92), 1)


class _Stage:
    def __init__(self, window, dims, k, output, whitening, softness, smoothing):
        self.window = window
        self.input_pca = _PCA(dims, whitening)
        self.dictionary = _FisherDictionary(k, softness)
        self.output_pca = _PCA(output, 0.48)
        self.smoothing = smoothing

    def input(self, p):
        return _rms(self.input_pca.transform(p), 0.08)

    def output(self, p):
        z = self.dictionary.local(p, self.smoothing)
        return _rms(self.output_pca.transform(z), 0.12)

    def fit(self, x, generator, raw=False):
        n, h, w = x.shape[:3]
        target = 85000
        count = min(n, max(16, math.ceil(target / (h * w))))
        samples = x[:count]
        p = samples if raw else _window(samples, self.window)
        p = _subset(p.reshape(-1, p.shape[-1]), target, generator)
        self.input_pca.fit(p, generator)
        p = self.input(p)
        self.dictionary.fit(p, generator)
        del p
        count = min(n, max(16, math.ceil(34000 / ((h // 2) * (w // 2)))))
        step = max(4, min(64, 90000000 // (
            h * w * self.dictionary.k * (self.dictionary.d + 1)
        )))
        codes = []
        for start in range(0, count, step):
            part = x[start:min(count, start + step)]
            p = part if raw else _window(part, self.window)
            z = self.dictionary.local(self.input(p), self.smoothing)
            codes.append(z.reshape(-1, z.shape[-1]))
        z = torch.cat(codes, 0)
        del codes
        self.output_pca.fit(z, generator)
        return self

    def apply(self, x, raw=False):
        p = x if raw else _window(x, self.window)
        p = self.input(p)
        return p, self.output(p)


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
        if self.kind in (0, 3):
            self.stage1 = _Stage(
                1, min(32, self.size * self.size * 3), 64, 80,
                whitening, softness, smoothing
            )
        self.stage2 = _Stage(w2, 64, 96, 160, 0.66, softness, smoothing)
        self.stage3 = _Stage(w3, 96, 144, 240, 0.60, softness, smoothing)
        self.context_pca = _PCA(112, 0.55)
        self.context_dictionary = _FisherDictionary(128, softness * 1.08)
        self.r1 = _regions(16, (6,), device, 0.56)
        self.r2 = _regions(8, (5,), device, 0.55)
        self.r3 = _regions(4, (4,), device, 0.45)
        self.f2 = _regions(16, (1, 3), device, 0.57)
        self.f3 = _regions(8, (1, 2), device, 0.54)
        self.f4 = _regions(3, (1, 2), device, 0.60)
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
        dx = torch.cat(
            (src[:, :, 1:2] - src[:, :, :1],
             src[:, :, 2:] - src[:, :, :-2],
             src[:, :, -1:] - src[:, :, -2:-1]), 2
        )
        dy = torch.cat(
            (src[:, 1:2] - src[:, :1],
             src[:, 2:] - src[:, :-2],
             src[:, -1:] - src[:, -2:-1]), 1
        )
        channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        dx = dx.gather(-1, channel)
        dy = dy.gather(-1, channel)
        mag = torch.sqrt(dx.square() + dy.square() + 1e-8)
        direction = torch.cat((dx, dy), -1) / mag
        bins = (direction @ self.directions).clamp_min_(0).pow_(14)
        bins = bins / (bins.sum(-1, keepdim=True) + 1e-7)
        bins = bins * mag.pow(0.72)
        unsigned = bins[..., :8] + bins[..., 8:]
        features = [bins, unsigned * 1.35]
        if self.kind == 2:
            lum = color[..., :1]
            diff = _window(lum, 3) - lum
            diff = diff * torch.rsqrt(diff.square().mean(-1, keepdim=True) + 0.001)
            features.extend((diff.clamp_min(0) * 0.08, (-diff).clamp_min(0) * 0.08))
        g = _down(torch.cat(features, -1), 0.065 if self.kind == 2 else 0.11)
        energy = _blur(g.square().sum(-1, keepdim=True), 0.22)
        g = torch.sqrt(g * torch.rsqrt(energy + 0.002) + 0.0001)
        c = _down(color, 0.08)
        detail = c - _blur(c, 0.23)
        c = torch.cat(((c[..., :1] - 0.5) * 0.55, c[..., 1:] * 1.3), -1)
        return torch.cat((g, c, detail * 3.0, energy.sqrt()), -1)

    def first(self, x):
        if self.kind in (0, 3):
            a = self.stage1.apply(self.raw(x), raw=True)[1]
            if self.kind == 3:
                g = self.hog(x)
                g = _rms(g - g.mean((1, 2), keepdim=True), 0.015)
                a = torch.cat((a, g * 0.95), -1)
            return a
        return self.hog(x)

    def _sample_apply(self, x, fn, step=32):
        return torch.cat([fn(x[i:i + step]) for i in range(0, len(x), step)], 0)

    def _context_patches(self, c):
        n, h, w, d = c.shape
        return c.unfold(1, 2, 1).unfold(2, 2, 1).permute(
            0, 1, 2, 4, 5, 3
        ).reshape(n, h - 1, w - 1, 4 * d)

    def fit(self, sample, generator):
        if self.kind in (0, 3):
            raw = self.raw(sample[:min(len(sample), 176)])
            self.stage1.fit(raw, generator, raw=True)
            del raw
        a = self._sample_apply(sample, self.first)
        self.stage2.fit(a, generator)
        b = self._sample_apply(a, lambda x: self.stage2.apply(x)[1])
        del a
        self.stage3.fit(b, generator)
        c = self._sample_apply(b, lambda x: self.stage3.apply(x)[1])
        del b
        p = self._context_patches(c)
        self.context_pca.fit(p, generator)
        p = _rms(self.context_pca.transform(p), 0.10)
        self.context_dictionary.fit(p, generator)
        db = self.stage2.output_pca.dims
        dc = self.stage3.output_pca.dims
        self.small_c = min(128, dc)
        self.tri_b = self._triangle(db)
        self.tri_c = self._triangle(dc)
        self.tri_small = self._triangle(self.small_c)
        return self

    def _triangle(self, d):
        ij = torch.triu_indices(d, d, device=self.device)
        return ij[0] * d + ij[1]

    def maps(self, x):
        a = self.first(x)
        p2, b = self.stage2.apply(a)
        p3, c = self.stage3.apply(b)
        s1 = self.r1 @ a.flatten(1, 2)
        s2 = self.r2 @ b.flatten(1, 2)
        s3 = self.r3 @ c.flatten(1, 2)
        s = torch.cat((
            _normalize(s1.flatten(1)) * 0.82,
            _normalize(s2.flatten(1)),
            _normalize(s3.flatten(1)) * 1.13
        ), 1)
        return s, p2, b, p3, c

    def covariance(self, x, sqrt_regions, triangle):
        n, h, w, d = x.shape
        x = x.reshape(n, h * w, d)
        r = sqrt_regions.shape[0]
        weighted = x[:, None] * sqrt_regions[None, :, :, None]
        weighted = weighted.reshape(n * r, h * w, d)
        cov = torch.bmm(weighted.transpose(1, 2), weighted)
        cov = cov.flatten(1).index_select(1, triangle)
        return _normalize(_power(cov)).reshape(n, -1)

    def group(self, idx, x):
        if idx == 1:
            return self.stage2.dictionary.spatial(x, self.f2)
        if idx == 2:
            return self.covariance(x, self.c2, self.tri_b)
        if idx == 3:
            return self.stage3.dictionary.spatial(x, self.f3)
        if idx == 4:
            global_cov = self.covariance(x, self.c3[:1], self.tri_c)
            local_cov = self.covariance(x[..., :self.small_c], self.c3[1:], self.tri_small)
            return torch.cat((global_cov * 1.45, local_cov), 1)
        p = self._context_patches(x)
        p = _rms(self.context_pca.transform(p), 0.10)
        return self.context_dictionary.spatial(p, self.f4)


class _Branch:
    def __init__(self, config, device, variant):
        self.device = device
        self.storage = torch.float16 if device.type == "cuda" else torch.float32
        self.descriptor = _Descriptor(config, device)
        self.weights = (0.265, 0.145, 0.165, 0.18, 0.155, 0.09)
        self.means = {}
        self.coef = {}
        self.variant = variant

    def _offsets(self, n, generator):
        if self.variant % 3 == 0:
            choices = [(1, 1), (1, -1), (1, 0), (0, 1), (2, 0), (0, 2)]
        elif self.variant % 3 == 1:
            choices = [(1, 1), (1, -1), (1, 0), (0, 1)]
        else:
            choices = [(1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)]
        table = torch.tensor(choices, device=self.device, dtype=torch.long)
        ids = torch.randint(len(choices), (n,), device=self.device, generator=generator)
        signs = torch.randint(2, (n, 1), device=self.device, generator=generator) * 2 - 1
        return table.index_select(0, ids) * signs

    def _translate(self, x, offset):
        n, h, w, d = x.shape
        y = torch.arange(h, device=x.device)[None] + offset[:, :1]
        z = torch.arange(w, device=x.device)[None] + offset[:, 1:]
        y = (h - 1) - ((h - 1) - y.abs()).abs()
        z = (w - 1) - ((w - 1) - z.abs()).abs()
        idx = y[:, :, None] * w + z[:, None, :]
        return x.reshape(n, h * w, d).gather(
            1, idx.reshape(n, h * w, 1).expand(-1, -1, d)
        ).reshape(n, h, w, d)

    def _train_views(self, x, offsets):
        views = [x]
        if self.translations >= 2:
            views.append(self._translate(x, offsets))
        if self.translations >= 3:
            views.append(self._translate(x, -offsets))
        x = torch.stack(views, 1)
        return torch.stack((x, x.flip(3)), 2).flatten(0, 2)

    def _aggregate(self, z, n, spatial=False):
        z = z.reshape(n, self.translations, 2, -1)
        if self.translations == 3:
            z = z[:, 0] * 0.50 + (z[:, 1] + z[:, 2]) * 0.25
        elif self.translations == 2:
            z = z[:, 0] * 0.62 + z[:, 1] * 0.38
        else:
            z = z[:, 0]
        return z if spatial else z.mean(1)

    def _build_cache(self, images, generator):
        n = len(images)
        offsets = self._offsets(n, generator)
        step = max(1, 48 // (2 * self.translations)) if images.is_cuda else 4
        cache = {}
        for i in range(0, n, step):
            x = images[i:i + step].float() * (1.0 / 255.0)
            count = len(x)
            views = self._train_views(x, offsets[i:i + count])
            s, p2, b, p3, c = self.descriptor.maps(views)
            s = self._aggregate(s, count, True)
            f = self._aggregate(self.descriptor.group(1, p2), count)
            if i == 0:
                cache[0] = torch.empty(
                    (n, 2, s.shape[-1]), device=self.device, dtype=self.storage
                )
                cache[1] = torch.empty(
                    (n, f.shape[-1]), device=self.device, dtype=self.storage
                )
                for idx, m in ((2, b), (3, p3), (4, c)):
                    cache[idx] = torch.empty(
                        (n, 2 * self.translations, *m.shape[1:]),
                        device=self.device, dtype=self.storage
                    )
            cache[0][i:i + count].copy_(s)
            cache[1][i:i + count].copy_(f)
            for idx, m in ((2, b), (3, p3), (4, c)):
                cache[idx][i:i + count].copy_(
                    m.reshape(count, 2 * self.translations, *m.shape[1:])
                )
            del s, p2, b, p3, c, f, views, m
        return cache

    def _center(self, f, idx, fit_mean):
        if fit_mean:
            if idx == 0:
                self.means[idx] = f.mean((0, 1), dtype=torch.float32)
            else:
                self.means[idx] = f.mean(0, dtype=torch.float32)
        mean = self.means[idx]
        for i in range(0, len(f), 384):
            t = f[i:i + 384]
            t.copy_(_normalize(t.float() - mean))
        return f

    def _features(self, idx, source, fit_mean):
        n = len(source)
        step = max(8, 192 // (2 * self.translations)) if source.is_cuda else 8
        features = None
        for i in range(0, n, step):
            part = source[i:i + step]
            z = self.descriptor.group(idx, part.flatten(0, 1).float())
            z = self._aggregate(z, len(part))
            if features is None:
                features = torch.empty(
                    (n, z.shape[-1]), device=self.device, dtype=self.storage
                )
            features[i:i + len(part)].copy_(z)
        return self._center(features, idx, fit_mean)

    def _spatial_matrix(self, x, train):
        n, m = len(x), len(train)
        k = _mm(x.flatten(0, 1), train.flatten(0, 1).T)
        k = _spatial_kernel(k)
        return k.reshape(n, 2, m, 2).mean((1, 3))

    def _add_spatial(self, gram, f):
        n = len(f)
        step = 512 if f.is_cuda else 128
        self.spatial_scale = torch.empty(n, device=self.device)
        for i in range(0, n, 2048):
            x = f[i:i + 2048].float()
            cross = (x[:, 0] * x[:, 1]).sum(-1)
            self.spatial_scale[i:i + len(x)] = torch.rsqrt(
                0.5 + 0.5 * _spatial_kernel(cross) + 1e-6
            )
        for i in range(0, n, step):
            x = f[i:i + step]
            k = self._spatial_matrix(x, f)
            k.mul_(self.spatial_scale[i:i + len(x), None])
            k.mul_(self.spatial_scale[None])
            gram[i:i + len(x)].add_(k, alpha=self.weights[0])

    def _add_linear(self, gram, f, idx):
        n = len(f)
        step = 2048 if f.is_cuda else 256
        for i in range(0, n, step):
            end = min(n, i + step)
            k = _mm(f[i:end], f[:end].T)
            gram[i:end, :end].add_(k, alpha=self.weights[idx])
            if i:
                gram[:i, i:end].add_(k[:, :i].T, alpha=self.weights[idx])
            del k

    def _project(self, f, alpha, idx):
        d = f.shape[1]
        y = (alpha * self.weights[idx]).to(self.storage)
        coef = torch.empty((d, alpha.shape[1]), device=self.device, dtype=self.storage)
        for i in range(0, d, 8192):
            coef[i:i + 8192].copy_(_mm(f[:, i:i + 8192].T, y))
        self.coef[idx] = coef

    def _solve(self, gram, targets, ridge):
        gram.diagonal().add_(ridge)
        if gram.is_cuda:
            torch.cuda.empty_cache()
        chol, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            del chol
            gram.diagonal().add_(0.32)
            chol = torch.linalg.cholesky(gram)
        return torch.cholesky_solve(targets, chol)

    def fit(self, images, targets, sample, generator, ridge):
        self.descriptor.fit(sample, generator)
        n = len(images)
        self.translations = 1
        if images.is_cuda:
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            available = free - reserve
            fixed = 8 * n * n + 2 * n * (69000 + 24000) + 1800000000
            per_translation = 4 * n * (10240 + 6144 + 3840)
            if available >= fixed + 3 * per_translation:
                self.translations = 3
            elif available >= fixed + 2 * per_translation:
                self.translations = 2
        cache = self._build_cache(images, generator)
        self.train_spatial = self._center(cache.pop(0), 0, True)
        self._center(cache[1], 1, True)
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        self._add_spatial(gram, self.train_spatial)
        self._add_linear(gram, cache[1], 1)
        for idx in (2, 3, 4, 5):
            f = self._features(idx, cache[min(idx, 4)], True)
            self._add_linear(gram, f, idx)
            del f
        alpha = self._solve(gram, targets, ridge)
        del gram
        self.spatial_alpha = (
            alpha * self.spatial_scale[:, None] * self.weights[0]
        ).contiguous()
        del self.spatial_scale
        self._project(cache.pop(1), alpha, 1)
        for idx in (2, 3, 4, 5):
            key = min(idx, 4)
            f = self._features(idx, cache[key], False)
            if idx != 4:
                del cache[key]
            self._project(f, alpha, idx)
            del f
        del cache, alpha
        return self

    def scores(self, x, view_weights):
        n, v = x.shape[:2]
        x = torch.stack((x, x.flip(3)), 2).flatten(0, 2)
        maps = self.descriptor.maps(x)
        s = maps[0].reshape(n, v, 2, -1)
        s = (s * view_weights[None, :, None, None]).sum(1)
        s = _normalize(s - self.means[0])
        cross = (s[:, 0] * s[:, 1]).sum(-1)
        scale = torch.rsqrt(0.5 + 0.5 * _spatial_kernel(cross) + 1e-6)
        k = self._spatial_matrix(s.to(self.storage), self.train_spatial)
        result = (k @ self.spatial_alpha) * scale[:, None]
        for idx in (1, 2, 3, 4, 5):
            z = self.descriptor.group(idx, maps[min(idx, 4)])
            z = z.reshape(n, v, 2, -1).mean(2)
            z = (z * view_weights[None, :, None]).sum(1)
            z = _normalize(z - self.means[idx]).to(self.storage)
            result = result + _mm(z, self.coef[idx])
        return result


class Classifier:
    def __init__(self):
        self.branches = []
        self.graph = None
        self.graph_input = None
        self.graph_output = None

    def _test_views(self, x):
        h, w = x.shape[1:3]
        padded = torch.cat((x[:, 1:2], x, x[:, -2:-1]), 1)
        padded = torch.cat((padded[:, :, 1:2], padded, padded[:, :, -2:-1]), 2)
        return torch.stack((
            x,
            padded[:, :h, 1:w + 1],
            padded[:, 2:h + 2, 1:w + 1],
            padded[:, 1:h + 1, :w],
            padded[:, 1:h + 1, 2:w + 2],
            padded[:, :h, :w],
            padded[:, :h, 2:w + 2],
            padded[:, 2:h + 2, :w],
            padded[:, 2:h + 2, 2:w + 2]
        ), 1)

    def _predict_tensor(self, x):
        x = x.float() * (1.0 / 255.0)
        views = self._test_views(x) if self.use_translations else x[:, None]
        result = None
        for branch in self.branches:
            scores = branch.scores(views, self.view_weights)
            result = scores if result is None else result + scores
        return result.argmax(1)

    def _capture(self):
        if self.device.type != "cuda":
            return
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
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)
        if len(self.classes) == 1:
            return self
        n = len(inverse)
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
            (3, 5, 3, 3, 0.75, 0.275, 0.090),
            (0, 7, 3, 2, 0.77, 0.315, 0.080),
            (2, 0, 3, 3, 0.65, 0.245, 0.125),
            (0, 4, 2, 3, 0.82, 0.260, 0.075),
            (3, 3, 4, 2, 0.70, 0.295, 0.105),
        ]
        if self.device.type == "cpu":
            configs = configs[:1]
        self.use_translations = self.device.type == "cuda"
        weights = [0.36, 0.105, 0.105, 0.105, 0.105, 0.055, 0.055, 0.055, 0.055]
        if not self.use_translations:
            weights = [1.0]
        self.view_weights = torch.tensor(weights, device=self.device, dtype=torch.float32)
        durations = []
        for variant, config in enumerate(configs):
            elapsed = time.perf_counter() - started
            if durations:
                estimate = max(max(durations) * 1.30, 1.55 * np.mean(durations))
                if elapsed + estimate + 90.0 >= 4150.0:
                    break
            before = time.perf_counter()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            order = torch.randperm(n, device=self.device, generator=generator)
            sample = images.index_select(0, order[:min(2048, n)]).float() / 255.0
            sample = torch.cat((sample, sample.flip(2)), 0)
            permutation = torch.randperm(
                len(sample), device=self.device, generator=generator
            )
            sample = sample.index_select(0, permutation)
            branch = _Branch(config, self.device, variant)
            ridge = 0.105 if variant % 2 == 0 else 0.145
            branch.fit(images, targets, sample, generator, ridge)
            del sample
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
        for start in range(0, len(X), 8):
            batch = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 8]),
                device=self.device, dtype=torch.uint8
            )
            predictions.append(self._predict_tensor(batch).cpu().numpy())
        return self.classes[np.concatenate(predictions)]
