import math
import time
import numpy as np
import torch


def _normalize(x, eps=1e-8):
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + eps)


def _rms(x, floor=0.025):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + floor)


def _power(x):
    return x * torch.rsqrt(x.abs() + 1e-5)


def _window(x, size):
    if size == 1:
        return x
    h, w = x.shape[1:3]
    left = (size - 1) // 2
    right = size // 2
    if left:
        x = torch.cat((x[:, 1:left + 1].flip(1), x), dim=1)
        x = torch.cat((x[:, :, 1:left + 1].flip(2), x), dim=2)
    if right:
        x = torch.cat((x, x[:, -right - 1:-1].flip(1)), dim=1)
        x = torch.cat((x, x[:, :, -right - 1:-1].flip(2)), dim=2)
    return x.unfold(1, size, 1).unfold(2, size, 1).permute(
        0, 1, 2, 4, 5, 3
    ).reshape(x.shape[0], h, w, -1)


def _blur(x, amount):
    if amount == 0:
        return x
    a = amount
    b = 1.0 - 2.0 * a
    up = torch.cat((x[:, :1], x[:, :-1]), dim=1)
    down = torch.cat((x[:, 1:], x[:, -1:]), dim=1)
    x = x * b + (up + down) * a
    left = torch.cat((x[:, :, :1], x[:, :, :-1]), dim=2)
    right = torch.cat((x[:, :, 1:], x[:, :, -1:]), dim=2)
    return x * b + (left + right) * a


def _down(x, amount):
    n, h, w, d = x.shape
    x = x.reshape(n, h // 2, 2, w // 2, 2, d).mean((2, 4))
    return _blur(x, amount)


def _regions(h, grids, device, width=0.58):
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
                (v[:, None, :, None] * v[None, :, None, :]).reshape(grid * grid, h * h)
            )
    return torch.cat(result, dim=0)


def _subset(x, limit, generator):
    if x.shape[0] <= limit:
        return x
    idx = torch.randperm(x.shape[0], device=x.device, generator=generator)[:limit]
    return x.index_select(0, idx)


def _mixed_mm(a, b):
    if a.is_cuda and a.dtype == torch.float16:
        return torch.mm(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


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
        if d <= 1200 or k + 80 >= min(n, d):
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
            r = min(k + 80, n, d)
            q = torch.randn(
                d, r, generator=generator, device=x.device, dtype=torch.float32
            )
            for _ in range(4):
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
        scale = scale * torch.rsqrt((vals * scale.square()).mean() + 1e-8)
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
        self.k = min(self.k, n)
        k = self.k
        start = torch.randperm(n, device=x.device, generator=generator)[:k]
        centers = x.index_select(0, start).clone()
        for _ in range(13):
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

        for i in range(5):
            score = x @ centers.T - 0.5 * centers.square().sum(1)
            top = score.topk(min(k, 8), dim=1).values
            gap = (top[:, 0] - top[:, -1]).median().clamp_min(0.05)
            temp = gap * self.softness
            q = torch.softmax(score / temp, dim=1)
            mass = q.sum(0).clamp_min(1e-4)
            if i < 4:
                centers = (q.T @ x) / mass[:, None]

        mean2 = (q.T @ x.square()) / mass[:, None]
        var = (mean2 - centers.square()).clamp_min(0.0)
        pooled = (var * mass[:, None]).sum(0) / mass.sum()
        var = 0.72 * var + 0.28 * pooled[None] + 0.035
        self.centers = centers.contiguous()
        self.var = var
        self.invstd = torch.rsqrt(var)
        self.invvar = var.reciprocal()
        self.prior = mass / mass.sum()
        self.balance = (self.prior * k).clamp_min(0.1).pow(-0.35)
        self.score_matrix = (centers.T / temp).contiguous()
        self.score_bias = -0.5 * centers.square().sum(1) / temp
        self.occupancy = math.sqrt(d) * 0.65
        self.d = d
        return self

    def posterior(self, x):
        return torch.softmax(x @ self.score_matrix + self.score_bias, dim=-1)

    def local(self, x, smoothing):
        n, h, w, d = x.shape
        q = self.posterior(x)
        q = q * self.balance
        z = x.unsqueeze(-2) - self.centers
        z.mul_(self.invstd)
        z.mul_(q.unsqueeze(-1))
        z = z.flatten(-2)
        z = _down(z, smoothing)
        occupancy = _down(q, smoothing) * self.occupancy
        z = torch.cat((z, occupancy), dim=-1)
        return _normalize(_power(z))

    def spatial(self, x, regions):
        n, h, w, d = x.shape
        x = x.reshape(n, h * w, d)
        q = self.posterior(x)
        q = q * self.balance
        r = regions.shape[0]
        weighted = q.transpose(1, 2).unsqueeze(1) * regions[None, :, None, :]
        weighted = weighted.reshape(n, r * self.k, h * w)
        mass = weighted.sum(-1).reshape(n, r, self.k, 1)
        sx = torch.bmm(weighted, x).reshape(n, r, self.k, d)
        first = (sx - mass * self.centers) * self.invstd
        first = first.flatten(2)
        occ = mass.squeeze(-1) * self.occupancy
        first = _normalize(_power(torch.cat((first, occ), dim=-1)))
        global_q = q.transpose(1, 2) / (h * w)
        sx2 = torch.bmm(global_q, x.square())
        second = (
            sx2 - 2.0 * self.centers * sx[:, 0]
            + mass[:, 0] * (self.centers.square() - self.var)
        ) * self.invvar
        second = _normalize(_power(second.flatten(1)))
        first = first.flatten(1)
        return torch.cat((first, second * 0.85), dim=1)


class _Stage:
    def __init__(self, window, dims, k, output, whitening, softness, smoothing):
        self.window = window
        self.input_pca = _PCA(dims, whitening)
        self.dictionary = _FisherDictionary(k, softness)
        self.output_pca = _PCA(output, 0.48)
        self.smoothing = smoothing

    def patches(self, x):
        return _window(x, self.window)

    def transform_input(self, p):
        return _rms(self.input_pca.transform(p), 0.08)

    def transform_output(self, p):
        z = self.dictionary.local(p, self.smoothing)
        return _rms(self.output_pca.transform(z), 0.12)

    def fit(self, x, generator, raw=False):
        n, h, w = x.shape[:3]
        target = 65000
        count = min(n, max(16, math.ceil(target / (h * w))))
        samples = x[:count]
        p = samples if raw else self.patches(samples)
        p = _subset(p.reshape(-1, p.shape[-1]), target, generator)
        self.input_pca.fit(p, generator)
        p = self.transform_input(p)
        self.dictionary.fit(p, generator)
        del p
        count = min(n, max(16, math.ceil(27000 / ((h // 2) * (w // 2)))))
        step = max(4, min(64, 120000000 // (
            h * w * self.dictionary.k * (self.dictionary.d + 1)
        )))
        codes = []
        for start in range(0, count, step):
            part = x[start:start + step]
            p = part if raw else self.patches(part)
            p = self.transform_input(p)
            z = self.dictionary.local(p, self.smoothing)
            codes.append(z.reshape(-1, z.shape[-1]))
        z = torch.cat(codes, dim=0)
        del codes
        self.output_pca.fit(z, generator)
        return self

    def apply(self, x, raw=False):
        p = x if raw else self.patches(x)
        p = self.transform_input(p)
        return p, self.transform_output(p)


class _Descriptor:
    def __init__(self, config, device):
        self.config = config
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
        self.stage1 = None
        if self.kind == 0:
            self.stage1 = _Stage(
                1, min(32, self.size * self.size * 3), 64, 80,
                whitening, softness, smoothing
            )
        self.stage2 = _Stage(w2, 64, 96, 160, 0.66, softness, smoothing)
        self.stage3 = _Stage(w3, 96, 144, 240, 0.60, softness, smoothing)
        self.r1 = _regions(16, (6,), device, 0.56)
        self.r2 = _regions(8, (5,), device, 0.55)
        self.r3 = _regions(4, (4,), device, 0.45)
        self.f2 = _regions(16, (1, 3), device, 0.57)
        self.f3 = _regions(8, (1, 2), device, 0.54)
        self.c2 = _regions(8, (1, 2), device, 0.56)
        self.c3 = _regions(4, (1, 2), device, 0.58)

    def raw(self, x):
        x = x @ self.color
        p = _window(x, self.size)
        p = p.reshape(*p.shape[:-1], self.size * self.size, 3)
        m = p.mean(-2, keepdim=True)
        p = p - m
        norm = torch.rsqrt(p.square().mean((-1, -2), keepdim=True) + 0.0025)
        p = p * norm
        m = m.squeeze(-2)
        m = torch.cat(((m[..., :1] - 0.5) * 1.7, m[..., 1:] * 2.7), dim=-1)
        return torch.cat((p.flatten(-2), m), dim=-1)

    def hog(self, x):
        color = x @ self.color
        if self.kind == 2:
            src = _blur(x, 0.13)
        else:
            src = x
        dx = torch.cat(
            (src[:, :, 1:2] - src[:, :, :1],
             src[:, :, 2:] - src[:, :, :-2],
             src[:, :, -1:] - src[:, :, -2:-1]), dim=2
        )
        dy = torch.cat(
            (src[:, 1:2] - src[:, :1],
             src[:, 2:] - src[:, :-2],
             src[:, -1:] - src[:, -2:-1]), dim=1
        )
        g2 = dx.square() + dy.square()
        channel = g2.argmax(-1, keepdim=True)
        dx = dx.gather(-1, channel)
        dy = dy.gather(-1, channel)
        mag = torch.sqrt(dx.square() + dy.square() + 1e-8)
        direction = torch.cat((dx, dy), dim=-1) / mag
        bins = (direction @ self.directions).clamp_min_(0)
        bins = bins.pow(14)
        bins = bins / (bins.sum(-1, keepdim=True) + 1e-7)
        bins = bins * mag.pow(0.72)
        unsigned = bins[..., :8] + bins[..., 8:]
        features = [bins, unsigned * 1.35]
        if self.kind == 2:
            lum = color[..., :1]
            p = _window(lum, 3)
            diff = p - lum
            contrast = torch.rsqrt(diff.square().mean(-1, keepdim=True) + 0.001)
            diff = diff * contrast
            features.extend((diff.clamp_min(0) * 0.08, (-diff).clamp_min(0) * 0.08))
        g = torch.cat(features, dim=-1)
        g = _down(g, 0.11 if self.kind == 1 else 0.065)
        energy = _blur(g.square().sum(-1, keepdim=True), 0.22)
        g = g * torch.rsqrt(energy + 0.002)
        g = torch.sqrt(g + 0.0001)
        c = _down(color, 0.08)
        local = _blur(c, 0.23)
        detail = c - local
        c = torch.cat(((c[..., :1] - 0.5) * 0.55, c[..., 1:] * 1.3), dim=-1)
        return torch.cat((g, c, detail * 3.0, energy.sqrt()), dim=-1)

    def first(self, x):
        if self.kind == 0:
            return self.stage1.apply(self.raw(x), raw=True)[1]
        return self.hog(x)

    def _sample_apply(self, x, fn, step=48):
        parts = []
        for start in range(0, len(x), step):
            parts.append(fn(x[start:start + step]))
        return torch.cat(parts, dim=0)

    def fit(self, sample, generator):
        if self.kind == 0:
            raw = self.raw(sample[:min(len(sample), 144)])
            self.stage1.fit(raw, generator, raw=True)
            del raw
        a = self._sample_apply(sample, self.first)
        self.stage2.fit(a, generator)
        b = self._sample_apply(a, lambda t: self.stage2.apply(t)[1])
        del a
        self.stage3.fit(b, generator)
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
            _normalize(s1.flatten(1)),
            _normalize(s2.flatten(1)),
            _normalize(s3.flatten(1))
        ), dim=1)
        return s, p2, b, p3, c

    def covariance(self, x, regions, triangle):
        n, h, w, d = x.shape
        x = x.reshape(n, h * w, d)
        r = regions.shape[0]
        weighted = x[:, None] * torch.sqrt(regions)[None, :, :, None]
        weighted = weighted.reshape(n * r, h * w, d)
        cov = torch.bmm(weighted.transpose(1, 2), weighted)
        cov = cov.flatten(1).index_select(1, triangle)
        cov = _normalize(_power(cov))
        return cov.reshape(n, -1)

    def group(self, idx, x):
        if idx == 1:
            return self.stage2.dictionary.spatial(x, self.f2)
        if idx == 2:
            return self.covariance(x, self.c2, self.tri_b)
        if idx == 3:
            return self.stage3.dictionary.spatial(x, self.f3)
        global_cov = self.covariance(x, self.c3[:1], self.tri_c)
        local_cov = self.covariance(
            x[..., :self.small_c], self.c3[1:], self.tri_small
        )
        return torch.cat((global_cov * 1.45, local_cov), dim=1)


class _Branch:
    def __init__(self, config, device):
        self.device = device
        self.storage = torch.float16 if device.type == "cuda" else torch.float32
        self.descriptor = _Descriptor(config, device)
        self.weights = (0.25, 0.175, 0.19, 0.205, 0.18)
        self.means = {}
        self.coef = {}

    def _views(self, x):
        return torch.stack((x, x.flip(2)), dim=1).flatten(0, 1)

    def _build_cache(self, images):
        n = len(images)
        cache = None
        step = 32 if self.device.type == "cuda" else 8
        for i in range(0, n, step):
            x = images[i:i + step].float() * (1.0 / 255.0)
            count = x.shape[0]
            maps = self.descriptor.maps(self._views(x))
            if cache is None:
                cache = [
                    torch.empty((n, 2, *m.shape[1:]), dtype=self.storage, device=self.device)
                    for m in maps
                ]
            for dest, m in zip(cache, maps):
                dest[i:i + count].copy_(m.reshape(count, 2, *m.shape[1:]))
            del maps
        return cache

    def _make_features(self, idx, cache, fit_mean):
        n = cache.shape[0]
        step = 128 if self.device.type == "cuda" else 12
        features = None
        for i in range(0, n, step):
            x = cache[i:i + step]
            count = len(x)
            if idx == 0:
                z = x.float().mean(1)
            else:
                z = self.descriptor.group(idx, x.flatten(0, 1).float())
                z = z.reshape(count, 2, -1).mean(1)
            if features is None:
                features = torch.empty(
                    (n, z.shape[1]), dtype=self.storage, device=self.device
                )
            features[i:i + count].copy_(z)
        if fit_mean:
            self.means[idx] = features.mean(0, dtype=torch.float32)
        mean = self.means[idx]
        for i in range(0, n, 512):
            z = features[i:i + 512].float() - mean
            features[i:i + 512].copy_(_normalize(z))
        return features

    def _add_gram(self, gram, features, idx):
        n = features.shape[0]
        weight = self.weights[idx]
        step = 2048 if self.device.type == "cuda" else 512
        for i in range(0, n, step):
            k = _mixed_mm(features[i:i + step], features.T)
            if idx == 0:
                k = k * (0.30 + k * (0.47 + 0.23 * k))
            gram[i:i + len(k)].add_(k, alpha=weight)

    def _project(self, features, alpha, idx):
        d = features.shape[1]
        y = (alpha * self.weights[idx]).to(self.storage)
        coef = torch.empty(
            (d, alpha.shape[1]), device=self.device, dtype=torch.float32
        )
        for i in range(0, d, 8192):
            coef[i:i + 8192] = _mixed_mm(features[:, i:i + 8192].T, y)
        self.coef[idx] = coef.to(self.storage)

    def fit(self, images, targets, sample, generator, ridge):
        self.descriptor.fit(sample, generator)
        cache = self._build_cache(images)
        n = len(images)
        gram = torch.zeros((n, n), dtype=torch.float32, device=self.device)
        for idx in (0, 1, 2, 3, 4):
            f = self._make_features(idx, cache[idx], True)
            self._add_gram(gram, f, idx)
            if idx == 0:
                self.train_spatial = f
                cache[0] = None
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
        alpha = torch.cholesky_solve(targets, chol)
        del chol
        self.spatial_alpha = (alpha * self.weights[0]).contiguous()
        for idx in (1, 2, 3, 4):
            f = self._make_features(idx, cache[idx], False)
            cache[idx] = None
            self._project(f, alpha, idx)
            del f
        del cache, alpha
        return self

    def scores(self, x):
        n = x.shape[0]
        maps = self.descriptor.maps(self._views(x))
        s = maps[0].reshape(n, 2, -1).mean(1)
        s = _normalize(s - self.means[0]).to(self.storage)
        k = _mixed_mm(s, self.train_spatial.T)
        k = k * (0.30 + k * (0.47 + 0.23 * k))
        result = k @ self.spatial_alpha
        for idx in (1, 2, 3, 4):
            z = self.descriptor.group(idx, maps[idx])
            z = z.reshape(n, 2, -1).mean(1)
            z = _normalize(z - self.means[idx]).to(self.storage)
            result = result + _mixed_mm(z, self.coef[idx])
        return result


class Classifier:
    def __init__(self):
        self.branches = []
        self.graph = None
        self.graph_input = None
        self.graph_output = None

    def _test_views(self, x):
        h = x.shape[1]
        w = x.shape[2]
        padded = torch.cat((x[:, 1:2], x, x[:, -2:-1]), dim=1)
        padded = torch.cat(
            (padded[:, :, 1:2], padded, padded[:, :, -2:-1]), dim=2
        )
        return torch.stack((
            x,
            padded[:, :h, 1:w + 1],
            padded[:, 2:h + 2, 1:w + 1],
            padded[:, 1:h + 1, :w],
            padded[:, 1:h + 1, 2:w + 2]
        ), dim=1).flatten(0, 1)

    def _predict_tensor(self, x):
        x = x.float() * (1.0 / 255.0)
        n = len(x)
        if self.use_translations:
            views = self._test_views(x)
        else:
            views = x
        result = None
        for branch in self.branches:
            scores = branch.scores(views)
            if self.use_translations:
                scores = scores.reshape(n, 5, -1)
                scores = scores[:, 0] * 0.40 + scores[:, 1:].sum(1) * 0.15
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
        n = len(inverse)
        if len(self.classes) == 1:
            return self
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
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
        self.use_translations = self.device.type == "cuda"
        for config in configs:
            elapsed = time.perf_counter() - started
            if durations and elapsed + 1.38 * max(durations) + 100.0 >= 4100.0:
                break
            before = time.perf_counter()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            order = torch.randperm(n, device=self.device, generator=generator)
            sample = images.index_select(0, order[:min(1536, n)]).float() / 255.0
            sample = torch.cat((sample, sample.flip(2)), dim=0)
            permutation = torch.randperm(
                len(sample), device=self.device, generator=generator
            )
            sample = sample.index_select(0, permutation)
            branch = _Branch(config, self.device)
            branch.fit(images, targets, sample, generator, ridge=0.135)
            del sample
            if self.device.type == "cuda":
                branch.train_spatial = branch.train_spatial.cpu()
                torch.cuda.synchronize()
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
