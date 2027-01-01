import math
import time
import numpy as np
import torch


def _normalize(x, eps=1e-8):
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min_(eps)


def _power(x):
    return x.sign() * x.abs().sqrt_()


def _sample_rows(x, count, generator):
    if x.shape[0] <= count:
        return x
    idx = torch.randperm(x.shape[0], device=x.device, generator=generator)[:count]
    return x.index_select(0, idx)


def _mm32(a, b):
    if a.dtype == torch.float16:
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.mm(a, b)


class _PCA:
    def __init__(self, dims, whitening):
        self.dims = dims
        self.whitening = whitening

    def fit(self, x):
        self.mean = x.mean(0)
        d = x.shape[1]
        cov = torch.zeros((d, d), device=x.device, dtype=torch.float32)
        for part in x.split(8192):
            z = part - self.mean
            cov.addmm_(z.T, z)
        cov.div_(max(1, len(x) - 1))
        values, vectors = torch.linalg.eigh(cov)
        k = min(self.dims, d)
        values = values[-k:].flip(0).clamp_min_(1e-9)
        vectors = vectors[:, -k:].flip(1)
        floor = values[0] * 0.001 + 1e-8
        scale = (values + floor).pow(-self.whitening)
        scale = scale / (values * scale.square()).mean().sqrt().clamp_min(1e-6)
        self.proj = (vectors * scale).contiguous()
        self.offset = (-self.mean @ self.proj).contiguous()
        return self

    def __call__(self, x):
        shape = x.shape[:-1]
        z = torch.addmm(self.offset, x.reshape(-1, x.shape[-1]), self.proj)
        return z.reshape(*shape, -1)


class _DiagonalMixture:
    def __init__(self, components, temperature):
        self.k = components
        self.temperature = temperature

    def _parameters(self):
        self.invstd = self.var.rsqrt()
        self.linear = (self.mu / self.var).T.contiguous()
        self.quadratic = (-0.5 / self.var).T.contiguous()
        self.bias = self.prior.log() - 0.5 * (
            self.mu.square() / self.var + self.var.log()
        ).sum(1)
        self.coeff = torch.cat((self.linear, self.quadratic), 0).contiguous()

    def posterior(self, x, temperature=None):
        t = self.temperature if temperature is None else temperature
        z = torch.cat((x, x.square()), -1)
        shape = z.shape[:-1]
        logits = torch.addmm(self.bias, z.reshape(-1, z.shape[-1]), self.coeff)
        return torch.softmax(logits.div_(t), dim=-1).reshape(*shape, self.k)

    def fit(self, x, generator):
        x = _sample_rows(x, 105000, generator).contiguous()
        n, d = x.shape
        k = min(self.k, n)
        self.k = k
        global_var = x.var(0, unbiased=False).clamp_min_(0.02)
        floor = global_var * 0.055 + 0.002
        candidates = _sample_rows(x, min(n, 24000), generator)
        nc = len(candidates)
        ids = torch.randint(nc, (1,), device=x.device, generator=generator)
        centers = [candidates[ids]]
        distance = torch.full((nc,), float("inf"), device=x.device)
        for _ in range(1, k):
            delta = (candidates - centers[-1]).square().sum(1)
            distance = torch.minimum(distance, delta)
            ids = torch.multinomial(distance + 1e-10, 1, generator=generator)
            centers.append(candidates.index_select(0, ids))
        mu = torch.cat(centers, 0)
        xx = x.square()
        for _ in range(14):
            logits = torch.addmm(-0.5 * mu.square().sum(1), x, mu.T)
            assignment = logits.argmax(1, keepdim=True)
            q = torch.zeros_like(logits).scatter_(1, assignment, 1.0)
            mass = q.sum(0)
            new_mu = (q.T @ x) / mass.clamp_min(1)[:, None]
            mu = torch.where((mass > 0)[:, None], new_mu, mu)
        variance = (q.T @ xx) / mass.clamp_min(1)[:, None] - mu.square()
        self.mu = mu
        self.var = torch.maximum(variance, floor)
        self.prior = (mass + 2) / (n + 2 * k)
        stats = torch.cat((x, xx), 1)
        for iteration in range(18):
            self._parameters()
            temperature = 1.12 if iteration < 4 else 1.0
            q = self.posterior(x, temperature)
            mass = q.sum(0)
            moments = q.T @ stats
            denom = mass.clamp_min(1e-5)[:, None]
            mean = moments[:, :d] / denom
            variance = moments[:, d:] / denom - mean.square()
            shrink = (8.0 / (mass + 8.0))[:, None]
            variance = variance * (1 - shrink) + global_var * shrink
            active = (mass > 1.0)[:, None]
            self.mu = torch.where(active, mean, self.mu)
            self.var = torch.where(active, torch.maximum(variance, floor), self.var)
            self.prior = (mass + 2.0) / (n + 2.0 * k)
        self._parameters()
        self.scale = self.prior.clamp_min(0.1 / k).rsqrt()
        self.mu_inv = self.mu * self.invstd
        self.invvar = self.invstd.square()
        self.second_linear = -2.0 * self.mu * self.invvar
        self.second_const = self.mu.square() * self.invvar - 1.0
        return self


def _spatial_weights(n, cells, device):
    p = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n
    y, x = torch.meshgrid(p, p, indexing="ij")
    x = x.flatten()
    y = y.flatten()
    weights = [torch.ones_like(x)]
    if cells > 1:
        sigma = 0.51 / cells
        for iy in range(cells):
            for ix in range(cells):
                cx = (ix + 0.5) / cells
                cy = (iy + 0.5) / cells
                dist = (x - cx).square() + (y - cy).square()
                weights.append(torch.exp(-dist / (2 * sigma * sigma)))
    w = torch.stack(weights)
    return (w / w.sum(1, keepdim=True)).contiguous()


def _local_weights(n, out_n, sigma, device):
    source = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) * (32 / n)
    target = (torch.arange(out_n, device=device, dtype=torch.float32) + 0.5) * (32 / out_n)
    delta = target[:, None] - source[None, :]
    a = torch.exp(-0.5 * (delta / sigma).square())
    a = a / a.sum(1, keepdim=True)
    return (a[:, None, :, None] * a[None, :, None, :]).reshape(
        out_n * out_n, n * n
    ).contiguous()


class _Fisher:
    def __init__(self, dims, components, whitening, temperature):
        self.pca = _PCA(dims, whitening)
        self.gmm = _DiagonalMixture(components, temperature)

    def fit(self, x, generator):
        self.pca.fit(x)
        z = self.pca(x)
        self.gmm.fit(z, generator)
        return self

    def aggregate(self, x, weights, local=False):
        z = self.pca(x)
        b, p, d = z.shape
        g = self.gmm
        q = g.posterior(z)
        one = torch.ones((b, p, 1), device=z.device, dtype=z.dtype)
        stats = torch.cat((one, z, z.square()), -1)
        if local:
            dtype = weights.dtype
            qs = q.to(dtype).unsqueeze(-1) * stats.to(dtype).unsqueeze(-2)
            pooled = torch.matmul(weights, qs.flatten(2)).float()
            moments = pooled.reshape(b, weights.shape[0], g.k, 1 + 2 * d)
        else:
            r = weights.shape[0]
            qw = q[:, None, :, :] * weights[None, :, :, None]
            qw = qw.permute(0, 1, 3, 2).reshape(b, r * g.k, p)
            moments = torch.bmm(qw, stats).reshape(b, r, g.k, 1 + 2 * d)
        count = moments[..., :1]
        first_moment = moments[..., 1:d + 1]
        second_moment = moments[..., d + 1:]
        first = first_moment * g.invstd - count * g.mu_inv
        second = second_moment * g.invvar
        second.addcmul_(first_moment, g.second_linear)
        second.addcmul_(count, g.second_const)
        occupancy = (count - g.prior[:, None]) * (1.65 if local else 2.0)
        fv = torch.cat((occupancy, first, second * 0.62), -1)
        fv.mul_(g.scale[:, None])
        fv = _power(fv.flatten(2))
        return _normalize(fv)


def _sampling_matrix(grid, cells, step, sigma, device, raw):
    center = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) * (32 / grid) - 0.5
    offsets = (torch.arange(cells, device=device, dtype=torch.float32) - (cells - 1) / 2) * step
    locations = (center[:, None] + offsets[None, :]).flatten()
    pos = torch.arange(32, device=device, dtype=torch.float32)
    if raw:
        locations = 31.0 - (locations.remainder(62.0) - 31.0).abs()
        w = (1.0 - (locations[:, None] - pos[None, :]).abs()).clamp_min_(0)
    else:
        delta = locations[:, None] - pos[None, :]
        w = torch.softmax(-0.5 * (delta / sigma).square(), dim=1)
    return (w / w.sum(1, keepdim=True).clamp_min_(1e-8)).contiguous()


def _separable_sample(field, w, grid, cells):
    b, channels = field.shape[:2]
    a = torch.matmul(field, w.T)
    a = torch.matmul(w, a)
    return a.reshape(b, channels, grid, cells, grid, cells).permute(
        0, 2, 4, 3, 5, 1
    ).reshape(b, grid * grid, cells * cells, channels)


def _opponent(rgb):
    r, g, b = rgb.unbind(1)
    return torch.stack((
        0.299 * r + 0.587 * g + 0.114 * b,
        0.70710678 * (r - g),
        0.40824829 * (r + g - 2.0 * b),
    ), dim=1)


def _gradient_field(rgb, color):
    dx = torch.cat((
        rgb[:, :, :, 1:2] - rgb[:, :, :, :1],
        0.5 * (rgb[:, :, :, 2:] - rgb[:, :, :, :-2]),
        rgb[:, :, :, -1:] - rgb[:, :, :, -2:-1],
    ), dim=3)
    dy = torch.cat((
        rgb[:, :, 1:2, :] - rgb[:, :, :1, :],
        0.5 * (rgb[:, :, 2:, :] - rgb[:, :, :-2, :]),
        rgb[:, :, -1:, :] - rgb[:, :, -2:-1, :],
    ), dim=2)
    energy = dx.square() + dy.square()
    idx = energy.argmax(1, keepdim=True)
    gx = dx.gather(1, idx)
    gy = dy.gather(1, idx)
    magnitude = (gx.square() + gy.square()).sqrt_()
    angle = torch.atan2(gy, gx).mul_(8.0 / math.pi).add_(16.0)
    lower = angle.floor()
    fraction = angle - lower
    lower = lower.long().remainder_(16)
    hist = torch.zeros(
        (rgb.shape[0], 16, 32, 32), device=rgb.device, dtype=rgb.dtype
    )
    hist.scatter_add_(1, lower, magnitude * (1.0 - fraction))
    hist.scatter_add_(1, (lower + 1).remainder_(16), magnitude * fraction)
    return torch.cat((hist, color), 1)


class _Descriptor:
    def __init__(self, kind, size, device):
        self.kind = kind
        self.size = size
        self.grid = 32 if kind == "raw" else 16
        self.cells = int(size) if kind == "raw" else 4
        step = 1.0 if kind == "raw" else float(size)
        sigma = 1.0 if kind == "raw" else max(0.68, 0.56 * step)
        self.w = _sampling_matrix(
            self.grid, self.cells, step, sigma, device, kind == "raw"
        )
        self.color_center = torch.tensor(
            [0.48, 0.0, 0.0], device=device, dtype=torch.float32
        )
        self.color_scale = torch.tensor(
            [0.90, 1.65, 1.65], device=device, dtype=torch.float32
        )

    def __call__(self, rgb):
        color = _opponent(rgb)
        if self.kind == "raw":
            patch = _separable_sample(color, self.w, self.grid, self.cells)
            mean = patch.mean(2, keepdim=True)
            centered = patch - mean
            scale = (
                centered.square().sum((2, 3), keepdim=True)
                + 0.032 ** 2 * self.cells ** 2
            ).rsqrt()
            contrast = (centered * scale).flatten(2)
            absolute = (mean.squeeze(2) - self.color_center) * self.color_scale
            return torch.cat((contrast, absolute * 1.10), -1)
        field = _gradient_field(rgb, color)
        patch = _separable_sample(field, self.w, self.grid, self.cells)
        signed = patch[..., :16]
        unsigned = signed[..., :8] + signed[..., 8:]
        luminance = unsigned.sum(-1, keepdim=True)
        strength = luminance.mean(2)
        unsigned = unsigned.flatten(2)
        signed = signed.flatten(2)
        u_norm = (unsigned.square().sum(-1, keepdim=True) + 0.00025).sqrt()
        s_norm = (signed.square().sum(-1, keepdim=True) + 0.00025).sqrt()
        unsigned = torch.minimum(unsigned, u_norm * 0.25)
        signed = torch.minimum(signed, s_norm * 0.23)
        unsigned = (unsigned / (unsigned.sum(-1, keepdim=True) + 0.035)).sqrt_()
        signed = (signed / (signed.sum(-1, keepdim=True) + 0.035)).sqrt_()
        colors = patch[..., 16:]
        mean = colors.mean(2, keepdim=True)
        centered = colors - mean
        scale = (centered.square().sum((2, 3), keepdim=True) + 0.025).rsqrt()
        contrast = (centered * scale).flatten(2)
        absolute = (mean.squeeze(2) - self.color_center) * self.color_scale
        return torch.cat((
            unsigned,
            signed * 0.68,
            contrast * 0.72,
            absolute * 1.20,
            torch.log1p(strength * 16.0) * 0.16,
        ), -1)


class _Branch:
    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        kind, size, dims, components, spatial, lower = config
        self.desc = _Descriptor(kind, size, device)
        self.stacked = lower is not None
        self.spatial = spatial
        if self.stacked:
            low_dims, low_k, sigma, spacing = lower
            self.low = _Fisher(low_dims, low_k, 0.36, 1.30)
            self.local_w = _local_weights(
                self.desc.grid, 16, sigma, device
            ).to(self.dtype)
            self.local_pca = _PCA(80, 0.30)
            pos = torch.arange(16, device=device)
            yy, xx = torch.meshgrid(pos, pos, indexing="ij")
            indices = []
            for dy in (-spacing, 0, spacing):
                for dx in (-spacing, 0, spacing):
                    iy = (yy + dy).clamp(0, 15)
                    ix = (xx + dx).clamp(0, 15)
                    indices.append((iy * 16 + ix).flatten())
            self.indices = torch.stack(indices, 1).flatten()
            self.neighborhood_scale = torch.tensor(
                [0.80, 1.0, 0.80, 1.0, 1.28, 1.0, 0.80, 1.0, 0.80],
                device=device,
            ).reshape(1, 1, 9, 1)
            grid = 16
        else:
            grid = self.desc.grid
        self.fisher = _Fisher(
            dims, components, 0.34 if self.stacked else 0.36,
            1.60 if self.stacked else 1.45
        )
        self.pool = _spatial_weights(grid, spatial, device)
        regions = self.pool.shape[0]
        self.region_scale = torch.ones((1, regions, 1), device=device)
        self.region_scale[:, 0] = math.sqrt(max(1, regions - 1) * 0.52)
        self.batch = 20 if self.stacked else 48
        if device.type == "cpu":
            self.batch = 8

    def _local(self, rgb):
        x = self.desc(rgb)
        return self.low.aggregate(x, self.local_w, local=True)

    def _neighborhood(self, local):
        v = self.local_pca(local)
        v = _normalize(v)
        b = v.shape[0]
        patches = v.index_select(1, self.indices).reshape(b, 256, 9, -1)
        return (patches * self.neighborhood_scale).flatten(2)

    def _features(self, rgb):
        if self.stacked:
            return self._neighborhood(self._local(rgb))
        return self.desc(rgb)

    def _sample(self, images, fn, per_image, generator, batch):
        result = None
        cursor = 0
        for rgb in images.split(batch):
            x = fn(rgb)
            b, n, d = x.shape
            k = min(per_image, n)
            random_values = torch.rand(
                (b, n), device=x.device, generator=generator
            )
            index = random_values.topk(k, dim=1, sorted=False).indices
            subset = x.gather(1, index[..., None].expand(-1, -1, d))
            if result is None:
                result = torch.empty(
                    (len(images) * k, d), device=x.device, dtype=torch.float32
                )
            result[cursor:cursor + b * k].copy_(subset.reshape(-1, d))
            cursor += b * k
        return result

    def fit_codebook(self, images, generator):
        if self.stacked:
            base = self._sample(images, self.desc, 100, generator, 32)
            self.low.fit(base, generator)
            del base
            local = self._sample(
                images[:min(len(images), 768)], self._local, 48, generator, 24
            )
            self.local_pca.fit(local)
            del local
            high = self._sample(images, self._features, 88, generator, 24)
        else:
            high = self._sample(images, self.desc, 100, generator, 40)
        self.fisher.fit(high, generator)
        del high
        self.dimension = (
            self.pool.shape[0] * self.fisher.gmm.k *
            (2 * self.fisher.pca.proj.shape[1] + 1)
        )
        return self

    def encode_views(self, rgb):
        x = self._features(rgb)
        fv = self.fisher.aggregate(x, self.pool)
        fv.mul_(self.region_scale)
        return _normalize(fv.flatten(1))

    def encode(self, images, zoom):
        b = images.shape[0]
        enlarged = torch.matmul(zoom, torch.matmul(images, zoom.T))
        views = torch.cat((
            images, images.flip(3), enlarged, enlarged.flip(3)
        ), 0)
        if self.stacked:
            encoded = torch.cat(
                [self.encode_views(v) for v in views.split(40)], 0
            )
        else:
            encoded = self.encode_views(views)
        encoded = encoded.reshape(4, b, -1)
        a = encoded[0] + encoded[1]
        c = encoded[2] + encoded[3]
        return _normalize(a + 0.72 * c)

    def make_bank(self, images, zoom):
        n = len(images)
        bank = torch.empty(
            (n, self.dimension), device=self.device, dtype=self.dtype
        )
        total = torch.zeros(
            (self.dimension,), device=self.device, dtype=torch.float32
        )
        for start in range(0, n, self.batch):
            rgb = images[start:start + self.batch].float().mul_(1.0 / 255.0)
            z = self.encode(rgb, zoom)
            total.add_(z.sum(0))
            bank[start:start + len(rgb)].copy_(z)
        self.mean = total.div_(n)
        for part in bank.split(512):
            part.copy_(_normalize(part.float() - self.mean))
        self.bank = bank
        return self

    def transform(self, images, zoom):
        return _normalize(self.encode(images, zoom) - self.mean).to(self.dtype)


def _zoom_matrix(device):
    p = torch.arange(32, device=device, dtype=torch.float32)
    target = (p - 15.5) * 0.875 + 15.5
    return (1 - (target[:, None] - p[None, :]).abs()).clamp_min_(0).contiguous()


def _blocked_solve(a, y, block=4096):
    n = a.shape[0]
    rhs = y.clone()
    for i in range(0, n, block):
        j = min(i + block, n)
        diagonal = a[i:j, i:j]
        lower = torch.linalg.cholesky(diagonal)
        diagonal.copy_(lower)
        current = torch.linalg.solve_triangular(
            lower, rhs[i:j], upper=False
        )
        rhs[i:j].copy_(current)
        if j < n:
            panel = torch.linalg.solve_triangular(
                lower, a[j:, i:j].T, upper=False
            ).T.contiguous()
            a[j:, i:j].copy_(panel)
            rhs[j:].addmm_(panel, current, alpha=-1.0)
            for r in range(j, n, block):
                s = min(n, r + block)
                a[r:s, j:].addmm_(
                    panel[r - j:s - j], panel.T, alpha=-1.0
                )
            del panel
        del lower, current
    for i in range(((n - 1) // block) * block, -1, -block):
        j = min(n, i + block)
        if j < n:
            rhs[i:j].addmm_(a[j:, i:j].T, rhs[j:], alpha=-1.0)
        solution = torch.linalg.solve_triangular(
            a[i:j, i:j].T, rhs[i:j], upper=True
        )
        rhs[i:j].copy_(solution)
    return rhs


def _kernel_transform(x, quadratic, cubic):
    if cubic != 0.0:
        return x * (1.0 + x * (quadratic + cubic * x))
    if quadratic != 0.0:
        return x + quadratic * x.square()
    return x


class Classifier:
    def __init__(self):
        self.branches = []

    def _configs(self):
        return [
            ("sift", 2.0, 36, 96, 2, None),
            ("sift", 3.4, 36, 96, 2, None),
            ("raw", 5, 40, 80, 2, (16, 32, 1.45, 1)),
            ("sift", 1.65, 40, 80, 2, (22, 40, 1.90, 2)),
            ("sift", 5.2, 36, 96, 2, None),
            ("raw", 7, 24, 64, 3, None),
            ("raw", 9, 40, 80, 2, (20, 40, 2.45, 2)),
            ("sift", 3.0, 40, 80, 2, (24, 40, 2.65, 3)),
        ]

    def _target(self, labels):
        y = torch.zeros(
            (len(labels), len(self.classes)),
            device=self.device, dtype=torch.float32
        )
        y.scatter_(1, labels[:, None], 1.0)
        return y

    def _validation(self, labels, generator):
        n = len(labels)
        m = len(self.branches)
        default = torch.ones(m, device=self.device) / m
        if n < 1500:
            return default, (0.40, 0.08, 0.12)
        nt = min(12000, int(n * 0.72))
        nv = min(4000, n - nt)
        order = torch.randperm(n, device=self.device, generator=generator)[:nt + nv]
        train_idx = order[:nt]
        val_idx = order[nt:]
        yt = self._target(labels[train_idx])
        prior = yt.mean(0)
        yt.sub_(prior)
        yv = self._target(labels[val_idx]) - prior
        predictions = []
        for branch in self.branches:
            train = branch.bank.index_select(0, train_idx)
            valid = branch.bank.index_select(0, val_idx)
            gram = _mm32(train, train.T)
            gram.diagonal().add_(0.28)
            lower = torch.linalg.cholesky(gram)
            alpha = torch.cholesky_solve(yt, lower)
            cross = _mm32(valid, train.T)
            pred = cross @ alpha
            predictions.append(pred)
            del train, valid, gram, lower, alpha, cross
        scores = torch.stack(predictions).flatten(1)
        del predictions
        covariance = scores @ scores.T
        correlation = scores @ yv.flatten()
        ridge = covariance.diagonal().mean() * 0.16
        covariance.diagonal().add_(ridge)
        learned = torch.linalg.solve(covariance, correlation).clamp_min_(0.0)
        learned = learned / learned.sum().clamp_min(1e-8)
        weights = 0.52 * default + 0.48 * learned
        weights = weights / weights.sum()
        del scores, covariance, correlation
        gram = torch.zeros((nt, nt), device=self.device)
        cross = torch.zeros((nv, nt), device=self.device)
        for branch, weight in zip(self.branches, weights.tolist()):
            train = branch.bank.index_select(0, train_idx)
            valid = branch.bank.index_select(0, val_idx)
            gram.add_(_mm32(train, train.T), alpha=weight)
            cross.add_(_mm32(valid, train.T), alpha=weight)
            del train, valid
        candidates = (
            (0.0, 0.0, 0.045),
            (0.0, 0.0, 0.25),
            (0.15, 0.0, 0.045),
            (0.35, 0.05, 0.05),
            (0.65, 0.12, 0.075),
            (1.00, 0.25, 0.10),
            (0.35, 0.05, 0.32),
            (1.60, 0.50, 0.12),
        )
        best_accuracy = -1
        best_loss = float("inf")
        best = candidates[3]
        truth = labels[val_idx]
        for quadratic, cubic, ridge_value in candidates:
            k = _kernel_transform(gram, quadratic, cubic)
            if k is gram:
                k = gram.clone()
            k.diagonal().add_(ridge_value)
            lower = torch.linalg.cholesky(k)
            alpha = torch.cholesky_solve(yt, lower)
            pred = _kernel_transform(cross, quadratic, cubic) @ alpha
            pred.add_(prior)
            accuracy = (pred.argmax(1) == truth).sum().item()
            loss = (pred - (yv + prior)).square().mean().item()
            if accuracy > best_accuracy or (
                accuracy == best_accuracy and loss < best_loss
            ):
                best_accuracy = accuracy
                best_loss = loss
                best = (quadratic, cubic, ridge_value)
            del k, lower, alpha, pred
        return weights, best

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.branches = []
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded)
        self.constant = len(self.classes) == 1
        if self.constant:
            return self
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        ).permute(0, 3, 1, 2).contiguous()
        labels = torch.as_tensor(
            encoded, device=self.device, dtype=torch.long
        )
        self.zoom = _zoom_matrix(self.device)
        sample_idx = torch.randperm(
            n, device=self.device, generator=generator
        )[:min(n, 1024)]
        sample = images.index_select(0, sample_idx).float().mul_(1.0 / 255.0)
        if len(sample) >= 4:
            cut = len(sample) // 2
            sample[cut:] = sample[cut:].flip(3)
        configs = self._configs()
        if self.device.type == "cpu":
            configs = configs[:2]
        if n < 1000:
            configs = configs[:3]
        histories = []
        for config in configs:
            elapsed = time.monotonic() - started
            if histories and elapsed + max(histories) * 1.35 > 3600:
                break
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info()
                reserve = max(4 * 1024 ** 3, int(total * 0.10))
                _, _, dims, k, spatial, _ = config
                bank_bytes = n * (1 + spatial ** 2) * k * (2 * dims + 1) * 2
                gram_bytes = n * n * 4
                workspace = 3 * 1024 ** 3
                if self.branches and free - bank_bytes - gram_bytes - workspace < reserve:
                    break
            branch_started = time.monotonic()
            branch = _Branch(config, self.device)
            branch.fit_codebook(sample, generator)
            branch.make_bank(images, self.zoom)
            self.branches.append(branch)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            histories.append(time.monotonic() - branch_started)
        del images, sample
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        if time.monotonic() - started < 3650:
            weights, parameters = self._validation(labels, generator)
        else:
            weights = torch.ones(
                len(self.branches), device=self.device
            ) / len(self.branches)
            parameters = (0.35, 0.05, 0.08)
        self.weights = weights.tolist()
        self.quadratic, self.cubic, self.ridge = parameters
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        block = 3072 if self.device.type == "cuda" else 512
        for branch, weight in zip(self.branches, self.weights):
            bank = branch.bank
            for i in range(0, n, block):
                j = min(i + block, n)
                product = _mm32(bank[i:j], bank.T)
                gram[i:j].add_(product, alpha=weight)
                del product
        if self.quadratic or self.cubic:
            for row in gram.split(2048):
                row.copy_(_kernel_transform(row, self.quadratic, self.cubic))
        gram.diagonal().add_(self.ridge)
        y = self._target(labels)
        self.prior = y.mean(0)
        y.sub_(self.prior)
        self.alpha = _blocked_solve(gram, y)
        del gram, y
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        return self

    def _scores(self, images):
        b = len(images)
        if b == 1:
            similarities = torch.zeros(
                self.alpha.shape[0], device=self.device, dtype=torch.float32
            )
            for branch, weight in zip(self.branches, self.weights):
                descriptor = branch.transform(images, self.zoom)
                score = torch.mv(branch.bank, descriptor[0])
                similarities.add_(score.float(), alpha=weight)
            kernel = _kernel_transform(
                similarities, self.quadratic, self.cubic
            )
            return (kernel @ self.alpha + self.prior).unsqueeze(0)
        similarities = torch.zeros(
            (b, self.alpha.shape[0]), device=self.device, dtype=torch.float32
        )
        for branch, weight in zip(self.branches, self.weights):
            descriptor = branch.transform(images, self.zoom)
            similarities.add_(
                _mm32(descriptor, branch.bank.T), alpha=weight
            )
        kernel = _kernel_transform(similarities, self.quadratic, self.cubic)
        return kernel @ self.alpha + self.prior

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None]
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(len(x), self.classes[0], dtype=self.classes.dtype)
        predictions = []
        for start in range(0, len(x), 24):
            images = torch.as_tensor(
                np.ascontiguousarray(x[start:start + 24]),
                device=self.device, dtype=torch.uint8
            ).permute(0, 3, 1, 2).contiguous().float().mul_(1.0 / 255.0)
            predictions.append(self._scores(images).argmax(1))
        index = torch.cat(predictions).cpu().numpy()
        return self.classes[index]
