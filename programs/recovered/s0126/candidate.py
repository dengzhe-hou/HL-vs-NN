import math
import time
import numpy as np
import torch


def _unit(x, eps=1e-7):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True).clamp_min_(eps))


def _sample_rows(x, count, generator):
    x = x.reshape(-1, x.shape[-1])
    if len(x) <= count:
        return x.float()
    idx = torch.randint(len(x), (count,), device=x.device, generator=generator)
    return x.index_select(0, idx).float()


class _PCA:
    def __init__(self, x, dims, regularization, exponent=0.5):
        x = x.float()
        n, d = x.shape
        self.mean = x.mean(0)

        if n * d > 75000000:
            cov = torch.zeros((d, d), device=x.device, dtype=torch.float32)
            for part in x.split(8192):
                z = part - self.mean
                cov.addmm_(z.T, z)
            cov.div_(n)
        else:
            z = x - self.mean
            cov = (z.T @ z) / n
            del z

        values, vectors = torch.linalg.eigh(cov)
        dims = min(dims, d)
        values = values[-dims:].flip(0).clamp_min_(0)
        vectors = vectors[:, -dims:].flip(1)
        floor = regularization * values.mean().clamp_min(1e-9)
        scale = (values + floor).clamp_min_(1e-10).pow_(-exponent)
        self.matrix = (vectors * scale).contiguous()
        self.offset = -(self.mean @ self.matrix)

    def __call__(self, x):
        return x.float() @ self.matrix + self.offset


def _centroids(x, count, iterations, generator):
    n, d = x.shape
    device = x.device
    idx = torch.randperm(n, device=device, generator=generator)[:count]
    centers = _unit(x.index_select(0, idx))
    data = x.half()

    for iteration in range(iterations):
        sums = torch.zeros((count, d), device=device)
        counts = torch.zeros(count, device=device)
        centers_t = centers.half().T.contiguous()

        if iteration < 3:
            order = torch.randint(
                n, (min(n, max(32768, count * 40)),),
                device=device, generator=generator
            )
        else:
            order = torch.randperm(n, device=device, generator=generator)

        for indices in order.split(12288):
            part = data.index_select(0, indices)
            assignment = (part @ centers_t).argmax(1)
            sums.index_add_(0, assignment, part.float())
            counts.index_add_(
                0, assignment, torch.ones_like(assignment, dtype=torch.float32)
            )

        replacements = x.index_select(
            0, torch.randint(n, (count,), device=device, generator=generator)
        )
        centers = _unit(torch.where((counts > 0)[:, None], sums, replacements))

    return centers


class _FisherDictionary:
    def __init__(self, x, words, coarse, first_dims, second_dims,
                 generator, iterations, sharpness, fisher_weight=0.65):
        x = _unit(x.float())
        self.words = words
        self.coarse = coarse
        self.first_dims = min(first_dims, x.shape[-1])
        self.second_dims = min(second_dims, self.first_dims)
        self.moment_dims = self.first_dims + self.second_dims
        self.dim = words + coarse * self.moment_dims
        self.fisher_weight = fisher_weight

        centers = _centroids(x, words, iterations, generator)
        coarse_centers = _centroids(x, coarse, iterations + 2, generator)
        self.centers = centers.half().T.contiguous()
        self.coarse_centers = coarse_centers.half().T.contiguous()

        probe = _sample_rows(x, 16384, generator)
        scores = (probe.half() @ self.centers).float()
        top = scores.topk(min(16, words), dim=1).values
        gap = (top[:, 0] - top[:, -1]).median().clamp_min(0.025)
        self.temperature = float((sharpness / gap).clamp(5.0, 110.0).item())
        del scores, top

        scores = (probe.half() @ self.coarse_centers).float()
        top = scores.topk(min(5, coarse), dim=1).values
        gap = (top[:, 0] - top[:, -1]).median().clamp_min(0.025)
        self.coarse_temperature = float((2.65 / gap).clamp(4.0, 85.0).item())
        del scores, top, probe

        d = self.first_dims
        counts = torch.zeros(coarse, device=x.device)
        sums = torch.zeros((coarse, d), device=x.device)
        squares = torch.zeros_like(sums)
        hist_counts = torch.zeros(words, device=x.device)

        for part in x.split(8192):
            p = part.half()
            q = torch.softmax(
                (p @ self.coarse_centers).float() * self.coarse_temperature,
                dim=-1
            )
            z = part[:, :d]
            counts += q.sum(0)
            sums.addmm_(q.T, z)
            squares.addmm_(q.T, z.square())
            h = torch.softmax(
                (p @ self.centers).float() * self.temperature, dim=-1
            )
            hist_counts += h.sum(0)
            del h, q

        counts.clamp_min_(1.0)
        self.mean = sums / counts[:, None]
        variance = squares / counts[:, None] - self.mean.square()
        global_var = x[:, :d].var(0, unbiased=False).clamp_min_(1e-6)
        variance = 0.90 * variance.clamp_min_(0) + 0.10 * global_var
        self.inv_std = variance.clamp_min_(1e-7).rsqrt_()
        self.prior_scale = (counts.mean() / counts).clamp_(0.15, 8.0).sqrt_()
        self.hist_scale = (
            hist_counts.mean() / hist_counts.clamp_min_(1.0)
        ).clamp_(0.1, 10.0).pow_(0.20)

        if self.second_dims:
            s = self.second_dims
            self.second_mu = self.mean[:, :s].contiguous()
            self.second_mu2 = self.second_mu.square()
            self.second_inv2 = self.inv_std[:, :s].square()

    def pool(self, x, pool):
        b, n, d = x.shape
        p = pool.shape[0]
        flat = x.reshape(-1, d).half()

        logits = flat @ self.centers
        hist = torch.softmax(logits.mul_(self.temperature), dim=-1)
        del logits
        hist = torch.matmul(pool, hist.view(b, n, self.words)).float()
        hist = (hist * self.hist_scale).clamp_min_(0).sqrt_()
        hist = _unit(hist)

        logits = flat @ self.coarse_centers
        q = torch.softmax(logits.mul_(self.coarse_temperature), dim=-1)
        del logits

        z = flat[:, :self.first_dims]
        if self.second_dims:
            z = torch.cat((z, z[:, :self.second_dims].square()), dim=1)

        weighted = (q.unsqueeze(-1) * z.unsqueeze(1)).reshape(b, n, -1)
        moments = torch.matmul(pool, weighted).float().view(
            b, p, self.coarse, self.moment_dims
        )
        del weighted, z

        mass = torch.matmul(pool, q.view(b, n, self.coarse)).float().unsqueeze(-1)
        m1 = moments[..., :self.first_dims]
        first = (m1 - mass * self.mean) * self.inv_std

        if self.second_dims:
            s = self.second_dims
            second = moments[..., self.first_dims:]
            second = (
                (second - 2.0 * self.second_mu * m1[..., :s]
                 + mass * self.second_mu2) * self.second_inv2 - mass
            ) * 0.7071067811865476
            fisher = torch.cat((first, second), dim=-1)
        else:
            fisher = first

        fisher = fisher * self.prior_scale[:, None]
        fisher = fisher.reshape(b, p, -1)
        fisher = fisher * torch.rsqrt(fisher.abs() + 1e-5)
        fisher = _unit(fisher)
        return torch.cat((hist, fisher * self.fisher_weight), dim=-1)


def _pool_matrix(source, target, sigma, device):
    source = torch.as_tensor(source, device=device, dtype=torch.float32)
    target = torch.as_tensor(target, device=device, dtype=torch.float32)
    w = torch.exp(-0.5 * ((target[:, None] - source[None, :]) / sigma).square())
    w = w / w.sum(1, keepdim=True)
    return torch.einsum("ai,bj->abij", w, w).reshape(
        len(target) ** 2, len(source) ** 2
    ).half().contiguous()


def _reflect_positions(t, size):
    t = t.remainder(2 * (size - 1))
    return torch.minimum(t, 2 * (size - 1) - t)


def _resample_matrix(scale, offset, flip, device):
    a = torch.arange(32, dtype=torch.float32, device=device)
    t = (a - 15.5) * scale + 15.5 + offset
    if flip:
        t = 31.0 - t
    t = _reflect_positions(t, 32)
    return (1.0 - (t[:, None] - a[None, :]).abs()).clamp_min_(0)


class _Views:
    def __init__(self, device, variant):
        if variant == 0:
            transforms = [
                (1.00, 1.00, 0.00, 0.00, 2.00),
                (0.91, 0.91, -1.15, -1.15, 1.00),
                (0.91, 0.91, 1.15, 1.15, 1.00),
                (0.96, 0.96, -1.50, 1.35, 0.90),
                (0.96, 0.96, 1.50, -1.35, 0.90),
                (0.84, 0.88, 0.00, 0.00, 0.80),
                (1.05, 1.02, 0.00, 0.00, 0.65),
            ]
        elif variant == 1:
            transforms = [
                (1.00, 1.00, 0.00, 0.00, 2.00),
                (0.90, 0.90, -1.20, 1.20, 1.00),
                (0.90, 0.90, 1.20, -1.20, 1.00),
                (1.04, 1.04, -1.10, -1.10, 0.80),
                (1.04, 1.04, 1.10, 1.10, 0.80),
                (0.86, 0.94, 0.00, 0.00, 0.80),
                (0.95, 0.85, 0.00, 0.00, 0.75),
            ]
        elif variant == 2:
            transforms = [
                (1.00, 1.00, 0.00, 0.00, 2.00),
                (0.92, 0.92, -1.40, 0.00, 1.00),
                (0.92, 0.92, 1.40, 0.00, 1.00),
                (0.97, 0.97, 0.00, -1.65, 0.90),
                (0.97, 0.97, 0.00, 1.65, 0.90),
                (0.83, 0.85, 0.00, 0.00, 0.85),
                (1.05, 1.05, 0.00, 0.00, 0.65),
            ]
        else:
            transforms = [
                (1.00, 1.00, 0.00, 0.00, 2.00),
                (0.89, 0.89, -1.30, -1.30, 1.00),
                (0.89, 0.89, 1.30, 1.30, 1.00),
                (0.97, 0.97, -1.30, 1.30, 0.90),
                (0.97, 0.97, 1.30, -1.30, 0.90),
                (0.87, 0.95, 0.00, 0.00, 0.75),
                (0.95, 0.87, 0.00, 0.00, 0.75),
            ]

        ys, xs, weights = [], [], []
        for sy, sx, dy, dx, weight in transforms:
            for flip in (False, True):
                ys.append(_resample_matrix(sy, dy, False, device))
                xs.append(_resample_matrix(sx, dx, flip, device).T)
                weights.append(weight)

        self.count = len(weights)
        self.y = torch.stack(ys).view(1, self.count, 1, 32, 32)
        self.x = torch.stack(xs).view(1, self.count, 1, 32, 32)
        self.weights = torch.tensor(weights, device=device, dtype=torch.float32)
        self.weights /= self.weights.sum()

    def __call__(self, images):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = torch.matmul(self.y, x[:, None])
        x = torch.matmul(x, self.x)
        return x.reshape(-1, 3, 32, 32).contiguous()

    def random(self, images, generator):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        b = len(x)
        indices = torch.randint(
            self.count, (b,), device=x.device, generator=generator
        )
        original = torch.rand((b,), device=x.device, generator=generator) < 0.42
        indices = torch.where(original, indices.remainder(2), indices)
        ymat = self.y[0].index_select(0, indices)
        xmat = self.x[0].index_select(0, indices)
        return torch.matmul(torch.matmul(ymat, x), xmat).contiguous()

    def average(self, x):
        x = x.reshape(-1, self.count, x.shape[-1])
        return (x * self.weights[None, :, None]).sum(1)


class _PatchSource:
    def __init__(self, kind, device):
        self.kind = kind
        self.device = device

        if kind == 0:
            self.size = 5
            self.dims = 64
            self.reg = 0.22
        elif kind == 1:
            self.size = 3
            self.dims = 27
            self.reg = 0.16
        elif kind == 2:
            self.size = 7
            self.dims = 96
            self.reg = 0.26
        else:
            self.size = 3
            self.dims = 96
            self.reg = 0.20

        r = self.size // 2
        self.index = _reflect_positions(
            torch.arange(-r, 32 + r, device=device), 32
        ).long()
        self.grad_index = _reflect_positions(
            torch.arange(-1, 33, device=device), 32
        ).long()
        self.hog_index = _reflect_positions(
            torch.arange(-2, 34, device=device), 32
        ).long()

        angles = torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 8)
        self.orient_x = torch.cos(angles).view(1, 8, 1, 1)
        self.orient_y = torch.sin(angles).view(1, 8, 1, 1)

        a = torch.arange(32, device=device, dtype=torch.float32)
        smoother = torch.exp(-0.5 * ((a[:, None] - a[None, :]) / 0.85).square())
        self.smoother = smoother / smoother.sum(1, keepdim=True)

    def _hog(self, x):
        t = x.index_select(3, self.grad_index)
        dx = t[:, :, :, 2:] - t[:, :, :, :-2]
        t = x.index_select(2, self.grad_index)
        dy = t[:, :, 2:, :] - t[:, :, :-2, :]
        magnitude = dx.square() + dy.square()
        best = magnitude.argmax(1, keepdim=True)
        dx = dx.gather(1, best)
        dy = dy.gather(1, best)
        mag = (dx.square() + dy.square() + 1e-8).sqrt_()
        projection = (dx * self.orient_x + dy * self.orient_y).abs_()
        bins = (projection - 0.86 * mag).clamp_min_(0)
        bins = bins / (bins.sum(1, keepdim=True) + 1e-7) * mag
        bins = torch.matmul(self.smoother, bins)
        bins = torch.matmul(bins, self.smoother.T)
        bins = (bins + 1e-5).sqrt_()

        rgb = torch.matmul(self.smoother, x)
        rgb = torch.matmul(rgb, self.smoother.T)
        t = torch.cat((bins, rgb * 0.65), dim=1)
        t = t.index_select(2, self.hog_index).index_select(3, self.hog_index)
        t = t.unfold(2, 5, 1).unfold(3, 5, 1)[..., ::2, ::2]
        t = t.permute(0, 2, 3, 1, 4, 5).reshape(x.shape[0], 1024, 11, 9)

        h = t[:, :, :8].reshape(x.shape[0], 1024, 72)
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 0.003)

        c = t[:, :, 8:]
        c = c - 0.8 * c.mean(-1, keepdim=True) - 0.065
        c = c * torch.rsqrt(c.square().mean((-1, -2), keepdim=True) + 0.003)
        return torch.cat((h, c.flatten(2) * 0.65), dim=-1)

    def __call__(self, x):
        if self.kind == 3:
            return self._hog(x)

        k = self.size
        t = x.index_select(2, self.index).index_select(3, self.index)
        t = t.unfold(2, k, 1).unfold(3, k, 1)
        t = t.permute(0, 2, 3, 1, 4, 5).reshape(x.shape[0], 1024, 3, k * k)

        channel_mean = t.mean(-1, keepdim=True)
        centered = t - channel_mean

        if self.kind == 1:
            color = channel_mean - channel_mean.mean(-2, keepdim=True)
            centered = centered + 0.22 * color + 0.035 * (channel_mean - 0.5)
            eps = 0.00065
        elif self.kind == 2:
            centered = centered + 0.075 * (channel_mean - 0.5)
            eps = 0.0015
        else:
            centered = centered + 0.12 * (channel_mean - 0.5)
            eps = 0.001

        norm = torch.rsqrt(centered.square().mean((-1, -2), keepdim=True) + eps)
        return (centered * norm).flatten(2)


def _neighborhood(x, side, gap):
    b, n, d = x.shape
    x = x.reshape(b, side, side, d)
    result = torch.cat(
        (
            x[:, :-gap, :-gap],
            x[:, :-gap, gap:],
            x[:, gap:, :-gap],
            x[:, gap:, gap:],
        ),
        dim=-1
    )
    return result.reshape(b, (side - gap) ** 2, 4 * d)


def _kernel_transform(k, quadratic, cubic):
    return k * (1.0 + k * (quadratic + cubic * k))


class _Branch:
    def __init__(self, variant, device, generator, deep=True):
        self.variant = variant
        self.device = device
        self.generator = generator
        self.deep = deep
        self.views = _Views(device, variant)
        self.source = _PatchSource(variant, device)

        self.gap1 = 1 if variant == 1 else 2
        self.gap2 = 3
        self.gap3 = 2 if variant in (1, 3) else 3

        coords = torch.arange(32, device=device, dtype=torch.float32)
        cells1 = torch.arange(16, device=device, dtype=torch.float32) * 2 + 0.5
        mid1 = (cells1[:-self.gap1] + cells1[self.gap1:]) * 0.5
        cells2 = torch.linspace(4.5, 26.5, 12, device=device)
        mid2 = (cells2[:-self.gap2] + cells2[self.gap2:]) * 0.5
        cells3 = torch.linspace(7.5, 23.5, 8, device=device)
        mid3 = (cells3[:-self.gap3] + cells3[self.gap3:]) * 0.5

        s1 = (1.35, 1.15, 1.60, 1.35)[variant]
        s2 = (2.30, 2.05, 2.65, 2.35)[variant]
        s3 = (2.70, 2.35, 3.00, 2.55)[variant]

        self.pool1 = torch.cat(
            (
                _pool_matrix(coords, cells1, s1, device),
                _pool_matrix(coords, [3.5, 11.5, 19.5, 27.5], 4.3, device),
            )
        )
        self.pool2 = torch.cat(
            (
                _pool_matrix(mid1, cells2, s2, device),
                _pool_matrix(mid1, [5.0, 15.5, 26.0], 5.3, device),
            )
        )

        if deep:
            self.pool3 = torch.cat(
                (
                    _pool_matrix(mid2, cells3, s3, device),
                    _pool_matrix(mid2, [8.0, 23.0], 6.5, device),
                )
            )
            self.pool4 = _pool_matrix(mid3, [9.0, 22.0], 6.0, device)
        else:
            self.pool3 = _pool_matrix(mid2, [8.0, 23.0], 6.5, device)

        self.means = []
        self.train_features = []
        self.feature_dims = [16 * 768, 9 * 3584, 4 * 4608]
        self.level_weights = (0.17, 0.39, 0.44)
        self.kernel_params = [(0.48, 0.11), (0.40, 0.09), (0.34, 0.075)]

        if deep:
            self.feature_dims.append(4 * 4096)
            self.level_weights = (0.145, 0.335, 0.315, 0.205)
            self.kernel_params.append((0.29, 0.065))

        self.branch_weight = (1.04, 1.00, 0.98, 1.02)[variant]

    def _local1(self, x):
        return _unit(self.pca1(self.source(x)))

    def _local2(self, cells):
        x = self.cell_pca1(cells)
        x = _neighborhood(x, 16, self.gap1)
        return _unit(self.pca2(x))

    def _local3(self, cells):
        x = self.cell_pca2(cells)
        x = _neighborhood(x, 12, self.gap2)
        return _unit(self.pca3(x))

    def _local4(self, cells, skip):
        x = self.cell_pca3(cells)
        x = torch.cat((x, skip.float() * self.skip_scale), dim=-1)
        x = _neighborhood(x, 8, self.gap3)
        return _unit(self.pca4(x))

    def _fit_cell_transform(self, cells, side, gap, cell_dims, patch_dims):
        sample = _sample_rows(cells, 65536, self.generator)
        cell_pca = _PCA(sample, cell_dims, 0.45, 0.32)
        del sample

        patches = []
        for part in cells.split(48):
            z = cell_pca(part)
            z = _neighborhood(z, side, gap)
            patches.append(z.half())

        patches = torch.cat(patches)
        sample = _sample_rows(patches, 160000, self.generator)
        del patches

        pca = _PCA(sample, patch_dims, 0.35, 0.42)
        transformed = _unit(pca(sample))
        return cell_pca, pca, transformed

    def _fit_last_transform(self, cells, skips):
        sample = _sample_rows(cells, 49152, self.generator)
        self.cell_pca3 = _PCA(sample, 224, 0.50, 0.30)
        projected = self.cell_pca3(sample[:16384])
        scale_a = projected.square().sum(-1).mean().sqrt()
        scale_b = skips[:256].float().square().sum(-1).mean().sqrt()
        self.skip_scale = float(
            (0.45 * scale_a / scale_b.clamp_min(1e-7)).item()
        )
        del sample, projected

        patches = []
        for i in range(0, len(cells), 48):
            z = self.cell_pca3(cells[i:i + 48])
            skip = skips[i:i + 48].float() * self.skip_scale
            z = torch.cat((z, skip), dim=-1)
            z = _neighborhood(z, 8, self.gap3)
            patches.append(z.half())

        patches = torch.cat(patches)
        sample = _sample_rows(patches, 140000, self.generator)
        del patches
        self.pca4 = _PCA(sample, 384, 0.42, 0.39)
        return _unit(self.pca4(sample))

    def _sample_images(self, images, count):
        n = len(images)
        idx = torch.randperm(n, device=self.device, generator=self.generator)[:count]
        return images.index_select(0, idx)

    def fit_dictionary(self, images):
        sample = self._sample_images(images, 2304)
        raw = []

        for part in sample[:768].split(32):
            x = self.views.random(part, self.generator)
            local = self.source(x)
            raw.append(
                _sample_rows(local, min(12288, len(part) * 1024), self.generator)
            )

        raw = torch.cat(raw)
        self.pca1 = _PCA(raw, self.source.dims, self.source.reg, 0.5)
        descriptors = _unit(self.pca1(raw))
        del raw

        self.fisher1 = _FisherDictionary(
            descriptors, 512, 16, 8, 8, self.generator, 13, 4.0, 0.65
        )
        del descriptors

        cells = torch.empty(
            (len(sample), 256, 768), device=self.device, dtype=torch.float16
        )

        for i in range(0, len(sample), 32):
            part = sample[i:i + 32]
            x = self.views.random(part, self.generator)
            local = self._local1(x)
            h = self.fisher1.pool(local, self.pool1[:256])
            cells[i:i + len(part)].copy_(h)
            del x, local, h

        self.cell_pca1, self.pca2, descriptors = self._fit_cell_transform(
            cells, 16, self.gap1, 160, 288
        )
        self.fisher2 = _FisherDictionary(
            descriptors, 1536, 64, 24, 8, self.generator, 12, 4.15, 0.65
        )
        del descriptors

        next_cells = torch.empty(
            (len(sample), 144, 3584), device=self.device, dtype=torch.float16
        )
        for i in range(0, len(cells), 32):
            part = cells[i:i + 32]
            local = self._local2(part)
            h = self.fisher2.pool(local, self.pool2[:144])
            next_cells[i:i + len(part)].copy_(h)
            del local, h, part

        del cells
        self.cell_pca2, self.pca3, descriptors = self._fit_cell_transform(
            next_cells, 12, self.gap2, 224, 352
        )
        self.fisher3 = _FisherDictionary(
            descriptors, 2560, 64, 24, 8, self.generator, 12, 4.35, 0.68
        )
        del descriptors

        if self.deep:
            cells3 = torch.empty(
                (len(sample), 64, 4608), device=self.device, dtype=torch.float16
            )
            skips = torch.empty(
                (len(sample), 64, 128), device=self.device, dtype=torch.float16
            )
            for i in range(0, len(next_cells), 32):
                part = next_cells[i:i + 32]
                local = self._local3(part)
                h = self.fisher3.pool(local, self.pool3[:64])
                cells3[i:i + len(part)].copy_(h)
                skips[i:i + len(part)].copy_(
                    torch.matmul(self.pool3[:64], local[..., :128].half())
                )
                del local, h, part

            del next_cells
            descriptors = self._fit_last_transform(cells3, skips)
            del cells3, skips
            self.fisher4 = _FisherDictionary(
                descriptors, 2048, 64, 24, 8, self.generator, 12, 4.25, 0.72
            )
            del descriptors
        else:
            del next_cells

    def encode(self, images):
        x = self.views(images)
        local = self._local1(x)
        del x

        a = self.fisher1.pool(local, self.pool1)
        del local
        f1 = self.views.average(_unit(a[:, 256:].flatten(1)))
        local = self._local2(a[:, :256])
        del a

        a = self.fisher2.pool(local, self.pool2)
        del local
        f2 = self.views.average(_unit(a[:, 144:].flatten(1)))
        local = self._local3(a[:, :144])
        del a

        a = self.fisher3.pool(local, self.pool3)

        if not self.deep:
            f3 = self.views.average(_unit(a.flatten(1)))
            return f1, f2, f3

        f3 = self.views.average(_unit(a[:, 64:].flatten(1)))
        skip = torch.matmul(self.pool3[:64], local[..., :128].half())
        del local

        local = self._local4(a[:, :64], skip)
        del a, skip

        a = self.fisher4.pool(local, self.pool4)
        f4 = self.views.average(_unit(a.flatten(1)))
        return f1, f2, f3, f4

    def build_features(self, images, batch_size):
        n = len(images)
        features = [
            torch.empty((n, d), device=self.device, dtype=torch.float16)
            for d in self.feature_dims
        ]

        for start in range(0, n, batch_size):
            encoded = self.encode(images[start:start + batch_size])
            for dest, value in zip(features, encoded):
                dest[start:start + len(value)].copy_(value)
            del encoded

        for f in features:
            mean = torch.zeros(f.shape[1], device=self.device)
            for chunk in f.split(1024):
                mean += chunk.float().sum(0)
            mean /= n
            self.means.append(mean)

            for chunk in f.split(1024):
                chunk.copy_(_unit(chunk.float() - mean))

        self.train_features = features

    def accumulate_kernel(self, gram, tile=2048):
        n = gram.shape[0]
        for f, level_weight, params in zip(
            self.train_features, self.level_weights, self.kernel_params
        ):
            total_weight = self.branch_weight * level_weight
            for i in range(0, n, tile):
                end = min(i + tile, n)
                a = f[i:end]

                for j in range(0, end, 8192):
                    right = min(j + 8192, end)
                    b = f[j:right]
                    k = torch.mm(a, b.T, out_dtype=torch.float32)
                    k = _kernel_transform(k, params[0], params[1])
                    gram[i:end, j:right].add_(k, alpha=total_weight)
                    del k

    def query_kernel(self, images):
        encoded = self.encode(images)
        result = None

        for x, mean, f, weight, params in zip(
            encoded, self.means, self.train_features,
            self.level_weights, self.kernel_params
        ):
            x = _unit(x - mean).half()

            if x.shape[0] == 1:
                q = x.expand(8, -1).contiguous()
                k = torch.mm(q, f.T, out_dtype=torch.float32)[:1]
            else:
                k = torch.mm(x, f.T, out_dtype=torch.float32)

            k = _kernel_transform(k, params[0], params[1])
            if result is None:
                result = k * weight
            else:
                result.add_(k, alpha=weight)

        return result


class Classifier:
    def __init__(self):
        self._graph = None
        self.branches = []

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        start_time = time.monotonic()
        torch.set_num_threads(1)

        self._graph = None
        self.branches = []
        self.device = torch.device("cuda:0")
        torch.cuda.set_device(self.device)
        torch.cuda.empty_cache()

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        n = len(images)
        labels = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, labels[:, None], 1.0)
        self.bias = targets.mean(0)
        targets -= self.bias

        free_memory, total_memory = torch.cuda.mem_get_info(self.device)
        gib = 1024 ** 3
        reserve = max(4 * gib, int(total_memory * 0.10))
        usable = free_memory - reserve
        gram_bytes = 4 * n * n
        shallow_bytes = 2 * n * (16 * 768 + 9 * 3584 + 4 * 4608)
        extra_bytes = 2 * n * 4 * 4096
        workspace = int(4.3 * gib)

        max_branches = max(
            1, min(4, int((usable - gram_bytes - workspace) // shallow_bytes))
        )
        num_deep = max(
            0,
            min(
                max_branches,
                int(
                    (usable - gram_bytes - workspace - max_branches * shallow_bytes)
                    // extra_bytes
                )
            )
        )

        batch_size = 6 if total_memory < 55 * gib else 10
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        durations = []
        total_weight = 0.0

        for index, variant in enumerate((0, 1, 3, 2)[:max_branches]):
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start_time

            if durations and elapsed + max(durations) * 1.18 + 180.0 > 4100.0:
                break

            branch_start = time.monotonic()
            branch = _Branch(
                variant, self.device, self.generator, deep=index < num_deep
            )
            branch.fit_dictionary(images)
            torch.cuda.empty_cache()

            branch.build_features(images, batch_size)
            branch.accumulate_kernel(gram)

            total_weight += branch.branch_weight
            self.branches.append(branch)

            torch.cuda.synchronize()
            durations.append(time.monotonic() - branch_start)
            torch.cuda.empty_cache()

        del images, labels
        self.total_weight = total_weight
        gram.div_(total_weight)
        gram.diagonal().add_(0.055)
        torch.cuda.empty_cache()

        factor = gram.T
        info = torch.empty((), device=self.device, dtype=torch.int32)
        torch.linalg.cholesky_ex(
            factor, upper=True, check_errors=False, out=(factor, info)
        )
        if int(info.item()) != 0:
            raise RuntimeError("Kernel matrix Cholesky factorization failed")

        self.alpha = torch.cholesky_solve(
            targets, factor, upper=True
        ).contiguous()
        del gram, factor, targets, info

        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        self._input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self._input)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._output = self._scores(self._input).argmax(1)
            self._graph = graph

        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        return self

    def _scores(self, images):
        scores = None

        for branch in self.branches:
            kernel = branch.query_kernel(images)
            part = kernel @ self.alpha
            if scores is None:
                scores = part * branch.branch_weight
            else:
                scores.add_(part, alpha=branch.branch_weight)

        return scores.div_(self.total_weight).add_(self.bias)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.uint8)
        if X.ndim == 3:
            X = X[None]

        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if n == 1:
            self._input.copy_(torch.from_numpy(np.ascontiguousarray(X)))
            self._graph.replay()
            return self.classes[self._output.cpu().numpy()]

        images = torch.as_tensor(
            np.ascontiguousarray(X), device=self.device, dtype=torch.uint8
        )
        indices = torch.empty(n, device=self.device, dtype=torch.long)

        for i in range(n):
            self._input.copy_(images[i:i + 1])
            self._graph.replay()
            indices[i:i + 1].copy_(self._output)

        return self.classes[indices.cpu().numpy()]
