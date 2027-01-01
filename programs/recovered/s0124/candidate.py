import math
import time
import numpy as np
import torch


def _unit(x, eps=1e-8):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True).clamp_min_(eps))


def _sample_rows(x, count, generator):
    x = x.reshape(-1, x.shape[-1])
    if len(x) <= count:
        return x.float()
    indices = torch.randint(
        len(x), (count,), generator=generator, device=x.device
    )
    return x.index_select(0, indices).float()


def _reflect(t, size):
    t = t.remainder(2 * (size - 1))
    return torch.minimum(t, 2 * (size - 1) - t)


class _PCA:
    def __init__(self, x, dims, regularization, exponent=0.5):
        x = x.float()
        self.mean = x.mean(0)
        d = x.shape[1]
        covariance = torch.zeros((d, d), device=x.device, dtype=torch.float32)
        for part in x.split(8192):
            centered = part - self.mean
            covariance.addmm_(centered.T, centered)
        covariance.div_(len(x))
        covariance = (covariance + covariance.T) * 0.5
        values, vectors = torch.linalg.eigh(covariance)
        dims = min(dims, d)
        values = values[-dims:].flip(0).clamp_min_(0)
        vectors = vectors[:, -dims:].flip(1)
        floor = regularization * values.mean().clamp_min_(1e-9)
        scale = (values + floor).clamp_min_(1e-10).pow_(-exponent)
        self.matrix = (vectors * scale).contiguous()
        self.offset = -(self.mean @ self.matrix)

    def __call__(self, x):
        return x.float() @ self.matrix + self.offset


def _centroids(x, count, iterations, generator):
    n, d = x.shape
    device = x.device
    indices = torch.randint(n, (count,), device=device, generator=generator)
    centers = _unit(x.index_select(0, indices))
    data = x.half()
    for iteration in range(iterations):
        sums = torch.zeros((count, d), device=device)
        counts = torch.zeros(count, device=device)
        centers_t = centers.half().T.contiguous()
        if iteration < 3:
            order = torch.randint(
                n, (min(n, max(49152, count * 32)),),
                device=device, generator=generator
            )
        else:
            order = torch.randperm(n, device=device, generator=generator)
        for indices in order.split(8192):
            p = data.index_select(0, indices)
            assignment = (p @ centers_t).argmax(1)
            sums.index_add_(0, assignment, p.float())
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
                 generator, iterations, sharpness, residual_weight):
        x = _unit(x.float())
        self.words = words
        self.coarse = coarse
        self.first_dims = min(first_dims, x.shape[-1])
        self.second_dims = min(second_dims, self.first_dims)
        self.moment_dims = self.first_dims + self.second_dims
        self.dim = words + coarse * self.moment_dims
        self.residual_weight = residual_weight

        centers = _centroids(x, words, iterations, generator)
        coarse_centers = _centroids(x, coarse, iterations + 3, generator)
        self.centers = centers.half().T.contiguous()
        self.coarse_centers = coarse_centers.half().T.contiguous()

        probe = x[:min(12288, len(x))].half()
        scores = probe @ self.centers
        top = scores.topk(min(16, words), dim=1).values.float()
        gap = (top[:, 0] - top[:, -1]).median().clamp_min_(0.02)
        self.temperature = float((sharpness / gap).clamp_(5.0, 135.0).item())
        del scores, top

        scores = probe @ self.coarse_centers
        top = scores.topk(min(6, coarse), dim=1).values.float()
        gap = (top[:, 0] - top[:, -1]).median().clamp_min_(0.02)
        self.coarse_temperature = float(
            (2.85 / gap).clamp_(4.0, 105.0).item()
        )
        del scores, top, probe

        d = self.first_dims
        counts = torch.zeros(coarse, device=x.device)
        sums = torch.zeros((coarse, d), device=x.device)
        squares = torch.zeros_like(sums)
        hist_counts = torch.zeros(words, device=x.device)

        for part in x.split(4096):
            ph = part.half()
            q = torch.softmax(
                (ph @ self.coarse_centers).float() * self.coarse_temperature,
                dim=-1
            )
            z = part[:, :d]
            counts += q.sum(0)
            sums.addmm_(q.T, z)
            squares.addmm_(q.T, z.square())
            h = torch.softmax(
                (ph @ self.centers).float() * self.temperature, dim=-1
            )
            hist_counts += h.sum(0)

        counts.clamp_min_(1.0)
        self.mean = sums / counts[:, None]
        variance = squares / counts[:, None] - self.mean.square()
        global_var = x[:, :d].var(0, unbiased=False).clamp_min_(1e-7)
        variance = 0.90 * variance.clamp_min_(0) + 0.10 * global_var
        self.inv_std = variance.clamp_min_(1e-7).rsqrt_()
        self.prior_scale = (counts.mean() / counts).clamp_(0.18, 7.0).sqrt_()
        self.hist_scale = (
            hist_counts.mean() / hist_counts.clamp_min_(1.0)
        ).clamp_(0.12, 9.0).pow_(0.22)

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

        q = torch.softmax(
            (flat @ self.coarse_centers).mul_(self.coarse_temperature),
            dim=-1
        )
        z = flat[:, :self.first_dims]
        if self.second_dims:
            z = torch.cat((z, z[:, :self.second_dims].square()), dim=1)
        weighted = (q.unsqueeze(-1) * z.unsqueeze(1)).reshape(b, n, -1)
        moments = torch.matmul(pool, weighted).float().view(
            b, p, self.coarse, self.moment_dims
        )
        del weighted, z
        mass = torch.matmul(
            pool, q.view(b, n, self.coarse)
        ).float().unsqueeze(-1)

        m1 = moments[..., :self.first_dims]
        first = (m1 - mass * self.mean) * self.inv_std
        if self.second_dims:
            s = self.second_dims
            mu = self.mean[:, :s]
            inv = self.inv_std[:, :s]
            second = moments[..., self.first_dims:]
            second = (
                (second - 2.0 * mu * m1[..., :s] + mass * mu.square())
                * inv.square() - mass
            ) * 0.7071067811865476
            fisher = torch.cat((first, second), dim=-1)
        else:
            fisher = first

        fisher = fisher * self.prior_scale[:, None]
        fisher = fisher.reshape(b, p, -1)
        fisher = fisher * torch.rsqrt(fisher.abs() + 1e-5)
        fisher = _unit(fisher)
        return torch.cat((hist, fisher * self.residual_weight), dim=-1)


def _pool_matrix(source, target, sigma, device):
    source = torch.as_tensor(source, device=device, dtype=torch.float32)
    target = torch.as_tensor(target, device=device, dtype=torch.float32)
    w = torch.exp(-0.5 * ((target[:, None] - source[None, :]) / sigma).square())
    w = w / w.sum(1, keepdim=True)
    return torch.einsum("ai,bj->abij", w, w).reshape(
        len(target) ** 2, len(source) ** 2
    ).half().contiguous()


def _resample_matrix(scale, offset, flip, device):
    a = torch.arange(32, device=device, dtype=torch.float32)
    t = (a - 15.5) * scale + 15.5 + offset
    if flip:
        t = 31.0 - t
    t = _reflect(t, 32)
    return (1.0 - (t[:, None] - a[None, :]).abs()).clamp_min_(0)


class _Views:
    def __init__(self, device, variant):
        if variant == 0:
            transforms = [
                (1.00, 0.0, 0.0, 2.0),
                (0.91, -1.15, -1.15, 1.0),
                (0.91, 1.15, 1.15, 1.0),
                (0.96, -1.50, 1.35, 0.95),
                (0.96, 1.50, -1.35, 0.95),
                (0.84, 0.0, 0.0, 0.80),
            ]
        elif variant == 1:
            transforms = [
                (1.00, 0.0, 0.0, 2.0),
                (0.90, -1.20, 1.20, 1.0),
                (0.90, 1.20, -1.20, 1.0),
                (1.00, -1.0, -1.0, 0.90),
                (1.00, 1.0, 1.0, 0.90),
                (0.85, 0.0, 0.0, 0.85),
            ]
        elif variant == 2:
            transforms = [
                (1.00, 0.0, 0.0, 2.0),
                (0.92, -1.35, -1.35, 1.0),
                (0.92, 1.35, 1.35, 1.0),
                (1.04, -1.15, 1.15, 0.80),
                (1.04, 1.15, -1.15, 0.80),
                (0.86, 0.0, 0.0, 0.90),
            ]
        else:
            transforms = [
                (1.00, 0.0, 0.0, 2.0),
                (0.91, -1.20, 1.20, 1.0),
                (0.91, 1.20, -1.20, 1.0),
                (0.97, -1.50, -1.50, 0.90),
                (0.97, 1.50, 1.50, 0.90),
                (0.84, 0.0, 0.0, 0.80),
            ]

        ys, xs, weights = [], [], []
        for scale, dy, dx, weight in transforms:
            for flip in (False, True):
                ys.append(_resample_matrix(scale, dy, False, device))
                xs.append(_resample_matrix(scale, dx, flip, device).T)
                weights.append(weight)
        self.count = len(weights)
        self.y = torch.stack(ys).view(1, self.count, 1, 32, 32)
        self.x = torch.stack(xs).view(1, self.count, 1, 32, 32)
        self.weights = torch.tensor(weights, dtype=torch.float32, device=device)
        self.weights /= self.weights.sum()

    def __call__(self, images):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = torch.matmul(self.y, x[:, None])
        x = torch.matmul(x, self.x)
        return x.reshape(-1, 3, 32, 32).contiguous()

    def random(self, images, generator):
        b = len(images)
        indices = torch.randint(
            self.count, (b,), generator=generator, device=images.device
        )
        original = torch.rand(
            (b,), generator=generator, device=images.device
        ) < 0.40
        indices = torch.where(original, indices.remainder(2), indices)
        y = self.y[0].index_select(0, indices)
        x = self.x[0].index_select(0, indices)
        z = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        return torch.matmul(torch.matmul(y, z), x).contiguous()

    def average(self, x):
        x = x.reshape(-1, self.count, x.shape[-1])
        return (x * self.weights[None, :, None]).sum(1)


class _PatchSource:
    def __init__(self, kind, device):
        self.kind = kind
        self.device = device
        self.size = (5, 3, 7, 3)[kind]
        self.dims = (72, 27, 112, 96)[kind]
        self.reg = (0.20, 0.15, 0.24, 0.19)[kind]
        r = self.size // 2
        self.index = _reflect(
            torch.arange(-r, 32 + r, device=device), 32
        ).long()
        self.grad_index = _reflect(
            torch.arange(-1, 33, device=device), 32
        ).long()
        self.hog_index = _reflect(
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
        bins = (projection - 0.875 * mag).clamp_min_(0)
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
        c = c - 0.80 * c.mean(-1, keepdim=True) - 0.065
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
            centered = centered + 0.23 * color + 0.035 * (channel_mean - 0.5)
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


def _quantize(x):
    scale = x.abs().amax(1, keepdim=True).clamp_min_(1e-8) / 127.0
    q = (x / scale).round_().clamp_(-127, 127).to(torch.int8)
    norm = torch.rsqrt(q.float().square().sum(1).clamp_min_(1.0))
    return q.contiguous(), norm


class _Branch:
    def __init__(self, variant, device, generator):
        self.variant = variant
        self.device = device
        self.generator = generator
        self.views = _Views(device, variant)
        self.source = _PatchSource(variant, device)
        self.gap1 = (2, 1, 2, 2)[variant]
        self.gap2 = (3, 2, 2, 3)[variant]
        self.gap3 = (3, 3, 3, 2)[variant]

        coords = torch.arange(32, device=device, dtype=torch.float32)
        cells1 = torch.arange(16, device=device, dtype=torch.float32) * 2 + 0.5
        mid1 = (cells1[:-self.gap1] + cells1[self.gap1:]) * 0.5
        cells2 = torch.linspace(4.5, 26.5, 12, device=device)
        mid2 = (cells2[:-self.gap2] + cells2[self.gap2:]) * 0.5
        cells3 = torch.linspace(7.5, 23.5, 8, device=device)
        mid3 = (cells3[:-self.gap3] + cells3[self.gap3:]) * 0.5

        s1 = (1.35, 1.12, 1.55, 1.30)[variant]
        s2 = (2.25, 2.00, 2.55, 2.30)[variant]
        s3 = (2.85, 2.65, 3.05, 2.85)[variant]
        self.pool1 = torch.cat((
            _pool_matrix(coords, cells1, s1, device),
            _pool_matrix(coords, [3.5, 11.5, 19.5, 27.5], 4.30, device),
        ))
        self.pool2 = torch.cat((
            _pool_matrix(mid1, cells2, s2, device),
            _pool_matrix(mid1, [5.0, 15.5, 26.0], 5.25, device),
        ))
        self.pool3 = torch.cat((
            _pool_matrix(mid2, cells3, s3, device),
            _pool_matrix(mid2, [6.5, 15.5, 24.5], 5.75, device),
        ))
        self.pool4 = _pool_matrix(mid3, [9.0, 22.0], 6.5, device)

        self.feature_dims = [16 * 896, 9 * 4096, 9 * 5120, 4 * 6144]
        self.level_weights = (
            (0.135, 0.350, 0.335, 0.180),
            (0.125, 0.345, 0.340, 0.190),
            (0.145, 0.355, 0.325, 0.175),
            (0.120, 0.345, 0.340, 0.195),
        )[variant]
        self.branch_weight = (1.05, 1.00, 0.93, 1.02)[variant]
        self.means = []
        self.train_features = []
        self.train_scales = []

    def _local1(self, x):
        return _unit(self.pca1(self.source(x)))

    def _local2(self, cells):
        x = self.cell_pca1(cells)
        return _unit(self.pca2(_neighborhood(x, 16, self.gap1)))

    def _local3(self, cells):
        x = self.cell_pca2(cells)
        return _unit(self.pca3(_neighborhood(x, 12, self.gap2)))

    def _local4(self, cells):
        x = self.cell_pca3(cells)
        return _unit(self.pca4(_neighborhood(x, 8, self.gap3)))

    def _fit_cell_transform(self, cells, side, gap, cell_dims, patch_dims,
                            sample_count, cell_reg, patch_reg):
        sample = _sample_rows(cells, 49152, self.generator)
        cell_pca = _PCA(sample, cell_dims, cell_reg, 0.32)
        del sample

        n = len(cells)
        positions = (side - gap) ** 2
        total = min(sample_count, n * positions)
        indices = torch.randint(
            n * positions, (total,), device=self.device, generator=self.generator
        )
        image_indices = torch.div(indices, positions, rounding_mode="floor")
        positions_idx = indices.remainder(positions)
        row = torch.div(positions_idx, side - gap, rounding_mode="floor")
        col = positions_idx.remainder(side - gap)
        base = row * side + col
        offsets = torch.tensor(
            [0, gap, side * gap, side * gap + gap],
            device=self.device, dtype=torch.long
        )

        reduced = torch.empty(
            (n, side * side, cell_dims), device=self.device, dtype=torch.float16
        )
        for start in range(0, n, 32):
            part = cells[start:start + 32]
            reduced[start:start + len(part)].copy_(cell_pca(part))
        sample = reduced[
            image_indices[:, None], base[:, None] + offsets[None, :]
        ].reshape(total, 4 * cell_dims).float()
        del reduced, indices, image_indices, positions_idx, base, row, col

        pca = _PCA(sample, patch_dims, patch_reg, 0.42)
        transformed = _unit(pca(sample))
        return cell_pca, pca, transformed

    def _sample_images(self, images, count):
        indices = torch.randperm(
            len(images), device=self.device, generator=self.generator
        )[:count]
        return images.index_select(0, indices)

    def fit_dictionary(self, images):
        sample = self._sample_images(images, 1792)
        raw = []
        for part in sample[:640].split(32):
            x = self.views.random(part, self.generator)
            local = self.source(x)
            raw.append(_sample_rows(
                local, min(12288, len(part) * 1024), self.generator
            ))
        raw = torch.cat(raw)
        self.pca1 = _PCA(raw, self.source.dims, self.source.reg, 0.5)
        descriptors = _unit(self.pca1(raw))
        del raw
        self.fisher1 = _FisherDictionary(
            descriptors, 512, 24, 8, 8, self.generator, 14, 4.05, 0.65
        )
        del descriptors

        cells = torch.empty(
            (len(sample), 256, 896), device=self.device, dtype=torch.float16
        )
        for start in range(0, len(sample), 32):
            part = sample[start:start + 32]
            x = self.views.random(part, self.generator)
            local = self._local1(x)
            h = self.fisher1.pool(local, self.pool1[:256])
            cells[start:start + len(part)].copy_(h)
        del x, local, h

        self.cell_pca1, self.pca2, descriptors = self._fit_cell_transform(
            cells, 16, self.gap1, 192, 320, 160000, 0.42, 0.34
        )
        self.fisher2 = _FisherDictionary(
            descriptors, 2048, 64, 24, 8, self.generator, 13, 4.20, 0.67
        )
        del descriptors

        next_cells = torch.empty(
            (len(sample), 144, 4096), device=self.device, dtype=torch.float16
        )
        for start in range(0, len(cells), 24):
            part = cells[start:start + 24]
            local = self._local2(part)
            h = self.fisher2.pool(local, self.pool2[:144])
            next_cells[start:start + len(part)].copy_(h)
        del cells, part, local, h

        self.cell_pca2, self.pca3, descriptors = self._fit_cell_transform(
            next_cells, 12, self.gap2, 288, 448, 150000, 0.45, 0.35
        )
        self.fisher3 = _FisherDictionary(
            descriptors, 2560, 64, 32, 8, self.generator, 12, 4.35, 0.69
        )
        del descriptors

        last_cells = torch.empty(
            (len(sample), 64, 5120), device=self.device, dtype=torch.float16
        )
        for start in range(0, len(next_cells), 24):
            part = next_cells[start:start + 24]
            local = self._local3(part)
            h = self.fisher3.pool(local, self.pool3[:64])
            last_cells[start:start + len(part)].copy_(h)
        del next_cells, part, local, h

        self.cell_pca3, self.pca4, descriptors = self._fit_cell_transform(
            last_cells, 8, self.gap3, 352, 512, 110000, 0.48, 0.38
        )
        del last_cells
        self.fisher4 = _FisherDictionary(
            descriptors, 3072, 64, 32, 16, self.generator, 12, 4.45, 0.72
        )
        del descriptors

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
        del local
        f3 = self.views.average(_unit(a[:, 64:].flatten(1)))
        local = self._local4(a[:, :64])
        del a

        a = self.fisher4.pool(local, self.pool4)
        f4 = self.views.average(_unit(a.flatten(1)))
        return f1, f2, f3, f4

    def _capture_encoder(self, batch_size):
        static_images = torch.zeros(
            (batch_size, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.encode(static_images)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                static_features = self.encode(static_images)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        return graph, static_images, static_features

    def build_features(self, images, batch_size):
        n = len(images)
        padded = ((n + 31) // 32) * 32
        self.n = n
        self.padded = padded
        self.train_features = [
            torch.empty((padded, d), device=self.device, dtype=torch.int8)
            for d in self.feature_dims
        ]
        self.train_scales = [
            torch.empty(padded, device=self.device, dtype=torch.float32)
            for _ in self.feature_dims
        ]
        for f, s in zip(self.train_features, self.train_scales):
            if padded > n:
                f[n:].zero_()
                s[n:].zero_()

        graph, static_images, static_features = self._capture_encoder(batch_size)
        means = [
            torch.zeros(d, device=self.device, dtype=torch.float32)
            for d in self.feature_dims
        ]
        sample = self._sample_images(images, min(4096, n))
        for start in range(0, len(sample), batch_size):
            part = sample[start:start + batch_size]
            count = len(part)
            static_images[:count].copy_(part)
            graph.replay()
            for mean, features in zip(means, static_features):
                mean.add_(features[:count].sum(0))
        self.means = [mean / len(sample) for mean in means]
        del sample, means

        for start in range(0, n, batch_size):
            part = images[start:start + batch_size]
            count = len(part)
            static_images[:count].copy_(part)
            graph.replay()
            for dest, scales, features, mean in zip(
                self.train_features, self.train_scales, static_features, self.means
            ):
                q, s = _quantize(features[:count] - mean)
                dest[start:start + count].copy_(q)
                scales[start:start + count].copy_(s)
        torch.cuda.synchronize()
        del graph, static_images, static_features

    def accumulate_kernel(self, gram, tile=2048):
        n = self.n
        padded = self.padded
        for i in range(0, padded, tile):
            end = min(i + tile, padded)
            valid_end = min(end, n)
            for j in range(0, end, 8192):
                right = min(j + 8192, end)
                valid_right = min(right, n)
                joint = torch.zeros(
                    (end - i, right - j), device=self.device, dtype=torch.float32
                )
                nonlinear = torch.zeros_like(joint)
                for f, scale, weight in zip(
                    self.train_features, self.train_scales, self.level_weights
                ):
                    k = torch._int_mm(f[i:end], f[j:right].T).float()
                    k.mul_(scale[i:end, None])
                    k.mul_(scale[None, j:right])
                    joint.add_(k, alpha=weight)
                    nonlinear.add_(
                        k.square() * (0.245 + 0.065 * k), alpha=weight
                    )
                    del k
                joint.add_(joint.square() * (0.185 + 0.055 * joint))
                joint.add_(nonlinear)
                gram[i:valid_end, j:valid_right].add_(
                    joint[:valid_end - i, :valid_right - j],
                    alpha=self.branch_weight
                )
                del joint, nonlinear

    def query_kernel(self, images):
        encoded = self.encode(images)
        joint = None
        nonlinear = None
        for x, mean, f, scale, weight in zip(
            encoded, self.means, self.train_features,
            self.train_scales, self.level_weights
        ):
            q, s = _quantize(x - mean)
            query = q.expand(32, -1).contiguous()
            k = torch._int_mm(query, f.T)[:1, :self.n].float()
            k.mul_(s[:, None])
            k.mul_(scale[None, :self.n])
            poly = k.square() * (0.245 + 0.065 * k)
            if joint is None:
                joint = k * weight
                nonlinear = poly * weight
            else:
                joint.add_(k, alpha=weight)
                nonlinear.add_(poly, alpha=weight)
        joint.add_(joint.square() * (0.185 + 0.055 * joint))
        return joint.add_(nonlinear)


class Classifier:
    def __init__(self):
        self._graph = None
        self.branches = []

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        start_time = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda:0")
        torch.cuda.set_device(self.device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self._graph = None
        self.branches = []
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

        torch.cuda.empty_cache()
        free_memory, total_memory = torch.cuda.mem_get_info(self.device)
        gib = 1024 ** 3
        reserve = max(4 * gib, int(total_memory * 0.10))
        usable = free_memory - reserve
        padded = ((n + 31) // 32) * 32
        gram_bytes = 4 * n * n
        branch_bytes = padded * (16 * 896 + 9 * 4096 + 9 * 5120 + 4 * 6144)
        workspace = 6 * gib
        max_branches = min(
            4, max(1, int((usable - gram_bytes - workspace) // branch_bytes))
        )
        batch_size = 6 if total_memory < 55 * gib else 10
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        durations = []
        total_weight = 0.0

        for variant in (0, 1, 3, 2)[:max_branches]:
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start_time
            if durations and elapsed + 1.22 * max(durations) + 225.0 > 4120.0:
                break
            torch.cuda.empty_cache()
            free_now = torch.cuda.mem_get_info(self.device)[0]
            if self.branches and free_now < reserve + branch_bytes + 5 * gib:
                break

            branch_start = time.monotonic()
            branch = _Branch(variant, self.device, self.generator)
            branch.fit_dictionary(images)
            torch.cuda.empty_cache()
            branch.build_features(images, batch_size)
            torch.cuda.empty_cache()
            branch.accumulate_kernel(gram)
            self.branches.append(branch)
            total_weight += branch.branch_weight
            torch.cuda.synchronize()
            durations.append(time.monotonic() - branch_start)
            torch.cuda.empty_cache()

        del images, labels
        self.total_weight = total_weight
        gram.div_(total_weight)
        gram.diagonal().add_(0.065)
        torch.cuda.empty_cache()

        factor = gram.T
        info = torch.empty((), device=self.device, dtype=torch.int32)
        torch.linalg.cholesky_ex(
            factor, upper=True, check_errors=False, out=(factor, info)
        )
        if int(info.item()) != 0:
            raise RuntimeError("Kernel matrix Cholesky factorization failed")

        rhs = torch.cat(
            (targets, torch.ones((n, 1), device=self.device)), dim=1
        )
        tmp = torch.linalg.solve_triangular(factor.T, rhs, upper=False)
        solution = torch.linalg.solve_triangular(factor, tmp, upper=True)
        inverse_targets = solution[:, :-1]
        inverse_ones = solution[:, -1:]
        self.bias = inverse_targets.sum(0) / inverse_ones.sum()
        self.alpha = (inverse_targets - inverse_ones * self.bias).contiguous()
        del gram, factor, rhs, tmp, solution, inverse_targets, inverse_ones, targets
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        self._input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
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
