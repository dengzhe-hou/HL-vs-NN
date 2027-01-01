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
    idx = torch.randint(
        len(x), (count,), device=x.device, generator=generator
    )
    return x.index_select(0, idx).float()


def _reflect(t, size):
    t = t.remainder(2 * (size - 1))
    return torch.minimum(t, 2 * (size - 1) - t)


def _pool_matrix(source, target, sigma, device):
    source = torch.as_tensor(source, dtype=torch.float32, device=device)
    target = torch.as_tensor(target, dtype=torch.float32, device=device)
    w = torch.exp(-0.5 * ((target[:, None] - source[None, :]) / sigma).square())
    w = w / w.sum(1, keepdim=True)
    return torch.einsum("ai,bj->abij", w, w).reshape(
        len(target) ** 2, len(source) ** 2
    ).half().contiguous()


def _neighborhood(x, side, gap):
    b, _, d = x.shape
    x = x.reshape(b, side, side, d)
    x = torch.cat(
        (
            x[:, :-gap, :-gap],
            x[:, :-gap, gap:],
            x[:, gap:, :-gap],
            x[:, gap:, gap:],
        ),
        dim=-1,
    )
    return x.reshape(b, (side - gap) ** 2, 4 * d)


class _PCA:
    def __init__(self, x, dims, regularization, exponent=0.5):
        x = x.float()
        self.mean = x.mean(0)
        x = x - self.mean
        cov = (x.T @ x) / len(x)
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        dims = min(dims, x.shape[-1])
        values = values[-dims:].flip(0).clamp_min_(0)
        vectors = vectors[:, -dims:].flip(1)
        floor = regularization * values.mean().clamp_min(1e-9)
        scales = (values + floor).clamp_min_(1e-10).pow_(-exponent)
        self.matrix = (vectors * scales).contiguous()
        self.offset = -(self.mean @ self.matrix)

    def __call__(self, x):
        return x.float() @ self.matrix + self.offset


def _centroids(x, count, iterations, generator):
    n, d = x.shape
    device = x.device
    indices = torch.randperm(n, device=device, generator=generator)[:count]
    if len(indices) < count:
        indices = torch.randint(n, (count,), device=device, generator=generator)
    centers = _unit(x.index_select(0, indices))
    data = x.half()
    ones = torch.ones(16384, device=device)

    for iteration in range(iterations):
        sums = torch.zeros((count, d), device=device)
        counts = torch.zeros(count, device=device)
        centers_t = centers.half().T.contiguous()
        if iteration < 3:
            size = min(n, max(32768, count * 32))
            order = torch.randint(
                n, (size,), device=device, generator=generator
            )
        else:
            order = torch.randperm(n, device=device, generator=generator)

        for idx in order.split(16384):
            p = data.index_select(0, idx)
            assignments = (p @ centers_t).argmax(1)
            sums.index_add_(0, assignments, p.float())
            counts.index_add_(0, assignments, ones[:len(idx)])

        replacements = x.index_select(
            0, torch.randint(n, (count,), device=device, generator=generator)
        )
        centers = _unit(torch.where((counts > 0)[:, None], sums, replacements))

    return centers


class _FisherDictionary:
    def __init__(
        self, x, words, coarse, first_dims, second_dims,
        generator, iterations, sharpness, fisher_weight
    ):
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

        probe = x[:min(16384, len(x))].half()
        scores = probe @ self.centers
        top = scores.topk(min(16, words), dim=1).values.float()
        gap = (top[:, 0] - top[:, -1]).median().clamp_min(0.025)
        self.temperature = float((sharpness / gap).clamp(5.0, 115.0).item())
        del scores, top

        scores = probe @ self.coarse_centers
        top = scores.topk(min(5, coarse), dim=1).values.float()
        gap = (top[:, 0] - top[:, -1]).median().clamp_min(0.025)
        self.coarse_temperature = float((2.65 / gap).clamp(4.0, 90.0).item())
        del scores, top, probe

        d = self.first_dims
        counts = torch.zeros(coarse, device=x.device)
        sums = torch.zeros((coarse, d), device=x.device)
        squares = torch.zeros_like(sums)
        hist_counts = torch.zeros(words, device=x.device)

        for part in x.split(8192):
            half = part.half()
            q = torch.softmax(
                (half @ self.coarse_centers).float() * self.coarse_temperature,
                dim=-1,
            )
            z = part[:, :d]
            counts += q.sum(0)
            sums += q.T @ z
            squares += q.T @ z.square()
            h = torch.softmax(
                (half @ self.centers).float() * self.temperature, dim=-1
            )
            hist_counts += h.sum(0)

        counts.clamp_min_(1.0)
        self.mean = sums / counts[:, None]
        variance = squares / counts[:, None] - self.mean.square()
        global_var = x[:, :d].var(0, unbiased=False).clamp_min_(1e-6)
        variance = 0.92 * variance.clamp_min_(0) + 0.08 * global_var
        self.inv_std = variance.clamp_min_(1e-7).rsqrt_()
        self.prior_scale = (counts.mean() / counts).clamp_(0.15, 8.0).sqrt_()
        self.hist_scale = (
            hist_counts.mean() / hist_counts.clamp_min_(1.0)
        ).clamp_(0.1, 10.0).pow_(0.22)

    def pool(self, x, pool):
        b, n, d = x.shape
        p = pool.shape[0]
        flat = x.reshape(-1, d).half()

        logits = flat @ self.centers
        hist = torch.softmax(logits.mul_(self.temperature), dim=-1)
        del logits
        hist = torch.matmul(pool, hist.view(b, n, self.words)).float()
        hist = _unit((hist * self.hist_scale).clamp_min_(0).sqrt_())

        q = torch.softmax(
            (flat @ self.coarse_centers).mul_(self.coarse_temperature),
            dim=-1,
        )
        z = flat[:, :self.first_dims]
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
        s = self.second_dims
        mu = self.mean[:, :s]
        inv = self.inv_std[:, :s]
        second = moments[..., self.first_dims:]
        second = (
            (second - 2.0 * mu * m1[..., :s] + mass * mu.square())
            * inv.square() - mass
        ) * 0.7071067811865476

        fisher = torch.cat((first, second), dim=-1)
        fisher = fisher * self.prior_scale[:, None]
        fisher = fisher.reshape(b, p, -1)
        fisher = fisher * torch.rsqrt(fisher.abs() + 1e-5)
        fisher = _unit(fisher)
        return torch.cat((hist, fisher * self.fisher_weight), dim=-1)


def _resample_matrix(scale, offset, flip, device):
    a = torch.arange(32, dtype=torch.float32, device=device)
    t = (a - 15.5) * scale + 15.5 + offset
    if flip:
        t = 31.0 - t
    t = _reflect(t, 32)
    return (1.0 - (t[:, None] - a[None, :]).abs()).clamp_min_(0)


class _Views:
    def __init__(self, device, variant):
        if variant == 0:
            transforms = [
                (1.0, 0.0, 0.0, 1.85),
                (0.91, -1.15, -1.15, 1.0),
                (0.91, 1.15, 1.15, 1.0),
                (0.97, -1.5, 1.35, 0.95),
                (0.97, 1.5, -1.35, 0.95),
                (0.86, 0.0, 0.0, 0.70),
            ]
        elif variant == 1:
            transforms = [
                (1.0, 0.0, 0.0, 1.85),
                (0.90, -1.25, 1.25, 1.0),
                (0.90, 1.25, -1.25, 1.0),
                (1.035, -1.15, -1.15, 0.85),
                (1.035, 1.15, 1.15, 0.85),
                (0.94, 0.0, 0.0, 0.80),
            ]
        elif variant == 2:
            transforms = [
                (1.0, 0.0, 0.0, 1.80),
                (0.93, -1.6, 0.0, 1.0),
                (0.93, 1.6, 0.0, 1.0),
                (0.96, 0.0, -1.65, 0.95),
                (0.96, 0.0, 1.65, 0.95),
                (0.87, 0.0, 0.0, 0.80),
            ]
        else:
            transforms = [
                (1.0, 0.0, 0.0, 1.80),
                (0.92, -1.4, -1.4, 1.0),
                (0.92, 1.4, 1.4, 1.0),
                (1.025, -1.0, 1.5, 0.85),
                (1.025, 1.0, -1.5, 0.85),
                (0.87, 0.0, 0.0, 0.75),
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
        self.weights = torch.tensor(weights, device=device, dtype=torch.float32)
        self.weights /= self.weights.sum()

    def __call__(self, images):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = torch.matmul(self.y, x[:, None])
        x = torch.matmul(x, self.x)
        return x.reshape(-1, 3, 32, 32).contiguous()

    def sample(self, images, generator):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        idx = torch.multinomial(
            self.weights, len(x), replacement=True, generator=generator
        )
        y = self.y[0].index_select(0, idx)
        z = self.x[0].index_select(0, idx)
        return torch.matmul(torch.matmul(y, x), z).contiguous()

    def average(self, x):
        x = x.reshape(-1, self.count, x.shape[-1])
        return (x * self.weights[None, :, None]).sum(1)


class _PatchSource:
    def __init__(self, kind, device):
        self.kind = kind
        self.size = (5, 3, 7, 3)[kind]
        self.dims = (64, 27, 112, 96)[kind]
        self.reg = (0.22, 0.16, 0.25, 0.20)[kind]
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
        angles = torch.arange(8, device=device, dtype=torch.float32) * (
            math.pi / 8
        )
        self.orient_x = torch.cos(angles).view(1, 8, 1, 1)
        self.orient_y = torch.sin(angles).view(1, 8, 1, 1)
        a = torch.arange(32, device=device, dtype=torch.float32)
        smoother = torch.exp(
            -0.5 * ((a[:, None] - a[None, :]) / 0.85).square()
        )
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


class _Branch:
    feature_dims = (12288, 27648, 16384, 16384)

    def __init__(self, variant, device, generator):
        self.variant = variant
        self.device = device
        self.generator = generator
        self.views = _Views(device, variant)
        self.source = _PatchSource(variant, device)
        self.gaps = (
            (2, 3, 3),
            (1, 2, 3),
            (2, 3, 2),
            (2, 2, 3),
        )[variant]
        self.sides = (16, 12, 8)
        self.level_weights = (
            (0.125, 0.335, 0.320, 0.220),
            (0.115, 0.325, 0.325, 0.235),
            (0.125, 0.345, 0.320, 0.210),
            (0.115, 0.330, 0.325, 0.230),
        )[variant]

        coords = torch.arange(32, device=device, dtype=torch.float32)
        cells1 = torch.arange(16, device=device, dtype=torch.float32) * 2 + 0.5
        cells2 = torch.linspace(4.5, 26.5, 12, device=device)
        cells3 = torch.linspace(6.5, 24.5, 8, device=device)
        g1, g2, g3 = self.gaps
        mid1 = (cells1[:-g1] + cells1[g1:]) * 0.5
        mid2 = (cells2[:-g2] + cells2[g2:]) * 0.5
        mid3 = (cells3[:-g3] + cells3[g3:]) * 0.5

        s1 = (1.35, 1.15, 1.60, 1.35)[variant]
        s2 = (2.30, 2.05, 2.65, 2.30)[variant]
        s3 = (3.15, 2.80, 3.45, 3.05)[variant]
        self.pools = [
            torch.cat((
                _pool_matrix(coords, cells1, s1, device),
                _pool_matrix(coords, [3.5, 11.5, 19.5, 27.5], 4.3, device),
            )),
            torch.cat((
                _pool_matrix(mid1, cells2, s2, device),
                _pool_matrix(mid1, [5.0, 15.5, 26.0], 5.25, device),
            )),
            torch.cat((
                _pool_matrix(mid2, cells3, s3, device),
                _pool_matrix(mid2, [8.0, 23.0], 6.1, device),
            )),
            _pool_matrix(mid3, [9.0, 22.0], 5.65, device),
        ]
        self.cell_counts = (256, 144, 64, 0)
        self.means = []
        self.train_features = []
        self.cell_transforms = []
        self.patch_transforms = []
        self.dictionaries = []

    def _local1(self, x):
        return _unit(self.pca1(self.source(x)))

    def _next_local(self, cells, level):
        projected = self.cell_transforms[level](cells)
        neighborhood = _neighborhood(
            projected, self.sides[level], self.gaps[level]
        )
        return _unit(self.patch_transforms[level](neighborhood))

    def _sample_images(self, images, count):
        order = torch.randperm(
            len(images), device=self.device, generator=self.generator
        )[:count]
        return images.index_select(0, order)

    def _training_views(self, images):
        return self.views.sample(images, self.generator)

    def _fit_transform(self, cells, level, cell_dims, patch_dims):
        sample_count = (98304, 65536, 57344)[level]
        sample = _sample_rows(cells, sample_count, self.generator)
        cell_pca = _PCA(sample, cell_dims, 0.42, 0.32)
        del sample

        projected = []
        for part in cells.split(32):
            z = cell_pca(part)
            z = _neighborhood(z, self.sides[level], self.gaps[level])
            projected.append(z.half())
        projected = torch.cat(projected, dim=0)
        sample = _sample_rows(projected, 180000, self.generator)
        del projected
        patch_pca = _PCA(sample, patch_dims, 0.33, 0.42)
        descriptors = _unit(patch_pca(sample))
        self.cell_transforms.append(cell_pca)
        self.patch_transforms.append(patch_pca)
        return descriptors

    def fit_dictionary(self, images):
        sample = self._sample_images(images, 3072)
        raw = []
        for part in sample[:768].split(32):
            local = self.source(self._training_views(part))
            raw.append(_sample_rows(
                local, min(12288, len(part) * 1024), self.generator
            ))
        raw = torch.cat(raw, dim=0)
        self.pca1 = _PCA(raw, self.source.dims, self.source.reg, 0.5)
        descriptors = _unit(self.pca1(raw))
        del raw

        self.dictionaries.append(_FisherDictionary(
            descriptors, 512, 16, 8, 8, self.generator, 13, 4.05, 0.65
        ))
        del descriptors

        cells = []
        for part in sample.split(32):
            local = self._local1(self._training_views(part))
            h = self.dictionaries[0].pool(local, self.pools[0][:256])
            cells.append(h.half())
        cells = torch.cat(cells, dim=0)
        del local, h

        settings = (
            (160, 288, 1536, 48, 24, 8, 12, 4.15, 0.67),
            (224, 384, 2048, 64, 24, 8, 12, 4.30, 0.65),
            (256, 448, 2560, 48, 24, 8, 12, 4.45, 0.62),
        )

        for level, config in enumerate(settings):
            cell_dims, patch_dims, words, coarse, first, second, iters, sharp, fw = config
            descriptors = self._fit_transform(
                cells, level, cell_dims, patch_dims
            )
            dictionary = _FisherDictionary(
                descriptors, words, coarse, first, second,
                self.generator, iters, sharp, fw
            )
            self.dictionaries.append(dictionary)
            del descriptors

            if level < 2:
                next_cells = []
                count = self.cell_counts[level + 1]
                pool = self.pools[level + 1][:count]
                for part in cells.split(24):
                    local = self._next_local(part, level)
                    h = dictionary.pool(local, pool)
                    next_cells.append(h.half())
                del cells, local, h, part
                cells = torch.cat(next_cells, dim=0)
                del next_cells
        del cells

    def encode(self, images):
        x = self.views(images)
        local = self._local1(x)
        del x
        features = []
        for level in range(4):
            a = self.dictionaries[level].pool(local, self.pools[level])
            del local
            count = self.cell_counts[level]
            global_features = _unit(a[:, count:].flatten(1))
            features.append(self.views.average(global_features))
            del global_features
            if level < 3:
                local = self._next_local(a[:, :count], level)
            del a
        return tuple(features)

    def build_features(self, images, batch_size):
        n = len(images)
        features = [
            torch.empty((n, d), dtype=torch.float16, device=self.device)
            for d in self.feature_dims
        ]
        size = min(batch_size, n)
        static_input = images[:size].clone()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(stream):
            for _ in range(3):
                warm = self.encode(static_input)
                del warm
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                encoded = self.encode(static_input)

            for start in range(0, n, size):
                length = min(size, n - start)
                static_input[:length].copy_(images[start:start + length])
                graph.replay()
                for dest, value in zip(features, encoded):
                    dest[start:start + length].copy_(value[:length])

        torch.cuda.current_stream().wait_stream(stream)
        stream.synchronize()
        del graph, static_input, encoded, value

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
        for f, weight in zip(self.train_features, self.level_weights):
            for i in range(0, n, tile):
                end = min(i + tile, n)
                a = f[i:end]
                for j in range(0, end, 8192):
                    right = min(j + 8192, end)
                    b = f[j:right]
                    k = torch.mm(a, b.T, out_dtype=torch.float32)
                    k = k * (1.0 + k * (0.405 + 0.095 * k))
                    gram[i:end, j:right].add_(k, alpha=weight)

    def prepare_query(self):
        self.query_features = []
        for level in range(len(self.train_features)):
            f = self.train_features[level]
            n, d = f.shape
            block = 1024
            blocks = d // block
            packed = torch.empty(
                (blocks, n, block), device=self.device, dtype=torch.float16
            )
            for start in range(0, n, 2048):
                end = min(start + 2048, n)
                packed[:, start:end].copy_(
                    f[start:end].reshape(end - start, blocks, block).transpose(0, 1)
                )
            self.query_features.append(packed)
            self.train_features[level] = None
            del f
        self.train_features = []

    def query_kernel(self, images):
        encoded = self.encode(images)
        result = None
        for x, mean, f, weight in zip(
            encoded, self.means, self.query_features, self.level_weights
        ):
            x = _unit(x - mean).half()
            blocks, n, block = f.shape
            q = x.reshape(-1, blocks, block).transpose(0, 1)
            q = q.expand(-1, 8, -1).contiguous()
            partial = torch.bmm(q, f.transpose(1, 2), out_dtype=torch.float32)
            k = partial[:, 0, :].sum(0, keepdim=True)
            k = k * (1.0 + k * (0.405 + 0.095 * k))
            if result is None:
                result = k * weight
            else:
                result.add_(k, alpha=weight)
        return result


class Classifier:
    def __init__(self):
        self._graph = None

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
        self.bias = targets.mean(0)
        targets -= self.bias

        torch.cuda.empty_cache()
        free_memory, total_memory = torch.cuda.mem_get_info(self.device)
        reserve = max(4 * 1024 ** 3, int(total_memory * 0.10))
        usable = free_memory - reserve
        gram_bytes = 4 * n * n
        branch_bytes = 2 * n * sum(_Branch.feature_dims)
        workspace = int(3.9 * 1024 ** 3)
        max_branches = min(
            4, int((usable - gram_bytes - workspace) // branch_bytes)
        )
        if max_branches < 1:
            raise RuntimeError("Insufficient GPU memory for the Fisher kernel")

        batch_size = 6 if total_memory < 55 * 1024 ** 3 else 12
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        durations = []

        for variant in (0, 1, 3, 2)[:max_branches]:
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start_time
            if durations and elapsed + max(durations) * 1.22 + 210 > 4140:
                break

            branch_start = time.monotonic()
            branch = _Branch(variant, self.device, self.generator)
            branch.fit_dictionary(images)
            torch.cuda.empty_cache()
            branch.build_features(images, batch_size)
            torch.cuda.empty_cache()
            branch.accumulate_kernel(gram)
            self.branches.append(branch)
            torch.cuda.synchronize()
            durations.append(time.monotonic() - branch_start)
            torch.cuda.empty_cache()

        del images, labels
        gram.div_(len(self.branches))
        gram.diagonal().add_(0.045)
        torch.cuda.empty_cache()

        factor = gram.T
        info = torch.empty((), dtype=torch.int32, device=self.device)
        torch.linalg.cholesky_ex(
            factor, upper=True, check_errors=False, out=(factor, info)
        )
        if int(info.item()) != 0:
            raise RuntimeError("Kernel matrix Cholesky factorization failed")
        self.alpha = torch.cholesky_solve(
            targets, factor, upper=True
        ).contiguous()
        del gram, factor, targets
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        for branch in self.branches:
            branch.prepare_query()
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
            self._graph.replay()

        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        return self

    def _scores(self, images):
        kernel = self.branches[0].query_kernel(images)
        for branch in self.branches[1:]:
            kernel.add_(branch.query_kernel(images))
        kernel.div_(len(self.branches))
        return (kernel @ self.alpha).add_(self.bias)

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
            np.ascontiguousarray(X), dtype=torch.uint8, device=self.device
        )
        indices = torch.empty(n, dtype=torch.long, device=self.device)
        for i in range(n):
            self._input.copy_(images[i:i + 1])
            self._graph.replay()
            indices[i:i + 1].copy_(self._output)
        return self.classes[indices.cpu().numpy()]
