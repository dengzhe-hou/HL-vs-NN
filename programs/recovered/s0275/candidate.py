import math
import time
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-10):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min_(eps))


def _reflect(x, size):
    period = 2 * (size - 1)
    x = x.remainder(period)
    return torch.minimum(x, period - x)


def _patch_indices(size, width, device):
    p = torch.arange(size, device=device)
    offsets = torch.arange(width, device=device) - width // 2
    a = _reflect(p[:, None] + offsets[None, :], size)
    return (
        a[:, None, :, None] * size + a[None, :, None, :]
    ).reshape(size * size, width * width)


def _pool_matrix(size, bins, sigma, device):
    x = torch.arange(size, device=device, dtype=torch.float32)
    c = (torch.arange(bins, device=device, dtype=torch.float32) + 0.5)
    c = c * (size / bins) - 0.5
    w = torch.exp(-0.5 * ((x[None, :] - c[:, None]) / sigma).square())
    w = w / w.sum(1, keepdim=True)
    return (w[:, None, :, None] * w[None, :, None, :]).reshape(
        bins * bins, size * size
    ).half()


def _spatial_matrix(size, bins, device):
    return _pool_matrix(size, bins, 0.58 * size / bins, device)


def _spatial_basis(bins, count, device):
    t = torch.arange(bins, device=device, dtype=torch.float32) + 0.5
    f = torch.arange(bins, device=device, dtype=torch.float32)
    basis = torch.cos((math.pi / bins) * f[:, None] * t[None, :])
    basis = _unit(basis)
    pairs = sorted(
        [(i, j) for i in range(bins) for j in range(bins)],
        key=lambda ij: (ij[0] ** 2 + ij[1] ** 2, sum(ij), ij[0])
    )[:count]
    return torch.stack([
        (basis[i, :, None] * basis[j, None, :]).flatten()
        for i, j in pairs
    ]).contiguous()


def _random_rows(x, count, generator):
    if x.shape[0] <= count:
        return x
    indices = torch.randperm(
        x.shape[0], device=x.device, generator=generator
    )[:count]
    return x.index_select(0, indices)


def _mm32(a, b):
    if a.is_cuda:
        return torch.mm(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


class _PCA:
    def __init__(self, dims, exponent, regularization):
        self.dims = dims
        self.exponent = exponent
        self.regularization = regularization

    def fit(self, x, generator):
        x = x.float()
        self.mean = x.mean(0)
        x = x - self.mean
        n, d = x.shape
        k = min(self.dims, d, n)
        if d <= 768 or k * 2 >= d:
            cov = (x.T @ x) / max(n - 1, 1)
            vals, vecs = torch.linalg.eigh(cov)
            vals = vals[-k:].flip(0).clamp_min_(0)
            vecs = vecs[:, -k:].flip(1)
        else:
            r = min(d, k + 80)
            q = torch.randn(
                d, r, device=x.device, dtype=torch.float32,
                generator=generator
            )
            q = torch.linalg.qr(q, mode="reduced").Q
            for _ in range(4):
                z = x @ q
                q = torch.linalg.qr(x.T @ z, mode="reduced").Q
            z = x @ q
            small = (z.T @ z) / max(n - 1, 1)
            vals, u = torch.linalg.eigh(small)
            vals = vals[-k:].flip(0).clamp_min_(0)
            vecs = q @ u[:, -k:].flip(1)

        floor = vals.mean().clamp_min(1e-8) * self.regularization
        scale = (vals + floor).clamp_min_(1e-8).pow(-0.5 * self.exponent)
        scale = scale / torch.sqrt(
            (vals * scale.square()).mean().clamp_min(1e-5)
        )
        proj = (vecs * scale[None, :]).clamp_(-3000, 3000)
        self.proj = proj.contiguous().half()
        self.bias = -(self.mean @ self.proj.float())
        self.dims = k
        return self

    def transform(self, x):
        return (x.half() @ self.proj).float() + self.bias


class _SphericalDictionary:
    def __init__(self, count, perplexity, iterations):
        self.count = count
        self.perplexity = perplexity
        self.iterations = iterations

    def fit(self, x, generator):
        x = _unit(x.float())
        n, d = x.shape
        k = min(n, self.count)
        self.count = k
        idx = torch.randperm(n, device=x.device, generator=generator)[:k]
        centers = x.index_select(0, idx).clone()
        xh = x.half()
        chunk = min(8192, max(1024, 16777216 // k))

        for _ in range(self.iterations):
            accum = torch.zeros_like(centers)
            counts = torch.zeros(k, device=x.device)
            ct = centers.half().T.contiguous()
            for start in range(0, n, chunk):
                part = xh[start:start + chunk]
                assignment = (part @ ct).argmax(1)
                accum.index_add_(0, assignment, x[start:start + chunk])
                counts.index_add_(
                    0, assignment,
                    torch.ones(len(part), device=x.device)
                )
            replacements = torch.randint(
                n, (k,), device=x.device, generator=generator
            )
            accum = torch.where(
                (counts > 0)[:, None],
                accum,
                x.index_select(0, replacements)
            )
            centers = _unit(accum)

        self.centers = centers.T.contiguous().half()
        sample = _random_rows(xh, 4096, generator)
        sim = (sample @ self.centers).float()
        sim.sub_(sim.amax(1, keepdim=True))
        target = math.log(max(1.0, min(self.perplexity, k * 0.75)))
        lo, hi = 0.5, 140.0
        for _ in range(13):
            mid = (lo + hi) * 0.5
            z = sim * mid
            p = torch.softmax(z, dim=1)
            entropy = (
                torch.logsumexp(z, dim=1) - (p * z).sum(1)
            ).mean().item()
            if entropy > target:
                lo = mid
            else:
                hi = mid
        self.beta = (lo + hi) * 0.5
        return self

    def probabilities(self, x):
        similarities = x.half() @ self.centers
        return torch.softmax(
            similarities.mul_(self.beta), dim=-1, dtype=torch.float32
        ).half()


class _Fisher:
    def __init__(self, components, dims, size, device):
        self.k = components
        self.dims = dims
        spatial = _spatial_matrix(size, 2, device).float()
        global_pool = torch.full(
            (1, size * size), 1.0 / (size * size), device=device
        )
        self.pool = torch.cat((global_pool, spatial), dim=0)
        self.regions = 5

    def fit(self, x, generator):
        x = x[:, :self.dims].float()
        self.dims = x.shape[1]
        self.location = x.mean(0)
        self.scale = x.std(0, unbiased=False).clamp_min_(1e-3)
        x = ((x - self.location) / self.scale).clamp_(-6, 6)
        n = x.shape[0]
        self.k = min(self.k, n)

        initial = _SphericalDictionary(self.k, 3, 9)
        initial.fit(x, generator)
        labels = (_unit(x).half() @ initial.centers).argmax(1)
        q = torch.zeros(n, self.k, device=x.device)
        q.scatter_(1, labels[:, None], 1.0)
        xx = x.square()

        for iteration in range(20):
            mass = q.sum(0).clamp_min_(1e-4)
            means = (q.T @ x) / mass[:, None]
            var = (q.T @ xx) / mass[:, None] - means.square()
            var = (0.97 * var + 0.03).clamp_(0.12, 5.0)
            weights = (mass + 2.0) / (n + 2.0 * self.k)
            if iteration != 19:
                inv = var.reciprocal()
                a = (means * inv).T
                b = (-0.5 * inv).T
                c = weights.log() - 0.5 * (
                    means.square() * inv + var.log()
                ).sum(1)
                q = torch.softmax(x @ a + xx @ b + c, dim=1)

        self.means = means
        self.mean_sq = means.square()
        self.invstd = var.rsqrt()
        self.invvar = var.reciprocal()
        self.invweight = weights.rsqrt()
        self.a = (means * self.invvar).T.contiguous()
        self.b = (-0.5 * self.invvar).T.contiguous()
        self.c = weights.log() - 0.5 * (
            self.mean_sq * self.invvar + var.log()
        ).sum(1)
        self.region_dim = self.k * self.dims * 2
        self.output_dim = self.regions * self.region_dim
        return self

    def encode(self, x):
        b, n, _ = x.shape
        x = ((x[..., :self.dims].float() - self.location) / self.scale)
        x = x.clamp(-6, 6)
        xx = x.square()
        logits = x @ self.a + xx @ self.b + self.c
        q = torch.softmax(logits, dim=-1)
        weighted = q[:, None, :, :] * self.pool[None, :, :, None]
        weighted = weighted.permute(0, 1, 3, 2).reshape(
            b, self.regions * self.k, n
        )
        mass = weighted.sum(-1).reshape(b, self.regions, self.k, 1)
        moments = torch.bmm(weighted, torch.cat((x, xx), dim=2))
        moments = moments.reshape(b, self.regions, self.k, 2 * self.dims)
        first_raw, second_raw = moments.split(self.dims, dim=-1)
        first = (first_raw - mass * self.means) * self.invstd
        second = (
            (second_raw - 2 * self.means * first_raw
             + mass * self.mean_sq) * self.invvar - mass
        ) * 0.7071067811865476
        fv = torch.cat((first, second), dim=-1)
        fv = fv * self.invweight[None, None, :, None]
        fv = fv.sign() * fv.abs().sqrt()
        fv = _unit(fv.flatten(2))
        return fv.flatten(1) * (1.0 / math.sqrt(self.regions))


class _LocalKernel:
    def __init__(self, config, device, generator):
        self.cfg = config
        self.device = device
        self.generator = generator
        self.indices = [
            _patch_indices(size, width, device)
            for size, width in zip((32, 16, 8, 4), config["widths"])
        ]
        self.down = [
            _pool_matrix(s, s // 2, config["blur"], device)
            for s in (32, 16, 8)
        ]
        self.spatial = [
            _spatial_matrix(16, 4, device),
            _spatial_matrix(8, 3, device),
            _spatial_matrix(4, 2, device)
        ]
        self.bases = [
            _spatial_basis(4, 6, device),
            _spatial_basis(3, 4, device),
            _spatial_basis(2, 3, device)
        ]
        self.patch_pca = []
        self.map_pca = []
        self.dicts = []
        self.fishers = {}
        self.centers = None
        self.weights = None
        self.support = None
        self.alpha = None
        self.mode = config["mode"]

        if self.mode == 2:
            angles = torch.arange(8, device=device, dtype=torch.float32)
            angles = angles * (math.pi / 4)
            self.orient = torch.stack((angles.cos(), angles.sin()), 0)

        self.color_matrix = torch.tensor(
            [[0.57735027, 0.70710678, 0.40824829],
             [0.57735027, 0.0, -0.81649658],
             [0.57735027, -0.70710678, 0.40824829]],
            device=device, dtype=torch.float32
        )

    def _pixels(self, images):
        rgb = images.float() * (1.0 / 255.0) - 0.48
        if self.mode == 0:
            return rgb.reshape(len(images), 1024, 3)
        color = rgb @ self.color_matrix
        if self.mode == 1:
            return color.reshape(len(images), 1024, 3)

        lum = color[..., 0]
        dx = torch.cat((
            lum[:, :, 1:2] - lum[:, :, :1],
            (lum[:, :, 2:] - lum[:, :, :-2]) * 0.5,
            lum[:, :, -1:] - lum[:, :, -2:-1]
        ), dim=2)
        dy = torch.cat((
            lum[:, 1:2, :] - lum[:, :1, :],
            (lum[:, 2:, :] - lum[:, :-2, :]) * 0.5,
            lum[:, -1:, :] - lum[:, -2:-1, :]
        ), dim=1)
        grad = torch.stack((dx, dy), dim=-1) @ self.orient
        grad = grad.clamp_min_(0)
        magnitude = torch.sqrt(dx.square() + dy.square() + 1e-5)
        grad = grad.square() / magnitude[..., None]
        return torch.cat((color, grad * 1.6), dim=-1).reshape(
            len(images), 1024, 11
        )

    def _patches(self, x, stage, idx=None):
        indices = self.indices[stage]
        if idx is not None:
            indices = indices.index_select(0, idx)
        p = x[:, indices, :]
        if stage == 0:
            p = p.float()
            dc = p.mean(2, keepdim=True)
            p = p - dc
            if self.mode == 2:
                contrast = p[..., :3].square().mean((2, 3), keepdim=True)
            else:
                contrast = p.square().mean((2, 3), keepdim=True)
            p = p * torch.rsqrt(contrast + self.cfg["contrast"] ** 2)
            p = p + dc * self.cfg["dc"]
        return p.flatten(2)

    def _descriptor(self, x, stage):
        p = self._patches(x, stage)
        return _unit(self.patch_pca[stage].transform(p))

    def _pool_codes(self, q, stage):
        pooled = torch.matmul(self.down[stage], q)
        pooled = pooled.float().clamp_min_(0).sqrt_()
        return _unit(pooled)

    def _map(self, q, stage):
        pooled = self._pool_codes(q, stage)
        reduced = self.map_pca[stage].transform(pooled)
        return reduced.clamp_(-6, 6).half()

    def _histogram(self, q, stage):
        pooled = torch.matmul(self.spatial[stage - 1], q)
        pooled = pooled.float().clamp_min_(0)
        if self.cfg["power"] == 0.5:
            pooled.sqrt_()
        else:
            pooled.pow_(self.cfg["power"])
        pooled = _unit(pooled)
        return pooled.flatten(1) / math.sqrt(pooled.shape[1])

    def _sample_patches(self, maps, stage, count):
        n, positions, _ = maps.shape
        per_image = min(positions, max(1, math.ceil(count / n)))
        parts = []
        for start in range(0, n, 64):
            m = maps[start:start + 64]
            ids = torch.randperm(
                positions, generator=self.generator, device=self.device
            )[:per_image]
            p = self._patches(m, stage, ids)
            parts.append(p.reshape(-1, p.shape[-1]).half())
        return torch.cat(parts, dim=0)[:count]

    def fit_dictionary(self, images):
        maps = self._pixels(images)
        for stage in range(4):
            patches = self._sample_patches(
                maps, stage, (147456, 131072, 114688, 65536)[stage]
            )
            pca = _PCA(
                self.cfg["dims"][stage],
                self.cfg["whiten"][stage],
                self.cfg["reg"][stage]
            ).fit(patches, self.generator)
            self.patch_pca.append(pca)
            z = _unit(pca.transform(patches))
            del patches

            dictionary = _SphericalDictionary(
                self.cfg["counts"][stage],
                self.cfg["perplexity"][stage],
                (21, 19, 17, 16)[stage]
            )
            dictionary.fit(z, self.generator)
            self.dicts.append(dictionary)

            if stage in (1, 2):
                fisher = _Fisher(
                    self.cfg["fisher_k"], self.cfg["fisher_d"],
                    (16, 8)[stage - 1], self.device
                )
                fisher.fit(z, self.generator)
                self.fishers[stage] = fisher
            del z

            if stage == 3:
                break

            sample_parts = []
            positions = (256, 64, 16)[stage]
            per_image = min(
                positions, max(1, math.ceil(65536 / len(maps)))
            )
            for start in range(0, len(maps), 32):
                part = maps[start:start + 32]
                desc = self._descriptor(part, stage)
                q = dictionary.probabilities(desc)
                pooled = self._pool_codes(q, stage)
                ids = torch.randperm(
                    positions, generator=self.generator, device=self.device
                )[:per_image]
                chosen = pooled.index_select(1, ids)
                sample_parts.append(
                    chosen.reshape(-1, chosen.shape[-1]).half()
                )

            pooled_sample = torch.cat(sample_parts, dim=0)[:65536]
            del sample_parts
            mpca = _PCA(
                self.cfg["mapdims"][stage],
                self.cfg["mapwhiten"], 0.08
            ).fit(pooled_sample, self.generator)
            self.map_pca.append(mpca)
            del pooled_sample

            next_maps = []
            for start in range(0, len(maps), 32):
                part = maps[start:start + 32]
                desc = self._descriptor(part, stage)
                q = dictionary.probabilities(desc)
                next_maps.append(self._map(q, stage))
            maps = torch.cat(next_maps, dim=0)
            del next_maps

        self.block_dims = (
            16 * self.dicts[1].count,
            self.fishers[1].output_dim,
            9 * self.dicts[2].count,
            self.fishers[2].output_dim,
            4 * self.dicts[3].count
        )
        self.output_dim = sum(self.block_dims)
        self.compact_dim = (
            6 * self.dicts[1].count
            + self.fishers[1].region_dim
            + 4 * self.dicts[2].count
            + self.fishers[2].region_dim
            + 3 * self.dicts[3].count
        )
        return self

    def _raw_blocks(self, images):
        maps = self._pixels(images)
        blocks = []
        for stage in range(4):
            desc = self._descriptor(maps, stage)
            q = self.dicts[stage].probabilities(desc)
            if stage > 0:
                blocks.append(self._histogram(q, stage))
                if stage < 3:
                    blocks.append(self.fishers[stage].encode(desc))
            if stage < 3:
                maps = self._map(q, stage)
        return blocks

    def fit_centering(self, images):
        sums = None
        for start in range(0, len(images), 32):
            blocks = self._raw_blocks(images[start:start + 32])
            if sums is None:
                sums = [x.sum(0) for x in blocks]
            else:
                for s, x in zip(sums, blocks):
                    s.add_(x.sum(0))
        self.centers = [s / len(images) for s in sums]
        self.block_scales = [
            math.sqrt(w / sum(self.cfg["weights"]))
            for w in self.cfg["weights"]
        ]
        return self

    def encode(self, images):
        blocks = self._raw_blocks(images)
        result = []
        for x, center, scale in zip(
            blocks, self.centers, self.block_scales
        ):
            x = _unit(x - center)
            result.append(x * scale)
        return torch.cat(result, dim=1)

    def compact(self, features):
        blocks = features.split(self.block_dims, dim=1)
        parts = []
        for stage in (1, 2, 3):
            idx = 2 * (stage - 1)
            hist = blocks[idx].float().reshape(
                len(features), -1, self.dicts[stage].count
            )
            projected = torch.matmul(self.bases[stage - 1], hist)
            projected = _unit(projected.flatten(1))
            parts.append(projected * self.block_scales[idx])
            if stage < 3:
                fisher = blocks[idx + 1][
                    :, :self.fishers[stage].region_dim
                ].float()
                parts.append(_unit(fisher) * self.block_scales[idx + 1])
        return _unit(torch.cat(parts, dim=1))

    def scores(self, images):
        features = self.encode(images)
        mean = features.mean(0, keepdim=True)
        linear = (mean @ self.weights).squeeze(0)
        if self.support is None:
            return linear

        compact = self.compact(mean).half()
        similarities = _mm32(self.support, compact.T).flatten()
        quadratic = similarities.square() @ self.alpha
        return linear + quadratic * self.kernel_scale


class Classifier:
    def __init__(self):
        self.models = []
        self.classes = None
        self._graph = None

    def _configurations(self):
        return [
            dict(
                mode=0,
                widths=(5, 3, 3, 3),
                contrast=0.055,
                dc=1.25,
                blur=1.10,
                dims=(64, 176, 208, 208),
                mapdims=(144, 208, 208),
                whiten=(0.88, 0.66, 0.58, 0.54),
                mapwhiten=0.18,
                reg=(0.055, 0.10, 0.11, 0.12),
                counts=(384, 2048, 6144, 4096),
                perplexity=(10, 24, 38, 32),
                power=0.5,
                fisher_k=64,
                fisher_d=48,
                weights=(1.10, 0.74, 1.72, 0.88, 1.30),
                ridge=0.075,
                quadratic=0.42,
                views=18
            ),
            dict(
                mode=1,
                widths=(3, 3, 3, 2),
                contrast=0.042,
                dc=1.8,
                blur=0.96,
                dims=(27, 160, 192, 192),
                mapdims=(128, 192, 192),
                whiten=(0.92, 0.72, 0.65, 0.58),
                mapwhiten=0.25,
                reg=(0.045, 0.085, 0.10, 0.12),
                counts=(384, 2048, 6144, 4096),
                perplexity=(8, 18, 32, 25),
                power=0.5,
                fisher_k=64,
                fisher_d=48,
                weights=(1.28, 0.80, 1.65, 0.90, 1.15),
                ridge=0.065,
                quadratic=0.30,
                views=18
            ),
            dict(
                mode=2,
                widths=(4, 3, 3, 3),
                contrast=0.058,
                dc=1.2,
                blur=1.16,
                dims=(88, 176, 208, 208),
                mapdims=(144, 208, 208),
                whiten=(0.72, 0.63, 0.54, 0.48),
                mapwhiten=0.15,
                reg=(0.075, 0.12, 0.15, 0.16),
                counts=(512, 2048, 6144, 4096),
                perplexity=(14, 30, 48, 40),
                power=0.47,
                fisher_k=64,
                fisher_d=48,
                weights=(1.0, 0.85, 1.74, 1.0, 1.30),
                ridge=0.085,
                quadratic=0.52,
                views=18
            ),
            dict(
                mode=0,
                widths=(6, 3, 2, 3),
                contrast=0.075,
                dc=0.85,
                blur=1.29,
                dims=(88, 192, 208, 208),
                mapdims=(144, 208, 208),
                whiten=(0.82, 0.58, 0.52, 0.48),
                mapwhiten=0.12,
                reg=(0.075, 0.13, 0.14, 0.16),
                counts=(512, 2048, 6144, 4096),
                perplexity=(17, 36, 52, 40),
                power=0.5,
                fisher_k=64,
                fisher_d=48,
                weights=(1.15, 0.75, 1.65, 0.95, 1.25),
                ridge=0.095,
                quadratic=0.38,
                views=18
            )
        ]

    def _make_views(self):
        shifts = [
            (0, 0), (-1, -1), (1, 1), (-1, 1), (1, -1),
            (0, -3), (0, 3), (-3, 0), (3, 0),
            (-2, -2), (2, 2), (-2, 2), (2, -2),
            (0, -2), (0, 2), (-2, 0), (2, 0)
        ]
        grid = torch.arange(32, device=self.device)
        indices = []
        for dy, dx in shifts:
            yy = _reflect(grid + dy, 32)
            xx = _reflect(grid + dx, 32)
            base = yy[:, None] * 32 + xx[None, :]
            indices.append(base.flatten())
        self.views = torch.stack(indices)
        self.test_views = self.views[:5].contiguous()

        zoom_indices = []
        zoom_weights = []
        for scale in (0.90, 1.10):
            coords = (grid.float() - 15.5) * scale + 15.5
            lower = coords.floor().long()
            frac = coords - lower.float()
            a = _reflect(lower, 32)
            b = _reflect(lower + 1, 32)
            idx = torch.stack((
                a[:, None] * 32 + a[None, :],
                a[:, None] * 32 + b[None, :],
                b[:, None] * 32 + a[None, :],
                b[:, None] * 32 + b[None, :]
            ), dim=-1)
            weight = torch.stack((
                (1 - frac[:, None]) * (1 - frac[None, :]),
                (1 - frac[:, None]) * frac[None, :],
                frac[:, None] * (1 - frac[None, :]),
                frac[:, None] * frac[None, :]
            ), dim=-1)
            zoom_indices.append(idx.reshape(1024, 4))
            zoom_weights.append(weight.reshape(1024, 4, 1))
        self.zoom_indices = torch.stack(zoom_indices)
        self.zoom_weights = torch.stack(zoom_weights)

    def _transform(self, images, view_ids):
        b = len(images)
        flat = images.reshape(b, 1024, 3)
        indices = self.views.index_select(0, view_ids)
        return torch.gather(
            flat, 1, indices[:, :, None].expand(-1, -1, 3)
        ).reshape(b, 32, 32, 3)

    def _zoom(self, images, index):
        b = len(images)
        flat = images.reshape(b, 1024, 3)
        pixels = flat[:, self.zoom_indices[index], :]
        return (
            pixels.float() * self.zoom_weights[index]
        ).sum(2).reshape(b, 32, 32, 3)

    def _training_plan(self, n, generator):
        random_order = torch.rand(
            n, 12, device=self.device, generator=generator
        ).argsort(1) + 5
        small_order = torch.rand(
            n, 4, device=self.device, generator=generator
        ).argsort(1) + 1
        return [
            ("identity", None),
            ("shift", small_order[:, 0]),
            ("shift", small_order[:, 1]),
            ("shift", random_order[:, 0]),
            ("shift", small_order[:, 2]),
            ("zoom", 0),
            ("shift", small_order[:, 3]),
            ("shift", random_order[:, 1]),
            ("zoom", 1)
        ]

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _release(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _train_features(self, model, images, generator, deadline):
        n = len(images)
        features = torch.empty(
            n, model.output_dim, dtype=torch.float16, device=self.device
        )
        plan = self._training_plan(n, generator)
        plan = plan[:model.cfg["views"] // 2]
        batch = 32
        completed = 0
        durations = []

        for kind, params in plan:
            if completed and durations:
                estimate = max(durations[-1], sum(durations) / len(durations))
                if time.monotonic() + 1.25 * estimate >= deadline:
                    break

            start_time = time.monotonic()
            for start in range(0, n, batch):
                part = images[start:start + batch]
                b = len(part)
                if kind == "shift":
                    part = self._transform(part, params[start:start + b])
                elif kind == "zoom":
                    part = self._zoom(part, params)

                pair = torch.cat((part, part.flip(2)), dim=0)
                encoded = model.encode(pair)
                avg = (encoded[:b] + encoded[b:]).mul_(0.5)
                dest = features[start:start + b]
                if completed:
                    avg.add_(dest.float(), alpha=completed)
                    avg.mul_(1.0 / (completed + 1))
                dest.copy_(avg)

            self._sync()
            durations.append(time.monotonic() - start_time)
            completed += 1

        model.training_views = completed * 2
        return features

    def _compact_features(self, model, features):
        n = len(features)
        compact = torch.empty(
            n, model.compact_dim, dtype=torch.float16, device=self.device
        )
        for start in range(0, n, 128):
            compact[start:start + 128].copy_(
                model.compact(features[start:start + 128])
            )
        return compact

    def _gram_add(self, gram, features):
        n, d = features.shape
        row_chunk = min(n, 4096)
        col_chunk = 8192
        for j in range(0, d, col_chunk):
            f = features[:, j:j + col_chunk].contiguous()
            ft = f.T
            for i in range(0, n, row_chunk):
                product = _mm32(f[i:i + row_chunk], ft)
                gram[i:i + row_chunk].add_(product)
                del product
            del f, ft

    def _feature_energy(self, features):
        total = torch.zeros((), device=self.device, dtype=torch.float32)
        for start in range(0, len(features), 256):
            part = features[start:start + 256].float()
            total.add_(part.square().sum())
        return (total / len(features)).clamp_min_(1e-7)

    def _ridge(self, model, features, targets):
        n, d = features.shape
        device = self.device
        energy = self._feature_energy(features)
        kernel_scale = energy * model.cfg["quadratic"]
        compact = self._compact_features(model, features)
        self._release()

        gram = torch.zeros(n, n, dtype=torch.float32, device=device)
        self._gram_add(gram, compact)
        for i in range(0, n, 4096):
            gram[i:i + 4096].square_().mul_(kernel_scale)
        self._gram_add(gram, features)
        gram.diagonal().add_(energy * model.cfg["ridge"])

        self._release()
        info = torch.empty((), device=device, dtype=torch.int32)
        chol, info = torch.linalg.cholesky_ex(
            gram.T, upper=False, check_errors=False,
            out=(gram.T, info)
        )
        if info.item() != 0:
            raise RuntimeError("Regularized kernel factorization failed")

        rhs = torch.linalg.solve_triangular(
            chol, targets, upper=False
        )
        alpha = torch.linalg.solve_triangular(
            chol.T, rhs, upper=True
        ).contiguous()
        del chol, gram, rhs, info
        self._release()

        weights = torch.empty(
            d, targets.shape[1], device=device, dtype=torch.float32
        )
        for j in range(0, d, 4096):
            block = features[:, j:j + 4096].float()
            weights[j:j + 4096] = block.T @ alpha
            del block

        model.weights = weights
        model.alpha = alpha
        model.kernel_scale = kernel_scale
        model.support = compact

    def _stage_support(self):
        if self.device.type != "cuda":
            return
        resident = [
            model for model in self.models
            if model.support is not None and model.support.is_cuda
        ]
        if not resident:
            return

        total = torch.cuda.get_device_properties(self.device).total_memory
        reserve = max(4 * 1024 ** 3, int(0.10 * total))
        working = 27 * 1024 ** 3
        self._release()
        free, _ = torch.cuda.mem_get_info(self.device)
        for model in resident:
            if free >= working + reserve:
                break
            model.support = model.support.cpu()
            self._release()
            free, _ = torch.cuda.mem_get_info(self.device)

    def _restore_support(self):
        if self.device.type != "cuda":
            return
        self._release()
        for model in self.models:
            if model.support is not None and not model.support.is_cuda:
                model.support = model.support.to(self.device)

    def _predict_tensor(self, image):
        flat = image.reshape(1024, 3)
        shifted = flat[self.test_views].reshape(-1, 32, 32, 3)
        zoomed = (
            flat[self.zoom_indices].float() * self.zoom_weights
        ).sum(2).reshape(2, 32, 32, 3)
        base = torch.cat((shifted.float(), zoomed), dim=0)
        views = torch.cat((base, base.flip(2)), dim=0)

        score = self.models[0].scores(views)
        for model in self.models[1:]:
            score = score + model.scores(views)
        return score.argmax()

    def _prepare_inference(self):
        self._graph = None
        if self.device.type != "cuda":
            return
        self._single = torch.zeros(
            1, 32, 32, 3, dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._predict_tensor(self._single)
        stream.synchronize()

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._label = self._predict_tensor(self._single)

        torch.cuda.current_stream(self.device).wait_stream(stream)
        self._graph.replay()
        self._sync()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        self._graph = None
        self.models = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(1)

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8,
            device=self.device
        )
        labels = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )
        targets = torch.zeros(
            n, len(self.classes), dtype=torch.float32, device=self.device
        )
        targets.scatter_(1, labels[:, None], 1.0)
        targets.sub_(targets.mean(0, keepdim=True))

        self._make_views()
        durations = []
        ridge_durations = []
        finish_deadline = started + 4100.0

        for model_number, cfg in enumerate(self._configurations()):
            now = time.monotonic()
            if durations:
                estimate = max(
                    durations[-1], sum(durations) / len(durations)
                )
                if now + estimate * 1.20 + 60 > finish_deadline:
                    break

            model_started = time.monotonic()
            self._stage_support()
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed) + 104729 * model_number + 1729)
            sample_idx = torch.randperm(
                n, device=self.device, generator=generator
            )[:min(n, 4096)]
            sample = images.index_select(0, sample_idx)
            transforms = torch.randint(
                0, 5, (len(sample),), device=self.device, generator=generator
            )
            sample = self._transform(sample, transforms)
            flips = torch.rand(
                len(sample), device=self.device, generator=generator
            ) < 0.5
            sample = torch.where(
                flips[:, None, None, None], sample.flip(2), sample
            )

            model = _LocalKernel(cfg, self.device, generator)
            model.fit_dictionary(sample)
            model.fit_centering(sample[:min(2048, len(sample))])
            del sample, sample_idx, transforms, flips
            self._sync()
            self._release()

            ridge_reserve = (
                max(120.0, 1.50 * max(ridge_durations) + 30.0)
                if ridge_durations else 320.0
            )
            if self.models and time.monotonic() + ridge_reserve + 30 >= finish_deadline:
                del model
                break

            features = self._train_features(
                model, images, generator, finish_deadline - ridge_reserve
            )
            self._sync()
            self._release()

            ridge_started = time.monotonic()
            self._ridge(model, features, targets)
            del features
            model.generator = None
            self.models.append(model)
            self._sync()
            self._release()
            ridge_durations.append(time.monotonic() - ridge_started)
            durations.append(time.monotonic() - model_started)

        del images, labels, targets
        self._release()
        self._restore_support()
        self._prepare_inference()
        return self

    @torch.inference_mode()
    def predict(self, X):
        array = np.asarray(X)
        if len(array) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        result = np.empty(len(array), dtype=np.int64)
        if self._graph is not None:
            if len(array) == 1:
                self._single.copy_(
                    torch.from_numpy(np.ascontiguousarray(array))
                )
                self._graph.replay()
                result[0] = self._label.item()
            else:
                for start in range(0, len(array), 128):
                    part = torch.as_tensor(
                        np.ascontiguousarray(array[start:start + 128]),
                        dtype=torch.uint8, device=self.device
                    )
                    out = torch.empty(
                        len(part), dtype=torch.long, device=self.device
                    )
                    for i in range(len(part)):
                        self._single.copy_(part[i:i + 1])
                        self._graph.replay()
                        out[i].copy_(self._label)
                    result[start:start + len(part)] = out.cpu().numpy()
        else:
            for i in range(len(array)):
                image = torch.as_tensor(
                    np.ascontiguousarray(array[i:i + 1]),
                    dtype=torch.uint8, device=self.device
                )
                result[i] = self._predict_tensor(image).item()
        return self.classes[result]
