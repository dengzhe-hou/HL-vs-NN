import math
import time
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-9):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min_(eps))


def _reflect(x, size):
    period = 2 * (size - 1)
    x = x.remainder(period)
    return torch.minimum(x, period - x)


def _patch_indices(size, width, device):
    p = torch.arange(size, device=device)
    d = torch.arange(width, device=device) - width // 2
    a = _reflect(p[:, None] + d[None, :], size)
    return (a[:, None, :, None] * size + a[None, :, None, :]).reshape(
        size * size, width * width
    )


def _pool_matrix(size, out_size, sigma, device):
    x = torch.arange(size, device=device, dtype=torch.float32)
    c = torch.arange(out_size, device=device, dtype=torch.float32)
    c = (c + 0.5) * (size / out_size) - 0.5
    w = torch.exp(-0.5 * ((x[None, :] - c[:, None]) / sigma).square())
    w = w / w.sum(1, keepdim=True)
    return (w[:, None, :, None] * w[None, :, None, :]).reshape(
        out_size * out_size, size * size
    ).half()


def _random_rows(x, count, generator):
    if len(x) <= count:
        return x
    indices = torch.randperm(
        len(x), device=x.device, generator=generator
    )[:count]
    return x.index_select(0, indices)


def _mm32(a, b):
    if a.device.type == "cuda" and a.dtype == torch.float16:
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
            cov = (cov + cov.T) * 0.5
            vals, vecs = torch.linalg.eigh(cov)
            vals = vals[-k:].flip(0).clamp_min_(0)
            vecs = vecs[:, -k:].flip(1)
        else:
            r = min(d, n, k + 80)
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
            small = (small + small.T) * 0.5
            vals, u = torch.linalg.eigh(small)
            vals = vals[-k:].flip(0).clamp_min_(0)
            vecs = q @ u[:, -k:].flip(1)
        floor = vals.mean().clamp_min(1e-9) * self.regularization
        scale = (vals + floor).clamp_min_(1e-9).pow(-0.5 * self.exponent)
        scale = scale / torch.sqrt(
            (vals * scale.square()).mean().clamp_min(1e-8)
        )
        proj = (vecs * scale[None, :]).clamp_(-2000, 2000)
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
        ids = torch.randperm(n, device=x.device, generator=generator)[:k]
        centers = x.index_select(0, ids)
        xh = x.half()
        chunk = min(16384, max(2048, 25165824 // k))
        for _ in range(self.iterations):
            accum = torch.zeros_like(centers)
            counts = torch.zeros(k, device=x.device)
            ct = centers.half().T.contiguous()
            for start in range(0, n, chunk):
                part = xh[start:start + chunk]
                assignment = (part @ ct).argmax(1)
                accum.index_add_(0, assignment, x[start:start + chunk])
                counts.index_add_(
                    0, assignment, torch.ones(len(part), device=x.device)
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
        sample = _random_rows(xh, 6144, generator)
        sim = (sample @ self.centers).float()
        sim.sub_(sim.amax(1, keepdim=True))
        target = math.log(max(1.001, min(self.perplexity, k * 0.75)))
        lo, hi = 0.5, 120.0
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
        sim = x.half() @ self.centers
        return torch.softmax(
            sim * self.beta, dim=-1, dtype=torch.float32
        ).half()


class _Fisher:
    def __init__(self, components, dims, size, device):
        self.k = components
        self.dims = dims
        spatial = _pool_matrix(size, 2, 0.275 * size, device).float()
        global_pool = torch.full(
            (1, size * size), 1.0 / (size * size), device=device
        )
        self.pool = torch.cat((global_pool, spatial), 0)
        self.regions = 5

    def fit(self, x, generator):
        x = x[:, :self.dims].float()
        self.dims = x.shape[1]
        self.location = x.mean(0)
        self.scale = x.std(0, unbiased=False).clamp_min_(1e-4)
        x = ((x - self.location) / self.scale).clamp_(-6, 6)
        n = len(x)
        self.k = min(self.k, n)
        initial = _SphericalDictionary(self.k, 3, 9).fit(x, generator)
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
        self.invstd = var.rsqrt()
        self.invvar = var.reciprocal()
        self.invweight = weights.rsqrt()
        self.a = (means * self.invvar).T.contiguous()
        self.b = (-0.5 * self.invvar).T.contiguous()
        self.c = weights.log() - 0.5 * (
            means.square() * self.invvar + var.log()
        ).sum(1)
        self.output_dim = self.regions * self.k * self.dims * 2
        return self

    def encode(self, x):
        b, n, _ = x.shape
        x = ((x[..., :self.dims].float() - self.location) / self.scale)
        x = x.clamp(-6, 6)
        xx = x.square()
        q = torch.softmax(x @ self.a + xx @ self.b + self.c, dim=-1)
        weighted = q.transpose(1, 2)[:, None] * self.pool[None, :, None, :]
        weighted = weighted.reshape(b, self.regions * self.k, n)
        mass = weighted.sum(-1).reshape(b, self.regions, self.k, 1)
        moments = torch.bmm(weighted, torch.cat((x, xx), dim=2))
        moments = moments.reshape(b, self.regions, self.k, 2 * self.dims)
        first_raw, second_raw = moments.split(self.dims, dim=-1)
        first = (first_raw - mass * self.means) * self.invstd
        second = (
            (second_raw - 2 * self.means * first_raw
             + mass * self.means.square()) * self.invvar - mass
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
        self.mode = config["mode"]
        self.indices = [
            _patch_indices(size, width, device)
            for size, width in zip((32, 16, 8, 4), config["widths"])
        ]
        self.down = [
            _pool_matrix(s, s // 2, config["blur"], device)
            for s in (32, 16, 8)
        ]
        self.spatial = [
            _pool_matrix(s, bins, config["spatial"] * s / bins, device)
            for s, bins in ((16, 4), (8, 3), (4, 2))
        ]
        self.patch_pca = []
        self.map_pca = []
        self.dicts = []
        self.fishers = {}
        self.centers = None
        self.weights = None
        self.projection = None
        self.feature_mean = None
        self.reference = None
        self.covdim = config["covdim"]
        if self.mode >= 2:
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
        if self.mode == 2:
            grad = grad.square() / magnitude[..., None]
        else:
            grad = grad.pow(3) / (magnitude.square()[..., None] + 1e-5)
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
            if self.mode >= 2:
                contrast = p[..., :3].square().mean((2, 3), keepdim=True)
            else:
                contrast = p.square().mean((2, 3), keepdim=True)
            p = p * torch.rsqrt(contrast + self.cfg["contrast"] ** 2)
            p = p + dc * self.cfg["dc"]
        return p.flatten(2)

    def _descriptor(self, x, stage):
        return _unit(
            self.patch_pca[stage].transform(self._patches(x, stage))
        )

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

    def _covariance(self, maps, stage):
        d = self.covdims[stage]
        x = maps[..., :d].float()
        x = x - 0.45 * x.mean(1, keepdim=True)
        x = _unit(x)
        cov = torch.bmm(x.transpose(1, 2), x)
        cov = cov.flatten(1).index_select(1, self.triangles[stage])
        cov = cov.sign() * cov.abs().sqrt()
        return _unit(cov)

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
        self.covdims = {}
        self.triangles = {}
        for stage in range(4):
            patches = self._sample_patches(
                maps, stage, (147456, 139264, 131072, 81920)[stage]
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
                (21, 19, 17, 15)[stage]
            ).fit(z, self.generator)
            self.dicts.append(dictionary)
            if stage in (1, 2):
                fisher = _Fisher(
                    self.cfg["fisher_k"], self.cfg["fisher_d"],
                    (16, 8)[stage - 1], self.device
                ).fit(z, self.generator)
                self.fishers[stage] = fisher
            del z
            if stage == 3:
                break

            sample_parts = []
            positions = (256, 64, 16)[stage]
            per_image = min(
                positions, max(1, math.ceil(65536 / len(maps)))
            )
            for start in range(0, len(maps), 48):
                part = maps[start:start + 48]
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
            del sample_parts, desc, q, pooled, chosen
            mpca = _PCA(
                self.cfg["mapdims"][stage],
                self.cfg["mapwhiten"], 0.08
            ).fit(pooled_sample, self.generator)
            self.map_pca.append(mpca)
            del pooled_sample

            if stage in (1, 2):
                d = min(mpca.dims, self.covdim)
                self.covdims[stage] = d
                tri = torch.triu_indices(d, d, device=self.device)
                self.triangles[stage] = tri[0] * d + tri[1]

            next_maps = []
            for start in range(0, len(maps), 48):
                part = maps[start:start + 48]
                desc = self._descriptor(part, stage)
                q = dictionary.probabilities(desc)
                next_maps.append(self._map(q, stage))
            maps = torch.cat(next_maps, dim=0)
            del next_maps, desc, q

        self.output_dim = (
            16 * self.dicts[1].count
            + 9 * self.dicts[2].count
            + 4 * self.dicts[3].count
            + self.fishers[1].output_dim
            + self.fishers[2].output_dim
            + sum(len(t) for t in self.triangles.values())
        )
        self.padded_dim = ((self.output_dim + 127) // 128) * 128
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
                if stage in (1, 2):
                    blocks.append(self._covariance(maps, stage))
        return blocks

    def fit_centering(self, images):
        sums = None
        for start in range(0, len(images), 48):
            blocks = self._raw_blocks(images[start:start + 48])
            if sums is None:
                sums = [x.sum(0) for x in blocks]
            else:
                for s, x in zip(sums, blocks):
                    s.add_(x.sum(0))
        self.centers = [s / len(images) for s in sums]
        norm = math.sqrt(sum(self.cfg["weights"]))
        self.block_scales = [
            math.sqrt(w) / norm for w in self.cfg["weights"]
        ]
        return self

    def encode(self, images):
        blocks = self._raw_blocks(images)
        result = [
            _unit(x - center) * scale
            for x, center, scale in zip(
                blocks, self.centers, self.block_scales
            )
        ]
        if self.padded_dim != self.output_dim:
            result.append(torch.zeros(
                len(images), self.padded_dim - self.output_dim,
                device=self.device, dtype=torch.float32
            ))
        return torch.cat(result, dim=1)

    def aggregate(self, views, batch_size, view_weights):
        x = self.encode(views)
        x = x.reshape(batch_size, len(view_weights), self.padded_dim)
        return (x * view_weights[None, :, None]).sum(1)

    def normalize(self, x):
        x = x - self.feature_mean
        return x * torch.rsqrt(
            x.square().sum(1, keepdim=True).clamp_min_(1e-8)
        )


class Classifier:
    def __init__(self):
        self.models = []
        self.classes = None
        self._graph = None
        self.joint = []
        self.mix = None

    def _configurations(self):
        return [
            dict(
                mode=0,
                widths=(5, 3, 3, 3),
                contrast=0.055, dc=1.25, blur=1.10, spatial=0.55,
                dims=(64, 160, 192, 192),
                mapdims=(128, 192, 192),
                whiten=(0.88, 0.66, 0.58, 0.54),
                mapwhiten=0.18,
                reg=(0.055, 0.10, 0.11, 0.12),
                counts=(384, 2048, 6144, 4096),
                perplexity=(10, 24, 38, 32),
                power=0.5, fisher_k=64, fisher_d=48, covdim=112,
                weights=(1.10, 0.69, 0.31, 1.65, 0.82, 0.44, 1.30),
                ridge=0.085, view_set=0
            ),
            dict(
                mode=1,
                widths=(3, 3, 3, 2),
                contrast=0.042, dc=1.8, blur=0.96, spatial=0.54,
                dims=(27, 160, 192, 192),
                mapdims=(128, 192, 192),
                whiten=(0.92, 0.72, 0.65, 0.58),
                mapwhiten=0.25,
                reg=(0.045, 0.085, 0.10, 0.12),
                counts=(384, 2048, 6144, 4096),
                perplexity=(8, 18, 32, 25),
                power=0.5, fisher_k=64, fisher_d=48, covdim=112,
                weights=(1.25, 0.76, 0.32, 1.62, 0.88, 0.46, 1.16),
                ridge=0.080, view_set=1
            ),
            dict(
                mode=2,
                widths=(4, 3, 3, 3),
                contrast=0.058, dc=1.2, blur=1.18, spatial=0.60,
                dims=(80, 160, 192, 192),
                mapdims=(128, 192, 192),
                whiten=(0.72, 0.63, 0.54, 0.48),
                mapwhiten=0.15,
                reg=(0.075, 0.12, 0.15, 0.16),
                counts=(512, 2048, 6144, 4096),
                perplexity=(14, 30, 48, 40),
                power=0.47, fisher_k=64, fisher_d=48, covdim=112,
                weights=(1.0, 0.82, 0.35, 1.70, 0.94, 0.48, 1.30),
                ridge=0.095, view_set=2
            ),
            dict(
                mode=0,
                widths=(6, 3, 2, 3),
                contrast=0.075, dc=0.85, blur=1.30, spatial=0.58,
                dims=(80, 192, 192, 192),
                mapdims=(144, 192, 192),
                whiten=(0.82, 0.58, 0.52, 0.48),
                mapwhiten=0.12,
                reg=(0.075, 0.13, 0.14, 0.16),
                counts=(512, 2048, 6144, 4096),
                perplexity=(17, 36, 52, 40),
                power=0.5, fisher_k=64, fisher_d=48, covdim=112,
                weights=(1.12, 0.72, 0.36, 1.62, 0.92, 0.52, 1.25),
                ridge=0.105, view_set=0
            ),
            dict(
                mode=3,
                widths=(3, 3, 3, 3),
                contrast=0.045, dc=1.45, blur=1.03, spatial=0.50,
                dims=(64, 176, 208, 192),
                mapdims=(144, 192, 192),
                whiten=(0.78, 0.69, 0.60, 0.52),
                mapwhiten=0.21,
                reg=(0.065, 0.095, 0.12, 0.14),
                counts=(512, 2048, 6144, 4096),
                perplexity=(11, 23, 35, 30),
                power=0.48, fisher_k=64, fisher_d=48, covdim=112,
                weights=(1.12, 0.80, 0.35, 1.70, 0.92, 0.45, 1.22),
                ridge=0.09, view_set=1
            ),
            dict(
                mode=1,
                widths=(4, 3, 3, 2),
                contrast=0.065, dc=1.05, blur=1.22, spatial=0.63,
                dims=(48, 176, 192, 192),
                mapdims=(144, 192, 192),
                whiten=(0.86, 0.62, 0.56, 0.50),
                mapwhiten=0.16,
                reg=(0.065, 0.12, 0.14, 0.14),
                counts=(512, 2048, 6144, 4096),
                perplexity=(15, 32, 46, 36),
                power=0.46, fisher_k=64, fisher_d=48, covdim=112,
                weights=(1.05, 0.76, 0.39, 1.72, 0.92, 0.50, 1.28),
                ridge=0.10, view_set=2
            )
        ]

    def _make_views(self):
        device = self.device
        grid = torch.arange(32, device=device)
        shifts = [
            (0, 0), (-1, -1), (1, 1), (-1, 1), (1, -1),
            (-2, 0), (2, 0), (0, -2), (0, 2),
            (-2, -2), (2, 2), (-2, 2), (2, -2),
            (-3, 0), (3, 0), (0, -3), (0, 3)
        ]
        indices = []
        for dy, dx in shifts:
            yy = _reflect(grid + dy, 32)
            xx = _reflect(grid + dx, 32)
            base = yy[:, None] * 32 + xx[None, :]
            indices.extend((base.flatten(), base.flip(1).flatten()))
        self.views = torch.stack(indices)

        self.view_groups = []
        for group in range(3):
            if group == 0:
                selected = list(range(9))
            elif group == 1:
                selected = [0, 1, 2, 3, 4, 9, 10, 11, 12]
            else:
                selected = [0, 1, 2, 3, 4, 13, 14, 15, 16]
            ids = [
                i for s in selected for i in (2 * s, 2 * s + 1)
            ]
            idx = torch.tensor(ids, device=device, dtype=torch.long)
            self.view_groups.append(
                self.views.index_select(0, idx).contiguous()
            )

        self.zoom_groups = []
        axis = torch.arange(32, device=device, dtype=torch.float32) - 15.5
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        for transforms in (
            ((0.89, 0.0), (1.075, 0.0)),
            ((0.92, -5.0), (0.92, 5.0)),
            ((0.88, 0.0), (0.96, 6.0))
        ):
            all_ids = []
            all_weights = []
            for scale, angle in transforms:
                theta = angle * math.pi / 180.0
                c = math.cos(theta) * scale
                s = math.sin(theta) * scale
                fy = _reflect(c * yy + s * xx + 15.5, 32)
                fx = _reflect(c * xx - s * yy + 15.5, 32)
                y0 = fy.floor().long()
                x0 = fx.floor().long()
                y1 = (y0 + 1).clamp_max(31)
                x1 = (x0 + 1).clamp_max(31)
                dy = fy - y0
                dx = fx - x0
                ids = torch.stack((
                    y0 * 32 + x0, y0 * 32 + x1,
                    y1 * 32 + x0, y1 * 32 + x1
                ), -1)
                weights = torch.stack((
                    (1 - dy) * (1 - dx), (1 - dy) * dx,
                    dy * (1 - dx), dy * dx
                ), -1)
                all_ids.extend((ids.reshape(-1, 4), ids.flip(1).reshape(-1, 4)))
                all_weights.extend((
                    weights.reshape(-1, 4), weights.flip(1).reshape(-1, 4)
                ))
            self.zoom_groups.append((
                torch.stack(all_ids).contiguous(),
                torch.stack(all_weights).contiguous()
            ))

        weights = [1.7, 1.7] + [1.0] * 8 + [0.68] * 8 + [0.75] * 4
        self.view_weights = torch.tensor(
            weights, device=device, dtype=torch.float32
        )
        self.view_weights /= self.view_weights.sum()

    def _transform(self, images, view_ids):
        b = len(images)
        flat = images.reshape(b, 1024, 3)
        indices = self.views.index_select(0, view_ids)
        return torch.gather(
            flat, 1, indices[:, :, None].expand(-1, -1, 3)
        ).reshape(b, 32, 32, 3)

    def _augment(self, images, group):
        b = len(images)
        flat = images.reshape(b, 1024, 3)
        shifted = flat[:, self.view_groups[group], :].float()
        ids, weights = self.zoom_groups[group]
        zoom = flat[:, ids, :].float()
        zoom = (zoom * weights[None, :, :, :, None]).sum(3)
        return torch.cat((shifted, zoom), 1).reshape(-1, 32, 32, 3)

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _clear(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

    def _train_features(self, model, images):
        n = len(images)
        device = self.device
        features = torch.empty(
            n, model.padded_dim, device=device, dtype=torch.float16
        )
        group = model.cfg["view_set"]
        batch = 4 if device.type == "cuda" else 1

        def compute(part):
            views = self._augment(part, group)
            return model.aggregate(views, len(part), self.view_weights)

        graph = None
        if device.type == "cuda" and n >= batch:
            buf = images[:batch].clone()
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    out = compute(buf)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = compute(buf)
            torch.cuda.current_stream(device).wait_stream(stream)

        for start in range(0, n, batch):
            part = images[start:start + batch]
            if graph is not None and len(part) == batch:
                buf.copy_(part)
                graph.replay()
                features[start:start + batch].copy_(out)
            else:
                features[start:start + len(part)].copy_(compute(part))
        self._sync()
        if graph is not None:
            del graph, buf, out, stream

        mean = torch.zeros(
            model.padded_dim, device=device, dtype=torch.float32
        )
        for i in range(0, n, 512):
            mean.add_(features[i:i + 512].sum(0, dtype=torch.float32))
        model.feature_mean = mean / n
        for i in range(0, n, 512):
            part = features[i:i + 512]
            part.copy_(model.normalize(part.float()))
        return features

    def _gram(self, features):
        n, d = features.shape
        gram = torch.zeros(
            n, n, dtype=torch.float32, device=features.device
        )
        for j in range(0, d, 8192):
            f = features[:, j:j + 8192].contiguous()
            for i in range(0, n, 4096):
                stop = min(i + 4096, n)
                product = _mm32(f[i:stop], f[:stop].T)
                gram[i:stop, :stop].add_(product)
                del product
            del f
        for i in range(0, n, 4096):
            stop = min(i + 4096, n)
            if i:
                gram[:i, i:stop].copy_(gram[i:stop, :i].T)
            diagonal_block = gram[i:stop, i:stop]
            diagonal_block.copy_(
                (diagonal_block + diagonal_block.T) * 0.5
            )
        return gram

    def _compress(self, model, features, gram, generator, rank):
        n, d = features.shape
        rank = min(rank, n - 1, d)
        if rank < 8:
            return
        device = self.device
        gaussian = torch.randn(
            n, rank, device=device, dtype=torch.float32, generator=generator
        )
        q = gram @ gaussian
        del gaussian
        q = torch.linalg.qr(q, mode="reduced").Q.contiguous()
        gq = gram @ q
        small = q.T @ gq
        small = (small + small.T) * 0.5
        small.diagonal().add_(
            small.diagonal().mean().clamp_min(1e-6) * 2e-5
        )
        chol = torch.linalg.cholesky(small)
        coefficient = torch.linalg.solve_triangular(
            chol, q.T, upper=False
        ).T.contiguous()
        projected = torch.linalg.solve_triangular(
            chol, gq.T, upper=False
        ).T.contiguous()
        del q, gq, small, chol
        model.reference = _unit(projected).half().contiguous()
        del projected

        projection = torch.empty(
            d, rank, device=device, dtype=torch.float16
        )
        coefficient = coefficient.half()
        for j in range(0, d, 4096):
            block = features[:, j:j + 4096].contiguous()
            projection[j:j + len(block.T)].copy_(
                _mm32(block.T, coefficient)
            )
            del block
        model.projection = projection

    def _factor_solve(self, gram, targets, reg, validation):
        gram.diagonal().add_(reg)
        info = torch.empty(
            (), device=gram.device, dtype=torch.int32
        )
        factor, info = torch.linalg.cholesky_ex(
            gram.T, upper=False, check_errors=False,
            out=(gram.T, info)
        )
        if info.item() != 0:
            raise RuntimeError("Regularized kernel factorization failed")
        tmp = torch.linalg.solve_triangular(
            factor, targets, upper=False
        )
        alpha = torch.linalg.solve_triangular(
            factor.T, tmp, upper=True
        )
        if validation:
            bottom = factor[-validation:, -validation:]
            heldout = targets[-validation:] - bottom @ tmp[-validation:]
        else:
            heldout = None
        return alpha, heldout

    def _linear_fit(self, model, features, targets, generator, validation, rank):
        gram = self._gram(features)
        if rank:
            self._compress(model, features, gram, generator, rank)
            self._clear()
        reg = gram.diagonal().mean() * model.cfg["ridge"]
        alpha, heldout = self._factor_solve(
            gram, targets, reg, validation
        )
        del gram
        n, d = features.shape
        weights = torch.empty(
            d, targets.shape[1], device=self.device, dtype=torch.float32
        )
        for j in range(0, d, 4096):
            block = features[:, j:j + 4096].float()
            weights[j:j + block.shape[1]].copy_(block.T @ alpha)
            del block
        model.weights = weights
        return heldout

    def _joint_gram(self):
        n = len(self.models[0].reference)
        gram = torch.zeros(
            n, n, device=self.device, dtype=torch.float32
        )
        for model in self.models:
            ref = model.reference
            for i in range(0, n, 4096):
                stop = min(i + 4096, n)
                block = _mm32(ref[i:stop], ref[:stop].T)
                gram[i:stop, :stop].add_(block)
                del block
        gram.mul_(1.0 / len(self.models))
        for i in range(0, n, 4096):
            stop = min(i + 4096, n)
            if i:
                gram[:i, i:stop].copy_(gram[i:stop, :i].T)
            block = gram[i:stop, i:stop]
            block.copy_((block + block.T) * 0.5)
        return gram

    def _poly(self, x, quadratic, cubic):
        return x * (1.0 + x * (quadratic + cubic * x))

    def _fit_joint(self, targets, validation, deadline):
        scores = []
        if not self.models or any(
            m.reference is None for m in self.models
        ):
            return scores
        if time.monotonic() + 85 > deadline:
            return scores
        gram = self._joint_gram()
        n = len(gram)
        settings = [
            (1.15, 0.40, 0.32),
            (3.20, 1.40, 0.18),
            (0.40, 0.10, 0.68)
        ]
        durations = []
        for quadratic, cubic, ridge in settings:
            if durations and (
                time.monotonic() + max(durations) * 1.6 + 15 > deadline
            ):
                break
            start = time.monotonic()
            kernel = torch.empty_like(gram)
            for i in range(0, n, 2048):
                x = gram[i:i + 2048]
                kernel[i:i + len(x)].copy_(
                    self._poly(x, quadratic, cubic)
                )
            alpha, pred = self._factor_solve(
                kernel, targets, ridge, validation
            )
            self.joint.append((quadratic, cubic, alpha.contiguous()))
            scores.append(pred)
            del kernel
            self._sync()
            durations.append(time.monotonic() - start)
        del gram
        return scores

    def _fit_mix(self, predictions, targets, validation):
        count = len(predictions)
        linear_count = len(self.models)
        joint_count = count - linear_count
        prior = torch.zeros(count, device=self.device, dtype=torch.float64)
        linear_mass = 0.68 if joint_count else 1.0
        prior[:linear_count] = linear_mass / linear_count
        if joint_count:
            prior[linear_count:] = (1.0 - linear_mass) / joint_count
        if validation < 64:
            self.mix = prior.float()
            return
        x = torch.stack(
            [p.reshape(-1) for p in predictions], dim=1
        ).double()
        y = targets[-validation:].reshape(-1).double()
        gram = x.T @ x
        rhs = x.T @ y
        penalty = gram.diagonal().mean() * 0.018
        gram.diagonal().add_(penalty)
        rhs.add_(prior * penalty)
        active = list(range(count))
        solution = torch.zeros_like(prior)
        while active:
            idx = torch.tensor(active, device=self.device, dtype=torch.long)
            a = gram.index_select(0, idx).index_select(1, idx)
            b = rhs.index_select(0, idx)
            w = torch.linalg.solve(a, b)
            value, index = w.min(0)
            if value.item() >= 0:
                solution.index_copy_(0, idx, w)
                break
            active.pop(index.item())
        if not active:
            solution = prior
        solution = solution / solution.sum().clamp_min(1e-9)
        self.mix = (0.85 * solution + 0.15 * prior).float()

    def _predict_tensor(self, image):
        views = {}
        score = None
        similarities = None
        for index, model in enumerate(self.models):
            group = model.cfg["view_set"]
            if group not in views:
                views[group] = self._augment(image, group)
            features = model.aggregate(views[group], 1, self.view_weights)
            features = model.normalize(features)
            linear = (features @ model.weights).squeeze(0)
            if score is None:
                score = self.mix[index] * linear
            else:
                score = score + self.mix[index] * linear

            if self.joint:
                embedded = _unit(
                    (features.half() @ model.projection).float()
                )
                similarity = (
                    embedded.half() @ model.reference.T
                ).float()
                if similarities is None:
                    similarities = similarity
                else:
                    similarities = similarities + similarity
        if self.joint:
            similarities = similarities * (1.0 / len(self.models))
            for j, (quadratic, cubic, alpha) in enumerate(self.joint):
                kernel = self._poly(similarities, quadratic, cubic)
                pred = (kernel @ alpha).squeeze(0)
                score = score + self.mix[len(self.models) + j] * pred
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
            for _ in range(4):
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
        deadline = started + 4110
        self._graph = None
        self.models = []
        self.joint = []
        self.mix = None
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            self._clear()

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        rng = np.random.default_rng(int(seed))
        order = rng.permutation(n)
        images = torch.as_tensor(
            np.ascontiguousarray(np.asarray(X_train)[order]),
            dtype=torch.uint8, device=self.device
        )
        labels = torch.as_tensor(
            labels[order].copy(), dtype=torch.long, device=self.device
        )
        targets = torch.zeros(
            n, len(self.classes), dtype=torch.float32, device=self.device
        )
        targets.scatter_(1, labels[:, None], 1.0)
        targets.sub_(targets.mean(0, keepdim=True))

        self._make_views()
        validation = min(3072, n // 10)
        if validation < 64:
            validation = 0
        durations = []
        predictions = []
        rank = min(2304, max(0, n // 4))
        rank = (rank // 32) * 32
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            usable = free - reserve
            if usable < 29 * 1024 ** 3:
                rank = min(rank, 1536)
        else:
            rank = min(rank, 512)

        for number, cfg in enumerate(self._configurations()):
            if durations:
                estimate = max(durations[-1], sum(durations) / len(durations))
                if time.monotonic() + estimate * 1.35 + 230 > deadline:
                    break
                if self.device.type == "cuda":
                    self._clear()
                    free, total = torch.cuda.mem_get_info(self.device)
                    reserve = max(4 * 1024 ** 3, int(total * 0.10))
                    need = (
                        2 * n * 180224 + 4 * n * n
                        + 2 * 180224 * rank
                        + 4 * 1024 ** 3
                    )
                    if free - reserve < need:
                        break
            model_start = time.monotonic()
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed) + 104729 * number + 1729)
            sample_idx = torch.randperm(
                n, device=self.device, generator=generator
            )[:min(n, 5120)]
            sample = images.index_select(0, sample_idx)
            transforms = torch.randint(
                0, 18, (len(sample),), device=self.device, generator=generator
            )
            sample = self._transform(sample, transforms)
            model = _LocalKernel(cfg, self.device, generator)
            model.fit_dictionary(sample)
            model.fit_centering(sample[:min(2304, len(sample))])
            del sample, sample_idx, transforms
            self._clear()

            features = self._train_features(model, images)
            self._clear()
            pred = self._linear_fit(
                model, features, targets, generator, validation, rank
            )
            predictions.append(pred)
            del features
            model.generator = None
            self.models.append(model)
            self._clear()
            durations.append(time.monotonic() - model_start)

        del images, labels
        self._clear()
        joint_predictions = self._fit_joint(targets, validation, deadline)
        predictions.extend(joint_predictions)
        self._fit_mix(predictions, targets, validation)
        if not self.joint:
            for model in self.models:
                model.projection = None
                model.reference = None
        del predictions, joint_predictions, targets
        self._clear()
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
                for start in range(0, len(array), 256):
                    part = torch.as_tensor(
                        np.ascontiguousarray(array[start:start + 256]),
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
