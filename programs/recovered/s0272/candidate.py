import math
import time
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-8):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min_(eps))


def _reflect(x, size):
    period = 2 * (size - 1)
    x = x.remainder(period)
    return torch.minimum(x, period - x)


def _indices(size, width, device):
    p = torch.arange(size, device=device)
    d = torch.arange(width, device=device) - width // 2
    a = _reflect(p[:, None] + d[None, :], size)
    return (a[:, None, :, None] * size + a[None, :, None, :]).reshape(
        size * size, width * width
    )


def _pool(size, output, sigma, device):
    x = torch.arange(size, device=device, dtype=torch.float32)
    c = (torch.arange(output, device=device, dtype=torch.float32) + 0.5)
    c = c * (size / output) - 0.5
    w = torch.exp(-0.5 * ((x[None] - c[:, None]) / sigma).square())
    w = w / w.sum(1, keepdim=True)
    return (w[:, None, :, None] * w[None, :, None, :]).reshape(
        output * output, size * size
    ).half()


def _sample(x, count, generator):
    if len(x) <= count:
        return x
    idx = torch.randperm(
        len(x), device=x.device, generator=generator
    )[:count]
    return x.index_select(0, idx)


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
        n, d = x.shape
        k = min(self.dims, d, max(1, n - 1))
        x = x.float()
        mean = x.mean(0)
        x.sub_(mean)
        if d <= 896 or k * 2 >= d:
            cov = (x.T @ x) / max(1, n - 1)
            vals, vecs = torch.linalg.eigh(cov)
            vals = vals[-k:].flip(0).clamp_min_(0)
            vecs = vecs[:, -k:].flip(1)
        else:
            r = min(d, k + 64)
            q = torch.randn(
                d, r, device=x.device, dtype=torch.float32,
                generator=generator
            )
            q = torch.linalg.qr(q, mode="reduced").Q
            for _ in range(4):
                q = torch.linalg.qr(x.T @ (x @ q), mode="reduced").Q
            z = x @ q
            cov = (z.T @ z) / max(1, n - 1)
            vals, v = torch.linalg.eigh(cov)
            vals = vals[-k:].flip(0).clamp_min_(0)
            vecs = q @ v[:, -k:].flip(1)

        floor = vals.mean().clamp_min(1e-10) * self.regularization
        scale = (vals + floor).clamp_min_(1e-10).pow(-0.5 * self.exponent)
        scale = scale / (vals * scale.square()).mean().clamp_min(1e-10).sqrt()
        self.proj = (vecs * scale[None]).contiguous().half()
        self.bias = -(mean @ self.proj.float())
        self.dims = k
        return self

    def transform(self, x):
        return (x.half() @ self.proj).float() + self.bias


class _Dictionary:
    def __init__(self, count, perplexity, iterations):
        self.count = count
        self.perplexity = perplexity
        self.iterations = iterations

    def fit(self, x, generator):
        x = _unit(x.float())
        n, d = x.shape
        k = min(n, self.count)
        self.count = k
        centers = _sample(x, k, generator).clone()
        xh = x.half()
        chunk = min(8192, max(1024, 16777216 // k))

        for iteration in range(self.iterations):
            accum = torch.zeros_like(centers)
            counts = torch.zeros(k, device=x.device)
            ct = centers.T.contiguous().half()
            for start in range(0, n, chunk):
                part = xh[start:start + chunk]
                labels = (part @ ct).argmax(1)
                accum.index_add_(0, labels, x[start:start + chunk])
                counts.index_add_(
                    0, labels, torch.ones(len(labels), device=x.device)
                )
            replacements = torch.randint(
                n, (k,), device=x.device, generator=generator
            )
            centers = _unit(torch.where(
                (counts > 0)[:, None], accum,
                x.index_select(0, replacements)
            ))

        self.centers = centers.T.contiguous().half()
        sample = _sample(xh, 4096, generator)
        sim = (sample @ self.centers).float()
        sim.sub_(sim.amax(1, keepdim=True))
        target = math.log(max(1.01, min(self.perplexity, k * 0.75)))
        lo, hi = 1.0, 120.0
        for _ in range(13):
            mid = 0.5 * (lo + hi)
            z = sim * mid
            p = torch.softmax(z, dim=1)
            entropy = (
                torch.logsumexp(z, 1) - (p * z).sum(1)
            ).mean().item()
            if entropy > target:
                lo = mid
            else:
                hi = mid
        self.beta = 0.5 * (lo + hi)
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
        local = _pool(size, 2, 0.29 * size, device).float()
        global_pool = torch.full(
            (1, size * size), 1.0 / (size * size), device=device
        )
        self.pool = torch.cat((global_pool, local), 0)
        self.regions = 5

    def fit(self, x, generator):
        x = x[:, :self.dims].float()
        self.dims = x.shape[1]
        self.location = x.mean(0)
        self.scale = x.std(0, unbiased=False).clamp_min_(1e-3)
        x = ((x - self.location) / self.scale).clamp_(-6, 6)
        n = len(x)
        self.k = min(n, self.k)
        init = _Dictionary(self.k, 3, 9).fit(x, generator)
        labels = (_unit(x).half() @ init.centers).argmax(1)
        q = torch.zeros(n, self.k, device=x.device)
        q.scatter_(1, labels[:, None], 1.0)
        xx = x.square()

        for iteration in range(20):
            mass = q.sum(0).clamp_min_(1e-4)
            means = (q.T @ x) / mass[:, None]
            var = (q.T @ xx) / mass[:, None] - means.square()
            var = (0.97 * var + 0.03).clamp_(0.12, 5.0)
            weights = (mass + 2.0) / (n + 2.0 * self.k)
            inv = var.reciprocal()
            a = (means * inv).T.contiguous()
            b = (-0.5 * inv).T.contiguous()
            c = weights.log() - 0.5 * (
                means.square() * inv + var.log()
            ).sum(1)
            if iteration != 19:
                q = torch.softmax(x @ a + xx @ b + c, 1)

        self.means = means
        self.invstd = var.rsqrt()
        self.invvar = inv
        self.invweight = weights.rsqrt()
        self.a = a
        self.b = b
        self.c = c
        self.output_dim = self.regions * self.k * self.dims * 2
        return self

    def encode(self, x):
        batch, n, _ = x.shape
        x = ((x[..., :self.dims].float() - self.location) / self.scale)
        x = x.clamp_(-6, 6)
        xx = x.square()
        q = torch.softmax(x @ self.a + xx @ self.b + self.c, -1)
        weighted = q[:, None] * self.pool[None, :, :, None]
        weighted = weighted.permute(0, 1, 3, 2).reshape(
            batch, self.regions * self.k, n
        )
        mass = weighted.sum(-1).reshape(batch, self.regions, self.k, 1)
        moments = torch.bmm(weighted, torch.cat((x, xx), -1))
        moments = moments.reshape(
            batch, self.regions, self.k, 2 * self.dims
        )
        m1, m2 = moments.split(self.dims, -1)
        first = (m1 - mass * self.means) * self.invstd
        second = (
            (m2 - 2 * self.means * m1 + mass * self.means.square())
            * self.invvar - mass
        ) * 0.7071067811865476
        fv = torch.cat((first, second), -1)
        fv = fv * self.invweight[None, None, :, None]
        fv = fv.sign() * fv.abs().sqrt()
        fv = _unit(fv.flatten(2))
        return fv.flatten(1) * (1.0 / math.sqrt(self.regions))


class _LocalKernel:
    def __init__(self, cfg, device, generator):
        self.cfg = cfg
        self.device = device
        self.generator = generator
        self.mode = cfg["mode"]
        self.indices = [
            _indices(size, width, device)
            for size, width in zip((32, 16, 8, 4), cfg["widths"])
        ]
        self.down = [
            _pool(s, s // 2, cfg["blur"], device) for s in (32, 16, 8)
        ]
        self.spatial = [
            _pool(s, bins, cfg["spatial"] * s / bins, device)
            for s, bins in ((16, 4), (8, 3), (4, 2))
        ]
        self.patch_pca = []
        self.map_pca = []
        self.dicts = []
        self.fishers = {}
        self.compact_pca = []
        self.color_matrix = torch.tensor(
            [[0.57735027, 0.70710678, 0.40824829],
             [0.57735027, 0.0, -0.81649658],
             [0.57735027, -0.70710678, 0.40824829]],
            device=device, dtype=torch.float32
        )
        angles = torch.arange(8, device=device, dtype=torch.float32)
        angles = angles * (math.pi / 4)
        self.orient = torch.stack((angles.cos(), angles.sin()), 0)
        self.weights = None
        self.support = None
        self.alpha = None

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
        ), 2)
        dy = torch.cat((
            lum[:, 1:2, :] - lum[:, :1, :],
            (lum[:, 2:, :] - lum[:, :-2, :]) * 0.5,
            lum[:, -1:, :] - lum[:, -2:-1, :]
        ), 1)
        grad = torch.stack((dx, dy), -1) @ self.orient
        grad = grad.clamp_min_(0)
        magnitude = (dx.square() + dy.square() + 1e-5).sqrt()
        grad = grad.square() / magnitude[..., None]
        return torch.cat((color, grad * 1.65), -1).reshape(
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
            contrast = p[..., :3].square().mean((2, 3), keepdim=True)
            p = p * torch.rsqrt(contrast + self.cfg["contrast"] ** 2)
            p = p + dc * self.cfg["dc"]
        return p.flatten(2)

    def _descriptor(self, maps, stage):
        p = self._patches(maps, stage)
        return _unit(self.patch_pca[stage].transform(p))

    def _pool_codes(self, q, stage):
        pooled = torch.matmul(self.down[stage], q)
        return _unit(pooled.float().clamp_min_(0).sqrt_())

    def _map(self, q, stage):
        reduced = self.map_pca[stage].transform(self._pool_codes(q, stage))
        return reduced.clamp_(-6, 6).half()

    def _histogram(self, q, stage):
        pooled = torch.matmul(self.spatial[stage - 1], q)
        pooled = pooled.float().clamp_min_(0)
        if self.cfg["power"] == 0.5:
            pooled.sqrt_()
        else:
            pooled.pow_(self.cfg["power"])
        return _unit(pooled)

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
        return torch.cat(parts, 0)[:count]

    def fit_dictionary(self, images):
        maps = self._pixels(images)
        for stage in range(4):
            patches = self._sample_patches(
                maps, stage, (155648, 147456, 131072, 81920)[stage]
            )
            pca = _PCA(
                self.cfg["dims"][stage],
                self.cfg["whiten"][stage],
                self.cfg["reg"][stage]
            ).fit(patches, self.generator)
            self.patch_pca.append(pca)
            z = _unit(pca.transform(patches))
            del patches

            dictionary = _Dictionary(
                self.cfg["counts"][stage],
                self.cfg["perplexity"][stage],
                (21, 19, 17, 16)[stage]
            ).fit(z, self.generator)
            self.dicts.append(dictionary)

            if stage in (1, 2):
                self.fishers[stage] = _Fisher(
                    self.cfg["fisher_k"], self.cfg["fisher_d"],
                    (16, 8)[stage - 1], self.device
                ).fit(z, self.generator)
            del z

            if stage == 3:
                break

            positions = (256, 64, 16)[stage]
            per_image = min(
                positions, max(1, math.ceil(65536 / len(maps)))
            )
            parts = []
            for start in range(0, len(maps), 32):
                m = maps[start:start + 32]
                desc = self._descriptor(m, stage)
                q = dictionary.probabilities(desc)
                ids = torch.randperm(
                    positions, device=self.device, generator=self.generator
                )[:per_image]
                selected_pool = self.down[stage].index_select(0, ids)
                pooled = torch.matmul(selected_pool, q)
                pooled = _unit(pooled.float().clamp_min_(0).sqrt_())
                parts.append(pooled.flatten(0, 1).half())
            pooled_sample = torch.cat(parts, 0)[:65536]
            del parts, q, desc, pooled

            mpca = _PCA(
                self.cfg["mapdims"][stage],
                self.cfg["mapwhiten"], 0.08
            ).fit(pooled_sample, self.generator)
            self.map_pca.append(mpca)
            del pooled_sample

            next_maps = torch.empty(
                len(maps), positions, mpca.dims,
                device=self.device, dtype=torch.float16
            )
            for start in range(0, len(maps), 32):
                m = maps[start:start + 32]
                desc = self._descriptor(m, stage)
                q = dictionary.probabilities(desc)
                next_maps[start:start + len(m)].copy_(self._map(q, stage))
            del m, q, desc
            maps = next_maps

        self.block_dims = [
            16 * self.dicts[1].count,
            self.fishers[1].output_dim,
            9 * self.dicts[2].count,
            self.fishers[2].output_dim,
            4 * self.dicts[3].count
        ]
        self.output_dim = sum(self.block_dims)
        return self

    def _raw(self, images):
        maps = self._pixels(images)
        blocks = []
        histograms = []
        for stage in range(4):
            desc = self._descriptor(maps, stage)
            q = self.dicts[stage].probabilities(desc)
            if stage > 0:
                hist = self._histogram(q, stage)
                histograms.append(hist)
                blocks.append(hist.flatten(1) / math.sqrt(hist.shape[1]))
                if stage < 3:
                    blocks.append(self.fishers[stage].encode(desc))
            if stage < 3:
                maps = self._map(q, stage)
        return blocks, histograms

    def fit_centering(self, images):
        sums = [
            torch.zeros(d, device=self.device) for d in self.block_dims
        ]
        samples = [[], [], []]
        for start in range(0, len(images), 32):
            blocks, histograms = self._raw(images[start:start + 32])
            for s, x in zip(sums, blocks):
                s.add_(x.sum(0))
            for bucket, hist, count in zip(samples, histograms, (6, 5, 4)):
                ids = torch.randperm(
                    hist.shape[1], device=self.device,
                    generator=self.generator
                )[:count]
                bucket.append(hist.index_select(1, ids).flatten(0, 1).half())

        self.centers = [s / len(images) for s in sums]
        self.compact_shapes = []
        for i, (bucket, dims, regions) in enumerate(zip(
            samples, self.cfg["compact"], (16, 9, 4)
        )):
            sample = torch.cat(bucket, 0)
            samples[i] = None
            projection = _PCA(dims, 0.28, 0.13).fit(
                sample, self.generator
            )
            self.compact_pca.append(projection)
            self.compact_shapes.append((regions, projection.dims))
            del sample
        self.compact_dim = sum(r * d for r, d in self.compact_shapes)
        norm = sum(self.cfg["weights"])
        self.block_scales = [
            math.sqrt(w / norm) for w in self.cfg["weights"]
        ]
        self.local_scales = [
            math.sqrt(w / r)
            for w, (r, d) in zip(
                (0.25, 0.45, 0.30), self.compact_shapes
            )
        ]
        return self

    def encode(self, images):
        blocks, histograms = self._raw(images)
        result = []
        for x, center, scale in zip(
            blocks, self.centers, self.block_scales
        ):
            result.append(_unit(x - center) * scale)
        compact = []
        for hist, pca, scale in zip(
            histograms, self.compact_pca, self.local_scales
        ):
            z = pca.transform(hist)
            compact.append(_unit(z).flatten(1) * scale)
        return torch.cat(result, 1), torch.cat(compact, 1)

    def average(self, images, batch, views, view_weights):
        linear, compact = self.encode(images)
        linear = linear.reshape(batch, views, -1)
        compact = compact.reshape(batch, views, -1)
        linear = (linear * view_weights).sum(1)
        compact = (compact * view_weights).sum(1)
        return _unit(linear), _unit(compact)

    def scores(self, images, view_weights):
        linear, compact = self.average(
            images, 1, len(images), view_weights
        )
        prediction = linear @ self.weights
        similarity = _mm32(compact.half(), self.support.T)
        nonlinear = similarity.square() * (
            self.cfg["quadratic"] + self.cfg["cubic"] * similarity
        )
        prediction = prediction + nonlinear @ self.alpha
        return prediction[0]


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
                contrast=0.054,
                dc=1.25,
                blur=1.10,
                spatial=0.56,
                dims=(64, 192, 256, 256),
                mapdims=(160, 256, 256),
                whiten=(0.88, 0.65, 0.57, 0.52),
                mapwhiten=0.18,
                reg=(0.055, 0.10, 0.11, 0.12),
                counts=(512, 2048, 6144, 4096),
                perplexity=(12, 23, 38, 30),
                power=0.5,
                fisher_k=64,
                fisher_d=48,
                weights=(1.10, 0.70, 1.80, 0.90, 1.30),
                compact=(160, 256, 384),
                quadratic=0.19,
                cubic=0.065,
                ridge=0.078,
                augmentation=0
            ),
            dict(
                mode=1,
                widths=(3, 3, 3, 2),
                contrast=0.042,
                dc=1.8,
                blur=0.96,
                spatial=0.54,
                dims=(27, 160, 224, 224),
                mapdims=(144, 224, 224),
                whiten=(0.92, 0.72, 0.65, 0.58),
                mapwhiten=0.25,
                reg=(0.045, 0.085, 0.10, 0.12),
                counts=(384, 2048, 6144, 4096),
                perplexity=(8, 18, 32, 25),
                power=0.5,
                fisher_k=64,
                fisher_d=48,
                weights=(1.30, 0.80, 1.65, 0.90, 1.15),
                compact=(160, 256, 384),
                quadratic=0.16,
                cubic=0.055,
                ridge=0.068,
                augmentation=1
            ),
            dict(
                mode=2,
                widths=(4, 3, 3, 3),
                contrast=0.058,
                dc=1.20,
                blur=1.17,
                spatial=0.59,
                dims=(96, 192, 256, 256),
                mapdims=(160, 256, 256),
                whiten=(0.72, 0.63, 0.54, 0.48),
                mapwhiten=0.15,
                reg=(0.075, 0.12, 0.15, 0.16),
                counts=(512, 2048, 6144, 4096),
                perplexity=(14, 30, 48, 40),
                power=0.47,
                fisher_k=64,
                fisher_d=48,
                weights=(1.0, 0.85, 1.75, 1.0, 1.30),
                compact=(160, 256, 384),
                quadratic=0.22,
                cubic=0.075,
                ridge=0.085,
                augmentation=2
            ),
            dict(
                mode=0,
                widths=(6, 3, 2, 3),
                contrast=0.075,
                dc=0.85,
                blur=1.28,
                spatial=0.61,
                dims=(88, 192, 224, 256),
                mapdims=(160, 256, 256),
                whiten=(0.82, 0.58, 0.52, 0.48),
                mapwhiten=0.12,
                reg=(0.075, 0.13, 0.14, 0.16),
                counts=(512, 2048, 6144, 4096),
                perplexity=(17, 36, 52, 40),
                power=0.5,
                fisher_k=64,
                fisher_d=48,
                weights=(1.2, 0.75, 1.65, 0.95, 1.25),
                compact=(160, 256, 384),
                quadratic=0.20,
                cubic=0.07,
                ridge=0.095,
                augmentation=3
            ),
            dict(
                mode=1,
                widths=(4, 3, 3, 3),
                contrast=0.048,
                dc=1.45,
                blur=1.04,
                spatial=0.51,
                dims=(48, 192, 256, 256),
                mapdims=(160, 256, 256),
                whiten=(0.90, 0.69, 0.60, 0.54),
                mapwhiten=0.20,
                reg=(0.05, 0.095, 0.105, 0.12),
                counts=(512, 2560, 6144, 4096),
                perplexity=(10, 24, 35, 28),
                power=0.45,
                fisher_k=64,
                fisher_d=48,
                weights=(1.15, 0.75, 1.85, 0.95, 1.30),
                compact=(160, 256, 384),
                quadratic=0.23,
                cubic=0.08,
                ridge=0.075,
                augmentation=4
            )
        ]

    def _make_views(self):
        grid = torch.arange(32, device=self.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(grid, grid, indexing="ij")
        self.view_specs = []
        self.view_indices = []
        self.view_weights = []

        shifts = [
            [(0, 0), (-1, -1), (1, 1), (-1, 1), (1, -1),
             (0, -2), (0, 2), (-2, 0), (2, 0)],
            [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
             (-2, -2), (2, 2), (-2, 2), (2, -2)],
            [(0, 0), (-1, -1), (1, 1), (-1, 1), (1, -1),
             (0, -3), (0, 3), (-3, 0), (3, 0)],
            [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
             (-2, -1), (2, 1), (-1, 2), (1, -2)],
            [(0, 0), (-1, -1), (1, 1), (-1, 1), (1, -1),
             (-2, -2), (2, 2), (-2, 2), (2, -2)]
        ]
        for group, offsets in enumerate(shifts):
            indices = []
            for dy, dx in offsets:
                y = _reflect(yy.long() + dy, 32)
                x = _reflect(xx.long() + dx, 32)
                base = y * 32 + x
                indices.extend((base.flatten(), base.flip(1).flatten()))
            self.view_indices.append(torch.stack(indices))

            scale = (0.90, 0.925, 0.89, 0.91, 0.875)[group]
            y = (yy - 15.5) * scale + 15.5
            x = (xx - 15.5) * scale + 15.5
            y0 = y.floor().long()
            x0 = x.floor().long()
            fy = y - y0.float()
            fx = x - x0.float()
            base = y0 * 32 + x0
            ids = torch.stack(
                (base, base + 1, base + 32, base + 33), -1
            ).reshape(1024, 4)
            weights = torch.stack((
                (1 - fy) * (1 - fx), (1 - fy) * fx,
                fy * (1 - fx), fy * fx
            ), -1).reshape(1, 1024, 4, 1)
            self.view_specs.append((ids, weights))

            w = torch.tensor(
                [2.0, 2.0] + [1.0] * 8 + [0.75] * 8 + [1.15] * 2,
                device=self.device, dtype=torch.float32
            )
            self.view_weights.append((w / w.sum()).reshape(1, -1, 1))

    def _views(self, images, group):
        b = len(images)
        flat = images.reshape(b, 1024, 3)
        translated = flat[:, self.view_indices[group], :]
        ids, weights = self.view_specs[group]
        zoom = (flat[:, ids, :].float() * weights).sum(2)
        zoom = zoom.round().clamp_(0, 255).to(torch.uint8)
        zoom = zoom.reshape(b, 32, 32, 3)
        zooms = torch.stack((zoom, zoom.flip(2)), 1).reshape(b, 2, 1024, 3)
        return torch.cat((translated, zooms), 1).reshape(-1, 32, 32, 3)

    def _sample_images(self, images, generator, group):
        n = len(images)
        idx = torch.randperm(
            n, device=self.device, generator=generator
        )[:min(n, 5120)]
        sample = images.index_select(0, idx)
        ids = torch.randint(
            0, 18, (len(sample),), device=self.device, generator=generator
        )
        indices = self.view_indices[group].index_select(0, ids)
        return torch.gather(
            sample.reshape(len(sample), 1024, 3), 1,
            indices[:, :, None].expand(-1, -1, 3)
        ).reshape(-1, 32, 32, 3)

    def _encode_batch(self, model, images):
        group = model.cfg["augmentation"]
        views = self._views(images, group)
        return model.average(
            views, len(images), 20, self.view_weights[group]
        )

    def _train_features(self, model, images):
        n = len(images)
        linear = torch.empty(
            n, model.output_dim, device=self.device, dtype=torch.float16
        )
        compact = torch.empty(
            n, model.compact_dim, device=self.device, dtype=torch.float16
        )
        batch = min(4, n)
        if self.device.type == "cuda":
            static = images[:batch].clone()
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._encode_batch(model, static)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out_linear, out_compact = self._encode_batch(model, static)
            torch.cuda.current_stream(self.device).wait_stream(stream)

            for start in range(0, n, batch):
                part = images[start:start + batch]
                b = len(part)
                static[:b].copy_(part)
                graph.replay()
                linear[start:start + b].copy_(out_linear[:b])
                compact[start:start + b].copy_(out_compact[:b])
            torch.cuda.synchronize(self.device)
            del graph, static, out_linear, out_compact, stream
        else:
            for start in range(0, n, batch):
                part = images[start:start + batch]
                a, b = self._encode_batch(model, part)
                linear[start:start + len(part)].copy_(a)
                compact[start:start + len(part)].copy_(b)
        return linear, compact

    def _ridge(self, model, features, compact, targets):
        n, d = features.shape
        device = self.device
        gram = torch.zeros(n, n, device=device, dtype=torch.float32)
        row_chunk = min(n, 3072)
        col_chunk = 8192

        for j in range(0, d, col_chunk):
            f = features[:, j:j + col_chunk].contiguous()
            for i in range(0, n, row_chunk):
                product = _mm32(f[i:i + row_chunk], f.T)
                gram[i:i + row_chunk].add_(product)
                del product
            del f

        quadratic = model.cfg["quadratic"]
        cubic = model.cfg["cubic"]
        for i in range(0, n, row_chunk):
            sim = _mm32(compact[i:i + row_chunk], compact.T)
            multiplier = sim.mul(cubic).add_(quadratic)
            sim.square_().mul_(multiplier)
            gram[i:i + row_chunk].add_(sim)
            del sim, multiplier

        diagonal = gram.diagonal()
        reg = diagonal.mean() * model.cfg["ridge"]
        diagonal.add_(reg)
        del diagonal

        if device.type == "cuda":
            torch.cuda.empty_cache()
            info_out = torch.empty((), device=device, dtype=torch.int32)
            chol, info = torch.linalg.cholesky_ex(
                gram.T, upper=False, check_errors=False,
                out=(gram.T, info_out)
            )
            if info.item() != 0:
                raise RuntimeError("Regularized kernel factorization failed")
        else:
            chol = torch.linalg.cholesky(gram)

        alpha = torch.cholesky_solve(targets, chol)
        del chol, gram

        weights = torch.empty(
            d, targets.shape[1], device=device, dtype=torch.float32
        )
        for j in range(0, d, 4096):
            block = features[:, j:j + 4096].float()
            weights[j:j + 4096] = block.T @ alpha
            del block

        model.weights = weights
        model.alpha = alpha.contiguous()
        model.support = compact
        return model

    def _predict_tensor(self, image):
        score = None
        for model in self.models:
            group = model.cfg["augmentation"]
            views = self._views(image, group)
            current = model.scores(views, self.view_weights[group])
            if score is None:
                score = current
            else:
                score = score + current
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
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        self._graph = None
        self.models = []
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.cuda.empty_cache()

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        labels = torch.as_tensor(
            labels, device=self.device, dtype=torch.long
        )
        targets = torch.zeros(
            n, len(self.classes), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, labels[:, None], 1.0)
        targets.sub_(targets.mean(0, keepdim=True))
        self._make_views()

        durations = []
        for number, cfg in enumerate(self._configurations()):
            elapsed = time.monotonic() - started
            if durations:
                estimate = max(
                    durations[-1], sum(durations) / len(durations)
                )
                if elapsed + 1.32 * estimate + 90 > 4120:
                    break

            model_started = time.monotonic()
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed) + 104729 * number + 1729)

            sample = self._sample_images(
                images, generator, cfg["augmentation"]
            )
            model = _LocalKernel(cfg, self.device, generator)
            model.fit_dictionary(sample)
            model.fit_centering(sample[:min(3072, len(sample))])
            del sample

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info(self.device)
                reserve = max(4 * 1024 ** 3, int(0.10 * total))
                requirements = (
                    2 * n * (model.output_dim + model.compact_dim)
                    + 4 * n * n
                    + 3 * 1024 ** 3
                )
                if free - reserve < requirements and self.models:
                    del model
                    torch.cuda.empty_cache()
                    break

            features, compact = self._train_features(model, images)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()

            self._ridge(model, features, compact, targets)
            del features, compact
            model.generator = None
            self.models.append(model)

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()

            durations.append(time.monotonic() - model_started)

        del images, labels, targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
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
                        device=self.device, dtype=torch.uint8
                    )
                    out = torch.empty(
                        len(part), device=self.device, dtype=torch.long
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
                    device=self.device, dtype=torch.uint8
                )
                result[i] = self._predict_tensor(image).item()

        return self.classes[result]
