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
    return (
        a[:, None, :, None] * size + a[None, :, None, :]
    ).reshape(size * size, width * width)


def _pool_matrix(size, bins, sigma, device):
    x = torch.arange(size, device=device, dtype=torch.float32)
    c = (torch.arange(bins, device=device, dtype=torch.float32) + 0.5)
    c = c * (size / bins) - 0.5
    w = torch.exp(-0.5 * ((x[None, :] - c[:, None]) / sigma).square())
    w.div_(w.sum(1, keepdim=True))
    return (
        w[:, None, :, None] * w[None, :, None, :]
    ).reshape(bins * bins, size * size).half()


def _sample_rows(x, count, generator):
    if len(x) <= count:
        return x
    ids = torch.randperm(
        len(x), device=x.device, generator=generator
    )[:count]
    return x.index_select(0, ids)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _release(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()


class _PCA:
    def __init__(self, dims, exponent, regularization):
        self.dims = dims
        self.exponent = exponent
        self.regularization = regularization

    def fit(self, x, generator):
        x = x.float()
        mean = x.mean(0)
        x.sub_(mean)
        n, d = x.shape
        k = min(self.dims, d, n)
        if d <= 768 or 2 * k >= d:
            covariance = (x.T @ x) / max(1, n - 1)
            values, vectors = torch.linalg.eigh(covariance)
            values = values[-k:].flip(0).clamp_min_(0)
            vectors = vectors[:, -k:].flip(1)
        else:
            r = min(d, k + 80)
            q = torch.randn(
                d, r, dtype=torch.float32, device=x.device,
                generator=generator
            )
            q = torch.linalg.qr(q, mode="reduced").Q
            for _ in range(5):
                projected = x @ q
                q = torch.linalg.qr(
                    x.T @ projected, mode="reduced"
                ).Q
            projected = x @ q
            covariance = (projected.T @ projected) / max(1, n - 1)
            values, rotation = torch.linalg.eigh(covariance)
            values = values[-k:].flip(0).clamp_min_(0)
            vectors = q @ rotation[:, -k:].flip(1)
        floor = values.mean().clamp_min(1e-9) * self.regularization
        scale = (values + floor).clamp_min_(1e-9).pow_(
            -0.5 * self.exponent
        )
        normalizer = (values * scale.square()).mean().clamp_min_(1e-9).sqrt_()
        projection = vectors * (scale / normalizer)[None, :]
        self.proj = projection.contiguous().half()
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
        k = min(self.count, n)
        self.count = k
        ids = torch.randperm(n, device=x.device, generator=generator)[:k]
        centers = x.index_select(0, ids).clone()
        xh = x.half()
        chunk = min(8192, max(1024, 16777216 // k))
        for iteration in range(self.iterations):
            accum = torch.zeros_like(centers)
            counts = torch.zeros(k, device=x.device)
            ct = centers.T.contiguous().half()
            for start in range(0, n, chunk):
                part = xh[start:start + chunk]
                sim = part @ ct
                assignment = sim.argmax(1)
                accum.index_add_(0, assignment, x[start:start + chunk])
                counts.index_add_(
                    0, assignment,
                    torch.ones(len(part), device=x.device)
                )
            replacement = torch.randint(
                n, (k,), device=x.device, generator=generator
            )
            accum = torch.where(
                (counts > 0)[:, None], accum, x.index_select(0, replacement)
            )
            centers = _unit(accum)
        self.centers = centers.T.contiguous().half()
        sample = _sample_rows(xh, 4096, generator)
        similarity = (sample @ self.centers).float()
        similarity.sub_(similarity.amax(1, keepdim=True))
        target = math.log(max(1.0, min(self.perplexity, k * 0.8)))
        lo, hi = 0.5, 135.0
        for _ in range(13):
            mid = (lo + hi) * 0.5
            z = similarity * mid
            p = torch.softmax(z, 1)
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
        spatial = _pool_matrix(size, 2, 0.285 * size, device)
        global_pool = torch.full(
            (1, size * size), 1.0 / (size * size),
            device=device, dtype=torch.float16
        )
        self.pool = torch.cat((global_pool, spatial), 0).float()
        self.regions = 5

    def fit(self, x, generator):
        x = x[:, :self.dims].float()
        self.dims = x.shape[1]
        self.location = x.mean(0)
        self.scale = x.std(0, unbiased=False).clamp_min_(1e-3)
        x = ((x - self.location) / self.scale).clamp_(-6, 6)
        n = len(x)
        self.k = min(self.k, n)
        initial = _Dictionary(self.k, 3, 9).fit(x, generator)
        labels = (_unit(x).half() @ initial.centers).argmax(1)
        q = torch.zeros(n, self.k, device=x.device)
        q.scatter_(1, labels[:, None], 1.0)
        xx = x.square()
        for iteration in range(20):
            mass = q.sum(0).clamp_min_(1e-4)
            means = (q.T @ x) / mass[:, None]
            var = (q.T @ xx) / mass[:, None] - means.square()
            var = (0.965 * var + 0.035).clamp_(0.12, 5.0)
            weights = (mass + 2.0) / (n + 2.0 * self.k)
            inv = var.reciprocal()
            a = (means * inv).T.contiguous()
            b = (-0.5 * inv).T.contiguous()
            c = weights.log() - 0.5 * (
                means.square() * inv + var.log()
            ).sum(1)
            if iteration != 19:
                q = torch.softmax(x @ a + xx @ b + c, dim=1)
        self.means = means
        self.means2 = means.square()
        self.invstd = var.rsqrt()
        self.invvar = inv
        self.invweight = weights.rsqrt()[None, None, :, None]
        self.a = a
        self.b = b
        self.c = c
        self.output_dim = 2 * self.regions * self.k * self.dims
        return self

    def encode(self, x):
        batch, positions, _ = x.shape
        x = ((x[..., :self.dims].float() - self.location) / self.scale)
        x = x.clamp_(-6, 6)
        xx = x.square()
        q = torch.softmax(x @ self.a + xx @ self.b + self.c, -1)
        weighted = q[:, None, :, :] * self.pool[None, :, :, None]
        weighted = weighted.permute(0, 1, 3, 2).reshape(
            batch, self.regions * self.k, positions
        )
        mass = weighted.sum(-1).reshape(batch, self.regions, self.k, 1)
        moments = torch.bmm(weighted, torch.cat((x, xx), -1))
        moments = moments.reshape(
            batch, self.regions, self.k, 2 * self.dims
        )
        first_raw, second_raw = moments.split(self.dims, -1)
        first = (first_raw - mass * self.means) * self.invstd
        second = (
            (second_raw - 2.0 * self.means * first_raw
             + mass * self.means2) * self.invvar - mass
        ) * 0.7071067811865476
        fv = torch.cat((first, second), -1) * self.invweight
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
            _patch_indices(s, w, device)
            for s, w in zip((32, 16, 8, 4), cfg["widths"])
        ]
        self.down = [
            _pool_matrix(s, s // 2, cfg["blur"], device)
            for s in (32, 16, 8)
        ]
        self.spatial = [
            _pool_matrix(16, 3, cfg["spatial"] * 16 / 3, device),
            _pool_matrix(8, 3, cfg["spatial"] * 8 / 3, device),
            _pool_matrix(4, 2, cfg["spatial"] * 2, device)
        ]
        self.patch_pca = []
        self.map_pca = []
        self.dicts = []
        self.fishers = {}
        self.centers = []
        self.final_centers = []
        self.reference = None
        self.color_matrix = torch.tensor(
            [[0.57735027, 0.70710678, 0.40824829],
             [0.57735027, 0.0, -0.81649658],
             [0.57735027, -0.70710678, 0.40824829]],
            device=device, dtype=torch.float32
        )
        if self.mode == 2:
            angles = torch.arange(8, device=device, dtype=torch.float32)
            angles.mul_(math.pi / 4)
            self.orient = torch.stack((angles.cos(), angles.sin()), 0)
        total = sum(cfg["weights"])
        self.block_scales = [
            math.sqrt(w / total) for w in cfg["weights"]
        ]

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
        mag = (dx.square() + dy.square() + 1e-5).sqrt_()
        grad = grad.square() / mag[..., None]
        return torch.cat((color, 1.6 * grad), -1).reshape(
            len(images), 1024, 11
        )

    def _patches(self, maps, stage, ids=None):
        indices = self.indices[stage]
        if ids is not None:
            indices = indices.index_select(0, ids)
        patches = maps[:, indices, :]
        if stage == 0:
            patches = patches.float()
            dc = patches.mean(2, keepdim=True)
            patches = patches - dc
            contrast = patches[..., :3].square().mean(
                (2, 3), keepdim=True
            )
            patches.mul_(torch.rsqrt(contrast + self.cfg["contrast"] ** 2))
            patches.add_(dc * self.cfg["dc"])
        return patches.flatten(2)

    def _descriptor(self, maps, stage):
        patches = self._patches(maps, stage)
        return _unit(self.patch_pca[stage].transform(patches))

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
        return pooled.flatten(1) * (1.0 / math.sqrt(pooled.shape[1]))

    def _sample_patches(self, maps, stage, count):
        n, positions, _ = maps.shape
        per_image = min(positions, max(1, math.ceil(count / n)))
        parts = []
        for start in range(0, n, 64):
            part = maps[start:start + 64]
            ids = torch.randperm(
                positions, generator=self.generator, device=self.device
            )[:per_image]
            p = self._patches(part, stage, ids)
            parts.append(p.reshape(-1, p.shape[-1]).half())
        return torch.cat(parts, 0)[:count]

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
            dictionary = _Dictionary(
                self.cfg["counts"][stage],
                self.cfg["perplexity"][stage],
                (20, 19, 17, 15)[stage]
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
            positions = (256, 64, 16)[stage]
            per_image = min(
                positions, max(1, math.ceil(65536 / len(maps)))
            )
            sample_parts = []
            for start in range(0, len(maps), 32):
                part = maps[start:start + 32]
                desc = self._descriptor(part, stage)
                q = dictionary.probabilities(desc)
                pooled = self._pool_codes(q, stage)
                ids = torch.randperm(
                    positions, generator=self.generator, device=self.device
                )[:per_image]
                chosen = pooled.index_select(1, ids)
                sample_parts.append(chosen.flatten(0, 1).half())
            pooled_sample = torch.cat(sample_parts, 0)[:65536]
            del sample_parts, pooled, chosen, q, desc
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
                part = maps[start:start + 32]
                desc = self._descriptor(part, stage)
                q = dictionary.probabilities(desc)
                next_maps[start:start + len(part)].copy_(
                    self._map(q, stage)
                )
            maps = next_maps
            del next_maps, part, q, desc
        self.block_dims = [
            9 * self.dicts[1].count,
            self.fishers[1].output_dim,
            9 * self.dicts[2].count,
            self.fishers[2].output_dim,
            4 * self.dicts[3].count
        ]
        self.output_dim = sum(self.block_dims)
        return self

    def _raw_blocks(self, images):
        maps = self._pixels(images)
        blocks = []
        for stage in range(4):
            desc = self._descriptor(maps, stage)
            q = self.dicts[stage].probabilities(desc)
            if stage:
                blocks.append(self._histogram(q, stage))
                if stage < 3:
                    blocks.append(self.fishers[stage].encode(desc))
            if stage < 3:
                maps = self._map(q, stage)
        return blocks

    def fit_centering(self, images):
        sums = None
        for start in range(0, len(images), 48):
            blocks = self._raw_blocks(images[start:start + 48])
            if sums is None:
                sums = [x.sum(0) for x in blocks]
            else:
                for accumulator, block in zip(sums, blocks):
                    accumulator.add_(block.sum(0))
        self.centers = [s / len(images) for s in sums]
        return self

    def averaged_features(self, views, batch, count, view_weights):
        blocks = self._raw_blocks(views)
        result = []
        for block, center in zip(blocks, self.centers):
            z = _unit(block - center).reshape(batch, count, -1)
            pooled = (z * view_weights).sum(1)
            result.append(pooled)
        return torch.cat(result, 1)

    def finish_features(self, features):
        n = len(features)
        offset = 0
        self.final_centers = []
        for width, scale in zip(self.block_dims, self.block_scales):
            block = features[:, offset:offset + width]
            center = torch.zeros(width, device=features.device)
            for start in range(0, n, 512):
                center.add_(block[start:start + 512].float().sum(0))
            center.div_(n)
            self.final_centers.append(center)
            for start in range(0, n, 512):
                part = block[start:start + 512]
                normalized = _unit(part.float() - center)
                part.copy_(normalized * scale)
            offset += width
        return features

    def query(self, views, view_weights):
        pooled = self.averaged_features(
            views, 1, len(views), view_weights
        )
        result = []
        for block, center, scale in zip(
            pooled.split(self.block_dims, 1),
            self.final_centers,
            self.block_scales
        ):
            result.append(_unit(block - center) * scale)
        return torch.cat(result, 1).flatten().half()

    def similarities(self, views, weights):
        query = self.query(views, weights)
        pieces = []
        for start in range(0, len(self.reference), 8192):
            block = self.reference[start:start + 8192]
            if block.device.type == "cuda":
                value = torch.mm(
                    block, query[:, None], out_dtype=torch.float32
                ).flatten()
            else:
                value = block.float() @ query.float()
            pieces.append(value)
        return torch.cat(pieces, 0)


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
                spatial=0.54,
                dims=(64, 176, 208, 208),
                mapdims=(144, 208, 208),
                whiten=(0.88, 0.65, 0.56, 0.51),
                mapwhiten=0.18,
                reg=(0.055, 0.10, 0.11, 0.12),
                counts=(512, 1536, 4608, 4096),
                perplexity=(11, 22, 34, 32),
                power=0.50,
                fisher_k=32,
                fisher_d=40,
                weights=(1.05, 0.65, 1.90, 0.85, 1.50),
                ensemble=1.08
            ),
            dict(
                mode=1,
                widths=(3, 3, 3, 2),
                contrast=0.042,
                dc=1.80,
                blur=0.96,
                spatial=0.52,
                dims=(27, 160, 192, 192),
                mapdims=(128, 192, 192),
                whiten=(0.92, 0.72, 0.63, 0.56),
                mapwhiten=0.25,
                reg=(0.045, 0.085, 0.10, 0.12),
                counts=(384, 1536, 4608, 4096),
                perplexity=(8, 17, 28, 25),
                power=0.50,
                fisher_k=32,
                fisher_d=40,
                weights=(1.20, 0.75, 1.80, 0.90, 1.35),
                ensemble=1.00
            ),
            dict(
                mode=2,
                widths=(4, 3, 3, 3),
                contrast=0.058,
                dc=1.20,
                blur=1.17,
                spatial=0.58,
                dims=(88, 176, 208, 208),
                mapdims=(144, 208, 208),
                whiten=(0.72, 0.63, 0.54, 0.48),
                mapwhiten=0.15,
                reg=(0.075, 0.12, 0.15, 0.16),
                counts=(512, 1536, 4608, 4096),
                perplexity=(14, 26, 42, 40),
                power=0.46,
                fisher_k=32,
                fisher_d=40,
                weights=(0.95, 0.80, 1.95, 1.00, 1.45),
                ensemble=1.05
            ),
            dict(
                mode=0,
                widths=(6, 3, 2, 3),
                contrast=0.075,
                dc=0.85,
                blur=1.28,
                spatial=0.56,
                dims=(88, 192, 208, 208),
                mapdims=(144, 208, 208),
                whiten=(0.82, 0.58, 0.52, 0.48),
                mapwhiten=0.12,
                reg=(0.075, 0.13, 0.14, 0.16),
                counts=(512, 1536, 4608, 4096),
                perplexity=(17, 30, 44, 39),
                power=0.50,
                fisher_k=32,
                fisher_d=40,
                weights=(1.00, 0.70, 1.85, 0.90, 1.55),
                ensemble=0.97
            )
        ]

    def _make_views(self):
        shifts = [
            (0, 0), (-1, -1), (1, 1), (-1, 1), (1, -1),
            (0, -2), (0, 2), (-2, 0), (2, 0),
            (-2, -2), (2, 2), (-2, 2), (2, -2),
            (0, -3), (0, 3), (-3, 0), (3, 0),
            (-1, 0), (1, 0), (0, -1), (0, 1)
        ]
        grid = torch.arange(32, device=self.device)
        indices = []
        for dy, dx in shifts:
            yy = _reflect(grid + dy, 32)
            xx = _reflect(grid + dx, 32)
            base = yy[:, None] * 32 + xx[None, :]
            indices.append(base.flatten())
            indices.append(base.flip(1).flatten())
        self.views = torch.stack(indices, 0)
        self.test_views = self.views[:18].contiguous()
        test_weights = torch.tensor(
            [2.5, 2.5] + [1.0] * 8 + [0.60] * 8,
            device=self.device, dtype=torch.float32
        )
        self.test_weights = (
            test_weights / test_weights.sum()
        ).reshape(1, -1, 1)
        train_weights = torch.tensor(
            [2.5, 2.5] + [1.0] * 8 + [0.80] * 4 + [0.55] * 2,
            device=self.device, dtype=torch.float32
        )
        self.train_weights = (
            train_weights / train_weights.sum()
        ).reshape(1, -1, 1)

    def _transform(self, images, ids):
        batch = len(images)
        flat = images.reshape(batch, 1024, 3)
        indices = self.views.index_select(0, ids)
        return torch.gather(
            flat, 1, indices[:, :, None].expand(-1, -1, 3)
        ).reshape(batch, 32, 32, 3)

    def _training_ids(self, n, generator):
        fixed = torch.arange(
            10, device=self.device, dtype=torch.long
        )[None, :].expand(n, -1)
        horizontal = torch.randint(
            5, 7, (n, 1), device=self.device, generator=generator
        )
        vertical = torch.randint(
            7, 9, (n, 1), device=self.device, generator=generator
        )
        extra = torch.randint(
            9, 21, (n, 1), device=self.device, generator=generator
        )
        ids = torch.cat((horizontal, vertical, extra), 1) * 2
        pairs = torch.stack((ids, ids + 1), -1).flatten(1)
        return torch.cat((fixed, pairs), 1).contiguous()

    def _feature_batch(self, model, images, view_ids):
        batch, count = view_ids.shape
        flat = images.reshape(batch, 1024, 3)
        indices = self.views.index_select(
            0, view_ids.flatten()
        ).reshape(batch, count * 1024)
        views = torch.gather(
            flat, 1, indices[:, :, None].expand(-1, -1, 3)
        ).reshape(batch * count, 32, 32, 3)
        return model.averaged_features(
            views, batch, count, self.train_weights
        ).half()

    def _train_features(self, model, images, generator, deadline):
        n = len(images)
        features = torch.empty(
            n, model.output_dim, device=self.device, dtype=torch.float16
        )
        all_ids = self._training_ids(n, generator)
        batch = 8 if self.device.type == "cuda" else 2
        graph = None
        if self.device.type == "cuda" and n >= batch:
            static_images = images[:batch].clone()
            static_ids = all_ids[:batch].clone()
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._feature_batch(model, static_images, static_ids)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                static_result = self._feature_batch(
                    model, static_images, static_ids
                )
            torch.cuda.current_stream(self.device).wait_stream(stream)

        for start in range(0, n, batch):
            part = images[start:start + batch]
            ids = all_ids[start:start + batch]
            if graph is not None and len(part) == batch:
                static_images.copy_(part)
                static_ids.copy_(ids)
                graph.replay()
                features[start:start + batch].copy_(static_result)
            else:
                features[start:start + len(part)].copy_(
                    self._feature_batch(model, part, ids)
                )
            if start % 1024 == 0 and start:
                _sync(self.device)
                if time.monotonic() >= deadline and self.models:
                    return None
        _sync(self.device)
        if graph is not None:
            del graph, static_images, static_ids, static_result, stream
        return model.finish_features(features)

    def _accumulate_gram(self, gram, features, weight):
        n, d = features.shape
        row_chunk = min(2048, n)
        col_chunk = 16384
        for j in range(0, d, col_chunk):
            f = features[:, j:j + col_chunk].contiguous()
            ft = f.T
            for i in range(0, n, row_chunk):
                rows = f[i:i + row_chunk]
                if self.device.type == "cuda":
                    product = torch.mm(
                        rows, ft, out_dtype=torch.float32
                    )
                else:
                    product = rows.float() @ ft.float()
                gram[i:i + len(rows)].add_(product, alpha=weight)
                del product
            del f, ft

    def _polynomial(self, x, quadratic, cubic):
        if cubic:
            return x * (1.0 + x * (quadratic + cubic * x))
        if quadratic:
            return x * (1.0 + quadratic * x)
        return x

    def _solve(self, matrix, targets, ridge):
        matrix.diagonal().add_(ridge)
        info_out = torch.empty((), device=matrix.device, dtype=torch.int32)
        factor, info = torch.linalg.cholesky_ex(
            matrix.T, upper=False, check_errors=False,
            out=(matrix.T, info_out)
        )
        if info.item() != 0:
            raise RuntimeError("Regularized kernel factorization failed")
        tmp = torch.linalg.solve_triangular(
            factor, targets, upper=False
        )
        return torch.linalg.solve_triangular(
            factor.T, tmp, upper=True
        )

    def _select_kernel(self, gram, targets, generator, deadline):
        n = len(gram)
        default = (0.45, 0.08, 0.075)
        if n < 1200 or time.monotonic() >= deadline:
            return default
        count = min(18000, int(0.72 * n))
        valid_count = min(5000, n - count)
        order = torch.randperm(
            n, generator=generator, device=self.device
        )
        train_ids = order[:count]
        valid_ids = order[count:count + valid_count]
        train = torch.empty(
            count, count, device=self.device, dtype=torch.float32
        )
        validation = torch.empty(
            valid_count, count, device=self.device, dtype=torch.float32
        )
        for start in range(0, count, 1024):
            ids = train_ids[start:start + 1024]
            train[start:start + len(ids)].copy_(
                gram.index_select(0, ids).index_select(1, train_ids)
            )
        for start in range(0, valid_count, 1024):
            ids = valid_ids[start:start + 1024]
            validation[start:start + len(ids)].copy_(
                gram.index_select(0, ids).index_select(1, train_ids)
            )
        yt = targets.index_select(0, train_ids)
        yv = targets.index_select(0, valid_ids)
        yt = yt - yt.mean(0, keepdim=True)
        yv_labels = yv.argmax(1)
        candidates = [
            (0.45, 0.08, 0.075),
            (0.0, 0.0, 0.095),
            (0.18, 0.02, 0.060),
            (0.80, 0.18, 0.060),
            (1.30, 0.35, 0.040),
            (0.30, 0.04, 0.20),
            (0.08, 0.0, 0.025)
        ]
        best = default
        best_value = -1e30
        for quadratic, cubic, ridge in candidates:
            if time.monotonic() >= deadline:
                break
            if quadratic == 0.0 and cubic == 0.0:
                kernel = train.clone()
            else:
                kernel = torch.empty_like(train)
                for start in range(0, count, 2048):
                    part = train[start:start + 2048]
                    kernel[start:start + len(part)].copy_(
                        self._polynomial(part, quadratic, cubic)
                    )
            alpha = self._solve(kernel, yt, ridge)
            del kernel
            scores = self._polynomial(
                validation, quadratic, cubic
            ) @ alpha
            scale = (scores * yv).sum() / scores.square().sum().clamp_min(1e-8)
            mse = (scores * scale - yv).square().sum(1).mean()
            accuracy = (scores.argmax(1) == yv_labels).float().mean()
            value = (accuracy - 0.65 * mse).item()
            if value > best_value:
                best_value = value
                best = (quadratic, cubic, ridge)
            del scores, alpha
        return best

    def _fit_kernel(self, gram, targets, generator, started):
        gram.mul_(1.0 / self.total_weight)
        _sync(self.device)
        _release(self.device)
        self.quadratic, self.cubic, self.ridge = self._select_kernel(
            gram, targets, generator, started + 3920.0
        )
        _release(self.device)
        if self.quadratic or self.cubic:
            for start in range(0, len(gram), 1024):
                block = gram[start:start + 1024]
                block.copy_(
                    self._polynomial(block, self.quadratic, self.cubic)
                )
        self.kernel_mean = gram.mean(0)
        self.kernel_global = self.kernel_mean.mean()
        for start in range(0, len(gram), 1024):
            part = gram[start:start + 1024]
            part.sub_(self.kernel_mean[None, :])
            part.sub_(
                self.kernel_mean[start:start + len(part), None]
            )
            part.add_(self.kernel_global)
        self.alpha = self._solve(gram, targets, self.ridge)
        self.alpha_sum = self.alpha.sum(0)
        self.intercept = (
            self.kernel_global * self.alpha_sum
            - self.kernel_mean @ self.alpha
        )

    def _predict_tensor(self, image):
        views = image.reshape(1024, 3)[self.test_views].reshape(
            len(self.test_views), 32, 32, 3
        )
        similarities = None
        for model in self.models:
            values = model.similarities(views, self.test_weights)
            weight = model.cfg["ensemble"] / self.total_weight
            if similarities is None:
                similarities = values * weight
            else:
                similarities.add_(values, alpha=weight)
        kernel = self._polynomial(
            similarities, self.quadratic, self.cubic
        )
        scores = (
            kernel @ self.alpha
            + self.intercept
            - kernel.mean() * self.alpha_sum
        )
        return scores.argmax()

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
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        self._graph = None
        self.models = []
        self.total_weight = 0.0
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            _release(self.device)

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            device=self.device, dtype=torch.uint8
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
        gram = torch.zeros(
            n, n, device=self.device, dtype=torch.float32
        )
        self.total_weight = 0.0
        durations = []
        configs = self._configurations()
        reference_bytes = 0

        if self.device.type == "cuda":
            free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024 ** 3, int(total_bytes * 0.10))
            reference_limit = min(
                total_bytes - reserve - 2200 * 1024 ** 2,
                free_bytes + gram.numel() * gram.element_size()
                - reserve - 1800 * 1024 ** 2
            )
        else:
            reference_limit = 12 * 1024 ** 3

        for model_number, cfg in enumerate(configs):
            elapsed = time.monotonic() - started
            expected_dim = (
                9 * cfg["counts"][1] + 9 * cfg["counts"][2]
                + 4 * cfg["counts"][3]
                + 20 * cfg["fisher_k"] * cfg["fisher_d"]
            )
            expected_bytes = 2 * n * expected_dim
            if self.models and reference_bytes + expected_bytes > reference_limit:
                break
            if durations:
                estimate = max(durations[-1], sum(durations) / len(durations))
                if elapsed + 1.18 * estimate + 185 > 4150:
                    break

            model_started = time.monotonic()
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed) + 104729 * model_number + 1729)
            sample_ids = torch.randperm(
                n, device=self.device, generator=generator
            )[:min(n, 4096)]
            sample = images.index_select(0, sample_ids)
            transforms = torch.randint(
                0, 18, (len(sample),),
                device=self.device, generator=generator
            )
            sample = self._transform(sample, transforms)
            model = _LocalKernel(cfg, self.device, generator)
            model.fit_dictionary(sample)
            model.fit_centering(sample[:min(2048, len(sample))])
            del sample, sample_ids, transforms
            _sync(self.device)
            _release(self.device)

            features = self._train_features(
                model, images, generator, started + 3890.0
            )
            if features is None:
                del model
                _release(self.device)
                break
            _sync(self.device)
            _release(self.device)
            self._accumulate_gram(gram, features, cfg["ensemble"])
            _sync(self.device)
            model.generator = None
            if self.device.type == "cuda" and model_number < 2:
                model.reference = features.cpu()
            else:
                model.reference = features
            reference_bytes += features.numel() * features.element_size()
            self.total_weight += cfg["ensemble"]
            self.models.append(model)
            del features
            _sync(self.device)
            _release(self.device)
            durations.append(time.monotonic() - model_started)

        del images, labels
        _release(self.device)
        validation_generator = torch.Generator(device=self.device)
        validation_generator.manual_seed(int(seed) + 982451653)
        self._fit_kernel(
            gram, targets, validation_generator, started
        )
        del gram, targets
        _sync(self.device)
        _release(self.device)
        for model in self.models:
            if model.reference.device != self.device:
                model.reference = model.reference.to(self.device)
        _sync(self.device)
        _release(self.device)
        self._prepare_inference()
        return self

    @torch.inference_mode()
    def predict(self, X):
        array = np.asarray(X)
        if array.ndim == 3:
            array = array[None, ...]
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
