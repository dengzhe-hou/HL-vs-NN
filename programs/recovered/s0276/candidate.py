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


def _patch_indices(size, width, device):
    p = torch.arange(size, device=device)
    d = torch.arange(width, device=device) - width // 2
    a = _reflect(p[:, None] + d[None, :], size)
    return (
        a[:, None, :, None] * size + a[None, :, None, :]
    ).reshape(size * size, width * width)


def _pool_matrix(size, out_size, sigma, device):
    x = torch.arange(size, device=device, dtype=torch.float32)
    c = (torch.arange(out_size, device=device, dtype=torch.float32) + 0.5)
    c = c * (size / out_size) - 0.5
    w = torch.exp(-0.5 * ((x[None, :] - c[:, None]) / sigma).square())
    w = w / w.sum(1, keepdim=True)
    return (w[:, None, :, None] * w[None, :, None, :]).reshape(
        out_size * out_size, size * size
    ).half()


def _spatial_matrix(size, bins, device):
    return _pool_matrix(size, bins, 0.58 * size / bins, device)


def _random_rows(x, count, generator):
    if x.shape[0] <= count:
        return x
    idx = torch.randperm(x.shape[0], device=x.device, generator=generator)[:count]
    return x.index_select(0, idx)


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
            r = min(d, k + 64)
            q = torch.randn(
                d, r, device=x.device, dtype=torch.float32, generator=generator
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
        floor = vals.mean().clamp_min(1e-10) * self.regularization
        scale = (vals + floor).clamp_min_(1e-10).pow(-0.5 * self.exponent)
        proj = vecs * scale[None, :]
        self.scale = torch.sqrt(
            (vals * scale.square()).mean().clamp_min(1e-10)
        )
        proj = proj / self.scale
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
            counts = torch.zeros(k, device=x.device, dtype=torch.float32)
            ct = centers.half().T.contiguous()
            for start in range(0, n, chunk):
                part = xh[start:start + chunk]
                assignment = (part @ ct).argmax(1)
                accum.index_add_(0, assignment, x[start:start + chunk])
                counts.index_add_(
                    0, assignment,
                    torch.ones(assignment.shape[0], device=x.device)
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
        sim = sim - sim.amax(1, keepdim=True)
        target = math.log(max(1.01, min(self.perplexity, k * 0.75)))
        lo, hi = 1.0, 100.0
        for _ in range(12):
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
            similarities * self.beta, dim=-1, dtype=torch.float32
        ).half()


class _Fisher:
    def __init__(self, components, dims, size, device):
        self.k = components
        self.dims = dims
        spatial = _spatial_matrix(size, 2, device).float()
        global_pool = torch.full(
            (1, size * size), 1.0 / (size * size), device=device
        )
        self.pool = torch.cat((global_pool, spatial), dim=0).half()
        self.regions = 5

    def fit(self, x, generator):
        x = x[:, :self.dims].float()
        self.dims = x.shape[1]
        self.location = x.mean(0)
        self.scale = x.std(0, unbiased=False).clamp_min_(1e-3)
        x = ((x - self.location) / self.scale).clamp_(-6, 6)
        n = x.shape[0]
        self.k = min(self.k, n)
        initial = _SphericalDictionary(self.k, 3, 8)
        initial.fit(x, generator)
        labels = (_unit(x).half() @ initial.centers).argmax(1)
        q = torch.zeros(n, self.k, device=x.device)
        q.scatter_(1, labels[:, None], 1.0)
        xx = x.square()
        for iteration in range(17):
            mass = q.sum(0).clamp_min_(1e-4)
            means = (q.T @ x) / mass[:, None]
            var = (q.T @ xx) / mass[:, None] - means.square()
            var = (0.97 * var + 0.03).clamp_(0.12, 5.0)
            weights = (mass + 2.0) / (n + 2.0 * self.k)
            if iteration != 16:
                inv = var.reciprocal()
                a = (means * inv).T
                b = (-0.5 * inv).T
                c = weights.log() - 0.5 * (
                    means.square() * inv + var.log()
                ).sum(1)
                logits = x @ a + xx @ b + c
                q = torch.softmax(logits, dim=1)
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
        logits = x @ self.a + xx @ self.b + self.c
        q = torch.softmax(logits, dim=-1)
        weighted = (
            q[:, None, :, :] * self.pool[None, :, :, None].float()
        )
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
        self.patch_pca = []
        self.map_pca = []
        self.dicts = []
        self.fishers = {}
        self.centers = None
        self.weights = None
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
            dc_weight = self.cfg["dc"]
            p = p + dc * dc_weight
            return p.flatten(2)
        return p.flatten(2)

    def _descriptor(self, x, stage):
        p = self._patches(x, stage)
        z = self.patch_pca[stage].transform(p)
        return _unit(z)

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
            pooled = pooled.sqrt_()
        else:
            pooled = pooled.pow_(self.cfg["power"])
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
                maps, stage, (122880, 114688, 98304, 65536)[stage]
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
                (19, 17, 15, 14)[stage]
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
                positions, max(1, math.ceil(57344 / len(maps)))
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
            pooled_sample = torch.cat(sample_parts, dim=0)[:57344]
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

        self.output_dim = (
            16 * self.dicts[1].count
            + 9 * self.dicts[2].count
            + 4 * self.dicts[3].count
            + self.fishers[1].output_dim
            + self.fishers[2].output_dim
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
        return self

    def encode(self, images):
        blocks = self._raw_blocks(images)
        norm = math.sqrt(sum(self.cfg["weights"]))
        result = []
        for x, center, weight in zip(
            blocks, self.centers, self.cfg["weights"]
        ):
            x = _unit(x - center)
            result.append(x * (math.sqrt(weight) / norm))
        return torch.cat(result, dim=1)

    def scores(self, images):
        return self.encode(images) @ self.weights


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
                blur=1.12,
                dims=(64, 160, 192, 192),
                mapdims=(128, 192, 192),
                whiten=(0.88, 0.66, 0.58, 0.54),
                mapwhiten=0.18,
                reg=(0.055, 0.10, 0.11, 0.12),
                counts=(384, 2048, 6144, 4096),
                perplexity=(10, 24, 38, 32),
                power=0.5,
                fisher_k=64,
                fisher_d=48,
                weights=(1.15, 0.72, 1.65, 0.85, 1.25),
                ridge=0.085,
                views=14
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
                weights=(1.3, 0.8, 1.6, 0.9, 1.1),
                ridge=0.075,
                views=14
            ),
            dict(
                mode=2,
                widths=(4, 3, 3, 3),
                contrast=0.058,
                dc=1.2,
                blur=1.18,
                dims=(80, 160, 192, 192),
                mapdims=(128, 192, 192),
                whiten=(0.72, 0.63, 0.54, 0.48),
                mapwhiten=0.15,
                reg=(0.075, 0.12, 0.15, 0.16),
                counts=(512, 2048, 6144, 4096),
                perplexity=(14, 30, 48, 40),
                power=0.47,
                fisher_k=64,
                fisher_d=48,
                weights=(1.0, 0.85, 1.7, 1.0, 1.25),
                ridge=0.095,
                views=14
            ),
            dict(
                mode=0,
                widths=(6, 3, 2, 3),
                contrast=0.075,
                dc=0.85,
                blur=1.30,
                dims=(80, 192, 192, 192),
                mapdims=(144, 192, 192),
                whiten=(0.82, 0.58, 0.52, 0.48),
                mapwhiten=0.12,
                reg=(0.075, 0.13, 0.14, 0.16),
                counts=(512, 2048, 6144, 4096),
                perplexity=(17, 36, 52, 40),
                power=0.5,
                fisher_k=64,
                fisher_d=48,
                weights=(1.2, 0.75, 1.6, 0.95, 1.2),
                ridge=0.11,
                views=14
            )
        ]

    def _make_views(self):
        shifts = [
            (0, 0), (-1, -1), (1, 1), (-1, 1), (1, -1),
            (0, -3), (0, 3), (-3, 0), (3, 0),
            (-2, -2), (2, 2), (-2, 2), (2, -2)
        ]
        grid = torch.arange(32, device=self.device)
        indices = []
        for dy, dx in shifts:
            yy = _reflect(grid + dy, 32)
            xx = _reflect(grid + dx, 32)
            base = yy[:, None] * 32 + xx[None, :]
            indices.append(base.flatten())
            indices.append(base.flip(1).flatten())
        self.views = torch.stack(indices)
        self.test_views = self.views[:10].contiguous()

    def _transform(self, images, view_ids):
        b = images.shape[0]
        flat = images.reshape(b, 1024, 3)
        indices = self.views.index_select(0, view_ids)
        return torch.gather(
            flat, 1, indices[:, :, None].expand(-1, -1, 3)
        ).reshape(b, 32, 32, 3)

    def _train_features(self, model, images, generator, num_views):
        n = len(images)
        features = torch.empty(
            n, model.output_dim, dtype=torch.float16, device=self.device
        )
        shift_pairs = max(0, num_views // 2 - 1)
        random_shifts = torch.randint(
            1, self.views.shape[0] // 2,
            (n, shift_pairs), device=self.device, generator=generator
        )
        batch = 64
        for start in range(0, n, batch):
            part = images[start:start + batch]
            b = len(part)
            accum = model.encode(part)
            accum.add_(model.encode(part.flip(2)))
            for j in range(shift_pairs):
                shift = random_shifts[start:start + b, j] * 2
                augmented = self._transform(part, shift)
                accum.add_(model.encode(augmented))
                accum.add_(model.encode(augmented.flip(2)))
            accum.mul_(1.0 / (2 + 2 * shift_pairs))
            features[start:start + b].copy_(accum)
        return features

    def _ridge(self, features, targets, ridge):
        n, d = features.shape
        device = features.device
        if n <= d:
            gram = torch.zeros(
                n, n, dtype=torch.float32, device=device
            )
            row_chunk = min(n, 4096)
            col_chunk = 8192
            for j in range(0, d, col_chunk):
                f = features[:, j:j + col_chunk].contiguous()
                ft = f.T
                for i in range(0, n, row_chunk):
                    part = f[i:i + row_chunk]
                    if self.device.type == "cuda":
                        product = torch.mm(
                            part, ft, out_dtype=torch.float32
                        )
                    else:
                        product = part.float() @ ft.float()
                    gram[i:i + row_chunk].add_(product)
                    del product
                del f, ft
            diagonal = gram.diagonal()
            reg = diagonal.mean() * ridge
            diagonal.add_(reg)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            chol, info = torch.linalg.cholesky_ex(
                gram.T, upper=False, check_errors=False,
                out=(gram.T, torch.empty((), device=device, dtype=torch.int32))
            )
            if info.item() != 0:
                raise RuntimeError("Regularized training kernel is not positive definite")
            alpha = torch.cholesky_solve(targets, chol)
            del chol, gram, diagonal
            weights = torch.empty(
                d, targets.shape[1], device=device, dtype=torch.float32
            )
            for j in range(0, d, 4096):
                block = features[:, j:j + 4096].float()
                weights[j:j + 4096] = block.T @ alpha
            return weights
        f = features.float()
        gram = f.T @ f
        gram.diagonal().add_(ridge * f.square().sum(1).mean())
        return torch.cholesky_solve(
            f.T @ targets, torch.linalg.cholesky(gram)
        )

    def _predict_tensor(self, image):
        views = image.reshape(1024, 3)[self.test_views].reshape(
            self.test_views.shape[0], 32, 32, 3
        )
        score = self.models[0].scores(views).mean(0)
        for model in self.models[1:]:
            score = score + model.scores(views).mean(0)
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
        torch.cuda.synchronize(self.device)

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
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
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
        for model_number, cfg in enumerate(self._configurations()):
            elapsed = time.monotonic() - started
            if durations:
                estimate = max(durations[-1], sum(durations) / len(durations))
                if elapsed + estimate * 1.35 + 100 > 4100:
                    break
            model_started = time.monotonic()
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed) + 104729 * model_number + 1729)
            sample_idx = torch.randperm(
                n, device=self.device, generator=generator
            )[:min(n, 3072)]
            sample = images.index_select(0, sample_idx)
            transforms = torch.randint(
                0, 10, (len(sample),), device=self.device, generator=generator
            )
            sample = self._transform(sample, transforms)
            model = _LocalKernel(cfg, self.device, generator)
            model.fit_dictionary(sample)
            model.fit_centering(sample[:min(1536, len(sample))])
            del sample, sample_idx, transforms
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()

            features = self._train_features(
                model, images, generator, cfg["views"]
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            model.weights = self._ridge(features, targets, cfg["ridge"])
            del features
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
