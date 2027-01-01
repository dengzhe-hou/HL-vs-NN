import math
import time
import numpy as np
import torch


def _unit(x, eps=1e-8):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True).clamp_min_(eps))


def _mm(a, b):
    if a.dtype == torch.float16 and a.is_cuda:
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.mm(a.float(), b.float())


def _sample_rows(x, count, generator):
    x = x.reshape(-1, x.shape[-1])
    if x.shape[0] <= count:
        return x
    idx = torch.randperm(x.shape[0], device=x.device, generator=generator)[:count]
    return x.index_select(0, idx)


def _gaussian_grid(source, target, sigma, device, margin=0.0):
    x = torch.arange(source, device=device, dtype=torch.float32)
    centers = torch.linspace(margin, source - 1 - margin, target, device=device)
    w = torch.exp(-0.5 * ((centers[:, None] - x[None]) / sigma).square())
    w = w / w.sum(1, keepdim=True)
    return (w[:, None, :, None] * w[None, :, None, :]).reshape(
        target * target, source * source
    )


def _spatial_pyramid(side, device):
    x = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    weights = []
    for size, width in ((1, 1.0), (2, 0.68), (3, 0.64)):
        if size == 1:
            w = torch.ones((1, side), device=device)
        else:
            centers = (torch.arange(size, device=device) + 0.5) / size
            w = torch.exp(-0.5 * ((x[None] - centers[:, None]) * size / width).square())
        w = w / w.sum(1, keepdim=True)
        weights.append(
            (w[:, None, :, None] * w[None, :, None, :]).reshape(
                size * size, side * side
            )
        )
    return torch.cat(weights).half()


def _geometry_grid(side, device, spread):
    coords = torch.arange(side, device=device, dtype=torch.float32)
    delta = coords[None, :] - coords[:, None]
    smooth = torch.exp(-0.5 * (delta / spread).square())
    smooth = smooth / smooth.sum(1, keepdim=True)
    derivative = smooth * delta
    derivative = derivative - derivative.sum(1, keepdim=True) * smooth
    derivative = derivative / derivative.abs().sum(1, keepdim=True).clamp_min(1e-5)
    eye = torch.eye(side, device=device)

    def product(a, b):
        return (a[:, None, :, None] * b[None, :, None, :]).reshape(
            side * side, side * side
        )

    return torch.stack(
        (
            product(eye, eye),
            product(smooth, smooth) * 0.85,
            product(derivative, smooth) * 1.25,
            product(smooth, derivative) * 1.25,
            product(derivative, derivative) * 1.05,
        ),
        dim=1,
    ).reshape(5 * side * side, side * side).half()


class _Projection:
    def __init__(self, dims, exponent, normalize=True):
        self.dims = dims
        self.exponent = exponent
        self.normalize = normalize

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).float()
        self.mean = x.mean(0)
        x = x - self.mean
        n, d = x.shape
        keep = min(self.dims, d, n)
        if d <= 1250:
            cov = (x.T @ x) / max(n - 1, 1)
            values, vectors = torch.linalg.eigh(cov)
            values = values[-keep:].flip(0)
            vectors = vectors[:, -keep:].flip(1)
        else:
            rank = min(d, n, max(keep + 96, 2 * keep))
            basis = torch.randn(
                d, rank, generator=generator, device=x.device, dtype=torch.float32
            )
            basis = torch.linalg.qr(basis, mode="reduced")[0]
            scale = x.square().mean().sqrt().clamp_min(1e-7)
            xh = (x / scale).half()
            del x
            for _ in range(3):
                z = _mm(xh, basis.half())
                z = z / math.sqrt(max(n, 1))
                q = _mm(xh.T, z.half()) / math.sqrt(max(n, 1))
                basis = torch.linalg.qr(q, mode="reduced")[0]
            z = _mm(xh, basis.half())
            cov = (z.T @ z) * (scale.square() / max(n - 1, 1))
            values, rotation = torch.linalg.eigh(cov)
            values = values[-keep:].flip(0)
            vectors = basis @ rotation[:, -keep:].flip(1)

        values = values.clamp_min(values[0].clamp_min(1e-8) * 1e-5)
        gains = (values + values.mean() * 0.025).pow(-self.exponent)
        gains = gains / (values * gains.square()).mean().sqrt().clamp_min(1e-7)
        matrix = vectors * gains[None, :]
        self.bias = -(self.mean @ matrix)
        self.matrix = matrix.half()
        self.dims = keep
        return self

    def __call__(self, x):
        shape = x.shape[:-1]
        z = _mm(x.reshape(-1, x.shape[-1]).half(), self.matrix)
        z = z + self.bias
        if self.normalize:
            z = _unit(z) * math.sqrt(self.dims)
        return z.reshape(*shape, self.dims)


class _LocalDescriptors:
    def __init__(self, kind, patch, stride, device):
        self.kind = kind
        self.patch = patch
        self.stride = stride
        self.device = device
        self.side = 28 if stride == 1 else 14
        self.n = self.side ** 2
        self.color_matrix = torch.tensor(
            [
                [0.299, 0.7071068, 0.4082483],
                [0.587, 0.0, -0.8164966],
                [0.114, -0.7071068, 0.4082483],
            ],
            device=device,
        )
        centers = (torch.arange(self.side, device=device) + 0.5) * (
            28.0 / self.side
        ) + 1.5
        if kind in ("raw", "contrast", "opponent"):
            offsets = torch.arange(patch, device=device) - (patch - 1) / 2
            ix = torch.floor(centers[:, None] + offsets[None] + 0.5).long()
            ix = torch.where(ix < 0, -ix, ix)
            ix = torch.where(ix > 31, 62 - ix, ix)
            self.indices = (
                ix[:, None, :, None] * 32 + ix[None, :, None, :]
            ).reshape(-1)
        else:
            angles = torch.arange(8, device=device) * (math.pi / 8)
            self.directions = torch.stack((angles.cos(), angles.sin()), dim=0)
            cells = 4 if kind != "finehog" else 3
            self.cells = cells
            offsets = (torch.arange(cells, device=device) - (cells - 1) / 2) * patch
            locations = centers[:, None] + offsets[None]
            positions = torch.arange(32, device=device, dtype=torch.float32)
            w = torch.exp(
                -0.5
                * ((locations[:, :, None] - positions[None, None]) / (patch * 0.60)).square()
            )
            w = w / w.sum(-1, keepdim=True)
            self.cell_weights = w.reshape(-1, 32).half()

    def _raw(self, images):
        b = images.shape[0]
        rgb = images.reshape(b, 1024, 3)
        yuv = rgb @ self.color_matrix
        p = yuv.index_select(1, self.indices).reshape(
            b, self.n, self.patch * self.patch, 3
        )
        avg = p.mean(2, keepdim=True)
        centered = p - avg
        if self.kind == "contrast":
            scale = centered.square().mean(2, keepdim=True)
            centered = centered * torch.rsqrt(scale + 0.0016)
            centered = centered.clamp(-3.0, 3.0)
        else:
            energy = centered.square().mean(2, keepdim=True)
            scale = energy[..., :1] + 0.45 * energy[..., 1:].mean(-1, keepdim=True)
            centered = centered * torch.rsqrt(scale + 0.0012)
            centered = centered.clamp(-3.5, 3.5)
            if self.kind == "opponent":
                centered = torch.cat(
                    (
                        centered[..., :1],
                        1.4 * centered[..., 1:],
                        centered[..., :1].abs() - centered[..., :1].abs().mean(
                            2, keepdim=True
                        ),
                    ),
                    dim=-1,
                )
        dc = avg.squeeze(2)
        dc = torch.cat(((dc[..., :1] - 0.48) * 2.0, dc[..., 1:] * 3.0), dim=-1)
        return torch.cat((centered.flatten(2), dc * 1.8), dim=-1)

    def _cell_pool(self, x):
        b, _, _, c = x.shape
        w = self.cell_weights
        z = torch.matmul(w, x.reshape(b, 32, 32 * c).half())
        z = z.reshape(b, w.shape[0], 32, c).transpose(1, 2)
        z = torch.matmul(w, z.reshape(b, 32, -1))
        z = z.reshape(b, self.side, self.cells, self.side, self.cells, c)
        return z.permute(0, 3, 1, 4, 2, 5).reshape(
            b, self.n, self.cells * self.cells, c
        ).float()

    def _hog(self, images):
        b = images.shape[0]
        yuv = images @ self.color_matrix
        if self.kind == "colorhog":
            base = images
        else:
            base = yuv[..., :1]
        dx = torch.cat(
            (
                base[:, :, 1:2] - base[:, :, :1],
                base[:, :, 2:] - base[:, :, :-2],
                base[:, :, -1:] - base[:, :, -2:-1],
            ),
            dim=2,
        )
        dy = torch.cat(
            (
                base[:, 1:2] - base[:, :1],
                base[:, 2:] - base[:, :-2],
                base[:, -1:] - base[:, -2:-1],
            ),
            dim=1,
        )
        if self.kind == "colorhog":
            channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
            dx = dx.gather(-1, channel)
            dy = dy.gather(-1, channel)
        magnitude = (dx.square() + dy.square() + 1e-8).sqrt()
        direction = torch.cat((dx, dy), dim=-1) / magnitude
        cosine = direction @ self.directions
        unsigned = cosine.square().square().square()
        unsigned = unsigned * magnitude
        signed = unsigned * cosine
        pooled = self._cell_pool(torch.cat((unsigned, signed, yuv), dim=-1))
        histogram = pooled[..., :8].clamp_min(0)
        signed = pooled[..., 8:16]
        color = pooled[..., 16:]
        mass = histogram.mean((2, 3), keepdim=True)
        histogram = (histogram / (mass + 0.002)).clamp_max(7.0).sqrt()
        signed = (signed / (mass + 0.002)).clamp(-5.0, 5.0)
        signed = signed.sign() * signed.abs().sqrt()
        avg = color.mean(2, keepdim=True)
        centered = color - avg
        energy = centered.square().mean((2, 3), keepdim=True)
        centered = centered * torch.rsqrt(energy + 0.0016)
        dc = avg.squeeze(2)
        dc = torch.cat(((dc[..., :1] - 0.48) * 2.0, dc[..., 1:] * 3.0), dim=-1)
        return torch.cat(
            (
                histogram.flatten(2),
                signed.flatten(2) * 0.65,
                centered.flatten(2) * 0.85,
                dc * 2.0,
            ),
            dim=-1,
        )

    def __call__(self, images):
        if self.kind in ("raw", "contrast", "opponent"):
            return self._raw(images)
        return self._hog(images)


class _Fisher:
    def __init__(self, components, side, level, device):
        self.k = components
        self.side = side
        self.level = level
        self.device = device
        self.pyramid = _spatial_pyramid(side, device)
        self.spatial_scale = torch.tensor(
            [0.48] + [0.32] * 4 + [0.235] * 9,
            device=device,
            dtype=torch.float32,
        ).reshape(1, 14, 1)
        self.spatial_scale = self.spatial_scale / self.spatial_scale.norm()
        self.region = None
        if level < 2:
            self.next_side = 12 if level == 0 else 8
            sigma = (1.50 if side == 28 else 0.90) if level == 0 else 1.08
            margin = 1.25 if side == 28 else 0.65
            self.region = _gaussian_grid(
                side, self.next_side, sigma, device, margin
            ).half()

    def _calibrate(self, scores, target):
        lo, hi = 0.015, 5.0
        for _ in range(13):
            mid = (lo + hi) * 0.5
            probs = torch.softmax(scores * mid, dim=1)
            entropy = -(probs * probs.clamp_min(1e-12).log()).sum(1).mean().item()
            if entropy > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) * 0.5

    def fit(self, x, generator):
        x = _sample_rows(x, 180000, generator).float().contiguous()
        n, d = x.shape
        self.d = d
        self.k = min(self.k, n)
        k = self.k
        idx = torch.randperm(n, generator=generator, device=x.device)[:k]
        centers = _unit(x.index_select(0, idx))
        xnorm = _unit(x)
        for iteration in range(22):
            scores = xnorm @ centers.T
            best = scores.argmax(1)
            assignment = torch.zeros_like(scores)
            assignment.scatter_(1, best[:, None], 1.0)
            counts = assignment.sum(0)
            sums = assignment.T @ xnorm
            replacement = xnorm.index_select(
                0,
                torch.randint(n, (k,), generator=generator, device=x.device),
            )
            centers = _unit(torch.where((counts > 1)[:, None], sums, replacement))
        del scores, assignment, sums, xnorm

        x2 = x.square()
        global_var = x.var(0, unbiased=False).clamp_min(0.03)
        onehot = torch.zeros((n, k), device=x.device)
        onehot.scatter_(1, best[:, None], 1.0)
        q = onehot
        joint = torch.cat((x, x2), dim=1)
        target_entropy = (1.05, 1.30, 1.42)[self.level]
        for iteration in range(7):
            count = q.sum(0).clamp_min(1.0)
            stats = (q.T @ joint) / count[:, None]
            mean = stats[:, :d]
            var = (stats[:, d:] - mean.square()).clamp_min(0.0)
            shared = (var * count[:, None]).sum(0) / count.sum()
            shrink = (0.27, 0.41, 0.48)[self.level]
            var = (
                (1.0 - shrink) * var
                + shrink * shared[None]
                + 0.025 * global_var[None]
            ).clamp_min(0.025)
            priors = (count + n * 0.035 / k) / (count.sum() + n * 0.035)
            coef = torch.cat((mean / var, -0.5 / var), dim=1)
            bias = -0.5 * (mean.square() / var + var.log()).sum(1)
            scores = joint @ coef.T + bias
            if iteration in (0, 3, 6):
                temperature = self._calibrate(scores[: min(n, 12288)], target_entropy)
            q = torch.softmax(
                scores * temperature + 0.65 * priors.log()[None], dim=1
            )
        count = q.sum(0).clamp_min(1.0)
        stats = (q.T @ joint) / count[:, None]
        mean = stats[:, :d]
        var = (stats[:, d:] - mean.square()).clamp_min(0.0)
        shared = (var * count[:, None]).sum(0) / count.sum()
        var = (0.82 * var + 0.18 * shared[None] + 0.015 * global_var).clamp_min(0.02)
        self.prior = count / count.sum()
        self.coef = (coef.T * temperature).contiguous()
        self.bias = bias * temperature + 0.65 * priors.log()
        self.mean = mean
        self.invstd = var.rsqrt()
        self.invvar = var.reciprocal()
        self.component_scale = (self.prior * k).clamp_min(0.08).pow(-0.40)
        self.channels = k * (2 * d + 1)
        self.size = 14 * self.channels
        return self

    def statistics(self, x):
        b, length, d = x.shape
        x = x.float()
        joint = torch.cat((x, x.square()), dim=-1)
        scores = joint.reshape(-1, 2 * d) @ self.coef + self.bias
        q = torch.softmax(scores, dim=-1).reshape(b, length, self.k)
        ones = torch.ones((b, length, 1), device=x.device)
        return q.half(), torch.cat((ones, joint), dim=-1).half()

    def _moments(self, q, joint, pool):
        b, length, k = q.shape
        p = pool.shape[0]
        if p <= 16:
            weighted = pool[None, :, :, None] * q[:, None, :, :]
            weighted = weighted.transpose(2, 3).reshape(b, p * k, length)
            moments = torch.bmm(weighted, joint)
            return moments.reshape(b, p, k, 2 * self.d + 1).float()
        outer = (q.unsqueeze(-1) * joint.unsqueeze(2)).flatten(2)
        moments = torch.matmul(pool, outer)
        return moments.reshape(b, p, k, 2 * self.d + 1).float()

    def _encode(self, moments):
        d = self.d
        mass = moments[..., :1]
        first = moments[..., 1:d + 1]
        second = moments[..., d + 1:]
        centered = first - mass * self.mean
        second = (
            (second - self.mean * (first + centered)) * self.invvar - mass
        ) * 0.58
        first = centered * self.invstd
        zeroth = (mass - self.prior[:, None]) * 1.4
        fv = torch.cat((zeroth, first, second), dim=-1)
        fv = fv * self.component_scale[:, None]
        fv = fv.flatten(2)
        fv = fv * torch.rsqrt(fv.abs() + 2e-6)
        return _unit(fv)

    def regional(self, stats):
        return self._encode(self._moments(stats[0], stats[1], self.region))

    def final(self, stats, views):
        fv = self._encode(self._moments(stats[0], stats[1], self.pyramid))
        fv = fv.reshape(-1, views, 14, self.channels).mean(1)
        fv = _unit(fv) * self.spatial_scale
        return fv.flatten(1)


class _RegionalProjection:
    def __init__(self, side, out_dims, device, spread):
        self.side = side
        self.out_dims = out_dims
        self.geometry = _geometry_grid(side, device, spread)
        self.local = _Projection(176, 0.24)
        self.output = _Projection(out_dims, 0.34)

    def _assemble(self, x):
        b, p, d = x.shape
        z = torch.matmul(self.geometry, x.half())
        return z.reshape(b, p, 5 * d).float()

    def fit(self, regional, generator):
        x = _sample_rows(regional, 50000, generator)
        self.local.fit(x, generator)
        parts = []
        for start in range(0, len(regional), 64):
            z = self.local(regional[start:start + 64])
            parts.append(self._assemble(z).half())
        x = torch.cat(parts, dim=0)
        del parts
        self.output.fit(_sample_rows(x, 75000, generator), generator)
        return self

    def __call__(self, regional):
        return self.output(self._assemble(self.local(regional)))


class _Branch:
    def __init__(self, spec, device):
        kind, patch, stride, dims, components, zoom, spread = spec
        self.device = device
        self.descriptor = _LocalDescriptors(kind, patch, stride, device)
        self.initial = _Projection(dims, 0.43 if kind in (
            "raw", "contrast", "opponent"
        ) else 0.32)
        self.stages = [
            _Fisher(components, self.descriptor.side, 0, device),
            _Fisher(80, 12, 1, device),
            _Fisher(64, 8, 2, device),
        ]
        self.transitions = [
            _RegionalProjection(12, 64, device, spread),
            _RegionalProjection(8, 80, device, spread + 0.12),
        ]
        self.views = 4
        coords = torch.arange(32, device=device, dtype=torch.float32)
        source = (coords - 15.5) * zoom + 15.5
        source = torch.where(source < 0, -source, source)
        source = torch.where(source > 31, 62 - source, source)
        self.resize = (1.0 - (source[:, None] - coords[None]).abs()).clamp_min(0)
        self.level_scale = (0.49, 0.65, 0.58)
        self.weights = None
        self.intercept = None

    def augment(self, images):
        x = images.float() * (1.0 / 255.0)
        b = x.shape[0]
        scaled = torch.matmul(self.resize, x.reshape(b, 32, 96))
        scaled = scaled.reshape(b, 32, 32, 3).transpose(1, 2)
        scaled = torch.matmul(self.resize, scaled.reshape(b, 32, 96))
        scaled = scaled.reshape(b, 32, 32, 3).transpose(1, 2)
        return torch.stack(
            (x, x.flip(2), scaled, scaled.flip(2)), dim=1
        ).reshape(-1, 32, 32, 3)

    def fit_dictionary(self, images, generator):
        n = len(images)
        sample_idx = torch.randperm(n, device=self.device, generator=generator)[
            :min(1536, n)
        ]
        sample = images.index_select(0, sample_idx)
        chunks = []
        for i in range(0, len(sample), 48):
            batch = sample[i:i + 48]
            views = self.augment(batch).reshape(len(batch), self.views, 32, 32, 3)
            choices = torch.randint(
                self.views, (len(batch),), device=self.device, generator=generator
            )
            batch = views[torch.arange(len(batch), device=self.device), choices]
            chunks.append(self.descriptor(batch).half())
        raw = torch.cat(chunks)
        del chunks
        self.initial.fit(_sample_rows(raw, 140000, generator), generator)
        x = self.initial(raw).half()
        del raw
        for level, fisher in enumerate(self.stages):
            fisher.fit(x, generator)
            if level == 2:
                break
            region_parts = []
            count = min(len(x), 800 if level == 0 else 1100)
            for i in range(0, count, 24):
                stats = fisher.statistics(x[i:i + 24])
                region_parts.append(fisher.regional(stats).half())
            regional = torch.cat(region_parts)
            del region_parts, stats
            transition = self.transitions[level]
            transition.fit(regional, generator)
            next_parts = []
            for i in range(0, count, 32):
                next_parts.append(transition(regional[i:i + 32]).half())
            del regional
            for i in range(count, len(x), 24):
                stats = fisher.statistics(x[i:i + 24])
                next_parts.append(transition(fisher.regional(stats)).half())
            x = torch.cat(next_parts)
            del next_parts
        self.sizes = [stage.size for stage in self.stages]
        self.total_size = sum(self.sizes)

    def features(self, images):
        x = self.initial(self.descriptor(self.augment(images)))
        features = []
        for level, fisher in enumerate(self.stages):
            stats = fisher.statistics(x)
            features.append(
                fisher.final(stats, self.views) * self.level_scale[level]
            )
            if level < 2:
                regional = fisher.regional(stats)
                x = self.transitions[level](regional)
                del regional
            del stats
        return features

    def score(self, images):
        features = self.features(images)
        result = self.intercept
        for x, w in zip(features, self.weights):
            result = result + x @ w
        return result


class Classifier:
    def __init__(self):
        self.branches = []
        self._graph = None

    def _add_gram(self, gram, features):
        n = features.shape[0]
        tile = 4096
        for i in range(0, n, tile):
            stop_i = min(i + tile, n)
            a = features[i:stop_i]
            for j in range(0, i + 1, tile):
                stop_j = min(j + tile, n)
                b = features[j:stop_j]
                block = _mm(a, b.T)
                gram[i:stop_i, j:stop_j].add_(block)
                if i != j:
                    gram[j:stop_j, i:stop_i].add_(block.T)
                del block

    def _solve(self, gram, targets, ridge):
        n = len(gram)
        means = gram.mean(0)
        grand_mean = means.mean()
        for i in range(0, n, 2048):
            part = gram[i:i + 2048]
            part.sub_(means[None, :])
            part.sub_(means[i:i + 2048, None])
            part.add_(grand_mean)
        diag = gram.diagonal()
        regularization = ridge * diag.mean().clamp_min(1e-5)
        diag.add_(regularization)
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if info.item() != 0:
            del factor
            diag.add_(regularization * 4.0)
            factor = torch.linalg.cholesky(gram)
        alpha = torch.cholesky_solve(targets, factor)
        alpha = alpha - alpha.mean(0, keepdim=True)
        intercept = -(means @ alpha)
        return alpha, intercept

    def _unpack(self, packed, scale, begin, end):
        n = packed.shape[0]
        x = torch.empty((n, end - begin), dtype=torch.float16, device=self.device)
        for i in range(0, n, 1024):
            block = packed[i:i + 1024, begin:end].to(
                device=self.device, non_blocking=False
            )
            x[i:i + 1024] = block.half() * scale
        return x

    def _fit_branch(self, model, images, targets, generator, global_gram, deadline):
        model.fit_dictionary(images, generator)
        n = len(images)
        if time.monotonic() >= deadline:
            return None
        offsets = [0]
        for size in model.sizes:
            offsets.append(offsets[-1] + size)
        packed = torch.empty((n, model.total_size), dtype=torch.int8, device="cpu")
        scales = [
            model.level_scale[j] / (20.0 * math.sqrt(size))
            for j, size in enumerate(model.sizes)
        ]
        start_encode = time.monotonic()
        batch_size = 16 if model.descriptor.side == 28 else 24
        for i in range(0, n, batch_size):
            features = model.features(images[i:i + batch_size])
            codes = [
                (x / s).round_().clamp_(-127, 127).to(torch.int8)
                for x, s in zip(features, scales)
            ]
            packed[i:i + batch_size].copy_(torch.cat(codes, dim=1))
            del codes, features
            if i % (batch_size * 25) == 0 and time.monotonic() >= deadline:
                return None

        encode_time = time.monotonic() - start_encode
        gram = torch.zeros((n, n), dtype=torch.float32, device=self.device)
        for level in range(3):
            if time.monotonic() >= deadline:
                return None
            x = self._unpack(
                packed, scales[level], offsets[level], offsets[level + 1]
            )
            self._add_gram(gram, x)
            del x
            torch.cuda.synchronize()
        if time.monotonic() >= deadline:
            return None
        global_gram.add_(gram)
        alpha, intercept = self._solve(gram, targets, 0.115)
        del gram
        weights = []
        for level in range(3):
            size = model.sizes[level]
            w = torch.zeros(
                (size, targets.shape[1]), device=self.device, dtype=torch.float32
            )
            for i in range(0, n, 2048):
                block = packed[
                    i:i + 2048, offsets[level]:offsets[level + 1]
                ].to(self.device)
                x = block.half() * scales[level]
                w.add_(_mm(x.T, alpha[i:i + 2048].half()))
                del block, x
            weights.append(w)
        model.weights = weights
        model.intercept = intercept
        del packed, alpha
        torch.cuda.synchronize()
        return encode_time

    def _joint_projection(self, model, images, alpha, deadline):
        weights = [
            torch.zeros(
                (size, alpha.shape[1]), dtype=torch.float32, device=self.device
            )
            for size in model.sizes
        ]
        batch_size = 16 if model.descriptor.side == 28 else 24
        for i in range(0, len(images), batch_size):
            features = model.features(images[i:i + batch_size])
            coeff = alpha[i:i + batch_size].half()
            for w, x in zip(weights, features):
                w.add_(_mm(x.half().T, coeff))
            del features
            if i % (batch_size * 25) == 0:
                torch.cuda.synchronize()
                if time.monotonic() >= deadline:
                    return None
        return weights

    def _scores(self, images):
        scores = self.prior.expand(len(images), -1)
        for branch in self.branches:
            scores = scores + branch.score(images)
        return scores

    def _prepare_graph(self):
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._graph_output = self._scores(self._graph_input).argmax(1)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._graph_output = self._scores(self._graph_input).argmax(1)
        self._graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4070.0
        self.device = torch.device("cuda")
        self.branches = []
        self._graph = None
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(inverse)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        labels = torch.as_tensor(inverse, dtype=torch.long, device=self.device)
        targets = torch.zeros(
            (n, len(self.classes)), dtype=torch.float32, device=self.device
        )
        targets.scatter_(1, labels[:, None], 1.0)
        self.prior = targets.mean(0, keepdim=True)
        targets = targets - self.prior
        global_gram = torch.zeros(
            (n, n), dtype=torch.float32, device=self.device
        )

        specifications = [
            ("raw", 5, 1, 32, 64, 0.875, 0.94),
            ("hog", 2.0, 2, 48, 64, 0.875, 1.05),
            ("opponent", 8, 2, 48, 72, 0.84, 0.87),
            ("colorhog", 2.7, 2, 48, 72, 1.10, 1.18),
            ("contrast", 6, 1, 40, 64, 1.10, 1.00),
            ("finehog", 1.65, 1, 40, 64, 0.91, 0.84),
        ]

        durations = []
        encoding_times = []
        for spec in specifications:
            now = time.monotonic()
            if durations:
                estimate = max(durations[-1], sum(durations) / len(durations))
                if spec[2] == 1:
                    estimate = max(estimate, durations[0])
                if now + 1.20 * estimate + 55.0 > deadline:
                    break
            model = _Branch(spec, self.device)
            elapsed = self._fit_branch(
                model, images, targets, generator, global_gram, deadline
            )
            if elapsed is None:
                del model
                break
            self.branches.append(model)
            encoding_times.append(elapsed)
            durations.append(time.monotonic() - now)

        count = len(self.branches)
        if count == 0:
            raise RuntimeError("The first Fisher representation exceeded the fit budget.")

        joint = None
        joint_intercept = None
        remaining = deadline - time.monotonic()
        if count >= 2 and remaining > 1.30 * sum(encoding_times) + 70.0:
            global_gram.div_(count)
            alpha, joint_intercept = self._solve(global_gram, targets, 0.070)
            del global_gram
            alpha.div_(count)
            joint = []
            for branch in self.branches:
                weights = self._joint_projection(branch, images, alpha, deadline)
                if weights is None:
                    joint = None
                    break
                joint.append(weights)
            del alpha
        else:
            del global_gram

        if joint is not None:
            blend = 0.62
            for branch, weights in zip(self.branches, joint):
                for current, shared in zip(branch.weights, weights):
                    current.mul_((1.0 - blend) / count).add_(shared, alpha=blend)
                branch.intercept = (
                    branch.intercept * ((1.0 - blend) / count)
                    + joint_intercept * (blend / count)
                )
            del joint
        else:
            for branch in self.branches:
                for w in branch.weights:
                    w.div_(count)
                branch.intercept = branch.intercept / count

        del images, labels, targets
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self._prepare_graph()
        return self

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None]
        n = len(x)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        x = np.ascontiguousarray(x, dtype=np.uint8)
        if n == 1:
            self._graph_input.copy_(torch.from_numpy(x))
            self._graph.replay()
            return self.classes[self._graph_output.cpu().numpy()]

        # Replay the identical single-image graph for every input so that
        # matrix multiplication and reduction kernels never depend on batch size.
        images = torch.as_tensor(x, dtype=torch.uint8, device=self.device)
        predictions = torch.empty(n, dtype=torch.long, device=self.device)
        for i in range(n):
            self._graph_input.copy_(images[i:i + 1])
            self._graph.replay()
            predictions[i:i + 1].copy_(self._graph_output)

        return self.classes[predictions.cpu().numpy()]
