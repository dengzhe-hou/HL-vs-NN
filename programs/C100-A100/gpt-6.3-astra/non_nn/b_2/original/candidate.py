import math
import numpy as np
import torch


def _norm(x, dim=-1, eps=1e-12):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min(eps))


def _root(x):
    return x.sign() * x.abs().sqrt()


def _windows(x, width, stride=1, dilation=1):
    b, h, w, c = x.shape
    extent = (width - 1) * dilation + 1
    t = x.unfold(1, extent, stride).unfold(2, extent, stride)
    t = t[..., ::dilation, ::dilation]
    return t.permute(0, 1, 2, 4, 5, 3).reshape(
        b, t.shape[1], t.shape[2], width * width * c
    )


def _pool_matrix(side, width, stride, device):
    centers = torch.arange(
        0, side - width + 1, stride, dtype=torch.float32, device=device
    ) + (width - 1) * 0.5
    coords = torch.arange(side, dtype=torch.float32, device=device)
    delta = coords[None] - centers[:, None]
    w = torch.exp(-0.5 * (delta / (0.39 * width)).square())
    w.mul_(delta.abs() <= (width - 1) * 0.5)
    w.div_(w.sum(1, keepdim=True))
    return torch.einsum("ai,bj->abij", w, w).reshape(
        len(centers) ** 2, side ** 2
    ).contiguous()


def _spatial(side, grid, device, include_global=True):
    coords = (torch.arange(side, device=device, dtype=torch.float32) + 0.5) / side
    centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) / grid
    delta = (coords[None] - centers[:, None]) * grid
    w = torch.exp(-0.5 * (delta / 0.51).square())
    w.div_(w.sum(0, keepdim=True))
    p = torch.einsum("ai,bj->abij", w, w).reshape(grid * grid, side * side)
    if include_global:
        p = torch.cat((torch.ones_like(p[:1]), p), dim=0)
    return (p / p.sum(1, keepdim=True)).contiguous()


def _matmul32(a, b):
    if a.is_cuda and a.dtype == torch.float16:
        return torch.mm(a, b, out_dtype=torch.float32)
    return a @ b


class _Views:
    def __init__(self, device):
        self.device = device
        self.specs = (
            (32.0, 0.0, 0.0, 2.8),
            (28.0, 0.0, 0.0, 1.0),
            (28.0, 0.0, 4.0, 1.0),
            (28.0, 4.0, 0.0, 1.0),
            (28.0, 4.0, 4.0, 1.0),
            (35.0, -1.5, -1.5, 0.85),
        )
        self.transforms = []
        for size, top, left, weight in self.specs:
            self.transforms.append(
                (self._axis(size, top), self._axis(size, left))
            )
        weights = [s[3] for s in self.specs]
        self.weights = torch.tensor(
            weights + weights, dtype=torch.float32, device=device
        )
        self.weights.div_(self.weights.sum())
        self.count = len(self.weights)

    def _axis(self, size, offset):
        x = (torch.arange(32, device=self.device, dtype=torch.float32) + 0.5)
        x = x * (size / 32.0) + offset - 0.5
        x = torch.where(x < 0, -x, x)
        x = torch.where(x > 31, 62 - x, x)
        indices = torch.arange(32, device=self.device, dtype=torch.float32)
        return (1.0 - (x[:, None] - indices[None]).abs()).clamp_min_(0)

    def make(self, images):
        x = images.float().mul_(1.0 / 255.0)
        b = len(x)
        flat = x.reshape(b, 32, 96)
        result = [x]
        for ay, ax in self.transforms[1:]:
            y = torch.matmul(ay, flat).reshape(b, 32, 32, 3)
            y = torch.matmul(ax, y)
            result.append(y)
        y = torch.stack(result, dim=0)
        return torch.cat((y, y.flip(3)), dim=0).reshape(-1, 32, 32, 3)

    def random(self, images, generator):
        x = images.float().mul_(1.0 / 255.0)
        b = len(x)
        choices = torch.randint(
            0, 9, (b,), generator=generator, device=self.device
        ).clamp_max_(5)
        choices = torch.where(choices == 5, torch.zeros_like(choices), choices)
        zoom = torch.rand(b, generator=generator, device=self.device) < 0.11
        choices = torch.where(zoom, torch.full_like(choices, 5), choices)
        ay = torch.stack([z[0] for z in self.transforms])[choices]
        ax = torch.stack([z[1] for z in self.transforms])[choices]
        x = torch.bmm(ay, x.reshape(b, 32, 96)).reshape(b, 32, 32, 3)
        x = torch.matmul(ax[:, None], x)
        flip = torch.rand(
            b, 1, 1, 1, generator=generator, device=self.device
        ) < 0.5
        return torch.where(flip, x.flip(2), x)


class _PCA:
    def __init__(self, dims, whitening, floor):
        self.dims = dims
        self.whitening = whitening
        self.floor = floor

    def fit(self, x):
        x = x.reshape(-1, x.shape[-1])
        self.mean = x.mean(0)
        d = x.shape[-1]
        cov = torch.zeros((d, d), dtype=torch.float32, device=x.device)
        for i in range(0, len(x), 4096):
            z = x[i:i + 4096] - self.mean
            cov.addmm_(z.T, z)
        cov.div_(max(1, len(x) - 1))
        cov = (cov + cov.T) * 0.5
        values, vectors = torch.linalg.eigh(cov)
        values = values.flip(0)[:self.dims].clamp_min_(1e-10)
        vectors = vectors.flip(1)[:, :self.dims]
        regularizer = self.floor * values.mean()
        scale = (values + regularizer).pow(-0.5 * self.whitening)
        self.matrix = (vectors * scale).contiguous()
        self.bias = -(self.mean @ self.matrix)
        self.multiplier = math.sqrt(self.matrix.shape[1])
        return self

    def transform(self, x):
        shape = x.shape
        z = torch.addmm(self.bias, x.reshape(-1, shape[-1]), self.matrix)
        z = _norm(z) * self.multiplier
        return z.reshape(*shape[:-1], -1)


def _kmeans(x, k, generator, iterations):
    x = _norm(x)
    n, d = x.shape
    device = x.device
    if n >= k:
        ids = torch.randperm(n, device=device, generator=generator)[:k]
    else:
        ids = torch.randint(n, (k,), device=device, generator=generator)
    centers = x[ids].clone()
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(k, dtype=x.dtype, device=device)
        matrix = centers.T.contiguous()
        for start in range(0, n, 8192):
            batch = x[start:start + 8192]
            similarity = batch @ matrix
            labels = similarity.argmax(1)
            sums.index_add_(0, labels, batch)
            counts.index_add_(0, labels, torch.ones_like(labels, dtype=x.dtype))
        replacements = x[
            torch.randint(n, (k,), generator=generator, device=device)
        ]
        centers = torch.where(
            (counts >= 2)[:, None], _norm(sums), replacements
        )
    return centers.contiguous()


class _Fisher:
    def __init__(self, k, second_dims, temperature):
        self.k = k
        self.second_dims = second_dims
        self.temperature = temperature

    def _prepare(self):
        inv = self.variance.reciprocal()
        offset = self.prior.log() - 0.5 * (
            self.means.square() * inv + self.variance.log()
        ).sum(1)
        self.inv_std = inv.sqrt()
        self.inv_prior = self.prior.rsqrt()
        self.logit_matrix = (
            torch.cat((self.means * inv, -0.5 * inv), dim=1).T
            / self.temperature
        ).contiguous()
        self.logit_bias = offset / self.temperature

    def posterior(self, x):
        shape = x.shape
        z = x.reshape(-1, self.d)
        xx = torch.cat((z, z.square()), dim=1)
        logits = torch.addmm(self.logit_bias, xx, self.logit_matrix)
        return logits.softmax(-1).reshape(*shape[:-1], self.k)

    def fit(self, x, generator):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        n, self.d = x.shape
        self.second_dims = min(self.second_dims, self.d)
        device = x.device
        centers = _kmeans(x, self.k, generator, 17)
        self.means = centers * (0.68 * math.sqrt(self.d))
        global_var = x.var(0, unbiased=False).clamp_min_(0.03)
        self.variance = global_var[None].expand(self.k, -1).clone() * 0.70
        self.prior = torch.full((self.k,), 1.0 / self.k, device=device)
        for iteration in range(21):
            self._prepare()
            counts = torch.zeros(self.k, device=device)
            sums = torch.zeros_like(self.means)
            squares = torch.zeros_like(self.means)
            for start in range(0, n, 8192):
                batch = x[start:start + 8192]
                q = self.posterior(batch)
                counts.add_(q.sum(0))
                sums.addmm_(q.T, batch)
                squares.addmm_(q.T, batch.square())
            denom = counts[:, None].clamp_min(1e-5)
            means = sums / denom
            variance = squares / denom - means.square()
            variance = 0.88 * variance + 0.12 * global_var[None]
            variance = torch.maximum(variance, 0.095 * global_var[None] + 0.012)
            empty = counts < max(4.0, n / self.k * 0.007)
            replacement = x[
                torch.randint(n, (self.k,), device=device, generator=generator)
            ]
            self.means = torch.where(empty[:, None], replacement * 0.75, means)
            self.variance = torch.where(
                empty[:, None], global_var[None] * 0.70, variance
            )
            self.prior = counts + 0.002 * n / self.k
            self.prior.div_(self.prior.sum())
        self._prepare()
        self.output_dims = self.k * (1 + self.d + self.second_dims)
        return self

    def encode(self, x, spatial, q):
        b, length, d = x.shape
        r = spatial.shape[0]
        sd = self.second_dims
        weighted = q.transpose(1, 2)[:, None] * spatial[None, :, None]
        weighted = weighted.reshape(b, r * self.k, length)
        moments = torch.cat((x, x[..., :sd].square()), dim=2)
        stats = torch.bmm(weighted, moments).reshape(
            b, r, self.k, d + sd
        )
        mass = weighted.sum(2).reshape(b, r, self.k, 1)
        raw = stats[..., :d]
        first = (raw - mass * self.means) * self.inv_std
        second = (
            stats[..., d:]
            - 2.0 * raw[..., :sd] * self.means[:, :sd]
            + mass * self.means[:, :sd].square()
        ) / self.variance[:, :sd] - mass
        zero = (mass - self.prior[None, None, :, None]) * 1.5
        fv = torch.cat((zero, first, second * 0.7071067811865476), dim=-1)
        fv.mul_(self.inv_prior[None, None, :, None])
        fv = _root(fv)
        fv.mul_(torch.rsqrt(fv.square().sum(-1, keepdim=True) + 0.032))
        fv = _norm(fv.flatten(2))
        fv[:, 0].mul_(1.32)
        return _norm(fv.flatten(1))

    def local(self, x, q, pooling, dims):
        b, length, d = x.shape
        z = x[..., :dims]
        weighted = (q[..., None] * z[:, :, None]).reshape(
            b, length, self.k * dims
        )
        first = torch.matmul(pooling, weighted).reshape(
            b, pooling.shape[0], self.k, dims
        )
        mass = torch.matmul(pooling, q)
        first = (first - mass[..., None] * self.means[:, :dims])
        first.mul_(self.inv_std[:, :dims])
        first.mul_(self.inv_prior[None, None, :, None].sqrt())
        return _norm(_root(first).flatten(2))


class _Vocabulary:
    def __init__(self, size, sharpness):
        self.size = size
        self.sharpness = sharpness

    def fit(self, x, generator):
        z = _norm(x)
        centers = _kmeans(z, self.size, generator, 25)
        sample = z[:min(len(z), 16384)]
        gaps = []
        for i in range(0, len(sample), 4096):
            top = (sample[i:i + 4096] @ centers.T).topk(8, dim=1).values
            gaps.append(top[:, 0] - top[:, 7])
        temperature = (torch.cat(gaps).median() / self.sharpness).clamp(
            0.009, 0.085
        )
        self.matrix = (centers.T / temperature).contiguous()
        return self

    def encode(self, x):
        return (_norm(x) @ self.matrix).softmax(-1)


class _Descriptor:
    def __init__(self, mode, device):
        self.mode = mode
        self.opponent = torch.tensor(
            [
                [0.5773502692, 0.7071067812, 0.4082482905],
                [0.5773502692, -0.7071067812, 0.4082482905],
                [0.5773502692, 0.0, -0.8164965809],
            ],
            dtype=torch.float32,
            device=device,
        )
        angles = torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 8)
        self.unsigned = torch.stack((angles.cos(), angles.sin()), dim=0)
        angles = angles * 2
        self.signed = torch.stack((angles.cos(), angles.sin()), dim=0)
        if mode == 0:
            self.side = 27
            self.pool_width = 5
            self.pool_stride = 2
        elif mode == 1:
            self.side = 25
            self.pool_width = 5
            self.pool_stride = 2
        else:
            self.side = 12
            self.pool_width = 3
            self.pool_stride = 1

    def raw(self, x):
        opponent = x @ self.opponent
        if self.mode == 0:
            patches = _windows(opponent, 6).reshape(len(x), 27, 27, 36, 3)
            means = patches.mean(3, keepdim=True)
            residual = patches - means
            variance = residual.square().mean((3, 4), keepdim=True)
            residual.mul_(torch.rsqrt(variance + 0.0014))
            mean_color = means.squeeze(3)
            mean_color = torch.cat(
                (
                    (mean_color[..., :1] - 0.86) * 4.4,
                    mean_color[..., 1:] * 11.0,
                ),
                dim=-1,
            )
            contrast = (variance.squeeze(3) + 0.0002).log() * 0.46
            return torch.cat((residual.flatten(3), mean_color, contrast), dim=-1)

        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        dx[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        dx[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        dy[:, 1:-1] = x[:, 2:] - x[:, :-2]
        dy[:, 0] = x[:, 1] - x[:, 0]
        dy[:, -1] = x[:, -1] - x[:, -2]
        strongest = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, strongest)
        gy = dy.gather(-1, strongest)
        if self.mode == 2:
            gx = 0.55 * gx + 0.45 * dx.mean(-1, keepdim=True)
            gy = 0.55 * gy + 0.45 * dy.mean(-1, keepdim=True)
        magnitude = (gx.square() + gy.square() + 1e-10).sqrt()
        direction = torch.cat((gx, gy), dim=-1) / magnitude
        unsigned = (direction @ self.unsigned).square()
        unsigned = unsigned.square().square().square()
        unsigned.div_(unsigned.sum(-1, keepdim=True).clamp_min_(1e-8))
        signed = (direction @ self.signed).clamp_min_(0)
        signed = signed.square().square()
        signed.div_(signed.sum(-1, keepdim=True).clamp_min_(1e-8))
        grad = torch.cat((unsigned, signed * 0.65), dim=-1) * magnitude
        pixel = torch.cat((grad, opponent, opponent.square()), dim=-1)
        if self.mode == 1:
            cells = (
                pixel[:, :-1, :-1] + pixel[:, 1:, :-1]
                + pixel[:, :-1, 1:] + pixel[:, 1:, 1:]
            ) * 0.25
            patches = _windows(cells, 4, dilation=2)
        else:
            cells = pixel.unfold(1, 4, 2).unfold(2, 4, 2).mean((-1, -2))
            patches = _windows(cells, 4)
        patches = patches.reshape(len(x), self.side, self.side, 16, 22)
        hog = patches[..., :16]
        hog = hog / (hog.sum((3, 4), keepdim=True) + 0.035)
        hog = _norm(hog.clamp_min_(0).sqrt_().flatten(3))
        color = patches[..., 16:19]
        mean = color.mean(3, keepdim=True)
        color_variance = (
            patches[..., 19:22].mean(3, keepdim=True) - mean.square()
        ).clamp_min_(0)
        variation = (color - mean) * torch.rsqrt(
            color_variance.mean(-1, keepdim=True) + 0.0025
        )
        variation = variation.flatten(3) * 0.069
        brightness = (mean[..., 0] - 0.86) * 0.42
        chroma = mean[..., 1:].squeeze(3) * 0.9
        contrast = (color_variance.squeeze(3) + 0.0008).log() * 0.047
        if self.mode == 2:
            variation.mul_(1.25)
            brightness.mul_(1.3)
            chroma.mul_(1.3)
        return torch.cat((hog, variation, brightness, chroma, contrast), dim=-1)


class _Stage:
    def __init__(
        self, side, dims, k, second_dims, temperature, vocab_size,
        sharpness, hist_grid, device, pool_width=0, pool_stride=1
    ):
        self.side = side
        self.dims = dims
        self.fisher = _Fisher(k, second_dims, temperature)
        self.vocab = _Vocabulary(vocab_size, sharpness)
        self.fv_spatial = _spatial(side, 2, device)
        self.hist_spatial = _spatial(
            side, hist_grid, device, include_global=(hist_grid == 2)
        )
        self.pool = None
        if pool_width:
            self.pool = _pool_matrix(side, pool_width, pool_stride, device)
            self.pooled_side = math.isqrt(self.pool.shape[0])
        self.fv_dims = 5 * k * (1 + dims + second_dims)
        self.hist_dims = self.hist_spatial.shape[0] * vocab_size

    def fit(self, x, generator):
        self.fisher.fit(x, generator)
        self.vocab.fit(x, generator)

    def pooled(self, x, q, words):
        hist = torch.matmul(self.pool, words)
        hist = _norm(hist.clamp_min_(0).sqrt_())
        local = self.fisher.local(x, q, self.pool, 8)
        return torch.cat((hist, local * 0.80), dim=-1)

    def forward(self, x, features=True):
        q = self.fisher.posterior(x)
        words = self.vocab.encode(x)
        pooled = self.pooled(x, q, words) if self.pool is not None else None
        if not features:
            return pooled
        fv = self.fisher.encode(x, self.fv_spatial, q)
        hist = torch.matmul(self.hist_spatial, words)
        hist = _norm(hist.clamp_min_(0).sqrt_())
        if self.hist_spatial.shape[0] == 5:
            hist[:, 0].mul_(1.32)
        hist = _norm(hist.flatten(1))
        return fv, hist, pooled


class _Pipeline:
    def __init__(self, mode, device, generator, views):
        self.mode = mode
        self.device = device
        self.generator = generator
        self.views = views
        self.descriptor = _Descriptor(mode, device)
        desc = self.descriptor
        self.base_pca = _PCA(40, 0.78 if mode == 0 else 0.60, 0.055)
        self.base = _Stage(
            desc.side, 40, 64, 40, 1.32, 1536, 3.35, 3,
            device, desc.pool_width, desc.pool_stride
        )
        self.mid_pool_pca = _PCA(96, 0.58, 0.045)
        self.mid_pca = _PCA(64, 0.66, 0.055)
        self.mid = _Stage(
            self.base.pooled_side - 2, 64, 128, 24, 1.40,
            3072, 3.65, 3, device, 3, 1
        )
        self.top_pool_pca = _PCA(112, 0.55, 0.045)
        self.top_pca = _PCA(64, 0.63, 0.060)
        self.top = _Stage(
            self.mid.pooled_side - 2, 64, 96, 16, 1.43,
            2048, 3.65, 2, device
        )
        self.stages = (self.base, self.mid, self.top)
        self.fv_dims = tuple(stage.fv_dims for stage in self.stages)
        self.hist_dims = tuple(stage.hist_dims for stage in self.stages)
        self.sample_batch = (48, 32, 80)[mode]
        self.batch = (10, 8, 20)[mode]

    def _sample(self, images, transform, count, per_image):
        n = min(len(images), (count + per_image - 1) // per_image)
        permutation = torch.randperm(
            len(images), generator=self.generator, device=self.device
        )[:n]
        samples = []
        for start in range(0, n, self.sample_batch):
            batch = images[permutation[start:start + self.sample_batch]]
            batch = self.views.random(batch, self.generator)
            z = transform(batch)
            z = z.reshape(len(batch), -1, z.shape[-1])
            ids = torch.randint(
                z.shape[1], (len(batch), per_image),
                device=self.device, generator=self.generator
            )
            selected = z.gather(1, ids[..., None].expand(-1, -1, z.shape[-1]))
            samples.append(selected.flatten(0, 1).contiguous())
        return torch.cat(samples, dim=0)[:count]

    def _base(self, x):
        z = self.base_pca.transform(self.descriptor.raw(x))
        return z.reshape(len(x), -1, z.shape[-1])

    def _base_pool(self, x):
        return self.base.forward(self._base(x), False)

    def _mid_input_from_pool(self, pooled):
        z = self.mid_pool_pca.transform(pooled)
        side = self.base.pooled_side
        return _windows(z.reshape(len(z), side, side, -1), 3)

    def _mid_input(self, x):
        return self._mid_input_from_pool(self._base_pool(x))

    def _mid_pool(self, x):
        z = self.mid_pca.transform(self._mid_input(x))
        return self.mid.forward(z.reshape(len(z), -1, z.shape[-1]), False)

    def _top_input_from_pool(self, pooled):
        z = self.top_pool_pca.transform(pooled)
        side = self.mid.pooled_side
        return _windows(z.reshape(len(z), side, side, -1), 3)

    def _top_input(self, x):
        return self._top_input_from_pool(self._mid_pool(x))

    def fit(self, images):
        raw = self._sample(images, self.descriptor.raw, 192000, 24)
        self.base_pca.fit(raw)
        sample = self.base_pca.transform(raw)
        del raw
        self.base.fit(sample, self.generator)
        del sample

        pooled = self._sample(images, self._base_pool, 112000, 20)
        self.mid_pool_pca.fit(pooled)
        del pooled
        raw = self._sample(images, self._mid_input, 176000, 22)
        self.mid_pca.fit(raw)
        sample = self.mid_pca.transform(raw)
        del raw
        self.mid.fit(sample, self.generator)
        del sample

        pooled = self._sample(images, self._mid_pool, 80000, 16)
        self.top_pool_pca.fit(pooled)
        del pooled
        raw = self._sample(images, self._top_input, 144000, 16)
        self.top_pca.fit(raw)
        sample = self.top_pca.transform(raw)
        del raw
        self.top.fit(sample, self.generator)
        del sample
        return self

    def _combine(self, x, n):
        z = x.reshape(self.views.count, n, -1)
        return _norm((z * self.views.weights[:, None, None]).sum(0))

    def encode(self, images):
        n = len(images)
        views = self.views.make(images)
        base = self._base(views)
        del views
        fv, hist, pooled = self.base.forward(base)
        del base
        out_fv = [self._combine(fv, n)]
        out_hist = [self._combine(hist, n)]
        del fv, hist
        z = self.mid_pca.transform(self._mid_input_from_pool(pooled))
        del pooled
        z = z.reshape(len(z), -1, z.shape[-1])
        fv, hist, pooled = self.mid.forward(z)
        del z
        out_fv.append(self._combine(fv, n))
        out_hist.append(self._combine(hist, n))
        del fv, hist
        z = self.top_pca.transform(self._top_input_from_pool(pooled))
        del pooled
        z = z.reshape(len(z), -1, z.shape[-1])
        fv, hist, _ = self.top.forward(z)
        out_fv.append(self._combine(fv, n))
        out_hist.append(self._combine(hist, n))
        return out_fv, out_hist


class Classifier:
    def __init__(self):
        self.pipelines = []
        self.hist_banks = []
        self.hist_means = []
        self.fv_means = []
        self.fv_weights = []

    def _center(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, device=self.device, dtype=torch.float32)
        for i in range(0, n, 512):
            mean.add_(bank[i:i + 512].float().sum(0))
        mean.div_(n)
        for i in range(0, n, 512):
            z = bank[i:i + 512].float()
            bank[i:i + 512].copy_(_norm(z - mean))
        return mean

    def _gram_add(self, gram, bank, weight):
        block = 1536 if self.cuda else 256
        for i in range(0, self.n, block):
            end = min(i + block, self.n)
            values = _matmul32(bank[i:end], bank.T)
            gram[i:end].add_(values, alpha=weight)
            del values

    def _pack_and_accumulate(self, bank, gram, weight):
        n, d = bank.shape
        packed = torch.empty((n, d), dtype=torch.int8, device="cpu")
        scale = torch.empty((n, 1), dtype=torch.float32, device=self.device)
        for start in range(0, n, 384):
            end = min(n, start + 384)
            z = bank[start:end].float()
            s = z.abs().amax(1, keepdim=True).clamp_min_(1e-12) / 127.0
            q = (z / s).round_().clamp_(-127, 127).to(torch.int8)
            scale[start:end].copy_(s)
            packed[start:end].copy_(q)
            bank[start:end].copy_(q.float() * s)
        self._gram_add(gram, bank, weight)
        return packed, scale

    def _primal(self, packed, scale, alpha, weight):
        n, d = packed.shape
        w = torch.zeros(
            (d, alpha.shape[1]), dtype=torch.float32, device=self.device
        )
        for start in range(0, n, 768):
            end = min(n, start + 768)
            q = packed[start:end].to(self.device)
            z = (q.float() * scale[start:end]).to(self.dtype)
            w.addmm_(z.float().T, alpha[start:end])
        w.mul_(weight)
        return w.contiguous()

    def _hist_kernel(self, x):
        return x * (0.76 + x * (0.19 + 0.05 * x))

    def _solve(self, gram, targets):
        gram.diagonal().add_(0.085)
        if self.cuda:
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.22)
            factor = torch.linalg.cholesky(gram)
        return torch.cholesky_solve(targets, factor).contiguous()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.dtype = torch.float16 if self.cuda else torch.float32
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        self.n = len(labels)
        self.constant = len(self.classes) == 1
        self.pipelines = []
        self.hist_banks = []
        self.hist_means = []
        self.fv_means = []
        self.fv_weights = []
        if self.constant:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        indices = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.zeros(
            (self.n, len(self.classes)), dtype=torch.float32, device=self.device
        )
        targets.scatter_(1, indices[:, None], 1.0)
        self.class_mean = targets.mean(0)
        targets.sub_(self.class_mean)
        self.views = _Views(self.device)
        self.mode_weights = (0.345, 0.365, 0.290)
        self.fv_mix = (0.165, 0.260, 0.145)
        self.hist_mix = (0.105, 0.205, 0.120)
        self.hist_total = sum(self.hist_mix)

        gram = torch.zeros(
            (self.n, self.n), dtype=torch.float32, device=self.device
        )
        packed_banks = []
        for mode in range(3):
            pipe = _Pipeline(mode, self.device, self.generator, self.views)
            pipe.fit(images)
            self.pipelines.append(pipe)
            if self.cuda:
                torch.cuda.empty_cache()
            hist_banks = [
                torch.empty(
                    (self.n, d), dtype=self.dtype, device=self.device
                ) for d in pipe.hist_dims
            ]
            fv_banks = [
                torch.empty(
                    (self.n, d), dtype=self.dtype, device=self.device
                ) for d in pipe.fv_dims
            ]
            for start in range(0, self.n, pipe.batch):
                end = min(start + pipe.batch, self.n)
                fvs, hists = pipe.encode(images[start:end])
                for j in range(3):
                    fv_banks[j][start:end].copy_(fvs[j])
                    hist_banks[j][start:end].copy_(hists[j])
                del fvs, hists

            self.hist_means.append([self._center(bank) for bank in hist_banks])
            self.hist_banks.append(hist_banks)
            means = []
            compressed = []
            for j in range(3):
                bank = fv_banks[j]
                means.append(self._center(bank))
                weight = self.mode_weights[mode] * self.fv_mix[j]
                compressed.append(self._pack_and_accumulate(bank, gram, weight))
                fv_banks[j] = None
                del bank
            self.fv_means.append(means)
            packed_banks.append(compressed)
            del fv_banks
            if self.cuda:
                torch.cuda.empty_cache()

        del images
        block = 1024 if self.cuda else 128
        for start in range(0, self.n, block):
            end = min(self.n, start + block)
            similarity = torch.zeros(
                (end - start, self.n), dtype=torch.float32, device=self.device
            )
            for mode in range(3):
                for j in range(3):
                    bank = self.hist_banks[mode][j]
                    weight = (
                        self.mode_weights[mode] * self.hist_mix[j] / self.hist_total
                    )
                    value = _matmul32(bank[start:end], bank.T)
                    similarity.add_(value, alpha=weight)
                    del value
            gram[start:end].add_(
                self._hist_kernel(similarity), alpha=self.hist_total
            )
            del similarity

        self.alpha = self._solve(gram, targets)
        del gram, targets
        if self.cuda:
            torch.cuda.empty_cache()

        for mode in range(3):
            weights = []
            for j in range(3):
                packed, scale = packed_banks[mode][j]
                weight = self.mode_weights[mode] * self.fv_mix[j]
                weights.append(self._primal(packed, scale, self.alpha, weight))
                packed_banks[mode][j] = None
                del packed, scale
            self.fv_weights.append(weights)
        del packed_banks, compressed
        if self.cuda:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        return self

    def _scores(self, images):
        b = len(images)
        similarity = torch.zeros(
            (b, self.n), dtype=torch.float32, device=self.device
        )
        scores = self.class_mean[None].expand(b, -1).clone()
        for mode, pipe in enumerate(self.pipelines):
            fvs, hists = pipe.encode(images)
            for j in range(3):
                z = _norm(fvs[j] - self.fv_means[mode][j])
                scores.addmm_(z, self.fv_weights[mode][j])
                h = _norm(hists[j] - self.hist_means[mode][j]).to(self.dtype)
                bank = self.hist_banks[mode][j]
                weight = self.mode_weights[mode] * self.hist_mix[j] / self.hist_total
                similarity.add_(_matmul32(h, bank.T), alpha=weight)
            del fvs, hists
        scores.addmm_(
            self._hist_kernel(similarity), self.alpha, alpha=self.hist_total
        )
        return scores

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(len(X), self.classes[0], dtype=self.classes.dtype)
        images = torch.as_tensor(
            np.ascontiguousarray(X), dtype=torch.uint8, device=self.device
        )
        results = []
        for i in range(len(images)):
            results.append(self._scores(images[i:i + 1]).argmax(1))
        return self.classes[torch.cat(results).cpu().numpy()]
