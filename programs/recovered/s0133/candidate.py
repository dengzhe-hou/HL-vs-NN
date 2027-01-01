import math
import time
import numpy as np
import torch


def _unit(x, eps=1e-8):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)


def _mm(x, y):
    if x.is_cuda and x.dtype == torch.float16:
        return torch.mm(x, y, out_dtype=torch.float32)
    return x @ y


def _reflect(x, size):
    x = x.remainder(2 * size - 2)
    return torch.minimum(x, 2 * size - 2 - x)


def _patch_indices(size, width, device):
    a = torch.arange(size, device=device)
    d = torch.arange(width, device=device) - width // 2
    i = _reflect(a[:, None] + d[None, :], size)
    return (i[:, None, :, None] * size + i[None, :, None, :]).reshape(
        size * size, width * width
    )


def _blur_matrix(size, device, dtype):
    n = size // 2
    i = torch.arange(n, device=device)[:, None] * 2
    j = _reflect(i + torch.arange(-1, 3, device=device), size)
    w = torch.tensor([1., 3., 3., 1.], device=device) / 8
    a = torch.zeros(n, size, device=device)
    a.scatter_add_(1, j, w.expand(n, -1))
    return a.to(dtype)


def _spatial_matrix(size, grid, device, dtype, global_bin=False):
    pos = (torch.arange(size, device=device).float() + 0.5) / size
    center = (torch.arange(grid, device=device).float() + 0.5) / grid
    w = torch.exp(-0.5 * ((pos[None] - center[:, None]) * grid / 0.61).square())
    w = w / w.sum(1, keepdim=True)
    w = (w[:, None, :, None] * w[None, :, None, :]).reshape(
        grid * grid, size * size
    )
    if global_bin:
        w = torch.cat([w, torch.full_like(w[:1], 1. / (size * size))])
    return w.to(dtype)


class _KernelStage:
    def __init__(self, size, width, dims, landmarks, output, gamma,
                 exponent, device, dtype, first=False, variant=0):
        self.size = size
        self.width = width
        self.dims = dims
        self.landmarks = landmarks
        self.output = output
        self.gamma = gamma
        self.exponent = exponent
        self.device = device
        self.dtype = dtype
        self.first = first
        self.variant = variant
        self.index = _patch_indices(size, width, device)
        self.blur = _blur_matrix(size, device, dtype)
        self.chunk = 32768 if landmarks <= 2048 else 16384

    def _raw(self, x, positions=None):
        b, n, c = x.shape
        if positions is None:
            p = x[:, self.index, :]
            p = p.reshape(-1, self.width * self.width, c)
        else:
            rows, loc = positions
            p = x[rows[:, None], self.index[loc]]
        p = p.float()
        if self.first:
            if self.variant == 2:
                rgb = p[:, :, :3]
                rgb = rgb - 0.87 * rgb.mean(1, keepdim=True)
                p = torch.cat([rgb, p[:, :, 3:]], dim=2)
            else:
                m = p.mean(1, keepdim=True)
                if self.variant == 1:
                    p = p - 0.96 * m
                elif self.variant == 3:
                    p = p - 0.78 * m
                else:
                    p = p - 0.89 * m
            p = p.flatten(1)
            return p * torch.rsqrt(
                p.square().mean(1, keepdim=True) + 0.0016
            )
        return p.flatten(1)

    def sample(self, x, count, generator):
        b, n, c = x.shape
        count = min(count, b * n)
        rows = torch.randint(b, (count,), device=self.device, generator=generator)
        loc = torch.randint(n, (count,), device=self.device, generator=generator)
        parts = []
        for i in range(0, count, 4096):
            parts.append(self._raw(x, (rows[i:i + 4096], loc[i:i + 4096])))
        return torch.cat(parts)

    def _project(self, p):
        p = (p - self.mean).to(self.dtype)
        z = _mm(p, self.rotation)
        return _unit(z, self.floor).to(self.dtype)

    def _kernel(self, z):
        k = _mm(z, self.anchors)
        return k.sub_(1.).mul_(self.gamma).exp_()

    def fit(self, raw, generator):
        n, d = raw.shape
        self.mean = raw.mean(0)
        raw.sub_(self.mean)
        cov = raw.T @ raw
        cov.div_(max(1, n - 1))
        eig, vec = torch.linalg.eigh(cov)
        keep = min(self.dims, d, n)
        eig = eig[-keep:].flip(0).clamp_min_(0)
        vec = vec[:, -keep:].flip(1)
        regularizer = eig.mean() * (0.075 if self.first else 0.12) + 1e-10
        scale = (eig + regularizer).pow(-self.exponent)
        rot = vec * scale
        self.rotation = rot.to(self.dtype).contiguous()
        expected = (eig * scale.square()).sum()
        self.floor = float(expected.item()) * (0.025 if self.first else 0.045) + 1e-8
        del cov, vec, rot
        z = _unit(_mm(raw.to(self.dtype), self.rotation), self.floor)
        m = min(self.landmarks, len(z))
        ids = torch.randperm(len(z), device=self.device, generator=generator)[:m]
        anchors = z[ids].contiguous()
        self.anchors = anchors.T.to(self.dtype).contiguous()
        gram = anchors @ anchors.T
        gram.sub_(1.).mul_(self.gamma).exp_()
        mean = gram.mean(0)
        gram.sub_(mean[None, :])
        gram.sub_(mean[:, None])
        gram.add_(mean.mean())
        eig, vec = torch.linalg.eigh(gram)
        keep = min(self.output, m - 1)
        eig = eig[-keep:].flip(0).clamp_min_(1e-5)
        vec = vec[:, -keep:].flip(1)
        vec = vec - vec.mean(0, keepdim=True)
        weights = vec / torch.sqrt(eig + 0.015)
        self.offset = mean @ weights
        self.mapping = weights.to(self.dtype).contiguous()
        self.outdim = keep
        del gram, vec, weights, anchors
        return z.to(self.dtype)

    def descriptors(self, x):
        b, n, c = x.shape
        if b * n <= self.chunk:
            return self._project(self._raw(x)).reshape(b, n, -1)
        step = max(1, self.chunk // n)
        return torch.cat([
            self._project(self._raw(x[i:i + step])).reshape(
                len(x[i:i + step]), n, -1
            ) for i in range(0, b, step)
        ])

    def transform(self, z):
        b, n, d = z.shape
        z = z.reshape(-1, d)
        y = torch.empty(len(z), self.outdim, device=self.device, dtype=self.dtype)
        for i in range(0, len(z), self.chunk):
            k = self._kernel(z[i:i + self.chunk])
            t = _mm(k.to(self.dtype), self.mapping)
            t.sub_(self.offset)
            y[i:i + len(t)] = t
        return y.reshape(b, n, self.outdim)

    def pooled_transform(self, z, spatial):
        b, n, d = z.shape
        flat = z.reshape(-1, d)
        k = self._kernel(flat).to(self.dtype)
        k = k.reshape(b, n, -1)
        k = torch.matmul(spatial, k).reshape(-1, k.shape[-1])
        out = _mm(k, self.mapping)
        out.sub_(self.offset)
        return out.reshape(b, spatial.shape[0], -1)

    def downsample(self, y):
        b, n, c = y.shape
        s = self.size
        y = y.reshape(b, s, s * c)
        y = torch.matmul(self.blur, y).reshape(b * (s // 2), s, c)
        y = torch.matmul(self.blur, y)
        return y.reshape(b, (s // 2) ** 2, c).contiguous()

    def advance(self, x):
        return self.downsample(self.transform(self.descriptors(x)))


class _Fisher:
    def __init__(self, components, dims, second, size, device, dtype):
        self.components = components
        self.dims = dims
        self.second = second
        self.device = device
        self.dtype = dtype
        self.spatial = _spatial_matrix(size, 2, device, dtype, True)

    def fit(self, z, generator):
        n, d = z.shape
        k = min(self.components, n)
        self.components = k
        self.dims = min(self.dims, d)
        self.second = min(self.second, self.dims)
        x = _unit(z.float())
        ids = torch.randperm(n, device=self.device, generator=generator)[:k]
        centers = x[ids].contiguous()
        xh = x.to(self.dtype)
        for iteration in range(19):
            sim = _mm(xh, centers.T.to(self.dtype).contiguous())
            if iteration < 12:
                idx = sim.argmax(1)
                q = torch.zeros_like(sim)
                q.scatter_(1, idx[:, None], 1.)
            else:
                top = sim.topk(min(2, k), dim=1).values
                gap = (top[:, 0] - top[:, -1]).mean()
                beta = (1.65 / gap.clamp_min(0.012)).clamp(12., 75.)
                q = torch.softmax(sim * beta, dim=1)
            mass = q.sum(0)
            new = _mm(q.T.to(self.dtype).contiguous(), xh)
            centers = torch.where((mass > 1.)[:, None], _unit(new), centers)
        self.centers = centers.T.to(self.dtype).contiguous()
        sim = _mm(xh, self.centers)
        top = sim.topk(min(2, k), dim=1).values
        gap = (top[:, 0] - top[:, -1]).mean()
        self.beta = float((1.55 / gap.clamp_min(0.012)).clamp(12., 75.).item())
        q = torch.softmax(sim * self.beta, dim=1)
        mass = q.sum(0).clamp_min_(1.)
        a = x[:, :self.dims]
        mu = (q.T @ a) / mass[:, None]
        var = (q.T @ a.square()) / mass[:, None] - mu.square()
        lower = a.var(0, unbiased=False).clamp_min(1e-7) * 0.16
        var = torch.maximum(var, lower[None])
        self.mu = mu
        self.invstd = var.rsqrt()
        self.invvar = var.reciprocal()
        self.prior = mass / mass.sum()
        self.prior_scale = (self.prior + 0.15 / k).rsqrt()
        self.outdim = 5 * k * (1 + self.dims + self.second)

    def encode(self, z):
        b, n, d = z.shape
        x = _unit(z.float())
        xh = x.to(self.dtype)
        sim = _mm(xh.reshape(-1, d), self.centers)
        q = torch.softmax(sim.mul_(self.beta), dim=1)
        q = q.reshape(b, n, self.components).transpose(1, 2)
        w = q[:, None] * self.spatial.float()[None, :, None, :]
        w = w.reshape(b, -1, n)
        mass = w.sum(2).reshape(b, 5, self.components, 1)
        a = x[:, :, :self.dims]
        moments = torch.cat([a, a[:, :, :self.second].square()], dim=2)
        if self.dtype == torch.float16:
            moments = moments.mul(16.).to(self.dtype)
            sums = torch.bmm(w.to(self.dtype), moments).float().mul_(1. / 16.)
        else:
            sums = torch.bmm(w, moments)
        sums = sums.reshape(b, 5, self.components, -1)
        first_raw = sums[..., :self.dims]
        first = (first_raw - mass * self.mu) * self.invstd
        s = self.second
        second = (
            sums[..., self.dims:]
            - 2. * first_raw[..., :s] * self.mu[:, :s]
            + mass * self.mu[:, :s].square()
        ) * self.invvar[:, :s] - mass
        zero = (mass - self.prior[None, None, :, None]) * 1.6
        fv = torch.cat([zero, first, second * 0.55], dim=3)
        fv.mul_(self.prior_scale[None, None, :, None])
        fv = fv.sign() * fv.abs().pow_(0.56)
        fv = _unit(fv.flatten(2))
        fv[:, -1].mul_(1.15)
        return _unit(fv.flatten(1))


class _Representation:
    def __init__(self, variant, device, dtype):
        self.variant = variant
        self.device = device
        self.dtype = dtype
        self.stages = []
        self.fishers = {}
        if variant == 0:
            config = [
                (32, 5, 64, 1536, 192, 2.8, 0.40),
                (16, 3, 384, 4096, 384, 3.5, 0.34),
                (8, 3, 512, 6144, 1024, 4.5, 0.30),
                (4, 3, 512, 4096, 3072, 4.1, 0.25),
            ]
        elif variant == 1:
            config = [
                (32, 3, 27, 1536, 160, 2.2, 0.38),
                (16, 5, 448, 4096, 384, 3.9, 0.33),
                (8, 3, 512, 6144, 1024, 5.0, 0.27),
                (4, 3, 512, 4096, 3072, 4.5, 0.23),
            ]
        elif variant == 2:
            config = [
                (32, 3, 84, 1536, 192, 2.6, 0.35),
                (16, 3, 384, 4096, 384, 3.4, 0.30),
                (8, 3, 512, 6144, 1024, 4.1, 0.25),
                (4, 3, 512, 4096, 3072, 3.8, 0.22),
            ]
        else:
            config = [
                (32, 5, 72, 1536, 192, 3.4, 0.34),
                (16, 3, 448, 4096, 384, 4.4, 0.28),
                (8, 3, 576, 6144, 1024, 5.4, 0.23),
                (4, 3, 576, 4096, 3072, 4.8, 0.20),
            ]
        for i, cfg in enumerate(config):
            self.stages.append(_KernelStage(
                *cfg, device, dtype, first=(i == 0), variant=variant
            ))
        self.spatial = {
            1: _spatial_matrix(16, 4, device, dtype),
            2: _spatial_matrix(8, 3, device, dtype),
            3: _spatial_matrix(4, 2, device, dtype),
        }
        self.views = self._make_views()
        self.color = torch.tensor([
            [0.57735027, 0.70710678, 0.40824829],
            [0.57735027, -0.70710678, 0.40824829],
            [0.57735027, 0., -0.81649658],
        ], device=device)
        angles = torch.arange(8, device=device).float() * (math.pi / 8)
        self.gradient_basis = torch.stack([angles.cos(), angles.sin()])

    def _make_views(self):
        a = torch.arange(32, device=self.device)
        if self.variant == 0:
            offsets = [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)]
        elif self.variant == 1:
            offsets = [(0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        elif self.variant == 2:
            offsets = [(0, 0), (-2, -2), (-2, 2), (2, -2), (2, 2)]
        else:
            offsets = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        indices = []
        for dy, dx in offsets:
            r = _reflect(a + dy, 32)
            c = _reflect(a + dx, 32)
            grid = r[:, None] * 32 + c[None, :]
            indices.extend([grid.flatten(), grid.flip(1).flatten()])
        return torch.stack(indices)

    def _input(self, x):
        x = x.reshape(-1, 1024, 3).float().mul_(1. / 255.).sub_(0.5)
        x = x @ self.color
        if self.variant == 1:
            x[:, :, 1:].mul_(1.45)
        elif self.variant == 3:
            x[:, :, 1:].mul_(1.25)
        if self.variant == 2:
            g = x[:, :, 0].reshape(-1, 32, 32)
            dx = torch.empty_like(g)
            dy = torch.empty_like(g)
            dx[:, :, 1:-1] = g[:, :, 2:] - g[:, :, :-2]
            dx[:, :, 0] = g[:, :, 1] - g[:, :, 0]
            dx[:, :, -1] = g[:, :, -1] - g[:, :, -2]
            dy[:, 1:-1] = g[:, 2:] - g[:, :-2]
            dy[:, 0] = g[:, 1] - g[:, 0]
            dy[:, -1] = g[:, -1] - g[:, -2]
            grad = torch.stack([dx, dy], dim=-1).reshape(-1, 1024, 2)
            mag = grad.square().sum(2, keepdim=True).add_(1e-5).sqrt_()
            orient = (grad @ self.gradient_basis).abs() / mag
            orient = orient.pow_(8).mul_(mag.sqrt_()).mul_(0.52)
            x = torch.cat([x, orient], dim=2)
        return x.to(self.dtype)

    def fit(self, images, generator):
        n = min(len(images), 1408)
        ids = torch.randperm(
            len(images), device=self.device, generator=generator
        )[:n]
        images = images[ids].reshape(n, 1024, 3)
        which = torch.randint(
            len(self.views), (n,), generator=generator, device=self.device
        )
        x = self._input(images[
            torch.arange(n, device=self.device)[:, None], self.views[which]
        ])
        for i, stage in enumerate(self.stages):
            raw = stage.sample(x, [98304, 65536, 49152, 24576][i], generator)
            z = stage.fit(raw, generator)
            del raw
            if i in (1, 2):
                if i == 1:
                    fisher = _Fisher(64, 48, 16, 16, self.device, self.dtype)
                else:
                    fisher = _Fisher(96, 64, 16, 8, self.device, self.dtype)
                fisher.fit(z, generator)
                self.fishers[i] = fisher
            del z
            if i != 3:
                parts = []
                for j in range(0, n, 32):
                    parts.append(stage.advance(x[j:j + 32]))
                x = torch.cat(parts)
                del parts
        self.compact_dim = sum(
            self.spatial[i].shape[0] * self.stages[i].outdim
            for i in (1, 2, 3)
        )
        self.fisher_dim = sum(f.outdim for f in self.fishers.values())

    def _compact_block(self, y):
        y = y.float()
        y = _unit(y)
        return _unit(y.flatten(1))

    def encode_views(self, x):
        x = self._input(x)
        compact = []
        fisher = []
        for i, stage in enumerate(self.stages):
            z = stage.descriptors(x)
            if i in self.fishers:
                fisher.append(self.fishers[i].encode(z))
            if i == 3:
                p = stage.pooled_transform(z, self.spatial[i])
                compact.append(self._compact_block(p))
            else:
                y = stage.transform(z)
                if i:
                    p = torch.matmul(self.spatial[i], y)
                    compact.append(self._compact_block(p))
                x = stage.downsample(y)
        return compact, fisher

    def encode(self, images, views_per_step=2):
        b = len(images)
        images = images.reshape(b, 1024, 3)
        accum = None
        v = len(self.views)
        for j in range(0, v, views_per_step):
            ix = self.views[j:j + views_per_step]
            nv = len(ix)
            x = images[:, ix, :].reshape(b * nv, 1024, 3)
            compact, fisher = self.encode_views(x)
            blocks = compact + fisher
            blocks = [a.reshape(b, nv, -1).sum(1) for a in blocks]
            if accum is None:
                accum = blocks
            else:
                for a, t in zip(accum, blocks):
                    a.add_(t)
        weights = (0.23, 0.39, 0.38, 0.44, 0.56)
        accum = [
            _unit(a).mul_(math.sqrt(w)) for a, w in zip(accum, weights)
        ]
        return torch.cat(accum[:3], dim=1), torch.cat(accum[3:], dim=1)


class _RidgeModel:
    def __init__(self, representation, device, dtype):
        self.rep = representation
        self.device = device
        self.dtype = dtype

    def _center(self, x):
        n, d = x.shape
        mean = torch.zeros(d, device=self.device)
        for i in range(0, n, 1024):
            mean.add_(x[i:i + 1024].float().sum(0))
        mean.div_(n)
        for i in range(0, n, 1024):
            x[i:i + 1024] = _unit(x[i:i + 1024].float() - mean)
        return mean

    def fit(self, images, targets):
        n = len(images)
        device = self.device
        dtype = self.dtype
        rep = self.rep
        a = torch.empty(n, rep.compact_dim, device=device, dtype=dtype)
        f = torch.empty(n, rep.fisher_dim, device=device, dtype=dtype)
        batch = 32 if self.device.type == "cuda" else 8
        for i in range(0, n, batch):
            x, y = rep.encode(images[i:i + batch], views_per_step=2)
            a[i:i + len(x)] = x
            f[i:i + len(y)] = y
        del x, y
        self.mean_a = self._center(a)
        self.mean_f = self._center(f)
        self.linear_a = 0.49
        self.linear_f = 0.34
        self.quadratic = 0.17
        gram = torch.empty(n, n, device=device, dtype=torch.float32)
        block = 1024
        at = a.T
        ft = f.T
        for i in range(0, n, block):
            end = min(i + block, n)
            ka = _mm(a[i:end], at)
            k = ka.square().mul_(self.quadratic)
            k.add_(ka, alpha=self.linear_a)
            del ka
            k.add_(_mm(f[i:end], ft), alpha=self.linear_f)
            gram[i:end] = k
            del k
        del at, ft
        gram.diagonal().add_(0.065)
        chol, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            del chol
            gram.diagonal().add_(0.20)
            chol = torch.linalg.cholesky(gram)
        del gram
        alpha = torch.cholesky_solve(targets, chol)
        del chol
        self.alpha = alpha
        self.wa = torch.zeros(
            a.shape[1], targets.shape[1], device=device, dtype=torch.float32
        )
        self.wf = torch.zeros(
            f.shape[1], targets.shape[1], device=device, dtype=torch.float32
        )
        for i in range(0, n, 1024):
            self.wa.addmm_(a[i:i + 1024].float().T, alpha[i:i + 1024])
            self.wf.addmm_(f[i:i + 1024].float().T, alpha[i:i + 1024])
        self.wa.mul_(self.linear_a)
        self.wf.mul_(self.linear_f)
        self.reference = a
        del f

    def scores(self, images):
        a, f = self.rep.encode(images, views_per_step=10)
        a = _unit(a - self.mean_a)
        f = _unit(f - self.mean_f)
        scores = a @ self.wa
        scores.addmm_(f, self.wf)
        k = _mm(a.to(self.dtype), self.reference.T)
        scores.addmm_(k.square_(), self.alpha, alpha=self.quadratic)
        return scores


class Classifier:
    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        else:
            torch.set_num_threads(1)
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        labels = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        targets = (
            labels[:, None] == torch.arange(len(self.classes), device=self.device)
        ).float()
        self.prior = targets.mean(0)
        targets.sub_(self.prior)
        self.models = []
        self.model_weights = []
        durations = []
        for variant in range(4):
            now = time.monotonic()
            if durations:
                estimate = max(durations) * (1.36 if variant == 1 else 1.20)
                if now - start + estimate > 4050.:
                    break
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                    free, total = torch.cuda.mem_get_info(self.device)
                    reserve = max(4 * 1024 ** 3, int(total * 0.10))
                    n = len(images)
                    required = (
                        n * (27648 + 59680) * 2
                        + 2 * n * n * 4
                        + 4 * 1024 ** 3
                    )
                    if free - reserve < required:
                        break
            begin = time.monotonic()
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed) + 104729 * variant)
            rep = _Representation(variant, self.device, self.dtype)
            rep.fit(images, generator)
            model = _RidgeModel(rep, self.device, self.dtype)
            model.fit(images, targets)
            self.models.append(model)
            self.model_weights.append((1., 0.95, 0.90, 0.98)[variant])
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            durations.append(time.monotonic() - begin)
        self.weight_sum = sum(self.model_weights)
        if self.device.type == "cuda":
            for model in self.models:
                model.scores(images[:1])
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        images = torch.as_tensor(
            np.ascontiguousarray(X),
            device=self.device,
            dtype=torch.uint8,
        )
        results = torch.empty(len(images), device=self.device, dtype=torch.long)

        # Keep identical matrix shapes and reduction order for every image.
        # All ten augmented views of each image remain vectorized.
        for i in range(len(images)):
            image = images[i:i + 1]
            scores = torch.zeros(
                1, len(self.classes), device=self.device, dtype=torch.float32
            )
            for model, weight in zip(self.models, self.model_weights):
                scores.add_(model.scores(image), alpha=weight)
            scores.div_(self.weight_sum).add_(self.prior)
            results[i:i + 1] = scores.argmax(1)

        return self.classes[results.cpu().numpy()]
