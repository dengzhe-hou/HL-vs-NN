import time
import math
import numpy as np
import torch


def _normalize(x, dim=-1, floor=1.0e-8):
    n = torch.linalg.vector_norm(x, dim=dim, keepdim=True, dtype=torch.float32)
    return x * n.clamp_min_(floor).reciprocal_().to(x.dtype)


def _power(x, p):
    return x.sign() * x.abs().clamp_min_(1.0e-12).pow_(p)


def _reflect(i, n):
    if n == 1:
        return torch.zeros_like(i)
    period = 2 * (n - 1)
    i = i.remainder(period)
    return torch.minimum(i, period - i)


def _pool_matrix(h, out, sigma, device, dtype):
    centers = (torch.arange(out, device=device, dtype=torch.float32) + 0.5)
    centers = centers * (h / out) - 0.5
    pixels = torch.arange(h, device=device, dtype=torch.float32)
    delta = pixels[None, :] - centers[:, None]
    w = torch.exp(-0.5 * (delta / sigma).square())
    w = w / w.sum(1, keepdim=True)
    return w.to(dtype)


def _pool(x, w):
    b, h, _, c = x.shape
    s = w.shape[0]
    z = torch.matmul(w, x.reshape(b, h, h * c))
    z = z.reshape(b * s, h, c)
    z = torch.matmul(w, z)
    return z.reshape(b, s, s, c)


def _eigensystem(cov, count):
    cov = (cov + cov.T) * 0.5
    vals, vecs = torch.linalg.eigh(cov)
    count = min(count, vals.numel())
    vals = vals[-count:].flip(0).clamp_min_(0)
    vecs = vecs[:, -count:].flip(1).contiguous()
    return vals, vecs


def _sample_rows(x, count, rng):
    n = x.shape[0]
    if n <= count:
        return x
    ids = torch.randint(n, (count,), device=x.device, generator=rng)
    return x.index_select(0, ids)


class _Fisher:
    def __init__(self, components=48, dims=64):
        self.components = components
        self.dims = dims

    def _posterior(self, x):
        x = x.float()
        scores = x @ self.linear
        scores.addmm_(x.square(), self.quadratic)
        scores.add_(self.bias)
        return torch.softmax(scores, dim=1)

    def _set_params(self, mu, var, weights):
        self.mu = mu
        self.var = var
        self.weights = weights
        inv = var.reciprocal()
        self.linear = (mu * inv).T.contiguous()
        self.quadratic = (-0.5 * inv).T.contiguous()
        self.bias = weights.log() - 0.5 * (var.log() + mu.square() * inv).sum(1)

    def fit(self, x, rng):
        x = x[:, :self.dims].float()
        self.dims = x.shape[1]
        self.center = x.mean(0)
        x = x - self.center
        self.scale = x.square().mean(0).clamp_min_(1.0e-8).rsqrt_()
        x = (x * self.scale).clamp_(-5, 5)
        n, d = x.shape
        k = min(self.components, n)
        self.components = k
        idx = torch.randperm(n, generator=rng, device=x.device)[:k]
        mu = x[idx].clone()

        for _ in range(12):
            dist = x @ mu.T
            dist.sub_(0.5 * mu.square().sum(1))
            ids = dist.argmax(1)
            counts = torch.bincount(ids, minlength=k).float()
            sums = torch.zeros_like(mu)
            sums.index_add_(0, ids, x)
            means = sums / counts[:, None].clamp_min(1)
            mu = torch.where((counts > 0)[:, None], means, mu)

        var = torch.ones_like(mu) * 0.85
        weights = torch.full((k,), 1.0 / k, device=x.device)
        x2 = x.square()
        for _ in range(15):
            self._set_params(mu, var, weights)
            q = self._posterior(x)
            counts = q.sum(0).clamp_min_(1.0e-5)
            sums = q.T @ x
            sums2 = q.T @ x2
            new_mu = sums / counts[:, None]
            new_var = sums2 / counts[:, None] - new_mu.square()
            strength = counts[:, None] / (counts[:, None] + 24.0)
            new_var = (strength * new_var + 1.0 - strength).clamp_(0.14, 5.0)
            active = (counts > 3)[:, None]
            mu = torch.where(active, new_mu, mu)
            var = torch.where(active, new_var, var)
            weights = (counts + 2.0) / (counts.sum() + 2.0 * k)

        self._set_params(mu, var, weights)
        self.inv_std = var.rsqrt()
        self.inv_weight = weights.rsqrt()[None, :, None]
        self.output_dim = 2 * k * d
        return self

    def encode(self, z, b):
        x = z[:, :self.dims].float()
        x = ((x - self.center) * self.scale).clamp_(-5, 5)
        q = self._posterior(x)
        x = x.reshape(b, -1, self.dims)
        q = q.reshape(b, -1, self.components).transpose(1, 2)
        counts = q.sum(2, keepdim=True)
        first_raw = torch.bmm(q, x)
        second_raw = torch.bmm(q, x.square())
        first = (first_raw - counts * self.mu) * self.inv_std
        second = second_raw - 2.0 * first_raw * self.mu
        second = (second + counts * self.mu.square()) / self.var - counts
        first = first * self.inv_weight
        second = second * (self.inv_weight * 0.7071067811865476)
        v = torch.cat((first, second), dim=2)
        v = _power(v, 0.5)
        return _normalize(v.flatten(1))


class _PatchKernel:
    def __init__(self, h, patch, stride, input_limit, pca_dim, landmarks,
                 output_dim, beta, linear_remove, whitening, sigma, raw=False,
                 color=0.25, contrast=0.075):
        self.h = h
        self.patch = patch
        self.stride = stride
        self.out_h = h // stride
        self.input_limit = input_limit
        self.pca_dim = pca_dim
        self.landmark_count = landmarks
        self.output_dim = output_dim
        self.beta = beta
        self.linear_remove = linear_remove
        self.whitening = whitening
        self.sigma = sigma
        self.raw = raw
        self.color = color
        self.contrast = contrast
        self.projection = None
        self.fisher = None

    def _prepare(self, x):
        self.device = x.device
        self.dtype = x.dtype
        h = self.h
        p = self.patch
        self.channels = min(x.shape[-1], self.input_limit)
        offsets = torch.arange(p, device=x.device) - (p - 1) // 2
        loc = torch.arange(h, device=x.device)
        a = _reflect(loc[:, None] + offsets[None, :], h)
        self.index = (a[:, None, :, None] * h + a[None, :, None, :])
        self.index = self.index.reshape(h * h, p * p).long()
        self.pool = _pool_matrix(h, self.out_h, self.sigma, x.device, x.dtype)
        if self.raw:
            self.mean_coeff = torch.tensor(
                [0.97, 1.0 - self.color, 1.0 - self.color],
                device=x.device, dtype=torch.float32
            ).view(1, 1, 3)

    def _raw_patches(self, a):
        a = a.float()
        a = a - a.mean(1, keepdim=True) * self.mean_coeff
        a = a.flatten(1)
        denom = a.square().mean(1, keepdim=True)
        return a * denom.add_(self.contrast ** 2).rsqrt_()

    def _sample(self, x, count, rng):
        b, h, _, c = x.shape
        count = min(count, b * h * h)
        idx = torch.randint(b * h * h, (count,), device=x.device, generator=rng)
        img = idx // (h * h)
        pos = idx.remainder(h * h)
        offsets = self.index.index_select(0, pos)
        patches = x.reshape(b, h * h, c)[img[:, None], offsets, :self.channels]
        if self.raw:
            return self._raw_patches(patches)
        return patches.flatten(1).float()

    def _patches(self, x):
        b, h, _, c = x.shape
        x = x.reshape(b, h * h, c)
        if self.channels < c:
            x = x[:, :, :self.channels].contiguous()
        a = x[:, self.index, :]
        a = a.reshape(b * h * h, self.patch * self.patch, self.channels)
        if self.raw:
            a = self._raw_patches(a)
        else:
            a = a.flatten(1)
        return a

    def _project(self, patches):
        z = patches.to(self.dtype) @ self.whitener
        z = z - self.offset
        norm = torch.linalg.vector_norm(z, dim=1, keepdim=True, dtype=torch.float32)
        norm = (norm.square() + self.radius2).rsqrt_()
        return z * norm.to(z.dtype)

    def _codes(self, z):
        dots = z @ self.landmarks
        dots.mul_(self.beta)
        if self.linear_remove:
            values = dots.exp()
            values.sub_(1.0)
            values.add_(dots, alpha=-self.linear_remove)
        else:
            values = dots.exp_().sub_(1.0)
        norms = torch.linalg.vector_norm(values, dim=1, keepdim=True,
                                         dtype=torch.float32)
        norms = norms.square().add_(self.code_radius2).rsqrt_()
        return values.mul_(norms.to(values.dtype))

    def fit(self, x, rng, fisher=False):
        self._prepare(x)
        count = 65536 if self.raw else 49152
        if self.device.type == "cpu":
            count = min(count, 8192)
        patches = self._sample(x, count, rng)
        mean = patches.mean(0)
        patches.sub_(mean)
        cov = (patches.T @ patches) / max(1, patches.shape[0])
        vals, basis = _eigensystem(cov, self.pca_dim)
        del cov

        floor = vals.mean().clamp_min(1.0e-9) * (0.035 if self.raw else 0.08)
        scale = (vals + floor).pow(-0.5 * self.whitening)
        w = basis * scale[None, :]
        expected = (vals * scale.square()).sum().clamp_min(1.0e-9).sqrt()
        w = w / expected
        self.whitener = w.to(self.dtype).contiguous()
        self.offset = (mean @ w).to(self.dtype)
        self.radius2 = 0.13 ** 2 if self.raw else 0.19 ** 2

        z = patches.to(self.dtype) @ self.whitener
        del patches, basis, w
        lengths = torch.linalg.vector_norm(z, dim=1, keepdim=True,
                                            dtype=torch.float32)
        z = z * (lengths.square() + self.radius2).rsqrt_().to(z.dtype)

        if fisher:
            self.fisher = _Fisher(48, 64).fit(z, rng)

        k = min(self.landmark_count, z.shape[0])
        rank = torch.randperm(z.shape[0], device=z.device, generator=rng)
        landmark = z.index_select(0, rank[:k])
        landmark = _normalize(landmark, floor=0.20)
        self.landmarks = landmark.T.contiguous()
        self.landmark_count = k
        self.output_dim = min(self.output_dim, k)
        self.code_radius2 = 0.0

        probe = z[:min(z.shape[0], 2048)] @ self.landmarks
        probe = probe.float().mul_(self.beta)
        raw = probe.exp().sub_(1.0).add_(probe, alpha=-self.linear_remove)
        self.code_radius2 = raw.square().sum(1).median().clamp_min(1.0e-6) * 0.025
        del probe, raw

        if self.output_dim < k:
            n = min(z.shape[0], 32768)
            if self.device.type == "cpu":
                n = min(n, 4096)
            sample = _sample_rows(z, n, rng)
            cov = torch.zeros((k, k), dtype=torch.float32, device=z.device)
            total = torch.zeros(k, dtype=torch.float32, device=z.device)
            for start in range(0, n, 2048):
                v = self._codes(sample[start:start + 2048]).float()
                total.add_(v.sum(0))
                cov.addmm_(v.T, v)
            total.div_(n)
            cov.div_(n)
            cov.addmm_(total[:, None], total[None, :], alpha=-1.0)
            vals, basis = _eigensystem(cov, self.output_dim)
            del cov
            regularizer = vals.mean().clamp_min(1.0e-9) * 0.15
            gain = ((vals + regularizer) / (vals.mean() + regularizer)).pow(-0.13)
            gain = gain.clamp_(0.35, 2.5)
            projection = basis * gain[None, :]
            self.projection = projection.to(self.dtype).contiguous()
            self.code_center = (total @ projection).to(self.dtype)
        else:
            total = torch.zeros(k, dtype=torch.float32, device=z.device)
            n = min(z.shape[0], 16384)
            for start in range(0, n, 2048):
                total.add_(self._codes(z[start:min(start + 2048, n)]).float().sum(0))
            self.code_center = (total / n).to(self.dtype)
        return self

    def transform(self, x, with_fisher=False):
        b = x.shape[0]
        patches = self._patches(x)
        z = self._project(patches)
        del patches
        fv = None
        if with_fisher and self.fisher is not None:
            fv = self.fisher.encode(z, b)
        codes = self._codes(z)
        del z
        codes = codes.reshape(b, self.h, self.h, self.landmark_count)
        pooled = _pool(codes, self.pool)
        del codes
        if self.projection is not None:
            pooled = pooled @ self.projection
        pooled.sub_(self.code_center)
        return pooled, fv


class _Pyramid:
    def __init__(self, variant, device, dtype, small=False):
        self.device = device
        self.dtype = dtype
        self.variant = variant
        self.small = small
        self.layers = []
        self.heads = []
        self.centers = []
        self.scales = []
        self.head_weights = []
        self.head_dims = []
        self.train_features = None

        configurations = [
            (3, 3, 3, 3, 0.26, 0.070, 2.55, 4.25, 5.55, 6.25, 0.45, 0.78),
            (5, 3, 3, 2, 0.38, 0.095, 3.10, 4.80, 5.90, 6.70, 0.70, 0.87),
            (3, 3, 3, 3, 0.12, 0.045, 2.20, 3.65, 4.65, 5.55, 0.18, 0.68),
            (4, 3, 3, 3, 0.48, 0.080, 3.25, 5.10, 6.25, 7.00, 0.85, 0.94),
        ]
        cfg = configurations[variant % len(configurations)]
        p1, p2, p3, p4, color, contrast, b1, b2, b3, b4, remove, smooth = cfg

        if small:
            k1, k2, k3, k4 = 192, 384, 640, 768
            d1, d2, d3, d4 = 64, 128, 256, 768
            a2, a3, a4 = 128, 192, 256
        else:
            k1, k2, k3, k4 = 768, 3072, 6144, 3072
            d1, d2, d3, d4 = 128, 512, 1536, 3072
            a2, a3, a4 = 384, 768, 1024

        self.layers = [
            _PatchKernel(
                32, p1, 2, 3, min(54, p1 * p1 * 3), k1, d1,
                b1, remove * 0.55, 0.82, smooth,
                raw=True, color=color, contrast=contrast
            ),
            _PatchKernel(
                16, p2, 2, d1, a2, k2, d2, b2, remove,
                0.48 if variant != 2 else 0.36, smooth + 0.08
            ),
            _PatchKernel(
                8, p3, 2, min(d2, 384), a3, k3, d3, b3,
                min(0.92, remove + 0.12), 0.40, smooth + 0.12
            ),
            _PatchKernel(
                4, p4, 2, min(d3, 384), a4, k4, d4, b4,
                min(0.95, remove + 0.16), 0.32, smooth + 0.18
            )
        ]
        self.color_matrix = torch.tensor(
            [[0.5773502692, 0.7071067812, 0.4082482905],
             [0.5773502692, -0.7071067812, 0.4082482905],
             [0.5773502692, 0.0, -0.8164965809]],
            dtype=torch.float32, device=device
        )
        chroma = [1.15, 1.30, 0.85, 1.45][variant % 4]
        self.color_matrix[:, 1:].mul_(chroma)
        self.view_index = self._view_indices(variant)
        self.views = self.view_index.shape[0]
        self.pool2 = _pool_matrix(8, 4, 1.04, device, dtype)

    def _view_indices(self, variant):
        if self.small:
            shifts = [(0, 0)]
        elif variant == 0:
            shifts = [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)]
        elif variant == 1:
            shifts = [(0, 0), (-1, -1), (1, 1), (-1, 1), (1, -1)]
        elif variant == 2:
            shifts = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        else:
            shifts = [(0, 0), (-2, -2), (2, 2), (-2, 2), (2, -2)]
        ids = []
        base = torch.arange(32, device=self.device)
        for dy, dx in shifts:
            rows = _reflect(base + dy, 32)
            cols = _reflect(base + dx, 32)
            index = rows[:, None] * 32 + cols[None, :]
            ids.append(index.flatten())
            ids.append(index.flip(1).flatten())
        return torch.stack(ids, 0)

    def _rgb(self, x):
        x = x.float().mul_(1.0 / 255.0).sub_(0.5)
        return (x @ self.color_matrix).to(self.dtype)

    def _views(self, x):
        b = x.shape[0]
        x = x.reshape(b, 1024, 3)
        x = x[:, self.view_index, :]
        return self._rgb(x.reshape(b * self.views, 32, 32, 3))

    def _batch_size(self, layer):
        if self.small:
            return 32
        if layer.h == 32:
            return 96
        if layer.h == 16:
            return 128
        return 192

    def fit_maps(self, images, rng):
        n = images.shape[0]
        sample_size = min(n, 2048 if not self.small else 256)
        ids = torch.randperm(n, device=self.device, generator=rng)[:sample_size]
        x = images.index_select(0, ids)
        b = x.shape[0]
        viewids = torch.randint(self.views, (b,), device=self.device, generator=rng)
        selected = self.view_index.index_select(0, viewids)
        x = x.reshape(b, 1024, 3)
        x = x.gather(1, selected[:, :, None].expand(-1, -1, 3))
        x = self._rgb(x.reshape(b, 32, 32, 3))

        for i, layer in enumerate(self.layers):
            layer.fit(x, rng, fisher=(i == 2))
            if i == len(self.layers) - 1:
                break
            bs = self._batch_size(layer)
            result = torch.empty(
                (b, layer.out_h, layer.out_h, layer.output_dim),
                device=self.device, dtype=self.dtype
            )
            for start in range(0, b, bs):
                result[start:start + bs] = layer.transform(x[start:start + bs])[0]
            x = result
            del result

        self.head_dims = [
            16 * self.layers[1].output_dim,
            16 * self.layers[2].output_dim,
            4 * self.layers[3].output_dim,
            self.layers[2].fisher.output_dim,
        ]
        self.head_weights = [
            math.sqrt(0.17),
            math.sqrt(0.40),
            math.sqrt(0.31),
            math.sqrt(0.12),
        ]
        self.total_dim = sum(self.head_dims)
        return self

    def _spatial(self, x):
        x = x.float()
        local_energy = x.square().mean(-1, keepdim=True)
        average_energy = local_energy.mean((1, 2), keepdim=True)
        x = x * (local_energy + 0.22 * average_energy + 1.0e-10).rsqrt_()
        global_part = x.mean((1, 2), keepdim=True)
        x = x + 0.35 * global_part
        return _normalize(x.flatten(1))

    def _average_views(self, x, b):
        x = x.reshape(b, self.views, -1)
        y = x.mean(1)
        return _normalize(y)

    def raw_features(self, images):
        b = images.shape[0]
        x = self._views(images)
        x, _ = self.layers[0].transform(x)
        x, _ = self.layers[1].transform(x)
        h2 = self._average_views(self._spatial(_pool(x, self.pool2)), b)
        x, fisher = self.layers[2].transform(x, with_fisher=True)
        h3 = self._average_views(self._spatial(x), b)
        hf = self._average_views(fisher, b)
        del fisher
        x, _ = self.layers[3].transform(x)
        h4 = self._average_views(self._spatial(x), b)
        return torch.cat((h2, h3, h4, hf), dim=1)

    def _postprocess(self, x):
        chunks = x.split(self.head_dims, dim=1)
        result = []
        for i, a in enumerate(chunks):
            a = (a.float() - self.centers[i]) * self.scales[i]
            if i == 3:
                a = _power(a, 0.87)
            else:
                a = _power(a, 0.78)
            a = _normalize(a)
            result.append(a * self.head_weights[i])
        return torch.cat(result, dim=1).to(self.dtype)

    def fit_features(self, images, deadline):
        n = images.shape[0]
        storage = torch.empty((n, self.total_dim), device=self.device, dtype=self.dtype)
        bs = 8 if self.small else max(1, 100 // self.views)
        total = torch.zeros(self.total_dim, device=self.device, dtype=torch.float32)
        squares = torch.zeros_like(total)
        for start in range(0, n, bs):
            if start % (bs * 64) == 0:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                if time.monotonic() > deadline:
                    return False
            a = self.raw_features(images[start:start + bs])
            storage[start:start + bs] = a.to(self.dtype)
            total.add_(a.sum(0))
            squares.add_(a.square().sum(0))
        mean = total / n
        variance = (squares / n - mean.square()).clamp_min_(1.0e-12)
        self.centers = list(mean.split(self.head_dims))
        self.scales = []
        for v in variance.split(self.head_dims):
            base = v.mean().clamp_min(1.0e-12)
            self.scales.append(((v + 0.45 * base) / base).pow(-0.18))
        for start in range(0, n, 512):
            storage[start:start + 512] = self._postprocess(storage[start:start + 512])
        self.train_features = storage
        return True

    def encode(self, images):
        return self._postprocess(self.raw_features(images))


class Classifier:
    def __init__(self):
        self.models = []
        self.alpha = None
        self.classes = None

    @staticmethod
    def _kernel(c):
        c = c.float().clamp_(-1.0, 1.0)
        c2 = c.square()
        c.mul_(0.64)
        c.add_(c2, alpha=0.26)
        c.addcmul_(c2, c2, value=0.10)
        return c

    def _add_gram(self, gram, features):
        n = features.shape[0]
        block = 1024 if self.device.type == "cuda" else 256
        ft = features.T
        for start in range(0, n, block):
            stop = min(n, start + block)
            c = features[start:stop] @ ft
            gram[start:stop].add_(self._kernel(c))

    def _solve(self, gram, target):
        m = len(self.models)
        gram.div_(m)
        n = gram.shape[0]
        self.gram_mean = gram.mean(0)
        self.grand_mean = self.gram_mean.mean()
        block = 2048
        for start in range(0, n, block):
            stop = min(n, start + block)
            g = gram[start:stop]
            g.sub_(self.gram_mean)
            g.sub_(self.gram_mean[start:stop, None])
            g.add_(self.grand_mean)
        ridge = 0.075 if n >= 5000 else 0.16
        gram.diagonal().add_(ridge)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        factor = gram.T
        info = torch.empty((), dtype=torch.int32, device=self.device)
        torch.linalg.cholesky_ex(factor, upper=False, check_errors=False,
                                 out=(factor, info))
        if int(info.item()) != 0:
            raise RuntimeError("Kernel ridge Cholesky factorization failed.")
        self.alpha = torch.cholesky_solve(target.contiguous(), factor, upper=False)
        self.alpha = self.alpha.contiguous()
        self.alpha_sum = self.alpha.sum(0)
        self.score_offset = self.prior - self.gram_mean @ self.alpha
        self.score_offset = self.score_offset + self.grand_mean * self.alpha_sum

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        start_time = time.monotonic()
        self.models = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        y = np.asarray(y_train).reshape(-1)
        self.classes, inverse = np.unique(y, return_inverse=True)
        n = len(y)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(self.classes) == 1:
            return self

        images = torch.as_tensor(np.ascontiguousarray(X_train),
                                 dtype=torch.uint8, device=self.device)
        labels = torch.as_tensor(inverse, dtype=torch.long, device=self.device)
        target = torch.zeros((n, len(self.classes)), device=self.device,
                             dtype=torch.float32)
        target.scatter_(1, labels[:, None], 1.0)
        self.prior = target.mean(0)
        target.sub_(self.prior)

        small = self.device.type == "cpu" or n < 1024
        max_models = 1 if small else 4
        gram = torch.zeros((n, n), dtype=torch.float32, device=self.device)

        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            self.memory_limit = total - reserve
            self.reserve = reserve
        else:
            self.memory_limit = 0
            self.reserve = 0

        durations = []
        train_deadline = start_time + 3950.0
        for variant in range(max_models):
            now = time.monotonic()
            if durations:
                expected = max(durations[-1], sum(durations) / len(durations))
                if now + expected * 1.12 > train_deadline:
                    break

            if self.device.type == "cuda":
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info(self.device)
                feature_bytes = n * 51200 * 2
                workspace = 4200 * 1024 ** 2
                if self.models and free < self.reserve + feature_bytes + workspace:
                    break

            rng = torch.Generator(device=self.device)
            rng.manual_seed((int(seed) + 1000003 * (variant + 1)) % (2 ** 63 - 1))
            model = _Pyramid(variant, self.device, self.dtype, small)
            model.fit_maps(images, rng)

            deadline = train_deadline if self.models else start_time + 4020.0
            completed = model.fit_features(images, deadline)
            if not completed:
                del model
                if not self.models:
                    raise RuntimeError("The first feature extraction pass exceeded the fit budget.")
                break

            self._add_gram(gram, model.train_features)
            self.models.append(model)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            durations.append(time.monotonic() - now)

        del images, labels
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self._solve(gram, target)
        del gram, target
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None, ...]
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(self.classes) == 1:
            return np.full(len(x), self.classes[0], dtype=self.classes.dtype)

        results = []
        # Keep all inference operations at a fixed single-image shape so that
        # floating-point reduction and matrix multiplication paths are identical
        # across individual, batched and shuffled calls.
        for start in range(len(x)):
            images = torch.as_tensor(
                np.ascontiguousarray(x[start:start + 1]),
                device=self.device, dtype=torch.uint8
            )
            kernels = None
            for model in self.models:
                features = model.encode(images)
                similarities = features @ model.train_features.T
                k = self._kernel(similarities)
                if kernels is None:
                    kernels = k
                else:
                    kernels.add_(k)
            kernels.div_(len(self.models))
            scores = kernels @ self.alpha
            scores.add_(self.score_offset)
            scores.sub_(kernels.mean(1, keepdim=True) * self.alpha_sum)
            results.append(scores.argmax(1))
        return self.classes[torch.cat(results).cpu().numpy()]
