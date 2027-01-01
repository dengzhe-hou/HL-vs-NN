import math
import numpy as np
import torch


def _unit(x, eps=1e-8):
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True).clamp_min_(eps))


def _power(x):
    return torch.sign(x) * torch.sqrt(x.abs() + 1e-9)


def _reflect(i, n):
    i = i.remainder(2 * n - 2)
    return torch.minimum(i, 2 * n - 2 - i)


def _patch_index(n, width, dilation, padded, device):
    if padded:
        centers = torch.arange(n, device=device)
        offsets = (torch.arange(width, device=device) - width // 2) * dilation
        p = _reflect(centers[:, None] + offsets[None, :], n)
    else:
        centers = torch.arange(n - (width - 1) * dilation, device=device)
        p = centers[:, None] + torch.arange(width, device=device)[None, :] * dilation
    return (p[:, None, :, None] * n + p[None, :, None, :]).reshape(-1).long()


def _gather_patches(x, index, area):
    b, _, d = x.shape
    return x.index_select(1, index).reshape(b, -1, area * d)


def _pool_matrix(n, m, sigma, device):
    a = torch.arange(n, device=device, dtype=torch.float32) + 0.5
    c = (torch.arange(m, device=device, dtype=torch.float32) + 0.5) * (n / m)
    w = torch.exp(-0.5 * ((a[None, :] - c[:, None]) / sigma).square())
    w = w / w.sum(1, keepdim=True)
    return (w[:, None, :, None] * w[None, :, None, :]).reshape(m * m, n * n).contiguous()


def _spatial_pyramid(n, m, device):
    uniform = torch.full((1, n * n), 1.0 / (n * n), device=device)
    grid = _pool_matrix(n, m, 0.55 * n / m, device)
    return torch.cat((uniform, grid), 0).half()


def _pool(x, matrix):
    return torch.bmm(
        matrix.unsqueeze(0).expand(x.shape[0], -1, -1),
        x.to(matrix.dtype)
    ).float()


def _spatial_normalize(x):
    x = _unit(_power(x))
    x[:, 0].mul_(math.sqrt(0.36 * (x.shape[1] - 1)))
    return _unit(x.flatten(1))


class _Projection:
    def __init__(self, dims, exponent, floor):
        self.dims = dims
        self.exponent = exponent
        self.floor = floor

    def fit(self, samples):
        x = samples.float()
        self.mean = x.mean(0)
        x = x - self.mean
        cov = torch.zeros(
            (x.shape[1], x.shape[1]), dtype=torch.float32, device=x.device
        )
        for chunk in x.split(16384):
            cov.addmm_(chunk.T, chunk)
        cov.div_(max(1, len(x) - 1))
        e, v = torch.linalg.eigh(cov.double())
        d = min(self.dims, v.shape[1])
        e = e[-d:].flip(0).float().clamp_min_(1e-12)
        v = v[:, -d:].flip(1).float()
        scale = (e + self.floor * e.mean()).pow(-self.exponent)
        self.matrix = (v * scale[None, :]).contiguous()
        self.bias = -(self.mean @ self.matrix)
        self.dims = d
        z = x[:min(32768, len(x))] @ self.matrix
        self.energy = z.square().sum(1).mean().clamp_min(1e-10)
        return self

    def transform(self, x):
        shape = x.shape[:-1]
        z = torch.addmm(self.bias, x.reshape(-1, x.shape[-1]).float(), self.matrix)
        energy = z.square().sum(-1, keepdim=True)
        z.mul_(torch.rsqrt(energy + 0.065 * self.energy) * math.sqrt(self.dims))
        return z.reshape(*shape, self.dims)


class _Fisher:
    def __init__(self, components, temperature):
        self.k = components
        self.temperature = temperature

    def _coefficients(self):
        precision = self.var.reciprocal()
        self.linear = (self.mu * precision).T.contiguous()
        self.quadratic = (-0.5 * precision).T.contiguous()
        self.offset = (
            self.prior.log()
            - 0.5 * (self.mu.square() * precision + self.var.log()).sum(1)
        )

    def _posterior(self, x):
        logits = torch.addmm(self.offset, x, self.linear)
        logits.addmm_(x.square(), self.quadratic)
        return torch.softmax(logits.mul_(self.temperature), dim=1)

    def fit(self, samples, generator):
        x = samples.reshape(-1, samples.shape[-1]).float().contiguous()
        n, d = x.shape
        k = self.k
        initial = torch.randperm(n, device=x.device, generator=generator)[:k]
        self.mu = x.index_select(0, initial).clone()
        global_var = x.var(0, unbiased=False).clamp_min_(0.05)
        self.var = global_var[None, :].expand(k, -1).clone()
        self.prior = torch.full((k,), 1.0 / k, device=x.device)
        x2 = x.square()

        for iteration in range(25):
            if iteration < 6:
                q = x @ self.mu.T
                q.sub_(0.5 * self.mu.square().sum(1)[None, :])
                q = torch.softmax(q * (0.85 + 0.12 * iteration), dim=1)
            else:
                self._coefficients()
                q = self._posterior(x)

            mass = q.sum(0) + 1e-5
            mean = (q.T @ x) / mass[:, None]
            var = (q.T @ x2) / mass[:, None] - mean.square()
            weak = mass < max(8.0, n * 0.00015)
            replacement = torch.randint(
                n, (k,), device=x.device, generator=generator
            )
            self.mu = torch.where(weak[:, None], x[replacement], mean)
            var = 0.82 * var.clamp_min_(0.0) + 0.18 * global_var[None, :]
            self.var = torch.where(
                weak[:, None], global_var[None, :], var
            ).clamp_min_(0.055)
            self.prior = (mass + 0.004 * n / k) / (mass.sum() + 0.004 * n)

        self._coefficients()
        self.invstd = torch.rsqrt(self.var)
        self.weight = (self.prior * k).clamp_min(0.12).pow(-0.32)
        self.output_dim = k * (2 * d + 1)
        return self

    def encode(self, x):
        b, p, d = x.shape
        x = x.reshape(-1, d).float()
        q = self._posterior(x)
        q.mul_(self.weight)
        z = (x[:, None, :] - self.mu[None, :, :]) * self.invstd[None, :, :]
        first = z * q[:, :, None]
        second = z.square_().sub_(1.0).mul_(0.7071067811865476)
        second.mul_(q[:, :, None])
        return torch.cat(
            (q[:, :, None] * 1.65, first, second), dim=2
        ).reshape(b, p, self.output_dim).half()


class _Moments:
    def __init__(self, dims, device):
        self.dims = dims
        self.i, self.j = torch.triu_indices(dims, dims, device=device)
        self.scale = torch.where(
            self.i == self.j,
            torch.full_like(self.i, 0.70710678, dtype=torch.float32),
            torch.ones_like(self.i, dtype=torch.float32)
        )
        self.output_dim = dims + len(self.i)

    def fit(self, samples, generator):
        self.center = samples.float().square().mean(0)
        return self

    def encode(self, x):
        b, p, d = x.shape
        z = x.reshape(-1, d).float()
        prod = z.index_select(1, self.i)
        prod.mul_(z.index_select(1, self.j))
        prod.mul_(self.scale)
        diag = self.i == self.j
        prod[:, diag] -= self.center[None, :] * 0.70710678
        return torch.cat((z * 1.8, prod), 1).reshape(b, p, -1).half()


class _DescriptorPyramid:
    def __init__(self, variant, device):
        self.variant = variant
        self.device = device
        self.first_width = (5, 3, 7)[variant]
        self.first_dilation = (1, 2, 1)[variant]
        self.first_dims = (24, 24, 40)[variant]
        self.block1 = (3, 2, 3)[variant]
        self.block2 = (3, 3, 2)[variant]
        self.middle_grid = (10, 10, 9)[variant]
        self.first_index = _patch_index(
            32, self.first_width, self.first_dilation, True, device
        )
        self.second_index = _patch_index(16, self.block1, 1, False, device)
        self.third_index = _patch_index(
            self.middle_grid, self.block2, 1, False, device
        )
        self.pool1 = _pool_matrix(32, 16, (1.15, 1.05, 1.25)[variant], device).half()
        self.pool2 = _pool_matrix(
            17 - self.block1, self.middle_grid,
            (0.98, 1.05, 1.12)[variant], device
        ).half()
        self.read1 = _spatial_pyramid(16, 4, device)
        self.read2 = _spatial_pyramid(self.middle_grid, 3, device)
        self.read3 = _spatial_pyramid(
            self.middle_grid - self.block2 + 1, 2, device
        )
        self.covpool = _spatial_pyramid(self.middle_grid, 2, device).float()
        self.opponent = torch.tensor(
            [[0.33333333, 0.50000000, 0.25000000],
             [0.33333333, -0.50000000, 0.25000000],
             [0.33333333, 0.00000000, -0.50000000]],
            device=device, dtype=torch.float32
        )
        self.cov_i1, self.cov_j1 = torch.triu_indices(80, 80, device=device)
        self.cov_i2, self.cov_j2 = torch.triu_indices(96, 96, device=device)

        if variant == 1:
            t = torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 4)
            self.orientation = torch.stack((t.cos(), t.sin()), dim=0)
            a = torch.arange(32, device=device)
            l = _reflect(a - 1, 32)
            r = _reflect(a + 1, 32)
            self.left = (a[:, None] * 32 + l[None, :]).reshape(-1)
            self.right = (a[:, None] * 32 + r[None, :]).reshape(-1)
            self.up = (l[:, None] * 32 + a[None, :]).reshape(-1)
            self.down = (r[:, None] * 32 + a[None, :]).reshape(-1)
            self.smooth = _pool_matrix(32, 32, 0.78, device).half()

        self.p0 = _Projection(self.first_dims, (0.40, 0.34, 0.39)[variant], 0.045)
        self.p1 = _Projection(80, 0.33, 0.065)
        self.p2 = _Projection(48, 0.36, 0.060)
        self.p3 = _Projection(96, 0.33, 0.075)
        self.p4 = _Projection(64, 0.35, 0.070)

        if variant == 2:
            self.f0 = _Moments(self.first_dims, device)
        else:
            self.f0 = _Fisher(16, (0.78, 0.72)[variant])
        self.f1 = _Fisher(24, (0.63, 0.69, 0.60)[variant])
        self.f2 = _Fisher(40, (0.58, 0.63, 0.58)[variant])

    def _raw(self, images):
        b = len(images)
        x = images.reshape(b, 1024, 3).float() @ self.opponent

        if self.variant == 1:
            dx = x.index_select(1, self.right) - x.index_select(1, self.left)
            dy = x.index_select(1, self.down) - x.index_select(1, self.up)
            g = torch.stack((dx[:, :, 0], dy[:, :, 0]), dim=-1)
            mag = torch.sqrt(g.square().sum(-1, keepdim=True) + 0.000025)
            directions = (g @ self.orientation) / mag
            directions.clamp_min_(0.0).pow_(5)
            hist = directions * mag
            unsigned = hist[:, :, :4] + hist[:, :, 4:]
            chroma = torch.sqrt(
                dx[:, :, 1:].square() + dy[:, :, 1:].square() + 0.000004
            )
            features = torch.cat(
                (hist, unsigned * 0.65, chroma * 0.85, mag), dim=-1
            )
            features = _pool(features, self.smooth)
            patches = _gather_patches(features, self.first_index, 9)
            rms = patches.square().mean(-1, keepdim=True)
            patches.mul_(torch.rsqrt(rms + 0.00012))
            color = _pool(x, self.smooth)
            color[:, :, 0].sub_(0.48)
            color.mul_(4.0)
            return torch.cat((patches, color), dim=-1)

        area = self.first_width ** 2
        patches = _gather_patches(x, self.first_index, area)
        patches = patches.reshape(b, 1024, area, 3)
        means = patches.mean(2, keepdim=True)
        patches = patches - means
        if self.variant == 0:
            energy = patches.square().mean((2, 3), keepdim=True)
            patches.mul_(torch.rsqrt(energy + 0.0012))
        else:
            energy = patches.square().mean(2, keepdim=True)
            patches.mul_(torch.rsqrt(energy + 0.0018))
        color = means.squeeze(2)
        color[:, :, 0].sub_(0.48)
        color.mul_(5.0)
        return torch.cat(
            (patches.reshape(b, 1024, -1), color), dim=-1
        )

    def _covariance1(self, x):
        z = x.float()
        cov = torch.bmm(z.transpose(1, 2), z) / z.shape[1]
        return _unit(_power(cov[:, self.cov_i1, self.cov_j1]))

    def _covariance2(self, x):
        b, n, d = x.shape
        z = x.float()
        weighted = z[:, None, :, :] * self.covpool[None, :, :, None]
        cov = torch.matmul(weighted.transpose(2, 3), z[:, None, :, :])
        cov = cov[:, :, self.cov_i2, self.cov_j2]
        return _spatial_normalize(cov)

    def _process(self, images, stop=5):
        raw = self._raw(images)
        if stop == 0:
            return raw
        z0 = self.p0.transform(raw)
        del raw
        f0 = self.f0.encode(z0)
        del z0
        pooled0 = _pool(f0, self.pool1)
        del f0
        if stop == 5:
            a = _spatial_normalize(_pool(pooled0, self.read1))
        local0 = _unit(_power(pooled0))
        del pooled0
        if stop == 1:
            return local0
        mid0 = self.p1.transform(local0)
        del local0
        if stop == 5:
            b = self._covariance1(mid0)
        blocks1 = _gather_patches(
            mid0, self.second_index, self.block1 * self.block1
        )
        del mid0
        if stop == 2:
            return blocks1
        z1 = self.p2.transform(blocks1)
        del blocks1
        f1 = self.f1.encode(z1)
        del z1
        pooled1 = _pool(f1, self.pool2)
        del f1
        if stop == 5:
            c = _spatial_normalize(_pool(pooled1, self.read2))
        local1 = _unit(_power(pooled1))
        del pooled1
        if stop == 3:
            return local1
        mid1 = self.p3.transform(local1)
        del local1
        if stop == 5:
            d = self._covariance2(mid1)
        blocks2 = _gather_patches(
            mid1, self.third_index, self.block2 * self.block2
        )
        del mid1
        if stop == 4:
            return blocks2
        z2 = self.p4.transform(blocks2)
        del blocks2
        f2 = self.f2.encode(z2)
        del z2
        e = _spatial_normalize(_pool(f2, self.read3))
        return a, b, c, d, e

    def _samples(self, images, stop, generator):
        total = min(len(images), (1800, 1800, 2400, 2304, 2800)[stop])
        selected = torch.randperm(
            len(images), device=images.device, generator=generator
        )[:total]
        per_image = (72, 64, 48, 42, 36)[stop]
        result = []
        for ids in selected.split(48):
            x = images.index_select(0, ids).float().mul_(1.0 / 255.0)
            if stop != 0:
                flip = torch.rand(
                    (len(ids), 1, 1, 1), device=x.device, generator=generator
                ) < 0.5
                x = torch.where(flip, x.flip(2), x)
            f = self._process(x, stop)
            count = min(per_image, f.shape[1])
            pos = torch.randint(
                f.shape[1], (len(ids), count),
                device=f.device, generator=generator
            )
            batch = torch.arange(len(ids), device=f.device)[:, None]
            result.append(f[batch, pos].reshape(-1, f.shape[-1]).half())
        return torch.cat(result, dim=0)

    def fit(self, images, generator):
        samples = self._samples(images, 0, generator)
        self.p0.fit(samples)
        self.f0.fit(self.p0.transform(samples), generator)
        del samples

        samples = self._samples(images, 1, generator)
        self.p1.fit(samples)
        del samples

        samples = self._samples(images, 2, generator)
        self.p2.fit(samples)
        self.f1.fit(self.p2.transform(samples), generator)
        del samples

        samples = self._samples(images, 3, generator)
        self.p3.fit(samples)
        del samples

        samples = self._samples(images, 4, generator)
        self.p4.fit(samples)
        self.f2.fit(self.p4.transform(samples), generator)
        del samples

        self.sizes = (
            self.f0.output_dim * 17,
            80 * 81 // 2,
            self.f1.output_dim * 10,
            96 * 97 // 2 * 5,
            self.f2.output_dim * 5
        )
        self.width = sum(self.sizes)
        self.padded_width = ((self.width + 127) // 128) * 128
        self.group_weights = (
            math.sqrt(0.145), math.sqrt(0.055), math.sqrt(0.295),
            math.sqrt(0.215), math.sqrt(0.290)
        )
        self.starts = []
        offset = 0
        for size in self.sizes:
            self.starts.append((offset, offset + size))
            offset += size
        return self

    def encode_views(self, images, groups, view_weights):
        features = self._process(images)
        vectors = []
        for f in features:
            f = f.reshape(groups, len(view_weights), -1)
            f = (f * view_weights[None, :, None]).sum(1)
            vectors.append(_unit(f))
        return torch.cat(vectors, -1)

    def center(self, features):
        features = features.float() - self.mean
        for (start, end), weight in zip(self.starts, self.group_weights):
            part = features[:, start:end]
            part.mul_(
                weight * torch.rsqrt(
                    part.square().sum(1, keepdim=True).clamp_min_(1e-10)
                )
            )
        if self.padded_width != self.width:
            pad = features.new_zeros(
                (features.shape[0], self.padded_width - self.width)
            )
            features = torch.cat((features, pad), dim=1)
        return features.half()


class Classifier:
    def __init__(self):
        self.models = []
        self.banks = []

    def _prepare_views(self):
        device = self.device
        y = torch.arange(32, device=device)
        x = torch.arange(32, device=device)
        indices = []
        for dy, dx in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            yy = _reflect(y + dy, 32)
            xx = _reflect(x + dx, 32)
            indices.append((yy[:, None] * 32 + xx[None, :]).reshape(-1))
        self.view_indices = torch.stack(indices, dim=0).reshape(-1)
        self.view_weights = torch.tensor(
            [0.44, 0.14, 0.14, 0.14, 0.14],
            dtype=torch.float32, device=device
        )
        p = (torch.arange(32, device=device, dtype=torch.float32) - 15.5) * 0.91 + 15.5
        coord = torch.arange(32, device=device, dtype=torch.float32)
        self.zoom_matrix = (
            1.0 - (p[:, None] - coord[None, :]).abs()
        ).clamp_min_(0.0)
        self.test_weights = torch.tensor(
            [0.365, 0.365, 0.135, 0.135],
            dtype=torch.float32, device=device
        )

    def _views(self, images):
        b = len(images)
        return images.reshape(b, 1024, 3).index_select(
            1, self.view_indices
        ).reshape(b * 5, 32, 32, 3)

    def _test_views(self, x):
        channels = x.permute(0, 3, 1, 2)
        zoom = self.zoom_matrix @ channels @ self.zoom_matrix.T
        zoom = zoom.permute(0, 2, 3, 1)
        grouped = torch.stack((x, x.flip(2), zoom, zoom.flip(2)), dim=1)
        return self._views(grouped.reshape(-1, 32, 32, 3))

    def _make_bank(self, model, images):
        n = len(images)
        bank = torch.empty(
            (n, model.padded_width), dtype=torch.float16, device=self.device
        )
        total = torch.zeros(
            model.width, dtype=torch.float32, device=self.device
        )
        batch_size = 16 if model.variant != 2 else 12
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x = images[start:end].float().mul_(1.0 / 255.0)
            f = model.encode_views(
                self._views(x), end - start, self.view_weights
            )
            total.add_(f.sum(0))
            bank[start:end, :model.width].copy_(f)
        model.mean = total.div_(n)
        for start in range(0, n, 384):
            end = min(start + 384, n)
            bank[start:end].copy_(model.center(bank[start:end, :model.width]))
        return bank

    @staticmethod
    def _dot(a, b):
        if a.is_cuda:
            return torch.mm(a, b.T, out_dtype=torch.float32)
        return torch.mm(a.float(), b.float().T)

    @staticmethod
    def _kernel(x):
        return x * (1.0 + x * (0.85 + 0.35 * x))

    def _gram(self, n):
        gram = torch.empty(
            (n, n), dtype=torch.float32, device=self.device
        )
        block = 1536
        count = len(self.banks)
        for start in range(0, n, block):
            end = min(n, start + block)
            combined = torch.zeros(
                (end - start, n), device=self.device, dtype=torch.float32
            )
            nonlinear = torch.zeros_like(combined)
            for bank in self.banks:
                dot = self._dot(bank[start:end], bank)
                combined.add_(dot, alpha=1.0 / count)
                nonlinear.add_(self._kernel(dot), alpha=1.0 / count)
                del dot
            combined = self._kernel(combined)
            combined.mul_(0.65).add_(nonlinear, alpha=0.35)
            gram[start:end].copy_(combined)
            del combined, nonlinear
        return gram

    def _solve(self, gram, target):
        gram.diagonal().add_(0.24)
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.75)
            factor = torch.linalg.cholesky(gram)

        # Two triangular solves avoid the full factor copy made by
        # torch.cholesky_solve for a large dense coefficient matrix.
        intermediate = torch.linalg.solve_triangular(
            factor, target, upper=False
        )
        alpha = torch.linalg.solve_triangular(
            factor.T, intermediate, upper=True
        )
        del factor, intermediate, info
        return alpha.contiguous()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        self.models = []
        self.banks = []
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(0.875, self.device)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        self._prepare_views()

        labels = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        target = torch.zeros(
            (n, len(self.classes)), dtype=torch.float32, device=self.device
        )
        target.scatter_(1, labels[:, None], 1.0)
        self.class_mean = target.mean(0, keepdim=True)
        target.sub_(self.class_mean)
        self.n_train = n

        for variant in (0, 1, 2):
            model = _DescriptorPyramid(variant, self.device)
            model.fit(images, generator)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            bank = self._make_bank(model, images)
            self.models.append(model)
            self.banks.append(bank)
            del bank
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        del images
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gram = self._gram(n)

        offloaded = []
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024 ** 3, math.ceil(0.10 * total))
            allocator_limit = int(0.875 * total)
            matrix_bytes = gram.numel() * gram.element_size()
            required = 2 * matrix_bytes + 2 * 1024 ** 3

            # Account for both physical free memory and the allocator cap.
            # A feature bank can be temporarily held in host memory while
            # the Cholesky factor and its workspace occupy the GPU.
            for index in reversed(range(len(self.banks))):
                available = min(
                    free - reserve,
                    allocator_limit - torch.cuda.memory_reserved(self.device)
                )
                if available >= required:
                    break
                host = self.banks[index].cpu()
                self.banks[index] = None
                offloaded.append((index, host))
                del host
                torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info(self.device)

        self.alpha = self._solve(gram, target)
        del gram, target

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            # Restore feature banks only after releasing the Gram matrix
            # and the factorization workspace.
            while offloaded:
                index, host = offloaded.pop()
                self.banks[index] = host.to(self.device)
                del host
            torch.cuda.empty_cache()
            torch.cuda.synchronize(self.device)
        return self

    def _predict_scores(self, images):
        n = len(images)
        x = images.float().mul_(1.0 / 255.0)
        views = self._test_views(x)
        combined = torch.zeros(
            (4 * n, self.n_train), dtype=torch.float32, device=self.device
        )
        nonlinear = torch.zeros_like(combined)
        count = len(self.models)
        for model, bank in zip(self.models, self.banks):
            f = model.encode_views(views, 4 * n, self.view_weights)
            f = model.center(f)
            dot = self._dot(bank, f).T
            combined.add_(dot, alpha=1.0 / count)
            nonlinear.add_(self._kernel(dot), alpha=1.0 / count)

        kernel = self._kernel(combined)
        kernel.mul_(0.65).add_(nonlinear, alpha=0.35)
        kernel = kernel.reshape(n, 4, self.n_train)
        kernel = (kernel * self.test_weights[None, :, None]).sum(1)
        return kernel @ self.alpha + self.class_mean

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None, ...]
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        images = torch.as_tensor(
            np.ascontiguousarray(x), dtype=torch.uint8, device=self.device
        )
        predictions = []
        # Keep all inference operations at identical single-image shapes.
        # This prevents batch-dependent floating-point kernel selection.
        for image in images.split(1):
            scores = self._predict_scores(image)
            predictions.append(scores.argmax(dim=1))
        indices = torch.cat(predictions).cpu().numpy()
        return self.classes[indices]
