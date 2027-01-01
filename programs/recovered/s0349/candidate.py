import math
import time
import numpy as np
import torch


def _normalize(x, dim=-1, eps=1.0e-8):
    return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min(eps))


def _power(x):
    return x.sign() * x.abs().sqrt()


def _mm(x, y):
    if x.is_cuda:
        return torch.mm(x.half(), y.half(), out_dtype=torch.float32)
    return x @ y


def _sample_rows(x, count, generator):
    if x.shape[0] <= count:
        return x
    indices = torch.randint(
        x.shape[0], (count,), device=x.device, generator=generator
    )
    return x.index_select(0, indices)


def _gaussian_matrix(source, target, sigma):
    w = torch.exp(-0.5 * ((target[:, None] - source[None, :]) / sigma).square())
    return w / w.sum(1, keepdim=True)


def _separable(x, matrix):
    b, h, w, c = x.shape
    r = matrix.shape[0]
    t = matrix @ x.reshape(b, h, w * c)
    t = t.reshape(b, r, w, c).transpose(1, 2)
    t = matrix @ t.reshape(b, w, r * c)
    return t.reshape(b, r, r, c).transpose(1, 2).contiguous()


def _neighborhood(x, dilation):
    b, h, w, c = x.shape
    d = dilation
    oh = h - 2 * d
    ow = w - 2 * d
    return torch.cat(
        [
            x[:, i * d:i * d + oh, j * d:j * d + ow, :]
            for i in range(3)
            for j in range(3)
        ],
        dim=-1,
    )


class _Projection:
    def __init__(self, dims, exponent=0.4, floor=0.012):
        self.dims = dims
        self.exponent = exponent
        self.floor = floor

    def fit(self, x, generator):
        x = x.float()
        n, d = x.shape
        self.mean = x.mean(0)
        x = x - self.mean
        k = min(self.dims, d, n)
        if d <= 850 or k + 48 >= d:
            cov = x.T @ x / max(n, 1)
            vals, vecs = torch.linalg.eigh(cov)
            vals = vals[-k:].flip(0)
            vecs = vecs[:, -k:].flip(1)
        else:
            width = min(d, k + 48)
            q = torch.randn(
                d, width, device=x.device, generator=generator, dtype=torch.float32
            )
            for _ in range(4):
                z = _mm(x, q)
                q = _mm(x.T, z) / max(n, 1)
                q = torch.linalg.qr(q, mode="reduced").Q
            z = x @ q
            cov = z.T @ z / max(n, 1)
            vals, rotation = torch.linalg.eigh(cov)
            vals = vals[-k:].flip(0)
            vecs = q @ rotation[:, -k:].flip(1)
        vals = vals.clamp_min(1.0e-8)
        scale = (vals + vals[0] * self.floor).pow(-self.exponent)
        self.matrix = (vecs * scale[None, :]).contiguous()
        self.bias = -(self.mean @ self.matrix)
        self.output_scale = (
            (vals * scale.square()).mean().clamp_min(1.0e-8).rsqrt()
        )
        self.matrix.mul_(self.output_scale)
        self.bias.mul_(self.output_scale)
        self.matrix_half = self.matrix.half() if x.is_cuda else self.matrix
        return self

    def transform(self, x):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        if flat.is_cuda and flat.shape[1] >= 128:
            y = torch.mm(flat.half(), self.matrix_half, out_dtype=torch.float32)
        else:
            y = flat @ self.matrix
        y.add_(self.bias)
        return y.reshape(*shape[:-1], -1)


class _Mixture:
    def __init__(self, components, temperature):
        self.components = components
        self.temperature = temperature

    def fit(self, x, generator):
        x = x.contiguous().float()
        n, d = x.shape
        k = self.components
        xn = _normalize(x)
        first = torch.randint(n, (1,), device=x.device, generator=generator)
        centers = [xn.index_select(0, first)]
        best = xn @ centers[0].T
        for _ in range(1, k):
            prob = (1.0 - best.squeeze(1)).clamp_min(0).square() + 1.0e-7
            idx = torch.multinomial(prob, 1, generator=generator)
            center = xn.index_select(0, idx)
            centers.append(center)
            best = torch.maximum(best, xn @ center.T)
        centers = torch.cat(centers, 0)
        for iteration in range(12):
            scores = xn @ centers.T
            if iteration < 4:
                assignments = torch.softmax(scores * (14.0 + iteration * 3.0), 1)
            else:
                labels = scores.argmax(1)
                assignments = torch.zeros_like(scores)
                assignments.scatter_(1, labels[:, None], 1.0)
            counts = assignments.sum(0)
            updated = _normalize(assignments.T @ xn)
            centers = torch.where((counts > 1)[:, None], updated, centers)
        means = centers * math.sqrt(d) * 0.65
        variances = torch.ones_like(means) * 0.75
        priors = torch.full((k,), 1.0 / k, device=x.device)
        x2 = x.square()
        for iteration in range(12):
            inv = variances.reciprocal()
            logits = x @ (means * inv).T
            logits.addmm_(x2, inv.T, beta=1.0, alpha=-0.5)
            logits.add_(
                priors.log()
                - 0.5 * (means.square() * inv + variances.log()).sum(1)
            )
            temp = self.temperature + 0.45 * max(0.0, 1.0 - iteration / 7.0)
            q = torch.softmax(logits / temp, 1)
            counts = q.sum(0).clamp_min(1.0e-4)
            new_means = (q.T @ x) / counts[:, None]
            new_var = (q.T @ x2) / counts[:, None] - new_means.square()
            shrink = (14.0 / (counts + 14.0))[:, None]
            new_var = (1.0 - shrink) * new_var + shrink
            active = (counts > 3.0)[:, None]
            means = torch.where(active, new_means, means)
            variances = torch.where(active, new_var.clamp(0.18, 3.5), variances)
            priors = (counts + 12.0) / (counts.sum() + 12.0 * k)
        self.means = means
        self.std_inv = variances.rsqrt()
        self.priors = priors
        inv = variances.reciprocal()
        self.linear = ((means * inv).T / self.temperature).contiguous()
        self.quad = (-0.5 * inv.T / self.temperature).contiguous()
        self.bias = (
            priors.log() - 0.5 * (means.square() * inv + variances.log()).sum(1)
        ) / self.temperature
        self.balance = (priors * k).clamp_min(0.08).pow(-0.35)
        return self

    def posterior(self, x):
        logits = x @ self.linear
        logits.addmm_(x.square(), self.quad)
        logits.add_(self.bias)
        return torch.softmax(logits, 1)


class _Codebook:
    def __init__(self, size, sharpness):
        self.size = size
        self.sharpness = sharpness

    def fit(self, x, generator):
        x = _normalize(x.float()).contiguous()
        n = len(x)
        k = self.size
        initial = torch.randperm(n, device=x.device, generator=generator)[:k]
        if len(initial) < k:
            initial = torch.randint(n, (k,), device=x.device, generator=generator)
        centers = x.index_select(0, initial)
        for it in range(15):
            accum = torch.zeros_like(centers)
            counts = torch.zeros(k, device=x.device)
            if n > 60000 and it < 10:
                sub = _sample_rows(x, 60000, generator)
            else:
                sub = x
            for chunk in sub.split(8192):
                scores = _mm(chunk, centers.T)
                labels = scores.argmax(1)
                accum.index_add_(0, labels, chunk)
                counts.scatter_add_(
                    0, labels, torch.ones(len(chunk), device=x.device)
                )
            replacement = x.index_select(
                0, torch.randint(n, (k,), device=x.device, generator=generator)
            )
            centers = torch.where(
                (counts > 0)[:, None], _normalize(accum), replacement
            )
        self.centers = centers.T.contiguous()
        self.centers_half = self.centers.half() if x.is_cuda else self.centers
        self.balance = (counts / counts.mean().clamp_min(1.0)).clamp_min(0.15).pow(-0.2)
        return self

    def encode(self, x):
        x = _normalize(x)
        if x.is_cuda:
            scores = torch.mm(x.half(), self.centers_half, out_dtype=torch.float32)
        else:
            scores = x @ self.centers
        scores.mul_(self.sharpness)
        return torch.softmax(scores, 1)


class _FisherStage:
    def __init__(
        self, dims, components, grid, words, next_dims, dilation, level, color=False
    ):
        self.dims = dims
        self.components = components
        self.grid = grid
        self.words = words
        self.next_dims = next_dims
        self.dilation = dilation
        self.level = level
        self.color = color

    def _project(self, x):
        z = self.pca.transform(x)
        energy = z.square().mean(-1, keepdim=True)
        z = z * torch.rsqrt(0.15 + 0.85 * energy)
        return z.clamp_(-4.5, 4.5)

    def _local_fisher(self, z, q):
        diff = z[:, None, :] - self.mix.means[None, :, :]
        diff.mul_(self.mix.std_inv[None, :, :])
        w = q.clamp_min(1.0e-12).pow(0.65) * self.mix.balance
        diff.mul_(w[:, :, None])
        return torch.cat(
            (diff.flatten(1), w * math.sqrt(self.dims * 0.65)), 1
        )

    def _make_spatial(self, h, device):
        p = torch.linspace(0.0, 1.0, h, device=device)
        centers = torch.linspace(0.0, 1.0, self.grid, device=device)
        width = 0.68 / (self.grid - 1)
        a = torch.exp(-0.5 * ((p[None, :] - centers[:, None]) / width).square())
        a = a / a.sum(1, keepdim=True)
        spatial = (a[:, None, :, None] * a[None, :, None, :]).reshape(
            self.grid * self.grid, h * h
        )
        global_pool = torch.full((1, h * h), 1.0 / (h * h), device=device)
        self.pool = torch.cat((global_pool, spatial), 0).contiguous()
        self.pool_half = self.pool.half() if device.type == "cuda" else self.pool
        self.side = h

    def fit(self, x, generator):
        b, h, w, c = x.shape
        self._make_spatial(h, x.device)
        sample = _sample_rows(x.reshape(-1, c), 125000, generator).contiguous()
        exponent = 0.38 if self.level == 0 else 0.32
        floor = 0.016 if self.level == 0 else 0.025
        self.pca = _Projection(self.dims, exponent, floor).fit(sample, generator)
        z = self._project(sample)
        self.dims = z.shape[1]
        temperature = 1.48 if self.level == 0 else 1.65
        self.mix = _Mixture(self.components, temperature).fit(z, generator)
        if self.words:
            sharpness = 28.0 if self.level == 0 else 34.0
            self.book = _Codebook(self.words, sharpness).fit(z, generator)
        if self.next_dims:
            zs = _sample_rows(z, 48000, generator)
            local_parts = []
            for part in zs.split(4096):
                q = self.mix.posterior(part)
                local_parts.append(self._local_fisher(part, q).half())
            local = torch.cat(local_parts, 0).float()
            del local_parts
            self.local_pca = _Projection(self.next_dims, 0.22, 0.025).fit(
                local, generator
            )
            del local
            pos = torch.arange(h, device=x.device, dtype=torch.float32)
            sigma = 0.72 if self.level == 0 else 0.84
            self.smoother = _gaussian_matrix(pos, pos, sigma)
        bins = self.grid * self.grid + 1
        self.fisher_dim = self.components * (
            self.dims * (bins + 1) + bins
        )
        self.word_dim = self.words * bins
        return self

    def _pool(self, x):
        if x.is_cuda:
            return torch.matmul(self.pool_half, x.half()).float()
        return torch.matmul(self.pool, x)

    def _view_average(self, features, views, view_weights):
        features = _normalize(features)
        if views == 1:
            return features
        features = features.reshape(-1, views, features.shape[-1])
        return _normalize((features * view_weights[None, :, None]).sum(1))

    def encode(self, x, views, view_weights, extract=True):
        b, h, w, _ = x.shape
        n = h * w
        z = self._project(x).reshape(b * n, self.dims)
        q = self.mix.posterior(z)
        fisher = None
        word = None
        next_x = None
        if extract:
            q_pool = self._pool(q.reshape(b, n, self.components))
            occupancy = q_pool * self.mix.balance
            occupancy = occupancy.clamp_min_(0).sqrt_()
            occupancy = _normalize(occupancy, -1)
            residual = z[:, None, :] - self.mix.means[None, :, :]
            residual.mul_(self.mix.std_inv[None, :, :])
            weights = q * self.mix.balance
            second = residual.square().sub_(1.0)
            second.mul_(weights[:, :, None])
            second = second.reshape(b, n, -1).mean(1)
            second = _normalize(_power(second))
            first = residual.mul_(weights[:, :, None])
            first = self._pool(first.reshape(b, n, -1))
            first = _normalize(_power(first), -1)
            pieces = [
                first[:, 0] * 0.78,
                first[:, 1:].flatten(1) * (1.45 / self.grid),
                second * 0.57,
                occupancy[:, 0] * 0.27,
                occupancy[:, 1:].flatten(1) * (0.52 / self.grid),
            ]
            fisher = self._view_average(torch.cat(pieces, 1), views, view_weights)
            del residual, first, second, occupancy, weights, q_pool, pieces
            if self.words:
                code = self.book.encode(z)
                code = self._pool(code.reshape(b, n, self.words))
                code.mul_(self.book.balance)
                code = _normalize(code.clamp_min_(0).sqrt_(), -1)
                word = torch.cat(
                    (code[:, 0] * 0.75, code[:, 1:].flatten(1) / self.grid), 1
                )
                word = self._view_average(word, views, view_weights)
                del code
        if self.next_dims:
            local = self._local_fisher(z, q)
            projected = self.local_pca.transform(local)
            del local
            projected = projected.reshape(b, h, w, -1)
            projected = _separable(projected, self.smoother)
            direct = _separable(z.reshape(b, h, w, -1), self.smoother)
            projected = torch.cat((projected, direct * 0.42), -1)
            next_x = _neighborhood(projected, self.dilation)
        return fisher, word, next_x


class Classifier:
    def __init__(self):
        self._graph = None

    def _setup(self):
        device = self.device
        self.opponent = torch.tensor(
            [
                [0.57735027, 0.70710678, 0.40824829],
                [0.57735027, -0.70710678, 0.40824829],
                [0.57735027, 0.0, -0.81649658],
            ],
            device=device,
            dtype=torch.float32,
        )
        self.channel_scale = torch.tensor(
            [1.0, 1.25, 1.25], device=device, dtype=torch.float32
        )
        theta = torch.arange(8, device=device, dtype=torch.float32) * (math.pi / 8)
        self.directions = torch.stack((theta.cos(), theta.sin()), 0)
        p = torch.arange(32, device=device, dtype=torch.float32)
        self.grad_smooth = _gaussian_matrix(p, p, 0.95)
        self.color_smooth = _gaussian_matrix(p, p, 1.35)
        self.edge_prev = (torch.arange(32, device=device) - 1).clamp_min(0)
        self.edge_next = (torch.arange(32, device=device) + 1).clamp_max(31)
        self.raw_indices = self._patch_indices(6, 2, 1, 0, 14)
        self.grad_indices = self._patch_indices(4, 2, 2, 0, 13)
        self.color_indices = self._patch_indices(3, 2, 3, 1, 12)
        self._make_views()

    def _patch_indices(self, size, stride, spacing, offset, side):
        a = torch.arange(side, device=self.device) * stride + offset
        p = torch.arange(size, device=self.device) * spacing
        rows = a[:, None] + p[None, :]
        return (
            rows[:, None, :, None] * 32 + rows[None, :, None, :]
        ).reshape(-1)

    def _make_views(self):
        device = self.device
        base = torch.arange(32, device=device, dtype=torch.float32)
        maps = []
        weights = []
        configs = [
            (0.0, 0.0, 1.0, 2.4),
            (-2.0, -2.0, 1.0, 0.8),
            (-2.0, 2.0, 1.0, 0.8),
            (2.0, -2.0, 1.0, 0.8),
            (2.0, 2.0, 1.0, 0.8),
            (0.0, 0.0, 0.875, 1.2),
        ]
        for dy, dx, scale, weight in configs:
            yy = (base - 15.5) * scale + 15.5 + dy
            xx = (base - 15.5) * scale + 15.5 + dx
            yy = torch.where(yy < 0, -yy, yy)
            xx = torch.where(xx < 0, -xx, xx)
            yy = torch.where(yy > 31, 62 - yy, yy)
            xx = torch.where(xx > 31, 62 - xx, xx)
            for flip in (False, True):
                x = xx.flip(0) if flip else xx
                y0 = yy.floor().long()
                x0 = x.floor().long()
                y1 = (y0 + 1).clamp_max(31)
                x1 = (x0 + 1).clamp_max(31)
                fy = yy - y0.float()
                fx = x - x0.float()
                idx = torch.stack(
                    [
                        y0[:, None] * 32 + x0[None, :],
                        y0[:, None] * 32 + x1[None, :],
                        y1[:, None] * 32 + x0[None, :],
                        y1[:, None] * 32 + x1[None, :],
                    ],
                    0,
                )
                coeff = torch.stack(
                    [
                        (1 - fy[:, None]) * (1 - fx[None, :]),
                        (1 - fy[:, None]) * fx[None, :],
                        fy[:, None] * (1 - fx[None, :]),
                        fy[:, None] * fx[None, :],
                    ],
                    0,
                )
                maps.append((idx, coeff))
                weights.append(weight)
        indices = torch.stack([m[0] for m in maps], 1)
        coeffs = torch.stack([m[1] for m in maps], 1)
        self.view_indices = [v.reshape(-1).contiguous() for v in indices]
        self.view_coeffs = [
            v.reshape(1, -1, 1).contiguous() for v in coeffs
        ]
        self.view_weights = torch.tensor(weights, device=device)
        self.view_weights.div_(self.view_weights.sum())
        self.views = len(weights)

    def _augment(self, image):
        x = image.reshape(len(image), 1024, 3).float()
        x.mul_(1.0 / 255.0).sub_(0.5)
        x = x @ self.opponent
        out = x.index_select(1, self.view_indices[0])
        out.mul_(self.view_coeffs[0])
        for j in range(1, 4):
            out.addcmul_(x.index_select(1, self.view_indices[j]), self.view_coeffs[j])
        return out.reshape(-1, 32, 32, 3)

    def _raw(self, x):
        b = len(x)
        patches = x.reshape(b, 1024, 3).index_select(1, self.raw_indices)
        patches = patches.reshape(b, 14, 14, 36, 3)
        mean = patches.mean(-2, keepdim=True)
        patches = (patches - mean) * self.channel_scale
        rms = patches.square().mean((-2, -1), keepdim=True)
        patches.mul_(torch.rsqrt(rms + 0.0025))
        mean = mean.squeeze(-2) * self.channel_scale
        return torch.cat((patches.flatten(-2), mean * 3.1), -1)

    def _gradient(self, x):
        b = len(x)
        dx = x.index_select(2, self.edge_next) - x.index_select(2, self.edge_prev)
        dy = x.index_select(1, self.edge_next) - x.index_select(1, self.edge_prev)
        dx = dx * self.channel_scale
        dy = dy * self.channel_scale
        energy = dx.square() + dy.square()
        channel = energy.argmax(-1, keepdim=True)
        gx = dx.gather(-1, channel)
        gy = dy.gather(-1, channel)
        mag = (gx.square() + gy.square() + 1.0e-9).sqrt()
        direction = torch.cat((gx, gy), -1) @ self.directions
        unsigned = (direction.abs() - mag * 0.92387953).clamp_min_(0)
        unsigned.mul_(mag / unsigned.sum(-1, keepdim=True).clamp_min(1.0e-7))
        lx = dx[..., :1]
        ly = dy[..., :1]
        signed = torch.cat((lx, -lx, ly, -ly), -1).clamp_min_(0)
        field = torch.cat((unsigned, signed * 0.52), -1)
        field = _separable(field, self.grad_smooth)
        hist = field.reshape(b, 1024, 12).index_select(1, self.grad_indices)
        hist = hist.reshape(b, 13, 13, 16, 12)
        hist = hist / (hist.mean((-2, -1), keepdim=True) + 0.004)
        hist = hist.clamp_min_(0).sqrt_()
        color = _separable(x, self.color_smooth)
        color = color.reshape(b, 1024, 3).index_select(1, self.grad_indices)
        color = color.reshape(b, 13, 13, 16, 3)
        mean = color.mean(-2, keepdim=True)
        color = (color - mean) * self.channel_scale
        color.mul_(torch.rsqrt(color.square().mean((-2, -1), keepdim=True) + 0.005))
        return torch.cat(
            (hist.flatten(-2), color.flatten(-2) * 0.65, mean.squeeze(-2) * 1.8),
            -1,
        )

    def _color(self, x):
        b = len(x)
        smooth = _separable(x, self.color_smooth)
        variation = _separable(x.square(), self.color_smooth) - smooth.square()
        variation = variation.clamp_min_(0).sqrt_()
        field = torch.cat((smooth * self.channel_scale, variation * 1.7), -1)
        patch = field.reshape(b, 1024, 6).index_select(1, self.color_indices)
        patch = patch.reshape(b, 12, 12, 9, 6)
        mean = patch.mean(-2, keepdim=True)
        detail = patch - mean
        return torch.cat(
            (detail.flatten(-2) * 2.5, mean.squeeze(-2) * 1.8), -1
        )

    def _descriptor(self, x, kind):
        if kind == 0:
            return self._raw(x)
        if kind == 1:
            return self._gradient(x)
        return self._color(x)

    def _fit_branch(self, images, kind, specs, generator):
        sample_count = min(len(images), 850)
        idx = torch.randperm(
            len(images), device=self.device, generator=generator
        )[:sample_count]
        sample = images.index_select(0, idx).float()
        sample.mul_(1.0 / 255.0).sub_(0.5)
        sample = sample @ self.opponent
        sample[1::2] = sample[1::2].flip(2)
        x = self._descriptor(sample, kind)
        del sample
        stages = []
        for level, spec in enumerate(specs):
            stage = _FisherStage(*spec, level=level, color=(kind == 2))
            stage.fit(x, generator)
            stages.append(stage)
            if stage.next_dims:
                parts = []
                for part in x.split(40):
                    _, _, next_x = stage.encode(part, 1, None, extract=False)
                    parts.append(next_x)
                del x
                x = torch.cat(parts, 0)
                del parts
        return stages

    def _branch_features(self, augmented, kind, stages):
        x = self._descriptor(augmented, kind)
        result = []
        for stage in stages:
            fv, bow, x = stage.encode(x, self.views, self.view_weights)
            result.append(fv)
            if bow is not None:
                result.append(bow)
        return result

    def _feature_weights(self, kind, stages):
        if kind == 0:
            levels = [0.115, 0.185, 0.170]
        elif kind == 1:
            levels = [0.125, 0.190, 0.165]
        else:
            levels = [0.050]
        weights = []
        for level, stage in enumerate(stages):
            if stage.words:
                weights.extend([levels[level] * 0.71, levels[level] * 0.29])
            else:
                weights.append(levels[level])
        return weights

    def _center_bank(self, bank):
        n, d = bank.shape
        mean = torch.zeros(d, device=self.device)
        for chunk in bank.split(512):
            mean.add_(chunk.float().sum(0))
        mean.div_(n)
        for start in range(0, n, 256):
            part = bank[start:start + 256]
            z = part.float() - mean
            part.copy_(_normalize(z))
        return mean

    def _build_banks(self, images, generator):
        n = len(images)
        branch_specs = [
            [
                (32, 48, 3, 768, 64, 1),
                (48, 64, 3, 1024, 80, 2),
                (56, 64, 2, 1536, 0, 1),
            ],
            [
                (40, 48, 3, 768, 64, 1),
                (48, 64, 3, 1024, 80, 2),
                (56, 64, 2, 1536, 0, 1),
            ],
            [
                (24, 32, 3, 0, 0, 1),
            ],
        ]
        self.branches = []
        self.banks = []
        self.means = []
        self.weights = []
        storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        for kind, specs in enumerate(branch_specs):
            stages = self._fit_branch(images, kind, specs, generator)
            self.branches.append((kind, stages))
            sizes = []
            for stage in stages:
                sizes.append(stage.fisher_dim)
                if stage.word_dim:
                    sizes.append(stage.word_dim)
            banks = [
                torch.empty(n, d, device=self.device, dtype=storage_dtype)
                for d in sizes
            ]
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info()
                batch = 32 if free > 13 * 1024 ** 3 else 16
                if kind == 2:
                    batch = min(batch * 2, 64)
            else:
                batch = 4
            for start in range(0, n, batch):
                image = images[start:start + batch]
                views = self._augment(image)
                features = self._branch_features(views, kind, stages)
                for bank, feat in zip(banks, features):
                    bank[start:start + len(image)].copy_(feat)
                del views, features
            for bank in banks:
                self.means.append(self._center_bank(bank))
            self.banks.extend(banks)
            self.weights.extend(self._feature_weights(kind, stages))
            if self.device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        scale = sum(self.weights)
        self.weights = [v / scale for v in self.weights]

    def _gram(self):
        n = self.banks[0].shape[0]
        gram = torch.empty((n, n), device=self.device, dtype=torch.float32)
        tile = 4096 if self.device.type == "cuda" else 512
        for i in range(0, n, tile):
            end_i = min(n, i + tile)
            for j in range(0, i + 1, tile):
                end_j = min(n, j + tile)
                block = torch.zeros(
                    (end_i - i, end_j - j), device=self.device, dtype=torch.float32
                )
                for bank, weight in zip(self.banks, self.weights):
                    a = bank[i:end_i]
                    b = bank[j:end_j]
                    if bank.is_cuda:
                        product = torch.mm(a, b.T, out_dtype=torch.float32)
                    else:
                        product = a @ b.T
                    block.add_(product, alpha=weight)
                    del product
                gram[i:end_i, j:end_j].copy_(block)
                if i != j:
                    gram[j:end_j, i:end_i].copy_(block.T)
                del block
        gram.diagonal().fill_(1.0)
        return gram

    def _kernel(self, cosine, quadratic):
        if quadratic == 0.0:
            return cosine
        return cosine + quadratic * cosine.square() * (1.0 + 0.35 * cosine)

    def _solve(self, gram, targets, ridge, quadratic):
        n = len(gram)
        matrix = torch.empty_strided(
            (n, n), (1, n), dtype=torch.float32, device=self.device
        )
        for start in range(0, n, 1024):
            block = gram[start:start + 1024]
            matrix[start:start + len(block)].copy_(self._kernel(block, quadratic))
        matrix.diagonal().add_(ridge)
        info = torch.empty((), dtype=torch.int32, device=self.device)
        torch.linalg.cholesky_ex(matrix, upper=False, check_errors=False, out=(matrix, info))
        if int(info.item()) != 0:
            raise RuntimeError("The regularized Fisher kernel is not positive definite.")
        result = torch.cholesky_solve(targets, matrix, upper=False)
        del matrix
        return result

    def _select_kernel(self, gram, targets, labels):
        n = len(gram)
        if n < 3000:
            return 0.45, 0.4
        validation = min(4000, n // 8)
        train = min(n - validation, 24000)
        ktrain = gram[:train, :train]
        ktest = gram[n - validation:, :train]
        test_labels = labels[n - validation:]
        y = targets[:train]
        candidates = [
            (0.08, 0.0),
            (0.40, 0.0),
            (1.50, 0.0),
            (0.06, 0.30),
            (0.35, 0.55),
            (0.15, 1.15),
            (0.80, 1.50),
        ]
        best = (-float("inf"), 0.4, 0.55)
        for ridge, quadratic in candidates:
            if time.monotonic() - self._start > 3550:
                break
            alpha = self._solve(ktrain, y, ridge, quadratic)
            preds = []
            for part in ktest.split(512):
                preds.append(self._kernel(part, quadratic) @ alpha)
            scores = torch.cat(preds, 0)
            correct = (scores.argmax(1) == test_labels).float().mean()
            centered = scores - scores.mean(1, keepdim=True)
            sd = centered.square().mean().sqrt().clamp_min(1.0e-7)
            standardized = centered / sd
            truth = standardized.gather(1, test_labels[:, None]).squeeze(1)
            likelihoods = []
            for t in (0.65, 0.9, 1.2, 1.6, 2.1, 2.7):
                ll = (truth * t - torch.logsumexp(standardized * t, 1)).mean()
                likelihoods.append(ll)
            ll = torch.stack(likelihoods).max()
            quality = float((correct + 0.055 * ll).item())
            if quality > best[0]:
                best = (quality, ridge, quadratic)
            del alpha, preds, scores
        return best[1], best[2]

    def _inference(self, image):
        augmented = self._augment(image)
        similarity = torch.zeros(
            (len(image), len(self.banks[0])),
            device=self.device,
            dtype=torch.float32,
        )
        offset = 0
        for kind, stages in self.branches:
            features = self._branch_features(augmented, kind, stages)
            for feat in features:
                feat = _normalize(feat - self.means[offset])
                bank = self.banks[offset]
                if bank.is_cuda:
                    score = torch.mm(
                        feat.half(), bank.T, out_dtype=torch.float32
                    )
                else:
                    score = feat @ bank.T
                similarity.add_(score, alpha=self.weights[offset])
                offset += 1
            del features
        scores = self._kernel(similarity, self.quadratic) @ self.alpha
        scores.add_(self.target_mean)
        return scores.argmax(1)

    def _capture(self, image):
        self._graph = None
        if self.device.type != "cuda":
            return
        self._static_input = image[:1].clone()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._inference(self._static_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._static_output = self._inference(self._static_input)
        self._graph = graph
        graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._start = time.monotonic()
        self._graph = None
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        self.classes = self.classes.astype(np.int64, copy=False)
        n = len(encoded)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(self.classes) == 1:
            return self
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        permutation = torch.randperm(n, generator=generator, device=self.device)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        ).index_select(0, permutation)
        labels = torch.as_tensor(
            encoded, device=self.device, dtype=torch.long
        ).index_select(0, permutation)
        self._setup()
        self._build_banks(images, generator)
        first_image = images[:1].clone()
        del images
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, labels[:, None], 1.0)
        self.target_mean = targets.mean(0, keepdim=True)
        targets.sub_(self.target_mean)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gram = self._gram()
        self.ridge, self.quadratic = self._select_kernel(gram, targets, labels)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.alpha = self._solve(gram, targets, self.ridge, self.quadratic).contiguous()
        del gram, targets, labels
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self._capture(first_image)
        return self

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None, ...]
        n = len(x)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.classes) == 1:
            return np.full(n, self.classes[0], dtype=np.int64)
        images = torch.as_tensor(
            np.ascontiguousarray(x), device=self.device, dtype=torch.uint8
        )
        if self._graph is not None:
            if n == 1:
                self._static_input.copy_(images)
                self._graph.replay()
                return self.classes[self._static_output.cpu().numpy()]
            result = torch.empty(n, device=self.device, dtype=torch.long)
            for i in range(n):
                self._static_input.copy_(images[i:i + 1])
                self._graph.replay()
                result[i:i + 1].copy_(self._static_output)
        else:
            result = torch.cat(
                [self._inference(images[i:i + 1]) for i in range(n)], 0
            )
        return self.classes[result.cpu().numpy()]
