import math
import numpy as np
import torch


def unit(x, eps=1e-8):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def spow(x, p):
    return x.sign() * x.abs().pow(p)


def dct_matrix(n, k, device):
    a = torch.arange(k, device=device, dtype=torch.float32)
    b = torch.arange(n, device=device, dtype=torch.float32)
    w = torch.cos((math.pi / n) * a[:, None] * (b[None, :] + 0.5))
    w *= math.sqrt(2.0 / n)
    w[0] *= math.sqrt(0.5)
    return w


def mm32(a, b):
    if a.is_cuda and a.dtype == torch.float16:
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.mm(a.float(), b.float())


def temporal_pool(n, k, device, width=0.72):
    t = (torch.arange(n, device=device).float() + 0.5) / n
    c = (torch.arange(k, device=device).float() + 0.5) / k
    w = torch.exp(-0.5 * ((t[None] - c[:, None]) * k / width).square())
    return w / w.sum(1, keepdim=True).clamp_min(1e-8)


def delta(x):
    a = torch.cat((x[:, :1].expand(-1, 2, -1), x,
                   x[:, -1:].expand(-1, 2, -1)), dim=1)
    return (2.0 * (a[:, 4:] - a[:, :-4]) +
            a[:, 3:-1] - a[:, 1:-3]) * 0.1


def interpolate_time(x, positions):
    b, n, d = x.shape
    shape = positions.shape
    p = positions.reshape(b, -1).clamp(0, n - 1.0001)
    j = p.long()
    f = (p - j).unsqueeze(-1)
    j = j.unsqueeze(-1).expand(-1, -1, d)
    lo = torch.gather(x, 1, j)
    hi = torch.gather(x, 1, j + 1)
    return torch.lerp(lo, hi, f).reshape(*shape, d)


class AcousticAnalysis:
    def __init__(self, device):
        self.device = device
        self.win = torch.hann_window(400, device=device)
        self.nmel = 48
        edges = 700.0 * (
            torch.linspace(0, math.log1p(7800.0 / 700.0),
                           self.nmel + 2, device=device).exp() - 1.0
        )
        hz = torch.arange(257, device=device).float() * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        self.filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-8)
        self.dct = dct_matrix(48, 32, device)
        self.frame_index = torch.arange(100, device=device).float()
        self.freq_index = torch.arange(48, device=device).float()
        self.freq_warp = (
            (self.freq_index + 1.0) *
            (1.0 - 0.36 * self.freq_index / 48.0)
        )
        self.quantile_grid = (
            torch.arange(100, device=device).float() + 0.5
        ) / 100.0

    def analyze(self, X):
        x = torch.as_tensor(X, device=self.device).float() / 32768.0
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), dim=1)
        s = torch.stft(
            x, n_fft=512, hop_length=160, win_length=400,
            window=self.win, center=True, pad_mode="constant",
            return_complex=True
        )
        power = s.real.square() + s.imag.square()
        mel = torch.matmul(self.filters, power[:, :, :100])
        logmel = mel.clamp_min(1e-12).log().transpose(1, 2).contiguous()

        energy = torch.logsumexp(logmel, dim=2)
        peak = energy.amax(1, keepdim=True)
        noise = energy.kthvalue(16, dim=1, keepdim=True).values
        threshold = torch.maximum(peak - 5.2, noise + 1.4)
        threshold = torch.minimum(threshold, peak - 1.6)
        activity = torch.sigmoid(1.15 * (energy - threshold))
        activity *= ((energy - peak) * 0.13).exp()
        activity = (
            activity +
            torch.cat((activity[:, :1], activity[:, :-1]), 1) +
            torch.cat((activity[:, 1:], activity[:, -1:]), 1)
        ) / 3.0

        t = self.frame_index[None]
        weights = activity / activity.sum(1, keepdim=True).clamp_min(1e-6)
        center = (weights * t).sum(1, keepdim=True)
        variance = (weights * (t - center).square()).sum(1, keepdim=True)
        span = (4.4 * variance.sqrt() + 15.0).clamp(38.0, 107.0)
        center = torch.maximum(center, span * 0.38)
        center = torch.minimum(center, 99.0 - span * 0.38)

        affine = center + (self.quantile_grid[None] - 0.5) * span
        envelope = torch.exp(-0.5 * ((t - center) / (0.38 * span)).square())
        density = activity + 0.22 * envelope + 0.008
        cdf = density.cumsum(1)
        cdf = cdf / cdf[:, -1:].clamp_min(1e-8)
        q = self.quantile_grid[None].expand(len(x), -1).contiguous()
        idx = torch.searchsorted(cdf.contiguous(), q).clamp(0, 99)
        prev = torch.cat((torch.zeros_like(cdf[:, :1]), cdf[:, :-1]), dim=1)
        v0 = torch.gather(prev, 1, idx)
        v1 = torch.gather(cdf, 1, idx)
        warped = idx.float() - 0.5 + (q - v0) / (v1 - v0).clamp_min(1e-8)
        positions = (0.64 * affine + 0.36 * warped).clamp(0, 99)
        return logmel, positions

    def warp_frequency(self, x, amount):
        if isinstance(amount, float) and amount == 0.0:
            return x
        if isinstance(amount, float):
            p = (self.freq_index + amount * self.freq_warp).clamp(0, 46.9999)
            j = p.long()
            return torch.lerp(x[:, :, j], x[:, :, j + 1], p - j)
        p = (self.freq_index[None] +
             amount.reshape(-1, 1) * self.freq_warp[None]).clamp(0, 46.9999)
        j = p.long()
        f = (p - j)[:, None]
        j = j[:, None].expand(-1, x.shape[1], -1)
        return torch.lerp(torch.gather(x, 2, j),
                          torch.gather(x, 2, j + 1), f)

    def normalize(self, x, kind):
        peak = x.amax((1, 2), keepdim=True)
        high = x.amax(1, keepdim=True)
        noise = x.kthvalue(15, dim=1, keepdim=True).values
        if kind == 0:
            floor = torch.maximum(peak - 13.0, high - 10.5)
            floor = torch.maximum(floor, noise - 0.65)
            z = torch.logaddexp(x, floor)
            z = z - z.mean(1, keepdim=True)
        elif kind == 1:
            floor = torch.maximum(peak - 13.8, noise + 0.25)
            z = torch.logaddexp(x, floor) - floor
            z = z - 0.78 * z.mean(1, keepdim=True)
            z = z - 0.15 * z.mean(2, keepdim=True)
        else:
            floor = torch.maximum(peak - 12.5, high - 9.5)
            z = torch.logaddexp(x, floor)
            z = z - z.mean((1, 2), keepdim=True)
            z = z - 0.82 * z.mean(1, keepdim=True)
            z = z - 0.22 * z.mean(2, keepdim=True)
        return z / z.square().mean((1, 2), keepdim=True).add(0.14).sqrt()

    def cepstra(self, x, kind, count):
        z = self.normalize(x, kind)
        return z @ self.dct[:count].T

    def centers(self, positions, n):
        q = (torch.arange(n, device=self.device).float() + 0.5) * (100.0 / n) - 0.5
        j = q.long().clamp(0, 98)
        return torch.lerp(positions[:, j], positions[:, j + 1], q - j)


class Whitening:
    def __init__(self, dimension, exponent=0.3, floor=0.012):
        self.dimension = dimension
        self.exponent = exponent
        self.floor = floor

    def fit(self, x):
        self.mean = x.mean(0)
        x = x - self.mean
        cov = (x.T @ x) / max(1, len(x) - 1)
        v, u = torch.linalg.eigh(cov)
        k = min(self.dimension, x.shape[1])
        v = v[-k:].clamp_min(1e-7)
        u = u[:, -k:]
        scale = (v + self.floor * v.mean()).pow(-self.exponent)
        self.projection = (u * scale[None]).contiguous()
        return self

    def transform(self, x):
        return (x - self.mean) @ self.projection


class KernelMap:
    def __init__(self, device, gamma):
        self.device = device
        self.gamma = gamma
        self.storage = torch.float16 if device.type == "cuda" else torch.float32

    def similarity(self, x, landmarks):
        s = mm32(x.to(self.storage), landmarks.T)
        return s.sub_(1.0).mul_(self.gamma).exp_()

    def fit_pca(self, landmarks, dimension):
        self.pca_landmarks = landmarks.to(self.storage).contiguous()
        gram = self.similarity(landmarks, self.pca_landmarks)
        gram = (gram + gram.T) * 0.5
        self.landmark_mean = gram.mean(0)
        self.total_mean = self.landmark_mean.mean()
        gram = gram - self.landmark_mean[None] - self.landmark_mean[:, None]
        gram += self.total_mean
        v, u = torch.linalg.eigh(gram)
        k = min(dimension, max(1, len(v) - 1))
        v = v[-k:].clamp_min(1e-5)
        u = u[:, -k:]
        w = u * (v + 0.035 * v.mean()).pow(-0.67)[None]
        self.pca_bias = (self.landmark_mean @ w).contiguous()
        self.pca_sum = w.sum(0)
        self.pca_projection = w.to(self.storage).contiguous()
        self.pca_dim = k

    def pca(self, x):
        s = self.similarity(x, self.pca_landmarks)
        row_mean = s.mean(1, keepdim=True)
        result = mm32(s.to(self.storage), self.pca_projection)
        result -= self.pca_bias
        result -= (row_mean - self.total_mean) * self.pca_sum[None]
        return result


class TemporalKernelDiscriminant:
    def __init__(self, frontend, kind, nclasses):
        self.frontend = frontend
        self.device = frontend.device
        self.kind = kind
        self.nclasses = nclasses
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        if kind == 0:
            self.ncep, self.window, self.step, self.ntdct = 26, 9, 2.25, 7
            self.gamma = 4.8
            self.whiten_power = 0.29
        elif kind == 1:
            self.ncep, self.window, self.step, self.ntdct = 30, 7, 1.45, 7
            self.gamma = 5.2
            self.whiten_power = 0.25
        else:
            self.ncep, self.window, self.step, self.ntdct = 22, 11, 3.3, 8
            self.gamma = 4.3
            self.whiten_power = 0.32
        self.offsets = (
            torch.arange(self.window, device=self.device).float() -
            (self.window - 1) / 2.0
        ) * self.step
        self.tdct = dct_matrix(self.window, self.ntdct, self.device)
        self.lifter = (
            1.0 + torch.arange(self.ncep, device=self.device).float() / 10.0
        ).pow(0.42)
        self.lifter[0] = 0.49
        self.map = KernelMap(self.device, self.gamma)
        self.phases = 7
        self.frames = 40
        self.pool_d = temporal_pool(self.frames, 16, self.device, 0.77)
        self.pool_diff = temporal_pool(self.frames, 8, self.device, 0.78)
        self.pool_p = temporal_pool(self.frames, 10, self.device, 0.74)

    def raw(self, mel, positions, n, warp=0.0, stretch=1.0):
        mel = self.frontend.warp_frequency(mel, warp)
        x = self.frontend.cepstra(mel, self.kind, self.ncep)
        x = x * self.lifter
        center = self.frontend.centers(positions, n)
        if self.kind == 1:
            uniform = (
                torch.arange(n, device=self.device).float() + 0.5
            ) * (100.0 / n) - 0.5
            center = 0.82 * center + 0.18 * uniform[None]
        if isinstance(stretch, float):
            p = center[:, :, None] + self.offsets * stretch
        else:
            p = center[:, :, None] + self.offsets * stretch[:, None, None]
        a = interpolate_time(x, p)
        a = torch.matmul(self.tdct, a)
        return a.flatten(2).contiguous()

    def descriptors(self, mel, pos, n, warp=0.0, stretch=1.0):
        a = self.raw(mel, pos, n, warp, stretch)
        return unit(self.whitening.transform(a.flatten(0, 1)))

    def fit(self, mel, pos, y, generator):
        n = len(mel)
        sample_n = min(n, 6500)
        ids = torch.randperm(n, device=self.device, generator=generator)[:sample_n]
        parts = []
        for j in ids.split(256):
            parts.append(self.raw(mel[j].float(), pos[j], 24).flatten(0, 1))
        sample = torch.cat(parts)
        del parts
        self.whitening = Whitening(
            min(144, sample.shape[1]), self.whiten_power, 0.025
        ).fit(sample)
        sample = unit(self.whitening.transform(sample))
        perm = torch.randperm(len(sample), device=self.device, generator=generator)
        m = min(16384, len(sample), max(128, int(58 * math.sqrt(n))))
        if self.device.type == "cpu":
            m = min(m, 1024)
        self.landmarks = sample[perm[:m]].to(self.storage).contiguous()
        pca_m = min(3072, m)
        self.map.fit_pca(sample[perm[:pca_m]], min(512, pca_m - 1))
        del sample, perm

        t = 20
        phase = temporal_pool(t, self.phases, self.device, 0.73).T
        phase = phase / phase.sum(1, keepdim=True).clamp_min(1e-8)
        prior = y.mean(0)
        target_y = (y - prior) / prior.clamp_min(0.005).pow(0.26)
        cov = torch.zeros((m, m), device=self.device)
        rhs = torch.zeros((m, self.phases * self.nclasses), device=self.device)
        batch = 256 if self.device.type == "cuda" else 48
        passes = 2 if n >= 1000 else 1

        for epoch in range(passes):
            for start in range(0, n, batch):
                end = min(start + batch, n)
                count = end - start
                if epoch == 0:
                    warp = 0.0
                    stretch = 1.0
                else:
                    warp = (
                        torch.rand(count, device=self.device, generator=generator) -
                        0.5
                    ) * 0.105
                    stretch = (
                        0.875 + 0.25 *
                        torch.rand(count, device=self.device, generator=generator)
                    )
                z = self.descriptors(
                    mel[start:end].float(), pos[start:end], t, warp, stretch
                )
                s = self.map.similarity(z, self.landmarks).to(self.storage)
                cov.add_(mm32(s.T, s))
                pooled = torch.matmul(
                    phase.T.to(self.storage),
                    s.reshape(count, t, m)
                ).float()
                pooled = pooled.transpose(0, 1).contiguous()
                r = torch.matmul(pooled.transpose(1, 2), target_y[start:end])
                rhs.add_(r.permute(1, 0, 2).reshape(m, -1))
                del z, s, pooled, r

        cov = (cov + cov.T) * 0.5
        reg = max(0.35, 0.000009 * n * t * passes)
        cov.diagonal().add_(reg)
        factor = torch.linalg.cholesky(cov)
        del cov
        coef = torch.cholesky_solve(rhs, factor)
        del factor
        between = rhs.T @ coef
        between = (between + between.T) * 0.5
        v, u = torch.linalg.eigh(between)
        keep = min(self.phases * (self.nclasses - 1), len(v))
        keep = max(1, keep)
        v = v[-keep:].clamp_min(1e-7)
        u = u[:, -keep:]
        w = coef @ (u * (v + 0.035 * v.mean()).pow(-0.24)[None])
        scale = w.abs().amax().clamp_min(1e-10)
        self.discriminant = (w / scale).to(self.storage).contiguous()
        self.disc_dim = keep
        self.dims = (24 * self.disc_dim, 10 * self.map.pca_dim)

    def encode(self, mel, pos):
        b = len(mel)
        dsum = None
        psum = None
        views = ((0.0, 1.0, 0.50),
                 (-0.034, 0.955, 0.25),
                 (0.034, 1.045, 0.25))
        for warp, stretch, weight in views:
            z = self.descriptors(mel, pos, self.frames, warp, stretch)
            s = self.map.similarity(z, self.landmarks)
            d = mm32(s.to(self.storage), self.discriminant)
            del s
            p = self.map.pca(z)
            d = d.reshape(b, self.frames, -1)
            p = p.reshape(b, self.frames, -1)
            d = unit(d)
            p = unit(p)
            if dsum is None:
                dsum = d * weight
                psum = p * weight
            else:
                dsum.add_(d, alpha=weight)
                psum.add_(p, alpha=weight)

        d = torch.matmul(self.pool_d, dsum)
        dd = torch.matmul(self.pool_diff, delta(dsum))
        d = unit(spow(d, 0.82))
        dd = unit(spow(dd, 0.88))
        d = unit(torch.cat((d.flatten(1), 0.58 * dd.flatten(1)), dim=1))
        p = psum - 0.22 * psum.mean(1, keepdim=True)
        p = torch.matmul(self.pool_p, p)
        p = unit(unit(spow(p, 0.82)).flatten(1))
        return d, p


class FisherEncoding:
    def __init__(self, frontend):
        self.frontend = frontend
        self.device = frontend.device
        self.frames = 64
        self.pool = torch.cat(
            [temporal_pool(self.frames, k, self.device, 0.61)
             for k in (1, 2, 4)], dim=0
        )
        self.lifter = (
            1.0 + torch.arange(30, device=self.device).float() / 9.0
        ).pow(0.48)
        self.lifter[0] = 0.58

    def raw(self, mel, pos, warp=0.0):
        x = self.frontend.warp_frequency(mel, warp)
        x = self.frontend.cepstra(x, 0, 30) * self.lifter
        dx = delta(x)
        ddx = delta(dx)
        x = torch.cat((x, dx, ddx), 2)
        center = self.frontend.centers(pos, self.frames)
        return interpolate_time(x, center)

    def posterior(self, z):
        inv = self.var.reciprocal()
        a = self.mu * inv
        c = self.pi.log() - 0.5 * (
            self.mu.square() * inv + self.var.log()
        ).sum(1)
        s = z @ a.T - 0.5 * (z.square() @ inv.T)
        return (s + c).softmax(-1)

    def fit(self, mel, pos, generator):
        ids = torch.randperm(
            len(mel), device=self.device, generator=generator
        )[:min(10000, len(mel))]
        x = torch.cat(
            [self.raw(mel[j].float(), pos[j]).flatten(0, 1)
             for j in ids.split(256)]
        )
        self.mean = x.mean(0)
        self.std = x.std(0, unbiased=False).clamp_min(1e-4)
        x = (x - self.mean) / self.std
        self.whitening = Whitening(32, 0.5, 0.008).fit(x)
        z = self.whitening.transform(x)
        del x
        k = min(64, len(z))
        self.k = k
        self.dim = k * 32 * 2 * 7
        sample = z[torch.randperm(
            len(z), device=self.device, generator=generator
        )[:min(80000, len(z))]]
        self.mu = sample[torch.randperm(
            len(sample), device=self.device, generator=generator
        )[:k]].clone()

        for _ in range(8):
            score = sample @ self.mu.T - 0.5 * self.mu.square().sum(1)
            assignment = score.argmax(1)
            indicator = torch.zeros(
                (len(sample), k), device=self.device
            ).scatter_(1, assignment[:, None], 1.0)
            count = indicator.sum(0)
            centers = (indicator.T @ sample) / count[:, None].clamp_min(1)
            self.mu = torch.where(count[:, None] > 0, centers, self.mu)

        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((k,), 1.0 / k)
        for _ in range(25):
            counts = z.new_zeros(k)
            sums = z.new_zeros((k, 32))
            squares = z.new_zeros((k, 32))
            for part in z.split(131072):
                p = self.posterior(part)
                counts += p.sum(0)
                sums.addmm_(p.T, part)
                squares.addmm_(p.T, part.square())
            counts = counts.clamp_min(1e-3)
            self.pi = counts / counts.sum()
            self.mu = sums / counts[:, None]
            self.var = (
                squares / counts[:, None] - self.mu.square()
            ).clamp_min(0.035)

    def encode_view(self, mel, pos, warp):
        b = len(mel)
        z = self.raw(mel, pos, warp)
        z = self.whitening.transform((z - self.mean) / self.std)
        p = self.posterior(z)
        weighted = p[:, None] * self.pool[None, :, :, None]
        n = weighted.sum(2).unsqueeze(-1)
        s = torch.matmul(weighted.transpose(2, 3), z[:, None])
        t = torch.matmul(weighted.transpose(2, 3), z[:, None].square())
        first = (s - n * self.mu) / (
            self.var * self.pi[:, None]
        ).sqrt()
        second = (
            (t - 2.0 * s * self.mu + n * self.mu.square()) /
            self.var - n
        ) / (2.0 * self.pi[:, None]).sqrt()
        fv = torch.cat((first, second), dim=-1)
        fv = spow(fv, 0.5)
        fv = unit(fv.flatten(2))
        return fv.reshape(b, -1)

    def encode(self, mel, pos):
        a = self.encode_view(mel, pos, 0.0)
        a.mul_(0.54)
        a.add_(self.encode_view(mel, pos, -0.032), alpha=0.23)
        a.add_(self.encode_view(mel, pos, 0.032), alpha=0.23)
        return unit(a)


class SpectralPatchEncoding:
    def __init__(self, frontend):
        self.frontend = frontend
        self.device = frontend.device
        self.frames = 36
        self.freq_count = 22
        self.offsets = torch.arange(-5, 6, device=self.device).float() * 1.4
        self.freq_centers = torch.linspace(2.0, 45.0, self.freq_count,
                                           device=self.device)
        self.freq_positions = (
            self.freq_centers[:, None] +
            torch.arange(-5, 6, device=self.device).float()[None]
        ).clamp(0, 46.9999)
        self.freq_lo = self.freq_positions.long()
        self.freq_frac = self.freq_positions - self.freq_lo
        self.dct = dct_matrix(11, 7, self.device)
        self.time_pool = temporal_pool(self.frames, 10, self.device, 0.79)
        self.freq_pool = temporal_pool(self.freq_count, 8, self.device, 0.77)
        self.map = KernelMap(self.device, 3.5)

    def raw(self, mel, pos):
        x = self.frontend.normalize(mel, 2)
        centers = self.frontend.centers(pos, self.frames)
        windows = interpolate_time(x, centers[:, :, None] + self.offsets)
        windows = torch.matmul(self.dct, windows)
        a = windows[:, :, :, self.freq_lo]
        b = windows[:, :, :, self.freq_lo + 1]
        x = torch.lerp(a, b, self.freq_frac)
        x = torch.matmul(x, self.dct.T)
        x = x.permute(0, 1, 3, 2, 4).contiguous().flatten(3)
        x[..., 0] *= 0.18
        return x

    def fit(self, mel, pos, generator):
        ids = torch.randperm(
            len(mel), device=self.device, generator=generator
        )[:min(1300, len(mel))]
        parts = []
        for j in ids.split(64):
            a = self.raw(mel[j].float(), pos[j]).reshape(-1, 49)
            parts.append(a[::5].contiguous())
        x = torch.cat(parts)
        self.whitening = Whitening(42, 0.23, 0.025).fit(x)
        z = unit(self.whitening.transform(x))
        ids = torch.randperm(len(z), device=self.device, generator=generator)
        k = min(1536, len(z))
        self.map.fit_pca(z[ids[:k]], min(160, k - 1))
        self.dim = 80 * self.map.pca_dim

    def encode(self, mel, pos):
        b = len(mel)
        x = self.raw(mel, pos).reshape(-1, 49)
        z = unit(self.whitening.transform(x))
        p = torch.cat([self.map.pca(a) for a in z.split(32768)])
        p = unit(p).reshape(b, self.frames, self.freq_count, -1)
        p = torch.matmul(self.freq_pool, p)
        p = torch.matmul(self.time_pool, p.flatten(2))
        p = p.reshape(b, 10, 8, -1)
        p = p - 0.32 * p.mean(1, keepdim=True)
        return unit(unit(spow(p, 0.78)).flatten(1))


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _setup(self):
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.storage = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self.frontend = AcousticAnalysis(self.device)
        self.predict_batch = 16

    def _features(self, mel, pos):
        features = []
        for model in self.temporal:
            d, p = model.encode(mel, pos)
            features.extend((d.to(self.storage), p.to(self.storage)))
        features.append(self.fisher.encode(mel, pos).to(self.storage))
        features.append(self.spectral.encode(mel, pos).to(self.storage))
        return features

    def _kernel(self, left, right):
        k = None
        for a, b, weight in zip(left, right, self.weights):
            s = mm32(a, b.T)
            s.clamp_(-1.0, 1.0)
            if k is None:
                k = s.mul_(weight)
            else:
                k.add_(s, alpha=weight)
        linear = k.clone()
        k.square_()
        k.mul_(0.34)
        k.add_(linear, alpha=0.36)
        k.addcmul_(linear.square(), linear, value=0.18)
        k.add_((linear - 1.0).mul_(4.0).exp_(), alpha=0.12)
        return k

    def _slice(self, start, end):
        return [x[start:end] for x in self.reference]

    def _solve(self, y):
        n = len(y)
        block = 6144 if self.device.type == "cuda" else 1024
        bounds = [(i, min(i + block, n)) for i in range(0, n, block)]
        count = len(bounds)
        lower = []
        for i, (a, b) in enumerate(bounds):
            row = []
            left = self._slice(a, b)
            for j in range(i + 1):
                c, d = bounds[j]
                g = self._kernel(left, self._slice(c, d))
                if i == j:
                    g = (g + g.T) * 0.5
                    g.diagonal().add_(self.regularization)
                row.append(g)
            lower.append(row)

        rhs = y.clone()
        for j, (a, b) in enumerate(bounds):
            diag = lower[j][j]
            factor = torch.linalg.cholesky(diag)
            lower[j][j] = factor
            del diag
            rhs[a:b] = torch.linalg.solve_triangular(
                factor, rhs[a:b], upper=False
            )
            for i in range(j + 1, count):
                c, d = bounds[i]
                tile = lower[i][j]
                solved = torch.linalg.solve_triangular(
                    factor, tile.T, upper=False
                )
                tile.copy_(solved.T)
                del solved
                rhs[c:d].addmm_(tile, rhs[a:b], alpha=-1.0)

            for i in range(j + 1, count):
                left = lower[i][j]
                for k in range(j + 1, i + 1):
                    lower[i][k].addmm_(
                        left, lower[k][j].T, alpha=-1.0
                    )

        for i in range(count - 1, -1, -1):
            a, b = bounds[i]
            for j in range(i + 1, count):
                c, d = bounds[j]
                rhs[a:b].addmm_(lower[j][i].T, rhs[c:d], alpha=-1.0)
                lower[j][i] = None
            rhs[a:b] = torch.linalg.solve_triangular(
                lower[i][i].T, rhs[a:b], upper=True
            )
            lower[i][i] = None
        return rhs.contiguous()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._setup()
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        n = len(y_train)
        self.nclasses = int(np.max(y_train)) + 1
        labels = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64), device=self.device
        )
        y = torch.eye(self.nclasses, device=self.device)[labels]
        self.prior = y.mean(0)
        mel = torch.empty((n, 100, 48), device=self.device, dtype=self.storage)
        pos = torch.empty((n, 100), device=self.device)
        for start in range(0, n, 256):
            end = min(start + 256, n)
            m, p = self.frontend.analyze(X_train[start:end])
            mel[start:end].copy_(m)
            pos[start:end].copy_(p)

        self.temporal = []
        for kind in range(3):
            model = TemporalKernelDiscriminant(
                self.frontend, kind, self.nclasses
            )
            model.fit(mel, pos, y, generator)
            self.temporal.append(model)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        self.fisher = FisherEncoding(self.frontend)
        self.fisher.fit(mel, pos, generator)
        self.spectral = SpectralPatchEncoding(self.frontend)
        self.spectral.fit(mel, pos, generator)

        dims = []
        for model in self.temporal:
            dims.extend(model.dims)
        dims.extend((self.fisher.dim, self.spectral.dim))
        self.weights = (0.195, 0.075, 0.165, 0.065,
                        0.185, 0.065, 0.155, 0.095)
        self.reference = [
            torch.empty((n, d), device=self.device, dtype=self.storage)
            for d in dims
        ]

        batch = 96 if self.device.type == "cuda" else 16
        for start in range(0, n, batch):
            end = min(start + batch, n)
            features = self._features(mel[start:end].float(), pos[start:end])
            for dest, source in zip(self.reference, features):
                dest[start:end].copy_(source)
            del features

        del mel, pos, labels
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.regularization = 0.075
        self.coef = self._solve(y - self.prior)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        results = []
        batch = self.predict_batch
        for start in range(0, n, batch):
            end = min(start + batch, n)
            count = end - start
            x = torch.as_tensor(X[start:end], device=self.device)
            if count < batch:
                padded = torch.zeros(
                    (batch, 16000), device=self.device, dtype=x.dtype
                )
                padded[:count].copy_(x)
                x = padded
            mel, pos = self.frontend.analyze(x)
            mel = mel.to(self.storage).float()
            features = self._features(mel, pos)
            kernel = self._kernel(features, self.reference)
            scores = kernel @ self.coef + self.prior
            results.append(scores[:count].argmax(1))
        return torch.cat(results).cpu().numpy()
