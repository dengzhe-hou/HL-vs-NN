import math
import numpy as np
import torch


def unit(x, dim=-1, eps=1e-8):
    return x / torch.linalg.vector_norm(x, dim=dim, keepdim=True).clamp_min(eps)


def dct_matrix(n, k, device):
    i = torch.arange(k, device=device, dtype=torch.float32)
    j = torch.arange(n, device=device, dtype=torch.float32)
    a = torch.cos((math.pi / n) * i[:, None] * (j[None, :] + 0.5))
    a *= math.sqrt(2.0 / n)
    a[0] *= math.sqrt(0.5)
    return a.contiguous()


def signed_power(x, exponent):
    return x.sign() * x.abs().clamp_min(1e-12).pow(exponent)


def gaussian_pool(n, k, device, width=0.85):
    x = torch.arange(n, device=device, dtype=torch.float32)
    c = torch.linspace(0, n - 1, k, device=device)
    s = width * (n - 1) / max(k - 1, 1)
    a = torch.exp(-0.5 * ((c[:, None] - x[None, :]) / s).square())
    return (a / a.sum(1, keepdim=True)).contiguous()


class AcousticAnalysis:
    def __init__(self, device):
        self.device = device
        self.window = torch.hann_window(400, device=device)
        edges = 700.0 * (
            torch.linspace(
                math.log1p(35.0 / 700.0),
                math.log1p(7900.0 / 700.0),
                66,
                device=device,
            ).exp() - 1.0
        )
        hz = torch.arange(257, device=device, dtype=torch.float32) * 31.25
        slopes = (hz[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        self.filters = (filters / filters.sum(1, keepdim=True).clamp_min(1e-6)).T.contiguous()
        self.times = torch.arange(100, device=device, dtype=torch.float32)
        self.freqs = edges[1:-1]
        self.views = (
            (1.0, 1.0, 1.30),
            (0.945, 0.94, 0.85),
            (1.055, 1.06, 0.85),
            (0.905, 1.055, 0.55),
            (1.100, 0.945, 0.55),
        )
        self.warps = []
        for f, speed, weight in self.views:
            h = self.freqs
            warped = torch.where(
                h < 4500.0,
                h * f,
                4500.0 * f + (h - 4500.0) * ((8000.0 - 4500.0 * f) / 3500.0),
            )
            grid = (
                (torch.log1p(warped / 700.0) - math.log1p(35.0 / 700.0))
                * (65.0 / (math.log1p(7900.0 / 700.0) - math.log1p(35.0 / 700.0)))
                - 1.0
            ).clamp(0, 63)
            left = grid.floor().long()
            right = (left + 1).clamp_max(63)
            frac = grid - left
            transform = torch.zeros(64, 64, device=device)
            cols = torch.arange(64, device=device)
            transform[left, cols] = 1.0 - frac
            transform[right, cols] += frac
            self.warps.append((transform, speed, weight))

    def analyze(self, X):
        x = torch.as_tensor(X, device=self.device, dtype=torch.float32) / 32768.0
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), dim=1)
        s = torch.stft(
            x,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = s[:, :, :100].abs().square().transpose(1, 2).contiguous()
        p = power @ self.filters
        peak = p.amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        p = p / peak
        e = (p + 2.0e-6).log()
        ordered = e.sort(dim=1).values
        low = ordered[:, 14:15]
        high = ordered[:, 94:95]
        dynamic = (high - low).clamp_min(1.0)
        relative = ((e - low - 0.24 * dynamic) / (0.65 * dynamic + 0.65)).clamp(0, 1)
        absolute = ((e + 9.5) / 7.0).clamp(0, 1)
        activity = (relative * (0.25 + 0.75 * absolute)).mean(2)
        energy = ((p.mean(2) + 1e-7).log() + 11.0).clamp_min(0)
        energy = energy / energy.amax(1, keepdim=True).clamp_min(0.5)
        activity = 0.72 * activity + 0.28 * energy.square()
        activity = (
            torch.cat((activity[:, :1].expand(-1, 3), activity,
                       activity[:, -1:].expand(-1, 3)), 1)
            .unfold(1, 7, 1).mean(-1)
        )
        floor = activity.sort(dim=1).values[:, 12:13]
        activity = (activity - 0.80 * floor).clamp_min(0)
        activity = activity / activity.amax(1, keepdim=True).clamp_min(0.025)
        mass = activity.pow(1.25) + 0.018
        mass = mass / mass.sum(1, keepdim=True)
        center = (mass * self.times).sum(1, keepdim=True)
        spread = (mass * (self.times - center).square()).sum(1, keepdim=True).sqrt()
        spread = spread.clamp(8.0, 26.0)
        cdf = mass.cumsum(1) - 0.5 * mass
        pos = (
            0.48 * (cdf - 0.5)
            + 0.52 * (self.times - center) / (3.65 * spread)
        )
        pos = pos.clamp(-0.85, 0.85)
        confidence = 0.055 + 0.945 * activity.sqrt()

        clean = torch.log1p(p / (low.exp() * 1.35 + 8.0e-6))
        clean = clean - clean.mean(1, keepdim=True)
        cmn = e - e.mean(1, keepdim=True)
        spectrum = 0.64 * cmn + 0.36 * clean

        local = e - 0.42 * low - 0.20 * e.mean(1, keepdim=True)
        local = local - local.mean((1, 2), keepdim=True)
        local = 0.72 * local + 0.28 * clean

        return spectrum, local, pos, confidence, center

    def warp(self, data, index):
        spectrum, local, pos, confidence, center = data
        transform, speed, weight = self.warps[index]
        if index == 0:
            return spectrum, local, pos, confidence, weight

        grid = (center + (self.times - center) * speed).clamp(0, 99)
        left = grid.floor().long()
        right = (left + 1).clamp_max(99)
        frac = grid - left
        left3 = left[:, :, None].expand(-1, -1, 64)
        right3 = right[:, :, None].expand(-1, -1, 64)

        def interpolate(x):
            a = x.gather(1, left3)
            b = x.gather(1, right3)
            return torch.lerp(a, b, frac[:, :, None]) @ transform

        def interpolate_scalar(x):
            return torch.lerp(x.gather(1, left), x.gather(1, right), frac)

        return (
            interpolate(spectrum),
            interpolate(local),
            interpolate_scalar(pos),
            interpolate_scalar(confidence),
            weight,
        )


class PatchDescriptors:
    def __init__(self, device, time_width, freq_width, nt, nf, step, kind):
        self.device = device
        self.time_width = time_width
        self.freq_width = freq_width
        self.nt = nt
        self.nf = nf
        self.step = step
        self.kind = kind
        self.time_dct = dct_matrix(time_width, nt, device)
        self.freq_dct = dct_matrix(freq_width, nf, device)
        self.freq_count = 1 + (64 - freq_width) // step
        self.time_count = 50
        self.raw_dim = nt * nf
        t = torch.arange(nt, device=device, dtype=torch.float32)
        f = torch.arange(nf, device=device, dtype=torch.float32)
        if kind == "local":
            weights = (
                (1.0 + 0.080 * t[:, None].square())
                * (1.0 + 0.055 * f[None, :].square())
            ).pow(-0.23)
            weights[0, 0] = 0.17
        else:
            weights = (
                (1.0 + 0.090 * t[:, None].square())
                * (1.0 + 0.012 * f[None, :].square())
            ).pow(-0.20)
            weights[:, 0] *= 0.75
        self.weights = weights.flatten()

    def extract(self, spectrum, local):
        x = local if self.kind == "local" else spectrum
        radius = self.time_width // 2
        x = torch.cat((
            x[:, :1].expand(-1, radius, -1),
            x,
            x[:, -1:].expand(-1, radius, -1),
        ), dim=1)
        b = len(x)
        x = x.unfold(1, self.time_width, 2)
        x = x.reshape(-1, self.time_width) @ self.time_dct.T
        x = x.reshape(b, 50, 64, self.nt).transpose(2, 3)
        x = x.unfold(3, self.freq_width, self.step)
        x = x.permute(0, 1, 3, 2, 4).contiguous()
        x = x.view(-1, self.freq_width) @ self.freq_dct.T
        x = x.view(b, 50, self.freq_count, self.raw_dim)
        x = x * self.weights
        norm = x.square().mean(-1, keepdim=True)
        return x / (norm + 0.45).sqrt()

    def fit_projection(self, x, dim, whitening):
        self.mean = x.mean(0)
        centered = x - self.mean
        self.scale = centered.square().mean(0).add(0.025).sqrt()
        centered = centered / self.scale
        covariance = centered.T @ centered / len(centered)
        values, vectors = torch.linalg.eigh(covariance.double())
        values = values[-dim:].float().clamp_min(0.025)
        vectors = vectors[:, -dim:].float()
        self.projection = (vectors / values.pow(0.5 * whitening)).contiguous()
        z = centered @ self.projection
        self.output_scale = z.square().mean().sqrt().clamp_min(1e-5)
        return z / self.output_scale

    def transform(self, x):
        return (((x - self.mean) / self.scale) @ self.projection) / self.output_scale


class FisherPatches:
    def __init__(self, device, descriptor, k, dim, time_bins, freq_bins,
                 second=0, width=0.86, whitening=0.86):
        self.device = device
        self.descriptor = descriptor
        self.k = k
        self.dim = dim
        self.time_bins = time_bins
        self.freq_bins = freq_bins
        self.second = second
        self.width = width
        self.whitening = whitening
        self.channels = k * (dim + second + 1)
        self.size = self.channels * time_bins * freq_bins
        self.centers = torch.linspace(-0.47, 0.47, time_bins, device=device)
        if freq_bins > 1:
            self.frequency_pool = gaussian_pool(
                descriptor.freq_count, freq_bins, device, 0.78
            )
        else:
            self.frequency_pool = None

    def fit(self, samples, rng):
        z = self.descriptor.fit_projection(samples, self.dim, self.whitening)
        z = z.clamp(-6, 6).contiguous()
        n = len(z)
        idx = torch.as_tensor(rng.choice(n, self.k, replace=False), device=self.device)
        mu = z[idx].clone()
        for iteration in range(16):
            counts = z.new_zeros(self.k)
            sums = z.new_zeros(self.k, self.dim)
            for start in range(0, n, 32768):
                a = z[start:start + 32768]
                dist = a @ mu.T - 0.5 * mu.square().sum(1)
                assignment = dist.argmax(1)
                p = (assignment[:, None] == torch.arange(self.k, device=self.device)).float()
                counts += p.sum(0)
                sums.addmm_(p.T, a)
            new_mu = sums / counts[:, None].clamp_min(1)
            mu = torch.where((counts > 2)[:, None], new_mu, mu)

        self.mu = mu
        self.var = torch.ones_like(mu)
        self.pi = z.new_full((self.k,), 1.0 / self.k)
        for iteration in range(19):
            counts = z.new_zeros(self.k)
            sums = z.new_zeros(self.k, self.dim)
            squares = z.new_zeros(self.k, self.dim)
            self.prepare()
            for start in range(0, n, 32768):
                a = z[start:start + 32768]
                p = self.posterior(a)
                counts += p.sum(0)
                sums.addmm_(p.T, a)
                squares.addmm_(p.T, a.square())
            counts = counts.clamp_min(1.0)
            self.pi = (counts + 2.0) / (counts.sum() + 2.0 * self.k)
            self.mu = sums / counts[:, None]
            variance = squares / counts[:, None] - self.mu.square()
            self.var = (0.985 * variance + 0.015).clamp_min(0.045)
        self.prepare()
        self.inv_sigma = self.var.rsqrt()
        self.mix_scale = (self.pi * self.k).clamp_min(0.12).pow(-0.32)

    def prepare(self):
        inv = self.var.reciprocal()
        self.linear = (self.mu * inv).T.contiguous()
        self.quadratic = (-0.5 * inv).T.contiguous()
        self.offset = self.pi.log() - 0.5 * (
            self.mu.square() * inv + self.var.log()
        ).sum(1)

    def posterior(self, z):
        scores = z @ self.linear
        scores.addmm_(z.square(), self.quadratic)
        scores += self.offset
        return scores.softmax(1)

    def temporal_pool(self, pos, confidence):
        pos = pos[:, ::2]
        confidence = confidence[:, ::2]
        sigma = self.width * 0.94 / (self.time_bins - 1)
        a = torch.exp(
            -0.5 * ((pos[:, None, :] - self.centers[None, :, None]) / sigma).square()
        )
        a = a * confidence[:, None, :]
        return a / (a.sum(-1, keepdim=True) + 0.35)

    def encode(self, spectrum, local, pos, confidence):
        b = len(spectrum)
        raw = self.descriptor.extract(spectrum, local)
        z = self.descriptor.transform(raw).clamp(-6, 6)
        f = self.descriptor.freq_count
        z = z.reshape(-1, self.dim)
        p = self.posterior(z)
        residual = (z[:, None, :] - self.mu[None, :, :]) * self.inv_sigma
        weighted = p * self.mix_scale
        parts = [
            residual * weighted[:, :, None],
            (0.65 * weighted)[:, :, None],
        ]
        if self.second:
            parts.append(
                (residual[:, :, -self.second:].square() - 1.0)
                * (0.48 * weighted[:, :, None])
            )
        stats = torch.cat(parts, dim=2).reshape(b, 50, f * self.channels)
        pool = self.temporal_pool(pos, confidence)
        pooled = torch.bmm(pool, stats)
        if self.frequency_pool is not None:
            pooled = pooled.view(b * self.time_bins, f, self.channels)
            pooled = torch.matmul(self.frequency_pool, pooled)
        pooled = pooled.reshape(b, self.time_bins * self.freq_bins, self.channels)
        pooled = signed_power(pooled, 0.47)
        pooled = unit(pooled)
        return pooled.reshape(b, self.size)


class LandmarkPatches:
    def __init__(self, device, descriptor, landmarks=3584, dim=96, time_bins=9):
        self.device = device
        self.descriptor = descriptor
        self.k = landmarks
        self.dim = dim
        self.time_bins = time_bins
        self.size = landmarks * time_bins
        self.channels = landmarks
        self.centers = torch.linspace(-0.48, 0.48, time_bins, device=device)

    def kernel(self, z):
        similarity = (z @ self.landmarks.T).clamp(-1, 1)
        return (
            0.70 * torch.exp(4.6 * (similarity - 1.0))
            + 0.30 * torch.exp(1.65 * (similarity - 1.0))
        )

    def fit(self, samples, rng):
        z = self.descriptor.fit_projection(samples, self.dim, 0.56)
        z = unit(z.clamp(-6, 6))
        n = len(z)
        indices = torch.as_tensor(
            rng.choice(n, self.k, replace=False), device=self.device
        )
        centers = z[indices].clone()
        for iteration in range(9):
            sums = torch.zeros_like(centers)
            counts = z.new_zeros(self.k)
            for start in range(0, n, 8192):
                a = z[start:start + 8192]
                assignment = (a @ centers.T).argmax(1)
                sums.index_add_(0, assignment, a)
                counts.index_add_(0, assignment, torch.ones_like(assignment, dtype=z.dtype))
            centers = torch.where(
                (counts > 1)[:, None],
                unit(sums),
                centers,
            )
        self.landmarks = centers.contiguous()
        gram = self.kernel(centers)
        gram = 0.5 * (gram + gram.T)
        gram.diagonal().add_(0.035)
        values, vectors = torch.linalg.eigh(gram.double())
        transform = (vectors * values.clamp_min(0.01).rsqrt()) @ vectors.T
        self.transform = transform.float().contiguous()
        mean = torch.zeros(self.k, device=self.device)
        for start in range(0, n, 8192):
            mean += self.kernel(z[start:start + 8192]).sum(0)
        self.kernel_mean = mean / n

    def encode(self, spectrum, local, pos, confidence):
        b = len(spectrum)
        raw = self.descriptor.extract(spectrum, local)
        z = self.descriptor.transform(raw).reshape(-1, self.dim)
        z = unit(z.clamp(-6, 6))
        k = self.kernel(z).view(b, 50, self.k)
        k = k - 0.72 * self.kernel_mean
        positions = pos[:, ::2]
        c = confidence[:, ::2]
        sigma = 0.88 * 0.96 / (self.time_bins - 1)
        a = torch.exp(
            -0.5 * ((positions[:, None, :] - self.centers[None, :, None]) / sigma).square()
        )
        a = a * c[:, None, :]
        a = a / (a.sum(-1, keepdim=True) + 0.35)
        pooled = torch.bmm(a, k)
        pooled = pooled.reshape(-1, self.k) @ self.transform
        pooled = signed_power(pooled, 0.69)
        pooled = unit(pooled)
        return pooled.reshape(b, self.size)


class Classifier:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.block = 3072
        self.predict_batch = 32

    def make_models(self):
        d = self.device
        short_local = PatchDescriptors(d, 15, 16, 6, 7, 4, "local")
        long_local = PatchDescriptors(d, 31, 24, 7, 8, 4, "local")
        cepstral = PatchDescriptors(d, 13, 64, 5, 20, 64, "global")
        trajectory = PatchDescriptors(d, 29, 64, 7, 22, 64, "global")
        self.models = [
            FisherPatches(d, short_local, 48, 24, 8, 7, width=0.84, whitening=0.82),
            FisherPatches(d, long_local, 40, 32, 7, 6, width=0.82, whitening=0.84),
            FisherPatches(d, cepstral, 72, 40, 9, 1, second=16,
                          width=0.91, whitening=0.87),
            LandmarkPatches(d, trajectory, 3584, 96, 9),
        ]
        self.view_weights = (0.31, 0.27, 0.23, 0.19)

    def learn_models(self, X, rng):
        subset = rng.choice(len(X), min(6144, len(X)), replace=False)
        samples = [[] for _ in self.models]
        for start in range(0, len(subset), 96):
            indices = subset[start:start + 96]
            data = self.analysis.analyze(X[indices])
            spectrum, local, pos, confidence, _ = self.analysis.warp(data, 0)
            b = len(indices)
            for j, model in enumerate(self.models):
                desc = model.descriptor
                x = desc.extract(spectrum, local)
                count = 36 if desc.freq_count > 1 else 32
                if j == 3:
                    count = 24
                t = rng.integers(0, 50, size=(b, count))
                f = rng.integers(0, desc.freq_count, size=(b, count))
                rows = torch.arange(b, device=self.device)[:, None]
                t = torch.as_tensor(t, device=self.device)
                f = torch.as_tensor(f, device=self.device)
                selected = x[rows, t, f]
                samples[j].append(selected.reshape(-1, desc.raw_dim))
        for j, model in enumerate(self.models):
            x = torch.cat(samples[j], 0)
            samples[j].clear()
            model.fit(x, rng)
            del x

    def encode_batch(self, X):
        data = self.analysis.analyze(X)
        accumulated = [None] * len(self.models)
        for view in range(len(self.analysis.warps)):
            spectrum, local, pos, confidence, weight = self.analysis.warp(data, view)
            for j, model in enumerate(self.models):
                feature = model.encode(spectrum, local, pos, confidence)
                if accumulated[j] is None:
                    accumulated[j] = feature.mul_(weight)
                else:
                    accumulated[j].add_(feature, alpha=weight)
                del feature
        result = []
        for model, feature in zip(self.models, accumulated):
            feature = feature.view(len(X), -1, model.channels)
            feature = unit(feature).flatten(1)
            scale = 15.5 * math.sqrt(model.channels)
            q = (feature * scale).round_().clamp_(-127, 127).to(torch.int8)
            inv = q.float().square().sum(1).clamp_min_(1).rsqrt_()
            result.append((q, inv))
        return result

    def store_features(self, X, order):
        n = len(order)
        self.features = [
            torch.empty((n, model.size), dtype=torch.int8, device=self.device)
            for model in self.models
        ]
        self.norms = [
            torch.empty(n, dtype=torch.float32, device=self.device)
            for _ in self.models
        ]
        batch = 96
        for start in range(0, n, batch):
            indices = order[start:start + batch]
            encoded = self.encode_batch(X[indices])
            end = start + len(indices)
            for j, (q, inv) in enumerate(encoded):
                self.features[j][start:end].copy_(q)
                self.norms[j][start:end].copy_(inv)
            del encoded

    def dot_quantized(self, a, b):
        if self.device == "cuda":
            return torch.mm(a.half(), b.half().T, out_dtype=torch.float32)
        return a.float() @ b.float().T

    def kernel_block(self, left, right):
        combined = None
        separate = None
        for j, weight in enumerate(self.view_weights):
            a, ai = left[j]
            b, bi = right[j]
            similarity = self.dot_quantized(a, b)
            similarity.mul_(ai[:, None])
            similarity.mul_(bi[None, :])
            similarity.clamp_(-1.0, 1.0)
            if combined is None:
                combined = similarity * weight
                separate = similarity.square().mul_(weight)
            else:
                combined.add_(similarity, alpha=weight)
                separate.addcmul_(similarity, similarity, value=weight)
            del similarity
        square = combined.square()
        result = combined.mul_(0.32)
        result.add_(square, alpha=0.34)
        result.add_(separate, alpha=0.14)
        result.addcmul_(square, square, value=0.20)
        return result

    def stored_block(self, start, end):
        return [
            (q[start:end], inv[start:end])
            for q, inv in zip(self.features, self.norms)
        ]

    def build_gram(self, n):
        block = self.block
        starts = list(range(0, n, block))
        lengths = [min(block, n - i) for i in starts]
        total = sum((n - i) * m for i, m in zip(starts, lengths))
        storage = torch.empty(total, device=self.device, dtype=torch.float32)
        panels = []
        offset = 0
        for i, m in zip(starts, lengths):
            count = (n - i) * m
            panels.append(storage[offset:offset + count].view(n - i, m))
            offset += count
        for column, (start, width) in enumerate(zip(starts, lengths)):
            target = panels[column]
            right = self.stored_block(start, start + width)
            for row in range(column, len(starts)):
                i = starts[row]
                m = lengths[row]
                left = self.stored_block(i, i + m)
                k = self.kernel_block(left, right)
                target[i - start:i - start + m].copy_(k)
                del k
            diagonal = target[:width]
            diagonal.diagonal().fill_(1.0 + 0.075)
        return panels, starts, lengths

    def solve_gram(self, panels, starts, lengths, rhs):
        n = len(rhs)
        for j, (start, width) in enumerate(zip(starts, lengths)):
            panel = panels[j]
            diagonal = panel[:width]
            factor, info = torch.linalg.cholesky_ex(diagonal, upper=False)
            if int(info.item()) != 0:
                raise RuntimeError("Kernel Cholesky factorization failed")
            diagonal.copy_(factor)
            y = torch.linalg.solve_triangular(
                factor, rhs[start:start + width], upper=False
            )
            rhs[start:start + width].copy_(y)
            if start + width < n:
                tail = panel[width:]
                solved = torch.linalg.solve_triangular(
                    factor, tail.T, upper=False
                )
                tail.copy_(solved.T)
                del solved
                rhs[start + width:].addmm_(tail, y, alpha=-1.0)
                for k in range(j + 1, len(starts)):
                    i = starts[k] - start
                    m = lengths[k]
                    panels[k].addmm_(
                        panel[i:], panel[i:i + m].T, alpha=-1.0
                    )
            del factor, y

        for j in range(len(starts) - 1, -1, -1):
            start = starts[j]
            width = lengths[j]
            panel = panels[j]
            target = rhs[start:start + width]
            if start + width < n:
                target.addmm_(panel[width:].T, rhs[start + width:], alpha=-1.0)
            solution = torch.linalg.solve_triangular(
                panel[:width].T, target, upper=True
            )
            target.copy_(solution)
        return rhs

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        rng = np.random.default_rng(seed)
        self.analysis = AcousticAnalysis(self.device)
        self.make_models()
        self.learn_models(X_train, rng)
        if self.device == "cuda":
            torch.cuda.empty_cache()
        n = len(y_train)
        order = rng.permutation(n)
        self.store_features(X_train, order)
        if self.device == "cuda":
            torch.cuda.empty_cache()
        labels = torch.as_tensor(
            np.asarray(y_train)[order], device=self.device, dtype=torch.long
        )
        self.classes = int(np.max(y_train)) + 1
        rhs = torch.eye(self.classes, device=self.device)[labels]
        self.prior = rhs.mean(0)
        rhs -= self.prior
        panels, starts, lengths = self.build_gram(n)
        self.coef = self.solve_gram(panels, starts, lengths, rhs).contiguous()
        self.n_train = n
        del panels, starts, lengths
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        batch = self.predict_batch
        result = []
        for start in range(0, n, batch):
            count = min(batch, n - start)
            x = torch.zeros((batch, 16000), device=self.device, dtype=torch.int16)
            x[:count].copy_(torch.as_tensor(
                X[start:start + count], device=self.device, dtype=torch.int16
            ))
            encoded = self.encode_batch(x)
            scores = self.prior[None, :].expand(batch, -1).clone()
            for i in range(0, self.n_train, self.block):
                end = min(i + self.block, self.n_train)
                k = self.kernel_block(encoded, self.stored_block(i, end))
                scores.addmm_(k, self.coef[i:end])
            result.append(scores[:count].argmax(1))
        return torch.cat(result).cpu().numpy().astype(np.int64, copy=False)
