import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x / x.square().sum(dim=dim, keepdim=True).clamp_min(1e-20).sqrt()


def _dct(n, k, device):
    i = torch.arange(k, device=device, dtype=torch.float32)
    j = torch.arange(n, device=device, dtype=torch.float32)
    a = torch.cos((math.pi / n) * i[:, None] * (j[None, :] + 0.5))
    a *= math.sqrt(2.0 / n)
    a[0] *= math.sqrt(0.5)
    return a


def _delta(x):
    a = torch.cat((x[:, :1].expand(-1, 2, -1), x,
                   x[:, -1:].expand(-1, 2, -1)), dim=1)
    return (2.0 * (a[:, 4:] - a[:, :-4]) +
            a[:, 3:-1] - a[:, 1:-3]) * 0.1


def _shift_stack(x, offsets):
    t = torch.arange(x.shape[1], device=x.device)
    indices = (t[:, None] + offsets[None, :]).clamp(0, x.shape[1] - 1)
    return x[:, indices].flatten(2)


def _power(x, exponent=0.5):
    return x.sign() * x.abs().clamp_min(1e-15).pow(exponent)


class _Projection:
    def __init__(self, dimension, whitening):
        self.dimension = dimension
        self.whitening = whitening

    def fit(self, samples):
        d = samples[0].shape[-1]
        device = samples[0].device
        total = torch.zeros(d, device=device, dtype=torch.float64)
        gram = torch.zeros((d, d), device=device, dtype=torch.float32)
        n = 0
        for x in samples:
            a = x.float().reshape(-1, d)
            total.add_(a.sum(0, dtype=torch.float64))
            gram.addmm_(a.T, a)
            n += len(a)
        self.mean = (total / n).float()
        gram.div_(n)
        gram.add_(torch.outer(self.mean, self.mean), alpha=-1.0)
        gram = (gram + gram.T) * 0.5
        values, vectors = torch.linalg.eigh(gram)
        values = values[-self.dimension:]
        floor = values[-1].clamp_min(1e-8) * 0.001
        scale = values.clamp_min(floor).pow(-0.5 * self.whitening)
        self.matrix = (vectors[:, -self.dimension:] * scale[None, :]).contiguous()
        self.bias = -(self.mean @ self.matrix)

    def transform(self, x):
        return x @ self.matrix + self.bias


class _Fisher:
    def __init__(self, mixtures, dimension, bins, second, temperature,
                 power=0.5):
        self.k = mixtures
        self.d = dimension
        self.bins = bins
        self.second = second
        self.temperature = temperature
        self.power = power
        self.size = mixtures * dimension * bins * (2 if second else 1)

    def _prepare(self):
        self.prec = self.var.reciprocal()
        self.linear = (self.mu * self.prec).T.contiguous()
        self.quadratic = (-0.5 * self.prec).T.contiguous()
        self.offset = self.pi.log() - 0.5 * (
            self.mu.square() * self.prec + self.var.log()
        ).sum(1)
        self.first_scale = (self.var * self.pi[:, None]).rsqrt()
        self.second_scale = (2.0 * self.pi[:, None]).rsqrt()

    def posterior(self, z, temperature):
        scores = z @ self.linear
        scores.add_(z.square() @ self.quadratic)
        scores.add_(self.offset)
        return (scores / temperature).softmax(-1)

    def project(self, x):
        return (x - self.mean) @ self.proj

    def fit(self, x, generator):
        self.mean = x.mean(0)
        x = x - self.mean
        std = x.square().mean(0).sqrt().clamp_min(1e-4)
        x = x / std
        cov = (x.T @ x) / x.shape[0]
        values, vectors = torch.linalg.eigh((cov + cov.T) * 0.5)
        values = values[-self.d:].clamp_min(0.025)
        basis = vectors[:, -self.d:] / values.sqrt()[None, :]
        self.proj = (basis / std[:, None]).contiguous()
        z = (x @ basis).contiguous()
        del x, cov, vectors, basis
        n = z.shape[0]
        if n >= self.k:
            initial = torch.randperm(
                n, generator=generator, device=z.device
            )[:self.k]
        else:
            initial = torch.randint(
                n, (self.k,), device=z.device, generator=generator
            )
        self.mu = z[initial].clone()
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((self.k,), 1.0 / self.k)

        for iteration in range(32):
            self._prepare()
            count = z.new_zeros(self.k)
            total = torch.zeros_like(self.mu)
            total2 = torch.zeros_like(self.mu)
            temperature = 1.25 if iteration < 4 else 1.0
            for start in range(0, n, 65536):
                a = z[start:start + 65536]
                p = self.posterior(a, temperature)
                count.add_(p.sum(0))
                total.addmm_(p.T, a)
                total2.addmm_(p.T, a.square())
            safe = count.clamp_min(1.0)[:, None]
            mu = total / safe
            var = (total2 / safe - mu.square()).clamp_min(0.055)
            dead = count < min(8.0, n / (self.k * 8.0))
            replacement = torch.randint(
                n, (self.k,), device=z.device, generator=generator
            )
            self.mu = torch.where(dead[:, None], z[replacement], mu)
            self.var = torch.where(dead[:, None], torch.ones_like(var), var)
            count = count.clamp_min(2.0)
            self.pi = count / count.sum()

        self._prepare()

    def _normalize(self, fv):
        fv = _power(fv, self.power)
        magnitude = fv.square().sum(-1, keepdim=True).clamp_min(1e-9)
        fv = fv * magnitude.pow(-0.125)
        return _unit(fv.flatten(2))

    def encode_projected(self, z, p, weights):
        b, t = z.shape[:2]
        weighted = p[:, None] * weights[:, :, :, None]
        weighted = weighted.transpose(2, 3).reshape(b, self.bins * self.k, t)
        n = weighted.sum(-1).reshape(b, self.bins, self.k, 1)
        s = torch.bmm(weighted, z).reshape(b, self.bins, self.k, self.d)
        first = (s - n * self.mu) * self.first_scale
        if self.second:
            s2 = torch.bmm(weighted, z.square()).reshape(
                b, self.bins, self.k, self.d
            )
            second = (
                (s2 - 2.0 * s * self.mu + n * self.mu.square())
                * self.prec - n
            ) * self.second_scale
            fv = torch.cat((first, second), dim=-1)
        else:
            fv = first
        return _unit(self._normalize(fv).flatten(1))

    def encode(self, x, weights):
        z = self.project(x)
        p = self.posterior(z, self.temperature)
        return self.encode_projected(z, p, weights)

    def encode_patches_projected(self, z, p, temporal, frequency):
        b, f, t, _ = z.shape
        nt = temporal.shape[1]
        nf = frequency.shape[0]
        w = p[:, :, None, :, :] * temporal[:, None, :, :, None]
        w = w.transpose(-1, -2).reshape(b * f, nt * self.k, t)
        n = w.sum(-1).reshape(b, f, nt, self.k, 1)
        s = torch.bmm(w, z.reshape(b * f, t, self.d))
        s = s.reshape(b, f, nt, self.k, self.d)
        residual = (s - n * self.mu) * self.first_scale
        pooled = frequency @ residual.reshape(b, f, -1)
        pooled = pooled.reshape(b, nf * nt, self.k, self.d)
        return _unit(self._normalize(pooled).flatten(1))


class Classifier:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        self.dct = _dct(64, 32, d)
        hz = torch.arange(257, device=d, dtype=torch.float32) * 31.25
        edges = 700.0 * (
            torch.linspace(
                math.log1p(35.0 / 700.0),
                math.log1p(7150.0 / 700.0),
                66, device=d
            ).exp() - 1.0
        )
        factors = torch.tensor(
            [0.910, 0.955, 1.0, 1.047, 1.098],
            device=d, dtype=torch.float32
        )
        edges = edges[None, :] * factors[:, None]
        slopes = (
            (hz[None, None, :] - edges[:, :-1, None])
            / edges.diff(dim=1)[:, :, None]
        )
        filters = torch.minimum(
            slopes[:, :-1], 1.0 - slopes[:, 1:]
        ).clamp_min(0)
        self.filters = filters.reshape(-1, 257).T.contiguous()
        self.nwarp = len(factors)
        self.warp_weight = torch.tensor(
            [0.135, 0.215, 0.30, 0.215, 0.135],
            device=d, dtype=torch.float32
        )
        self.time = (torch.arange(100, device=d, dtype=torch.float32) + 0.5) / 100
        self.offset_b = torch.tensor([-6, -2, 0, 2, 6], device=d)
        self.offset_d = torch.tensor(
            [-15, -10, -6, -3, 0, 3, 6, 10, 15], device=d
        )
        self.mod_dct = _dct(9, 6, d)
        self.patch_f = _dct(16, 8, d)
        self.patch_t = _dct(13, 6, d)
        self.patch_basis = (
            self.patch_f[:, None, :, None] * self.patch_t[None, :, None, :]
        ).reshape(48, 208)[1:].T.contiguous()
        pf = (torch.arange(13, device=d, dtype=torch.float32) * 4 + 7.5) / 63
        fc = torch.linspace(0.10, 0.90, 4, device=d)
        self.freq_weights = (
            -0.5 * ((pf[None, :] - fc[:, None]) / 0.165).square()
        ).exp()
        self.freq_weights /= self.freq_weights.sum(1, keepdim=True)
        self.centers = {
            4: torch.linspace(0.095, 0.905, 4, device=d),
            5: torch.linspace(0.065, 0.935, 5, device=d)
        }

        t = torch.arange(100, device=d, dtype=torch.float32)
        dist = t[::2, None] - t[None, :]
        self.frame_pool = (-0.5 * (dist / 3.2).square()).exp()
        self.frame_pool /= self.frame_pool.sum(1, keepdim=True)

        t = torch.arange(50, device=d, dtype=torch.float32)
        dist = t[:, None] - t[None, :]
        self.patch_pool = (-0.5 * (dist / 1.05).square()).exp()
        self.patch_pool /= self.patch_pool.sum(1, keepdim=True)

        self.encoders = [
            _Fisher(128, 40, 5, True, 1.35),
            _Fisher(96, 48, 4, True, 1.45),
            _Fisher(64, 24, 20, False, 1.35),
            _Fisher(64, 40, 4, True, 1.45),
            _Fisher(96, 48, 4, True, 1.55, 0.48),
            _Fisher(96, 48, 4, True, 1.55, 0.48)
        ]
        self.frame_projection = _Projection(96, 0.72)
        self.patch_projection = _Projection(56, 0.70)
        self.frame_residual_dim = 16
        self.patch_residual_dim = 12

    def _spectra(self, x):
        a = torch.as_tensor(x, device=self.device).float() * (1.0 / 32768.0)
        a = a - a.mean(1, keepdim=True)
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), 1)
        stft = torch.stft(
            a, n_fft=512, hop_length=160, win_length=400,
            window=self.window, center=True, pad_mode="constant",
            return_complex=True
        )
        power = stft[:, :, :100].abs().square().transpose(1, 2)
        mel = power @ self.filters
        mel = mel.reshape(len(x), 100, self.nwarp, 64).transpose(1, 2)
        return mel.contiguous()

    def _frontend(self, mel):
        e = mel.sum(-1)
        ordered = e.sort(1).values
        noise = ordered[:, 12:13]
        peak = ordered[:, 95:96].clamp_min(1e-12)
        relative = (e / peak).clamp(0.0, 3.0)
        snr = (e - noise * 0.85).clamp_min(0) / (
            e + noise * 1.5 + peak * 0.002
        )
        activity = 0.012 + relative.pow(0.30) * (0.18 + 0.82 * snr)
        activity = activity / activity.sum(1, keepdim=True).clamp_min(1e-8)

        cdf = activity.cumsum(1) - 0.5 * activity
        begin = (cdf < 0.06).sum(1, keepdim=True).float() * 0.01
        end = (cdf < 0.94).sum(1, keepdim=True).float() * 0.01
        midpoint = 0.5 * (begin + end)
        duration = (end - begin).clamp_min(0.25)
        linear = 0.5 + 0.88 * (self.time[None, :] - midpoint) / duration
        position = (
            0.53 * linear.clamp(-0.15, 1.15)
            + 0.39 * cdf
            + 0.08 * self.time[None, :]
        )

        floor = peak[:, :, None] * (1.2e-5 / 64.0) + 1e-14
        background = mel.kthvalue(15, dim=1, keepdim=True).values
        logmel = torch.log(mel + floor + 0.15 * background)
        cm = (activity[:, :, None] * logmel).sum(1, keepdim=True)
        mean = logmel.mean(1, keepdim=True)
        normalized = logmel - (0.72 * cm + 0.28 * mean)
        cep = normalized @ self.dct.T

        smooth = torch.cat((
            mel[:, :1].expand(-1, 8, -1),
            mel,
            mel[:, -1:].expand(-1, 8, -1)
        ), 1)
        cumulative = torch.cat((
            torch.zeros_like(smooth[:, :1]), smooth.cumsum(1)
        ), 1)
        local = ((cumulative[:, 17:] - cumulative[:, :-17]) / 17.0).clamp_min(0)
        compressed = torch.log1p(
            3.0 * mel / (0.65 * local + 0.35 * background + floor * 6.0)
        )
        compressed = compressed - (
            compressed * activity[:, :, None]
        ).sum(1, keepdim=True)
        return cep, normalized, compressed, activity, position

    def _descriptors(self, front, index):
        cep, normalized, compressed, activity, position = front
        if index == 0:
            a = cep[:, :, :26]
            dx = _delta(a)
            return torch.cat((a, dx, _delta(dx)), -1)
        if index == 1:
            return _shift_stack(cep[:, :, :22], self.offset_b)
        if index == 2:
            x = normalized.transpose(1, 2)
            x = torch.cat((
                x[:, :, :1].expand(-1, -1, 6),
                x,
                x[:, :, -1:].expand(-1, -1, 6)
            ), dim=2)
            patches = x.unfold(1, 16, 4).unfold(2, 13, 2)
            coefficients = patches.contiguous().flatten(3) @ self.patch_basis
            contrast = coefficients.square().mean(-1, keepdim=True)
            return coefficients / (contrast + 0.35).sqrt()
        a = compressed @ self.dct[:20].T
        a = 0.60 * a + 0.40 * cep[:, :, :20]
        stack = _shift_stack(a, self.offset_d).reshape(
            a.shape[0], a.shape[1], 9, 20
        )
        return (self.mod_dct @ stack).flatten(2)

    def _temporal(self, activity, position, count, patch=False):
        if patch:
            activity = activity[:, ::2]
            position = position[:, ::2]
        width = 0.181 if count == 5 else 0.215
        distance = position[:, None, :] - self.centers[count][None, :, None]
        w = (-0.5 * (distance / width).square()).exp()
        w = w * activity[:, None, :].pow(0.80)
        return w / w.sum(-1, keepdim=True).clamp_min(1e-8)

    def _frame_codes(self, z, p):
        encoder = self.encoders[0]
        r = self.frame_residual_dim
        b, t = z.shape[:2]
        a = z[:, :, -r:]
        mu = encoder.mu[:, -r:]
        scale = encoder.var[:, -r:].rsqrt()
        residual = (a[:, :, None, :] - mu) * scale
        residual = residual * p[:, :, :, None]
        occupancy = 2.4 * p[:, :, :, None]
        codes = torch.cat((occupancy, residual), dim=-1).reshape(b, t, -1)
        codes = self.frame_pool @ codes
        return _unit(_power(codes, 0.55))

    def _patch_codes(self, z, p):
        encoder = self.encoders[2]
        b, f, t, _ = z.shape
        r = self.patch_residual_dim
        mu = encoder.mu[:, -r:]
        scale = encoder.var[:, -r:].rsqrt()
        pieces = []
        for start in range(0, t, 10):
            a = z[:, :, start:start + 10, -r:]
            q = p[:, :, start:start + 10]
            residual = (a[:, :, :, None, :] - mu) * scale
            residual.mul_(q[:, :, :, :, None])
            residual = torch.cat((2.2 * q.unsqueeze(-1), residual), -1)
            pooled = self.freq_weights @ residual.reshape(b, f, -1)
            pieces.append(pooled.reshape(b, 4, a.shape[2], -1))
        codes = torch.cat(pieces, dim=2)
        codes = self.patch_pool @ codes
        return _unit(_power(codes, 0.55))

    def _higher_frame(self, codes):
        a = self.frame_projection.transform(codes)
        dx = _delta(a)
        return torch.cat((a, dx[:, :, :64]), dim=-1)

    def _higher_patch(self, codes):
        a = self.patch_projection.transform(codes)
        a = a.transpose(1, 2).contiguous().flatten(2)
        return torch.cat((a, _delta(a)), dim=-1)

    def _random_front(self, X, indices, generator):
        mel = self._spectra(X[indices])
        warp = torch.randint(
            self.nwarp, (len(indices),), device=self.device, generator=generator
        )
        mel = mel[torch.arange(len(indices), device=self.device), warp]
        return self._frontend(mel)

    def _sample_frames(self, x, probability, count, generator):
        times = torch.multinomial(
            probability, count, replacement=False, generator=generator
        )
        return x.gather(
            1, times[:, :, None].expand(-1, -1, x.shape[-1])
        ).flatten(0, 1).contiguous()

    def _learn_base(self, X, rng, generator):
        n = min(6144, len(X))
        indices = rng.choice(len(X), n, replace=False)
        samples = [[] for _ in range(4)]
        for start in range(0, n, 64):
            idx = indices[start:start + 64]
            front = self._random_front(X, idx, generator)
            activity = front[3]
            for j in range(4):
                descriptors = self._descriptors(front, j)
                if j == 2:
                    times = torch.multinomial(
                        activity[:, ::2].pow(0.75), 72,
                        replacement=True, generator=generator
                    )
                    freq = torch.randint(
                        13, times.shape, device=self.device, generator=generator
                    )
                    rows = torch.arange(len(idx), device=self.device)[:, None]
                    selected = descriptors[rows, freq, times].flatten(0, 1)
                else:
                    selected = self._sample_frames(
                        descriptors, activity.pow(0.75), 56, generator
                    )
                samples[j].append(selected.contiguous())
        for j in range(4):
            x = torch.cat(samples[j], 0)
            samples[j].clear()
            self.encoders[j].fit(x, generator)
            del x

    def _local_codes(self, front, index):
        encoder = self.encoders[index]
        x = self._descriptors(front, index)
        z = encoder.project(x)
        p = encoder.posterior(z, encoder.temperature)
        if index == 0:
            return self._frame_codes(z, p)
        return self._patch_codes(z, p)

    def _learn_hierarchy(self, X, rng, generator):
        n = min(4096, len(X))
        indices = rng.choice(len(X), n, replace=False)
        frame_samples = []
        patch_samples = []
        for start in range(0, n, 48):
            idx = indices[start:start + 48]
            front = self._random_front(X, idx, generator)
            probability = front[3][:, ::2].pow(0.65)
            frame = self._local_codes(front, 0)
            a = self._sample_frames(frame, probability, 28, generator)
            frame_samples.append(a.half())
            del a, frame
            patch = self._local_codes(front, 2)
            times = torch.multinomial(
                probability, 32, replacement=False, generator=generator
            )
            freq = torch.randint(
                4, times.shape, device=self.device, generator=generator
            )
            rows = torch.arange(len(idx), device=self.device)[:, None]
            patch_samples.append(patch[rows, freq, times].flatten(0, 1).half())
            del patch

        self.frame_projection.fit(frame_samples)
        frame_samples.clear()
        self.patch_projection.fit(patch_samples)
        patch_samples.clear()

        n = min(6144, len(X))
        indices = rng.choice(len(X), n, replace=False)
        samples = [[], []]
        for start in range(0, n, 48):
            idx = indices[start:start + 48]
            front = self._random_front(X, idx, generator)
            probability = front[3][:, ::2].pow(0.72)
            codes = self._local_codes(front, 0)
            a = self._higher_frame(codes)
            samples[0].append(self._sample_frames(a, probability, 32, generator))
            del codes, a
            codes = self._local_codes(front, 2)
            a = self._higher_patch(codes)
            samples[1].append(self._sample_frames(a, probability, 32, generator))
            del codes, a

        for j in range(2):
            x = torch.cat(samples[j], 0)
            samples[j].clear()
            self.encoders[j + 4].fit(x, generator)
            del x

    def _combine_warps(self, fv, b):
        fv = fv.reshape(b, self.nwarp, -1)
        return _unit((fv * self.warp_weight[None, :, None]).sum(1))

    def _encode(self, X):
        b = len(X)
        mel = self._spectra(X)
        front = self._frontend(mel.reshape(-1, 100, 64))
        activity, position = front[3], front[4]
        t5 = self._temporal(activity, position, 5)
        t4 = self._temporal(activity, position, 4)
        tp = self._temporal(activity, position, 5, True)
        th = self._temporal(activity, position, 4, True)
        outputs = [None] * 6

        encoder = self.encoders[0]
        z = encoder.project(self._descriptors(front, 0))
        p = encoder.posterior(z, encoder.temperature)
        fv = encoder.encode_projected(z, p, t5)
        outputs[0] = self._combine_warps(fv, b)
        del fv
        codes = self._frame_codes(z, p)
        del z, p
        higher = self._higher_frame(codes)
        del codes
        fv = self.encoders[4].encode(higher, th)
        outputs[4] = self._combine_warps(fv, b)
        del fv, higher

        for j in (1, 3):
            descriptors = self._descriptors(front, j)
            fv = self.encoders[j].encode(descriptors, t4)
            outputs[j] = self._combine_warps(fv, b)
            del descriptors, fv

        encoder = self.encoders[2]
        descriptors = self._descriptors(front, 2)
        z = encoder.project(descriptors)
        del descriptors
        p = encoder.posterior(z, encoder.temperature)
        fv = encoder.encode_patches_projected(z, p, tp, self.freq_weights)
        outputs[2] = self._combine_warps(fv, b)
        del fv
        codes = self._patch_codes(z, p)
        del z, p
        higher = self._higher_patch(codes)
        del codes
        fv = self.encoders[5].encode(higher, th)
        outputs[5] = self._combine_warps(fv, b)
        return outputs

    def _quantize(self, x):
        scale = math.sqrt(x.shape[1]) * 20.0
        return (x * scale).round_().clamp_(-127, 127).to(torch.int8)

    def _stats(self, bank, n):
        d = bank.shape[1]
        mean = torch.zeros(d, dtype=torch.float32, device=self.device)
        inv = torch.zeros(len(bank), dtype=torch.float32, device=self.device)
        for start in range(0, n, 1024):
            a = bank[start:min(start + 1024, n)].float()
            iv = a.square().sum(1).clamp_min(1).rsqrt()
            inv[start:start + len(a)] = iv
            mean.add_((a * iv[:, None]).sum(0))
        mean.div_(n)
        mean2 = mean.square().sum()
        offset = torch.zeros_like(inv)
        scale = torch.zeros_like(inv)
        for start in range(0, n, 1024):
            a = bank[start:min(start + 1024, n)].float()
            iv = inv[start:start + len(a)]
            u = (a @ mean) * iv - 0.5 * mean2
            offset[start:start + len(a)] = u
            scale[start:start + len(a)] = (1.0 - 2.0 * u).clamp_min(0.05).rsqrt()
        return mean, mean2, inv, offset, scale

    def _dot(self, a, b):
        if a.is_cuda:
            return torch._int_mm(a, b.T).float()
        return a.float() @ b.float().T

    def _similarity(self, a, b, sa, sb):
        ia, oa, ca = sa
        ib, ob, cb = sb
        k = self._dot(a, b)
        k.mul_(ia[:, None])
        k.mul_(ib[None, :])
        k.sub_(oa[:, None])
        k.sub_(ob[None, :])
        k.mul_(ca[:, None])
        k.mul_(cb[None, :])
        return k

    def _training_view(self, j, left, right):
        bank = self.banks[j]
        stats = self.statistics[j]
        sa = tuple(v[left] for v in stats[2:])
        sb = tuple(v[right] for v in stats[2:])
        return self._similarity(bank[left], bank[right], sa, sb)

    def _kernel_transform(self, k, nonlinear, separate=None, separate_weight=0.0):
        if nonlinear == 0.0:
            return k
        square = k.square()
        if separate is not None and separate_weight > 0:
            square.mul_(1.0 - separate_weight)
            square.add_(separate, alpha=separate_weight)
        square.mul_(0.82).addcmul_(k, k.square(), value=0.18)
        k.mul_(1.0 - nonlinear).add_(square, alpha=nonlinear)
        return k

    def _train_kernel(self, left, right):
        result = None
        separate = None
        for j, weight in enumerate(self.weights):
            view = self._training_view(j, left, right)
            if self.separate_weight > 0.0:
                if separate is None:
                    separate = view.square().mul_(weight)
                else:
                    separate.addcmul_(view, view, value=weight)
            if result is None:
                result = view.mul_(weight)
            else:
                result.add_(view, alpha=weight)
        return self._kernel_transform(
            result, self.nonlinear, separate, self.separate_weight
        )

    def _tune(self, labels, rng):
        n = self.n
        self.weights = (0.235, 0.195, 0.185, 0.125, 0.125, 0.135)
        self.nonlinear = 0.42
        self.ridge = 0.18
        self.separate_weight = 0.25
        if n < 4096:
            return

        m = min(16384, (int(n * 0.75) // 32) * 32)
        v = min(6144, ((n - m) // 32) * 32)
        if v < 32:
            return
        index = torch.as_tensor(
            rng.choice(n, m + v, replace=False),
            device=self.device, dtype=torch.long
        )
        train = index[:m]
        valid = index[m:]
        y = labels[train]
        target = labels[valid].argmax(1)
        views = []
        for j in range(len(self.banks)):
            bank = self.banks[j]
            stats = self.statistics[j]
            b = bank[train].contiguous()
            sb = tuple(z[train] for z in stats[2:])
            view = torch.empty((m + v, m), device=self.device, dtype=torch.float32)
            for start in range(0, m + v, 2048):
                ix = index[start:start + 2048]
                a = bank[ix].contiguous()
                sa = tuple(z[ix] for z in stats[2:])
                view[start:start + len(ix)] = self._similarity(a, b, sa, sb)
            views.append(view)
            del a, b, view

        candidates = [
            (0.235, 0.195, 0.185, 0.125, 0.125, 0.135),
            (0.280, 0.225, 0.210, 0.145, 0.070, 0.070),
            (0.180, 0.160, 0.160, 0.100, 0.190, 0.210),
            (0.200, 0.180, 0.245, 0.100, 0.085, 0.190),
            (0.290, 0.210, 0.125, 0.115, 0.175, 0.085),
            (0.190, 0.270, 0.145, 0.165, 0.100, 0.130),
            (0.215, 0.185, 0.140, 0.105, 0.135, 0.220),
            (0.230, 0.165, 0.160, 0.105, 0.225, 0.115)
        ]

        def combine(weights):
            k = views[0] * weights[0]
            q = views[0].square().mul_(weights[0])
            for j in range(1, len(views)):
                k.add_(views[j], alpha=weights[j])
                q.addcmul_(views[j], views[j], value=weights[j])
            return k, q

        def evaluate(k, q, nl, lam, sw):
            a = self._kernel_transform(k[:m].clone(), nl, q[:m], sw)
            a.diagonal().add_(lam)
            lower, info = torch.linalg.cholesky_ex(a)
            del a
            if int(info.item()) != 0:
                return -1e9
            beta = torch.cholesky_solve(y, lower)
            del lower
            kv = self._kernel_transform(k[m:].clone(), nl, q[m:], sw)
            scores = kv @ beta
            correct = (scores.argmax(1) == target).float().sum()
            normalized = scores / scores.square().mean(1, keepdim=True).clamp_min(
                1e-8
            ).sqrt()
            logp = (normalized * 1.65).log_softmax(1)
            likelihood = logp.gather(1, target[:, None]).sum()
            return float((correct + 0.15 * likelihood).item())

        best_score = -1e9
        for weights in candidates:
            k, q = combine(weights)
            score = evaluate(k, q, 0.42, 0.18, 0.25)
            if score > best_score:
                best_score = score
                self.weights = weights
            del k, q

        k, q = combine(self.weights)
        views.clear()
        for nl in (0.0, 0.22, 0.42, 0.60, 0.76, 0.88):
            for lam in (0.035, 0.18, 0.65):
                if nl == 0.42 and lam == 0.18:
                    continue
                score = evaluate(k, q, nl, lam, 0.25)
                if score > best_score:
                    best_score = score
                    self.nonlinear = nl
                    self.ridge = lam
        if self.nonlinear > 0:
            for sw in (0.0, 0.55, 0.90):
                score = evaluate(k, q, self.nonlinear, self.ridge, sw)
                if score > best_score:
                    best_score = score
                    self.separate_weight = sw
        else:
            self.separate_weight = 0.0

    def _score_transform(self, energy, counts, exponent, decorrelation):
        c = self.classes
        identity = torch.eye(c, device=self.device, dtype=torch.float32)
        relative = counts.clamp_min(1.0)
        relative = relative / relative.mean()
        scale = relative.pow(-exponent)
        if decorrelation == 0.0:
            return torch.diag(scale)
        norm = energy.diagonal().clamp_min(1e-8).rsqrt()
        correlation = energy * norm[:, None] * norm[None, :]
        correlation = 0.5 * (correlation + correlation.T)
        correlation = correlation - identity
        transform = identity + decorrelation * correlation
        return transform * scale[None, :]

    def _calibrate(self, scores, target, energy, counts):
        best = -1e9
        self.exponent = 0.0
        self.decorrelation = 0.0
        for exponent in (0.0, 0.06, 0.12, 0.18, 0.25, -0.05):
            for decorrelation in (0.0, 0.15, 0.30, -0.15, -0.30):
                matrix = self._score_transform(
                    energy, counts, exponent, decorrelation
                )
                s = scores @ matrix
                correct = (s.argmax(1) == target).float().sum()
                normalized = s / s.square().mean(1, keepdim=True).clamp_min(
                    1e-8
                ).sqrt()
                logp = (normalized * 1.65).log_softmax(1)
                likelihood = logp.gather(1, target[:, None]).sum()
                objective = float((correct + 0.12 * likelihood).item())
                objective -= 3.0 * abs(exponent) + 1.5 * abs(decorrelation)
                if objective > best:
                    best = objective
                    self.exponent = exponent
                    self.decorrelation = decorrelation

    def _solve(self, labels):
        block = 4096
        slices = [
            slice(i, min(i + block, self.padded))
            for i in range(0, self.padded, block)
        ]
        count = len(slices)
        lower = [[None] * (i + 1) for i in range(count)]
        rhs = [labels[s].clone() for s in slices]
        self.exponent = 0.0
        self.decorrelation = 0.0
        energy = labels.new_zeros((self.classes, self.classes))

        for i, si in enumerate(slices):
            for j in range(i + 1):
                sj = slices[j]
                k = self._train_kernel(si, sj)
                if i == j:
                    k.diagonal().add_(self.ridge)
                lower[i][j] = k
        del k

        calibration_start = count - 2 if count >= 6 else -1

        for j in range(count):
            if j == calibration_start:
                split = slices[j].start
                residual = torch.cat(rhs[j:], dim=0)[:self.n - split]
                scores = labels[split:self.n] - residual
                target = labels[split:self.n].argmax(1)
                counts = torch.bincount(
                    labels[:split].argmax(1), minlength=self.classes
                ).float()
                self._calibrate(scores, target, energy, counts)
                del residual, scores, target, counts

            diagonal = lower[j][j]
            diagonal = 0.5 * (diagonal + diagonal.T)
            chol, info = torch.linalg.cholesky_ex(diagonal)
            if int(info.item()) != 0:
                raise RuntimeError("Kernel Cholesky factorization failed")
            lower[j][j] = chol
            del diagonal
            rhs[j] = torch.linalg.solve_triangular(chol, rhs[j], upper=False)
            energy.addmm_(rhs[j].T, rhs[j])
            for i in range(j + 1, count):
                a = lower[i][j]
                solved = torch.linalg.solve_triangular(chol, a.T, upper=False)
                lower[i][j] = solved.T.contiguous()
                rhs[i].addmm_(lower[i][j], rhs[j], alpha=-1.0)
                del a, solved
            for i in range(j + 1, count):
                a = lower[i][j]
                for k in range(j + 1, i + 1):
                    lower[i][k].addmm_(a, lower[k][j].T, alpha=-1.0)

        for j in range(count - 1, -1, -1):
            rhs[j] = torch.linalg.solve_triangular(
                lower[j][j].T, rhs[j], upper=True
            )
            for i in range(j):
                rhs[i].addmm_(lower[j][i].T, rhs[j], alpha=-1.0)
            lower[j].clear()

        counts = torch.bincount(
            labels[:self.n].argmax(1), minlength=self.classes
        ).float()
        transform = self._score_transform(
            energy, counts, self.exponent, self.decorrelation
        )
        return (torch.cat(rhs, 0) @ transform).contiguous()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self._setup()
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self.n = len(y_train)
        self.padded = ((self.n + 31) // 32) * 32
        self.classes = int(np.max(y_train)) + 1

        self._learn_base(X_train, rng, generator)
        self._learn_hierarchy(X_train, rng, generator)
        if self.device == "cuda":
            torch.cuda.empty_cache()

        permutation = rng.permutation(self.n)
        self.banks = [
            torch.zeros(
                (self.padded, enc.size), dtype=torch.int8, device=self.device
            )
            for enc in self.encoders
        ]

        batch = 32
        for start in range(0, self.n, batch):
            end = min(start + batch, self.n)
            indices = permutation[start:end]
            features = self._encode(X_train[indices])
            for bank, x in zip(self.banks, features):
                bank[start:end] = self._quantize(x)
            del features, x

        self.statistics = [self._stats(bank, self.n) for bank in self.banks]
        labels = torch.zeros(
            (self.padded, self.classes), dtype=torch.float32, device=self.device
        )
        y = torch.as_tensor(
            np.asarray(y_train)[permutation], dtype=torch.long, device=self.device
        )
        labels[:self.n].scatter_(1, y[:, None], 1.0)
        labels[:self.n].sub_(1.0 / self.classes)

        if self.device == "cuda":
            torch.cuda.empty_cache()
        self._tune(labels, rng)
        if self.device == "cuda":
            torch.cuda.empty_cache()
        self.coef = self._solve(labels)
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    def _query_stats(self, q, stats):
        mean, mean2 = stats[:2]
        x = q.float()
        inv = x.square().sum(1).clamp_min(1).rsqrt()
        offset = (x @ mean) * inv - 0.5 * mean2
        scale = (1.0 - 2.0 * offset).clamp_min(0.05).rsqrt()
        return inv, offset, scale

    def _predict_block(self, X):
        features = self._encode(X)
        query = [self._quantize(x) for x in features]
        del features
        stats = [
            self._query_stats(q, s)
            for q, s in zip(query, self.statistics)
        ]
        scores = torch.zeros(
            (len(X), self.classes), dtype=torch.float32, device=self.device
        )
        for start in range(0, self.padded, 8192):
            section = slice(start, min(start + 8192, self.padded))
            kernel = None
            separate = None
            for j, weight in enumerate(self.weights):
                sb = tuple(z[section] for z in self.statistics[j][2:])
                view = self._similarity(
                    query[j], self.banks[j][section], stats[j], sb
                )
                if self.separate_weight > 0.0:
                    if separate is None:
                        separate = view.square().mul_(weight)
                    else:
                        separate.addcmul_(view, view, value=weight)
                if kernel is None:
                    kernel = view.mul_(weight)
                else:
                    kernel.add_(view, alpha=weight)
            kernel = self._kernel_transform(
                kernel, self.nonlinear, separate, self.separate_weight
            )
            scores.addmm_(kernel, self.coef[section])
        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        outputs = []
        for start in range(0, len(X), 32):
            a = X[start:start + 32]
            size = len(a)
            if size != 32:
                padded = np.zeros((32, 16000), dtype=np.int16)
                padded[:size] = a
                a = padded
            else:
                a = np.ascontiguousarray(a)
            outputs.append(self._predict_block(a)[:size])
        return torch.cat(outputs).cpu().numpy()
