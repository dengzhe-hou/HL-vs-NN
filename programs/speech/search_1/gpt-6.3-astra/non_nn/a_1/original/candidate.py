import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-10)


def _dct(n, k, device):
    i = torch.arange(k, dtype=torch.float32, device=device)
    j = torch.arange(n, dtype=torch.float32, device=device)
    a = torch.cos((math.pi / n) * i[:, None] * (j[None, :] + 0.5))
    a.mul_(math.sqrt(2.0 / n))
    a[0].mul_(math.sqrt(0.5))
    return a


def _delta(x):
    a = torch.cat((
        x[:, :1].expand(-1, 2, -1),
        x,
        x[:, -1:].expand(-1, 2, -1)
    ), 1)
    return (
        2.0 * (a[:, 4:] - a[:, :-4])
        + a[:, 3:-1] - a[:, 1:-3]
    ) * 0.1


def _stack(x, offsets):
    t = torch.arange(x.shape[1], device=x.device)
    indices = (t[:, None] + offsets[None, :]).clamp(0, x.shape[1] - 1)
    return x[:, indices].flatten(2)


def _moving_average(x, radius):
    padded = torch.cat((
        x[:, :1].expand(-1, radius, -1),
        x,
        x[:, -1:].expand(-1, radius, -1)
    ), 1)
    sums = torch.cat((
        torch.zeros_like(padded[:, :1]),
        padded.cumsum(1)
    ), 1)
    width = 2 * radius + 1
    return (sums[:, width:] - sums[:, :-width]) / width


def _patch_basis(nf, nt, kf, kt, device):
    f = _dct(nf, kf, device)
    t = _dct(nt, kt, device)
    return (
        f[:, None, :, None] * t[None, :, None, :]
    ).reshape(kf * kt, nf * nt)[1:].T.contiguous()


class _Fisher:
    def __init__(self, mixtures, dimension, bins, second, temperature,
                 power=0.5, intra=0.125):
        self.k = mixtures
        self.d = dimension
        self.bins = bins
        self.second = second
        self.temperature = temperature
        self.power = power
        self.intra = intra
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
        return scores.div_(temperature).softmax(-1)

    def project(self, x):
        return (x - self.mean) @ self.proj

    def fit(self, x, generator):
        self.mean = x.mean(0)
        x = x - self.mean
        std = x.square().mean(0).sqrt().clamp_min(1e-4)
        x.div_(std)
        cov = (x.T @ x) / x.shape[0]
        values, vectors = torch.linalg.eigh(cov)
        values = values[-self.d:].clamp_min(0.025)
        directions = vectors[:, -self.d:] / values.sqrt()[None, :]
        self.proj = (directions / std[:, None]).contiguous()
        z = (x @ directions).contiguous()
        del x, directions, cov, vectors, values

        n = z.shape[0]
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
            temperature = 1.30 if iteration < 4 else 1.0
            for start in range(0, n, 65536):
                a = z[start:start + 65536]
                p = self.posterior(a, temperature)
                count.add_(p.sum(0))
                total.addmm_(p.T, a)
                total2.addmm_(p.T, a.square())
            safe = count.clamp_min(1.0)[:, None]
            mu = total / safe
            var = (total2 / safe - mu.square()).clamp_min(0.055)
            dead = count < 8
            replacement = torch.randint(
                n, (self.k,), device=z.device, generator=generator
            )
            self.mu = torch.where(dead[:, None], z[replacement], mu)
            self.var = torch.where(dead[:, None], torch.ones_like(var), var)
            count.clamp_min_(8.0)
            self.pi = count / count.sum()

        self._prepare()

    def _normalize(self, fv):
        fv = fv.sign() * fv.abs().clamp_min(1e-15).pow(self.power)
        magnitude = fv.square().sum(-1, keepdim=True).clamp_min(1e-9)
        fv.mul_(magnitude.pow(-self.intra))
        return _unit(fv.flatten(2))

    def encode(self, x, weights):
        b, t = x.shape[:2]
        z = self.project(x)
        p = self.posterior(z, self.temperature)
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
            fv = torch.cat((first, second), -1)
        else:
            fv = first
        return _unit(self._normalize(fv).flatten(1))

    def encode_patches(self, x, temporal, frequency):
        b, f, t, _ = x.shape
        z = self.project(x)
        p = self.posterior(z, self.temperature)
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

    def _filterbank(self, low, high, factors):
        d = self.device
        hz = torch.arange(257, device=d, dtype=torch.float32) * 31.25
        edges = 700.0 * (
            torch.linspace(
                math.log1p(low / 700.0),
                math.log1p(high / 700.0),
                66, device=d
            ).exp() - 1.0
        )
        factors = torch.tensor(factors, device=d, dtype=torch.float32)
        edges = edges[None, :] * factors[:, None]
        slopes = (
            (hz[None, None, :] - edges[:, :-1, None])
            / edges.diff(dim=1)[:, :, None]
        )
        filters = torch.minimum(
            slopes[:, :-1], 1.0 - slopes[:, 1:]
        ).clamp_min(0)
        return filters.reshape(-1, 257).T.contiguous()

    def _frequency_weights(self, length, stride, bins, width):
        d = self.device
        f = torch.arange(
            0, 65 - length, stride, dtype=torch.float32, device=d
        )
        f = (f + 0.5 * (length - 1)) / 63.0
        centers = torch.linspace(0.10, 0.90, bins, device=d)
        w = (-0.5 * ((f[None, :] - centers[:, None]) / width).square()).exp()
        return w / w.sum(1, keepdim=True)

    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        self.short_window = torch.hann_window(288, device=d)
        self.dct = _dct(64, 32, d)
        self.filters = self._filterbank(
            35.0, 7150.0, [0.910, 0.955, 1.0, 1.047, 1.098]
        )
        self.short_filters = self._filterbank(
            45.0, 7200.0, [0.924, 0.963, 1.0, 1.039, 1.082]
        )
        self.nwarp = 5
        self.warp_weight = torch.tensor(
            [0.135, 0.215, 0.30, 0.215, 0.135],
            device=d, dtype=torch.float32
        )
        self.time = (
            torch.arange(100, device=d, dtype=torch.float32) + 0.5
        ) / 100.0
        self.offset_b = torch.tensor([-6, -2, 0, 2, 6], device=d)
        self.offset_d = torch.tensor(
            [-15, -10, -6, -3, 0, 3, 6, 10, 15], device=d
        )
        self.offset_f = torch.tensor(
            [-10, -6, -3, -1, 0, 1, 3, 6, 10],
            device=d, dtype=torch.float32
        )
        self.mod_dct = _dct(9, 6, d)
        self.context_dct = _dct(9, 5, d)
        self.patch_basis = _patch_basis(16, 13, 8, 6, d)
        self.long_basis = _patch_basis(20, 21, 9, 7, d)
        self.freq_weights = self._frequency_weights(16, 4, 4, 0.165)
        self.long_freq_weights = self._frequency_weights(20, 4, 5, 0.138)
        self.centers = {
            4: torch.linspace(0.095, 0.905, 4, device=d),
            5: torch.linspace(0.065, 0.935, 5, device=d)
        }
        self.encoders = [
            _Fisher(128, 40, 5, True, 1.35),
            _Fisher(96, 48, 4, True, 1.45),
            _Fisher(64, 32, 20, False, 1.35),
            _Fisher(64, 40, 4, True, 1.45),
            _Fisher(64, 32, 25, False, 1.42, 0.52, 0.15),
            _Fisher(80, 32, 5, True, 1.40, 0.50, 0.145)
        ]

    def _waveform(self, x):
        a = torch.as_tensor(x, device=self.device).float() * (1.0 / 32768.0)
        a = a - a.mean(1, keepdim=True)
        return torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), 1)

    def _spectra(self, a, short=False):
        if short:
            window = self.short_window
            filters = self.short_filters
            a = torch.cat((a[:, 80:], torch.zeros_like(a[:, :80])), 1)
        else:
            window = self.window
            filters = self.filters
        stft = torch.stft(
            a, n_fft=512, hop_length=160, win_length=window.numel(),
            window=window, center=True, pad_mode="constant",
            return_complex=True
        )
        power = stft[:, :, :100].abs().square().transpose(1, 2)
        mel = power @ filters
        return mel.reshape(len(a), 100, self.nwarp, 64).transpose(
            1, 2
        ).contiguous()

    def _activity(self, mel, short):
        e = mel.sum(-1)
        ordered = e.sort(1).values
        noise = ordered[:, 12:13]
        peak = ordered[:, 95:96].clamp_min(1e-12)
        relative = (e / peak).clamp(0.0, 3.0)
        snr = (
            (e - noise * 0.85).clamp_min(0)
            / (e + noise * 1.5 + peak * 0.002)
        )
        activity = 0.012 + relative.pow(0.30) * (0.18 + 0.82 * snr)
        background = mel.kthvalue(15, dim=1, keepdim=True).values
        floor = peak[:, :, None] * (1.2e-5 / 64.0) + 1e-14

        if short:
            whitened = torch.log1p(
                mel / (background * 2.0 + floor * 22.0)
            ).mean(-1)
            whitened = whitened / whitened.amax(1, keepdim=True).clamp_min(1e-6)
            activity = 0.63 * activity + 0.37 * whitened.pow(1.5) + 0.004
            activity = _moving_average(activity[:, :, None], 1).squeeze(-1)
            activity = activity.clamp_min(0.001)

        activity = activity / activity.sum(1, keepdim=True).clamp_min(1e-8)
        cdf = activity.cumsum(1) - 0.5 * activity
        begin = (cdf < 0.06).sum(1, keepdim=True).float() * 0.01
        end = (cdf < 0.94).sum(1, keepdim=True).float() * 0.01
        midpoint = 0.5 * (begin + end)
        duration = (end - begin).clamp_min(0.25)
        linear = 0.5 + 0.88 * (self.time[None, :] - midpoint) / duration
        if short:
            position = (
                0.37 * linear.clamp(-0.15, 1.15)
                + 0.58 * cdf
                + 0.05 * self.time[None, :]
            )
        else:
            position = (
                0.53 * linear.clamp(-0.15, 1.15)
                + 0.39 * cdf
                + 0.08 * self.time[None, :]
            )
        return activity, position, duration, background, floor

    def _frontend(self, mel, short=False):
        activity, position, duration, background, floor = self._activity(
            mel, short
        )
        logmel = torch.log(mel + floor + 0.15 * background)
        cm = (activity[:, :, None] * logmel).sum(1, keepdim=True)
        mean = logmel.mean(1, keepdim=True)
        normalized = logmel - (0.72 * cm + 0.28 * mean)

        if short:
            local = _moving_average(mel, 12).clamp_min(0)
            compressed = torch.log1p(
                4.0 * mel / (
                    0.50 * local + 0.50 * background + floor * 8.0
                )
            )
            compressed = compressed - (
                compressed * activity[:, :, None]
            ).sum(1, keepdim=True)
            rms = (
                normalized.square() * activity[:, :, None]
            ).sum(1, keepdim=True)
            standardized = normalized / (rms + 1.0).sqrt()
            contrast = 0.65 * standardized + 0.35 * compressed
            spectral_mean = contrast.mean(-1, keepdim=True)
            contrast = contrast - 0.42 * spectral_mean
            cep = contrast @ self.dct.T
            return cep, contrast, compressed, activity, position, duration

        cep = normalized @ self.dct.T
        local = _moving_average(mel, 8).clamp_min(0)
        compressed = torch.log1p(
            3.0 * mel / (0.65 * local + 0.35 * background + floor * 6.0)
        )
        compressed = compressed - (
            compressed * activity[:, :, None]
        ).sum(1, keepdim=True)
        return cep, normalized, compressed, activity, position, duration

    def _patches(self, normalized, long):
        if long:
            radius = 10
            length = 20
            basis = self.long_basis
            stabilizer = 0.075
        else:
            radius = 6
            length = 16
            basis = self.patch_basis
            stabilizer = 0.35
        x = normalized.transpose(1, 2)
        x = torch.cat((
            x[:, :, :1].expand(-1, -1, radius),
            x,
            x[:, :, -1:].expand(-1, -1, radius)
        ), 2)
        patches = x.unfold(1, length, 4).unfold(2, 2 * radius + 1, 2)
        patches = patches.contiguous().flatten(3)
        coefficients = patches @ basis
        contrast = coefficients.square().mean(-1, keepdim=True)
        return coefficients / (contrast + stabilizer).sqrt()

    def _adaptive_context(self, cep, duration):
        a = cep[:, :, :20]
        scale = (duration / 0.68).clamp(0.70, 1.32)
        scale = 0.35 + 0.65 * scale
        times = torch.arange(
            a.shape[1], device=a.device, dtype=torch.float32
        )
        indices = (
            times[None, :, None]
            + scale[:, :, None] * self.offset_f[None, None, :]
        ).clamp(0, a.shape[1] - 1)
        left = indices.long()
        right = (left + 1).clamp_max(a.shape[1] - 1)
        fraction = (indices - left.float())[:, :, :, None]
        rows = torch.arange(len(a), device=a.device)[:, None, None]
        stack = torch.lerp(a[rows, left], a[rows, right], fraction)
        return (self.context_dct @ stack).flatten(2)

    def _descriptors(self, front, index):
        cep, normalized, compressed, activity, position, duration = front
        if index == 0:
            a = cep[:, :, :26]
            dx = _delta(a)
            return torch.cat((a, dx, _delta(dx)), -1)
        if index == 1:
            return _stack(cep[:, :, :22], self.offset_b)
        if index == 2:
            return self._patches(normalized, False)
        if index == 3:
            a = compressed @ self.dct[:20].T
            a = 0.60 * a + 0.40 * cep[:, :, :20]
            stack = _stack(a, self.offset_d).reshape(
                a.shape[0], a.shape[1], 9, 20
            )
            return (self.mod_dct @ stack).flatten(2)
        if index == 4:
            return self._patches(normalized, True)
        return self._adaptive_context(cep, duration)

    def _temporal(self, activity, position, count, patch=False, short=False):
        if patch:
            activity = activity[:, ::2]
            position = position[:, ::2]
        width = 0.181 if count == 5 else 0.215
        if short:
            width = 0.153 if patch else 0.169
        distance = position[:, None, :] - self.centers[count][None, :, None]
        w = (-0.5 * (distance / width).square()).exp()
        w.mul_(activity[:, None, :].pow(0.72 if short else 0.80))
        return w / w.sum(-1, keepdim=True).clamp_min(1e-8)

    def _learn(self, X, rng, generator):
        n = min(6144, len(X))
        indices = rng.choice(len(X), n, replace=False)
        for short, group in ((False, (0, 1, 2, 3)), (True, (4, 5))):
            samples = {j: [] for j in group}
            for start in range(0, n, 64):
                idx = indices[start:start + 64]
                a = self._waveform(X[idx])
                mel = self._spectra(a, short)
                warp = torch.randint(
                    self.nwarp, (len(idx),),
                    device=self.device, generator=generator
                )
                mel = mel[torch.arange(len(idx), device=self.device), warp]
                front = self._frontend(mel, short)
                activity = front[3]
                rows = torch.arange(len(idx), device=self.device)[:, None]
                for j in group:
                    descriptors = self._descriptors(front, j)
                    if j in (2, 4):
                        prob = activity[:, ::2].pow(0.75)
                        times = torch.multinomial(
                            prob, 80, replacement=True, generator=generator
                        )
                        freq = torch.randint(
                            descriptors.shape[1], times.shape,
                            device=self.device, generator=generator
                        )
                        selected = descriptors[rows, freq, times]
                    else:
                        times = torch.multinomial(
                            activity.pow(0.75), 56, replacement=False,
                            generator=generator
                        )
                        selected = descriptors[rows, times]
                    samples[j].append(selected.flatten(0, 1).contiguous())
                    del selected, descriptors
                del a, mel, front

            for j in group:
                x = torch.cat(samples[j], 0)
                samples[j].clear()
                self.encoders[j].fit(x, generator)
                del x

    def _encode(self, X):
        b = len(X)
        a = self._waveform(X)
        outputs = []
        for short, group in ((False, (0, 1, 2, 3)), (True, (4, 5))):
            mel = self._spectra(a, short)
            front = self._frontend(mel.reshape(-1, 100, 64), short)
            activity, position = front[3], front[4]
            t5 = self._temporal(activity, position, 5, False, short)
            tp = self._temporal(activity, position, 5, True, short)
            if not short:
                t4 = self._temporal(activity, position, 4)

            for j in group:
                encoder = self.encoders[j]
                descriptors = self._descriptors(front, j)
                if j in (2, 4):
                    frequency = (
                        self.freq_weights if j == 2 else self.long_freq_weights
                    )
                    fv = encoder.encode_patches(descriptors, tp, frequency)
                else:
                    fv = encoder.encode(
                        descriptors, t5 if j in (0, 5) else t4
                    )
                fv = fv.reshape(b, self.nwarp, -1)
                combined = (
                    fv * self.warp_weight[None, :, None]
                ).sum(1)
                outputs.append(_unit(combined))
                del descriptors, fv, combined
            del mel, front, t5, tp
        return outputs

    def _quantize(self, x):
        scale = math.sqrt(x.shape[1]) * 21.0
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
            scale[start:start + len(a)] = (
                1.0 - 2.0 * u
            ).clamp_min(0.05).rsqrt()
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

    def _transform(self, k, nonlinear, individual=None, local=0.0):
        if nonlinear == 0.0:
            return k
        square = k.square()
        square.mul_(0.80).addcmul_(k, k.square(), value=0.20)
        if local > 0.0:
            square.mul_(1.0 - local).add_(individual, alpha=local)
        k.mul_(1.0 - nonlinear).add_(square, alpha=nonlinear)
        return k

    def _train_kernel(self, left, right):
        result = None
        individual = None
        for j, weight in enumerate(self.weights):
            view = self._training_view(j, left, right)
            if self.local > 0.0:
                if individual is None:
                    individual = view.square().mul_(weight)
                else:
                    individual.addcmul_(view, view, value=weight)
            if result is None:
                result = view.mul_(weight)
            else:
                result.add_(view, alpha=weight)
            del view
        return self._transform(
            result, self.nonlinear, individual, self.local
        )

    def _validation_score(self, scores, target):
        correct = (scores.argmax(1) == target).float().mean()
        true = scores.gather(1, target[:, None]).squeeze(1)
        scale = true.mean().clamp_min(0.02)
        scaled = scores * (12.0 / scale)
        loss = (
            torch.logsumexp(scaled, 1)
            - scaled.gather(1, target[:, None]).squeeze(1)
        ).mean()
        return (correct - 0.070 * loss).item()

    def _calibrate(self, scores, target):
        c = self.classes
        d = self.device
        eye = torch.eye(c, device=d)
        onehot = eye[target]
        half = len(target) // 2
        folds = (
            (slice(0, half), slice(half, len(target))),
            (slice(half, len(target)), slice(0, half))
        )

        def factors(s, y, exponent, correction):
            counts = y.sum(0)
            means = (y.T @ s) / counts.clamp_min(1)[:, None]
            average = (
                means.diagonal() * counts
            ).sum() / counts.sum().clamp_min(1)
            shrink = counts / (counts + 40.0)
            strength = (
                shrink * means.diagonal()
                + (1.0 - shrink) * average
            ).clamp_min(0.03)
            scale = (average.clamp_min(0.03) / strength).clamp(
                0.65, 1.65
            ).pow(exponent)
            transform = torch.diag(scale)
            if correction > 0.0:
                centered = means - means.mean(1, keepdim=True)
                centered = centered / strength[:, None]
                off = centered - torch.diag(centered.diagonal())
                off = off - off.mean(1, keepdim=True)
                off = shrink[:, None] * off
                transform = transform @ (eye - correction * off)
            return transform

        best = self._validation_score(scores, target)
        settings = (0.0, 0.0)
        for exponent in (0.0, 0.20, 0.40, 0.65, 0.90):
            for correction in (0.0, 0.15, 0.30, 0.50):
                if exponent == 0.0 and correction == 0.0:
                    continue
                predicted = torch.empty_like(scores)
                for train, valid in folds:
                    transform = factors(
                        scores[train], onehot[train], exponent, correction
                    )
                    predicted[valid] = scores[valid] @ transform
                score = self._validation_score(predicted, target)
                if score > best + 0.00012:
                    best = score
                    settings = (exponent, correction)
        return factors(scores, onehot, settings[0], settings[1])

    def _tune(self, labels, rng):
        self.weights = (0.235, 0.205, 0.185, 0.130, 0.145, 0.100)
        self.nonlinear = 0.38
        self.local = 0.25
        self.ridge = 0.18
        self.calibration = torch.eye(self.classes, device=self.device)
        n = self.n
        if n < 4096:
            return

        m = min(16384, (int(n * 0.75) // 32) * 32)
        v = min(8192, ((n - m) // 32) * 32)
        if v < 256:
            return

        index = torch.as_tensor(
            rng.choice(n, m + v, replace=False),
            device=self.device, dtype=torch.long
        )
        train = index[:m]
        valid = index[m:]
        y = labels[train].contiguous()
        target = labels[valid].argmax(1)
        views = []
        for j in range(len(self.banks)):
            bank = self.banks[j]
            stats = self.statistics[j]
            b = bank[train].contiguous()
            sb = tuple(z[train] for z in stats[2:])
            view = torch.empty(
                (m + v, m), device=self.device, dtype=torch.float16
            )
            for start in range(0, m + v, 2048):
                ix = index[start:start + 2048]
                a = bank[ix].contiguous()
                sa = tuple(z[ix] for z in stats[2:])
                view[start:start + len(ix)] = self._similarity(a, b, sa, sb)
            views.append(view)
            del a, b, view

        candidates = [
            (0.235, 0.205, 0.185, 0.130, 0.145, 0.100),
            (0.310, 0.270, 0.240, 0.180, 0.000, 0.000),
            (0.280, 0.240, 0.190, 0.140, 0.090, 0.060),
            (0.180, 0.175, 0.210, 0.105, 0.215, 0.115),
            (0.200, 0.180, 0.135, 0.110, 0.170, 0.205),
            (0.175, 0.165, 0.270, 0.090, 0.210, 0.090),
            (0.320, 0.210, 0.135, 0.110, 0.130, 0.095),
            (0.185, 0.290, 0.135, 0.145, 0.125, 0.120),
            (0.200, 0.170, 0.155, 0.230, 0.140, 0.105),
            (0.185, 0.170, 0.160, 0.105, 0.250, 0.130),
            (0.155, 0.155, 0.155, 0.105, 0.235, 0.195)
        ]

        def combine(weights, with_local):
            k = torch.zeros(
                (m + v, m), device=self.device, dtype=torch.float32
            )
            individual = torch.zeros_like(k) if with_local else None
            for j, weight in enumerate(weights):
                if weight == 0.0:
                    continue
                for start in range(0, m + v, 4096):
                    section = slice(start, min(start + 4096, m + v))
                    z = views[j][section].float()
                    k[section].add_(z, alpha=weight)
                    if with_local:
                        individual[section].addcmul_(z, z, value=weight)
                    del z
            return k, individual

        def evaluate(k, individual, nl, local, lam):
            a = torch.empty((m, m), device=self.device, dtype=torch.float32)
            for start in range(0, m, 2048):
                section = slice(start, min(start + 2048, m))
                part = individual[section] if local > 0.0 else None
                a[section] = self._transform(
                    k[section].clone(), nl, part, local
                )
            a.diagonal().add_(lam)
            lower, info = torch.linalg.cholesky_ex(a)
            del a
            if info.item() != 0:
                return -1e9, None
            beta = torch.cholesky_solve(y, lower)
            del lower
            predictions = torch.empty(
                (v, self.classes), device=self.device, dtype=torch.float32
            )
            for start in range(m, m + v, 2048):
                stop = min(start + 2048, m + v)
                part = individual[start:stop] if local > 0.0 else None
                kv = self._transform(
                    k[start:stop].clone(), nl, part, local
                )
                predictions[start - m:stop - m] = kv @ beta
                del kv
            return self._validation_score(predictions, target), predictions

        best_score = -1e9
        best_predictions = None
        results = []
        for weights in candidates:
            k, individual = combine(weights, False)
            score, predictions = evaluate(k, individual, 0.38, 0.0, 0.18)
            results.append((score, weights))
            if score > best_score:
                best_score = score
                self.weights = weights
                self.local = 0.0
                best_predictions = predictions
            del k, individual, predictions

        results.sort(key=lambda item: item[0], reverse=True)
        blend = tuple(
            0.55 * results[0][1][j]
            + 0.30 * results[1][1][j]
            + 0.15 * results[2][1][j]
            for j in range(len(self.banks))
        )
        k, individual = combine(blend, False)
        score, predictions = evaluate(k, individual, 0.38, 0.0, 0.18)
        if score >= best_score - 0.00025:
            self.weights = blend
            best_score = score
            best_predictions = predictions
        del k, individual, predictions

        if self.device == "cuda":
            torch.cuda.empty_cache()

        k, individual = combine(self.weights, True)
        for nl in (0.0, 0.20, 0.38, 0.55, 0.72, 0.86):
            locals_to_try = (0.0,) if nl == 0.0 else (0.0, 0.45)
            for local in locals_to_try:
                for lam in (0.035, 0.18, 0.65):
                    if nl == 0.38 and local == 0.0 and lam == 0.18:
                        continue
                    score, predictions = evaluate(
                        k, individual, nl, local, lam
                    )
                    if score > best_score:
                        best_score = score
                        self.nonlinear = nl
                        self.local = local
                        self.ridge = lam
                        best_predictions = predictions
                    del predictions

        nl = self.nonlinear
        lam = self.ridge
        if nl > 0.0:
            for local in (0.20, 0.70, 1.0):
                score, predictions = evaluate(k, individual, nl, local, lam)
                if score > best_score:
                    best_score = score
                    self.local = local
                    best_predictions = predictions
                del predictions

        del k, individual, views
        if best_predictions is not None:
            self.calibration = self._calibrate(best_predictions, target)

    def _solve(self, labels):
        block = 4096
        slices = [
            slice(i, min(i + block, self.padded))
            for i in range(0, self.padded, block)
        ]
        count = len(slices)
        lower = [[None] * (i + 1) for i in range(count)]
        rhs = [labels[s].clone() for s in slices]

        for i, si in enumerate(slices):
            for j in range(i + 1):
                sj = slices[j]
                k = self._train_kernel(si, sj)
                if i == j:
                    k.diagonal().add_(self.ridge)
                lower[i][j] = k
                del k

        for j in range(count):
            diagonal = lower[j][j]
            diagonal = 0.5 * (diagonal + diagonal.T)
            chol, info = torch.linalg.cholesky_ex(diagonal)
            if info.item() != 0:
                raise RuntimeError("Kernel Cholesky factorization failed")
            lower[j][j] = chol
            del diagonal
            rhs[j] = torch.linalg.solve_triangular(
                chol, rhs[j], upper=False
            )
            for i in range(j + 1, count):
                a = lower[i][j]
                solved = torch.linalg.solve_triangular(
                    chol, a.T, upper=False
                )
                lower[i][j] = solved.T.contiguous()
                rhs[i].addmm_(lower[i][j], rhs[j], alpha=-1.0)
                del a, solved
            for i in range(j + 1, count):
                a = lower[i][j]
                for k in range(j + 1, i + 1):
                    lower[i][k].addmm_(
                        a, lower[k][j].T, alpha=-1.0
                    )
                del a
            del chol

        for j in range(count - 1, -1, -1):
            rhs[j] = torch.linalg.solve_triangular(
                lower[j][j].T, rhs[j], upper=True
            )
            for i in range(j):
                rhs[i].addmm_(lower[j][i].T, rhs[j], alpha=-1.0)
            lower[j].clear()
        return torch.cat(rhs, 0).contiguous()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.banks = []
        self.statistics = []
        self.coef = None
        self._setup()
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self.n = len(y_train)
        self.padded = ((self.n + 31) // 32) * 32
        self.classes = int(np.max(y_train)) + 1

        self._learn(X_train, rng, generator)
        if self.device == "cuda":
            torch.cuda.empty_cache()

        self.banks = [
            torch.zeros(
                (self.padded, enc.size),
                dtype=torch.int8, device=self.device
            )
            for enc in self.encoders
        ]
        for start in range(0, self.n, 64):
            end = min(start + 64, self.n)
            features = self._encode(X_train[start:end])
            for bank, x in zip(self.banks, features):
                bank[start:end] = self._quantize(x)
            del features, x

        self.statistics = [
            self._stats(bank, self.n) for bank in self.banks
        ]
        labels = torch.zeros(
            (self.padded, self.classes),
            dtype=torch.float32, device=self.device
        )
        y = torch.as_tensor(
            y_train, dtype=torch.long, device=self.device
        )
        labels[:self.n].scatter_(1, y[:, None], 1.0)
        labels[:self.n].sub_(1.0 / self.classes)

        if self.device == "cuda":
            torch.cuda.empty_cache()
        self._tune(labels, rng)
        if self.device == "cuda":
            torch.cuda.empty_cache()

        self.coef = (self._solve(labels) @ self.calibration).contiguous()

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
            (len(X), self.classes),
            dtype=torch.float32, device=self.device
        )
        for start in range(0, self.padded, 16384):
            section = slice(start, min(start + 16384, self.padded))
            kernel = None
            individual = None
            for j, weight in enumerate(self.weights):
                if weight == 0.0:
                    continue
                sb = tuple(z[section] for z in self.statistics[j][2:])
                view = self._similarity(
                    query[j], self.banks[j][section], stats[j], sb
                )
                if self.local > 0.0:
                    if individual is None:
                        individual = view.square().mul_(weight)
                    else:
                        individual.addcmul_(view, view, value=weight)
                if kernel is None:
                    kernel = view.mul_(weight)
                else:
                    kernel.add_(view, alpha=weight)
                del view
            kernel = self._transform(
                kernel, self.nonlinear, individual, self.local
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
