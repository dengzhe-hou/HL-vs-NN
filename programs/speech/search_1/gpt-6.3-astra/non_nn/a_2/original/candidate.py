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
    z = torch.cat((
        x[:, :1].expand(-1, 2, -1),
        x,
        x[:, -1:].expand(-1, 2, -1)
    ), 1)
    return (2.0 * (z[:, 4:] - z[:, :-4]) +
            z[:, 3:-1] - z[:, 1:-3]) * 0.1


def _stack(x, offsets):
    t = torch.arange(x.shape[1], device=x.device)
    idx = (t[:, None] + offsets[None, :]).clamp(0, x.shape[1] - 1)
    return x[:, idx].flatten(2)


def _moving_average(x, radius):
    z = torch.cat((
        x[:, :1].expand(-1, radius, -1),
        x,
        x[:, -1:].expand(-1, radius, -1)
    ), 1)
    z = torch.cat((torch.zeros_like(z[:, :1]), z.cumsum(1)), 1)
    width = 2 * radius + 1
    return ((z[:, width:] - z[:, :-width]) / width).clamp_min(0.0)


class _Fisher:
    def __init__(self, k, d, second, temperature, power=0.5):
        self.k = k
        self.d = d
        self.second = second
        self.temperature = temperature
        self.power = power
        self.width = k * d * (2 if second else 1)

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
        scores.mul_(1.0 / temperature)
        return scores.softmax(-1)

    def project(self, x):
        return (x - self.mean) @ self.proj

    def fit(self, x, generator):
        self.mean = x.mean(0)
        x = x - self.mean
        std = x.square().mean(0).sqrt().clamp_min(1e-4)
        x.div_(std)
        cov = (x.T @ x) / len(x)
        values, vectors = torch.linalg.eigh(cov)
        rotation = vectors[:, -self.d:] / (
            values[-self.d:].clamp_min(0.025).sqrt()[None, :]
        )
        self.proj = (rotation / std[:, None]).contiguous()
        z = (x @ rotation).contiguous()
        del x, cov, vectors, rotation

        n = len(z)
        initial = torch.randperm(
            n, device=z.device, generator=generator
        )[:self.k]
        self.mu = z[initial].clone()
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((self.k,), 1.0 / self.k)

        for iteration in range(35):
            self._prepare()
            count = z.new_zeros(self.k)
            total = torch.zeros_like(self.mu)
            total2 = torch.zeros_like(self.mu)
            temperature = 1.32 if iteration < 4 else (
                1.12 if iteration < 8 else 1.0
            )
            for start in range(0, n, 65536):
                a = z[start:start + 65536]
                p = self.posterior(a, temperature)
                count.add_(p.sum(0))
                total.addmm_(p.T, a)
                total2.addmm_(p.T, a.square())
            safe = count.clamp_min(1.0)[:, None]
            mu = total / safe
            var = (total2 / safe - mu.square()).clamp_min(0.055)
            dead = count < 8.0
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
        energy = fv.square().sum(-1, keepdim=True).clamp_min(1e-9)
        fv.mul_(energy.pow(-0.125))
        return _unit(fv.flatten(2))

    def encode(self, x, weights):
        b, t = x.shape[:2]
        bins = weights.shape[1]
        z = self.project(x)
        p = self.posterior(z, self.temperature)
        w = p[:, None] * weights[:, :, :, None]
        w = w.transpose(2, 3).reshape(b, bins * self.k, t)
        n = w.sum(-1).reshape(b, bins, self.k, 1)
        s = torch.bmm(w, z).reshape(b, bins, self.k, self.d)
        first = (s - n * self.mu) * self.first_scale
        if self.second:
            s2 = torch.bmm(w, z.square()).reshape(
                b, bins, self.k, self.d
            )
            second = (
                (s2 - 2.0 * s * self.mu + n * self.mu.square())
                * self.prec - n
            ) * self.second_scale
            fv = torch.cat((first, second), -1)
        else:
            fv = first
        return self._normalize(fv)

    def encode_patches(self, x, temporal, frequency):
        b, f, t, _ = x.shape
        nt = temporal.shape[1]
        nf = frequency.shape[0]
        z = self.project(x)
        p = self.posterior(z, self.temperature)
        w = p[:, :, None, :, :] * temporal[:, None, :, :, None]
        w = w.transpose(-1, -2).reshape(b * f, nt * self.k, t)
        n = w.sum(-1).reshape(b, f, nt, self.k, 1)
        s = torch.bmm(w, z.reshape(b * f, t, self.d))
        s = s.reshape(b, f, nt, self.k, self.d)
        residual = (s - n * self.mu) * self.first_scale
        pooled = frequency @ residual.reshape(b, f, -1)
        pooled = pooled.reshape(b, nf, nt, self.k, self.d)
        pooled = pooled.transpose(1, 2).contiguous()
        pooled = self._normalize(
            pooled.reshape(b, nt * nf, self.k, self.d)
        )
        return _unit(pooled.reshape(b, nt, -1))


class Classifier:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _patch_setup(self, fsize, tsize, fstep, tstep, nf, nt, width):
        d = self.device
        df = _dct(fsize, nf, d)
        dt = _dct(tsize, nt, d)
        basis = (
            df[:, None, :, None] * dt[None, :, None, :]
        ).reshape(nf * nt, fsize * tsize)[1:].T.contiguous()
        positions = torch.arange(
            0, 65 - fsize, fstep, device=d, dtype=torch.float32
        )
        positions = (positions + (fsize - 1) * 0.5) / 63.0
        centers = torch.linspace(0.10, 0.90, 4, device=d)
        frequency = (
            -0.5 * ((positions[None, :] - centers[:, None]) / width).square()
        ).exp()
        frequency = frequency / frequency.sum(1, keepdim=True)
        return fsize, tsize, fstep, tstep, basis, frequency

    def _setup(self):
        d = self.device
        self.bins = 5
        self.dct = _dct(64, 32, d)
        self.offset_b = torch.tensor([-6, -2, 0, 2, 6], device=d)
        self.offset_d = torch.tensor(
            [-15, -10, -6, -3, 0, 3, 6, 10, 15], device=d
        )
        self.mod_dct = _dct(9, 6, d)
        self.centers = torch.linspace(0.065, 0.935, self.bins, device=d)
        self.patches = {
            2: self._patch_setup(16, 13, 4, 2, 8, 6, 0.165),
            4: self._patch_setup(24, 25, 5, 3, 9, 8, 0.185)
        }
        self.encoders = [
            _Fisher(128, 40, True, 1.35, 0.50),
            _Fisher(96, 48, True, 1.45, 0.50),
            _Fisher(64, 32, False, 1.35, 0.50),
            _Fisher(64, 40, True, 1.45, 0.50),
            _Fisher(64, 32, False, 1.40, 0.48)
        ]
        self.widths = [
            e.width * (4 if j in self.patches else 1)
            for j, e in enumerate(self.encoders)
        ]

        hz = torch.arange(257, device=d, dtype=torch.float32) * 31.25
        edges = 700.0 * (
            torch.linspace(
                math.log1p(35.0 / 700.0),
                math.log1p(7150.0 / 700.0),
                66, device=d
            ).exp() - 1.0
        )
        settings = [
            (160, 400, [0.905, 0.952, 1.0, 1.050, 1.105],
             [0.075, 0.125, 0.180, 0.125, 0.075]),
            (140, 368, [0.925, 0.984, 1.050],
             [0.055, 0.095, 0.060]),
            (182, 448, [0.950, 1.016, 1.085],
             [0.060, 0.095, 0.055])
        ]
        self.spectral_views = []
        for hop, length, factors, weights in settings:
            factors = torch.tensor(factors, device=d, dtype=torch.float32)
            e = edges[None, :] * factors[:, None]
            slopes = (
                (hz[None, None, :] - e[:, :-1, None])
                / e.diff(dim=1)[:, :, None]
            )
            filters = torch.minimum(
                slopes[:, :-1], 1.0 - slopes[:, 1:]
            ).clamp_min(0.0)
            filters = filters.reshape(-1, 257).T.contiguous()
            window = torch.hann_window(length, device=d)
            weights = torch.tensor(weights, device=d, dtype=torch.float32)
            self.spectral_views.append(
                (hop, length, window, filters, weights)
            )

    def _waveform(self, x):
        a = torch.as_tensor(x, device=self.device).float() * (1.0 / 32768.0)
        a = a - a.mean(1, keepdim=True)
        return torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), 1)

    def _spectra(self, a, setting):
        hop, length, window, filters, weights = setting
        stft = torch.stft(
            a, n_fft=512, hop_length=hop, win_length=length,
            window=window, center=True, pad_mode="constant",
            return_complex=True
        )
        frames = (16000 + hop - 1) // hop
        power = stft[:, :, :frames].abs().square().transpose(1, 2)
        mel = power @ filters
        mel = mel.reshape(len(a), frames, len(weights), 64)
        return mel.transpose(1, 2).contiguous()

    def _frontend(self, mel):
        t = mel.shape[1]
        e = mel.sum(-1)
        ordered = e.sort(1).values
        noise = ordered[:, int(0.12 * t):int(0.12 * t) + 1]
        peak = ordered[:, int(0.95 * t):int(0.95 * t) + 1].clamp_min(1e-12)
        relative = (e / peak).clamp(0.0, 3.0)
        snr = (e - noise * 0.85).clamp_min(0.0) / (
            e + noise * 1.5 + peak * 0.002
        )
        activity = 0.012 + relative.pow(0.30) * (0.18 + 0.82 * snr)
        activity = activity / activity.sum(1, keepdim=True).clamp_min(1e-8)

        cdf = activity.cumsum(1) - 0.5 * activity
        begin = (cdf < 0.06).sum(1, keepdim=True).float() / t
        end = (cdf < 0.94).sum(1, keepdim=True).float() / t
        midpoint = 0.5 * (begin + end)
        duration = (end - begin).clamp_min(0.25)
        time = (
            torch.arange(t, device=mel.device, dtype=torch.float32) + 0.5
        ) / t
        linear = 0.5 + 0.88 * (time[None, :] - midpoint) / duration
        position = (
            0.53 * linear.clamp(-0.15, 1.15)
            + 0.39 * cdf + 0.08 * time[None, :]
        )

        floor = peak[:, :, None] * (1.2e-5 / 64.0) + 1e-14
        background = mel.kthvalue(
            max(1, int(0.15 * t)), dim=1, keepdim=True
        ).values
        logmel = torch.log(mel + floor + 0.15 * background)
        cm = (activity[:, :, None] * logmel).sum(1, keepdim=True)
        mean = logmel.mean(1, keepdim=True)
        normalized = logmel - (0.72 * cm + 0.28 * mean)
        cep = normalized @ self.dct.T

        local = _moving_average(mel, 8)
        compressed = torch.log1p(
            3.0 * mel / (0.65 * local + 0.35 * background + floor * 6.0)
        )
        compressed = compressed - (
            compressed * activity[:, :, None]
        ).sum(1, keepdim=True)

        shape = cm - cm.mean(-1, keepdim=True)
        shape = shape - 0.65 * (
            (shape @ self.dct[:3].T) @ self.dct[:3]
        )
        broad = normalized + 0.28 * shape + 0.42 * compressed
        return cep, normalized, compressed, activity, position, broad

    def _descriptors(self, front, index):
        cep, normalized, compressed, activity, position, broad = front
        if index == 0:
            a = cep[:, :, :26]
            dx = _delta(a)
            return torch.cat((a, dx, _delta(dx)), -1)

        if index == 1:
            return _stack(cep[:, :, :22], self.offset_b)

        if index in self.patches:
            fs, ts, fst, tst, basis, frequency = self.patches[index]
            x = normalized if index == 2 else broad
            x = x.transpose(1, 2)
            radius = ts // 2
            x = torch.cat((
                x[:, :, :1].expand(-1, -1, radius),
                x,
                x[:, :, -1:].expand(-1, -1, radius)
            ), 2)
            patches = x.unfold(1, fs, fst).unfold(2, ts, tst)
            coefficients = patches.contiguous().flatten(3) @ basis
            contrast = coefficients.square().mean(-1, keepdim=True)
            if index == 2:
                return coefficients / (contrast + 0.35).sqrt()
            return coefficients / (contrast + 0.65).pow(0.40)

        a = compressed @ self.dct[:20].T
        a = 0.60 * a + 0.40 * cep[:, :, :20]
        stack = _stack(a, self.offset_d).reshape(
            a.shape[0], a.shape[1], 9, 20
        )
        return (self.mod_dct @ stack).flatten(2)

    def _temporal(self, activity, position, index):
        if index in self.patches:
            step = self.patches[index][3]
            activity = activity[:, ::step]
            position = position[:, ::step]
        widths = (0.177, 0.183, 0.174, 0.190, 0.183)
        width = widths[index]
        distance = position[:, None, :] - self.centers[None, :, None]
        w = (-0.5 * (distance / width).square()).exp()
        w = w * activity[:, None, :].pow(0.80)
        return w / w.sum(-1, keepdim=True).clamp_min(1e-8)

    def _learn(self, X, rng, generator):
        n = min(8192, len(X))
        indices = rng.choice(len(X), n, replace=False)
        samples = [[] for _ in self.encoders]
        for start in range(0, n, 64):
            idx = indices[start:start + 64]
            setting = self.spectral_views[
                int(rng.choice(3, p=[0.58, 0.21, 0.21]))
            ]
            mel = self._spectra(self._waveform(X[idx]), setting)
            warp = torch.multinomial(
                setting[-1], len(idx), replacement=True, generator=generator
            )
            rows = torch.arange(len(idx), device=self.device)
            mel = mel[rows, warp]
            front = self._frontend(mel)
            activity = front[3]
            for j in range(len(self.encoders)):
                descriptors = self._descriptors(front, j)
                if j in self.patches:
                    step = self.patches[j][3]
                    prob = activity[:, ::step].pow(0.75)
                    times = torch.multinomial(
                        prob, 72, replacement=True, generator=generator
                    )
                    freq = torch.randint(
                        descriptors.shape[1], times.shape,
                        device=self.device, generator=generator
                    )
                    selected = descriptors[rows[:, None], freq, times]
                else:
                    times = torch.multinomial(
                        activity.pow(0.75), 56, replacement=False,
                        generator=generator
                    )
                    selected = descriptors.gather(
                        1, times[:, :, None].expand(-1, -1, descriptors.shape[-1])
                    )
                samples[j].append(selected.flatten(0, 1).contiguous())
                del descriptors, selected
            del front, mel

        for j, encoder in enumerate(self.encoders):
            x = torch.cat(samples[j], 0)
            samples[j].clear()
            encoder.fit(x, generator)
            del x

    def _encode(self, X):
        b = len(X)
        a = self._waveform(X)
        outputs = [None] * len(self.encoders)
        for setting in self.spectral_views:
            mel = self._spectra(a, setting)
            nw = mel.shape[1]
            front = self._frontend(mel.reshape(-1, mel.shape[2], 64))
            activity, position = front[3], front[4]
            for j, encoder in enumerate(self.encoders):
                temporal = self._temporal(activity, position, j)
                descriptors = self._descriptors(front, j)
                if j in self.patches:
                    fv = encoder.encode_patches(
                        descriptors, temporal, self.patches[j][-1]
                    )
                else:
                    fv = encoder.encode(descriptors, temporal)
                fv = fv.reshape(b, nw, self.bins, -1)
                combined = (
                    fv * setting[-1][None, :, None, None]
                ).sum(1)
                if outputs[j] is None:
                    outputs[j] = combined
                else:
                    outputs[j].add_(combined)
                del descriptors, fv, combined, temporal
            del front, mel
        return [_unit(x) for x in outputs]

    def _quantize(self, x):
        scale = math.sqrt(x.shape[-1]) * 19.0
        return (x * scale).round_().clamp_(-127, 127).to(torch.int8)

    def _stats(self, bank):
        bins, size, width = bank.shape
        mean = torch.zeros(
            (bins, width), dtype=torch.float32, device=self.device
        )
        inv = torch.zeros(
            (bins, size), dtype=torch.float32, device=self.device
        )
        for start in range(0, size, 512):
            stop = min(start + 512, size)
            x = bank[:, start:stop].float()
            iv = x.square().sum(-1).clamp_min(1.0).rsqrt()
            iv.mul_(self.active[start:stop][None, :])
            inv[:, start:stop] = iv
            mean.add_((x * iv[:, :, None]).sum(1))
        mean.div_(self.n)
        mean2 = mean.square().sum(1, keepdim=True)
        offset = torch.zeros_like(inv)
        scale = torch.zeros_like(inv)
        for start in range(0, size, 512):
            stop = min(start + 512, size)
            x = bank[:, start:stop].float()
            u = torch.bmm(
                x, mean[:, :, None]
            ).squeeze(-1) * inv[:, start:stop] - 0.5 * mean2
            offset[:, start:stop] = u
            scale[:, start:stop] = (
                (1.0 - 2.0 * u).clamp_min(0.05).rsqrt()
                * self.active[start:stop][None, :]
            )
        return mean, mean2, inv, offset, scale

    def _query_stats(self, q, stats):
        mean, mean2 = stats[:2]
        x = q.float()
        inv = x.square().sum(-1).clamp_min(1.0).rsqrt()
        offset = (
            torch.bmm(x, mean[:, :, None]).squeeze(-1) * inv
            - 0.5 * mean2
        )
        scale = (1.0 - 2.0 * offset).clamp_min(0.05).rsqrt()
        return inv, offset, scale

    def _dot(self, a, b):
        if a.is_cuda and a.shape[0] >= 17 and b.shape[0] % 8 == 0:
            return torch._int_mm(a, b.T).float()
        return a.float() @ b.float().T

    def _view(self, a, b, sa, sb, need_local=True):
        linear = None
        local = None
        for h in range(self.bins):
            k = self._dot(a[h], b[h])
            k.mul_(sa[0][h, :, None])
            k.mul_(sb[0][h, None, :])
            k.sub_(sa[1][h, :, None])
            k.sub_(sb[1][h, None, :])
            k.mul_(sa[2][h, :, None])
            k.mul_(sb[2][h, None, :])
            if linear is None:
                linear = k.clone()
                if need_local:
                    local = k.square()
            else:
                linear.add_(k)
                if need_local:
                    local.addcmul_(k, k)
        linear.mul_(1.0 / self.bins)
        if need_local:
            local.mul_(1.0 / self.bins)
        return linear, local

    def _transform(self, linear, local, nonlinear, local_ratio):
        if nonlinear == 0.0:
            return linear
        square = linear.square()
        square.mul_(0.82).addcmul_(linear, linear.square(), value=0.18)
        linear.mul_(1.0 - nonlinear)
        linear.add_(square, alpha=nonlinear * (1.0 - local_ratio))
        if local_ratio:
            linear.add_(local, alpha=nonlinear * local_ratio)
        return linear

    def _kernel(self, left, right, query=None, query_stats=None):
        linear = None
        local = None
        need_local = self.nonlinear > 0.0 and self.local_ratio > 0.0
        for j, weight in enumerate(self.weights):
            if weight == 0.0:
                continue
            bank = self.banks[j]
            stats = self.statistics[j]
            if query is None:
                a = bank[:, left]
                sa = tuple(z[:, left] for z in stats[2:])
            else:
                a = query[j]
                sa = query_stats[j]
            b = bank[:, right]
            sb = tuple(z[:, right] for z in stats[2:])
            first, second = self._view(a, b, sa, sb, need_local)
            if linear is None:
                linear = first.mul_(weight)
                if need_local:
                    local = second.mul_(weight)
            else:
                linear.add_(first, alpha=weight)
                if need_local:
                    local.add_(second, alpha=weight)
            del first, second
        return self._transform(
            linear, local, self.nonlinear, self.local_ratio
        )

    def _tune(self, labels, rng):
        self.weights = (0.27, 0.235, 0.205, 0.145, 0.145)
        self.nonlinear = 0.35
        self.local_ratio = 0.55
        self.ridge = 0.12

        available = self.train_indices
        if len(available) < 4096:
            return
        m = min(16384, (int(len(available) * 0.78) // 32) * 32)
        v = min(4096, ((len(available) - m) // 32) * 32)
        if v < 32:
            return
        indices = rng.choice(available, m + v, replace=False)
        indices = torch.as_tensor(
            indices, device=self.device, dtype=torch.long
        )
        train = indices[:m]
        valid = indices[m:]
        y = labels[train]
        target = labels[valid].argmax(1)
        views = []

        for j, bank in enumerate(self.banks):
            stats = self.statistics[j]
            b = bank.index_select(1, train).contiguous()
            sb = tuple(z.index_select(1, train) for z in stats[2:])
            first = torch.empty(
                (m + v, m), device=self.device, dtype=torch.float16
            )
            second = torch.empty_like(first)
            for start in range(0, m + v, 1024):
                ix = indices[start:start + 1024]
                a = bank.index_select(1, ix).contiguous()
                sa = tuple(z.index_select(1, ix) for z in stats[2:])
                f, s = self._view(a, b, sa, sb, True)
                first[start:start + len(ix)] = f
                second[start:start + len(ix)] = s
                del a, f, s
            views.append((first, second))
            del b, sb

        def combine(weights):
            first = views[0][0].float().mul_(weights[0])
            second = views[0][1].float().mul_(weights[0])
            for j in range(1, len(weights)):
                first.add_(views[j][0], alpha=weights[j])
                second.add_(views[j][1], alpha=weights[j])
            return first, second

        def evaluate(first, second, nl, ratio, lam):
            a = self._transform(first[:m].clone(), second[:m], nl, ratio)
            a.diagonal().add_(lam)
            chol, info = torch.linalg.cholesky_ex(a)
            del a
            if int(info.item()) != 0:
                return -1e20
            beta = torch.cholesky_solve(y, chol)
            del chol
            kv = self._transform(first[m:].clone(), second[m:], nl, ratio)
            scores = kv @ beta
            scores = scores / scores.square().mean(
                1, keepdim=True
            ).clamp_min(1e-8).sqrt()
            hit = (scores.argmax(1) == target).float().mean()
            logits = scores * 2.0
            correct = logits.gather(1, target[:, None]).squeeze(1)
            loss = (torch.logsumexp(logits, 1) - correct).mean()
            return float((hit - 0.070 * loss).item())

        candidates = [
            self.weights,
            (0.35, 0.255, 0.170, 0.115, 0.110),
            (0.21, 0.22, 0.275, 0.115, 0.180),
            (0.22, 0.31, 0.155, 0.175, 0.140),
            (0.22, 0.19, 0.190, 0.245, 0.155),
            (0.20, 0.20, 0.185, 0.125, 0.290),
            (0.31, 0.27, 0.240, 0.180, 0.000)
        ]
        best = -1e20
        weight_scores = []
        for weights in candidates:
            first, second = combine(weights)
            score = evaluate(first, second, 0.35, 0.55, 0.12)
            weight_scores.append(score)
            if score > best:
                best = score
                self.weights = weights
            del first, second

        order = np.argsort(weight_scores)[::-1]
        blend = np.zeros(len(self.encoders), dtype=np.float64)
        for factor, ix in zip((0.55, 0.30, 0.15), order[:3]):
            blend += factor * np.asarray(candidates[int(ix)])
        self.weights = tuple(float(w) for w in blend)
        first, second = combine(self.weights)
        best = -1e20
        for nl, ratio in (
            (0.0, 0.0),
            (0.18, 0.50),
            (0.35, 0.0),
            (0.35, 0.55),
            (0.35, 1.0),
            (0.52, 0.35),
            (0.52, 0.80),
            (0.70, 0.50),
            (0.82, 0.85)
        ):
            for lam in (0.035, 0.14, 0.50):
                score = evaluate(first, second, nl, ratio, lam)
                if score > best:
                    best = score
                    self.nonlinear = nl
                    self.local_ratio = ratio
                    self.ridge = lam
        del first, second, views

    def _layout(self, y, rng):
        self.groups = []
        self.valid_groups = []
        self.train_indices = []
        self.valid_indices = []
        self.slices = []
        self.source = []
        self.class_counts = np.bincount(y, minlength=self.classes)
        nval = min(4096, self.n // 10) if self.n >= 4096 else 0
        position = 0
        valid_source = []
        valid_lengths = []

        for c in range(self.classes):
            ix = np.flatnonzero(y == c)
            rng.shuffle(ix)
            nv = min(max(0, len(ix) - 1), int(round(len(ix) * nval / self.n)))
            train = ix[nv:]
            valid_source.append(ix[:nv])
            valid_lengths.append(nv)
            size = max(32, ((len(train) + 31) // 32) * 32)
            self.slices.append(slice(position, position + size))
            self.groups.append(slice(position, position + len(train)))
            self.train_indices.extend(range(position, position + len(train)))
            self.source.append((position, train))
            position += size

        self.train_end = position
        offset = 0
        for ix, nv in zip(valid_source, valid_lengths):
            self.valid_groups.append(
                slice(position + offset, position + offset + nv)
            )
            self.source.append((position + offset, ix))
            offset += nv
        self.nvalid = offset
        self.valid_indices = np.arange(position, position + offset, dtype=np.int64)
        if offset:
            valid_size = ((offset + 31) // 32) * 32
            self.slices.append(slice(position, position + valid_size))
            position += valid_size
        self.padded = position
        self.train_indices = np.asarray(self.train_indices, dtype=np.int64)
        self.real_indices = np.concatenate(
            (self.train_indices, self.valid_indices)
        )
        self.active = torch.zeros(
            self.padded, dtype=torch.float32, device=self.device
        )
        self.active[
            torch.as_tensor(self.real_indices, device=self.device)
        ] = 1.0

    def _build_gram(self):
        lower = []
        for i, si in enumerate(self.slices):
            row = []
            for j in range(i + 1):
                sj = self.slices[j]
                k = self._kernel(si, sj)
                if i == j:
                    k = (k + k.T) * 0.5
                    k.diagonal().copy_(self.active[si])
                row.append(k)
            lower.append(row)
        return lower

    def _pair_fit(self, k, nleft, nright):
        size = nleft + nright
        y = k.new_ones((size, 1))
        y[nleft:] = -1.0
        k.add_(0.035)
        k.diagonal().add_(self.pair_ridge)
        chol, info = torch.linalg.cholesky_ex(k)
        if int(info.item()) != 0:
            raise RuntimeError("Pairwise kernel factorization failed")
        return torch.cholesky_solve(y, chol).flatten()

    def _pairwise(self, lower):
        c = self.classes
        self.pair_ridge = max(0.08, self.ridge)
        self.pair_coef = torch.zeros(
            (self.padded, c), dtype=torch.float32, device=self.device
        )
        self.pair_bias = torch.zeros(
            (c, c), dtype=torch.float32, device=self.device
        )
        validation = torch.zeros(
            (self.nvalid, c, c), dtype=torch.float32, device=self.device
        )
        if self.nvalid:
            vrow = lower[-1]
            vv = vrow[-1][:self.nvalid, :self.nvalid]
        for i in range(c):
            gi = self.groups[i]
            ni = gi.stop - gi.start
            vi = self.valid_groups[i]
            nvi = vi.stop - vi.start
            oi = vi.start - self.train_end
            if ni == 0:
                continue
            for j in range(i):
                gj = self.groups[j]
                nj = gj.stop - gj.start
                vj = self.valid_groups[j]
                nvj = vj.stop - vj.start
                oj = vj.start - self.train_end
                if nj == 0:
                    continue

                a = lower[i][i][:ni, :ni]
                b = lower[j][j][:nj, :nj]
                cross = lower[i][j][:ni, :nj]
                ntrain = ni + nj
                k = a.new_empty((ntrain, ntrain))
                k[:ni, :ni] = a
                k[ni:, ni:] = b
                k[:ni, ni:] = cross
                k[ni:, :ni] = cross.T

                if self.nvalid:
                    beta = self._pair_fit(k, ni, nj)
                    pred = vrow[i][:self.nvalid, :ni] @ beta[:ni]
                    pred.add_(vrow[j][:self.nvalid, :nj] @ beta[ni:])
                    pred.add_(0.035 * beta.sum())
                    validation[:, i, j] = pred
                    validation[:, j, i] = -pred
                    del pred, beta, k

                    li = ni + nvi
                    lj = nj + nvj
                    total = li + lj
                    k = a.new_empty((total, total))
                    ti = slice(0, ni)
                    wi = slice(ni, li)
                    tj = slice(li, li + nj)
                    wj = slice(li + nj, total)
                    ri = slice(oi, oi + nvi)
                    rj = slice(oj, oj + nvj)

                    k[ti, ti] = a
                    k[tj, tj] = b
                    k[ti, tj] = cross
                    k[tj, ti] = cross.T
                    k[wi, ti] = vrow[i][ri, :ni]
                    k[ti, wi] = k[wi, ti].T
                    k[wi, tj] = vrow[j][ri, :nj]
                    k[tj, wi] = k[wi, tj].T
                    k[wj, ti] = vrow[i][rj, :ni]
                    k[ti, wj] = k[wj, ti].T
                    k[wj, tj] = vrow[j][rj, :nj]
                    k[tj, wj] = k[wj, tj].T
                    k[wi, wi] = vv[ri, ri]
                    k[wj, wj] = vv[rj, rj]
                    k[wi, wj] = vv[ri, rj]
                    k[wj, wi] = vv[rj, ri]

                    beta = self._pair_fit(k, li, lj)
                    self.pair_coef[gi, j] = beta[ti]
                    self.pair_coef[vi, j] = beta[wi]
                    self.pair_coef[gj, i] = -beta[tj]
                    self.pair_coef[vj, i] = -beta[wj]
                else:
                    beta = self._pair_fit(k, ni, nj)
                    self.pair_coef[gi, j] = beta[:ni]
                    self.pair_coef[gj, i] = -beta[ni:]

                bias = 0.035 * beta.sum()
                self.pair_bias[i, j] = bias
                self.pair_bias[j, i] = -bias
                del k, beta

        return validation

    def _solve(self, lower, labels):
        count = len(self.slices)
        rhs = [labels[s].clone() for s in self.slices]
        validation = None
        for j in range(count):
            if self.nvalid and j == count - 1:
                validation = (
                    labels[self.slices[j]][:self.nvalid]
                    - rhs[j][:self.nvalid]
                ).clone()

            diagonal = lower[j][j]
            diagonal.diagonal().add_(self.ridge)
            diagonal = 0.5 * (diagonal + diagonal.T)
            chol, info = torch.linalg.cholesky_ex(diagonal)
            if int(info.item()) != 0:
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

        for j in range(count - 1, -1, -1):
            rhs[j] = torch.linalg.solve_triangular(
                lower[j][j].T, rhs[j], upper=True
            )
            for i in range(j):
                rhs[i].addmm_(
                    lower[j][i].T, rhs[j], alpha=-1.0
                )
            lower[j].clear()

        return torch.cat(rhs, 0).contiguous(), validation

    def _fusion(self, scores, pair, strength, temperature, prior):
        centered = scores - scores.mean(1, keepdim=True)
        scale = centered.square().sum(1, keepdim=True).sqrt().clamp_min(0.12)
        normalized = centered / scale
        if strength:
            probability = (normalized / temperature).softmax(1)
            adjustment = torch.bmm(
                pair, probability[:, :, None]
            ).squeeze(-1)
            normalized = normalized + strength * adjustment
        if prior:
            normalized = normalized + prior * self.log_prior
        return normalized

    def _calibrate(self, scores, pair, labels):
        self.strength = 0.25
        self.temperature = 0.11
        self.prior = 0.0
        if scores is None or self.nvalid < 256:
            return
        target = labels[self.train_end:self.train_end + self.nvalid].argmax(1)
        best = -1e20
        candidates = []
        for temperature in (0.065, 0.125, 0.22):
            for strength in (0.0, 0.12, 0.25, 0.45, 0.75, 1.10):
                if strength == 0.0 and temperature != 0.065:
                    continue
                base = self._fusion(scores, pair, strength, temperature, 0.0)
                for prior in (-0.045, -0.022, 0.0, 0.022):
                    s = base + prior * self.log_prior
                    hit = (s.argmax(1) == target).float().mean()
                    sn = s - s.mean(1, keepdim=True)
                    sn = sn / sn.square().sum(
                        1, keepdim=True
                    ).clamp_min(1e-8).sqrt()
                    logits = sn * 11.0
                    correct = logits.gather(1, target[:, None]).squeeze(1)
                    loss = (torch.logsumexp(logits, 1) - correct).mean()
                    value = float((hit - 0.055 * loss).item())
                    candidates.append((value, strength, temperature, prior))
                    if value > best:
                        best = value
        candidates.sort(reverse=True)
        selected = candidates[:5]
        weights = np.asarray([0.36, 0.25, 0.18, 0.13, 0.08])
        self.strength = float(sum(
            w * x[1] for w, x in zip(weights, selected)
        ))
        self.temperature = float(sum(
            w * x[2] for w, x in zip(weights, selected)
        ))
        self.prior = float(sum(
            w * x[3] for w, x in zip(weights, selected)
        ))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self._setup()
        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        y_train = np.asarray(y_train, dtype=np.int64)
        self.n = len(y_train)
        self.classes = int(y_train.max()) + 1

        self._layout(y_train, rng)
        counts = torch.as_tensor(
            self.class_counts, device=self.device, dtype=torch.float32
        ).clamp_min(1.0)
        self.log_prior = counts.log()
        self.log_prior.sub_(self.log_prior.mean())

        self._learn(X_train, rng, generator)
        if self.device == "cuda":
            torch.cuda.empty_cache()

        self.banks = [
            torch.zeros(
                (self.bins, self.padded, width),
                dtype=torch.int8, device=self.device
            )
            for width in self.widths
        ]
        labels = torch.zeros(
            (self.padded, self.classes), dtype=torch.float32, device=self.device
        )
        source = np.concatenate([ix for _, ix in self.source])
        destination = np.concatenate([
            np.arange(pos, pos + len(ix), dtype=np.int64)
            for pos, ix in self.source
        ])
        rows = torch.as_tensor(destination, device=self.device)
        y = torch.as_tensor(y_train[source], device=self.device)
        labels[rows, y] = 1.0
        labels.sub_(self.active[:, None] / self.classes)

        for start in range(0, self.n, 48):
            end = min(start + 48, self.n)
            features = self._encode(X_train[source[start:end]])
            dst = rows[start:end]
            for bank, x in zip(self.banks, features):
                q = self._quantize(x).transpose(0, 1).contiguous()
                bank.index_copy_(1, dst, q)
                del q
            del features, x

        self.statistics = [self._stats(bank) for bank in self.banks]
        if self.device == "cuda":
            torch.cuda.empty_cache()
        self._tune(labels, rng)
        if self.device == "cuda":
            torch.cuda.empty_cache()

        lower = self._build_gram()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        pair_validation = self._pairwise(lower)
        if self.device == "cuda":
            torch.cuda.empty_cache()
        self.coef, validation = self._solve(lower, labels)
        del lower
        self._calibrate(validation, pair_validation, labels)

        self.pair_order = torch.as_tensor(
            np.concatenate([
                np.concatenate((
                    np.arange(g.start, g.stop, dtype=np.int64),
                    np.arange(v.start, v.stop, dtype=np.int64)
                ))
                for g, v in zip(self.groups, self.valid_groups)
            ]),
            device=self.device, dtype=torch.long
        )
        self.pair_coef = self.pair_coef.index_select(
            0, self.pair_order
        ).contiguous()
        self.pair_slices = []
        position = 0
        for count in self.class_counts:
            stop = position + int(count)
            self.pair_slices.append(slice(position, stop))
            position = stop

        del pair_validation, validation, labels
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    def _predict_block(self, X):
        features = self._encode(X)
        query = [
            self._quantize(x).transpose(0, 1).contiguous()
            for x in features
        ]
        del features
        stats = [
            self._query_stats(q, s)
            for q, s in zip(query, self.statistics)
        ]
        kernel = torch.empty(
            (len(X), self.padded), dtype=torch.float32, device=self.device
        )
        for start in range(0, self.padded, 32768):
            section = slice(start, min(start + 32768, self.padded))
            kernel[:, section] = self._kernel(
                None, section, query, stats
            )

        scores = kernel @ self.coef
        if self.strength > 0.0:
            ordered = kernel.index_select(1, self.pair_order)
            contributions = torch.empty(
                (len(X), self.classes, self.classes),
                dtype=torch.float32, device=self.device
            )
            for i, section in enumerate(self.pair_slices):
                contributions[:, i] = (
                    ordered[:, section] @ self.pair_coef[section]
                )
            pair = (
                contributions - contributions.transpose(1, 2)
                + self.pair_bias
            )
        else:
            pair = None
        scores = self._fusion(
            scores, pair, self.strength, self.temperature, self.prior
        )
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
            outputs.append(self._predict_block(a)[:size])
        return torch.cat(outputs).cpu().numpy()
