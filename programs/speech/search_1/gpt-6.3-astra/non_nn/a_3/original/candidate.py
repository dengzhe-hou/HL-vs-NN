import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-10)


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


def _moving_average(x, radius):
    a = torch.cat((
        x[:, :1].expand(-1, radius, -1),
        x,
        x[:, -1:].expand(-1, radius, -1)
    ), 1)
    c = torch.cat((torch.zeros_like(a[:, :1]), a.cumsum(1)), 1)
    width = 2 * radius + 1
    return (c[:, width:] - c[:, :-width]) / width


def _patch_basis(f, t, kf, kt, device):
    a = _dct(f, kf, device)
    b = _dct(t, kt, device)
    return (
        a[:, None, :, None] * b[None, :, None, :]
    ).reshape(kf * kt, f * t)[1:].T.contiguous()


def _frequency_weights(n, size, stride, bins, width, device):
    p = (torch.arange(n, device=device, dtype=torch.float32) * stride +
         0.5 * (size - 1)) / 63.0
    c = torch.linspace(0.10, 0.90, bins, device=device)
    w = (-0.5 * ((p[None, :] - c[:, None]) / width).square()).exp()
    return w / w.sum(1, keepdim=True)


class _Fisher:
    def __init__(self, mixtures, dimension, bins, second, temperature):
        self.k = mixtures
        self.d = dimension
        self.bins = bins
        self.second = second
        self.temperature = temperature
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
        x.div_(std)
        cov = x.T @ x / x.shape[0]
        values, vectors = torch.linalg.eigh(cov)
        values = values[-self.d:].clamp_min(0.025)
        rotate = vectors[:, -self.d:] / values.sqrt()[None, :]
        self.proj = (rotate / std[:, None]).contiguous()
        z = (x @ rotate).contiguous()
        del x, cov, vectors, rotate
        n = z.shape[0]
        initial = torch.randperm(n, generator=generator, device=z.device)[:self.k]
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
            dead = count < 8
            replacement = torch.randint(
                n, (self.k,), device=z.device, generator=generator
            )
            self.mu = torch.where(dead[:, None], z[replacement], mu)
            self.var = torch.where(dead[:, None], torch.ones_like(var), var)
            count = count.clamp_min(8.0)
            self.pi = count / count.sum()

        self._prepare()

    def _normalize(self, fv):
        fv = fv.sign() * fv.abs().clamp_min(1e-15).sqrt()
        magnitude = fv.square().sum(-1, keepdim=True).clamp_min(1e-9)
        fv = fv * magnitude.pow(-0.125)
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
            fv = torch.cat((first, second), dim=-1)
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
        filters = torch.minimum(slopes[:, :-1], 1.0 - slopes[:, 1:]).clamp_min(0)
        self.filters = filters.reshape(-1, 257).T.contiguous()
        self.nwarp = len(factors)
        self.warp_weight = torch.tensor(
            [0.135, 0.215, 0.30, 0.215, 0.135],
            device=d, dtype=torch.float32
        )
        self.time = (torch.arange(100, device=d, dtype=torch.float32) + 0.5) / 100
        self.grid = (torch.arange(72, device=d, dtype=torch.float32) + 0.5) / 72
        self.offset_b = torch.tensor([-6, -2, 0, 2, 6], device=d)
        self.offset_d = torch.tensor([-15, -10, -6, -3, 0, 3, 6, 10, 15], device=d)
        self.offset_e = torch.tensor([-12, -7, -4, -2, 0, 2, 4, 7, 12], device=d)
        self.mod_dct = _dct(9, 6, d)
        self.mod_wide = _dct(9, 7, d)
        self.patch_basis = _patch_basis(16, 13, 8, 6, d)
        self.wide_basis = _patch_basis(24, 21, 9, 7, d)
        self.freq_weights = _frequency_weights(13, 16, 4, 4, 0.165, d)
        self.wide_freq_weights = _frequency_weights(11, 24, 4, 5, 0.125, d)
        self.centers = {
            4: torch.linspace(0.095, 0.905, 4, device=d),
            5: torch.linspace(0.065, 0.935, 5, device=d),
            6: torch.linspace(0.045, 0.955, 6, device=d)
        }
        self.grid_weights = (
            -0.5 * ((self.grid[None, :] - self.centers[6][:, None]) / 0.138).square()
        ).exp()
        self.grid_weights /= self.grid_weights.sum(1, keepdim=True)
        self.encoders = [
            _Fisher(128, 40, 5, True, 1.35),
            _Fisher(96, 48, 4, True, 1.45),
            _Fisher(64, 32, 20, False, 1.35),
            _Fisher(64, 40, 4, True, 1.45),
            _Fisher(40, 24, 30, False, 1.30),
            _Fisher(96, 48, 6, False, 1.40)
        ]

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
        snr = (e - noise * 0.85).clamp_min(0) / (e + noise * 1.5 + peak * 0.002)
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

        local = _moving_average(mel, 8).clamp_min(0)
        compressed = torch.log1p(
            3.0 * mel / (0.65 * local + 0.35 * background + floor * 6.0)
        )
        compressed = compressed - (
            compressed * activity[:, :, None]
        ).sum(1, keepdim=True)

        band_peak = mel.kthvalue(93, dim=1, keepdim=True).values
        denominator = band_peak + 2.0 * background + 12.0 * floor
        foreground = (mel - 0.8 * background).clamp_min(0)
        presence = (foreground / denominator).clamp_max(2.0).sqrt().mean(-1)
        presence = _moving_average(presence[:, :, None], 2).squeeze(-1)
        presence = presence.clamp_min(0.0) + 0.014
        presence = presence / presence.sum(1, keepdim=True)
        alternate = 0.48 * activity + 0.52 * presence
        acdf = alternate.cumsum(1) - 0.5 * alternate
        apos = 0.52 * position + 0.40 * acdf + 0.08 * self.time[None, :]

        enhanced = torch.log1p(
            12.0 * foreground /
            (0.20 * band_peak + 0.55 * background + 16.0 * floor)
        )
        enhanced -= (enhanced * alternate[:, :, None]).sum(1, keepdim=True)
        contrast = 0.50 * normalized + 0.65 * enhanced + 0.25 * compressed

        return cep, normalized, compressed, activity, position, alternate, apos, contrast

    def _resample(self, x, position):
        grid = self.grid[None, :].expand(len(x), -1).contiguous()
        upper = torch.searchsorted(position.contiguous(), grid).clamp(1, 99)
        lower = upper - 1
        left = position.gather(1, lower)
        right = position.gather(1, upper)
        frac = ((grid - left) / (right - left).clamp_min(1e-5)).clamp(0, 1)
        a = x.gather(1, lower[:, :, None].expand(-1, -1, x.shape[-1]))
        b = x.gather(1, upper[:, :, None].expand(-1, -1, x.shape[-1]))
        return a + (b - a) * frac[:, :, None]

    def _patches(self, x, width, length, basis, floor):
        x = x.transpose(1, 2)
        radius = length // 2
        x = torch.cat((
            x[:, :, :1].expand(-1, -1, radius),
            x,
            x[:, :, -1:].expand(-1, -1, radius)
        ), dim=2)
        patches = x.unfold(1, width, 4).unfold(2, length, 2)
        coefficients = patches.contiguous().flatten(3) @ basis
        contrast = coefficients.square().mean(-1, keepdim=True)
        return coefficients / (contrast + floor).sqrt()

    def _descriptors(self, front, index):
        cep, normalized, compressed, activity, position, alternate, apos, contrast = front
        if index == 0:
            a = cep[:, :, :26]
            dx = _delta(a)
            return torch.cat((a, dx, _delta(dx)), -1)
        if index == 1:
            return _shift_stack(cep[:, :, :22], self.offset_b)
        if index == 2:
            return self._patches(normalized, 16, 13, self.patch_basis, 0.35)
        if index == 3:
            a = compressed @ self.dct[:20].T
            a = 0.60 * a + 0.40 * cep[:, :, :20]
            stack = _shift_stack(a, self.offset_d).reshape(
                a.shape[0], a.shape[1], 9, 20
            )
            return (self.mod_dct @ stack).flatten(2)
        if index == 4:
            return self._patches(contrast, 24, 21, self.wide_basis, 0.25)
        a = contrast @ self.dct[:24].T
        a = self._resample(a, apos)
        stack = _shift_stack(a, self.offset_e).reshape(
            a.shape[0], a.shape[1], 9, 24
        )
        return (self.mod_wide @ stack).flatten(2)

    def _temporal(self, activity, position, count, patch=False):
        if patch:
            activity = activity[:, ::2]
            position = position[:, ::2]
        width = {4: 0.215, 5: 0.181, 6: 0.139}[count]
        distance = position[:, None, :] - self.centers[count][None, :, None]
        w = (-0.5 * (distance / width).square()).exp()
        w = w * activity[:, None, :].pow(0.68 if count == 6 else 0.80)
        return w / w.sum(-1, keepdim=True).clamp_min(1e-8)

    def _learn(self, X, rng, generator):
        n = min(6144, len(X))
        indices = rng.choice(len(X), n, replace=False)
        samples = [[] for _ in self.encoders]
        for start in range(0, n, 64):
            idx = indices[start:start + 64]
            mel = self._spectra(X[idx])
            warp = torch.randint(
                self.nwarp, (len(idx),), device=self.device, generator=generator
            )
            mel = mel[torch.arange(len(idx), device=self.device), warp]
            front = self._frontend(mel)
            for j in range(len(self.encoders)):
                descriptors = self._descriptors(front, j)
                activity = front[5] if j >= 4 else front[3]
                if j in (2, 4):
                    prob = activity[:, ::2].pow(0.75)
                    times = torch.multinomial(
                        prob, 72, replacement=True, generator=generator
                    )
                    freq = torch.randint(
                        descriptors.shape[1], times.shape,
                        device=self.device, generator=generator
                    )
                    rows = torch.arange(len(idx), device=self.device)[:, None]
                    selected = descriptors[rows, freq, times]
                elif j == 5:
                    selected = descriptors[:, ::2]
                else:
                    times = torch.multinomial(
                        activity.pow(0.75), 56, replacement=False,
                        generator=generator
                    )
                    selected = descriptors.gather(
                        1, times[:, :, None].expand(-1, -1, descriptors.shape[-1])
                    )
                samples[j].append(selected.flatten(0, 1).contiguous())
                del selected, descriptors
        for j, encoder in enumerate(self.encoders):
            x = torch.cat(samples[j], 0)
            samples[j].clear()
            encoder.fit(x, generator)
            del x

    def _encode(self, X):
        b = len(X)
        mel = self._spectra(X)
        front = self._frontend(mel.reshape(-1, 100, 64))
        activity, position, alternate, apos = front[3:7]
        t5 = self._temporal(activity, position, 5)
        t4 = self._temporal(activity, position, 4)
        tp = self._temporal(activity, position, 5, True)
        tw = self._temporal(alternate, apos, 6, True)
        tg = self.grid_weights[None, :, :].expand(b * self.nwarp, -1, -1)
        outputs = []
        for j, encoder in enumerate(self.encoders):
            descriptors = self._descriptors(front, j)
            if j == 2:
                fv = encoder.encode_patches(descriptors, tp, self.freq_weights)
            elif j == 4:
                fv = encoder.encode_patches(descriptors, tw, self.wide_freq_weights)
            elif j == 5:
                fv = encoder.encode(descriptors, tg)
            else:
                fv = encoder.encode(descriptors, t5 if j == 0 else t4)
            fv = fv.reshape(b, self.nwarp, -1)
            combined = (fv * self.warp_weight[None, :, None]).sum(1)
            outputs.append(_unit(combined))
            del descriptors, fv, combined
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

    def _kernel_transform(self, k, nonlinear):
        if nonlinear == 0.0:
            return k
        square = k.square()
        square.mul_(0.80).addcmul_(k, k.square(), value=0.20)
        k.mul_(1.0 - nonlinear).add_(square, alpha=nonlinear)
        return k

    def _train_similarity(self, left, right):
        result = None
        for j, weight in enumerate(self.weights):
            view = self._training_view(j, left, right)
            if result is None:
                result = view.mul_(weight)
            else:
                result.add_(view, alpha=weight)
            del view
        return result

    def _train_kernel(self, left, right):
        return self._kernel_transform(
            self._train_similarity(left, right), self.nonlinear
        )

    def _objective(self, scores, target):
        centered = scores - scores.mean(1, keepdim=True)
        scale = centered.amax(1).mean().clamp_min(0.01)
        logits = centered * (9.0 / scale)
        loss = torch.logsumexp(logits, 1) - logits.gather(
            1, target[:, None]
        ).squeeze(1)
        correct = (scores.argmax(1) == target).float()
        return (correct - 0.085 * loss.clamp_max(10.0)).mean()

    def _tune(self, labels):
        n = self.n
        self.weights = (0.24, 0.21, 0.19, 0.13, 0.12, 0.11)
        self.nonlinear = 0.38
        self.ridge = 0.18
        if n < 4096:
            return
        m = min(20480, (int(n * 0.72) // 32) * 32)
        v = min(5120, ((n - m) // 32) * 32)
        if v < 32:
            return
        y = labels[:m]
        target = labels[m:m + v].argmax(1)
        views = []
        for j in range(len(self.encoders)):
            view = torch.empty(
                (m + v, m), device=self.device, dtype=torch.float16
            )
            for start in range(0, m + v, 2048):
                end = min(m + v, start + 2048)
                view[start:end] = self._training_view(
                    j, slice(start, end), slice(0, m)
                )
            views.append(view)

        candidates = [
            (0.24, 0.21, 0.19, 0.13, 0.12, 0.11),
            (0.31, 0.27, 0.24, 0.18, 0.00, 0.00),
            (0.27, 0.24, 0.21, 0.15, 0.07, 0.06),
            (0.32, 0.22, 0.14, 0.12, 0.10, 0.10),
            (0.19, 0.20, 0.25, 0.10, 0.17, 0.09),
            (0.20, 0.23, 0.15, 0.17, 0.09, 0.16),
            (0.18, 0.18, 0.17, 0.12, 0.18, 0.17),
            (0.22, 0.22, 0.17, 0.12, 0.09, 0.18)
        ]

        def combine(weights):
            k = views[0].float().mul_(weights[0])
            for j in range(1, len(weights)):
                if weights[j] != 0:
                    k.add_(views[j], alpha=weights[j])
            return k

        def evaluate(k, nl, lam):
            a = self._kernel_transform(k[:m].clone(), nl)
            a.diagonal().fill_(1.0 + lam)
            lower, info = torch.linalg.cholesky_ex(a)
            del a
            if int(info.item()) != 0:
                return -1e10
            beta = torch.cholesky_solve(y, lower)
            del lower
            kv = self._kernel_transform(k[m:].clone(), nl)
            return float(self._objective(kv @ beta, target).item())

        results = []
        for weights in candidates:
            k = combine(weights)
            results.append(evaluate(k, 0.38, 0.18))
            del k

        order = np.argsort(results)[::-1]
        best = candidates[int(order[0])]
        second = candidates[int(order[1])]
        self.weights = tuple(
            0.68 * a + 0.22 * b + 0.10 * c
            for a, b, c in zip(best, second, candidates[0])
        )
        k = combine(self.weights)
        del views
        best_score = -1e10
        for nl in (0.0, 0.18, 0.35, 0.50, 0.65, 0.80):
            for lam in (0.035, 0.16, 0.55):
                score = evaluate(k, nl, lam)
                if score > best_score:
                    best_score = score
                    self.nonlinear = nl
                    self.ridge = lam

    def _solve(self, labels, validation_start):
        block = 4096
        slices = [
            slice(i, min(i + block, self.padded))
            for i in range(0, self.padded, block)
        ]
        count = len(slices)
        lower = [[None] * (i + 1) for i in range(count)]
        rhs = [labels[s].clone() for s in slices]
        validation = None

        for i, si in enumerate(slices):
            for j in range(i + 1):
                sj = slices[j]
                k = self._train_kernel(si, sj)
                if i == j:
                    k.diagonal().add_(self.ridge)
                lower[i][j] = k
        del k

        for j in range(count):
            if slices[j].start == validation_start:
                residual = torch.cat(rhs[j:], 0)[:self.n - validation_start]
                validation = labels[validation_start:self.n] - residual
                del residual
            diagonal = lower[j][j]
            diagonal = 0.5 * (diagonal + diagonal.T)
            chol, info = torch.linalg.cholesky_ex(diagonal)
            if int(info.item()) != 0:
                raise RuntimeError("Kernel Cholesky factorization failed")
            lower[j][j] = chol
            del diagonal
            rhs[j] = torch.linalg.solve_triangular(chol, rhs[j], upper=False)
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
        return torch.cat(rhs, 0).contiguous(), validation

    def _svm_kernel(self):
        n = self.padded
        kernel = torch.empty(
            (n, n), dtype=torch.float16, device=self.device
        )
        block = 4096
        for i in range(0, n, block):
            si = slice(i, min(i + block, n))
            for j in range(0, i + 1, block):
                sj = slice(j, min(j + block, n))
                a = self._train_similarity(si, sj)
                a = self._kernel_transform(a, self.svm_nonlinear)
                a.add_(self.svm_bias)
                kernel[si, sj] = a
                if i != j:
                    kernel[sj, si] = a.T
                del a
        kernel.diagonal().fill_(1.0 + self.svm_bias)
        return kernel

    def _dual_svm(self, kernel, onehot, ntrain, penalty, epochs, rng):
        n = self.n
        c = self.classes
        alpha = torch.zeros((ntrain, c), device=self.device, dtype=torch.float32)
        scores = torch.zeros((n, c), device=self.device, dtype=torch.float32)
        diagonal = float(np.float16(1.0 + self.svm_bias))
        divisor = diagonal + penalty
        ranks = torch.arange(1, c + 1, device=self.device, dtype=torch.float32)
        factor = diagonal / (divisor + diagonal * ranks)
        v = scores.new_empty(c)
        new = scores.new_empty(c)
        diff = scores.new_empty(c)
        row = scores.new_empty(n)
        for epoch in range(epochs):
            order = rng.permutation(ntrain)
            for index in order:
                i = int(index)
                old = alpha[i]
                target = onehot[i]
                torch.add(scores[i], old, alpha=-diagonal, out=v)
                true_score = torch.dot(v, target)
                v.sub_(true_score).add_(1.0).add_(target, alpha=-2.0)
                ordered = torch.sort(v, descending=True).values
                threshold = (ordered.cumsum(0) * factor).amax().clamp_min_(0)
                v.sub_(threshold).clamp_min_(0).div_(divisor)
                torch.mul(target, v.sum(), out=new)
                new.sub_(v)
                torch.sub(new, old, out=diff)
                old.copy_(new)
                row.copy_(kernel[i, :n])
                scores.addcmul_(row[:, None], diff[None, :])
        return alpha, scores

    def _select_blend(self, ridge_scores, svm_scores, targets, counts):
        ridge_scores = ridge_scores - ridge_scores.mean(1, keepdim=True)
        svm_scores = svm_scores - svm_scores.mean(1, keepdim=True)
        rscale = ridge_scores.amax(1).mean().clamp_min(1e-3)
        sscale = svm_scores.amax(1).mean().clamp_min(1e-3)
        ratio = float((rscale / sscale).item())
        svm_scores = svm_scores * ratio
        relative = counts.clamp_min(1) / counts.float().mean()
        best = -1e10
        selected = (0.0, 0.0)
        for blend in (0.0, 0.20, 0.35, 0.50, 0.65, 0.80, 1.0):
            scores = ridge_scores * (1.0 - blend) + svm_scores * blend
            for exponent in (0.0, 0.04, 0.08, 0.13, 0.19, 0.26):
                adjusted = scores * relative.pow(-exponent)[None, :]
                score = float(self._objective(adjusted, targets).item())
                if score > best:
                    best = score
                    selected = (blend, exponent)
        return best, selected[0], selected[1], ratio

    def _fit_margin(self, labels, validation, validation_start, rng):
        self.blend = 0.0
        self.svm_coef = None
        self.svm_scale = 1.0
        self.class_scale = torch.ones(
            self.classes, dtype=torch.float32, device=self.device
        )
        if validation is None or self.device != "cuda":
            return
        self.svm_nonlinear = min(0.52, max(0.14, 0.65 * self.nonlinear + 0.08))
        self.svm_bias = 0.001953125
        onehot = torch.zeros(
            (self.n, self.classes), dtype=torch.float32, device=self.device
        )
        onehot.scatter_(1, labels[:self.n].argmax(1, keepdim=True), 1.0)
        kernel = self._svm_kernel()
        target = onehot[validation_start:].argmax(1)
        counts = onehot[:validation_start].sum(0)
        best = -1e10
        selected_penalty = 0.35
        selected_exponent = 0.0
        for penalty in (0.22, 0.85):
            alpha, scores = self._dual_svm(
                kernel, onehot, validation_start, penalty, 4, rng
            )
            result = self._select_blend(
                validation, scores[validation_start:], target, counts
            )
            score, blend, exponent, ratio = result
            if score > best:
                best = score
                self.blend = blend
                self.svm_scale = ratio
                selected_penalty = penalty
                selected_exponent = exponent
            del alpha, scores

        counts = onehot.sum(0)
        self.class_scale = (
            counts.clamp_min(1) / counts.float().mean()
        ).pow(-selected_exponent)
        if self.blend > 0:
            alpha, scores = self._dual_svm(
                kernel, onehot, self.n, selected_penalty, 7, rng
            )
            self.svm_coef = torch.zeros_like(labels)
            self.svm_coef[:self.n] = alpha
            del alpha, scores
        del kernel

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
        self._learn(X_train, rng, generator)
        if self.device == "cuda":
            torch.cuda.empty_cache()

        order = rng.permutation(self.n)
        self.banks = [
            torch.zeros(
                (self.padded, enc.size), dtype=torch.int8, device=self.device
            )
            for enc in self.encoders
        ]
        for start in range(0, self.n, 64):
            end = min(start + 64, self.n)
            features = self._encode(X_train[order[start:end]])
            for bank, x in zip(self.banks, features):
                bank[start:end] = self._quantize(x)
            del features, x

        self.statistics = [self._stats(bank, self.n) for bank in self.banks]
        labels = torch.zeros(
            (self.padded, self.classes), dtype=torch.float32, device=self.device
        )
        y = torch.as_tensor(
            np.asarray(y_train)[order], dtype=torch.long, device=self.device
        )
        labels[:self.n].scatter_(1, y[:, None], 1.0)
        labels[:self.n].sub_(1.0 / self.classes)
        if self.device == "cuda":
            torch.cuda.empty_cache()
        self._tune(labels)
        if self.device == "cuda":
            torch.cuda.empty_cache()

        validation_start = -1
        if self.n >= 16384:
            validation_start = ((self.n - min(8192, self.n // 6)) // 4096) * 4096

        self.coef, validation = self._solve(labels, validation_start)
        if self.device == "cuda":
            torch.cuda.empty_cache()

        self._fit_margin(labels, validation, validation_start, rng)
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
        margin = torch.zeros_like(scores) if self.svm_coef is not None else None
        for start in range(0, self.padded, 8192):
            section = slice(start, min(start + 8192, self.padded))
            kernel = None
            for j, weight in enumerate(self.weights):
                sb = tuple(z[section] for z in self.statistics[j][2:])
                view = self._similarity(
                    query[j], self.banks[j][section], stats[j], sb
                )
                if kernel is None:
                    kernel = view.mul_(weight)
                else:
                    kernel.add_(view, alpha=weight)
                del view
            if margin is not None:
                mk = self._kernel_transform(kernel.clone(), self.svm_nonlinear)
                mk.add_(self.svm_bias)
                margin.addmm_(mk, self.svm_coef[section])
                del mk
            kernel = self._kernel_transform(kernel, self.nonlinear)
            scores.addmm_(kernel, self.coef[section])

        scores.sub_(scores.mean(1, keepdim=True))
        if margin is not None:
            margin.sub_(margin.mean(1, keepdim=True))
            scores.mul_(1.0 - self.blend)
            scores.add_(margin, alpha=self.blend * self.svm_scale)
        scores.mul_(self.class_scale[None, :])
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
