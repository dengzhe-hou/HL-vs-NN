import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x / torch.linalg.vector_norm(
        x, dim=dim, keepdim=True
    ).clamp_min_(1e-7)


class _PatchDictionary:
    def __init__(self, height, width, step_t, step_f, bands,
                 components, clusters, beta, residual=False,
                 contrast=False):
        self.height = height
        self.width = width
        self.step_t = step_t
        self.step_f = step_f
        self.bands = bands
        self.components = components
        self.clusters = clusters
        self.beta = beta
        self.residual = residual
        self.contrast = contrast
        self.nt = (96 - height) // step_t + 1
        self.nf = (64 - width) // step_f + 1
        self.dim = clusters * (components if residual else bands)

    def setup(self, device):
        self.device = device
        t = (torch.arange(self.nt, device=device).float() * self.step_t
             + (self.height - 1) * 0.5)
        f = (torch.arange(self.nf, device=device).float() * self.step_f
             + (self.width - 1) * 0.5)

        tc = torch.linspace(
            max(5.0, self.height * 0.35),
            min(90.0, 95.0 - self.height * 0.35),
            10, device=device
        )
        ts = 5.6 if self.height <= 14 else 6.4
        if self.contrast:
            ts = 5.2

        pt = torch.exp(-0.5 * ((tc[:, None] - t[None]) / ts).square())
        pt.div_(pt.sum(1, keepdim=True))
        self.time_pool = pt.contiguous()

        if self.bands == 1:
            pf = torch.ones((1, self.nf), device=device)
        else:
            fc = torch.linspace(
                (self.width - 1) * 0.5,
                63.0 - (self.width - 1) * 0.5,
                self.bands, device=device
            )
            fs = 0.63 * (64 - self.width) / (self.bands - 1)
            pf = torch.exp(-0.5 * ((fc[:, None] - f[None]) / fs).square())
            pf.div_(pf.sum(1, keepdim=True))

        self.pool = (
            pt[:, None, :, None] * pf[None, :, None, :]
        ).reshape(10 * self.bands, -1).half().contiguous()

        self.patch_time = t.round().long().clamp_(0, 95)

    def patches(self, x):
        return x.unfold(1, self.height, self.step_t).unfold(
            2, self.width, self.step_f
        )

    def flatten(self, x):
        if self.width == 64 and self.height >= 20:
            x = x.reshape(*x.shape[:-2], self.height // 2, 2, 32, 2)
            x = x.mean(dim=(-1, -3))
        elif self.contrast:
            x = x.reshape(*x.shape[:-2], self.height, 32, 2).mean(-1)
        return x.flatten(-2).contiguous()

    def normalize(self, x):
        x = x.float()
        x = x - x.mean(-1, keepdim=True)
        floor = 0.18 if self.contrast else 0.35
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + floor)

    def sample(self, x, activity, count, generator):
        p = self.patches(x)
        n = len(x)
        weights = 0.30 + 0.70 * activity[:, self.patch_time]
        ti = torch.multinomial(
            weights, count, replacement=True, generator=generator
        )
        fi = torch.randint(
            self.nf, (n, count), device=self.device, generator=generator
        )
        bi = torch.arange(n, device=self.device)[:, None]
        q = self.flatten(p[bi, ti, fi])
        return self.normalize(q.reshape(n * count, -1))

    def fit(self, samples, generator):
        n, d = samples.shape
        self.mean = samples.mean(0)
        samples.sub_(self.mean)

        covariance = torch.zeros((d, d), device=self.device)
        for block in samples.split(16384):
            covariance.addmm_(block.T, block)
        covariance.div_(max(1, n - 1))

        eig, vec = torch.linalg.eigh(covariance)
        eig = eig[-self.components:].clamp_min_(1e-5)
        vec = vec[:, -self.components:]
        ridge = eig.mean() * 0.015
        exponent = -0.40 if self.residual else -0.30
        if self.contrast:
            exponent = -0.36

        self.projection = (
            vec * (eig + ridge).pow(exponent)[None]
        ).contiguous()

        z = torch.cat([
            _unit(block @ self.projection)
            for block in samples.split(16384)
        ], 0)
        del samples, covariance, eig, vec

        if len(z) > 220000:
            ix = torch.randperm(
                len(z), device=self.device, generator=generator
            )[:220000]
            z = z[ix]

        if len(z) >= self.clusters:
            ix = torch.randperm(
                len(z), device=self.device, generator=generator
            )[:self.clusters]
        else:
            ix = torch.randint(
                len(z), (self.clusters,),
                device=self.device, generator=generator
            )

        centers = z[ix].clone()
        zh = z.half()
        iterations = 28 if self.residual else 22
        ones = torch.ones(8192, device=self.device)

        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(self.clusters, device=self.device)
            ch = centers.half().T.contiguous()

            for start in range(0, len(z), 8192):
                end = min(start + 8192, len(z))
                indices = (zh[start:end] @ ch).argmax(1)
                sums.index_add_(0, indices, z[start:end])
                counts.index_add_(0, indices, ones[:end - start])

            updated = _unit(sums)
            replacements = torch.randint(
                len(z), (self.clusters,),
                device=self.device, generator=generator
            )
            centers = torch.where(
                (counts < 1)[:, None], z[replacements], updated
            )

        self.centers = centers.contiguous()
        self.centers_h = centers.T.half().contiguous()
        self.projection_h = self.projection.half()
        self.mean_h = self.mean.half()

        if self.residual:
            counts = torch.zeros(self.clusters, device=self.device)
            for block in zh.split(8192):
                prob = (block @ self.centers_h).float()
                prob.mul_(self.beta)
                counts.add_(prob.softmax(1).sum(0))
            self.prior_scale = (
                counts / counts.mean().clamp_min(1e-6)
            ).clamp_(0.2, 5.0).pow_(-0.25)

    def project(self, x):
        p = self.flatten(self.patches(x))
        p = p.reshape(len(x), self.nt * self.nf, -1)
        p = self.normalize(p)
        p = p.half().sub_(self.mean_h)
        z = (p @ self.projection_h).float()
        return _unit(z)

    def encode(self, x, activity):
        z = self.project(x)
        score = z.half() @ self.centers_h
        reliability = activity[:, self.patch_time]
        reliability = (0.28 + 0.72 * reliability).unsqueeze(-1)

        if self.residual:
            prob = (score.float() * self.beta).softmax(-1)
            prob.mul_(reliability)
            b = len(x)
            weights = (
                self.time_pool[None, :, :, None] * prob[:, None, :, :]
            )
            mass = weights.sum(2)
            weights = weights.permute(0, 1, 3, 2).reshape(
                b, 10 * self.clusters, self.nt
            )
            first = torch.bmm(weights, z).reshape(
                b, 10, self.clusters, self.components
            )
            first.sub_(mass[..., None] * self.centers)
            first.mul_(self.prior_scale[None, None, :, None])
            first.mul_(torch.rsqrt(mass[..., None] + 0.025))
            return first.flatten(2)

        score.sub_(score.amax(-1, keepdim=True))
        score.mul_(self.beta).exp_()
        norms = torch.linalg.vector_norm(
            score, dim=-1, keepdim=True, dtype=torch.float32
        ).clamp_min_(1e-7)
        weight = reliability.expand(-1, -1, self.nf).reshape(
            len(x), -1, 1
        )
        score.mul_((weight / norms).half())

        pooled = torch.matmul(self.pool, score).float()
        pooled = pooled.reshape(len(x), 10, self.bands, self.clusters)
        if self.bands > 1:
            local_norm = pooled.square().sum(-1, keepdim=True)
            pooled.mul_(torch.rsqrt(local_norm + 0.012))
        return pooled.flatten(2)


class Classifier:
    def __init__(self):
        self.device = 'cuda'
        self.batch_size = 64
        self.prediction_batch = 32
        self.views = (
            (0.000, 0.155, 1.000, 0, 1.65),
            (-0.062, 0.155, 1.000, 0, 1.00),
            (0.062, 0.155, 1.000, 0, 1.00),
            (-0.028, 0.255, 0.975, 0, 0.90),
            (0.028, 0.085, 1.025, 0, 0.90),
            (-0.095, 0.105, 1.015, 1, 0.70),
            (0.095, 0.105, 1.015, 1, 0.70),
            (0.000, 0.070, 0.975, 1, 0.90),
            (0.000, 0.215, 1.035, 1, 0.75),
        )

    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        self.short_window = torch.hann_window(240, device=d)
        bins = torch.arange(257, device=d).float() * 31.25

        lo = math.log1p(45.0 / 700.0)
        hi = math.log1p(7800.0 / 700.0)
        edges = 700.0 * (
            torch.linspace(lo, hi, 66, device=d).exp() - 1.0
        )
        slopes = (bins[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min_(0)
        filters.div_(filters.sum(1, keepdim=True).clamp_min_(1e-7))

        response = 0.012 + 3.88 * torch.sin(
            math.pi * bins / 16000.0
        ).square()
        self.filters = (filters * response[None, :]).contiguous()
        self.plain_filters = filters.contiguous()
        self.timeline = (
            torch.arange(96, device=d, dtype=torch.float32) + 0.5
        ) / 96.0
        self.freq_maps = []

        base = edges[1:-1]
        for shift, _, _, _, _ in self.views:
            modified = base * (1.0 + shift * (1.0 - base / 10000.0))
            coordinate = (
                (torch.log1p(modified / 700.0) - lo) * 65.0 / (hi - lo)
                - 1.0
            ).clamp_(0, 63)
            index = coordinate.floor().long().clamp_(0, 62)
            alpha = coordinate - index
            self.freq_maps.append((index, alpha[None, None, :]))

        offsets = torch.arange(-5, 6, device=d)
        self.smooth_index = (
            torch.arange(101, device=d)[:, None] + offsets[None, :]
        ).clamp_(0, 100)
        smooth = torch.exp(-0.5 * (offsets.float() / 2.4).square())
        self.smooth_weights = smooth / smooth.sum()

        t = torch.arange(96, device=d).float()
        smooth = torch.exp(
            -0.5 * ((t[:, None] - t[None, :]) / 7.0).square()
        )
        self.context_filter = (
            smooth / smooth.sum(1, keepdim=True)
        ).contiguous()

        self.dictionaries = [
            _PatchDictionary(12, 12, 2, 2, 6, 48, 1024, 9.5),
            _PatchDictionary(24, 24, 3, 3, 5, 80, 1536, 12.0),
            _PatchDictionary(10, 64, 1, 1, 1, 48, 96, 23.0, True),
            _PatchDictionary(28, 64, 2, 1, 1, 96, 3072, 15.0),
            _PatchDictionary(
                16, 64, 1, 1, 1, 80, 2560, 14.0, contrast=True
            ),
        ]
        for dictionary in self.dictionaries:
            dictionary.setup(d)

    def _smooth_energy(self, x):
        return (
            x[:, self.smooth_index] * self.smooth_weights
        ).sum(-1)

    def _spectrum(self, x):
        x = x.float().mul_(1.0 / 32768.0)
        x = x - x.mean(1, keepdim=True)
        power = torch.stft(
            x, n_fft=512, hop_length=160, win_length=400,
            window=self.window, center=True, pad_mode='reflect',
            return_complex=True
        ).abs().square_()
        short = torch.stft(
            x, n_fft=512, hop_length=160, win_length=240,
            window=self.short_window, center=True, pad_mode='reflect',
            return_complex=True
        ).abs().square_()
        power.mul_(0.70).add_(short, alpha=0.50)
        del short

        mel = (self.filters @ power).transpose(1, 2).contiguous()
        plain = (self.plain_filters @ power).mean(1)
        del power

        emphasized = mel.mean(2)
        energy = (
            plain / plain.amax(1, keepdim=True).clamp_min(1e-10)
            + emphasized / emphasized.amax(1, keepdim=True).clamp_min(1e-10)
        ) * 0.5
        energy = self._smooth_energy(energy)
        peak = energy.amax(1, keepdim=True).clamp_min_(1e-8)
        energy.div_(peak)
        noise_level = energy.sort(1).values[:, 12:13]
        threshold = (noise_level * 3.0 + 0.006).clamp_(0.006, 0.18)
        activity = torch.sigmoid(
            1.25 * ((energy + 1e-8).log() - threshold.log())
        )
        activity = self._smooth_energy(activity)

        sorted_mel = mel.sort(1).values
        noise = sorted_mel[:, 13:14, :]
        reference = emphasized.amax(1, keepdim=True).unsqueeze(-1)
        floor = 0.85 * noise + 0.00055 * reference + 1e-10
        logmel = torch.log1p(mel / floor).clamp_(0, 12.0)

        band_peak = sorted_mel[:, 94:95, :]
        floor2 = (
            1.15 * noise + 0.0018 * band_peak
            + 0.00012 * reference + 1e-10
        )
        alternate = torch.log1p(mel / floor2).clamp_(0, 12.0)

        evidence = (
            alternate - alternate.sort(1).values[:, 15:16, :]
        ).clamp_min_(0).mean(2)
        evidence = self._smooth_energy(evidence)
        evidence.div_(evidence.amax(1, keepdim=True).clamp_min_(1e-6))
        spectral_activity = torch.sigmoid(10.0 * (evidence - 0.215))
        alternate_activity = (
            0.65 * activity + 0.35 * spectral_activity
        ).clamp_(0, 1)

        return logmel, alternate, activity, alternate_activity

    def _warp(self, spectra, view):
        shift, base, stretch, variant, _ = self.views[view]
        mel = spectra[variant]
        activity = spectra[2 + variant]

        density = base + (1.0 - base) * activity
        cumulative = density.cumsum(1)
        total = cumulative[:, -1:]
        target = (
            (self.timeline[None, :] - 0.5) * stretch + 0.5
        ).clamp(0.0001, 0.9999) * total

        idx = torch.searchsorted(
            cumulative.contiguous(), target.contiguous()
        ).clamp_(0, 100)
        end = cumulative.gather(1, idx)
        mass = density.gather(1, idx)
        position = (
            idx.float() + 0.5 - (end - target) / mass
        ).clamp_(0, 100)
        left = position.floor().long().clamp_(0, 99)
        frac = position - left

        a = activity.gather(1, left)
        a = a + frac * (activity.gather(1, left + 1) - a)

        gather = left[:, :, None].expand(-1, -1, 64)
        x = mel.gather(1, gather)
        x = x + frac[:, :, None] * (mel.gather(1, gather + 1) - x)

        if shift != 0.0:
            index, alpha = self.freq_maps[view]
            low = x.index_select(2, index)
            x = low + alpha * (x.index_select(2, index + 1) - low)

        mean = x.mean(1, keepdim=True)
        x = x - (0.82 if variant else 0.78) * mean
        return x.contiguous(), a.contiguous()

    def _contrast(self, x):
        local = self.context_filter @ x
        return (x - 0.78 * local).contiguous()

    def _learn_dictionaries(self, X, indices, generator):
        samples = [[] for _ in self.dictionaries]
        for start in range(0, len(indices), 64):
            ix = indices[start:start + 64]
            raw = torch.as_tensor(X[ix], device=self.device)
            spectra = self._spectrum(raw)
            view = (start // 64) % len(self.views)
            x, a = self._warp(spectra, view)
            contrast = self._contrast(x)

            for j, dictionary in enumerate(self.dictionaries):
                count = 48 if j != 2 else 40
                source = contrast if dictionary.contrast else x
                samples[j].append(
                    dictionary.sample(source, a, count, generator)
                )

        for j, dictionary in enumerate(self.dictionaries):
            data = torch.cat(samples[j], 0)
            samples[j].clear()
            dictionary.fit(data, generator)
            del data

    def _features(self, raw):
        spectra = self._spectrum(raw)
        result = [None] * len(self.dictionaries)

        for view, spec in enumerate(self.views):
            x, a = self._warp(spectra, view)
            contrast = self._contrast(x)
            weight = spec[4]

            for j, dictionary in enumerate(self.dictionaries):
                source = contrast if dictionary.contrast else x
                z = dictionary.encode(source, a)
                if dictionary.residual:
                    z = z.sign() * z.abs().sqrt()
                z = _unit(z)
                if view == 0:
                    result[j] = z.mul_(weight)
                else:
                    result[j].add_(z, alpha=weight)

        encoded = []
        for z in result:
            scale = 127.0 / z.abs().amax(
                -1, keepdim=True
            ).clamp_min_(1e-7)
            q = (z * scale).round_().clamp_(-127, 127).to(torch.int8)
            norm = torch.rsqrt(
                q.float().square_().sum(-1).clamp_min_(1.0)
            )
            encoded.append((
                q.transpose(0, 1).contiguous(),
                norm.T.contiguous()
            ))
        return encoded

    def _allocate_features(self):
        self.features = []
        for dictionary in self.dictionaries:
            q = torch.zeros(
                (10, self.padded_n, dictionary.dim),
                dtype=torch.int8, device=self.device
            )
            norm = torch.zeros(
                (10, self.padded_n),
                dtype=torch.float32, device=self.device
            )
            self.features.append((q, norm))

    def _encode_training(self, X, order):
        self._allocate_features()
        for start in range(0, len(order), self.batch_size):
            stop = min(start + self.batch_size, len(order))
            raw = torch.as_tensor(X[order[start:stop]], device=self.device)
            encoded = self._features(raw)
            for (q, norm), (out_q, out_norm) in zip(encoded, self.features):
                out_q[:, start:stop].copy_(q)
                out_norm[:, start:stop].copy_(norm)
            del raw, encoded

    @staticmethod
    def _slice(features, start, stop):
        return [
            (q[:, start:stop], norm[:, start:stop])
            for q, norm in features
        ]

    def _kernel_stats(self, left, right):
        m = left[0][0].shape[1]
        n = right[0][0].shape[1]
        mean = torch.zeros((m, n), device=self.device)
        second = torch.zeros_like(mean)
        third = torch.zeros_like(mean)
        region = torch.empty_like(mean)

        for t in range(10):
            region.zero_()
            for weight, (x, xs), (y, ys) in zip(
                    self.weights, left, right):
                dot = torch._int_mm(x[t], y[t].T).float()
                dot.mul_(xs[t, :, None])
                dot.mul_(ys[t, None, :])
                region.add_(dot, alpha=weight)
                del dot

            mean.add_(region)
            squared = region.square()
            second.add_(squared)
            third.addcmul_(squared, region)
            del squared

        mean.mul_(0.1)
        second.mul_(0.1)
        third.mul_(0.1)
        return mean, second, third

    @staticmethod
    def _combine(mean, second, third, params):
        linear, quadratic, cubic, local2, local3 = params
        out = second.mul(local2)
        if local3:
            out.add_(third, alpha=local3)
        if linear:
            out.add_(mean, alpha=linear)
        if quadratic:
            out.addcmul_(mean, mean, value=quadratic)
        if cubic:
            out.addcmul_(mean.square(), mean, value=cubic)
        return out

    def _kernel(self, left, right):
        stats = self._kernel_stats(left, right)
        return self._combine(*stats, self.kernel_params)

    @staticmethod
    def _validation_key(pred, target):
        correct = int(
            (pred.argmax(1) == target.argmax(1)).sum().item()
        )
        error = float(
            (pred - target).square().sum().item()
        ) / len(target)
        return correct, -error

    def _select_kernel(self, labels):
        self.kernel_params = (0.12, 0.46, 0.21, 0.15, 0.06)
        self.lam = 0.075
        self.svm_lam = 0.12
        self.svm_fraction = 0.60
        self.class_exponent = 0.08
        self.inner = {}

        if self.n < 4096:
            return

        n = min(16384, (self.n * 3 // 4 // 512) * 512)
        v = min(4096, ((self.n - n) // 128) * 128)
        if n < 1024 or v < 128:
            return

        train = self._slice(self.features, 0, n)
        valid = self._slice(self.features, n, n + v)
        train_stats = self._kernel_stats(train, train)
        valid_stats = self._kernel_stats(valid, train)
        target = labels[n:n + v]

        candidates = (
            (0.42, 0.37, 0.04, 0.14, 0.03),
            (0.12, 0.46, 0.21, 0.15, 0.06),
            (0.035, 0.235, 0.45, 0.16, 0.12),
            (0.12, 0.235, 0.105, 0.34, 0.20),
            (0.06, 0.32, 0.20, 0.23, 0.19),
        )
        regularizers = (0.035, 0.085, 0.20, 0.48)
        best = None
        best_ridge = None

        for params in candidates:
            k = self._combine(*train_stats, params)
            vk = self._combine(*valid_stats, params)

            for lam in regularizers:
                a = k.clone()
                a.diagonal().add_(lam)
                chol, info = torch.linalg.cholesky_ex(a)
                del a

                if int(info.item()) != 0:
                    del chol
                    continue

                coef = torch.cholesky_solve(labels[:n], chol)
                pred = vk @ coef
                key = self._validation_key(pred, target)
                self.inner[(params, lam)] = (key[0], -key[1])

                if best is None or key > best:
                    best = key
                    self.kernel_params = params
                    self.lam = lam
                    best_ridge = pred.clone()
                del chol, coef, pred

            del k, vk

        k = self._combine(*train_stats, self.kernel_params)
        vk = self._combine(*valid_stats, self.kernel_params)
        del train_stats, valid_stats
        k.diagonal().fill_(1.0)

        if best_ridge is None:
            a = k.clone()
            a.diagonal().add_(self.lam)
            best_ridge = vk @ torch.cholesky_solve(
                labels[:n], torch.linalg.cholesky(a)
            )
            del a

        counts = labels[:n].sum(0).clamp_min_(1)
        relative = counts / counts.mean()
        scales = [
            (exponent, relative.pow(-exponent))
            for exponent in (0.0, 0.075, 0.15, 0.225)
        ]

        best_blend = None
        for svm_lam in (0.055, 0.18):
            svm_coef = self._dual_solve(
                [k], labels[:n], n, n, svm_lam, 7
            )
            svm_pred = vk @ svm_coef

            for fraction in (0.0, 0.35, 0.60, 0.80, 1.0):
                blended = (
                    (1.0 - fraction) * best_ridge
                    + fraction * svm_pred
                )
                for exponent, scale in scales:
                    adjusted = blended * scale[None, :]
                    correct = int(
                        (adjusted.argmax(1) == target.argmax(1)).sum().item()
                    )
                    true_score = (adjusted * target).sum(1)
                    rival = (adjusted - 100.0 * target).amax(1)
                    margin_error = float(
                        (0.15 + rival - true_score).clamp_min_(0).mean().item()
                    )
                    key = (correct, -margin_error)
                    self.inner[('blend', svm_lam, fraction, exponent)] = (
                        correct, margin_error
                    )
                    if best_blend is None or key > best_blend:
                        best_blend = key
                        self.svm_lam = svm_lam
                        self.svm_fraction = fraction
                        self.class_exponent = exponent

            del svm_coef, svm_pred

        del k, vk, best_ridge

    def _build_gram(self):
        b = self.block_size
        blocks = self.blocks
        slices = [
            self._slice(self.features, j * b, (j + 1) * b)
            for j in range(blocks)
        ]

        rows = [
            torch.empty(
                (b, self.padded_n), dtype=torch.float16,
                device=self.device
            )
            for _ in range(blocks)
        ]

        for i in range(blocks):
            for j in range(i + 1):
                k = self._kernel(slices[i], slices[j])
                if i == j:
                    k.diagonal().fill_(1.0)
                rows[i][:, j * b:(j + 1) * b].copy_(k)
                if i != j:
                    rows[j][:, i * b:(i + 1) * b].copy_(k.T)
                del k
        return rows

    def _dual_solve(self, rows, labels, row_size, n, lam, sweeps):
        classes = labels.shape[1]
        coef = torch.zeros_like(labels)
        targets = labels.argmax(1, keepdim=True)
        masks = labels * 1000.0
        divisors = torch.arange(
            2, classes + 2, device=self.device, dtype=torch.float32
        ).reciprocal_()
        inverse = 1.0 / (1.0 + lam)
        chunk = 512

        for sweep in range(sweeps):
            if sweep % 2 == 0:
                starts = range(0, n, chunk)
            else:
                starts = range(((n - 1) // chunk) * chunk, -1, -chunk)

            for start in starts:
                end = min(start + chunk, n)
                row = start // row_size
                offset = start - row * row_size
                kernel = rows[row][offset:offset + end - start]
                local = kernel[:, start:end].float().contiguous()

                if kernel.dtype == torch.float32:
                    scores = kernel @ coef
                else:
                    scores = torch.zeros(
                        (end - start, classes),
                        device=self.device, dtype=torch.float32
                    )
                    for p in range(0, len(coef), 8192):
                        q = min(p + 8192, len(coef))
                        scores.addmm_(kernel[:, p:q].float(), coef[p:q])

                current = coef[start:end]
                y = labels[start:end]
                mask = masks[start:end]
                target = targets[start:end]

                if sweep % 2 == 0:
                    order = range(end - start)
                else:
                    order = range(end - start - 1, -1, -1)

                for i in order:
                    old = current[i]
                    v = (y[i] - scores[i] + old) * inverse
                    true_value = v.gather(0, target[i])
                    rivals = v + mask[i]
                    sorted_values = rivals.sort().values
                    threshold = torch.minimum(
                        true_value,
                        ((sorted_values.cumsum(0) + true_value)
                         * divisors).amin()
                    )
                    updated = (rivals - threshold).clamp_max_(0.0)
                    updated.scatter_(0, target[i], -updated.sum().reshape(1))
                    change = updated - old
                    scores.addr_(local[i], change)
                    old.copy_(updated)

                del scores, local, kernel

        return coef

    def _ridge_solve(self, rows, labels):
        b = self.block_size
        blocks = self.blocks
        factor = [[None] * (i + 1) for i in range(blocks)]
        solved = []

        for i in range(blocks):
            row = rows[i]
            rows[i] = None

            for j in range(i + 1):
                k = row[:, j * b:(j + 1) * b].float().contiguous()

                for p in range(j):
                    k.addmm_(
                        factor[i][p], factor[j][p].T,
                        beta=1.0, alpha=-1.0
                    )

                if i == j:
                    k.diagonal().add_(self.lam)
                    l, info = torch.linalg.cholesky_ex(k)
                    if int(info.item()) != 0:
                        raise RuntimeError(
                            "Kernel Cholesky factorization failed"
                        )
                    factor[i][j] = l
                    del l
                else:
                    factor[i][j] = torch.linalg.solve_triangular(
                        factor[j][j].T, k, upper=True, left=False
                    )

                del k

            del row
            rhs = labels[i * b:(i + 1) * b].clone()
            for p in range(i):
                rhs.addmm_(factor[i][p], solved[p], alpha=-1.0)
            solved.append(torch.linalg.solve_triangular(
                factor[i][i], rhs, upper=False
            ))
            del rhs

        answer = [None] * blocks
        for j in range(blocks - 1, -1, -1):
            rhs = solved[j]
            for i in range(j + 1, blocks):
                rhs.addmm_(factor[i][j].T, answer[i], alpha=-1.0)
                factor[i][j] = None
            answer[j] = torch.linalg.solve_triangular(
                factor[j][j].T, rhs, upper=True
            )
            factor[j][j] = None

        return torch.cat(answer, 0).contiguous()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self.features = []
        self.coef = None
        torch.cuda.empty_cache()
        self._setup()
        self.n = len(y_train)
        self.classes = int(np.max(y_train)) + 1
        self.weights = (0.255, 0.305, 0.17, 0.155, 0.115)

        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        order = rng.permutation(self.n)
        learn_indices = order[:min(4608, self.n)]

        self.block_size = 4096
        if self.n < self.block_size:
            self.block_size = max(512, math.ceil(self.n / 512) * 512)
        self.blocks = math.ceil(self.n / self.block_size)
        self.padded_n = self.blocks * self.block_size

        self._learn_dictionaries(X_train, learn_indices, generator)
        torch.cuda.empty_cache()
        self._encode_training(X_train, order)
        torch.cuda.empty_cache()

        labels = torch.zeros(
            (self.padded_n, self.classes),
            dtype=torch.float32, device=self.device
        )
        target = torch.as_tensor(
            np.asarray(y_train)[order],
            device=self.device, dtype=torch.long
        )
        labels[:self.n].scatter_(1, target[:, None], 1.0)

        self._select_kernel(labels)
        torch.cuda.empty_cache()

        rows = self._build_gram()

        if self.svm_fraction > 0.0:
            svm_coef = self._dual_solve(
                rows, labels, self.block_size, self.n,
                self.svm_lam, 12
            )
        else:
            svm_coef = torch.zeros_like(labels)

        torch.cuda.empty_cache()

        if self.svm_fraction < 1.0:
            ridge_coef = self._ridge_solve(rows, labels)
            self.coef = ridge_coef.mul_(1.0 - self.svm_fraction)
            self.coef.add_(svm_coef, alpha=self.svm_fraction)
        else:
            self.coef = svm_coef

        del rows, svm_coef

        counts = labels[:self.n].sum(0).clamp_min_(1)
        scale = (counts / counts.mean()).pow(-self.class_exponent)
        self.coef.mul_(scale[None, :])
        self.coef = self.coef.contiguous()

        torch.cuda.empty_cache()
        return self

    def _predict_block(self, raw):
        query = self._features(raw)
        scores = torch.zeros(
            (len(raw), self.classes), device=self.device
        )
        stride = self.block_size * 7

        for start in range(0, self.padded_n, stride):
            stop = min(start + stride, self.padded_n)
            reference = self._slice(self.features, start, stop)
            k = self._kernel(query, reference)
            scores.addmm_(k, self.coef[start:stop])
            del k

        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        output = []
        batch = self.prediction_batch

        for start in range(0, len(X), batch):
            raw = torch.as_tensor(
                np.ascontiguousarray(X[start:start + batch]),
                device=self.device
            )
            n = len(raw)
            if n < batch:
                raw = torch.cat(
                    [raw, raw[-1:].expand(batch - n, -1)], 0
                )
            output.append(self._predict_block(raw)[:n])

        return torch.cat(output).cpu().numpy()
