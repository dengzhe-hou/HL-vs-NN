import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x * torch.rsqrt(
        x.square().sum(dim=dim, keepdim=True).clamp_min_(1e-14)
    )


class _PatchDictionary:
    def __init__(self, height, width, step_t, step_f, bands,
                 components, clusters, beta, residual=False,
                 alternate=False):
        self.height = height
        self.width = width
        self.step_t = step_t
        self.step_f = step_f
        self.bands = bands
        self.components = components
        self.clusters = clusters
        self.beta = beta
        self.residual = residual
        self.alternate = alternate
        self.nt = (96 - height) // step_t + 1
        self.nf = (64 - width) // step_f + 1
        self.dim = clusters * (components if residual else bands)
        self.regions = 9

    def setup(self, device):
        self.device = device
        t = (
            torch.arange(self.nt, device=device).float() * self.step_t
            + 0.5 * (self.height - 1)
        )
        f = (
            torch.arange(self.nf, device=device).float() * self.step_f
            + 0.5 * (self.width - 1)
        )
        margin = max(5.0, self.height * 0.35)
        tc = torch.linspace(
            margin, 95.0 - margin, self.regions, device=device
        )
        ts = 6.25 if self.height <= 14 else 7.0
        pt = torch.exp(
            -0.5 * ((tc[:, None] - t[None, :]) / ts).square()
        )
        pt.div_(pt.sum(1, keepdim=True))
        self.time_pool = pt.contiguous()

        if self.bands == 1:
            pf = torch.ones((1, self.nf), device=device)
        else:
            fc = torch.linspace(
                0.5 * (self.width - 1),
                63.0 - 0.5 * (self.width - 1),
                self.bands, device=device
            )
            fs = 0.64 * (64 - self.width) / (self.bands - 1)
            pf = torch.exp(
                -0.5 * ((fc[:, None] - f[None, :]) / fs).square()
            )
            pf.div_(pf.sum(1, keepdim=True))

        self.pool = (
            pt[:, None, :, None] * pf[None, :, None, :]
        ).reshape(self.regions * self.bands, -1).half().contiguous()
        self.patch_time = t.round().long().clamp_(0, 95)

    def patches(self, x):
        return x.unfold(1, self.height, self.step_t).unfold(
            2, self.width, self.step_f
        )

    def flatten(self, x):
        if self.width == 64 and self.height >= 20:
            x = x.reshape(*x.shape[:-2], self.height // 2, 2, 32, 2)
            x = x.mean(dim=(-1, -3))
        return x.flatten(-2).contiguous()

    def normalize(self, x):
        x = x.float()
        x = x - x.mean(-1, keepdim=True)
        regularizer = 0.18 if self.alternate else 0.35
        return x * torch.rsqrt(
            x.square().mean(-1, keepdim=True) + regularizer
        )

    def sample(self, x, activity, count, generator):
        patches = self.patches(x)
        n = len(x)
        distribution = 0.32 + 0.68 * activity[:, self.patch_time]
        ti = torch.multinomial(
            distribution, count, replacement=True, generator=generator
        )
        fi = torch.randint(
            self.nf, (n, count), device=self.device, generator=generator
        )
        bi = torch.arange(n, device=self.device)[:, None]
        q = self.flatten(patches[bi, ti, fi])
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
        if self.alternate:
            exponent = -0.36
        projection = (
            vec * (eig + ridge).pow(exponent)[None, :]
        ).contiguous()

        z = torch.cat([
            _unit(block @ projection)
            for block in samples.split(16384)
        ], 0)
        del covariance, eig, vec

        if len(z) > 196608:
            ix = torch.randperm(
                len(z), device=self.device, generator=generator
            )[:196608]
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

        for _ in range(iterations):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(self.clusters, device=self.device)
            ch = centers.T.half().contiguous()
            for start in range(0, len(z), 8192):
                end = min(start + 8192, len(z))
                indices = (zh[start:end] @ ch).argmax(1)
                sums.index_add_(0, indices, z[start:end])
                counts.index_add_(
                    0, indices,
                    torch.ones(end - start, device=self.device)
                )
            updated = _unit(sums)
            replacements = torch.randint(
                len(z), (self.clusters,),
                device=self.device, generator=generator
            )
            centers = torch.where(
                (counts < 1)[:, None], z[replacements], updated
            )

        self.centers_h = centers.T.half().contiguous()
        self.projection_h = projection.half()
        self.mean_h = self.mean.half()

        if self.residual:
            counts = torch.zeros(self.clusters, device=self.device)
            sums = torch.zeros_like(centers)
            squares = torch.zeros_like(centers)
            for start in range(0, len(z), 8192):
                block = z[start:start + 8192]
                prob = (block.half() @ self.centers_h).float()
                prob.mul_(self.beta)
                prob = prob.softmax(1)
                counts.add_(prob.sum(0))
                sums.addmm_(prob.T, block)
                squares.addmm_(prob.T, block.square())

            self.prior_scale = (
                counts / counts.mean().clamp_min(1e-6)
            ).clamp_(0.2, 5.0).pow_(-0.25)

            mass = counts[:, None].clamp_min(1e-5)
            means = sums / mass
            variance = (
                squares / mass - means.square()
            ).clamp_min_(0.0015)
            self.centers = (
                0.75 * means + 0.25 * centers
            ).contiguous()
            self.residual_scale = (
                variance / variance.mean()
            ).clamp_(0.25, 4.0).pow_(-0.25).contiguous()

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
        reliability = (0.30 + 0.70 * reliability).unsqueeze(-1)

        if self.residual:
            prob = (score.float() * self.beta).softmax(-1)
            prob.mul_(reliability)
            b = len(x)
            weights = (
                self.time_pool[None, :, :, None] * prob[:, None, :, :]
            )
            mass = weights.sum(2)
            weights = weights.permute(0, 1, 3, 2).reshape(
                b, self.regions * self.clusters, self.nt
            )
            first = torch.bmm(weights, z).reshape(
                b, self.regions, self.clusters, self.components
            )
            first.sub_(mass[..., None] * self.centers)
            first.mul_(self.residual_scale)
            first.mul_(self.prior_scale[None, None, :, None])
            first.mul_(torch.rsqrt(mass[..., None] + 0.023))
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
        pooled = pooled.reshape(
            len(x), self.regions, self.bands, self.clusters
        )
        if self.bands > 1:
            local_norm = pooled.square().sum(-1, keepdim=True)
            pooled.mul_(torch.rsqrt(local_norm + 0.012))
        return pooled.flatten(2)


class Classifier:
    def __init__(self):
        self.device = 'cuda'
        self.batch_size = 64
        self.prediction_batch = 16
        self.regions = 9
        self.views = (
            (0.000, 0.165, 1.000, 0.000, 1.50),
            (-0.065, 0.165, 1.000, 0.000, 1.00),
            (0.065, 0.165, 1.000, 0.000, 1.00),
            (-0.028, 0.265, 0.975, 0.000, 0.90),
            (0.028, 0.095, 1.025, 0.000, 0.90),
            (-0.012, 0.135, 1.055, -0.018, 0.75),
            (0.012, 0.205, 0.945, 0.018, 0.75),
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
        slopes = (
            (bins[None, :] - edges[:-1, None]) / edges.diff()[:, None]
        )
        filters = torch.minimum(
            slopes[:-1], 1.0 - slopes[1:]
        ).clamp_min_(0)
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
            modified = base * (
                1.0 + shift * (1.0 - base / 10000.0)
            )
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

        t = torch.arange(101, device=d).float()
        distance = t[:, None] - t[None, :]
        envelope = torch.exp(-distance.abs() / 12.0)
        envelope.mul_(torch.where(distance >= 0, 1.0, 0.45))
        self.envelope = (
            envelope / envelope.sum(1, keepdim=True)
        ).contiguous()

        self.dictionaries = [
            _PatchDictionary(12, 12, 2, 2, 6, 48, 1024, 9.5),
            _PatchDictionary(24, 24, 3, 3, 5, 80, 1536, 12.0),
            _PatchDictionary(10, 64, 1, 1, 1, 48, 80, 23.0, True),
            _PatchDictionary(28, 64, 2, 1, 1, 96, 3072, 15.0),
            _PatchDictionary(
                18, 32, 2, 3, 4, 80, 896, 11.5,
                alternate=True
            ),
        ]
        for dictionary in self.dictionaries:
            dictionary.setup(d)

        self.weights = (0.255, 0.300, 0.155, 0.155, 0.135)
        self.temporal_weights = (
            0.095, 0.110, 0.115, 0.120, 0.120,
            0.120, 0.115, 0.110, 0.095
        )

    def _smooth(self, x):
        return (
            x[:, self.smooth_index] * self.smooth_weights
        ).sum(-1)

    def _spectrum(self, x):
        x = x.float().mul_(1.0 / 32768.0)
        x.sub_(x.mean(1, keepdim=True))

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
        energy = self._smooth(energy)
        peak = energy.amax(1, keepdim=True).clamp_min_(1e-8)
        energy.div_(peak)
        noise_level = energy.sort(1).values[:, 12:13]
        threshold = (noise_level * 3.0 + 0.006).clamp_(0.006, 0.18)
        activity = torch.sigmoid(
            1.25 * ((energy + 1e-8).log() - threshold.log())
        )
        activity = self._smooth(activity)

        noise = mel.sort(1).values[:, 13:14, :]
        reference = emphasized.amax(1, keepdim=True).unsqueeze(-1)
        floor = 0.85 * noise + 0.00055 * reference + 1e-10
        logmel = torch.log1p(mel / floor).clamp_(0, 12.0)

        envelope = self.envelope @ mel
        adaptive_floor = (
            0.55 * noise + 0.00018 * reference + 1e-10
        )
        ratio = mel / (
            adaptive_floor.pow(0.38)
            * (envelope + adaptive_floor).pow(0.62)
        )
        contrast = torch.log1p(ratio * 2.5).clamp_(0, 10.0)
        contrast.mul_(1.35).add_(logmel, alpha=0.22)

        band_activity = logmel.clamp_max(6.0).mean(2)
        band_activity = self._smooth(band_activity)
        background = band_activity.sort(1).values[:, 12:13]
        band_activity = (band_activity - background).clamp_min_(0)
        band_activity.div_(
            band_activity.amax(1, keepdim=True).clamp_min_(0.25)
        )
        band_activity = torch.sigmoid(
            (band_activity - 0.16) * 12.0
        )
        activity.mul_(0.84).add_(band_activity, alpha=0.16)
        return logmel, contrast, activity

    def _warp(self, mel, contrast, activity, view):
        _, base, stretch, shift, _ = self.views[view]
        density = base + (1.0 - base) * activity
        cumulative = density.cumsum(1)
        total = cumulative[:, -1:]
        target = (
            (self.timeline[None, :] - 0.5) * stretch + 0.5 + shift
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

        def interpolate(source):
            x = source.gather(1, gather)
            x = x + frac[:, :, None] * (
                source.gather(1, gather + 1) - x
            )
            if view:
                index, alpha = self.freq_maps[view]
                low = x.index_select(2, index)
                x = low + alpha * (x.index_select(2, index + 1) - low)
            return x

        x = interpolate(mel)
        x.sub_(x.mean(1, keepdim=True), alpha=0.78)
        c = interpolate(contrast)
        c.sub_(c.mean(1, keepdim=True), alpha=0.88)
        c.sub_(c.mean(2, keepdim=True), alpha=0.22)
        return x.contiguous(), c.contiguous(), a.contiguous()

    def _learn_dictionaries(self, X, indices, generator):
        samples = [[] for _ in self.dictionaries]
        for start in range(0, len(indices), 64):
            ix = indices[start:start + 64]
            raw = torch.as_tensor(X[ix], device=self.device)
            mel, contrast, activity = self._spectrum(raw)
            view = (start // 64) % len(self.views)
            x, c, a = self._warp(mel, contrast, activity, view)
            for j, dictionary in enumerate(self.dictionaries):
                count = 44 if dictionary.residual else 48
                source = c if dictionary.alternate else x
                samples[j].append(
                    dictionary.sample(source, a, count, generator)
                )

        for j, dictionary in enumerate(self.dictionaries):
            data = torch.cat(samples[j], 0)
            samples[j].clear()
            dictionary.fit(data, generator)
            del data

    def _features(self, raw):
        mel, contrast, activity = self._spectrum(raw)
        result = [None] * len(self.dictionaries)
        for view, params in enumerate(self.views):
            x, c, a = self._warp(mel, contrast, activity, view)
            for j, dictionary in enumerate(self.dictionaries):
                source = c if dictionary.alternate else x
                z = dictionary.encode(source, a)
                if dictionary.residual:
                    z = z.sign() * z.abs().sqrt()
                z = _unit(z)
                if view == 0:
                    result[j] = z.mul_(params[4])
                else:
                    result[j].add_(z, alpha=params[4])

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
                (self.regions, self.padded_n, dictionary.dim),
                dtype=torch.int8, device=self.device
            )
            norm = torch.zeros(
                (self.regions, self.padded_n),
                dtype=torch.float32, device=self.device
            )
            self.features.append((q, norm))

    def _encode_training(self, X, order):
        self._allocate_features()
        for start in range(0, len(order), self.batch_size):
            stop = min(start + self.batch_size, len(order))
            raw = torch.as_tensor(
                X[order[start:stop]], device=self.device
            )
            encoded = self._features(raw)
            for (q, norm), (out_q, out_norm) in zip(
                    encoded, self.features):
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
        adjacent = torch.zeros_like(mean)
        region = torch.empty_like(mean)
        previous = torch.empty_like(mean)

        for t, temporal_weight in enumerate(self.temporal_weights):
            region.zero_()
            for weight, (x, xs), (y, ys) in zip(
                    self.weights, left, right):
                dot = torch._int_mm(x[t], y[t].T).float()
                dot.mul_(xs[t, :, None])
                dot.mul_(ys[t, None, :])
                region.add_(dot, alpha=weight)
                del dot

            mean.add_(region, alpha=temporal_weight)
            second.addcmul_(
                region, region, value=temporal_weight
            )
            if t:
                adjacent.addcmul_(
                    previous, region, value=1.0 / (self.regions - 1)
                )
            previous.copy_(region)

        return mean, second, adjacent

    @staticmethod
    def _combine(mean, second, adjacent, params):
        linear, quadratic, cubic, local, neighbor = params
        out = second.mul(local)
        if linear:
            out.add_(mean, alpha=linear)
        if quadratic:
            out.addcmul_(mean, mean, value=quadratic)
        if cubic:
            out.addcmul_(mean.square(), mean, value=cubic)
        if neighbor:
            out.add_(adjacent, alpha=neighbor)
        return out

    def _kernel(self, left, right):
        return self._combine(
            *self._kernel_stats(left, right), self.kernel_params
        )

    def _select_kernel(self, labels):
        self.kernel_params = (0.12, 0.43, 0.20, 0.14, 0.11)
        self.lam = 0.035
        self.inner = {}

        if self.n < 4096:
            return

        n = min(16384, (self.n * 3 // 4 // 128) * 128)
        v = min(4096, ((self.n - n) // 128) * 128)
        if n < 1024 or v < 128:
            return

        train = self._slice(self.features, 0, n)
        valid = self._slice(self.features, n, n + v)
        train_stats = self._kernel_stats(train, train)
        valid_stats = self._kernel_stats(valid, train)

        candidates = (
            (0.48, 0.32, 0.00, 0.12, 0.08),
            (0.20, 0.43, 0.12, 0.15, 0.10),
            (0.08, 0.39, 0.28, 0.15, 0.10),
            (0.03, 0.20, 0.48, 0.17, 0.12),
            (0.12, 0.20, 0.10, 0.35, 0.23),
        )
        regularizers = (0.008, 0.035, 0.12, 0.40)
        target = labels[n:n + v]
        truth = target.argmax(1)
        best = None

        for params in candidates:
            k = self._combine(*train_stats, params)
            vk = self._combine(*valid_stats, params)
            train_mean = k.mean(0)
            grand = train_mean.mean()
            k.sub_(train_mean[None, :])
            k.sub_(train_mean[:, None])
            k.add_(grand + 0.015)
            vk.sub_(vk.mean(1, keepdim=True))
            vk.sub_(train_mean[None, :])
            vk.add_(grand + 0.015)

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
                correct = int((pred.argmax(1) == truth).sum().item())
                error = float(
                    (pred - target).square().sum().item()
                ) / v
                self.inner[(params, lam)] = (correct, error)
                key = correct - 0.035 * v * error
                if best is None or key > best:
                    best = key
                    self.kernel_params = params
                    self.lam = lam
                del chol, coef, pred
            del k, vk

        del train_stats, valid_stats

    def _build_gram(self):
        b = self.block_size
        slices = [
            self._slice(self.features, i * b, (i + 1) * b)
            for i in range(self.blocks)
        ]
        rows = [
            torch.empty(
                (b, self.padded_n), device=self.device,
                dtype=torch.float16
            )
            for _ in range(self.blocks)
        ]
        means = torch.zeros(
            self.padded_n, device=self.device, dtype=torch.float32
        )

        for i in range(self.blocks):
            i0 = i * b
            i1 = i0 + b
            for j in range(i + 1):
                j0 = j * b
                j1 = j0 + b
                k = self._kernel(slices[i], slices[j])
                rows[i][:, j0:j1].copy_(k)
                means[i0:i1].add_(k.sum(1))
                if i != j:
                    rows[j][:, i0:i1].copy_(k.T)
                    means[j0:j1].add_(k.sum(0))
                del k

        means.div_(self.n)
        self.train_mean = means
        self.grand_mean = means[:self.n].mean()
        offset = self.grand_mean + 0.015

        for i in range(self.blocks):
            i0 = i * b
            i1 = i0 + b
            for j in range(i + 1):
                j0 = j * b
                j1 = j0 + b
                k = rows[i][:, j0:j1].float()
                k.sub_(means[i0:i1, None])
                k.sub_(means[None, j0:j1])
                k.add_(offset)
                if i1 > self.n:
                    k[max(0, self.n - i0):].zero_()
                if j1 > self.n:
                    k[:, max(0, self.n - j0):].zero_()
                rows[i][:, j0:j1].copy_(k)
                if i != j:
                    rows[j][:, i0:i1].copy_(k.T)
                del k

        return rows

    def _coordinate_graph(self, size, classes):
        d = self.device
        gram = torch.empty((size, size), device=d)
        scores = torch.empty((size, classes), device=d)
        old = torch.empty_like(scores)
        sign = torch.empty_like(scores)
        inverse = torch.empty((size, 1), device=d)
        delta = torch.empty_like(scores)

        def update():
            for i in range(size):
                current = old[i]
                direction = sign[i]
                change = (
                    direction - scores[i] - self.svm_ridge * current
                ) * inverse[i]
                proposed = (
                    (current + change) * direction
                ).clamp_(0.0, self.svm_box)
                change = proposed * direction - current
                delta[i].copy_(change)
                scores.addcmul_(
                    gram[:, i:i + 1], change[None, :]
                )

        gram.zero_()
        scores.zero_()
        old.zero_()
        sign.fill_(1)
        inverse.fill_(1)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            update()
            update()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            update()
        return graph, gram, scores, old, sign, inverse, delta

    def _svm(self, rows, labels, n, passes, generator):
        size = 128
        classes = self.classes
        b = self.block_size
        active = min(n, self.n)
        alpha = torch.zeros(
            (n, classes), device=self.device, dtype=torch.float32
        )
        scores = torch.zeros_like(alpha)
        signs = 2.0 * labels[:n] - 1.0
        if active < n:
            signs[active:].zero_()

        graph, gram, local, old, sign, inverse, delta = (
            self._coordinate_graph(size, classes)
        )
        updates = torch.empty(
            (n, classes), device=self.device, dtype=torch.float32
        )
        diagonal = torch.cat([
            rows[i][:, i * b:(i + 1) * b].diagonal().float()
            for i in range(math.ceil(n / b))
        ])[:n]
        diagonal = (diagonal + self.svm_ridge).reciprocal_()
        if active < n:
            diagonal[active:].zero_()

        groups = n // size
        for epoch in range(passes):
            order = generator.permutation(groups)
            for group in order:
                start = int(group) * size
                stop = start + size
                row_id = start // b
                within = start - row_id * b
                block = rows[row_id][within:within + size, :n]

                gram.copy_(block[:, start:stop])
                local.copy_(scores[start:stop])
                old.copy_(alpha[start:stop])
                sign.copy_(signs[start:stop])
                inverse.copy_(diagonal[start:stop, None])
                graph.replay()
                alpha[start:stop].add_(delta)
                torch.mm(
                    block.T, delta.half(),
                    out_dtype=torch.float32, out=updates
                )
                scores.add_(updates)

            if epoch in (5, 11, 17):
                ah = alpha.half()
                for i in range(math.ceil(n / b)):
                    start = i * b
                    stop = min(n, start + b)
                    torch.mm(
                        rows[i][:stop - start, :n],
                        ah,
                        out_dtype=torch.float32,
                        out=scores[start:stop]
                    )
                del ah

        del graph, gram, local, old, sign, inverse, delta
        return alpha

    def _calibrate(self, rows, labels, rng):
        self.svm_ridge = 0.10
        self.svm_box = 3.0
        self.blend = 0.45
        self.prior_exponent = 0.12
        self.svm_scale = 0.5
        self.calibration = {}

        if self.n < self.block_size * 3 or self.n < 8192:
            return

        b = self.block_size
        groups = min(5, self.blocks - 1)
        n = groups * b
        v = min(b, self.n - n)
        if v < 256:
            return

        k = torch.empty(
            (n, n), dtype=torch.float32, device=self.device
        )
        for i in range(groups):
            k[i * b:(i + 1) * b].copy_(rows[i][:, :n])

        k.diagonal().add_(max(self.lam, 0.025))
        chol, info = torch.linalg.cholesky_ex(k)
        del k
        if int(info.item()) != 0:
            del chol
            return

        coef = torch.cholesky_solve(labels[:n], chol)
        del chol
        vk = rows[groups][:v, :n].float()
        ridge = vk @ coef
        del coef

        alpha = self._svm(rows, labels, n, 12, rng)
        svm = vk @ alpha
        del vk, alpha

        ridge.sub_(ridge.mean(1, keepdim=True))
        svm.sub_(svm.mean(1, keepdim=True))
        self.svm_scale = float(
            (
                ridge.square().mean()
                / svm.square().mean().clamp_min(1e-8)
            ).sqrt().item()
        )
        svm.mul_(self.svm_scale)

        prior = labels[:n].sum(0).clamp_min_(1)
        prior = prior / prior.mean()
        target = labels[n:n + v]
        truth = target.argmax(1)
        best = None

        for blend in (0.0, 0.20, 0.40, 0.60, 0.80, 1.0):
            combined = ridge * (1.0 - blend) + svm * blend
            for exponent in (0.0, 0.08, 0.16, 0.24, 0.32):
                pred = combined * prior.pow(-exponent)[None, :]
                correct = int(
                    (pred.argmax(1) == truth).sum().item()
                )
                logits = pred * 18.0
                loss = float(
                    (
                        torch.logsumexp(logits, 1)
                        - logits.gather(1, truth[:, None]).squeeze(1)
                    ).mean().item()
                )
                self.calibration[(blend, exponent)] = (correct, loss)
                key = (
                    correct - 0.012 * v * loss
                    - 1.5 * abs(blend - 0.45)
                    - 2.0 * abs(exponent - 0.12)
                )
                if best is None or key > best:
                    best = key
                    self.blend = blend
                    self.prior_exponent = exponent

    def _solve_kernel(self, rows, labels):
        b = self.block_size
        blocks = self.blocks
        factor = []
        solved = []
        regularizer = max(self.lam, 0.025)

        for i in range(blocks):
            row = rows[i]
            current = []
            for j in range(i + 1):
                k = row[:, j * b:(j + 1) * b].float()
                for p in range(j):
                    other = current[p] if i == j else factor[j][p]
                    k.addmm_(
                        current[p], other.T, beta=1.0, alpha=-1.0
                    )

                if i == j:
                    k.diagonal().add_(regularizer)
                    l, info = torch.linalg.cholesky_ex(k)
                    if int(info.item()) != 0:
                        raise RuntimeError(
                            "Kernel Cholesky factorization failed"
                        )
                    current.append(l)
                    del l
                else:
                    current.append(torch.linalg.solve_triangular(
                        factor[j][j].T, k, upper=True, left=False
                    ))
                del k

            rows[i] = None
            del row
            factor.append(current)
            rhs = labels[i * b:(i + 1) * b].clone()
            for p in range(i):
                rhs.addmm_(current[p], solved[p], alpha=-1.0)
            solved.append(torch.linalg.solve_triangular(
                current[i], rhs, upper=False
            ))
            del rhs, current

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

        self._setup()
        self.n = len(y_train)
        self.classes = int(np.max(y_train)) + 1

        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        order = rng.permutation(self.n)
        learn_indices = order[:min(4096, self.n)]

        self.blocks = max(1, math.ceil(self.n / 4736))
        self.block_size = math.ceil(
            self.n / (self.blocks * 128)
        ) * 128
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
        torch.cuda.empty_cache()

        self._calibrate(rows, labels, rng)
        torch.cuda.empty_cache()

        if self.blend > 0:
            svm_coef = self._svm(
                rows, labels, self.padded_n, 24, rng
            )
            svm_coef.mul_(self.svm_scale * self.blend)
        else:
            svm_coef = None

        torch.cuda.empty_cache()
        if self.blend < 1.0:
            coef = self._solve_kernel(rows, labels)
            coef.mul_(1.0 - self.blend)
            if svm_coef is not None:
                coef.add_(svm_coef)
        else:
            coef = svm_coef

        del rows, svm_coef
        coef[self.n:].zero_()
        coef.sub_(coef.mean(1, keepdim=True))
        prior = labels[:self.n].sum(0).clamp_min_(1)
        prior.div_(prior.mean())
        self.class_scale = prior.pow(-self.prior_exponent)
        self.coef = coef.contiguous()
        self.coef_sum = self.coef.sum(0)
        self.score_offset = (
            (self.grand_mean + 0.015) * self.coef_sum
            - self.train_mean @ self.coef
        )
        torch.cuda.empty_cache()
        return self

    def _predict_block(self, raw):
        query = self._features(raw)
        scores = torch.zeros(
            (len(raw), self.classes), device=self.device
        )
        query_sum = torch.zeros(
            (len(raw), 1), device=self.device
        )
        stride = self.block_size * 6

        for start in range(0, self.padded_n, stride):
            stop = min(start + stride, self.padded_n)
            reference = self._slice(self.features, start, stop)
            k = self._kernel(query, reference)
            query_sum.add_(k.sum(1, keepdim=True))
            scores.addmm_(k, self.coef[start:stop])
            del k

        scores.add_(self.score_offset)
        scores.addcmul_(
            query_sum, self.coef_sum[None, :], value=-1.0 / self.n
        )
        scores.mul_(self.class_scale)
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
