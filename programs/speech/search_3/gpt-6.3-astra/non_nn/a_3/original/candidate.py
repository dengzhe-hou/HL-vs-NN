import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x / torch.linalg.vector_norm(
        x, dim=dim, keepdim=True
    ).clamp_min_(1e-7)


class _PatchDictionary:
    def __init__(self, height, width, step_t, step_f, bands,
                 components, clusters, beta, residual=False):
        self.height = height
        self.width = width
        self.step_t = step_t
        self.step_f = step_f
        self.bands = bands
        self.components = components
        self.clusters = clusters
        self.beta = beta
        self.residual = residual
        self.nt = (96 - height) // step_t + 1
        self.nf = (64 - width) // step_f + 1
        self.dim = clusters * (components if residual else bands)

    def setup(self, device, variant):
        self.device = device
        self.variant = variant

        t = (
            torch.arange(self.nt, device=device).float() * self.step_t
            + (self.height - 1) * 0.5
        )
        f = (
            torch.arange(self.nf, device=device).float() * self.step_f
            + (self.width - 1) * 0.5
        )

        margin = max(5.0, self.height * 0.35)
        tc = torch.linspace(margin, 95.0 - margin, 10, device=device)

        if variant == 0:
            ts = 5.8 if self.height <= 14 else 6.6
        else:
            ts = 5.1 if self.height <= 16 else 6.1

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
            fs = (
                (0.63 if variant == 0 else 0.58)
                * (64 - self.width) / (self.bands - 1)
            )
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
        return x.flatten(-2).contiguous()

    def normalize(self, x):
        x = x.float()
        x = x - x.mean(-1, keepdim=True)
        floor = 0.35 if self.variant == 0 else 0.23
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + floor)

    def sample(self, x, activity, count, generator):
        p = self.patches(x)
        n = len(x)

        if self.variant == 0:
            ti = torch.randint(
                self.nt, (n, count),
                device=self.device, generator=generator
            )
        else:
            importance = 0.35 + 0.65 * activity[:, self.patch_time]
            ti = torch.multinomial(
                importance, count, replacement=True, generator=generator
            )

        fi = torch.randint(
            self.nf, (n, count),
            device=self.device, generator=generator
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

        if self.variant == 0:
            ridge = eig.mean() * 0.015
            exponent = -0.40 if self.residual else -0.30
        else:
            ridge = eig.mean() * 0.025
            exponent = -0.43 if self.residual else -0.36

        self.projection = (
            vec * (eig + ridge).pow(exponent)[None]
        ).contiguous()

        z = torch.cat([
            _unit(block @ self.projection)
            for block in samples.split(16384)
        ], 0)
        del covariance, eig, vec

        if len(z) > 245760:
            ix = torch.randperm(
                len(z), device=self.device, generator=generator
            )[:245760]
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
        iterations = 26 if self.residual else 21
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
        self.projection_h = self.projection.half().contiguous()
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
        return _unit((p @ self.projection_h).float())

    def encode(self, x, activity):
        z = self.project(x)
        score = z.half() @ self.centers_h

        reliability = activity[:, self.patch_time]
        if self.variant == 0:
            reliability = 0.28 + 0.72 * reliability
        else:
            reliability = 0.38 + 0.62 * reliability
        reliability = reliability.unsqueeze(-1)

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

        score.sub_(1.0).mul_(self.beta).exp_()
        norms = torch.linalg.vector_norm(
            score, dim=-1, keepdim=True, dtype=torch.float32
        ).clamp_min_(1e-7)

        weight = reliability.expand(-1, -1, self.nf).reshape(
            len(x), -1, 1
        )
        score.mul_((weight / norms).clamp_max_(60000).half())

        pooled = torch.matmul(self.pool, score).float()
        pooled = pooled.reshape(
            len(x), 10, self.bands, self.clusters
        )

        if self.bands > 1:
            local_norm = pooled.square().sum(-1, keepdim=True)
            pooled.mul_(torch.rsqrt(local_norm + 0.012))

        if self.variant == 1:
            pooled.clamp_min_(0).pow_(0.82)

        return pooled.flatten(2)


class _SpeechKernel:
    def __init__(self, variant, n, classes):
        self.device = 'cuda'
        self.variant = variant
        self.n = n
        self.classes = classes
        self.batch_size = 64

        self.blocks = max(1, math.ceil(n / 3904))
        self.block_size = math.ceil(n / (self.blocks * 32)) * 32
        self.padded_n = self.blocks * self.block_size

        if variant == 0:
            self.views = (
                (0.000, 0.165, 1.000, 1.50),
                (-0.065, 0.165, 1.000, 1.00),
                (0.065, 0.165, 1.000, 1.00),
                (-0.028, 0.265, 0.975, 1.00),
                (0.028, 0.095, 1.025, 1.00),
            )
            self.weights = (0.29, 0.34, 0.20, 0.17)
            self.dictionaries = [
                _PatchDictionary(12, 12, 2, 2, 6, 48, 1024, 9.5),
                _PatchDictionary(24, 24, 3, 3, 5, 80, 1536, 12.0),
                _PatchDictionary(10, 64, 1, 1, 1, 48, 80, 23.0, True),
                _PatchDictionary(28, 64, 2, 1, 1, 96, 2816, 15.0),
            ]
            self.gamma = 0.235
        else:
            self.views = (
                (0.000, 0.120, 1.000, 1.70),
                (-0.080, 0.120, 1.000, 0.85),
                (0.080, 0.120, 1.000, 0.85),
                (-0.040, 0.210, 0.960, 1.00),
                (0.040, 0.210, 0.960, 1.00),
                (-0.035, 0.065, 1.045, 0.85),
                (0.035, 0.065, 1.045, 0.85),
            )
            self.weights = (0.265, 0.325, 0.225, 0.185)
            self.dictionaries = [
                _PatchDictionary(16, 12, 2, 2, 5, 64, 1024, 11.0),
                _PatchDictionary(30, 20, 3, 3, 4, 96, 1536, 13.5),
                _PatchDictionary(14, 64, 1, 1, 1, 64, 64, 25.0, True),
                _PatchDictionary(36, 64, 2, 1, 1, 112, 3072, 16.0),
            ]
            self.gamma = 0.275

        self._setup()

    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        self.short_window = torch.hann_window(240, device=d)
        self.long_window = torch.hann_window(480, device=d)
        bins = torch.arange(257, device=d).float() * 31.25

        lo = math.log1p(45.0 / 700.0)
        hi = math.log1p(7800.0 / 700.0)
        edges = 700.0 * (
            torch.linspace(lo, hi, 66, device=d).exp() - 1.0
        )
        slopes = (
            bins[None, :] - edges[:-1, None]
        ) / edges.diff()[:, None]

        filters = torch.minimum(
            slopes[:-1], 1.0 - slopes[1:]
        ).clamp_min_(0)
        filters.div_(filters.sum(1, keepdim=True).clamp_min_(1e-7))

        response = 0.012 + 3.88 * torch.sin(
            math.pi * bins / 16000.0
        ).square()

        if self.variant == 1:
            response = response.pow(0.82)

        self.filters = (filters * response[None, :]).contiguous()
        self.plain_filters = filters.contiguous()

        self.timeline = (
            torch.arange(96, device=d, dtype=torch.float32) + 0.5
        ) / 96.0

        self.freq_maps = []
        base = edges[1:-1]

        for shift, _, _, _ in self.views:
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

        positions = torch.arange(101, device=d).float()
        distance = positions[:, None] - positions[None, :]
        temporal = torch.exp(-distance.abs() / 9.0)
        temporal.div_(temporal.sum(1, keepdim=True))
        self.temporal_average = temporal.contiguous()

        for dictionary in self.dictionaries:
            dictionary.setup(d, self.variant)

    def _smooth(self, x):
        return (
            x[:, self.smooth_index] * self.smooth_weights
        ).sum(-1)

    def _spectrum(self, raw):
        x = raw.float().mul_(1.0 / 32768.0)
        x = x - x.mean(1, keepdim=True)

        if self.variant == 0:
            window = self.window
            length = 400
        else:
            window = self.long_window
            length = 480

        power = torch.stft(
            x, n_fft=512, hop_length=160, win_length=length,
            window=window, center=True, pad_mode='reflect',
            return_complex=True
        ).abs().square_()

        short = torch.stft(
            x, n_fft=512, hop_length=160, win_length=240,
            window=self.short_window, center=True, pad_mode='reflect',
            return_complex=True
        ).abs().square_()

        if self.variant == 0:
            power.mul_(0.70).add_(short, alpha=0.50)
        else:
            power.mul_(0.48).add_(short, alpha=0.88)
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
        energy.div_(energy.amax(1, keepdim=True).clamp_min_(1e-8))
        noise_level = energy.sort(1).values[:, 12:13]

        if self.variant == 0:
            threshold = (noise_level * 3.0 + 0.006).clamp_(0.006, 0.18)
            activity = torch.sigmoid(
                1.25 * ((energy + 1e-8).log() - threshold.log())
            )
        else:
            threshold = (noise_level * 2.5 + 0.004).clamp_(0.004, 0.16)
            activity = torch.sigmoid(
                1.10 * ((energy + 1e-8).log() - threshold.log())
            )

            high = mel[:, :, 37:].mean(2)
            high = self._smooth(high)
            high.div_(high.amax(1, keepdim=True).clamp_min_(1e-8))
            high_floor = high.sort(1).values[:, 15:16]
            high_threshold = (3.5 * high_floor + 0.018).clamp_(0.018, 0.24)
            frication = torch.sigmoid(
                1.3 * ((high + 1e-8).log() - high_threshold.log())
            )
            activity = activity + 0.32 * (1.0 - activity) * frication

        activity = self._smooth(activity)

        floor = mel.sort(1).values[:, 13:14, :]
        reference = emphasized.amax(1, keepdim=True).unsqueeze(-1)

        if self.variant == 0:
            floor = 0.85 * floor + 0.00055 * reference + 1e-10
            logmel = torch.log1p(mel / floor)
        else:
            floor = 0.72 * floor + 0.00028 * reference + 1e-10
            logmel = torch.log1p(mel / floor)
            local = self.temporal_average @ mel
            adaptive = torch.log1p(
                mel / (floor + 0.075 * local)
            )
            logmel.mul_(0.62).add_(adaptive, alpha=0.58)

        logmel.clamp_(0, 12.0)
        return logmel, activity

    def _warp(self, mel, activity, view):
        _, base, stretch, _ = self.views[view]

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

        if view:
            index, alpha = self.freq_maps[view]
            low = x.index_select(2, index)
            x = low + alpha * (x.index_select(2, index + 1) - low)

        if self.variant == 0:
            x = x - 0.78 * x.mean(1, keepdim=True)
        else:
            mean = x.mean(1, keepdim=True)
            x = x - 0.88 * mean
            scale = x.square().mean(1, keepdim=True)
            x = x * (scale + 0.75).pow(-0.16)

        return x.contiguous(), a.contiguous()

    def learn_dictionaries(self, X, indices, generator):
        samples = [[] for _ in self.dictionaries]

        for start in range(0, len(indices), 64):
            ix = indices[start:start + 64]
            raw = torch.as_tensor(X[ix], device=self.device)
            mel, activity = self._spectrum(raw)
            view = (start // 64) % len(self.views)
            x, a = self._warp(mel, activity, view)

            for j, dictionary in enumerate(self.dictionaries):
                count = 48 if j != 2 else 36
                samples[j].append(
                    dictionary.sample(x, a, count, generator)
                )

        for j, dictionary in enumerate(self.dictionaries):
            data = torch.cat(samples[j], 0)
            samples[j].clear()
            dictionary.fit(data, generator)
            del data

    def _local_kernel(self, s, off_diagonal=False):
        s = s.mul(self.gamma).add_(1.0 - self.gamma)
        if off_diagonal:
            s.mul_(0.49)
        return s / (2.0 - s)

    def _alignment_norm(self, features):
        n = features[0][0].shape[1]
        adjacent = torch.zeros((9, n), device=self.device)
        diagonal = torch.zeros((10, n), device=self.device)

        for weight, (q, norm) in zip(self.weights, features):
            v = q.float()
            prod = (v[:-1] * v[1:]).sum(-1)
            prod.mul_(norm[:-1]).mul_(norm[1:])
            adjacent.add_(prod, alpha=weight)
            diagonal.add_((norm > 0).float(), alpha=weight)
            del v, prod

        g = self._local_kernel(diagonal)
        h = self._local_kernel(adjacent, True)

        center = g[0]
        side = torch.zeros_like(center)

        for t in range(1, 10):
            side = (center + side) * h[t - 1]
            center = (center + 2.0 * side) * g[t]

        return center.clamp_min_(1e-9).rsqrt_()

    def _features(self, raw):
        mel, activity = self._spectrum(raw)
        result = [None] * len(self.dictionaries)

        for view, (_, _, _, weight) in enumerate(self.views):
            x, a = self._warp(mel, activity, view)

            for j, dictionary in enumerate(self.dictionaries):
                z = dictionary.encode(x, a)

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
            norm.masked_fill_(q.abs().amax(-1) == 0, 0)

            encoded.append((
                q.transpose(0, 1).contiguous(),
                norm.T.contiguous()
            ))

        return encoded, self._alignment_norm(encoded)

    def _allocate_features(self):
        data = []
        for dictionary in self.dictionaries:
            q = torch.zeros(
                (10, self.padded_n, dictionary.dim),
                dtype=torch.int8, device=self.device
            )
            norm = torch.zeros(
                (10, self.padded_n),
                dtype=torch.float32, device=self.device
            )
            data.append((q, norm))

        inv = torch.zeros(self.padded_n, device=self.device)
        self.features = data, inv

    def encode_training(self, X, order):
        self._allocate_features()
        stored, stored_inv = self.features

        for start in range(0, len(order), self.batch_size):
            stop = min(start + self.batch_size, len(order))
            raw = torch.as_tensor(X[order[start:stop]], device=self.device)
            encoded, inv = self._features(raw)

            for (q, norm), (out_q, out_norm) in zip(encoded, stored):
                out_q[:, start:stop].copy_(q)
                out_norm[:, start:stop].copy_(norm)

            stored_inv[start:stop].copy_(inv)
            del raw, encoded, inv

    @staticmethod
    def _slice(features, start, stop):
        data, inv = features
        return (
            [(q[:, start:stop], norm[:, start:stop]) for q, norm in data],
            inv[start:stop]
        )

    def _kernel_stats(self, left, right):
        left_data, left_inv = left
        right_data, right_inv = right

        m = left_data[0][0].shape[1]
        n = right_data[0][0].shape[1]

        mean = torch.zeros((m, n), device=self.device)
        second = torch.zeros_like(mean)

        center = None
        upper = None
        lower = None
        next_lower = None

        for t in range(10):
            begin = max(0, t - 1)
            end = min(10, t + 2)
            count = end - begin

            region = torch.zeros(
                (count, m, n), device=self.device
            )

            for weight, (x, xs), (y, ys) in zip(
                    self.weights, left_data, right_data):
                a = x[begin:end].reshape(count * m, -1)
                dot = torch._int_mm(a, y[t].T).float()
                dot = dot.reshape(count, m, n)
                dot.mul_(xs[begin:end, :, None])
                dot.mul_(ys[t, None, None, :])
                region.add_(dot, alpha=weight)
                del a, dot

            diag = region[t - begin]
            mean.add_(diag)
            second.addcmul_(diag, diag)

            if t == 0:
                center = self._local_kernel(diag)
                upper = torch.zeros_like(center)
                lower = torch.zeros_like(center)
            else:
                up_score = self._local_kernel(region[0], True)
                upper.add_(center).mul_(up_score)
                lower.add_(center).mul_(next_lower)
                center.add_(upper).add_(lower)
                center.mul_(self._local_kernel(diag))
                del up_score

            if t < 9:
                next_lower = self._local_kernel(region[-1], True)

            del diag, region

        center.mul_(left_inv[:, None])
        center.mul_(right_inv[None, :])

        mean.mul_(0.1)
        second.mul_(0.1)
        return mean, second, center

    @staticmethod
    def _combine(mean, second, alignment, params):
        linear, quadratic, cubic, local, elastic = params

        out = second.mul(local)

        if linear:
            out.add_(mean, alpha=linear)
        if quadratic:
            out.addcmul_(mean, mean, value=quadratic)
        if cubic:
            temp = mean.square()
            out.addcmul_(temp, mean, value=cubic)
        if elastic:
            out.add_(alignment, alpha=elastic)

        return out

    def _kernel(self, left, right):
        stats = self._kernel_stats(left, right)
        return self._combine(*stats, self.kernel_params)

    def _validation_stats(self, n, v):
        size = n + v
        arrays = [
            torch.empty((size, n), device=self.device)
            for _ in range(3)
        ]

        step = 2048

        for col in range(0, n, step):
            col_end = min(col + step, n)
            right = self._slice(self.features, col, col_end)

            for row in range(col, size, step):
                row_end = min(row + step, size)
                left = self._slice(self.features, row, row_end)
                stats = self._kernel_stats(left, right)

                for out, value in zip(arrays, stats):
                    out[row:row_end, col:col_end].copy_(value)
                    if row != col and row < n:
                        upper_end = min(row_end, n)
                        out[col:col_end, row:upper_end].copy_(
                            value[:upper_end - row].T
                        )

                del stats, value

        return arrays

    def select_kernel(self, labels):
        if self.variant == 0:
            self.kernel_params = (0.10, 0.40, 0.16, 0.14, 0.20)
        else:
            self.kernel_params = (0.07, 0.29, 0.16, 0.13, 0.35)

        self.lam = 0.055
        self.inner = {}

        if self.n < 6144:
            return

        n = min(12288, (self.n * 3 // 4 // 2048) * 2048)
        v = min(4096, ((self.n - n) // 128) * 128)

        if n < 2048 or v < 128:
            return

        arrays = self._validation_stats(n, v)
        train_stats = [a[:n] for a in arrays]
        valid_stats = [a[n:] for a in arrays]

        candidates = (
            (0.42, 0.32, 0.00, 0.16, 0.10),
            (0.12, 0.50, 0.23, 0.15, 0.00),
            (0.10, 0.40, 0.16, 0.14, 0.20),
            (0.07, 0.29, 0.16, 0.13, 0.35),
            (0.03, 0.17, 0.13, 0.12, 0.55),
            (0.05, 0.18, 0.10, 0.37, 0.30),
            (0.03, 0.18, 0.46, 0.13, 0.20),
        )

        regularizers = (0.012, 0.045, 0.16, 0.48)
        target = labels[n:n + v]
        truth = target.argmax(1)

        counts = labels[:n].sum(0).clamp_min_(1.0)
        balance = (counts.mean() / counts).pow(0.16)

        best = None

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
                raw_correct = (pred.argmax(1) == truth).float().mean()
                balanced_correct = (
                    (pred * balance).argmax(1) == truth
                ).float().mean()
                error = (pred - target).square().sum() / v

                raw_correct = float(raw_correct.item())
                balanced_correct = float(balanced_correct.item())
                error = float(error.item())

                self.inner[(params, lam)] = (
                    raw_correct, balanced_correct, error
                )

                value = (
                    0.40 * raw_correct
                    + 0.60 * balanced_correct
                    - 0.045 * error
                )

                if best is None or value > best:
                    best = value
                    self.kernel_params = params
                    self.lam = lam

                del chol, coef, pred

            del k, vk

        del arrays, train_stats, valid_stats

    def solve_kernel(self, labels):
        block_size = self.block_size
        blocks = self.blocks

        slices = [
            self._slice(
                self.features, j * block_size, (j + 1) * block_size
            )
            for j in range(blocks)
        ]

        factor = [[None] * (i + 1) for i in range(blocks)]
        solved = []

        calibration = []
        calibration_start = max(
            1, blocks - max(1, math.ceil(11500 / block_size))
        )

        for j in range(blocks):
            for i in range(j, blocks):
                k = self._kernel(slices[i], slices[j])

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

            start = j * block_size
            stop = (j + 1) * block_size
            rhs = labels[start:stop].clone()

            for p in range(j):
                rhs.addmm_(factor[j][p], solved[p], alpha=-1.0)

            if j >= calibration_start and start < self.n:
                valid_count = min(stop, self.n) - start
                calibration.append(
                    labels[start:start + valid_count] - rhs[:valid_count]
                )

            solved.append(torch.linalg.solve_triangular(
                factor[j][j], rhs, upper=False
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

        self.coef = torch.cat(answer, 0).contiguous()

        if calibration:
            self.calibration = torch.cat(calibration, 0)
        else:
            self.calibration = None

    def scores(self, raw):
        query = self._features(raw)

        scores = torch.zeros(
            (len(raw), self.classes), device=self.device
        )

        stride = self.block_size * 6

        for start in range(0, self.padded_n, stride):
            stop = min(start + stride, self.padded_n)
            reference = self._slice(self.features, start, stop)
            k = self._kernel(query, reference)
            scores.addmm_(k, self.coef[start:stop])
            del k

        return scores


class Classifier:
    def __init__(self):
        self.device = 'cuda'
        self.prediction_batch = 16

    def _calibrate(self, labels):
        self.blend = 0.55
        self.balance_power = 0.15
        self.calibration_results = {}

        counts = labels[:self.n].sum(0).clamp_min_(1.0)
        ratio = counts.mean() / counts

        first = self.models[0].calibration
        second = self.models[1].calibration

        if first is not None and second is not None:
            count = min(len(first), len(second))
            if count >= 1024:
                first = first[-count:]
                second = second[-count:]
                target = labels[self.n - count:self.n]
                truth = target.argmax(1)

                best = None

                for alpha in (0.30, 0.40, 0.50, 0.60, 0.70):
                    score = first * alpha + second * (1.0 - alpha)

                    for power in (
                        0.00, 0.06, 0.12, 0.18, 0.24, 0.30, 0.36
                    ):
                        adjusted = score * ratio.pow(power)
                        correct = (
                            adjusted.argmax(1) == truth
                        ).float().mean()

                        true_score = adjusted.gather(
                            1, truth[:, None]
                        ).squeeze(1)

                        competing = adjusted.clone()
                        competing.scatter_(
                            1, truth[:, None], -float('inf')
                        )
                        margin = true_score - competing.amax(1)

                        soft = torch.sigmoid(margin * 32.0).mean()
                        acc = float(correct.item())
                        smooth = float(soft.item())

                        self.calibration_results[(alpha, power)] = (
                            acc, smooth
                        )

                        value = (
                            0.65 * acc + 0.35 * smooth
                            - 0.003 * (alpha - 0.50) ** 2
                            - 0.004 * (power - 0.16) ** 2
                        )

                        if best is None or value > best:
                            best = value
                            self.blend = alpha
                            self.balance_power = power

        self.balance = ratio.pow(self.balance_power)

        for model in self.models:
            model.calibration = None

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self.n = len(y_train)
        self.classes = int(np.max(y_train)) + 1

        rng = np.random.default_rng(seed)
        order = rng.permutation(self.n)

        self.models = [
            _SpeechKernel(0, self.n, self.classes),
            _SpeechKernel(1, self.n, self.classes)
        ]

        padded_n = self.models[0].padded_n

        labels = torch.zeros(
            (padded_n, self.classes),
            dtype=torch.float32, device=self.device
        )

        target = torch.as_tensor(
            np.asarray(y_train)[order],
            device=self.device, dtype=torch.long
        )
        labels[:self.n].scatter_(1, target[:, None], 1.0)

        for variant, model in enumerate(self.models):
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed) + variant * 100003)

            if variant == 0:
                learn_indices = order[:min(5120, self.n)]
            else:
                learn_indices = rng.choice(
                    order, min(5120, self.n), replace=False
                )

            model.learn_dictionaries(
                X_train, learn_indices, generator
            )
            torch.cuda.empty_cache()

        for variant, model in enumerate(self.models):
            model.encode_training(X_train, order)
            torch.cuda.empty_cache()

            model.select_kernel(labels)
            torch.cuda.empty_cache()

            model.solve_kernel(labels)
            torch.cuda.empty_cache()

            if variant == 0:
                model.features = None
                torch.cuda.empty_cache()

        self._calibrate(labels)
        del labels, target
        torch.cuda.empty_cache()

        self.models[0].encode_training(X_train, order)
        torch.cuda.empty_cache()

        self.inner = [model.inner for model in self.models]
        self.kernel_params = [
            model.kernel_params for model in self.models
        ]
        self.lam = [model.lam for model in self.models]

        return self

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

            scores = self.models[0].scores(raw)
            scores.mul_(self.blend)
            scores.add_(
                self.models[1].scores(raw),
                alpha=1.0 - self.blend
            )
            scores.mul_(self.balance)

            output.append(scores[:n].argmax(1))

        return torch.cat(output).cpu().numpy()
