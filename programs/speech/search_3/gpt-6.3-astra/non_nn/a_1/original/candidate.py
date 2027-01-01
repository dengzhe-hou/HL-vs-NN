import math
import time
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

    def setup(self, device):
        self.device = device
        t = (
            torch.arange(self.nt, device=device).float() * self.step_t
            + (self.height - 1) * 0.5
        )
        f = (
            torch.arange(self.nf, device=device).float() * self.step_f
            + (self.width - 1) * 0.5
        )

        tc = torch.linspace(
            max(5.0, self.height * 0.35),
            min(90.0, 95.0 - self.height * 0.35),
            10, device=device
        )
        ts = 5.8 if self.height <= 14 else 6.6
        pt = torch.exp(-0.5 * ((tc[:, None] - t[None]) / ts).square())
        pt = pt / pt.sum(1, keepdim=True)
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
            pf = pf / pf.sum(1, keepdim=True)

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
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.35)

    def sample(self, x, activity, count, generator):
        patches = self.patches(x)
        n = len(x)
        prob = 0.22 + 0.78 * activity[:, self.patch_time]
        ti = torch.multinomial(
            prob, count, replacement=True, generator=generator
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
        self.projection = (
            vec * (eig + ridge).pow(exponent)[None]
        ).contiguous()

        z = torch.cat([
            _unit(block @ self.projection)
            for block in samples.split(16384)
        ], 0)
        del covariance, eig, vec, samples

        if len(z) > 230400:
            ix = torch.randperm(
                len(z), device=self.device, generator=generator
            )[:230400]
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
        iterations = 28 if self.residual else 23

        for iteration in range(iterations):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(self.clusters, device=self.device)
            ch = centers.half().T.contiguous()

            for start in range(0, len(z), 8192):
                end = min(start + 8192, len(z))
                indices = (zh[start:end] @ ch).argmax(1)
                sums.index_add_(0, indices, z[start:end])
                counts.index_add_(
                    0, indices,
                    torch.ones(end - start, device=self.device)
                )

            replacements = torch.randint(
                len(z), (self.clusters,),
                device=self.device, generator=generator
            )
            centers = torch.where(
                (counts < 1)[:, None], z[replacements], _unit(sums)
            )

        self.centers = centers.contiguous()
        self.centers_h = centers.T.half().contiguous()
        self.projection_h = self.projection.half()
        self.mean_h = self.mean.half()

        if self.residual:
            counts = torch.zeros(self.clusters, device=self.device)
            sums = torch.zeros_like(centers)
            for start in range(0, len(z), 8192):
                block = zh[start:start + 8192]
                prob = (block @ self.centers_h).float()
                prob.mul_(self.beta)
                prob = prob.softmax(1)
                counts.add_(prob.sum(0))
                sums.addmm_(prob.T, z[start:start + len(block)])
            self.prior_scale = (
                counts / counts.mean().clamp_min(1e-6)
            ).clamp_(0.2, 5.0).pow_(-0.25)
            conditional_mean = sums / counts[:, None].clamp_min(1e-5)
            self.residual_centers = (
                0.72 * self.centers + 0.28 * conditional_mean
            ).contiguous()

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
        reliability = (0.25 + 0.75 * reliability).unsqueeze(-1)

        if self.residual:
            prob = (score.float() * self.beta).softmax(-1)
            prob.mul_(reliability)
            b = len(x)
            weights = self.time_pool[None, :, :, None] * prob[:, None]
            mass = weights.sum(2)
            weights = weights.permute(0, 1, 3, 2).reshape(
                b, 10 * self.clusters, self.nt
            )
            first = torch.bmm(weights, z).reshape(
                b, 10, self.clusters, self.components
            )
            first.sub_(mass[..., None] * self.residual_centers)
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
            (0.000, 0.165, 1.000, 0.00, 0.78, 1.65),
            (-0.065, 0.165, 1.000, 0.00, 0.78, 1.00),
            (0.065, 0.165, 1.000, 0.00, 0.78, 1.00),
            (-0.028, 0.265, 0.975, 0.00, 0.78, 1.00),
            (0.028, 0.095, 1.025, 0.00, 0.78, 1.00),
            (-0.095, 0.135, 1.015, 0.35, 0.74, 0.66),
            (0.095, 0.195, 0.985, 0.35, 0.74, 0.66),
            (-0.035, 0.115, 1.000, 0.90, 0.88, 0.92),
            (0.035, 0.115, 1.000, 0.90, 0.88, 0.92),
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
        slopes = (bins[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min_(0)
        filters.div_(filters.sum(1, keepdim=True).clamp_min_(1e-7))

        response = 0.012 + 3.88 * torch.sin(
            math.pi * bins / 16000.0
        ).square()
        self.filters = (filters * response[None]).contiguous()
        self.plain_filters = filters.contiguous()
        self.timeline = (
            torch.arange(96, device=d, dtype=torch.float32) + 0.5
        ) / 96.0
        self.freq_maps = []

        base = edges[1:-1]
        for shift, _, _, _, _, _ in self.views:
            modified = base * (1.0 + shift * (1.0 - base / 10000.0))
            coordinate = (
                (torch.log1p(modified / 700.0) - lo) * 65.0 / (hi - lo)
                - 1.0
            ).clamp_(0, 63)
            index = coordinate.floor().long().clamp_(0, 62)
            alpha = coordinate - index
            self.freq_maps.append((index, alpha[None, None]))

        offsets = torch.arange(-5, 6, device=d)
        self.smooth_index = (
            torch.arange(101, device=d)[:, None] + offsets[None]
        ).clamp_(0, 100)
        smooth = torch.exp(-0.5 * (offsets.float() / 2.4).square())
        self.smooth_weights = smooth / smooth.sum()

        self.dictionaries = [
            _PatchDictionary(12, 12, 2, 2, 6, 48, 1024, 9.5),
            _PatchDictionary(24, 24, 3, 3, 5, 80, 1280, 12.0),
            _PatchDictionary(10, 64, 1, 1, 1, 48, 96, 23.0, True),
            _PatchDictionary(28, 64, 2, 1, 1, 96, 3072, 15.0),
        ]
        for dictionary in self.dictionaries:
            dictionary.setup(d)

    def _smooth(self, x):
        return (x[:, self.smooth_index] * self.smooth_weights).sum(-1)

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
        energy = self._smooth(energy)
        energy.div_(energy.amax(1, keepdim=True).clamp_min_(1e-8))
        noise_level = energy.sort(1).values[:, 12:13]
        threshold = (noise_level * 3.0 + 0.006).clamp_(0.006, 0.18)
        activity = torch.sigmoid(
            1.25 * ((energy + 1e-8).log() - threshold.log())
        )
        activity = self._smooth(activity)

        floor = mel.sort(1).values[:, 13:14]
        reference = emphasized.amax(1, keepdim=True).unsqueeze(-1)
        floor = 0.85 * floor + 0.00055 * reference + 1e-10
        logmel = torch.log1p(mel / floor).clamp_(0, 12.0)

        contrast = self._smooth(logmel.mean(2))
        low = contrast.sort(1).values[:, 12:13]
        high = contrast.amax(1, keepdim=True)
        contrast = (contrast - low) / (high - low).clamp_min_(0.35)
        contrast = self._smooth(
            torch.sigmoid(13.0 * (contrast - 0.18))
        )
        alternate = 0.30 * activity + 0.70 * contrast
        return logmel, activity, alternate

    def _warp(self, mel, activity, alternate, view):
        _, base, stretch, blend, cmn, _ = self.views[view]
        if blend:
            activity = torch.lerp(activity, alternate, blend)
        density = base + (1.0 - base) * activity
        cumulative = density.cumsum(1)
        target = (
            (self.timeline[None] - 0.5) * stretch + 0.5
        ).clamp(0.0001, 0.9999) * cumulative[:, -1:]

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

        x = x - cmn * x.mean(1, keepdim=True)
        return x.contiguous(), a.contiguous()

    def _learn_dictionaries(self, X, indices, generator):
        samples = [[] for _ in self.dictionaries]
        for start in range(0, len(indices), 64):
            ix = indices[start:start + 64]
            raw = torch.as_tensor(X[ix], device=self.device)
            spectrum = self._spectrum(raw)
            view = (start // 64) % len(self.views)
            x, activity = self._warp(*spectrum, view)

            for j, dictionary in enumerate(self.dictionaries):
                count = 48 if j != 2 else 40
                samples[j].append(
                    dictionary.sample(x, activity, count, generator)
                )

        for j, dictionary in enumerate(self.dictionaries):
            data = torch.cat(samples[j], 0)
            samples[j].clear()
            dictionary.fit(data, generator)
            del data

    def _features(self, raw):
        spectrum = self._spectrum(raw)
        result = [None] * len(self.dictionaries)

        for view in range(len(self.views)):
            x, a = self._warp(*spectrum, view)
            weight = self.views[view][-1]
            for j, dictionary in enumerate(self.dictionaries):
                z = dictionary.encode(x, a)
                if dictionary.residual:
                    z = z.sign() * z.abs().sqrt()
                z = _unit(z)
                if view == 0:
                    result[j] = z.mul_(weight)
                else:
                    result[j].add_(z, alpha=weight)
                del z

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
            second.addcmul_(region, region)

        mean.mul_(0.1)
        second.mul_(0.1)
        return mean, second

    @staticmethod
    def _combine(mean, second, params):
        linear, quadratic, cubic, local = params
        out = second.mul(local)
        if linear:
            out.add_(mean, alpha=linear)
        if quadratic:
            out.addcmul_(mean, mean, value=quadratic)
        if cubic:
            temp = mean.square()
            out.addcmul_(temp, mean, value=cubic)
        return out

    def _kernel(self, left, right):
        mean, second = self._kernel_stats(left, right)
        return self._combine(mean, second, self.kernel_params)

    @staticmethod
    def _quality(pred, target):
        correct = (pred.argmax(1) == target).float().mean()
        true = pred.gather(1, target[:, None]).squeeze(1)
        gap = (true - pred.mean(1)).mean().clamp_min(1e-4)
        logits = pred * (8.0 / gap)
        loss = (
            torch.logsumexp(logits, 1)
            - logits.gather(1, target[:, None]).squeeze(1)
        ).mean()
        return float((correct - 0.055 * loss).item())

    def _select_kernel(self, labels):
        self.kernel_params = (0.12, 0.50, 0.23, 0.15)
        self.lam = 0.055
        self.inner = {}

        if self.n < 4096:
            return

        n = min(15360, (self.n * 3 // 4 // 128) * 128)
        v = min(3584, ((self.n - n) // 128) * 128)
        if n < 1024 or v < 128:
            return

        train = self._slice(self.features, 0, n)
        valid = self._slice(self.features, n, n + v)

        train_mean, train_second = self._kernel_stats(train, train)
        valid_mean, valid_second = self._kernel_stats(valid, train)
        target = labels[n:n + v].argmax(1)

        candidates = (
            (0.55, 0.30, 0.00, 0.15),
            (0.25, 0.45, 0.10, 0.20),
            (0.12, 0.50, 0.23, 0.15),
            (0.03, 0.22, 0.55, 0.20),
            (0.15, 0.20, 0.15, 0.50),
            (0.00, 0.65, 0.05, 0.30),
        )
        regularizers = (0.008, 0.035, 0.14, 0.50)
        best = -math.inf

        for params in candidates:
            k = self._combine(train_mean, train_second, params)
            vk = self._combine(valid_mean, valid_second, params)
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
                quality = self._quality(pred, target)
                correct = int((pred.argmax(1) == target).sum().item())
                self.inner[(params, lam)] = (correct, quality)
                if quality > best:
                    best = quality
                    self.kernel_params = params
                    self.lam = lam
                del chol, coef, pred
            del k, vk

    @staticmethod
    def _backsolve(factor, solved, release):
        blocks = len(solved)
        answer = [None] * blocks
        for j in range(blocks - 1, -1, -1):
            rhs = solved[j].clone()
            for i in range(j + 1, blocks):
                rhs.addmm_(factor[i][j].T, answer[i], alpha=-1.0)
                if release:
                    factor[i][j] = None
            answer[j] = torch.linalg.solve_triangular(
                factor[j][j].T, rhs, upper=True
            )
            if release:
                factor[j][j] = None
        return torch.cat(answer, 0).contiguous()

    def _solve_kernel(self, labels):
        b = self.block_size
        blocks = self.blocks
        slices = [
            self._slice(self.features, j * b, (j + 1) * b)
            for j in range(blocks)
        ]
        factor = [[None] * (i + 1) for i in range(blocks)]
        solved = []
        self.validation_ridge = None
        self.validation_coef = None

        for j in range(blocks):
            for i in range(j, blocks):
                k = self._kernel(slices[i], slices[j])
                for p in range(j):
                    k.addmm_(
                        factor[i][p], factor[j][p].T, alpha=-1.0
                    )

                if i == j:
                    k.diagonal().add_(self.lam)
                    l, info = torch.linalg.cholesky_ex(k)
                    if int(info.item()) != 0:
                        raise RuntimeError("Kernel factorization failed")
                    factor[i][j] = l
                    del l
                else:
                    factor[i][j] = torch.linalg.solve_triangular(
                        factor[j][j].T, k, upper=True, left=False
                    )
                del k

            rhs = labels[j * b:(j + 1) * b].clone()
            for p in range(j):
                rhs.addmm_(factor[j][p], solved[p], alpha=-1.0)

            if j == blocks - 1 and j > 0:
                nv = self.n - j * b
                self.validation_ridge = (
                    labels[j * b:self.n] - rhs[:nv]
                ).contiguous()
                self.validation_coef = self._backsolve(
                    factor, solved, False
                )

            solved.append(torch.linalg.solve_triangular(
                factor[j][j], rhs, upper=False
            ))
            del rhs

        self.coef = self._backsolve(factor, solved, True)

    def _materialize_kernel(self):
        n = self.padded_n
        gram = torch.empty(
            (n, n), device=self.device, dtype=torch.float16
        )
        b = self.block_size
        for i in range(self.blocks):
            lo = i * b
            hi = lo + b
            left = self._slice(self.features, lo, hi)
            for j in range(i + 1):
                start = j * b
                stop = start + b
                right = self._slice(self.features, start, stop)
                k = self._kernel(left, right)
                gram[lo:hi, start:stop].copy_(k)
                if i != j:
                    gram[start:stop, lo:hi].copy_(k.T)
                del k
        return gram

    def _active_matrix(self, gram, indices, diagonal):
        n = len(indices)
        size = ((n + 127) // 128) * 128
        matrix = torch.empty(
            (size, size), device=self.device, dtype=torch.float32
        )
        if size != n:
            matrix[n:].zero_()
            matrix[:, n:].zero_()
            matrix.diagonal()[n:].fill_(1.0)

        for start in range(0, n, 1024):
            stop = min(n, start + 1024)
            rows = indices[start:stop]
            block = gram[rows[:, None], indices[None]]
            matrix[start:stop, :n].copy_(block)
            del block

        matrix.diagonal()[:n].copy_(1.0 + diagonal)
        return matrix

    def _active_scores(self, gram, indices, coef, n):
        scores = torch.zeros(n, device=self.device)
        for start in range(0, len(indices), 1024):
            stop = min(len(indices), start + 1024)
            rows = torch.index_select(
                gram[:, :n], 0, indices[start:stop]
            ).float()
            scores.addmv_(rows.T, coef[start:stop])
            del rows
        return scores

    def _binary_fit(self, gram, positive, initial, n, warm=None,
                    iterations=10):
        pos_count = int(positive.sum().item())
        if pos_count == 0:
            return (
                torch.zeros(n, device=self.device),
                torch.zeros((), device=self.device)
            )

        max_active = min(n, 20480)
        if warm is None:
            budget = min(
                max_active, max(2048, pos_count * 4)
            )
            priority = -initial.clone()
            priority[positive] = 1e6
            indices = priority.topk(budget, sorted=False).indices
            indices = indices.sort().values
        else:
            old_coef, old_bias = warm
            old_indices = torch.nonzero(
                old_coef.abs() > 1e-6, as_tuple=False
            ).flatten()
            if len(old_indices):
                scores = self._active_scores(
                    gram, old_indices, old_coef[old_indices], n
                )
                scores.add_(old_bias)
                violation = torch.where(
                    positive, 1.0 - scores, scores
                )
                mask = violation > 0.0
                mask[old_indices] = True
                indices = torch.nonzero(mask, as_tuple=False).flatten()
                if len(indices) > max_active:
                    priority = violation.clone()
                    priority[old_indices] += 0.025
                    indices = priority.topk(
                        max_active, sorted=False
                    ).indices.sort().values
            else:
                indices = torch.nonzero(
                    positive, as_tuple=False
                ).flatten()

        previous = None
        best_objective = math.inf
        best_coef = None
        best_bias = None
        lam = max(0.065, min(0.24, self.lam * 1.75))
        pos_lam = lam * 0.72

        for iteration in range(iterations):
            if not len(indices):
                break

            target = positive[indices].float()
            diagonal = lam + (pos_lam - lam) * target
            matrix = self._active_matrix(gram, indices, diagonal)
            size = len(matrix)
            rhs = torch.zeros((size, 2), device=self.device)
            rhs[:len(indices), 0] = target
            rhs[:len(indices), 1] = 1.0

            chol, info = torch.linalg.cholesky_ex(matrix)
            del matrix
            if int(info.item()) != 0:
                del chol
                break
            solution = torch.cholesky_solve(rhs, chol)[:len(indices)]
            del chol, rhs

            bias = (
                solution[:, 0].sum()
                / solution[:, 1].sum().clamp_min(1e-7)
            )
            coef = (
                solution[:, 0] - bias * solution[:, 1]
            ).contiguous()
            del solution

            scores = self._active_scores(gram, indices, coef, n)
            regularity = torch.dot(coef, scores[indices])
            scores.add_(bias)

            violation = torch.where(
                positive, 1.0 - scores, scores
            )
            losses = violation.clamp_min(0).square()
            objective = (
                regularity
                + losses.sum() / lam
                + losses[positive].sum() * (1.0 / pos_lam - 1.0 / lam)
            )
            value = float(objective.item())

            if value < best_objective:
                best_objective = value
                best_coef = torch.zeros(n, device=self.device)
                best_coef[indices] = coef
                best_bias = bias.clone()

            next_indices = torch.nonzero(
                violation > 0.0, as_tuple=False
            ).flatten()

            if len(next_indices) > max_active:
                priority = violation.clone()
                priority[indices] += 0.012
                priority[positive] += 0.010
                next_indices = priority.topk(
                    max_active, sorted=False
                ).indices.sort().values

            if len(next_indices) == len(indices):
                if torch.equal(next_indices, indices):
                    break

            if previous is not None and len(previous) == len(next_indices):
                if torch.equal(previous, next_indices):
                    break

            if iteration >= 3:
                changed = torch.zeros(
                    n, device=self.device, dtype=torch.bool
                )
                changed[indices] = True
                changed[next_indices] = ~changed[next_indices]
                if int(changed.sum().item()) <= 12:
                    break

            previous = indices
            indices = next_indices

        if best_coef is None:
            return initial.clone(), torch.zeros((), device=self.device)

        return best_coef, best_bias

    def _fit_margin(self, gram, target):
        split = (self.blocks - 1) * self.block_size
        n = self.n
        c = self.classes
        validation = torch.empty(
            (n - split, c), device=self.device
        )
        final_coef = torch.zeros(
            (self.padded_n, c), device=self.device
        )
        final_bias = torch.zeros(c, device=self.device)

        for j in range(c):
            positive = target == j
            train_coef, train_bias = self._binary_fit(
                gram, positive[:split],
                self.validation_coef[:, j], split, iterations=9
            )
            scores = torch.zeros(n - split, device=self.device)
            for start in range(0, split, 4096):
                stop = min(split, start + 4096)
                scores.addmv_(
                    gram[split:n, start:stop].float(),
                    train_coef[start:stop]
                )
            validation[:, j] = scores + train_bias

            if self._elapsed() > 3610:
                return None

            coef, bias = self._binary_fit(
                gram, positive, self.coef[:n, j], n,
                warm=(train_coef, train_bias), iterations=6
            )
            final_coef[:n, j] = coef
            final_bias[j] = bias

        self.margin_coef = final_coef
        self.margin_bias = final_bias
        return validation

    def _fit_pair_model(self, gram, target, n):
        c = self.classes
        pair_coef = torch.zeros(
            (self.padded_n, c), device=self.device
        )
        bias = torch.zeros((c, c), device=self.device)
        groups = [
            torch.nonzero(target[:n] == j, as_tuple=False).flatten()
            for j in range(c)
        ]
        lam = max(0.055, min(0.35, self.lam * 1.5))

        for i in range(c):
            left = groups[i]
            if not len(left):
                continue

            for j in range(i + 1, c):
                right = groups[j]
                if not len(right):
                    continue

                indices = torch.cat((left, right))
                m = len(indices)
                matrix = gram[
                    indices[:, None], indices[None]
                ].float()
                matrix.diagonal().fill_(1.0 + lam)

                rhs = torch.ones((m, 2), device=self.device)
                rhs[len(left):, 0] = -1.0

                chol, info = torch.linalg.cholesky_ex(matrix)
                del matrix
                if int(info.item()) != 0:
                    del chol
                    continue

                solution = torch.cholesky_solve(rhs, chol)
                del chol
                intercept = (
                    solution[:, 0].sum()
                    / solution[:, 1].sum().clamp_min(1e-7)
                )
                coef = solution[:, 0] - intercept * solution[:, 1]
                pair_coef[left, j] = coef[:len(left)]
                pair_coef[right, i] = -coef[len(left):]
                bias[i, j] = intercept
                bias[j, i] = -intercept
                del solution, rhs, coef

            if self._elapsed() > 3940:
                return None

        return pair_coef, bias, groups

    def _pair_scores(self, kernel, model):
        coef, bias, groups = model
        scores = torch.zeros(
            (len(kernel), self.classes, self.classes),
            device=self.device
        )
        for i, indices in enumerate(groups):
            if len(indices):
                scores[:, i] = (
                    kernel.index_select(1, indices).float()
                    @ coef.index_select(0, indices)
                )
        return scores - scores.transpose(1, 2) + bias[None]

    def _calibrate(self, ridge, margin, pair, target, frequencies):
        self.ridge_scale = 1.0
        self.margin_scale = 1.0
        self.margin_mix = 0.0
        self.pair_mix = 0.0
        self.prior_mix = 0.0
        self.prior = frequencies.log()
        self.prior -= self.prior.mean()

        def scale(x):
            value = (
                x.gather(1, target[:, None]).squeeze(1) - x.mean(1)
            ).mean()
            return 1.0 / max(float(value.item()), 0.02)

        self.ridge_scale = scale(ridge)
        r = ridge * self.ridge_scale
        r = r - r.mean(1, keepdim=True)

        if margin is not None:
            self.margin_scale = scale(margin)
            m = margin * self.margin_scale
            m = m - m.mean(1, keepdim=True)
            mixes = (0.0, 0.20, 0.35, 0.50, 0.65, 0.80, 1.0)
        else:
            m = r
            mixes = (0.0,)

        best = -math.inf
        best_settings = (0.0, 0.0, 0.0)
        pair_grid = (
            (0.0, 0.10, 0.20, 0.35, 0.50, 0.70)
            if pair is not None else (0.0,)
        )

        for mix in mixes:
            base = torch.lerp(r, m, mix)
            if pair is not None:
                probabilities = (base * 8.0).softmax(1)
                correction = torch.bmm(
                    pair, probabilities.unsqueeze(-1)
                ).squeeze(-1)
            else:
                correction = torch.zeros_like(base)

            for pair_mix in pair_grid:
                combined = base + pair_mix * correction
                for prior_mix in (-0.06, -0.035, -0.015, 0.0, 0.015):
                    pred = combined + prior_mix * self.prior
                    quality = self._quality(pred, target)
                    quality -= 0.0003 * abs(prior_mix) / 0.06
                    if quality > best:
                        best = quality
                        best_settings = (mix, pair_mix, prior_mix)

        self.margin_mix, self.pair_mix, self.prior_mix = best_settings
        self.calibration_quality = best

    def _elapsed(self):
        return time.monotonic() - self.started

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.started = time.monotonic()
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self._setup()
        self.n = len(y_train)
        self.classes = int(np.max(y_train)) + 1
        self.weights = (0.29, 0.34, 0.20, 0.17)

        rng = np.random.default_rng(seed)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        order = rng.permutation(self.n)
        learn_indices = order[:min(4608, self.n)]

        self.blocks = max(1, math.ceil(self.n / 5504))
        self.block_size = math.ceil(
            self.n / (self.blocks * 32)
        ) * 32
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
        self._solve_kernel(labels)
        torch.cuda.empty_cache()

        self.ridge_scale = 1.0
        self.margin_scale = 1.0
        self.margin_mix = 0.0
        self.pair_mix = 0.0
        self.prior_mix = 0.0
        self.prior = torch.zeros(self.classes, device=self.device)
        self.margin_coef = None
        self.margin_bias = None
        self.pair_model = None

        if self.blocks < 2 or self.n < 8192:
            self.validation_coef = None
            self.validation_ridge = None
            return self

        split = (self.blocks - 1) * self.block_size
        frequencies = labels[:split].sum(0).clamp_min_(1.0)
        frequencies /= frequencies.sum()

        validation_margin = None
        validation_pair = None

        if self._elapsed() < 2950:
            gram = self._materialize_kernel()
            torch.cuda.empty_cache()

            if self._elapsed() < 3250:
                validation_margin = self._fit_margin(gram, target)
                torch.cuda.empty_cache()

            if self._elapsed() < 3550:
                validation_model = self._fit_pair_model(
                    gram, target, split
                )
                if validation_model is not None:
                    validation_pair = []
                    for start in range(split, self.n, 512):
                        stop = min(self.n, start + 512)
                        validation_pair.append(
                            self._pair_scores(
                                gram[start:stop, :split],
                                validation_model
                            )
                        )
                    validation_pair = torch.cat(validation_pair, 0)
                    del validation_model

            self._calibrate(
                self.validation_ridge, validation_margin,
                validation_pair, target[split:], frequencies
            )

            if self.pair_mix and self._elapsed() < 3850:
                self.pair_model = self._fit_pair_model(
                    gram, target, self.n
                )

            if self.pair_mix and self.pair_model is None:
                self._calibrate(
                    self.validation_ridge, validation_margin,
                    None, target[split:], frequencies
                )

            del gram
        else:
            self._calibrate(
                self.validation_ridge, None, None,
                target[split:], frequencies
            )

        self.validation_ridge = None
        self.validation_coef = None

        if self.margin_mix == 0.0:
            self.margin_coef = None
            self.margin_bias = None

        if self.pair_mix == 0.0:
            self.pair_model = None

        self.final_coef = self.coef.mul(
            (1.0 - self.margin_mix) * self.ridge_scale
        )
        self.final_bias = self.prior * self.prior_mix

        if self.margin_coef is not None:
            self.final_coef.add_(
                self.margin_coef,
                alpha=self.margin_mix * self.margin_scale
            )
            self.final_bias.add_(
                self.margin_bias,
                alpha=self.margin_mix * self.margin_scale
            )

        self.coef = self.final_coef.contiguous()
        self.margin_coef = None
        self.margin_bias = None
        torch.cuda.empty_cache()
        return self

    def _predict_block(self, raw):
        query = self._features(raw)
        scores = torch.zeros(
            (len(raw), self.classes), device=self.device
        )
        stride = self.block_size * 4
        kernels = [] if self.pair_model is not None else None

        for start in range(0, self.padded_n, stride):
            stop = min(start + stride, self.padded_n)
            reference = self._slice(self.features, start, stop)
            k = self._kernel(query, reference)
            scores.addmm_(k, self.coef[start:stop])
            if kernels is not None:
                kernels.append(k)
            del k

        if self.pair_model is not None:
            kernel = torch.cat(kernels, 1)
            pair = self._pair_scores(kernel, self.pair_model)
            probabilities = (scores * 8.0).softmax(1)
            correction = torch.bmm(
                pair, probabilities.unsqueeze(-1)
            ).squeeze(-1)
            scores.add_(correction, alpha=self.pair_mix)

        if hasattr(self, 'final_bias'):
            scores.add_(self.final_bias)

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
