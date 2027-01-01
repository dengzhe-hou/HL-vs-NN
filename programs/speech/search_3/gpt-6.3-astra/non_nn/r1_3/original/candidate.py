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
        ts = 5.8 if self.height <= 14 else 6.6
        pt = torch.exp(-0.5 * ((tc[:, None] - t[None]) / ts).square())
        pt = pt / pt.sum(1, keepdim=True)
        self.time_pool = pt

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

    def sample(self, x, count, generator):
        p = self.patches(x)
        n = len(x)
        ti = torch.randint(
            self.nt, (n, count), device=self.device, generator=generator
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
        self.projection = (
            vec * (eig + ridge).pow(exponent)[None]
        ).contiguous()

        z = torch.cat([
            _unit(block @ self.projection)
            for block in samples.split(16384)
        ], 0)
        del samples, covariance, eig, vec

        if len(z) > 180000:
            ix = torch.randperm(
                len(z), device=self.device, generator=generator
            )[:180000]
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
        iterations = 24 if self.residual else 18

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

            updated = _unit(sums)
            empty = counts < 1
            replacements = torch.randint(
                len(z), (self.clusters,),
                device=self.device, generator=generator
            )
            centers = torch.where(empty[:, None], z[replacements], updated)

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
            p = self.time_pool[None, :, :] * prob.transpose(1, 2).new_ones(
                (1, 1, 1)
            )
            weights = p[:, :, :, None] * prob[:, None, :, :]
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
            (0.00, 0.165, 1.000),
            (-0.065, 0.165, 1.000),
            (0.065, 0.165, 1.000),
            (-0.028, 0.265, 0.975),
            (0.028, 0.095, 1.025),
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
        for shift, _, _ in self.views:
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

        self.dictionaries = [
            _PatchDictionary(12, 12, 2, 2, 6, 48, 1024, 9.5),
            _PatchDictionary(24, 24, 3, 3, 5, 80, 1536, 12.0),
            _PatchDictionary(10, 64, 1, 1, 1, 48, 96, 23.0, True),
            _PatchDictionary(28, 64, 2, 1, 1, 96, 3072, 15.0),
        ]
        for dictionary in self.dictionaries:
            dictionary.setup(d)

    def _spectrum(self, x):
        x = x.float().mul_(1.0 / 32768.0)
        x = x - x.mean(1, keepdim=True)
        power = torch.stft(
            x, n_fft=512, hop_length=160, win_length=400,
            window=self.window, center=True, pad_mode='reflect',
            return_complex=True
        ).abs_().square_()
        short = torch.stft(
            x, n_fft=512, hop_length=160, win_length=240,
            window=self.short_window, center=True, pad_mode='reflect',
            return_complex=True
        ).abs_().square_()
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
        energy = (
            energy[:, self.smooth_index] * self.smooth_weights
        ).sum(-1)
        peak = energy.amax(1, keepdim=True).clamp_min_(1e-8)
        energy.div_(peak)
        noise_level = energy.sort(1).values[:, 12:13]
        threshold = (noise_level * 3.0 + 0.006).clamp_(0.006, 0.18)
        activity = torch.sigmoid(
            1.25 * ((energy + 1e-8).log() - threshold.log())
        )
        activity = (
            activity[:, self.smooth_index] * self.smooth_weights
        ).sum(-1)

        floor = mel.sort(1).values[:, 13:14, :]
        reference = emphasized.amax(1, keepdim=True).unsqueeze(-1)
        floor = 0.85 * floor + 0.00055 * reference + 1e-10
        logmel = torch.log1p(mel / floor)
        logmel.clamp_(0, 12.0)
        return logmel, activity

    def _warp(self, mel, activity, view):
        _, base, stretch = self.views[view]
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

        mean = x.mean(1, keepdim=True)
        x = x - 0.78 * mean
        return x.contiguous(), a.contiguous()

    def _learn_dictionaries(self, X, indices, generator):
        samples = [[] for _ in self.dictionaries]
        for start in range(0, len(indices), 64):
            ix = indices[start:start + 64]
            raw = torch.as_tensor(X[ix], device=self.device)
            mel, activity = self._spectrum(raw)
            view = (start // 64) % len(self.views)
            x, _ = self._warp(mel, activity, view)

            for j, dictionary in enumerate(self.dictionaries):
                count = 48 if j != 2 else 36
                samples[j].append(dictionary.sample(x, count, generator))

        for j, dictionary in enumerate(self.dictionaries):
            data = torch.cat(samples[j], 0)
            samples[j].clear()
            dictionary.fit(data, generator)
            del data

    def _features(self, raw):
        mel, activity = self._spectrum(raw)
        result = [None] * len(self.dictionaries)
        for view in range(len(self.views)):
            x, a = self._warp(mel, activity, view)
            for j, dictionary in enumerate(self.dictionaries):
                z = dictionary.encode(x, a)
                if dictionary.residual:
                    z = z.sign() * z.abs().sqrt()
                z = _unit(z)
                if view == 0:
                    result[j] = z.mul_(1.5)
                else:
                    result[j].add_(z)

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

    def _select_kernel(self, labels):
        self.kernel_params = (0.12, 0.50, 0.23, 0.15)
        self.lam = 0.055
        self.inner = {}

        if self.n < 4096:
            return

        n = min(14336, (self.n * 3 // 4 // 128) * 128)
        v = min(3072, ((self.n - n) // 128) * 128)
        if n < 1024 or v < 128:
            return

        train = self._slice(self.features, 0, n)
        valid = self._slice(self.features, n, n + v)

        train_mean, train_second = self._kernel_stats(train, train)
        valid_mean, valid_second = self._kernel_stats(valid, train)

        candidates = (
            (0.50, 0.35, 0.00, 0.15),
            (0.12, 0.50, 0.23, 0.15),
            (0.03, 0.22, 0.55, 0.20),
            (0.15, 0.20, 0.15, 0.50),
        )
        regularizers = (0.008, 0.035, 0.14, 0.50)
        best = None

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
                target = labels[n:n + v]
                correct = int(
                    (pred.argmax(1) == target.argmax(1)).sum().item()
                )
                error = float((pred - target).square().sum().item()) / v
                self.inner[(params, lam)] = (correct, error)
                key = (correct, -error)
                if best is None or key > best:
                    best = key
                    self.kernel_params = params
                    self.lam = lam
                del chol, coef, pred
            del k, vk

        del train_mean, train_second, valid_mean, valid_second

    def _solve_kernel(self, labels):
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

            rhs = labels[j * block_size:(j + 1) * block_size].clone()
            for p in range(j):
                rhs.addmm_(factor[j][p], solved[p], alpha=-1.0)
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

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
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
        learn_indices = order[:min(3072, self.n)]

        self.blocks = max(1, math.ceil(self.n / 7104))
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
        return self

    def _predict_block(self, raw):
        query = self._features(raw)
        scores = torch.zeros(
            (len(raw), self.classes), device=self.device
        )
        stride = self.block_size * 4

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
