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
        x = x / std
        cov = (x.T @ x) / x.shape[0]
        values, vectors = torch.linalg.eigh(cov)
        values = values[-self.d:].clamp_min(0.025)
        self.proj = (
            vectors[:, -self.d:] / values.sqrt()[None, :] / std[:, None]
        ).contiguous()
        z = (x @ (vectors[:, -self.d:] / values.sqrt()[None, :])).contiguous()
        del x, cov, vectors
        n = z.shape[0]
        initial = torch.randperm(n, generator=generator, device=z.device)[:self.k]
        self.mu = z[initial].clone()
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((self.k,), 1.0 / self.k)

        for iteration in range(30):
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
        fv = fv.sign() * fv.abs().clamp_min(1e-15).pow(0.5)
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
        self.offset_b = torch.tensor([-6, -2, 0, 2, 6], device=d)
        self.offset_d = torch.tensor([-15, -10, -6, -3, 0, 3, 6, 10, 15], device=d)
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
        self.freq_weights = self.freq_weights / self.freq_weights.sum(1, keepdim=True)
        self.centers = {
            4: torch.linspace(0.095, 0.905, 4, device=d),
            5: torch.linspace(0.065, 0.935, 5, device=d)
        }
        self.encoders = [
            _Fisher(128, 40, 5, True, 1.35),
            _Fisher(96, 48, 4, True, 1.45),
            _Fisher(64, 32, 20, False, 1.35),
            _Fisher(64, 40, 4, True, 1.45)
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
            a = cep[:, :, :22]
            return _shift_stack(a, self.offset_b)
        if index == 2:
            x = normalized.transpose(1, 2)
            x = torch.cat((
                x[:, :, :1].expand(-1, -1, 6),
                x,
                x[:, :, -1:].expand(-1, -1, 6)
            ), dim=2)
            patches = x.unfold(1, 16, 4).unfold(2, 13, 2)
            patches = patches.contiguous().flatten(3)
            coefficients = patches @ self.patch_basis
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

    def _learn(self, X, rng, generator):
        n = min(5120, len(X))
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
            activity = front[3]
            for j in range(4):
                descriptors = self._descriptors(front, j)
                if j == 2:
                    prob = activity[:, ::2].pow(0.75)
                    times = torch.multinomial(
                        prob, 64, replacement=True, generator=generator
                    )
                    freq = torch.randint(
                        13, times.shape, device=self.device, generator=generator
                    )
                    rows = torch.arange(len(idx), device=self.device)[:, None]
                    selected = descriptors[rows, freq, times]
                else:
                    times = torch.multinomial(
                        activity.pow(0.75), 56, replacement=False,
                        generator=generator
                    )
                    selected = descriptors.gather(
                        1, times[:, :, None].expand(-1, -1, descriptors.shape[-1])
                    )
                samples[j].append(selected.flatten(0, 1).contiguous())
        for j, encoder in enumerate(self.encoders):
            x = torch.cat(samples[j], 0)
            samples[j].clear()
            encoder.fit(x, generator)
            del x

    def _encode(self, X):
        b = len(X)
        mel = self._spectra(X)
        front = self._frontend(mel.reshape(-1, 100, 64))
        activity, position = front[3], front[4]
        t5 = self._temporal(activity, position, 5)
        t4 = self._temporal(activity, position, 4)
        tp = self._temporal(activity, position, 5, True)
        outputs = []
        for j, encoder in enumerate(self.encoders):
            descriptors = self._descriptors(front, j)
            if j == 2:
                fv = encoder.encode_patches(descriptors, tp, self.freq_weights)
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

    def _train_kernel(self, left, right):
        result = None
        for j, weight in enumerate(self.weights):
            view = self._training_view(j, left, right)
            if result is None:
                result = view.mul_(weight)
            else:
                result.add_(view, alpha=weight)
        return self._kernel_transform(result, self.nonlinear)

    def _tune(self, labels, rng):
        n = self.n
        self.weights = (0.31, 0.27, 0.24, 0.18)
        self.nonlinear = 0.38
        self.ridge = 0.18
        if n < 4096:
            return
        m = min(16384, (int(n * 0.75) // 32) * 32)
        v = min(4096, ((n - m) // 32) * 32)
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
        for j in range(4):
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
            del a, b

        candidates = [
            (0.31, 0.27, 0.24, 0.18),
            (0.43, 0.27, 0.16, 0.14),
            (0.23, 0.27, 0.35, 0.15),
            (0.23, 0.36, 0.19, 0.22),
            (0.25, 0.22, 0.22, 0.31)
        ]
        best_score = -1

        def combine(weights):
            k = views[0] * weights[0]
            for j in range(1, 4):
                k.add_(views[j], alpha=weights[j])
            return k

        def evaluate(k, nl, lam):
            a = self._kernel_transform(k[:m].clone(), nl)
            a.diagonal().add_(lam)
            lower, info = torch.linalg.cholesky_ex(a)
            del a
            if int(info.item()) != 0:
                return -1
            beta = torch.cholesky_solve(y, lower)
            kv = self._kernel_transform(k[m:].clone(), nl)
            return int(((kv @ beta).argmax(1) == target).sum().item())

        for weights in candidates:
            k = combine(weights)
            score = evaluate(k, 0.38, 0.18)
            if score > best_score:
                best_score = score
                self.weights = weights
            del k

        k = combine(self.weights)
        for nl in (0.0, 0.20, 0.38, 0.55, 0.72, 0.88):
            for lam in (0.035, 0.18, 0.65):
                if nl == 0.38 and lam == 0.18:
                    continue
                score = evaluate(k, nl, lam)
                if score > best_score:
                    best_score = score
                    self.nonlinear = nl
                    self.ridge = lam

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

        for j in range(count):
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
        return torch.cat(rhs, 0).contiguous()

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

        self.banks = [
            torch.zeros(
                (self.padded, enc.size), dtype=torch.int8, device=self.device
            )
            for enc in self.encoders
        ]
        for start in range(0, self.n, 64):
            end = min(start + 64, self.n)
            features = self._encode(X_train[start:end])
            for bank, x in zip(self.banks, features):
                bank[start:end] = self._quantize(x)
            del features, x

        self.statistics = [self._stats(bank, self.n) for bank in self.banks]
        labels = torch.zeros(
            (self.padded, self.classes), dtype=torch.float32, device=self.device
        )
        y = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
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
            for j, weight in enumerate(self.weights):
                sb = tuple(z[section] for z in self.statistics[j][2:])
                view = self._similarity(
                    query[j], self.banks[j][section], stats[j], sb
                )
                if kernel is None:
                    kernel = view.mul_(weight)
                else:
                    kernel.add_(view, alpha=weight)
            kernel = self._kernel_transform(kernel, self.nonlinear)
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
            outputs.append(self._predict_block(a)[:size])
        return torch.cat(outputs).cpu().numpy()
