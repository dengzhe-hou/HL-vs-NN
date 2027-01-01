import math
import numpy as np
import torch


def unit(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1.0e-8)


def signed_sqrt(x):
    return x.sign() * x.abs().sqrt()


def delta(x):
    z = torch.cat((x[:, :1].expand(-1, 2, -1), x,
                   x[:, -1:].expand(-1, 2, -1)), 1)
    return (2.0 * (z[:, 4:] - z[:, :-4]) +
            z[:, 3:-1] - z[:, 1:-3]) * 0.1


def pooling_matrix(positions, count, width):
    centers = (torch.arange(count, device=positions.device,
                            dtype=torch.float32) + 0.5) / count
    distances = (positions[None] - centers[:, None]) * count
    weights = torch.exp(-0.5 * (distances / width).square())
    return weights / weights.sum(1, keepdim=True).clamp_min(1.0e-8)


class PCA:
    def fit(self, x, dimensions, exponent=0.5):
        x = x.reshape(-1, x.shape[-1]).float()
        self.mean = x.mean(0)
        x = x - self.mean
        cov = x.T @ x / max(1, len(x) - 1)
        eig, vec = torch.linalg.eigh(cov)
        eig = eig[-dimensions:].clamp_min(
            eig[-1].clamp_min(1.0e-7) * 0.0001)
        self.matrix = (vec[:, -dimensions:] *
                       eig.pow(-exponent)[None]).contiguous()
        return self

    def transform(self, x):
        return (x - self.mean) @ self.matrix


class Fisher:
    def __init__(self, components, second_order):
        self.components = components
        self.second_order = second_order

    def posterior(self, z):
        score = z @ self.linear
        score = score - 0.5 * (z.square() @ self.precision)
        return ((score + self.offset) * self.temperature).softmax(-1)

    def refresh(self):
        precision = self.var.reciprocal()
        self.linear = (self.mu * precision).T.contiguous()
        self.precision = precision.T.contiguous()
        self.offset = self.pi.log() - 0.5 * (
            self.mu.square() * precision + self.var.log()).sum(1)

    def fit(self, z, rng):
        device = z.device
        z = z.reshape(-1, z.shape[-1]).float().contiguous()
        k = self.components
        indices = rng.choice(len(z), k, replace=len(z) < k)
        self.mu = z[torch.as_tensor(indices, device=device)].clone()
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((k,), 1.0 / k)
        zz = z.square()

        for iteration in range(27):
            self.temperature = min(1.0, 0.45 + iteration * 0.055)
            self.refresh()
            p = self.posterior(z)
            n = p.sum(0).clamp_min(0.01)
            self.mu = (p.T @ z) / n[:, None]
            variance = (p.T @ zz) / n[:, None] - self.mu.square()
            self.var = (0.97 * variance + 0.03).clamp_min(0.065)
            self.pi = (n + 1.0) / (n.sum() + k)

        self.temperature = 0.80 if self.second_order else 0.65
        self.refresh()
        self.first_scale = (self.var * self.pi[:, None]).rsqrt()
        self.second_scale = (2.0 * self.pi[:, None]).rsqrt()

        t = self.frames
        positions = (torch.arange(t, device=device).float() + 0.5) / t
        levels = [torch.ones((1, t), device=device) / t,
                  pooling_matrix(positions, 4, 0.60)]
        self.pool = torch.cat(levels).contiguous()
        self.level_weight = z.new_tensor(
            [0.88, 1.0, 1.0, 1.0, 1.0])[None, :, None]
        return self

    def encode(self, z):
        b, t, d = z.shape
        k = self.components
        p = self.posterior(z.reshape(-1, d)).reshape(b, t, k)
        weighted = p[:, None] * self.pool[None, :, :, None]
        weighted = weighted.transpose(2, 3).reshape(b, 5 * k, t)
        n = weighted.sum(-1, keepdim=True).reshape(b, 5, k, 1)
        s = torch.bmm(weighted, z).reshape(b, 5, k, d)
        first = (s - n * self.mu) * self.first_scale

        if self.second_order:
            q = torch.bmm(weighted, z.square()).reshape(b, 5, k, d)
            second = ((q - 2.0 * s * self.mu +
                       n * self.mu.square()) / self.var - n)
            second = second * self.second_scale
            fv = torch.cat((first, 0.82 * second), -1)
        else:
            fv = first

        fv = signed_sqrt(fv).flatten(2)
        fv = unit(fv) * self.level_weight
        return unit(fv.flatten(1))


class PatchDictionary:
    def __init__(self, height, width, stride, reduction, dimensions):
        self.height = height
        self.width = width
        self.stride = stride
        self.reduction = reduction
        self.dimensions = dimensions
        self.words = 384

    def setup(self, device):
        r = self.reduction
        h = 64 // r
        w = 96 // r
        ph = self.height // r
        pw = self.width // r
        step = self.stride // r

        fi = torch.arange(0, h - ph + 1, step, device=device)
        ti = torch.arange(0, w - pw + 1, step, device=device)
        self.nf = len(fi)
        self.nt = len(ti)
        fpos = (fi.float() + 0.5 * ph) / h
        tpos = (ti.float() + 0.5 * pw) / w

        self.freq_pool = pooling_matrix(fpos, 6, 0.61)
        self.time_pool = pooling_matrix(tpos, 7, 0.64)
        self.short_pool = pooling_matrix(
            tpos, 24, max(0.85, 15.0 / self.nt))

        starts = (fi[:, None] * w + ti[None, :]).flatten()
        offsets = (torch.arange(ph, device=device)[:, None] * w +
                   torch.arange(pw, device=device)[None, :]).flatten()
        self.indices = (starts[:, None] + offsets[None]).contiguous()
        self.raw_dimension = ph * pw
        return self

    def raw(self, x):
        r = self.reduction
        if r > 1:
            x = x.reshape(len(x), 64 // r, r, 96 // r, r).mean((2, 4))
        patches = x.flatten(1)[:, self.indices]
        patches = patches - patches.mean(-1, keepdim=True)
        scale = patches.square().mean(-1, keepdim=True)
        patches = patches * (scale + 0.20).rsqrt()
        return patches

    def project(self, patches):
        z = self.pca.transform(patches)
        return unit(z)

    def fit(self, samples, rng):
        samples = samples.float()
        self.pca = PCA().fit(samples, self.dimensions, 0.28)
        z = self.project(samples).contiguous()
        device = z.device
        k = self.words

        indices = rng.choice(len(z), k, replace=len(z) < k)
        centers = z[torch.as_tensor(indices, device=device)].clone()
        z_half = z.half()

        for iteration in range(32):
            totals = torch.zeros_like(centers)
            counts = z.new_zeros(k)
            centers_half = centers.T.contiguous().half()
            for start in range(0, len(z), 32768):
                a = z_half[start:start + 32768]
                sim = torch.mm(a, centers_half)
                labels = sim.argmax(1)
                membership = torch.zeros_like(sim)
                membership.scatter_(1, labels[:, None], 1.0)
                totals.add_(torch.mm(membership.T, a,
                                     out_dtype=torch.float32))
                counts.add_(membership.sum(0, dtype=torch.float32))

            empty = counts < 1
            replacement = rng.integers(0, len(z), size=k)
            replacement = z[torch.as_tensor(replacement, device=device)]
            centers = unit(torch.where(empty[:, None], replacement, totals))

        self.centers = centers.T.contiguous().half()
        scores = (z[:min(len(z), 32768)] @ centers.T)
        top = scores.topk(8, dim=1).values
        gap = (top[:, 0] - top[:, -1]).median().item()
        self.inv_temperature = 1.0 / min(0.075, max(0.024, gap * 0.34))
        return self

    def histograms(self, x):
        b = len(x)
        patches = self.raw(x)
        z = self.project(patches)
        scores = torch.mm(
            z.reshape(-1, self.dimensions).half(), self.centers)
        scores.mul_(self.inv_temperature)
        assignment = scores.softmax(-1, dtype=torch.float32)
        assignment = assignment.reshape(b, self.nf, self.nt * self.words)
        f = torch.matmul(self.freq_pool, assignment)
        f = f.reshape(b, 6, self.nt, self.words)
        f = f.permute(0, 2, 1, 3).reshape(b, self.nt, 6 * self.words)
        coarse = torch.matmul(self.time_pool, f)
        short = torch.matmul(self.short_pool, f)

        coarse = coarse.reshape(b, 7, 6, self.words)
        coarse = unit(coarse.clamp_min(0).sqrt())
        coarse = unit(coarse.flatten(1))

        short = short.reshape(b, 24, 6, self.words)
        short = unit(short.clamp_min(0).sqrt())
        return coarse, short.flatten(2)

    def fit_short(self, x):
        self.short_pca = PCA().fit(x, 64, 0.36)

    def short_features(self, x):
        return self.short_pca.transform(x)


class Classifier:
    def _setup(self, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.rng = np.random.default_rng(seed)
        d = self.device

        self.win = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(math.log1p(35.0 / 700.0),
                           math.log1p(7800.0 / 700.0),
                           66, device=d).exp() - 1.0)
        hz = torch.arange(257, device=d).float() * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        bank = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        self.filters = (bank / bank.sum(1, keepdim=True).clamp_min(
            1.0e-6)).contiguous()

        i = torch.arange(64, device=d).float()
        self.dct = (torch.cos(math.pi / 64.0 *
                              i[:24, None] * (i[None] + 0.5)) *
                    math.sqrt(2.0 / 64.0))
        self.dct[0] /= math.sqrt(2.0)
        self.dct = self.dct.contiguous()
        self.times = torch.linspace(-0.5, 0.5, 96, device=d)
        self.frame_numbers = torch.arange(101, device=d).float()

        self.augmentations = (
            (1.000, 1.000, 0.0, 2.0),
            (0.965, 1.025, -0.6, 1.0),
            (1.035, 0.975, 0.6, 1.0),
            (0.930, 0.970, 0.8, 0.85),
            (1.070, 1.030, -0.8, 0.85),
            (0.985, 0.925, -0.7, 0.75),
            (1.015, 1.075, 0.7, 0.75),
        )
        self.freq_maps = []
        mel0 = math.log1p(35.0 / 700.0)
        step = (math.log1p(7800.0 / 700.0) - mel0) / 65.0
        frequencies = edges[1:-1]
        for pitch, _, _, _ in self.augmentations:
            positions = ((torch.log1p(frequencies * pitch / 700.0) -
                          mel0) / step - 1.0).clamp(0, 63)
            lower = positions.long()
            upper = (lower + 1).clamp_max(63)
            self.freq_maps.append(
                (lower, upper, (positions - lower.float())[None, :, None]))

        self.dictionaries = [
            PatchDictionary(10, 10, 2, 1, 48).setup(d),
            PatchDictionary(20, 20, 4, 2, 56).setup(d),
            PatchDictionary(32, 36, 4, 2, 72).setup(d),
        ]
        self.context_indices = (
            torch.arange(96, device=d)[:, None] +
            torch.tensor([-8, -4, 0, 4, 8], device=d)[None]
        ).clamp(0, 95)
        self.mfcc_fisher = Fisher(64, True)
        self.mfcc_fisher.frames = 96
        self.patch_fisher = Fisher(64, False)
        self.patch_fisher.frames = 24
        self.dimensions = [16128, 16128, 16128, 25600, 25600]
        self.weights = [0.19, 0.22, 0.17, 0.21, 0.21]
        self.block_size = 4096
        self.predict_batch = 8

    def _frontend(self, X):
        x = torch.as_tensor(np.ascontiguousarray(X),
                            device=self.device).float()
        x = x / 32768.0
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), 1)
        spectrum = torch.stft(
            x, 512, 160, 400, self.win, center=True,
            pad_mode="constant", return_complex=True)
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(self.filters, power)

        peak = mel.amax((1, 2), keepdim=True).clamp_min(1.0e-10)
        noise = mel.kthvalue(16, dim=2, keepdim=True).values
        floor = peak * 1.5e-5
        clean = (mel - 0.72 * noise).clamp_min(0)
        logmel = torch.log1p(clean / (floor + 0.42 * noise))
        logmel = 0.78 * logmel + 0.22 * torch.log1p(mel / floor)

        energy = logmel.mean(1)
        low = energy.kthvalue(15, dim=1, keepdim=True).values
        high = energy.kthvalue(96, dim=1, keepdim=True).values
        relative = ((energy - low) /
                    (high - low).clamp_min(0.15)).clamp(0, 1.3)
        activity = (relative - 0.10).clamp_min(0).pow(1.25)
        activity = activity + 0.002
        cumulative = activity.cumsum(1)
        cumulative = cumulative / cumulative[:, -1:]
        left = (cumulative < 0.035).sum(1).float()
        right = (cumulative < 0.965).sum(1).float()
        center = (left + right) * 0.5
        mean_time = ((activity * self.frame_numbers).sum(1) /
                     activity.sum(1))
        center = 0.74 * center + 0.26 * mean_time
        span = (0.79 * (right - left) + 35.0).clamp(53.0, 105.0)
        return logmel, center[:, None], span[:, None]

    def _warp(self, front, index):
        logmel, center, span = front
        _, speed, shift, _ = self.augmentations[index]
        pos = center + (span * speed) * self.times[None] + shift
        valid = ((pos >= 0) & (pos <= 100)).float()
        pos = pos.clamp(0, 100)
        lo = pos.long()
        hi = (lo + 1).clamp_max(100)
        frac = (pos - lo.float())[:, None]
        lo = lo[:, None].expand(-1, 64, -1)
        hi = hi[:, None].expand(-1, 64, -1)
        x = torch.lerp(logmel.gather(2, lo), logmel.gather(2, hi), frac)
        if index:
            a, b, weight = self.freq_maps[index]
            x = torch.lerp(x[:, a], x[:, b], weight)
        return x * valid[:, None]

    def _cepstra(self, mel):
        c = torch.matmul(self.dct, mel).transpose(1, 2)
        c = c - c.mean(1, keepdim=True)
        dc = delta(c)
        context = c[:, self.context_indices].flatten(2)
        return torch.cat((context, dc, delta(dc)), 2)

    def _mfcc_project(self, mel):
        x = (self._cepstra(mel) - self.cep_mean) / self.cep_std
        return self.cep_pca.transform(x).clamp(-7.0, 7.0)

    def _learn(self, X):
        rng = self.rng
        count = min(4096, len(X))
        selected = rng.choice(len(X), count, replace=False)
        mel = []
        for start in range(0, count, 128):
            idx = selected[start:start + 128]
            mel.append(self._warp(self._frontend(X[idx]), 0))
        mel = torch.cat(mel)

        cep = self._cepstra(mel).reshape(-1, 168)
        self.cep_mean = cep.mean(0)
        self.cep_std = cep.std(0).clamp_min(0.025)
        cep = (cep - self.cep_mean) / self.cep_std
        self.cep_pca = PCA().fit(cep, 40, 0.50)
        z = self.cep_pca.transform(cep).clamp(-7.0, 7.0)
        self.mfcc_fisher.fit(z, rng)
        del cep, z

        for dictionary in self.dictionaries:
            samples = []
            n_per = max(1, min(dictionary.nf * dictionary.nt,
                               155000 // count))
            for start in range(0, count, 64):
                patches = dictionary.raw(mel[start:start + 64])
                b, n, _ = patches.shape
                chosen = rng.integers(0, n, size=(b, n_per))
                chosen = torch.as_tensor(chosen, device=self.device)
                rows = torch.arange(b, device=self.device)[:, None]
                samples.append(patches[rows, chosen].flatten(0, 1))
            samples = torch.cat(samples)
            dictionary.fit(samples, rng)
            del samples, patches

        projected = []
        for dictionary in self.dictionaries:
            short = []
            for start in range(0, count, 64):
                _, hist = dictionary.histograms(mel[start:start + 64])
                short.append(hist.half())
            short = torch.cat(short).flatten(0, 1)
            dictionary.fit_short(short.float())
            projected.append(dictionary.short_features(short.float()))
            del short

        projected = torch.cat(projected, 1)
        self.hog_mean = projected.mean(0)
        self.hog_std = projected.std(0).clamp_min(1.0e-5)
        projected = (projected - self.hog_mean) / self.hog_std
        self.hog_pca = PCA().fit(projected, 80, 0.50)
        z = self.hog_pca.transform(projected).clamp(-7.0, 7.0)
        self.patch_fisher.fit(z, rng)
        del projected, z, mel

    def _encode_one(self, mel):
        features = []
        short = []
        for dictionary in self.dictionaries:
            coarse, hist = dictionary.histograms(mel)
            features.append(coarse)
            short.append(dictionary.short_features(hist))
        features.append(self.mfcc_fisher.encode(self._mfcc_project(mel)))
        z = (torch.cat(short, -1) - self.hog_mean) / self.hog_std
        z = self.hog_pca.transform(z).clamp(-7.0, 7.0)
        features.append(self.patch_fisher.encode(z))
        return features

    def _encode(self, X):
        front = self._frontend(X)
        result = None
        for index, (_, _, _, weight) in enumerate(self.augmentations):
            current = self._encode_one(self._warp(front, index))
            if result is None:
                result = [x.mul_(weight) for x in current]
            else:
                for total, x in zip(result, current):
                    total.add_(x, alpha=weight)
        return [unit(x) for x in result]

    def _build_features(self, X, order):
        n = len(order)
        self.training = [
            torch.empty((n, dim), dtype=torch.float16, device=self.device)
            for dim in self.dimensions
        ]
        batch = 64
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            features = self._encode(X[idx])
            for destination, source in zip(self.training, features):
                destination[start:start + len(idx)].copy_(source)
        del features

        self.means = []
        for matrix in self.training:
            mean = matrix.mean(0, dtype=torch.float32)
            self.means.append(mean)
            for start in range(0, n, 1024):
                block = matrix[start:start + 1024]
                block.copy_(unit(block.float() - mean))

    def _kernel_parts(self, left, right):
        shape = (len(left[0]), len(right[0]))
        linear = torch.zeros(shape, device=self.device, dtype=torch.float32)
        quadratic = torch.zeros_like(linear)
        for a, b, weight in zip(left, right, self.weights):
            similarity = torch.mm(a, b.T, out_dtype=torch.float32)
            linear.add_(similarity, alpha=weight)
            quadratic.addcmul_(similarity, similarity, value=weight)
        return linear, quadratic

    def _combine(self, linear, quadratic, fraction):
        higher = linear.square()
        higher.mul_(0.63)
        higher.add_(quadratic, alpha=0.37)
        higher.mul_(0.80)
        higher.addcmul_(linear.square(), linear, value=0.20)
        higher.mul_(1.0 - fraction)
        higher.add_(linear, alpha=fraction)
        return higher

    def _kernel(self, left, right):
        linear, quadratic = self._kernel_parts(left, right)
        return self._combine(linear, quadratic, self.linear_fraction)

    def _slice(self, start, end):
        return [x[start:end] for x in self.training]

    def _select(self, targets, labels):
        n = len(targets)
        nt = min(12288, int(n * 0.76))
        nv = min(4096, n - nt)
        if nt < 256 or nv < 64:
            self.linear_fraction = 0.48
            self.regularization = 0.075
            return

        a = self._slice(0, nt)
        b = self._slice(nt, nt + nv)
        train_linear, train_quad = self._kernel_parts(a, a)
        val_linear, val_quad = self._kernel_parts(b, a)
        best = None
        best_params = (0.48, 0.075)

        for fraction in (0.48, 0.27, 0.70):
            train_kernel = self._combine(train_linear, train_quad, fraction)
            valid_kernel = self._combine(val_linear, val_quad, fraction)
            train_kernel = 0.5 * (train_kernel + train_kernel.T)
            for reg in (0.075, 0.025, 0.18, 0.008):
                matrix = train_kernel.clone()
                matrix.diagonal().add_(reg)
                factor, info = torch.linalg.cholesky_ex(matrix)
                if int(info.item()) != 0:
                    continue
                coefficients = torch.cholesky_solve(targets[:nt], factor)
                scores = valid_kernel @ coefficients
                truth = labels[nt:nt + nv]
                correct = (scores.argmax(1) == truth).sum().item()
                true_score = scores.gather(1, truth[:, None]).squeeze(1)
                scores.scatter_(1, truth[:, None], -1.0e8)
                margin = (true_score - scores.amax(1)).clamp(-0.3, 0.3)
                criterion = correct + 0.08 * margin.sum().item()
                if best is None or criterion > best:
                    best = criterion
                    best_params = (fraction, reg)
                del matrix, factor, coefficients, scores
            del train_kernel, valid_kernel

        self.linear_fraction, self.regularization = best_params

    def _build_gram(self):
        blocks = []
        for i, (s, e) in enumerate(self.bounds):
            left = self._slice(s, e)
            row = []
            for j in range(i + 1):
                u, v = self.bounds[j]
                right = self._slice(u, v)
                kernel = self._kernel(left, right)
                if i == j:
                    kernel = 0.5 * (kernel + kernel.T)
                    kernel.diagonal().add_(self.regularization)
                row.append(kernel.contiguous())
            blocks.append(row)
        return blocks

    def _solve(self, gram, targets):
        m = len(gram)
        rhs = [targets[s:e].clone() for s, e in self.bounds]

        for k in range(m):
            diagonal = gram[k][k]
            factor, info = torch.linalg.cholesky_ex(diagonal)
            if int(info.item()) != 0:
                diagonal.diagonal().add_(0.025)
                factor = torch.linalg.cholesky(diagonal)
            gram[k][k] = factor
            rhs[k] = torch.linalg.solve_triangular(
                factor, rhs[k], upper=False)

            for i in range(k + 1, m):
                block = torch.linalg.solve_triangular(
                    factor, gram[i][k].T, upper=False)
                gram[i][k] = block.T.contiguous()
                rhs[i].addmm_(gram[i][k], rhs[k], alpha=-1.0)

            for i in range(k + 1, m):
                left = gram[i][k]
                for j in range(k + 1, i + 1):
                    gram[i][j].addmm_(left, gram[j][k].T, alpha=-1.0)

        for k in range(m - 1, -1, -1):
            for i in range(k + 1, m):
                rhs[k].addmm_(gram[i][k].T, rhs[i], alpha=-1.0)
                gram[i][k] = None
            rhs[k] = torch.linalg.solve_triangular(
                gram[k][k].T, rhs[k], upper=True)
            gram[k][k] = None

        gram.clear()
        return torch.cat(rhs, 0).contiguous()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._setup(seed)
        y_train = np.asarray(y_train, dtype=np.int64)
        n = len(y_train)
        order = self.rng.permutation(n)
        self.n_classes = int(y_train.max()) + 1
        labels = torch.as_tensor(
            np.ascontiguousarray(y_train[order]),
            device=self.device, dtype=torch.long)
        targets = torch.eye(self.n_classes, device=self.device)[labels]
        self.prior = targets.mean(0)
        targets = targets - self.prior

        self._learn(X_train)
        torch.cuda.empty_cache()
        self._build_features(X_train, order)
        torch.cuda.empty_cache()

        self._select(targets, labels)
        torch.cuda.empty_cache()

        self.bounds = [
            (start, min(start + self.block_size, n))
            for start in range(0, n, self.block_size)
        ]
        gram = self._build_gram()
        self.coefficients = self._solve(gram, targets)
        self.n_train = n
        torch.cuda.empty_cache()
        return self

    def _predict_fixed(self, X):
        features = self._encode(X)
        features = [
            unit(x - mean).half()
            for x, mean in zip(features, self.means)
        ]
        scores = self.prior[None].expand(len(X), -1).clone()
        for start in range(0, self.n_train, 16384):
            end = min(start + 16384, self.n_train)
            kernel = self._kernel(features, self._slice(start, end))
            scores.addmm_(kernel, self.coefficients[start:end])
        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        batch = self.predict_batch
        result = []
        for start in range(0, n, batch):
            part = X[start:start + batch]
            size = len(part)
            if size < batch:
                padded = np.zeros((batch, 16000), dtype=np.int16)
                padded[:size] = part
                part = padded
            result.append(self._predict_fixed(part)[:size])
        return torch.cat(result).cpu().numpy().astype(np.int64, copy=False)
