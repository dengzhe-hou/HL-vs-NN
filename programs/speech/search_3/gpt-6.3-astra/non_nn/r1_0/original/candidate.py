import math
import itertools
import numpy as np
import torch


def _unit(x):
    return x / x.square().sum(-1, keepdim=True).clamp_min(1e-16).sqrt()


def _power(x):
    return x.sign() * x.abs().sqrt()


def _smooth(x, width):
    r = width // 2
    a = torch.cat((x[:, :1].expand(-1, r, -1), x,
                   x[:, -1:].expand(-1, r, -1)), 1)
    a = torch.cat((torch.zeros_like(a[:, :1]), a.cumsum(1)), 1)
    return (a[:, width:] - a[:, :-width]) / width


def _difference(x, distance):
    a = torch.cat((x[:, :1].expand(-1, distance, -1), x,
                   x[:, -1:].expand(-1, distance, -1)), 1)
    return a[:, 2 * distance:] - a[:, :-2 * distance]


def _pca(x, dimensions, exponent, floor):
    x = x.float()
    mean = x.mean(0)
    x = x - mean
    cov = (x.T @ x) / max(1, len(x) - 1)
    values, vectors = torch.linalg.eigh(cov)
    values = values[-dimensions:].clamp_min(0)
    vectors = vectors[:, -dimensions:]
    regularizer = values.mean().clamp_min(1e-9) * floor
    projection = vectors * (values + regularizer).pow(-exponent)[None]
    return mean, projection.contiguous()


class _Acoustics:
    def __init__(self, device):
        self.device = device
        self.window = torch.hann_window(400, device=device)
        self.frequencies = torch.arange(257, device=device).float() * 31.25
        self.frames = torch.arange(100, device=device).float()
        self.indices = torch.arange(16000, device=device)
        self.banks = {}
        self.dcts = {}
        self.time_maps = {}
        self.centers = {}

        for size in (16, 32, 64):
            a = torch.arange(size, device=device).float()
            dct = torch.cos((math.pi / size) * a[:, None] * (a[None] + .5))
            dct *= math.sqrt(2 / size)
            dct[0] /= math.sqrt(2)
            self.dcts[size] = dct.contiguous()

        for warp in (1., .94, 1.06, .975, 1.025):
            edges = torch.linspace(math.log1p(45 / 700),
                                   math.log1p(7850 / 700), 66,
                                   device=device)
            edges = 700 * edges.expm1()
            bend = ((8000 - edges) / 1850).clamp(0, 1)
            edges = edges * (1 + (warp - 1) * bend)
            slopes = ((self.frequencies[None] - edges[:-1, None]) /
                      edges.diff()[:, None])
            bank = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
            bank = bank / bank.sum(1, keepdim=True).clamp_min(1e-6)
            self.banks[warp] = bank.T.contiguous()

    def spectrum(self, X):
        x = torch.as_tensor(X, device=self.device).float() / 32768.
        end = ((x != 0).long() * self.indices[None]).amax(1)
        valid = self.frames[None] * 160 <= end[:, None] + 160
        x = torch.cat((x[:, :1], x[:, 1:] - .965 * x[:, :-1]), 1)
        x = torch.cat((x.new_zeros((len(x), 256)), x,
                       x.new_zeros((len(x), 256))), 1)
        s = torch.stft(x, 512, 160, 400, self.window,
                       center=False, return_complex=True)
        p = s[:, :, :100].abs().square().transpose(1, 2).contiguous()
        return p, valid

    def transform(self, spectrum, warp):
        power, valid = spectrum
        p = power @ self.banks[warp]
        p = .72 * p + .28 * _smooth(p, 3)
        energy = p.mean(2)
        peak = _smooth(energy[:, :, None], 3).amax(1, keepdim=True)
        peak = peak.clamp_min(1e-13)

        sorted_p = p.masked_fill(~valid[:, :, None], 1e20).sort(1).values
        q = (valid.sum(1) * .12).long().clamp(0, 99)
        noise = sorted_p.gather(1, q[:, None, None].expand(-1, 1, 64))
        noise = torch.minimum(noise, peak * .12)
        floor = .75 * noise + peak * 2.5e-5 + p.mean(1, keepdim=True) * .0008

        raw = torch.log1p(p / floor)
        local = torch.log1p(p / (floor + .035 * _smooth(p, 21)))
        raw = raw * valid[:, :, None]
        local = local * valid[:, :, None]

        relative = (energy / peak[:, 0]).clamp_min(0)
        strength = raw.square().mean(2).sqrt()
        activity = ((relative + 2e-5).log() + 9.3).clamp(0, 7.3) / 7.3
        activity = activity * (.25 + .75 * (strength / 3.).clamp(0, 1))
        activity = _smooth(activity[:, :, None], 7)[:, :, 0].clamp_min(0)
        activity = activity * valid

        mass = activity.pow(1.18)
        mass = mass + .035 * mass.amax(1, keepdim=True) + .0001
        total = mass.sum(1, keepdim=True)
        cdf = (mass.cumsum(1) - .5 * mass) / total
        center = (mass * self.frames[None]).sum(1, keepdim=True) / total
        duration = ((mass * (self.frames[None] - center).square()).sum(
            1, keepdim=True) / total).sqrt().clamp(11, 27)
        linear = .5 + (self.frames[None] - center) / (3.65 * duration)
        aligned = .68 * cdf + .32 * linear
        confidence = (.055 + activity).sqrt() * valid
        confidence = confidence + .008

        weight = (.15 + activity)[:, :, None]
        long_mean = (raw * weight).sum(1, keepdim=True) / weight.sum(
            1, keepdim=True)
        normalized = raw - .78 * long_mean
        pcen = local - .65 * local.mean(1, keepdim=True)
        return raw, normalized, pcen, aligned, confidence

    def pool(self, acoustics, count, step, alignment, width):
        key = count
        if key not in self.centers:
            self.centers[key] = (
                torch.arange(count, device=self.device).float() + .5) / count
        aligned, confidence = acoustics[3:]
        aligned = aligned[:, ::step]
        fixed = (self.frames[::step] + .5) / 100
        position = alignment * aligned + (1 - alignment) * fixed[None]
        dist = (position[:, None] - self.centers[key][None, :, None])
        w = torch.exp(-.5 * (dist * count / width).square())
        w = w * confidence[:, None, ::step]
        return w / w.sum(2, keepdim=True).clamp_min(1e-7)

    def sample(self, x, offsets, step, rate):
        key = (tuple(offsets), step, rate)
        if key not in self.time_maps:
            offset = torch.tensor(offsets, device=self.device).float()
            pos = (self.frames[::step, None] + rate * offset[None]).clamp(0, 99)
            lo = pos.floor().long()
            hi = (lo + 1).clamp_max(99)
            self.time_maps[key] = (lo, hi, (pos - lo).unsqueeze(-1))
        lo, hi, frac = self.time_maps[key]
        a = x[:, lo]
        if rate == 1. and all(float(v).is_integer() for v in offsets):
            return a
        return a + frac * (x[:, hi] - a)

    def descriptor(self, acoustics, kind, rate):
        raw, normalized, pcen = acoustics[:3]
        if kind == 0:
            x = .73 * normalized + .27 * pcen
            x = x @ self.dcts[64][:24].T
            x = .65 * x + .35 * _smooth(x, 3)
            static = x.clone()
            static[:, :, 0] *= .65
            d1 = self.sample(x, (-2, 2), 1, rate)
            d2 = self.sample(x, (-4, 0, 4), 1, rate)
            d3 = self.sample(x, (-7, 7), 1, rate)
            z = torch.cat((static,
                           d1[:, :, 1] - d1[:, :, 0],
                           d2[:, :, 0] + d2[:, :, 2] - 2 * d2[:, :, 1],
                           d3[:, :, 1, :12] - d3[:, :, 0, :12]), -1)
            return z[:, None].contiguous()

        if kind == 1:
            x = .55 * normalized + .45 * pcen
            x = x @ self.dcts[64][:24].T
            x[:, :, 0] *= .68
            a = self.sample(x, (-7, -4, -2, 0, 2, 4, 7), 1, rate)
            a = a - .17 * a.mean(2, keepdim=True)
            return a.flatten(2)[:, None].contiguous()

        if kind == 2:
            x = .46 * normalized + .54 * pcen
            x = x - .32 * x.mean(2, keepdim=True)
            a = self.sample(x, (-5, -3, -2, -1, 0, 1, 2, 3, 5), 2, rate)
            a = a.unfold(-1, 16, 8).permute(0, 3, 1, 2, 4)
            a = a @ self.dcts[16][:10].T
            a[..., 0] *= .56
            a = a.flatten(-2)
            return (a / (a.square().mean(-1, keepdim=True) + .35).sqrt()).contiguous()

        x = .68 * normalized + .32 * pcen
        x = x - .22 * x.mean(2, keepdim=True)
        a = self.sample(x, (-12, -8, -5, -3, 0, 3, 5, 8, 12), 2, rate)
        a = a.unfold(-1, 32, 16).permute(0, 3, 1, 2, 4)
        a = a @ self.dcts[32][:15].T
        a[..., 0] *= .65
        return a.flatten(-2).contiguous()


class _Encoder:
    def __init__(self, frontend, kind):
        self.frontend = frontend
        self.kind = kind
        self.device = frontend.device
        settings = (
            (1, 1, 6, 40, 64, 3072, .94, .83),
            (1, 1, 6, 56, 96, 3072, .78, .79),
            (7, 2, 7, 28, 48, 512, .88, .82),
            (3, 2, 6, 48, 64, 1152, .72, .87),
        )
        (self.bands, self.step, self.bins, self.dim, self.clusters,
         self.outdim, self.alignment, self.width) = settings[kind]
        self.rawdim = self.clusters * (
            2 * self.dim if kind == 0 else self.dim + 1)
        self.views = (
            (1., 1., 1.),
            (.94, 1., .56),
            (1.06, 1., .56),
            (.975, .86, .46),
            (1.025, 1.16, .46),
        )

    def _project(self, x):
        x = (x - self.mean) / self.scale
        z = (x @ self.projection).clamp(-5., 5.)
        if self.kind:
            z = _unit(z)
        return z

    def _gmm_scores(self, z):
        return ((z @ self.gmm_a) - .5 * (z.square() @ self.gmm_b)
                + self.gmm_c)

    def _prepare_gmm(self):
        prec = self.var.reciprocal()
        self.gmm_a = (self.mu * prec).T.contiguous()
        self.gmm_b = prec.T.contiguous()
        self.gmm_c = self.pi.log() - .5 * (
            self.mu.square() * prec + self.var.log()).sum(1)

    def _kmeans(self, z, rng, iterations):
        k = self.clusters
        n = len(z)
        start = rng.choice(n, k, replace=n < k)
        centers = z[start].clone()
        if self.kind:
            centers = _unit(centers)
        for iteration in range(iterations):
            totals = torch.zeros_like(centers)
            counts = z.new_zeros(k)
            for xx in z.split(65536):
                score = xx @ centers.T
                if not self.kind:
                    score = score - .5 * centers.square().sum(1)
                idx = score.argmax(1)
                onehot = (idx[:, None] == self.cluster_index[None]).float()
                totals.addmm_(onehot.T, xx)
                counts += onehot.sum(0)
            updated = totals / counts.clamp_min(1)[:, None]
            if self.kind:
                updated = _unit(updated)
            refill = z[rng.choice(n, k, replace=n < k)]
            centers = torch.where((counts > 4)[:, None], updated, refill)
        return centers.contiguous()

    def _learn_dictionary(self, x, rng):
        self.mean = x.mean(0)
        self.scale = x.std(0).clamp_min(.015)
        x = ((x - self.mean) / self.scale).clamp(-6., 6.)
        exponent = (.5, .33, .29, .32)[self.kind]
        mean, self.projection = _pca(x, self.dim, exponent, .028)
        self.mean = self.mean + mean * self.scale
        z = ((x - mean) @ self.projection).clamp(-5., 5.)
        del x
        self.cluster_index = torch.arange(self.clusters, device=self.device)

        if self.kind == 0:
            self.mu = self._kmeans(z, rng, 12)
            self.var = torch.ones_like(self.mu)
            self.pi = z.new_full((self.clusters,), 1 / self.clusters)
            for iteration in range(22):
                self._prepare_gmm()
                n = torch.zeros_like(self.pi)
                first = torch.zeros_like(self.mu)
                second = torch.zeros_like(self.mu)
                for xx in z.split(65536):
                    p = self._gmm_scores(xx).softmax(-1)
                    n += p.sum(0)
                    first.addmm_(p.T, xx)
                    second.addmm_(p.T, xx.square())
                n = n.clamp_min(.1)
                self.pi = (n + 2.) / (n.sum() + self.clusters * 2.)
                self.mu = first / n[:, None]
                self.var = (second / n[:, None] - self.mu.square()).clamp(.035, 12.)
            self._prepare_gmm()
            self.first_scale = (
                self.var * self.pi[:, None].clamp_min(.002)).rsqrt()
            self.second_scale = (
                2 * self.pi[:, None].clamp_min(.002)).rsqrt()
        else:
            z = _unit(z)
            self.mu = self._kmeans(z, rng, 27)
            self.temperature = (0., .047, .064, .052)[self.kind]
            p = (z @ self.mu.T / self.temperature).softmax(-1)
            n = p.sum(0).clamp_min(1.)
            self.residual_center = (p.T @ z) / n[:, None]
            self.occupancy = (n / n.sum()).clamp_min(.0015)
            self.vlad_scale = (self.occupancy * self.clusters).pow(-.24)

    def _statistics(self, acoustics, rate):
        x = self.frontend.descriptor(acoustics, self.kind, rate)
        n, bands, length, _ = x.shape
        z = self._project(x).reshape(n * bands, length, self.dim)
        w = self.frontend.pool(acoustics, self.bins, self.step,
                               self.alignment, self.width)
        w = w[:, None].expand(-1, bands, -1, -1)
        w = w.reshape(n * bands, self.bins, length)

        if self.kind == 0:
            p = (.87 * self._gmm_scores(z)).softmax(-1)
        else:
            p = ((z @ self.mu.T) / self.temperature).softmax(-1)

        wp = (w[:, :, :, None] * p[:, None]).permute(0, 1, 3, 2)
        wp = wp.reshape(n * bands, self.bins * self.clusters, length)
        mass = wp.sum(2).reshape(n * bands, self.bins, self.clusters, 1)
        first = torch.bmm(wp, z).reshape(n * bands, self.bins,
                                         self.clusters, self.dim)
        if self.kind == 0:
            second = torch.bmm(wp, z.square()).reshape_as(first)
            f = (first - mass * self.mu) * self.first_scale
            g = ((second - 2 * first * self.mu + mass * self.mu.square())
                 / self.var - mass) * self.second_scale
            result = torch.cat((f, g * .77), -1)
        else:
            f = first - mass * self.residual_center
            occupancy = .36 * (mass - self.occupancy[None, None, :, None])
            result = torch.cat((f, occupancy), -1)
            result = result * self.vlad_scale[None, None, :, None]
        result = result.flatten(2)
        result = _unit(_power(result))
        return result.reshape(n, bands, self.bins, self.rawdim)

    def learn(self, X, rng):
        n_dictionary = min(len(X), 3584)
        n_projection = min(len(X), 6144)
        selection = rng.choice(len(X), max(n_dictionary, n_projection),
                               replace=False)
        descriptors = []
        for i in range(0, n_dictionary, 128):
            idx = selection[i:min(i + 128, n_dictionary)]
            p = self.frontend.spectrum(X[idx])
            a = self.frontend.transform(p, 1.)
            z = self.frontend.descriptor(a, self.kind, 1.)
            z = z.reshape(-1, z.size(-1))
            if self.kind == 2:
                z = z[::2]
            descriptors.append(z.contiguous())
        x = torch.cat(descriptors)
        del descriptors, z, a, p
        self._learn_dictionary(x, rng)
        del x

        stats = torch.empty((self.bands, n_projection, self.bins, self.rawdim),
                            device=self.device, dtype=torch.float16)
        for i in range(0, n_projection, 96):
            idx = selection[i:min(i + 96, n_projection)]
            p = self.frontend.spectrum(X[idx])
            a = self.frontend.transform(p, 1.)
            s = self._statistics(a, 1.)
            stats[:, i:i + len(idx)] = s.permute(1, 0, 2, 3)

        means = []
        projections = []
        for b in range(self.bands):
            x = stats[b].reshape(-1, self.rawdim).float()
            mean, projection = _pca(x, self.outdim, .115, .12)
            means.append(mean)
            projections.append(projection)
            del x
        self.output_mean = torch.stack(means)
        self.output_projection = torch.stack(projections)
        del stats

    def encode_spectrum(self, spectrum):
        n = len(spectrum[0])
        output = None
        for warp, rate, weight in self.views:
            acoustics = self.frontend.transform(spectrum, warp)
            stat = self._statistics(acoustics, rate)
            stat = stat.permute(1, 0, 2, 3).reshape(
                self.bands, n * self.bins, self.rawdim)
            stat = stat - self.output_mean[:, None]
            projected = torch.bmm(stat, self.output_projection)
            projected = _unit(projected)
            if output is None:
                output = projected
            else:
                output.add_(projected, alpha=weight)
        output = _unit(output)
        output = output.reshape(self.bands, n, self.bins, self.outdim)
        output = output.permute(2, 1, 0, 3).reshape(
            self.bins, n, self.bands * self.outdim)
        return (output * (1. / math.sqrt(self.bands))).contiguous()

    def encode(self, X):
        return self.encode_spectrum(self.frontend.spectrum(X))


def _half_bmm(x, y):
    return torch.bmm(x, y, out_dtype=torch.float32)


class Classifier:
    def __init__(self):
        self.encoders = []
        self.features = []
        self.models = []

    @staticmethod
    def _similarities(a, b):
        dot = _half_bmm(a, b.transpose(1, 2))
        global_dot = dot.mean(0)
        dot.square_()
        local_dot = dot.mean(0)
        return global_dot, local_dot

    @staticmethod
    def _individual(s, local):
        result = s.square()
        result.mul_(.42)
        result.addcmul_(s.square(), s, value=.14)
        result.add_(s, alpha=.32)
        result.add_(local, alpha=.12)
        return result

    @staticmethod
    def _joint(s, local, mode):
        if mode == 4:
            result = s.square()
            result.mul_(.37)
            result.addcmul_(s.square(), s, value=.16)
            result.add_(s, alpha=.29)
            result.add_(local, alpha=.18)
            return result
        result = (s - 1.).mul_(3.15).exp_()
        result.mul_(.58)
        result.add_(s, alpha=.13)
        result.add_(local, alpha=.12)
        result.addcmul_(s, s, value=.17)
        return result

    def _kernel_block(self, i, j, mode):
        if mode < 4:
            bank = self.features[mode]
            s, local = self._similarities(bank[i], bank[j])
            return self._individual(s, local)

        s = None
        local = None
        for weight, bank in zip(self.kernel_weights, self.features):
            a, b = self._similarities(bank[i], bank[j])
            if s is None:
                s = a.mul_(weight)
                local = b.mul_(weight)
            else:
                s.add_(a, alpha=weight)
                local.add_(b, alpha=weight)
        return self._joint(s, local, mode)

    def _fit_kernel(self, mode, regularization, target):
        blocks = self.nblocks
        size = self.block_size
        gram = [[None] * (i + 1) for i in range(blocks)]
        for i in range(blocks):
            for j in range(i + 1):
                matrix = self._kernel_block(i, j, mode)
                if i == j:
                    matrix = (matrix + matrix.T) * .5
                    matrix.diagonal().add_(regularization)
                gram[i][j] = matrix.contiguous()
                del matrix

        rhs = [target[i * size:(i + 1) * size].clone()
               for i in range(blocks)]
        validation = None

        for j in range(blocks):
            if j == blocks - 1:
                validation = target[j * size:].clone() - rhs[j]
            diagonal = torch.linalg.cholesky(gram[j][j])
            gram[j][j] = diagonal
            rhs[j] = torch.linalg.solve_triangular(
                diagonal, rhs[j], upper=False)
            for i in range(j + 1, blocks):
                factor = torch.linalg.solve_triangular(
                    diagonal, gram[i][j].T, upper=False).T
                gram[i][j] = factor.contiguous()
                rhs[i].addmm_(gram[i][j], rhs[j], alpha=-1.)
            for i in range(j + 1, blocks):
                left = gram[i][j]
                for k in range(j + 1, i + 1):
                    gram[i][k].addmm_(left, gram[k][j].T, alpha=-1.)

        for j in range(blocks - 1, -1, -1):
            rhs[j] = torch.linalg.solve_triangular(
                gram[j][j].T, rhs[j], upper=True)
            for i in range(j):
                rhs[i].addmm_(gram[j][i].T, rhs[j], alpha=-1.)
            gram[j] = None

        coefficients = torch.cat(rhs, 0)
        return coefficients, validation[:self.validation_count].contiguous()

    def _store_encoder(self, X, encoder):
        size = self.block_size
        bank = torch.empty(
            (self.nblocks, encoder.bins, size,
             encoder.bands * encoder.outdim),
            dtype=torch.float16, device=self.device)
        batch = 96 if encoder.kind in (0, 1) else 64
        for block in range(self.nblocks):
            start = block * size
            end = min(start + size, len(self.order))
            for i in range(start, end, batch):
                j = min(i + batch, end)
                idx = self.order[i:j]
                z = encoder.encode(X[idx])
                bank[block, :, i - start:j - start].copy_(z)
            if end - start < size:
                bank[block, :, end - start:].zero_()
        self.features.append(bank)

    def _stack(self, predictions, target):
        a = torch.stack(predictions, -1).reshape(-1, len(predictions)).double()
        b = target.reshape(-1).double()
        cov = (a.T @ a).cpu().numpy()
        rhs = (a.T @ b).cpu().numpy()
        cov += np.eye(len(predictions)) * (.0015 * np.trace(cov) / len(predictions))
        best_value = 0.
        best = np.zeros(len(predictions))
        for count in range(1, len(predictions) + 1):
            for subset in itertools.combinations(range(len(predictions)), count):
                idx = np.array(subset)
                subcov = cov[np.ix_(idx, idx)]
                weights = np.linalg.solve(subcov, rhs[idx])
                if np.min(weights) < 0:
                    continue
                value = float(weights @ rhs[idx])
                if value > best_value:
                    best_value = value
                    best.fill(0.)
                    best[idx] = weights
        if best.sum() == 0:
            best.fill(1. / len(best))
        return best

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.device = torch.device("cuda")
        self.frontend = _Acoustics(self.device)
        self.encoders = []
        self.features = []
        self.models = []
        rng = np.random.default_rng(seed)
        n = len(y_train)
        self.nclasses = int(np.max(y_train)) + 1
        self.nblocks = min(14, max(2, n // 2048))
        self.block_size = 64 * math.ceil(n / (64 * self.nblocks))
        while (self.nblocks - 1) * self.block_size >= n:
            self.nblocks -= 1
            self.block_size = 64 * math.ceil(n / (64 * self.nblocks))
        self.total = self.block_size * self.nblocks
        self.validation_count = n - (self.nblocks - 1) * self.block_size

        y_train = np.asarray(y_train, dtype=np.int64)
        self.order = rng.permutation(n)
        labels = torch.as_tensor(y_train[self.order], device=self.device)
        self.prior = torch.bincount(labels, minlength=self.nclasses).float() / n
        target = torch.zeros((self.total, self.nclasses), device=self.device)
        target[:n] = torch.eye(self.nclasses, device=self.device)[labels]
        target[:n] -= self.prior
        self.kernel_weights = (.24, .25, .27, .24)

        for kind in range(4):
            encoder = _Encoder(self.frontend, kind)
            encoder.learn(X_train, rng)
            torch.cuda.empty_cache()
            self._store_encoder(X_train, encoder)
            self.encoders.append(encoder)
            torch.cuda.empty_cache()

        validation_predictions = []
        configurations = (
            (0, .24),
            (1, .23),
            (2, .22),
            (3, .23),
            (4, .115),
            (5, .085),
        )
        for mode, regularization in configurations:
            coefficients, validation = self._fit_kernel(
                mode, regularization, target)
            self.models.append((mode, coefficients))
            validation_predictions.append(validation)
            torch.cuda.empty_cache()

        vstart = (self.nblocks - 1) * self.block_size
        weights = self._stack(validation_predictions, target[vstart:n])
        self.ensemble_weights = weights
        self.coefficients = {}
        for weight, (mode, coefficients) in zip(weights, self.models):
            if weight > 1e-7:
                self.coefficients[mode] = (
                    coefficients * float(weight)).reshape(
                        self.nblocks, self.block_size, self.nclasses)
        self.models = []
        self.order = None
        torch.cuda.empty_cache()
        return self

    def _predict_batch(self, X):
        spectrum = self.frontend.spectrum(X)
        query = [encoder.encode_spectrum(spectrum).half()
                 for encoder in self.encoders]
        scores = self.prior[None].expand(len(X), -1).clone()
        joint_needed = 4 in self.coefficients or 5 in self.coefficients
        for i in range(self.nblocks):
            combined = None
            combined_local = None
            for kind, (q, bank, weight) in enumerate(
                    zip(query, self.features, self.kernel_weights)):
                if not joint_needed and kind not in self.coefficients:
                    continue
                s, local = self._similarities(q, bank[i])
                if kind in self.coefficients:
                    kernel = self._individual(s, local)
                    scores.addmm_(kernel, self.coefficients[kind][i])
                if joint_needed:
                    if combined is None:
                        combined = s.mul_(weight)
                        combined_local = local.mul_(weight)
                    else:
                        combined.add_(s, alpha=weight)
                        combined_local.add_(local, alpha=weight)
            for mode in (4, 5):
                if mode in self.coefficients:
                    kernel = self._joint(combined, combined_local, mode)
                    scores.addmm_(kernel, self.coefficients[mode][i])
        return scores.argmax(1)

    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        batch_size = 16
        result = []
        for i in range(0, len(X), batch_size):
            batch = np.ascontiguousarray(X[i:i + batch_size])
            count = len(batch)
            if count < batch_size:
                padded = np.zeros((batch_size, 16000), dtype=np.int16)
                padded[:count] = batch
                batch = padded
            result.append(self._predict_batch(batch)[:count])
        return torch.cat(result).cpu().numpy()
