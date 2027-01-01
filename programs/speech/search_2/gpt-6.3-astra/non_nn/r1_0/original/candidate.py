import math
import numpy as np
import torch


def _unit(x, dim=-1):
    return x / torch.linalg.vector_norm(x, dim=dim, keepdim=True).clamp_min(1e-7)


def _power(x, p=0.5):
    return x.sign() * x.abs().pow(p)


def _delta(x):
    a = torch.cat((x[:, :1].expand(-1, 2, -1), x,
                   x[:, -1:].expand(-1, 2, -1)), 1)
    return (2.0 * (a[:, 4:] - a[:, :-4]) +
            a[:, 3:-1] - a[:, 1:-3]) * 0.1


def _smooth(x):
    a = torch.cat((x[:, :1], x, x[:, -1:]), 1)
    return (a[:, :-2] + 2.0 * a[:, 1:-1] + a[:, 2:]) * 0.25


def _shift(x, k):
    if k > 0:
        return torch.cat((x[:, k:], x[:, -1:].expand(-1, k, -1)), 1)
    if k < 0:
        return torch.cat((x[:, :1].expand(-1, -k, -1), x[:, :k]), 1)
    return x


def _pca(x, dimension, exponent):
    mean = x.mean(0)
    a = x - mean
    cov = a.T @ a / max(1, len(a) - 1)
    v, u = torch.linalg.eigh(cov.double())
    v = v[-dimension:].float().clamp_min(1e-8)
    u = u[:, -dimension:].float()
    proj = u * (v + 0.015 * v.mean()).pow(-exponent)[None]
    return mean, proj.contiguous()


class _PatchDictionary:
    def __init__(self, width, height, stride_t, stride_f, dimension,
                 clusters, bins_f, bins_t, channel):
        self.width = width
        self.height = height
        self.stride_t = stride_t
        self.stride_f = stride_f
        self.dimension = dimension
        self.clusters = clusters
        self.bins_f = bins_f
        self.bins_t = bins_t
        self.channel = channel
        self.size = clusters * bins_f * bins_t

    def setup(self, device):
        self.tindex = torch.arange(0, 100, self.stride_t, device=device)
        self.findex = torch.arange(0, 65 - self.height, self.stride_f,
                                   device=device)
        f = (self.findex.float() + (self.height - 1) * 0.5) / 63.0
        if self.bins_f == 1:
            self.freq = torch.ones((1, len(f)), device=device)
        else:
            centers = torch.linspace(float(f[0]), float(f[-1]),
                                     self.bins_f, device=device)
            distance = (f[None] - centers[:, None]) / (
                (centers[-1] - centers[0]) / (self.bins_f - 1))
            self.freq = torch.exp(-1.25 * distance.square())
        self.freq /= self.freq.sum(1, keepdim=True)
        self.freq = self.freq.half().contiguous()
        self.nt = len(self.tindex)
        self.nf = len(self.findex)

    def patches(self, front):
        x = front[self.channel]
        left = self.width // 2
        right = self.width - left - 1
        x = torch.cat((x[:, :1].expand(-1, left, -1), x,
                       x[:, -1:].expand(-1, right, -1)), 1)
        a = x.unfold(1, self.width, self.stride_t)
        a = a.unfold(2, self.height, self.stride_f)
        return a

    def normalize(self, a):
        a = a.reshape(-1, self.width * self.height)
        a = a - a.mean(1, keepdim=True)
        return a / (a.square().mean(1, keepdim=True) + 0.15).sqrt()

    def sample(self, front, rng, per_record):
        a = self.patches(front)
        n = len(a)
        idx = torch.as_tensor(rng.integers(0, self.nt * self.nf,
                                          size=(n, per_record)),
                              device=a.device, dtype=torch.long)
        rows = torch.arange(n, device=a.device)[:, None]
        a = a[rows, idx // self.nf, idx % self.nf]
        return self.normalize(a)

    def fit(self, data, rng):
        self.mean, self.proj = _pca(data, self.dimension, 0.35)
        z = _unit((data - self.mean) @ self.proj)
        del data
        n = len(z)
        k = self.clusters
        d = z.device
        idx = torch.as_tensor(rng.choice(n, k, replace=n < k),
                              device=d, dtype=torch.long)
        centers = z[idx].clone()
        zh = z.half()
        for iteration in range(24):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(k, device=d)
            ch = centers.half().T.contiguous()
            for start in range(0, n, 16384):
                b = zh[start:start + 16384]
                sim = b @ ch
                if iteration < 5:
                    values, labels = sim.topk(3, dim=1)
                    weights = (values.float() * (13.0 + 3.0 * iteration)).softmax(1)
                    for j in range(3):
                        w = weights[:, j]
                        sums.index_add_(0, labels[:, j],
                                        z[start:start + len(b)] * w[:, None])
                        counts.index_add_(0, labels[:, j], w)
                else:
                    labels = sim.argmax(1)
                    sums.index_add_(0, labels, z[start:start + len(b)])
                    counts.index_add_(0, labels, torch.ones_like(labels,
                                                                 dtype=torch.float32))
            replacement = torch.as_tensor(rng.integers(0, n, size=k),
                                          device=d, dtype=torch.long)
            centers = _unit(torch.where((counts < 1.5)[:, None],
                                        z[replacement], sums))
        self.centers = centers.T.half().contiguous()
        sims = (zh[:min(12000, n)] @ self.centers).float()
        top = sims.topk(min(12, k), dim=1).values
        gap = (top[:, 0] - top[:, -1]).median().item()
        self.beta = min(65.0, max(20.0, 3.4 / max(gap, 0.025)))

    def encode(self, front, temporal):
        a = self.patches(front)
        n = len(a)
        a = self.normalize(a)
        z = _unit((a - self.mean) @ self.proj).half()
        del a
        p = z @ self.centers
        del z
        p.mul_(self.beta)
        p = p.softmax(1)
        p = p.view(n, self.nt, self.nf, self.clusters)
        p = p.reshape(n * self.nt, self.nf, self.clusters)
        p = self.freq @ p
        p = p.reshape(n, self.nt, self.bins_f * self.clusters)
        w = temporal[:, :, self.tindex]
        w = w / w.sum(2, keepdim=True).clamp_min(1e-6)
        h = torch.bmm(w.half(), p).float()
        h = h.view(n, self.bins_t, self.bins_f, self.clusters)
        h = (h + 2e-7).sqrt()
        h = _unit(h)
        return _unit(h.flatten(1))


class _Fisher:
    def __init__(self, kind, dimension=40, clusters=64, bins=7):
        self.kind = kind
        self.dimension = dimension
        self.clusters = clusters
        self.bins = bins
        self.size = dimension * clusters * 2 * bins

    def frames(self, front):
        if self.kind == 0:
            x = front[0] @ self.dct[:, :26]
            x = x - x.mean(1, keepdim=True)
            dx = _delta(x)
            return torch.cat((x, dx, _delta(dx)), 2)
        x = front[1] @ self.dct[:, :20]
        x = x - 0.75 * x.mean(1, keepdim=True)
        a = _smooth(_smooth(x))
        return torch.cat((_shift(a, -6), _shift(a, -3), x,
                          _shift(a, 3), _shift(a, 6)), 2)

    def posterior(self, z):
        score = z @ self.linear
        score = torch.addmm(score, z.square(), self.quadratic)
        return (score + self.offset).softmax(1)

    def update(self):
        prec = self.var.reciprocal()
        self.linear = (self.mu * prec).T.contiguous()
        self.quadratic = (-0.5 * prec).T.contiguous()
        self.offset = self.pi.log() - 0.5 * (
            self.mu.square() * prec + self.var.log()).sum(1)

    def fit(self, x, rng):
        x = x.flatten(0, 1)
        self.mean = x.mean(0)
        self.std = x.std(0).clamp_min(1e-3)
        x = (x - self.mean) / self.std
        self.pmean, self.proj = _pca(x, self.dimension, 0.5)
        z = (x - self.pmean) @ self.proj
        del x
        k = self.clusters
        idx = torch.as_tensor(rng.choice(len(z), k, replace=False),
                              device=z.device, dtype=torch.long)
        self.mu = z[idx].clone()
        self.pi = z.new_full((k,), 1.0 / k)
        self.var = torch.ones_like(self.mu)
        for iteration in range(28):
            self.update()
            counts = torch.zeros_like(self.pi)
            sums = torch.zeros_like(self.mu)
            squares = torch.zeros_like(self.mu)
            for start in range(0, len(z), 32768):
                b = z[start:start + 32768]
                p = self.posterior(b)
                counts.add_(p.sum(0))
                sums.addmm_(p.T, b)
                squares.addmm_(p.T, b.square())
            counts.clamp_min_(0.01)
            self.pi = counts / counts.sum()
            self.mu = sums / counts[:, None]
            self.var = (squares / counts[:, None] -
                        self.mu.square()).clamp_min(0.035)
        self.update()
        self.invstd = self.var.rsqrt()
        self.prior = (self.pi + 0.003).pow(-0.35)[:, None]

    def encode(self, front, temporal):
        x = self.frames(front)
        n = len(x)
        x = (x - self.mean) / self.std
        z = (x - self.pmean) @ self.proj
        p = self.posterior(z.flatten(0, 1)).view(n, 100, self.clusters)
        w = temporal[:, :, :, None] * p[:, None]
        w = w.transpose(2, 3).reshape(n, self.bins * self.clusters, 100)
        count = w.sum(2, keepdim=True)
        first = torch.bmm(w, z)
        second = torch.bmm(w, z.square())
        shape = (n, self.bins, self.clusters, self.dimension)
        count = count.view(n, self.bins, self.clusters, 1)
        first = first.view(shape)
        second = second.view(shape)
        centered = first - count * self.mu
        second = ((second - 2.0 * first * self.mu +
                   count * self.mu.square()) / self.var - count)
        first = centered * self.invstd
        f = torch.cat((first, 0.55 * second), 3)
        f = f * self.prior
        f = _power(f, 0.48)
        f = f / (f.square().sum(3, keepdim=True) + 3.0).pow(0.17)
        f = _unit(f.flatten(2))
        return _unit(f.flatten(1))


class Classifier:
    def __init__(self):
        self.block = 4096
        self.encode_batch = 96
        self.predict_batch = 32

    def _setup(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        d = self.device
        torch.set_num_threads(1)
        if d.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(math.log1p(40.0 / 700.0),
                           math.log1p(7900.0 / 700.0), 66, device=d).exp() - 1.0)
        hz = torch.arange(257, device=d).float() * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        bank = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        self.bank = (bank / bank.sum(1, keepdim=True).clamp_min(1e-7)).T.contiguous()
        i = torch.arange(64, device=d).float()
        self.dct = torch.cos(math.pi / 64.0 * (i[:, None] + 0.5) * i[None])
        self.dct *= math.sqrt(2.0 / 64.0)
        self.dct[:, 0] /= math.sqrt(2.0)
        distance = i[:, None] - i[None]
        self.spectral = torch.exp(-0.5 * (distance / 3.5).square())
        self.spectral /= self.spectral.sum(0, keepdim=True)
        self.timeaxis = (torch.arange(100, device=d).float() + 0.5) / 100.0
        self.centers = {}
        for count in (7, 8, 9, 10, 30):
            self.centers[count] = (
                torch.arange(count, device=d).float() + 0.5) / count
        self.dictionaries = [
            _PatchDictionary(11, 12, 2, 3, 48, 384, 8, 8, 0),
            _PatchDictionary(17, 24, 2, 4, 64, 512, 6, 8, 1),
            _PatchDictionary(13, 40, 2, 4, 72, 768, 4, 8, 2),
            _PatchDictionary(15, 64, 1, 1, 80, 3072, 1, 9, 1),
        ]
        for model in self.dictionaries:
            model.setup(d)
        self.fishers = [_Fisher(0), _Fisher(1)]
        for model in self.fishers:
            model.dct = self.dct

    def _front(self, X):
        x = torch.as_tensor(np.ascontiguousarray(X), device=self.device)
        x = x.float() * (1.0 / 32768.0)
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), 1)
        s = torch.stft(x, n_fft=512, hop_length=160, win_length=400,
                       window=self.window, center=True,
                       pad_mode="constant", return_complex=True)
        power = s[:, :, :100].abs().square().transpose(1, 2)
        e = power @ self.bank
        peak = e.amax((1, 2), keepdim=True).clamp_min(1e-9)
        e = e / peak
        floor = e.kthvalue(18, dim=1, keepdim=True).values
        loge = (e + 1.5e-6).log()
        noise = (floor + 1.5e-6).log()
        excess = (loge - noise - 0.65).clamp(0.0, 7.0)
        gate = torch.sigmoid((loge + 8.5) * 1.15)
        salience = (excess * gate).mean(2)
        salience = _smooth(_smooth(salience[:, :, None])).squeeze(2)
        salience = salience / salience.amax(1, keepdim=True).clamp_min(0.05)
        activity = (salience * 1.7).clamp(0.0, 1.0).sqrt()
        mass = salience.pow(0.70) + 0.065
        mass = mass / mass.sum(1, keepdim=True)
        cdf = mass.cumsum(1) - 0.5 * mass
        center = (mass * self.timeaxis).sum(1, keepdim=True)
        spread = (mass * (self.timeaxis - center).square()).sum(
            1, keepdim=True).sqrt().clamp(0.13, 0.29)
        linear = 0.5 + (self.timeaxis - center) * (0.235 / spread)
        aligned = 0.58 * cdf + 0.42 * linear
        conservative = 0.32 * cdf + 0.48 * linear + 0.20 * self.timeaxis
        a = loge - loge.mean(1, keepdim=True)
        a = a / (a.square().mean((1, 2), keepdim=True) + 0.7).sqrt()
        b = torch.log1p(e / (2.0 * floor + 8e-6))
        b = b - 0.72 * b.mean(1, keepdim=True)
        b = b / (b.square().mean((1, 2), keepdim=True) + 0.8).sqrt()
        c = loge - loge @ self.spectral
        c = c - 0.55 * c.mean(1, keepdim=True)
        c = c + 0.35 * a
        return (a.contiguous(), b.contiguous(), c.contiguous(),
                aligned, conservative, activity)

    def _temporal(self, front, bins, variant=0, width=0.72):
        pos = front[3 + variant]
        dist = (pos[:, None] - self.centers[bins][None, :, None]) * bins
        weights = torch.exp((-0.5 / (width * width)) * dist.square())
        weights = weights * (0.20 + 0.80 * front[5][:, None])
        return weights / weights.sum(2, keepdim=True).clamp_min(1e-7)

    def _local(self, front):
        a, b, c = front[:3]
        d = _delta(_smooth(a))
        g = torch.cat((c[:, :, 1:], c[:, :, -1:]), 2)
        g = g - torch.cat((c[:, :, :1], c[:, :, :-1]), 2)
        features = torch.cat((0.85 * a, 0.85 * b, 0.55 * c,
                              2.7 * d, 0.65 * g), 2)
        weights = self._temporal(front, 30, 0, 0.90)
        parts = torch.bmm(weights, features)
        parts = parts.reshape(len(a), 10, -1)
        return _unit(parts)

    def _raw_features(self, front):
        out = []
        temporal = {}
        for i, model in enumerate(self.dictionaries):
            variant = (1, 0, 1, 0)[i]
            key = (model.bins_t, variant)
            if key not in temporal:
                temporal[key] = self._temporal(front, model.bins_t, variant, 0.76)
            out.append(model.encode(front, temporal[key]))
        for i, model in enumerate(self.fishers):
            w = self._temporal(front, model.bins, i, 0.69)
            out.append(model.encode(front, w))
        out.append(self._local(front))
        return out

    def _learn(self, X, rng):
        n = min(len(X), 4096)
        chosen = rng.choice(len(X), n, replace=False)
        sample_front = [[] for _ in range(6)]
        for start in range(0, n, 128):
            front = self._front(X[chosen[start:start + 128]])
            for j, x in enumerate(front):
                sample_front[j].append(x)
        sample_front = tuple(torch.cat(items, 0) for items in sample_front)
        for model in self.dictionaries:
            samples = []
            take = 48 if model.bins_f > 1 else 40
            for start in range(0, n, 128):
                f = tuple(v[start:start + 128] for v in sample_front)
                samples.append(model.sample(f, rng, take))
            data = torch.cat(samples, 0)
            del samples
            model.fit(data, rng)
            del data
        for model in self.fishers:
            x = model.frames(sample_front)
            model.fit(x, rng)
            del x
        used = min(2048, n)
        means = None
        for start in range(0, used, self.encode_batch):
            f = tuple(v[start:min(start + self.encode_batch, used)]
                      for v in sample_front)
            features = self._raw_features(f)
            if means is None:
                means = [v.sum(0) for v in features]
            else:
                for total, v in zip(means, features):
                    total.add_(v.sum(0))
            del features
        self.means = [v / used for v in means]
        self.dims = [v.numel() for v in self.means]
        self.local_dim = self.means[-1].shape[-1]

    def _quantize(self, features):
        result = []
        for i, (v, mean) in enumerate(zip(features, self.means)):
            if i < 4:
                v = v - 0.90 * mean
            elif i < 6:
                v = v - mean
            else:
                v = v - 0.90 * mean
            v = _unit(v)
            scale = 127.0 / v.abs().amax(-1, keepdim=True).clamp_min(1e-7)
            q = (v * scale).round().clamp_(-127, 127).to(torch.int8)
            norm = torch.linalg.vector_norm(q.float(), dim=-1).clamp_min(1.0)
            result.append((q.flatten(1).contiguous(), norm.reciprocal().contiguous()))
        return result

    def _encode(self, X):
        return self._quantize(self._raw_features(self._front(X)))

    def _store_train(self, X, order):
        self.train_blocks = []
        n = len(order)
        for start in range(0, n, self.block):
            end = min(n, start + self.block)
            size = end - start
            block = []
            for j, dim in enumerate(self.dims):
                q = torch.empty((size, dim), dtype=torch.int8, device=self.device)
                shape = (size, 10) if j == len(self.dims) - 1 else (size,)
                scale = torch.empty(shape, dtype=torch.float32, device=self.device)
                block.append((q, scale))
            for offset in range(0, size, self.encode_batch):
                stop = min(size, offset + self.encode_batch)
                idx = order[start + offset:start + stop]
                features = self._encode(X[idx])
                for (dest, ds), (v, s) in zip(block, features):
                    dest[offset:stop].copy_(v)
                    ds[offset:stop].copy_(s)
                del features
            self.train_blocks.append(block)

    def _dot(self, a, b):
        if self.device.type == "cuda":
            return torch.mm(a.half(), b.half().T, out_dtype=torch.float32)
        return a.float() @ b.float().T

    def _kernel(self, left, right):
        weights = (0.155, 0.175, 0.145, 0.130, 0.135, 0.120)
        kernel = None
        base = None
        for i, weight in enumerate(weights):
            a, sa = left[i]
            b, sb = right[i]
            dot = self._dot(a, b)
            dot.mul_(sa[:, None]).mul_(sb[None, :])
            if kernel is None:
                kernel = torch.zeros_like(dot)
                base = torch.zeros_like(dot)
            base.add_(dot, alpha=weight)
            if i < 4:
                kernel.add_(dot, alpha=0.57 * weight)
                kernel.addcmul_(dot, dot, value=0.43 * weight)
            else:
                kernel.add_(dot, alpha=0.78 * weight)
                kernel.addcmul_(dot, dot, value=0.22 * weight)
            del dot
        a, sa = left[-1]
        b, sb = right[-1]
        a = a.view(len(a), 10, self.local_dim)
        b = b.view(len(b), 10, self.local_dim)
        for t in range(10):
            dot = self._dot(a[:, t], b[:, t])
            dot.mul_(sa[:, t, None]).mul_(sb[None, :, t])
            base.add_(dot, alpha=0.014)
            kernel.add_(dot, alpha=0.0028)
            sq = dot.square()
            kernel.add_(sq, alpha=0.0063)
            kernel.addcmul_(sq, dot, value=0.0049)
            del dot, sq
        kernel.mul_(0.84)
        kernel.addcmul_(base, base, value=0.16)
        return kernel

    def _solve(self, labels):
        count = len(self.train_blocks)
        gram = []
        for i in range(count):
            row = []
            for j in range(i + 1):
                k = self._kernel(self.train_blocks[i], self.train_blocks[j])
                if i == j:
                    k.diagonal().add_(0.075)
                row.append(k)
            gram.append(row)
        rhs = list(labels.split(self.block))
        for k in range(count):
            diag = gram[k][k]
            for j in range(k):
                a = gram[k][j]
                diag.addmm_(a, a.T, beta=1.0, alpha=-1.0)
            factor = torch.linalg.cholesky(diag)
            gram[k][k] = factor
            del diag
            for i in range(k + 1, count):
                a = gram[i][k]
                for j in range(k):
                    a.addmm_(gram[i][j], gram[k][j].T,
                             beta=1.0, alpha=-1.0)
                gram[i][k] = torch.linalg.solve_triangular(
                    factor.T, a, upper=True, left=False)
                del a
            z = rhs[k]
            for j in range(k):
                z.addmm_(gram[k][j], rhs[j], beta=1.0, alpha=-1.0)
            rhs[k] = torch.linalg.solve_triangular(factor, z, upper=False)
        for k in range(count - 1, -1, -1):
            z = rhs[k]
            for i in range(k + 1, count):
                z.addmm_(gram[i][k].T, rhs[i], beta=1.0, alpha=-1.0)
                gram[i][k] = None
            rhs[k] = torch.linalg.solve_triangular(
                gram[k][k].T, z, upper=True)
            gram[k][k] = None
        self.coef = [v.contiguous() for v in rhs]

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._setup()
        rng = np.random.default_rng(seed)
        torch.manual_seed(int(seed))
        self._learn(X_train, rng)
        order = rng.permutation(len(y_train))
        self._store_train(X_train, order)
        y = torch.as_tensor(np.asarray(y_train)[order], device=self.device,
                            dtype=torch.long)
        self.classes = int(np.max(y_train)) + 1
        labels = torch.zeros((len(y), self.classes), device=self.device)
        labels.scatter_(1, y[:, None], 1.0)
        self.prior = labels.mean(0)
        labels.sub_(self.prior)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self._solve(labels)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        outputs = []
        batch = self.predict_batch
        for start in range(0, n, batch):
            piece = np.asarray(X[start:start + batch])
            size = len(piece)
            if size < batch:
                padded = np.zeros((batch, 16000), dtype=np.int16)
                padded[:size] = piece
                piece = padded
            features = self._encode(piece)
            scores = self.prior[None].expand(batch, -1).clone()
            for block, coef in zip(self.train_blocks, self.coef):
                k = self._kernel(features, block)
                scores.addmm_(k, coef)
            outputs.append(scores[:size].argmax(1))
        return torch.cat(outputs).cpu().numpy()
