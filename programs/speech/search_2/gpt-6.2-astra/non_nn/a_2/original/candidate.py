import math

import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _root(x):
    return x.sign() * x.abs().sqrt()


class _Dictionary:
    def __init__(self, rank, size):
        self.rank = rank
        self.size = size

    def _prepare(self):
        precision = self.var.reciprocal()
        self.linear = (self.mu * precision).T.contiguous()
        self.quad = (-0.5 * precision).T.contiguous()
        self.bias = self.pi.log() - 0.5 * (
            self.mu.square() * precision + self.var.log()
        ).sum(-1)
        self.scale = self.var.rsqrt()
        self.weight = self.pi.rsqrt()[:, None]

    def posterior(self, z):
        return ((z @ self.linear + z.square() @ self.quad + self.bias) * 0.82).softmax(-1)

    def fit(self, observations, rng):
        self.mean = observations.mean(0)
        data = observations - self.mean
        scale = data.square().mean(0).clamp_min(1e-6).rsqrt()
        data.mul_(scale)
        values, basis = torch.linalg.eigh((data.T @ data).double() / len(data))
        basis = basis[:, -self.rank:].float() * values[-self.rank:].clamp_min(0.03).rsqrt().float()
        self.projection = (scale[:, None] * basis).contiguous()
        z = (data @ basis).contiguous()
        del data
        self.mu = z[rng.choice(len(z), self.size, replace=False)].clone()
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((self.size,), 1 / self.size)
        for step in range(30):
            self._prepare()
            mass = torch.zeros_like(self.pi)
            first = torch.zeros_like(self.mu)
            second = torch.zeros_like(self.mu)
            for chunk in z.split(16384):
                post = self.posterior(chunk)
                mass += post.sum(0)
                first.addmm_(post.T, chunk)
                second.addmm_(post.T, chunk.square())
            denom = mass.clamp_min(1)[:, None]
            self.mu = first / denom
            self.var = (second / denom - self.mu.square()).clamp(0.055, 18)
            if step < 5:
                self.var = 0.55 * self.var + 0.45
            small = mass < 8
            count = int(small.sum())
            if count:
                self.mu[small] = z[rng.choice(len(z), count, replace=False)]
                self.var[small] = 1
            self.pi = mass.clamp_min(8)
            self.pi /= self.pi.sum()
        self._prepare()

    def encode(self, x):
        z = (x - self.mean) @ self.projection
        return z, self.posterior(z)


class Classifier:
    def _pool(self, length, bins):
        pos = (torch.arange(length, device=self.device) + 0.5) / length
        centers = torch.arange(bins, device=self.device) + 0.5
        weights = (1 - (bins * pos - centers[:, None]).abs()).clamp_min(0)
        weights /= weights.sum(1, keepdim=True)
        return torch.cat([torch.full_like(weights[:1], 1 / length), weights])

    def _setup(self, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        d = self.device
        self.gen = torch.Generator(device=d).manual_seed(int(seed))
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.linspace(math.log1p(35 / 700), math.log1p(7900 / 700), 66, device=d).expm1()
        hz = torch.arange(257, device=d) * 31.25
        slope = (hz[:, None] - edges[:-1]) / edges.diff()
        self.filters = torch.minimum(slope[:, :-1], 1 - slope[:, 1:]).clamp_min(0)
        self.filters /= self.filters.sum(0).clamp_min(1)
        b = torch.arange(64, device=d)
        self.dct = ((b[:, None] + 0.5) * b[None, :40] * (math.pi / 64)).cos() * math.sqrt(2 / 64)
        self.dct[:, 0] /= math.sqrt(2)
        self.samples = torch.arange(16000, device=d)
        self.phase = torch.linspace(-0.5, 0.5, 96, device=d)
        self.freq = torch.linspace(-1, 1, 64, device=d)
        t = torch.arange(96, device=d)
        self.neighbors = [((t - s).clamp_min(0), (t + s).clamp_max(95)) for s in (2, 6, 12)]
        self.patch_time = (t[::2, None] + torch.tensor([-6, -3, 0, 3, 6], device=d)).clamp(0, 95)
        self.long_time = (t[::2, None] + torch.tensor([-18, -10, -5, 0, 5, 10, 18], device=d)).clamp(0, 95)
        self.pool_a = self._pool(96, 5)
        self.pool_b = self._pool(48, 6)
        self.pool_c = self._pool(48, 4)

    def _uniform(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand((n, 1), generator=self.gen, device=self.device)

    def _descriptors(self, X, augment=False, speed=1.0):
        x = torch.as_tensor(X, device=self.device).float() / 32768
        n = len(x)
        if augment or speed != 1.0:
            rate = self._uniform(n, 0.85, 1.17) if augment else speed
            pos = self.samples[None, :].expand(n, -1) * rate
            left = pos.long().clamp_max(15999)
            x = torch.lerp(x.gather(1, left), x.gather(1, (left + 1).clamp_max(15999)), pos.frac())
            x *= pos < 16000
        x = torch.cat([x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]], 1)
        spec = torch.stft(x, 512, 160, 400, self.window, pad_mode="constant", return_complex=True)
        energy = spec.abs().square().transpose(1, 2).contiguous() @ self.filters
        energy = (energy / energy.amax((1, 2), keepdim=True).clamp_min(1e-9) + 1e-7).log()
        floor = energy.kthvalue(15, dim=1, keepdim=True).values
        contrast = (energy - floor - 1.4).clamp(0, 12).mean(2)
        activity = (contrast - 0.16 * contrast.amax(1, keepdim=True)).clamp_min(0).cumsum(1)
        total = activity[:, -1:]
        start = (activity < 0.025 * total).sum(1, keepdim=True)
        end = (activity < 0.975 * total).sum(1, keepdim=True)
        center = torch.where(total > 0.01, (start + end) * 0.5, 50.0)
        width = 11 + 0.89 * (end - start + 16).clamp(43, 106)
        phase = self.phase[None, :]
        if augment:
            center += self._uniform(n, -3.0, 3.0)
            width *= self._uniform(n, 0.89, 1.12)
            phase = phase + self._uniform(n, -0.052, 0.052) * (1 - 4 * phase.square())
        pos = (center + width * phase).clamp(0, 100)
        index = pos.long()[:, :, None].expand(-1, -1, 64)
        energy = torch.lerp(energy.gather(1, index), energy.gather(1, (index + 1).clamp_max(100)),
                            pos.frac()[:, :, None])
        if augment:
            energy += (self._uniform(n, -1.3, 1.3) * self.freq)[:, None]
        cep = energy @ self.dct
        cep -= 0.78 * cep.mean(1, keepdim=True)
        parts = [cep]
        for (li, ri), dims in zip(self.neighbors, (32, 24, 16)):
            left = cep[:, li, :dims]
            right = cep[:, ri, :dims]
            parts.extend([right - left, right + left - 2 * cep[:, :, :dims]])
        band = energy - 0.40 * energy.mean(1, keepdim=True)
        patch = band[:, self.patch_time].unfold(-1, 15, 7).permute(0, 1, 3, 2, 4).flatten(-2)
        long = cep[:, self.long_time, :20].flatten(-2)
        return torch.cat(parts, -1), patch, long

    def _learn(self, X, rng):
        ids = rng.choice(len(X), min(4000, len(X)), replace=False)
        samples = [[], [], []]
        for i in range(0, len(ids), 64):
            obs = self._descriptors(X[ids[i:i + 64]])
            for dest, block, divisor in zip(samples, obs, (2, 8, 1)):
                block = block.reshape(-1, block.size(-1))
                ix = rng.choice(len(block), max(1, len(block) // divisor), replace=False)
                dest.append(block[ix])
        self.models = [_Dictionary(40, 64), _Dictionary(24, 96), _Dictionary(36, 96)]
        for model, blocks in zip(self.models, samples):
            model.fit(torch.cat(blocks), rng)
            blocks.clear()

    def _fisher(self, x, model, pool):
        z, p = model.encode(x)
        pooled = (pool[None, :, :, None] * p[:, None]).transpose(-1, -2)
        mass = pooled.sum(-1, keepdim=True)
        first = pooled @ z[:, None]
        second = pooled @ z.square()[:, None]
        residual = (first - mass * model.mu) * model.scale
        curvature = (second - 2 * model.mu * first + mass * model.mu.square()) / model.var - mass
        fv = torch.cat([residual, curvature * math.sqrt(0.5), 2 * mass], -1) * model.weight
        return _unit(_unit(_root(fv.flatten(2))).flatten(1))

    def _local(self, x):
        model = self.models[1]
        z, p = model.encode(x)
        stats = torch.cat([p[..., None], p[..., None] * z[..., None, -4:]], -1)
        stats = self.pool_b @ stats.reshape(len(x), 48, -1)
        stats = stats.reshape(len(x), 7, 8, model.size, 5)
        mass = stats[..., :1]
        residual = (stats[..., 1:] - mass * model.mu[:, -4:]) * model.scale[:, -4:]
        fv = torch.cat([2 * mass, residual], -1) * model.weight
        return _unit(_unit(_root(fv.flatten(3))).flatten(1))

    def _make_sketch(self, dim, width, rng):
        length = math.ceil(dim / width) * width
        indices = np.zeros(length, dtype=np.int64)
        indices[:dim] = rng.permutation(dim)
        signs = np.zeros(length, dtype=np.float32)
        signs[:dim] = 2 * rng.integers(2, size=dim, dtype=np.int8) - 1
        return (torch.as_tensor(indices, device=self.device),
                torch.as_tensor(signs, device=self.device), width)

    def _features(self, X, augment=False, speed=1.0):
        a, b, c = self._descriptors(X, augment, speed)
        streams = (self._fisher(a, self.models[0], self.pool_a),
                   self._local(b), self._fisher(c, self.models[2], self.pool_c))
        result = []
        for stream, (indices, signs, width) in zip(streams, self.sketches):
            compact = (stream[:, indices] * signs).reshape(len(X), -1, width).sum(1)
            result.append(_unit(compact).half())
        return result

    def _kernel(self, features):
        sims = [(f @ a.T).float().clamp(-1, 1) for f, a in zip(features, self.anchors)]
        joint = sum(w * s for w, s in zip(self.weights, sims))
        kernel = (4 * (joint - 1)).exp() + 0.24 * joint.square()
        for w, s in zip(self.weights, sims):
            kernel += (0.28 * w) * (4 * (s - 1)).exp()
        return kernel

    def _design(self, features):
        linear = [f[:, :2048].float() * math.sqrt(w * f.size(1) / 2048)
                  for w, f in zip(self.weights, features)]
        return torch.cat([self._kernel(features)] + linear, 1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._setup(seed)
        rng = np.random.default_rng(seed)
        self._learn(X_train, rng)
        self.weights = (0.44, 0.31, 0.25)
        dims = (6 * 64 * 81, 7 * 8 * 96 * 5, 5 * 96 * 73)
        widths = (12288, 12288, 8192)
        self.sketches = [self._make_sketch(dim, width, rng) for dim, width in zip(dims, widths)]
        n = len(X_train)
        count = min(20480, n)
        selected = rng.choice(n, count, replace=False)
        self.anchors = [torch.empty((count, w), dtype=torch.float16, device=self.device)
                        for w in widths]
        for i in range(0, count, 64):
            block = self._features(X_train[selected[i:i + 64]])
            for dest, f in zip(self.anchors, block):
                dest[i:i + len(f)] = f
        size = count + 6144
        gram = torch.zeros((size, size), dtype=torch.float64, device=self.device)
        rhs = gram.new_zeros((size, 35))
        for i in range(0, count, 256):
            kernel = self._kernel([a[i:i + 256] for a in self.anchors])
            gram[i:i + len(kernel), :count] = 0.30 * kernel
        gram.diagonal()[:count].add_(0.06)
        gram.diagonal()[count:].add_(0.65)
        labels = torch.eye(35, device=self.device)[torch.as_tensor(y_train, device=self.device).long()]
        order = np.arange(n)
        for epoch in range(4):
            rng.shuffle(order)
            for i in range(0, n, 768):
                ids = order[i:i + 768]
                features = [[] for _ in widths]
                for j in range(0, len(ids), 64):
                    block = self._features(X_train[ids[j:j + 64]], augment=epoch > 0)
                    for dest, f in zip(features, block):
                        dest.append(f)
                design = self._design([torch.cat(parts) for parts in features]).double()
                weight = 1.0 if epoch == 0 else 0.65
                gram.addmm_(design.T, design, alpha=weight)
                rhs.addmm_(design.T, labels[ids].double(), alpha=weight)
        factor = torch.linalg.cholesky(gram)
        self.coef = torch.cholesky_solve(rhs, factor).float().contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 8):
            n = min(8, len(X) - i)
            block = np.zeros((8, 16000), dtype=np.int16)
            block[:n] = X[i:i + n]
            scores = self._design(self._features(block)) @ self.coef
            for speed in (0.94, 1.065):
                extra = self._design(self._features(block, speed=speed)) @ self.coef
                scores.add_(extra, alpha=0.60)
            result[i:i + n] = scores[:n].argmax(1).cpu().numpy()
        return result
