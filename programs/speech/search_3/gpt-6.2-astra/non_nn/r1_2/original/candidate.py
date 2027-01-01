import math
import numpy as np
import torch


def _unit(x):
    return x / x.square().sum(-1, keepdim=True).clamp_min(1e-16).sqrt()


def _interpolate(x, positions):
    positions = positions.clamp(0, x.shape[1] - 1)
    left = positions.long()
    weight = (positions - left).unsqueeze(-1)
    left = left.unsqueeze(-1).expand(-1, -1, x.shape[-1])
    return torch.lerp(
        x.gather(1, left),
        x.gather(1, (left + 1).clamp_max(x.shape[1] - 1)),
        weight,
    )


class _AcousticView:
    def __init__(self, wide, rng):
        self.wide = wide
        self.rng = rng
        self.device = torch.device("cuda")
        self.bands = 64
        self.window_length = 512 if wide else 320
        self.window = torch.hann_window(self.window_length, device=self.device)
        edges = 700 * torch.expm1(torch.linspace(
            math.log1p(35 / 700), math.log1p(7900 / 700),
            self.bands + 2, device=self.device,
        ))
        hz = torch.arange(257, device=self.device) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        self.filters /= self.filters.sum(1, keepdim=True).clamp_min(1e-5)
        k = torch.arange(24 if wide else 30, device=self.device)
        f = torch.arange(self.bands, device=self.device)
        self.cosines = torch.cos(math.pi / self.bands * k[:, None] * (f + .5))
        self.cosines *= math.sqrt(2 / self.bands)
        self.cosines[0] /= math.sqrt(2)
        self.grid = torch.linspace(0, 1, 96, device=self.device)
        self.offsets = (-10, -5, 0, 5, 10) if wide else (-4, -2, 0, 2, 4)
        self.dim = 32
        self.groups = 64

    def random_column(self, n, low, high):
        return torch.as_tensor(
            self.rng.uniform(low, high, (n, 1)).astype(np.float32),
            device=self.device,
        )

    def frames(self, samples, augment=False):
        x = torch.as_tensor(np.ascontiguousarray(samples), device=self.device).float()
        x *= 1 / 32768
        x = torch.cat((x[:, :1], x[:, 1:] - .96 * x[:, :-1]), 1)
        spectrum = torch.stft(
            x, 512, 160, self.window_length, self.window,
            pad_mode="constant", return_complex=True,
        )
        power = spectrum.real.square() + spectrum.imag.square()
        mel = (self.filters @ power).transpose(1, 2).contiguous()
        floor = mel.amax((1, 2), keepdim=True).clamp_min(1e-9) * 1e-6
        energy = mel.mean(2)
        background = energy.kthvalue(11, dim=1, keepdim=True).values
        weight = (energy - background - .003 * energy.amax(1, keepdim=True)).clamp_min(0).sqrt()
        cumulative = weight.cumsum(1)
        total = cumulative[:, -1:]
        left = (cumulative < total * .025).sum(1, keepdim=True).float()
        right = (cumulative < total * .975).sum(1, keepdim=True).float()
        center = (left + right) * .5
        width = (right - left + (22 if self.wide else 15)).clamp(40, 105)
        if self.wide:
            center = .84 * center + .16 * 50
            width = .85 * width + 15
        if augment:
            width *= self.random_column(len(x), .86, 1.17)
            center += self.random_column(len(x), -3.5, 3.5)
            scale = self.random_column(len(x), .93, 1.075)
            shift = self.random_column(len(x), -1.25, 1.25)
            freq = torch.arange(self.bands, device=self.device)[None] * scale + shift
            mel = _interpolate(mel.transpose(1, 2), freq).transpose(1, 2)
        logmel = torch.log(mel + floor)
        positions = center + width * (self.grid - .5)
        aligned = _interpolate(logmel, positions)
        cep = aligned @ self.cosines.T
        static = cep - (.85 if self.wide else .98) * cep.mean(1, keepdim=True)
        indices = torch.arange(96, device=self.device)
        parts = [static]
        for lag in self.offsets:
            if lag:
                parts.append(cep[:, (indices + lag).clamp(0, 95)] - cep)
        return torch.cat(parts, 2)

    def responsibilities(self, z):
        return (z @ self.linear + z.square() @ self.quadratic + self.bias).softmax(-1)

    def update_density(self):
        precision = self.var.reciprocal()
        self.linear = (self.mu * precision).T.contiguous()
        self.quadratic = (-.5 * precision).T.contiguous()
        self.bias = self.pi.log() - .5 * (
            self.mu.square() * precision + self.var.log()
        ).sum(1)

    def learn_density(self, X):
        indices = self.rng.choice(len(X), min(4800, len(X)), replace=False)
        raw = torch.cat([
            self.frames(X[indices[i:i + 128]])[:, ::2].reshape(-1, len(self.offsets) * len(self.cosines))
            for i in range(0, len(indices), 128)
        ])
        self.mean = raw.mean(0)
        self.std = raw.std(0).clamp_min(.025)
        raw.sub_(self.mean).div_(self.std)
        eig, vectors = torch.linalg.eigh((raw.T @ raw) / len(raw))
        self.projection = (
            vectors[:, -self.dim:] / eig[-self.dim:].clamp_min(.025).sqrt()
        ).contiguous()
        z = raw @ self.projection
        del raw
        z2 = z.square()
        self.mu = z[self.rng.choice(len(z), self.groups, replace=False)]
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((self.groups,), 1 / self.groups)
        for step in range(34):
            self.update_density()
            p = self.responsibilities(z)
            count = p.sum(0).clamp_min(.001)
            self.mu = (p.T @ z) / count[:, None]
            self.var = ((p.T @ z2) / count[:, None] - self.mu.square()).clamp_min(.045)
            self.pi = count / count.sum()
        self.update_density()
        self.inv_first = (self.var * self.pi[:, None]).rsqrt()
        self.inv_second = (2 * self.pi[:, None]).rsqrt()

    def encode(self, samples, augment=False):
        z = ((self.frames(samples, augment) - self.mean) / self.std) @ self.projection
        p = self.responsibilities(z)
        outputs = []
        for bins in (1, 3):
            a = z.reshape(-1, 96 // bins, self.dim)
            b = p.reshape(-1, 96 // bins, self.groups).transpose(1, 2)
            count = b.sum(2, keepdim=True)
            first_raw = b @ a
            first = (first_raw - count * self.mu) * self.inv_first
            second = (
                (b @ a.square() - 2 * first_raw * self.mu + count * self.mu.square())
                / self.var - count
            ) * self.inv_second
            stats = torch.cat((first, second), -1).flatten(1)
            stats = _unit(stats.sign() * stats.abs().sqrt())
            outputs.append(stats.reshape(len(samples), -1) / math.sqrt(2 * bins))
        return torch.cat(outputs, 1)

    def kernel(self, features):
        sim = (features.half() @ self.landmarks.T).float().clamp(-1, 1)
        return torch.exp(4 * (sim - 1))

    def train(self, X, labels):
        self.learn_density(X)
        n = len(labels)
        chosen = self.rng.choice(n, min(n, 6144), replace=False)
        self.landmarks = torch.cat([
            self.encode(X[chosen[i:i + 128]]).half()
            for i in range(0, len(chosen), 128)
        ])
        landmarks_count, linear_dim = self.landmarks.shape
        size = landmarks_count + linear_dim
        gram = torch.zeros((size, size), dtype=torch.float64, device=self.device)
        rhs = gram.new_zeros((size, 35))
        for epoch in range(3):
            for start in range(0, n, 384):
                features = self.encode(X[start:start + 384], augment=epoch > 0)
                kernel = self.kernel(features)
                design = torch.cat((features, kernel), 1).double()
                target = labels[start:start + len(features)]
                gram.addmm_(design.T, design)
                rhs.addmm_(design.T, target)
        gram.diagonal()[:linear_dim].add_(1.5)
        for i in range(0, landmarks_count, 256):
            k = self.kernel(self.landmarks[i:i + 256])
            gram[linear_dim + i:linear_dim + i + len(k), linear_dim:].add_(k, alpha=.6)
        gram.diagonal()[linear_dim:].add_(.12)
        factor = torch.linalg.cholesky(gram)
        del gram
        solution = torch.cholesky_solve(rhs, factor).float()
        self.linear_coef = solution[:linear_dim].contiguous()
        self.kernel_coef = solution[linear_dim:].contiguous()

    def scores(self, samples):
        features = self.encode(samples)
        return features @ self.linear_coef + self.kernel(features) @ self.kernel_coef


class Classifier:
    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        rng = np.random.default_rng(seed)
        target = torch.as_tensor(y_train, dtype=torch.long, device="cuda")
        labels = torch.eye(35, dtype=torch.float64, device="cuda")[target]
        self.views = []
        for wide in (False, True):
            view = _AcousticView(wide, rng)
            view.train(X_train, labels)
            self.views.append(view)
        self.predict(X_train[:1])
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        batch = 8
        for start in range(0, len(X), batch):
            samples = X[start:start + batch]
            count = len(samples)
            if count < batch:
                padded = np.zeros((batch, 16000), dtype=np.int16)
                padded[:count] = samples
                samples = padded
            scores = self.views[0].scores(samples)
            scores += self.views[1].scores(samples)
            labels[start:start + count] = scores[:count].argmax(1).cpu().numpy()
        return labels
