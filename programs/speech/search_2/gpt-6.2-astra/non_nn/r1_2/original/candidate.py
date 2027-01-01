import math
import numpy as np
import torch


class _FisherDictionary:
    def __init__(self, dimensions, components):
        self.dimensions = dimensions
        self.components = components

    def _set_gaussians(self, means, variances, priors):
        self.means = means.contiguous()
        self.variances = variances.contiguous()
        self.priors = priors.contiguous()
        precision = variances.reciprocal()
        self.linear = (means * precision).T.contiguous()
        self.quadratic = (-0.5 * precision).T.contiguous()
        self.offset = priors.log() - 0.5 * (
            means.square() * precision + variances.log()
        ).sum(1)

    def posterior(self, z):
        scores = z @ self.linear + z.square() @ self.quadratic
        return (scores + self.offset).softmax(-1)

    def project(self, x):
        return ((x - self.center) / self.scale) @ self.projection

    def fit(self, frames, rng):
        self.center = frames.mean(0)
        self.scale = frames.std(0, unbiased=False).clamp_min(0.025)
        x = (frames - self.center) / self.scale
        values, vectors = torch.linalg.eigh(x.T @ x / len(x))
        self.projection = (
            vectors[:, -self.dimensions:] /
            values[-self.dimensions:].clamp_min(0.015).sqrt()
        ).contiguous()
        z = (x @ self.projection).contiguous()
        del x
        indices = rng.choice(len(z), self.components, replace=False)
        means = z[indices].clone()
        subset = z[:min(len(z), 40000)]
        for _ in range(9):
            distances = means.square().sum(1) - 2 * (subset @ means.T)
            ids = distances.argmin(1)
            weights = torch.zeros_like(distances).scatter_(1, ids[:, None], 1)
            counts = weights.sum(0)
            centers = weights.T @ subset / counts[:, None].clamp_min(1)
            means = torch.where(counts[:, None] > 0, centers, means)

        self._set_gaussians(
            means, torch.ones_like(means),
            means.new_full((self.components,), 1 / self.components)
        )
        for _ in range(25):
            counts = torch.zeros_like(self.priors)
            sums = torch.zeros_like(means)
            squares = torch.zeros_like(means)
            for chunk in z.split(32768):
                p = self.posterior(chunk)
                counts += p.sum(0)
                sums += p.T @ chunk
                squares += p.T @ chunk.square()
            denom = counts.clamp_min(0.01)[:, None]
            new_means = sums / denom
            variances = (squares / denom - new_means.square()).clamp_min(0.045)
            self._set_gaussians(
                new_means, variances, counts.clamp_min(1) / counts.clamp_min(1).sum()
            )

    def encode(self, frames, windows):
        z = self.project(frames)
        posterior = self.posterior(z)
        first_scale = (self.variances * self.priors[:, None]).rsqrt()
        second_scale = (2 * self.priors[:, None]).rsqrt()
        stats = torch.cat((torch.ones_like(z[:, :, :1]), z, z.square()), -1)
        pooled_weights = posterior[:, None] * windows[None, :, :, None]
        pooled = pooled_weights.flatten(1, 2).transpose(1, 2) if False else None
        batch, bins, length, groups = pooled_weights.shape
        pooled = (
            pooled_weights.transpose(2, 3).reshape(batch, bins * groups, length)
            @ stats
        ).reshape(batch, bins, groups, -1)
        n, sums, squares = pooled.split([1, self.dimensions, self.dimensions], -1)
        residual = sums - n * self.means
        first = residual * first_scale
        second = (
            (squares - self.means * (sums + residual)) / self.variances - n
        ) * second_scale
        f = torch.cat((first, second), -1).flatten(2)
        f = f.sign() * f.abs().sqrt()
        f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        parts = []
        start = 0
        for count, weight in ((1, 0.16), (3, 0.36), (6, 0.48)):
            parts.append(f[:, start:start + count].flatten(1) * math.sqrt(weight / count))
            start += count
        return torch.cat(parts, 1).half().contiguous()


class Classifier:
    def _setup(self):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda")
        self.window = torch.hann_window(400, device=self.device)
        freq = torch.arange(257, device=self.device) * 31.25
        edges = 700 * torch.expm1(torch.linspace(
            math.log1p(40 / 700), math.log1p(7950 / 700), 66, device=self.device
        ))
        ramps = (freq[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(ramps[:-1], 1 - ramps[1:]).clamp_min(0).T.contiguous()
        j = torch.arange(64, device=self.device)
        self.dct = (
            math.sqrt(2 / 64) * torch.cos(math.pi / 64 * (j[:, None] + 0.5) * j[:32])
        ).contiguous()
        self.dct[:, 0] *= math.sqrt(0.5)
        self.phase = (torch.arange(96, device=self.device) + 0.5) / 96
        self.frame_index = torch.arange(96, device=self.device)
        windows = []
        for count in (1, 3, 6):
            centers = torch.arange(count, device=self.device)[:, None] + 0.5
            windows.append((1 - (self.phase * count - centers).abs()).clamp_min(0))
        self.windows = torch.cat(windows)
        self.band_index = j.float()
        self.band_hz = edges[1:-1]
        self.mel_step = (math.log1p(7950 / 700) - math.log1p(40 / 700)) / 65

    @staticmethod
    def _interpolate_time(x, positions):
        pos = positions.clamp(0, x.shape[1] - 1)
        left = pos.long()
        idx = left[:, :, None].expand(-1, -1, x.shape[-1])
        a = x.gather(1, idx)
        b = x.gather(1, (idx + 1).clamp_max(x.shape[1] - 1))
        return a + (b - a) * (pos - left)[:, :, None]

    def _spectra(self, X, augmentation=None):
        wave = torch.as_tensor(X, device=self.device).float().div_(32768)
        wave = torch.cat((wave[:, :1], wave[:, 1:] - 0.96 * wave[:, :-1]), 1)
        stft = torch.stft(
            wave, 512, 160, 400, self.window, center=True,
            pad_mode="constant", return_complex=True
        )
        power = stft.abs().square().transpose(1, 2).contiguous() @ self.filters
        peak = power.flatten(1).amax(1).view(-1, 1, 1).clamp_min(1e-9)
        logmel = (power / peak + 1e-7).log()
        energy = power.sum(-1).clamp_min(1e-12).log()
        high = energy.topk(8, dim=1).values.mean(1, keepdim=True)
        low = energy.kthvalue(12, dim=1).values[:, None]
        threshold = torch.maximum(high - 5.5, torch.minimum(low + 1.5, high - 2.0))
        activity = (energy - threshold).clamp(0, 4)
        integral = activity.cumsum(1)
        total = integral[:, -1:]
        start = (integral < 0.008 * total).sum(1).float()
        end = (integral < 0.992 * total).sum(1).float()
        end = torch.where(total[:, 0] > 0, end, 100)
        center = (start + end) * 0.5
        width = (end - start + 15).clamp(32, 108)
        phase = self.phase[None] - 0.5
        if augmentation is not None:
            shift, stretch, bend, pitch, tilt = augmentation.T
            phase = phase * stretch[:, None] + bend[:, None] * (0.25 - phase.square())
            center = center + shift
            source = (
                torch.log1p(self.band_hz[None] * pitch[:, None] / 700)
                - math.log1p(40 / 700)
            ) / self.mel_step - 1
            source = source.clamp(0, 63)
            left = source.long()
            idx = left[:, None].expand(-1, logmel.shape[1], -1)
            a = logmel.gather(2, idx)
            b = logmel.gather(2, (idx + 1).clamp_max(63))
            logmel = a + (source - left)[:, None] * (b - a)
            logmel = logmel + tilt[:, None, None] * (self.band_index / 63 - 0.5)
        aligned = self._interpolate_time(logmel, center[:, None] + phase * width[:, None])
        return aligned

    def _frames(self, x):
        cep = x @ self.dct
        cep = cep - 0.82 * cep.mean(1, keepdim=True)

        def shifted(a, step):
            return a.index_select(1, (self.frame_index + step).clamp(0, 95))

        def delta(a):
            return (
                shifted(a, 1) - shifted(a, -1)
                + 2 * (shifted(a, 2) - shifted(a, -2))
            ) / 10

        d = delta(cep)
        mfcc = torch.cat((cep, d, delta(d)), -1)
        bands = x.reshape(len(x), 96, 32, 2).mean(-1)
        bands = bands - 0.65 * bands.mean(1, keepdim=True)
        smooth = (bands + shifted(bands, -1) + shifted(bands, 1)) / 3
        context = torch.cat([shifted(smooth, i) for i in (-8, -4, 0, 4, 8)], -1)
        return mfcc, context

    def _features(self, X, augmentation=None):
        x = self._spectra(X, augmentation)
        frames = self._frames(x)
        encoded = [
            dictionary.encode(f, self.windows)
            for dictionary, f in zip(self.dictionaries, frames)
        ]
        pooled = x.reshape(len(x), 24, 4, 32, 2).mean((2, 4))
        pooled = pooled - 0.72 * pooled.mean(1, keepdim=True)
        pooled = pooled - pooled.mean((1, 2), keepdim=True)
        diff = pooled[:, 2:] - pooled[:, :-2]
        parts = []
        for part, weight in ((pooled, 0.72), (diff, 0.28)):
            flat = part.flatten(1)
            parts.append(flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-8) * math.sqrt(weight))
        encoded.append(torch.cat(parts, 1).half())
        return encoded

    def _kernel(self, features):
        similarities = [
            (f @ a.T).float().clamp(-1, 1)
            for f, a in zip(features, self.anchors)
        ]
        a, b, c = similarities
        combined = 0.41 * a + 0.44 * b + 0.15 * c
        return (
            0.66 * ((combined - 1) * 3.2).exp()
            + 0.18 * ((b - 1) * 2.4).exp()
            + 0.12 * ((a - 1) * 2.4).exp()
            + 0.04 * ((c - 1) * 5).exp()
        )

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._setup()
        rng = np.random.default_rng(seed)
        n = len(X_train)
        selected = rng.choice(n, min(4800, n), replace=False)
        samples = [[], []]
        for i in range(0, len(selected), 96):
            x = self._spectra(X_train[selected[i:i + 96]])
            offsets = torch.as_tensor(rng.integers(0, 3, len(x)), device=self.device)
            t = torch.arange(0, 96, 3, device=self.device)[None] + offsets[:, None]
            rows = torch.arange(len(x), device=self.device)[:, None]
            for dest, frames in zip(samples, self._frames(x)):
                dest.append(frames[rows, t].flatten(0, 1))
        self.dictionaries = []
        for dims, chunks in zip((32, 40), samples):
            dictionary = _FisherDictionary(dims, 48)
            dictionary.fit(torch.cat(chunks), rng)
            chunks.clear()
            self.dictionaries.append(dictionary)

        m = min(16384, n)
        anchor_ids = rng.choice(n, m, replace=False)
        self.anchors = []
        for i in range(0, m, 96):
            features = self._features(X_train[anchor_ids[i:i + 96]])
            if not self.anchors:
                self.anchors = [f.new_empty((m, f.shape[1])) for f in features]
            for dest, f in zip(self.anchors, features):
                dest[i:i + len(f)] = f

        gram = torch.empty((m, m), dtype=torch.float64, device=self.device)
        for i in range(0, m, 384):
            gram[i:i + 384] = self._kernel([a[i:i + 384] for a in self.anchors])
        gram.mul_(0.055)
        gram.diagonal().add_(0.006)
        labels = torch.as_tensor(y_train, device=self.device).long()
        classes = int(np.max(y_train)) + 1
        eye = torch.eye(classes, device=self.device, dtype=torch.float64)
        rhs = gram.new_zeros((m, classes))
        for epoch in range(4):
            for i in range(0, n, 384):
                stop = min(n, i + 384)
                kernel_parts = []
                for j in range(i, stop, 96):
                    end = min(stop, j + 96)
                    augmentation = None
                    if epoch:
                        random = rng.uniform(-1, 1, (end - j, 5)).astype(np.float32)
                        random *= np.array([3.5, 0.13, 0.42, 0.12, 1.5], np.float32)
                        random[:, 1] += 1
                        random[:, 3] += 1
                        augmentation = torch.as_tensor(random, device=self.device)
                    kernel_parts.append(self._kernel(self._features(X_train[j:end], augmentation)))
                k = torch.cat(kernel_parts).double()
                weight = 1.0 if epoch == 0 else 0.55
                gram.addmm_(k.T, k, alpha=weight)
                rhs.addmm_(k.T, eye[labels[i:stop]], alpha=weight)
        self.coef = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram)).float().contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 16):
            chunk = X[i:i + 16]
            count = len(chunk)
            if count < 16:
                chunk = np.concatenate((chunk, np.repeat(chunk[-1:], 16 - count, axis=0)))
            scores = self._kernel(self._features(chunk)) @ self.coef
            labels[i:i + count] = scores[:count].argmax(1).cpu().numpy()
        return labels
