import math
import numpy as np
import torch


def unit(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-8)


def signed_root(x):
    return x.sign() * x.abs().sqrt()


def delta(x):
    z = torch.cat((x[:, :1].expand(-1, 2, -1), x,
                   x[:, -1:].expand(-1, 2, -1)), dim=1)
    return (2.0 * (z[:, 4:] - z[:, :-4]) +
            z[:, 3:-1] - z[:, 1:-3]) * 0.1


def pca(x, dimensions, exponent):
    mean = x.mean(0)
    x = x - mean
    cov = x.T @ x / max(1, len(x) - 1)
    values, vectors = torch.linalg.eigh(cov)
    values = values[-dimensions:]
    vectors = vectors[:, -dimensions:]
    floor = values[-1].clamp_min(1e-6) * 0.001
    projection = vectors * (values.clamp_min(0) + floor).pow(-exponent)
    return mean, projection


def spherical_kmeans(x, count, generator, iterations=18):
    x = unit(x)
    indices = torch.randperm(len(x), generator=generator,
                             device=x.device)[:count]
    centers = x[indices].clone()
    xh = x.half()
    for iteration in range(iterations):
        sums = torch.zeros_like(centers)
        ch = centers.half().T.contiguous()
        for start in range(0, len(x), 8192):
            stop = start + 8192
            labels = (xh[start:stop] @ ch).argmax(1)
            sums.index_add_(0, labels, x[start:stop])
        empty = sums.square().sum(1) < 1e-10
        replacement = torch.randint(len(x), (count,), generator=generator,
                                    device=x.device)
        centers = unit(torch.where(empty[:, None], x[replacement], sums))
    return centers


class AcousticFrontend:
    def setup(self, device):
        self.device = device
        self.window = torch.hann_window(400, device=device)

        edges = 700.0 * (
            torch.linspace(math.log1p(40.0 / 700.0),
                           math.log1p(7800.0 / 700.0),
                           66, device=device).exp() - 1.0
        )
        hz = torch.arange(257, device=device) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        self.filters = filters / filters.sum(1, keepdim=True).clamp_min(1e-6)

        self.frame_index = torch.arange(101, device=device).float()
        self.sample_index = torch.arange(1, 16001, device=device,
                                         dtype=torch.int32)
        self.time_axis = torch.arange(96, device=device).float() - 47.5
        self.freq_axis = torch.arange(64, device=device).float()

        self.views = torch.tensor([
            [1.000, 1.000, 0.0],
            [0.915, 0.965, -1.0],
            [1.085, 1.035, 1.0],
            [0.955, 1.048, 1.0],
            [1.045, 0.952, -1.0],
        ], device=device)

        k = torch.arange(64, device=device).float()
        self.dct = torch.cos(
            math.pi / 64.0 * (k[None] + 0.5) * k[:32, None]
        ) * math.sqrt(2.0 / 64.0)
        self.dct[0] /= math.sqrt(2.0)

    def analyze(self, X):
        a = torch.as_tensor(X, device=self.device)
        length = ((a != 0).int() * self.sample_index).amax(1)
        a = a.float() / 32768.0
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), 1)
        spectrum = torch.stft(
            a, n_fft=512, hop_length=160, win_length=400,
            window=self.window, center=True, pad_mode="constant",
            return_complex=True
        )
        power = spectrum.real.square() + spectrum.imag.square()
        p = (self.filters @ power).transpose(1, 2).contiguous()

        valid_length = (length // 160 + 1).clamp(1, 101)
        valid = self.frame_index[None] < valid_length[:, None]
        ordered = p.masked_fill(~valid[:, :, None], float("inf")).sort(1).values
        quantile = ((valid_length - 1).float() * 0.18).long()
        noise = ordered.gather(
            1, quantile[:, None, None].expand(-1, 1, 64)
        )
        peak = p.mean(2).amax(1)[:, None, None].clamp_min(1e-12)

        denominator = 0.0003 * peak + 1.8 * noise + 1e-12
        s1 = (torch.log1p(p / denominator) -
              torch.log1p(noise / denominator)).clamp_min(0)
        s2 = torch.log1p(
            (p - noise).clamp_min(0) /
            (0.0012 * peak + 0.25 * noise + 1e-12)
        )
        s = (0.76 * s1 + 0.24 * s2) * valid[:, :, None]

        energy = ((p - noise).clamp_min(0).mean(2) /
                  peak[:, 0]).clamp_min(0)
        activity = s.mean(2) * (energy + 0.001).pow(0.18)
        padded = torch.cat((activity[:, :1].expand(-1, 2), activity,
                            activity[:, -1:].expand(-1, 2)), 1)
        activity = (padded[:, :-4] + 2.0 * padded[:, 1:-3] +
                    3.0 * padded[:, 2:-2] + 2.0 * padded[:, 3:-1] +
                    padded[:, 4:]) / 9.0
        weights = (activity - 0.075 * activity.amax(1, keepdim=True)).clamp_min(0)
        weights = weights * valid
        mass = weights.sum(1, keepdim=True)
        fallback = valid.float() / valid_length[:, None]
        weights = torch.where(
            mass > 1e-6, weights / mass.clamp_min(1e-6), fallback
        )

        center = (weights * self.frame_index).sum(1)
        spread = (
            weights * (self.frame_index[None] - center[:, None]).square()
        ).sum(1).sqrt()

        center = 0.94 * center + 0.06 * (valid_length.float() - 1) * 0.5
        rate = (0.36 + 0.64 * spread / 15.5).clamp(0.62, 1.19)

        scale = s.square().mean(2).amax(1).sqrt().clamp_min(0.25)
        s = s * (3.0 / scale[:, None, None])
        return s.half(), torch.stack((center, rate), 1)

    def align(self, s, timing, all_views=True):
        v = self.views if all_views else self.views[:1]
        b = len(s)
        n = len(v)
        t = (timing[:, None, 0, None] +
             timing[:, None, 1, None] *
             (self.time_axis[None, None] * v[None, :, 0, None] +
              v[None, :, 2, None]))
        f = ((self.freq_axis[None] + 5.0) * v[:, 1, None] - 5.0)
        gx = (f * (2.0 / 63.0) - 1.0)[None, :, None, :].expand(b, n, 96, 64)
        gy = (t * 0.02 - 1.0)[:, :, :, None].expand(b, n, 96, 64)
        grid = torch.stack((gx, gy), -1).reshape(b, n * 96, 64, 2)
        aligned = torch.grid_sampler(
            s.float()[:, None], grid, 0, 0, True
        )
        return aligned.reshape(b * n, 96, 64)


class PatchHistogram:
    def __init__(self, frontend, specification):
        self.frontend = frontend
        self.device = frontend.device
        (self.height, self.width, self.step_t, self.step_f,
         self.reduce_t, self.reduce_f, self.pca_dim,
         self.words, self.time_cells, self.freq_cells,
         self.temperature, self.cmn) = specification

        self.dimension = self.words * self.time_cells * self.freq_cells
        nt = (96 - self.height) // self.step_t + 1
        nf = (64 - self.width) // self.step_f + 1
        self.positions = nt * nf

        def pooling_axis(n, cells, sigma):
            x = torch.arange(n, device=self.device).float()
            x = (x + 0.5) * cells / n
            centers = torch.arange(cells, device=self.device).float() + 0.5
            w = torch.exp(-0.5 * ((centers[:, None] - x) / sigma).square())
            return w / w.sum(1, keepdim=True)

        wt = pooling_axis(nt, self.time_cells, 0.68)
        wf = pooling_axis(nf, self.freq_cells, 0.66)
        self.pool = (
            wt[:, None, :, None] * wf[None, :, None, :]
        ).reshape(self.time_cells * self.freq_cells, self.positions).half()

    def patches(self, x):
        if self.cmn:
            x = x - self.cmn * x.mean(1, keepdim=True)

        p = x.unfold(1, self.height, self.step_t).unfold(
            2, self.width, self.step_f
        )
        if self.reduce_t != 1 or self.reduce_f != 1:
            p = p.reshape(
                *p.shape[:3], self.height // self.reduce_t, self.reduce_t,
                self.width // self.reduce_f, self.reduce_f
            ).mean((-3, -1))

        p = p.reshape(len(x), self.positions, -1)
        p = p - p.mean(2, keepdim=True)
        contrast = p.square().mean(2, keepdim=True).sqrt()
        p = p / (contrast + 0.20)
        gate = contrast / (contrast + 0.38)
        return p, gate

    def learn(self, s, timing, generator):
        samples = []
        for i in range(0, len(s), 48):
            x = self.frontend.align(s[i:i + 48], timing[i:i + 48], False)
            p, gate = self.patches(x)
            probabilities = gate.squeeze(-1).square() + 0.005
            ids = torch.multinomial(
                probabilities, min(72, self.positions),
                replacement=True, generator=generator
            )
            samples.append(
                p.gather(1, ids[:, :, None].expand(-1, -1, p.size(2)))
                .flatten(0, 1)
            )
        raw = torch.cat(samples)
        del samples
        self.mean, self.projection = pca(raw, self.pca_dim, 0.37)
        z = unit((raw - self.mean) @ self.projection)
        del raw
        self.centers = spherical_kmeans(
            z, self.words, generator, iterations=17
        ).T.contiguous().half()

    def encode(self, s, timing):
        b = len(s)
        x = self.frontend.align(s, timing)
        p, gate = self.patches(x)
        z = unit((p - self.mean) @ self.projection)
        del p
        scores = z.half() @ self.centers
        del z
        scores.mul_(1.0 / self.temperature)
        assignments = scores.softmax(-1)
        del scores
        assignments.mul_(gate.half())
        hist = (self.pool @ assignments).float()
        del assignments

        hist = hist.reshape(b, -1, self.time_cells * self.freq_cells,
                            self.words).mean(1)
        hist = (hist + 1e-9).sqrt()
        norm = hist.norm(dim=2, keepdim=True)
        hist = hist / (norm + 0.18)
        return unit(hist.flatten(1))


class FisherDescriptor:
    def __init__(self, frontend):
        self.frontend = frontend
        self.device = frontend.device
        self.components = 64
        self.dim = 48
        self.dimension = 7 * self.components * self.dim * 2

        t = torch.arange(96, device=self.device).float() + 0.5
        centers = (torch.arange(6, device=self.device).float() + 0.5) * 16.0
        local = torch.exp(-0.5 * ((t[None] - centers[:, None]) / 11.0).square())
        local = local / local.sum(1, keepdim=True)
        self.windows = torch.cat(
            (torch.full((1, 96), 1.0 / 96.0, device=self.device), local), 0
        )

    def frames(self, x):
        c = x @ self.frontend.dct.T
        c = c - c.mean(1, keepdim=True)
        d = delta(c)
        return torch.cat((c, d, delta(d)), 2)

    def posterior(self, z):
        prec = self.var.reciprocal()
        scores = z @ (self.mu * prec).T
        scores.add_(z.square() @ prec.T, alpha=-0.5)
        offset = self.pi.log() - 0.5 * (
            self.mu.square() * prec + self.var.log()
        ).sum(1)
        return (scores + offset).softmax(-1)

    def learn(self, s, timing, generator):
        frames = []
        for i in range(0, len(s), 128):
            x = self.frontend.align(s[i:i + 128], timing[i:i + 128], False)
            frames.append(self.frames(x).flatten(0, 1))
        x = torch.cat(frames)
        del frames
        self.mean = x.mean(0)
        self.std = x.std(0).clamp_min(1e-4)
        x = (x - self.mean) / self.std
        self.pca_mean, self.projection = pca(x, self.dim, 0.5)
        z = (x - self.pca_mean) @ self.projection
        del x

        ids = torch.randperm(len(z), generator=generator,
                             device=self.device)[:self.components]
        self.mu = z[ids].clone()
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((self.components,), 1.0 / self.components)
        z2 = z.square()
        for _ in range(32):
            p = self.posterior(z)
            n = p.sum(0).clamp_min(0.01)
            self.pi = n / n.sum()
            self.mu = (p.T @ z) / n[:, None]
            self.var = ((p.T @ z2) / n[:, None] -
                        self.mu.square()).clamp_min(0.035)

    def encode(self, s, timing):
        b = len(s)
        x = self.frontend.align(s, timing)
        x = (self.frames(x) - self.mean) / self.std
        z = (x - self.pca_mean) @ self.projection
        p = self.posterior(z)
        outputs = []
        z2 = z.square()
        scale1 = (self.var * self.pi[:, None]).sqrt()
        scale2 = (2.0 * self.pi[:, None]).sqrt()
        for w in self.windows:
            q = p * w[None, :, None]
            n = q.sum(1)[:, :, None]
            first_moment = q.transpose(1, 2) @ z
            second_moment = q.transpose(1, 2) @ z2
            first = (first_moment - n * self.mu) / scale1
            second = (
                (second_moment - 2.0 * first_moment * self.mu +
                 n * self.mu.square()) / self.var - n
            ) / scale2
            fv = torch.cat((first, second), 2).flatten(1)
            fv = unit(signed_root(fv))
            fv = unit(fv.reshape(b, -1, fv.shape[-1]).mean(1))
            outputs.append(fv)
        outputs[0] = outputs[0] * 1.45
        return unit(torch.cat(outputs, 1))


class SpectralDescriptor:
    def __init__(self, frontend):
        self.frontend = frontend
        self.dimension = 48 * 64 * 3

    def encode(self, s, timing):
        b = len(s)
        x = self.frontend.align(s, timing)
        x = x.reshape(len(x), 48, 2, 64).mean(2)
        x = x - 0.75 * x.mean(1, keepdim=True)
        dx = delta(x)
        df = delta(x.transpose(1, 2)).transpose(1, 2)
        parts = []
        for a, weight in ((x, 1.0), (dx, 0.83), (df, 0.78)):
            a = unit(a.flatten(1))
            a = a.reshape(b, -1, a.shape[-1]).mean(1)
            parts.append(unit(a) * weight)
        return unit(torch.cat(parts, 1))


class Classifier:
    def __init__(self):
        self.device = "cuda"
        self.block_size = 8192
        self.encode_batch = 24
        self.predict_batch = 16

    def _make_frontend_data(self, X):
        n = len(X)
        s = torch.empty((n, 101, 64), device=self.device, dtype=torch.float16)
        timing = torch.empty((n, 2), device=self.device)
        for i in range(0, n, 256):
            a, t = self.frontend.analyze(X[i:i + 256])
            s[i:i + len(a)] = a
            timing[i:i + len(a)] = t
        return s, timing

    def _estimate_center(self, descriptor, s, timing):
        total = torch.zeros(descriptor.dimension, device=self.device)
        for i in range(0, len(s), self.encode_batch):
            z = descriptor.encode(s[i:i + self.encode_batch],
                                  timing[i:i + self.encode_batch])
            total.add_(z.sum(0))
        return total / len(s)

    @staticmethod
    def _quantize(z, center):
        z = unit(z - center)
        scale = 12.0 * math.sqrt(z.shape[1])
        q = (z * scale).round().clamp_(-127, 127).to(torch.int8)
        inv = q.float().norm(dim=1).clamp_min(1.0).reciprocal()
        return q, inv

    def _encode_training(self, descriptor, center, s, timing):
        n = len(s)
        q = torch.empty((n, descriptor.dimension), dtype=torch.int8,
                        device=self.device)
        inv = torch.empty(n, device=self.device)
        for i in range(0, n, self.encode_batch):
            end = min(i + self.encode_batch, n)
            z = descriptor.encode(s[i:end], timing[i:end])
            qi, ni = self._quantize(z, center)
            q[i:end] = qi
            inv[i:end] = ni
        return q, inv

    @staticmethod
    def _dot(a, b):
        return torch.mm(a, b.T, out_dtype=torch.float32)

    def _accumulate_kernel(self, gram, q, inv, weight):
        for i, si in enumerate(self.slices):
            a = q[si].half()
            ai = inv[si, None]
            for j in range(i + 1):
                sj = self.slices[j]
                b = a if i == j else q[sj].half()
                k = self._dot(a, b)
                k.mul_(ai)
                k.mul_(inv[None, sj])
                k.clamp_(-1.0, 1.0)
                gram[i][j].add_(k, alpha=0.82 * weight)
                gram[i][j].addcmul_(k, k, value=0.18 * weight)
                del b, k
            del a

    @staticmethod
    def _kernel_transform(k):
        square = k.square()
        k.mul_(0.42)
        k.add_(square, alpha=0.40)
        return k, square

    def _finish_gram(self, gram):
        for i, row in enumerate(gram):
            for j, k in enumerate(row):
                original = k.clone()
                k, square = self._kernel_transform(k)
                k.addcmul_(square, original, value=0.18)
                if i == j:
                    k.diagonal().add_(0.045)
                del original, square

    @staticmethod
    def _solve(gram, targets):
        count = len(gram)
        for k in range(count):
            factor, info = torch.linalg.cholesky_ex(
                gram[k][k], check_errors=False
            )
            if int(info.item()) != 0:
                raise RuntimeError("Kernel Cholesky factorization failed")
            gram[k][k] = factor
            targets[k] = torch.linalg.solve_triangular(
                factor, targets[k], upper=False
            )

            for i in range(k + 1, count):
                block = torch.linalg.solve_triangular(
                    factor, gram[i][k].T, upper=False
                ).T.contiguous()
                gram[i][k] = block
                targets[i].addmm_(block, targets[k], alpha=-1.0)

            for i in range(k + 1, count):
                left = gram[i][k]
                for j in range(k + 1, i + 1):
                    gram[i][j].addmm_(left, gram[j][k].T, alpha=-1.0)

        for k in range(count - 1, -1, -1):
            for i in range(k + 1, count):
                targets[k].addmm_(gram[i][k].T, targets[i], alpha=-1.0)
            targets[k] = torch.linalg.solve_triangular(
                gram[k][k].T, targets[k], upper=True
            )
        return torch.cat(targets, 0)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self.frontend = AcousticFrontend()
        self.frontend.setup(self.device)
        self.models = []

        n = len(X_train)
        self.slices = [
            slice(i, min(i + self.block_size, n))
            for i in range(0, n, self.block_size)
        ]
        s, timing = self._make_frontend_data(X_train)
        sample_ids = torch.randperm(n, generator=generator,
                                    device=self.device)[:min(n, 4096)]
        sample_s = s[sample_ids]
        sample_t = timing[sample_ids]

        specs = [
            (10, 10, 2, 2, 1, 1, 64, 512, 10, 8, 0.054, 0.12),
            (18, 20, 2, 3, 1, 1, 96, 768, 10, 5, 0.048, 0.35),
            (30, 32, 2, 4, 2, 2, 112, 1024, 8, 3, 0.043, 0.20),
            (16, 64, 1, 1, 2, 1, 112, 2048, 10, 1, 0.041, 0.65),
        ]

        descriptors = [
            (PatchHistogram(self.frontend, specs[0]), 0.22),
            (PatchHistogram(self.frontend, specs[1]), 0.27),
            (PatchHistogram(self.frontend, specs[2]), 0.18),
            (PatchHistogram(self.frontend, specs[3]), 0.13),
            (FisherDescriptor(self.frontend), 0.16),
            (SpectralDescriptor(self.frontend), 0.04),
        ]

        for descriptor, _ in descriptors:
            if hasattr(descriptor, "learn"):
                descriptor.learn(sample_s, sample_t, generator)

        torch.cuda.empty_cache()
        gram = []
        for i, si in enumerate(self.slices):
            row = []
            for sj in self.slices[:i + 1]:
                row.append(torch.zeros(
                    (si.stop - si.start, sj.stop - sj.start),
                    device=self.device, dtype=torch.float32
                ))
            gram.append(row)

        for descriptor, weight in descriptors:
            center = self._estimate_center(descriptor, sample_s, sample_t)
            q, inv = self._encode_training(descriptor, center, s, timing)
            self._accumulate_kernel(gram, q, inv, weight)
            self.models.append([descriptor, center, q, inv, weight])
            del q, inv
            torch.cuda.empty_cache()

        del s, timing, sample_s, sample_t, sample_ids
        torch.cuda.empty_cache()
        self._finish_gram(gram)

        y = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
        classes = int(y.max().item()) + 1
        target = torch.zeros((n, classes), device=self.device)
        target.scatter_(1, y[:, None], 1.0)
        self.prior = target.mean(0)
        target.sub_(self.prior)
        blocks = [target[sl].clone() for sl in self.slices]
        del target, y

        self.coef = self._solve(gram, blocks)
        del gram, blocks
        torch.cuda.empty_cache()

        for model in self.models:
            model[2] = model[2].half()
        torch.cuda.empty_cache()
        return self

    def _predict_batch(self, X):
        s, timing = self.frontend.analyze(X)
        kernel = torch.zeros(
            (len(X), len(self.coef)), device=self.device, dtype=torch.float32
        )

        for descriptor, center, training, inv, weight in self.models:
            z = descriptor.encode(s, timing)
            q, norm = self._quantize(z, center)
            similarity = self._dot(q.half(), training)
            similarity.mul_(norm[:, None])
            similarity.mul_(inv[None])
            similarity.clamp_(-1.0, 1.0)
            kernel.add_(similarity, alpha=0.82 * weight)
            kernel.addcmul_(similarity, similarity, value=0.18 * weight)

        original = kernel.clone()
        kernel, square = self._kernel_transform(kernel)
        kernel.addcmul_(square, original, value=0.18)
        return (kernel @ self.coef + self.prior).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        results = []
        for i in range(0, len(X), self.predict_batch):
            chunk = np.ascontiguousarray(X[i:i + self.predict_batch])
            size = len(chunk)
            if size != self.predict_batch:
                padded = np.zeros((self.predict_batch, 16000), dtype=np.int16)
                padded[:size] = chunk
                chunk = padded
            results.append(self._predict_batch(chunk)[:size])
        return torch.cat(results).cpu().numpy()
