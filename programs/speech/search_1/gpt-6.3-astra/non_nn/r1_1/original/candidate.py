import math
import numpy as np
import torch


def _unit(x, dim=-1, eps=1e-8):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)


def _power(x, exponent=0.5):
    return x.sign() * x.abs().pow(exponent)


def _delta(x, radius=2):
    n = x.shape[1]
    index = torch.arange(n, device=x.device)
    out = torch.zeros_like(x)
    denominator = 0
    for j in range(1, radius + 1):
        out.add_(
            x.index_select(1, (index + j).clamp_max(n - 1))
            - x.index_select(1, (index - j).clamp_min(0)),
            alpha=j,
        )
        denominator += 2 * j * j
    return out / denominator


def _smooth(x, radius):
    if radius == 0:
        return x
    left = x[:, :1].expand(-1, radius, -1)
    right = x[:, -1:].expand(-1, radius, -1)
    z = torch.cat((left, x, right), dim=1)
    z = torch.cat((torch.zeros_like(z[:, :1]), z.cumsum(1)), dim=1)
    width = 2 * radius + 1
    return (z[:, width:] - z[:, :-width]) / width


def _pca(x, dimensions, exponent, regularizer):
    mean = x.mean(0)
    x = x - mean
    covariance = x.T @ x / max(1, len(x) - 1)
    values, vectors = torch.linalg.eigh(covariance)
    values = values.clamp_min(0)
    floor = values.mean().clamp_min(1e-6) * regularizer
    values = values[-dimensions:]
    vectors = vectors[:, -dimensions:]
    projection = vectors / (values + floor).pow(exponent)[None]
    return mean, projection


class _Acoustics:
    def __init__(self, device):
        self.device = device
        self.window = torch.hann_window(400, device=device)
        edges = 700.0 * (
            torch.linspace(
                math.log1p(30.0 / 700.0),
                math.log1p(7900.0 / 700.0),
                66,
                device=device,
            ).exp() - 1.0
        )
        hz = torch.arange(257, device=device) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        filters = torch.minimum(slopes[:-1], 1.0 - slopes[1:]).clamp_min(0)
        self.filters = filters.T.contiguous()
        k = torch.arange(64, device=device, dtype=torch.float32)
        dct = torch.cos(math.pi / 64.0 * k[:, None] * (k[None] + 0.5))
        dct *= math.sqrt(2.0 / 64.0)
        dct[0] /= math.sqrt(2.0)
        self.dct = dct.T.contiguous()
        self.resampling = {}
        for speed in (0.94, 1.06):
            length = int(round(16000.0 / speed))
            position = torch.arange(length, device=device, dtype=torch.float32) * speed
            position = position.clamp_max(15999.0)
            lower = position.long()
            upper = (lower + 1).clamp_max(15999)
            self.resampling[speed] = (lower, upper, position - lower)

    def waveform(self, x):
        if isinstance(x, np.ndarray):
            x = np.ascontiguousarray(x)
        return torch.as_tensor(x, device=self.device).float().mul_(1.0 / 32768.0)

    def analyse(self, a, speed=1.0):
        if speed != 1.0:
            lo, hi, fraction = self.resampling[speed]
            a = torch.lerp(a.index_select(1, lo), a.index_select(1, hi), fraction)
        a = torch.cat((a[:, :1], a[:, 1:] - 0.97 * a[:, :-1]), dim=1)
        spectrum = torch.stft(
            a,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = spectrum.real.square() + spectrum.imag.square()
        mel = power.transpose(1, 2).contiguous() @ self.filters
        mel = mel[:, :-1].contiguous()
        energy = mel.mean(-1, keepdim=True)
        peak = _smooth(energy, 1).amax(1, keepdim=True).clamp_min(1e-12)
        mel = mel / peak
        energy = energy / peak

        background = mel.kthvalue(max(1, mel.shape[1] // 5), dim=1, keepdim=True).values
        floor = 1.5e-5 + 0.075 * background.clamp_max(0.015)
        logmel = (mel + floor).log()
        logmel = logmel - 0.22 * (background + 0.001).log()

        level = _smooth(energy, 2).clamp_min(1e-8).log()
        low = level.kthvalue(max(1, level.shape[1] // 6), dim=1, keepdim=True).values
        threshold = torch.maximum(low + 1.1, low.new_full((), -8.1)).clamp_max(-3.8)
        activity = ((level - threshold) / (-1.7 - threshold)).clamp(0, 1)
        activity = _smooth(activity, 2)

        n = mel.shape[1]
        t = torch.arange(n, device=mel.device, dtype=mel.dtype)[None, :, None] + 0.5
        mass = activity + 0.025
        total = mass.sum(1, keepdim=True)
        cumulative = (mass.cumsum(1) - mass * 0.5) / total
        left_weight = torch.exp(-cumulative * 32.0) * mass
        right_weight = torch.exp((cumulative - 1.0) * 32.0) * mass
        start = (left_weight * t).sum(1, keepdim=True) / left_weight.sum(1, keepdim=True)
        end = (right_weight * t).sum(1, keepdim=True) / right_weight.sum(1, keepdim=True)
        start = (start - 8.0).clamp_min(0.0)
        end = (end + 8.0).clamp_max(float(n))
        linear = (t - start) / (end - start).clamp_min(20.0)
        coordinate = 0.68 * linear + 0.27 * cumulative + 0.05 * t / n
        coordinate = coordinate.squeeze(-1)

        weight = 0.12 + 0.88 * activity.sqrt()
        average = (weight * logmel).sum(1, keepdim=True) / weight.sum(1, keepdim=True)
        return logmel, average, activity, coordinate


def _temporal_weights(coordinate, bins, width):
    centers = (
        torch.arange(bins, device=coordinate.device, dtype=coordinate.dtype) + 0.5
    ) / bins
    distance = (coordinate[:, None, :] - centers[None, :, None]) * bins
    return torch.exp(-0.5 * (distance / width).square())


class _Codebook:
    def __init__(self, config, device):
        self.kind = config[0]
        self.device = device
        if self.kind == "patch":
            (
                _,
                self.height,
                self.width,
                self.step_t,
                self.step_f,
                self.freq_bins,
                self.time_bins,
                self.codes,
                self.pca_dim,
                self.cmn,
                self.temperature,
            ) = config
            frequency_positions = torch.arange(
                0, 65 - self.width, 3, device=device, dtype=torch.float32
            )
            frequency_positions = (frequency_positions + self.width * 0.5) / 64.0
            centers = torch.linspace(
                self.width * 0.5 / 64.0,
                1.0 - self.width * 0.5 / 64.0,
                self.freq_bins,
                device=device,
            )
            spacing = (1.0 - self.width / 64.0) / max(1, self.freq_bins - 1)
            d = (centers[:, None] - frequency_positions[None]) / spacing
            f = torch.exp(-0.5 * (d / 0.73).square())
            self.frequency_pool = (f / f.sum(1, keepdim=True)).contiguous()
        else:
            (
                _,
                self.offsets,
                self.freq_reduce,
                self.time_bins,
                self.codes,
                self.pca_dim,
                self.cmn,
                self.temperature,
            ) = config
            self.freq_bins = 1
        self.dimension = self.codes * self.time_bins * self.freq_bins

    def _input(self, acoustic):
        x, mean, activity, coordinate = acoustic
        x = x - self.cmn * mean
        if self.kind == "patch":
            if self.step_t == 2:
                x = _smooth(x, 1)
            if self.step_f == 2:
                x = 0.5 * (x + torch.cat((x[:, :, 1:], x[:, :, -1:]), dim=2))
            left = self.height // 2
            right = self.height - left - 1
            x = torch.cat(
                (
                    x[:, :1].expand(-1, left, -1),
                    x,
                    x[:, -1:].expand(-1, right, -1),
                ),
                dim=1,
            )
            x = x.unfold(1, self.height, 2).unfold(2, self.width, 3)
            x = x[..., ::self.step_t, ::self.step_f]
            x = x.flatten(3)
            x = x - x.mean(-1, keepdim=True)
            contrast = x.square().mean(-1, keepdim=True)
            x = x / (contrast + 0.45).sqrt()
            confidence = (contrast / (contrast + 0.75)).sqrt()
            confidence = confidence * (0.22 + 0.78 * activity[:, ::2, None].sqrt())
            return x, confidence, coordinate[:, ::2]

        if self.freq_reduce == 2:
            x = x.reshape(len(x), x.shape[1], 32, 2).mean(-1)
            x = _smooth(x, 1)
        x = x - 0.72 * x.mean(-1, keepdim=True)
        n = x.shape[1]
        center = torch.arange(0, n, 2, device=x.device)
        offsets = torch.tensor(self.offsets, device=x.device)
        index = (center[:, None] + offsets[None]).clamp(0, n - 1)
        z = x.index_select(1, index.flatten()).reshape(len(x), len(center), 1, -1)
        contrast = z.square().mean(-1, keepdim=True)
        z = z / (contrast + 0.6).sqrt()
        confidence = (0.12 + 0.88 * activity[:, ::2, None].sqrt())
        return z, confidence, coordinate[:, ::2]

    def _project(self, x):
        z = (x - self.mean) @ self.projection
        return _unit(z)

    def learn(self, acoustics, training, rng):
        samples = []
        for i in range(0, len(training), 64):
            a = acoustics.waveform(training[i:i + 64])
            x, confidence, _ = self._input(acoustics.analyse(a))
            x = x.reshape(-1, x.shape[-1])
            confidence = confidence.reshape(-1)
            count = min(len(x), 6200 if self.kind == "patch" else 2800)
            index = torch.randperm(len(x), device=x.device)[:count]
            index = index[confidence[index] > 0.19]
            if len(index):
                samples.append(x[index])
        if not samples:
            a = acoustics.waveform(training[:32])
            x, _, _ = self._input(acoustics.analyse(a))
            samples = [x.reshape(-1, x.shape[-1])]
        x = torch.cat(samples, dim=0)
        del samples
        if len(x) > 240000:
            x = x[torch.randperm(len(x), device=x.device)[:240000]]
        self.mean, self.projection = _pca(
            x,
            self.pca_dim,
            0.36 if self.kind == "patch" else 0.32,
            0.055,
        )
        z = self._project(x)
        del x
        ids = rng.choice(len(z), self.codes, replace=len(z) < self.codes)
        centers = z[torch.as_tensor(ids, device=z.device)].clone()
        use_half = z.is_cuda
        zh = z.half() if use_half else z
        for iteration in range(25):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(self.codes, device=z.device)
            centers_t = (centers.half() if use_half else centers).T.contiguous()
            for i in range(0, len(z), 16384):
                part = zh[i:i + 16384]
                scores = part @ centers_t
                best = scores.argmax(1)
                membership = torch.zeros_like(scores)
                membership.scatter_(1, best[:, None], 1.0)
                sums.add_((membership.T @ part).float())
                counts.add_(membership.sum(0, dtype=torch.float32))
            empty = counts < 1
            replacement = z[torch.randint(len(z), (self.codes,), device=z.device)]
            centers = _unit(torch.where(empty[:, None], replacement, sums))
        self.centers = (centers.half() if use_half else centers).T.contiguous()

    def encode(self, acoustic):
        x, confidence, coordinate = self._input(acoustic)
        b, t, f, d = x.shape
        z = self._project(x.reshape(-1, d))
        scores = z.to(self.centers.dtype) @ self.centers
        scores = scores.float().mul_(self.temperature)
        assignment = scores.softmax(-1).reshape(b, t, f, self.codes)
        assignment.mul_(confidence)
        if self.kind == "patch":
            assignment = assignment.reshape(b * t, f, self.codes)
            assignment = self.frequency_pool @ assignment
            assignment = assignment.reshape(b, t, self.freq_bins * self.codes)
        else:
            assignment = assignment.reshape(b, t, self.codes)
        temporal = _temporal_weights(
            coordinate,
            self.time_bins,
            0.70 if self.kind == "patch" else 0.76,
        )
        pooled = temporal @ assignment
        pooled = pooled.reshape(b, self.time_bins, self.freq_bins, self.codes)
        pooled = pooled.clamp_min_(0).sqrt_()
        norm = pooled.square().sum(-1, keepdim=True)
        reference = norm.mean((1, 2), keepdim=True)
        pooled = pooled / (norm + 0.15 * reference + 1e-7).sqrt()
        return _unit(pooled.flatten(1))


class _Fisher:
    def __init__(self, acoustics):
        self.dct = acoustics.dct[:, :28].contiguous()
        self.components = 64
        self.pca_dim = 32
        self.time_bins = 6
        self.dimension = self.components * self.pca_dim * 2 * self.time_bins

    def _input(self, acoustic):
        x, mean, activity, coordinate = acoustic
        c = (x - mean) @ self.dct
        c = c.clone()
        c[:, :, 0] *= 0.45
        delta = _delta(c)
        acceleration = _delta(delta)
        context = _smooth(c, 2) - _smooth(c, 8)
        return torch.cat((c, delta, acceleration, context), dim=-1)

    def _project(self, x):
        return ((x - self.mean) / self.std) @ self.projection

    def _posterior(self, z):
        precision = self.var.reciprocal()
        linear = self.mu * precision
        offset = self.pi.log() - 0.5 * (
            self.mu.square() * precision + self.var.log()
        ).sum(1)
        score = z @ linear.T - 0.5 * (z.square() @ precision.T)
        return (score + offset).softmax(-1)

    def learn(self, acoustics, training, rng):
        samples = []
        for i in range(0, len(training), 128):
            a = acoustics.waveform(training[i:i + 128])
            acoustic = acoustics.analyse(a)
            x = self._input(acoustic)
            samples.append(x.flatten(0, 1))
        x = torch.cat(samples)
        del samples
        self.mean = x.mean(0)
        self.std = x.std(0, unbiased=False).clamp_min(1e-4)
        x = (x - self.mean) / self.std
        _, self.projection = _pca(x, self.pca_dim, 0.5, 0.005)
        z = x @ self.projection
        del x
        z = z.clamp(-8.0, 8.0)
        ids = rng.choice(
            len(z), self.components, replace=len(z) < self.components
        )
        self.mu = z[torch.as_tensor(ids, device=z.device)].clone()
        self.var = torch.ones_like(self.mu)
        self.pi = z.new_full((self.components,), 1.0 / self.components)
        squared = z.square()
        for _ in range(32):
            p = self._posterior(z)
            count = p.sum(0).clamp_min(0.01)
            self.pi = count / count.sum()
            self.mu = (p.T @ z) / count[:, None]
            self.var = (
                (p.T @ squared) / count[:, None] - self.mu.square()
            ).clamp_min(0.035)

    def encode(self, acoustic):
        x = self._input(acoustic)
        z = self._project(x).clamp(-8.0, 8.0)
        p = self._posterior(z)
        activity = acoustic[2]
        weights = _temporal_weights(acoustic[3], self.time_bins, 0.82)
        weights = weights * (0.18 + 0.82 * activity.transpose(1, 2).sqrt())
        p = weights[:, :, :, None] * p[:, None]
        p = p.transpose(2, 3).reshape(len(z), -1, z.shape[1])
        n = p.sum(-1).reshape(len(z), self.time_bins, self.components, 1)
        s = (p @ z).reshape(len(z), self.time_bins, self.components, self.pca_dim)
        q = (p @ z.square()).reshape_as(s)
        first = (s - n * self.mu) / (self.var * self.pi[:, None]).sqrt()
        second = (
            (q - 2.0 * s * self.mu + n * self.mu.square()) / self.var - n
        ) / (2.0 * self.pi[:, None]).sqrt()
        v = _power(torch.cat((first, second), dim=-1), 0.45)
        v = v.flatten(2)
        norm = v.square().sum(-1, keepdim=True)
        v = v / (norm + 0.08 * norm.mean(1, keepdim=True) + 1e-7).sqrt()
        return _unit(v.flatten(1))


class Classifier:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.block = 4096 if self.device == "cuda" else 1024
        self.query_batch = 32
        self.augmentations = ((1.0, 0.50), (0.94, 0.25), (1.06, 0.25))

    def _models(self):
        specifications = [
            ("patch", 24, 24, 2, 2, 7, 8, 640, 72, 0.50, 24.0),
            ("patch", 12, 12, 1, 1, 8, 8, 512, 64, 0.25, 23.0),
            ("patch", 16, 36, 1, 2, 5, 8, 768, 80, 0.78, 26.0),
            ("context", (-3, -1, 0, 1, 3), 1, 7, 3072, 80, 0.72, 29.0),
            (
                "context",
                (-14, -10, -7, -4, -2, 0, 2, 4, 7, 10, 14),
                2,
                7,
                3072,
                96,
                0.90,
                32.0,
            ),
        ]
        return [_Codebook(spec, self.device) for spec in specifications] + [
            _Fisher(self.acoustics)
        ]

    def _encode_training(self, model, x):
        a = self.acoustics.waveform(x)
        result = None
        for speed, weight in self.augmentations:
            features = model.encode(self.acoustics.analyse(a, speed))
            if result is None:
                result = features.mul_(weight)
            else:
                result.add_(features, alpha=weight)
        return _unit(result)

    def _encode_queries(self, x):
        a = self.acoustics.waveform(x)
        result = [None] * len(self.models)
        for speed, weight in self.augmentations:
            acoustic = self.acoustics.analyse(a, speed)
            for j, model in enumerate(self.models):
                features = model.encode(acoustic)
                if result[j] is None:
                    result[j] = features.mul_(weight)
                else:
                    result[j].add_(features, alpha=weight)
        for j in range(len(result)):
            result[j] = _unit(_unit(result[j]) - self.means[j]).to(self.storage_dtype)
        return result

    def _build_view(self, model, x):
        blocks = []
        mean = torch.zeros(model.dimension, device=self.device)
        batch = 96 if self.device == "cuda" else 16
        for start, end in self.ranges:
            block = torch.empty(
                (end - start, model.dimension),
                dtype=self.storage_dtype,
                device=self.device,
            )
            for i in range(start, end, batch):
                stop = min(i + batch, end)
                features = self._encode_training(model, x[i:stop])
                mean.add_(features.sum(0))
                block[i - start:stop - start].copy_(features)
            blocks.append(block)
        mean.div_(len(x))
        for block in blocks:
            for j in range(0, len(block), 512):
                part = block[j:j + 512]
                part.copy_(_unit(part.float() - mean))
        return blocks, mean

    def _accumulate_kernel(self, gram, blocks, weight):
        for j, (start, end) in enumerate(self.ranges):
            right = blocks[j].T
            for i in range(j, len(blocks)):
                row_start, row_end = self.ranges[i]
                sim = (blocks[i] @ right).float()
                sim.clamp_(-1.0, 1.0)
                target = gram[j][row_start - start:row_end - start]
                target.add_(sim, alpha=0.80 * weight)
                target.addcmul_(sim, sim, value=0.20 * weight)

    def _compress(self, blocks):
        packed = []
        for i in range(len(blocks)):
            block = blocks[i]
            scale = block.abs().amax(1, keepdim=True).float().clamp_min_(1e-8)
            scale.div_(127.0)
            q = torch.empty_like(block, dtype=torch.int8)
            for j in range(0, len(block), 512):
                part = block[j:j + 512].float()
                part.div_(scale[j:j + 512]).round_().clamp_(-127, 127)
                q[j:j + 512].copy_(part)
            packed.append((q, scale))
            blocks[i] = None
            del block
        return packed

    def _expand(self, packed):
        expanded = []
        for i in range(len(packed)):
            q, scale = packed[i]
            block = torch.empty(q.shape, dtype=self.storage_dtype, device=self.device)
            for j in range(0, len(q), 512):
                part = q[j:j + 512].float() * scale[j:j + 512]
                block[j:j + 512].copy_(part)
            expanded.append(block)
            packed[i] = None
            del q, scale
        return expanded

    def _solve(self, gram, target, ridge):
        for j, (start, end) in enumerate(self.ranges):
            width = end - start
            column = gram[j]
            for i in range(0, len(column), self.block):
                part = column[i:i + self.block]
                part.mul_(0.75 + 0.25 * part)
            column[:width].diagonal().fill_(1.0 + ridge)

        for j, (start, end) in enumerate(self.ranges):
            width = end - start
            column = gram[j]
            diagonal = column[:width]
            factor = torch.linalg.cholesky(diagonal)
            diagonal.copy_(factor)
            solved = torch.linalg.solve_triangular(
                factor, target[start:end], upper=False
            )
            target[start:end].copy_(solved)
            if end == len(target):
                continue
            below = column[width:]
            for offset in range(0, len(below), self.block):
                part = below[offset:offset + self.block]
                part.copy_(
                    torch.linalg.solve_triangular(
                        factor, part.T, upper=False
                    ).T
                )
            target[end:].addmm_(below, solved, alpha=-1.0)
            for k in range(j + 1, len(self.ranges)):
                a, b = self.ranges[k]
                left = column[a - start:]
                right = column[a - start:b - start]
                gram[k].addmm_(left, right.T, alpha=-1.0)

        for j in range(len(self.ranges) - 1, -1, -1):
            start, end = self.ranges[j]
            width = end - start
            column = gram[j]
            rhs = target[start:end]
            if end < len(target):
                rhs.addmm_(column[width:].T, target[end:], alpha=-1.0)
            rhs.copy_(
                torch.linalg.solve_triangular(
                    column[:width].T, rhs, upper=True
                )
            )
            gram[j] = None
        return target

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        if self.device == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.set_float32_matmul_precision("highest")
        rng = np.random.default_rng(seed)
        self.storage_dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.acoustics = _Acoustics(self.device)
        self.models = self._models()
        self.weights = (0.205, 0.175, 0.175, 0.145, 0.165, 0.135)
        self.means = []
        self.references = []
        n = len(y_train)
        self.ranges = [
            (i, min(i + self.block, n)) for i in range(0, n, self.block)
        ]
        training_indices = rng.choice(n, size=min(4096, n), replace=False)
        training = X_train[training_indices]
        for model in self.models:
            model.learn(self.acoustics, training, rng)
        del training
        if self.device == "cuda":
            torch.cuda.empty_cache()

        gram = [
            torch.zeros(
                (n - start, end - start),
                dtype=torch.float32,
                device=self.device,
            )
            for start, end in self.ranges
        ]
        packed = []
        for model, weight in zip(self.models, self.weights):
            blocks, mean = self._build_view(model, X_train)
            self.means.append(mean)
            self._accumulate_kernel(gram, blocks, weight)
            packed.append(self._compress(blocks))
            del blocks
            if self.device == "cuda":
                torch.cuda.empty_cache()

        labels = torch.as_tensor(
            np.ascontiguousarray(y_train), device=self.device, dtype=torch.long
        )
        self.n_classes = int(np.max(y_train)) + 1
        target = torch.zeros((n, self.n_classes), device=self.device)
        target.scatter_(1, labels[:, None], 1.0)
        self.prior = target.mean(0)
        target.sub_(self.prior)
        self.coef = self._solve(gram, target, 0.055)
        del gram
        if self.device == "cuda":
            torch.cuda.empty_cache()

        for view in packed:
            self.references.append(self._expand(view))
        del packed
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        predictions = []
        for start in range(0, n, self.query_batch):
            stop = min(start + self.query_batch, n)
            count = stop - start
            x = X[start:stop]
            if count != self.query_batch:
                if isinstance(x, np.ndarray):
                    padded = np.zeros((self.query_batch, 16000), dtype=x.dtype)
                    padded[:count] = x
                else:
                    padded = torch.zeros(
                        (self.query_batch, 16000), dtype=x.dtype, device=x.device
                    )
                    padded[:count].copy_(x)
                x = padded
            queries = self._encode_queries(x)
            scores = self.prior[None].expand(self.query_batch, -1).clone()
            for j, (a, b) in enumerate(self.ranges):
                kernel = torch.zeros(
                    (self.query_batch, b - a),
                    device=self.device,
                    dtype=torch.float32,
                )
                for q, reference, weight in zip(
                    queries, self.references, self.weights
                ):
                    sim = (q @ reference[j].T).float().clamp_(-1.0, 1.0)
                    kernel.add_(sim, alpha=0.80 * weight)
                    kernel.addcmul_(sim, sim, value=0.20 * weight)
                kernel.mul_(0.75 + 0.25 * kernel)
                scores.addmm_(kernel, self.coef[a:b])
            predictions.append(scores[:count].argmax(1))
        return torch.cat(predictions).cpu().numpy()
