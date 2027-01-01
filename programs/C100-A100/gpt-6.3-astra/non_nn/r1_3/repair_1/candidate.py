import math
import time
import numpy as np
import torch


def _unit(x, eps=1e-7):
    n = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32)
    n.clamp_min_(eps)
    if x.dtype == torch.float16:
        return (x.float() / n).to(x.dtype)
    return x / n


def _power(x):
    return x.sign() * x.abs().sqrt()


def _reflect(i, size):
    period = 2 * (size - 1)
    i = i.remainder(period)
    return torch.minimum(i, period - i)


def _patch_indices(size, width, device):
    p = torch.arange(size, device=device)
    d = torch.arange(width, device=device) - (width - 1) // 2
    q = _reflect(p[:, None] + d[None, :], size)
    return (q[:, None, :, None] * size + q[None, :, None, :]).reshape(
        size * size, width * width
    )


def _pool_matrix(size, output, sigma, device, dtype):
    p = torch.arange(size, dtype=torch.float32, device=device)
    q = torch.arange(output, dtype=torch.float32, device=device) + 0.5
    q = q * (size / output) - 0.5
    a = torch.exp(-0.5 * ((q[:, None] - p[None, :]) / sigma).square())
    a = a / a.sum(1, keepdim=True)
    return (a[:, None, :, None] * a[None, :, None, :]).reshape(
        output * output, size * size
    ).to(dtype)


def _sample_rows(x, count, generator):
    x = x.reshape(-1, x.shape[-1])
    if x.shape[0] <= count:
        return x.contiguous()
    idx = torch.randint(
        x.shape[0], (count,), device=x.device, generator=generator
    )
    return x.index_select(0, idx)


def _pca(x, dimension, exponent, regularization):
    x = x.float()
    mean = x.mean(0)
    x = x - mean
    covariance = (x.T @ x) / max(1, x.shape[0] - 1)
    values, vectors = torch.linalg.eigh(covariance)
    dimension = min(dimension, x.shape[1], max(1, x.shape[0] - 1))
    values = values[-dimension:].flip(0).clamp_min_(0)
    vectors = vectors[:, -dimension:].flip(1)
    floor = values.mean().clamp_min(1e-9) * regularization
    scale = (values + floor).pow(-0.5 * exponent)
    projection = vectors * scale[None, :]
    return mean, projection


def _mm_float(a, b):
    if a.is_cuda and a.dtype == torch.float16:
        return torch.mm(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


class _Fisher:
    def __init__(self, components, dimension, size, device, dtype):
        self.k = components
        self.d = dimension
        self.dtype = dtype
        self.pool = _pool_matrix(size, 2, size * 0.285, device, dtype)

    def _standardize(self, x):
        return _unit(x[..., :self.d]) * math.sqrt(self.d)

    def fit(self, samples, generator):
        x = self._standardize(samples.float())
        self.d = x.shape[1]
        self.k = min(self.k, max(1, x.shape[0] // 8))
        k = self.k
        perm = torch.randperm(x.shape[0], device=x.device, generator=generator)
        mu = x[perm[:k]].clone()
        for _ in range(8):
            similarities = x @ mu.T - 0.5 * mu.square().sum(1)
            labels = similarities.argmax(1)
            counts = torch.zeros(k, device=x.device)
            counts.scatter_add_(0, labels, torch.ones_like(labels, dtype=x.dtype))
            sums = torch.zeros_like(mu)
            sums.index_add_(0, labels, x)
            mu = torch.where(
                (counts > 0)[:, None],
                sums / counts.clamp_min(1)[:, None],
                mu,
            )

        var = torch.ones_like(mu)
        prior = torch.full((k,), 1.0 / k, device=x.device)
        x2 = x.square()
        for iteration in range(14):
            iv = var.reciprocal()
            bias = prior.log() - 0.5 * (mu.square() * iv + var.log()).sum(1)
            logits = x @ (mu * iv).T - 0.5 * (x2 @ iv.T) + bias
            temperature = 1.65 if iteration < 5 else 1.25
            q = torch.softmax(logits / temperature, dim=1)
            counts = q.sum(0).clamp_min_(1e-5)
            first = q.T @ x
            second = q.T @ x2
            mu = first / counts[:, None]
            var = (second / counts[:, None] - mu.square()).clamp_min_(0.08)
            var = 0.84 * var + 0.16
            prior = (counts + 2.0) / (counts.sum() + 2.0 * k)

        iv = var.reciprocal()
        self.mu = mu.to(self.dtype)
        self.ivsqrt = iv.sqrt().to(self.dtype)
        self.linear = (mu * iv).T.contiguous().to(self.dtype)
        self.quadratic = (-0.5 * iv).T.contiguous().to(self.dtype)
        self.bias = (
            prior.log() - 0.5 * (mu.square() * iv + var.log()).sum(1)
        ).to(self.dtype)
        self.scale = (prior * k).clamp_min(0.12).rsqrt().to(self.dtype)
        self.dimension = 5 * self.k * self.d
        return self

    def encode(self, z, batch, views):
        x = self._standardize(z)
        n = x.shape[1]
        logits = x @ self.linear + x.square() @ self.quadratic + self.bias
        q = torch.softmax(logits * 0.62, dim=-1)
        q = q.reshape(batch, views, n, self.k)
        x = x.reshape(batch, views * n, self.d)

        spatial = q.unsqueeze(1) * self.pool[None, :, None, :, None]
        spatial = spatial.reshape(batch, 4, views * n, self.k)
        spatial = spatial.transpose(-1, -2)
        counts = spatial.sum(-1, keepdim=True)
        first = spatial @ x[:, None, :, :]
        first = (first - counts * self.mu) * self.ivsqrt
        first = first * self.scale[:, None]
        first = first / math.sqrt(views)

        qg = q.reshape(batch, views * n, self.k).transpose(1, 2)
        gcounts = qg.sum(-1, keepdim=True, dtype=torch.float32)
        if x.is_cuda and x.dtype == torch.float16:
            gfirst = torch.bmm(qg, x, out_dtype=torch.float32)
            gsecond = torch.bmm(qg, x.square(), out_dtype=torch.float32)
        else:
            gfirst = qg.float() @ x.float()
            gsecond = qg.float() @ x.float().square()
        mu = self.mu.float()
        second = (
            gsecond - 2.0 * mu * gfirst + gcounts * mu.square()
        ) * self.ivsqrt.float().square() - gcounts
        second = second * self.scale.float()[:, None] / math.sqrt(
            2.0 * views * n
        )

        first = _power(first.float()).flatten(1)
        second = _power(second.float()).flatten(1)
        return torch.cat((_unit(first), 0.55 * _unit(second)), dim=1).to(self.dtype)


class _KernelStage:
    def __init__(
        self, size, patch, dimension, landmarks, output_dimension,
        beta, whitening, raw, device, dtype, generator,
    ):
        self.size = size
        self.patch = patch
        self.dimension = dimension
        self.landmark_count = landmarks
        self.output_dimension = output_dimension
        self.beta = beta
        self.whitening = whitening
        self.raw = raw
        self.device = device
        self.dtype = dtype
        self.generator = generator
        self.indices = _patch_indices(size, patch, device)
        self.pool = _pool_matrix(size, size // 2, 1.05, device, dtype)
        self.output_size = size // 2
        self.spatial_size = min(4, self.output_size)
        if self.output_size != self.spatial_size:
            self.spatial = _pool_matrix(
                self.output_size, self.spatial_size,
                0.52 * self.output_size / self.spatial_size,
                device, dtype,
            )
        else:
            self.spatial = None

    def patches(self, x, indices=None):
        b, n, c = x.shape
        idx = self.indices if indices is None else indices
        offsets = torch.arange(b, device=x.device).reshape(b, 1, 1) * n
        if idx.ndim == 2:
            idx = idx.unsqueeze(0)
        idx = (offsets + idx).reshape(-1)
        p = x.reshape(b * n, c).index_select(0, idx)
        p = p.reshape(b, -1, self.patch * self.patch, c)
        if self.raw:
            p = p - 0.91 * p.mean(-2, keepdim=True)
            p = p.flatten(-2)
            energy = torch.linalg.vector_norm(
                p, dim=-1, keepdim=True, dtype=torch.float32
            )
            p = p * (energy.square() + 0.0016 * p.shape[-1]).rsqrt().to(p.dtype)
        else:
            p = p.flatten(-2)
        return p

    def fit_projection(self, x):
        per_image = min(self.size * self.size, max(12, 65000 // len(x)))
        pieces = []
        for start in range(0, len(x), 64):
            block = x[start:start + 64]
            ids = torch.randint(
                self.size * self.size,
                (len(block), per_image),
                device=self.device, generator=self.generator,
            )
            idx = self.indices.index_select(0, ids.flatten()).reshape(
                len(block), per_image, -1
            )
            p = self.patches(block, idx)
            pieces.append(p.reshape(-1, p.shape[-1]))
        samples = torch.cat(pieces)
        del pieces
        mean, projection = _pca(
            samples, self.dimension, self.whitening,
            0.075 if self.raw else 0.16,
        )
        self.dimension = projection.shape[1]
        self.projection = projection.to(self.dtype)
        self.offset = (mean @ projection).to(self.dtype)
        z = _unit(samples @ self.projection - self.offset)
        del samples
        self.landmark_count = min(self.landmark_count, len(z))
        ids = torch.randperm(
            len(z), device=self.device, generator=self.generator
        )[:self.landmark_count]
        landmarks = z.index_select(0, ids)
        self.landmarks = landmarks.T.contiguous()
        self.feature_dimension = (
            self.spatial_size * self.spatial_size * self.landmark_count
        )
        return z

    def project(self, x):
        p = self.patches(x)
        return _unit(p @ self.projection - self.offset)

    def embed(self, z):
        similarities = z @ self.landmarks
        similarities.sub_(0.65).mul_(self.beta).exp_()
        responses = _unit(similarities)
        return self.pool @ responses

    def fit_compression(self, x):
        if self.output_dimension == 0:
            return None
        pieces = []
        count = min(self.output_size ** 2, max(8, 52000 // len(x)))
        for start in range(0, len(x), 32):
            block = x[start:start + 32]
            h = self.embed(self.project(block))
            ids = torch.randint(
                h.shape[1], (len(block), count),
                device=self.device, generator=self.generator,
            )
            samples = h.gather(1, ids[:, :, None].expand(-1, -1, h.shape[2]))
            pieces.append(samples.flatten(0, 1))
        samples = torch.cat(pieces)
        del pieces
        mean, projection = _pca(samples, self.output_dimension, 0.28, 0.12)
        self.compression = projection.to(self.dtype)
        self.compression_offset = (mean @ projection).to(self.dtype)
        del samples
        result = []
        for start in range(0, len(x), 32):
            block = x[start:start + 32]
            h = self.embed(self.project(block))
            result.append(self.compress(h))
        return torch.cat(result)

    def compress(self, h):
        return h @ self.compression - self.compression_offset

    def descriptor(self, h, batch, views):
        if self.spatial is not None:
            h = self.spatial @ h
        h = h.reshape(batch, views, h.shape[1], h.shape[2]).mean(1)
        h = h + 0.32 * h.mean(1, keepdim=True)
        return h.clamp_min_(0).sqrt_().flatten(1)


class _KernelModel:
    def __init__(self, config, generator, device, dtype):
        self.config = config
        self.generator = generator
        self.device = device
        self.dtype = dtype
        self.stages = []
        self.fishers = {}
        self._make_views()

    def _make_views(self):
        shifts = [
            (0, 0, 1.0),
            (-2, -2, 1.0),
            (-2, 2, 1.0),
            (2, -2, 1.0),
            (2, 2, 1.0),
            (0, 0, 0.875),
            (0, 0, 1.125),
        ]
        if self.config == 1:
            shifts = [
                (0, 0, 1.0),
                (-2, 0, 1.0),
                (2, 0, 1.0),
                (0, -2, 1.0),
                (0, 2, 1.0),
                (0, 0, 0.84),
                (0, 0, 1.10),
            ]
        if self.config == 2:
            shifts = [
                (0, 0, 1.0),
                (-1, -1, 1.0),
                (1, 1, 1.0),
                (-1, 1, 1.0),
                (1, -1, 1.0),
                (0, 0, 0.90),
                (0, 0, 1.16),
            ]

        def interpolation(shift, scale, flip):
            p = torch.arange(32, device=self.device, dtype=torch.float32)
            p = (p - 15.5) * scale + 15.5 + shift
            if flip:
                p = 31.0 - p
            lo = p.floor().long()
            fraction = p - lo
            m = torch.zeros(32, 32, device=self.device)
            m.scatter_add_(1, _reflect(lo, 32)[:, None], (1.0 - fraction)[:, None])
            m.scatter_add_(1, _reflect(lo + 1, 32)[:, None], fraction[:, None])
            return m

        left, right = [], []
        for dy, dx, scale in shifts:
            for flip in (False, True):
                left.append(interpolation(dy, scale, False))
                right.append(interpolation(dx, scale, flip).T)
        self.left = torch.stack(left).to(self.dtype)
        self.right = torch.stack(right).to(self.dtype)
        self.views = len(left)
        self.color_mean = torch.tensor(
            [0.49, 0.48, 0.45], device=self.device, dtype=self.dtype
        )

    def _input(self, images):
        x = images.to(self.dtype) / 255.0 - self.color_mean
        if self.config == 1:
            gray = x.mean(-1, keepdim=True)
            x = gray + 0.70 * (x - gray)
        elif self.config == 2:
            mean = x.mean((1, 2), keepdim=True)
            x = x - 0.55 * mean
        return x

    def augment(self, images):
        b = len(images)
        x = self._input(images).permute(0, 3, 1, 2)
        x = x.reshape(b * 3, 1, 32, 32)
        y = self.left @ x @ self.right
        return y.reshape(b, 3, self.views, 1024).permute(
            0, 2, 3, 1
        ).reshape(b * self.views, 1024, 3)

    def fit_dictionary(self, images):
        x = self._input(images).reshape(len(images), 1024, 3)
        if self.config == 0:
            specs = [
                (3, 27, 512, 96, 4.2, 0.88),
                (3, 240, 2048, 192, 7.5, 0.60),
                (3, 384, 4096, 256, 9.0, 0.52),
                (3, 448, 4096, 0, 9.0, 0.48),
            ]
        elif self.config == 1:
            specs = [
                (6, 96, 512, 96, 5.8, 0.82),
                (3, 256, 2048, 192, 8.0, 0.55),
                (2, 352, 4096, 256, 9.5, 0.55),
                (3, 448, 4096, 0, 9.0, 0.50),
            ]
        else:
            specs = [
                (4, 48, 512, 96, 5.1, 0.92),
                (2, 192, 2048, 192, 7.0, 0.68),
                (3, 384, 4096, 256, 8.5, 0.62),
                (2, 384, 4096, 0, 8.0, 0.54),
            ]

        self.dimensions = []
        self.group_weights = []
        for level, spec in enumerate(specs):
            patch, dimension, landmarks, output_dimension, beta, whitening = spec
            stage = _KernelStage(
                32 >> level, patch, dimension, landmarks, output_dimension,
                beta, whitening, level == 0,
                self.device, self.dtype, self.generator,
            )
            z = stage.fit_projection(x)
            self.stages.append(stage)
            if level == 2:
                self.cov_dimension = min(192, x.shape[-1])
                self.triangle = torch.triu_indices(
                    self.cov_dimension, self.cov_dimension, device=self.device
                )
                self.dimensions.append(self.triangle.shape[1])
                self.group_weights.append(0.105)
            if level in (1, 2):
                k, d = (64, 64) if level == 1 else (96, 80)
                fisher = _Fisher(
                    k, min(d, z.shape[-1]), stage.size, self.device, self.dtype
                )
                fisher.fit(z, self.generator)
                self.fishers[level] = fisher
                self.dimensions.append(fisher.dimension)
                self.group_weights.append(0.105 if level == 1 else 0.165)
            self.dimensions.append(stage.feature_dimension)
            self.group_weights.append((0.035, 0.125, 0.265, 0.200)[level])
            del z
            if output_dimension:
                x = stage.fit_compression(x)

        self.total_dimension = sum(self.dimensions)
        self.scales = [math.sqrt(w) for w in self.group_weights]

    def _covariance(self, x, batch):
        d = self.cov_dimension
        x = x[..., :d].reshape(batch, -1, d)
        x = x - x.mean(1, keepdim=True)
        x = _unit(x)
        cov = x.transpose(1, 2) @ x
        cov = cov[:, self.triangle[0], self.triangle[1]]
        return _power(cov.float()).to(self.dtype)

    def features(self, images):
        b = len(images)
        x = self.augment(images)
        result = []
        for level, stage in enumerate(self.stages):
            if level == 2:
                result.append(self._covariance(x, b))
            z = stage.project(x)
            if level in self.fishers:
                result.append(self.fishers[level].encode(z, b, self.views))
            h = stage.embed(z)
            result.append(stage.descriptor(h, b, self.views))
            if stage.output_dimension:
                x = stage.compress(h)
            del h, z
        return result

    def normalize(self, features):
        return torch.cat([
            (_unit(f.float() - m) * s).to(self.dtype)
            for f, m, s in zip(features, self.means, self.scales)
        ], dim=1)

    def train_ridge(self, images, targets, deadline):
        n = len(images)
        d = self.total_dimension
        bank = torch.empty((n, d), device=self.device, dtype=self.dtype)
        batch = 24 if self.device.type == "cuda" else 4
        sums = [
            torch.zeros(k, device=self.device, dtype=torch.float32)
            for k in self.dimensions
        ]

        for start in range(0, n, batch):
            block = images[start:start + batch]
            groups = self.features(block)
            offset = 0
            for j, group in enumerate(groups):
                end = offset + self.dimensions[j]
                bank[start:start + len(block), offset:end].copy_(group)
                sums[j].add_(group.sum(0, dtype=torch.float32))
                offset = end
            del groups, group
            if start % (batch * 64) == 0 and start > 0:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() > deadline:
                    return False

        self.means = [s / n for s in sums]
        for start in range(0, n, 128):
            block = bank[start:start + 128]
            offset = 0
            for dimension, mean, scale in zip(
                self.dimensions, self.means, self.scales
            ):
                end = offset + dimension
                z = block[:, offset:end].float() - mean
                block[:, offset:end].copy_(_unit(z) * scale)
                offset = end
            del z

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        gram = torch.empty(
            (n, n), device=self.device, dtype=torch.float32
        ).T
        row_batch = 1536
        ridge = (0.155, 0.17, 0.135)[self.config]
        info = torch.empty((), device=self.device, dtype=torch.int32)

        for attempt in range(3):
            for start in range(0, n, row_batch):
                end = min(n, start + row_batch)
                g = _mm_float(bank[start:end], bank.T)
                gram[:, start:end].copy_(g.T)
                del g

            gram.diagonal().add_(ridge * (2.0 ** attempt))
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            torch.linalg.cholesky_ex(
                gram, upper=False, check_errors=False, out=(gram, info)
            )
            status = info.item()
            if status == 0:
                break
            if status < 0:
                raise RuntimeError(
                    f"Invalid Cholesky argument {-status}"
                )
        else:
            raise RuntimeError(
                f"Ridge covariance factorization failed at minor {status}"
            )

        alpha = torch.linalg.solve_triangular(gram, targets, upper=False)
        alpha = torch.linalg.solve_triangular(gram.T, alpha, upper=True)
        del gram
        alpha = alpha.to(self.dtype)
        weights = []
        for start in range(0, d, 8192):
            block = bank[:, start:start + 8192]
            weights.append(_mm_float(block.T, alpha).to(self.dtype))
        self.weights = torch.cat(weights, dim=0)
        del bank, weights, alpha
        return True

    def predict_scores(self, images):
        features = self.normalize(self.features(images))
        return (features @ self.weights).float()


class Classifier:
    def __init__(self):
        self.models = []
        self.graph = None
        self.graph_input = None
        self.graph_output = None

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.models = []
        self.graph = None
        self.graph_input = None
        self.graph_output = None
        torch.set_num_threads(1)

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        labels = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, labels[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)

        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        durations = []
        deadline = started + 4090.0

        for config in range(3):
            now = time.monotonic()
            if durations and now + max(durations) * 1.18 + 25.0 > deadline:
                break
            model_start = now
            ids = torch.randperm(
                n, device=self.device, generator=generator
            )[:min(n, 2048)]
            model = _KernelModel(config, generator, self.device, self.dtype)
            model.fit_dictionary(images.index_select(0, ids))
            if self.device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            extraction_deadline = deadline - 150.0 if self.models else deadline
            complete = model.train_ridge(images, targets, extraction_deadline)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            if not complete:
                del model
                break
            self.models.append(model)
            durations.append(time.monotonic() - model_start)

        if not self.models:
            raise RuntimeError("Training time limit exceeded before ridge fitting")

        del images, targets, labels
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            self._prepare_graph()
        return self

    def _scores(self, images):
        scores = self.models[0].predict_scores(images)
        for model in self.models[1:]:
            scores.add_(model.predict_scores(images))
        return scores / len(self.models) + self.prior

    def _prepare_graph(self):
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self.graph_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.graph_output = self._scores(self.graph_input).argmax(1)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.graph is not None:
            result = torch.empty(len(X), device=self.device, dtype=torch.long)
            source = torch.as_tensor(
                np.ascontiguousarray(X), device=self.device, dtype=torch.uint8
            )
            for i in range(len(X)):
                self.graph_input.copy_(source[i:i + 1])
                self.graph.replay()
                result[i:i + 1].copy_(self.graph_output)
            return self.classes[result.cpu().numpy()]
        predictions = []
        for i in range(len(X)):
            image = torch.as_tensor(
                np.ascontiguousarray(X[i:i + 1]),
                device=self.device, dtype=torch.uint8,
            )
            predictions.append(self._scores(image).argmax(1))
        return self.classes[torch.cat(predictions).cpu().numpy()]
