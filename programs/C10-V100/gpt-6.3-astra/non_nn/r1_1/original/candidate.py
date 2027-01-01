import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.models = []
        self.references = []

    @staticmethod
    def _unit(x, eps=1e-8):
        return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True).clamp_min_(eps))

    @staticmethod
    def _power(x):
        return x * torch.rsqrt(x.abs() + 1e-6)

    def _rand(self, n, count):
        return torch.randint(n, (count,), generator=self.generator, device=self.device)

    def _sample_images(self, x, count):
        indices = self.rng.choice(len(x), min(len(x), count), replace=False)
        return self._images(x[indices])

    def _images(self, x):
        return torch.as_tensor(
            np.ascontiguousarray(x), device=self.device, dtype=torch.float32
        ).mul_(1.0 / 255.0)

    def _matmul(self, x, y):
        if self.device.type == "cuda":
            return torch.mm(x.to(torch.float16), y.to(torch.float16)).float()
        return torch.mm(x, y)

    def _pca(self, x, dims, exponent, regularization):
        x = x.float()
        mean = x.mean(0)
        x = x - mean
        covariance = x.T @ x
        covariance.div_(max(1, x.shape[0] - 1))
        values, vectors = torch.linalg.eigh(covariance)
        dims = min(dims, values.numel())
        values = values[-dims:].flip(0).clamp_min_(0)
        vectors = vectors[:, -dims:].flip(1)
        floor = values.mean() * regularization + 1e-8
        projection = vectors * (values + floor).pow(-exponent)
        return mean, projection.contiguous()

    @staticmethod
    def _project(x, pca):
        mean, projection = pca
        return (x - mean) @ projection

    def _kmeans(self, x, k, iterations):
        x = self._unit(x.float()).contiguous()
        n, d = x.shape
        centers = x[self._rand(n, k)].clone()
        chunk = 16384

        for iteration in range(iterations):
            sums = torch.zeros((k, d), device=self.device)
            counts = torch.zeros(k, device=self.device)
            ct = centers.T.contiguous().to(self.storage_dtype)
            for start in range(0, n, chunk):
                z = x[start:start + chunk]
                similarities = z.to(self.storage_dtype) @ ct
                assignments = similarities.argmax(1)
                sums.index_add_(0, assignments, z)
                counts.index_add_(
                    0, assignments, torch.ones_like(assignments, dtype=torch.float32)
                )
            empty = counts < 0.5
            centers = torch.where(
                empty[:, None], x[self._rand(n, k)], sums
            )
            centers = self._unit(centers)

        return centers.contiguous()

    def _dictionary(self, x, k, beta, iterations):
        centers = self._kmeans(x, k, iterations)
        gram = centers @ centers.T
        gram = ((gram - 1.0) * beta).exp_()
        eigenvalues, eigenvectors = torch.linalg.eigh(gram)
        transform = (
            eigenvectors * (eigenvalues.clamp_min(0) + 0.06).rsqrt()
        ) @ eigenvectors.T
        model = {
            "centers": centers.T.contiguous().to(self.storage_dtype),
            "transform": transform.contiguous().to(self.storage_dtype),
            "beta": beta,
        }
        subset = x[self._rand(len(x), min(65536, len(x)))]
        values = self._map(subset, model)
        model["mean"] = values.mean(0)
        return model

    def _map(self, x, model):
        shape = x.shape[:-1]
        z = x.reshape(-1, x.shape[-1]).to(self.storage_dtype)
        similarity = (z @ model["centers"]).float()
        similarity.sub_(1.0).mul_(model["beta"]).exp_()
        mapped = (
            similarity.to(self.storage_dtype) @ model["transform"]
        ).float()
        mapped = self._unit(mapped)
        return mapped.reshape(*shape, mapped.shape[-1])

    def _spatial_matrix(self, size, bins, sigma, global_bin=False):
        p = (torch.arange(size, device=self.device, dtype=torch.float32) + 0.5) / size
        c = (torch.arange(bins, device=self.device, dtype=torch.float32) + 0.5) / bins
        a = torch.exp(-0.5 * ((p[None, :] - c[:, None]) / sigma).square())
        a = a / a.sum(1, keepdim=True)
        mat = (a[:, None, :, None] * a[None, :, None, :]).reshape(
            bins * bins, size * size
        )
        if global_bin:
            mat = torch.cat(
                [mat, torch.full((1, size * size), 1.0 / (size * size),
                                 device=self.device)], 0
            )
        return mat.contiguous()

    def _resample_matrix(self, source, target, sigma):
        p = torch.arange(source, device=self.device, dtype=torch.float32)
        c = (torch.arange(target, device=self.device, dtype=torch.float32) + 0.5)
        c = c * (source / target) - 0.5
        a = torch.exp(-0.5 * ((p[None, :] - c[:, None]) / sigma).square())
        return (a / a.sum(1, keepdim=True)).contiguous()

    @staticmethod
    def _separable(x, matrix):
        x = torch.matmul(matrix, x.permute(0, 3, 1, 2))
        x = torch.matmul(x, matrix.T)
        return x.permute(0, 2, 3, 1).contiguous()

    def _reflect(self, x, border):
        indices = self.reflect_indices[(x.shape[1], border)]
        return x.index_select(1, indices).index_select(2, indices)

    def _patches(self, x, width):
        b, h, w, d = x.shape
        x = self._reflect(x, width // 2)
        x = x.unfold(1, width, 1).unfold(2, width, 1)
        return x.permute(0, 1, 2, 4, 5, 3).reshape(b, h, w, width * width, d)

    def _opponent(self, x):
        return (x - 0.5) @ self.color_matrix

    def _raw_descriptors(self, x):
        colors = self._opponent(x)
        p = self._patches(colors, 5)
        mean = p.mean(-2, keepdim=True)
        residual = p - mean
        energy = residual.square().mean((-2, -1), keepdim=True)
        residual = residual * torch.rsqrt(energy + 0.0015)
        dc = mean.squeeze(-2)
        image_mean = colors.mean((1, 2), keepdim=True)
        relative = dc - image_mean
        return torch.cat(
            (residual.flatten(-2), dc * 3.5, relative * 4.0), dim=-1
        )

    def _gradient_descriptors(self, x):
        colors = self._opponent(x)
        padded = self._reflect(colors, 1)
        dx = padded[:, 1:-1, 2:] - padded[:, 1:-1, :-2]
        dy = padded[:, 2:, 1:-1] - padded[:, :-2, 1:-1]
        strength = dx.square() + dy.square()
        channel = strength.argmax(-1, keepdim=True)
        gx = dx.gather(-1, channel)
        gy = dy.gather(-1, channel)
        direction = gx * self.cosines + gy * self.sines
        magnitude = (gx.square() + gy.square() + 1e-9).sqrt()
        oriented = (direction / magnitude - self.orientation_floor).clamp_min_(0)
        oriented = oriented / oriented.sum(-1, keepdim=True).clamp_min_(1e-6)
        oriented = oriented * magnitude
        unsigned = oriented[..., :8] + oriented[..., 8:]
        cells = torch.cat(
            [oriented, unsigned, magnitude, colors, colors.square()], -1
        )
        cells = self._separable(cells, self.cell_matrix)
        hist = cells[..., :24].clamp_min(0).add_(1e-5).sqrt_()
        energy = cells[..., 24:25]
        color = cells[..., 25:28]
        deviation = (
            cells[..., 28:31] - color.square()
        ).clamp_min_(0).add_(1e-5).sqrt_()

        h = self._patches(hist, 3).flatten(-2)
        h = self._unit(h, 0.025).clamp_max_(0.25)
        h = self._unit(h)
        c = self._patches(color, 3)
        cm = c.mean(-2, keepdim=True)
        contrast = c - cm
        contrast = contrast * torch.rsqrt(
            contrast.square().mean((-2, -1), keepdim=True) + 0.003
        )
        e = self._patches(energy, 3).flatten(-2)
        e = self._unit(e, 0.005)
        return torch.cat(
            [
                h,
                contrast.flatten(-2) * 0.065,
                cm.squeeze(-2) * 0.65,
                deviation * 0.8,
                e * 0.20,
            ], -1
        )

    def _local(self, x, kind):
        if kind == 0:
            return self._raw_descriptors(x)
        return self._gradient_descriptors(x)

    def _low_map(self, x, model):
        descriptors = self._local(x, model["kind"])
        whitened = self._unit(self._project(descriptors, model["local_pca"]))
        values = self._map(whitened, model["low_dictionary"])
        if model["kind"] == 0:
            values = self._separable(values, self.cell_matrix)
        else:
            values = self._separable(values, self.hog_smoothing)
        return values

    def _neighborhoods(self, low, model):
        compact = self._project(low, model["compact_pca"])
        compact = self._unit(compact, 0.02)
        blocks = self._patches(compact, 3)
        blocks = blocks * self.neighborhood_weights
        return blocks.flatten(-2)

    def _high_input(self, low, model):
        blocks = self._neighborhoods(low, model)
        return self._unit(self._project(blocks, model["block_pca"]))

    def _gmm(self, x, k, iterations=20):
        x = x.float().contiguous()
        n, d = x.shape
        centered = x - x.mean(0)
        scale = centered.square().mean(0).clamp_min(1e-6).sqrt()
        center = x.mean(0)
        z = centered / scale
        initial = self._kmeans(z, k, 10)
        assignment = (self._unit(z) @ initial.T).argmax(1)
        counts = torch.bincount(assignment, minlength=k).float().clamp_min_(1)
        means = torch.zeros((k, d), device=self.device)
        means.index_add_(0, assignment, z)
        means = means / counts[:, None]
        variances = torch.ones_like(means)
        weights = counts / counts.sum()
        z2 = z.square()

        for iteration in range(iterations):
            inverse = variances.reciprocal()
            bias = (
                weights.clamp_min(1e-8).log()
                - 0.5 * (variances.log() + means.square() * inverse).sum(1)
            )
            q = z @ (means * inverse).T
            q.addmm_(z2, inverse.T, alpha=-0.5)
            q.add_(bias)
            q = torch.softmax(q, dim=1)
            counts = q.sum(0).clamp_min_(1e-4)
            means = (q.T @ z) / counts[:, None]
            second = (q.T @ z2) / counts[:, None]
            variances = (second - means.square()).clamp_min_(0.12)
            weights = (counts + 1.0) / (n + k)

        inverse = variances.reciprocal()
        bias = weights.log() - 0.5 * (
            variances.log() + means.square() * inverse
        ).sum(1)
        return {
            "center": center,
            "scale": scale,
            "means": means,
            "inverse": inverse,
            "linear": (means * inverse).T.contiguous(),
            "quadratic": (-0.5 * inverse).T.contiguous(),
            "bias": bias,
            "first_scale": inverse.sqrt() / weights.sqrt()[:, None],
            "second_scale": inverse / (2.0 * weights).sqrt()[:, None],
            "variances": variances,
        }

    def _fisher(self, high, model):
        g = model["gmm"]
        b = high.shape[0]
        z = self._project(high, model["fisher_pca"])
        z = (z - g["center"]) / g["scale"]
        z = z.reshape(b, -1, z.shape[-1])
        z2 = z.square()
        logp = z @ g["linear"] + z2 @ g["quadratic"] + g["bias"]
        q = torch.softmax(logp, dim=-1)
        regions = self.fisher_pool
        weighted = q[:, None, :, :] * regions[None, :, :, None]
        weighted = weighted.permute(0, 1, 3, 2)
        mass = weighted.sum(-1, keepdim=True)
        moments = torch.matmul(weighted, torch.cat([z, z2], dim=-1)[:, None])
        first, second = moments.chunk(2, dim=-1)
        means = g["means"]
        centered_first = first - mass * means
        centered_second = (
            second
            - 2.0 * first * means
            + mass * (means.square() - g["variances"])
        )
        fv = torch.cat(
            [centered_first * g["first_scale"],
             centered_second * g["second_scale"]], dim=-1
        )
        fv = self._power(fv)
        fv = self._unit(fv.flatten(-2))
        fv[:, -1].mul_(1.15)
        return self._unit(fv.flatten(1))

    def _pool(self, values, dictionary, matrix):
        b = values.shape[0]
        pooled = torch.matmul(matrix, values.flatten(1, 2))
        pooled = pooled - dictionary["mean"] * 0.85
        pooled = self._power(pooled)
        pooled = self._unit(pooled)
        return self._unit(pooled.reshape(b, -1))

    def _encode(self, images, model):
        low = self._low_map(images, model)
        low_features = self._pool(
            low, model["low_dictionary"], self.low_pool
        )
        high_input = self._high_input(low, model)
        high_map = self._map(high_input, model["high_dictionary"])
        high_features = self._pool(
            high_map, model["high_dictionary"], self.high_pool
        )
        fisher_features = self._fisher(high_input, model)
        return low_features, high_features, fisher_features

    def _collect(self, images, function, samples_per_image, batch=32):
        output = []
        for start in range(0, len(images), batch):
            x = images[start:start + batch]
            features = function(x)
            features = features.flatten(1, 2)
            positions = self._rand(
                features.shape[1], len(x) * samples_per_image
            ).reshape(len(x), samples_per_image)
            row = torch.arange(len(x), device=self.device)[:, None]
            output.append(features[row, positions].flatten(0, 1))
        return torch.cat(output, 0)

    def _learn_model(self, x, kind):
        model = {"kind": kind}
        sample = self._sample_images(x, 2048)
        descriptors = self._collect(
            sample, lambda v: self._local(v, kind), 64
        )
        dims = 64 if kind == 0 else 96
        model["local_pca"] = self._pca(
            descriptors, dims, 0.45 if kind == 0 else 0.30, 0.10
        )
        normalized = self._unit(
            self._project(descriptors, model["local_pca"])
        )
        del descriptors
        model["low_dictionary"] = self._dictionary(
            normalized, 512, 4.8 if kind == 0 else 5.5, 22
        )
        del normalized

        low_sample = self._collect(
            sample, lambda v: self._low_map(v, model), 48
        )
        model["compact_pca"] = self._pca(low_sample, 80, 0.16, 0.12)
        del low_sample

        blocks = self._collect(
            sample,
            lambda v: self._neighborhoods(self._low_map(v, model), model),
            48,
        )
        model["block_pca"] = self._pca(blocks, 192, 0.24, 0.08)
        high = self._unit(self._project(blocks, model["block_pca"]))
        del blocks
        model["high_dictionary"] = self._dictionary(
            high, 1024, 6.0, 24
        )
        model["fisher_pca"] = self._pca(high, 32, 0.0, 0.1)
        fisher_data = self._project(high, model["fisher_pca"])
        model["gmm"] = self._gmm(fisher_data, 32)
        return model

    def _initialize_geometry(self):
        device = self.device
        self.color_matrix = torch.tensor(
            [
                [0.57735027, 0.70710678, 0.40824829],
                [0.57735027, -0.70710678, 0.40824829],
                [0.57735027, 0.0, -0.81649658],
            ],
            device=device, dtype=torch.float32
        )
        self.reflect_indices = {}
        for size in (16, 32):
            for border in (1, 2, 3, 4):
                idx = torch.arange(-border, size + border, device=device)
                idx = torch.where(idx < 0, -idx, idx)
                idx = torch.where(idx >= size, 2 * size - 2 - idx, idx)
                self.reflect_indices[(size, border)] = idx.long()

        angles = torch.arange(16, device=device) * (math.pi / 8.0)
        self.cosines = angles.cos()
        self.sines = angles.sin()
        self.orientation_floor = math.cos(math.pi / 8.0)
        self.cell_matrix = self._resample_matrix(32, 16, 1.15)
        self.hog_smoothing = self._resample_matrix(16, 16, 0.65)
        self.low_pool = self._spatial_matrix(16, 4, 0.165)
        self.high_pool = self._spatial_matrix(16, 4, 0.18)
        self.fisher_pool = self._spatial_matrix(16, 2, 0.255, True)
        self.neighborhood_weights = torch.tensor(
            [0.72, 0.85, 0.72, 0.85, 1.0, 0.85, 0.72, 0.85, 0.72],
            device=device, dtype=torch.float32
        ).reshape(1, 1, 1, 9, 1)

        offsets = [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2),
                   (-1, -1), (-1, 1), (1, -1), (1, 1)]
        base = torch.arange(32, device=device)
        indices = []
        for dy, dx in offsets:
            iy = base + dy
            ix = base + dx
            iy = torch.where(iy < 0, -iy, iy)
            ix = torch.where(ix < 0, -ix, ix)
            iy = torch.where(iy >= 32, 62 - iy, iy)
            ix = torch.where(ix >= 32, 62 - ix, ix)
            indices.append((iy[:, None] * 32 + ix[None, :]).flatten())
        self.test_indices = torch.stack(indices)
        self.test_weights = torch.tensor(
            [0.36, 0.07, 0.07, 0.07, 0.07, 0.09, 0.09, 0.09, 0.09],
            device=device, dtype=torch.float32
        )
        self.test_weights.div_(self.test_weights.sum())

    def _training_features(self, x, model):
        n = len(x)
        dimensions = (8192, 16384, 10240)
        buffers = [
            torch.empty((n, 2, d), dtype=self.storage_dtype, device="cpu")
            for d in dimensions
        ]
        batch = 48 if self.device.type == "cuda" else 8
        for start in range(0, n, batch):
            images = self._images(x[start:start + batch])
            count = len(images)
            images = torch.stack([images, images.flip(2)], dim=1).flatten(0, 1)
            encoded = self._encode(images, model)
            for buffer, values in zip(buffers, encoded):
                buffer[start:start + count].copy_(
                    values.reshape(count, 2, -1).to(self.storage_dtype)
                )
            del encoded, images
        return buffers

    @staticmethod
    def _kernel_transform(x, kind):
        if kind == 0:
            return x * (0.36 + x * (0.42 + 0.22 * x))
        if kind == 1:
            return x * (0.52 + x * (0.34 + 0.14 * x))
        return x * (0.73 + x * (0.22 + 0.05 * x))

    def _add_gram(self, gram, buffer, weight, kind):
        n = len(buffer)
        reference = buffer.reshape(2 * n, -1).to(self.device)
        batch = 512 if self.device.type == "cuda" else 128
        for start in range(0, n, batch):
            end = min(start + batch, n)
            query = reference[2 * start:2 * end]
            similarity = (query @ reference.T).float()
            similarity = self._kernel_transform(similarity, kind)
            similarity = similarity.reshape(end - start, 2, n, 2)
            averaged = similarity.sum((1, 3)).mul_(0.25 * weight)
            gram[start:end].add_(averaged)
            del similarity, averaged
        del reference

    def _solve(self, gram, targets):
        n = len(gram)
        block = 4096 if self.device.type == "cuda" else 1024
        rhs = targets.clone()
        for start in range(0, n, block):
            end = min(n, start + block)
            diagonal = gram[start:end, start:end]
            factor = torch.linalg.cholesky(diagonal)
            diagonal.copy_(factor)
            solved = torch.linalg.solve_triangular(
                factor, rhs[start:end], upper=False
            )
            rhs[start:end].copy_(solved)
            if end < n:
                below = gram[end:, start:end]
                cross = torch.linalg.solve_triangular(
                    factor, below.T, upper=False
                ).T.contiguous()
                below.copy_(cross)
                rhs[end:].addmm_(cross, solved, alpha=-1.0)
                for row in range(end, n, block):
                    stop = min(n, row + block)
                    gram[row:stop, end:stop].addmm_(
                        cross[row - end:stop - end],
                        cross[:stop - end].T,
                        alpha=-1.0
                    )
                del cross
            del factor, solved

        for start in reversed(range(0, n, block)):
            end = min(n, start + block)
            if end < n:
                rhs[start:end].addmm_(
                    gram[end:, start:end].T, rhs[end:], alpha=-1.0
                )
            solution = torch.linalg.solve_triangular(
                gram[start:end, start:end].T,
                rhs[start:end],
                upper=True
            )
            rhs[start:end].copy_(solution)
        return rhs

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.models = []
        self.references = []
        self._initialize_geometry()

        x = np.asarray(X_train, dtype=np.uint8)
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        self.n_train = n
        label_tensor = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        targets = torch.zeros(
            (n, len(self.classes)), dtype=torch.float32, device=self.device
        )
        targets.scatter_(1, label_tensor[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)

        self.group_weights = (
            (0.135, 0.245, 0.120),
            (0.125, 0.245, 0.130),
        )

        cpu_features = []
        for kind in (0, 1):
            model = self._learn_model(x, kind)
            self.models.append(model)
            buffers = self._training_features(x, model)
            cpu_features.append(buffers)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        for kind, buffers in enumerate(cpu_features):
            for group, buffer in enumerate(buffers):
                self._add_gram(
                    gram, buffer, self.group_weights[kind][group], group
                )
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

        gram.diagonal().add_(0.035)
        self.alpha = self._solve(gram, targets).contiguous()
        del gram, targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        for buffers in cpu_features:
            references = []
            for i in range(len(buffers)):
                reference = buffers[i].reshape(2 * n, -1).to(self.device)
                references.append(reference)
                buffers[i] = None
            self.references.append(references)
        return self

    def _test_views(self, x):
        views = x.reshape(1024, 3)[self.test_indices].reshape(-1, 32, 32, 3)
        return torch.stack([views, views.flip(2)], dim=1).flatten(0, 1)

    def _predict_one(self, image):
        views = self._test_views(image)
        total = torch.zeros(
            (len(views), self.n_train), device=self.device, dtype=torch.float32
        )
        for kind, model in enumerate(self.models):
            features = self._encode(views, model)
            for group, (values, reference) in enumerate(
                zip(features, self.references[kind])
            ):
                query = values.to(self.storage_dtype)
                similarity = (query @ reference.T).float()
                similarity = self._kernel_transform(similarity, group)
                similarity = similarity.reshape(len(views), self.n_train, 2)
                total.add_(
                    similarity.sum(-1),
                    alpha=0.5 * self.group_weights[kind][group]
                )
            del features
        scores = total @ self.alpha
        scores = scores.reshape(-1, 2, len(self.classes)).mean(1)
        return self.test_weights @ scores + self.prior

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X, dtype=np.uint8)
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        images = self._images(x)
        predictions = torch.empty(len(x), dtype=torch.long, device=self.device)
        for i in range(len(x)):
            predictions[i] = self._predict_one(images[i]).argmax()
        return self.classes[predictions.cpu().numpy()]
