import math
import time
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _reflect(x, size):
        x = x.remainder(2 * size - 2)
        return torch.minimum(x, 2 * size - 2 - x)

    def _indices(self, size, width):
        key = (size, width)
        if key not in self._index_cache:
            r = torch.arange(size, device=self.device)
            a = torch.arange(width, device=self.device) - width // 2
            y, x, dy, dx = torch.meshgrid(r, r, a, a, indexing="ij")
            self._index_cache[key] = (
                self._reflect(y + dy, size) * size
                + self._reflect(x + dx, size)
            ).reshape(-1)
        return self._index_cache[key]

    def _views(self, kind):
        if not self.cuda:
            shifts = [(0, 0)]
        elif kind == 0:
            shifts = [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)]
        elif kind == 1:
            shifts = [(0, 0), (2, 2), (-2, 2), (2, -2), (-2, -2)]
        elif kind == 2:
            shifts = [(0, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)]
        else:
            shifts = [(0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)]
        r = torch.arange(32, device=self.device)
        y, x = torch.meshgrid(r, r, indexing="ij")
        result = []
        for dy, dx in shifts:
            yy = self._reflect(y + dy, 32)
            xx = self._reflect(x + dx, 32)
            index = yy * 32 + xx
            result.extend((index, index.flip(1)))
        return torch.stack(result).reshape(-1)

    def _random(self, shape, scale=1.0):
        return (
            torch.randn(
                shape,
                generator=self.generator,
                device=self.device,
                dtype=torch.float32,
            )
            .mul_(scale)
            .to(self.dtype)
        )

    def _local_rgb(self, x, size, alpha, floor):
        x = x.reshape(-1, size * size, 3).float()
        x = x - alpha * x.mean(1, keepdim=True)
        x = x.reshape(len(x), -1)
        return x * torch.rsqrt(x.square().mean(1, keepdim=True) + floor)

    def _fit_patches(self, images, spec):
        size, alpha, floor, shrink, rank = spec
        n = len(images)
        count = min(196608 if self.cuda else 16384, n * 64)
        image_ids = torch.randint(
            n, (count,), generator=self.generator, device=self.device
        )
        positions = torch.randint(
            1024, (count,), generator=self.generator, device=self.device
        )
        indices = self._indices(32, size).reshape(1024, -1)
        indices = indices.index_select(0, positions) + image_ids[:, None] * 1024
        x = images.reshape(-1, 3).index_select(0, indices.reshape(-1))
        x = (x.float() - self.rgb_mean) / 64.0
        x = self._local_rgb(x, size, alpha, floor)
        mean = x.mean(0)
        x.sub_(mean)
        covariance = x.T @ x / len(x)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance.double())
        eigenvalues = eigenvalues.flip(0).float().clamp_min_(0)
        eigenvectors = eigenvectors.flip(1).float()
        rank = min(rank, len(eigenvalues))
        regularizer = shrink * eigenvalues.mean().clamp_min(1e-6)
        transform = eigenvectors[:, :rank] * torch.rsqrt(
            eigenvalues[:rank] + regularizer
        )
        variance = eigenvalues[:rank] / (eigenvalues[:rank] + regularizer)
        transform = transform / variance.mean().clamp_min(1e-5).sqrt()
        z = x @ transform
        z = z * torch.rsqrt(z.square().mean(1, keepdim=True) + 0.12)
        center = z.mean(0)
        z = z - center
        cov = z.T @ z / len(z)
        i, j = torch.triu_indices(rank, rank, device=self.device)
        scale = torch.where(i == j, 1.0, math.sqrt(2.0))
        return {
            "size": size,
            "alpha": alpha,
            "floor": floor,
            "rank": rank,
            "mean": mean.to(self.dtype),
            "transform": transform.to(self.dtype).contiguous(),
            "center": center.to(self.dtype),
            "cov": cov.reshape(-1).to(self.dtype),
            "triangle": i * rank + j,
            "scale": scale.to(self.dtype),
            "width": ((rank + len(i) + 15) // 16) * 16,
        }

    def _initial(self, images, model):
        p = model["patches"]
        b = len(images)
        views = model["views"]
        v = model["v"]
        x = images.reshape(b, 1024, 3).index_select(1, views)
        x = x.reshape(b * v, 1024, 3).to(self.dtype)
        x = (x - self.rgb_mean_half) * (1.0 / 64.0)
        size = p["size"]
        x = x.index_select(1, self._indices(32, size))
        x = x.reshape(-1, size * size, 3)
        x = x - p["alpha"] * x.mean(1, keepdim=True)
        x = x.reshape(len(x), -1)
        norm = torch.rsqrt(
            x.square().mean(1, keepdim=True, dtype=torch.float32) + p["floor"]
        ).to(self.dtype)
        x = (x * norm - p["mean"]) @ p["transform"]
        norm = torch.rsqrt(
            x.square().mean(1, keepdim=True, dtype=torch.float32) + 0.12
        ).to(self.dtype)
        x = x * norm - p["center"]
        d = p["rank"]
        x = (
            x.reshape(b * v, 16, 2, 16, 2, d)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(-1, 4, d)
        )
        first = x.mean(1)
        second = torch.bmm(x.transpose(1, 2), x).reshape(-1, d * d)
        second = second.mul_(0.25).sub_(p["cov"])
        second = second.index_select(1, p["triangle"])
        second.mul_(p["scale"])
        ratio = model["initial_ratio"]
        first.mul_(math.sqrt(ratio))
        second.mul_(math.sqrt((1.0 - ratio) / (d + 1.0)))
        width = p["width"]
        out = torch.zeros(
            (len(first), width), device=self.device, dtype=self.dtype
        )
        out[:, :d] = first
        out[:, d:d + second.shape[1]] = second
        return out.reshape(b * v, 256, width)

    @staticmethod
    def _pool(x, size):
        b, _, c = x.shape
        return x.reshape(b, size // 2, 2, size // 2, 2, c).mean(
            (2, 4)
        ).reshape(b, (size // 2) ** 2, c)

    def _spatial_pool(self, size, target, sigma):
        key = (size, target, sigma)
        if key not in self._pool_cache:
            u = torch.arange(size, device=self.device, dtype=torch.float32)
            z = (torch.arange(
                target, device=self.device, dtype=torch.float32
            ) + 0.5) * size / target - 0.5
            distance = (z[:, None] - u[None, :]) / (sigma * size / target)
            a = torch.exp(-0.5 * distance.square())
            a = a / a.sum(1, keepdim=True)
            pool = (a[:, None, :, None] * a[None, :, None, :]).reshape(
                target * target, size * size
            )
            self._pool_cache[key] = pool.to(self.dtype).contiguous()
        return self._pool_cache[key]

    def _make_model(self, patches, number):
        if self.cuda:
            widths = (768, 1024, 1024, 1536, 1536, 2048)
        else:
            widths = (96, 128, 128, 160, 160, 192)
        profiles = (
            (0.46, (0.58, 0.64, 0.68, 0.70, 0.72, 0.72)),
            (0.58, (0.68, 0.72, 0.75, 0.75, 0.76, 0.76)),
            (0.36, (0.54, 0.60, 0.63, 0.66, 0.68, 0.68)),
            (0.50, (0.63, 0.68, 0.70, 0.70, 0.72, 0.74)),
        )
        initial_ratio, ratios = profiles[number % len(profiles)]
        views = self._views((number // 2 + number) % 4)
        model = {
            "patches": patches,
            "views": views,
            "v": views.numel() // 1024,
            "initial_ratio": initial_ratio,
            "layers": [],
            "dims": [],
            "means": [],
        }
        size = 16
        channels = patches["width"]
        targets = (0, 0, 4, 2, 2, 1)
        weights = (
            (0.31, 0.18, 0.28, 0.23)
            if number % 2 == 0
            else (0.24, 0.19, 0.30, 0.27)
        )
        model["weights"] = weights
        for k, width in enumerate(widths):
            linear = ((width // 2 + 15) // 16) * 16
            quadratic = width - linear
            kernel = 3
            if k == 4 and number % 3 == 1:
                kernel = 1
            if k == 0 and number % 4 == 3:
                kernel = 1
            input_dim = channels * kernel * kernel
            projection = self._random(
                (input_dim, linear + 2 * quadratic),
                1.0 / math.sqrt(input_dim),
            )
            downsample = k in (1, 3, 5)
            next_size = size // 2 if downsample else size
            layer = {
                "projection": projection,
                "index": self._indices(size, kernel) if kernel > 1 else None,
                "size": size,
                "downsample": downsample,
                "linear": linear,
                "width": width,
                "first_scale": math.sqrt(ratios[k] * width / linear),
                "second_scale": math.sqrt(
                    (1.0 - ratios[k]) * width / quadratic
                ),
                "center": None,
                "pool": None,
            }
            if targets[k]:
                target = targets[k]
                sigma = 0.59 if number % 2 else 0.48
                if target == 1:
                    sigma = 1.5
                layer["pool"] = self._spatial_pool(next_size, target, sigma)
                model["dims"].append(target * target * width)
            model["layers"].append(layer)
            channels = width
            size = next_size
        model["dim"] = sum(model["dims"])
        return model

    def _layer(self, x, layer, calibrate):
        b, positions, channels = x.shape
        norm = torch.rsqrt(
            x.square().mean(2, keepdim=True, dtype=torch.float32) + 0.015
        ).to(self.dtype)
        x = x * norm
        if layer["index"] is not None:
            x = x.index_select(1, layer["index"])
        x = x.reshape(b * positions, -1)
        projected = x @ layer["projection"]
        linear = layer["linear"]
        width = layer["width"]
        first = projected[:, :linear] * layer["first_scale"]
        second = projected[:, linear:width] * projected[:, width:]
        second.mul_(layer["second_scale"])
        out = torch.cat((first, second), dim=1).reshape(b, positions, width)
        if layer["downsample"]:
            out = self._pool(out, layer["size"])
        if calibrate:
            layer["center"] = (
                out.mean((0, 1), dtype=torch.float32) * 0.85
            ).to(self.dtype)
        return out - layer["center"]

    def _raw_features(self, images, model, calibrate=False):
        b = len(images)
        v = model["v"]
        x = self._initial(images, model)
        features = []
        for layer in model["layers"]:
            x = self._layer(x, layer, calibrate)
            pool = layer["pool"]
            if pool is not None:
                norm = torch.rsqrt(
                    x.square().mean(2, keepdim=True, dtype=torch.float32)
                    + 0.025
                ).to(self.dtype)
                z = torch.matmul(pool, x * norm)
                z = z.reshape(b, v, -1).mean(1, dtype=torch.float32)
                features.append(z)
        return torch.cat(features, dim=1)

    def _normalize(self, raw, model):
        pieces = []
        offset = 0
        for d, mean, weight in zip(
            model["dims"], model["means"], model["weights"]
        ):
            x = raw[:, offset:offset + d].float() - mean
            x = x * torch.rsqrt(x.square().sum(1, keepdim=True) + 1e-8)
            pieces.append(x * math.sqrt(weight))
            offset += d
        return torch.cat(pieces, dim=1).to(self.dtype)

    def _train_features(self, images, model, batch):
        n = len(images)
        sample_size = min(n, 48 if self.cuda else 16)
        ids = torch.randperm(
            n, generator=self.generator, device=self.device
        )[:sample_size]
        self._raw_features(images.index_select(0, ids), model, True)
        result = torch.empty(
            (n, model["dim"]), device=self.device, dtype=self.dtype
        )
        total = torch.zeros(
            model["dim"], device=self.device, dtype=torch.float32
        )
        for start in range(0, n, batch):
            raw = self._raw_features(images[start:start + batch], model)
            result[start:start + len(raw)] = raw
            total.add_(raw.sum(0))
        model["means"] = list((total / n).split(model["dims"]))
        for start in range(0, n, 512):
            sl = slice(start, start + 512)
            result[sl] = self._normalize(result[sl], model)
        return result

    def _dot(self, x, y):
        if self.cuda:
            return torch.mm(x, y.T, out_dtype=torch.float32)
        return x @ y.T

    def _accumulate(self, gram, features):
        n = len(features)
        block = 2048 if self.cuda else 512
        for start in range(0, n, block):
            stop = min(start + block, n)
            product = self._dot(features[start:stop], features)
            gram[start:stop].add_(product)

    @staticmethod
    def _kernel(x):
        return x * (0.66 + x * (0.26 + 0.08 * x))

    def _solve(self, gram, targets):
        n = len(gram)
        count = len(self.models)
        for start in range(0, n, 2048):
            g = gram[start:start + 2048]
            g.div_(count)
            g.copy_(self._kernel(g))
        gram.diagonal().add_(0.065)
        if self.cuda:
            torch.cuda.synchronize(self.device)
            free, total = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024**3, int(total * 0.10))
            required = 2 * gram.numel() * gram.element_size() + 1024**3
            moved = []
            for i in range(len(self.banks) - 1, -1, -1):
                if free >= reserve + required:
                    break
                bank = self.banks[i]
                self.banks[i] = bank.cpu()
                moved.append(i)
                free += bank.numel() * bank.element_size()
                del bank
            torch.cuda.empty_cache()
        else:
            moved = []
        factor = torch.linalg.cholesky(gram)
        solution = torch.cholesky_solve(targets, factor)
        del factor
        return solution, moved

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        beginning = time.monotonic()
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")
        self.dtype = torch.float16 if self.cuda else torch.float32
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        else:
            torch.set_num_threads(1)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self._index_cache = {}
        self._pool_cache = {}
        self.models = []
        self.banks = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        n = len(labels)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        self.rgb_mean = images.float().mean((0, 1, 2))
        self.rgb_mean_half = self.rgb_mean.to(self.dtype)
        ids = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        target = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        target.scatter_(1, ids[:, None], 1.0)
        self.prior = target.mean(0, keepdim=True)
        target.sub_(self.prior)
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        specs = (
            (3, 0.82, 0.025, 0.085, 27),
            (5, 0.92, 0.030, 0.070, 32),
            (3, 0.65, 0.045, 0.14, 27),
            (5, 0.78, 0.050, 0.12, 32),
            (3, 0.95, 0.015, 0.045, 27),
            (5, 0.98, 0.025, 0.045, 32),
            (3, 0.75, 0.035, 0.065, 27),
            (5, 0.88, 0.020, 0.095, 32),
        )
        max_models = 8 if self.cuda else 1
        if n < 4096:
            max_models = min(max_models, 3)
        if n < 512:
            max_models = 1
        batch = 16 if self.cuda else 8
        durations = []
        for number in range(max_models):
            if self.cuda:
                torch.cuda.synchronize(self.device)
                elapsed = time.monotonic() - beginning
                if durations:
                    estimate = max(durations[-1], sum(durations) / len(durations))
                    if elapsed + 1.30 * estimate + 240.0 > 4100.0:
                        break
                free, total = torch.cuda.mem_get_info(self.device)
                reserved = torch.cuda.memory_reserved(self.device)
                allocated = torch.cuda.memory_allocated(self.device)
                available = free + reserved - allocated
                reserve = max(4 * 1024**3, int(total * 0.10))
                need = n * 30720 * 2 + 3600 * 1024**2
                if number and available < reserve + need:
                    break
            started = time.monotonic()
            patches = self._fit_patches(images, specs[number])
            model = self._make_model(patches, number)
            bank = self._train_features(images, model, batch)
            self._accumulate(gram, bank)
            self.models.append(model)
            self.banks.append(bank)
            del bank
            if self.cuda:
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            durations.append(time.monotonic() - started)
        del images
        self.coefficients, moved = self._solve(gram, target)
        del gram, target
        if self.cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            for i in moved:
                self.banks[i] = self.banks[i].to(self.device)
            self._setup_graph()
        return self

    def _scores(self, images):
        similarity = torch.zeros(
            (len(images), len(self.coefficients)),
            device=self.device,
            dtype=torch.float32,
        )
        for model, bank in zip(self.models, self.banks):
            raw = self._raw_features(images, model)
            x = self._normalize(raw, model)
            similarity.add_(self._dot(x, bank))
        similarity.div_(len(self.models))
        return self._kernel(similarity) @ self.coefficients + self.prior

    def _setup_graph(self):
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self._graph_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._graph_output = self._scores(self._graph_input).argmax(1)
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        data = np.asarray(X, dtype=np.uint8)
        if data.ndim == 3:
            data = data[None]
        if len(data) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        data = np.ascontiguousarray(data)
        if self._graph is not None:
            source = torch.from_numpy(data)
            result = torch.empty(
                len(data), device=self.device, dtype=torch.long
            )
            for i in range(len(data)):
                self._graph_input.copy_(source[i:i + 1], non_blocking=True)
                self._graph.replay()
                result[i:i + 1].copy_(self._graph_output)
            return self.classes[result.cpu().numpy()]
        images = torch.as_tensor(data, device=self.device, dtype=torch.uint8)
        result = [
            self._scores(images[i:i + 1]).argmax(1)
            for i in range(len(images))
        ]
        return self.classes[torch.cat(result).cpu().numpy()]
