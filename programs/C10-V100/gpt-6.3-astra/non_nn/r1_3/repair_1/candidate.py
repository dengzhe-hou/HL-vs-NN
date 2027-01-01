import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self.batch = 48 if self.device.type == "cuda" else 16
        self.paths = []
        self.models = []

    def _random(self, n, size):
        return torch.randint(
            n, (size,), device=self.device, generator=self.generator
        )

    def _unit(self, x, dim=-1, eps=1e-8):
        return x * torch.rsqrt(
            x.float().square().sum(dim=dim, keepdim=True).clamp_min_(eps)
        ).to(x.dtype)

    def _pool_matrix(self, h, out, sigma):
        p = torch.arange(h, device=self.device, dtype=torch.float32) + 0.5
        q = (
            torch.arange(out, device=self.device, dtype=torch.float32) + 0.5
        ) * (h / out)
        w = torch.exp(-0.5 * ((q[:, None] - p[None, :]) / sigma).square())
        w = w / w.sum(1, keepdim=True)
        return torch.einsum("ia,jb->ijab", w, w).reshape(
            out * out, h * h
        ).to(self.storage)

    def _pool(self, x, matrix, out):
        b, h, _, d = x.shape
        y = torch.matmul(matrix, x.reshape(b, h * h, d))
        return y.reshape(b, out, out, d)

    def _prepare(self, images):
        return images.to(device=self.device, dtype=torch.float32).mul_(1.0 / 255.0)

    def _hog(self, x):
        dx = torch.empty_like(x)
        dy = torch.empty_like(x)
        dx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        dx[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        dx[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        dy[:, 1:-1] = x[:, 2:] - x[:, :-2]
        dy[:, 0] = x[:, 1] - x[:, 0]
        dy[:, -1] = x[:, -1] - x[:, -2]

        mag2 = dx.square() + dy.square()
        index = mag2.argmax(-1, keepdim=True)
        gx = dx.gather(-1, index)
        gy = dy.gather(-1, index)
        mag = (gx.square() + gy.square() + 1e-10).sqrt_()

        angle = torch.atan2(gy, gx).mul_(8.0 / math.pi)
        base = angle.floor()
        frac = angle - base
        bins = base.long().remainder_(16)
        hist = torch.zeros(
            (*x.shape[:3], 16), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(-1, bins, mag * (1.0 - frac))
        hist.scatter_add_(-1, (bins + 1).remainder_(16), mag * frac)

        color = x - 0.5
        chroma = x - x.mean(-1, keepdim=True)
        combined = torch.cat((hist, color, chroma), -1)
        cells = self._pool(combined.to(self.storage), self.hog_pool, 16).float()
        signed = cells[..., :16]
        unsigned = signed[..., :8] + signed[..., 8:16]
        energy = unsigned.square().sum(-1, keepdim=True)
        local = self._pool(
            energy.to(self.storage), self.hog_norm_pool, 16
        ).float()
        scale = torch.rsqrt(local + 0.00045)
        signed = (signed * scale).clamp_max_(0.65)
        unsigned = (unsigned * scale).clamp_max_(0.75)
        contrast = torch.log1p(40.0 * energy.sqrt())
        return torch.cat(
            (
                signed.sqrt(),
                unsigned.sqrt(),
                cells[..., 16:19] * 0.95,
                cells[..., 19:22] * 1.6,
                contrast * 0.22,
            ),
            -1,
        ).to(self.storage)

    def _windows(self, x, k):
        return x.unfold(1, k, 1).unfold(2, k, 1)

    def _raw_normalize(self, x):
        x = x.float().reshape(x.shape[0], 3, -1)
        mean = x.mean(-1, keepdim=True)
        centered = x - mean
        rms = centered.square().mean((1, 2), keepdim=True)
        normalized = centered * torch.rsqrt(rms + 0.0010)
        normalized = normalized + 0.38 * (mean - 0.5)
        return normalized.flatten(1)

    def _sample_windows(self, images, path, stage, count):
        k = stage["k"]
        per_image = 24
        number = min(len(images), max(1, (count + per_image - 1) // per_image))
        ids = torch.randperm(
            len(images), device=self.device, generator=self.generator
        )[:number]
        chunks = []
        remaining = count
        for start in range(0, number, self.batch):
            x = self._prepare(images[ids[start:start + self.batch]])
            if path["kind"] == "hog":
                x = self._hog(x)
            for previous in path["stages"]:
                descriptors = self._describe(x, previous)
                x = self._next_grid(descriptors, previous)
            windows = self._windows(x, k)
            b, h, w = windows.shape[:3]
            take = min(remaining, b * per_image)
            i = torch.arange(take, device=self.device).remainder_(b)
            r = self._random(h, take)
            c = self._random(w, take)
            samples = windows[i, r, c].reshape(take, -1)
            if stage["raw"]:
                samples = self._raw_normalize(samples)
            chunks.append(samples.to(self.storage))
            remaining -= take
            if remaining <= 0:
                break
        return torch.cat(chunks, 0)

    def _fit_pca(self, samples, dims, exponent, regularizer):
        n, d = samples.shape
        mean = samples.mean(0, dtype=torch.float32)
        covariance = torch.zeros((d, d), device=self.device)
        for i in range(0, n, 4096):
            z = samples[i:i + 4096].float() - mean
            covariance.addmm_(z.T, z, alpha=1.0 / n)
        values, vectors = torch.linalg.eigh(covariance)
        dims = min(dims, d, max(1, n - 1))
        values = values[-dims:].flip(0).clamp_min_(0)
        vectors = vectors[:, -dims:].flip(1)
        floor = regularizer * covariance.diagonal().mean().clamp_min(1e-7)
        projection = vectors * (values + floor).pow(-exponent)[None, :]
        return mean, projection.to(self.storage)

    def _transform(self, x, stage):
        z = (x.to(self.storage) - stage["mean"]).matmul(stage["projection"])
        return z

    def _describe(self, x, stage):
        k = stage["k"]
        windows = self._windows(x, k)
        b, h, w = windows.shape[:3]
        flat = windows.reshape(b * h * w, -1)
        if stage["raw"]:
            flat = self._raw_normalize(flat)
        z = self._transform(flat, stage)
        return z.reshape(b, h, w, -1)

    def _fit_dictionary(self, samples, size, iterations):
        x = self._unit(samples).contiguous()
        n, d = x.shape
        size = min(size, max(1, n // 4))
        choose = torch.randperm(
            n, device=self.device, generator=self.generator
        )[:size]
        centers = x[choose].contiguous()
        for _ in range(iterations):
            totals = torch.zeros((size, d), device=self.device)
            counts = torch.zeros(size, device=self.device)
            for i in range(0, n, 8192):
                block = x[i:i + 8192]
                affinity = block @ centers.T
                assignment = affinity.argmax(1)
                totals.index_add_(0, assignment, block.float())
                counts.scatter_add_(
                    0, assignment,
                    torch.ones(assignment.shape, device=self.device)
                )
            centers = self._unit(totals).to(self.storage)
            empty = counts < 0.5
            centers[empty] = x[self._random(n, int(empty.sum().item()))]

        probe = x[:min(4096, n)]
        nearest = (probe @ centers.T).float().topk(
            min(32, size), dim=1
        ).values
        gap = (nearest[:, 0] - nearest[:, -1]).median().item()
        beta = min(75.0, max(9.0, 3.8 / max(gap, 0.035)))
        return {"centers": centers.T.contiguous(), "beta": beta}

    def _words(self, descriptors, dictionary):
        shape = descriptors.shape
        z = self._unit(descriptors.reshape(-1, shape[-1]))
        scores = z @ dictionary["centers"]
        scores.sub_(scores.amax(1, keepdim=True))
        scores.mul_(dictionary["beta"]).exp_()
        norm = torch.linalg.vector_norm(
            scores, ord=2, dim=1, keepdim=True, dtype=torch.float32
        )
        scores.div_(norm.to(scores.dtype).clamp_min_(1e-5))
        return scores.reshape(*shape[:-1], -1)

    def _next_grid(self, descriptors, stage):
        words = self._words(descriptors, stage["local_dictionary"])
        pooled = self._pool(words, stage["local_pool"], stage["next_h"])
        pooled = pooled.float().clamp_min_(0).sqrt_()
        return self._unit(pooled).to(self.storage)

    def _fit_gmm(self, descriptors, components=64, dims=24):
        x = descriptors[:, :dims].float()
        mean = x.mean(0)
        scale = x.std(0, unbiased=False).clamp_min_(0.001)
        x = ((x - mean) / scale).clamp_(-6.0, 6.0)
        n, d = x.shape
        k = min(components, max(1, n // 8))
        init = torch.randperm(
            n, device=self.device, generator=self.generator
        )[:k]
        mu = x[init].clone()
        var = torch.ones_like(mu)
        weights = torch.full((k,), 1.0 / k, device=self.device)
        x2 = x.square()

        for _ in range(25):
            inv = var.reciprocal()
            bias = weights.log() - 0.5 * (
                var.log() + mu.square() * inv
            ).sum(1)
            logits = x @ (mu * inv).T
            logits.addmm_(x2, inv.T, alpha=-0.5)
            logits.add_(bias)
            q = logits.softmax(1)
            count = q.sum(0).clamp_min_(1e-5)
            mu = (q.T @ x) / count[:, None]
            second = (q.T @ x2) / count[:, None]
            var = (second - mu.square()).clamp_(0.12, 8.0)
            weights = (count + 2.0) / (count.sum() + 2.0 * k)

        inv = var.reciprocal()
        return {
            "mean": mean,
            "scale": scale,
            "mu": mu,
            "var": var,
            "inv": inv,
            "linear": (mu * inv).T.contiguous(),
            "quadratic": (-0.5 * inv).T.contiguous(),
            "bias": weights.log() - 0.5 * (
                var.log() + mu.square() * inv
            ).sum(1),
            "factor": weights.rsqrt(),
            "dims": d,
            "components": k,
        }

    def _fisher(self, descriptors, model):
        g = model["gmm"]
        b, h, w, _ = descriptors.shape
        d = g["dims"]
        k = g["components"]
        z = descriptors[..., :d].reshape(b, h * w, d).float()
        z = ((z - g["mean"]) / g["scale"]).clamp_(-6.0, 6.0)
        z2 = z.square()
        logits = z @ g["linear"] + z2 @ g["quadratic"]
        q = (logits + g["bias"]).softmax(-1)
        spatial = model["pool"].float()
        weighted = q[:, None, :, :] * spatial[None, :, :, None]
        weighted = weighted.transpose(2, 3).reshape(b, 16 * k, h * w)
        counts = weighted.sum(-1).reshape(b, 16, k, 1)
        first = torch.bmm(weighted, z).reshape(b, 16, k, d)
        second = torch.bmm(weighted, z2).reshape(b, 16, k, d)
        mu = g["mu"]
        standardized = (first - counts * mu) * g["inv"].sqrt()
        quadratic = (
            (second - 2.0 * first * mu + counts * mu.square())
            * g["inv"] - counts
        )
        factor = g["factor"][None, None, :, None]
        fv = torch.cat(
            (standardized * factor, quadratic * factor * (1.0 / math.sqrt(2.0))),
            dim=-1,
        )
        fv = fv.sign() * fv.abs().sqrt()
        fv = self._unit(fv, dim=-1)
        return self._unit(fv.flatten(2)).to(self.storage)

    def _histogram(self, descriptors, model):
        words = self._words(descriptors, model["dictionary"])
        pooled = self._pool(words, model["pool"], 4)
        pooled = pooled.reshape(len(descriptors), 16, -1).float()
        pooled = pooled.clamp_min_(0).sqrt_()
        return self._unit(pooled).to(self.storage)

    def _encode_model(self, descriptors, model):
        if model["kind"] == "fisher":
            return self._fisher(descriptors, model)
        return self._histogram(descriptors, model)

    def _path_input(self, images, path, depth):
        x = self._prepare(images)
        if path["kind"] == "hog":
            x = self._hog(x)
        for index in range(depth):
            stage = path["stages"][index]
            z = self._describe(x, stage)
            x = self._next_grid(z, stage)
        return self._describe(x, path["stages"][depth])

    def _fit_stage(self, images, path, spec):
        stage = {
            "k": spec["k"],
            "raw": path["kind"] == "raw" and not path["stages"],
        }
        sample_count = min(98304, max(1024, len(images) * 24))
        samples = self._sample_windows(images, path, stage, sample_count)
        mean, projection = self._fit_pca(
            samples, spec["dims"], spec["exponent"], spec["regularizer"]
        )
        stage["mean"] = mean.to(self.storage)
        stage["projection"] = projection
        projected = self._transform(samples, stage)
        del samples

        input_h = path["h"]
        h = input_h - spec["k"] + 1
        stage["h"] = h
        stage["models"] = []

        if spec.get("next", 0):
            stage["local_dictionary"] = self._fit_dictionary(
                projected, spec["next"], 20
            )
            next_h = (h + 1) // 2
            stage["next_h"] = next_h
            stage["local_pool"] = self._pool_matrix(h, next_h, 1.05)
            path["h"] = next_h

        histogram = {
            "kind": "histogram",
            "dictionary": self._fit_dictionary(projected, 3072, 26),
            "pool": self._pool_matrix(h, 4, max(0.60, h * spec["sigma"])),
            "weight": spec["weight"],
        }
        histogram["channels"] = histogram["dictionary"]["centers"].shape[1]
        stage["models"].append(histogram)
        self.models.append(histogram)

        if spec.get("fisher", False):
            gmm = self._fit_gmm(projected)
            fisher = {
                "kind": "fisher",
                "gmm": gmm,
                "pool": self._pool_matrix(h, 4, max(0.65, h * 0.185)),
                "weight": 0.65,
                "channels": 2 * gmm["components"] * gmm["dims"],
            }
            stage["models"].append(fisher)
            self.models.append(fisher)

        path["stages"].append(stage)
        del projected
        return stage

    def _extract_training(self, images, path, depth, model):
        n = len(images)
        d = model["channels"]
        features = torch.empty(
            (n, 16, d), device="cpu", dtype=self.storage
        )
        total = torch.zeros((16, d), device=self.device)
        for start in range(0, n, self.batch):
            data = images[start:start + self.batch]
            b = len(data)
            both = torch.cat((data, data.flip(2)), 0)
            z = self._path_input(both, path, depth)
            encoded = self._encode_model(z, model)
            combined = (encoded[:b].float() + encoded[b:].float()) * 0.5
            total.add_(combined.sum(0))
            features[start:start + b].copy_(combined.to(self.storage))
        model["center"] = total.div_(n)
        return features

    def _fit_compression(self, features, model):
        n, _, d = features.shape
        sample_size = min(n, 4096)
        covariance = torch.zeros((d, d), device=self.device)
        for start in range(0, sample_size, 256):
            x = features[start:min(start + 256, sample_size)].to(self.device)
            x = (x.float() - model["center"]).reshape(-1, d)
            covariance.addmm_(x.T, x, alpha=1.0 / (sample_size * 16))

        values, vectors = torch.linalg.eigh(covariance)
        rank = min(1024, d)
        values = values[-rank:].flip(0).clamp_min_(0)
        vectors = vectors[:, -rank:].flip(1)
        floor = covariance.diagonal().mean().clamp_min(1e-9) * 0.08
        projection = vectors * (values + floor).pow(-0.14)[None, :]
        model["compression"] = projection.to(self.storage)

        for start in range(0, n, 256):
            x = features[start:start + 256].to(self.device)
            x = (x.float() - model["center"]).flatten(1)
            x = self._unit(x)
            features[start:start + len(x)].copy_(
                x.reshape(-1, 16, d).to(self.storage)
            )

    def _compact(self, x, model):
        z = x.reshape(-1, model["channels"]) @ model["compression"]
        z = z.reshape(len(x), -1)
        return self._unit(z).to(self.storage)

    def _compact_training(self, features, model):
        n = len(features)
        d = model["compression"].shape[1] * 16
        result = torch.empty((n, d), device=self.device, dtype=self.storage)
        for start in range(0, n, 256):
            x = features[start:start + 256].to(self.device)
            result[start:start + len(x)] = self._compact(x, model)
        return result

    def _add_kernel(self, gram, features, weight, nonlinear):
        n = len(features)
        block = 512 if self.device.type == "cuda" else 128
        for start in range(0, n, block):
            stop = min(start + block, n)
            similarity = (features[start:stop] @ features.T).float()
            if nonlinear:
                similarity.clamp_(-1.0, 1.0)
                squared = similarity.square()
                similarity.mul_(0.13)
                similarity.add_(squared, alpha=0.28)
                similarity.addcmul_(
                    squared,
                    (features[start:stop] @ features.T).float(),
                    value=0.07,
                )
            else:
                similarity.mul_(0.52)
            gram[start:stop].add_(similarity, alpha=weight)

    def _solve(self, gram, targets):
        n = len(gram)
        block = 3072 if self.device.type == "cuda" else 1024
        for start in range(0, n, block):
            stop = min(start + block, n)
            diagonal = gram[start:stop, start:stop].contiguous()
            factor = torch.linalg.cholesky(diagonal)
            gram[start:stop, start:stop].copy_(factor)
            if stop < n:
                panel = gram[stop:, start:stop]
                solved = torch.linalg.solve_triangular(
                    factor.T, panel.contiguous(), upper=True, left=False
                )
                panel.copy_(solved)
                for row in range(stop, n, block):
                    end = min(row + block, n)
                    gram[row:end, stop:].addmm_(
                        solved[row - stop:end - stop], solved.T, alpha=-1.0
                    )
                del solved
            del diagonal, factor

        rhs = targets.clone()
        for start in range(0, n, block):
            stop = min(start + block, n)
            rhs[start:stop] = torch.linalg.solve_triangular(
                gram[start:stop, start:stop],
                rhs[start:stop],
                upper=False,
            )
            if stop < n:
                rhs[stop:].addmm_(
                    gram[stop:, start:stop], rhs[start:stop], alpha=-1.0
                )

        last = ((n - 1) // block) * block
        for start in range(last, -1, -block):
            stop = min(start + block, n)
            rhs[start:stop] = torch.linalg.solve_triangular(
                gram[start:stop, start:stop].T,
                rhs[start:stop],
                upper=True,
            )
            if start:
                rhs[:start].addmm_(
                    gram[start:stop, :start].T, rhs[start:stop], alpha=-1.0
                )
        return rhs

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.paths = []
        self.models = []
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        n = len(labels)
        self.n = n

        images = torch.as_tensor(
            np.array(X_train, dtype=np.uint8, order="C", copy=True).reshape(
                n, 32, 32, 3
            ),
            dtype=torch.uint8,
            device=self.device,
        )
        target_indices = torch.as_tensor(
            np.ascontiguousarray(encoded.reshape(-1), dtype=np.int64),
            device=self.device,
            dtype=torch.long,
        )
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, target_indices[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)

        self.hog_pool = self._pool_matrix(32, 16, 1.14)
        self.hog_norm_pool = self._pool_matrix(16, 16, 1.18)

        raw_specs = [
            {
                "k": 6,
                "dims": 96,
                "exponent": 0.5,
                "regularizer": 0.065,
                "next": 384,
                "sigma": 0.165,
                "weight": 1.0,
            },
            {
                "k": 3,
                "dims": 256,
                "exponent": 0.36,
                "regularizer": 0.15,
                "next": 512,
                "sigma": 0.175,
                "weight": 1.35,
            },
            {
                "k": 3,
                "dims": 256,
                "exponent": 0.30,
                "regularizer": 0.20,
                "sigma": 0.20,
                "weight": 1.15,
            },
        ]
        hog_specs = [
            {
                "k": 4,
                "dims": 144,
                "exponent": 0.40,
                "regularizer": 0.12,
                "next": 384,
                "sigma": 0.17,
                "weight": 1.0,
                "fisher": True,
            },
            {
                "k": 3,
                "dims": 224,
                "exponent": 0.32,
                "regularizer": 0.18,
                "sigma": 0.19,
                "weight": 1.10,
            },
        ]

        stored = []
        for kind, initial_h, specs in (
            ("raw", 32, raw_specs),
            ("hog", 16, hog_specs),
        ):
            path = {"kind": kind, "h": initial_h, "stages": []}
            self.paths.append(path)
            for depth, spec in enumerate(specs):
                stage = self._fit_stage(images, path, spec)
                for model in stage["models"]:
                    features = self._extract_training(images, path, depth, model)
                    self._fit_compression(features, model)
                    stored.append(features)
                    del features

        del images
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        total_weight = sum(model["weight"] for model in self.models)
        for model in self.models:
            model["weight"] /= total_weight

        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        for model, features in zip(self.models, stored):
            full = features.flatten(1).to(self.device)
            self._add_kernel(gram, full, model["weight"], False)
            del full
            compact = self._compact_training(features, model)
            self._add_kernel(gram, compact, model["weight"], True)
            del compact
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        gram.diagonal().add_(0.125)
        self.alpha = self._solve(gram, targets)
        del gram, targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        for index, model in enumerate(self.models):
            features = stored[index]
            d = features.shape[1] * features.shape[2]
            primal = torch.zeros(
                (d, len(self.classes)), device=self.device, dtype=torch.float32
            )
            for start in range(0, n, 512):
                x = features[start:start + 512].flatten(1).to(self.device)
                primal.addmm_(
                    x.float().T,
                    self.alpha[start:start + len(x)],
                    alpha=0.52 * model["weight"],
                )
            model["primal"] = primal
            model["reference"] = self._compact_training(features, model)
            stored[index] = None
            del features

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    def _score_model(self, encoded, model, b):
        combined = (encoded[:b].float() + encoded[b:].float()) * 0.5
        full = self._unit((combined - model["center"]).flatten(1))
        compact = self._compact(full.to(self.storage), model)
        similarity = (compact @ model["reference"].T).float().clamp_(-1.0, 1.0)
        kernel = similarity * (
            0.13 + similarity * (0.28 + 0.07 * similarity)
        )
        return full @ model["primal"] + model["weight"] * (kernel @ self.alpha)

    def _predict_batch(self, images):
        b = len(images)
        both = torch.cat((images, images.flip(2)), 0)
        initial = self._prepare(both)
        scores = self.prior.expand(b, -1).clone()
        for path in self.paths:
            x = self._hog(initial) if path["kind"] == "hog" else initial
            for stage in path["stages"]:
                descriptors = self._describe(x, stage)
                for model in stage["models"]:
                    encoded = self._encode_model(descriptors, model)
                    scores.add_(self._score_model(encoded, model, b))
                if "local_dictionary" in stage:
                    x = self._next_grid(descriptors, stage)
        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.uint8)
        if X.size == 0:
            return np.empty(0, dtype=self.classes.dtype)
        X = X.reshape(-1, 32, 32, 3)
        predictions = []
        for start in range(0, len(X), 24):
            images = torch.as_tensor(
                np.array(X[start:start + 24], dtype=np.uint8, order="C", copy=True),
                device=self.device,
                dtype=torch.uint8,
            )
            predictions.append(self._predict_batch(images))
        indices = torch.cat(predictions).cpu().numpy()
        return self.classes[indices]
