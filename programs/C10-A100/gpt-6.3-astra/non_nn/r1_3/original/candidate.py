import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32

    def _randperm(self, n):
        return torch.randperm(n, device=self.device, generator=self.rng)

    def _pool_matrix(self, n):
        if n not in self.pool_cache:
            p = torch.zeros((n // 2, n), device=self.device)
            i = torch.arange(n // 2, device=self.device)
            for offset, weight in ((-1, 0.125), (0, 0.375),
                                   (1, 0.375), (2, 0.125)):
                j = 2 * i + offset
                j = torch.where(j < 0, -j, j)
                j = torch.where(j >= n, 2 * n - 2 - j, j)
                p[i, j] += weight
            self.pool_cache[n] = p.to(self.dtype)
        return self.pool_cache[n]

    def _pool(self, x):
        b, h, w, c = x.shape
        p = self._pool_matrix(h)
        x = torch.matmul(p, x.reshape(b, h, w * c))
        x = x.reshape(b, h // 2, w, c)
        x = torch.matmul(self._pool_matrix(w), x)
        return x

    def _pad_indices(self, n, r):
        key = (n, r)
        if key not in self.pad_cache:
            i = torch.arange(-r, n + r, device=self.device)
            i = torch.where(i < 0, -i, i)
            i = torch.where(i >= n, 2 * n - 2 - i, i)
            self.pad_cache[key] = i
        return self.pad_cache[key]

    def _patch_view(self, x, k):
        if k == 1:
            return x.unsqueeze(-1).unsqueeze(-1)
        r = k // 2
        x = x.index_select(1, self._pad_indices(x.shape[1], r))
        x = x.index_select(2, self._pad_indices(x.shape[2], r))
        return x.unfold(1, k, 1).unfold(2, k, 1)

    def _sample_patches(self, x, k, count):
        b, h, w, c = x.shape
        view = self._patch_view(x, k)
        count = min(count, b * h * w)
        idx = self._randperm(b * h * w)[:count]
        a = idx // (h * w)
        y = (idx // w) % h
        z = idx % w
        return view[a, y, z].reshape(count, c * k * k).float()

    def _preprocess(self, images, mode):
        x = images.float().mul_(1.0 / 255.0)
        rgb_mean = x.mean((1, 2), keepdim=True)
        gray_mean = rgb_mean.mean(3, keepdim=True)
        if mode == 0:
            x = x - 0.75 * rgb_mean - 0.25 * gray_mean
        elif mode == 1:
            x = x - 0.55 * rgb_mean - 0.30 * gray_mean - 0.075
        else:
            x = x - 0.90 * rgb_mean - 0.10 * gray_mean
        scale = (x.square().mean((1, 2, 3), keepdim=True) + 0.0025).rsqrt()
        x = x * scale
        if mode == 2:
            r, g, b = x.unbind(-1)
            x = torch.stack((
                (r + 2.0 * g + b) * 0.25,
                (r - g) * 0.7,
                (b - g) * 0.7
            ), dim=-1)
        return x.to(self.dtype)

    def _pca(self, x, rank, exponent, floor):
        n, d = x.shape
        mean = x.mean(0)
        x = x - mean
        rank = min(rank, d, max(1, n - 1))
        if d <= 1536 or rank + 96 >= d:
            cov = x.T @ x
            cov.div_(max(1, n))
            values, vectors = torch.linalg.eigh(cov)
            values = values[-rank:].flip(0).clamp_min_(0)
            vectors = vectors[:, -rank:].flip(1)
        else:
            width = min(d, rank + 96)
            omega = torch.randn(
                (d, width), generator=self.rng, device=self.device
            )
            q = x.T @ (x @ omega)
            q = torch.linalg.qr(q, mode="reduced").Q
            for _ in range(2):
                q = x.T @ (x @ q)
                q = torch.linalg.qr(q, mode="reduced").Q
            small = x @ q
            cov = (small.T @ small) / max(1, n)
            values, vectors = torch.linalg.eigh(cov)
            values = values[-rank:].flip(0).clamp_min_(0)
            vectors = q @ vectors[:, -rank:].flip(1)
        reg = values[0].clamp_min(1e-8) * floor + 1e-8
        factors = (values + reg).pow(-exponent)
        factors = factors / (values * factors.square()).sum().clamp_min(1e-8).sqrt()
        transform = (vectors * factors.unsqueeze(0)).contiguous()
        bias = -(mean @ transform)
        return transform, bias, x @ transform

    def _fit_layer(self, x, spec):
        k, rank, anchors, output, gamma, exponent, floor, pool, power = spec
        sample_count = 49152 if x.shape[-1] <= 256 else 32768
        if x.shape[-1] >= 768:
            sample_count = 20480
        sample = self._sample_patches(x, k, sample_count)
        transform, bias, features = self._pca(sample, rank, exponent, floor)
        del sample
        norms = features.square().sum(1, keepdim=True).clamp_min_(1e-8).sqrt_()
        unit = features / norms
        m = min(anchors, len(unit))
        dim = min(output, m)
        centers = unit[self._randperm(len(unit))[:m]].contiguous()
        kernel = centers @ centers.T
        kernel.sub_(1.0).mul_(gamma).exp_()
        kernel.diagonal().add_(0.0005)
        evals, evecs = torch.linalg.eigh(kernel)
        evals = evals[-dim:].flip(0).clamp_min_(0.0005)
        evecs = evecs[:, -dim:].flip(1)
        projection = evecs * evals.rsqrt().unsqueeze(0)
        probe = unit[:min(4096, len(unit))] @ centers.T
        probe.sub_(1.0).mul_(gamma).exp_()
        probe = probe @ projection
        gain = probe.square().sum(1).mean().clamp_min(1e-6).rsqrt()
        projection = projection * gain
        return {
            "k": k,
            "transform": transform.to(self.dtype),
            "bias": bias.to(self.dtype),
            "centers": centers.T.contiguous().to(self.dtype),
            "projection": projection.contiguous().to(self.dtype),
            "gamma": gamma,
            "pool": pool,
            "power": power,
            "out": dim
        }

    def _apply_layer(self, x, layer):
        b, h, w, c = x.shape
        k = layer["k"]
        patches = self._patch_view(x, k).reshape(b * h * w, c * k * k)
        z = torch.addmm(layer["bias"], patches, layer["transform"])
        del patches
        norms = z.float().square().sum(1, keepdim=True).clamp_min_(1e-7).sqrt_()
        z = z * norms.reciprocal().to(self.dtype)
        similarities = z @ layer["centers"]
        del z
        similarities.sub_(1.0).mul_(layer["gamma"]).exp_()
        out = similarities @ layer["projection"]
        del similarities
        out.mul_(norms.clamp_(0.08, 4.0).pow_(layer["power"]).to(self.dtype))
        out = out.reshape(b, h, w, layer["out"])
        if layer["pool"]:
            out = self._pool(out)
        return out

    def _fit_fisher(self, x):
        sample = self._sample_patches(x, 1, 65536)
        transform, bias, z = self._pca(sample, 64, 0.46, 0.004)
        d = z.shape[1]
        z = z * (math.sqrt(d) / z.norm(dim=1, keepdim=True).clamp_min(0.15))
        n = len(z)
        k = min(16, n)
        means = z[self._randperm(n)[:k]].clone()
        for _ in range(12):
            dist = z @ means.T
            dist.sub_(0.5 * means.square().sum(1))
            labels = dist.argmax(1)
            counts = torch.bincount(labels, minlength=k).float()
            summed = torch.zeros_like(means)
            summed.index_add_(0, labels, z)
            means = torch.where(
                (counts > 0).unsqueeze(1),
                summed / counts.clamp_min(1).unsqueeze(1),
                means
            )
        variances = torch.ones_like(means)
        priors = torch.full((k,), 1.0 / k, device=self.device)
        z2 = z.square()
        for _ in range(16):
            inv = variances.reciprocal()
            offset = priors.log() - 0.5 * (
                variances.log() + means.square() * inv
            ).sum(1)
            logits = z @ (means * inv).T
            logits.addmm_(z2, inv.T, alpha=-0.5)
            logits.add_(offset)
            q = torch.softmax(logits, dim=1)
            counts = q.sum(0).clamp_min_(1e-5)
            priors = (counts + 10.0) / (n + 10.0 * k)
            means = (q.T @ z) / counts[:, None]
            variances = (q.T @ z2) / counts[:, None] - means.square()
            variances = (0.95 * variances + 0.05).clamp_(0.12, 5.0)
        inv = variances.reciprocal()
        offset = priors.log() - 0.5 * (
            variances.log() + means.square() * inv
        ).sum(1)
        h = x.shape[1]
        t = (torch.arange(h, device=self.device).float() + 0.5) / h
        left = (1.5 - 2.0 * t).clamp(0.0, 1.0)
        spatial = torch.stack((left, 1.0 - left), dim=0)
        spatial = torch.einsum("ai,bj->abij", spatial, spatial)
        spatial = spatial.reshape(4, h * h)
        spatial = spatial / spatial.sum(1, keepdim=True)
        return {
            "transform": transform,
            "bias": bias,
            "means": means,
            "inv": inv,
            "offset": offset,
            "linear": (means * inv).T.contiguous(),
            "quadratic": (-0.5 * inv).T.contiguous(),
            "priors": priors,
            "spatial": spatial,
            "d": d,
            "k": k
        }

    def _fisher(self, x, f):
        b, h, w, c = x.shape
        z = torch.addmm(f["bias"], x.reshape(-1, c).float(), f["transform"])
        z = z * (math.sqrt(f["d"]) / z.norm(dim=1, keepdim=True).clamp_min(0.15))
        z2 = z.square()
        logits = torch.addmm(f["offset"], z, f["linear"])
        logits.addmm_(z2, f["quadratic"])
        q = torch.softmax(logits, dim=1).reshape(b, h * w, f["k"])
        q = q[:, None, :, :] * f["spatial"][None, :, :, None]
        q = q.permute(0, 1, 3, 2).reshape(b, 4 * f["k"], h * w)
        mass = q.sum(2).reshape(b, 4, f["k"], 1)
        first = torch.bmm(q, z.reshape(b, h * w, -1))
        second = torch.bmm(q, z2.reshape(b, h * w, -1))
        first = first.reshape(b, 4, f["k"], f["d"])
        second = second.reshape(b, 4, f["k"], f["d"])
        mu = f["means"]
        inv = f["inv"]
        prior_scale = f["priors"].rsqrt()[None, None, :, None]
        second = ((second - 2.0 * mu * first + mass * mu.square()) * inv - mass)
        first = (first - mass * mu) * inv.sqrt()
        first = first * prior_scale
        second = second * (prior_scale * 0.7071067811865476)
        fv = torch.cat((first, second), dim=-1)
        fv = fv.sign() * fv.abs().sqrt()
        fv = fv / fv.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return fv.reshape(b, -1)

    def _fit_route(self, images, mode, specs, taps, fisher_at):
        indices = self._randperm(len(images))[:min(1536, len(images))]
        x = self._preprocess(images[indices], mode)
        layers = []
        fisher = None
        for i, spec in enumerate(specs):
            layer = self._fit_layer(x, spec)
            layers.append(layer)
            if i + 1 < len(specs) or i == fisher_at:
                chunks = []
                chunk_size = max(8, min(96, 65536 // (x.shape[1] ** 2)))
                for j in range(0, len(x), chunk_size):
                    chunks.append(self._apply_layer(x[j:j + chunk_size], layer))
                x = torch.cat(chunks, dim=0)
                del chunks
                if i == fisher_at:
                    fisher = self._fit_fisher(x)
        return {
            "mode": mode,
            "layers": layers,
            "taps": taps,
            "fisher_at": fisher_at,
            "fisher": fisher
        }

    def _encode_route(self, images, route):
        x = self._preprocess(images, route["mode"])
        blocks = []
        for i, layer in enumerate(route["layers"]):
            x = self._apply_layer(x, layer)
            if i in route["taps"]:
                z = x
                while z.shape[1] > 4:
                    z = self._pool(z)
                blocks.append(z.flatten(1).float())
            if route["fisher_at"] == i:
                blocks.append(self._fisher(x, route["fisher"]))
        return blocks

    def _views(self, images):
        if self.view_indices is None:
            positions = torch.arange(32, device=self.device)
            offsets = ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2))
            indices = []
            for dy, dx in offsets:
                y = positions + dy
                x = positions + dx
                y = torch.where(y < 0, -y, y)
                x = torch.where(x < 0, -x, x)
                y = torch.where(y > 31, 62 - y, y)
                x = torch.where(x > 31, 62 - x, x)
                indices.append((y[:, None] * 32 + x[None, :]).flatten())
            self.view_indices = torch.stack(indices).flatten()
        b = len(images)
        x = images.reshape(b, 1024, 3).index_select(1, self.view_indices)
        x = x.reshape(b, 5, 32, 32, 3)
        return torch.stack((x, x.flip(3)), dim=1).reshape(-1, 32, 32, 3)

    def _averaged_features(self, images, route):
        views = self._views(images)
        blocks = self._encode_route(views, route)
        result = []
        for block in blocks:
            block = block.reshape(len(images) * 2, 5, -1)
            block = block[:, 0] * 0.40 + block[:, 1:].sum(1) * 0.15
            result.append(block)
        return result

    def _make_bank(self, images, route, weights):
        n = len(images)
        batch = 12 if self.device.type == "cuda" else 2
        bank = None
        sums = None
        lengths = None
        for start in range(0, n, batch):
            end = min(n, start + batch)
            blocks = self._averaged_features(images[start:end], route)
            if bank is None:
                lengths = [z.shape[1] for z in blocks]
                bank = torch.empty(
                    (2 * n, sum(lengths)), dtype=self.dtype, device=self.device
                )
                sums = [
                    torch.zeros(d, device=self.device, dtype=torch.float32)
                    for d in lengths
                ]
            offset = 0
            for j, block in enumerate(blocks):
                d = lengths[j]
                sums[j].add_(block.sum(0))
                bank[2 * start:2 * end, offset:offset + d].copy_(block)
                offset += d
            del blocks
        means = [v / (2 * n) for v in sums]
        scales = [math.sqrt(v) for v in weights]
        for start in range(0, 2 * n, 512):
            stop = min(2 * n, start + 512)
            offset = 0
            for d, mean, scale in zip(lengths, means, scales):
                z = bank[start:stop, offset:offset + d].float()
                z.sub_(mean)
                z.mul_(scale / z.norm(dim=1, keepdim=True).clamp_min_(1e-7))
                bank[start:stop, offset:offset + d].copy_(z)
                offset += d
        route["means"] = means
        route["scales"] = scales
        route["lengths"] = lengths
        return bank

    def _query_features(self, images, route):
        blocks = self._averaged_features(images, route)
        normalized = []
        for z, mean, scale in zip(blocks, route["means"], route["scales"]):
            z.sub_(mean)
            z.mul_(scale / z.norm(dim=1, keepdim=True).clamp_min_(1e-7))
            normalized.append(z.to(self.dtype))
        return torch.cat(normalized, dim=1)

    def _similarities(self, queries):
        result = None
        for bank, q in zip(self.banks, queries):
            if self.device.type == "cuda":
                value = torch.mm(q, bank.T, out_dtype=torch.float32)
            else:
                value = q @ bank.T
            if result is None:
                result = value
            else:
                result.add_(value)
        return result

    def _kernel(self, t):
        t.clamp_(-1.0, 1.0)
        squared = t.square()
        result = t.mul(0.40)
        result.add_(squared, alpha=0.32)
        result.addcmul_(squared, t, value=0.13)
        result.add_(t.sub(1.0).mul_(3.2).exp_(), alpha=0.15)
        return result

    def _group_kernel(self, queries):
        t = self._similarities(queries)
        k = self._kernel(t)
        return k.reshape(len(queries[0]) // 2, 2, self.n, 2).mean((1, 3))

    def _solve(self, labels):
        n = self.n
        gram = torch.empty((n, n), dtype=torch.float32, device=self.device)
        batch = 384 if self.device.type == "cuda" else 64
        for i in range(0, n, batch):
            stop = min(n, i + batch)
            q = [bank[2 * i:2 * stop] for bank in self.banks]
            gram[i:stop].copy_(self._group_kernel(q))
        diagonal = gram.diagonal().clone().clamp_min_(1e-4)
        self.train_scale = diagonal.rsqrt()
        for i in range(0, n, 1024):
            stop = min(n, i + 1024)
            gram[i:stop].mul_(self.train_scale[None, :])
            gram[i:stop].mul_(self.train_scale[i:stop, None])
        gram.diagonal().add_(0.075)
        rhs = torch.zeros((n, len(self.classes)), device=self.device)
        rhs.scatter_(1, labels[:, None], 1.0)
        self.prior = rhs.mean(0)
        rhs.sub_(self.prior)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram.T, check_errors=False)
        if int(info.item()) != 0:
            gram.diagonal().add_(0.15)
            del factor
            factor = torch.linalg.cholesky(gram.T)
        del gram
        alpha = torch.cholesky_solve(rhs, factor)
        self.alpha = (alpha * self.train_scale[:, None]).contiguous()
        del factor

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.pool_cache = {}
        self.pad_cache = {}
        self.view_indices = None
        self.routes = []
        self.banks = []
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.n = len(encoded)
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        if len(self.classes) == 1:
            return self

        configurations = [
            (
                0,
                [
                    (3, 27, 768, 192, 2.20, 0.48, 0.0015, True, 0.70),
                    (3, 384, 2048, 384, 2.15, 0.37, 0.012, True, 0.75),
                    (3, 512, 3072, 512, 1.85, 0.30, 0.020, False, 0.80),
                    (3, 768, 4096, 1152, 1.70, 0.27, 0.025, True, 0.85)
                ],
                (1, 2, 3),
                -1,
                (0.070, 0.105, 0.165)
            ),
            (
                1,
                [
                    (5, 75, 1024, 256, 2.65, 0.48, 0.003, True, 0.65),
                    (3, 512, 3072, 512, 2.15, 0.35, 0.015, True, 0.75),
                    (3, 768, 4096, 768, 1.85, 0.30, 0.020, True, 0.80),
                    (3, 768, 4096, 1024, 1.50, 0.24, 0.030, False, 0.85)
                ],
                (1, 2, 3),
                -1,
                (0.085, 0.135, 0.110)
            ),
            (
                2,
                [
                    (3, 27, 512, 96, 2.00, 0.48, 0.001, False, 0.65),
                    (3, 256, 1536, 192, 2.20, 0.40, 0.008, True, 0.70),
                    (3, 384, 2560, 384, 2.00, 0.34, 0.014, True, 0.75),
                    (3, 640, 4096, 1024, 1.75, 0.28, 0.022, True, 0.85)
                ],
                (2, 3),
                2,
                (0.080, 0.080, 0.170)
            )
        ]

        for mode, specs, taps, fisher_at, weights in configurations:
            route = self._fit_route(images, mode, specs, taps, fisher_at)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            bank = self._make_bank(images, route, weights)
            self.routes.append(route)
            self.banks.append(bank)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        del images
        self._solve(labels)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(self.classes) == 1:
            return np.full(len(X), self.classes[0], dtype=self.classes.dtype)
        images = torch.as_tensor(
            np.ascontiguousarray(X), dtype=torch.uint8, device=self.device
        )
        predictions = []
        for start in range(0, len(images), 12):
            batch = images[start:start + 12]
            queries = [
                self._query_features(batch, route) for route in self.routes
            ]
            kernel = self._group_kernel(queries)
            cross = None
            for q in queries:
                q = q.float().reshape(len(batch), 2, -1)
                value = (q[:, 0] * q[:, 1]).sum(1)
                cross = value if cross is None else cross + value
            diag = (0.5 + 0.5 * self._kernel(cross)).clamp_min_(1e-4)
            scores = kernel @ self.alpha
            scores.mul_(diag.rsqrt()[:, None])
            scores.add_(self.prior)
            predictions.append(scores.argmax(1))
        return self.classes[torch.cat(predictions).cpu().numpy()]
