import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self.models = []
        self.batch_size = 32 if self.device.type == "cuda" else 8
        self.ridge = 0.12

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _release(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @staticmethod
    def _unit(x, dim=-1):
        return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True).clamp_min_(1e-12))

    @staticmethod
    def _power(x):
        return x * torch.rsqrt(x.abs().add_(1e-6))

    def _mm(self, a, b):
        if a.dtype == torch.float16:
            return torch.mm(a, b, out_dtype=torch.float32)
        return torch.mm(a, b)

    def _grid(self, n):
        a = (torch.arange(n, device=self.device, dtype=torch.float32) + 0.5) / n
        y, x = torch.meshgrid(a, a, indexing="ij")
        return torch.stack((y.flatten(), x.flatten()), dim=1)

    def _pool(self, points, centers, sigma):
        d = (centers[:, None, :] - points[None, :, :]).square().sum(-1)
        w = torch.exp(d * (-0.5 / (sigma * sigma)))
        return w / w.sum(1, keepdim=True).clamp_min_(1e-12)

    def _spatial(self, points, fine):
        w = [torch.ones((1, len(points)), device=self.device) / len(points)]
        w.append(self._pool(points, self._grid(2), 0.255))
        if fine:
            w.append(self._pool(points, self._grid(3), 0.185))
        return torch.cat(w, 0)

    def _sampler(self, side, stride, sigma):
        p = torch.arange(16, device=self.device, dtype=torch.float32) * 2 + 0.5
        offsets = (torch.arange(side, device=self.device) - (side - 1) * 0.5) * stride
        q = (p[:, None] + offsets[None, :]).flatten()
        q = torch.remainder(q, 62.0)
        q = torch.minimum(q, 62.0 - q)
        pixels = torch.arange(32, device=self.device, dtype=torch.float32)
        d = q[:, None] - pixels[None, :]
        w = torch.exp(-0.5 * d.square() / (sigma * sigma))
        return w / w.sum(1, keepdim=True)

    def _make_model(self, spec):
        kind, side, stride, sigma, local_sigma, temperature = spec
        m = {
            "kind": kind,
            "side": side,
            "sample": self._sampler(side, stride, sigma),
            "temperature": temperature,
            "k1": 96,
            "d1": 40,
            "k2": 128,
            "d2": 56,
            "regional_dim": 128,
        }
        points = self._grid(16)
        w = self._spatial(points, True)
        local = self._pool(points, self._grid(10), local_sigma)
        m["pool1"] = torch.cat((w, local), dim=0).to(self.storage)

        positions = []
        indices = []
        for gap in (2, 4):
            axis = torch.arange(10 - gap, device=self.device)
            y, x = torch.meshgrid(axis, axis, indexing="ij")
            y = y.flatten()
            x = x.flatten()
            i = y * 10 + x
            indices.append(torch.stack((i, i + gap, i + gap * 10,
                                        i + gap * 10 + gap), dim=1))
            positions.append(torch.stack(((y.float() + 0.5 + gap / 2) / 10,
                                          (x.float() + 0.5 + gap / 2) / 10), dim=1))
        m["neighbors"] = torch.cat(indices, 0).flatten()
        m["pool2"] = self._spatial(torch.cat(positions, 0), False).to(self.storage)
        m["lowpool"] = self._pool(self._grid(10), self._grid(5), 0.116)

        m["scale1"] = torch.tensor(
            [math.sqrt(0.20)] + [math.sqrt(0.35 / 4)] * 4 +
            [math.sqrt(0.45 / 9)] * 9,
            device=self.device
        ).view(1, -1, 1)
        m["scale2"] = torch.tensor(
            [math.sqrt(0.32)] + [math.sqrt(0.68 / 4)] * 4,
            device=self.device
        ).view(1, -1, 1)
        m["width1"] = 14 * m["k1"] * (2 * m["d1"] + 1)
        m["width2"] = 5 * m["k2"] * (2 * m["d2"] + 1)
        m["width"] = m["width1"] + m["width2"]
        m["compact_width"] = (
            4 * m["k1"] * (m["d1"] + 1) +
            4 * m["k2"] * (m["d2"] + 1) +
            25 * m["regional_dim"]
        )
        return m

    def _sample_cells(self, x, m):
        b, _, _, c = x.shape
        side = m["side"]
        w = m["sample"]
        x = x.permute(0, 3, 1, 2).reshape(b * c, 32, 32)
        a = torch.matmul(w, x)
        a = torch.matmul(a, w.T)
        return (
            a.reshape(b, c, 16, side, 16, side)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(b * 256, side * side, c)
        )

    def _pixels(self, images, m):
        rgb = images.float().mul_(1.0 / 255.0)
        r, g, b = rgb.unbind(-1)
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        opponent = torch.stack((gray, 0.72 * (r - g),
                                0.58 * (b - (r + g) * 0.5)), dim=-1)
        kind = m["kind"]

        if kind == "rgb":
            cells = self._sample_cells(opponent, m)
            mean = cells.mean(1, keepdim=True)
            residual = cells - mean
            contrast = residual.square().mean((1, 2), keepdim=True)
            normalized = residual * torch.rsqrt(contrast + 0.0012)
            colors = mean[:, 0, :].clone()
            colors[:, 0] -= 0.47
            colors *= 4.0
            return torch.cat((normalized.flatten(1), colors,
                              torch.log(contrast.flatten(1) + 0.0012) * 0.5), 1)

        dx = torch.empty_like(rgb)
        dy = torch.empty_like(rgb)
        dx[:, :, 1:-1] = rgb[:, :, 2:] - rgb[:, :, :-2]
        dx[:, :, 0] = rgb[:, :, 1] - rgb[:, :, 0]
        dx[:, :, -1] = rgb[:, :, -1] - rgb[:, :, -2]
        dy[:, 1:-1] = rgb[:, 2:] - rgb[:, :-2]
        dy[:, 0] = rgb[:, 1] - rgb[:, 0]
        dy[:, -1] = rgb[:, -1] - rgb[:, -2]
        energy = dx.square() + dy.square()
        strongest = energy.argmax(-1, keepdim=True)
        gx = dx.gather(-1, strongest).squeeze(-1)
        gy = dy.gather(-1, strongest).squeeze(-1)
        mag = (gx.square() + gy.square() + 1e-10).sqrt()
        angle = torch.atan2(gy, gx) * (8.0 / math.pi)
        lower = torch.floor(angle)
        frac = angle - lower
        index = lower.long().remainder_(16)
        bins = torch.zeros((*mag.shape, 16), device=self.device)
        bins.scatter_(-1, index.unsqueeze(-1), (mag * (1 - frac)).unsqueeze(-1))
        bins.scatter_add_(-1, ((index + 1) % 16).unsqueeze(-1),
                          (mag * frac).unsqueeze(-1))
        unsigned = bins[..., :8] + bins[..., 8:]
        signed = bins.reshape(*mag.shape, 8, 2).sum(-1)
        if kind == "hog":
            channels = torch.cat((unsigned, signed * 0.65, opponent), -1)
        else:
            channels = torch.cat((unsigned, signed * 0.36, opponent), -1)

        cells = self._sample_cells(channels, m)
        hist = cells[..., :16]
        color = cells[..., 16:]
        hist = hist * torch.rsqrt(
            hist.square().sum((1, 2), keepdim=True) + 0.0025
        )
        hist = hist.clamp_max_(0.235)
        hist = hist * torch.rsqrt(hist.sum((1, 2), keepdim=True) + 1e-6)
        hist = torch.sqrt(hist + 1e-6)
        hist = self._unit(hist.flatten(1))

        mean = color.mean(1, keepdim=True)
        delta = color - mean
        delta = delta * torch.rsqrt(
            delta.square().sum((1, 2), keepdim=True) + 0.065
        )
        means = mean[:, 0, :].clone()
        means[:, 0] -= 0.47
        color_weight = 0.48 if kind == "sift" else 0.30
        return torch.cat((hist, delta.flatten(1) * color_weight,
                          means * (0.75 if kind == "sift" else 0.42)), 1)

    def _fit_pca(self, x, dims, exponent, randomized=False):
        x = x.float()
        mean = x.mean(0)
        x = x - mean
        n, d = x.shape
        if randomized and d > 2 * dims:
            width = min(d, dims + 64)
            v = torch.randn(d, width, generator=self.generator,
                            device=self.device, dtype=torch.float32)
            v = torch.linalg.qr(v, mode="reduced")[0]
            for _ in range(4):
                v = x.T @ (x @ v)
                v = torch.linalg.qr(v, mode="reduced")[0]
            t = x @ v
            cov = t.T @ t / max(n - 1, 1)
            values, vectors = torch.linalg.eigh(cov)
            vectors = v @ vectors[:, -dims:].flip(1)
            values = values[-dims:].flip(0)
        else:
            cov = x.T @ x / max(n - 1, 1)
            values, vectors = torch.linalg.eigh(cov)
            vectors = vectors[:, -dims:].flip(1)
            values = values[-dims:].flip(0)
        floor = values[0].clamp_min(1e-8) * 0.002
        scale = (values.clamp_min(0) + floor).pow(-exponent)
        projection = (vectors * scale[None, :]).contiguous()
        bias = -(mean @ projection)
        return projection, bias

    def _project(self, x, pca):
        projection, bias = pca
        y = torch.addmm(bias, x.reshape(-1, x.shape[-1]).float(), projection)
        y = self._unit(y) * math.sqrt(projection.shape[1])
        return y

    def _posterior(self, x, g, temperature):
        a, b, c = g["a"], g["b"], g["c"]
        logits = torch.addmm(c, x, b)
        logits.addmm_(x.square(), a)
        return torch.softmax(logits / temperature, dim=1)

    @staticmethod
    def _gmm_parameters(mu, var, weights):
        inv = var.reciprocal()
        return {
            "a": (-0.5 * inv).T.contiguous(),
            "b": (mu * inv).T.contiguous(),
            "c": weights.log() - 0.5 * (mu.square() * inv + var.log()).sum(1),
            "mu": mu,
            "invstd": torch.rsqrt(var),
            "weights": weights,
        }

    def _fit_gmm(self, x, k):
        n, d = x.shape
        perm = torch.randperm(n, generator=self.generator, device=self.device)
        mu = x[perm[torch.arange(k, device=self.device) % n]].clone()
        for iteration in range(9):
            totals = torch.zeros(k, device=self.device)
            sx = torch.zeros((k, d), device=self.device)
            offsets = -0.5 * mu.square().sum(1)
            for start in range(0, n, 32768):
                a = x[start:start + 32768]
                dist = torch.addmm(offsets, a, mu.T)
                label = dist.argmax(1)
                q = torch.zeros_like(dist)
                q.scatter_(1, label[:, None], 1.0)
                totals += q.sum(0)
                sx.addmm_(q.T, a)
            updated = sx / totals[:, None].clamp_min(1)
            mu = torch.where((totals > 0)[:, None], updated, mu)

        var = x.var(0, unbiased=False).clamp_min(0.1).expand(k, -1).clone()
        weights = torch.full((k,), 1.0 / k, device=self.device)
        global_var = var[0].clone()
        g = self._gmm_parameters(mu, var, weights)

        for iteration in range(22):
            totals = torch.zeros(k, device=self.device)
            sx = torch.zeros((k, d), device=self.device)
            sx2 = torch.zeros_like(sx)
            temp = 1.20 if iteration < 4 else 1.0
            for start in range(0, n, 32768):
                a = x[start:start + 32768]
                q = self._posterior(a, g, temp)
                totals += q.sum(0)
                sx.addmm_(q.T, a)
                sx2.addmm_(q.T, a.square())
            denom = totals[:, None].clamp_min(1e-5)
            new_mu = sx / denom
            new_var = (sx2 / denom - new_mu.square()).clamp_min_(0)
            shrink = 12.0 / (denom + 12.0)
            new_var = new_var * (1.0 - shrink) + global_var * shrink
            new_var = torch.maximum(new_var, global_var * 0.055 + 0.015)
            live = (totals >= 2.0)[:, None]
            mu = torch.where(live, new_mu, g["mu"])
            var = torch.where(live, new_var, global_var[None, :])
            weights = (totals + 2.0) / (n + 2.0 * k)
            g = self._gmm_parameters(mu, var, weights)

        g["factor"] = (g["weights"] * k).clamp_min(0.08).pow(-0.30)
        g["mu_s"] = g["mu"].to(self.storage)
        g["invstd_s"] = g["invstd"].to(self.storage)
        return g

    def _fisher_pool(self, x, g, pooling, batch, temperature):
        n, d = x.shape
        k = g["mu"].shape[0]
        q = self._posterior(x, g, temperature)
        q = (q * g["factor"][None, :]).to(self.storage)
        x = x.to(self.storage)
        z = (x[:, None, :] - g["mu_s"][None, :, :])
        z.mul_(g["invstd_s"][None, :, :])
        z.clamp_(-10.0, 10.0)
        second = z.square().sub_(1.0).mul_(0.7071067811865476)
        z.mul_(q[:, :, None])
        second.mul_(q[:, :, None])
        features = torch.cat((q[:, :, None] * 0.8, z, second), dim=-1)
        del z, second, q
        features = features.reshape(batch, n // batch, k * (2 * d + 1))
        pooled = torch.matmul(pooling, features)
        return pooled

    def _first(self, images, m):
        b = len(images)
        x = self._project(self._pixels(images, m), m["pca1"])
        f = self._fisher_pool(x, m["gmm1"], m["pool1"], b, m["temperature"])
        return f[:, :14], f[:, 14:]

    def _regional(self, raw, m):
        b = len(raw)
        raw = self._power(raw.float())
        raw = self._unit(raw)
        x = self._project(raw, m["regional_pca"])
        return x.reshape(b, 100, -1)

    def _neighbors(self, regional, m):
        b = len(regional)
        x = regional.index_select(1, m["neighbors"])
        return x.reshape(b * 100, 4 * regional.shape[-1])

    def _raw_encode(self, images, m):
        b = len(images)
        both = torch.cat((images, images.flip(2)), 0)
        first, regions = self._first(both, m)
        regional = self._regional(regions, m)
        del regions
        second_local = self._project(self._neighbors(regional, m), m["pca2"])
        second = self._fisher_pool(second_local, m["gmm2"], m["pool2"],
                                   2 * b, 1.65)
        low = torch.matmul(m["lowpool"], regional)
        low = self._unit(low)
        first = self._unit(self._power(first.float()))
        second = self._unit(self._power(second.float()))
        first = (first[:b] + first[b:]) * 0.5
        second = (second[:b] + second[b:]) * 0.5
        low = (low[:b] + low[b:]) * 0.5
        return first, second, low

    def _encode(self, images, m):
        first, second, low = self._raw_encode(images, m)
        first = self._unit(first - m["mean1"])
        second = self._unit(second - m["mean2"])
        low = self._unit((low - m["meanlow"]).flatten(1))

        b = len(images)
        c1 = first[:, 1:5].reshape(b, 4, m["k1"], 2 * m["d1"] + 1)
        c2 = second[:, 1:5].reshape(b, 4, m["k2"], 2 * m["d2"] + 1)
        c1 = self._unit(c1[..., :m["d1"] + 1].reshape(b, -1))
        c2 = self._unit(c2[..., :m["d2"] + 1].reshape(b, -1))
        compact = torch.cat((c1 * math.sqrt(0.34),
                             c2 * math.sqrt(0.40),
                             low * math.sqrt(0.26)), 1)
        full = torch.cat((
            (first * m["scale1"]).flatten(1) * math.sqrt(0.47),
            (second * m["scale2"]).flatten(1) * math.sqrt(0.53)
        ), 1)
        return full.to(self.storage), compact.to(self.storage)

    def _sample_images(self, images, count):
        n = len(images)
        idx = torch.randperm(n, generator=self.generator, device=self.device)[:count]
        sample = images.index_select(0, idx)
        flip = torch.rand(len(sample), generator=self.generator,
                          device=self.device) < 0.5
        return torch.where(flip[:, None, None, None], sample.flip(2), sample)

    def _fit_model(self, images, spec):
        m = self._make_model(spec)
        bs = self.batch_size
        sample = self._sample_images(images, min(len(images), 1024))
        pieces = []
        for i in range(0, len(sample), bs):
            pieces.append(self._pixels(sample[i:i + bs], m))
        local = torch.cat(pieces, 0)
        del pieces
        m["pca1"] = self._fit_pca(local, m["d1"], 0.35)
        x = self._project(local, m["pca1"])
        del local
        m["gmm1"] = self._fit_gmm(x, m["k1"])
        del x

        sample = self._sample_images(images, min(len(images), 768))
        region_width = m["k1"] * (2 * m["d1"] + 1)
        region_data = torch.empty((len(sample) * 100, region_width),
                                  dtype=self.storage, device=self.device)
        for i in range(0, len(sample), bs):
            s = sample[i:i + bs]
            first, regions = self._first(s, m)
            del first
            normalized = self._unit(self._power(regions.float()))
            region_data[i * 100:(i + len(s)) * 100] = normalized.flatten(0, 1)
            del normalized, regions

        m["regional_pca"] = self._fit_pca(
            region_data, m["regional_dim"], 0.24, randomized=True
        )
        regional = self._project(region_data, m["regional_pca"])
        del region_data
        regional = regional.reshape(len(sample), 100, -1)
        second_input = self._neighbors(regional, m)
        del regional
        m["pca2"] = self._fit_pca(second_input, m["d2"], 0.28)
        x = self._project(second_input, m["pca2"])
        del second_input
        m["gmm2"] = self._fit_gmm(x, m["k2"])
        del x

        sample = self._sample_images(images, min(len(images), 1536))
        sums = [None, None, None]
        for i in range(0, len(sample), bs):
            values = self._raw_encode(sample[i:i + bs], m)
            for j, value in enumerate(values):
                part = value.sum(0)
                if sums[j] is None:
                    sums[j] = part
                else:
                    sums[j].add_(part)
            del values
        m["mean1"], m["mean2"], m["meanlow"] = [
            value / len(sample) for value in sums
        ]
        return m

    def _accumulate_kernel(self, images, m, kernel):
        n = len(images)
        full = torch.empty((n, m["width"]), device=self.device, dtype=self.storage)
        compact = torch.empty((n, m["compact_width"]),
                              device=self.device, dtype=self.storage)
        bs = self.batch_size
        for i in range(0, n, bs):
            a, b = self._encode(images[i:i + bs], m)
            full[i:i + len(a)] = a
            compact[i:i + len(b)] = b
        del a, b

        tile = 1536 if self.device.type == "cuda" else 256
        for i in range(0, n, tile):
            end = min(i + tile, n)
            linear = self._mm(full[i:end], full.T)
            kernel[i:end].add_(linear, alpha=0.64)
            del linear
            similarity = self._mm(compact[i:end], compact.T)
            similarity.clamp_(-1, 1)
            kernel[i:end].add_(similarity, alpha=0.13)
            similarity.square_()
            kernel[i:end].add_(similarity, alpha=0.23)
            del similarity
        del full, compact

    def _prepare_predictor(self, images, m, alpha):
        n = len(images)
        bs = self.batch_size
        compact = torch.empty((n, m["compact_width"]),
                              device=self.device, dtype=self.storage)
        weights = torch.zeros((m["width"], alpha.shape[1]),
                              device=self.device, dtype=torch.float32)
        block = min(n, 1024)
        buffer = torch.empty((block, m["width"]),
                             device=self.device, dtype=self.storage)
        for start in range(0, n, block):
            end = min(start + block, n)
            for i in range(start, end, bs):
                stop = min(i + bs, end)
                a, b = self._encode(images[i:stop], m)
                buffer[i - start:stop - start] = a
                compact[i:stop] = b
            weights.addmm_(buffer[:end - start].float().T, alpha[start:end])
        m["linear_weights"] = (weights * 0.64).to(self.storage)
        m["reference"] = compact
        del buffer, weights

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        started = time.perf_counter()
        torch.set_num_threads(1)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.models = []
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1),
                                          return_inverse=True)
        n = len(encoded)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        self.n_classes = len(self.classes)
        if self.n_classes == 1:
            return self

        images = torch.as_tensor(np.ascontiguousarray(X_train),
                                 device=self.device, dtype=torch.uint8)
        labels = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets = torch.zeros((n, self.n_classes), device=self.device)
        targets.scatter_(1, labels[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)

        specs = [
            ("sift", 4, 2.5, 1.15, 0.086, 1.55),
            ("rgb", 6, 1.0, 0.48, 0.079, 1.58),
            ("hog", 4, 3.8, 1.65, 0.100, 1.62),
            ("rgb", 7, 1.65, 0.78, 0.093, 1.62),
            ("sift", 4, 1.65, 0.78, 0.072, 1.48),
        ]

        if self.device.type == "cpu":
            specs = specs[:1]

        kernel = torch.zeros((n, n), dtype=torch.float32, device=self.device)
        previous_times = []
        prediction_memory = 0
        if self.device.type == "cuda":
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            reserve = max(4 * 1024 ** 3, int(0.10 * total_bytes))
            memory_limit = free_bytes + kernel.numel() * 4 - reserve
        else:
            memory_limit = 20 * 1024 ** 3

        for spec in specs:
            elapsed = time.perf_counter() - started
            if previous_times:
                estimate = max(previous_times[-1],
                               sum(previous_times) / len(previous_times))
                remaining_fit = 4090.0 - elapsed
                remaining_encoding = 0.85 * sum(previous_times)
                if remaining_fit < 1.95 * estimate + remaining_encoding + 55.0:
                    break
                expected_memory = prediction_memory + (
                    n * self.models[-1]["compact_width"] *
                    torch.empty((), dtype=self.storage).element_size()
                )
                if expected_memory + 5 * 1024 ** 3 > memory_limit:
                    break

            branch_start = time.perf_counter()
            m = self._fit_model(images, spec)
            self._release()
            self._accumulate_kernel(images, m, kernel)
            self._sync()
            self.models.append(m)
            previous_times.append(time.perf_counter() - branch_start)
            prediction_memory += (
                n * m["compact_width"] *
                torch.empty((), dtype=self.storage).element_size()
            )
            self._release()

        count = len(self.models)
        kernel.mul_(1.0 / count)
        kernel.diagonal().add_(self.ridge)
        factor, info = torch.linalg.cholesky_ex(kernel, check_errors=False)
        if int(info.item()) != 0:
            del factor
            kernel.diagonal().add_(0.15)
            factor = torch.linalg.cholesky(kernel)
        del kernel
        alpha = torch.cholesky_solve(targets, factor)
        del factor, targets
        self.alpha = (alpha / count).contiguous()
        self._release()

        for m in self.models:
            self._prepare_predictor(images, m, self.alpha)
            self._release()

        del images, labels, alpha
        self._sync()
        self._release()
        return self

    def _scores(self, images):
        scores = torch.zeros((len(images), self.n_classes),
                             device=self.device, dtype=torch.float32)
        for m in self.models:
            full, compact = self._encode(images, m)
            scores.add_(self._mm(full, m["linear_weights"]))
            similarity = self._mm(compact, m["reference"].T)
            similarity.clamp_(-1.0, 1.0)
            similarity = similarity * (0.13 + 0.23 * similarity)
            scores.addmm_(similarity, self.alpha)
        return scores + self.prior

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.n_classes == 1:
            return np.full(len(X), self.classes[0], dtype=self.classes.dtype)
        outputs = []
        for start in range(0, len(X), self.batch_size):
            images = torch.as_tensor(
                np.ascontiguousarray(X[start:start + self.batch_size]),
                dtype=torch.uint8, device=self.device
            )
            scores = self._scores(images)
            outputs.append(scores.argmax(1))
        indices = torch.cat(outputs).cpu().numpy()
        return self.classes[indices]
