import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self._graph = None

    @staticmethod
    def _unit(x, dim=-1, eps=1e-7):
        return x / torch.linalg.vector_norm(x, dim=dim, keepdim=True).clamp_min_(eps)

    @staticmethod
    def _power(x):
        return x.sign() * x.abs().sqrt()

    def _rand(self, n, size):
        return torch.randint(n, (size,), device=self.device, generator=self.rng)

    def _sample(self, x, size):
        if len(x) <= size:
            return x
        return x[self._rand(len(x), size)]

    def _grid(self, length, count, sigma, margin=0.0):
        pos = torch.arange(length, device=self.device, dtype=torch.float32)
        centers = torch.linspace(
            margin, length - 1 - margin, count, device=self.device
        )
        w = torch.exp(-0.5 * ((centers[:, None] - pos[None, :]) / sigma).square())
        return w / w.sum(1, keepdim=True)

    def _spatial(self, length, count, sigma=None, margin=None):
        if sigma is None:
            sigma = 0.63 * length / count
        if margin is None:
            margin = 0.5 * (length / count - 1)
        w = self._grid(length, count, sigma, margin)
        return (w[:, None, :, None] * w[None, :, None, :]).reshape(
            count * count, length * length
        ).to(self.dtype)

    def _pca(self, x, dims, exponent, floor_ratio):
        x = x.reshape(-1, x.shape[-1])
        n, d = x.shape
        mean = torch.zeros(d, device=self.device)
        cov = torch.zeros((d, d), device=self.device)
        for a in range(0, n, 4096):
            z = x[a:a + 4096].float()
            mean.add_(z.sum(0))
            cov.addmm_(z.T, z)
        mean.div_(n)
        cov.div_(n)
        cov.addmm_(mean[:, None], mean[None, :], alpha=-1.0)
        cov = (cov + cov.T) * 0.5
        vals, vecs = torch.linalg.eigh(cov)
        dims = min(dims, d)
        vals = vals[-dims:].flip(0).clamp_min_(1e-9)
        vecs = vecs[:, -dims:].flip(1)
        floor = vals.mean() * floor_ratio
        proj = vecs * (vals + floor).pow(-exponent)[None, :]
        return mean.to(self.dtype), proj.to(self.dtype).contiguous()

    def _project(self, x, pca):
        mean, proj = pca
        return (x.to(self.dtype) - mean) @ proj

    def _kmeans(self, x, k, iterations=18, sample_size=180000):
        x = self._sample(x.reshape(-1, x.shape[-1]), sample_size)
        x = self._unit(x.float()).to(self.dtype).contiguous()
        n, d = x.shape
        centers = x[self._rand(n, k)].float()
        centers = self._unit(centers)
        block = min(16384, max(1024, 33554432 // k))
        for iteration in range(iterations):
            sums = torch.zeros((k, d), device=self.device)
            counts = torch.zeros(k, device=self.device)
            ct = centers.to(self.dtype).T.contiguous()
            if iteration < 4 and n > 65536:
                data = x[self._rand(n, 65536)]
            else:
                data = x
            for a in range(0, len(data), block):
                z = data[a:a + block]
                labels = (z @ ct).argmax(1)
                sums.index_add_(0, labels, z.float())
                counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
            replacement = x[self._rand(n, k)].float()
            centers = torch.where(
                (counts > 0)[:, None], self._unit(sums), replacement
            )
        return self._unit(centers).to(self.dtype).T.contiguous()

    def _fit_gmm(self, x, k, iterations=19):
        x = self._sample(x.reshape(-1, x.shape[-1]), 180000).float()
        scale = x.std(0, unbiased=False).clamp_min_(1e-5)
        center = x.mean(0)
        x = (x - center) / scale
        n, d = x.shape
        init = self._kmeans(x, k, iterations=9, sample_size=100000).T.float()
        means = init * (0.78 * math.sqrt(d))
        var = torch.ones_like(means)
        weights = torch.full((k,), 1.0 / k, device=self.device)
        for it in range(iterations):
            inv = var.reciprocal()
            linear = (means * inv).T.contiguous()
            quadratic = (-0.5 * inv).T.contiguous()
            bias = weights.log() - 0.5 * (
                means.square() * inv + var.log()
            ).sum(1)
            nk = torch.zeros(k, device=self.device)
            sx = torch.zeros_like(means)
            sxx = torch.zeros_like(means)
            temperature = 0.55 if it < 3 else (0.78 if it < 7 else 1.0)
            for a in range(0, n, 16384):
                z = x[a:a + 16384]
                zz = z.square()
                logits = z @ linear
                logits.addmm_(zz, quadratic)
                logits.add_(bias).mul_(temperature)
                q = torch.softmax(logits, 1)
                nk.add_(q.sum(0))
                sx.addmm_(q.T, z)
                sxx.addmm_(q.T, zz)
            den = nk.clamp_min(1.0)[:, None]
            new_means = sx / den
            new_var = (sxx / den - new_means.square()).clamp_(0.075, 8.0)
            empty = (nk < 4)[:, None]
            means = torch.where(empty, x[self._rand(n, k)], new_means)
            var = torch.where(empty, torch.ones_like(var), new_var)
            weights = (nk + 3) / (n + 3 * k)
        inv = var.reciprocal()
        bias = weights.log() - 0.5 * (
            means.square() * inv + var.log()
        ).sum(1)
        return {
            "center": center,
            "scale": scale,
            "linear": (means * inv).T.contiguous(),
            "quadratic": (-0.5 * inv).T.contiguous(),
            "bias": bias,
            "means": means,
            "invstd": inv.sqrt(),
            "inv": inv,
            "weight": weights.rsqrt(),
        }

    def _fisher(self, x, gmm, spatial):
        b, l, d = x.shape
        z = (x.float() - gmm["center"]) / gmm["scale"]
        zz = z.square()
        logits = z @ gmm["linear"] + zz @ gmm["quadratic"]
        q = torch.softmax((logits + gmm["bias"]) * 0.72, dim=-1)
        w = q.transpose(1, 2)[:, None, :, :] * spatial.float()[None, :, None, :]
        n = w.sum(-1, keepdim=True)
        first_raw = w @ z[:, None, :, :]
        second_raw = w @ zz[:, None, :, :]
        mu = gmm["means"]
        first = (first_raw - n * mu) * gmm["invstd"]
        second = (
            (second_raw - 2 * mu * first_raw + n * mu.square()) * gmm["inv"] - n
        ) * (1.0 / math.sqrt(2.0))
        fv = torch.cat((first, second), dim=-1)
        fv = fv * gmm["weight"][None, None, :, None]
        fv = self._power(fv)
        norm = torch.linalg.vector_norm(fv, dim=-1, keepdim=True)
        fv = fv / (norm + 0.035).pow(0.45)
        fv = self._unit(fv.flatten(2))
        return self._unit(fv.flatten(1)).to(self.dtype)

    def _raw_patches(self, images, p):
        x = images.float()
        blocks = x.unfold(1, p, 1).unfold(2, p, 1)
        blocks = blocks.reshape(len(x), -1, 3 * p * p)
        blocks = blocks - blocks.mean(-1, keepdim=True)
        return blocks * torch.rsqrt(blocks.square().mean(-1, keepdim=True) + 81.0)

    def _patch_descriptors(self, images, model):
        x = self._raw_patches(images, model["p"])
        z = self._project(x, model["whitening"])
        norm = torch.linalg.vector_norm(z.float(), dim=-1, keepdim=True)
        return (z.float() / norm.clamp_min_(0.35)).to(self.dtype)

    def _local_histograms(self, desc, dictionary, spatial, threshold):
        b, l, d = desc.shape
        scores = desc.reshape(-1, d) @ dictionary
        scores.sub_(threshold).clamp_min_(0)
        scores = scores.reshape(b, l, -1)
        hist = spatial @ scores
        hist = hist.float().clamp_min_(0).sqrt_()
        hist = self._unit(hist)
        return self._unit(hist.flatten(1)).to(self.dtype)

    def _context_raw(self, desc, model):
        b, l, d = desc.shape
        scores = desc.reshape(-1, d) @ model["context_dict"]
        scores.sub_(model["context_threshold"]).clamp_min_(0)
        hist = model["context_pool"] @ scores.reshape(b, l, -1)
        hist = hist.float().clamp_min_(0).sqrt_()
        hist = self._unit(hist).to(self.dtype)
        g = model["grid"]
        width = model["width"]
        step = model["step"]
        out = model["out"]
        hist = hist.reshape(b, g, g, -1)
        neighborhoods = [
            hist[:, i * step:i * step + out, j * step:j * step + out]
            for i in range(width) for j in range(width)
        ]
        return torch.cat(neighborhoods, -1).reshape(b, out * out, -1)

    def _context(self, desc, model):
        raw = self._context_raw(desc, model)
        x = self._project(raw, model["context_pca"])
        return self._unit(x.float()).to(self.dtype)

    def _word_histogram(self, context, model):
        b, l, d = context.shape
        scores = context.reshape(-1, d) @ model["words"]
        cutoff = scores.amax(1, keepdim=True) * 0.47 + 0.012
        scores.sub_(cutoff).clamp_min_(0)
        scores = scores.reshape(b, l, -1)
        h = model["word_pool"] @ scores
        h = h.float().clamp_min_(0).sqrt_()
        return self._unit(self._unit(h).flatten(1)).to(self.dtype)

    def _fit_patch_model(self, images, spec):
        p, threshold, width, step, sigma, context_k, context_dim = spec
        side = 33 - p
        model = {
            "p": p,
            "threshold": threshold,
            "context_threshold": threshold * 0.91,
            "grid": (side + 1) // 2,
            "width": width,
            "step": step,
        }
        model["out"] = model["grid"] - step * (width - 1)
        model["local_pool"] = self._spatial(side, 4)
        model["context_pool"] = self._spatial(
            side, model["grid"], sigma=sigma, margin=0.0
        )
        model["word_pool"] = self._spatial(model["out"], 3)
        model["fv_pool"] = self._spatial(model["out"], 2, sigma=model["out"] * 0.31)

        sample = images[self._rand(len(images), min(1600, len(images)))]
        raw = []
        for a in range(0, len(sample), 64):
            x = self._raw_patches(sample[a:a + 64], p)
            x = x.reshape(-1, x.shape[-1])
            raw.append(self._sample(x, 10000).to(self.dtype))
        raw = torch.cat(raw)
        model["whitening"] = self._pca(raw, 3 * p * p, 0.5, 0.10)
        z = self._unit(self._project(raw, model["whitening"]).float()).to(self.dtype)
        del raw
        dictionary = self._kmeans(z, 3072, iterations=21)
        model["small_dict"] = dictionary[:, :1024].contiguous()
        model["extra_dict"] = dictionary[:, 1024:].contiguous()
        model["context_dict"] = self._kmeans(z, context_k, iterations=20)
        del z, dictionary

        raw_context = []
        for a in range(0, len(sample), 48):
            z = self._patch_descriptors(sample[a:a + 48], model)
            c = self._context_raw(z, model)
            raw_context.append(self._sample(c.reshape(-1, c.shape[-1]), 3000))
        raw_context = torch.cat(raw_context)
        model["context_pca"] = self._pca(raw_context, context_dim, 0.36, 0.045)
        context = []
        for a in range(0, len(raw_context), 4096):
            z = self._project(raw_context[a:a + 4096], model["context_pca"])
            context.append(self._unit(z.float()).to(self.dtype))
        del raw_context
        context = torch.cat(context)
        model["words"] = self._kmeans(context, 4096, iterations=22)
        model["gmm"] = self._fit_gmm(context[:, :96], 96)
        del context
        return model

    def _nonlinear_features(self, images, model):
        z = self._patch_descriptors(images, model)
        local = self._local_histograms(
            z, model["small_dict"], model["local_pool"], model["threshold"]
        )
        context = self._context(z, model)
        words = self._word_histogram(context, model)
        return torch.cat((local, words), 1)

    def _extra_features(self, images, model):
        z = self._patch_descriptors(images, model)
        local = self._local_histograms(
            z, model["extra_dict"], model["local_pool"], model["threshold"]
        )
        context = self._context(z, model)
        fv = self._fisher(context[:, :, :96], model["gmm"], model["fv_pool"])
        return torch.cat((local, fv), 1)

    def _fit_gradient_geometry(self, cell):
        axis = torch.arange(32, device=self.device, dtype=torch.float32)
        span = 3 * cell
        count = 11 if cell == 2 else 9
        anchors = torch.linspace(
            0.5 * cell, 31 - 0.5 * cell - span, count, device=self.device
        )
        centers = anchors[:, None] + torch.arange(
            4, device=self.device, dtype=torch.float32
        )[None, :] * cell
        w = torch.exp(-0.5 * ((centers[:, :, None] - axis) / (0.67 * cell)).square())
        w = w / w.sum(-1, keepdim=True)
        pool = (
            w[:, None, :, None, :, None] * w[None, :, None, :, None, :]
        ).reshape(count * count * 16, 1024)
        return {
            "cell": cell,
            "count": count,
            "pool": pool.to(self.dtype),
            "fv_pool": self._spatial(count, 2, sigma=count * 0.32),
        }

    def _gradient_maps(self, images):
        x = images.float()
        dx = torch.cat(
            (x[:, :, 1:2] - x[:, :, :1],
             x[:, :, 2:] - x[:, :, :-2],
             x[:, :, -1:] - x[:, :, -2:-1]), 2
        )
        dy = torch.cat(
            (x[:, 1:2] - x[:, :1],
             x[:, 2:] - x[:, :-2],
             x[:, -1:] - x[:, -2:-1]), 1
        )
        mag2 = dx.square() + dy.square()
        idx = mag2.argmax(-1, keepdim=True)
        dx = dx.gather(-1, idx)
        dy = dy.gather(-1, idx)
        mag = (dx.square() + dy.square() + 1e-6).sqrt()
        angle = torch.atan2(dy, dx) * (4.0 / math.pi)
        signed = (angle - self.bins).abs()
        signed = (1.0 - torch.minimum(signed, 8.0 - signed)).clamp_min_(0)
        unsigned = (angle * 2.0 - self.bins).abs().remainder_(8.0)
        unsigned = (1.0 - torch.minimum(unsigned, 8.0 - unsigned)).clamp_min_(0)
        maps = torch.cat((signed * mag, unsigned * mag, x), -1)
        return maps.reshape(len(x), 1024, 19).to(self.dtype)

    def _gradient_raw(self, maps, model):
        b = len(maps)
        cells = (model["pool"] @ maps).float().reshape(b, -1, 16, 19)
        hist = cells[..., :16].clamp_min_(0)
        hist = hist / (hist.sum((-1, -2), keepdim=True) + 15.0)
        hist = hist.sqrt_()
        rgb = cells[..., 16:]
        avg = rgb.mean(-2, keepdim=True)
        color = rgb - avg
        color = color * torch.rsqrt(color.square().mean((-1, -2), keepdim=True) + 120.0)
        mean_color = (avg.squeeze(-2) - 120.0) / 64.0
        return torch.cat(
            (hist.flatten(2) * 12.0, color.flatten(2) * 0.65, mean_color), -1
        ).to(self.dtype)

    def _fit_gradient_model(self, images, cell):
        model = self._fit_gradient_geometry(cell)
        sample = images[self._rand(len(images), min(1800, len(images)))]
        raw = []
        for a in range(0, len(sample), 64):
            maps = self._gradient_maps(sample[a:a + 64])
            desc = self._gradient_raw(maps, model)
            raw.append(desc.reshape(-1, desc.shape[-1]))
        raw = torch.cat(raw)
        model["pca"] = self._pca(raw, 64, 0.34, 0.035)
        projected = self._project(raw, model["pca"])
        model["gmm"] = self._fit_gmm(projected, 128)
        return model

    def _gradient_features(self, images, model):
        maps = self._gradient_maps(images)
        raw = self._gradient_raw(maps, model)
        desc = self._project(raw, model["pca"])
        return self._fisher(desc, model["gmm"], model["fv_pool"])

    def _normalize_groups(self, features, mean, groups):
        parts = []
        start = 0
        for size, weight in groups:
            end = start + size
            x = features[:, start:end].float() - mean[start:end]
            x = self._unit(x)
            parts.append((x * math.sqrt(weight)).to(self.dtype))
            start = end
        return torch.cat(parts, 1)

    def _prepare_pair(self, images, model):
        n = len(images)
        d = 1024 * 16 + 4096 * 9
        original = torch.empty((n, d), device=self.device, dtype=self.dtype)
        flipped = torch.empty_like(original)
        for a in range(0, n, self.batch):
            x = images[a:a + self.batch]
            z = self._nonlinear_features(torch.cat((x, x.flip(2)), 0), model)
            original[a:a + len(x)].copy_(z[:len(x)])
            flipped[a:a + len(x)].copy_(z[len(x):])
        mean = torch.zeros(d, device=self.device)
        for a in range(0, n, 512):
            mean.add_(original[a:a + 512].float().sum(0))
            mean.add_(flipped[a:a + 512].float().sum(0))
        mean.div_(2 * n)
        groups = [(16384, 0.29), (36864, 0.71)]
        for a in range(0, n, 256):
            original[a:a + 256].copy_(
                self._normalize_groups(original[a:a + 256], mean, groups)
            )
            flipped[a:a + 256].copy_(
                self._normalize_groups(flipped[a:a + 256], mean, groups)
            )
        model["mean"] = mean
        model["groups"] = groups
        model["support"] = original
        return flipped

    def _linear_features(self, images, model):
        if model["kind"] == "gradient":
            return self._gradient_features(images, model)
        return self._extra_features(images, model)

    def _linear_pair(self, images, model):
        b = len(images)
        z = self._linear_features(torch.cat((images, images.flip(2)), 0), model)
        return (z[:b].float() + z[b:].float()) * 0.5

    def _prepare_linear(self, images, model):
        n = len(images)
        d = sum(size for size, weight in model["linear_groups"])
        x = torch.empty((n, d), device=self.device, dtype=self.dtype)
        mean = torch.zeros(d, device=self.device)
        for a in range(0, n, self.batch):
            z = self._linear_pair(images[a:a + self.batch], model).to(self.dtype)
            x[a:a + len(z)].copy_(z)
            mean.add_(z.float().sum(0))
        mean.div_(n)
        model["linear_mean"] = mean
        for a in range(0, n, 192):
            x[a:a + 192].copy_(
                self._normalize_groups(
                    x[a:a + 192], mean, model["linear_groups"]
                )
            )
        return x

    def _add_gram(self, target, a, b, weight):
        n = len(a)
        rows = 1024 if self.device.type == "cuda" else 256
        cols = 8192 if self.device.type == "cuda" else 1024
        for i in range(0, n, rows):
            x = a[i:i + rows]
            for j in range(0, len(b), cols):
                y = b[j:j + cols]
                if self.device.type == "cuda":
                    product = torch.mm(x, y.T, out_dtype=torch.float32)
                else:
                    product = x @ y.T
                target[i:i + len(x), j:j + len(y)].add_(product, alpha=weight)

    @staticmethod
    def _kernel(x):
        return x * (1.0 + x * (0.82 + 0.24 * x))

    def _combine_grams(self, direct, cross):
        n = len(direct)
        block = 1536
        for i in range(0, n, block):
            for j in range(0, i + 1, block):
                si = slice(i, min(i + block, n))
                sj = slice(j, min(j + block, n))
                d = direct[si, sj]
                c1 = cross[si, sj]
                c2 = cross[sj, si].T
                value = (
                    self._kernel(d) * 0.5
                    + self._kernel(c1) * 0.25
                    + self._kernel(c2) * 0.25
                ) * self.nonlinear_weight
                if i == j:
                    value = (value + value.T) * 0.5
                direct[si, sj].copy_(value)
                if i != j:
                    direct[sj, si].copy_(value.T)

    def _primal_weights(self, images, model, alpha):
        d = sum(size for size, weight in model["linear_groups"])
        result = torch.zeros((d, alpha.shape[1]), device=self.device)
        for a in range(0, len(images), self.batch):
            z = self._linear_pair(images[a:a + self.batch], model).to(self.dtype)
            z = self._normalize_groups(
                z, model["linear_mean"], model["linear_groups"]
            )
            result.addmm_(z.float().T, alpha[a:a + len(z)])
        model["primal"] = result * model["linear_weight"]

    def _scores(self, images):
        b = len(images)
        pair = torch.cat((images, images.flip(2)), 0)
        sim = None
        linear = None
        for model in self.patch_models:
            z = self._patch_descriptors(pair, model)
            local = self._local_histograms(
                z, model["small_dict"], model["local_pool"], model["threshold"]
            )
            context = self._context(z, model)
            words = self._word_histogram(context, model)
            v = self._normalize_groups(
                torch.cat((local, words), 1), model["mean"], model["groups"]
            )
            if self.device.type == "cuda":
                s = torch.mm(v, model["support"].T, out_dtype=torch.float32)
            else:
                s = v @ model["support"].T
            if sim is None:
                sim = s * model["kernel_weight"]
            else:
                sim.add_(s, alpha=model["kernel_weight"])

            extra = self._local_histograms(
                z, model["extra_dict"], model["local_pool"], model["threshold"]
            )
            fv = self._fisher(context[:, :, :96], model["gmm"], model["fv_pool"])
            h = torch.cat((extra, fv), 1)
            h = (h[:b].float() + h[b:].float()) * 0.5
            h = self._normalize_groups(
                h.to(self.dtype), model["linear_mean"], model["linear_groups"]
            )
            score = h.float() @ model["primal"]
            linear = score if linear is None else linear + score

        maps = self._gradient_maps(pair)
        for model in self.gradient_models:
            raw = self._gradient_raw(maps, model)
            desc = self._project(raw, model["pca"])
            fv = self._fisher(desc, model["gmm"], model["fv_pool"])
            h = (fv[:b].float() + fv[b:].float()) * 0.5
            h = self._normalize_groups(
                h.to(self.dtype), model["linear_mean"], model["linear_groups"]
            )
            linear.addmm_(h.float(), model["primal"])

        kernel = (self._kernel(sim[:b]) + self._kernel(sim[b:])) * 0.5
        return linear + (kernel @ self.alpha) * self.nonlinear_weight + self.prior

    def _capture(self):
        if self.device.type != "cuda":
            return
        self._input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self._input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._output = self._scores(self._input).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(stream)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self._graph = None
        self.patch_models = []
        self.gradient_models = []
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.batch = 32 if self.device.type == "cuda" else 8

        labels = np.asarray(y_train).reshape(-1)
        self.classes, inverse = np.unique(labels, return_inverse=True)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        n = len(images)
        y = torch.as_tensor(inverse, device=self.device, dtype=torch.long)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, y[:, None], 1.0)
        self.prior = targets.mean(0, keepdim=True)
        targets.sub_(self.prior)
        self.bins = torch.arange(
            8, device=self.device, dtype=torch.float32
        ).reshape(1, 1, 1, 8) - 4.0

        self.nonlinear_weight = 0.61
        specs = [
            (6, 0.225, 3, 2, 1.65, 384, 320),
            (4, 0.305, 4, 2, 1.55, 256, 320),
            (8, 0.185, 3, 3, 2.20, 384, 320),
        ]
        kernel_weights = [0.37, 0.34, 0.29]
        linear_weights = [0.095, 0.085, 0.075]

        for spec, kw, lw in zip(specs, kernel_weights, linear_weights):
            model = self._fit_patch_model(images, spec)
            model["kind"] = "patch"
            model["kernel_weight"] = kw
            model["linear_weight"] = lw
            model["linear_groups"] = [(32768, 0.30), (73728, 0.70)]
            self.patch_models.append(model)

        for cell, weight in ((2, 0.070), (3, 0.065)):
            model = self._fit_gradient_model(images, cell)
            model["kind"] = "gradient"
            model["linear_weight"] = weight
            model["linear_groups"] = [(65536, 1.0)]
            self.gradient_models.append(model)

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        direct = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        cross = torch.zeros_like(direct)
        for model in self.patch_models:
            flipped = self._prepare_pair(images, model)
            support = model["support"]
            self._add_gram(direct, support, support, model["kernel_weight"])
            self._add_gram(cross, flipped, support, model["kernel_weight"])
            del flipped
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        self._combine_grams(direct, cross)
        del cross
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        models = self.patch_models + self.gradient_models
        for model in models:
            features = self._prepare_linear(images, model)
            self._add_gram(direct, features, features, model["linear_weight"])
            del features
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        # The symmetrized cross-view kernel can have negative eigenvalues.
        # Increase the ridge shift only when Cholesky reports a failed pivot.
        ridge = 0.075
        direct.diagonal().add_(ridge)
        while True:
            factor, info = torch.linalg.cholesky_ex(direct, check_errors=False)
            status = int(info.item())
            if status == 0:
                break
            del factor
            if status < 0:
                raise RuntimeError(
                    f"Cholesky received an invalid argument at position {-status}"
                )
            if ridge == 0.075:
                for start in range(0, n, 1024):
                    if not torch.isfinite(direct[start:start + 1024]).all().item():
                        raise FloatingPointError("Non-finite kernel matrix")
                next_ridge = 0.325
            else:
                next_ridge = ridge * 2.0
            direct.diagonal().add_(next_ridge - ridge)
            ridge = next_ridge
        self.ridge = ridge
        del direct
        rhs = torch.cat(
            (targets, torch.ones((n, 1), device=self.device)), dim=1
        )
        solution = torch.cholesky_solve(rhs, factor)
        del factor
        intercept = solution[:, :-1].sum(0, keepdim=True) / solution[:, -1].sum()
        self.alpha = (
            solution[:, :-1] - solution[:, -1:] * intercept
        ).contiguous()
        self.prior = self.prior + intercept
        del solution, rhs, targets

        for model in models:
            self._primal_weights(images, model, self.alpha)

        del images
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            self._capture()
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X, dtype=np.uint8)
        if x.ndim == 3:
            x = x[None, ...]
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        x = np.ascontiguousarray(x)
        if self._graph is not None:
            if len(x) == 1:
                self._input.copy_(torch.from_numpy(x))
                self._graph.replay()
                return self.classes[self._output.cpu().numpy()]
            result = torch.empty(len(x), dtype=torch.long, device=self.device)
            for start in range(0, len(x), 128):
                data = torch.as_tensor(x[start:start + 128], device=self.device)
                for i in range(len(data)):
                    self._input.copy_(data[i:i + 1])
                    self._graph.replay()
                    result[start + i:start + i + 1].copy_(self._output)
            return self.classes[result.cpu().numpy()]
        predictions = []
        for i in range(len(x)):
            data = torch.as_tensor(x[i:i + 1], device=self.device)
            predictions.append(self._scores(data).argmax(1).cpu().numpy())
        return self.classes[np.concatenate(predictions)]
