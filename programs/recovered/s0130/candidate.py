import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.paths = []
        self.banks = []
        self.means = []
        self._indices = {}
        self._pools = {}

    @staticmethod
    def _unit(x, eps=1e-8):
        return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True).clamp_min(eps))

    def _tensor(self, x):
        return torch.as_tensor(
            np.ascontiguousarray(x), device=self.device, dtype=torch.uint8
        )

    def _randperm(self, n):
        return torch.randperm(n, generator=self.rng, device=self.device)

    def _patch_index(self, h, k):
        key = (h, k)
        if key not in self._indices:
            a = torch.arange(h, device=self.device)
            b = torch.arange(k, device=self.device) - (k - 1) // 2
            t = a[:, None] + b[None, :]
            t = t.abs()
            t = torch.where(t >= h, 2 * h - 2 - t, t)
            idx = (
                t[:, None, :, None] * h + t[None, :, None, :]
            ).reshape(h * h, k * k)
            self._indices[key] = idx.contiguous()
        return self._indices[key]

    def _pool_matrix(self, h, out, width):
        key = (h, out, width)
        if key not in self._pools:
            x = torch.arange(h, device=self.device, dtype=torch.float32) + 0.5
            c = (
                torch.arange(out, device=self.device, dtype=torch.float32) + 0.5
            ) * (h / out)
            d = (x[None, :] - c[:, None]) / (h / out)
            p = torch.exp(-0.5 * (d / width).square())
            p = p / p.sum(dim=1, keepdim=True)
            p = (p[:, None, :, None] * p[None, :, None, :]).reshape(
                out * out, h * h
            )
            self._pools[key] = p.to(self.dtype).contiguous()
        return self._pools[key]

    def _pool(self, x, h, out, width):
        p = self._pool_matrix(h, out, width)
        return torch.matmul(p, x)

    def _setup_views(self):
        a = torch.arange(32, device=self.device)

        def reflect(x):
            x = x.abs()
            return torch.where(x >= 32, 62 - x, x)

        positions = []
        for dy, dx in ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)):
            y = reflect(a + dy)
            x = reflect(a + dx)
            positions.append((32 * y[:, None] + x[None, :]).reshape(-1))
        self.view_index = torch.stack(positions)
        z = (a.float() - 15.5) * 0.875 + 15.5
        d = (a.float()[None, :] - z[:, None]).abs()
        self.zoom = (1.0 - d).clamp_min(0).contiguous()
        self.nviews = 12

    def _views(self, images):
        n = images.shape[0]
        x = images.float().mul_(1.0 / 255.0)
        normal = x.reshape(n, 1024, 3)[:, self.view_index]
        normal = normal.reshape(n, 5, 32, 32, 3)
        z = x.permute(0, 3, 1, 2)
        z = torch.matmul(self.zoom, z)
        z = torch.matmul(z, self.zoom.t()).permute(0, 2, 3, 1)
        v = torch.cat((normal, z[:, None]), dim=1)
        v = torch.cat((v, v.flip(3)), dim=1)
        return v.reshape(n * self.nviews, 32, 32, 3)

    def _prepare(self, x, variant):
        x = x.float()
        mean = x.mean((1, 2), keepdim=True)
        graymean = mean.mean(3, keepdim=True)
        var = (x - mean).square().mean((1, 2, 3), keepdim=True)
        if variant == 0:
            x = x - 0.85 * graymean - 0.15 * 0.5
            x = x * torch.rsqrt(var + 0.008)
        else:
            x = x - 0.8 * mean - 0.2 * 0.5
            x = x * torch.rsqrt(var + 0.012)
            r, g, b = x.unbind(-1)
            x = torch.stack(
                (
                    (r + 2.0 * g + b) * 0.25,
                    (r - g) * 0.75,
                    (b - 0.5 * (r + g)) * 0.75,
                ),
                dim=-1,
            )
        return x.reshape(x.shape[0], 1024, 3).to(self.dtype)

    def _raw_patches(self, x, h, k, variant, selected=None):
        idx = self._patch_index(h, k)
        c = x.shape[-1]
        if selected is None:
            patch = x[:, idx].reshape(-1, k * k, c)
        else:
            image_ids = torch.div(selected, h * h, rounding_mode="floor")
            location = selected.remainder(h * h)
            patch = x[image_ids[:, None], idx[location]]
        if c == 3:
            patch = patch.float()
            mean = patch.mean(dim=1, keepdim=True)
            if variant == 0:
                patch = patch - 0.72 * mean - 0.23 * mean.mean(
                    dim=-1, keepdim=True
                )
                floor = 0.035
            else:
                patch = patch - 0.96 * mean
                floor = 0.018
            patch = patch * torch.rsqrt(
                patch.square().mean((1, 2), keepdim=True) + floor
            )
        return patch.reshape(-1, k * k * c)

    def _learn_projection(self, samples, dims, reg):
        n, d = samples.shape
        mu = samples.mean(dim=0, dtype=torch.float32)
        cov = torch.zeros((d, d), device=self.device, dtype=torch.float32)
        for i in range(0, n, 4096):
            z = samples[i:i + 4096].float() - mu
            cov.addmm_(z.t(), z)
        cov.mul_(1.0 / n)
        vals, vecs = torch.linalg.eigh(cov)
        dims = min(dims, d, n)
        vals = vals[-dims:].flip(0).clamp_min_(0)
        vecs = vecs[:, -dims:].flip(1)
        scale = (vals.mean() * reg).clamp_min(1e-7)
        proj = vecs * torch.rsqrt(vals + scale)[None, :]
        proj = proj / math.sqrt(dims)
        bias = -(mu @ proj)
        return proj.to(self.dtype).contiguous(), bias.contiguous()

    def _project(self, raw, layer):
        z = (raw.to(self.dtype) @ layer["proj"]).float()
        z.add_(layer["bias"])
        length = z.square().sum(1, keepdim=True).sqrt_()
        z = z / length.clamp_min(0.075)
        amplitude = (length + 0.08).pow_(0.55).clamp_(0.3, 2.2)
        return z, amplitude

    def _spherical_dictionary(self, data, count, iterations):
        n, d = data.shape
        count = min(count, n)
        init = self._randperm(n)[:count]
        centers = self._unit(data[init].float())
        xx = data.to(self.dtype).contiguous()
        for iteration in range(iterations):
            sums = torch.zeros(
                (count, d), dtype=torch.float32, device=self.device
            )
            counts = torch.zeros(count, device=self.device)
            ct = centers.t().to(self.dtype).contiguous()
            for i in range(0, n, 8192):
                block = xx[i:i + 8192]
                sim = block @ ct
                ids = sim.argmax(dim=1)
                sums.index_add_(0, ids, block.float())
                counts.index_add_(
                    0, ids, torch.ones(ids.numel(), device=self.device)
                )
            sums.add_(centers, alpha=0.25)
            new_centers = self._unit(sums)
            dead = counts < 0.5
            replacements = data[self._randperm(n)[:count]].float()
            centers = torch.where(dead[:, None], replacements, new_centers)
        return self._unit(centers).t().to(self.dtype).contiguous()

    def _temperature(self, sample, dictionary, target):
        s = (sample[:4096].to(self.dtype) @ dictionary).float()
        s.sub_(s.amax(dim=1, keepdim=True))
        lo, hi = 1.0, 55.0
        for _ in range(12):
            mid = (lo + hi) * 0.5
            strongest = torch.exp(s * (2.0 * mid)).sum(1).reciprocal_()
            if strongest.median().item() < target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) * 0.5

    def _fit_gmm(self, z, components=64, dims=24):
        x = z[:, :dims].float().contiguous()
        center = x.mean(0)
        std = x.std(0, unbiased=False).clamp_min_(1e-4)
        x = ((x - center) / std).clamp_(-6.0, 6.0)
        n, d = x.shape
        components = min(components, n)
        means = x[self._randperm(n)[:components]].clone()
        for _ in range(8):
            dist = x @ means.t() - 0.5 * means.square().sum(1)
            ids = dist.argmax(1)
            sums = torch.zeros_like(means)
            sums.index_add_(0, ids, x)
            counts = torch.bincount(ids, minlength=components).float()
            means = (sums + 0.1 * means) / (counts[:, None] + 0.1)
        variance = torch.ones_like(means)
        weights = torch.full(
            (components,), 1.0 / components, device=self.device
        )
        xx = x.square()
        for _ in range(18):
            inv = variance.reciprocal()
            offset = weights.log() - 0.5 * (
                means.square() * inv + variance.log()
            ).sum(1)
            logits = x @ (means * inv).t()
            logits.addmm_(xx, inv.t(), alpha=-0.5)
            logits.add_(offset)
            q = logits.softmax(1)
            count = q.sum(0).clamp_min_(0.01)
            means = (q.t() @ x) / count[:, None]
            variance = (q.t() @ xx) / count[:, None] - means.square()
            variance = (0.97 * variance + 0.03).clamp_(0.06, 8.0)
            weights = (count + 1.0) / (n + components)
        inv = variance.reciprocal()
        offset = weights.log() - 0.5 * (
            means.square() * inv + variance.log()
        ).sum(1)
        return {
            "center": center,
            "std": std,
            "means": means,
            "inv": inv,
            "linear": (means * inv).t().contiguous(),
            "quadratic": (-0.5 * inv).t().contiguous(),
            "offset": offset,
            "weight": weights.clamp_min(0.001).rsqrt(),
            "dims": d,
            "components": components,
        }

    def _fisher(self, z, n, h, g):
        d = g["dims"]
        k = g["components"]
        x = ((z[:, :d] - g["center"]) / g["std"]).clamp_(-6.0, 6.0)
        xx = x.square()
        logits = x @ g["linear"]
        logits.addmm_(xx, g["quadratic"])
        logits.add_(g["offset"])
        q = logits.softmax(1).reshape(n, h * h, k)
        p = self._pool_matrix(h, 3, 0.55).float()
        q = q.transpose(1, 2)
        w = (p[None, :, None, :] * q[:, None, :, :]).reshape(
            n, 9 * k, h * h
        )
        moments = torch.cat((x, xx), dim=1).reshape(n, h * h, 2 * d)
        weighted = torch.bmm(w, moments).reshape(n, 9, k, 2 * d)
        mass = w.sum(-1).reshape(n, 9, k, 1)
        first, second = weighted.split(d, dim=-1)
        mu = g["means"]
        inv = g["inv"]
        fr = (first - mass * mu) * inv.sqrt()
        sr = (
            (second - 2.0 * first * mu + mass * mu.square()) * inv - mass
        ) * (1.0 / math.sqrt(2.0))
        fv = torch.cat((fr, sr), dim=-1)
        fv = fv * g["weight"][None, None, :, None]
        fv = fv.sign() * (fv.abs() + 1e-8).sqrt()
        fv = self._unit(fv.flatten(2))
        return self._unit(fv.flatten(1))

    def _posterior(self, similarities, temp, amplitude):
        s = similarities.float()
        s.sub_(s.amax(dim=1, keepdim=True))
        s.mul_(temp).exp_()
        s.mul_(torch.rsqrt(s.square().sum(1, keepdim=True).clamp_min_(1e-8)))
        s.mul_(amplitude)
        return s.to(self.dtype)

    def _advance(self, x, layer, variant, want_heads):
        n = x.shape[0]
        h = layer["h"]
        k = layer["k"]
        raw = self._raw_patches(x, h, k, variant)
        z, amplitude = self._project(raw, layer)
        del raw
        result = []
        if want_heads and "gmm" in layer:
            result.append(self._fisher(z, n, h, layer["gmm"]))
        if want_heads:
            dictionary = layer["dictionary"]
        else:
            dictionary = layer["dictionary"][:, :layer["propagate"]]
        similarities = z.to(self.dtype) @ dictionary
        del z
        future = None
        if layer["propagate"]:
            width = layer["propagate"]
            prop = self._posterior(
                similarities[:, :width], layer["prop_temp"], amplitude
            )
            prop = prop.reshape(n, h * h, width)
            future = self._pool(prop, h, layer["out"], layer["smoothing"])
            del prop
        if want_heads and layer["grid"]:
            code = self._posterior(
                similarities, layer["temp"], amplitude
            ).reshape(n, h * h, -1)
            pooled = self._pool(code, h, layer["grid"], layer["width"])
            pooled = pooled.float().clamp_min_(0)
            pooled = (pooled + 1e-6).pow_(layer["power"])
            pooled = self._unit(pooled)
            result.append(self._unit(pooled.flatten(1)))
        return future, result

    def _specification(self, variant):
        if variant == 0:
            return [
                (32, 3, 27, 256, 256, 16, 0, 0.045, 0.20, 0.48, 0.60),
                (16, 3, 192, 1536, 512, 8, 4, 0.16, 0.20, 0.48, 0.66),
                (8, 3, 384, 3072, 512, 8, 4, 0.20, 0.18, 0.57, 0.72),
                (8, 3, 384, 3072, 0, 0, 3, 0.24, 0.17, 0.0, 0.75),
            ]
        return [
            (32, 6, 96, 320, 320, 16, 0, 0.075, 0.18, 0.50, 0.60),
            (16, 3, 256, 1536, 512, 8, 4, 0.12, 0.17, 0.52, 0.63),
            (8, 2, 320, 3072, 512, 8, 4, 0.16, 0.16, 0.60, 0.69),
            (8, 3, 384, 3072, 0, 0, 3, 0.22, 0.15, 0.0, 0.72),
        ]

    def _learn_path(self, images, variant):
        selected = self._randperm(images.shape[0])[:2048]
        subset = images[selected].float().mul_(1.0 / 255.0)
        half = len(subset) // 2
        subset[:half] = subset[:half].flip(2)
        x = self._prepare(subset, variant)
        del subset
        path = []
        specs = self._specification(variant)
        for level, spec in enumerate(specs):
            h, k, dims, count, prop, out, grid, reg, target, smooth, power = spec
            total = x.shape[0] * h * h
            ns = min(total, 98304 if level < 2 else 81920)
            indices = self._randperm(total)[:ns]
            samples = self._raw_patches(x, h, k, variant, indices)
            proj, bias = self._learn_projection(samples, dims, reg)
            layer = {
                "h": h,
                "k": k,
                "proj": proj,
                "bias": bias,
                "propagate": prop,
                "out": out,
                "grid": grid,
                "smoothing": smooth,
                "width": 0.52 if level < 3 else 0.56,
                "power": power,
            }
            z, _ = self._project(samples, layer)
            del samples
            validation_size = min(4096, max(1, ns // 10))
            train_z = z[validation_size:] if ns > count + validation_size else z
            dictionary = self._spherical_dictionary(
                train_z, count, 18 if level < 2 else 15
            )
            layer["dictionary"] = dictionary
            layer["temp"] = self._temperature(z[:validation_size], dictionary, target)
            if prop:
                layer["propagate"] = min(prop, dictionary.shape[1])
                if prop == count:
                    layer["prop_temp"] = layer["temp"]
                else:
                    layer["prop_temp"] = self._temperature(
                        z[:validation_size],
                        dictionary[:, :layer["propagate"]],
                        0.16,
                    )
            if level == 1 + variant:
                layer["gmm"] = self._fit_gmm(z)
            path.append(layer)
            del train_z, z
            if prop:
                pieces = []
                for start in range(0, x.shape[0], 96):
                    following, _ = self._advance(
                        x[start:start + 96], layer, variant, False
                    )
                    pieces.append(following)
                x = torch.cat(pieces, 0)
                del pieces
        return path

    def _encode_path(self, views, path, variant, n):
        x = self._prepare(views, variant)
        results = []
        for layer in path:
            x, heads = self._advance(x, layer, variant, True)
            for head in heads:
                head = head.reshape(n, self.nviews, -1).mean(1)
                results.append(self._unit(head))
        return results

    def _head_weights(self, variant):
        if variant == 0:
            return (0.12, 0.19, 0.34, 0.35)
        return (0.19, 0.12, 0.34, 0.35)

    def _encode_training(self, images, path, variant):
        n = images.shape[0]
        banks = None
        batch = 20 if self.device.type == "cuda" else 4
        for start in range(0, n, batch):
            end = min(start + batch, n)
            views = self._views(images[start:end])
            heads = self._encode_path(views, path, variant, end - start)
            if banks is None:
                banks = [
                    torch.empty(
                        (n, feat.shape[1]), device=self.device, dtype=self.dtype
                    )
                    for feat in heads
                ]
            for bank, feat in zip(banks, heads):
                bank[start:end].copy_(feat)
            del views, heads
        means = []
        for bank in banks:
            mean = bank.mean(0, dtype=torch.float32)
            means.append(mean)
            for start in range(0, n, 1024):
                block = bank[start:start + 1024]
                block.copy_(self._unit(block.float() - mean))
        return banks, means

    def _dot(self, a, b):
        if self.device.type == "cuda":
            return torch.mm(a, b, out_dtype=torch.float32)
        return torch.mm(a, b)

    @staticmethod
    def _kernel_transform(x):
        return x * (1.0 + x * (0.38 + 0.065 * x))

    def _train_dual(self, targets):
        n = targets.shape[0]
        gram = torch.empty(
            (n, n), device=self.device, dtype=torch.float32
        )
        blocksize = 1536
        for start in range(0, n, blocksize):
            end = min(n, start + blocksize)
            block = torch.zeros(
                (end - start, n), device=self.device, dtype=torch.float32
            )
            for variant, banks in enumerate(self.banks):
                weights = self._head_weights(variant)
                for bank, weight in zip(banks, weights):
                    prod = self._dot(bank[start:end], bank.t())
                    block.add_(prod, alpha=0.5 * weight)
                    del prod
            gram[start:end].copy_(self._kernel_transform(block))
            del block
        gram.diagonal().add_(0.065)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        column_major = gram.t()
        info = torch.empty((), device=self.device, dtype=torch.int32)
        torch.linalg.cholesky_ex(
            column_major, upper=False, check_errors=False,
            out=(column_major, info)
        )
        if info.item() != 0:
            raise RuntimeError("Kernel ridge Cholesky factorization failed")
        alpha = torch.cholesky_solve(targets, column_major)
        del column_major, gram
        return alpha.contiguous()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)
        y = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        n = len(labels)
        self.ntrain = n
        self.paths = []
        self.banks = []
        self.means = []
        self._setup_views()
        images = self._tensor(X_train)
        for variant in range(2):
            path = self._learn_path(images, variant)
            self.paths.append(path)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            banks, means = self._encode_training(images, path, variant)
            self.banks.append(banks)
            self.means.append(means)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        del images
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, y[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)
        self.alpha = self._train_dual(targets)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    def _score(self, images):
        n = images.shape[0]
        views = self._views(images)
        kernel = torch.zeros(
            (n, self.ntrain), device=self.device, dtype=torch.float32
        )
        for variant, path in enumerate(self.paths):
            heads = self._encode_path(views, path, variant, n)
            weights = self._head_weights(variant)
            for feature, mean, bank, weight in zip(
                heads, self.means[variant], self.banks[variant], weights
            ):
                feature = self._unit(feature - mean).to(self.dtype)
                if n == 1 and self.device.type == "cuda":
                    repeated = feature.expand(8, -1).contiguous()
                    similarity = self._dot(repeated, bank.t())[:1]
                else:
                    similarity = self._dot(feature, bank.t())
                kernel.add_(similarity, alpha=0.5 * weight)
        return self._kernel_transform(kernel) @ self.alpha + self.prior

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        predictions = []
        for start in range(0, len(X), 16):
            images = self._tensor(X[start:start + 16])
            scores = self._score(images)
            predictions.append(scores.argmax(1))
        indices = torch.cat(predictions).cpu().numpy()
        return self.classes[indices]
