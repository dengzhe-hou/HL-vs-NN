import numpy as np
import torch
import math


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32

    def _randperm(self, n, limit):
        if n <= limit:
            return torch.arange(n, device=self.device)
        return torch.randperm(n, device=self.device, generator=self.rng)[:limit]

    def _axis(self, positions, size, sigma):
        x = torch.arange(size, device=self.device, dtype=torch.float32)
        a = torch.exp(-0.5 * ((positions[:, None] - x) / sigma).square())
        return a / a.sum(1, keepdim=True).clamp_min(1e-12)

    def _pool(self, x, a):
        b, h, w, c = x.shape
        m = a.shape[0]
        y = torch.matmul(a, x.reshape(b, h, w * c))
        y = y.reshape(b, m, w, c)
        return torch.matmul(a, y).reshape(b, m, m, c)

    def _prepare(self):
        d = self.device
        self.rgb_transform = torch.tensor(
            [[0.299, 0.500, 0.250],
             [0.587, -0.500, 0.250],
             [0.114, 0.000, -0.500]],
            device=d, dtype=torch.float32
        )
        i = torch.arange(32, device=d)
        self.prev = (i - 1).abs()
        self.next = torch.where(i == 31, 30, i + 1)
        self.channels = torch.arange(8, device=d, dtype=torch.float32)
        self.raw_idx = (
            torch.arange(27, device=d)[:, None, None, None] * 32
            + torch.arange(27, device=d)[None, :, None, None]
            + torch.arange(6, device=d)[None, None, :, None] * 32
            + torch.arange(6, device=d)[None, None, None, :]
        ).reshape(-1)
        self.cell_axes = {}
        for name, spacing, sigma in (
            ("sift", 2.6, 1.30),
            ("large", 4.3, 2.00),
            ("color", 3.4, 1.65),
        ):
            centers = torch.arange(14, device=d, dtype=torch.float32) * 2 + 2.5
            offsets = (torch.arange(4, device=d, dtype=torch.float32) - 1.5) * spacing
            self.cell_axes[name] = self._axis(
                (centers[:, None] + offsets).reshape(-1), 32, sigma
            )
        self.context_axes = {}
        for h, step in ((27, 1.0), (14, 2.0)):
            centers = torch.linspace(0, h - 1, 12, device=d)
            offsets = torch.tensor([-1.0, 0.0, 1.0], device=d) * (3.5 / step)
            self.context_axes[h] = self._axis(
                (centers[:, None] + offsets).reshape(-1), h, 1.85 / step
            )
        self.spatial = {}
        for h, grid in ((27, 4), (14, 3), (14, 2), (12, 3)):
            pos = (torch.arange(grid, device=d, dtype=torch.float32) + 0.5) * h / grid - 0.5
            a = self._axis(pos, h, 0.57 * h / grid)
            weights = (a[:, None, :, None] * a[None, :, None, :]).reshape(grid * grid, h * h)
            weights = torch.cat(
                [torch.full((1, h * h), 1.0 / (h * h), device=d), weights], 0
            )
            self.spatial[(h, grid)] = weights
        self.views = []
        yy = torch.arange(32, device=d)
        for dy, dx in ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)):
            y = (yy + dy).abs()
            x = (yy + dx).abs()
            y = torch.where(y > 31, 62 - y, y)
            x = torch.where(x > 31, 62 - x, x)
            self.views.append((y[:, None] * 32 + x[None, :]).reshape(-1))
        self.views = torch.stack(self.views)
        self.view_weights = torch.tensor(
            [0.48, 0.13, 0.13, 0.13, 0.13], device=d
        )

    def _gradient(self, rgb):
        dx = rgb.index_select(2, self.next) - rgb.index_select(2, self.prev)
        dy = rgb.index_select(1, self.next) - rgb.index_select(1, self.prev)
        dx = (2.0 * dx + dx.index_select(1, self.prev) + dx.index_select(1, self.next)) * 0.25
        dy = (2.0 * dy + dy.index_select(2, self.prev) + dy.index_select(2, self.next)) * 0.25
        energy = dx.square() + dy.square()
        ix = energy.argmax(-1, keepdim=True)
        gx = dx.gather(-1, ix)
        gy = dy.gather(-1, ix)
        mag = (gx.square() + gy.square() + 1e-12).sqrt()
        angle = torch.atan2(gy, gx) * (4.0 / math.pi)
        delta = (angle - self.channels + 4.0).remainder(8.0) - 4.0
        signed = (1.0 - delta.abs()).clamp_min_(0.0) * mag
        delta = (angle * 2.0 - self.channels + 4.0).remainder(8.0) - 4.0
        unsigned = (1.0 - delta.abs()).clamp_min_(0.0) * mag
        return torch.cat([signed, unsigned], -1)

    def _base(self, rgb, name, gradient=None):
        b = len(rgb)
        if name == "raw":
            x = (rgb @ self.rgb_transform).reshape(b, 1024, 3)
            x = x.index_select(1, self.raw_idx).reshape(b, 27, 27, 36, 3)
            x = x - x.mean(-2, keepdim=True)
            x = x.reshape(b, 27, 27, 108)
            return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.0008)
        if name == "color":
            x = self._pool(rgb @ self.rgb_transform, self.cell_axes[name])
            x = x.reshape(b, 14, 4, 14, 4, 3).permute(0, 1, 3, 2, 4, 5)
            x = x.reshape(b, 14, 14, 16, 3)
            mu = x.mean(-2, keepdim=True)
            local = x - mu
            local = local * torch.rsqrt(local.square().mean((-2, -1), keepdim=True) + 0.003)
            absolute = x * 3.5
            return torch.cat([local, absolute], -1).reshape(b, 14, 14, 96)
        if gradient is None:
            gradient = self._gradient(rgb)
        x = self._pool(gradient, self.cell_axes[name])
        x = x.reshape(b, 14, 4, 14, 4, 16).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(b, 14, 14, 256)
        x = x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 0.0004)
        x = x.clamp_max_(0.22)
        x = x / (x.sum(-1, keepdim=True) + 0.015)
        return (x + 1e-7).sqrt_()

    def _mirror_base(self, name):
        d = self.device
        if name == "raw":
            p = torch.arange(108, device=d).reshape(6, 6, 3).flip(1).reshape(-1)
        elif name == "color":
            p = torch.arange(96, device=d).reshape(4, 4, 6).flip(1).reshape(-1)
        else:
            bins = torch.arange(8, device=d)
            bins = torch.cat([(4 - bins).remainder(8), 8 + (-bins).remainder(8)])
            p = torch.arange(256, device=d).reshape(4, 4, 16).flip(1)
            p = p.index_select(2, bins).reshape(-1)
        return p, torch.ones(len(p), device=d)

    def _pca(self, data, mirror, dims, regularization, exponent=0.5):
        x = data.reshape(-1, data.shape[-1]).float()
        p, s = mirror
        n, f = x.shape
        idx = torch.arange(f, device=self.device)
        mean = x.mean(0)
        mean = (mean + mean[p] * s) * 0.5
        x = x - mean
        left = idx[idx < p]
        right = p[left]
        fixed = idx[idx == p]
        values = []
        bases = []
        parity = []
        for sign in (1.0, -1.0):
            single = fixed[s[fixed] == sign]
            a = (x[:, left] + sign * x[:, right] * s[left]) * (0.5 ** 0.5)
            if len(single):
                a = torch.cat([a, x[:, single]], 1)
            if a.shape[1] == 0:
                continue
            cov = a.T @ a / n
            val, vec = torch.linalg.eigh(cov)
            count = min(dims, len(val))
            val = val[-count:]
            vec = vec[:, -count:]
            w = torch.zeros((f, count), device=self.device)
            w[left] = vec[:len(left)] * (0.5 ** 0.5)
            w[right] = vec[:len(left)] * s[left, None] * (sign * 0.5 ** 0.5)
            if len(single):
                w[single] = vec[len(left):]
            values.append(val)
            bases.append(w)
            parity.append(torch.full((count,), sign, device=self.device))
            del a, cov, vec
        values = torch.cat(values)
        order = values.argsort(descending=True)[:dims]
        values = values[order].clamp_min(1e-10)
        w = torch.cat(bases, 1)[:, order]
        signs = torch.cat(parity)[order]
        floor = values.mean() * regularization
        scale = (values + floor).pow(-exponent)
        scale = scale / (scale.square() * values).mean().sqrt()
        w = w * scale
        return {"mean": mean, "w": w.contiguous(), "sign": signs}

    def _project(self, x, pca, normalize=True):
        z = (x - pca["mean"]) @ pca["w"]
        if normalize:
            z = z * torch.rsqrt(0.18 + z.square().mean(-1, keepdim=True))
        return z

    def _gmm_parameters(self, mu, var, weight, temperature):
        inv = var.reciprocal()
        linear = mu * inv
        quadratic = -0.5 * inv
        bias = weight.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
        return (
            torch.cat([linear, quadratic], 1).T.contiguous() / temperature,
            bias / temperature
        )

    def _fit_gmm(self, x, signs, k):
        x = x.reshape(-1, x.shape[-1]).contiguous()
        n, d = x.shape
        half = k // 2
        mu = x[self._randperm(n, half)].clone()
        x2 = x.square()
        gvar = x2.mean(0).clamp_min(0.025)
        var = gvar.expand(half, -1).clone()
        weight = torch.full((half,), 1.0 / k, device=self.device)
        xx = torch.cat([x, x2], 1)
        for iteration in range(31):
            full_mu = torch.cat([mu, mu * signs])
            if iteration < 13:
                logits = x @ full_mu.T
                logits -= 0.5 * full_mu.square().sum(1)
                hard = logits.argmax(1, keepdim=True)
                q = torch.zeros_like(logits).scatter_(1, hard, 1.0)
            else:
                temperature = max(1.0, 1.5 - (iteration - 13) * 0.055)
                a, b = self._gmm_parameters(
                    full_mu, torch.cat([var, var]),
                    torch.cat([weight, weight]), temperature
                )
                q = torch.softmax(xx @ a + b, dim=1)
            counts = q.sum(0)
            total = counts[:half] + counts[half:]
            sums = q.T @ x
            first = sums[:half] + sums[half:] * signs
            denom = total.clamp_min(1.0)[:, None]
            new_mu = first / denom
            if iteration >= 12:
                raw_second = (q[:, :half] + q[:, half:]).T @ x2
                empirical = (raw_second / denom - new_mu.square()).clamp_min_(0.0)
                shrink = (25.0 / (total + 25.0))[:, None]
                var = empirical * (0.93 - 0.55 * shrink) + gvar * (0.07 + 0.55 * shrink)
                var = torch.maximum(var, 0.025 * gvar + 0.006)
            dead = total < 8
            replacement = x[self._randperm(n, half)]
            mu = torch.where(dead[:, None], replacement, new_mu)
            var = torch.where(dead[:, None], gvar[None], var)
            weight = (total + 10.0) / (2.0 * (n + 10.0 * half))
        mu = torch.cat([mu, mu * signs])
        var = torch.cat([var, var])
        weight = torch.cat([weight, weight])
        a, b = self._gmm_parameters(mu, var, weight, 1.18)
        return {
            "mu": mu, "var": var, "stdinv": torch.rsqrt(var),
            "weight": weight, "a": a, "b": b,
            "sign": signs, "k": k, "d": d
        }

    def _posterior(self, x, g):
        return torch.softmax(torch.cat([x, x.square()], -1) @ g["a"] + g["b"], -1)

    def _local_fisher(self, x, q, g):
        x = x.reshape(-1, g["d"])
        q = q.reshape(-1, g["k"])
        z = (x[:, None, :] - g["mu"]) * g["stdinv"]
        z.mul_(q[:, :, None])
        return torch.cat([3.0 * q[:, :, None], z], -1).reshape(len(x), -1)

    def _local_mirror(self, g):
        k, d = g["k"], g["d"]
        p = torch.arange(k * (d + 1), device=self.device).reshape(k, d + 1)
        p = p.roll(k // 2, 0).reshape(-1)
        signs = torch.cat([torch.ones(1, device=self.device), g["sign"]])
        return p, signs.repeat(k)

    def _context(self, x, q, g, compression):
        b, h, _, d = x.shape
        local = self._local_fisher(x, q, g)
        z = self._project(local, compression, False)
        z = z.reshape(b, h, h, -1)
        z = self._pool(z, self.context_axes[h])
        z = z.reshape(b, 12, 3, 12, 3, -1).permute(0, 1, 3, 2, 4, 5)
        z = z.reshape(b, 12, 12, -1)
        return z * torch.rsqrt(0.06 + z.square().mean(-1, keepdim=True))

    def _context_mirror(self, compression):
        d = len(compression["sign"])
        p = torch.arange(9 * d, device=self.device).reshape(3, 3, d).flip(1).reshape(-1)
        return p, compression["sign"].repeat(9)

    def _fv(self, x, q, g, grid, second):
        b, h, _, d = x.shape
        k = g["k"]
        q = q.reshape(b, h * h, k)
        x = x.reshape(b, h * h, d)
        v = torch.cat([torch.ones_like(x[:, :, :1]), x, x[:, :, :second].square()], -1)
        w = self.spatial[(h, grid)]
        r = len(w)
        a = (q.transpose(1, 2)[:, None, :, :] * w[None, :, None, :])
        a = a.reshape(b, r * k, h * h)
        stats = torch.bmm(a, v).reshape(b, r, k, -1)
        mass = stats[..., :1]
        m = g["mu"]
        inv = g["stdinv"]
        first = (stats[..., 1:1 + d] - mass * m) * inv
        moment = stats[..., 1 + d:]
        moment = (
            moment - 2.0 * m[:, :second] * stats[..., 1:1 + second]
            + mass * m[:, :second].square()
        ) / g["var"][:, :second] - mass
        occ = 2.8 * (mass - 0.45 * g["weight"][:, None])
        z = torch.cat([occ, first, moment * 0.62], -1)
        z = z * torch.rsqrt(g["weight"][:, None] + 0.001)
        z = z.reshape(b, r, -1)
        z = z.sign() * (z.abs() + 1e-10).pow_(0.42)
        z = z * torch.rsqrt(z.square().sum(-1, keepdim=True) + 1e-10)
        z[:, 0].mul_(math.sqrt((r - 1) * 0.23))
        z = z.reshape(b, -1)
        return z * torch.rsqrt(z.square().sum(1, keepdim=True) + 1e-10)

    def _fv_mirror(self, g, grid, second):
        k, d = g["k"], g["d"]
        width = 1 + d + second
        r = 1 + grid * grid
        p = torch.arange(r * k * width, device=self.device).reshape(r, k, width)
        spatial = torch.arange(1, r, device=self.device).reshape(grid, grid).flip(1).reshape(-1)
        spatial = torch.cat([torch.zeros(1, dtype=torch.long, device=self.device), spatial])
        p = p.index_select(0, spatial).roll(k // 2, 1).reshape(-1)
        sign = torch.cat([
            torch.ones(1, device=self.device), g["sign"],
            torch.ones(second, device=self.device)
        ]).repeat(r * k)
        return p, sign.to(self.storage)

    def _fit_stream(self, images, spec):
        name, dims, k, grid, second, ctx, weight = spec
        n = len(images)
        sample = self._randperm(n, min(1800, n))
        per_image = 92 if name == "raw" else 80
        parts = []
        for start in range(0, len(sample), 48):
            rgb = images[sample[start:start + 48]].float().mul_(1.0 / 255.0)
            x = self._base(rgb, name)
            x = x.reshape(len(x), -1, x.shape[-1])
            positions = self._randperm(x.shape[1], per_image)
            parts.append(x.index_select(1, positions).reshape(-1, x.shape[-1]))
        raw = torch.cat(parts)
        del parts
        pca = self._pca(
            raw, self._mirror_base(name), dims,
            0.055 if name == "raw" else 0.095,
            0.46 if name == "raw" else 0.39
        )
        features = self._project(raw, pca)
        del raw
        g = self._fit_gmm(features, pca["sign"], k)
        model = {
            "name": name, "pca": pca, "g": g,
            "grid": grid, "second": second, "weight": weight,
            "context": None
        }
        p, s = self._fv_mirror(g, grid, second)
        if ctx:
            idx = self._randperm(len(features), 48000)
            z = features[idx]
            local = self._local_fisher(z, self._posterior(z, g), g)
            compression = self._pca(local, self._local_mirror(g), 96, 0.12, 0.30)
            del local, z, features
            parts = []
            for start in range(0, len(sample), 24):
                rgb = images[sample[start:start + 24]].float().mul_(1.0 / 255.0)
                z = self._project(self._base(rgb, name), pca)
                q = self._posterior(z, g)
                c = self._context(z, q, g, compression)
                c = c.reshape(len(c), 144, -1)
                parts.append(c.index_select(1, self._randperm(144, 54)).reshape(-1, c.shape[-1]))
            c = torch.cat(parts)
            del parts
            cpca = self._pca(c, self._context_mirror(compression), 48, 0.12, 0.43)
            cz = self._project(c, cpca)
            del c
            cg = self._fit_gmm(cz, cpca["sign"], 80)
            model["context"] = (compression, cpca, cg)
            pc, sc = self._fv_mirror(cg, 3, 16)
            p = torch.cat([p, pc + len(p)])
            s = torch.cat([s, sc])
        model["perm"] = p
        model["sign"] = s
        return model

    def _encode_stream(self, rgb, model, gradient=None):
        x = self._base(rgb, model["name"], gradient)
        x = self._project(x, model["pca"])
        g = model["g"]
        q = self._posterior(x, g)
        base = self._fv(x, q, g, model["grid"], model["second"])
        if model["context"] is None:
            return base.to(self.storage)
        compression, cpca, cg = model["context"]
        z = self._context(x, q, g, compression)
        z = self._project(z, cpca)
        cq = self._posterior(z, cg)
        context = self._fv(z, cq, cg, 3, 16)
        return torch.cat([base * math.sqrt(0.44), context * math.sqrt(0.56)], 1).to(self.storage)

    def _flip(self, x, model):
        return x.index_select(1, model["perm"]) * model["sign"]

    def _kernel(self, features):
        n = len(features[0])
        gram = torch.empty((n, n), device=self.device, dtype=torch.float32)
        tile = 768
        for start in range(0, n, tile):
            stop = min(start + tile, n)
            b = stop - start
            dot = torch.zeros((2 * b, n), device=self.device)
            individual = torch.zeros_like(dot)
            for f, model in zip(features, self.models):
                z = f[start:stop]
                pair = torch.cat([z, self._flip(z, model)], 0)
                sim = (pair @ f.T).float()
                w = model["weight"]
                dot.add_(sim, alpha=w)
                individual.addcmul_(sim, sim, value=w)
                del pair, sim
            kernel = dot * (0.30 + dot * (0.39 + 0.18 * dot))
            kernel.add_(individual, alpha=0.13)
            gram[start:stop] = 0.5 * (kernel[:b] + kernel[b:])
            del dot, individual, kernel
        return gram

    def _solve(self, gram, target):
        n = len(gram)
        gram.diagonal().add_(0.032)
        a = gram.T
        info = torch.empty((), dtype=torch.int32, device=self.device)
        torch.linalg.cholesky_ex(a, upper=False, check_errors=False, out=(a, info))
        if int(info.item()) != 0:
            raise RuntimeError("Regularized Fisher kernel Cholesky factorization failed")
        return torch.cholesky_solve(target, a).contiguous()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self._prepare()
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8)
        specs = [
            ("raw", 32, 64, 4, 8, True, 0.36),
            ("sift", 40, 80, 3, 16, True, 0.35),
            ("large", 48, 64, 2, 24, False, 0.17),
            ("color", 24, 40, 3, 16, False, 0.12)
        ]
        self.models = []
        self.features = []
        for spec in specs:
            model = self._fit_stream(images, spec)
            self.models.append(model)
            f = torch.empty((n, len(model["perm"])), dtype=self.storage, device=self.device)
            batch = 32 if spec[0] == "raw" else 64
            for start in range(0, n, batch):
                rgb = images[start:start + batch].float().mul_(1.0 / 255.0)
                f[start:start + batch] = self._encode_stream(rgb, model)
            self.features.append(f)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        del images
        y = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, y[:, None], 1.0)
        self.priors = target.mean(0)
        target.sub_(self.priors)
        gram = self._kernel(self.features)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.alpha = self._solve(gram, target)
        del gram, target
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        return self

    def _predict_scores(self, images):
        b = len(images)
        x = images.reshape(b, 1024, 3)
        x = x.index_select(1, self.views.reshape(-1))
        rgb = x.reshape(b * len(self.views), 32, 32, 3).float().mul_(1.0 / 255.0)
        gradient = self._gradient(rgb)
        count = len(rgb)
        n = len(self.alpha)
        dot = torch.zeros((2 * count, n), device=self.device)
        individual = torch.zeros_like(dot)
        for model, train in zip(self.models, self.features):
            z = self._encode_stream(rgb, model, gradient)
            pair = torch.cat([z, self._flip(z, model)], 0)
            sim = (pair @ train.T).float()
            dot.add_(sim, alpha=model["weight"])
            individual.addcmul_(sim, sim, value=model["weight"])
        kernel = dot * (0.30 + dot * (0.39 + 0.18 * dot))
        kernel.add_(individual, alpha=0.13)
        kernel = 0.5 * (kernel[:count] + kernel[count:])
        scores = (kernel @ self.alpha).reshape(b, len(self.views), -1)
        return (scores * self.view_weights[None, :, None]).sum(1) + self.priors

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None]
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        outputs = []
        for start in range(0, len(x), 6):
            images = torch.as_tensor(
                np.ascontiguousarray(x[start:start + 6]),
                device=self.device, dtype=torch.uint8
            )
            outputs.append(self._predict_scores(images).argmax(1))
        return self.classes[torch.cat(outputs).cpu().numpy()]
