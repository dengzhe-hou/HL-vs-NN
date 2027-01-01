import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.models = []

    def _mm32(self, a, b):
        if a.dtype == torch.float16:
            return torch.mm(a, b, out_dtype=torch.float32)
        return torch.mm(a, b)

    def _unit(self, x, dim=-1):
        return x * torch.rsqrt(x.square().sum(dim, keepdim=True).clamp_min_(1e-12))

    def _sample(self, x, count):
        if x.shape[0] <= count:
            return x
        idx = torch.randperm(x.shape[0], device=self.device, generator=self.rng)[:count]
        return x.index_select(0, idx)

    def _pca(self, x, dims):
        n, d = x.shape
        mean = x.float().mean(0)
        cov = torch.zeros((d, d), device=self.device, dtype=torch.float32)
        for i in range(0, n, 8192):
            z = (x[i:i + 8192].float() - mean).to(self.dtype)
            cov.add_(self._mm32(z.T, z))
        cov.div_(max(n - 1, 1))
        cov = (cov + cov.T) * 0.5
        vals, vecs = torch.linalg.eigh(cov)
        dims = min(dims, d)
        vals = vals[-dims:].flip(0).clamp_min_(1e-10)
        vecs = vecs[:, -dims:].flip(1).contiguous()
        return mean, vals, vecs

    def _spatial(self, h, out, kind):
        key = (h, out, kind)
        if key in self.spatial:
            return self.spatial[key]
        t = torch.arange(h, device=self.device, dtype=torch.float32)
        if kind == "down":
            centers = (torch.arange(out, device=self.device).float() + 0.5) * h / out - 0.5
            distance = (centers[:, None] - t[None, :]).abs()
            a = (2.0 - distance).clamp_min(0)
            a = a / a.sum(1, keepdim=True)
        elif kind == "grid":
            centers = (torch.arange(out, device=self.device).float() + 0.5) * h / out - 0.5
            distance = (centers[:, None] - t[None, :]).abs()
            a = (1.0 - distance / (1.15 * h / out)).clamp_min(0)
            a = a / a.sum(1, keepdim=True)
        else:
            pos = (t + 0.5) / h
            left = (1.5 - 2.0 * pos).clamp(0, 1)
            a = torch.stack([left, 1.0 - left])
            a = a / a.sum(1, keepdim=True)
        mat = (a[:, None, :, None] * a[None, :, None, :]).reshape(-1, h * h)
        if kind == "regions":
            global_pool = torch.full((1, h * h), 1.0 / (h * h), device=self.device)
            mat = torch.cat([global_pool, mat], 0)
        mat = mat.to(self.dtype).contiguous()
        self.spatial[key] = mat
        return mat

    def _indices(self, h, width):
        key = (h, width)
        if key in self.indices:
            return self.indices[key]
        r = width // 2
        t = torch.arange(-r, h + r, device=self.device)
        t = torch.where(t < 0, -t, t)
        t = torch.where(t >= h, 2 * h - 2 - t, t)
        self.indices[key] = t
        return t

    def _patches(self, x, width):
        b, h, _, c = x.shape
        ix = self._indices(h, width)
        pad = x.index_select(1, ix).index_select(2, ix)
        stride = pad.stride()
        patches = pad.as_strided(
            (b, h, h, width, width, c),
            (stride[0], stride[1], stride[2], stride[1], stride[2], stride[3])
        )
        return patches.reshape(b * h * h, width * width * c)

    def _build_views(self):
        specs = [
            (1.0, 0.0, 0.0, 0.32),
            (1.0, -2.0, -2.0, 0.095),
            (1.0, -2.0, 2.0, 0.095),
            (1.0, 2.0, -2.0, 0.095),
            (1.0, 2.0, 2.0, 0.095),
            (0.865, 0.0, 0.0, 0.18),
            (1.115, 0.0, 0.0, 0.12),
        ]
        t = torch.arange(32, device=self.device, dtype=torch.float32)
        mats_y, mats_x, weights = [], [], []
        for scale, dy, dx, weight in specs:
            for flip in (False, True):
                y = (t - 15.5) * scale + 15.5 + dy
                x = (t - 15.5) * scale + 15.5 + dx
                if flip:
                    x = 31.0 - x
                y = 31.0 - (y.abs() - 31.0).abs()
                x = 31.0 - (x.abs() - 31.0).abs()
                my = (1.0 - (y[:, None] - t[None, :]).abs()).clamp_min(0)
                mx = (1.0 - (x[:, None] - t[None, :]).abs()).clamp_min(0)
                mats_y.append(my)
                mats_x.append(mx)
                weights.append(weight * 0.5)
        self.view_y = torch.stack(mats_y).to(self.dtype)
        self.view_x = torch.stack(mats_x).transpose(1, 2).contiguous().to(self.dtype)
        self.view_weights = torch.tensor(weights, device=self.device, dtype=torch.float32)
        self.nviews = len(weights)

    def _augment(self, x):
        b = x.shape[0]
        x = x.to(self.dtype).mul_(1.0 / 255.0)
        x = x.permute(0, 3, 1, 2).unsqueeze(1)
        y = torch.matmul(self.view_y[None, :, None], x)
        y = torch.matmul(y, self.view_x[None, :, None])
        return y.permute(0, 1, 3, 4, 2).reshape(b * self.nviews, 32, 32, 3)

    def _preprocess(self, x, mode):
        x = x.float()
        lum = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])
        mean = lum.mean((1, 2), keepdim=True)
        scale = torch.rsqrt((lum - mean).square().mean((1, 2), keepdim=True) + 0.012)
        color = (x - mean[..., None]) * scale[..., None]
        gray = (lum - mean) * scale
        ix = self._indices(32, 3)
        p = gray.index_select(1, ix).index_select(2, ix)
        gx = (p[:, 1:-1, 2:] - p[:, 1:-1, :-2]) * 0.5
        gy = (p[:, 2:, 1:-1] - p[:, :-2, 1:-1]) * 0.5
        smooth = (
            p[:, :-2, :-2] + p[:, :-2, 2:] + p[:, 2:, :-2] + p[:, 2:, 2:]
            + 2.0 * (p[:, 1:-1, :-2] + p[:, 1:-1, 2:]
                     + p[:, :-2, 1:-1] + p[:, 2:, 1:-1])
            + 4.0 * gray
        ) * (1.0 / 16.0)
        if mode == 0:
            result = color - 0.72 * smooth[..., None]
        elif mode == 1:
            chroma1 = color[..., 0] - color[..., 1]
            chroma2 = color[..., 2] - color[..., 1]
            result = torch.stack([
                gray - 0.45 * smooth, 0.65 * chroma1, 0.65 * chroma2
            ], -1)
        elif mode == 2:
            a = (gx + gy) * 0.70710678
            b = (gx - gy) * 0.70710678
            directions = torch.stack([gx, a, gy, -b, -gx, -a, -gy, b], -1)
            directions = directions.clamp_min_(0)
            norm = torch.rsqrt(gx.square() + gy.square() + 0.09)
            directions = directions * norm[..., None].sqrt()
            result = torch.cat([directions, 0.24 * color], -1)
        elif mode == 3:
            result = torch.cat([
                color - 0.88 * smooth[..., None],
                gx[..., None], gy[..., None]
            ], -1)
        else:
            result = torch.cat([
                0.45 * color, (gray - smooth)[..., None] * 2.0,
                gx[..., None], gy[..., None]
            ], -1)
        return result.to(self.dtype)

    def _spherical_centers(self, x, k, iterations):
        x = self._unit(x.float()).to(self.dtype)
        n = x.shape[0]
        if n < k:
            idx = torch.randint(n, (k,), device=self.device, generator=self.rng)
        else:
            idx = torch.randperm(n, device=self.device, generator=self.rng)[:k]
        centers = x.index_select(0, idx).contiguous()
        for _ in range(iterations):
            sums = torch.zeros((k, x.shape[1]), device=self.device, dtype=torch.float32)
            for start in range(0, n, 8192):
                z = x[start:start + 8192]
                assignment = (z @ centers.T).argmax(1)
                sums.index_add_(0, assignment, z.float())
            lengths = sums.square().sum(1, keepdim=True)
            empty = lengths[:, 0] < 1e-9
            replacement = torch.randint(n, (k,), device=self.device, generator=self.rng)
            sums = torch.where(empty[:, None], x[replacement].float(), sums)
            centers = self._unit(sums).to(self.dtype)
        return centers

    def _project(self, patches, stage):
        z = (patches - stage["mean"]) @ stage["projection"]
        n2 = z.float().square().sum(-1, keepdim=True)
        u = z * torch.rsqrt(n2.clamp_min(1e-7)).to(self.dtype)
        amplitude = torch.sqrt(n2 / (n2 + stage["contrast"])).to(self.dtype)
        return u, amplitude

    def _responses(self, u, amplitude, stage):
        k = u @ stage["centers"]
        k.sub_(1.0).mul_(stage["gamma"]).exp_()
        k.mul_(amplitude)
        return k

    def _fit_gmm(self, z, k):
        z = self._sample(z, 90000).float()
        mean = z.mean(0)
        std = z.std(0, unbiased=False).clamp_min_(1e-5)
        z = ((z - mean) / std).clamp_(-4.5, 4.5)
        n, d = z.shape
        centers = self._spherical_centers(z, k, 6).float()
        assignment = (z.to(self.dtype) @ centers.to(self.dtype).T).argmax(1)
        counts = torch.zeros(k, device=self.device)
        counts.index_add_(0, assignment, torch.ones(n, device=self.device))
        sums = torch.zeros((k, d), device=self.device)
        sums.index_add_(0, assignment, z)
        mu = sums / counts[:, None].clamp_min(1)
        var = torch.ones_like(mu)
        prior = (counts + 2) / (n + 2 * k)
        z2 = z.square()
        for iteration in range(15):
            inv = var.reciprocal()
            linear = mu * inv
            bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
            scores = z @ linear.T - 0.5 * (z2 @ inv.T)
            scores.add_(bias)
            if iteration < 4:
                scores.mul_(0.75 + 0.0625 * iteration)
            q = scores.softmax(1)
            mass = q.sum(0).clamp_min_(1e-4)
            mu = (q.T @ z) / mass[:, None]
            second = (q.T @ z2) / mass[:, None]
            var = (second - mu.square()).clamp_(0.18, 4.5)
            var.mul_(0.965).add_(0.035)
            prior = (mass + 5.0) / (n + 5.0 * k)
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
        return {
            "mean": mean,
            "std": std,
            "mu": mu,
            "inv": inv,
            "linear": (mu * inv).T.contiguous(),
            "quadratic": (-0.5 * inv).T.contiguous(),
            "bias": bias,
            "prior_scale": torch.rsqrt(prior.clamp_min(1e-5))[:, None],
            "d": d,
            "k": k,
        }

    def _fit_stage(self, x, config):
        width, dims, landmarks, compressed, gamma, whitening, contrast, fv, bilinear = config
        b, h, _, c = x.shape
        samples = []
        per_image = min(h * h, max(12, 100000 // b))
        for start in range(0, b, 96):
            part = x[start:start + 96]
            patches = self._patches(part, width)
            samples.append(self._sample(patches, len(part) * per_image))
        patches = torch.cat(samples, 0)
        del samples
        patches = self._sample(patches, 100000)
        mean, vals, vecs = self._pca(patches, dims)
        ridge = vals.mean() * (0.08 if h == 32 else 0.16)
        factors = (vals + ridge).pow(-0.5 * whitening)
        factors /= torch.sqrt((vals * factors.square()).sum()).clamp_min(1e-7)
        projection = vecs * factors[None, :]
        stage = {
            "width": width,
            "h": h,
            "mean": mean.to(self.dtype),
            "projection": projection.to(self.dtype),
            "gamma": gamma,
            "contrast": contrast,
            "bilinear": bilinear,
            "compressed": compressed,
        }
        u, amp = self._project(patches, stage)
        del patches
        centers = self._spherical_centers(
            self._sample(u, 65536), landmarks, 9 if h >= 16 else 7
        )
        stage["centers"] = centers.T.contiguous()
        if fv is not None:
            fd, fk = fv
            fd = min(fd, u.shape[1])
            stage["gmm"] = self._fit_gmm(u[:, :fd].float() * amp.float(), fk)
        else:
            stage["gmm"] = None
        gram = self._mm32(centers, centers.T)
        gram.sub_(1.0).mul_(gamma).exp_()
        gram = (gram + gram.T) * 0.5
        eig, vectors = torch.linalg.eigh(gram)
        invsqrt = (vectors * (eig.clamp_min(0) + 0.025).rsqrt()[None, :]) @ vectors.T
        stage["inverse"] = invsqrt.to(self.dtype)
        count = min(40000, len(u))
        responses = []
        for start in range(0, count, 4096):
            k = self._responses(u[start:start + 4096], amp[start:start + 4096], stage)
            responses.append(k @ stage["inverse"])
        features = torch.cat(responses)
        del responses, u, amp
        if compressed:
            center, values, basis = self._pca(features, compressed)
            stage["center"] = center.to(self.dtype)
            factor = (values + values.mean() * 0.2).pow(-0.12)
            factor /= torch.sqrt((values * factor.square()).mean()).clamp_min(1e-6)
            factor = factor.clamp_max(5000.0)
            compact = basis * factor[None, :]
            stage["compact"] = (invsqrt @ compact).to(self.dtype)
            stage["compact_bias"] = (center @ compact).to(self.dtype)
            if bilinear:
                bd = min(bilinear, compact.shape[1])
                stage["tri"] = torch.triu_indices(bd, bd, device=self.device)
                stage["bilinear"] = bd
        else:
            stage["center"] = features.float().mean(0).to(self.dtype)
        return stage

    def _advance(self, x, stage):
        b, h, _, _ = x.shape
        p = self._patches(x, stage["width"])
        u, amplitude = self._project(p, stage)
        del p
        k = self._responses(u, amplitude, stage)
        compact = k @ stage["compact"]
        compact.sub_(stage["compact_bias"])
        compact = compact.reshape(b, h * h, -1)
        pool = self._spatial(h, h // 2, "down")
        return (pool @ compact).reshape(b, h // 2, h // 2, -1)

    def _fit_model(self, images, mode):
        if mode == 0:
            conf = [
                (3, 27, 256, 128, 3.4, 0.86, 0.14, None, 64),
                (3, 320, 768, 192, 4.3, 0.52, 0.12, (64, 64), 96),
                (3, 448, 1536, 256, 4.8, 0.44, 0.10, (80, 80), 128),
                (3, 512, 2048, 0, 4.8, 0.34, 0.08, None, 0),
            ]
        elif mode == 1:
            conf = [
                (5, 72, 320, 128, 4.1, 0.91, 0.12, None, 64),
                (3, 320, 768, 192, 4.8, 0.58, 0.10, (64, 64), 96),
                (3, 448, 1536, 256, 5.1, 0.45, 0.10, (80, 80), 128),
                (3, 512, 2048, 0, 5.0, 0.38, 0.08, None, 0),
            ]
        elif mode == 2:
            conf = [
                (3, 80, 320, 128, 3.0, 0.65, 0.16, None, 64),
                (3, 320, 768, 192, 3.8, 0.47, 0.13, (64, 64), 96),
                (3, 448, 1536, 256, 4.3, 0.40, 0.10, (80, 80), 128),
                (3, 512, 2048, 0, 4.5, 0.32, 0.08, None, 0),
            ]
        elif mode == 3:
            conf = [
                (5, 96, 384, 128, 5.0, 0.78, 0.07, None, 64),
                (3, 384, 768, 192, 5.7, 0.60, 0.07, (64, 64), 96),
                (3, 512, 1536, 256, 5.8, 0.49, 0.08, (80, 80), 128),
                (3, 640, 2048, 0, 5.4, 0.39, 0.07, None, 0),
            ]
        else:
            conf = [
                (3, 54, 320, 128, 2.7, 0.72, 0.25, None, 64),
                (3, 320, 768, 192, 3.4, 0.38, 0.18, (64, 64), 96),
                (3, 448, 1536, 256, 3.8, 0.31, 0.14, (80, 80), 128),
                (3, 512, 2048, 0, 4.0, 0.28, 0.10, None, 0),
            ]
        subset = self._sample(images, min(len(images), 1536))
        x = subset.to(self.dtype).mul_(1.0 / 255.0)
        flip = torch.rand(len(x), device=self.device, generator=self.rng) < 0.5
        x[flip] = x[flip].flip(2)
        x = self._preprocess(x, mode)
        stages = []
        for i, cfg in enumerate(conf):
            stage = self._fit_stage(x, cfg)
            stages.append(stage)
            if i < len(conf) - 1:
                x = torch.cat([
                    self._advance(x[start:start + 96], stage)
                    for start in range(0, len(x), 96)
                ], 0)
        return {"mode": mode, "stages": stages}

    def _normalize_regions(self, x, power):
        x = x.float()
        if power == 0.5:
            x = x.sign() * x.abs().sqrt()
        elif power != 1.0:
            x = x.sign() * x.abs().pow(power)
        x = self._unit(x)
        if x.shape[1] == 5:
            x[:, 0].mul_(1.4)
        return self._unit(x.flatten(1))

    def _fisher(self, u, amplitude, g, b, h):
        d = g["d"]
        k = g["k"]
        x = u[:, :d].float() * amplitude.float()
        x = ((x - g["mean"]) / g["std"]).clamp_(-4.5, 4.5)
        x2 = x.square()
        logits = x @ g["linear"]
        logits.addmm_(x2, g["quadratic"])
        logits.add_(g["bias"])
        q = logits.softmax(1).reshape(b, h * h, k).to(self.dtype)
        data = torch.cat([x, x2], 1).reshape(b, h * h, 2 * d).to(self.dtype)
        spatial = self._spatial(h, 2, "regions")
        weighted = q[:, None, :, :] * spatial[None, :, :, None]
        mass = weighted.float().sum(2).unsqueeze(-1)
        moments = torch.matmul(weighted.transpose(2, 3), data[:, None]).float()
        first = moments[..., :d]
        second = moments[..., d:]
        mu = g["mu"]
        inv = g["inv"]
        residual = first - mass * mu
        f1 = residual * inv.sqrt()
        f2 = ((second - 2.0 * first * mu + mass * mu.square()) * inv - mass) * 0.70710678
        fv = torch.cat([f1, f2], -1) * g["prior_scale"]
        fv = fv.flatten(2)
        return self._normalize_regions(fv, 0.5)

    def _covariance(self, compact, stage, b, h):
        d = stage["bilinear"]
        x = compact[:, :, :d].contiguous()
        spatial = self._spatial(h, 2, "regions")
        weighted = x[:, None] * spatial[None, :, :, None]
        cov = torch.matmul(weighted.transpose(2, 3), x[:, None])
        tri = stage["tri"]
        z = cov[:, :, tri[0], tri[1]]
        return self._normalize_regions(z, 0.5)

    def _aggregate(self, features, batch, weight):
        d = features.shape[1]
        features = features.reshape(batch, self.nviews, d)
        avg = torch.matmul(self.view_weights, features)
        return (self._unit(avg) * math.sqrt(weight)).to(self.dtype)

    def _encode(self, images, model):
        batch = images.shape[0]
        x = self._preprocess(self._augment(images), model["mode"])
        b = x.shape[0]
        output = []
        for i, stage in enumerate(model["stages"]):
            h = stage["h"]
            patches = self._patches(x, stage["width"])
            u, amplitude = self._project(patches, stage)
            del patches, x
            if stage["gmm"] is not None:
                fv = self._fisher(u, amplitude, stage["gmm"], b, h)
                output.append(self._aggregate(fv, batch, 0.95 if i == 1 else 1.35))
                del fv
            k = self._responses(u, amplitude, stage)
            del u, amplitude
            if i >= 1:
                if i == 3:
                    pool = self._spatial(h, 2, "regions")
                else:
                    pool = self._spatial(h, 4, "grid")
                pooled = pool @ k.reshape(b, h * h, -1)
                means = pooled @ stage["inverse"]
                means = means - stage["center"]
                means = self._normalize_regions(means, 0.72)
                output.append(self._aggregate(means, batch, (0.0, 0.85, 1.65, 1.4)[i]))
                del pooled, means
            if stage["compressed"]:
                compact = k @ stage["compact"]
                compact.sub_(stage["compact_bias"])
                compact = compact.reshape(b, h * h, -1)
                del k
                if stage["bilinear"]:
                    cov = self._covariance(compact, stage, b, h)
                    output.append(self._aggregate(cov, batch, (0.40, 0.90, 1.45)[i]))
                    del cov
                pool = self._spatial(h, h // 2, "down")
                x = (pool @ compact).reshape(b, h // 2, h // 2, -1)
                del compact
            else:
                del k
        return torch.cat(output, 1).mul_(1.0 / math.sqrt(8.95))

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _feature_dim(self, model):
        d = 0
        for i, stage in enumerate(model["stages"]):
            g = stage["gmm"]
            if g is not None:
                d += 5 * 2 * g["d"] * g["k"]
            if i >= 1:
                d += (5 if i == 3 else 16) * stage["centers"].shape[1]
            if stage["compressed"] and stage["bilinear"]:
                d += 5 * stage["tri"].shape[1]
        return d

    def _allocate_bank(self, n, d):
        tile = 8192
        bank = []
        if self.device.type == "cuda":
            self._sync()
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024**3, math.ceil(0.10 * total))
            workspace = 5 * 1024**3
            available = max(0, free - reserve - workspace)
            bytes_per_row = d * 2
            gpu_rows = min(n, available // bytes_per_row)
        else:
            gpu_rows = n
        for start in range(0, n, tile):
            rows = min(tile, n - start)
            device = self.device if start + rows <= gpu_rows else torch.device("cpu")
            bank.append(torch.empty((rows, d), device=device, dtype=self.dtype))
        return bank

    def _fill_bank(self, images, model, bank=None):
        n = len(images)
        step = self.batch_size
        if bank is None:
            bank = self._allocate_bank(n, self._feature_dim(model))
        offset = 0
        for block in bank:
            rows = len(block)
            for start in range(0, rows, step):
                end = min(start + step, rows)
                z = self._encode(images[offset + start:offset + end], model)
                block[start:end].copy_(z)
                del z
            offset += rows
        return bank

    def _add_gram(self, gram, bank):
        d = bank[0].shape[1]
        feature_tile = 24576
        row = 0
        for i, a in enumerate(bank):
            col = 0
            for j in range(i + 1):
                b = bank[j]
                sub = gram[row:row + len(a), col:col + len(b)]
                for start in range(0, d, feature_tile):
                    aa = a[:, start:start + feature_tile].to(self.device)
                    if i == j:
                        bb = aa
                    else:
                        bb = b[:, start:start + feature_tile].to(self.device)
                    sub.add_(self._mm32(aa, bb.T))
                    del aa, bb
                if i != j:
                    gram[col:col + len(b), row:row + len(a)].copy_(sub.T)
                col += len(b)
            row += len(a)

    def _ridge(self, kernel, targets, ridge):
        n = kernel.shape[0]
        diagonal = kernel.diagonal()
        diagonal.add_(ridge)
        factor = torch.linalg.cholesky(kernel)
        diagonal.sub_(ridge)
        rhs = torch.cat([targets, torch.ones((n, 1), device=self.device)], 1)
        intermediate = torch.linalg.solve_triangular(factor, rhs, upper=False)
        solution = torch.linalg.solve_triangular(factor.T, intermediate, upper=True)
        intercept = solution[:, :-1].sum(0) / solution[:, -1].sum()
        alpha = solution[:, :-1] - solution[:, -1:] * intercept
        return alpha, intercept

    def _select_ridge(self, gram, targets):
        n = len(targets)
        if n < 1000:
            return 0.08
        nt = min(13500, int(n * 0.76))
        nv = min(3500, n - nt)
        order = torch.randperm(n, device=self.device, generator=self.rng)
        tr = order[:nt]
        va = order[nt:nt + nv]
        kt = gram[tr[:, None], tr[None, :]].contiguous()
        kv = gram[va[:, None], tr[None, :]].contiguous()
        yt = targets[tr]
        yv = targets[va]
        candidates = (0.004, 0.015, 0.045, 0.12, 0.30, 0.75)
        errors = []
        for ridge in candidates:
            alpha, intercept = self._ridge(kt, yt, ridge)
            pred = kv @ alpha + intercept
            error = (pred - yv).square().sum(1).mean()
            errors.append(error)
        best = int(torch.stack(errors).argmin().item())
        return candidates[best]

    def _primal(self, bank, alpha):
        d = bank[0].shape[1]
        result = torch.zeros((d, alpha.shape[1]), device=self.device, dtype=torch.float32)
        offset = 0
        for block in bank:
            coefficients = alpha[offset:offset + len(block)]
            for j in range(0, d, 4096):
                features = block[:, j:j + 4096].to(self.device).float()
                result[j:j + features.shape[1]].addmm_(features.T, coefficients)
                del features
            offset += len(block)
        return result

    def _prepare_ridge_memory(self, bank, n):
        if self.device.type != "cuda":
            return
        self._sync()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(self.device)
        reserve = max(4 * 1024**3, math.ceil(0.10 * total))
        required = reserve + 4 * n * n + 2 * 1024**3
        for i in range(len(bank) - 1, -1, -1):
            if free >= required:
                break
            if bank[i].device.type == "cuda":
                bank[i] = bank[i].cpu()
                torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.perf_counter()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.spatial = {}
        self.indices = {}
        self.models = []
        self._build_views()
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        n = len(images)
        targets = torch.zeros((n, len(self.classes)), device=self.device, dtype=torch.float32)
        label_tensor = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets.scatter_(1, label_tensor[:, None], 1.0)
        self.batch_size = 12 if self.device.type == "cuda" else 2
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024**3, math.ceil(0.10 * total))
            if free - reserve < 29 * 1024**3:
                self.batch_size = 6
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        bank = None
        build_times = []
        encoding_times = []
        modes = (0, 2, 1, 3, 4)
        if self.device.type != "cuda":
            modes = (0,)
        for mode in modes:
            if build_times:
                elapsed = time.perf_counter() - started
                next_build = max(build_times) * 1.25
                revisit = sum(encoding_times) * 1.20
                if elapsed + next_build + revisit + 150.0 > 4080.0:
                    break
            t0 = time.perf_counter()
            model = self._fit_model(images, mode)
            self._sync()
            t1 = time.perf_counter()
            bank = self._fill_bank(images, model, bank)
            self._sync()
            t2 = time.perf_counter()
            self._add_gram(gram, bank)
            self._sync()
            t3 = time.perf_counter()
            self.models.append(model)
            build_times.append(t3 - t0)
            encoding_times.append(t2 - t1)
        count = len(self.models)
        gram.div_(count)
        ridge = self._select_ridge(gram, targets)
        self.ridge = ridge
        self._prepare_ridge_memory(bank, n)
        alpha, self.intercept = self._ridge(gram, targets, ridge)
        alpha.div_(count)
        del gram, targets
        if self.device.type == "cuda":
            self._sync()
            torch.cuda.empty_cache()
        for i in range(count - 1, -1, -1):
            model = self.models[i]
            if i != count - 1:
                bank = self._fill_bank(images, model, bank)
            model["weights"] = self._primal(bank, alpha)
        del bank, alpha, images
        self._sync()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        images = torch.as_tensor(np.ascontiguousarray(x), device=self.device)
        predictions = []
        for start in range(0, len(images), self.batch_size):
            part = images[start:start + self.batch_size]
            scores = self.intercept.expand(len(part), -1).clone()
            for model in self.models:
                features = self._encode(part, model)
                scores.addmm_(features.float(), model["weights"])
            predictions.append(scores.argmax(1))
        indices = torch.cat(predictions).cpu().numpy()
        return self.classes[indices]
