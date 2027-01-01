import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.models = []
        self._graph = None

    @staticmethod
    def _unit(x, dim=-1, eps=1e-8):
        return x / torch.linalg.vector_norm(x, dim=dim, keepdim=True).clamp_min_(eps)

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _empty_cache(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _images(self, x):
        x = np.asarray(x)
        if not x.flags.c_contiguous or any(s < 0 for s in x.strides):
            x = x.copy(order="C")
        return torch.as_tensor(x, device=self.device).float().mul_(1.0 / 255.0)

    def _pca(self, x, dim, floor, power):
        x = x.float()
        mean = x.mean(0)
        d = x.shape[1]
        cov = torch.zeros((d, d), device=self.device)
        for a in range(0, len(x), 8192):
            z = x[a:a + 8192] - mean
            cov.addmm_(z.T, z)
            del z
        cov.div_(max(1, x.shape[0] - 1))
        values, vectors = torch.linalg.eigh(cov)
        values.clamp_min_(0)
        dim = min(dim, values.numel())
        scale = values.mean().clamp_min(1e-9) * floor
        values = values[-dim:].flip(0)
        vectors = vectors[:, -dim:].flip(1)
        proj = vectors * (values + scale).pow(-power)
        return mean, proj.contiguous()

    def _transform(self, x, pca):
        mean, proj = pca
        return (x.float() - mean) @ proj

    def _kmeans(self, x, k, iterations):
        x = self._unit(x.float()).contiguous()
        n, d = x.shape
        k = min(k, n)
        indices = torch.randperm(n, device=self.device, generator=self.rng)[:k]
        centers = x[indices].clone()
        xh = x.to(self.dtype)
        block = min(8192, max(512, 20000000 // k))
        for _ in range(iterations):
            sums = torch.zeros((k, d), device=self.device)
            counts = torch.zeros(k, device=self.device)
            ch = centers.T.contiguous().to(self.dtype)
            for a in range(0, n, block):
                b = min(a + block, n)
                similarity = xh[a:b] @ ch
                labels = similarity.argmax(1)
                del similarity
                sums.index_add_(0, labels, x[a:b])
                counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
            replacement = torch.randint(n, (k,), device=self.device, generator=self.rng)
            centers = torch.where(
                (counts > 0)[:, None], self._unit(sums), x[replacement]
            )
        return centers.contiguous()

    def _dictionary(self, x, k, iterations, threshold):
        centers = self._kmeans(x, k, iterations)
        covariance = centers.T @ centers / centers.shape[0]
        return {
            "centers": centers.T.contiguous().to(self.dtype),
            "cov": covariance.contiguous(),
            "threshold": threshold,
        }

    def _codes(self, x, dictionary):
        x = self._unit(x.float())
        threshold = ((x @ dictionary["cov"]) * x).sum(-1, keepdim=True)
        threshold.clamp_min_(1e-8).sqrt_().mul_(dictionary["threshold"])
        codes = x.to(self.dtype) @ dictionary["centers"]
        codes.sub_(threshold.to(self.dtype)).clamp_min_(0)
        return codes

    def _fit_gmm(self, x, k):
        x = x.float().contiguous()
        n, d = x.shape
        k = min(k, n)
        init = self._kmeans(x, k, 10)
        radius = torch.linalg.vector_norm(x, dim=1).mean()
        means = init * radius * 0.65
        variance = x.var(0, unbiased=False).clamp_min_(1e-5)
        floor = variance * 0.075 + 1e-6
        var = variance[None, :].expand(k, -1).clone()
        prior = torch.full((k,), 1.0 / k, device=self.device)
        x2 = x.square()
        for iteration in range(19):
            inv = var.reciprocal()
            bias = prior.clamp_min(1e-8).log() - 0.5 * (
                var.log() + means.square() * inv
            ).sum(1)
            logits = x @ (means * inv).T
            logits.addmm_(x2, inv.T, beta=1.0, alpha=-0.5)
            logits.add_(bias)
            if iteration < 3:
                logits.mul_(0.8)
            q = logits.softmax(1)
            mass = q.sum(0).clamp_min_(1e-5)
            means_new = (q.T @ x) / mass[:, None]
            second = (q.T @ x2) / mass[:, None]
            var_new = torch.maximum(second - means_new.square(), floor[None, :])
            alive = mass > 3.0
            means = torch.where(alive[:, None], means_new, means)
            var = torch.where(alive[:, None], var_new, variance[None, :])
            prior = (mass + 2.0) / (mass.sum() + 2.0 * k)
            del logits, q
        inv = var.reciprocal()
        return {
            "means": means,
            "inv": inv,
            "stdinv": inv.sqrt(),
            "w1": (means * inv).T.contiguous(),
            "w2": (-0.5 * inv).T.contiguous(),
            "bias": prior.log() - 0.5 * (
                var.log() + means.square() * inv
            ).sum(1),
            "scale": prior.rsqrt(),
        }

    def _spatial(self, side, grids):
        t = (torch.arange(side, device=self.device, dtype=torch.float32) + 0.5) / side
        matrices = []
        weights = []
        for grid, total_weight in grids:
            if grid == 1:
                axis = torch.ones((1, side), device=self.device)
            else:
                centers = (torch.arange(grid, device=self.device) + 0.5) / grid
                dist = (t[None, :] - centers[:, None]) * grid
                axis = (1.0 - dist.abs() / 1.18).clamp_min_(0)
            matrix = (axis[:, None, :, None] * axis[None, :, None, :]).reshape(
                grid * grid, side * side
            )
            matrix = matrix / matrix.sum(1, keepdim=True).clamp_min(1e-8)
            matrices.append(matrix)
            weights.extend([math.sqrt(total_weight / (grid * grid))] * (grid * grid))
        return (
            torch.cat(matrices).contiguous(),
            torch.tensor(weights, device=self.device).reshape(1, -1, 1),
        )

    def _raw(self, images, size):
        patches = images.unfold(1, size, 1).unfold(2, size, 1)
        b, h, w = patches.shape[:3]
        patches = patches.contiguous().view(b, h * w, -1)
        patches = patches - patches.mean(-1, keepdim=True)
        energy = patches.square().mean(-1, keepdim=True)
        return patches * (energy + 0.0035).rsqrt()

    def _cell_matrix(self, side, cell, stride, separation):
        out = (side - cell - separation) // stride + 1
        starts = torch.arange(out, device=self.device) * stride
        positions = torch.arange(side, device=self.device)
        axes = []
        for delta in (0, separation):
            left = starts[:, None] + delta
            u = positions[None, :] - left
            a = ((u >= 0) & (u < cell)).float()
            a = a / a.sum(1, keepdim=True)
            axes.append(a)
        matrices = []
        for ay in axes:
            for ax in axes:
                m = ay[:, None, :, None] * ax[None, :, None, :]
                matrices.append(m.reshape(out * out, side * side))
        return torch.cat(matrices).contiguous().to(self.dtype), out

    def _pool_local(self, codes, model):
        b = codes.shape[0]
        pooled = torch.matmul(model["cells"], codes)
        q = model["side"] ** 2
        pooled = pooled.view(b, 4, q, -1).transpose(1, 2).contiguous()
        pooled = pooled.float().clamp_min_(0).sqrt_()
        pooled = self._unit(pooled, dim=-1, eps=1e-6)
        return pooled.flatten(2)

    def _bow(self, images, model):
        raw = self._raw(images, model["size"])
        b, p, _ = raw.shape
        x = self._transform(raw.reshape(b * p, -1), model["base_pca"])
        del raw
        codes = self._codes(x, model["base_dict"]).view(b, p, -1)
        return self._pool_local(codes, model)

    def _hierarchical(self, images, model):
        base = model["source"]
        local = self._bow(images, base)
        b, p, _ = local.shape
        x = self._transform(local.reshape(b * p, -1), base["pca"])
        del local
        codes = self._codes(x, model["mid_dict"]).view(b, p, -1)
        return self._pool_local(codes, model)

    def _sift_matrix(self, cell, stride):
        span = 4 * cell
        out = (32 - span) // stride + 1
        starts = torch.arange(out, device=self.device, dtype=torch.float32) * stride
        t = torch.arange(32, device=self.device, dtype=torch.float32) + 0.5
        centers = starts[:, None] + (torch.arange(4, device=self.device) + 0.5) * cell
        a = (1.0 - (t[None, None, :] - centers[:, :, None]).abs() / cell).clamp_min_(0)
        a = a / a.sum(-1, keepdim=True).clamp_min(1e-8)
        m = a[:, None, :, None, :, None] * a[None, :, None, :, None, :]
        return m.reshape(out * out * 16, 1024).contiguous().to(self.dtype), out

    def _sift(self, images, model):
        b = images.shape[0]
        dx = torch.cat((images[:, :, 1:], images[:, :, -1:]), 2)
        dx = dx - torch.cat((images[:, :, :1], images[:, :, :-1]), 2)
        dy = torch.cat((images[:, 1:], images[:, -1:]), 1)
        dy = dy - torch.cat((images[:, :1], images[:, :-1]), 1)
        strength = dx.square() + dy.square()
        channel = strength.argmax(-1, keepdim=True)
        dx = dx.gather(-1, channel).squeeze(-1)
        dy = dy.gather(-1, channel).squeeze(-1)
        magnitude = (dx.square() + dy.square() + 1e-12).sqrt()
        angle = torch.atan2(dy, dx) * (4.0 / math.pi)
        hist = torch.zeros((b, 32, 32, 16), device=self.device)
        for offset, factor in ((0, 1.0), (8, 2.0)):
            position = angle * factor
            lower = position.floor()
            fraction = position - lower
            lower = lower.long()
            hist.scatter_add_(
                -1, (lower.remainder(8) + offset).unsqueeze(-1),
                (magnitude * (1.0 - fraction)).unsqueeze(-1)
            )
            hist.scatter_add_(
                -1, ((lower + 1).remainder(8) + offset).unsqueeze(-1),
                (magnitude * fraction).unsqueeze(-1)
            )
        rgb = images - images.mean((1, 2), keepdim=True)
        pixels = torch.cat((hist, rgb, images), -1).reshape(b, 1024, 22)
        cells = torch.matmul(model["cells"], pixels.to(self.dtype)).float()
        cells = cells.view(b, model["side"] ** 2, 16, 22)
        hog = cells[..., :16].flatten(2).clamp_min_(0).sqrt_()
        hog = self._unit(hog, eps=1e-6)
        color = cells[..., 16:19]
        absolute = cells[..., 19:22].mean(2) - 0.5
        local = color - color.mean(2, keepdim=True)
        local = local.flatten(2)
        local = local / (local.square().sum(2, keepdim=True) + 0.18).sqrt()
        return torch.cat((hog, local * 0.52, absolute * 0.35), 2)

    def _descriptors(self, images, model):
        kind = model["kind"]
        if kind == "raw":
            return self._raw(images, model["size"])
        if kind == "bow":
            return self._bow(images, model)
        if kind == "hier":
            return self._hierarchical(images, model)
        return self._sift(images, model)

    def _sample(self, images, model, count, batch=32):
        n = len(images)
        p = model["side"] ** 2
        per_image = min(p, max(12, min(80, (count + min(n, 3500) - 1) // min(n, 3500))))
        number = min(n, (count + per_image - 1) // per_image)
        ids = self.npr.permutation(n)[:number]
        result = []
        remaining = count
        for a in range(0, number, batch):
            im = self._images(images[ids[a:a + batch]])
            mask = torch.rand(
                (im.shape[0], 1, 1, 1), device=self.device, generator=self.rng
            ) < 0.5
            im = torch.where(mask, im.flip(2), im)
            desc = self._descriptors(im, model)
            if per_image < p:
                scores = torch.rand(
                    (im.shape[0], p), device=self.device, generator=self.rng
                )
                idx = scores.topk(per_image, dim=1, sorted=False).indices
                desc = desc.gather(1, idx[:, :, None].expand(-1, -1, desc.shape[2]))
            desc = desc.reshape(-1, desc.shape[-1])[:remaining].contiguous()
            result.append(desc.to(self.dtype))
            remaining -= desc.shape[0]
            if remaining <= 0:
                break
        return torch.cat(result).float()

    def _learn(self, images, spec):
        kind, size, cell, separation, words, dim, components, weight = spec
        model = {
            "kind": kind,
            "size": size,
            "weight": weight,
        }
        small = self.small
        if kind == "raw":
            model["side"] = 33 - size
            sample = self._sample(images, model, 112000 if not small else 16000)
            model["pca"] = self._pca(sample, dim, 0.12, 0.5)
            x = self._transform(sample, model["pca"])
            del sample
            model["dict"] = self._dictionary(
                x, words, 17 if not small else 7, 1.52
            )
            del x
            model["gmm"] = None
            model["spatial"] = self._spatial(
                model["side"], ((4, 0.53), (2, 0.34), (1, 0.13))
            )
        else:
            if kind == "bow":
                base = {"kind": "raw", "size": size, "side": 33 - size}
                sample = self._sample(images, base, 90000 if not small else 12000)
                model["base_pca"] = self._pca(
                    sample, min(96, size * size * 3), 0.105, 0.5
                )
                x = self._transform(sample, model["base_pca"])
                del sample
                model["base_dict"] = self._dictionary(
                    x, 768 if not small else 192, 15 if not small else 7, 1.40
                )
                del x
                model["cells"], model["side"] = self._cell_matrix(
                    33 - size, cell, 2, separation
                )
            elif kind == "hier":
                source = next(
                    m for m in self.models
                    if m["kind"] == "bow" and m["size"] == size
                )
                model["source"] = source
                sample = self._sample(images, source, 72000, batch=24)
                x = self._transform(sample, source["pca"])
                del sample
                model["mid_dict"] = self._dictionary(x, 768, 16, 1.55)
                del x
                model["cells"], model["side"] = self._cell_matrix(
                    source["side"], cell, 1, separation
                )
            else:
                model["cells"], model["side"] = self._sift_matrix(cell, 2)
            sample = self._sample(
                images, model, 72000 if not small else 10000,
                batch=16 if kind == "hier" else 24
            )
            model["pca"] = self._pca(
                sample, dim, 0.16 if kind in ("bow", "hier") else 0.12,
                0.38 if kind == "hier" else 0.40
            )
            x = self._transform(sample, model["pca"])
            del sample
            threshold = {"bow": 1.47, "hier": 1.52, "sift": 1.55}[kind]
            model["dict"] = self._dictionary(
                x, words, 16 if not small else 7, threshold
            )
            gd = min(48, x.shape[1])
            model["gd"] = gd
            gx = x[:, :gd].contiguous()
            model["gscale"] = gx.square().mean(0).clamp_min(1e-8).rsqrt()
            gx = gx * model["gscale"]
            model["gmm"] = self._fit_gmm(gx, components)
            del gx, x
            if kind == "hier":
                grids = ((3, 0.37), (2, 0.39), (1, 0.24))
            else:
                grids = ((3, 0.49), (2, 0.35), (1, 0.16))
            model["spatial"] = self._spatial(model["side"], grids)
            model["fv_fraction"] = {
                "bow": 0.32, "hier": 0.27, "sift": 0.38
            }[kind]
        model["pool"] = model["spatial"][0].to(self.dtype)
        model["compact_words"] = min(
            384 if not small else 64, model["dict"]["centers"].shape[1]
        )
        return model

    def _fisher(self, x, model):
        b, p, d = x.shape
        g = model["gmm"]
        k = g["means"].shape[0]
        z = x.reshape(b * p, d)
        z2 = z.square()
        logits = z @ g["w1"]
        logits.addmm_(z2, g["w2"])
        logits.add_(g["bias"])
        q = logits.softmax(1).view(b, p, k)
        spatial, weights = model["spatial"]
        s = spatial.shape[0]
        a = q[:, None, :, :] * spatial[None, :, :, None]
        a = a.transpose(2, 3).reshape(b, s * k, p)
        mass = a.sum(-1).view(b, s, k, 1)
        moments = torch.cat((z, z2), 1).view(b, p, 2 * d)
        stats = torch.bmm(a, moments).view(b, s, k, 2 * d)
        first, second = stats.split(d, dim=-1)
        mu = g["means"]
        residual = first - mass * mu
        second = (second - 2.0 * mu * first + mass * mu.square()) * g["inv"] - mass
        first = residual * g["stdinv"]
        scale = g["scale"].view(1, 1, k, 1)
        fv = torch.cat((first, second * 0.7071067811865476), -1) * scale
        fv = fv.flatten(2)
        fv = fv.sign() * fv.abs().sqrt()
        fv = self._unit(fv, eps=1e-7) * weights
        return fv.flatten(1)

    def _encode(self, images, model):
        b = images.shape[0]
        images = torch.cat((images, images.flip(2)), 0)
        desc = self._descriptors(images, model)
        p = desc.shape[1]
        x = self._transform(desc.flatten(0, 1), model["pca"])
        del desc
        codes = self._codes(x, model["dict"]).view(2 * b, p, -1)
        pooled = torch.matmul(model["pool"], codes).float()
        del codes
        pooled.clamp_min_(0).sqrt_()
        weights = model["spatial"][1]
        pooled = self._unit(pooled, eps=1e-7) * weights
        pooled = pooled[:b] + pooled[b:]
        compact = pooled[:, :, :model["compact_words"]].flatten(1)
        compact = self._unit(compact, eps=1e-7)
        encoded = self._unit(pooled.flatten(1), eps=1e-7)
        if model["gmm"] is not None:
            gx = x[:, :model["gd"]] * model["gscale"]
            gx = gx.view(2 * b, p, model["gd"])
            fv = self._fisher(gx, model)
            fv = self._unit(fv[:b] + fv[b:], eps=1e-7)
            frac = model["fv_fraction"]
            encoded = torch.cat(
                (encoded * math.sqrt(1.0 - frac), fv * math.sqrt(frac)), 1
            )
        return encoded, compact

    def _batch_size(self, model):
        if self.device.type != "cuda":
            return 12
        if model["kind"] == "raw":
            workload = model["side"] ** 2 * model["dict"]["centers"].shape[1]
            return max(12, min(64, 80000000 // max(1, 2 * workload)))
        if model["kind"] == "hier":
            return 20
        if model["kind"] == "bow":
            return 28
        return 48

    def _training_features(self, images, model):
        n = len(images)
        batch = self._batch_size(model)
        blocks = None
        compact = None
        width = 16384 if self.device.type == "cuda" else 4096
        for a in range(0, n, batch):
            b = min(n, a + batch)
            f, c = self._encode(self._images(images[a:b]), model)
            f = f.to(self.dtype)
            c = c.to(self.dtype)
            if blocks is None:
                blocks = [
                    torch.empty((n, min(width, f.shape[1] - j)), dtype=self.dtype)
                    for j in range(0, f.shape[1], width)
                ]
                compact = torch.empty((n, c.shape[1]), dtype=self.dtype)
            j = 0
            for block in blocks:
                w = block.shape[1]
                block[a:b].copy_(f[:, j:j + w].contiguous())
                j += w
            compact[a:b].copy_(c)
            del f, c
        return blocks, compact

    def _accumulate(self, gram, blocks, weight):
        n = gram.shape[0]
        tile = 3072 if self.device.type == "cuda" else 1024
        for i in range(len(blocks)):
            x = blocks[i].to(self.device)
            for a in range(0, n, tile):
                b = min(n, a + tile)
                product = x[a:b] @ x.T
                gram[a:b].add_(product, alpha=weight)
                del product
            del x
            blocks[i] = None

    def _normalize_compact(self, compact, model, scale):
        n = len(compact)
        width = compact.shape[1]
        mean = torch.zeros(width, device=self.device)
        step = 2048
        for a in range(0, n, step):
            h = compact[a:a + step].to(self.device).float()
            mean.add_(h.sum(0))
            del h
        mean.div_(n)
        model["compact_mean"] = mean
        model["compact_scale"] = scale
        for a in range(0, n, step):
            h = compact[a:a + step].to(self.device).float()
            h.sub_(mean)
            h = self._unit(h, eps=1e-7)
            h.mul_(scale)
            compact[a:a + step].copy_(h.to(self.dtype))
            del h

    def _nonlinear_kernel(self, dots):
        dots.clamp_(-1.0, 1.0)
        dots.mul_(1.65).expm1_().mul_(1.0 / math.expm1(1.65))
        return dots

    def _add_nonlinear(self, gram, compact, weights):
        n = gram.shape[0]
        total = sum(weights)
        for i, model in enumerate(self.models):
            self._normalize_compact(
                compact[i], model, math.sqrt(weights[i] / total)
            )
        train = torch.cat(compact, 1)
        compact.clear()
        self._empty_cache()
        width = train.shape[1]
        if self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            available = min(
                11 * 1024 ** 3 - torch.cuda.memory_allocated(self.device),
                free - 4 * 1024 ** 3
            )
            chunk = int((available - 1050000000) // (2 * n))
            chunk = max(2048, min(width, (chunk // 256) * 256))
        else:
            chunk = min(width, 8192)
        if chunk >= width:
            h = train.to(self.device)
            for a in range(0, n, 1024):
                b = min(n, a + 1024)
                dots = (h[a:b] @ h.T).float()
                self._nonlinear_kernel(dots)
                gram[a:b].add_(dots, alpha=self.kernel_weight)
                del dots
            del h
        else:
            row_tile = 3072 if self.device.type == "cuda" else 512
            pieces = [
                train[:, j:j + chunk].contiguous()
                for j in range(0, width, chunk)
            ]
            for a in range(0, n, row_tile):
                b = min(n, a + row_tile)
                dots = torch.zeros((b - a, n), device=self.device)
                for part in pieces:
                    h = part.to(self.device)
                    product = h[a:b] @ h.T
                    dots.add_(product)
                    del product, h
                self._nonlinear_kernel(dots)
                gram[a:b].add_(dots, alpha=self.kernel_weight)
                del dots
            del pieces
        return train

    def _solve(self, gram, targets, ridge):
        n = gram.shape[0]
        gram.diagonal().add_(ridge)
        block = 3072 if self.device.type == "cuda" else 1024
        for a in range(0, n, block):
            b = min(n, a + block)
            diag = gram[a:b, a:b].contiguous()
            lower = torch.linalg.cholesky(diag)
            gram[a:b, a:b].copy_(lower)
            del diag
            if b < n:
                panel = torch.linalg.solve_triangular(
                    lower.T, gram[b:, a:b], upper=True, left=False
                )
                gram[b:, a:b].copy_(panel)
                for i in range(b, n, block):
                    j = min(n, i + block)
                    gram[i:j, b:j].addmm_(
                        panel[i - b:j - b], panel[:j - b].T,
                        beta=1.0, alpha=-1.0
                    )
                del panel
            del lower
        rhs = torch.cat(
            (targets, torch.ones((n, 1), device=self.device)), 1
        )
        for a in range(0, n, block):
            b = min(n, a + block)
            r = rhs[a:b]
            if a:
                r.addmm_(gram[a:b, :a], rhs[:a], beta=1.0, alpha=-1.0)
            r.copy_(torch.linalg.solve_triangular(gram[a:b, a:b], r, upper=False))
        for a in reversed(range(0, n, block)):
            b = min(n, a + block)
            r = rhs[a:b]
            if b < n:
                r.addmm_(gram[b:, a:b].T, rhs[b:], beta=1.0, alpha=-1.0)
            r.copy_(torch.linalg.solve_triangular(gram[a:b, a:b].T, r, upper=True))
        bias = rhs[:, :-1].sum(0) / rhs[:, -1].sum().clamp_min(1e-8)
        alpha = rhs[:, :-1] - rhs[:, -1:] * bias
        return alpha.contiguous(), bias.contiguous()

    def _primal(self, images, model, alpha, weight):
        batch = self._batch_size(model)
        w = None
        for a in range(0, len(images), batch):
            b = min(len(images), a + batch)
            f, c = self._encode(self._images(images[a:b]), model)
            del c
            f = f.to(self.dtype).float()
            if w is None:
                w = torch.zeros(
                    (f.shape[1], alpha.shape[1]), device=self.device
                )
            w.addmm_(f.T, alpha[a:b])
            del f
        model["linear"] = w.mul_(weight).contiguous()

    def _resize_matrix(self, span):
        t = torch.arange(32, device=self.device, dtype=torch.float32)
        source = (t + 0.5) * (span / 32.0) + (32.0 - span) * 0.5 - 0.5
        d = (source[:, None] - t[None, :]).abs()
        inner = ((1.5 * d - 2.5) * d) * d + 1.0
        outer = ((-0.5 * d + 2.5) * d - 4.0) * d + 2.0
        matrix = torch.where(d <= 1.0, inner, torch.where(d < 2.0, outer, 0.0))
        return (matrix / matrix.sum(1, keepdim=True)).contiguous()

    def _zoom(self, images):
        m = self.zoom_matrix
        x = images.permute(0, 3, 1, 2)
        x = torch.matmul(m, x)
        x = torch.matmul(x, m.T)
        return x.permute(0, 2, 3, 1).contiguous().clamp_(0.0, 1.0)

    def _score(self, images):
        if self.use_zoom:
            images = torch.cat((images, self._zoom(images)), 0)
        scores = self.bias[None, :].expand(images.shape[0], -1).clone()
        compact = []
        for model in self.models:
            f, c = self._encode(images, model)
            scores.addmm_(f.to(self.dtype).float(), model["linear"])
            c = c.to(self.dtype).float() - model["compact_mean"]
            c = self._unit(c, eps=1e-7)
            compact.append((c * model["compact_scale"]).to(self.dtype))
        h = torch.cat(compact, 1)
        kernel = (h @ self.train_compact.T).float()
        self._nonlinear_kernel(kernel)
        scores.addmm_(kernel, self.alpha, beta=1.0, alpha=self.kernel_weight)
        if self.use_zoom:
            original, zoomed = scores.chunk(2, dim=0)
            scores = original * 0.76 + zoomed * 0.24
        return scores

    def _prepare_graph(self):
        if self.device.type != "cuda":
            return
        self._static_input = torch.zeros((1, 32, 32, 3), device=self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._score(self._static_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self._sync()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._static_scores = self._score(self._static_input)
            self._static_label = self._static_scores.argmax(1)
        self._graph.replay()
        self._sync()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.backends.cuda.matmul.allow_tf32 = False
        self._graph = None
        self.models = []
        self.train_compact = None
        self._empty_cache()
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.npr = np.random.default_rng(int(seed))
        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        self.classes, inverse = np.unique(labels, return_inverse=True)
        n = len(images)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(self.classes) == 1:
            return self
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        indices = torch.as_tensor(
            np.asarray(inverse, dtype=np.int64).reshape(-1),
            device=self.device,
            dtype=torch.long
        )
        targets.scatter_(1, indices[:, None], 1.0)
        self.small = n < 2000 or self.device.type == "cpu"
        self.use_zoom = not self.small
        self.zoom_matrix = self._resize_matrix(29.0)
        self.kernel_weight = 0.24 if not self.small else 0.20
        if self.small:
            specs = [
                ("raw", 6, 0, 0, 512, 96, 0, 1.0),
                ("bow", 5, 4, 4, 384, 64, 16, 1.2),
                ("sift", 0, 3, 0, 384, 64, 16, 0.9),
            ]
        else:
            specs = [
                ("raw", 6, 0, 0, 6144, 108, 0, 1.08),
                ("bow", 5, 4, 4, 4096, 128, 64, 1.40),
                ("sift", 0, 3, 0, 4096, 96, 64, 1.04),
                ("bow", 4, 6, 6, 4096, 128, 64, 1.28),
                ("hier", 5, 3, 2, 4096, 160, 64, 1.47),
                ("raw", 8, 0, 0, 6144, 160, 0, 0.94),
                ("sift", 0, 4, 0, 4096, 112, 64, 0.94),
                ("bow", 6, 3, 3, 4096, 128, 64, 1.20),
                ("raw", 4, 0, 0, 4096, 48, 0, 0.78),
                ("hier", 4, 2, 2, 4096, 160, 64, 1.24),
            ]
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        compact = []
        weights = []
        replay_estimate = 0.0
        previous_costs = []
        kind_costs = {}
        for spec in specs:
            elapsed = time.monotonic() - started
            if previous_costs:
                typical = max(previous_costs[-4:])
                predicted = kind_costs.get(spec[0], typical) * 1.25
                if spec[0] == "hier" and "hier" not in kind_costs:
                    predicted = typical * 1.65
                if elapsed + replay_estimate + predicted * 2.0 + 320.0 > 4050.0:
                    break
            stage_start = time.monotonic()
            model = self._learn(images, spec)
            self._sync()
            encoding_start = time.monotonic()
            blocks, c = self._training_features(images, model)
            self._sync()
            encoding_time = time.monotonic() - encoding_start
            self._accumulate(gram, blocks, model["weight"])
            del blocks
            self._sync()
            self.models.append(model)
            compact.append(c)
            del c
            weights.append(model["weight"])
            cost = time.monotonic() - stage_start
            previous_costs.append(cost)
            kind_costs[spec[0]] = max(cost, kind_costs.get(spec[0], 0.0))
            replay_estimate += encoding_time * 1.30
            self._empty_cache()
        total = sum(weights)
        linear_weight = 1.0 - self.kernel_weight
        gram.mul_(linear_weight / total)
        train_compact = self._add_nonlinear(gram, compact, weights)
        self._empty_cache()
        ridge = 0.054 if not self.small else 0.12
        self.alpha, self.bias = self._solve(gram, targets, ridge)
        del gram, targets
        self._empty_cache()
        for model in self.models:
            fraction = model["weight"] / total
            self._primal(images, model, self.alpha, linear_weight * fraction)
        self._empty_cache()
        self.train_compact = train_compact.to(self.device)
        del train_compact
        self._prepare_graph()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None, ...]
        n = len(images)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(self.classes) == 1:
            return np.full(n, self.classes[0], dtype=self.classes.dtype)
        if not images.flags.c_contiguous or any(s < 0 for s in images.strides):
            images = images.copy(order="C")
        if self._graph is not None:
            inputs = torch.as_tensor(images, device=self.device)
            if n == 1:
                self._static_input.copy_(inputs)
                self._static_input.mul_(1.0 / 255.0)
                self._graph.replay()
                return self.classes[self._static_label.cpu().numpy()]
            result = torch.empty(n, dtype=torch.long, device=self.device)
            for i in range(n):
                self._static_input.copy_(inputs[i:i + 1])
                self._static_input.mul_(1.0 / 255.0)
                self._graph.replay()
                result[i:i + 1].copy_(self._static_label)
            return self.classes[result.cpu().numpy()]
        result = []
        for i in range(n):
            scores = self._score(self._images(images[i:i + 1]))
            result.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(result)]
