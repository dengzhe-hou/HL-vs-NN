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
        return x / torch.linalg.vector_norm(
            x, dim=dim, keepdim=True
        ).clamp_min_(eps)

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
        n, d = x.shape
        mean = x.mean(0, dtype=torch.float32)
        cov = torch.zeros((d, d), device=self.device)
        block = max(512, min(16384, 12000000 // d))
        for a in range(0, n, block):
            z = x[a:a + block].float() - mean
            cov.addmm_(z.T, z)
            del z
        cov.div_(max(1, n - 1))
        values, vectors = torch.linalg.eigh(cov)
        values.clamp_min_(0)
        scale = values.mean().clamp_min(1e-9) * floor
        dim = min(dim, d)
        values = values[-dim:].flip(0)
        vectors = vectors[:, -dim:].flip(1)
        proj = vectors * (values + scale).pow(-power)
        return mean, proj.contiguous()

    @staticmethod
    def _transform(x, pca):
        mean, proj = pca
        return (x.float() - mean) @ proj

    def _transform_sample(self, x, pca):
        block = max(512, min(16384, 12000000 // x.shape[1]))
        return torch.cat(
            [self._transform(x[a:a + block], pca)
             for a in range(0, len(x), block)],
            0
        )

    def _kmeans(self, x, k, iterations):
        x = self._unit(x.float()).contiguous()
        n, d = x.shape
        k = min(k, n)
        ids = torch.randperm(n, generator=self.rng, device=self.device)[:k]
        centers = x[ids].clone()
        xh = x.to(self.dtype)
        block = min(8192, max(512, 24000000 // k))
        ones = torch.ones(block, device=self.device)
        for _ in range(iterations):
            sums = torch.zeros((k, d), device=self.device)
            counts = torch.zeros(k, device=self.device)
            ch = centers.T.contiguous().to(self.dtype)
            for a in range(0, n, block):
                z = xh[a:a + block]
                similarity = z @ ch
                labels = similarity.argmax(1)
                del similarity
                sums.index_add_(0, labels, x[a:a + block])
                counts.index_add_(0, labels, ones[:len(z)])
            replacement = torch.randint(
                n, (k,), generator=self.rng, device=self.device
            )
            centers = torch.where(
                (counts > 0)[:, None], self._unit(sums), x[replacement]
            )
        return centers.contiguous()

    def _dictionary(self, x, k, iterations, threshold, exponent=1.0):
        centers = self._kmeans(x, k, iterations)
        cov = centers.T @ centers / centers.shape[0]
        return {
            "centers": centers.T.contiguous().to(self.dtype),
            "cov": cov.contiguous(),
            "threshold": threshold,
            "exponent": exponent,
        }

    def _codes(self, x, dictionary):
        x = self._unit(x.float())
        threshold = ((x @ dictionary["cov"]) * x).sum(-1, keepdim=True)
        threshold.clamp_min_(1e-8).sqrt_().mul_(dictionary["threshold"])
        codes = x.to(self.dtype) @ dictionary["centers"]
        codes.sub_(threshold.to(self.dtype)).clamp_min_(0)
        if dictionary["exponent"] == 1.5:
            codes.mul_(codes.sqrt())
        elif dictionary["exponent"] == 2.0:
            codes.square_()
        return codes

    def _fit_gmm(self, x, k):
        x = x.float().contiguous()
        n, d = x.shape
        k = min(k, n)
        init = self._kmeans(x, k, 9)
        radius = torch.linalg.vector_norm(x, dim=1).mean()
        means = init * radius * 0.65
        variance = x.var(0, unbiased=False).clamp_min_(1e-5)
        floor = variance * 0.075 + 1e-6
        var = variance[None, :].expand(k, -1).clone()
        prior = torch.full((k,), 1.0 / k, device=self.device)
        x2 = x.square()
        for iteration in range(18):
            inv = var.reciprocal()
            bias = prior.clamp_min(1e-8).log() - 0.5 * (
                var.log() + means.square() * inv
            ).sum(1)
            logits = x @ (means * inv).T
            logits.addmm_(x2, inv.T, alpha=-0.5)
            logits.add_(bias)
            if iteration < 3:
                logits.mul_(0.8)
            q = logits.softmax(1)
            mass = q.sum(0).clamp_min_(1e-5)
            new_means = (q.T @ x) / mass[:, None]
            second = (q.T @ x2) / mass[:, None]
            new_var = torch.maximum(
                second - new_means.square(), floor[None, :]
            )
            alive = mass > 3.0
            means = torch.where(alive[:, None], new_means, means)
            var = torch.where(alive[:, None], new_var, variance[None, :])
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
        t = (
            torch.arange(side, device=self.device, dtype=torch.float32) + 0.5
        ) / side
        matrices = []
        weights = []
        for grid, total_weight in grids:
            if grid == 1:
                axis = torch.ones((1, side), device=self.device)
            else:
                centers = (
                    torch.arange(grid, device=self.device) + 0.5
                ) / grid
                dist = (t[None, :] - centers[:, None]) * grid
                axis = (1.0 - dist.abs() / 1.18).clamp_min_(0)
            matrix = (
                axis[:, None, :, None] * axis[None, :, None, :]
            ).reshape(grid * grid, side * side)
            matrix = matrix / matrix.sum(1, keepdim=True).clamp_min(1e-8)
            matrices.append(matrix)
            weights.extend(
                [math.sqrt(total_weight / (grid * grid))] * (grid * grid)
            )
        return (
            torch.cat(matrices).contiguous(),
            torch.tensor(weights, device=self.device).reshape(1, -1, 1),
        )

    @staticmethod
    def _raw(images, size):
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
            axis = ((u >= 0) & (u < cell)).float()
            axes.append(axis / axis.sum(1, keepdim=True))
        matrices = []
        for ay in axes:
            for ax in axes:
                m = ay[:, None, :, None] * ax[None, :, None, :]
                matrices.append(m.reshape(out * out, side * side))
        return torch.cat(matrices).contiguous().to(self.dtype), out

    def _bow(self, images, model):
        desc = self._raw(images, model["size"])
        b = images.shape[0]
        for level in model["levels"]:
            p = desc.shape[1]
            x = self._transform(desc.flatten(0, 1), level["pca"])
            del desc
            codes = self._codes(x, level["dict"]).view(b, p, -1)
            del x
            pooled = torch.matmul(level["cells"], codes)
            del codes
            q = level["side"] ** 2
            pooled = pooled.view(b, 4, q, -1).transpose(1, 2).contiguous()
            pooled = pooled.float().clamp_min_(0).sqrt_()
            pooled = self._unit(pooled, dim=-1, eps=1e-6)
            desc = pooled.flatten(2)
            del pooled
        return desc

    def _sift_matrix(self, cell, stride):
        span = 4 * cell
        out = (32 - span) // stride + 1
        starts = (
            torch.arange(out, device=self.device, dtype=torch.float32) * stride
        )
        t = torch.arange(32, device=self.device, dtype=torch.float32) + 0.5
        centers = starts[:, None] + (
            torch.arange(4, device=self.device) + 0.5
        ) * cell
        axis = (
            1.0 - (t[None, None, :] - centers[:, :, None]).abs() / cell
        ).clamp_min_(0)
        axis = axis / axis.sum(-1, keepdim=True).clamp_min(1e-8)
        m = (
            axis[:, None, :, None, :, None]
            * axis[None, :, None, :, None, :]
        )
        return m.reshape(out * out * 16, 1024).contiguous().to(self.dtype), out

    def _sift(self, images, model):
        b = images.shape[0]
        dx = torch.cat((images[:, :, 1:], images[:, :, -1:]), 2)
        dx = dx - torch.cat((images[:, :, :1], images[:, :, :-1]), 2)
        dy = torch.cat((images[:, 1:], images[:, -1:]), 1)
        dy = dy - torch.cat((images[:, :1], images[:, :-1]), 1)
        channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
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
                -1,
                (lower.remainder(8) + offset).unsqueeze(-1),
                (magnitude * (1.0 - fraction)).unsqueeze(-1)
            )
            hist.scatter_add_(
                -1,
                ((lower + 1).remainder(8) + offset).unsqueeze(-1),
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
        local = (color - color.mean(2, keepdim=True)).flatten(2)
        local = local / (local.square().sum(2, keepdim=True) + 0.18).sqrt()
        return torch.cat((hog, local * 0.52, absolute * 0.35), 2)

    def _descriptors(self, images, model):
        if model["kind"] == "raw":
            return self._raw(images, model["size"])
        if model["kind"] in ("bow", "deep"):
            return self._bow(images, model)
        return self._sift(images, model)

    def _sample(self, images, model, count, batch=32):
        n = len(images)
        p = model["side"] ** 2
        per_image = min(
            p, max(12, min(80, (count + min(n, 3500) - 1) // min(n, 3500)))
        )
        number = min(n, (count + per_image - 1) // per_image)
        ids = self.npr.permutation(n)[:number]
        remaining = min(count, number * per_image)
        result = None
        pos = 0
        for a in range(0, number, batch):
            im = self._images(images[ids[a:a + batch]])
            mask = torch.rand(
                (im.shape[0], 1, 1, 1),
                device=self.device,
                generator=self.rng
            ) < 0.5
            im = torch.where(mask, im.flip(2), im)
            desc = self._descriptors(im, model)
            if per_image < p:
                scores = torch.rand(
                    (im.shape[0], p), device=self.device, generator=self.rng
                )
                idx = scores.topk(per_image, dim=1, sorted=False).indices
                desc = desc.gather(
                    1, idx[:, :, None].expand(-1, -1, desc.shape[2])
                )
            desc = desc.reshape(-1, desc.shape[-1])[:remaining]
            if result is None:
                result = torch.empty(
                    (remaining, desc.shape[1]),
                    device=self.device,
                    dtype=self.dtype
                )
            result[pos:pos + len(desc)].copy_(desc)
            pos += len(desc)
            remaining -= len(desc)
            del desc
            if remaining == 0:
                break
        return result

    def _learn_level(self, images, model, cell, separation, stride,
                     words, dim, count, threshold, exponent):
        sample = self._sample(images, model, count, batch=24)
        first = len(model["levels"]) == 0
        pca = self._pca(
            sample, dim, 0.105 if first else 0.16, 0.5 if first else 0.40
        )
        x = self._transform_sample(sample, pca)
        del sample
        dictionary = self._dictionary(
            x, words, 7 if self.small else 14, threshold, exponent
        )
        del x
        cells, side = self._cell_matrix(
            model["side"], cell, stride, separation
        )
        model["levels"].append({
            "pca": pca,
            "dict": dictionary,
            "cells": cells,
            "side": side,
        })
        model["side"] = side

    def _learn(self, images, spec):
        kind, size, cell, separation, words, dim, components, weight = spec
        model = {
            "kind": kind,
            "size": size,
            "weight": weight,
            "levels": [],
        }
        small = self.small
        if kind == "raw":
            model["side"] = 33 - size
            sample = self._sample(
                images, model, 16000 if small else 110000
            )
            model["pca"] = self._pca(sample, dim, 0.12, 0.5)
            x = self._transform_sample(sample, model["pca"])
            del sample
            model["dict"] = self._dictionary(
                x, words, 7 if small else 16, 1.52
            )
            del x
            model["gmm"] = None
            model["spatial"] = self._spatial(
                model["side"], ((4, 0.53), (2, 0.34), (1, 0.13))
            )
        else:
            if kind in ("bow", "deep"):
                model["side"] = 33 - size
                base_words = 192 if small else (512 if kind == "deep" else 768)
                self._learn_level(
                    images, model, cell, separation, 2, base_words,
                    min(96, size * size * 3),
                    12000 if small else 85000, 1.40, 1.0
                )
                if kind == "deep":
                    next_cell = 3 if size == 5 else 2
                    self._learn_level(
                        images, model, next_cell, next_cell, 1,
                        256 if small else 768,
                        80 if small else 160,
                        10000 if small else 56000,
                        1.40, 1.5
                    )
            else:
                model["cells"], model["side"] = self._sift_matrix(cell, 2)
            sample = self._sample(
                images, model,
                10000 if small else (52000 if kind == "deep" else 64000),
                batch=20
            )
            model["pca"] = self._pca(
                sample, dim, 0.16 if kind != "sift" else 0.12,
                0.38 if kind == "deep" else 0.40
            )
            x = self._transform_sample(sample, model["pca"])
            del sample
            threshold = 1.55 if kind == "sift" else 1.47
            if kind == "deep":
                threshold = 1.38
            model["dict"] = self._dictionary(
                x, words, 7 if small else 16, threshold,
                1.5 if kind == "deep" else 1.0
            )
            gd = min(48, x.shape[1])
            model["gd"] = gd
            gx = x[:, :gd].contiguous()
            model["gscale"] = gx.square().mean(0).clamp_min(1e-8).rsqrt()
            gx = gx * model["gscale"]
            model["gmm"] = self._fit_gmm(gx, components)
            del gx, x
            if kind == "deep":
                grids = ((3, 0.40), (2, 0.40), (1, 0.20))
            else:
                grids = ((3, 0.49), (2, 0.35), (1, 0.16))
            model["spatial"] = self._spatial(model["side"], grids)
        model["pool"] = model["spatial"][0].to(self.dtype)
        model["compact_words"] = min(
            64 if small else 320, model["dict"]["centers"].shape[1]
        )
        model["fv_weight"] = 0.32 if kind == "deep" else 0.40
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
        second = (
            second - 2.0 * mu * first + mass * mu.square()
        ) * g["inv"] - mass
        first = residual * g["stdinv"]
        scale = g["scale"].view(1, 1, k, 1)
        fv = torch.cat((first, second * 0.7071067811865476), -1) * scale
        fv = fv.flatten(2)
        fv = fv.sign() * fv.abs().sqrt()
        fv = self._unit(fv, eps=1e-7) * weights
        return fv.flatten(1)

    def _encode(self, images, model, need_compact=True):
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
        compact = None
        if need_compact:
            compact = pooled[:, :, :model["compact_words"]].flatten(1)
            compact = self._unit(compact, eps=1e-7)
        encoded = self._unit(pooled.flatten(1), eps=1e-7)
        del pooled
        if model["gmm"] is not None:
            gx = x[:, :model["gd"]] * model["gscale"]
            gx = gx.view(2 * b, p, model["gd"])
            fv = self._fisher(gx, model)
            fv = self._unit(fv[:b] + fv[b:], eps=1e-7)
            weight = model["fv_weight"]
            encoded = torch.cat(
                (encoded * math.sqrt(1.0 - weight), fv * math.sqrt(weight)), 1
            )
        return encoded, compact

    def _batch_size(self, model):
        if self.device.type != "cuda":
            return 12
        if model["kind"] == "raw":
            workload = model["side"] ** 2 * model["dict"]["centers"].shape[1]
            return max(8, min(64, 76000000 // max(1, 2 * workload)))
        if model["kind"] == "deep":
            return 24
        if model["kind"] == "bow":
            return 28
        return 48

    def _training_features(self, images, model):
        n = len(images)
        batch = self._batch_size(model)
        blocks = None
        compact = None
        width = 12288 if self.device.type == "cuda" else 4096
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
        tile = 2048 if self.device.type == "cuda" else 1024
        for i in range(len(blocks)):
            x = blocks[i].to(self.device)
            for a in range(0, n, tile):
                b = min(n, a + tile)
                product = x[a:b] @ x.T
                gram[a:b].add_(product, alpha=weight)
                del product
            del x
            blocks[i] = None

    def _compact_statistics(self, compact):
        n, d = compact.shape
        mean = torch.zeros(d, device=self.device)
        for a in range(0, n, 1024):
            h = compact[a:a + 1024].to(self.device).float()
            mean.add_(h.sum(0))
        mean.div_(n)
        norm2 = mean.square().sum()
        scale = (1.0 - norm2).clamp_min(0.04).rsqrt()
        return mean, scale

    def _center_compact(self, compact, model):
        mean, scale = self._compact_statistics(compact)
        model["compact_mean"] = mean
        model["compact_norm"] = scale
        for a in range(0, len(compact), 1024):
            h = compact[a:a + 1024].to(self.device).float()
            h.sub_(mean).mul_(scale)
            h = self._unit(h, eps=1e-7)
            compact[a:a + len(h)].copy_(h.to(self.dtype))
        return compact

    @staticmethod
    def _nonlinear_kernel(dots):
        dots.clamp_(-1.0, 1.0)
        quadratic = dots.square()
        dots.sub_(1.0).mul_(1.65).exp_()
        dots.mul_(0.68).add_(quadratic, alpha=0.32)
        return dots

    def _add_nonlinear(self, gram, compact, weights):
        n = gram.shape[0]
        total = sum(weights)
        for i in range(len(compact)):
            fraction = math.sqrt(weights[i] / total)
            compact[i].mul_(fraction)
        train = torch.cat(compact, 1)
        compact.clear()
        self._empty_cache()
        width = train.shape[1]
        if self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            allowed = min(
                11 * 1024 ** 3 - torch.cuda.memory_allocated(self.device),
                free - 4 * 1024 ** 3
            )
            chunk = max(
                1024,
                min(width, int((allowed - 950000000) // (2 * n)))
            )
            if chunk < width:
                chunk = max(1024, (chunk // 256) * 256)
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
            row_tile = 1536
            for a in range(0, n, row_tile):
                b = min(n, a + row_tile)
                dots = torch.zeros((b - a, n), device=self.device)
                for j in range(0, width, chunk):
                    h = train[:, j:j + chunk].contiguous().to(self.device)
                    dots.add_(h[a:b] @ h.T)
                    del h
                self._nonlinear_kernel(dots)
                gram[a:b].add_(dots, alpha=self.kernel_weight)
                del dots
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
                        panel[i - b:j - b],
                        panel[:j - b].T,
                        alpha=-1.0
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
                r.addmm_(gram[a:b, :a], rhs[:a], alpha=-1.0)
            r.copy_(torch.linalg.solve_triangular(
                gram[a:b, a:b], r, upper=False
            ))
        for a in reversed(range(0, n, block)):
            b = min(n, a + block)
            r = rhs[a:b]
            if b < n:
                r.addmm_(gram[b:, a:b].T, rhs[b:], alpha=-1.0)
            r.copy_(torch.linalg.solve_triangular(
                gram[a:b, a:b].T, r, upper=True
            ))
        bias = rhs[:, :-1].sum(0) / rhs[:, -1].sum().clamp_min(1e-8)
        alpha = rhs[:, :-1] - rhs[:, -1:] * bias
        return alpha.contiguous(), bias.contiguous()

    def _primal(self, images, model, alpha, weight):
        batch = self._batch_size(model)
        w = None
        for a in range(0, len(images), batch):
            b = min(len(images), a + batch)
            f, _ = self._encode(
                self._images(images[a:b]), model, need_compact=False
            )
            f = f.to(self.dtype).float()
            if w is None:
                w = torch.zeros(
                    (f.shape[1], alpha.shape[1]), device=self.device
                )
            w.addmm_(f.T, alpha[a:b])
            del f
        model["linear"] = w.mul_(weight).contiguous()

    def _prepare_views(self):
        if self.small:
            views = [(0, 0, 1.0)]
        else:
            views = [
                (0, 0, 0.52),
                (-2, 0, 0.12),
                (2, 0, 0.12),
                (0, -2, 0.12),
                (0, 2, 0.12),
            ]
        coords = torch.arange(32, device=self.device)
        indices = []
        weights = []
        for dy, dx, weight in views:
            y = (coords + dy).abs()
            x = (coords + dx).abs()
            y = torch.minimum(y, 62 - y)
            x = torch.minimum(x, 62 - x)
            indices.append((y[:, None] * 32 + x[None, :]).reshape(-1))
            weights.append(weight)
        self.view_indices = torch.stack(indices).long()
        self.view_weights = torch.tensor(
            weights, device=self.device, dtype=torch.float32
        )
        self.nviews = len(views)

    def _views(self, images):
        return images.reshape(1024, 3)[self.view_indices].reshape(
            self.nviews, 32, 32, 3
        )

    def _score(self, image):
        images = self._views(image)
        scores = self.bias[None, :].expand(self.nviews, -1).clone()
        compact = []
        for model in self.models:
            f, c = self._encode(images, model)
            scores.addmm_(f.to(self.dtype).float(), model["linear"])
            c = c.to(self.dtype).float()
            c.sub_(model["compact_mean"]).mul_(model["compact_norm"])
            c = self._unit(c, eps=1e-7)
            compact.append(c.to(self.dtype) * model["compact_scale"])
            del f, c
        h = torch.cat(compact, 1)
        kernel = (h @ self.train_compact.T).float()
        self._nonlinear_kernel(kernel)
        scores.addmm_(kernel, self.alpha, alpha=self.kernel_weight)
        return self.view_weights[None, :] @ scores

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
            self._static_prediction = self._static_scores.argmax(1)
        self._graph.replay()
        self._sync()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        self._graph = None
        self.models = []
        self.train_compact = None
        self.alpha = None
        self.bias = None
        self._empty_cache()
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.backends.cuda.matmul.allow_tf32 = False

        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.npr = np.random.default_rng(int(seed))
        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        self.classes, inverse = np.unique(labels, return_inverse=True)
        n = len(images)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(labels) != n:
            raise ValueError("Images and labels must have the same length.")
        if len(self.classes) == 1:
            return self

        self.small = n < 2000 or self.device.type == "cpu"
        self.kernel_weight = 0.22 if not self.small else 0.20
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        indices = torch.as_tensor(
            np.asarray(inverse, dtype=np.int64).reshape(-1),
            device=self.device, dtype=torch.long
        )
        targets.scatter_(1, indices[:, None], 1.0)

        if self.small:
            specs = [
                ("raw", 6, 0, 0, 512, 96, 0, 1.0),
                ("bow", 5, 4, 4, 384, 64, 16, 1.2),
                ("sift", 0, 3, 0, 384, 64, 16, 0.9),
            ]
        else:
            specs = [
                ("raw", 6, 0, 0, 6144, 108, 0, 1.10),
                ("bow", 5, 4, 4, 4096, 128, 64, 1.38),
                ("sift", 0, 3, 0, 4096, 96, 64, 1.02),
                ("deep", 5, 3, 3, 4096, 160, 64, 1.52),
                ("bow", 4, 6, 6, 4096, 128, 64, 1.24),
                ("raw", 8, 0, 0, 6144, 160, 0, 0.94),
                ("sift", 0, 4, 0, 4096, 112, 64, 0.92),
                ("bow", 6, 3, 3, 4096, 128, 64, 1.18),
                ("deep", 4, 4, 3, 4096, 160, 64, 1.40),
                ("raw", 4, 0, 0, 4096, 48, 0, 0.80),
            ]

        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        compact = []
        weights = []
        replay_estimate = 0.0
        previous_costs = []
        stage_costs = {}

        for spec in specs:
            elapsed = time.monotonic() - started
            if previous_costs:
                predicted = max(previous_costs[-4:]) * 1.25
                if spec[0] in stage_costs:
                    predicted = max(
                        predicted * 0.75, stage_costs[spec[0]] * 1.25
                    )
                elif spec[0] == "deep":
                    predicted *= 1.45
                if elapsed + replay_estimate + predicted * 2.0 + 330.0 > 4050.0:
                    break

            stage_start = time.monotonic()
            model = self._learn(images, spec)
            self._sync()
            self._empty_cache()
            encoding_start = time.monotonic()
            blocks, c = self._training_features(images, model)
            self._sync()
            encoding_time = time.monotonic() - encoding_start
            self._accumulate(gram, blocks, model["weight"])
            del blocks
            self._empty_cache()
            c = self._center_compact(c, model)
            self._sync()
            self.models.append(model)
            compact.append(c)
            weights.append(model["weight"])
            del c
            cost = time.monotonic() - stage_start
            previous_costs.append(cost)
            stage_costs[spec[0]] = max(stage_costs.get(spec[0], 0.0), cost)
            replay_estimate += encoding_time * 1.25
            self._empty_cache()

        total = sum(weights)
        linear_weight = 1.0 - self.kernel_weight
        gram.mul_(linear_weight / total)
        train_compact = self._add_nonlinear(gram, compact, weights)
        self._empty_cache()

        ridge = 0.058 if n >= 2000 else 0.12
        self.alpha, self.bias = self._solve(gram, targets, ridge)
        del gram, targets
        self._empty_cache()

        for model in self.models:
            fraction = model["weight"] / total
            model["compact_scale"] = math.sqrt(fraction)
            self._primal(images, model, self.alpha, linear_weight * fraction)
            self._empty_cache()

        self.train_compact = train_compact.to(self.device)
        del train_compact
        self._prepare_views()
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
            result = torch.empty(n, dtype=torch.long, device=self.device)
            for i in range(n):
                self._static_input.copy_(inputs[i:i + 1])
                self._static_input.mul_(1.0 / 255.0)
                self._graph.replay()
                result[i:i + 1].copy_(self._static_prediction)
            return self.classes[result.cpu().numpy()]

        result = np.empty(n, dtype=np.int64)
        for i in range(n):
            scores = self._score(self._images(images[i:i + 1]))
            result[i] = scores.argmax(1).item()
        return self.classes[result]
