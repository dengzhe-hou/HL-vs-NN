import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.models = []
        self.groups = []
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
        x = x.float()
        mean = x.mean(0)
        x = x - mean
        cov = x.T @ x
        cov.div_(max(1, x.shape[0] - 1))
        values, vectors = torch.linalg.eigh(cov)
        values.clamp_min_(0)
        scale = values.mean().clamp_min(1e-9) * floor
        dim = min(dim, values.numel())
        values = values[-dim:].flip(0)
        vectors = vectors[:, -dim:].flip(1)
        proj = vectors * (values + scale).pow(-power)
        return mean.contiguous(), proj.contiguous()

    @staticmethod
    def _transform(x, pca):
        mean, proj = pca
        return (x.float() - mean) @ proj

    def _kmeans(self, x, k, iterations):
        x = self._unit(x.float()).contiguous()
        n, d = x.shape
        k = min(k, n)
        ids = torch.randperm(n, generator=self.rng, device=self.device)[:k]
        centers = x[ids].clone()
        xh = x.to(self.dtype)
        block = min(8192, max(512, 20000000 // k))
        ones = torch.ones(block, device=self.device)
        for _ in range(iterations):
            sums = torch.zeros((k, d), device=self.device)
            counts = torch.zeros(k, device=self.device)
            ch = centers.T.contiguous().to(self.dtype)
            for a in range(0, n, block):
                b = min(a + block, n)
                sim = xh[a:b] @ ch
                labels = sim.argmax(1)
                sums.index_add_(0, labels, x[a:b])
                counts.index_add_(0, labels, ones[:b - a])
                del sim
            replacement = torch.randint(
                n, (k,), device=self.device, generator=self.rng
            )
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
        init = self._kmeans(x, k, 9)
        radius = torch.linalg.vector_norm(x, dim=1).mean()
        means = init * radius * 0.68
        variance = x.var(0, unbiased=False).clamp_min_(1e-5)
        floor = variance * 0.075 + 1e-6
        var = variance[None].expand(k, -1).clone()
        prior = torch.full((k,), 1.0 / k, device=self.device)
        x2 = x.square()
        for iteration in range(18 if not self.small else 10):
            inv = var.reciprocal()
            bias = prior.clamp_min(1e-8).log() - 0.5 * (
                var.log() + means.square() * inv
            ).sum(1)
            logits = x @ (means * inv).T
            logits.addmm_(x2, inv.T, alpha=-0.5)
            logits.add_(bias)
            if iteration < 3:
                logits.mul_(0.78)
            q = logits.softmax(1)
            mass = q.sum(0).clamp_min_(1e-5)
            means_new = (q.T @ x) / mass[:, None]
            second = (q.T @ x2) / mass[:, None]
            var_new = torch.maximum(
                second - means_new.square(), floor[None]
            )
            alive = mass > 3.0
            means = torch.where(alive[:, None], means_new, means)
            var = torch.where(alive[:, None], var_new, variance[None])
            prior = (mass + 2.0) / (mass.sum() + 2.0 * k)
            del logits, q
        inv = var.reciprocal()
        return {
            "means": means.contiguous(),
            "inv": inv.contiguous(),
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
                centers = (torch.arange(grid, device=self.device) + 0.5) / grid
                dist = (t[None] - centers[:, None]) * grid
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

    def _raw(self, images, size):
        patches = images.unfold(1, size, 1).unfold(2, size, 1)
        b, h, w = patches.shape[:3]
        patches = patches.contiguous().view(b, h * w, -1)
        patches = patches - patches.mean(-1, keepdim=True)
        energy = patches.square().mean(-1, keepdim=True)
        return patches * (energy + 0.0035).rsqrt()

    def _cell_matrix(self, side, cell, stride, separation, grid):
        extent = cell + (grid - 1) * separation
        out = (side - extent) // stride + 1
        starts = torch.linspace(
            0, side - extent, out, device=self.device
        )
        positions = torch.arange(
            side, device=self.device, dtype=torch.float32
        )
        axes = []
        for i in range(grid):
            left = starts[:, None] + i * separation
            u = positions[None] - left
            a = torch.minimum(u + 1.0, cell - u).clamp_(0, 1)
            a = a / a.sum(1, keepdim=True).clamp_min_(1e-8)
            axes.append(a)
        matrices = []
        for ay in axes:
            for ax in axes:
                m = ay[:, None, :, None] * ax[None, :, None, :]
                matrices.append(m.reshape(out * out, side * side))
        return torch.cat(matrices).contiguous().to(self.dtype), out

    def _sift_matrix(self, cell, stride):
        span = 4 * cell
        out = (32 - span) // stride + 1
        starts = torch.linspace(0, 32 - span, out, device=self.device)
        t = torch.arange(32, device=self.device, dtype=torch.float32) + 0.5
        centers = starts[:, None] + (
            torch.arange(4, device=self.device) + 0.5
        ) * cell
        a = (
            1.0 - (t[None, None, :] - centers[:, :, None]).abs() / cell
        ).clamp_min_(0)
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
                -1,
                (lower.remainder(8) + offset).unsqueeze(-1),
                (magnitude * (1.0 - fraction)).unsqueeze(-1),
            )
            hist.scatter_add_(
                -1,
                ((lower + 1).remainder(8) + offset).unsqueeze(-1),
                (magnitude * fraction).unsqueeze(-1),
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

    def _histogram(self, images, model):
        base = model["base"]
        desc = self._descriptors(images, base)
        b, p, _ = desc.shape
        x = self._transform(desc.flatten(0, 1), model["base_pca"])
        del desc
        codes = self._codes(x, model["base_dict"]).view(b, p, -1)
        del x
        pooled = torch.matmul(model["cells"], codes)
        del codes
        q = model["side"] ** 2
        cells = model["grid"] ** 2
        pooled = pooled.view(b, cells, q, -1).transpose(1, 2).contiguous()
        pooled = pooled.float().clamp_min_(0).sqrt_()
        pooled = self._unit(pooled, dim=-1, eps=1e-6)
        return pooled.flatten(2)

    def _descriptors(self, images, model):
        kind = model["kind"]
        if kind == "raw":
            return self._raw(images, model["size"])
        if kind == "sift":
            return self._sift(images, model)
        return self._histogram(images, model)

    def _sample(self, images, model, count, batch=24):
        n = len(images)
        p = model["side"] ** 2
        per_image = min(
            p, max(12, min(80, (count + min(n, 3000) - 1) // min(n, 3000)))
        )
        number = min(n, (count + per_image - 1) // per_image)
        ids = self.npr.permutation(n)[:number]
        result = []
        remaining = count
        for a in range(0, number, batch):
            im = self._images(images[ids[a:a + batch]])
            mask = torch.rand(
                (im.shape[0], 1, 1, 1),
                device=self.device,
                generator=self.rng,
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
            desc = desc.reshape(-1, desc.shape[-1])[:remaining].contiguous()
            result.append(desc.to(self.dtype))
            remaining -= desc.shape[0]
            del desc, im
            if remaining <= 0:
                break
        return torch.cat(result).float()

    def _make_descriptor(self, images, spec):
        kind = spec[0]
        if kind == "raw":
            return {"kind": kind, "size": spec[1], "side": 33 - spec[1]}
        if kind == "sift":
            cells, side = self._sift_matrix(spec[1], spec[2])
            return {"kind": kind, "cells": cells, "side": side}

        _, base_spec, cell, separation, stride, grid, base_words = spec
        base = self._make_descriptor(images, base_spec)
        model = {"kind": "hist", "base": base, "grid": grid}
        sample_count = 12000 if self.small else 80000
        if base["kind"] == "hist":
            sample_count = 10000 if self.small else 56000
        sample = self._sample(
            images, base, sample_count, batch=16 if base["kind"] == "hist" else 24
        )
        if base["kind"] == "raw":
            dim = min(96, 3 * base["size"] ** 2)
            floor, power, threshold = 0.105, 0.5, 1.40
        elif base["kind"] == "sift":
            dim = 96
            floor, power, threshold = 0.13, 0.40, 1.38
        else:
            dim = 128
            floor, power, threshold = 0.17, 0.39, 1.35
        if self.small:
            dim = min(64, dim)
            base_words = min(192, base_words)
        model["base_pca"] = self._pca(sample, dim, floor, power)
        x = self._transform(sample, model["base_pca"])
        del sample
        model["base_dict"] = self._dictionary(
            x, base_words, 7 if self.small else 15, threshold
        )
        del x
        model["cells"], model["side"] = self._cell_matrix(
            base["side"], cell, stride, separation, grid
        )
        return model

    def _old_white(self, sample, dim, raw):
        x = sample.float()
        mean = x.mean(0)
        x = x - mean
        val, vec = torch.linalg.eigh((x.T @ x) / (len(x) - 1))
        if raw:
            proj = (vec * (val.clamp_min(0) + 0.08).rsqrt()) @ vec.T
        else:
            proj = vec[:, -dim:] / (val[-dim:].clamp_min(1e-7) + 0.002).sqrt()
        return mean.contiguous(), proj.contiguous()

    def _learn(self, images, spec):
        descriptor, words, dim, components, weight, fisher_weight = spec
        model = self._make_descriptor(images, descriptor)
        kind = model["kind"]
        if kind == "sift":
            components = 32
        if kind == "sift":
            dim = 24
        model["weight"] = weight
        model["fisher_weight"] = fisher_weight
        if kind == "raw":
            sample = self._sample(
                images, model, 16000 if self.small else 110000, batch=32
            )
            model["pca"] = self._old_white(sample, dim, True)
            x = self._transform(sample, model["pca"])
            del sample
            model["dict"] = self._dictionary(
                x, words, 7 if self.small else 17, 1.52
            )
            del x
            model["gmm"] = None
            model["spatial"] = self._spatial(
                model["side"], ((4, 0.53), (2, 0.34), (1, 0.13))
            )
        else:
            sample = self._sample(
                images, model, 10000 if self.small else 68000,
                batch=16 if kind == "hist" else 32,
            )
            model["pca"] = self._old_white(sample, dim, False) if kind == "sift" else self._pca(
                sample, dim, 0.16 if kind == "hist" else 0.12, 0.40
            )
            x = self._transform(sample, model["pca"])
            del sample
            model["dict"] = self._dictionary(
                x, words, 7 if self.small else 16,
                1.46 if kind == "hist" else 1.54,
            )
            gd = min(48, x.shape[1])
            model["gd"] = gd
            gx = x[:, :gd].contiguous()
            model["gscale"] = gx.square().mean(0).clamp_min(1e-8).rsqrt()
            gx = gx * model["gscale"]
            model["gmm"] = self._fit_gmm(gx, components)
            del gx, x
            if model["side"] >= 8:
                grids = ((3, 0.49), (2, 0.35), (1, 0.16))
            else:
                grids = ((3, 0.38), (2, 0.40), (1, 0.22))
            model["spatial"] = self._spatial(model["side"], grids)
        if kind in ("sift", "raw"):
            side = model["side"]
            pos = torch.arange(side, device=self.device)
            def regions(size):
                bins = pos * size // side
                return torch.stack([
                    ((bins[:, None] == r) & (bins[None] == c)).flatten()
                    for r in range(size) for c in range(size)
                ]).float()
            if kind == "sift":
                masks = torch.cat((regions(1), regions(2)), 0)
                model["spatial"] = (masks, torch.full((1, 5, 1), 1 / math.sqrt(5), device=self.device))
            else:
                masks = regions(4)
                model["hard"] = (masks / masks.sum(1, keepdim=True)).to(self.dtype)
        model["pool"] = model["spatial"][0].to(self.dtype)
        compact_words = 384 if kind == "raw" else 512
        model["compact_words"] = min(
            64 if self.small else compact_words,
            model["dict"]["centers"].shape[1],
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
        logits.add_(g["bias"]).mul_(0.92)
        q = logits.softmax(1).view(b, p, k)
        del logits
        spatial, weights = model["spatial"]
        s = spatial.shape[0]
        a = q[:, None, :, :] * spatial[None, :, :, None]
        a = a.transpose(2, 3).reshape(b, s * k, p)
        mass = a.sum(-1).view(b, s, k, 1)
        moments = torch.cat((z, z2), 1).view(b, p, 2 * d)
        stats = torch.bmm(a, moments).view(b, s, k, 2 * d)
        del a, moments, q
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

    def _encode_raw(self, images, model):
        b = images.shape[0]
        images = torch.cat((images, images.flip(2)), 0)
        desc = self._descriptors(images, model)
        p = desc.shape[1]
        x = self._transform(desc.flatten(0, 1), model["pca"])
        del desc
        codes = self._codes(x, model["dict"]).view(2 * b, p, -1)
        pooled = torch.matmul(model["pool"], codes).float()
        if model["kind"] == "raw":
            means = torch.matmul(model["hard"], codes).flatten(1)
            side = model["side"]
            mid = (side + 1) // 2
            grid = codes.view(2 * b, side, side, -1)
            halves = ((0, mid), (mid, side))
            maxima = torch.cat([grid[:, r:s, t:u].amax((1, 2)) * 0.5
                                for r, s in halves for t, u in halves], 1)
            hard = self._unit(torch.cat((means, maxima), 1).float().clamp_min_(0).sqrt_())
        del codes
        pooled.clamp_min_(0).sqrt_()
        weights = model["spatial"][1]
        pooled = self._unit(pooled, eps=1e-7) * weights
        pooled = pooled[:b] + pooled[b:]
        compact = pooled[:, :, :model["compact_words"]].flatten(1)
        compact = self._unit(compact, eps=1e-7)
        encoded = self._unit(pooled.flatten(1), eps=1e-7)
        if model["kind"] == "raw":
            encoded = (hard[:b] + hard[b:]) * 0.5
        if model["gmm"] is not None:
            gx = x[:, :model["gd"]] * model["gscale"]
            gx = gx.view(2 * b, p, model["gd"])
            fv = self._fisher(gx, model)
            fv = self._unit(fv[:b] + fv[b:], eps=1e-7)
            fw = model["fisher_weight"]
            encoded = torch.cat(
                (encoded * math.sqrt(1.0 - fw), fv * math.sqrt(fw)), 1
            )
            if model["kind"] == "sift":
                encoded = fv
        return encoded, compact

    def _encode(self, images, model):
        f, c = self._encode_raw(images, model)
        f.sub_(model["mean"])
        norm = f.square().sum(1, keepdim=True)
        f.mul_((norm + model["smooth"]).rsqrt())
        f.mul_(model["normalizer"])
        c.sub_(model["compact_mean"])
        c = self._unit(c, eps=1e-7)
        return f, c

    def _batch_size(self, model):
        if self.device.type != "cuda":
            return 8
        if model["kind"] == "raw":
            workload = model["side"] ** 2 * model["dict"]["centers"].shape[1]
            return max(8, min(64, 72000000 // max(1, 2 * workload)))
        if model["kind"] == "hist":
            if model["base"]["kind"] == "hist":
                return 16
            if model["base"]["kind"] == "sift":
                return 20
            return 26
        return 44

    def _fit_center(self, images, model):
        batch = self._batch_size(model)
        number = min(len(images), 256 if self.small else 1536)
        ids = self.npr.permutation(len(images))[:number]
        total_f = None
        total_c = None
        total_energy = torch.zeros((), device=self.device)
        for a in range(0, number, batch):
            im = self._images(images[ids[a:a + batch]])
            f, c = self._encode_raw(im, model)
            if total_f is None:
                total_f = f.sum(0)
                total_c = c.sum(0)
            else:
                total_f.add_(f.sum(0))
                total_c.add_(c.sum(0))
            total_energy.add_(f.square().sum())
            del f, c, im
        model["mean"] = total_f.div_(number)
        model["compact_mean"] = total_c.div_(number)
        energy = (
            total_energy / number - model["mean"].square().sum()
        ).clamp_min_(0.015)
        model["smooth"] = energy * 0.32
        model["normalizer"] = math.sqrt(1.32)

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
        tile = 2048 if self.device.type == "cuda" else 512
        for i in range(len(blocks)):
            x = blocks[i].to(self.device)
            for a in range(0, n, tile):
                b = min(a + tile, n)
                product = x[a:b] @ x.T
                gram[a:b].add_(product, alpha=weight)
                del product
            del x
            blocks[i] = None

    @staticmethod
    def _nonlinear_kernel(dots):
        dots = dots.float()
        quadratic = dots.square()
        dots.sub_(1.0).mul_(1.55).exp_()
        dots.mul_(0.76).add_(quadratic, alpha=0.24)
        return dots

    def _group_plan(self, compact):
        groups = []
        current = []
        width = 0
        limit = 24576 if self.device.type == "cuda" else 8192
        for i, c in enumerate(compact):
            if current and width + c.shape[1] > limit:
                groups.append(current)
                current = []
                width = 0
            current.append(i)
            width += c.shape[1]
        if current:
            groups.append(current)
        return groups

    def _add_nonlinear(self, gram, compact, weights):
        n = gram.shape[0]
        total = sum(weights)
        groups = self._group_plan(compact)
        result = []
        tile = 1024 if self.device.type == "cuda" else 256
        for ids in groups:
            group_weight = sum(weights[i] for i in ids)
            width = sum(compact[i].shape[1] for i in ids)
            h = torch.empty((n, width), device=self.device, dtype=self.dtype)
            start = 0
            for i in ids:
                scale = math.sqrt(weights[i] / group_weight)
                self.models[i]["compact_scale"] = scale
                end = start + compact[i].shape[1]
                h[:, start:end].copy_(compact[i])
                h[:, start:end].mul_(scale)
                start = end
            coefficient = self.kernel_weight * group_weight / total
            for a in range(0, n, tile):
                b = min(n, a + tile)
                dots = self._nonlinear_kernel(h[a:b] @ h.T)
                gram[a:b].add_(dots, alpha=coefficient)
                del dots
            result.append({
                "ids": ids,
                "coefficient": coefficient,
                "width": width,
            })
            del h
            self._empty_cache()
        return result

    def _install_compact(self, compact):
        n = compact[0].shape[0]
        for group in self.groups:
            h = torch.empty(
                (n, group["width"]), device=self.device, dtype=self.dtype
            )
            start = 0
            for i in group["ids"]:
                end = start + compact[i].shape[1]
                h[:, start:end].copy_(compact[i])
                h[:, start:end].mul_(self.models[i]["compact_scale"])
                compact[i] = None
                start = end
            group["train"] = h
        compact.clear()

    def _solve(self, gram, targets, ridge):
        n = gram.shape[0]
        gram.diagonal().add_(ridge)
        block = 2560 if self.device.type == "cuda" else 768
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
                        beta=1.0,
                        alpha=-1.0,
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
            r.copy_(
                torch.linalg.solve_triangular(gram[a:b, a:b], r, upper=False)
            )
        for a in reversed(range(0, n, block)):
            b = min(n, a + block)
            r = rhs[a:b]
            if b < n:
                r.addmm_(gram[b:, a:b].T, rhs[b:], alpha=-1.0)
            r.copy_(
                torch.linalg.solve_triangular(gram[a:b, a:b].T, r, upper=True)
            )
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

    def _prepare_views(self, count):
        self.view_count = count
        if count == 1:
            self.view_weights = torch.ones(1, device=self.device)
            return
        axis = torch.arange(32, device=self.device, dtype=torch.long)
        shifts = ((-1, -1), (-1, 1), (1, -1), (1, 1))
        indices = []
        for dy, dx in shifts:
            y = (axis + dy).abs()
            x = (axis + dx).abs()
            y = torch.minimum(y, 62 - y)
            x = torch.minimum(x, 62 - x)
            indices.append((y[:, None] * 32 + x[None, :]).flatten())
        self.shift_indices = torch.stack(indices).flatten()
        if count == 6:
            t = torch.linspace(1.25, 29.75, 32, device=self.device)
            lo = t.floor().long()
            hi = lo + 1
            delta = t - lo
            self.zoom_lo = lo
            self.zoom_hi = hi
            self.zoom_y = delta.view(1, 32, 1, 1)
            self.zoom_x = delta.view(1, 1, 32, 1)
            weights = (0.40, 0.105, 0.105, 0.105, 0.105, 0.18)
        else:
            weights = (0.48, 0.13, 0.13, 0.13, 0.13)
        self.view_weights = torch.tensor(weights, device=self.device)

    def _views(self, image):
        if self.view_count == 1:
            return image
        shifted = image.reshape(1024, 3).index_select(
            0, self.shift_indices
        ).reshape(4, 32, 32, 3)
        if self.view_count == 5:
            return torch.cat((image, shifted), 0)
        zoom = torch.lerp(
            image.index_select(1, self.zoom_lo),
            image.index_select(1, self.zoom_hi),
            self.zoom_y,
        )
        zoom = torch.lerp(
            zoom.index_select(2, self.zoom_lo),
            zoom.index_select(2, self.zoom_hi),
            self.zoom_x,
        )
        return torch.cat((image, shifted, zoom), 0)

    def _score(self, image):
        images = self._views(image)
        scores = self.bias[None].expand(images.shape[0], -1).clone()
        for group in self.groups:
            compact = []
            for i in group["ids"]:
                model = self.models[i]
                f, c = self._encode(images, model)
                scores.addmm_(f.to(self.dtype).float(), model["linear"])
                compact.append(c.to(self.dtype) * model["compact_scale"])
                del f, c
            h = torch.cat(compact, 1)
            kernel = self._nonlinear_kernel(h @ group["train"].T)
            scores.addmm_(
                kernel, self.alpha, beta=1.0, alpha=group["coefficient"]
            )
            del kernel, h, compact
        return (scores * self.view_weights[:, None]).sum(0, keepdim=True)

    def _capture_graph(self):
        self._static_input = torch.zeros(
            (1, 32, 32, 3), device=self.device
        )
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
        self._graph.replay()
        self._sync()

    def _prepare_graph(self):
        if self.device.type != "cuda":
            self._prepare_views(1)
            return
        self._empty_cache()
        free, _ = torch.cuda.mem_get_info(self.device)
        allocated = torch.cuda.memory_allocated(self.device)
        reserve = 4 * 1024 ** 3
        headroom = min(free - reserve, 11500 * 1024 ** 2 - allocated)
        count = 1
        self._prepare_views(count)
        self._capture_graph()
        if count > 1:
            start = time.monotonic()
            for _ in range(12):
                self._graph.replay()
            self._sync()
            latency = (time.monotonic() - start) / 12.0
            if latency > 0.065:
                self._graph = None
                self._static_scores = None
                self._static_input = None
                self._empty_cache()
                self._prepare_views(1)
                self._capture_graph()

    def _specifications(self):
        if self.small:
            return [
                (("raw", 6), 512, 96, 0, 1.00, 0.0),
                (("hist", ("raw", 5), 4, 4, 2, 2, 192),
                 384, 64, 16, 1.24, 0.38),
                (("sift", 3, 2), 384, 64, 16, 0.98, 0.40),
            ]
        return [
            (("hist", ("raw", 5), 4, 4, 2, 2, 768),
             4608, 128, 64, 1.42, 0.36),
            (("raw", 6), 256, 108, 0, 1.08, 0.0),
            (("hist", ("raw", 4), 6, 6, 2, 2, 768),
             4608, 128, 64, 1.31, 0.36),
            (("hist", ("sift", 2, 1), 4, 4, 2, 2, 640),
             4096, 128, 64, 1.28, 0.34),
            (("raw", 8), 256, 160, 0, 0.94, 0.0),
            (("hist", ("raw", 6), 3, 3, 2, 2, 768),
             4096, 128, 64, 1.20, 0.38),
            (("hist", ("hist", ("raw", 5), 3, 3, 2, 2, 640),
              3, 2, 1, 2, 640),
             4096, 144, 64, 1.35, 0.33),
            (("hist", ("raw", 5), 4, 3, 2, 3, 384),
             4608, 160, 64, 1.27, 0.35),
            (("hist", ("sift", 3, 1), 4, 3, 2, 2, 640),
             4096, 128, 64, 1.18, 0.36),
            (("hist", ("hist", ("raw", 4), 4, 4, 2, 2, 640),
              3, 3, 1, 2, 640),
             4096, 144, 64, 1.25, 0.34),
            (("sift", 2, 2), 4096, 96, 64, 0.87, 0.42),
        ]

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.backends.cuda.matmul.allow_tf32 = False
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.npr = np.random.default_rng(int(seed))
        self._graph = None
        self._static_scores = None
        self._static_input = None
        self.models = []
        self.groups = []
        self.alpha = None
        self.bias = None
        self._empty_cache()

        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        n = len(images)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(labels) != n:
            raise ValueError("Image and label counts must agree.")
        self.classes, inverse = np.unique(labels, return_inverse=True)
        if len(self.classes) == 1:
            return self

        self.small = n < 2000 or self.device.type == "cpu"
        self.kernel_weight = 0.34 if self.small else 0.0
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        indices = torch.as_tensor(
            np.asarray(inverse, dtype=np.int64).reshape(-1),
            device=self.device,
            dtype=torch.long,
        )
        targets.scatter_(1, indices[:, None], 1.0)
        del indices
        specs = [s for s in self._specifications() if s[0][0] != "hist"]
        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        compact = []
        weights = []
        replay_estimate = 0.0
        previous_costs = []
        encoding_costs = []
        compact_width = 0

        for spec in specs:
            elapsed = time.monotonic() - started
            if previous_costs:
                recent_stage = max(previous_costs[-4:])
                recent_encoding = max(encoding_costs[-4:])
                multiplier = 1.45
                if spec[0][0] == "hist" and spec[0][1][0] == "hist":
                    multiplier = 1.95
                predicted = multiplier * (recent_stage + recent_encoding)
                if elapsed + replay_estimate + predicted + 300.0 > 4050.0:
                    break

            expected_width = 8064 if spec[0][0] == "raw" else 7168
            if self.device.type == "cuda" and not self.small:
                projected = (compact_width + expected_width) * n * 2
                if projected > 8500 * 1024 ** 2:
                    break

            stage_start = time.monotonic()
            model = self._learn(images, spec)
            self._fit_center(images, model)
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
            compact_width += c.shape[1]
            weights.append(model["weight"])
            previous_costs.append(time.monotonic() - stage_start)
            encoding_costs.append(encoding_time)
            replay_estimate += encoding_time * 1.28
            del c
            self._empty_cache()

        total = sum(weights)
        gram.mul_((1.0 - self.kernel_weight) / total)
        self.groups = self._add_nonlinear(gram, compact, weights)
        self._empty_cache()
        host = gram.cpu()
        del gram
        self._empty_cache()
        rng = np.random.default_rng(seed)
        rng.choice(n, min(1600, n), replace=False)
        train, val = [], []
        flat = np.asarray(inverse).reshape(-1)
        for c in range(len(self.classes)):
            idx = np.flatnonzero(flat == c)
            rng.shuffle(idx)
            m = min(max(1, len(idx) // 10), max(0, len(idx) - 1))
            train.append(idx[m:])
            val.append(idx[:m])
        tr = np.concatenate(train)
        va = np.concatenate(val)
        rng.shuffle(tr)
        tr_cpu = torch.as_tensor(tr)
        va_cpu = torch.as_tensor(va)
        yt = targets[tr]
        yv = targets[va]
        best = (-1, -float("inf"))
        for reg in (3.0, 0.3, 30.0):
            if best[0] >= 0 and time.monotonic() - started > 3200:
                break
            sub = torch.empty((len(tr), len(tr)), device=self.device)
            for i in range(0, len(tr), 512):
                sub[i:i+512].copy_(host.index_select(0, tr_cpu[i:i+512]).index_select(1, tr_cpu))
            a, b = self._solve(sub, yt, reg)
            del sub
            scores = host.index_select(0, va_cpu).index_select(1, tr_cpu).to(self.device) @ a + b
            rank = (int((scores.argmax(1) == yv.argmax(1)).sum().item()),
                    -float((scores.square() - 2 * scores * yv).sum().item()))
            if rank > best:
                best = rank
                ridge = reg * n / len(tr)
        self.selected_ridge = ridge
        self._empty_cache()
        gram = host.to(self.device)
        del host
        self.alpha, self.bias = self._solve(gram, targets, ridge)
        del gram, targets
        self._empty_cache()

        for model in self.models:
            fraction = model["weight"] / total
            self._primal(
                images, model, self.alpha,
                (1.0 - self.kernel_weight) * fraction,
            )
        self._empty_cache()
        self._install_compact(compact)
        self._prepare_graph()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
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
                result[i:i + 1].copy_(self._static_scores.argmax(1))
            return self.classes[result.cpu().numpy()]
        result = []
        for i in range(n):
            scores = self._score(self._images(images[i:i + 1]))
            result.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(result)]
