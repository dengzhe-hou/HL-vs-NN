import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32

    def _unit(self, x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True).clamp_min_(1e-12))

    def _mm(self, a, b):
        if a.is_cuda and a.dtype == torch.float16:
            return torch.mm(a, b, out_dtype=torch.float32)
        return a @ b

    def _bmm(self, a, b):
        if a.is_cuda and a.dtype == torch.float16:
            return torch.bmm(a, b, out_dtype=torch.float32)
        return torch.bmm(a, b)

    def _sample(self, x, count):
        x = x.reshape(-1, x.shape[-1])
        if len(x) <= count:
            return x
        idx = torch.randperm(len(x), generator=self.rng, device=self.device)[:count]
        return x.index_select(0, idx)

    def _pca_fit(self, x, d, whitening=0.32):
        x = x.reshape(-1, x.shape[-1]).float()
        n, f = x.shape
        d = min(d, f, n)
        mean = x.mean(0)
        x = x - mean
        if f <= 1024:
            cov = x.T @ x
            cov.div_(max(n - 1, 1))
            val, vec = torch.linalg.eigh(cov)
            val = val[-d:].flip(0)
            vec = vec[:, -d:].flip(1)
        else:
            rank = min(d + 48, n, f)
            x = x.to(self.storage)
            q = torch.randn(
                f, rank, device=self.device, generator=self.rng
            )
            q = torch.linalg.qr(q, mode="reduced").Q
            for _ in range(4):
                z = self._mm(x, q.to(self.storage))
                z = torch.linalg.qr(z, mode="reduced").Q
                q = self._mm(x.T, z.to(self.storage))
                q = torch.linalg.qr(q, mode="reduced").Q
            z = self._mm(x, q.to(self.storage))
            cov = z.T @ z
            cov.div_(max(n - 1, 1))
            val, vec = torch.linalg.eigh(cov)
            val = val[-d:].flip(0)
            vec = q @ vec[:, -d:].flip(1)
        val = val.clamp_min(val[0].clamp_min(1e-9) * 1e-5)
        scale = (val + 0.015 * val.mean()).pow(-whitening)
        scale = scale * torch.rsqrt((val * scale.square()).mean().clamp_min(1e-12))
        proj = vec * scale[None, :]
        bias = -(mean @ proj)
        return (proj.to(self.storage).contiguous(), bias, d)

    def _pca(self, x, model):
        p, bias, d = model
        shape = x.shape[:-1]
        x = self._mm(x.reshape(-1, x.shape[-1]).to(self.storage), p)
        x.add_(bias)
        energy = x.square().mean(1, keepdim=True)
        x.mul_(torch.rsqrt(0.32 + 0.68 * energy))
        return x.reshape(*shape, d)

    def _gmm_coeff(self, mu, var, weight):
        inv = var.reciprocal()
        coef = torch.cat((mu * inv, -0.5 * inv), dim=1).T.contiguous()
        bias = weight.log() - 0.5 * (var.log() + mu.square() * inv).sum(1)
        return coef, bias

    def _gmm_fit(self, data, k, target):
        x = self._sample(data, 110592).float()
        n, d = x.shape
        k = min(k, n)
        global_mean = x.mean(0)
        global_var = x.var(0, unbiased=False).clamp_min_(0.025)
        ids = torch.randperm(n, device=self.device, generator=self.rng)[:k]
        mu = x[ids].clone()
        x2 = x.square()
        for i in range(15):
            sim = x @ mu.T
            sim.sub_(0.5 * mu.square().sum(1))
            labels = sim.argmax(1)
            counts = torch.bincount(labels, minlength=k).float()
            sums = torch.zeros_like(mu)
            sums.index_add_(0, labels, x)
            new_mu = sums / counts[:, None].clamp_min(1)
            replacement = x[torch.randint(
                n, (k,), generator=self.rng, device=self.device
            )]
            mu = torch.where((counts >= 8)[:, None], new_mu, replacement)

        var = global_var[None, :].expand(k, -1).clone() * 0.65
        weight = torch.full((k,), 1.0 / k, device=self.device)
        xx = torch.cat((x, x2), dim=1)
        for i in range(19):
            coef, bias = self._gmm_coeff(mu, var, weight)
            logits = xx @ coef
            logits.add_(bias)
            if i < 5:
                logits.div_(1.35 - 0.07 * i)
            q = torch.softmax(logits, 1)
            counts = q.sum(0)
            stats = q.T @ xx
            shrink = 12.0
            den = counts[:, None] + shrink
            mu = (stats[:, :d] + shrink * global_mean) / den
            var = (
                (stats[:, d:] + shrink * (global_var + global_mean.square())) / den
                - mu.square()
            )
            var = torch.maximum(var, global_var[None, :] * 0.075 + 0.008)
            var = var * 0.94 + 0.06 * global_var
            weight = (counts + 10.0) / (n + 10.0 * k)

        coef, bias = self._gmm_coeff(mu, var, weight)
        logits = xx[:min(n, 16384)] @ coef + bias
        lo, hi = 0.5, 15.0
        goal = math.log(min(target, max(1.01, k * 0.65)))
        for _ in range(15):
            temp = (lo + hi) * 0.5
            p = torch.softmax(logits / temp, 1)
            entropy = -(p * p.clamp_min(1e-20).log()).sum(1).mean().item()
            if entropy < goal:
                lo = temp
            else:
                hi = temp
        temp = (lo + hi) * 0.5
        prior = torch.softmax(logits / temp, 1).mean(0)
        prior = (0.75 * prior + 0.25 * weight).clamp_min(0.08 / k)
        return {
            "coef": (coef / temp).to(self.storage).contiguous(),
            "bias": bias / temp,
            "mu": mu,
            "invstd": var.rsqrt(),
            "prior": prior,
            "scale": (prior * k).pow(-0.35),
            "k": k,
            "d": d,
        }

    def _grid(self, h):
        a = torch.arange(h, device=self.device, dtype=torch.float32)
        return torch.stack(torch.meshgrid(a, a, indexing="ij"), -1).reshape(-1, 2)

    def _local_pool(self, h, out, sigma, margin):
        x = self._grid(h)
        y = self._grid(out)
        y = y * ((h - 1 - 2 * margin) / max(out - 1, 1)) + margin
        dist = (y[:, None, :] - x[None, :, :]).square().sum(2)
        weights = torch.exp(-dist / (2 * sigma * sigma))
        weights.masked_fill_(dist > (3.0 * sigma) ** 2, 0)
        weights.div_(weights.sum(1, keepdim=True))
        return weights.to(self.storage).contiguous()

    def _spatial_pool(self, h):
        x = (self._grid(h) + 0.5) / h
        anchors = torch.tensor(
            [[0.22, 0.22], [0.22, 0.78],
             [0.78, 0.22], [0.78, 0.78]],
            device=self.device
        )
        r = (x[None, :, :] - anchors[:, None, :]).square().sum(2)
        w = torch.exp(-r / (2 * 0.295 ** 2))
        w = torch.cat((torch.ones_like(w[:1]), w), 0)
        w.div_(w.sum(1, keepdim=True))
        return w.to(self.storage).contiguous()

    def _neighbors(self, h, width, dilation=1, padded=False):
        if padded:
            out = h
            start = -(width // 2)
        else:
            out = h - (width - 1) * dilation
            start = 0
        coords = self._grid(out).long()
        offsets = self._grid(width).long() * dilation + start
        pos = coords[:, None, :] + offsets[None, :, :]
        pos = torch.where(pos < 0, -pos, pos)
        pos = torch.where(pos >= h, 2 * h - 2 - pos, pos)
        idx = pos[..., 0] * h + pos[..., 1]
        return idx.reshape(-1).contiguous(), out, width * width

    def _gather(self, x, neighbors):
        index, out, count = neighbors
        return x.index_select(1, index).reshape(
            len(x), out * out, count * x.shape[-1]
        )

    def _make_front(self, kind):
        angles = torch.arange(16, device=self.device) * (math.pi / 8.0)
        directions = torch.stack((angles.cos(), angles.sin()), 0)
        width = 4 if kind == 0 else 3
        rgb_width = 4 if kind == 0 else 3
        return {
            "kind": kind,
            "directions": directions,
            "neighbors": self._neighbors(16, width, padded=True),
            "rgb_neighbors": self._neighbors(16, rgb_width, padded=True),
            "width": width,
            "rgb_width": rgb_width,
            "grad_idx0": torch.arange(32, device=self.device).sub(1).clamp_min(0),
            "grad_idx1": torch.arange(32, device=self.device).add(1).clamp_max(31),
        }

    def _front(self, images, front):
        b = len(images)
        rgb = images.float()
        if images.dtype == torch.uint8:
            rgb.mul_(1.0 / 255.0)
        lo = front["grad_idx0"]
        hi = front["grad_idx1"]
        dx = rgb.index_select(2, hi) - rgb.index_select(2, lo)
        dy = rgb.index_select(1, hi) - rgb.index_select(1, lo)
        if front["kind"] == 0:
            idx = (dx.square() + dy.square()).argmax(-1, keepdim=True)
            gx = dx.gather(-1, idx).squeeze(-1)
            gy = dy.gather(-1, idx).squeeze(-1)
        else:
            gx = dx[..., 0] * 0.299 + dx[..., 1] * 0.587 + dx[..., 2] * 0.114
            gy = dy[..., 0] * 0.299 + dy[..., 1] * 0.587 + dy[..., 2] * 0.114
        mag = torch.sqrt(gx.square() + gy.square() + 1e-10)
        orient = torch.stack((gx, gy), -1) @ front["directions"]
        orient.sub_(mag[..., None] * 0.895).clamp_min_(0)
        orient.mul_(
            mag[..., None] / orient.sum(-1, keepdim=True).clamp_min_(1e-7)
        )
        unsigned = orient[..., :8] + orient[..., 8:]
        signed = orient.reshape(b, 32, 32, 8, 2).sum(-1)
        hog = torch.cat((unsigned, signed * 0.60), -1)
        hog = hog.reshape(b, 16, 2, 16, 2, 16).mean((2, 4))
        hog = hog.reshape(b, 256, 16)
        hog = self._gather(hog, front["neighbors"])
        hog = hog * torch.rsqrt(hog.square().sum(-1, keepdim=True) + 0.00065)
        hog = hog.clamp_max_(0.26)
        hog = hog * torch.rsqrt(hog.square().sum(-1, keepdim=True) + 0.015)

        raw = rgb.reshape(b, 16, 2, 16, 2, 3)
        cells = raw.mean((2, 4)).reshape(b, 256, 3)
        colors = self._gather(cells, front["rgb_neighbors"])
        colors = colors.reshape(b, 256, -1, 3)
        avg = colors.mean(2, keepdim=True)
        centered = colors - avg
        lum = centered.mean(-1, keepdim=True)
        chroma = centered - lum
        contrast = torch.sqrt(centered.square().mean((2, 3), keepdim=True) + 0.0009)
        norm_rgb = (0.85 * lum + 1.25 * chroma) / contrast
        norm_rgb = norm_rgb.reshape(b, 256, -1)
        norm_rgb = norm_rgb / math.sqrt(norm_rgb.shape[-1])
        avg = avg.squeeze(2)
        gray = avg.mean(-1, keepdim=True)
        absolute = torch.cat(
            ((avg - 0.48) * 0.68, (avg - gray) * 1.8,
             (contrast.reshape(b, 256, 1) - 0.11) * 1.1), -1
        )
        if front["kind"] == 0:
            return torch.cat((hog, 0.64 * norm_rgb, absolute), -1)
        pixels = raw.permute(0, 1, 3, 2, 4, 5).reshape(b, 256, 12)
        pixels = self._gather(pixels, front["rgb_neighbors"])
        pixels = pixels.reshape(b, 256, -1, 3)
        pixels = pixels - pixels.mean(2, keepdim=True)
        pixels = pixels.reshape(b, 256, -1)
        pixels = pixels * torch.rsqrt(
            pixels.square().sum(-1, keepdim=True) + 0.12
        )
        return torch.cat(
            (0.75 * hog, 0.45 * norm_rgb, 0.85 * pixels, 1.15 * absolute), -1
        )

    def _statistics(self, x, gmm):
        b, n, d = x.shape
        xx = torch.cat((x, x.square()), -1)
        logits = self._mm(
            xx.reshape(b * n, 2 * d).to(self.storage), gmm["coef"]
        )
        logits.add_(gmm["bias"])
        q = torch.softmax(logits, 1).reshape(b, n, -1)
        ones = torch.ones((b, n, 1), device=self.device, dtype=x.dtype)
        values = torch.cat((xx, ones), 2).to(self.storage)
        return q.transpose(1, 2).to(self.storage).contiguous(), values

    def _fisher(self, stats, gmm, pool, local=False):
        q, values = stats
        b, k, n = q.shape
        d = gmm["d"]
        r = pool.shape[0]
        weights = q[:, None, :, :] * pool[None, :, None, :]
        moments = self._bmm(weights.reshape(b, r * k, n), values)
        del weights
        moments = moments.reshape(b, r, k, 2 * d + 1)
        count = moments[..., -1:]
        mu = gmm["mu"]
        inv = gmm["invstd"]
        first = moments[..., :d] - count * mu
        second = moments[..., d:2 * d] - (2 * mu) * first - count * mu.square()
        first.mul_(inv)
        second.mul_(inv.square()).sub_(count).mul_(0.70710678)
        if local:
            zero = count * (0.70 * math.sqrt(d))
        else:
            zero = (count - gmm["prior"][:, None]) * (0.75 * math.sqrt(d))
        fv = torch.cat((first, second, zero), -1)
        del moments, first, second, zero, count
        fv.mul_(gmm["scale"][:, None])
        if local:
            fv.mul_(torch.rsqrt(fv.abs() + 0.00015))
        else:
            fv.mul_(torch.rsqrt(fv.abs() + 0.000015))
        fv = fv.reshape(b, r, -1)
        return self._unit(fv)

    def _fit_stage(self, data, d, k, target, whitening):
        data = self._sample(data, 114688)
        pca = self._pca_fit(data, d, whitening)
        x = self._pca(data, pca)
        gmm = self._gmm_fit(x, k, target)
        return {"pca": pca, "gmm": gmm}

    def _extract_stage_input(self, images, pipe, stage):
        x = self._front(images, pipe["front"])
        for level in range(stage):
            m = pipe["stages"][level]
            x = self._pca(x, m["pca"])
            stats = self._statistics(x, m["gmm"])
            local = self._fisher(
                stats, m["gmm"], pipe["local"][level], local=True
            )
            del stats, x
            x = self._pca(local, pipe["compress"][level])
            del local
            x = self._gather(x, pipe["neighbors"][level])
        return x

    def _collect(self, images, pipe, stage, local, limit, batch=40):
        n = len(images)
        indices = torch.randperm(n, device=self.device, generator=self.rng)
        chunks = []
        total = 0
        for start in range(0, n, batch):
            ids = indices[start:start + batch]
            x = images.index_select(0, ids)
            if start // batch % 2:
                x = x.flip(2)
            x = self._extract_stage_input(x, pipe, stage)
            if local:
                m = pipe["stages"][stage]
                x = self._pca(x, m["pca"])
                stats = self._statistics(x, m["gmm"])
                x = self._fisher(
                    stats, m["gmm"], pipe["local"][stage], local=True
                )
                del stats
            per_image = min(x.shape[1], 24 if local else 48)
            idx = torch.randint(
                x.shape[1], (len(x), per_image), device=self.device,
                generator=self.rng
            )
            idx = idx + torch.arange(len(x), device=self.device)[:, None] * x.shape[1]
            x = x.reshape(-1, x.shape[-1]).index_select(0, idx.reshape(-1))
            x = x[:limit - total].to(self.storage)
            chunks.append(x)
            total += len(x)
            if total >= limit:
                break
        return torch.cat(chunks, 0)

    def _fit_pipe(self, images, kind):
        pipe = {
            "kind": kind,
            "front": self._make_front(kind),
            "stages": [],
            "compress": [],
            "local": [
                self._local_pool(16, 15, 0.94 if kind == 0 else 1.13, 0.5),
                self._local_pool(13, 7, 1.23 if kind == 0 else 1.45, 0.6),
            ],
            "neighbors": [
                self._neighbors(15, 2, 2) if kind == 0 else self._neighbors(15, 3),
                self._neighbors(7, 2),
            ],
            "spatial": [
                self._spatial_pool(16),
                self._spatial_pool(13),
                self._spatial_pool(6),
            ],
        }
        specs = [(32, 48, 4.2, 0.34), (64, 64, 5.4, 0.30),
                 (80, 80, 6.2, 0.28)]
        for level, spec in enumerate(specs):
            raw = self._collect(
                images, pipe, level, False, 110592 if level < 2 else 90112
            )
            stage = self._fit_stage(raw, *spec)
            pipe["stages"].append(stage)
            del raw
            if level < 2:
                local = self._collect(
                    images, pipe, level, True, 65536 if level == 0 else 57344
                )
                pca = self._pca_fit(local, 64 if level == 0 else 96, 0.27)
                pipe["compress"].append(pca)
                del local
        return pipe

    def _encode(self, images, pipe):
        x = self._front(images, pipe["front"])
        result = []
        for level, m in enumerate(pipe["stages"]):
            x = self._pca(x, m["pca"])
            stats = self._statistics(x, m["gmm"])
            fv = self._fisher(stats, m["gmm"], pipe["spatial"][level])
            result.append(fv)
            if level < 2:
                local = self._fisher(
                    stats, m["gmm"], pipe["local"][level], local=True
                )
                del stats, x
                x = self._pca(local, pipe["compress"][level])
                del local
                x = self._gather(x, pipe["neighbors"][level])
            else:
                del stats, x
        return result

    def _make_views(self, kind):
        specs = [
            (0, 0, 1.0, 0),
            (-2, 0, 1.0, 0),
            (2, 0, 1.0, 0),
            (0, -2, 1.0, 0),
            (0, 2, 1.0, 0),
            (0, 0, 0.875, 0),
            (0, 0, 1.105, 0),
            (-1.5, -1.5, 0.92, 0),
            (1.5, 1.5, 0.92, 0),
            (-1.5, 1.5, 0.92, 0),
            (1.5, -1.5, 0.92, 0),
            (0, 0, 0.965, 5.0),
            (0, 0, 0.965, -5.0),
        ]
        if kind == 1:
            specs[1:5] = [
                (-1, -1, 1.0, 0),
                (1, 1, 1.0, 0),
                (-1, 1, 1.0, 0),
                (1, -1, 1.0, 0),
            ]
        grid = self._grid(32) - 15.5
        views = []
        for dy, dx, scale, angle in specs:
            a = math.radians(angle)
            c, s = math.cos(a), math.sin(a)
            y = scale * (c * grid[:, 0] - s * grid[:, 1]) + 15.5 + dy
            x = scale * (s * grid[:, 0] + c * grid[:, 1]) + 15.5 + dx
            for flip in (False, True):
                xx = 31 - x if flip else x
                yy = y
                xx = 31 - (xx.abs() - 31).abs()
                yy = 31 - (yy.abs() - 31).abs()
                x0 = xx.floor().long().clamp(0, 31)
                y0 = yy.floor().long().clamp(0, 31)
                x1 = (x0 + 1).clamp_max(31)
                y1 = (y0 + 1).clamp_max(31)
                wx = xx - x0
                wy = yy - y0
                idx = torch.stack(
                    (y0 * 32 + x0, y0 * 32 + x1,
                     y1 * 32 + x0, y1 * 32 + x1), 1
                )
                w = torch.stack(
                    ((1 - wy) * (1 - wx), (1 - wy) * wx,
                     wy * (1 - wx), wy * wx), 1
                )
                views.append((idx, w))
        return (
            torch.stack([v[0] for v in views]),
            torch.stack([v[1] for v in views]),
        )

    def _augment(self, images, views, start, end):
        ids = views[0][start:end]
        weights = views[1][start:end]
        b = len(images)
        v = end - start
        x = images.reshape(b, 1024, 3).index_select(1, ids.reshape(-1))
        x = x.reshape(b, v, 1024, 4, 3).float()
        x.mul_(weights[None, :, :, :, None])
        return x.sum(3).reshape(b * v, 32, 32, 3).mul_(1.0 / 255.0)

    def _view_average(self, images, pipe, nviews, max_batch=64):
        b = len(images)
        step = max(1, max_batch // b)
        sums = None
        for start in range(0, nviews, step):
            end = min(start + step, nviews)
            aug = self._augment(images, pipe["views"], start, end)
            features = self._encode(aug, pipe)
            reduced = []
            for z in features:
                z = z.reshape(b, end - start, 5, -1).sum(1)
                reduced.append(z)
            if sums is None:
                sums = reduced
            else:
                for a, z in zip(sums, reduced):
                    a.add_(z)
            del features, reduced, aug
        for z in sums:
            z.div_(nviews)
        return sums

    def _make_training_features(self, images, pipe, nviews):
        n = len(images)
        banks = []
        for m in pipe["stages"]:
            g = m["gmm"]
            f = g["k"] * (2 * g["d"] + 1)
            banks.append(torch.empty(
                5, n, f, dtype=self.storage, device=self.device
            ))
        batch = max(2, min(16, 64 // min(nviews, 8)))
        for start in range(0, n, batch):
            end = min(n, start + batch)
            features = self._view_average(images[start:end], pipe, nviews)
            for bank, z in zip(banks, features):
                bank[:, start:end].copy_(z.transpose(0, 1))
            del features

        centers = []
        for bank in banks:
            means = []
            for r in range(5):
                mean = bank[r].mean(0, dtype=torch.float32)
                means.append(mean)
                for start in range(0, n, 1024):
                    z = bank[r, start:start + 1024].float()
                    z.sub_(mean)
                    bank[r, start:start + 1024].copy_(self._unit(z))
            centers.append(torch.stack(means))
        pipe["centers"] = centers
        pipe["banks"] = banks
        pipe["nviews"] = nviews

    def _kernel_add(self, gram, pipe, pipe_weight):
        n = len(gram)
        levels = (0.17, 0.41, 0.42)
        regions = (0.36, 0.16, 0.16, 0.16, 0.16)
        block = 2048
        for level, bank in enumerate(pipe["banks"]):
            for r, region_weight in enumerate(regions):
                w = pipe_weight * levels[level] * region_weight
                a = bank[r]
                for start in range(0, n, block):
                    end = min(n, start + block)
                    dot = self._mm(a[start:end], a.T)
                    dot.clamp_(-1, 1)
                    part = gram[start:end]
                    part.add_(dot, alpha=w)
                    part.addcmul_(dot, dot, value=0.23 * w)
                    del dot

    def _ridge_solve(self, gram, y):
        n = len(gram)
        block = 4096
        gram.diagonal().add_(0.055)
        for i in range(0, n, block):
            j = min(i + block, n)
            diag = gram[i:j, i:j].contiguous()
            diag = (diag + diag.T) * 0.5
            chol, info = torch.linalg.cholesky_ex(diag)
            if info.item() != 0:
                diag.diagonal().add_(0.12)
                chol = torch.linalg.cholesky(diag)
            gram[i:j, i:j].copy_(chol)
            if j == n:
                break
            for a in range(j, n, block):
                b = min(a + block, n)
                piece = gram[a:b, i:j]
                z = torch.linalg.solve_triangular(
                    chol, piece.T.contiguous(), upper=False
                )
                piece.copy_(z.T)
            for a in range(j, n, block):
                b = min(a + block, n)
                gram[a:b, j:b].addmm_(
                    gram[a:b, i:j], gram[j:b, i:j].T,
                    beta=1.0, alpha=-1.0
                )
        for i in range(0, n, block):
            j = min(i + block, n)
            if i:
                y[i:j].addmm_(gram[i:j, :i], y[:i], alpha=-1.0)
            y[i:j].copy_(torch.linalg.solve_triangular(
                gram[i:j, i:j], y[i:j], upper=False
            ))
        for i in reversed(range(0, n, block)):
            j = min(i + block, n)
            if j < n:
                y[i:j].addmm_(gram[j:, i:j].T, y[j:], alpha=-1.0)
            y[i:j].copy_(torch.linalg.solve_triangular(
                gram[i:j, i:j].T, y[i:j], upper=True
            ))
        return y

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        start_time = time.monotonic()
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        n = len(images)
        labels = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        targets = torch.zeros(
            n, len(self.classes), dtype=torch.float32, device=self.device
        )
        targets.scatter_(1, labels[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)
        self.pipes = []
        gram = torch.zeros(n, n, device=self.device, dtype=torch.float32)
        for kind in range(2):
            pipe = self._fit_pipe(images, kind)
            pipe["views"] = self._make_views(kind)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            probe = images[:min(8, n)]
            self._view_average(probe, pipe, 8)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.monotonic()
            for _ in range(4):
                self._view_average(probe, pipe, 8)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            per_view = (time.monotonic() - t0) / (4 * len(probe) * 8)
            remaining = 3990 - (time.monotonic() - start_time)
            available = max(1.0, remaining - 210.0 - (1 - kind) * 150.0)
            budget = available / (2 - kind)
            max_views = int(budget / max(per_view * n * 1.23, 1e-8))
            nviews = min(26, max(2, 2 * (max_views // 2)))
            self._make_training_features(images, pipe, nviews)
            self._kernel_add(gram, pipe, 0.5)
            self.pipes.append(pipe)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        del images
        self.alpha = self._ridge_solve(gram, targets).contiguous()
        del gram
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    def _predict_tensor(self, images):
        b = len(images)
        kernel = torch.zeros(
            len(self.alpha), b, device=self.device, dtype=torch.float32
        )
        levels = (0.17, 0.41, 0.42)
        regions = (0.36, 0.16, 0.16, 0.16, 0.16)
        for pipe in self.pipes:
            features = self._view_average(images, pipe, pipe["nviews"])
            for level, (bank, z, mean) in enumerate(
                zip(pipe["banks"], features, pipe["centers"])
            ):
                z = self._unit(z - mean[None, :, :])
                z = z.transpose(0, 1).to(self.storage).contiguous()
                for r, rw in enumerate(regions):
                    w = 0.5 * levels[level] * rw
                    dot = self._mm(bank[r], z[r].T).clamp_(-1, 1)
                    kernel.add_(dot, alpha=w)
                    kernel.addcmul_(dot, dot, value=0.23 * w)
            del features
        return (kernel.T @ self.alpha + self.prior).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None, ...]
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        outputs = []
        for start in range(0, len(X), 8):
            images = torch.as_tensor(
                np.ascontiguousarray(X[start:start + 8]),
                dtype=torch.uint8, device=self.device
            )
            outputs.append(self._predict_tensor(images))
        indices = torch.cat(outputs).cpu().numpy()
        return self.classes[indices]
