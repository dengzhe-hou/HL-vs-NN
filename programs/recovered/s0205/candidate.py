import math
import time
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.models = []
        self.bank = []

    def _normalize(self, x, dim=-1, eps=1e-8):
        return x * torch.rsqrt(x.square().sum(dim=dim, keepdim=True) + eps)

    def _mm(self, a, b):
        if self.half:
            return torch.mm(a, b, out_dtype=torch.float32)
        return torch.mm(a, b)

    def _randperm(self, n):
        return torch.randperm(n, device=self.device, generator=self.generator)

    def _reflect(self, x, n):
        x = x.remainder(2 * (n - 1))
        return torch.minimum(x, 2 * (n - 1) - x)

    def _make_views(self):
        views = [
            (0, 0, 1.0, 4.0),
            (-2, 0, 1.0, 1.0),
            (2, 0, 1.0, 1.0),
            (0, -2, 1.0, 1.0),
            (0, 2, 1.0, 1.0),
            (0, 0, 0.875, 1.5),
            (0, 0, 1.125, 1.0),
        ]
        y, x = torch.meshgrid(
            torch.arange(32, device=self.device, dtype=torch.float32),
            torch.arange(32, device=self.device, dtype=torch.float32),
            indexing="ij",
        )
        indices = []
        coefficients = []
        weights = []
        for dy, dx, scale, weight in views:
            for mirror in (False, True):
                yy = (y - 15.5) * scale + 15.5 + dy
                xx = (x - 15.5) * scale + 15.5 + dx
                if mirror:
                    xx = 31 - xx
                y0 = yy.floor().long()
                x0 = xx.floor().long()
                fy = yy - y0
                fx = xx - x0
                ids = []
                coeff = []
                for iy, wy in ((0, 1 - fy), (1, fy)):
                    for ix, wx in ((0, 1 - fx), (1, fx)):
                        ids.append(
                            self._reflect(y0 + iy, 32) * 32
                            + self._reflect(x0 + ix, 32)
                        )
                        coeff.append(wy * wx)
                indices.append(torch.stack(ids, -1).reshape(1024, 4))
                coefficients.append(torch.stack(coeff, -1).reshape(1024, 4))
                weights.append(weight)
        self.view_indices = torch.stack(indices)
        self.view_coeff = torch.stack(coefficients).unsqueeze(-1)
        self.view_weights = torch.tensor(
            weights, device=self.device, dtype=torch.float32
        )

    def _augment(self, x, views):
        n = x.shape[0]
        x = x.reshape(n, 1024, 3)
        if views <= 10:
            ids = self.view_indices[:views, :, 0].reshape(-1)
            z = x.index_select(1, ids).reshape(n * views, 1024, 3).float()
        else:
            ids = self.view_indices[:10, :, 0].reshape(-1)
            a = x.index_select(1, ids).reshape(n, 10, 1024, 3).float()
            ids = self.view_indices[10:views].reshape(-1)
            b = x.index_select(1, ids).reshape(
                n, views - 10, 1024, 4, 3
            ).float()
            b = (b * self.view_coeff[None, 10:views]).sum(3)
            z = torch.cat((a, b), 1).reshape(n * views, 1024, 3)
        return ((z - 121.0) / 62.0).to(self.dtype)

    def _patch_indices(self, side, width):
        p = torch.arange(side, device=self.device)
        y, x = torch.meshgrid(p, p, indexing="ij")
        offset = torch.arange(width, device=self.device) - width // 2
        dy, dx = torch.meshgrid(offset, offset, indexing="ij")
        yy = self._reflect(y.reshape(-1, 1) + dy.reshape(1, -1), side)
        xx = self._reflect(x.reshape(-1, 1) + dx.reshape(1, -1), side)
        return (yy * side + xx).contiguous()

    def _pool_matrix(self, source, target, sigma):
        x = torch.arange(source, device=self.device, dtype=torch.float32)
        y = (
            torch.arange(target, device=self.device, dtype=torch.float32) + 0.5
        ) * (source / target) - 0.5
        a = torch.exp(-0.5 * ((y[:, None] - x[None, :]) / sigma).square())
        a = a / a.sum(1, keepdim=True)
        return torch.einsum("ij,kl->ikjl", a, a).reshape(
            target * target, source * source
        ).to(self.dtype).contiguous()

    def _pca(self, x, dims, power, reg):
        x = x.float()
        mean = x.mean(0)
        x = x - mean
        cov = x.T @ x
        cov.div_(max(1, x.shape[0] - 1))
        vals, vec = torch.linalg.eigh(cov)
        dims = min(dims, x.shape[1])
        vals = vals[-dims:].flip(0).clamp_min_(0)
        vec = vec[:, -dims:].flip(1)
        floor = vals.mean().clamp_min(1e-10) * reg
        scale = (vals + floor).pow(-power)
        scale = scale / (vals * scale.square()).mean().clamp_min(1e-12).sqrt()
        projection = vec * scale
        return mean.to(self.dtype), projection.to(self.dtype).contiguous()

    def _channel_fit(self, x, dims):
        if x.shape[-1] <= dims:
            return None
        flat = x.reshape(-1, x.shape[-1])
        count = min(65536, flat.shape[0])
        indices = self._randperm(flat.shape[0])[:count]
        sample = flat.index_select(0, indices).float()
        return self._pca(sample, dims, 0.10, 0.04)

    def _channel_apply(self, x, projection):
        if projection is None:
            return x
        mean, matrix = projection
        return ((x - mean) @ matrix).contiguous()

    def _raw_patch(self, x, stage, selected=None):
        x = self._channel_apply(x, stage["channel"])
        b, spatial, channels = x.shape
        ids = stage["indices"]
        if selected is None:
            z = x.index_select(1, ids.reshape(-1))
            z = z.reshape(b * spatial, ids.shape[1], channels)
        else:
            image_ids = torch.div(selected, spatial, rounding_mode="floor")
            positions = selected.remainder(spatial)
            ids = ids.index_select(0, positions) + image_ids[:, None] * spatial
            z = x.reshape(-1, channels).index_select(0, ids.reshape(-1))
            z = z.reshape(selected.numel(), -1, channels)
        if stage["first"]:
            z = z.float()
            mean = z.mean(1, keepdim=True)
            if stage["color"] == 0:
                z = z - 0.90 * mean
            elif stage["color"] == 1:
                z = z - 0.72 * mean - 0.20 * mean.mean(2, keepdim=True)
            else:
                z = z - 0.82 * mean
            z = z.reshape(z.shape[0], -1)
            z = z * torch.rsqrt(z.square().mean(1, keepdim=True) + 0.045)
            return z.to(self.dtype)
        return z.reshape(z.shape[0], -1)

    def _project_patch(self, raw, stage):
        mean, matrix = stage["pca"]
        z = ((raw - mean) @ matrix).float()
        return z * torch.rsqrt(
            z.square().sum(1, keepdim=True) + stage["norm_floor"]
        )

    def _spherical_kmeans(self, data, centers, iterations):
        data = self._normalize(data.float())
        sample = data.to(self.dtype)
        n, d = data.shape
        k = min(centers, n)
        initial = self._randperm(n)[:k]
        centroids = data.index_select(0, initial).contiguous()
        for iteration in range(iterations):
            accum = torch.zeros((k, d), device=self.device)
            counts = torch.zeros(k, device=self.device)
            ct = centroids.to(self.dtype).T.contiguous()
            for start in range(0, n, 8192):
                stop = min(n, start + 8192)
                similarities = sample[start:stop] @ ct
                assignment = similarities.argmax(1)
                accum.index_add_(0, assignment, data[start:stop])
                counts.index_add_(
                    0, assignment, torch.ones_like(assignment, dtype=torch.float32)
                )
            replacement = data.index_select(0, self._randperm(n)[:k])
            centroids = torch.where(
                (counts > 0)[:, None], self._normalize(accum), replacement
            )
        return centroids

    def _fit_fisher(self, sample, components, dims, side):
        dims = min(dims, sample.shape[1])
        sample = sample[:, :dims].float()
        mu = sample.mean(0)
        scale = sample.std(0, unbiased=False).clamp_min(1e-4)
        z = ((sample - mu) / scale).clamp(-5.0, 5.0)
        n, d = z.shape
        k = min(components, n)
        means = self._spherical_kmeans(z, k, 8)
        means = means * (0.72 * math.sqrt(d))
        var = torch.ones_like(means) * 0.8
        prior = torch.full((k,), 1.0 / k, device=self.device)
        z2 = z.square()
        for iteration in range(13):
            inv = var.reciprocal()
            bias = prior.log() - 0.5 * (
                means.square() * inv + var.log()
            ).sum(1)
            logp = z @ (means * inv).T - 0.5 * (z2 @ inv.T) + bias
            temperature = 1.60 if iteration < 5 else 1.25
            q = torch.softmax(logp / temperature, 1)
            counts = q.sum(0) + 1e-4
            means = (q.T @ z) / counts[:, None]
            var = (q.T @ z2) / counts[:, None] - means.square()
            var = (0.91 * var + 0.09).clamp_(0.14, 4.0)
            prior = (counts + 5) / (n + 5 * k)
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (
            means.square() * inv + var.log()
        ).sum(1)
        bins = self._pool_matrix(side, 2, max(1.0, side * 0.255))
        return {
            "dims": d,
            "k": k,
            "mu": mu,
            "scale": scale,
            "means": means,
            "inv": inv,
            "bias": bias,
            "linear": (means * inv).T.contiguous(),
            "quadratic": (-0.5 * inv).T.contiguous(),
            "prior_scale": prior.clamp_min(1e-4).rsqrt(),
            "bins": bins.float(),
        }

    def _fisher(self, z, batch, fisher):
        d = fisher["dims"]
        k = fisher["k"]
        x = ((z[:, :d] - fisher["mu"]) / fisher["scale"]).clamp(-5, 5)
        x2 = x.square()
        logp = x @ fisher["linear"] + x2 @ fisher["quadratic"]
        q = torch.softmax((logp + fisher["bias"]) / 1.25, 1)
        spatial = x.shape[0] // batch
        q = q.reshape(batch, spatial, k)
        weights = (
            q[:, None, :, :] * fisher["bins"][None, :, :, None]
        ).permute(0, 1, 3, 2).reshape(batch, 4 * k, spatial)
        moments = torch.cat((x, x2), 1).reshape(batch, spatial, 2 * d)
        stats = torch.bmm(weights, moments).reshape(batch, 4, k, 2 * d)
        count = weights.sum(-1).reshape(batch, 4, k, 1)
        mean = fisher["means"]
        inv = fisher["inv"]
        first = (stats[..., :d] - count * mean) * inv.sqrt()
        second = (
            (
                stats[..., d:]
                - 2.0 * mean * stats[..., :d]
                + count * mean.square()
            ) * inv - count
        ) * 0.7071067811865476
        result = torch.cat((first, second), -1)
        result = result * fisher["prior_scale"][None, None, :, None]
        result = result.sign() * result.abs().sqrt()
        result = result * (
            result.square().sum(-1, keepdim=True) + 0.04
        ).pow(-0.17)
        return self._normalize(result.reshape(batch, -1))

    def _fit_stage(self, x, config, index, color):
        side, target, width, channels, dims, centers, alpha, power, sigma, fv = config
        stage = {
            "side": side,
            "target": target,
            "first": index == 0,
            "color": color,
            "indices": self._patch_indices(side, width),
            "channel": self._channel_fit(x, channels),
            "pool": self._pool_matrix(side, target, sigma),
            "alpha": alpha,
            "fisher": None,
        }
        total = x.shape[0] * side * side
        num = min(total, 85000 if index == 0 else 65536)
        ids = self._randperm(total)[:num]
        pieces = []
        for start in range(0, num, 16384):
            selected = ids[start:start + 16384]
            if stage["channel"] is None:
                pieces.append(self._raw_patch(x, stage, selected))
            else:
                break
        if stage["channel"] is not None:
            reduced = self._channel_apply(x, stage["channel"])
            temp = dict(stage)
            temp["channel"] = None
            for start in range(0, num, 16384):
                pieces.append(
                    self._raw_patch(reduced, temp, ids[start:start + 16384])
                )
            del reduced
        raw = torch.cat(pieces, 0)
        del pieces
        stage["pca"] = self._pca(
            raw, dims, power, 0.055 if index == 0 else 0.10
        )
        stage["norm_floor"] = stage["pca"][1].shape[1] * (
            0.035 if index == 0 else 0.025
        )
        z = self._project_patch(raw, stage)
        del raw
        if fv is not None:
            stage["fisher"] = self._fit_fisher(z, fv[0], fv[1], side)
        landmarks = self._spherical_kmeans(
            z, centers, 16 if index == 0 else 12
        )
        similarity = landmarks @ landmarks.T
        kernel = ((similarity - 1.0) * alpha).exp()
        kernel.diagonal().add_(0.025)
        values, vectors = torch.linalg.eigh(kernel)
        invsqrt = (vectors * values.clamp_min(0.01).rsqrt()) @ vectors.T
        stage["landmarks"] = landmarks.T.to(self.dtype).contiguous()
        stage["whiten"] = invsqrt.to(self.dtype).contiguous()
        return stage

    def _stage_forward(self, x, stage, extract_fisher):
        batch = x.shape[0]
        raw = self._raw_patch(x, stage)
        z = self._project_patch(raw, stage)
        del raw
        fv = None
        if extract_fisher and stage["fisher"] is not None:
            fv = self._fisher(z, batch, stage["fisher"])
        sim = z.to(self.dtype) @ stage["landmarks"]
        del z
        sim.sub_(1.0).mul_(stage["alpha"]).exp_()
        sim = sim.reshape(batch, stage["side"] ** 2, -1)
        pooled = torch.matmul(stage["pool"], sim)
        result = pooled @ stage["whiten"]
        return result, fv

    def _make_readout(self, x, side, target):
        if side == target:
            pool = self._pool_matrix(side, target, 0.42)
        else:
            pool = self._pool_matrix(side, target, 0.53 * side / target)
        y = torch.matmul(pool, x).float()
        mean = y.mean((0, 1))
        std = (y - mean).square().mean((0, 1)).sqrt()
        floor = std.mean() * 0.35
        scale = (std + floor).clamp_min(1e-7).pow(-0.30)
        return {
            "pool": pool,
            "mean": mean,
            "scale": scale,
            "side": target,
        }

    def _readout(self, x, readout):
        y = torch.matmul(readout["pool"], x).float()
        y = (y - readout["mean"]) * readout["scale"]
        y = y.sign() * (y.abs() + 1e-9).pow(0.72)
        local = y.square().sum(2, keepdim=True)
        y = y * (local + 0.15 * local.mean(1, keepdim=True) + 1e-8).pow(-0.30)
        y = y + 0.42 * y.mean(1, keepdim=True)
        return self._normalize(y.flatten(1))

    def _fit_model(self, images, config):
        sample_count = min(2400, images.shape[0])
        index = self._randperm(images.shape[0])[:sample_count]
        x = images.index_select(0, index).reshape(sample_count, 1024, 3)
        flip = torch.rand(
            sample_count, 1, 1, 1, device=self.device, generator=self.generator
        ) < 0.5
        x = x.reshape(sample_count, 32, 32, 3)
        x = torch.where(flip, x.flip(2), x).reshape(sample_count, 1024, 3)
        x = ((x.float() - 121.0) / 62.0).to(self.dtype)
        model = {"stages": [], "views": 14, "readouts": {}}
        for i, spec in enumerate(config["stages"]):
            stage = self._fit_stage(x, spec, i, config["color"])
            model["stages"].append(stage)
            result = []
            for start in range(0, sample_count, 96):
                y, _ = self._stage_forward(x[start:start + 96], stage, False)
                result.append(y)
            x = torch.cat(result, 0)
            del result
            if i in config["readouts"]:
                model["readouts"][i] = self._make_readout(
                    x, spec[1], config["readouts"][i]
                )
        return model

    def _encode_model(self, images, model):
        n = images.shape[0]
        views = model["views"]
        x = self._augment(images, views)
        weights = self.view_weights[:views]
        weights = weights / weights.sum()
        features = []
        for i, stage in enumerate(model["stages"]):
            x, fv = self._stage_forward(x, stage, True)
            if fv is not None:
                fv = fv.reshape(n, views, -1)
                fv = (fv * weights[None, :, None]).sum(1)
                features.append(self._normalize(fv))
            if i in model["readouts"]:
                y = self._readout(x, model["readouts"][i])
                y = y.reshape(n, views, -1)
                y = (y * weights[None, :, None]).sum(1)
                features.append(self._normalize(y))
        return features

    def _sync(self):
        if self.half:
            torch.cuda.synchronize(self.device)

    def _train_features(self, images, model, allocated_seconds):
        n = images.shape[0]
        batch = 12 if self.half else 8
        batch = min(batch, n)
        if not self.half:
            model["views"] = 2
        self._sync()
        start = time.monotonic()
        probe = self._encode_model(images[:batch], model)
        self._sync()
        if self.half and n > 1000:
            start = time.monotonic()
            repeats = 5
            for t in range(repeats):
                a = (t + 1) * batch
                probe = self._encode_model(images[a:a + batch], model)
            self._sync()
            estimated = (time.monotonic() - start) * n / (batch * repeats)
            if estimated > allocated_seconds:
                ratio = allocated_seconds / max(estimated, 1e-6)
                if ratio < 0.28:
                    model["views"] = 2
                elif ratio < 0.61:
                    model["views"] = 6
                else:
                    model["views"] = 10
        batch = min(n, max(8, 168 // model["views"])) if self.half else batch
        feature_bank = [
            torch.empty((n, x.shape[1]), device=self.device, dtype=self.dtype)
            for x in probe
        ]
        del probe
        for start in range(0, n, batch):
            stop = min(n, start + batch)
            feats = self._encode_model(images[start:stop], model)
            for dest, feat in zip(feature_bank, feats):
                dest[start:stop].copy_(feat)
        model["centers"] = []
        for dest in feature_bank:
            center = dest.mean(0, dtype=torch.float32)
            model["centers"].append(center)
            for start in range(0, n, 512):
                part = dest[start:start + 512]
                part.copy_(self._normalize(part.float() - center))
        return feature_bank

    def _ridge_solve(self, gram, targets, ridge):
        gram.diagonal().add_(ridge)
        factor = torch.linalg.cholesky(gram)
        return torch.cholesky_solve(targets, factor)

    def _kernel_transform(self, x, strength):
        if strength == 0:
            return x
        return x + (strength / math.expm1(3.0)) * torch.expm1(3.0 * x)

    def _calibrate(self, labels):
        n = labels.shape[0]
        groups = len(self.bank)
        if n < 100:
            self.mixture = [1.0 / groups] * groups
            self.strength = 0.35
            self.ridge = 0.2
            return
        train_n = min(8192, int(n * 0.80))
        val_n = min(2048, n - train_n)
        total = train_n + val_n
        train = labels[:train_n]
        valid = labels[train_n:total]
        target = train - train.mean(0, keepdim=True)
        true_val = valid - train.mean(0, keepdim=True)
        predictions = []
        kernels = []
        for feature in self.bank:
            kernel = self._mm(feature[:total], feature[:train_n].T)
            kernels.append(kernel)
            a = self._ridge_solve(kernel[:train_n].clone(), target, 0.55)
            pred = kernel[train_n:] @ a
            predictions.append(pred.reshape(-1))
        p = torch.stack(predictions, 1)
        cov = p.T @ p
        rhs = p.T @ true_val.reshape(-1)
        cov.diagonal().add_(cov.diagonal().mean() * 0.035 + 1e-8)
        active = list(range(groups))
        weights = torch.zeros(groups, device=self.device)
        while active:
            ids = torch.tensor(active, device=self.device, dtype=torch.long)
            sub = cov.index_select(0, ids).index_select(1, ids)
            sol = torch.linalg.solve(sub, rhs.index_select(0, ids))
            if float(sol.min()) >= 0:
                weights.index_copy_(0, ids, sol)
                break
            del active[int(sol.argmin())]
        if float(weights.sum()) < 1e-8:
            weights.fill_(1.0)
        weights /= weights.sum()
        weights = weights * 0.84 + 0.16 / groups
        self.mixture = weights.cpu().tolist()
        joint = torch.zeros_like(kernels[0])
        for weight, kernel in zip(self.mixture, kernels):
            joint.add_(kernel, alpha=weight)
        del kernels, predictions, p
        best = -1e30
        best_params = (0.4, 0.2)
        for strength in (0.0, 0.25, 0.75, 1.6, 3.0):
            k = self._kernel_transform(joint, strength)
            for ridge in (0.025, 0.12, 0.45, 1.15):
                a = self._ridge_solve(k[:train_n].clone(), target, ridge)
                pred = k[train_n:] @ a
                correlation = (pred * true_val).sum() / (
                    pred.square().sum() * true_val.square().sum()
                ).clamp_min(1e-10).sqrt()
                accuracy = (pred.argmax(1) == valid.argmax(1)).float().mean()
                score = float(correlation + 0.075 * accuracy)
                if score > best:
                    best = score
                    best_params = (strength, ridge)
        self.strength, self.ridge = best_params

    def _fit_ridge(self, labels):
        n = labels.shape[0]
        self.label_mean = labels.mean(0, keepdim=True)
        target = labels - self.label_mean
        if self.half:
            torch.cuda.empty_cache()
        gram = torch.empty((n, n), device=self.device, dtype=torch.float32)
        block = 1536 if self.half else 512
        for start in range(0, n, block):
            stop = min(start + block, n)
            result = gram[start:stop]
            result.zero_()
            for w, feature in zip(self.mixture, self.bank):
                part = self._mm(feature[start:stop], feature.T)
                result.add_(part, alpha=w)
                del part
            if self.strength:
                nonlinear = torch.expm1(result * 3.0)
                result.add_(nonlinear, alpha=self.strength / math.expm1(3.0))
                del nonlinear
        gram.diagonal().add_(self.ridge)
        offloaded = []
        if self.half:
            self._sync()
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024 ** 3, int(0.10 * total))
            required = 2 * gram.numel() * gram.element_size() + 1024 ** 3
            available = free - reserve
            if available < required:
                order = sorted(
                    range(len(self.bank)),
                    key=lambda i: self.bank[i].numel(),
                    reverse=True,
                )
                for i in order:
                    if available >= required:
                        break
                    f = self.bank[i]
                    size = f.numel() * f.element_size()
                    self.bank[i] = f.cpu()
                    offloaded.append(i)
                    del f
                    available += size
                torch.cuda.empty_cache()
        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(0.25)
            factor = torch.linalg.cholesky(gram)
        del gram
        self.dual = torch.cholesky_solve(target, factor).contiguous()
        del factor
        if self.half:
            torch.cuda.empty_cache()
            for i in offloaded:
                self.bank[i] = self.bank[i].to(self.device)
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.half = self.device.type == "cuda"
        self.dtype = torch.float16 if self.half else torch.float32
        torch.set_num_threads(1)
        if self.half:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self.models = []
        self.bank = []
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded)
        self.n = n
        self._make_views()
        train = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        perm = self._randperm(n)
        train = train.index_select(0, perm)
        y = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        y = y.index_select(0, perm)
        labels = torch.zeros((n, len(self.classes)), device=self.device)
        labels.scatter_(1, y[:, None], 1.0)

        configs = [
            {
                "color": 0,
                "stages": [
                    (32, 16, 3, 3, 27, 192, 3.6, 0.43, 0.87, None),
                    (16, 8, 3, 128, 256, 768, 5.8, 0.32, 0.97, (48, 48)),
                    (8, 4, 3, 192, 384, 1792, 7.0, 0.28, 1.00, None),
                ],
                "readouts": {1: 4, 2: 4},
            },
            {
                "color": 1,
                "stages": [
                    (32, 16, 5, 3, 64, 256, 4.1, 0.42, 1.03, None),
                    (16, 8, 3, 160, 288, 768, 5.4, 0.27, 1.12, None),
                    (8, 4, 3, 192, 384, 1792, 6.3, 0.24, 1.07, (48, 64)),
                ],
                "readouts": {1: 4, 2: 4},
            },
            {
                "color": 2,
                "stages": [
                    (32, 22, 3, 3, 27, 128, 3.1, 0.46, 0.71, None),
                    (22, 11, 3, 112, 224, 512, 5.0, 0.36, 0.92, None),
                    (11, 5, 3, 160, 320, 1280, 6.2, 0.29, 1.12, None),
                    (5, 3, 3, 192, 384, 1792, 6.7, 0.23, 0.91, None),
                ],
                "readouts": {1: 5, 2: 5, 3: 3},
            },
        ]
        if not self.half:
            configs = configs[:1]
        for i, config in enumerate(configs):
            remaining = 4100.0 - (time.monotonic() - started)
            if i > 0 and remaining < 650:
                break
            model = self._fit_model(train, config)
            self._sync()
            remaining = 4100.0 - (time.monotonic() - started)
            allocation = max(80.0, (remaining - 480.0) / (len(configs) - i))
            bank = self._train_features(train, model, allocation)
            self.models.append(model)
            self.bank.extend(bank)
            del bank
            self._sync()
            if self.half:
                torch.cuda.empty_cache()
        del train
        self._calibrate(labels)
        self._fit_ridge(labels)
        self._sync()
        return self

    def _scores(self, x):
        batch = x.shape[0]
        kernel = torch.zeros((batch, self.n), device=self.device)
        index = 0
        for model in self.models:
            features = self._encode_model(x, model)
            for feature, center in zip(features, model["centers"]):
                feature = self._normalize(feature - center).to(self.dtype)
                bank = self.bank[index]
                if self.half and batch < 8:
                    padded = feature[:1].expand(8 - batch, -1)
                    query = torch.cat((feature, padded), 0)
                    similarities = self._mm(query, bank.T)[:batch]
                else:
                    similarities = self._mm(feature, bank.T)
                kernel.add_(similarities, alpha=self.mixture[index])
                index += 1
        kernel = self._kernel_transform(kernel, self.strength)
        return kernel @ self.dual + self.label_mean

    @torch.inference_mode()
    def predict(self, X):
        x = np.asarray(X)
        if x.ndim == 3:
            x = x[None]
        if len(x) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        result = []
        for start in range(0, len(x), 8):
            tensor = torch.as_tensor(
                np.ascontiguousarray(x[start:start + 8]),
                device=self.device,
                dtype=torch.uint8,
            )
            scores = self._scores(tensor)
            result.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(result)]
