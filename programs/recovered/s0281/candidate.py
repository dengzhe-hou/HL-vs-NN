import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self.components = 48
        self.dimensions = (32, 64, 64)
        self.grids = (16, 8, 6)
        self.spatial_bins = (4, 3, 2)
        self.level_weights = (0.24, 0.41, 0.35)
        self.stream_weights = (0.53, 0.47)
        self.ridge = 0.047
        self._fitted = False

    def _randperm(self, n):
        return torch.randperm(n, device=self.device, generator=self.generator)

    def _randn(self, *shape):
        return torch.randn(
            *shape, device=self.device, dtype=torch.float32,
            generator=self.generator
        )

    def _normalize(self, x, eps=1e-8):
        return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + eps)

    def _signed_root(self, x):
        return x.sign() * x.abs().sqrt()

    def _reflect(self, x, size):
        x = x.remainder(2 * size - 2)
        return torch.minimum(x, 2 * size - 2 - x)

    def _patch_indices(self, size, centers, offsets):
        p = self._reflect(centers[:, None] + offsets[None, :], size).long()
        return (
            p[:, None, :, None] * size + p[None, :, None, :]
        ).reshape(len(centers) ** 2, len(offsets) ** 2)

    def _gaussian_pool(self, size, out_size, sigma):
        device = self.device
        coords = torch.arange(size, device=device, dtype=torch.float32)
        centers = (
            (torch.arange(out_size, device=device, dtype=torch.float32) + 0.5)
            * (size / out_size) - 0.5
        )
        a = torch.exp(-0.5 * ((centers[:, None] - coords[None, :]) / sigma).square())
        a = a / a.sum(dim=1, keepdim=True)
        return (
            a[:, None, :, None] * a[None, :, None, :]
        ).reshape(out_size * out_size, size * size)

    def _prepare_geometry(self):
        device = self.device
        centers = torch.arange(0, 32, 2, device=device)
        self.raw_indices = self._patch_indices(
            32, centers, torch.arange(-2, 4, device=device)
        )
        self.hog_indices = self._patch_indices(
            32, centers, torch.tensor([-4, -1, 2, 5], device=device)
        )

        p = torch.arange(32, device=device)
        self.previous_pixel = self._reflect(p - 1, 32).long()
        self.next_pixel = self._reflect(p + 1, 32).long()

        distance = (p[:, None] - p[None, :]).abs().float()
        smoothing = (3.0 - distance).clamp_min(0.0)
        smoothing /= smoothing.sum(dim=1, keepdim=True)
        self.cell_smoothing = smoothing

        self.context_indices = {}
        self.pooling = []
        self.bin_weights = []
        self.feature_dims = []

        for level, size in enumerate(self.grids):
            bins = self.spatial_bins[level]
            spatial = self._gaussian_pool(
                size, bins, 0.62 * size / bins
            )
            global_pool = torch.full(
                (1, size * size), 1.0 / (size * size), device=device
            )
            spatial = torch.cat((spatial, global_pool), dim=0)
            weights = torch.ones(bins * bins + 1, device=device)
            weights[-1] = math.sqrt(0.18 * bins * bins)
            weights /= weights.square().sum().sqrt()
            self.bin_weights.append(weights.reshape(1, -1, 1))

            if level < 2:
                next_size = self.grids[level + 1]
                local = self._gaussian_pool(
                    size, next_size, 0.94 if level == 0 else 0.82
                )
                spatial = torch.cat((spatial, local), dim=0)
                self.context_indices[next_size] = self._patch_indices(
                    next_size,
                    torch.arange(next_size, device=device),
                    torch.arange(-1, 2, device=device)
                )

            self.pooling.append(spatial.to(self.storage).contiguous())
            self.feature_dims.append(
                (bins * bins + 1) * self.components
                * (2 * self.dimensions[level] + 1)
            )

        self._prepare_views()

    def _prepare_views(self):
        device = self.device
        specs = [
            (0, 0, 1.0, 0.20),
            (-1, -1, 1.0, 0.075),
            (-1, 1, 1.0, 0.075),
            (1, -1, 1.0, 0.075),
            (1, 1, 1.0, 0.075),
            (-3, 0, 1.0, 0.060),
            (3, 0, 1.0, 0.060),
            (0, -3, 1.0, 0.060),
            (0, 3, 1.0, 0.060),
            (0, 0, 0.875, 0.13),
            (0, 0, 1.125, 0.13),
        ]
        axis = torch.arange(32, device=device, dtype=torch.float32)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        indices = []
        coefficients = []
        weights = []

        for dy, dx, scale, weight in specs:
            for flip in (False, True):
                xx = 31.0 - x if flip else x
                xx = (xx - 15.5) * scale + 15.5 + dx
                yy = (y - 15.5) * scale + 15.5 + dy
                x0 = xx.floor()
                y0 = yy.floor()
                fx = xx - x0
                fy = yy - y0

                ix0 = self._reflect(x0.long(), 32)
                ix1 = self._reflect(x0.long() + 1, 32)
                iy0 = self._reflect(y0.long(), 32)
                iy1 = self._reflect(y0.long() + 1, 32)

                indices.append(torch.stack((
                    iy0 * 32 + ix0,
                    iy0 * 32 + ix1,
                    iy1 * 32 + ix0,
                    iy1 * 32 + ix1,
                ), dim=-1).reshape(1024, 4))
                coefficients.append(torch.stack((
                    (1.0 - fy) * (1.0 - fx),
                    (1.0 - fy) * fx,
                    fy * (1.0 - fx),
                    fy * fx,
                ), dim=-1).reshape(1024, 4))
                weights.append(0.5 * weight)

        self.view_indices = torch.stack(indices).contiguous()
        self.view_coefficients = torch.stack(coefficients).contiguous()
        self.view_weights = torch.tensor(
            weights, dtype=torch.float32, device=device
        )
        self.view_weights /= self.view_weights.sum()
        self.num_views = len(weights)
        self.integer_views = 18

    def _views(self, images):
        b = images.shape[0]
        flat = images.reshape(b, 1024, 3).float()
        n = self.integer_views
        ordinary = flat[:, self.view_indices[:n, :, 0]]
        scaled = flat[:, self.view_indices[n:]]
        scaled = (
            scaled * self.view_coefficients[None, n:, :, :, None]
        ).sum(dim=3)
        result = torch.cat((ordinary, scaled), dim=1)
        return result.reshape(-1, 32, 32, 3).mul_(1.0 / 255.0)

    def _color(self, images):
        r, g, b = images.unbind(dim=-1)
        y = 0.299 * r + 0.587 * g + 0.114 * b
        u = 0.65 * (r - b)
        v = 0.75 * (g - 0.5 * (r + b))
        return torch.stack((y, u, v), dim=-1)

    def _raw_descriptors(self, images):
        b = images.shape[0]
        color = self._color(images).reshape(b, 1024, 3)
        patches = color[:, self.raw_indices]
        mean = patches.mean(dim=2, keepdim=True)
        patches = patches - mean
        patches[..., 0].add_(0.075 * (mean[..., 0] - 0.5))
        patches[..., 1:].add_(0.32 * mean[..., 1:])
        patches = patches.reshape(b, 256, -1)
        scale = torch.rsqrt(
            patches.square().mean(dim=-1, keepdim=True) + 0.00085
        )
        return patches * scale

    def _smooth_cells(self, x):
        b, h, w, c = x.shape
        a = self.cell_smoothing
        x = x.permute(0, 3, 1, 2).reshape(b * c, h, w)
        x = torch.matmul(a, x)
        x = torch.matmul(x, a.t())
        return x.reshape(b, c, h, w).permute(0, 2, 3, 1).contiguous()

    def _hog_descriptors(self, images):
        b = images.shape[0]
        prev = self.previous_pixel
        nxt = self.next_pixel

        dx = images[:, :, nxt] - images[:, :, prev]
        dy = images[:, nxt] - images[:, prev]
        dx = 0.25 * (dx[:, prev] + 2.0 * dx + dx[:, nxt])
        dy = 0.25 * (dy[:, :, prev] + 2.0 * dy + dy[:, :, nxt])

        energy = dx.square() + dy.square()
        channel = energy.argmax(dim=-1, keepdim=True)
        dx = dx.gather(-1, channel).squeeze(-1)
        dy = dy.gather(-1, channel).squeeze(-1)
        magnitude = torch.sqrt(dx.square() + dy.square() + 1e-12)
        angle = torch.atan2(dy, dx) * (8.0 / math.pi)
        base = angle.floor()
        fraction = angle - base
        base = base.long().remainder_(16)

        hist = torch.zeros(
            (b, 32, 32, 16), device=self.device, dtype=torch.float32
        )
        hist.scatter_add_(
            -1, base.unsqueeze(-1),
            (magnitude * (1.0 - fraction)).unsqueeze(-1)
        )
        hist.scatter_add_(
            -1, ((base + 1) % 16).unsqueeze(-1),
            (magnitude * fraction).unsqueeze(-1)
        )

        color = self._color(images)
        cells = self._smooth_cells(torch.cat((hist, color), dim=-1))
        cells = cells.reshape(b, 1024, 19)[:, self.hog_indices]
        signed = cells[..., :16]
        unsigned = signed[..., :8] + signed[..., 8:]
        energy = unsigned.sum(dim=(-1, -2), keepdim=True)
        inv_energy = 1.0 / (energy + 0.055)

        unsigned = torch.sqrt(unsigned * inv_energy + 1e-8)
        signed = torch.sqrt(signed * inv_energy + 1e-8)
        unsigned = unsigned.clamp_max_(0.28)
        signed = signed.clamp_max_(0.24)

        color = cells[..., 16:]
        mean = color.mean(dim=2, keepdim=True)
        color = color - mean
        color[..., 1:].add_(0.25 * mean[..., 1:])
        color[..., 0].add_(0.045 * (mean[..., 0] - 0.5))
        color = color * torch.rsqrt(
            color.square().sum(dim=(-1, -2), keepdim=True) + 0.065
        )

        descriptor = torch.cat((
            unsigned, 0.65 * signed, 0.55 * color
        ), dim=-1)
        return descriptor.reshape(b, 256, -1)

    def _descriptors(self, images, stream):
        if stream == 0:
            return self._raw_descriptors(images)
        return self._hog_descriptors(images)

    def _pca_fit(self, x, dims, whitening, floor_ratio=0.012):
        x = x.reshape(-1, x.shape[-1])
        n, d = x.shape
        mean = x.mean(dim=0, dtype=torch.float32)
        cov = torch.zeros((d, d), device=self.device, dtype=torch.float32)
        block = 8192

        for start in range(0, n, block):
            z = x[start:start + block].float() - mean
            cov.addmm_(z.t(), z)

        cov.mul_(1.0 / max(n - 1, 1))
        cov = 0.5 * (cov + cov.t())

        if d > 1024 and dims + 48 < d:
            rank = min(d, dims + 64)
            q = self._randn(d, rank)
            for _ in range(5):
                q = torch.linalg.qr(cov @ q, mode="reduced").Q
            small = q.t() @ cov @ q
            small = 0.5 * (small + small.t())
            eig, vec = torch.linalg.eigh(small.double())
            vec = q @ vec[:, -dims:].float()
            eig = eig[-dims:].float()
        else:
            eig, vec = torch.linalg.eigh(cov.double())
            eig = eig[-dims:].float()
            vec = vec[:, -dims:].float()

        eig = eig.flip(0).clamp_min_(1e-10)
        vec = vec.flip(1)
        floor = eig[0] * floor_ratio + 1e-10
        scale = (eig + floor).pow(-0.5 * whitening)
        projection = vec * scale.unsqueeze(0)
        projection *= torch.rsqrt(
            (eig * scale.square()).mean().clamp_min(1e-10)
        )
        return mean, projection.contiguous()

    def _pca_apply(self, x, pca, normalize=True):
        mean, projection = pca
        shape = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1]).float()
        x = (x - mean) @ projection
        if normalize:
            x *= torch.rsqrt(
                x.square().mean(dim=1, keepdim=True) + 0.025
            )
            x.clamp_(-5.0, 5.0)
        return x.reshape(*shape, projection.shape[1])

    def _gmm_logits(self, x, model):
        return (
            x @ model["linear"]
            + x.square() @ model["quadratic"]
            + model["bias"]
        )

    def _gmm_parameters(self, mean, variance, weights):
        inv = variance.reciprocal()
        linear = (mean * inv).t().contiguous()
        quadratic = (-0.5 * inv).t().contiguous()
        bias = weights.clamp_min(1e-9).log() - 0.5 * (
            variance.log() + mean.square() * inv
        ).sum(dim=1)
        return {
            "linear": linear,
            "quadratic": quadratic,
            "bias": bias,
        }

    def _moments(self, x, q):
        mass = q.sum(dim=0).clamp_min(1e-5)
        mean = (q.t() @ x) / mass[:, None]
        second = (q.t() @ x.square()) / mass[:, None]
        variance = (second - mean.square()).clamp_min_(0.025)
        return mass, mean, variance

    def _gmm_fit(self, x, level):
        x = x.reshape(-1, x.shape[-1]).float()
        if x.shape[0] > 150000:
            x = x[self._randperm(x.shape[0])[:150000]]

        n, d = x.shape
        k = self.components
        global_variance = x.var(dim=0, unbiased=False).clamp_min_(0.08)
        initial = self._randperm(n)
        centers = x[initial[torch.arange(k, device=self.device) % n]].clone()

        for iteration in range(16):
            logits = x @ centers.t() - 0.5 * centers.square().sum(dim=1)
            temperature = 0.80 if iteration < 4 else 0.43
            q = torch.softmax(logits / temperature, dim=1)
            mass = q.sum(dim=0)
            new_centers = (q.t() @ x) / mass[:, None].clamp_min(1e-5)
            replacements = x[
                self._randperm(n)[torch.arange(k, device=self.device) % n]
            ]
            centers = torch.where(
                (mass > max(1.0, 0.00012 * n))[:, None],
                new_centers, replacements
            )

        variance = global_variance.expand(k, d).clone()
        weights = torch.full((k,), 1.0 / k, device=self.device)

        for iteration in range(16):
            model = self._gmm_parameters(centers, variance, weights)
            logits = self._gmm_logits(x, model)
            temperature = 1.35 if iteration < 5 else 1.0
            q = torch.softmax(logits / temperature, dim=1)
            mass, centers, empirical = self._moments(x, q)
            shrink = 0.13 if level == 0 else 0.20
            variance = (
                (1.0 - shrink) * empirical
                + shrink * global_variance[None, :]
            )
            variance = torch.maximum(
                variance, 0.045 * global_variance[None, :]
            )
            weights = (mass + 0.002 * n / k) / (n * 1.002)

        model = self._gmm_parameters(centers, variance, weights)
        logits = self._gmm_logits(x, model)
        calibration = logits[:min(n, 32768)]
        target = (0.56, 0.48, 0.46)[level]
        low = torch.tensor(0.4, device=self.device)
        high = torch.tensor(16.0, device=self.device)

        for _ in range(12):
            mid = (low + high) * 0.5
            confidence = torch.softmax(
                calibration / mid, dim=1
            ).amax(dim=1).mean()
            low = torch.where(confidence > target, mid, low)
            high = torch.where(confidence > target, high, mid)

        temperature = (low + high) * 0.5
        q = torch.softmax(logits / temperature, dim=1)
        mass, mean, variance = self._moments(x, q)
        variance = 0.96 * variance + 0.04 * global_variance[None, :]
        weights = (mass + 0.01 * n / k) / (n * 1.01)

        model["linear"] = model["linear"] / temperature
        model["quadratic"] = model["quadratic"] / temperature
        model["bias"] = model["bias"] / temperature
        model["mean"] = mean
        model["invstd"] = variance.clamp_min(0.035).rsqrt()
        model["weights"] = weights
        model["weight_scale"] = (
            weights.clamp_min(0.15 / k) * k
        ).rsqrt()
        return model

    def _fisher_pool(self, x, model, level, local_only=False):
        b, locations, d = x.shape
        flat = x.reshape(-1, d)
        q = torch.softmax(self._gmm_logits(flat, model), dim=1)
        z = (
            (flat[:, None, :] - model["mean"][None, :, :])
            * model["invstd"][None, :, :]
        )
        z.clamp_(-4.5, 4.5)
        multiplier = q * model["weight_scale"]
        first = z * multiplier.unsqueeze(-1)
        second = z.square().sub_(1.0)
        second.mul_(multiplier.unsqueeze(-1)).mul_(0.7071067811865476)
        zeroth = (
            (q - model["weights"]) * model["weight_scale"] * 1.8
        ).unsqueeze(-1)
        del z, multiplier, q

        fv = torch.cat((zeroth, first, second), dim=-1)
        del zeroth, first, second
        fv = fv.reshape(b, locations, -1).to(self.storage)
        pooling = self.pooling[level]
        nspatial = self.spatial_bins[level] ** 2 + 1
        if local_only:
            pooling = pooling[nspatial:]
        pooled = torch.matmul(pooling, fv).float()
        del fv

        if local_only:
            local = self._signed_root(pooled)
            return self._normalize(local) * math.sqrt(local.shape[-1])

        spatial = self._signed_root(pooled[:, :nspatial])
        spatial = self._normalize(spatial) * self.bin_weights[level]
        spatial = spatial.reshape(b, -1)

        if level == 2:
            return spatial, None

        local = self._signed_root(pooled[:, nspatial:])
        local = self._normalize(local) * math.sqrt(local.shape[-1])
        return spatial, local

    def _context(self, x, size):
        b = x.shape[0]
        indices = self.context_indices[size]
        patches = x[:, indices]
        return patches.reshape(b, size * size, -1)

    def _fit_stream(self, images, stream):
        n = images.shape[0]
        descriptor_parts = []
        for start in range(0, n, 96):
            descriptor_parts.append(
                self._descriptors(images[start:start + 96], stream)
                .to(self.storage)
            )
        descriptors = torch.cat(descriptor_parts, dim=0)
        del descriptor_parts
        flat = descriptors.reshape(-1, descriptors.shape[-1])
        if flat.shape[0] > 240000:
            sample = flat[self._randperm(flat.shape[0])[:240000]]
        else:
            sample = flat

        initial_pca = self._pca_fit(
            sample, self.dimensions[0],
            0.83 if stream == 0 else 0.70,
            0.009 if stream == 0 else 0.014
        )
        del sample, flat
        x = self._pca_apply(descriptors, initial_pca)
        del descriptors

        pipeline = {"initial_pca": initial_pca, "levels": []}

        for level in range(3):
            gmm = self._gmm_fit(x, level)
            stage = {"gmm": gmm}
            pipeline["levels"].append(stage)
            if level == 2:
                break

            size = self.grids[level + 1]
            local_dim = self.components * (2 * self.dimensions[level] + 1)
            local = torch.empty(
                (n, size * size, local_dim),
                device=self.device, dtype=self.storage
            )

            for start in range(0, n, 48):
                part = x[start:start + 48]
                local[start:start + len(part)] = self._fisher_pool(
                    part, gmm, level, local_only=True
                )

            del x
            compression = self._pca_fit(
                local, 128, 0.60, 0.018
            )
            stage["compression"] = compression
            compressed_parts = []

            for start in range(0, n, 96):
                compressed_parts.append(
                    self._pca_apply(local[start:start + 96], compression)
                )

            compressed = torch.cat(compressed_parts, dim=0)
            del compressed_parts, local
            context = self._context(compressed, size)
            del compressed

            context_pca = self._pca_fit(
                context, self.dimensions[level + 1],
                0.77, 0.016
            )
            stage["context_pca"] = context_pca
            x = self._pca_apply(context, context_pca)
            del context

        return pipeline

    def _encode_stream(self, views, stream, batch_size):
        pipeline = self.pipelines[stream]
        x = self._descriptors(views, stream)
        x = self._pca_apply(x, pipeline["initial_pca"])
        outputs = []

        for level, stage in enumerate(pipeline["levels"]):
            spatial, local = self._fisher_pool(x, stage["gmm"], level)
            del x
            spatial = spatial.reshape(batch_size, self.num_views, -1)
            pooled = torch.matmul(
                self.view_weights.reshape(1, 1, -1), spatial
            ).squeeze(1)
            outputs.append(self._normalize(pooled).to(self.storage))
            del spatial, pooled

            if level < 2:
                compressed = self._pca_apply(local, stage["compression"])
                del local
                context = self._context(compressed, self.grids[level + 1])
                del compressed
                x = self._pca_apply(context, stage["context_pca"])
                del context

        return outputs

    def _encode(self, images):
        b = images.shape[0]
        views = self._views(images)
        result = []
        for stream in range(2):
            result.extend(self._encode_stream(views, stream, b))
        return result

    def _training_images(self, x, start, end):
        if isinstance(x, torch.Tensor):
            return x[start:end].to(
                device=self.device, dtype=torch.uint8, non_blocking=True
            )
        return torch.as_tensor(
            np.ascontiguousarray(x[start:end]),
            device=self.device, dtype=torch.uint8
        )

    def _matmul_float(self, a, b):
        if self.device.type == "cuda":
            return torch.mm(a, b, out_dtype=torch.float32)
        return torch.mm(a, b)

    def _kernel_piece(self, similarity):
        similarity.clamp_(-1.0, 1.0)
        return similarity * (
            0.62 + similarity * (0.30 + 0.08 * similarity)
        )

    def _build_gram(self, n):
        gram = torch.empty(
            (n, n), device=self.device, dtype=torch.float32
        )
        block = 1536

        for start in range(0, n, block):
            end = min(start + block, n)
            rows = gram[start:end]
            rows.zero_()
            for index, bank in enumerate(self.banks):
                similarity = self._matmul_float(
                    bank[start:end], bank.t()
                )
                weight = (
                    self.stream_weights[index // 3]
                    * self.level_weights[index % 3]
                )
                rows.add_(self._kernel_piece(similarity), alpha=weight)
                del similarity

        gram.diagonal().add_(self.ridge)
        return gram

    def _solve(self, gram, targets):
        n = gram.shape[0]
        if n <= 10000:
            factor, info = torch.linalg.cholesky_ex(gram)
            if int(info.item()) != 0:
                gram.diagonal().add_(0.10)
                factor = torch.linalg.cholesky(gram)
            return torch.cholesky_solve(targets, factor)

        block = 4096
        rhs = targets.clone()

        for start in range(0, n, block):
            end = min(start + block, n)
            diagonal = gram[start:end, start:end].contiguous()
            factor, info = torch.linalg.cholesky_ex(diagonal)
            if int(info.item()) != 0:
                diagonal.diagonal().add_(0.10)
                factor = torch.linalg.cholesky(diagonal)

            gram[start:end, start:end].copy_(factor)
            rhs[start:end] = torch.linalg.solve_triangular(
                factor, rhs[start:end], upper=False
            )
            del diagonal

            if end < n:
                cross = gram[end:, start:end]
                solved = torch.linalg.solve_triangular(
                    factor, cross.t(), upper=False
                ).t()
                cross.copy_(solved)
                rhs[end:].addmm_(
                    solved, rhs[start:end], alpha=-1.0
                )

                update_block = 2048
                for i in range(end, n, update_block):
                    j = min(i + update_block, n)
                    gram[i:j, end:].addmm_(
                        solved[i - end:j - end], solved.t(),
                        alpha=-1.0
                    )
                del solved, cross
            del factor

        alpha = rhs
        last = ((n - 1) // block) * block
        for start in range(last, -1, -block):
            end = min(start + block, n)
            if end < n:
                alpha[start:end].addmm_(
                    gram[end:, start:end].t(), alpha[end:], alpha=-1.0
                )
            factor = gram[start:end, start:end].contiguous()
            alpha[start:end] = torch.linalg.solve_triangular(
                factor.t(), alpha[start:end], upper=True
            )
            del factor

        return alpha

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._fitted = False
        self.banks = []
        self.pipelines = []
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            torch.cuda.empty_cache()

        if isinstance(y_train, torch.Tensor):
            labels = y_train.detach().cpu().numpy().reshape(-1)
        else:
            labels = np.asarray(y_train).reshape(-1)

        self.classes, inverse = np.unique(labels, return_inverse=True)
        n = len(labels)
        self.n_train = n
        self.n_classes = len(self.classes)

        self._prepare_geometry()
        rng = np.random.default_rng(int(seed))
        sample_count = min(2048, n)
        sample_indices = rng.permutation(n)[:sample_count]

        if isinstance(X_train, torch.Tensor):
            idx = torch.as_tensor(
                sample_indices, device=X_train.device, dtype=torch.long
            )
            sample = X_train.index_select(0, idx).to(self.device)
        else:
            sample = torch.as_tensor(
                np.ascontiguousarray(X_train[sample_indices]),
                device=self.device
            )

        sample = sample.float().mul_(1.0 / 255.0)
        flip_mask = torch.rand(
            (sample_count, 1, 1, 1),
            generator=self.generator, device=self.device
        ) < 0.5
        sample = torch.where(flip_mask, sample.flip(2), sample)
        del flip_mask

        for stream in range(2):
            self.pipelines.append(self._fit_stream(sample, stream))
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        del sample
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        for _ in range(2):
            for dim in self.feature_dims:
                self.banks.append(torch.empty(
                    (n, dim), dtype=self.storage, device=self.device
                ))

        batch_size = 12 if self.device.type == "cuda" else 2
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            images = self._training_images(X_train, start, end)
            features = self._encode(images)
            for bank, feature in zip(self.banks, features):
                bank[start:end].copy_(feature)
            del images, features, feature

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        target_indices = torch.as_tensor(
            inverse, dtype=torch.long, device=self.device
        )
        targets = torch.zeros(
            (n, self.n_classes), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, target_indices[:, None], 1.0)
        self.prior = targets.mean(dim=0, keepdim=True)
        targets.sub_(self.prior)

        gram = self._build_gram(n)

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False

        self.alpha = self._solve(gram, targets).contiguous()
        del gram, targets, target_indices

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.cuda.empty_cache()

        self._fitted = True
        warm = self._training_images(X_train, 0, 1)
        self._scores(warm)

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        return self

    def _scores(self, images):
        features = self._encode(images)
        b = images.shape[0]
        kernel = torch.zeros(
            (b, self.n_train), dtype=torch.float32, device=self.device
        )

        for index, (feature, bank) in enumerate(zip(features, self.banks)):
            if b == 1:
                similarity = torch.mv(
                    bank, feature[0]
                ).float().unsqueeze(0)
            else:
                similarity = self._matmul_float(feature, bank.t())

            weight = (
                self.stream_weights[index // 3]
                * self.level_weights[index % 3]
            )
            kernel.add_(self._kernel_piece(similarity), alpha=weight)

        return kernel @ self.alpha + self.prior

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        batch_size = 12 if self.device.type == "cuda" else 2
        predictions = []
        for start in range(0, len(X), batch_size):
            images = self._training_images(
                X, start, min(start + batch_size, len(X))
            )
            scores = self._scores(images)
            predictions.append(scores.argmax(dim=1))

        indices = torch.cat(predictions).cpu().numpy()
        return self.classes[indices]
